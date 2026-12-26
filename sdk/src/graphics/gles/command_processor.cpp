#include <rex/graphics/gles/command_processor.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <GLES3/gl32.h>
#include <spirv_cross_c.h>

#include <rex/graphics/gles/graphics_system.h>
#include <rex/graphics/pipeline/shader/spirv_translator.h>
#include <rex/logging.h>
#include <rex/string/buffer.h>

#include "egl_provider.h"

namespace rex::graphics::gles {
namespace {

uint64_t HashShader(xenos::ShaderType shader_type, const uint32_t* code, size_t dword_count) {
  // Stable FNV-1a key; the cache still verifies the complete ucode on a hit.
  uint64_t hash = UINT64_C(14695981039346656037) ^ uint64_t(shader_type);
  const auto* bytes = reinterpret_cast<const uint8_t*>(code);
  for (size_t i = 0; i < dword_count * sizeof(uint32_t); ++i) {
    hash ^= bytes[i];
    hash *= UINT64_C(1099511628211);
  }
  return hash;
}

struct SpvcContextScope {
  spvc_context context = nullptr;
  ~SpvcContextScope() {
    if (context) {
      spvc_context_destroy(context);
    }
  }
};

const char* SpvcError(spvc_context context) {
  const char* error = context ? spvc_context_get_last_error_string(context) : nullptr;
  return error ? error : "unknown SPIRV-Cross error";
}

bool CrossCompileToGles(const std::vector<uint8_t>& spirv, std::string& glsl_out) {
  if (spirv.empty() || (spirv.size() % sizeof(uint32_t)) != 0) {
    REXGPU_ERROR("GLES shader translation produced malformed SPIR-V ({} bytes)", spirv.size());
    return false;
  }

  std::vector<uint32_t> words(spirv.size() / sizeof(uint32_t));
  std::memcpy(words.data(), spirv.data(), spirv.size());

  SpvcContextScope scope;
  if (spvc_context_create(&scope.context) != SPVC_SUCCESS) {
    REXGPU_ERROR("SPIRV-Cross context creation failed");
    return false;
  }

  spvc_parsed_ir parsed_ir = nullptr;
  spvc_result result = spvc_context_parse_spirv(scope.context, words.data(), words.size(),
                                                 &parsed_ir);
  if (result != SPVC_SUCCESS) {
    REXGPU_ERROR("SPIRV-Cross could not parse Xenos shader SPIR-V: {}",
                 SpvcError(scope.context));
    return false;
  }

  spvc_compiler compiler = nullptr;
  result = spvc_context_create_compiler(scope.context, SPVC_BACKEND_GLSL, parsed_ir,
                                         SPVC_CAPTURE_MODE_TAKE_OWNERSHIP, &compiler);
  if (result != SPVC_SUCCESS) {
    REXGPU_ERROR("SPIRV-Cross GLSL compiler creation failed: {}", SpvcError(scope.context));
    return false;
  }

  spvc_compiler_options options = nullptr;
  result = spvc_compiler_create_compiler_options(compiler, &options);
  if (result != SPVC_SUCCESS ||
      spvc_compiler_options_set_uint(options, SPVC_COMPILER_OPTION_GLSL_VERSION, 320) !=
          SPVC_SUCCESS ||
      spvc_compiler_options_set_bool(options, SPVC_COMPILER_OPTION_GLSL_ES, SPVC_TRUE) !=
          SPVC_SUCCESS ||
      spvc_compiler_install_compiler_options(compiler, options) != SPVC_SUCCESS) {
    REXGPU_ERROR("SPIRV-Cross could not configure GLSL ES 3.20: {}", SpvcError(scope.context));
    return false;
  }

  const char* source = nullptr;
  result = spvc_compiler_compile(compiler, &source);
  if (result != SPVC_SUCCESS || !source) {
    REXGPU_ERROR("Xenos SPIR-V to GLSL ES translation failed: {}", SpvcError(scope.context));
    return false;
  }
  glsl_out.assign(source);
  return !glsl_out.empty();
}

GLuint CompileGlesShader(xenos::ShaderType shader_type, const std::string& source) {
  const GLenum stage = shader_type == xenos::ShaderType::kVertex ? GL_VERTEX_SHADER
                                                                  : GL_FRAGMENT_SHADER;
  const GLuint shader = glCreateShader(stage);
  if (!shader) {
    REXGPU_ERROR("GLES failed to allocate a shader object (GL error 0x{:04X})", glGetError());
    return 0;
  }

  const GLchar* source_pointer = source.c_str();
  const GLint source_length = static_cast<GLint>(source.size());
  glShaderSource(shader, 1, &source_pointer, &source_length);
  glCompileShader(shader);

  GLint compiled = GL_FALSE;
  glGetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
  if (compiled != GL_TRUE) {
    GLint log_length = 0;
    glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &log_length);
    std::string log(static_cast<size_t>(std::max(log_length, 1)), '\0');
    GLsizei written = 0;
    glGetShaderInfoLog(shader, static_cast<GLsizei>(log.size()), &written, log.data());
    log.resize(static_cast<size_t>(std::max<GLsizei>(written, 0)));
    REXGPU_ERROR("GLES rejected translated Xenos {} shader: {}",
                 shader_type == xenos::ShaderType::kVertex ? "vertex" : "pixel", log);
    glDeleteShader(shader);
    return 0;
  }
  return shader;
}

}  // namespace

GlesCommandProcessor::GlesCommandProcessor(GraphicsSystem* graphics_system,
                                           system::KernelState* kernel_state)
    : CommandProcessor(graphics_system, kernel_state) {}

bool GlesCommandProcessor::SetupContext() {
  auto* provider = static_cast<ui::gles::GlesEglProvider*>(graphics_system_->provider());
  if (!provider || !provider->IsInitialized()) {
    REXGPU_ERROR("GLES: worker context setup failed; EGL provider is not initialized");
    return false;
  }
  if (!provider->MakeCurrent()) {
    REXGPU_ERROR("GLES: worker could not acquire the EGL context");
    return false;
  }
  REXGPU_INFO("GLES: command worker acquired EGL context ({}; {})", provider->gl_version(),
              provider->renderer());
  return true;
}

void GlesCommandProcessor::ShutdownContext() {
  // GL objects are owned by the command worker and must be destroyed while its
  // context is current. The CPU-side ucode cache contains no GL resources.
  for (const auto& shader_entry : gl_shader_objects_) {
    for (const auto& variant_entry : shader_entry.second) {
      if (variant_entry.second) {
        glDeleteShader(static_cast<GLuint>(variant_entry.second));
      }
    }
  }
  gl_shader_objects_.clear();
  shader_cache_.clear();

  auto* provider = static_cast<ui::gles::GlesEglProvider*>(graphics_system_->provider());
  if (provider && !provider->ClearCurrent()) {
    REXGPU_ERROR("GLES: failed to release EGL context from command worker");
  }
}

void GlesCommandProcessor::IssueSwap(uint32_t frontbuffer_ptr, uint32_t frontbuffer_width,
                                     uint32_t frontbuffer_height) {
  REXGPU_ERROR("GLES: swap rejected ({:08X}, {}x{}); framebuffer resolve/presenter is not "
               "implemented", frontbuffer_ptr, frontbuffer_width, frontbuffer_height);
}

Shader* GlesCommandProcessor::LoadShader(xenos::ShaderType shader_type, uint32_t guest_address,
                                         const uint32_t* host_address, uint32_t dword_count) {
  if (!host_address || !dword_count) {
    REXGPU_ERROR("GLES: refusing empty Xenos shader at guest address 0x{:08X}", guest_address);
    return nullptr;
  }

  const uint64_t hash = HashShader(shader_type, host_address, dword_count);
  SpirvShader* shader = nullptr;
  auto cached = shader_cache_.find(hash);
  if (cached != shader_cache_.end()) {
    const auto& existing = cached->second->ucode_data();
    bool identical = existing.size() == dword_count;
    for (size_t i = 0; identical && i < dword_count; ++i) {
      uint32_t source_word = host_address[i];
      if constexpr (std::endian::native != std::endian::big) {
        source_word = std::byteswap(source_word);
      }
      identical = existing[i] == source_word;
    }
    if (identical) {
      shader = cached->second.get();
    } else {
      REXGPU_ERROR("GLES: Xenos shader cache hash collision at guest address 0x{:08X}",
                   guest_address);
      return nullptr;
    }
  } else {
    auto created = std::make_unique<SpirvShader>(shader_type, hash, host_address, dword_count);
    string::StringBuffer disassembly;
    created->AnalyzeUcode(disassembly);
    if (!created->is_ucode_analyzed()) {
      REXGPU_ERROR("GLES: Xenos shader analysis failed at guest address 0x{:08X}", guest_address);
      return nullptr;
    }

    shader = created.get();
    shader_cache_.emplace(hash, std::move(created));
  }

  if (!register_file_) {
    REXGPU_ERROR("GLES: cannot specialize Xenos shader without the GPU register file");
    return nullptr;
  }

  const auto& program_control = register_file_->Get<reg::SQ_PROGRAM_CNTL>();
  SpirvShaderTranslator::Features features(false);
  // GLES 3.2 supports GL_UNSIGNED_INT element indices. Do not make the Xenos
  // translator synthesize vertex-index loads for a restriction that GLES does
  // not have. Respect the actual SSBO block-size limit reported by the driver.
  features.full_draw_index_uint32 = true;
  GLint64 max_storage_block_size = 0;
  glGetInteger64v(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, &max_storage_block_size);
  if (max_storage_block_size > 0) {
    features.max_storage_buffer_range = static_cast<uint32_t>(
        std::min<GLint64>(max_storage_block_size, UINT32_MAX));
  }
  SpirvShaderTranslator translator(features, false, false, false);
  const uint32_t dynamic_register_count =
      shader->GetDynamicAddressableRegisterCount(
          shader_type == xenos::ShaderType::kVertex ? program_control.vs_num_reg
                                                     : program_control.ps_num_reg);
  const uint64_t modification =
      shader_type == xenos::ShaderType::kVertex
          ? translator.GetDefaultVertexShaderModification(dynamic_register_count)
          : translator.GetDefaultPixelShaderModification(dynamic_register_count);
  auto* translation = shader->GetOrCreateTranslation(modification);
  if (!translation ||
      (!translation->is_translated() && !translator.TranslateAnalyzedShader(*translation)) ||
      !translation->is_valid() || translation->translated_binary().empty()) {
    REXGPU_ERROR("GLES: Xenos {} shader translation to SPIR-V failed at 0x{:08X}",
                 shader_type == xenos::ShaderType::kVertex ? "vertex" : "pixel", guest_address);
    if (translation) {
      for (const auto& error : translation->errors()) {
        REXGPU_ERROR("  shader translator: {}", error.message);
      }
    }
    return nullptr;
  }

  auto& shader_variants = gl_shader_objects_[shader];
  if (shader_variants.find(modification) == shader_variants.end()) {
    std::string glsl;
    if (!translation || !CrossCompileToGles(translation->translated_binary(), glsl)) {
      REXGPU_ERROR("GLES: SPIR-V cross-compilation failed for guest shader 0x{:08X}",
                   guest_address);
      return nullptr;
    }

    const GLuint gl_shader = CompileGlesShader(shader_type, glsl);
    if (!gl_shader) {
      REXGPU_ERROR("GLES: translated shader could not be compiled (guest address 0x{:08X})",
                   guest_address);
      return nullptr;
    }
    shader_variants.emplace(modification, gl_shader);
    REXGPU_INFO("GLES: compiled Xenos {} shader {:016X}/mod {:016X} ({} dwords, {} GLSL bytes)",
                shader_type == xenos::ShaderType::kVertex ? "vertex" : "pixel",
                hash, modification, dword_count, glsl.size());
  }

  return shader;
}

bool GlesCommandProcessor::IssueDraw(xenos::PrimitiveType prim_type, uint32_t index_count,
                                     IndexBufferInfo* index_buffer_info,
                                     bool major_mode_explicit) {
  (void)prim_type;
  (void)index_count;
  (void)index_buffer_info;
  (void)major_mode_explicit;
  REXGPU_ERROR("GLES: Xenos shaders can now be translated and compiled, but the GLES draw path "
               "still requires vertex-fetch binding, index upload, render targets and pipeline "
               "state");
  return false;
}

bool GlesCommandProcessor::IssueCopy() {
  REXGPU_ERROR("GLES: copy rejected; render-target and resolve paths are not yet integrated");
  return false;
}

}  // namespace rex::graphics::gles
