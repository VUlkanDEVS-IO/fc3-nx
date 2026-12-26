#include <rex/graphics/gles/command_processor.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <unordered_set>
#include <vector>

#include <GLES3/gl32.h>
#include <spirv_cross_c.h>

#include <rex/graphics/gles/graphics_system.h>
#include <rex/graphics/primitive_processor.h>
#include <rex/graphics/shared_memory.h>
#include <rex/graphics/pipeline/shader/spirv_translator.h>
#include <rex/logging.h>
#include <rex/string/buffer.h>

#include "egl_provider.h"
#include "vertex_fetch.h"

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


uint64_t GetGlesShaderModification(SpirvShader& shader, RegisterFile& register_file) {
  const auto& program_control = register_file.Get<reg::SQ_PROGRAM_CNTL>();
  SpirvShaderTranslator::Features features(false);
  features.full_draw_index_uint32 = true;
  GLint64 max_storage_block_size = 0;
  glGetInteger64v(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, &max_storage_block_size);
  if (max_storage_block_size > 0) {
    features.max_storage_buffer_range = static_cast<uint32_t>(
        std::min<GLint64>(max_storage_block_size, UINT32_MAX));
  }
  SpirvShaderTranslator translator(features, false, false, false);
  const uint32_t dynamic_register_count =
      shader.GetDynamicAddressableRegisterCount(
          shader.type() == xenos::ShaderType::kVertex ? program_control.vs_num_reg
                                                       : program_control.ps_num_reg);
  if (shader.type() == xenos::ShaderType::kVertex) {
    SpirvShaderTranslator::Modification modification(
        translator.GetDefaultVertexShaderModification(dynamic_register_count));
    modification.vertex.gles_vertex_fetch_attributes =
        shader.vertex_fetch_attributes_supported() ? 1u : 0u;
    return modification.value;
  }
  return translator.GetDefaultPixelShaderModification(dynamic_register_count);
}

bool LinkGlesProgram(GLuint vertex_shader, GLuint pixel_shader, GLuint& program_out) {
  program_out = 0;
  if (!vertex_shader || !pixel_shader) {
    REXGPU_ERROR("GLES: draw rejected because an active vertex/pixel shader is missing");
    return false;
  }
  const GLuint program = glCreateProgram();
  if (!program) {
    REXGPU_ERROR("GLES: glCreateProgram failed (GL error 0x{:04X})", glGetError());
    return false;
  }
  glAttachShader(program, vertex_shader);
  glAttachShader(program, pixel_shader);
  glLinkProgram(program);
  GLint linked = GL_FALSE;
  glGetProgramiv(program, GL_LINK_STATUS, &linked);
  if (linked != GL_TRUE) {
    GLint log_length = 0;
    glGetProgramiv(program, GL_INFO_LOG_LENGTH, &log_length);
    std::string log(static_cast<size_t>(std::max(log_length, 1)), '\\0');
    GLsizei written = 0;
    glGetProgramInfoLog(program, static_cast<GLsizei>(log.size()), &written, log.data());
    log.resize(static_cast<size_t>(std::max<GLsizei>(written, 0)));
    REXGPU_ERROR("GLES: translated Xenos vertex/pixel program link failed: {}",
                 log.empty() ? "driver returned no linker log" : log);
    glDeleteProgram(program);
    return false;
  }
  glDetachShader(program, vertex_shader);
  glDetachShader(program, pixel_shader);
  program_out = program;
  return true;
}

bool ValidateGlesProgramInputs(GLuint program, const Shader& vertex_shader,
                               std::string& reason) {
  GLint vertex_inputs = 0;
  GLint storage_blocks = 0;
  GLint uniform_blocks = 0;
  GLint active_uniforms = 0;
  glGetProgramInterfaceiv(program, GL_PROGRAM_INPUT, GL_ACTIVE_RESOURCES, &vertex_inputs);
  glGetProgramInterfaceiv(program, GL_SHADER_STORAGE_BLOCK, GL_ACTIVE_RESOURCES, &storage_blocks);
  glGetProgramInterfaceiv(program, GL_UNIFORM_BLOCK, GL_ACTIVE_RESOURCES, &uniform_blocks);
  glGetProgramiv(program, GL_ACTIVE_UNIFORMS, &active_uniforms);

  std::vector<GLuint> expected_locations;
  if (vertex_shader.vertex_fetch_attributes_supported()) {
    for (const auto& binding : vertex_shader.vertex_bindings()) {
      for (const auto& attribute : binding.attributes) {
        if (attribute.fetch_instr.instruction_index == UINT32_MAX ||
            expected_locations.size() >= 16) {
          reason = "Xenos vertex-fetch input metadata exceeds the GLES attribute contract";
          return false;
        }
        expected_locations.push_back(static_cast<GLuint>(expected_locations.size()));
      }
    }
  } else if (!vertex_shader.vertex_bindings().empty() && vertex_inputs != 0) {
    reason = "shader uses Xenos vertex fetches but failed the conservative r0.x attribute-lowering analysis";
    return false;
  }

  if (vertex_inputs != static_cast<GLint>(expected_locations.size())) {
    reason = "translated GLES vertex-input count does not match the analyzed Xenos fetch instructions";
    return false;
  }

  for (GLint resource = 0; resource < vertex_inputs; ++resource) {
    const GLenum properties[] = {GL_LOCATION, GL_ARRAY_SIZE, GL_TYPE};
    GLint values[3] = {-1, 0, 0};
    glGetProgramResourceiv(program, GL_PROGRAM_INPUT, static_cast<GLuint>(resource), 3,
                           properties, 3, nullptr, values);
    if (values[0] < 0 || values[1] != 1 || values[2] != GL_FLOAT_VEC4 ||
        std::find(expected_locations.begin(), expected_locations.end(),
                  static_cast<GLuint>(values[0])) == expected_locations.end()) {
      reason = "translated GLES input must be a float4 at the location assigned to its Xenos fetch instruction";
      return false;
    }
  }

  if (storage_blocks != 0) {
    reason = "shader-storage resources are not yet bound to guest memory; Mali-G31 cannot "
             "consume vertex-stage SSBO fetches";
    return false;
  }
  if (uniform_blocks != 0 || active_uniforms != 0) {
    reason = "translated shader constants, samplers, or uniform blocks are not yet bound";
    return false;
  }
  return true;
}

bool GetGlesPrimitiveMode(xenos::PrimitiveType primitive_type, GLenum& mode_out) {
  switch (primitive_type) {
    case xenos::PrimitiveType::kPointList:
      mode_out = GL_POINTS;
      return true;
    case xenos::PrimitiveType::kLineList:
      mode_out = GL_LINES;
      return true;
    case xenos::PrimitiveType::kLineStrip:
      mode_out = GL_LINE_STRIP;
      return true;
    case xenos::PrimitiveType::kLineLoop:
      mode_out = GL_LINE_LOOP;
      return true;
    case xenos::PrimitiveType::kTriangleList:
      mode_out = GL_TRIANGLES;
      return true;
    case xenos::PrimitiveType::kTriangleStrip:
      mode_out = GL_TRIANGLE_STRIP;
      return true;
    case xenos::PrimitiveType::kTriangleFan:
      mode_out = GL_TRIANGLE_FAN;
      return true;
    default:
      return false;
  }
}

}  // namespace

// This tracker is deliberately CPU-backed. PrimitiveProcessor uses SharedMemory
// to validate and protect guest index ranges; the GLES backend reads those
// ranges through memory::Memory and uploads normalized index data to an EBO.
// It must not be bound as a shader SSBO or mistaken for the final GPU shared
// memory implementation.
class GlesIndexMemoryTracker final : public SharedMemory {
 public:
  explicit GlesIndexMemoryTracker(memory::Memory& memory) : SharedMemory(memory) {}
  ~GlesIndexMemoryTracker() override { Shutdown(); }

  bool Initialize() {
    if (initialized_) {
      return true;
    }
    InitializeCommon();
    InitializeSparseHostGpuMemory(kBufferSizeLog2);
    initialized_ = true;
    return true;
  }

  void Shutdown() {
    if (initialized_) {
      ShutdownCommon();
      initialized_ = false;
    }
  }

 protected:
  bool AllocateSparseHostGpuMemoryRange(uint32_t offset_allocations,
                                        uint32_t length_allocations) override {
    // No GL storage is allocated here. This class only supplies the CPU-side
    // page validity/invalidation tracking needed by PrimitiveProcessor.
    (void)offset_allocations;
    (void)length_allocations;
    return true;
  }

  bool UploadRanges(
      const std::vector<std::pair<uint32_t, uint32_t>>& upload_page_ranges) override {
    for (const auto& range : upload_page_ranges) {
      MakeRangeValid(range.first << page_size_log2(), range.second << page_size_log2(), false);
    }
    return true;
  }

 private:
  bool initialized_ = false;
};

class GlesPrimitiveProcessor final : public PrimitiveProcessor {
 public:
  GlesPrimitiveProcessor(const RegisterFile& register_file, memory::Memory& memory,
                         SharedMemory& shared_memory)
      : PrimitiveProcessor(register_file, memory, shared_memory) {}
  ~GlesPrimitiveProcessor() override { Shutdown(); }

  bool Initialize() {
    if (initialized_) {
      return true;
    }
    // GLES natively supports triangle fans and line loops. Quad lists are
    // normalized by ReXGlue's Xenos primitive processor into triangle lists.
    if (!InitializeCommon(true, true, true, false, false, false)) {
      ShutdownCommon();
      return false;
    }
    initialized_ = true;
    return true;
  }

  void Shutdown() {
    if (initialized_) {
      ShutdownCommon();
      initialized_ = false;
    }
    converted_buffers_.clear();
    builtin_index_buffer_.clear();
  }

  void ClearCurrentDraw() {
    ClearPerFrameCache();
    converted_buffers_.clear();
  }

  bool GetConvertedBuffer(size_t handle, const void*& data_out, size_t& size_out) const {
    if (handle >= converted_buffers_.size()) {
      return false;
    }
    const auto& buffer = converted_buffers_[handle];
    data_out = buffer.storage.data() + buffer.data_offset;
    size_out = buffer.data_size;
    return true;
  }

  bool GetBuiltinBuffer(size_t byte_offset, size_t size, const void*& data_out) const {
    if (byte_offset > builtin_index_buffer_.size() ||
        size > builtin_index_buffer_.size() - byte_offset) {
      return false;
    }
    data_out = builtin_index_buffer_.data() + byte_offset;
    return true;
  }

 protected:
  bool InitializeBuiltinIndexBuffer(size_t size_bytes,
                                    std::function<void(void*)> fill_callback) override {
    builtin_index_buffer_.resize(size_bytes);
    if (size_bytes) {
      fill_callback(builtin_index_buffer_.data());
    }
    return true;
  }

  void* RequestHostConvertedIndexBufferForCurrentFrame(
      xenos::IndexFormat format, uint32_t index_count, bool coalign_for_simd,
      uint32_t coalignment_original_address, size_t& backend_handle_out) override {
    const size_t index_size = format == xenos::IndexFormat::kInt16 ? sizeof(uint16_t)
                                                                   : sizeof(uint32_t);
    ConvertedBuffer buffer;
    buffer.data_size = size_t(index_count) * index_size;
    buffer.storage.resize(buffer.data_size + (coalign_for_simd ? XE_GPU_PRIMITIVE_PROCESSOR_SIMD_SIZE : 0));
    if (coalign_for_simd) {
      buffer.data_offset = static_cast<size_t>(
          GetSimdCoalignmentOffset(buffer.storage.data(), coalignment_original_address));
    }
    converted_buffers_.push_back(std::move(buffer));
    backend_handle_out = converted_buffers_.size() - 1;
    auto& stored = converted_buffers_.back();
    return stored.storage.data() + stored.data_offset;
  }

 private:
  struct ConvertedBuffer {
    std::vector<uint8_t> storage;
    size_t data_offset = 0;
    size_t data_size = 0;
  };

  bool initialized_ = false;
  std::vector<uint8_t> builtin_index_buffer_;
  std::vector<ConvertedBuffer> converted_buffers_;
};

GlesCommandProcessor::GlesCommandProcessor(GraphicsSystem* graphics_system,
                                           system::KernelState* kernel_state)
    : CommandProcessor(graphics_system, kernel_state) {}

GlesCommandProcessor::~GlesCommandProcessor() = default;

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
  if (!memory_ || !register_file_) {
    REXGPU_ERROR("GLES: command worker has no guest memory or GPU register file");
    provider->ClearCurrent();
    return false;
  }

  index_memory_ = std::make_unique<GlesIndexMemoryTracker>(*memory_);
  if (!index_memory_->Initialize()) {
    REXGPU_ERROR("GLES: failed to initialize guest index memory tracking");
    index_memory_.reset();
    provider->ClearCurrent();
    return false;
  }

  primitive_processor_ =
      std::make_unique<GlesPrimitiveProcessor>(*register_file_, *memory_, *index_memory_);
  if (!primitive_processor_->Initialize()) {
    REXGPU_ERROR("GLES: failed to initialize Xenos primitive processing");
    primitive_processor_.reset();
    index_memory_->Shutdown();
    index_memory_.reset();
    provider->ClearCurrent();
    return false;
  }

  glGenVertexArrays(1, &vertex_array_object_);
  glGenBuffers(1, &index_buffer_object_);
  if (!vertex_array_object_ || !index_buffer_object_) {
    REXGPU_ERROR("GLES: failed to create the Xenos vertex-array/index staging objects");
    if (index_buffer_object_) {
      glDeleteBuffers(1, &index_buffer_object_);
      index_buffer_object_ = 0;
    }
    if (vertex_array_object_) {
      glDeleteVertexArrays(1, &vertex_array_object_);
      vertex_array_object_ = 0;
    }
    primitive_processor_->Shutdown();
    primitive_processor_.reset();
    index_memory_->Shutdown();
    index_memory_.reset();
    provider->ClearCurrent();
    return false;
  }
  glBindVertexArray(vertex_array_object_);

  GLint64 max_storage_block_size = 0;
  glGetInteger64v(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, &max_storage_block_size);
  REXGPU_INFO("GLES: command worker acquired EGL context ({}; {}), max SSBO {} bytes",
              provider->gl_version(), provider->renderer(),
              static_cast<uint64_t>(std::max<GLint64>(max_storage_block_size, 0)));
  return true;
}

void GlesCommandProcessor::ShutdownContext() {
  // GL objects are owned by the command worker and must be destroyed while its
  // context is current. The CPU-side ucode cache contains no GL resources.
  if (vertex_array_object_) {
    glDeleteVertexArrays(1, &vertex_array_object_);
    vertex_array_object_ = 0;
  }
  if (index_buffer_object_) {
    glDeleteBuffers(1, &index_buffer_object_);
    index_buffer_object_ = 0;
  }
  if (primitive_processor_) {
    primitive_processor_->Shutdown();
    primitive_processor_.reset();
  }
  if (index_memory_) {
    index_memory_->Shutdown();
    index_memory_.reset();
  }

  glUseProgram(0);
  for (const auto& program_entry : gl_programs_) {
    if (program_entry.second) {
      glDeleteProgram(static_cast<GLuint>(program_entry.second));
    }
  }
  gl_programs_.clear();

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

  SpirvShaderTranslator::Features features(false);
  features.full_draw_index_uint32 = true;
  GLint64 max_storage_block_size = 0;
  glGetInteger64v(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, &max_storage_block_size);
  if (max_storage_block_size > 0) {
    features.max_storage_buffer_range = static_cast<uint32_t>(
        std::min<GLint64>(max_storage_block_size, UINT32_MAX));
  }
  SpirvShaderTranslator translator(features, false, false, false);
  const uint64_t modification = GetGlesShaderModification(*shader, *register_file_);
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
    if (!CrossCompileToGles(translation->translated_binary(), glsl)) {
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
  if (!primitive_processor_ || !index_memory_ || !memory_ || !register_file_) {
    REXGPU_ERROR("GLES: Xenos primitive processor is not initialized");
    return false;
  }

  auto clear_draw_cache = [this]() { primitive_processor_->ClearCurrentDraw(); };
  PrimitiveProcessor::ProcessingResult result{};
  if (!primitive_processor_->Process(result)) {
    clear_draw_cache();
    REXGPU_ERROR("GLES: Xenos primitive/index normalization failed");
    return false;
  }
  if (result.host_vertex_shader_type != Shader::HostVertexShaderType::kVertex) {
    REXGPU_ERROR("GLES: primitive requires an unimplemented Xenos vertex-shader variant {}",
                 uint32_t(result.host_vertex_shader_type));
    clear_draw_cache();
    return false;
  }

  GLenum primitive_mode = 0;
  if (!GetGlesPrimitiveMode(result.host_primitive_type, primitive_mode)) {
    REXGPU_ERROR("GLES: unsupported normalized Xenos primitive type {}",
                 uint32_t(result.host_primitive_type));
    clear_draw_cache();
    return false;
  }
  if (!result.host_draw_vertex_count) {
    clear_draw_cache();
    return true;
  }
  if (result.host_draw_vertex_count >
      static_cast<uint32_t>(std::numeric_limits<GLsizei>::max())) {
    REXGPU_ERROR("GLES: normalized draw count exceeds GLsizei");
    clear_draw_cache();
    return false;
  }

  // Resolve the exact compiled shader variants selected by the current
  // SQ_PROGRAM_CNTL state. Do not link an arbitrary cached specialization.
  auto find_shader_object = [this](Shader* active_shader) -> GLuint {
    if (!active_shader) return 0;
    const auto found = gl_shader_objects_.find(active_shader);
    if (found == gl_shader_objects_.end() || !register_file_) return 0;
    auto* spirv_shader = static_cast<SpirvShader*>(active_shader);
    const uint64_t modification = GetGlesShaderModification(*spirv_shader, *register_file_);
    const auto variant = found->second.find(modification);
    return variant == found->second.end() ? 0 : static_cast<GLuint>(variant->second);
  };
  const GLuint vertex_shader = find_shader_object(active_vertex_shader_);
  const GLuint pixel_shader = find_shader_object(active_pixel_shader_);
  if (!vertex_shader || !pixel_shader) {
    REXGPU_ERROR("GLES: no compiled GLES shader variant for the active Xenos draw");
    clear_draw_cache();
    return false;
  }

  const uint64_t program_key = (uint64_t(vertex_shader) << 32) | uint64_t(pixel_shader);
  GLuint program = 0;
  const auto cached_program = gl_programs_.find(program_key);
  if (cached_program != gl_programs_.end()) {
    program = static_cast<GLuint>(cached_program->second);
  } else {
    if (!LinkGlesProgram(vertex_shader, pixel_shader, program)) {
      clear_draw_cache();
      return false;
    }
    std::string resource_error;
    if (!ValidateGlesProgramInputs(program, *active_vertex_shader_, resource_error)) {
      REXGPU_ERROR("GLES: linked Xenos program cannot be submitted yet: {}", resource_error);
      glDeleteProgram(program);
      clear_draw_cache();
      return false;
    }
    gl_programs_.emplace(program_key, program);
  }
  glUseProgram(program);

  size_t index_bytes = 0;
  GLenum index_type = GL_UNSIGNED_SHORT;
  const bool indexed =
      result.index_buffer_type != PrimitiveProcessor::ProcessedIndexBufferType::kNone;
  if (indexed) {
    if (result.host_index_format == xenos::IndexFormat::kInt16) {
      index_type = GL_UNSIGNED_SHORT;
    } else if (result.host_index_format == xenos::IndexFormat::kInt32) {
      index_type = GL_UNSIGNED_INT;
    } else {
      REXGPU_ERROR("GLES: unsupported normalized Xenos index format");
      clear_draw_cache();
      return false;
    }
    const size_t index_size = index_type == GL_UNSIGNED_SHORT ? sizeof(uint16_t) : sizeof(uint32_t);
    if (size_t(result.host_draw_vertex_count) >
        std::numeric_limits<size_t>::max() / index_size) {
      clear_draw_cache();
      return false;
    }
    index_bytes = size_t(result.host_draw_vertex_count) * index_size;
  }

  const void* index_data = nullptr;
  std::vector<uint8_t> guest_index_staging;
  std::vector<uint8_t> rebased_index_staging;
  switch (result.index_buffer_type) {
    case PrimitiveProcessor::ProcessedIndexBufferType::kNone:
      break;
    case PrimitiveProcessor::ProcessedIndexBufferType::kGuestDMA: {
      if (index_bytes > UINT32_MAX ||
          !index_memory_->RequestRange(result.guest_index_base,
                                       static_cast<uint32_t>(index_bytes))) {
        REXGPU_ERROR("GLES: failed to validate guest index range 0x{:08X} ({} bytes)",
                     result.guest_index_base, index_bytes);
        clear_draw_cache();
        return false;
      }
      guest_index_staging.resize(index_bytes);
      if (index_type == GL_UNSIGNED_SHORT) {
        const auto* source = memory_->TranslatePhysical<const uint16_t*>(result.guest_index_base);
        if (!source) {
          clear_draw_cache();
          return false;
        }
        auto* destination = reinterpret_cast<uint16_t*>(guest_index_staging.data());
        for (uint32_t i = 0; i < result.host_draw_vertex_count; ++i) {
          destination[i] = xenos::GpuSwap(source[i], result.host_shader_index_endian);
        }
      } else {
        const auto* source = memory_->TranslatePhysical<const uint32_t*>(result.guest_index_base);
        if (!source) {
          clear_draw_cache();
          return false;
        }
        auto* destination = reinterpret_cast<uint32_t*>(guest_index_staging.data());
        for (uint32_t i = 0; i < result.host_draw_vertex_count; ++i) {
          destination[i] = xenos::GpuSwap(source[i], result.host_shader_index_endian);
        }
      }
      index_data = guest_index_staging.data();
      break;
    }
    case PrimitiveProcessor::ProcessedIndexBufferType::kHostConverted: {
      size_t converted_bytes = 0;
      if (!primitive_processor_->GetConvertedBuffer(result.host_index_buffer_handle, index_data,
                                                      converted_bytes) ||
          converted_bytes != index_bytes) {
        REXGPU_ERROR("GLES: converted Xenos index buffer handle or size is invalid");
        clear_draw_cache();
        return false;
      }
      break;
    }
    case PrimitiveProcessor::ProcessedIndexBufferType::kHostBuiltinForAuto:
      if (!primitive_processor_->GetBuiltinBuffer(result.host_index_buffer_handle, index_bytes,
                                                   index_data)) {
        REXGPU_ERROR("GLES: built-in Xenos index buffer range is invalid");
        clear_draw_cache();
        return false;
      }
      break;
    case PrimitiveProcessor::ProcessedIndexBufferType::kHostBuiltinForDMA:
      REXGPU_ERROR("GLES: shader-side DMA index indirection is not implemented yet");
      clear_draw_cache();
      return false;
  }

  uint32_t min_vertex = 0;
  uint32_t vertex_count = 0;
  if (active_vertex_shader_->vertex_fetch_attributes_supported()) {
    min_vertex = register_file_->Get<reg::VGT_INDX_OFFSET>().indx_offset;
    vertex_count = result.host_draw_vertex_count;
  }
  if (active_vertex_shader_->vertex_fetch_attributes_supported() && indexed) {
    uint32_t raw_min_index = UINT32_MAX;
    uint32_t raw_max_index = 0;
    bool found_vertex = false;
    if (index_type == GL_UNSIGNED_SHORT) {
      const auto* indices = static_cast<const uint8_t*>(index_data);
      for (uint32_t i = 0; i < result.host_draw_vertex_count; ++i) {
        uint16_t raw_value = 0;
        std::memcpy(&raw_value, indices + size_t(i) * sizeof(uint16_t), sizeof(uint16_t));
        const uint32_t value = raw_value;
        if (result.host_primitive_reset_enabled && value == UINT16_MAX) continue;
        raw_min_index = std::min(raw_min_index, value);
        raw_max_index = std::max(raw_max_index, value);
        found_vertex = true;
      }
    } else {
      const auto* indices = static_cast<const uint8_t*>(index_data);
      for (uint32_t i = 0; i < result.host_draw_vertex_count; ++i) {
        uint32_t value = 0;
        std::memcpy(&value, indices + size_t(i) * sizeof(uint32_t), sizeof(uint32_t));
        if (result.host_primitive_reset_enabled && value == UINT32_MAX) continue;
        raw_min_index = std::min(raw_min_index, value);
        raw_max_index = std::max(raw_max_index, value);
        found_vertex = true;
      }
    }
    if (!found_vertex) {
      clear_draw_cache();
      return true;
    }
    const uint64_t adjusted_min = uint64_t(min_vertex) + raw_min_index;
    const uint64_t adjusted_max = uint64_t(min_vertex) + raw_max_index;
    if (adjusted_min > UINT32_MAX || adjusted_max > UINT32_MAX ||
        adjusted_max - adjusted_min + 1 > UINT32_MAX) {
      REXGPU_ERROR("GLES: indexed Xenos vertex range overflows 32-bit guest addressing");
      clear_draw_cache();
      return false;
    }
    min_vertex = static_cast<uint32_t>(adjusted_min);
    vertex_count = static_cast<uint32_t>(adjusted_max - adjusted_min + 1);

    try {
      rebased_index_staging.resize(index_bytes);
    } catch (...) {
      REXGPU_ERROR("GLES: CPU allocation failed while rebasing Xenos draw indices");
      clear_draw_cache();
      return false;
    }
    if (index_type == GL_UNSIGNED_SHORT) {
      const auto* source = static_cast<const uint8_t*>(index_data);
      auto* destination = rebased_index_staging.data();
      for (uint32_t i = 0; i < result.host_draw_vertex_count; ++i) {
        uint16_t value = 0;
        std::memcpy(&value, source + size_t(i) * sizeof(uint16_t), sizeof(uint16_t));
        const uint16_t rebased = result.host_primitive_reset_enabled && value == UINT16_MAX
                                     ? value
                                     : static_cast<uint16_t>(uint32_t(value) - raw_min_index);
        std::memcpy(destination + size_t(i) * sizeof(uint16_t), &rebased, sizeof(uint16_t));
      }
    } else {
      const auto* source = static_cast<const uint8_t*>(index_data);
      auto* destination = rebased_index_staging.data();
      for (uint32_t i = 0; i < result.host_draw_vertex_count; ++i) {
        uint32_t value = 0;
        std::memcpy(&value, source + size_t(i) * sizeof(uint32_t), sizeof(uint32_t));
        const uint32_t rebased = result.host_primitive_reset_enabled && value == UINT32_MAX
                                     ? value
                                     : value - raw_min_index;
        std::memcpy(destination + size_t(i) * sizeof(uint32_t), &rebased, sizeof(uint32_t));
      }
    }
    index_data = rebased_index_staging.data();
  }

  glBindVertexArray(vertex_array_object_);
  GLint max_vertex_attributes = 0;
  glGetIntegerv(GL_MAX_VERTEX_ATTRIBS, &max_vertex_attributes);
  for (GLint location = 0; location < max_vertex_attributes; ++location) {
    glDisableVertexAttribArray(static_cast<GLuint>(location));
  }

  GlesVertexFetch vertex_fetch(*register_file_, *memory_);
  if (active_vertex_shader_->vertex_fetch_attributes_supported()) {
    std::vector<GlesVertexAttributeLocation> locations;
    for (const auto& binding : active_vertex_shader_->vertex_bindings()) {
      for (const auto& attribute : binding.attributes) {
        if (locations.size() >= 16 || attribute.fetch_instr.instruction_index == UINT32_MAX) {
          REXGPU_ERROR("GLES: invalid Xenos fetch-to-input location map");
          clear_draw_cache();
          return false;
        }
        locations.push_back({attribute.fetch_instr.instruction_index,
                             static_cast<GLuint>(locations.size())});
      }
    }
    for (const auto& binding : active_vertex_shader_->vertex_bindings()) {
      GlesVertexBinding uploaded;
      std::string vertex_error;
      if (!vertex_fetch.Upload(binding, locations, min_vertex, vertex_count, uploaded,
                               vertex_error) ||
          !vertex_fetch.Bind(uploaded, vertex_error)) {
        REXGPU_ERROR("GLES: Xenos vertex attribute staging/binding failed: {}", vertex_error);
        clear_draw_cache();
        return false;
      }
    }
  }

  GLint previous_element_buffer = 0;
  glGetIntegerv(GL_ELEMENT_ARRAY_BUFFER_BINDING, &previous_element_buffer);
  if (indexed) {
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, index_buffer_object_);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(index_bytes), index_data,
                 GL_STREAM_DRAW);
  } else {
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
  }

  const GLboolean restart_was_enabled = glIsEnabled(GL_PRIMITIVE_RESTART_FIXED_INDEX);
  if (result.host_primitive_reset_enabled) {
    glEnable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
  } else {
    glDisable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
  }

  GLenum gl_error = glGetError();
  if (gl_error == GL_NO_ERROR) {
    if (indexed) {
      glDrawElements(primitive_mode, static_cast<GLsizei>(result.host_draw_vertex_count),
                     index_type, nullptr);
    } else {
      glDrawArrays(primitive_mode, 0, static_cast<GLsizei>(result.host_draw_vertex_count));
    }
    gl_error = glGetError();
  }

  glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLuint>(previous_element_buffer));
  if (restart_was_enabled) {
    glEnable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
  } else {
    glDisable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
  }
  clear_draw_cache();

  if (gl_error != GL_NO_ERROR) {
    REXGPU_ERROR("GLES: Xenos draw submission failed (GL error 0x{:04X})", gl_error);
    return false;
  }
  REXGPU_INFO("GLES: submitted Xenos draw through IssueDraw (mode {}, {} vertices, {} index bytes)",
              uint32_t(primitive_mode), result.host_draw_vertex_count, index_bytes);
  return true;
}

bool GlesCommandProcessor::IssueCopy() {
  REXGPU_ERROR("GLES: copy rejected; render-target and resolve paths are not yet integrated");
  return false;
}

}  // namespace rex::graphics::gles
