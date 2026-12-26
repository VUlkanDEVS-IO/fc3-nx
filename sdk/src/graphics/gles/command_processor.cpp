#include <rex/graphics/gles/command_processor.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <GLES3/gl32.h>

#include <rex/graphics/gles/graphics_system.h>
#include <rex/graphics/primitive_processor.h>
#include <rex/graphics/shared_memory.h>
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

uint32_t QueryGlesLimit(GLenum name) {
  GLint value = 0;
  glGetIntegerv(name, &value);
  return value > 0 ? static_cast<uint32_t>(value) : 0;
}

void QueryGlesShaderLimits(GlesShaderLimits& limits, uint32_t& max_storage_buffer_range) {
  limits = {};
  limits.uniform_buffer_bindings = QueryGlesLimit(GL_MAX_UNIFORM_BUFFER_BINDINGS);
  limits.storage_buffer_bindings = QueryGlesLimit(GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS);
  limits.vertex_storage_buffer_bindings = QueryGlesLimit(GL_MAX_VERTEX_SHADER_STORAGE_BLOCKS);
  limits.fragment_storage_buffer_bindings = QueryGlesLimit(GL_MAX_FRAGMENT_SHADER_STORAGE_BLOCKS);
  limits.texture_units = QueryGlesLimit(GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS);
  limits.vertex_texture_units = QueryGlesLimit(GL_MAX_VERTEX_TEXTURE_IMAGE_UNITS);
  limits.fragment_texture_units = QueryGlesLimit(GL_MAX_TEXTURE_IMAGE_UNITS);
  limits.image_units = QueryGlesLimit(GL_MAX_IMAGE_UNITS);
  limits.vertex_image_units = QueryGlesLimit(GL_MAX_VERTEX_IMAGE_UNIFORMS);
  limits.fragment_image_units = QueryGlesLimit(GL_MAX_FRAGMENT_IMAGE_UNIFORMS);
  limits.fixup_clipspace = true;
  limits.flip_vert_y = false;

  GLint64 max_storage_size = 0;
  glGetInteger64v(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, &max_storage_size);
  if (max_storage_size > 0) {
    max_storage_buffer_range = static_cast<uint32_t>(
        std::min<GLint64>(max_storage_size, static_cast<GLint64>(UINT32_MAX)));
  }

  GLint extension_count = 0;
  glGetIntegerv(GL_NUM_EXTENSIONS, &extension_count);
  limits.supported_extensions.reserve(static_cast<size_t>(std::max(extension_count, 0)));
  for (GLint i = 0; i < extension_count; ++i) {
    const auto* extension = glGetStringi(GL_EXTENSIONS, static_cast<GLuint>(i));
    if (extension) {
      limits.supported_extensions.emplace_back(reinterpret_cast<const char*>(extension));
    }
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
    buffer.storage.resize(buffer.data_size +
                          (coalign_for_simd ? XE_GPU_PRIMITIVE_PROCESSOR_SIMD_SIZE : 0));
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

  QueryGlesShaderLimits(shader_limits_, max_storage_buffer_range_);
  REXGPU_INFO("GLES: command worker acquired EGL context ({}; {}), UBO {} SSBO {} texture {} image {}",
              provider->gl_version(), provider->renderer(), shader_limits_.uniform_buffer_bindings,
              shader_limits_.storage_buffer_bindings, shader_limits_.texture_units,
              shader_limits_.image_units);
  return true;
}

void GlesCommandProcessor::ShutdownContext() {
  // GL objects are owned by the command worker and must be destroyed while its
  // context is current. The CPU-side ucode cache contains no GL resources.
  glUseProgram(0);
  shader_program_cache_.Clear();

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
      return cached->second.get();
    }
    REXGPU_ERROR("GLES: Xenos shader cache hash collision at guest address 0x{:08X}",
                 guest_address);
    return nullptr;
  }

  auto created = std::make_unique<SpirvShader>(shader_type, hash, host_address, dword_count);
  string::StringBuffer disassembly;
  created->AnalyzeUcode(disassembly);
  if (!created->is_ucode_analyzed()) {
    REXGPU_ERROR("GLES: Xenos shader analysis failed at guest address 0x{:08X}", guest_address);
    return nullptr;
  }

  Shader* shader = created.get();
  shader_cache_.emplace(hash, std::move(created));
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

  PrimitiveProcessor::ProcessingResult result{};
  if (!primitive_processor_->Process(result)) {
    primitive_processor_->ClearCurrentDraw();
    REXGPU_ERROR("GLES: Xenos primitive/index normalization failed");
    return false;
  }

  auto clear_draw_cache = [this]() { primitive_processor_->ClearCurrentDraw(); };
  if (result.host_vertex_shader_type != Shader::HostVertexShaderType::kVertex) {
    REXGPU_ERROR("GLES: primitive requires an unimplemented Xenos vertex-shader variant {}",
                 uint32_t(result.host_vertex_shader_type));
    clear_draw_cache();
    return false;
  }

  if (!active_vertex_shader_ || !active_pixel_shader_ ||
      active_vertex_shader_->type() != xenos::ShaderType::kVertex ||
      active_pixel_shader_->type() != xenos::ShaderType::kPixel) {
    REXGPU_ERROR("GLES: draw has no valid active Xenos vertex/pixel shader pair");
    clear_draw_cache();
    return false;
  }

  const auto& program_control = register_file_->Get<reg::SQ_PROGRAM_CNTL>();
  SpirvShaderTranslator::Features features(false);
  // GLES 3.2 supports GL_UNSIGNED_INT element indices. Do not make the Xenos
  // translator synthesize vertex-index loads for a restriction that GLES does
  // not have. Respect the actual SSBO block-size limit reported by the driver.
  features.full_draw_index_uint32 = true;
  features.max_storage_buffer_range = max_storage_buffer_range_;
  SpirvShaderTranslator xenos_translator(features, false, false, false);

  const uint32_t vertex_dynamic_registers =
      active_vertex_shader_->GetDynamicAddressableRegisterCount(program_control.vs_num_reg);
  const uint32_t pixel_dynamic_registers =
      active_pixel_shader_->GetDynamicAddressableRegisterCount(program_control.ps_num_reg);
  const uint64_t vertex_modification =
      xenos_translator.GetDefaultVertexShaderModification(vertex_dynamic_registers);
  const uint64_t pixel_modification =
      xenos_translator.GetDefaultPixelShaderModification(pixel_dynamic_registers);
  auto* vertex_translation = active_vertex_shader_->GetOrCreateTranslation(vertex_modification);
  auto* pixel_translation = active_pixel_shader_->GetOrCreateTranslation(pixel_modification);
  if (!vertex_translation || !pixel_translation) {
    REXGPU_ERROR("GLES: failed to allocate per-draw Xenos shader translation variants");
    clear_draw_cache();
    return false;
  }

  const GlesProgramKey program_key{active_vertex_shader_->ucode_data_hash(), vertex_modification,
                                   active_pixel_shader_->ucode_data_hash(), pixel_modification};
  GlesXenosProgram xenos_program;
  auto cached_program = xenos_program_cache_.find(program_key);
  if (cached_program != xenos_program_cache_.end()) {
    xenos_program = cached_program->second;
  } else {
    std::string shader_diagnostic;
    if (!shader_pipeline_.TranslateAnalyzedAndLink(
            xenos_translator, *vertex_translation, *pixel_translation, shader_limits_,
            shader_program_cache_, xenos_program, shader_diagnostic)) {
      REXGPU_ERROR("GLES: Xenos vertex/pixel program translation or link failed: {}",
                   shader_diagnostic);
      clear_draw_cache();
      return false;
    }
    xenos_program_cache_.emplace(program_key, xenos_program);
  }
  glUseProgram(xenos_program.handle);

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

  size_t index_bytes = 0;
  if (result.index_buffer_type != PrimitiveProcessor::ProcessedIndexBufferType::kNone) {
    const size_t index_size = result.host_index_format == xenos::IndexFormat::kInt16
                                  ? sizeof(uint16_t)
                                  : sizeof(uint32_t);
    index_bytes = size_t(result.host_draw_vertex_count) * index_size;
  }
  const void* index_data = nullptr;
  std::vector<uint8_t> guest_index_staging;

  switch (result.index_buffer_type) {
    case PrimitiveProcessor::ProcessedIndexBufferType::kNone:
      break;
    case PrimitiveProcessor::ProcessedIndexBufferType::kGuestDMA: {
      if (!index_memory_->RequestRange(result.guest_index_base, static_cast<uint32_t>(index_bytes))) {
        REXGPU_ERROR("GLES: failed to validate guest index range 0x{:08X} ({} bytes)",
                     result.guest_index_base, index_bytes);
        clear_draw_cache();
        return false;
      }
      guest_index_staging.resize(index_bytes);
      if (result.host_index_format == xenos::IndexFormat::kInt16) {
        const auto* source =
            memory_->TranslatePhysical<const uint16_t*>(result.guest_index_base);
        if (!source) {
          clear_draw_cache();
          return false;
        }
        auto* destination = reinterpret_cast<uint16_t*>(guest_index_staging.data());
        for (uint32_t i = 0; i < result.host_draw_vertex_count; ++i) {
          destination[i] = xenos::GpuSwap(source[i], result.host_shader_index_endian);
        }
      } else {
        const auto* source =
            memory_->TranslatePhysical<const uint32_t*>(result.guest_index_base);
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

  glBindVertexArray(vertex_array_object_);
  if (index_data) {
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, index_buffer_object_);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(index_bytes), index_data,
                 GL_STREAM_DRAW);
  } else {
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
  }

  if (result.host_primitive_reset_enabled) {
    glEnable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
  } else {
    glDisable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
  }

  const GLenum gl_error = glGetError();
  clear_draw_cache();
  if (gl_error != GL_NO_ERROR) {
    REXGPU_ERROR("GLES: failed to upload normalized Xenos indices (GL error 0x{:04X})",
                 gl_error);
    return false;
  }

  REXGPU_INFO("GLES: linked Xenos GLES program {} and normalized draw (mode {}, {} vertices, "
              "{} index bytes); submission awaits vertex-fetch, resource binding and framebuffer "
              "integration",
              xenos_program.handle, uint32_t(primitive_mode), result.host_draw_vertex_count,
              index_bytes);
  return false;
}

bool GlesCommandProcessor::IssueCopy() {
  REXGPU_ERROR("GLES: copy rejected; render-target and resolve paths are not yet integrated");
  return false;
}

}  // namespace rex::graphics::gles
