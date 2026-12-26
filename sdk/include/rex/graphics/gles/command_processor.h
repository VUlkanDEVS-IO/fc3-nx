#pragma once

#include <memory>
#include <unordered_map>

#include <rex/graphics/command_processor.h>
#include <rex/graphics/pipeline/shader/spirv.h>

#include "xenos_shader_pipeline.h"

namespace rex::graphics::gles {

class GlesIndexMemoryTracker;
class GlesPrimitiveProcessor;

class GlesCommandProcessor final : public CommandProcessor {
 public:
  GlesCommandProcessor(GraphicsSystem* graphics_system, system::KernelState* kernel_state);
  ~GlesCommandProcessor() override;

 protected:
  bool SetupContext() override;
  void ShutdownContext() override;
  void IssueSwap(uint32_t frontbuffer_ptr, uint32_t frontbuffer_width,
                 uint32_t frontbuffer_height) override;
  Shader* LoadShader(xenos::ShaderType shader_type, uint32_t guest_address,
                     const uint32_t* host_address, uint32_t dword_count) override;
  bool IssueDraw(xenos::PrimitiveType prim_type, uint32_t index_count,
                 IndexBufferInfo* index_buffer_info, bool major_mode_explicit) override;
  bool IssueCopy() override;

 private:
  // Keep the analyzed guest microcode separate from host variants. The same
  // Xenos shader can require distinct SPIR-V modifications as SQ_PROGRAM_CNTL
  // changes its dynamically addressable register window.
  std::unordered_map<uint64_t, std::unique_ptr<SpirvShader>> shader_cache_;

  GlesShaderProgramCache shader_program_cache_;
  GlesXenosShaderPipeline shader_pipeline_;
  std::unordered_map<GlesProgramKey, GlesXenosProgram, GlesProgramKeyHash> xenos_program_cache_;
  GlesShaderLimits shader_limits_;
  uint32_t max_storage_buffer_range_ = 128u * 1024u * 1024u;

  // CPU-backed guest index tracking and the real Xenos primitive normalizer.
  // This is not exposed to GLES shaders as a shared-memory SSBO.
  std::unique_ptr<GlesIndexMemoryTracker> index_memory_;
  std::unique_ptr<GlesPrimitiveProcessor> primitive_processor_;
  uint32_t index_buffer_object_ = 0;
  uint32_t vertex_array_object_ = 0;
};

}  // namespace rex::graphics::gles
