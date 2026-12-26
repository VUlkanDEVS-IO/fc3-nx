#pragma once

#include <memory>
#include <unordered_map>

#include <rex/graphics/command_processor.h>
#include <rex/graphics/pipeline/shader/spirv.h>

namespace rex::graphics::gles {

class GlesCommandProcessor final : public CommandProcessor {
 public:
  GlesCommandProcessor(GraphicsSystem* graphics_system, system::KernelState* kernel_state);
  ~GlesCommandProcessor() override = default;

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
  // Xenos microcode is translated by the existing ReXGlue SPIR-V translator,
  // then cross-compiled to GLSL ES 3.20 for the Mali GLES driver.
  std::unordered_map<uint64_t, std::unique_ptr<SpirvShader>> shader_cache_;
  std::unordered_map<const Shader*, uint32_t> gl_shader_objects_;
};

}  // namespace rex::graphics::gles
