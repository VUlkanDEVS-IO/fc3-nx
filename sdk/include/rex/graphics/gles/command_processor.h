#pragma once

#include <rex/graphics/command_processor.h>

namespace rex::graphics::gles {

// First runtime integration slice: owns the worker-thread GLES context and
// accepts the generic packet/register machinery from CommandProcessor.
// Xenos shader execution, draw submission, copies and swaps remain explicitly
// unsupported until their GLES implementations are connected.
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
};

}  // namespace rex::graphics::gles
