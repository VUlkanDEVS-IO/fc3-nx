#include <rex/graphics/gles/command_processor.h>

#include <rex/graphics/gles/graphics_system.h>
#include <rex/logging.h>
#include "egl_provider.h"

namespace rex::graphics::gles {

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
  (void)shader_type;
  (void)guest_address;
  (void)host_address;
  (void)dword_count;
  REXGPU_ERROR("GLES: Xenos shader creation requested before the GLES shader pipeline is wired");
  return nullptr;
}

bool GlesCommandProcessor::IssueDraw(xenos::PrimitiveType prim_type, uint32_t index_count,
                                     IndexBufferInfo* index_buffer_info,
                                     bool major_mode_explicit) {
  (void)prim_type;
  (void)index_count;
  (void)index_buffer_info;
  (void)major_mode_explicit;
  REXGPU_ERROR("GLES: draw rejected; Xenos vertex/index translation and draw submission are "
               "not yet integrated");
  return false;
}

bool GlesCommandProcessor::IssueCopy() {
  REXGPU_ERROR("GLES: copy rejected; render-target and resolve paths are not yet integrated");
  return false;
}

}  // namespace rex::graphics::gles
