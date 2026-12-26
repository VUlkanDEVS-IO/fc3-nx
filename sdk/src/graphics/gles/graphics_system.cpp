#include <rex/graphics/gles/graphics_system.h>

#include <rex/graphics/gles/command_processor.h>
#include <rex/logging.h>
#include "egl_provider.h"

namespace rex::graphics::gles {

GlesGraphicsSystem::~GlesGraphicsSystem() = default;

void GlesGraphicsSystem::CreateProvider(bool with_presentation) {
  provider_ = ui::gles::GlesEglProvider::Create(with_presentation);
  if (!provider_) {
    REXGPU_ERROR("GLES: unable to create {} provider; presentation is not implemented",
                 with_presentation ? "presentation" : "headless");
  }
}

std::unique_ptr<CommandProcessor> GlesGraphicsSystem::CreateCommandProcessor() {
  if (!provider_) {
    REXGPU_ERROR("GLES: command processor requested without a graphics provider");
    return nullptr;
  }
  return std::make_unique<GlesCommandProcessor>(this, kernel_state_);
}

}  // namespace rex::graphics::gles
