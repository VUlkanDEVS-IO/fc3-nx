#pragma once

#include <memory>
#include <string>

#include <rex/graphics/command_processor.h>
#include <rex/graphics/graphics_system.h>

namespace rex::graphics::gles {

class GlesGraphicsSystem final : public GraphicsSystem {
 public:
  GlesGraphicsSystem() = default;
  ~GlesGraphicsSystem() override;

  static bool IsAvailable() { return true; }
  std::string name() const override { return "OpenGL ES 3.2"; }

 protected:
  void CreateProvider(bool with_presentation) override;

 private:
  std::unique_ptr<CommandProcessor> CreateCommandProcessor() override;
};

}  // namespace rex::graphics::gles
