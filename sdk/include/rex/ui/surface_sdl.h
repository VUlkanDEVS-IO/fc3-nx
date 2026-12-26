#pragma once

#include <cstdint>

#include <rex/ui/surface.h>

struct SDL_Window;

namespace rex::ui {

// Borrowed SDL3 window handle for APIs that create their presentation surface
// from SDL's window (notably SDL_GL/EGL). The owning WindowSDL must outlive it.
// This is a borrowed handle: the surface never destroys the SDL window.
class SDLWindowSurface final : public Surface {
 public:
  explicit SDLWindowSurface(SDL_Window* window) : window_(window) {}

  TypeIndex GetType() const override { return kTypeIndex_SDLWindow; }
  SDL_Window* window() const { return window_; }

 protected:
  bool GetSizeImpl(uint32_t& width_out, uint32_t& height_out) const override;

 private:
  SDL_Window* window_;
};

}  // namespace rex::ui
