#pragma once
#include <stdint.h>
#include <string>

#include "imgui.h"

// Renders dd with the official imgui_impl_dx11 backend into BGRA8 pixels (w x h, tightly packed),
// cleared to `clear` (IM_COL32). warp: Microsoft's software D3D11 device instead of the GPU.
// The draw data's textures must currently belong to another renderer backend (they are lent).
// Timing (optional): the frame is rendered `reps` more times after a warm-up (textures uploaded once, outside).
// device_ms: GPU execution of clear + draws (timestamp queries; the device's own clock); wall_ms: from the CPU
// issuing the clear until the device has finished (the backend's vertex upload and draw calls included).
struct D3D11RefTiming { int reps = 0; double device_ms = 0, wall_ms = 0; };
bool d3d11_reference_render(ImDrawData* dd, uint32_t* out, int w, int h, ImU32 clear, bool warp, std::string* error = nullptr, D3D11RefTiming* timing = nullptr);
// Releases the devices kept between d3d11_reference_render calls.
void d3d11_reference_shutdown();
