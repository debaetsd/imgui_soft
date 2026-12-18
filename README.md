# imgui_soft

> **Disclaimer: this is AI-generated code ("AI slop").** The backend, the tools and most of this README were written
> by an AI model (Anthropic's Claude) under my direction; I did not write or review the code line by line. It is
> tested against the official D3D11 backend, but read it before you trust it.

A CPU rendering backend for [Dear ImGui](https://github.com/ocornut/imgui). It is a drop-in replacement for the
GPU renderer backends and rasterizes `ImDrawData` into a 32-bit pixel buffer you own.

The goal was to see how fast a software rasterizer for ImGui can get. The demo with nine windows open renders at
2560x1440 in under 0.5 ms on an 8-core CPU, and every frame of ImGui's test suite stays under 1 ms. Output matches
the official D3D11 backend to within 2/255 per channel.

- **Two files:** `imgui_impl_soft.h` and `imgui_impl_soft.cpp`. No other dependencies than Dear ImGui and the C++17
  standard library. Its thread pool is built in.
- **Full renderer backend:** Dear ImGui 1.92's texture protocol (`ImGuiBackendFlags_RendererHasTextures`, the
  font atlas updated incrementally), `RendererHasVtxOffset`, clip rectangles, your own images for `ImGui::Image`,
  and `ImDrawCallback` (run per screen tile, with access to the tile's pixels).
- **Hooks** for memory allocation and threading (use your own job system, or the built-in pool).
- **Deterministic:** the same draw data gives the same pixels on any thread count.
- **Pixel rules as on a GPU:** D3D11 rasterization rules (8 subpixel bits, pixel centres, top-left fill rule),
  bilinear filtering with 8-bit weights, the usual `SrcAlpha / InvSrcAlpha` blending.

Requirements: x86-64 with AVX2 (Intel Haswell / AMD Zen or later), C++17, Dear ImGui 1.92 or later. Developed and
tested with MSVC on Windows; the backend itself has no Windows dependencies, but other compilers and platforms have not
been tested yet.

## Using it

Add `imgui_impl_soft.cpp` to your build (compile it with AVX2 enabled: `/arch:AVX2` on MSVC, `-mavx2 -mfma` or
`-march=x86-64-v3` on GCC/Clang). Then, with your usual platform backend:

```cpp
#include "imgui_impl_soft.h"

ImGui_ImplSoft_Init();                     // one thread per hardware thread, built-in pool
ImGuiSoftTarget target;
target.ClearColor = IM_COL32(30, 30, 30, 255);

// every frame
ImGui_ImplSoft_CreateTarget(&target, width, height);   // allocates on first use and on resize
ImGui_ImplSoft_NewFrame();                 // wakes the render threads while you build the UI
ImGui_ImplWin32_NewFrame();                // (or your platform backend)
ImGui::NewFrame();
// ... your UI ...
ImGui::Render();

ImGui_ImplSoft_RenderDrawData(ImGui::GetDrawData(), target);
// ... present target.Pixels (rows target.Stride bytes apart): a GDI blit, a texture upload ...

ImGui_ImplSoft_DestroyTarget(&target);
ImGui_ImplSoft_Shutdown();
```

`ImGui_ImplSoft_CreateTarget` aligns the pixels to 64 bytes and pads each row to a multiple of 64 bytes, so every
row starts on a cache line whatever the width: a width that is not a multiple of 16 pixels is otherwise up to ~15 %
slower. Present with `Stride` (the row pitch of a texture upload; for GDI a DIB `Stride / 4` pixels wide of which you
blit `Width` columns). Rendering into your own buffer works too: set `Pixels`, `Width`, `Height` and `Stride` (bytes
per row, 0 = `Width * 4`), and `Format` (`ImGuiSoftFormat_BGRA8` or `RGBA8`).

Threading and memory are set at `Init`:

```cpp
ImGuiSoftHooks hooks;
hooks.ThreadCount = 4;                     // 0 (default): all hardware threads; 1: the calling thread only
hooks.SpinMs = 2.0f;                       // built-in pool: how long workers spin before they sleep
// or your own job system:
hooks.ParallelFor = [](int count, void (*fn)(void*, int, int), void* ctx, void* user) { /* fn(ctx, i, thread) for all i */ };
hooks.Prepare = [](void* user) { /* optional: wake your workers, called from NewFrame */ };
// and your allocator (alignment up to 64):
hooks.Alloc = [](size_t size, size_t align, void* user) -> void* { return my_aligned_alloc(size, align); };
hooks.Free = [](void* ptr, void* user) { my_aligned_free(ptr); };
ImGui_ImplSoft_Init(&hooks);
```

The backend allocates nothing per frame once it has seen a frame of a given size. `ImGui_ImplSoft_CreateTexture`
makes RGBA images for `ImGui::Image`; `ImGui_ImplSoft_GetStats` returns timings and counts of the last frame;
`ImGui_ImplSoft_GetFrameInfo` / `GetTileInfo` expose the binning of the last frame for tools (read after the render,
at no cost to it). See the header for the details.

## Validation

The reference is the official `imgui_impl_dx11` backend rendering the same draw data, on the GPU and on WARP. Two
images are compared pixel by pixel, and for each pixel the largest difference in any of its 8-bit channels (R, G, B, A:
0-255) is taken. "Within 2" means no channel of any pixel is off by more than 2 out of 255, invisible to the eye; the
differences come from rounding (edge pixels, blending, texture filtering), not from anything drawn differently.

- 10 benchmark scene setups: within 2 of the GPU and 4 of WARP; 0.001-1.4 % of pixels differ at all (4 % in
  the curve-heavy `shapes` scene, nearly all by 1). WARP and the GPU are up to 4 apart from each other.
- The 3863-frame corpus recorded from [Dear ImGui Test Engine](https://github.com/ocornut/imgui_test_engine)'s suite:
  every frame within 2 of the GPU (3787 frames within 1), within 4 of WARP.
- An edge test probes vertex snapping and the top-left fill rule against both: all positions match.
- The internal variants (one thread, every fast path disabled, tile bands, offset grids) are bit-identical to the
  default.

## Building the example and the tools

Windows, Visual Studio 2022 or later (with the C++ workload, CMake and Ninja):

```powershell
git clone --recursive https://github.com/debaetsd/imgui_soft.git
cd imgui_soft
./scripts/build.ps1
./build/release/bin/imgui_soft_play.exe
```

`git submodule update --init` fetches Dear ImGui if you cloned without `--recursive`. Outputs in `build/release/bin/`:

- **`imgui_soft_play`**: the Dear ImGui demo window on the Win32 backend, drawn by imgui_impl_soft, with a stats
  window (F1): render times, binning counts, debug switches, thread count and tile overlays (bin entries, cost,
  covering primitives...). Options: `--threads N`, `--size WxH`, `--overlay N`, `--grid`.
- **`imgui_soft_demo`**: benchmark and validation. `--bench [frames]` prints timings; `--check [dir]` compares with
  D3D11 (GPU and WARP) and writes diff images; `--scene NAME`, `--threads N`, `--size WxH`, `--flags N`;
  `--edge-test` checks the fill rules; `--replay DIR` compares (or with `--bench`, times) recorded frames.
- **`imgui_soft_corpus`** (`./scripts/build.ps1 -Corpus`): runs Dear ImGui Test Engine's suite headless and records
  the draw data of every Nth frame (`--out DIR --every N --filter SPEC`) for `--replay`.

`scripts/bench_all.ps1`, `check_all.ps1` and `replay_all.ps1` run them over every scene setup or the whole corpus.

## License

Do whatever you want with it: [MIT No Attribution](LICENSE) (MIT-0). Use, copy, change, sell or ship it,
no credit or copyright notice required, no warranty given. Dear ImGui itself is MIT licensed (its notice must be
kept). Dear ImGui Test Engine, used only by the corpus tool and not part of the backend, has its own license: see
[its license file](https://github.com/ocornut/imgui_test_engine/blob/main/imgui_test_engine/LICENSE.txt).
