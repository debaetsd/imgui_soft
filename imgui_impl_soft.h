// DISCLAIMER: AI-generated code ("AI slop"). Every line of this backend was written by an AI model
// (Anthropic's Claude) under human direction, not written or line-by-line reviewed by a human.
// It is tested against the official D3D11 backend, but read it before you trust it.
//
// dear imgui: software renderer backend (CPU, AVX2), a drop-in for any renderer backend.
//
// Renders ImDrawData into a 32-bit pixel buffer you own; presenting it (GDI, a texture upload,
// a framebuffer device...) is up to you. Supports:
//   - ImGuiBackendFlags_RendererHasVtxOffset, ImGuiBackendFlags_RendererHasTextures (1.92+)
//   - textures: the font atlas (Alpha8 or RGBA32) and your own RGBA images
//     (ImGui_ImplSoft_CreateTexture), bilinear, clamp to edge
//   - draw callbacks, run per screen tile (see ImGui_ImplSoft_GetCallbackTile)
//
// How it works (see the top of imgui_impl_soft.cpp): the frame is split into screen tiles that
// are drawn one at a time in a cache-resident buffer and written to the target once. Primitives
// are classified (ImGui's quads become rectangles, glyph copies and line spans; the rest are
// triangles), binned per tile in parallel, then tiles are drawn in parallel. Pixel coverage
// follows the D3D rules (pixel centres, top-left fill rule), blending matches the usual
// SrcAlpha/InvSrcAlpha (colour) + One/InvSrcAlpha (alpha) setup of the GPU backends.
//
// Threading and memory are yours to configure through ImGuiSoftHooks. Without hooks it renders on
// every hardware thread with its own small thread pool, and allocates with the C runtime.
//
// This header and imgui_impl_soft.cpp are all you need (C++17, x86-64 with AVX2).

#pragma once
#include "imgui.h"
#include <stddef.h>
#include <stdint.h>

struct ImGuiSoftHooks
{
    // Memory. Both null: _aligned_malloc/_aligned_free (or aligned_alloc/free). Align is <= 64.
    void* (*Alloc)(size_t size, size_t align, void* user) = nullptr;
    void  (*Free)(void* ptr, void* user) = nullptr;
    // Threads rendering, the calling thread included. 0: one per hardware thread. 1: everything
    // runs on the calling thread.
    int   ThreadCount = 0;
    // Your own threads (a job system). Run fn(ctx, index, thread) for every index in [0, count)
    // and return when all have finished. `thread` identifies the thread running the call:
    // 0 <= thread < ThreadCount, never used by two calls at the same time. Null: the built-in pool
    // (ThreadCount - 1 workers, started by Init and stopped by Shutdown).
    void  (*ParallelFor)(int count, void (*fn)(void* ctx, int index, int thread), void* ctx, void* user) = nullptr;
    // Optional, with ParallelFor: called by ImGui_ImplSoft_NewFrame(), so your workers can wake up
    // while the application builds the frame, and are spinning by the time rendering starts.
    void  (*Prepare)(void* user) = nullptr;
    // Built-in pool: how long workers spin after a job, and after ImGui_ImplSoft_NewFrame(), before
    // they sleep. Covers the gap between the frame's jobs; lower it to burn less CPU while idle.
    float SpinMs = 2.0f;
    void* User = nullptr;
};

enum ImGuiSoftFormat
{
    ImGuiSoftFormat_BGRA8,   // bytes B, G, R, A (0xAARRGGBB as uint32 on little endian: Windows DIBs, most framebuffers)
    ImGuiSoftFormat_RGBA8,   // bytes R, G, B, A
};

struct ImGuiSoftTarget
{
    void*           Pixels = nullptr;
    int             Width = 0, Height = 0;
    int             Stride = 0;              // bytes per row; 0 = Width * 4
    ImGuiSoftFormat Format = ImGuiSoftFormat_BGRA8;
    bool            Clear = true;            // fill with ClearColor first (free: done in the tile)
    ImU32           ClearColor = IM_COL32(0, 0, 0, 255);   // IM_COL32 (R, G, B, A)
    bool            OwnedPixels = false;     // set by ImGui_ImplSoft_CreateTarget: Pixels is the backend's
};

// Allocates Pixels for a width x height target the fast way: 64-byte aligned, Stride rounded up to
// a multiple of 64 bytes, so every row starts on a cache line (streaming stores, no partial lines)
// whatever the width. Present with that Stride: as the row pitch of a texture upload, or for GDI
// a DIB Stride / 4 pixels wide of which you blit Width columns. Called again (on a resize), it
// keeps the pixels if the size is unchanged and reallocates otherwise; contents are undefined
// until the next render. Uses the Alloc hook: call after Init, and DestroyTarget before Shutdown.
IMGUI_IMPL_API bool ImGui_ImplSoft_CreateTarget(ImGuiSoftTarget* target, int width, int height, ImGuiSoftFormat format = ImGuiSoftFormat_BGRA8);
IMGUI_IMPL_API void ImGui_ImplSoft_DestroyTarget(ImGuiSoftTarget* target);   // frees Pixels if CreateTarget made them

// Statistics of the last ImGui_ImplSoft_RenderDrawData call.
struct ImGuiSoftStats
{
    int    Triangles;          // input triangles
    int    Rects, Tris;        // primitives after classification (a rect replaces two triangles)
    int    Polys;              // convex polygons (each replaces a triangle fan)
    int    BinEntries;         // primitive references over all tiles
    int    Tiles, EmptyTiles;
    int    SplitTiles, Bands;        // heavy tiles rastered in row bands by several threads
    double SetupMs, RasterMs, TotalMs;
};

IMGUI_IMPL_API bool  ImGui_ImplSoft_Init(const ImGuiSoftHooks* hooks = nullptr);
IMGUI_IMPL_API void  ImGui_ImplSoft_Shutdown();
IMGUI_IMPL_API void  ImGui_ImplSoft_NewFrame();
IMGUI_IMPL_API void  ImGui_ImplSoft_RenderDrawData(ImDrawData* draw_data, const ImGuiSoftTarget& target);
IMGUI_IMPL_API const ImGuiSoftStats& ImGui_ImplSoft_GetStats();

// Your own images, for ImGui::Image(). Pixels are copied (RGBA8, straight alpha, stride in bytes).
IMGUI_IMPL_API ImTextureID ImGui_ImplSoft_CreateTexture(const void* rgba, int width, int height, int stride = 0);
IMGUI_IMPL_API void        ImGui_ImplSoft_DestroyTexture(ImTextureID tex);

// Draw callbacks (ImDrawList::AddCallback) are called once per screen tile their clip rectangle
// touches, in draw order within the tile, possibly at the same time on several threads. Inside
// the callback this returns the tile being drawn: draw into Pixels (always BGRA8 here, converted
// on output) within [ClipX0, ClipX1) x [ClipY0, ClipY1), in target pixel coordinates.
struct ImGuiSoftTile
{
    uint32_t* Pixels;            // pixel (X, Y) of the target is Pixels[(Y - Y0) * Stride + (X - X0)]
    int       Stride;            // in pixels
    int       X0, Y0, X1, Y1;    // the tile, in target pixels
    int       ClipX0, ClipY0, ClipX1, ClipY1;   // the command's clip rectangle within the tile
};
IMGUI_IMPL_API const ImGuiSoftTile* ImGui_ImplSoft_GetCallbackTile();

// Debug/benchmark switches (all fast paths on by default).
enum ImGuiSoftDebugFlags_
{
    ImGuiSoftDebugFlags_None          = 0,
    ImGuiSoftDebugFlags_NoRects       = 1 << 0,   // draw quads and fans as triangles
    ImGuiSoftDebugFlags_NoOcclusion   = 1 << 1,   // no tile occlusion culling by opaque rectangles
    ImGuiSoftDebugFlags_NoStreamStore = 1 << 2,   // ordinary stores to the target
    ImGuiSoftDebugFlags_SingleThread  = 1 << 3,   // render on the calling thread only, set up as with ThreadCount 1
    ImGuiSoftDebugFlags_NoUniform     = 1 << 4,   // no uniform-tile shortcut (clear and full-tile fills drawn per pixel)
    ImGuiSoftDebugFlags_NoStrips      = 1 << 5,   // anti-aliased line/fringe quads drawn as triangles
    ImGuiSoftDebugFlags_SplitTiles    = 1 << 6,   // raster every tile in bands of 8 rows (as heavy tiles are)
    ImGuiSoftDebugFlags_GridOffset    = 1 << 7,   // tile columns offset by 40 pixels (as for targets not 64-byte aligned; uses the edge buffer)
    ImGuiSoftDebugFlags_NoGridAlign   = 1 << 8,   // tile columns start at multiples of 128 pixels even when the target's lines do not
    ImGuiSoftDebugFlags_NoEdgeBuffer  = 1 << 9,   // tile rows not on cache lines: ordinary stores instead of the edge buffer
};
IMGUI_IMPL_API void ImGui_ImplSoft_SetDebugFlags(int flags);

// Introspection, for tools: reads what the last ImGui_ImplSoft_RenderDrawData left behind (its bins
// stay until the next render), after it has returned. Rendering does no extra work for it; the
// cost is in these calls. Valid until the next render or Shutdown.
struct ImGuiSoftFrameInfo
{
    int    TilesX, TilesY, TileSize;
    int    GridOffset;           // tile columns start this many pixels left of multiples of TileSize
    int    Threads, Chunks;      // setup chunks (equal shares of the triangles)
    int    Commands;             // draw commands
    int    RasterItems;          // tiles and bands given to the threads
    bool   StreamStores;         // tile rows start on cache lines: streamed to the target
    bool   EdgeBuffer;           // they do not: partial lines go through the edge buffer
    size_t ArenaBytes, BinBytes; // primitives and bin blocks in use
};
struct ImGuiSoftTileInfo
{
    int      X0, Y0, X1, Y1;     // in target pixels
    int      Entries;            // bin entries drawn (from FirstChunk on)
    int      Rects, Polys, Tris, Callbacks;
    int      Covering;           // entries whose primitive covers the whole tile
    int      FirstChunk;         // chunks before it are skipped: an opaque primitive covers the tile
    int      Chunks;             // chunks with entries here (from FirstChunk on)
    uint32_t Cost;               // the scheduler's work estimate (~4 cycles per unit)
    int      Bands;              // > 0: heavy tile, rastered as this many row bands by several threads
};
IMGUI_IMPL_API bool ImGui_ImplSoft_GetFrameInfo(ImGuiSoftFrameInfo* out);
IMGUI_IMPL_API int  ImGui_ImplSoft_GetTileInfo(ImGuiSoftTileInfo* out, int max_tiles);   // returns the tile count

