// DISCLAIMER: AI-generated code ("AI slop"). Every line of this backend was written by an AI model
// (Anthropic's Claude) under human direction, not written or line-by-line reviewed by a human.
// It is tested against the official D3D11 backend, but read it before you trust it.
//
// dear imgui: software renderer backend. See imgui_impl_soft.h for the interface.
//
// Pipeline of ImGui_ImplSoft_RenderDrawData:
//  1. Prepass (calling thread): one entry per draw command with its clip rectangle and texture,
//     and a running triangle count, so the frame can be cut into equal chunks of triangles.
//  2. Setup + binning (parallel, one job per chunk). Each triangle pair is tested for being an
//     axis-aligned rectangle (ImGui's fills, glyphs, images and the textured anti-aliased line
//     segments of borders all are); those become one rectangle primitive with a mode chosen
//     once: opaque fill, translucent fill, 1:1 texel copy (glyphs), 1:1 copy with a constant
//     sub-texel offset, separable scaling, coverage per row (horizontal lines). Triangle fans
//     that form a convex polygon of one colour (ImGui's convex fills: rounded rectangles,
//     circles) become one polygon primitive. Everything else becomes a triangle with fixed-point
//     edge equations (vertices at 1/256 px as D3D11 hardware, top-left rule) and attribute
//     planes. Primitives are appended to the chunk's arena and their references to the chunk's
//     bin of every tile they touch. An opaque rectangle or polygon covering a whole tile empties
//     that tile's bin (and earlier chunks' bins are skipped for it).
//  3. Rasterization (parallel, one job per tile, dynamic): the tile is cleared in a per-thread
//     128x128 buffer (64 KB, stays in L2), every bin entry of every chunk is drawn in submission
//     order, and the tile is written to the target once with streaming stores. Empty tiles are
//     only filled; a tile that only gets full-tile fills is kept as one colour.
// Each pixel is written by one tile, primitives in order, so the output does not depend on the
// thread count or scheduling (deterministic).
//
// Blending works on 16-bit lanes: d += mulhrs(s - d, a15) with a15 = alpha in 0..32767, which is
// round(s * a + d * (1 - a)) to within rounding of a. The alpha channel blends with source 255
// (One/InvSrcAlpha). Bilinear filtering uses 8-bit weights, as GPUs do.

#include "imgui_impl_soft.h"
#include <stdint.h>
#include <limits.h>

#include <immintrin.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <new>
#include <thread>

#ifdef _MSC_VER
#include <malloc.h>
#define SOFT_INLINE __forceinline
#else
#define SOFT_INLINE inline __attribute__((always_inline))
#endif

namespace {

constexpr int kTileShift = 7;   // 128 x 128 (64 KB per thread, in L2): faster than 32, 64 and 256 (measured)
constexpr int kTile = 1 << kTileShift;   // tiles are kTile x kTile pixels
constexpr int kHRows = kTile / 2 + 2;     // texel rows of an image magnified >= 2x over kTile rows
constexpr float kGuard = 8192.0f;         // triangles reaching further outside the target are clipped first
constexpr uint32_t kNone = 0xFFFFFFFFu;

template <class T> SOFT_INLINE T min_(T a, T b) { return a < b ? a : b; }
template <class T> SOFT_INLINE T max_(T a, T b) { return a > b ? a : b; }
template <class T> SOFT_INLINE T clamp_(T v, T lo, T hi) { return v < lo ? lo : v > hi ? hi : v; }
// Inline replacements for lrintf/floorf, which MSVC calls as library functions.
SOFT_INLINE int iround(float v) { return _mm_cvtss_si32(_mm_set_ss(v)); }   // to nearest even (MXCSR default)
SOFT_INLINE float ffloor(float v) { const __m128 x = _mm_set_ss(v); return _mm_cvtss_f32(_mm_floor_ss(x, x)); }
SOFT_INLINE double dfloor(double v) { const __m128d x = _mm_set_sd(v); return _mm_cvtsd_f64(_mm_floor_sd(x, x)); }
SOFT_INLINE double dceil(double v) { const __m128d x = _mm_set_sd(v); return _mm_cvtsd_f64(_mm_ceil_sd(x, x)); }

//-------------------------------------------------------------------------------------------------
// Memory
//-------------------------------------------------------------------------------------------------

ImGuiSoftHooks g_hooks;

void* mem_alloc(size_t n, size_t align = 64)
{
    n = (n + align - 1) & ~(align - 1);
    if (n == 0) n = align;
    if (g_hooks.Alloc) return g_hooks.Alloc(n, align, g_hooks.User);
#ifdef _WIN32
    return _aligned_malloc(n, align);
#else
    return aligned_alloc(align, n);
#endif
}

void mem_free(void* p)
{
    if (!p) return;
    if (g_hooks.Free) { g_hooks.Free(p, g_hooks.User); return; }
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

// Growable POD array on our allocator.
template <class T> struct Vec
{
    T* data = nullptr;
    size_t size = 0, cap = 0;
    void reserve(size_t n)
    {
        if (n <= cap) return;
        size_t nc = max_(n, cap * 2);
        if (nc < 16) nc = 16;
        T* d = (T*)mem_alloc(nc * sizeof(T));
        if (size) memcpy((void*)d, (const void*)data, size * sizeof(T));
        mem_free(data);
        data = d;
        cap = nc;
    }
    void resize(size_t n) { reserve(n); size = n; }
    T& push() { if (size == cap) reserve(size + 1); return data[size++]; }
    void release() { mem_free(data); data = nullptr; size = cap = 0; }
    T& operator[](size_t i) { return data[i]; }
    const T& operator[](size_t i) const { return data[i]; }
};

//-------------------------------------------------------------------------------------------------
// Built-in thread pool (used when ImGuiSoftHooks::ParallelFor is null and ThreadCount != 1)
//-------------------------------------------------------------------------------------------------

// Workers spin for SpinMs after each job (and after ImGui_ImplSoft_NewFrame) before sleeping, so
// the back-to-back jobs of one frame never pay a wake-up. One job slot per generation parity: a
// worker that saw generation g pins slot g & 1 and only runs it if the slot still holds g; the
// submitter invalidates a slot and waits until no worker has it pinned before rewriting it, so a
// late worker can never mix two jobs' fields.
struct Pool
{
    struct alignas(64) Slot
    {
        std::atomic<uint32_t> gen{0};       // generation held (0: none)
        std::atomic<int> pins{0};
        void (*fn)(void*, int, int) = nullptr;
        void* ctx = nullptr;
        int n = 0;
        alignas(64) std::atomic<int> next{0};
        alignas(64) std::atomic<int> done{0};
    };
    Slot slots[2];
    alignas(64) std::atomic<uint32_t> gen{0};      // last published job
    alignas(64) std::atomic<uint32_t> signal{0};   // bumped on every job and prepare(); sleeping workers wait for it to change
    std::atomic<int> sleeping{0};
    std::atomic<bool> quit{false};
    std::mutex mutex;
    std::condition_variable cv;
    std::chrono::steady_clock::duration spin{};
    std::thread* workers = nullptr;   // threads - 1, on the allocation hook
    int threads = 1;

    void run(Slot& s, int thread)
    {
        // Count locally and publish once: one write to the shared `done` line per thread and job
        // instead of one per item (the submitter spins on that line).
        int count = 0;
        for (int i; (i = s.next.fetch_add(1, std::memory_order_relaxed)) < s.n; ++count) s.fn(s.ctx, i, thread);
        if (count) s.done.fetch_add(count, std::memory_order_release);
    }

    void worker(int thread)
    {
        uint32_t seen = gen.load();
        auto deadline = std::chrono::steady_clock::now() + spin;
        for (;;) {
            const uint32_t g = gen.load(std::memory_order_acquire);
            if (quit.load(std::memory_order_relaxed)) return;
            if (g != seen) {
                seen = g;
                Slot& s = slots[g & 1];
                s.pins.fetch_add(1);
                if (s.gen.load() == g) run(s, thread);
                s.pins.fetch_sub(1);
                deadline = std::chrono::steady_clock::now() + spin;
                continue;
            }
            if (std::chrono::steady_clock::now() < deadline) {
                for (int k = 0; k < 16; ++k) _mm_pause();
                continue;
            }
            // Sleep until the next job or prepare(). wake() bumps `signal` before it looks at
            // `sleeping`, and this thread counts itself in `sleeping` before it reads `signal`:
            // either wake() sees it and notifies under the mutex, or it sees the new signal.
            const uint32_t sig = signal.load();
            sleeping.fetch_add(1);
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv.wait(lock, [&] { return signal.load() != sig || gen.load() != seen || quit.load(); });
            }
            sleeping.fetch_sub(1);
            deadline = std::chrono::steady_clock::now() + spin;
        }
    }

    void wake()
    {
        signal.fetch_add(1);
        if (sleeping.load() > 0) {
            std::lock_guard<std::mutex> lock(mutex);
            cv.notify_all();
        }
    }

    void start(int n, double spin_ms)
    {
        threads = n;
        spin = std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double, std::milli>(spin_ms));
        workers = (std::thread*)mem_alloc(sizeof(std::thread) * (size_t)(threads - 1));
        for (int i = 1; i < threads; ++i) new (&workers[i - 1]) std::thread([this, i] { worker(i); });
    }

    void stop()
    {
        quit = true;
        gen.fetch_add(1);
        wake();
        for (int i = 1; i < threads; ++i) { workers[i - 1].join(); workers[i - 1].~thread(); }
        mem_free(workers);
        workers = nullptr;
    }

    void parallel_for(int n, void (*fn)(void*, int, int), void* ctx)
    {
        const uint32_t g = gen.load() + 1;
        Slot& s = slots[g & 1];
        s.gen.store(0);
        while (s.pins.load() != 0) _mm_pause();   // late workers of generation g - 2 leave
        s.fn = fn;
        s.ctx = ctx;
        s.n = n;
        s.next.store(0, std::memory_order_relaxed);
        s.done.store(0, std::memory_order_relaxed);
        s.gen.store(g);
        gen.store(g, std::memory_order_release);
        wake();
        run(s, 0);
        while (s.done.load(std::memory_order_acquire) < n) _mm_pause();
    }
};

Pool* g_pool = nullptr;

//-------------------------------------------------------------------------------------------------
// Textures
//-------------------------------------------------------------------------------------------------

// Our copy of a texture, with a border of clamped texels (1 left/top, 2 right/bottom) so bilinear
// taps never need clamping, and slack around it for 8-texel loads that start before a glyph.
// bpp 1: coverage only (an Alpha8 atlas, or an RGBA32 atlas that is white everywhere it is not
// transparent); bpp 4: BGRA8.
// An RGBA32 atlas also has transparent texels that are not white (ImGui clears it to 0, glyphs
// have padding). A GPU filters colour and alpha separately, so mixing such a texel in darkens the
// result; to match, such a texture also keeps a colour copy and a count of its non-white texels
// per 16 x 16 block (with a summed-area table over the blocks), and a primitive whose filter
// footprint touches one samples the colour copy. Updates recount only the blocks they touch.
// 1:1 glyph copies never mix texels and always use the coverage copy.
struct SoftTex
{
    ImTextureData* td;   // ImGui's texture (font atlas), null for ImGui_ImplSoft_CreateTexture ones
    int w, h, bpp, stride;
    uint8_t* mem;
    uint8_t* base;       // texel (0, 0)
    SoftTex* color;      // bpp 1 with non-white transparent texels: the full colour copy
    int32_t* dark;       // with `color`: non-white texels per 16 x 16 block, bw x bh, then the
                         // (bw + 1) x (bh + 1) summed-area table of those counts
    int bw, bh;
};
constexpr int kDarkShift = 4;
constexpr size_t kTileBufPx = (size_t)kTile * kTile + 16;   // + padding for groups running past the last row

SoftTex* tex_alloc(int w, int h, int bpp)
{
    SoftTex* t = (SoftTex*)mem_alloc(sizeof(SoftTex));
    memset(t, 0, sizeof *t);
    t->w = w; t->h = h; t->bpp = bpp;
    t->stride = (((w + 3) * bpp) + 63) & ~63;
    const size_t bytes = 128 + (size_t)(h + 3) * t->stride + 128;
    t->mem = (uint8_t*)mem_alloc(bytes);
    memset(t->mem, 0, bytes);
    t->base = t->mem + 128 + t->stride + bpp;
    return t;
}

void tex_free(SoftTex* t)
{
    if (!t) return;
    tex_free(t->color);
    mem_free(t->dark);
    mem_free(t->mem);
    mem_free(t);
}

void tex_fix_borders(SoftTex* t)
{
    const int bpp = t->bpp;
    for (int y = 0; y < t->h; ++y) {
        uint8_t* r = t->base + (size_t)y * t->stride;
        memcpy(r - bpp, r, bpp);
        memcpy(r + (size_t)t->w * bpp, r + (size_t)(t->w - 1) * bpp, bpp);
        memcpy(r + (size_t)(t->w + 1) * bpp, r + (size_t)(t->w - 1) * bpp, bpp);
    }
    const size_t row = (size_t)(t->w + 3) * bpp;
    uint8_t* first = t->base - bpp;
    uint8_t* last = t->base - bpp + (size_t)(t->h - 1) * t->stride;
    memcpy(first - t->stride, first, row);
    memcpy(last + t->stride, last, row);
    memcpy(last + 2 * (size_t)t->stride, last, row);
}

// Can this RGBA32 region be kept as coverage only? Visible texels must be white.
bool rgba_is_coverage(ImTextureData* td, int x, int y, int w, int h)
{
    for (int j = 0; j < h; ++j) {
        const uint32_t* p = (const uint32_t*)td->GetPixelsAt(x, y + j);
        for (int i = 0; i < w; ++i) {
            const uint32_t v = p[i];
            if ((v >> 24) != 0 && (v & 0x00FFFFFF) != 0x00FFFFFF) return false;
        }
    }
    return true;
}

void tex_copy_region(SoftTex* t, ImTextureData* td, int x, int y, int w, int h)
{
    for (int j = 0; j < h; ++j) {
        const uint8_t* s = (const uint8_t*)td->GetPixelsAt(x, y + j);
        uint8_t* d = t->base + (size_t)(y + j) * t->stride + (size_t)x * t->bpp;
        if (td->Format == ImTextureFormat_Alpha8) {
            if (t->bpp == 1) memcpy(d, s, w);
            else for (int i = 0; i < w; ++i) ((uint32_t*)d)[i] = 0x00FFFFFFu | (uint32_t)s[i] << 24;
        } else if (t->bpp == 1) {
            for (int i = 0; i < w; ++i) d[i] = s[i * 4 + 3];
        } else {
            for (int i = 0; i < w; ++i) {
                const uint8_t* p = s + i * 4;
                d[i * 4 + 0] = p[2]; d[i * 4 + 1] = p[1]; d[i * 4 + 2] = p[0]; d[i * 4 + 3] = p[3];
            }
        }
    }
}

// Recounts the non-white texels of a coverage copy of an RGBA32 texture in the blocks that the
// texel rectangle (x, y, w, h) touches, refreshes the colour copy there, and creates or drops the
// colour copy as needed (all: the whole texture).
void tex_update_dark(SoftTex* t, int rx, int ry, int rw, int rh)
{
    ImTextureData* td = t->td;
    if (!td || t->bpp != 1 || td->Format != ImTextureFormat_RGBA32 || rw <= 0 || rh <= 0) return;
    const int w = t->w, h = t->h;
    const int bw = (w + 15) >> kDarkShift, bh = (h + 15) >> kDarkShift;
    bool fresh = false;
    if (!t->dark) {
        t->dark = (int32_t*)mem_alloc(((size_t)bw * bh + (size_t)(bw + 1) * (bh + 1)) * 4);
        t->bw = bw; t->bh = bh;
        rx = 0; ry = 0; rw = w; rh = h;   // count everything once
        fresh = true;
    }
    int32_t* cnt = t->dark;
    const int bx0 = rx >> kDarkShift, bx1 = (rx + rw - 1) >> kDarkShift, by0 = ry >> kDarkShift, by1 = (ry + rh - 1) >> kDarkShift;
    for (int by = by0; by <= by1; ++by)
        for (int bx = bx0; bx <= bx1; ++bx) {
            const int x0 = bx << kDarkShift, x1 = min_(x0 + 16, w), y0 = by << kDarkShift, y1 = min_(y0 + 16, h);
            int32_t n = 0;
            for (int y = y0; y < y1; ++y) {
                const uint32_t* p = (const uint32_t*)td->GetPixelsAt(0, y);
                for (int x = x0; x < x1; ++x) n += (p[x] & 0x00FFFFFF) != 0x00FFFFFF;
            }
            cnt[(size_t)by * bw + bx] = n;
        }
    int32_t* sat = cnt + (size_t)bw * bh;
    const int sw = bw + 1;
    memset(sat, 0, (size_t)sw * 4);
    for (int by = 0; by < bh; ++by) {
        int32_t run = 0;
        sat[(size_t)(by + 1) * sw] = 0;
        for (int bx = 0; bx < bw; ++bx) {
            run += cnt[(size_t)by * bw + bx];
            sat[(size_t)(by + 1) * sw + bx + 1] = sat[(size_t)by * sw + bx + 1] + run;
        }
    }
    if (sat[(size_t)bh * sw + bw] == 0) {   // all white: coverage is exact everywhere
        mem_free(t->dark);
        t->dark = nullptr;
        tex_free(t->color);
        t->color = nullptr;
        return;
    }
    if (!t->color) {
        t->color = tex_alloc(w, h, 4);
        t->color->td = td;
        rx = 0; ry = 0; rw = w; rh = h;
    } else if (fresh) {
        rx = 0; ry = 0; rw = w; rh = h;
    }
    tex_copy_region(t->color, td, rx, ry, rw, rh);
    tex_fix_borders(t->color);
}

// Does bilinear sampling within texel coordinates [x0, x1] x [y0, y1] touch a non-white texel?
bool tex_dark(const SoftTex* t, float x0, float x1, float y0, float y1)
{
    if (!t->dark) return false;
    auto lo = [](float v, int n) { return clamp_((int)ffloor(v), 0, n - 1); };
    auto hi = [](float v, int n) { return clamp_((int)ffloor(v) + 1, 0, n - 1); };
    if (!(x0 <= x1 && y0 <= y1)) return true;   // NaN: be safe
    const int ax = lo(x0, t->w), bx = hi(x1, t->w) + 1, ay = lo(y0, t->h), by = hi(y1, t->h) + 1;   // texels [a, b)
    const int bw = t->bw, sw = bw + 1;
    const int32_t* cnt = t->dark;
    const int32_t* s = cnt + (size_t)bw * t->bh;
    const int kx0 = ax >> kDarkShift, kx1 = ((bx - 1) >> kDarkShift) + 1, ky0 = ay >> kDarkShift, ky1 = ((by - 1) >> kDarkShift) + 1;
    if (s[(size_t)ky1 * sw + kx1] - s[(size_t)ky0 * sw + kx1] - s[(size_t)ky1 * sw + kx0] + s[(size_t)ky0 * sw + kx0] == 0) return false;
    // Some block has non-white texels: exact per texel in the blocks the range only partly covers.
    const SoftTex* c = t->color;
    for (int ky = ky0; ky < ky1; ++ky)
        for (int kx = kx0; kx < kx1; ++kx) {
            if (!cnt[(size_t)ky * bw + kx]) continue;
            const int x0b = kx << kDarkShift, y0b = ky << kDarkShift;
            const int qx0 = max_(ax, x0b), qx1 = min_(bx, x0b + 16), qy0 = max_(ay, y0b), qy1 = min_(by, y0b + 16);
            if (qx0 == x0b && qx1 == min_(x0b + 16, t->w) && qy0 == y0b && qy1 == min_(y0b + 16, t->h)) return true;
            for (int y = qy0; y < qy1; ++y) {
                const uint32_t* p = (const uint32_t*)(c->base + (size_t)y * c->stride);
                for (int x = qx0; x < qx1; ++x)
                    if ((p[x] & 0x00FFFFFF) != 0x00FFFFFF) return true;
            }
        }
    return false;
}

void update_texture(ImTextureData* td)
{
    if (td->Status == ImTextureStatus_WantCreate) {
        const bool cov = td->Format == ImTextureFormat_Alpha8 || rgba_is_coverage(td, 0, 0, td->Width, td->Height);
        SoftTex* t = tex_alloc(td->Width, td->Height, cov ? 1 : 4);
        t->td = td;
        tex_copy_region(t, td, 0, 0, td->Width, td->Height);
        tex_fix_borders(t);
        tex_update_dark(t, 0, 0, t->w, t->h);
        td->SetTexID((ImTextureID)(intptr_t)t);
        td->BackendUserData = t;
        td->SetStatus(ImTextureStatus_OK);
    } else if (td->Status == ImTextureStatus_WantUpdates) {
        SoftTex* t = (SoftTex*)td->BackendUserData;
        bool to_rgba = false;
        if (t->bpp == 1 && td->Format == ImTextureFormat_RGBA32)
            for (const ImTextureRect& r : td->Updates)
                if (!rgba_is_coverage(td, r.x, r.y, r.w, r.h)) to_rgba = true;
        if (to_rgba) {   // coloured texels arrived (e.g. an emoji font): keep full colour from now on
            SoftTex* n = tex_alloc(td->Width, td->Height, 4);
            n->td = td;
            tex_copy_region(n, td, 0, 0, td->Width, td->Height);
            tex_free(t);
            t = n;
            td->SetTexID((ImTextureID)(intptr_t)t);
            td->BackendUserData = t;
        } else {
            for (const ImTextureRect& r : td->Updates) tex_copy_region(t, td, r.x, r.y, r.w, r.h);
        }
        tex_fix_borders(t);
        if (to_rgba) tex_update_dark(t, 0, 0, t->w, t->h);
        else
            for (const ImTextureRect& r : td->Updates) tex_update_dark(t, r.x, r.y, r.w, r.h);
        td->SetStatus(ImTextureStatus_OK);
    } else if (td->Status == ImTextureStatus_WantDestroy && td->UnusedFrames > 0) {
        tex_free((SoftTex*)td->BackendUserData);
        td->SetTexID(ImTextureID_Invalid);
        td->BackendUserData = nullptr;
        td->SetStatus(ImTextureStatus_Destroyed);
    }
}

// Texel coordinate (texels, centre of texel 0 at 0) -> 24.8 fixed point, rounded to 1/256,
// clamped so both taps are inside the bordered texture.
SOFT_INLINE int tex_fixed(float t, int size)
{
    const float f = ffloor(t * 256.0f + 0.5f);
    return (int)clamp_(f, -256.0f, (float)size * 256.0f);
}

// Bilinear coverage, 0..255*65536.
SOFT_INLINE int sample_cov(const SoftTex* t, int fx, int fy)
{
    const uint8_t* p = t->base + (fy >> 8) * t->stride + (fx >> 8);
    const int wx = fx & 255, wy = fy & 255;
    const int h0 = p[0] * (256 - wx) + p[1] * wx;
    const int h1 = p[t->stride] * (256 - wx) + p[t->stride + 1] * wx;
    return h0 * (256 - wy) + h1 * wy;
}

// Bilinear BGRA texel, channels rounded to 0..255.
SOFT_INLINE void sample_bgra(const SoftTex* t, int fx, int fy, int out[4])
{
    const uint8_t* p = t->base + (fy >> 8) * t->stride + (fx >> 8) * 4;
    const int wx = fx & 255, wy = fy & 255;
    for (int c = 0; c < 4; ++c) {
        const int h0 = p[c] * (256 - wx) + p[4 + c] * wx;
        const int h1 = p[t->stride + c] * (256 - wx) + p[t->stride + 4 + c] * wx;
        out[c] = (h0 * (256 - wy) + h1 * wy + 32768) >> 16;
    }
}

SOFT_INLINE int cov_to_a15(int c) { return (c >> 9) + (c >> 17); }   // 0..255*65536 -> 0..32767

//-------------------------------------------------------------------------------------------------
// Primitives and bins
//-------------------------------------------------------------------------------------------------

enum : uint8_t { PT_RECT, PT_TRI, PT_CALLBACK, PT_POLY };

enum : uint8_t
{
    RM_OPAQUE,   // constant colour, alpha 1
    RM_SOLID,    // constant colour and alpha
    RM_COPY,     // coverage texture 1:1, texel = pixel + integer offset (glyphs)
    RM_FRAC,     // coverage texture 1:1 with a constant sub-texel offset
    RM_SEP,      // coverage texture, u from x only, v from y only (scaled glyphs, images)
    RM_ROWS,     // coverage texture, u and v from y only (horizontal AA lines)
    RM_RGBA,     // colour texture, any affine mapping
};

// RM_OPAQUE, RM_SOLID, RM_COPY and RM_FRAC use only the first kRectShort bytes and are stored
// that short (glyphs are most of a frame's primitives: less arena to write and read back).
struct alignas(16) PrimRect
{
    uint8_t type, mode;
    int16_t x0, y0, x1, y1;   // pixels covered, after clipping (x1, y1 exclusive)
    uint16_t pad0;
    uint32_t color;           // BGRA8, alpha byte 255
    int32_t a15;              // alpha, 0..32767 (constant texture coverage included)
    int32_t ox, oy;           // RM_COPY/RM_FRAC: 24.8 texel of pixel p is o + 256 * p
    int32_t rx, ry;           // reference pixel (unclipped top-left)
    uint32_t pad1;
    const SoftTex* tex;
    // -- kRectShort
    float tx, txx, txy;       // texel coordinates at the centre of (rx, ry), and per pixel
    float ty, tyx, tyy;
    uint32_t pad2[2];
};
constexpr size_t kRectShort = 48;
static_assert(offsetof(PrimRect, tx) == kRectShort && sizeof(PrimRect) == 80, "PrimRect layout");

enum : uint8_t
{
    TM_COLOR = 1,   // rgb varies (else constant `color`)
    TM_A8 = 2,      // coverage texture with varying uv
    TM_RGBA = 4,    // colour texture with varying uv
    TM_ROWCOV = 8,  // coverage texture, uv varies with y only (horizontal AA lines): sampled per row
    TM_COLCOV = 16, // coverage texture, uv varies with x only (vertical AA lines): sampled per column
};

struct alignas(16) PrimTri
{
    uint8_t type, mode;
    int16_t x0, y0, x1, y1;   // pixel bounding box, after clipping
    uint32_t color;           // BGRA8 when rgb is constant
    int32_t A[3], B[3];       // edge functions E = A * x + B * y + C at pixel (x, y) (centre),
    int64_t C[3];             // >= 0 inside; vertices snapped to 1/256 px, top-left rule folded into C
    int32_t rx, ry;           // planes are relative to this pixel's centre
    float a0, adx, ady;       // alpha, 0..32767
    float c0[3], cdx[3], cdy[3];   // B, G, R, 0..255 (TM_COLOR)
    float u0, udx, udy, v0, vdx, vdy;   // texel coordinates (TM_A8, TM_RGBA)
    const SoftTex* tex;
};

// A convex polygon with one colour: an ImGui fill (AddConvexPolyFilled: rounded rectangles,
// circles...) that arrived as a triangle fan, with constant alpha; or a strip, a quad of an
// anti-aliased line or fill fringe whose alpha (and coverage texel) varies along one axis only:
// alpha per column (PA_COLS, vertical strips) or per row (PA_ROWS). Followed by a PolyAttr if
// amode != PA_CONST, then n edges.
enum : uint8_t { PA_CONST, PA_COLS, PA_ROWS, PA_TWO };
struct alignas(16) PrimPoly
{
    uint8_t type, n;
    int16_t x0, y0, x1, y1;   // pixel bounding box, after clipping
    uint8_t amode, pad8;
    uint32_t color;           // BGRA8, alpha byte 255
    int32_t a15;              // PA_CONST: alpha, 0..32767
    int32_t pad[3];
};
struct alignas(16) PolyAttr   // planes relative to the centre of pixel (rx, ry), as PrimTri's
{
    int32_t rx, ry;
    float a0, adx, ady;       // alpha, 0..32767
    float u0, udx, udy, v0, vdx, vdy;   // texel coordinates (tex: coverage texture)
    const SoftTex* tex;
    // PA_TWO (two triangles of one rgb with constant uv): a second alpha plane (b*), used where
    // the shared diagonal's edge function (dA, dB, dC; pixel-domain as PolyEdge) is negative.
    float b0, bdx, bdy;
    int32_t dA, dB;
    int64_t dC;
};
struct PolyEdge { int32_t A, B; int64_t C; int32_t r0, r1, pad[2]; };   // as PrimTri's edges; rows whose centre lies within the edge's y span
SOFT_INLINE const PolyAttr* poly_attr(const PrimPoly& p) { return (const PolyAttr*)(&p + 1); }
SOFT_INLINE const PolyEdge* poly_edges(const PrimPoly& p) { return (const PolyEdge*)((const uint8_t*)(&p + 1) + (p.amode ? sizeof(PolyAttr) : 0)); }
constexpr int kPolyMax = 64;                     // edges; longer fans become several polygons
constexpr uint32_t kCovers = 0x80000000u;        // bin item flag: the primitive covers the whole tile

struct alignas(16) PrimCallback
{
    uint8_t type;
    int16_t x0, y0, x1, y1;
    const ImDrawList* list;
    const ImDrawCmd* cmd;
};

constexpr int kBlockItems = 30;
struct BinBlock
{
    uint32_t next, count;
    uint32_t items[kBlockItems];   // primitive offset in the chunk arena / 16
};

struct alignas(128) Chunk   // own cache lines: chunks are written by different threads
{
    Vec<uint8_t> arena;
    Vec<BinBlock> blocks;
    uint32_t* head = nullptr;   // per tile: first block or kNone
    uint32_t* tail = nullptr;
    uint8_t* occluded = nullptr;   // per tile: an opaque rectangle covers it: skip earlier chunks
    uint32_t* cost = nullptr;      // per tile: estimated raster work (bin_add), to split heavy tiles
    int tile_cap = 0;
    // The last constant-uv texel sampled (ImGui's fills all use the atlas's white pixel).
    const SoftTex* uv_tex = nullptr;
    float uv_u = 0, uv_v = 0;
    int uv_t4[4] = {};
    int rects = 0, tris = 0, polys = 0, entries = 0;

    void ensure_tiles(int n)
    {
        if (n <= tile_cap) return;
        mem_free(head); mem_free(tail); mem_free(occluded); mem_free(cost);
        head = (uint32_t*)mem_alloc(n * 4);
        tail = (uint32_t*)mem_alloc(n * 4);
        occluded = (uint8_t*)mem_alloc(n);
        cost = (uint32_t*)mem_alloc(n * 4);
        tile_cap = n;
    }
    void release()
    {
        arena.release(); blocks.release();
        mem_free(head); mem_free(tail); mem_free(occluded); mem_free(cost);
        head = tail = nullptr; occluded = nullptr; cost = nullptr; tile_cap = 0;
    }
};

struct CmdInfo
{
    const ImDrawList* list;
    const ImDrawCmd* cmd;
    const ImDrawVert* vtx;
    const ImDrawIdx* idx;
    const SoftTex* tex;
    int cx0, cy0, cx1, cy1;   // clip, in target pixels (empty if cx0 >= cx1)
    int first, count;         // global index of the first triangle, triangles (callbacks count 1)
};

struct Backend
{
    int debug = 0;
    ImGuiSoftStats stats{};
    // Frame
    int W = 0, H = 0, tiles_x = 0, tiles_y = 0, ntiles = 0;
    // Tile columns start gx pixels left of multiples of kTile (the first is narrower), so that
    // each tile's rows start on a cache line of the target (see ImGui_ImplSoft_RenderDrawData).
    int gx = 0;
    SOFT_INLINE int tile_col(int x) const { return (x + gx) >> kTileShift; }
    SOFT_INLINE int col_x0(int tx) const { return max_((tx << kTileShift) - gx, 0); }
    SOFT_INLINE int col_x1(int tx) const { return min_(((tx + 1) << kTileShift) - gx, W); }
    uint8_t* target = nullptr;
    size_t stride = 0;
    bool rgba_out = false, clear = true, stream = false;
    uint32_t clear_bgra = 0;
    float ox = 0, oy = 0, sx = 1, sy = 1;
    // The D3D/GL backends' vertex transform, in float as their shaders do it: an orthographic
    // projection to clip space, then the viewport back to pixels. Its rounding moves vertices by
    // up to ~1/1000 px, which decides pixel centres that lie exactly on an edge (matching it
    // removed the last pixels that differed from the GPU by more than 3).
    float pmx = 1, pcx = 0, pmy = 1, pcy = 0, vhw = 1, vhh = 1;
    SOFT_INLINE float tx(float x) const;
    SOFT_INLINE float ty(float y) const;
    Vec<CmdInfo> cmds;
    int total = 0;
    // Work
    Chunk* chunks = nullptr;
    int nchunks = 0, chunk_cap = 0;
    uint32_t* tilebuf = nullptr;   // ThreadCount tiles
    int tilebuf_threads = 0;
    Vec<uint16_t> scratch;         // per thread: column tables (kTile entries x 4)
    Vec<int16_t> hrows;            // per thread: kHRows filtered texel rows (heap: ~68 KB is too much for an app's worker stack)
    // Raster work items: tile | first row / 8 << 20 | end row / 8 << 25 (end 0: the whole tile).
    Vec<uint32_t> work;
    int split_tiles = 0;
    // Edge buffer (targets whose tile rows do not start on cache lines): the partial cache line where two tile
    // columns meet is not written to the target by either tile. Each writes its part into its own 64-byte slot
    // (the line's image), and the second of the two to finish a tile row assembles the lines from both slots
    // and streams them whole. Slots per inner boundary k (1 .. tiles_x - 1) and row y: edgebuf[((k-1) H + y) * 128]
    // (+0: the left tile's pixels, +64: the right tile's). edgecnt: rows done per boundary and tile row, one
    // cache line each.
    bool edges = false;
    Vec<uint8_t> edgebuf;
    Vec<int32_t> edgecnt;
    SOFT_INLINE int32_t* edge_count(int k, int ty) { return edgecnt.data + ((size_t)ty * (tiles_x + 1) + k) * 16; }
};

// clip = pos * m + c, then the viewport c * h + h (y: h - c * h), every multiply and add rounded on its own
// (no fused multiply-add): this reproduces the GPU's and WARP's snapped vertices exactly, measured with
// --edge-test (an edge moved in 1/64 subpixel steps at 66 positions; fused variants miss up to 21 of them).
// Explicit scalar intrinsics keep the compiler from contracting them.
float Backend::tx(float x) const
{
    const __m128 c = _mm_add_ss(_mm_mul_ss(_mm_set_ss(x), _mm_set_ss(pmx)), _mm_set_ss(pcx));
    return _mm_cvtss_f32(_mm_add_ss(_mm_mul_ss(c, _mm_set_ss(vhw)), _mm_set_ss(vhw)));
}
float Backend::ty(float y) const
{
    const __m128 c = _mm_add_ss(_mm_mul_ss(_mm_set_ss(y), _mm_set_ss(pmy)), _mm_set_ss(pcy));
    return _mm_cvtss_f32(_mm_sub_ss(_mm_set_ss(vhh), _mm_mul_ss(c, _mm_set_ss(vhh))));
}

Backend* g_b = nullptr;

thread_local ImGuiSoftTile* t_cb_tile = nullptr;

SOFT_INLINE uint32_t col_to_bgra(ImU32 c)   // IM_COL32 -> BGRA8 with alpha 255
{
    return ((c & 0xFF) << 16) | (c & 0xFF00) | ((c >> 16) & 0xFF) | 0xFF000000u;
}

SOFT_INLINE int a8_to_a15(int a) { return (a * 32767 + 127) / 255; }

// Raster cost estimate, in units of ~4 cycles: per item plus per pixel of its box in the tile
// (q: quarter units per pixel by primitive kind). Only used to decide which tiles to split.
constexpr uint32_t kItemCost = 64;
SOFT_INLINE uint32_t px_cost(int w, int h, int q) { return kItemCost + (uint32_t)(((int64_t)w * h * q) >> 2); }

void bin_add(Chunk& ch, int tile, uint32_t ref, uint32_t cost)
{
    ch.cost[tile] += cost;
    uint32_t t = ch.tail[tile];
    if (t == kNone || ch.blocks[t].count == kBlockItems) {
        const uint32_t nb = (uint32_t)ch.blocks.size;
        BinBlock& b = ch.blocks.push();
        b.next = kNone;
        b.count = 0;
        if (t == kNone) ch.head[tile] = nb;
        else ch.blocks[t].next = nb;
        ch.tail[tile] = nb;
        t = nb;
    }
    BinBlock& b = ch.blocks[t];
    b.items[b.count++] = ref;
    ++ch.entries;
}

template <class T> T* arena_push(Chunk& ch, uint32_t& ref, size_t bytes = sizeof(T))
{
    static_assert(sizeof(T) % 16 == 0, "primitives are 16-byte units");
    const size_t off = ch.arena.size;
    ch.arena.resize(off + bytes);
    ref = (uint32_t)(off >> 4);
    return (T*)(ch.arena.data + off);
}

//-------------------------------------------------------------------------------------------------
// Setup
//-------------------------------------------------------------------------------------------------

struct FVert { float x, y, u, v, c[4]; };   // position (target pixels), uv, B G R A 0..255

void bin_rect(Backend& b, Chunk& ch, uint32_t ref, int x0, int y0, int x1, int y1, bool opaque, int q)
{
    const int tx0 = b.tile_col(x0), tx1 = b.tile_col(x1 - 1);
    const int ty0 = y0 >> kTileShift, ty1 = (y1 - 1) >> kTileShift;
    const bool occl = opaque && !(b.debug & ImGuiSoftDebugFlags_NoOcclusion);
    for (int ty = ty0; ty <= ty1; ++ty) {
        const int py0 = ty << kTileShift, py1 = min_(py0 + kTile, b.H);
        for (int tx = tx0; tx <= tx1; ++tx) {
            const int tile = ty * b.tiles_x + tx;
            const int px0 = b.col_x0(tx), px1 = b.col_x1(tx);
            if (occl) {
                if (x0 <= px0 && x1 >= px1 && y0 <= py0 && y1 >= py1) {
                    ch.head[tile] = ch.tail[tile] = kNone;   // everything before is hidden
                    ch.occluded[tile] = 1;
                    ch.cost[tile] = 0;
                }
            }
            const int cx0 = max_(x0, px0), cx1 = min_(x1, px1), cy0 = max_(y0, py0), cy1 = min_(y1, py1);
            if (occl) {
                // Overdraw: drop the items at the end of this tile's list (this chunk) whose box in
                // the tile the opaque rectangle covers; it overwrites every pixel of them.
                for (uint32_t tb = ch.tail[tile]; tb != kNone;) {
                    BinBlock& bk = ch.blocks[tb];
                    if (bk.count == 0) break;
                    const PrimRect& hid = *(const PrimRect*)(ch.arena.data + ((size_t)(bk.items[bk.count - 1] & ~kCovers) << 4));
                    if (hid.type == PT_CALLBACK) break;
                    const int qx0 = max_((int)hid.x0, px0), qx1 = min_((int)hid.x1, px1), qy0 = max_((int)hid.y0, py0), qy1 = min_((int)hid.y1, py1);
                    if (qx0 < cx0 || qx1 > cx1 || qy0 < cy0 || qy1 > cy1) break;
                    --bk.count;
                    --ch.entries;
                    ch.cost[tile] -= min_(ch.cost[tile], px_cost(qx1 - qx0, qy1 - qy0, 1));
                }
            }
            bin_add(ch, tile, ref, px_cost(cx1 - cx0, cy1 - cy0, q));
        }
    }
}

void setup_tri(Backend& b, Chunk& ch, const CmdInfo& c, FVert v0, FVert v1, FVert v2);

// Polygon clipping against the guard band, for triangles too far outside to keep the edge
// functions in 32 bits within a tile. Rare (huge or far off-screen shapes).
void clip_guard(Backend& b, Chunk& ch, const CmdInfo& c, const FVert& v0, const FVert& v1, const FVert& v2)
{
    FVert buf[2][16];
    int n = 3;
    buf[0][0] = v0; buf[0][1] = v1; buf[0][2] = v2;
    const float lim[4] = {-kGuard, -kGuard, b.W + kGuard, b.H + kGuard};
    int cur = 0;
    for (int plane = 0; plane < 4 && n >= 3; ++plane) {
        FVert* in = buf[cur];
        FVert* out = buf[cur ^ 1];
        int m = 0;
        auto dist = [&](const FVert& v) {
            switch (plane) {
            case 0: return v.x - lim[0];
            case 1: return v.y - lim[1];
            case 2: return lim[2] - v.x;
            default: return lim[3] - v.y;
            }
        };
        for (int i = 0; i < n; ++i) {
            const FVert& p = in[i];
            const FVert& q = in[(i + 1) % n];
            const float dp = dist(p), dq = dist(q);
            if (dp >= 0) out[m++] = p;
            if ((dp >= 0) != (dq >= 0) && m < 16) {
                const float t = dp / (dp - dq);
                FVert r;
                r.x = p.x + (q.x - p.x) * t; r.y = p.y + (q.y - p.y) * t;
                r.u = p.u + (q.u - p.u) * t; r.v = p.v + (q.v - p.v) * t;
                for (int k = 0; k < 4; ++k) r.c[k] = p.c[k] + (q.c[k] - p.c[k]) * t;
                out[m++] = r;
            }
        }
        n = m;
        cur ^= 1;
    }
    for (int i = 1; i + 1 < n; ++i) setup_tri(b, ch, c, buf[cur][0], buf[cur][i], buf[cur][i + 1]);
}

void setup_tri(Backend& b, Chunk& ch, const CmdInfo& c, FVert v0, FVert v1, FVert v2)
{
    const float gx0 = -kGuard, gy0 = -kGuard, gx1 = b.W + kGuard, gy1 = b.H + kGuard;
    const float mnx = min_(v0.x, min_(v1.x, v2.x)), mxx = max_(v0.x, max_(v1.x, v2.x));
    const float mny = min_(v0.y, min_(v1.y, v2.y)), mxy = max_(v0.y, max_(v1.y, v2.y));
    if (!(mxx > (float)c.cx0 - 1 && mnx < (float)c.cx1 + 1 && mxy > (float)c.cy0 - 1 && mny < (float)c.cy1 + 1)) return;   // also drops NaN
    if (mnx < gx0 || mxx > gx1 || mny < gy0 || mxy > gy1) { clip_guard(b, ch, c, v0, v1, v2); return; }

    // Vertices snapped to 1/256 pixel (8 subpixel bits, as D3D11 hardware).
    int X[3] = {iround(v0.x * 256), iround(v1.x * 256), iround(v2.x * 256)};
    int Y[3] = {iround(v0.y * 256), iround(v1.y * 256), iround(v2.y * 256)};
    int64_t area = (int64_t)(X[1] - X[0]) * (Y[2] - Y[0]) - (int64_t)(Y[1] - Y[0]) * (X[2] - X[0]);
    if (area == 0) return;
    const FVert* V[3] = {&v0, &v1, &v2};
    if (area < 0) {   // make the winding positive (inside: E >= 0)
        int t = X[1]; X[1] = X[2]; X[2] = t;
        t = Y[1]; Y[1] = Y[2]; Y[2] = t;
        const FVert* p = V[1]; V[1] = V[2]; V[2] = p;
        area = -area;
    }
    const int Xmin = min_(X[0], min_(X[1], X[2])), Xmax = max_(X[0], max_(X[1], X[2]));
    const int Ymin = min_(Y[0], min_(Y[1], Y[2])), Ymax = max_(Y[0], max_(Y[1], Y[2]));
    // Pixel centres 256 p + 128 within [min, max].
    const int x0 = max_((Xmin + 127) >> 8, c.cx0), x1 = min_(((Xmax - 128) >> 8) + 1, c.cx1);
    const int y0 = max_((Ymin + 127) >> 8, c.cy0), y1 = min_(((Ymax - 128) >> 8) + 1, c.cy1);
    if (x0 >= x1 || y0 >= y1) return;

    // Attributes
    const SoftTex* tex = c.tex;
    const bool uv_var = tex && !(V[0]->u == V[1]->u && V[1]->u == V[2]->u && V[0]->v == V[1]->v && V[1]->v == V[2]->v);
    float col[3][4];
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 4; ++k) col[i][k] = V[i]->c[k];
    if (tex && !uv_var) {   // constant texel: fold it into the vertex colours
        const int fx = tex_fixed(V[0]->u * tex->w - 0.5f, tex->w), fy = tex_fixed(V[0]->v * tex->h - 0.5f, tex->h);
        if (tex->bpp == 1 && !tex->color) {
            const float cov = sample_cov(tex, fx, fy) * (1.0f / (255.0f * 65536.0f));
            for (int i = 0; i < 3; ++i) col[i][3] *= cov;
        } else {
            int t4[4];
            sample_bgra(tex->color ? tex->color : tex, fx, fy, t4);
            for (int i = 0; i < 3; ++i)
                for (int k = 0; k < 4; ++k) col[i][k] *= t4[k] * (1.0f / 255);
        }
    }
    if (!uv_var && col[0][3] <= 0 && col[1][3] <= 0 && col[2][3] <= 0) return;   // invisible
    // Varying uv on a coverage texture whose footprint has non-white texels: use the colour copy.
    const SoftTex* stex = tex;
    if (uv_var && tex->bpp == 1) {
        float tu[3], tv[3];
        for (int i = 0; i < 3; ++i) { tu[i] = V[i]->u * tex->w - 0.5f; tv[i] = V[i]->v * tex->h - 0.5f; }
        if (tex_dark(tex, min_(tu[0], min_(tu[1], tu[2])), max_(tu[0], max_(tu[1], tu[2])), min_(tv[0], min_(tv[1], tv[2])), max_(tv[0], max_(tv[1], tv[2]))))
            stex = tex->color;
    }
    const bool rgb_var = !(col[0][0] == col[1][0] && col[1][0] == col[2][0] && col[0][1] == col[1][1] &&
                           col[1][1] == col[2][1] && col[0][2] == col[1][2] && col[1][2] == col[2][2]);

    uint32_t ref;
    PrimTri* p = arena_push<PrimTri>(ch, ref);
    p->type = PT_TRI;
    p->mode = (rgb_var ? TM_COLOR : 0) | (uv_var ? (stex->bpp == 1 ? TM_A8 : TM_RGBA) : 0);
    p->x0 = (int16_t)x0; p->y0 = (int16_t)y0; p->x1 = (int16_t)x1; p->y1 = (int16_t)y1;
    p->tex = uv_var ? stex : nullptr;
    for (int k = 0; k < 3; ++k) {
        const int a = k, bb = (k + 1) % 3;
        const int32_t A = Y[a] - Y[bb], B = X[bb] - X[a];
        int64_t C = (int64_t)(Y[bb] - Y[a]) * X[a] - (int64_t)(X[bb] - X[a]) * Y[a];
        if (!(A > 0 || (A == 0 && B > 0))) C -= 1;   // not a top or left edge: exclusive
        // At pixel centres E = 256 (A x + B y) + (128 A + 128 B + C), and since A x + B y is an
        // integer, E >= 0 <=> A x + B y + floor((128 A + 128 B + C) / 256) >= 0: exact, and steps
        // of A per pixel keep a tile's values in 32 bits (|A|, |B| < 2^23 inside the guard band).
        const int64_t K = 128 * (int64_t)A + 128 * (int64_t)B + C;
        p->A[k] = A; p->B[k] = B; p->C[k] = K >> 8;   // arithmetic shift = floor
    }
    // Planes from positions snapped to 1/256 pixel as GPUs do (the edges use 1/16, but in a 1 px
    // anti-aliasing fringe alpha changes by 255 per pixel, so 1/32 px of error would show),
    // relative to the centre of pixel (x0, y0).
    p->rx = x0; p->ry = y0;
    auto snap = [](float v) { return (double)iround(v * 256.0f) / 256.0; };
    const double px0 = snap(V[0]->x), py0 = snap(V[0]->y);
    const double e1x = snap(V[1]->x) - px0, e1y = snap(V[1]->y) - py0, e2x = snap(V[2]->x) - px0, e2y = snap(V[2]->y) - py0;
    const double det = e1x * e2y - e2x * e1y;
    if (det == 0) { ch.arena.size -= sizeof(PrimTri); return; }
    const double inv = 1.0 / det;
    const double ox = x0 + 0.5 - px0, oy = y0 + 0.5 - py0;
    auto plane = [&](double f0, double f1, double f2, float& f, float& fdx, float& fdy) {
        const double dx = ((f1 - f0) * e2y - (f2 - f0) * e1y) * inv;
        const double dy = ((f2 - f0) * e1x - (f1 - f0) * e2x) * inv;
        f = (float)(f0 + dx * ox + dy * oy);
        fdx = (float)dx;
        fdy = (float)dy;
    };
    const double ka = 32767.0 / 255.0;
    plane(col[0][3] * ka, col[1][3] * ka, col[2][3] * ka, p->a0, p->adx, p->ady);
    if (rgb_var)
        for (int k = 0; k < 3; ++k) plane(col[0][k], col[1][k], col[2][k], p->c0[k], p->cdx[k], p->cdy[k]);
    else
        p->color = (uint32_t)iround(col[0][0]) | (uint32_t)iround(col[0][1]) << 8 | (uint32_t)iround(col[0][2]) << 16 | 0xFF000000u;
    if (uv_var) {
        plane(V[0]->u * tex->w - 0.5, V[1]->u * tex->w - 0.5, V[2]->u * tex->w - 0.5, p->u0, p->udx, p->udy);
        plane(V[0]->v * tex->h - 0.5, V[1]->v * tex->h - 0.5, V[2]->v * tex->h - 0.5, p->v0, p->vdx, p->vdy);
        if (p->mode & TM_A8) {   // uv along one screen axis only (anti-aliased line segments)?
            const float tol = 1.0f / 1024, ex = (float)(x1 - x0), ey = (float)(y1 - y0);
            if (fabsf(p->udx) * ex < tol && fabsf(p->vdx) * ex < tol) p->mode = (uint8_t)((p->mode & ~TM_A8) | TM_ROWCOV);
            else if (fabsf(p->udy) * ey < tol && fabsf(p->vdy) * ey < tol) p->mode = (uint8_t)((p->mode & ~TM_A8) | TM_COLCOV);
        }
    }
    ++ch.tris;

    // Bin, skipping tiles of the bounding box the triangle misses.
    const int tx0 = b.tile_col(x0), tx1 = b.tile_col(x1 - 1), ty0 = y0 >> kTileShift, ty1 = (y1 - 1) >> kTileShift;
    const bool test = tx1 > tx0 && ty1 > ty0;
    for (int ty = ty0; ty <= ty1; ++ty)
        for (int tx = tx0; tx <= tx1; ++tx) {
            const int qx0 = max_(b.col_x0(tx), x0), qx1 = min_(b.col_x1(tx), x1) - 1;
            const int qy0 = max_(ty << kTileShift, y0), qy1 = min_((ty + 1) << kTileShift, y1) - 1;
            if (test) {
                bool miss = false;
                for (int k = 0; k < 3 && !miss; ++k) {
                    const int qx = p->A[k] > 0 ? qx1 : qx0, qy = p->B[k] > 0 ? qy1 : qy0;
                    miss = (int64_t)p->A[k] * qx + (int64_t)p->B[k] * qy + p->C[k] < 0;
                }
                if (miss) continue;
            }
            bin_add(ch, ty * b.tiles_x + tx, ref, px_cost(qx1 - qx0 + 1, qy1 - qy0 + 1, 4));
        }
}

SOFT_INLINE FVert fvert(const Backend& b, const ImDrawVert& v)
{
    FVert f;
    f.x = b.tx(v.pos.x);
    f.y = b.ty(v.pos.y);
    f.u = v.uv.x; f.v = v.uv.y;
    f.c[0] = (float)((v.col >> 16) & 255); f.c[1] = (float)((v.col >> 8) & 255);
    f.c[2] = (float)(v.col & 255); f.c[3] = (float)(v.col >> 24);
    return f;
}

// Two triangles forming an axis-aligned rectangle with one colour and affine uv. Returns false if
// they are not one (draw them as triangles); true if drawn (or nothing to draw).
bool setup_rect_corners(Backend& b, Chunk& ch, const CmdInfo& c, const ImDrawVert* tl, const ImDrawVert* tr, const ImDrawVert* bl, const ImDrawVert* br);

bool setup_strip(Backend& b, Chunk& ch, const CmdInfo& c, const ImDrawVert* const* q);

bool setup_rect(Backend& b, Chunk& ch, const CmdInfo& c, const ImDrawIdx* t, bool strips)
{
    const ImDrawVert* vb = c.vtx;
    const unsigned i0 = t[0], i1 = t[1], i2 = t[2], j0 = t[3], j1 = t[4], j2 = t[5];
    const ImDrawVert *tl, *tr, *bl, *br;
    // ImGui's PrimRect/PrimRectUV (fills, glyphs, images): a b c a c d, clockwise from top-left.
    if (j0 == i0 && j1 == i2) {
        const ImDrawVert &a = vb[i0], &bb = vb[i1], &cc = vb[i2], &d = vb[j2];
        if (a.pos.y == bb.pos.y && bb.pos.x == cc.pos.x && cc.pos.y == d.pos.y && d.pos.x == a.pos.x &&
            a.pos.x < bb.pos.x && a.pos.y < d.pos.y && a.col == bb.col && a.col == cc.col && a.col == d.col) {
            tl = &a; tr = &bb; br = &cc; bl = &d;
            return setup_rect_corners(b, ch, c, tl, tr, bl, br);
        }
    }
    // Any other two triangles sharing a diagonal of an axis-aligned rectangle (line segments).
    const bool s0 = j0 == i0 || j0 == i1 || j0 == i2, s1 = j1 == i0 || j1 == i1 || j1 == i2, s2 = j2 == i0 || j2 == i1 || j2 == i2;
    if (s0 + s1 + s2 != 2 || i0 == i1 || i1 == i2 || i0 == i2 || j0 == j1 || j1 == j2 || j0 == j2) return false;
    const unsigned u2 = !s0 ? j0 : !s1 ? j1 : j2;
    const unsigned sa = s0 ? j0 : j1, sb = s2 ? j2 : j1;   // the two shared
    const unsigned u1 = (i0 != sa && i0 != sb) ? i0 : (i1 != sa && i1 != sb) ? i1 : i2;
    const ImDrawVert &A = vb[sa], &B = vb[sb], &P = vb[u1], &Q = vb[u2];
    const ImDrawVert* q4[4] = {&A, &P, &B, &Q};   // the quad's cycle, diagonal A-B
    // Compared as the raster sees them, snapped to 1/256 px: ImGui's lines are often off axis by a
    // few 1e-4 px (direction normalized in float).
    const int ax = iround(b.tx(A.pos.x) * 256), ay = iround(b.ty(A.pos.y) * 256), bx = iround(b.tx(B.pos.x) * 256), by = iround(b.ty(B.pos.y) * 256);
    const int px = iround(b.tx(P.pos.x) * 256), py = iround(b.ty(P.pos.y) * 256), qx = iround(b.tx(Q.pos.x) * 256), qy = iround(b.ty(Q.pos.y) * 256);
    if (ax == bx || ay == by) return strips && setup_strip(b, ch, c, q4);
    const bool pq = px == ax && py == by && qx == bx && qy == ay;
    const bool qp = qx == ax && qy == by && px == bx && py == ay;
    if ((!pq && !qp) || A.col != B.col || A.col != P.col || A.col != Q.col) return strips && setup_strip(b, ch, c, q4);
    // Corners.
    const ImDrawVert* v4[4] = {&A, &B, &P, &Q};
    const int sx[4] = {ax, bx, px, qx}, sy[4] = {ay, by, py, qy};
    const int xmin = min_(ax, bx), ymin = min_(ay, by);
    tl = tr = bl = br = nullptr;
    for (int k = 0; k < 4; ++k) {
        const bool l = sx[k] == xmin, tp = sy[k] == ymin;
        (tp ? (l ? tl : tr) : (l ? bl : br)) = v4[k];
    }
    return setup_rect_corners(b, ch, c, tl, tr, bl, br) || (strips && setup_strip(b, ch, c, q4));
}

bool setup_rect_corners(Backend& b, Chunk& ch, const CmdInfo& c, const ImDrawVert* tl, const ImDrawVert* tr, const ImDrawVert* bl, const ImDrawVert* br)
{
    const float fx0 = b.tx(tl->pos.x), fx1 = b.tx(br->pos.x);
    const float fy0 = b.ty(tl->pos.y), fy1 = b.ty(br->pos.y);
    if (!(fx0 >= -kGuard && fx1 <= b.W + kGuard && fy0 >= -kGuard && fy1 <= b.H + kGuard)) return false;
    const int X0 = iround(fx0 * 256), X1 = iround(fx1 * 256), Y0 = iround(fy0 * 256), Y1 = iround(fy1 * 256);
    const int rx0 = (X0 + 127) >> 8, rx1 = (X1 + 127) >> 8, ry0 = (Y0 + 127) >> 8, ry1 = (Y1 + 127) >> 8;
    const int x0 = max_(rx0, c.cx0), x1 = min_(rx1, c.cx1), y0 = max_(ry0, c.cy0), y1 = min_(ry1, c.cy1);
    if (x0 >= x1 || y0 >= y1) return true;   // covers no pixel centre

    const ImU32 vc = tl->col;
    uint32_t color = col_to_bgra(vc);
    int a15 = a8_to_a15(vc >> 24);
    const SoftTex* tex = c.tex;
    uint8_t mode;
    PrimRect r;   // texture fields only
    r.ox = r.oy = 0;
    r.tx = r.txx = r.txy = r.ty = r.tyx = r.tyy = 0;
    const bool uv_const = !tex || (tl->uv.x == tr->uv.x && tl->uv.x == bl->uv.x && tl->uv.x == br->uv.x &&
                                   tl->uv.y == tr->uv.y && tl->uv.y == bl->uv.y && tl->uv.y == br->uv.y);
    if (uv_const) {
        if (tex) {
            const bool cov = tex->bpp == 1 && !tex->color;
            if (ch.uv_tex != tex || ch.uv_u != tl->uv.x || ch.uv_v != tl->uv.y) {
                const int fx = tex_fixed(tl->uv.x * tex->w - 0.5f, tex->w), fy = tex_fixed(tl->uv.y * tex->h - 0.5f, tex->h);
                if (cov) ch.uv_t4[0] = sample_cov(tex, fx, fy);
                else sample_bgra(tex->color ? tex->color : tex, fx, fy, ch.uv_t4);
                ch.uv_tex = tex; ch.uv_u = tl->uv.x; ch.uv_v = tl->uv.y;
            }
            if (cov) {
                a15 = (int)((vc >> 24) * (double)ch.uv_t4[0] * (32767.0 / (255.0 * 255.0 * 65536.0)) + 0.5);
            } else {
                const int* t4 = ch.uv_t4;
                const int cb = color & 255, cg = (color >> 8) & 255, cr = (color >> 16) & 255;
                color = (uint32_t)((cb * t4[0] + 127) / 255) | (uint32_t)((cg * t4[1] + 127) / 255) << 8 |
                        (uint32_t)((cr * t4[2] + 127) / 255) << 16 | 0xFF000000u;
                a15 = (int)((vc >> 24) * t4[3] * (32767.0 / 65025.0) + 0.5);
            }
        }
        if (a15 <= 0) return true;
        mode = a15 >= 32767 ? RM_OPAQUE : RM_SOLID;
    } else {
        // Texel coordinates: affine over the rectangle (parallelogram check), then classify.
        const float W = (float)tex->w, H = (float)tex->h;
        const float tol = 1.0f / 64;
        if (fabsf((br->uv.x - tr->uv.x - bl->uv.x + tl->uv.x) * W) > tol || fabsf((br->uv.y - tr->uv.y - bl->uv.y + tl->uv.y) * H) > tol)
            return false;
        auto snap = [](float v) { return (float)iround(v * 256.0f) * (1.0f / 256.0f); };   // as GPUs do
        const float sx0 = snap(fx0), sy0 = snap(fy0), sw = snap(fx1) - sx0, sh = snap(fy1) - sy0;
        if (sw <= 0 || sh <= 0) return true;
        const float isw = 1.0f / sw, ish = 1.0f / sh;
        r.txx = (tr->uv.x - tl->uv.x) * W * isw; r.txy = (bl->uv.x - tl->uv.x) * W * ish;
        r.tyx = (tr->uv.y - tl->uv.y) * H * isw; r.tyy = (bl->uv.y - tl->uv.y) * H * ish;
        r.tx = tl->uv.x * W - 0.5f + r.txx * (rx0 + 0.5f - sx0) + r.txy * (ry0 + 0.5f - sy0);
        r.ty = tl->uv.y * H - 0.5f + r.tyx * (rx0 + 0.5f - sx0) + r.tyy * (ry0 + 0.5f - sy0);
        if (tex->bpp == 4) {
            mode = RM_RGBA;
        } else if (r.txy == 0 && r.tyx == 0) {
            mode = RM_SEP;
            if (fabsf(r.txx - 1) < 1e-5f && fabsf(r.tyy - 1) < 1e-5f) {   // 1:1
                const int TX = (int)ffloor(r.tx * 256 + 0.5f), TY = (int)ffloor(r.ty * 256 + 0.5f);
                const int lastx = TX + 256 * (rx1 - 1 - rx0), lasty = TY + 256 * (ry1 - 1 - ry0);
                if (TX >= -256 && TY >= -256 && lastx <= tex->w * 256 && lasty <= tex->h * 256) {   // no clamping needed
                    r.ox = TX - 256 * rx0;
                    r.oy = TY - 256 * ry0;
                    mode = ((r.ox | r.oy) & 255) == 0 ? RM_COPY : RM_FRAC;
                }
            }
        } else if (r.txx == 0 && r.tyx == 0) {
            mode = RM_ROWS;
        } else {
            return false;
        }
        if (mode != RM_COPY && mode != RM_RGBA && tex->dark) {   // filtering may mix in non-white texels
            const float ex = (float)(rx1 - 1 - rx0), ey = (float)(ry1 - 1 - ry0);
            const float xs[4] = {r.tx, r.tx + r.txx * ex, r.tx + r.txy * ey, r.tx + r.txx * ex + r.txy * ey};
            const float ys[4] = {r.ty, r.ty + r.tyx * ex, r.ty + r.tyy * ey, r.ty + r.tyx * ex + r.tyy * ey};
            if (tex_dark(tex, min_(min_(xs[0], xs[1]), min_(xs[2], xs[3])), max_(max_(xs[0], xs[1]), max_(xs[2], xs[3])),
                         min_(min_(ys[0], ys[1]), min_(ys[2], ys[3])), max_(max_(ys[0], ys[1]), max_(ys[2], ys[3])))) {
                mode = RM_RGBA;
                tex = tex->color;
            }
        }
        if (a15 <= 0) return true;
    }

    uint32_t ref;
    const bool shortp = mode == RM_OPAQUE || mode == RM_SOLID || mode == RM_COPY || mode == RM_FRAC;
    PrimRect* p = arena_push<PrimRect>(ch, ref, shortp ? kRectShort : sizeof(PrimRect));
    p->type = PT_RECT;
    p->mode = mode;
    p->x0 = (int16_t)x0; p->y0 = (int16_t)y0; p->x1 = (int16_t)x1; p->y1 = (int16_t)y1;
    p->pad0 = 0;
    p->color = color;
    p->a15 = a15;
    p->ox = r.ox; p->oy = r.oy;
    p->rx = rx0; p->ry = ry0;
    p->pad1 = 0;
    p->tex = uv_const ? nullptr : tex;
    if (!shortp) {
        p->tx = r.tx; p->txx = r.txx; p->txy = r.txy;
        p->ty = r.ty; p->tyx = r.tyx; p->tyy = r.tyy;
        p->pad2[0] = p->pad2[1] = 0;
    }
    ++ch.rects;
    bin_rect(b, ch, ref, x0, y0, x1, y1, mode == RM_OPAQUE, mode <= RM_SOLID ? 1 : mode == RM_RGBA ? 20 : 3);
    return true;
}

// Emits a convex polygon (vertices snapped to 1/256 px, wound `sign`) and bins it. Colour and
// constant alpha from V0 (with its texel folded in), or, for a strip, rgb from attr_col and
// alpha/coverage from attr (see setup_strip).
bool emit_poly(Backend& b, Chunk& ch, const CmdInfo& c, const int* X, const int* Y, int mm, int sign, const ImDrawVert* V0,
               const PolyAttr* attr, uint8_t amode = PA_CONST, const float* attr_col = nullptr)
{
    // Bounding box: pixel centres 256 p + 128 within [min, max].
    int Xmin = X[0], Xmax = X[0], Ymin = Y[0], Ymax = Y[0];
    for (int k = 1; k < mm; ++k) { Xmin = min_(Xmin, X[k]); Xmax = max_(Xmax, X[k]); Ymin = min_(Ymin, Y[k]); Ymax = max_(Ymax, Y[k]); }
    const int x0 = max_((Xmin + 127) >> 8, c.cx0), x1 = min_(((Xmax - 128) >> 8) + 1, c.cx1);
    const int y0 = max_((Ymin + 127) >> 8, c.cy0), y1 = min_(((Ymax - 128) >> 8) + 1, c.cy1);
    if (x0 >= x1 || y0 >= y1) return true;
    // Colour and alpha exactly as setup_tri computes them for each triangle (constant planes).
    float col[4];
    if (attr) {
        col[0] = attr_col[0]; col[1] = attr_col[1]; col[2] = attr_col[2]; col[3] = 255.0f;
    } else {
        FVert f = fvert(b, *V0);
        for (int k = 0; k < 4; ++k) col[k] = f.c[k];
        if (const SoftTex* tex = c.tex) {
            const int tfx = tex_fixed(V0->uv.x * tex->w - 0.5f, tex->w), tfy = tex_fixed(V0->uv.y * tex->h - 0.5f, tex->h);
            if (tex->bpp == 1 && !tex->color) {
                col[3] *= sample_cov(tex, tfx, tfy) * (1.0f / (255.0f * 65536.0f));
            } else {
                int t4[4];
                sample_bgra(tex->color ? tex->color : tex, tfx, tfy, t4);
                for (int k = 0; k < 4; ++k) col[k] *= t4[k] * (1.0f / 255);
            }
        }
    }
    if (col[3] <= 0) return true;
    const int a15 = attr ? 0 : clamp_(iround((float)(col[3] * (32767.0 / 255.0))), 0, 32767);
    if (!attr && a15 == 0) return true;
    // Edges, wound so that inside is E >= 0.
    PolyEdge e[kPolyMax];
    int ne = 0;
    for (int k = 0; k < mm; ++k) {
        int a = k, bb = (k + 1) % mm;
        if (sign < 0) { a = (k + 1) % mm; bb = k; }   // reversed: positive winding
        if (X[a] == X[bb] && Y[a] == Y[bb]) continue;
        const int32_t A = Y[a] - Y[bb], B = X[bb] - X[a];
        int64_t C = (int64_t)(Y[bb] - Y[a]) * X[a] - (int64_t)(X[bb] - X[a]) * Y[a];
        if (!(A > 0 || (A == 0 && B > 0))) C -= 1;
        const int ylo = min_(Y[a], Y[bb]), yhi = max_(Y[a], Y[bb]);
        e[ne++] = PolyEdge{A, B, (128 * (int64_t)A + 128 * (int64_t)B + C) >> 8, (ylo + 127) >> 8, (yhi - 128) >> 8, {0, 0}};
    }
    uint32_t ref;
    const size_t bytes = sizeof(PrimPoly) + (attr ? sizeof(PolyAttr) : 0) + ((ne * sizeof(PolyEdge) + 15) & ~(size_t)15);
    const size_t off = ch.arena.size;
    ch.arena.resize(off + bytes);
    ref = (uint32_t)(off >> 4);
    PrimPoly* p = (PrimPoly*)(ch.arena.data + off);
    p->type = PT_POLY;
    p->n = (uint8_t)ne;
    p->x0 = (int16_t)x0; p->y0 = (int16_t)y0; p->x1 = (int16_t)x1; p->y1 = (int16_t)y1;
    p->color = (uint32_t)iround(col[0]) | (uint32_t)iround(col[1]) << 8 | (uint32_t)iround(col[2]) << 16 | 0xFF000000u;
    p->a15 = a15;
    p->amode = attr ? amode : PA_CONST;
    if (attr) {
        PolyAttr* pa = (PolyAttr*)(p + 1);
        *pa = *attr;
    }
    memcpy((void*)poly_edges(*p), e, ne * sizeof(PolyEdge));
    ++ch.polys;
    // Bin: skip tiles outside an edge; flag tiles the polygon covers.
    const bool occl = !attr && a15 == 32767 && !(b.debug & ImGuiSoftDebugFlags_NoOcclusion);
    const int tx0 = b.tile_col(x0), tx1 = b.tile_col(x1 - 1), ty0 = y0 >> kTileShift, ty1 = (y1 - 1) >> kTileShift;
    for (int ty = ty0; ty <= ty1; ++ty)
        for (int tx = tx0; tx <= tx1; ++tx) {
            const int px0 = b.col_x0(tx), px1 = b.col_x1(tx), py0 = ty << kTileShift, py1 = min_(py0 + kTile, b.H);
            const int qx0 = max_(px0, x0), qx1 = min_(px1, x1) - 1, qy0 = max_(py0, y0), qy1 = min_(py1, y1) - 1;
            bool miss = false, all = x0 <= px0 && x1 >= px1 && y0 <= py0 && y1 >= py1;
            for (int k = 0; k < ne && !miss; ++k) {
                const int64_t base = e[k].C;
                const int64_t hi = base + (int64_t)e[k].A * (e[k].A > 0 ? qx1 : qx0) + (int64_t)e[k].B * (e[k].B > 0 ? qy1 : qy0);
                const int64_t lo = base + (int64_t)e[k].A * (e[k].A > 0 ? qx0 : qx1) + (int64_t)e[k].B * (e[k].B > 0 ? qy0 : qy1);
                miss = hi < 0;
                all &= lo >= 0;
            }
            if (miss) continue;
            const int tile = ty * b.tiles_x + tx;
            if (all && occl) {
                ch.head[tile] = ch.tail[tile] = kNone;
                ch.occluded[tile] = 1;
                ch.cost[tile] = 0;
            }
            bin_add(ch, tile, ref | (all ? kCovers : 0), px_cost(qx1 - qx0 + 1, qy1 - qy0 + 1, 2));
        }
    return true;
}

// Two triangles A P B and B Q A (X, Y, f in cycle order A P B Q) of one rgb with constant uv as
// one PA_TWO polygon: the quad's outer edges, and per pixel the alpha plane of the triangle that
// owns it (the shared diagonal's edge function under the top-left rule, oriented towards P).
// Planes as setup_tri computes them (but relative to the quad's first pixel: rounding may differ
// by 1 from the triangles). ka: alpha scale (32767 / 255 times constant texel coverage).
bool emit_pair(Backend& b, Chunk& ch, const CmdInfo& c, const int* X, const int* Y, const FVert* f, int sign, double ka, const float* rgbf)
{
    if (f[0].c[3] <= 0 && f[1].c[3] <= 0 && f[2].c[3] <= 0 && f[3].c[3] <= 0) return true;   // invisible
    int Xmin = X[0], Ymin = Y[0];
    for (int k = 1; k < 4; ++k) { Xmin = min_(Xmin, X[k]); Ymin = min_(Ymin, Y[k]); }
    PolyAttr pa{};
    pa.rx = (Xmin + 127) >> 8;
    pa.ry = (Ymin + 127) >> 8;
    auto plane = [&](int i0, int i1, int i2, float& v, float& vdx, float& vdy) {
        const double px0 = X[i0] / 256.0, py0 = Y[i0] / 256.0;
        const double e1x = X[i1] / 256.0 - px0, e1y = Y[i1] / 256.0 - py0, e2x = X[i2] / 256.0 - px0, e2y = Y[i2] / 256.0 - py0;
        const double inv = 1.0 / (e1x * e2y - e2x * e1y);
        const double f0 = f[i0].c[3] * ka, f1 = f[i1].c[3] * ka, f2 = f[i2].c[3] * ka;
        const double dx = ((f1 - f0) * e2y - (f2 - f0) * e1y) * inv;
        const double dy = ((f2 - f0) * e1x - (f1 - f0) * e2x) * inv;
        v = (float)(f0 + dx * (pa.rx + 0.5 - px0) + dy * (pa.ry + 0.5 - py0));
        vdx = (float)dx;
        vdy = (float)dy;
    };
    plane(0, 1, 2, pa.a0, pa.adx, pa.ady);   // A P B
    plane(2, 3, 0, pa.b0, pa.bdx, pa.bdy);   // B Q A
    // Diagonal A-B oriented with P on the inside, as triangle A P B's own edge.
    int a = 0, bb = 2;
    {
        const int64_t e = (int64_t)(Y[a] - Y[bb]) * (X[1] - X[a]) + (int64_t)(X[bb] - X[a]) * (Y[1] - Y[a]);
        if (e < 0) { a = 2; bb = 0; }
    }
    const int32_t A = Y[a] - Y[bb], B = X[bb] - X[a];
    int64_t C = (int64_t)(Y[bb] - Y[a]) * X[a] - (int64_t)(X[bb] - X[a]) * Y[a];
    if (!(A > 0 || (A == 0 && B > 0))) C -= 1;
    pa.dA = A; pa.dB = B; pa.dC = (128 * (int64_t)A + 128 * (int64_t)B + C) >> 8;
    emit_poly(b, ch, c, X, Y, 4, sign, nullptr, &pa, PA_TWO, rgbf);
    return true;
}

// Two triangles sharing an edge that form a convex quad of one rgb whose alpha (and coverage
// texel) varies along one axis only: the segments of anti-aliased lines (textured or not) and
// fill fringes on straight sides, i.e. window borders. One polygon with a per-column or per-row
// alpha table instead of two thin triangles that redo the edge setup on every row. Coverage is
// the triangles' (the shared diagonal is split by the top-left rule); values can differ from
// the triangle path by rounding (one plane instead of two). False: not such a quad.
// q: the quad's vertices in cycle order A P B Q (the triangles share the diagonal A-B), from
// setup_rect, which has already matched the pair.
bool setup_strip(Backend& b, Chunk& ch, const CmdInfo& c, const ImDrawVert* const* q)
{
    // Cheap reject first (branch-free): an axis-aligned fringe or line pairs its vertices by
    // colour and uv, and each pair shares x (alpha varies with x only) or y; all four share rgb.
    // Rounded corners and diagonals fail here.
    auto eqx = [&](int i, int j) -> bool { return q[i]->pos.x == q[j]->pos.x; };
    auto eqy = [&](int i, int j) -> bool { return q[i]->pos.y == q[j]->pos.y; };
    // The pairs are opposite sides of the quad: (A P, B Q) or (A Q, P B). Positions first: most
    // pairs that get here (fringes of curves) fail on them.
    const bool g1 = ((eqx(0, 1) & eqx(2, 3)) | (eqy(0, 1) & eqy(2, 3))) != 0, g2 = ((eqx(0, 3) & eqx(1, 2)) | (eqy(0, 3) & eqy(1, 2))) != 0;
    auto same = [&](int i, int j) -> bool { return (q[i]->col == q[j]->col) & (q[i]->uv.x == q[j]->uv.x) & (q[i]->uv.y == q[j]->uv.y); };
    bool strip = (g1 | g2) && ((g1 & same(0, 1) & same(2, 3)) | (g2 & same(0, 3) & same(1, 2))) != 0 && !((q[0]->col ^ q[2]->col) & 0x00FFFFFFu);
    // Otherwise a pair (curve fringes): one rgb and one uv for all four vertices, alpha varies.
    auto pair_ok = [&]() -> bool {
        const ImU32 c0 = q[0]->col & 0x00FFFFFFu;
        for (int k = 1; k < 4; ++k)
            if ((q[k]->col & 0x00FFFFFFu) != c0 || q[k]->uv.x != q[0]->uv.x || q[k]->uv.y != q[0]->uv.y) return false;
        return true;
    };
    bool pair = !strip && pair_ok();
    if (!strip && !pair) return false;
    FVert f[4];
    int X[4], Y[4];
    for (int k = 0; k < 4; ++k) {
        f[k] = fvert(b, *q[k]);
        if (!(f[k].x >= -kGuard && f[k].x <= b.W + kGuard && f[k].y >= -kGuard && f[k].y <= b.H + kGuard)) return false;
        X[k] = iround(f[k].x * 256);
        Y[k] = iround(f[k].y * 256);
    }
    // Convex: all four corners turn the same way, and neither triangle is degenerate.
    int sign = 0;
    for (int k = 0; k < 4; ++k) {
        const int a = k, bb = (k + 1) & 3, cc = (k + 2) & 3;
        const int64_t turn = (int64_t)(X[bb] - X[a]) * (Y[cc] - Y[bb]) - (int64_t)(Y[bb] - Y[a]) * (X[cc] - X[bb]);
        const int st = (turn > 0) - (turn < 0);
        if (k == 0 || k == 2) { if (!st) return false; }   // corners P and Q: the two triangles' areas
        if (st && sign && st != sign) return false;
        if (st) sign = st;
    }
    // Texture: constant texel folded into the colour, or a coverage texture with varying uv.
    const SoftTex* tex = c.tex;
    bool uv_var = false;
    float rgbf[3] = {f[0].c[0], f[0].c[1], f[0].c[2]}, amul = 1.0f;
    if (tex) {
        for (int k = 1; k < 4; ++k) uv_var |= f[k].u != f[0].u || f[k].v != f[0].v;
        if (uv_var) {
            if (tex->bpp != 1 || pair) return false;
            float tu0 = FLT_MAX, tu1 = -FLT_MAX, tv0 = FLT_MAX, tv1 = -FLT_MAX;
            for (int k = 0; k < 4; ++k) {
                tu0 = min_(tu0, f[k].u * tex->w - 0.5f); tu1 = max_(tu1, f[k].u * tex->w - 0.5f);
                tv0 = min_(tv0, f[k].v * tex->h - 0.5f); tv1 = max_(tv1, f[k].v * tex->h - 0.5f);
            }
            if (tex_dark(tex, tu0, tu1, tv0, tv1)) return false;
        } else {
            const int tfx = tex_fixed(f[0].u * tex->w - 0.5f, tex->w), tfy = tex_fixed(f[0].v * tex->h - 0.5f, tex->h);
            if (tex->bpp == 1 && !tex->color) {
                amul = sample_cov(tex, tfx, tfy) * (1.0f / (255.0f * 65536.0f));
            } else {
                int t4[4];
                sample_bgra(tex->color ? tex->color : tex, tfx, tfy, t4);
                for (int k = 0; k < 3; ++k) rgbf[k] *= t4[k] * (1.0f / 255);
                amul = t4[3] * (1.0f / 255);
            }
        }
    }
    // Planes from A, P, B (snapped as the edges), relative to the centre of the bbox's first pixel.
    const double ka = 32767.0 / 255.0 * amul;
    if (pair) return emit_pair(b, ch, c, X, Y, f, sign, ka, rgbf);
    int Xmin = X[0], Xmax = X[0], Ymin = Y[0], Ymax = Y[0];
    for (int k = 1; k < 4; ++k) { Xmin = min_(Xmin, X[k]); Xmax = max_(Xmax, X[k]); Ymin = min_(Ymin, Y[k]); Ymax = max_(Ymax, Y[k]); }
    PolyAttr pa{};
    pa.rx = (Xmin + 127) >> 8;
    pa.ry = (Ymin + 127) >> 8;
    const double ex1 = (X[1] - X[0]) / 256.0, ey1 = (Y[1] - Y[0]) / 256.0, ex2 = (X[2] - X[0]) / 256.0, ey2 = (Y[2] - Y[0]) / 256.0;
    const double inv = 1.0 / (ex1 * ey2 - ex2 * ey1);
    const double ox = pa.rx + 0.5 - X[0] / 256.0, oy = pa.ry + 0.5 - Y[0] / 256.0;
    const double qx = (X[3] - X[0]) / 256.0, qy = (Y[3] - Y[0]) / 256.0;
    bool fits = true;
    auto plane = [&](double f0, double f1, double f2, double f3, double tol, float& v, float& vdx, float& vdy) {
        const double dx = ((f1 - f0) * ey2 - (f2 - f0) * ey1) * inv;
        const double dy = ((f2 - f0) * ex1 - (f1 - f0) * ex2) * inv;
        fits &= fabs(f0 + dx * qx + dy * qy - f3) <= tol;   // the fourth vertex is on the same plane
        v = (float)(f0 + dx * ox + dy * oy);
        vdx = (float)dx;
        vdy = (float)dy;
    };
    plane(f[0].c[3] * ka, f[1].c[3] * ka, f[2].c[3] * ka, f[3].c[3] * ka, 0.5, pa.a0, pa.adx, pa.ady);
    if (uv_var) {
        auto tu = [&](int k) { return (double)(f[k].u * tex->w - 0.5f); };
        auto tv = [&](int k) { return (double)(f[k].v * tex->h - 0.5f); };
        plane(tu(0), tu(1), tu(2), tu(3), 1.0 / 2048, pa.u0, pa.udx, pa.udy);
        plane(tv(0), tv(1), tv(2), tv(3), 1.0 / 2048, pa.v0, pa.vdx, pa.vdy);
        pa.tex = tex;
    }
    if (!fits) return !uv_var && pair_ok() && emit_pair(b, ch, c, X, Y, f, sign, ka, rgbf);
    // One axis only (within 1/2 of an alpha step and 1/1024 texel over the bbox).
    const float w = (Xmax - Xmin) / 256.0f + 1, h = (Ymax - Ymin) / 256.0f + 1;
    const bool cols = fabsf(pa.ady) * h < 0.5f && (!uv_var || (fabsf(pa.udy) * h < 1.0f / 1024 && fabsf(pa.vdy) * h < 1.0f / 1024));
    const bool rows = !cols && fabsf(pa.adx) * w < 0.5f && (!uv_var || (fabsf(pa.udx) * w < 1.0f / 1024 && fabsf(pa.vdx) * w < 1.0f / 1024));
    if (!cols && !rows) return !uv_var && pair_ok() && emit_pair(b, ch, c, X, Y, f, sign, ka, rgbf);
    if (cols) { pa.ady = pa.udy = pa.vdy = 0; } else { pa.adx = pa.udx = pa.vdx = 0; }
    emit_poly(b, ch, c, X, Y, 4, sign, nullptr, &pa, cols ? PA_COLS : PA_ROWS, rgbf);
    return true;
}

// A run of triangles (v0, v[i], v[i+1]) of one command, i.e. a fan, that forms a convex polygon
// with constant colour and texel: emitted as one PrimPoly. Exactly the same pixels as the
// triangles: the fan's inner edges partition the polygon under the top-left rule, and the outer
// edges are the triangles' own. Returns the number of triangles consumed (0: not a polygon).
int setup_poly(Backend& b, Chunk& ch, const CmdInfo& c, const ImDrawIdx* t, int avail)
{
    if (avail < 3) return 0;   // one or two triangles: not worth it
    const ImDrawVert* vb = c.vtx;
    const unsigned i0 = t[0];
    int n = 1;   // triangles in the fan
    while (n < avail && n + 2 < kPolyMax && t[n * 3] == i0 && t[n * 3 + 1] == t[n * 3 - 1]) ++n;
    if (n < 3) return 0;
    const ImDrawVert& V0 = vb[i0];
    const int m = n + 2;   // polygon vertices
    unsigned vi[kPolyMax];
    vi[0] = i0;
    vi[1] = t[1];
    for (int k = 0; k < n; ++k) vi[k + 2] = t[k * 3 + 2];
    for (int k = 1; k < m; ++k) {
        const ImDrawVert& v = vb[vi[k]];
        if (v.col != V0.col || (c.tex && (v.uv.x != V0.uv.x || v.uv.y != V0.uv.y))) { n = k - 2; break; }
    }
    if (n < 3) return 0;
    const int mm = n + 2;
    int X[kPolyMax], Y[kPolyMax];
    float fx0 = FLT_MAX, fx1 = -FLT_MAX, fy0 = FLT_MAX, fy1 = -FLT_MAX;
    for (int k = 0; k < mm; ++k) {
        const float x = b.tx(vb[vi[k]].pos.x), y = b.ty(vb[vi[k]].pos.y);
        fx0 = min_(fx0, x); fx1 = max_(fx1, x); fy0 = min_(fy0, y); fy1 = max_(fy1, y);
        X[k] = iround(x * 256);
        Y[k] = iround(y * 256);
    }
    if (!(fx0 >= -kGuard && fx1 <= b.W + kGuard && fy0 >= -kGuard && fy1 <= b.H + kGuard)) return 0;
    // Convex and wound once: every fan triangle and every corner turns the same way (or is
    // degenerate), and the edge directions' x and y signs change at most twice each.
    int sign = 0;
    for (int k = 1; k + 1 < mm; ++k) {
        const int64_t a = (int64_t)(X[k] - X[0]) * (Y[k + 1] - Y[0]) - (int64_t)(Y[k] - Y[0]) * (X[k + 1] - X[0]);
        const int sa = (a > 0) - (a < 0);
        if (sa && sign && sa != sign) return 0;
        if (sa) sign = sa;
    }
    if (!sign) return n;   // all degenerate: nothing to draw
    int xch = 0, ych = 0, lastdx = 0, lastdy = 0;
    for (int k = 0; k < mm; ++k) {
        const int a = k, bb = (k + 1) % mm, cc = (k + 2) % mm;
        const int64_t turn = (int64_t)(X[bb] - X[a]) * (Y[cc] - Y[bb]) - (int64_t)(Y[bb] - Y[a]) * (X[cc] - X[bb]);
        if (turn * sign < 0) return 0;
        const int dx = (X[bb] > X[a]) - (X[bb] < X[a]), dy = (Y[bb] > Y[a]) - (Y[bb] < Y[a]);
        if (dx) { if (lastdx && dx != lastdx) ++xch; lastdx = dx; }
        if (dy) { if (lastdy && dy != lastdy) ++ych; lastdy = dy; }
    }
    if (xch > 2 || ych > 2) return 0;
    emit_poly(b, ch, c, X, Y, mm, sign, &V0, nullptr);
    return n;
}

int chunk_boundary(const Backend& b, int ci)
{
    if (ci <= 0) return 0;
    if (ci >= b.nchunks) return b.total;
    const int t = (int)((int64_t)b.total * ci / b.nchunks);
    // The command containing t; cut at an even triangle of it so quads stay together.
    size_t lo = 0, hi = b.cmds.size;
    while (hi - lo > 1) {
        const size_t mid = (lo + hi) / 2;
        if (b.cmds[mid].first <= t) lo = mid; else hi = mid;
    }
    // Cut only where an ImGui primitive starts: at the first triangle from t on that shares no
    // vertex with the one before it (or at the end of the command). Every pattern (quad, strip,
    // fan) shares vertices between its triangles, so no pattern spans such a cut, and the greedy
    // classification of every triangle is the same whatever the chunk count (thread count).
    const CmdInfo& c = b.cmds[lo];
    if (c.cmd->UserCallback || t <= c.first) return c.first;
    const int end = c.first + c.count;
    int i = t;
    for (; i < end; ++i) {
        const ImDrawIdx* p = c.idx + (size_t)(i - c.first) * 3;
        const ImDrawIdx* q = p - 3;
        bool shared = false;
        for (int u = 0; u < 3; ++u) shared |= (p[u] == q[0]) | (p[u] == q[1]) | (p[u] == q[2]);
        if (!shared) break;
    }
    return i;
}

// Runs of ImGui glyph quads (PrimRectUV: indices a, a+1, a+2, a, a+2, a+3, vertices tl, tr, br,
// bl) that map 1:1 onto an alpha texture: straight to RM_COPY / RM_FRAC, without the generic
// pattern matching. The arithmetic is setup_rect_corners' own, line for line (identical
// output). Returns the triangles consumed (0: the first quad is not such a glyph).
int setup_glyphs(Backend& b, Chunk& ch, const CmdInfo& c, const ImDrawIdx* t, int avail)
{
    const SoftTex* tex = c.tex;
    const ImDrawVert* vb = c.vtx;
    const float W = (float)tex->w, H = (float)tex->h;
    int done = 0;
    for (; done + 1 < avail; done += 2, t += 6) {
        const unsigned a = t[0];
        if (t[1] != a + 1 || t[2] != a + 2 || t[3] != a || t[4] != a + 2 || t[5] != a + 3) break;
        const ImDrawVert *tl = vb + a, *tr = tl + 1, *br = tl + 2, *bl = tl + 3;
        if (!(tl->pos.y == tr->pos.y && tr->pos.x == br->pos.x && br->pos.y == bl->pos.y && bl->pos.x == tl->pos.x &&
              tl->pos.x < tr->pos.x && tl->pos.y < bl->pos.y && tl->col == tr->col && tl->col == br->col && tl->col == bl->col &&
              tl->uv.y == tr->uv.y && tr->uv.x == br->uv.x && br->uv.y == bl->uv.y && bl->uv.x == tl->uv.x && tl->uv.x != tr->uv.x))
            break;
        const float fx0 = b.tx(tl->pos.x), fx1 = b.tx(br->pos.x);
        const float fy0 = b.ty(tl->pos.y), fy1 = b.ty(br->pos.y);
        if (!(fx0 >= -kGuard && fx1 <= b.W + kGuard && fy0 >= -kGuard && fy1 <= b.H + kGuard)) break;
        const int X0 = iround(fx0 * 256), X1 = iround(fx1 * 256), Y0 = iround(fy0 * 256), Y1 = iround(fy1 * 256);
        const int rx0 = (X0 + 127) >> 8, ry0 = (Y0 + 127) >> 8, rx1 = (X1 + 127) >> 8, ry1 = (Y1 + 127) >> 8;
        const int x0 = max_(rx0, c.cx0), x1 = min_(rx1, c.cx1), y0 = max_(ry0, c.cy0), y1 = min_(ry1, c.cy1);
        if (x0 >= x1 || y0 >= y1) continue;   // covers no pixel centre
        const ImU32 vc = tl->col;
        const int a15 = a8_to_a15(vc >> 24);
        if (a15 <= 0) continue;
        auto snap = [](float v) { return (float)iround(v * 256.0f) * (1.0f / 256.0f); };
        const float sx0 = snap(fx0), sy0 = snap(fy0), sw = snap(fx1) - sx0, sh = snap(fy1) - sy0;
        if (sw <= 0 || sh <= 0) continue;
        const float isw = 1.0f / sw, ish = 1.0f / sh;
        const float txx = (tr->uv.x - tl->uv.x) * W * isw, txy = (bl->uv.x - tl->uv.x) * W * ish;
        const float tyx = (tr->uv.y - tl->uv.y) * H * isw, tyy = (bl->uv.y - tl->uv.y) * H * ish;
        if (!(fabsf(txx - 1) < 1e-5f && fabsf(tyy - 1) < 1e-5f)) break;   // scaled: the generic path
        const float tx = tl->uv.x * W - 0.5f + txx * (rx0 + 0.5f - sx0) + txy * (ry0 + 0.5f - sy0);
        const float ty = tl->uv.y * H - 0.5f + tyx * (rx0 + 0.5f - sx0) + tyy * (ry0 + 0.5f - sy0);
        const int TX = (int)ffloor(tx * 256 + 0.5f), TY = (int)ffloor(ty * 256 + 0.5f);
        const int lastx = TX + 256 * (rx1 - 1 - rx0), lasty = TY + 256 * (ry1 - 1 - ry0);
        if (!(TX >= -256 && TY >= -256 && lastx <= tex->w * 256 && lasty <= tex->h * 256)) break;
        const int ox = TX - 256 * rx0, oy = TY - 256 * ry0;
        const uint8_t mode = ((ox | oy) & 255) == 0 ? RM_COPY : RM_FRAC;
        if (mode == RM_FRAC && tex->dark) break;   // may need the colour copy: the generic path
        uint32_t ref;
        PrimRect* p = arena_push<PrimRect>(ch, ref, kRectShort);
        p->type = PT_RECT;
        p->mode = mode;
        p->x0 = (int16_t)x0; p->y0 = (int16_t)y0; p->x1 = (int16_t)x1; p->y1 = (int16_t)y1;
        p->pad0 = 0;
        p->color = col_to_bgra(vc);
        p->a15 = a15;
        p->ox = ox; p->oy = oy;
        p->rx = rx0; p->ry = ry0;
        p->pad1 = 0;
        p->tex = tex;
        ++ch.rects;
        bin_rect(b, ch, ref, x0, y0, x1, y1, false, 3);
    }
    return done;
}

void setup_chunk(Backend& b, int ci)
{
    Chunk& ch = b.chunks[ci];
    ch.arena.size = 0;
    ch.blocks.size = 0;
    ch.rects = ch.tris = ch.polys = ch.entries = 0;
    memset(ch.head, 0xFF, b.ntiles * 4);
    memset(ch.tail, 0xFF, b.ntiles * 4);
    memset(ch.occluded, 0, b.ntiles);
    memset(ch.cost, 0, b.ntiles * 4);
    ch.uv_tex = nullptr;
    const int begin = chunk_boundary(b, ci), end = chunk_boundary(b, ci + 1);
    if (begin >= end) return;
    size_t lo = 0, hi = b.cmds.size;
    while (hi - lo > 1) {
        const size_t mid = (lo + hi) / 2;
        if (b.cmds[mid].first <= begin) lo = mid; else hi = mid;
    }
    const bool rects = !(b.debug & ImGuiSoftDebugFlags_NoRects);
    const bool strips = rects && !(b.debug & ImGuiSoftDebugFlags_NoStrips);
    for (size_t k = lo; k < b.cmds.size && b.cmds[k].first < end; ++k) {
        const CmdInfo& c = b.cmds[k];
        if (c.count == 0 || c.first + c.count <= begin) continue;
        if (c.cx0 >= c.cx1 || c.cy0 >= c.cy1) continue;
        if (c.cmd->UserCallback) {
            uint32_t ref;
            PrimCallback* p = arena_push<PrimCallback>(ch, ref);
            p->type = PT_CALLBACK;
            p->x0 = (int16_t)c.cx0; p->y0 = (int16_t)c.cy0; p->x1 = (int16_t)c.cx1; p->y1 = (int16_t)c.cy1;
            p->list = c.list;
            p->cmd = c.cmd;
            bin_rect(b, ch, ref, c.cx0, c.cy0, c.cx1, c.cy1, false, 8);
            continue;
        }
        const int t0 = max_(begin, c.first) - c.first, t1 = min_(end, c.first + c.count) - c.first;
        const bool glyphs = rects && c.tex && c.tex->bpp == 1;
        for (int i = t0; i < t1;) {
            const ImDrawIdx* t = c.idx + (size_t)i * 3;
            if (glyphs && i + 1 < t1) {
                const int used = setup_glyphs(b, ch, c, t, t1 - i);
                if (used) { i += used; continue; }
            }
            {
                // Strips only where a fan does not continue (setup_poly takes those).
                if (rects && i + 1 < t1 && setup_rect(b, ch, c, t, strips && !(t[3] == t[0] && t[4] == t[2] && i + 2 < t1 && t[6] == t[0]))) { i += 2; continue; }
                if (rects && t[3] == t[0] && t[4] == t[2]) {
                    const int used = setup_poly(b, ch, c, t, t1 - i);
                    if (used) { i += used; continue; }
                }
            }
            setup_tri(b, ch, c, fvert(b, c.vtx[t[0]]), fvert(b, c.vtx[t[1]]), fvert(b, c.vtx[t[2]]));
            ++i;
        }
    }
}

//-------------------------------------------------------------------------------------------------
// Rasterization (tile-local, AVX2)
//-------------------------------------------------------------------------------------------------

// d += mulhrs(s - d, a) on 8 BGRA8 pixels. slo/shi: the source unpacked to 16 bits (as d is);
// a32: per pixel a15 | a15 << 16 (0 leaves the pixel unchanged).
SOFT_INLINE __m256i blend8(__m256i d, __m256i slo, __m256i shi, __m256i a32)
{
    const __m256i z = _mm256_setzero_si256();
    __m256i dlo = _mm256_unpacklo_epi8(d, z), dhi = _mm256_unpackhi_epi8(d, z);
    const __m256i alo = _mm256_unpacklo_epi32(a32, a32), ahi = _mm256_unpackhi_epi32(a32, a32);
    dlo = _mm256_add_epi16(dlo, _mm256_mulhrs_epi16(_mm256_sub_epi16(slo, dlo), alo));
    dhi = _mm256_add_epi16(dhi, _mm256_mulhrs_epi16(_mm256_sub_epi16(shi, dhi), ahi));
    return _mm256_packus_epi16(dlo, dhi);
}

// blend8 on one pixel, same arithmetic (mulhrs: (x * a + 0x4000) >> 15, arithmetic shift).
SOFT_INLINE uint32_t blend1(uint32_t d, uint32_t s, int a15)
{
    uint32_t o = 0;
    for (int c = 0; c < 32; c += 8) {
        const int dc = (d >> c) & 255, sc = (s >> c) & 255;
        o |= (uint32_t)(dc + (((sc - dc) * a15 + 0x4000) >> 15)) << c;
    }
    return o;
}

SOFT_INLINE __m256i dup16(__m256i a) { return _mm256_or_si256(a, _mm256_slli_epi32(a, 16)); }

const __m256i kLane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);

// Lanes g + k in [x0, x1).
SOFT_INLINE __m256i span_mask(int g, int x0, int x1)
{
    return _mm256_and_si256(_mm256_cmpgt_epi32(_mm256_set1_epi32(x1 - g), kLane), _mm256_cmpgt_epi32(kLane, _mm256_set1_epi32(x0 - g - 1)));
}

// Calls f(g, mask) for every group of 8 tile pixels [g, g + 8) overlapping [x0, x1); mask is
// all ones for whole groups.
template <class F> SOFT_INLINE void for_groups(int x0, int x1, F&& f)
{
    const int g0 = x0 & ~7, glast = (x1 - 1) & ~7;
    if (g0 == glast) { f(g0, span_mask(g0, x0, x1)); return; }
    f(g0, span_mask(g0, x0, x1));
    const __m256i all = _mm256_set1_epi32(-1);
    for (int g = g0 + 8; g < glast; g += 8) f(g, all);
    f(glast, span_mask(glast, x0, x1));
}

// Calls f(x, mask) for groups of 8 tile pixels starting at x0 itself (not at a multiple of 8):
// ceil(w / 8) groups instead of up to one more for narrow spans (glyphs: one group per row
// instead of 1.75). Unaligned; the last group may run up to 7 pixels past the row (into the next
// row, or the buffer's padding), with those lanes masked. Linear tile layout only.
template <class F> SOFT_INLINE void for_span8(int x0, int x1, F&& f)
{
    const __m256i all = _mm256_set1_epi32(-1);
    int x = x0;
    for (; x + 8 <= x1; x += 8) f(x, all);
    if (x < x1) f(x, _mm256_cmpgt_epi32(_mm256_set1_epi32(x1 - x), kLane));
}

struct TileCtx
{
    uint32_t* buf;          // kTile x kTile, row stride kTile
    int x0, y0, w, h;       // tile (or band of a tile's rows) in target pixels
    uint16_t* scratch;      // kTile * 4 entries
    int16_t* hrows;         // kHRows * kTile * 4 entries, 32-byte aligned (magnified images)
};

// Coverage (8 x u16 in 0..32767) and vertex alpha -> blend. U: unaligned d.
template <bool U = false>
SOFT_INLINE void blend_cov(uint32_t* d, __m128i cov15, __m256i va15, __m256i mask, __m256i slo, __m256i shi)
{
    __m256i a = _mm256_cvtepu16_epi32(cov15);
    a = _mm256_mulhrs_epi16(a, va15);   // low halves: cov * va, high halves 0
    a = _mm256_and_si256(dup16(a), mask);
    if (_mm256_testz_si256(a, a)) return;
    if constexpr (U) _mm256_storeu_si256((__m256i*)d, blend8(_mm256_loadu_si256((const __m256i*)d), slo, shi, a));
    else _mm256_store_si256((__m256i*)d, blend8(_mm256_load_si256((const __m256i*)d), slo, shi, a));
}

// d += mulhrs(s - d, a) with the alpha already spread over each pixel's four 16-bit channels.
SOFT_INLINE __m256i blend8x(__m256i d, __m256i slo, __m256i shi, __m256i alo, __m256i ahi)
{
    const __m256i z = _mm256_setzero_si256();
    __m256i dlo = _mm256_unpacklo_epi8(d, z), dhi = _mm256_unpackhi_epi8(d, z);
    dlo = _mm256_add_epi16(dlo, _mm256_mulhrs_epi16(_mm256_sub_epi16(slo, dlo), alo));
    dhi = _mm256_add_epi16(dhi, _mm256_mulhrs_epi16(_mm256_sub_epi16(shi, dhi), ahi));
    return _mm256_packus_epi16(dlo, dhi);
}

// Bilinear BGRA8 texture at 8 texel positions, times the source colour (slo/shi, 16-bit channels
// in the blend layout, 0..255) and alpha (va: a15 per 32-bit lane). Output: the modulated colour
// (alpha channel 255) and the alpha spread over each pixel's channels (alo/ahi), ready for blend8x.
// 8.8 fixed point throughout; the vertical weight 65536 is taken as 65535 (1/65536 low at worst).
// Texel position (texel units, float) -> 8.8 fixed point, floor(t * 256 + 0.5) as GPUs round.
SOFT_INLINE __m256i to_q88(__m256 t)
{
    return _mm256_cvttps_epi32(_mm256_floor_ps(_mm256_add_ps(_mm256_mul_ps(t, _mm256_set1_ps(256.0f)), _mm256_set1_ps(0.5f))));
}

SOFT_INLINE void sample_rgba8q(const SoftTex* tex, __m256i fx, __m256i fy, __m256i va, __m256i& slo, __m256i& shi, __m256i& alo, __m256i& ahi)
{
    fx = _mm256_min_epi32(_mm256_max_epi32(fx, _mm256_set1_epi32(-256)), _mm256_set1_epi32(tex->w * 256));
    fy = _mm256_min_epi32(_mm256_max_epi32(fy, _mm256_set1_epi32(-256)), _mm256_set1_epi32(tex->h * 256));
    const __m256i m255 = _mm256_set1_epi32(255);
    const __m256i wx = _mm256_and_si256(fx, m255), wy = _mm256_and_si256(fy, m255);
    const __m256i off = _mm256_add_epi32(_mm256_mullo_epi32(_mm256_srai_epi32(fy, 8), _mm256_set1_epi32(tex->stride)),
                                         _mm256_slli_epi32(_mm256_srai_epi32(fx, 8), 2));
    const int* b0 = (const int*)tex->base;
    const int* b1 = (const int*)(tex->base + tex->stride);
    const __m256i g00 = _mm256_i32gather_epi32(b0, off, 1), g01 = _mm256_i32gather_epi32(b0 + 1, off, 1);
    const __m256i g10 = _mm256_i32gather_epi32(b1, off, 1), g11 = _mm256_i32gather_epi32(b1 + 1, off, 1);
    const __m256i wx1 = dup16(wx), wx0 = dup16(_mm256_sub_epi32(_mm256_set1_epi32(256), wx));
    const __m256i wy1 = dup16(_mm256_slli_epi32(wy, 8)), wy0 = dup16(_mm256_sub_epi32(_mm256_set1_epi32(65535), _mm256_slli_epi32(wy, 8)));
    const __m256i va16 = dup16(va);
    const __m256i z = _mm256_setzero_si256(), k128 = _mm256_set1_epi16(128);
    const __m256i alpha_lane = _mm256_setr_epi8(6, 7, 6, 7, 6, 7, 6, 7, 14, 15, 14, 15, 14, 15, 14, 15,
                                                6, 7, 6, 7, 6, 7, 6, 7, 14, 15, 14, 15, 14, 15, 14, 15);
    auto half_px = [&](bool lo, __m256i src, __m256i& s_out, __m256i& a_out) {
        auto u8 = [&](__m256i g) { return lo ? _mm256_unpacklo_epi8(g, z) : _mm256_unpackhi_epi8(g, z); };
        auto w = [&](__m256i v) { return lo ? _mm256_unpacklo_epi32(v, v) : _mm256_unpackhi_epi32(v, v); };
        const __m256i x0 = w(wx0), x1 = w(wx1);
        const __m256i h0 = _mm256_add_epi16(_mm256_mullo_epi16(u8(g00), x0), _mm256_mullo_epi16(u8(g01), x1));
        const __m256i h1 = _mm256_add_epi16(_mm256_mullo_epi16(u8(g10), x0), _mm256_mullo_epi16(u8(g11), x1));
        const __m256i v = _mm256_add_epi16(_mm256_mulhi_epu16(h0, w(wy0)), _mm256_mulhi_epu16(h1, w(wy1)));   // texel * 256
        // colour: v * src / 255 (src * 257 / 65536), rounded to 0..255; alpha channel 255
        const __m256i c = _mm256_srli_epi16(_mm256_add_epi16(_mm256_mulhi_epu16(v, _mm256_mullo_epi16(src, _mm256_set1_epi16(257))), k128), 8);
        s_out = _mm256_blend_epi16(c, _mm256_set1_epi16(255), 0x88);
        // alpha: texel alpha (8.8) * va / 65280
        const __m256i m = _mm256_mulhi_epu16(_mm256_shuffle_epi8(v, alpha_lane), w(va16));
        a_out = _mm256_add_epi16(m, _mm256_srli_epi16(m, 8));
    };
    half_px(true, slo, slo, alo);
    half_px(false, shi, shi, ahi);
}

SOFT_INLINE void sample_rgba8(const SoftTex* tex, __m256 tx, __m256 ty, __m256i va, __m256i& slo, __m256i& shi, __m256i& alo, __m256i& ahi)
{
    sample_rgba8q(tex, to_q88(tx), to_q88(ty), va, slo, shi, alo, ahi);
}

// RM_RGBA with a separable mapping (images, magnified or not): each row is filtered vertically
// once into a small row of texels (8.8 fixed point x 4 channels, only the texels this tile's
// span uses), then every pixel lerps two neighbours of it, loaded together (16 bytes).
// False if the span needs too many texels (strong minification): use the general path.
bool raster_rgba_sep(const PrimRect& p, const TileCtx& t, int x0, int x1, int y0, int y1, __m256i slo, __m256i shi, __m256i va15)
{
    const SoftTex* tex = p.tex;
    const int g0 = x0 & ~7, gend = (x1 + 7) & ~7;
    alignas(32) int32_t col[kTile];    // texel offset (into vrow, in texels) | weight << 16
    int ix0 = INT32_MAX, ix1 = INT32_MIN;
    int16_t ixs[kTile];
    uint8_t wxs[kTile];
    for (int x = g0; x < gend; ++x) {
        const int xc = clamp_(x, x0, x1 - 1);
        const int f = tex_fixed(p.tx + p.txx * (float)(t.x0 + xc - p.rx), tex->w);
        ixs[x] = (int16_t)(f >> 8);
        wxs[x] = (uint8_t)(f & 255);
        ix0 = min_(ix0, f >> 8);
        ix1 = max_(ix1, f >> 8);
    }
    const int n = ix1 - ix0 + 2;   // texels ix0 .. ix1 + 1
    if (n > 2 * kTile) return false;
    for (int x = g0; x < gend; ++x) col[x] = (ixs[x] - ix0) | (int32_t)wxs[x] << 16;
    alignas(32) uint16_t vrow[(2 * kTile + 2) * 4 + 8];
    const __m256i z = _mm256_setzero_si256(), k128 = _mm256_set1_epi16(128), k255 = _mm256_set1_epi16(255);
    const __m256i alpha_lane = _mm256_setr_epi8(6, 7, 6, 7, 6, 7, 6, 7, 14, 15, 14, 15, 14, 15, 14, 15,
                                                6, 7, 6, 7, 6, 7, 6, 7, 14, 15, 14, 15, 14, 15, 14, 15);
    const __m256i src_lo = _mm256_mullo_epi16(slo, _mm256_set1_epi16(257)), src_hi = _mm256_mullo_epi16(shi, _mm256_set1_epi16(257));
    const __m256i va16 = dup16(va15), valo = _mm256_unpacklo_epi32(va16, va16);   // constant alpha: both halves alike
    auto colour = [&](__m256i v, __m256i src) {
        const __m256i cc = _mm256_srli_epi16(_mm256_add_epi16(_mm256_mulhi_epu16(v, src), k128), 8);
        return _mm256_blend_epi16(cc, k255, 0x88);
    };
    auto alpha = [&](__m256i v, __m256i mm) {
        const __m256i a = _mm256_mulhi_epu16(_mm256_shuffle_epi8(v, alpha_lane), valo);
        return _mm256_and_si256(_mm256_add_epi16(a, _mm256_srli_epi16(a, 8)), mm);
    };
    {
        // Magnified at least 2x vertically: filter each texel row the span uses horizontally
        // once, then each pixel row is a vertical lerp of two of them. The two orders round
        // differently, so the choice depends on the primitive only (not on the rows a tile or
        // band holds): at most kHRows texel rows for any kTile rows.
        int fys[kTile];
        int rlo = INT32_MAX, rhi = INT32_MIN;
        for (int y = y0; y < y1; ++y) {
            fys[y] = tex_fixed(p.ty + p.tyy * (float)(t.y0 + y - p.ry), tex->h);
            rlo = min_(rlo, fys[y] >> 8);
            rhi = max_(rhi, fys[y] >> 8);
        }
        const int nr = rhi - rlo + 2;   // texel rows rlo .. rhi + 1
        if (fabsf(p.tyy) <= 0.5f && nr <= kHRows) {
            int16_t* hb = t.hrows;   // per texel row kTile * 4: per group pixels [0 1 | 4 5], [2 3 | 6 7], texel * 128
            for (int r = 0; r < nr; ++r) {
                const uint8_t* src = tex->base + (ptrdiff_t)(rlo + r) * tex->stride;
                int16_t* h = hb + (size_t)r * kTile * 4;
                for (int g = g0; g < gend; g += 8) {
                    const __m256i c = _mm256_load_si256((const __m256i*)(col + g));
                    const __m256i wx = dup16(_mm256_slli_epi32(_mm256_srli_epi32(c, 16), 7));   // weight << 7
                    auto pair = [&](int j) { return _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(src + (ptrdiff_t)ixs[g + j] * 4))); };
                    auto lerp = [&](__m256i qa, __m256i qb, __m256i w) {   // left texel in low 64 bits, right in high
                        const __m256i l = _mm256_unpacklo_epi64(qa, qb), r2 = _mm256_unpackhi_epi64(qa, qb);
                        return _mm256_add_epi16(_mm256_slli_epi16(l, 7), _mm256_mulhrs_epi16(_mm256_slli_epi16(_mm256_sub_epi16(r2, l), 7), w));
                    };
                    const int k = (g - g0) * 4;
                    _mm256_store_si256((__m256i*)(h + k), lerp(_mm256_set_m128i(pair(4), pair(0)), _mm256_set_m128i(pair(5), pair(1)), _mm256_unpacklo_epi32(wx, wx)));
                    _mm256_store_si256((__m256i*)(h + k + 16), lerp(_mm256_set_m128i(pair(6), pair(2)), _mm256_set_m128i(pair(7), pair(3)), _mm256_unpackhi_epi32(wx, wx)));
                }
            }
            for (int y = y0; y < y1; ++y) {
                const int fy = fys[y];
                const int16_t* h0 = hb + (size_t)((fy >> 8) - rlo) * kTile * 4;
                const int16_t* h1 = h0 + kTile * 4;
                const __m256i wy = _mm256_set1_epi16((short)((fy & 255) << 7));
                uint32_t* row = t.buf + y * kTile;
                for (int g = g0; g < gend; g += 8) {
                    const int k = (g - g0) * 4;
                    auto vlerp = [&](int o) {
                        const __m256i a = _mm256_load_si256((const __m256i*)(h0 + k + o)), b = _mm256_load_si256((const __m256i*)(h1 + k + o));
                        return _mm256_slli_epi16(_mm256_add_epi16(a, _mm256_mulhrs_epi16(_mm256_sub_epi16(b, a), wy)), 1);   // texel * 256
                    };
                    const __m256i m = span_mask(g, x0, x1);
                    const __m256i vlo = vlerp(0), vhi = vlerp(16);
                    __m256i* d = (__m256i*)(row + g);
                    _mm256_store_si256(d, blend8x(_mm256_load_si256(d), colour(vlo, src_lo), colour(vhi, src_hi),
                                                  alpha(vlo, _mm256_unpacklo_epi32(m, m)), alpha(vhi, _mm256_unpackhi_epi32(m, m))));
                }
            }
            return true;
        }
    }
    for (int y = y0; y < y1; ++y) {
        // Vertical filter of texels ix0 .. ix0 + n - 1 into vrow, 7 fractional bits (fits int16 for mulhrs).
        const int fy = tex_fixed(p.ty + p.tyy * (float)(t.y0 + y - p.ry), tex->h);
        const uint8_t* r0 = tex->base + (ptrdiff_t)(fy >> 8) * tex->stride + (ptrdiff_t)ix0 * 4;
        const uint8_t* r1 = r0 + tex->stride;
        const __m256i w0 = _mm256_set1_epi16((short)(256 - (fy & 255))), w1 = _mm256_set1_epi16((short)(fy & 255));
        for (int k = 0; k < n; k += 4) {   // 4 texels per step (may read 3 past: border/slack)
            const __m256i a = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r0 + k * 4)));
            const __m256i b = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r1 + k * 4)));
            const __m256i v = _mm256_add_epi16(_mm256_mullo_epi16(a, w0), _mm256_mullo_epi16(b, w1));   // texel * 256
            _mm256_storeu_si256((__m256i*)(vrow + k * 4), _mm256_srli_epi16(v, 1));
        }
        uint32_t* row = t.buf + y * kTile;
        for (int g = g0; g < gend; g += 8) {
            const __m256i m = span_mask(g, x0, x1);
            const __m256i c = _mm256_load_si256((const __m256i*)(col + g));
            const __m256i wx = dup16(_mm256_slli_epi32(_mm256_srli_epi32(c, 16), 7));   // weight << 7
            auto pair = [&](int j) { return _mm_loadu_si128((const __m128i*)(vrow + (col[g + j] & 0xFFFF) * 4)); };
            // Pixels j and j+4 share a register (lanes), matching the blend layout [0 1 | 4 5], [2 3 | 6 7].
            const __m256i q0 = _mm256_set_m128i(pair(4), pair(0)), q1 = _mm256_set_m128i(pair(5), pair(1));
            const __m256i q2 = _mm256_set_m128i(pair(6), pair(2)), q3 = _mm256_set_m128i(pair(7), pair(3));
            auto lerp = [&](__m256i qa, __m256i qb, __m256i w) {   // left texel in low 64 bits, right in high
                const __m256i l = _mm256_unpacklo_epi64(qa, qb), r = _mm256_unpackhi_epi64(qa, qb);
                return _mm256_add_epi16(l, _mm256_mulhrs_epi16(_mm256_sub_epi16(r, l), w));   // texel * 128
            };
            const __m256i vlo = _mm256_slli_epi16(lerp(q0, q1, _mm256_unpacklo_epi32(wx, wx)), 1);   // texel * 256
            const __m256i vhi = _mm256_slli_epi16(lerp(q2, q3, _mm256_unpackhi_epi32(wx, wx)), 1);
            __m256i* d = (__m256i*)(row + g);
            _mm256_store_si256(d, blend8x(_mm256_load_si256(d), colour(vlo, src_lo), colour(vhi, src_hi),
                                          alpha(vlo, _mm256_unpacklo_epi32(m, m)), alpha(vhi, _mm256_unpackhi_epi32(m, m))));
        }
    }
    (void)z;
    return true;
}

void raster_rect(const PrimRect& p, const TileCtx& t)
{
    const int x0 = max_((int)p.x0, t.x0) - t.x0, x1 = min_((int)p.x1, t.x0 + t.w) - t.x0;
    const int y0 = max_((int)p.y0, t.y0) - t.y0, y1 = min_((int)p.y1, t.y0 + t.h) - t.y0;
    if (x0 >= x1 || y0 >= y1) return;
    const __m256i col = _mm256_set1_epi32((int)p.color);
    const __m256i z = _mm256_setzero_si256();
    const __m256i slo = _mm256_unpacklo_epi8(col, z), shi = _mm256_unpackhi_epi8(col, z);
    const __m256i va15 = _mm256_set1_epi32(p.a15);   // low halves only (high halves of va * 0 = 0)

    switch (p.mode) {
    case RM_OPAQUE:
        for (int y = y0; y < y1; ++y) {
            uint32_t* row = t.buf + y * kTile;
            for_groups(x0, x1, [&](int g, __m256i m) {
                __m256i* d = (__m256i*)(row + g);
                _mm256_store_si256(d, _mm256_blendv_epi8(_mm256_load_si256(d), col, m));
            });
        }
        return;
    case RM_SOLID: {
        const __m256i a = _mm256_set1_epi32(p.a15 | p.a15 << 16);
        for (int y = y0; y < y1; ++y) {
            uint32_t* row = t.buf + y * kTile;
            if (x1 - x0 <= 8 || ((x1 - x0) & 7) == 0)   // fewer groups unaligned
                for_span8(x0, x1, [&](int g, __m256i m) {
                    __m256i* d = (__m256i*)(row + g);
                    _mm256_storeu_si256(d, blend8(_mm256_loadu_si256(d), slo, shi, _mm256_and_si256(a, m)));
                });
            else
                for_groups(x0, x1, [&](int g, __m256i m) {
                    __m256i* d = (__m256i*)(row + g);
                    _mm256_store_si256(d, blend8(_mm256_load_si256(d), slo, shi, _mm256_and_si256(a, m)));
                });
        }
        return;
    }
    case RM_COPY: {
        const SoftTex* tex = p.tex;
        const int dx = t.x0 + (p.ox >> 8), dy = t.y0 + (p.oy >> 8);
        for (int y = y0; y < y1; ++y) {
            uint32_t* row = t.buf + y * kTile;
            const uint8_t* src = tex->base + (ptrdiff_t)(y + dy) * tex->stride + dx;
            auto grp = [&](int g, __m256i m) {
                const __m128i c8 = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(src + g)));
                const __m128i c15 = _mm_or_si128(_mm_slli_epi16(c8, 7), _mm_srli_epi16(c8, 1));
                blend_cov<true>(row + g, c15, va15, m, slo, shi);
            };
            for_span8(x0, x1, grp);
        }
        return;
    }
    case RM_FRAC: {
        const SoftTex* tex = p.tex;
        const int dx = t.x0 + (p.ox >> 8), dy = t.y0 + (p.oy >> 8);
        const int fx = p.ox & 255, fy = p.oy & 255;
        const __m128i wx0 = _mm_set1_epi16((short)(256 - fx)), wx1 = _mm_set1_epi16((short)fx);
        const __m128i wy0 = _mm_set1_epi16((short)((256 - fy) << 8)), wy1 = _mm_set1_epi16((short)(fy << 8));
        for (int y = y0; y < y1; ++y) {
            uint32_t* row = t.buf + y * kTile;
            const uint8_t* s0 = tex->base + (ptrdiff_t)(y + dy) * tex->stride + dx;
            const uint8_t* s1 = s0 + tex->stride;
            auto grp = [&](int g, __m256i m) {
                auto hrow = [&](const uint8_t* s) {   // horizontal lerp, 0..65280
                    const __m128i a = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(s + g)));
                    const __m128i b = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(s + g + 1)));
                    return _mm_add_epi16(_mm_mullo_epi16(a, wx0), _mm_mullo_epi16(b, wx1));
                };
                __m128i v = hrow(s0);   // cov * 256
                if (fy) v = _mm_add_epi16(_mm_mulhi_epu16(v, wy0), _mm_mulhi_epu16(hrow(s1), wy1));
                const __m128i c15 = _mm_add_epi16(_mm_srli_epi16(v, 1), _mm_srli_epi16(v, 9));
                blend_cov<true>(row + g, c15, va15, m, slo, shi);
            };
            for_span8(x0, x1, grp);
        }
        return;
    }
    case RM_SEP: {
        const SoftTex* tex = p.tex;
        // Column table for this tile's span: texel offset and weight.
        int16_t* ix = (int16_t*)t.scratch;
        uint8_t* wx = (uint8_t*)(t.scratch + kTile);
        uint16_t* colcov = t.scratch + 2 * kTile;   // when v is constant
        for (int x = x0; x < x1; ++x) {
            const int f = tex_fixed(p.tx + p.txx * (float)(t.x0 + x - p.rx), tex->w);
            ix[x] = (int16_t)(f >> 8);
            wx[x] = (uint8_t)(f & 255);
        }
        auto cov_at = [&](const uint8_t* r0, int x, int wy) {
            const uint8_t* q = r0 + ix[x];
            const int w = wx[x];
            const int h0 = q[0] * (256 - w) + q[1] * w, h1 = q[tex->stride] * (256 - w) + q[tex->stride + 1] * w;
            return (uint16_t)cov_to_a15(h0 * (256 - wy) + h1 * wy);
        };
        if (p.tyy == 0) {
            // v constant (lines drawn with ImGui's line texture, any direction of u): every row
            // gets the same coverage. The blend alpha of each 8-pixel group is built once.
            const int fy = tex_fixed(p.ty, tex->h);
            const uint8_t* r0 = tex->base + (ptrdiff_t)(fy >> 8) * tex->stride;
            for (int x = x0; x < x1; ++x) colcov[x] = cov_at(r0, x, fy & 255);
            __m256i av[kTile / 8 + 1];
            int gx[kTile / 8 + 1], ng = 0;
            auto mk = [&](int g, __m256i m) {
                __m256i a = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(colcov + g)));
                a = _mm256_and_si256(dup16(_mm256_mulhrs_epi16(a, va15)), m);
                if (!_mm256_testz_si256(a, a)) { av[ng] = a; gx[ng++] = g; }
            };
            for_span8(x0, x1, mk);
            if (ng == 0) return;
            for (int y = y0; y < y1; ++y) {
                uint32_t* row = t.buf + y * kTile;
                for (int k = 0; k < ng; ++k) {
                    __m256i* d = (__m256i*)(row + gx[k]);
                    _mm256_storeu_si256(d, blend8(_mm256_loadu_si256(d), slo, shi, av[k]));
                }
            }
            return;
        }
        alignas(16) uint16_t cv[8];
        for (int y = y0; y < y1; ++y) {
            uint32_t* row = t.buf + y * kTile;
            const int fy = tex_fixed(p.ty + p.tyy * (float)(t.y0 + y - p.ry), tex->h);
            const uint8_t* r0 = tex->base + (ptrdiff_t)(fy >> 8) * tex->stride;
            for_groups(x0, x1, [&](int g, __m256i m) {
                for (int k = 0; k < 8; ++k) {
                    const int x = g + k;
                    cv[k] = (x >= x0 && x < x1) ? cov_at(r0, x, fy & 255) : 0;
                }
                blend_cov(row + g, _mm_load_si128((const __m128i*)cv), va15, m, slo, shi);
            });
        }
        return;
    }
    case RM_ROWS: {
        const SoftTex* tex = p.tex;
        for (int y = y0; y < y1; ++y) {
            const float dy = (float)(t.y0 + y - p.ry);
            const int fx = tex_fixed(p.tx + p.txy * dy, tex->w), fy = tex_fixed(p.ty + p.tyy * dy, tex->h);
            const int c15 = cov_to_a15(sample_cov(tex, fx, fy));
            const int a = (c15 * p.a15 + 16384) >> 15;
            if (a == 0) continue;
            const __m256i a32 = _mm256_set1_epi32(a | a << 16);
            uint32_t* row = t.buf + y * kTile;
            for_groups(x0, x1, [&](int g, __m256i m) {
                __m256i* d = (__m256i*)(row + g);
                _mm256_store_si256(d, blend8(_mm256_load_si256(d), slo, shi, _mm256_and_si256(a32, m)));
            });
        }
        return;
    }
    case RM_RGBA: {
        const SoftTex* tex = p.tex;
        if (p.txy == 0 && p.tyx == 0 && raster_rgba_sep(p, t, x0, x1, y0, y1, slo, shi, va15)) return;
        const __m256 lanef = _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7);
        const __m256 txl = _mm256_mul_ps(_mm256_set1_ps(p.txx), lanef), tyl = _mm256_mul_ps(_mm256_set1_ps(p.tyx), lanef);
        for (int y = y0; y < y1; ++y) {
            uint32_t* row = t.buf + y * kTile;
            const float dy = (float)(t.y0 + y - p.ry);
            for_groups(x0, x1, [&](int g, __m256i m) {
                const float dx = (float)(t.x0 + g - p.rx);
                const __m256 tx = _mm256_add_ps(_mm256_set1_ps(p.tx + p.txx * dx + p.txy * dy), txl);
                const __m256 ty = _mm256_add_ps(_mm256_set1_ps(p.ty + p.tyx * dx + p.tyy * dy), tyl);
                __m256i s0 = slo, s1 = shi, alo, ahi;
                sample_rgba8(tex, tx, ty, _mm256_and_si256(va15, m), s0, s1, alo, ahi);
                __m256i* d = (__m256i*)(row + g);
                _mm256_store_si256(d, blend8x(_mm256_load_si256(d), s0, s1, alo, ahi));
            });
        }
        return;
    }
    }
}


// Bilinear coverage of 8 texel positions (texel units), 0..32767 per 32-bit lane.
SOFT_INLINE __m256i sample_cov8q(const SoftTex* tex, __m256i fx, __m256i fy)
{
    fx = _mm256_min_epi32(_mm256_max_epi32(fx, _mm256_set1_epi32(-256)), _mm256_set1_epi32(tex->w * 256));
    fy = _mm256_min_epi32(_mm256_max_epi32(fy, _mm256_set1_epi32(-256)), _mm256_set1_epi32(tex->h * 256));
    const __m256i ix = _mm256_srai_epi32(fx, 8), iy = _mm256_srai_epi32(fy, 8);
    const __m256i m255 = _mm256_set1_epi32(255), k256i = _mm256_set1_epi32(256);
    const __m256i wx = _mm256_and_si256(fx, m255), wy = _mm256_and_si256(fy, m255);
    const __m256i off = _mm256_add_epi32(_mm256_mullo_epi32(iy, _mm256_set1_epi32(tex->stride)), ix);
    const __m256i g0 = _mm256_i32gather_epi32((const int*)tex->base, off, 1);
    const __m256i g1 = _mm256_i32gather_epi32((const int*)(tex->base + tex->stride), off, 1);
    // (t0, t1) as 16-bit pairs, weights (256 - wx, wx): madd gives the horizontal lerp.
    const __m256i w = _mm256_or_si256(_mm256_sub_epi32(k256i, wx), _mm256_slli_epi32(wx, 16));
    auto pair = [&](__m256i g) { return _mm256_or_si256(_mm256_and_si256(g, m255), _mm256_slli_epi32(_mm256_and_si256(g, _mm256_set1_epi32(0xFF00)), 8)); };
    const __m256i h0 = _mm256_madd_epi16(pair(g0), w), h1 = _mm256_madd_epi16(pair(g1), w);
    const __m256i c = _mm256_add_epi32(_mm256_mullo_epi32(h0, _mm256_sub_epi32(k256i, wy)), _mm256_mullo_epi32(h1, wy));
    return _mm256_add_epi32(_mm256_srli_epi32(c, 9), _mm256_srli_epi32(c, 17));
}

// Linear attributes along a row, 8 pixels at a time, in float, as the planes are stored.
// Attribute plane along a row: (base + step * x) * scale at x = dx + lane, dx the group's first
// pixel relative to the plane's origin. Evaluated per pixel from its own x (not stepped from
// the row's first group), so a pixel's value does not depend on where groups or tiles start.
struct LinF
{
    __m256 x, st, base;
    float sc = 1.0f;
    SOFT_INLINE void prep(float step, float scale = 1.0f)   // per tile (per row if scale varies)
    {
        st = _mm256_set1_ps(step);
        sc = scale;
    }
    SOFT_INLINE void start(float b, float dx)   // per row
    {
        base = _mm256_set1_ps(b);
        x = _mm256_add_ps(_mm256_set1_ps(dx), _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7));
    }
    SOFT_INLINE void next() { x = _mm256_add_ps(x, _mm256_set1_ps(8.0f)); }   // exact: x is an integer
    SOFT_INLINE __m256 value() const
    {
        const __m256 v = _mm256_fmadd_ps(x, st, base);
        return sc != 1.0f ? _mm256_mul_ps(v, _mm256_set1_ps(sc)) : v;
    }
    SOFT_INLINE __m256i round() const { return _mm256_cvtps_epi32(value()); }   // to nearest
    SOFT_INLINE __m256i q88() const { return to_q88(value()); }
};

SOFT_INLINE __m256i sample_cov8(const SoftTex* tex, __m256 tx, __m256 ty) { return sample_cov8q(tex, to_q88(tx), to_q88(ty)); }

template <int MODE>
void raster_tri(const PrimTri& p, const TileCtx& t)
{
    constexpr bool kColor = (MODE & TM_COLOR) != 0, kA8 = (MODE & TM_A8) != 0, kRGBA = (MODE & TM_RGBA) != 0;
    constexpr bool kRow = (MODE & TM_ROWCOV) != 0, kCol = (MODE & TM_COLCOV) != 0;
    const int x0 = max_((int)p.x0, t.x0), x1 = min_((int)p.x1, t.x0 + t.w);
    const int y0 = max_((int)p.y0, t.y0), y1 = min_((int)p.y1, t.y0 + t.h);
    if (x0 >= x1 || y0 >= y1) return;
    // Edges at the centre of (x0, y0); edges that pass the whole box are dropped.
    int32_t E[3], Ap[3], Bp[3];
    for (int k = 0; k < 3; ++k) {
        const int64_t e = (int64_t)p.A[k] * x0 + (int64_t)p.B[k] * y0 + p.C[k];
        const int64_t ex = (int64_t)p.A[k] * (x1 - 1 - x0), ey = (int64_t)p.B[k] * (y1 - 1 - y0);
        if (e + max_(ex, (int64_t)0) + max_(ey, (int64_t)0) < 0) return;
        if (e + min_(ex, (int64_t)0) + min_(ey, (int64_t)0) >= 0) {
            E[k] = 0; Ap[k] = 0; Bp[k] = 0;
        } else {
            E[k] = (int32_t)e; Ap[k] = p.A[k]; Bp[k] = p.B[k];
        }
    }
    const __m256 lanef = _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7), k8 = _mm256_set1_ps(8);
    // Per edge: lane offsets A * lane and the 8-pixel step, and the span bound's start and step
    // per row (q = x where the edge crosses the row; conservative by 2 px, the masks are exact).
    __m256i laneA[3], stepA[3];
    double q0[3], qdy[3];   // double: q0 and qdy can be huge (near-horizontal edges) while q is in the box
    for (int k = 0; k < 3; ++k) {
        laneA[k] = _mm256_mullo_epi32(_mm256_set1_epi32(Ap[k]), kLane);
        stepA[k] = _mm256_set1_epi32(Ap[k] * 8);
        q0[k] = Ap[k] ? (double)x0 - (double)E[k] / (double)Ap[k] : 0.0;
        qdy[k] = Ap[k] ? -(double)Bp[k] / (double)Ap[k] : 0.0;
    }

    const __m256i z = _mm256_setzero_si256();
    const __m256i col = _mm256_set1_epi32((int)p.color);
    const __m256i cslo = _mm256_unpacklo_epi8(col, z), cshi = _mm256_unpackhi_epi8(col, z);
    const __m256i bx0 = _mm256_set1_epi32(x0 - t.x0 - 1), bx1 = _mm256_set1_epi32(x1 - t.x0);
    const __m256i amax = _mm256_set1_epi32(32767);
    LinF av, cv[3];   // attribute steppers (lane offsets set up once per tile)
    LinF uv[2];
    av.prep(p.adx);
    if constexpr (kColor)
        for (int k = 0; k < 3; ++k) cv[k].prep(p.cdx[k]);
    if constexpr (kA8 || kRGBA) {
        uv[0].prep(p.udx);
        uv[1].prep(p.vdx);
    }
    uint16_t* colcov = t.scratch;   // kCol: coverage of each tile column, from the plane at the bbox's first row
    if constexpr (kCol) {
        const float dy = (float)(p.y0 - p.ry);   // the primitive's first row, not the tile's
        for (int x = (x0 - t.x0) & ~7; x < ((x1 - t.x0 + 7) & ~7); ++x) {
            const float dx = (float)(t.x0 + x - p.rx);
            colcov[x] = (uint16_t)cov_to_a15(sample_cov(p.tex, tex_fixed(p.u0 + p.udx * dx + p.udy * dy, p.tex->w), tex_fixed(p.v0 + p.vdx * dx + p.vdy * dy, p.tex->h)));
        }
    }

    for (int y = y0; y < y1; ++y) {
        int32_t er[3];
        int xl = x0, xr = x1;
        bool empty = false;
        for (int k = 0; k < 3; ++k) {
            er[k] = E[k] + Bp[k] * (y - y0);
            if (Ap[k] == 0) { empty |= er[k] < 0; continue; }
            // Crossing of the row; the span is tight to 1e-5 px (q's error is ~1e-7 px: |E| < 2^31
            // in double), the per-pixel masks below decide the boundary pixels exactly. Measured:
            // a 2 px slack made 18-35% of the groups of thin triangles empty.
            double q = q0[k] + qdy[k] * (double)(y - y0);
            q = clamp_(q, (double)(x0 - 2), (double)(x1 + 2));
            if (Ap[k] > 0) xl = max_(xl, (int)dceil(q - 1e-5));
            else xr = min_(xr, (int)dfloor(q + 1e-5) + 1);
        }
        if (empty || xl >= xr) continue;
        uint32_t* row = t.buf + (y - t.y0) * kTile;
        int g = (xl - t.x0) & ~7;
        const int gend = xr - t.x0;
        const int gx_abs = t.x0 + g;
        __m256i ev[3];
        for (int k = 0; k < 3; ++k) ev[k] = _mm256_add_epi32(_mm256_set1_epi32(er[k] + Ap[k] * (gx_abs - x0)), laneA[k]);
        const float dy = (float)(y - p.ry), dx = (float)(gx_abs - p.rx);   // dx: the group's first pixel
        float ascale = 1.0f;
        if constexpr (kRow) {   // one coverage for the row: scale the alpha plane
            const float cdx = (float)(p.x0 - p.rx);   // the primitive's first column, not the tile's
            ascale = (float)sample_cov(p.tex, tex_fixed(p.u0 + p.udx * cdx + p.udy * dy, p.tex->w), tex_fixed(p.v0 + p.vdx * cdx + p.vdy * dy, p.tex->h)) * (1.0f / (255.0f * 65536.0f));
            if (ascale <= 0) continue;
        }
        if constexpr (kRow) av.prep(p.adx, ascale);
        av.start(p.a0 + p.ady * dy, dx);
        if constexpr (kColor)
            for (int k = 0; k < 3; ++k) cv[k].start(p.c0[k] + p.cdy[k] * dy, dx);
        if constexpr (kA8 || kRGBA) {
            uv[0].start(p.u0 + p.udy * dy, dx);
            uv[1].start(p.v0 + p.vdy * dy, dx);
        }
        for (; g < gend; g += 8) {
            const __m256i xs = _mm256_add_epi32(_mm256_set1_epi32(g), kLane);
            const __m256i out = _mm256_or_si256(_mm256_or_si256(ev[0], ev[1]), ev[2]);
            const __m256i inb = _mm256_and_si256(_mm256_cmpgt_epi32(bx1, xs), _mm256_cmpgt_epi32(xs, bx0));
            const __m256i m = _mm256_andnot_si256(_mm256_srai_epi32(out, 31), inb);
            if (!_mm256_testz_si256(m, m)) {
                __m256i a = _mm256_min_epi32(_mm256_max_epi32(av.round(), z), amax);
                __m256i slo = cslo, shi = cshi;
                if constexpr (kColor) {
                    const __m256i k255 = _mm256_set1_epi32(255);
                    const __m256i b = _mm256_min_epi32(_mm256_max_epi32(cv[0].round(), z), k255);
                    const __m256i gg = _mm256_min_epi32(_mm256_max_epi32(cv[1].round(), z), k255);
                    const __m256i r = _mm256_min_epi32(_mm256_max_epi32(cv[2].round(), z), k255);
                    const __m256i s = _mm256_or_si256(_mm256_or_si256(b, _mm256_slli_epi32(gg, 8)),
                                                      _mm256_or_si256(_mm256_slli_epi32(r, 16), _mm256_set1_epi32((int)0xFF000000)));
                    slo = _mm256_unpacklo_epi8(s, z);
                    shi = _mm256_unpackhi_epi8(s, z);
                }
                if constexpr (kA8) {
                    const __m256i c15 = sample_cov8q(p.tex, uv[0].q88(), uv[1].q88());
                    a = _mm256_srli_epi32(_mm256_add_epi32(_mm256_mullo_epi32(a, c15), _mm256_set1_epi32(16384)), 15);
                }
                if constexpr (kCol) {
                    const __m256i c15 = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(colcov + g)));
                    a = _mm256_srli_epi32(_mm256_add_epi32(_mm256_mullo_epi32(a, c15), _mm256_set1_epi32(16384)), 15);
                }
                __m256i* d = (__m256i*)(row + g);
                if constexpr (kRGBA) {
                    __m256i alo, ahi;
                    sample_rgba8q(p.tex, uv[0].q88(), uv[1].q88(), _mm256_and_si256(a, m), slo, shi, alo, ahi);
                    _mm256_store_si256(d, blend8x(_mm256_load_si256(d), slo, shi, alo, ahi));
                } else {
                    a = _mm256_and_si256(dup16(a), m);
                    _mm256_store_si256(d, blend8(_mm256_load_si256(d), slo, shi, a));
                }
            }
            for (int k = 0; k < 3; ++k) ev[k] = _mm256_add_epi32(ev[k], stepA[k]);
            av.next();
            if constexpr (kColor)
                for (int k = 0; k < 3; ++k) cv[k].next();
            if constexpr (kA8 || kRGBA) {
                uv[0].next();
                uv[1].next();
            }
        }
    }
    (void)lanef; (void)k8;
}

// Convex polygon, one colour: exact spans per row from the edges that cross the tile, then a
// solid fill. A tile the polygon covers (kCovers) is a plain fill.
// opaque_color: draw as an opaque fill of this colour instead (0: no; alpha byte 255 otherwise).
void raster_poly(const PrimPoly& p, const TileCtx& t, bool covers, uint32_t opaque_color = 0)
{
    const int x0 = max_((int)p.x0, t.x0), x1 = min_((int)p.x1, t.x0 + t.w);
    const int y0 = max_((int)p.y0, t.y0), y1 = min_((int)p.y1, t.y0 + t.h);
    if (x0 >= x1 || y0 >= y1) return;
    const PolyEdge* e = poly_edges(p);
    // Exact integer spans. Left edges (A > 0) bound xl >= x0 + ceil(-E / A), right edges (A < 0)
    // bound xr <= x0 + floor(E / -A) + 1, with E = E(x0, y). In a convex polygon only the edge whose
    // y span contains the row's centre is decisive (the others' lines lie outside there; at a
    // vertex both neighbours are tested), so each side walks its chain with a cursor and steps
    // the current edge's quotient and remainder per row. Edges that pass the whole tile are
    // dropped; horizontal edges (A == 0) put a whole row in or out.
    struct CEdge { int64_t num, step; int32_t den, r0, r1; };   // num: of row y0; bound = num / den
    CEdge L[kPolyMax], Rt[kPolyMax];
    int32_t hE[kPolyMax], hB[kPolyMax];
    int nl = 0, nr = 0, nh = 0;
    if (!covers)
        for (int k = 0; k < p.n; ++k) {
            const int64_t v = (int64_t)e[k].A * x0 + (int64_t)e[k].B * y0 + e[k].C;
            const int64_t ex = (int64_t)e[k].A * (x1 - 1 - x0), ey = (int64_t)e[k].B * (y1 - 1 - y0);
            if (v + max_(ex, (int64_t)0) + max_(ey, (int64_t)0) < 0) return;
            if (v + min_(ex, (int64_t)0) + min_(ey, (int64_t)0) >= 0) continue;
            const int32_t A = e[k].A, B = e[k].B;
            if (A == 0) { hE[nh] = (int32_t)v; hB[nh] = B; ++nh; continue; }
            if (e[k].r0 > e[k].r1) continue;   // spans no row centre
            CEdge c{A > 0 ? -v : v, A > 0 ? -(int64_t)B : (int64_t)B, A > 0 ? A : -A, e[k].r0, e[k].r1};
            CEdge* arr = A > 0 ? L : Rt;
            int& n = A > 0 ? nl : nr;
            int i = n++;
            while (i > 0 && arr[i - 1].r0 > c.r0) { arr[i] = arr[i - 1]; --i; }   // by first row
            arr[i] = c;
        }
    // Floor division, d > 0, through double: exact for |n| < 2^53 (a non-integer quotient is at
    // least 1 / d from an integer, far more than its rounding error), and much cheaper than a
    // 64-bit integer division. The remainder fixes any off-by-one anyway.
    auto fdiv = [](int64_t n, int64_t d, int64_t& q, int64_t& r) {
        q = (int64_t)dfloor((double)n / (double)d);
        r = n - q * d;
        if (r < 0) { r += d; --q; } else if (r >= d) { r -= d; ++q; }
    };
    // Cursor over one chain: the decisive edge's bound for row y (ceil for left, floor + 1 for
    // right), stepped incrementally while the same edge stays current.
    struct Cursor { int i = 0, cy = INT_MIN; int64_t q = 0, r = 0, sq = 0, sr = 0; };
    Cursor cl, cr;
    auto bound = [&](const CEdge* arr, int n, Cursor& c, int y, bool left, int64_t& out) -> bool {
        while (c.i < n && arr[c.i].r1 < y) { ++c.i; c.cy = INT_MIN; }
        if (c.i >= n || arr[c.i].r0 > y) return false;
        const CEdge& ed = arr[c.i];
        if (c.cy != y) {
            fdiv(ed.num + ed.step * (y - y0), ed.den, c.q, c.r);
            fdiv(ed.step, ed.den, c.sq, c.sr);
        }
        out = left ? c.q + (c.r != 0) : c.q + 1;
        // Next row: branch-free carry.
        c.q += c.sq;
        c.r += c.sr;
        const int64_t over = c.r >= ed.den;
        c.r -= over * ed.den;
        c.q += over;
        c.cy = y + 1;
        if (c.i + 1 < n && arr[c.i + 1].r0 <= y) {   // a vertex row: the next edge too
            const CEdge& e2 = arr[c.i + 1];
            int64_t q2, r2;
            fdiv(e2.num + e2.step * (y - y0), e2.den, q2, r2);
            out = left ? max_(out, q2 + (r2 != 0)) : min_(out, q2 + 1);
        }
        return true;
    };
    const __m256i col = _mm256_set1_epi32((int)(opaque_color ? opaque_color : p.color));
    const __m256i z = _mm256_setzero_si256();
    const __m256i slo = _mm256_unpacklo_epi8(col, z), shi = _mm256_unpackhi_epi8(col, z);
    const __m256i a = _mm256_set1_epi32(p.a15 | p.a15 << 16);
    const bool opaque = p.amode == PA_CONST && (p.a15 == 32767 || opaque_color);
    // Strips: alpha (times texture coverage) per column of the tile, or per row.
    const PolyAttr* pa = p.amode ? poly_attr(p) : nullptr;
    uint16_t* acol = t.scratch;
    auto attr_alpha = [&](__m256 xs, __m256 ys) {
        const __m256 af = _mm256_fmadd_ps(ys, _mm256_set1_ps(pa->ady), _mm256_fmadd_ps(xs, _mm256_set1_ps(pa->adx), _mm256_set1_ps(pa->a0)));
        __m256i a = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(af), z), _mm256_set1_epi32(32767));
        if (pa->tex) {
            const __m256 u = _mm256_fmadd_ps(ys, _mm256_set1_ps(pa->udy), _mm256_fmadd_ps(xs, _mm256_set1_ps(pa->udx), _mm256_set1_ps(pa->u0)));
            const __m256 v = _mm256_fmadd_ps(ys, _mm256_set1_ps(pa->vdy), _mm256_fmadd_ps(xs, _mm256_set1_ps(pa->vdx), _mm256_set1_ps(pa->v0)));
            const __m256i c15 = sample_cov8q(pa->tex, to_q88(u), to_q88(v));
            a = _mm256_srli_epi32(_mm256_add_epi32(_mm256_mullo_epi32(a, c15), _mm256_set1_epi32(16384)), 15);
        }
        return a;
    };
    if (p.amode == PA_COLS) {
        const __m256 ys = _mm256_setzero_ps();
        for (int g = (x0 - t.x0) & ~7; g < x1 - t.x0; g += 8) {
            const __m256 xs = _mm256_cvtepi32_ps(_mm256_add_epi32(kLane, _mm256_set1_epi32(t.x0 + g - pa->rx)));
            const __m256i ga = attr_alpha(xs, ys);
            _mm_storeu_si128((__m128i*)(acol + g), _mm_packus_epi32(_mm256_castsi256_si128(ga), _mm256_extracti128_si256(ga, 1)));
        }
    }
    for (int y = y0; y < y1; ++y) {
        int xl = x0, xr = x1;
        int64_t lim;
        if (nl && bound(L, nl, cl, y, true, lim)) xl = (int)clamp_(lim + x0, (int64_t)x0, (int64_t)x1);
        if (nr && bound(Rt, nr, cr, y, false, lim)) xr = (int)clamp_(lim + x0, (int64_t)x0, (int64_t)x1);
        for (int k = 0; k < nh; ++k)
            if (hE[k] + hB[k] * (y - y0) < 0) xl = xr;
        if (xl >= xr) continue;
        uint32_t* row = t.buf + (y - t.y0) * kTile;
        if (opaque)
            for_groups(xl - t.x0, xr - t.x0, [&](int g, __m256i m) {
                __m256i* d = (__m256i*)(row + g);
                _mm256_store_si256(d, _mm256_blendv_epi8(_mm256_load_si256(d), col, m));
            });
        else if (p.amode == PA_COLS)
            for_groups(xl - t.x0, xr - t.x0, [&](int g, __m256i m) {
                __m256i* d = (__m256i*)(row + g);
                const __m256i ca = _mm256_and_si256(dup16(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(acol + g)))), m);
                _mm256_store_si256(d, blend8(_mm256_load_si256(d), slo, shi, ca));
            });
        else if (p.amode == PA_TWO) {
            // Per pixel the plane of the triangle that owns it (diagonal edge >= 0: the first).
            const float fy = (float)(y - pa->ry);
            const float ba = pa->a0 + pa->ady * fy, bb = pa->b0 + pa->bdy * fy;
            const __m256 adx = _mm256_set1_ps(pa->adx), bdx = _mm256_set1_ps(pa->bdx);
            const int64_t erow = (int64_t)pa->dB * y + pa->dC;
            const __m256i dlane = _mm256_mullo_epi32(_mm256_set1_epi32(pa->dA), kLane);
            for_groups(xl - t.x0, xr - t.x0, [&](int g, __m256i m) {
                const int gx = t.x0 + g;
                const int32_t eg = (int32_t)clamp_((int64_t)pa->dA * gx + erow, (int64_t)-(1 << 30), (int64_t)(1 << 30));
                const __m256i ed = _mm256_add_epi32(_mm256_set1_epi32(eg), dlane);
                const __m256 dx = _mm256_cvtepi32_ps(_mm256_add_epi32(kLane, _mm256_set1_epi32(gx - pa->rx)));
                const __m256 v1 = _mm256_fmadd_ps(dx, adx, _mm256_set1_ps(ba)), v2 = _mm256_fmadd_ps(dx, bdx, _mm256_set1_ps(bb));
                const __m256 v = _mm256_blendv_ps(v1, v2, _mm256_castsi256_ps(ed));   // sign bit: second triangle
                const __m256i av = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(v), z), _mm256_set1_epi32(32767));
                const __m256i am = _mm256_and_si256(dup16(av), m);
                if (_mm256_testz_si256(am, am)) return;
                __m256i* d = (__m256i*)(row + g);
                _mm256_store_si256(d, blend8(_mm256_load_si256(d), slo, shi, am));
            });
        } else if (p.amode == PA_ROWS) {
            const __m256i ra = attr_alpha(_mm256_setzero_ps(), _mm256_set1_ps((float)(y - pa->ry)));
            const __m256i rad = dup16(ra);
            if (_mm256_testz_si256(ra, ra)) continue;
            for_groups(xl - t.x0, xr - t.x0, [&](int g, __m256i m) {
                __m256i* d = (__m256i*)(row + g);
                _mm256_store_si256(d, blend8(_mm256_load_si256(d), slo, shi, _mm256_and_si256(rad, m)));
            });
        } else
            for_groups(xl - t.x0, xr - t.x0, [&](int g, __m256i m) {
                __m256i* d = (__m256i*)(row + g);
                _mm256_store_si256(d, blend8(_mm256_load_si256(d), slo, shi, _mm256_and_si256(a, m)));
            });
    }
}

void raster_callback(const PrimCallback& p, const TileCtx& t)
{
    ImGuiSoftTile tile;
    tile.Pixels = t.buf;
    tile.Stride = kTile;
    tile.X0 = t.x0; tile.Y0 = t.y0; tile.X1 = t.x0 + t.w; tile.Y1 = t.y0 + t.h;
    tile.ClipX0 = max_((int)p.x0, tile.X0); tile.ClipY0 = max_((int)p.y0, tile.Y0);
    tile.ClipX1 = min_((int)p.x1, tile.X1); tile.ClipY1 = min_((int)p.y1, tile.Y1);
    if (tile.ClipX0 >= tile.ClipX1 || tile.ClipY0 >= tile.ClipY1) return;
    t_cb_tile = &tile;
    p.cmd->UserCallback(p.list, p.cmd);
    t_cb_tile = nullptr;
}

SOFT_INLINE __m256i swizzle_rb(__m256i v)
{
    const __m256i sh = _mm256_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
                                        2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
    return _mm256_shuffle_epi8(v, sh);
}

// Writes w pixels of one row of a tile to the target (w a multiple of 8 except possibly at the
// right edge of the target); get(x) gives pixels x .. x + 7. Streaming stores only for whole
// 64-byte lines; the row's partial first and last lines get ordinary stores, or go to edge buffer
// slots (lslot, rslot: the line's 64-byte image) when given. (A partial line streamed is flushed
// as a partial write, and the neighbouring tile writes the rest of that line later: with a target
// that is only 16- or 32-byte aligned, streaming every group made corpus frames 2.5x slower.)
template <class G> SOFT_INLINE void write_row(uint8_t* dst, int w, bool stream, G&& get, uint8_t* lslot = nullptr, uint8_t* rslot = nullptr)
{
    int x = 0;
    if (stream) {
        int h = (int)(((64 - ((uintptr_t)dst & 63)) & 63) >> 2);   // pixels before the first whole line
        h = min_(h, w);
        uint8_t* hd = lslot && h ? lslot + ((uintptr_t)dst & 63) : dst;   // where pixel 0 goes
        for (; x + 8 <= h; x += 8) _mm256_storeu_si256((__m256i*)(hd + x * 4), get(x));
        if (x < h) {
            _mm256_maskstore_epi32((int*)(hd + x * 4), _mm256_cmpgt_epi32(_mm256_set1_epi32(h - x), kLane), get(x));
            x = h;
        }
        const int end = h + ((w - h) & ~15);
        for (; x < end; x += 8) _mm256_stream_si256((__m256i*)(dst + x * 4), get(x));
        if (rslot && x < w) {
            uint8_t* td = rslot - (size_t)end * 4;   // pixel x at rslot + (x - end) * 4
            for (; x + 8 <= w; x += 8) _mm256_storeu_si256((__m256i*)(td + x * 4), get(x));
            if (x < w) _mm256_maskstore_epi32((int*)(td + x * 4), _mm256_cmpgt_epi32(_mm256_set1_epi32(w - x), kLane), get(x));
            return;
        }
    }
    for (; x + 8 <= w; x += 8) _mm256_storeu_si256((__m256i*)(dst + x * 4), get(x));
    if (x < w) _mm256_maskstore_epi32((int*)(dst + x * 4), _mm256_cmpgt_epi32(_mm256_set1_epi32(w - x), kLane), get(x));
}

SOFT_INLINE void store_row(uint8_t* dst, const uint32_t* src, int w, bool rgba, bool stream, uint8_t* ls = nullptr, uint8_t* rs = nullptr)
{
    write_row(dst, w, stream, [&](int x) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(src + x));
        return rgba ? swizzle_rb(v) : v;
    }, ls, rs);
}

SOFT_INLINE void fill_row(uint8_t* dst, __m256i v, int w, bool stream, uint8_t* ls = nullptr, uint8_t* rs = nullptr)
{
    write_row(dst, w, stream, [&](int) { return v; }, ls, rs);
}

// Rows [ry0, ry1) of a tile (a band of a heavy tile, or all of it). A band is drawn as a tile of
// its own rows: every raster path clips to the tile rectangle and computes from absolute
// coordinates, so the pixels are the same as when the whole tile is drawn.
void raster_tile(Backend& b, int tile, int thread, int ry0 = 0, int ry1 = kTile)
{
    const int tx = tile % b.tiles_x, ty = tile / b.tiles_x;
    TileCtx t;
    t.x0 = b.col_x0(tx);
    const int tile_y0 = ty << kTileShift;
    t.y0 = tile_y0 + ry0;
    t.w = b.col_x1(tx) - t.x0;
    t.h = min_(ry1, b.H - tile_y0) - ry0;
    if (t.h <= 0) return;
    t.buf = b.tilebuf + (size_t)thread * kTileBufPx;
    t.scratch = b.scratch.data + (size_t)thread * kTile * 4;
    t.hrows = b.hrows.data + (size_t)thread * kHRows * kTile * 4;
    uint8_t* out = b.target + (size_t)t.y0 * b.stride + (size_t)t.x0 * 4;
    const bool stream = b.stream;
    uint8_t* const lbase = b.edges && tx > 0 ? b.edgebuf.data + ((size_t)(tx - 1) * b.H + t.y0) * 128 + 64 : nullptr;
    uint8_t* const rbase = b.edges && tx + 1 < b.tiles_x ? b.edgebuf.data + ((size_t)tx * b.H + t.y0) * 128 : nullptr;
    auto ls = [&](int y) { return lbase ? lbase + (size_t)y * 128 : nullptr; };
    auto rs = [&](int y) { return rbase ? rbase + (size_t)y * 128 : nullptr; };

    int c0 = 0;
    bool any = false;
    for (int c = 0; c < b.nchunks; ++c) {
        if (b.chunks[c].occluded[tile]) { c0 = c; any = false; }
        any |= b.chunks[c].head[tile] != kNone;
    }
    if (!any) {   // nothing drawn here
        if (!b.clear) return;
        __m256i v = _mm256_set1_epi32((int)b.clear_bgra);
        if (b.rgba_out) v = swizzle_rb(v);
        for (int y = 0; y < t.h; ++y) fill_row(out + (size_t)y * b.stride, v, t.w, stream, ls(y), rs(y));
        if (stream) _mm_sfence();
        return;
    }
    // While the tile is one colour (the clear colour, then full-tile fills over it: window
    // backgrounds) it is kept as that colour only, blended in scalar with the same arithmetic;
    // the buffer is filled when the first other primitive arrives.
    bool uniform = b.clear && !(b.debug & ImGuiSoftDebugFlags_NoUniform);
    uint32_t ucol = b.clear_bgra;
    // When a one-colour tile gets its first other primitive, only the box (tile pixels, x in
    // whole groups) that it and every later primitive touch is filled; the rest of the tile is
    // still ucol and is written out as such. No raster path reads or writes outside its
    // primitive's bounding box (masked lanes of a group keep what is there).
    int bx0 = 0, by0 = 0, bx1 = t.w, by1 = t.h;
    if (b.clear && !uniform) {
        const __m256i v = _mm256_set1_epi32((int)b.clear_bgra);
        for (int i = 0; i < kTile * kTile; i += 8) _mm256_store_si256((__m256i*)(t.buf + i), v);
    } else if (!b.clear) {
        for (int y = 0; y < t.h; ++y) {
            const uint8_t* src = out + (size_t)y * b.stride;
            uint32_t* d = t.buf + y * kTile;
            memcpy(d, src, (size_t)t.w * 4);
            if (b.rgba_out)
                for (int x = 0; x < t.w; x += 8) _mm256_store_si256((__m256i*)(d + x), swizzle_rb(_mm256_load_si256((const __m256i*)(d + x))));
        }
    }
    for (int c = c0; c < b.nchunks; ++c) {
        const Chunk& ch = b.chunks[c];
        for (uint32_t bi = ch.head[tile]; bi != kNone; bi = ch.blocks[bi].next) {
            const BinBlock& blk = ch.blocks[bi];
            for (uint32_t i = 0; i < blk.count; ++i) {
                const uint32_t item = blk.items[i];
                const uint8_t* prim = ch.arena.data + ((size_t)(item & ~kCovers) << 4);
                if (uniform) {
                    const PrimRect& r = *(const PrimRect*)prim;
                    if (prim[0] == PT_RECT && (r.mode == RM_OPAQUE || r.mode == RM_SOLID) && r.x0 <= t.x0 && r.y0 <= t.y0 &&
                        r.x1 >= t.x0 + t.w && r.y1 >= t.y0 + t.h) {
                        ucol = r.mode == RM_OPAQUE ? r.color : blend1(ucol, r.color, r.a15);
                        continue;
                    }
                    if (prim[0] == PT_POLY && (item & kCovers) && ((const PrimPoly*)prim)->amode == PA_CONST) {
                        const PrimPoly& q = *(const PrimPoly*)prim;
                        ucol = q.a15 == 32767 ? q.color : blend1(ucol, q.color, q.a15);
                        continue;
                    }
                    {
                        const __m256i v = _mm256_set1_epi32((int)ucol);
                        // Box of this item and every later one (a callback: the whole tile).
                        int x0 = INT_MAX, y0 = INT_MAX, x1 = INT_MIN, y1 = INT_MIN;
                        uint32_t bj = bi, ij = i;
                        for (int cj = c; cj < b.nchunks; ++cj) {
                            const Chunk& chj = b.chunks[cj];
                            if (cj != c) { bj = chj.head[tile]; ij = 0; }
                            for (; bj != kNone; bj = chj.blocks[bj].next, ij = 0) {
                                const BinBlock& bk = chj.blocks[bj];
                                for (; ij < bk.count; ++ij) {
                                    const PrimRect& q = *(const PrimRect*)(chj.arena.data + ((size_t)(bk.items[ij] & ~kCovers) << 4));
                                    if (q.type == PT_CALLBACK) { x0 = y0 = -(1 << 20); x1 = y1 = 1 << 20; }
                                    x0 = min_(x0, (int)q.x0); y0 = min_(y0, (int)q.y0);
                                    x1 = max_(x1, (int)q.x1); y1 = max_(y1, (int)q.y1);
                                }
                            }
                        }
                        bx0 = max_(x0 - t.x0, 0) & ~7; by0 = max_(y0 - t.y0, 0);
                        bx1 = min_((min_(x1 - t.x0, t.w) + 7) & ~7, t.w); by1 = min_(y1 - t.y0, t.h);
                        for (int y = by0; y < by1; ++y)
                            for (int x = bx0; x < bx1; x += 8) _mm256_store_si256((__m256i*)(t.buf + y * kTile + x), v);
                    }
                    uniform = false;
                    // The first partial fill over a one-colour tile: every pixel under it is ucol, so a
                    // translucent fill is an opaque fill of the blended colour (same arithmetic).
                    if (prim[0] == PT_RECT && r.mode == RM_SOLID) {
                        PrimRect o;
                        memcpy((void*)&o, &r, kRectShort);   // short: the rest is not stored
                        o.mode = RM_OPAQUE;
                        o.color = blend1(ucol, r.color, r.a15);
                        o.a15 = 32767;
                        raster_rect(o, t);
                        continue;
                    }
                    if (prim[0] == PT_POLY && ((const PrimPoly*)prim)->amode == PA_CONST) {
                        const PrimPoly& q = *(const PrimPoly*)prim;
                        raster_poly(q, t, (item & kCovers) != 0, blend1(ucol, q.color, q.a15));
                        continue;
                    }
                }
                switch (prim[0]) {
                case PT_RECT: { raster_rect(*(const PrimRect*)prim, t); break; }
                case PT_POLY: {
                    const PrimPoly& q = *(const PrimPoly*)prim;
                    raster_poly(q, t, (item & kCovers) != 0);
                    break;
                }
                case PT_TRI: {
                    const PrimTri& p = *(const PrimTri*)prim;
                    switch (p.mode) {
                    case 0: raster_tri<0>(p, t); break;
                    case TM_COLOR: raster_tri<TM_COLOR>(p, t); break;
                    case TM_A8: raster_tri<TM_A8>(p, t); break;
                    case TM_A8 | TM_COLOR: raster_tri<TM_A8 | TM_COLOR>(p, t); break;
                    case TM_RGBA: raster_tri<TM_RGBA>(p, t); break;
                    case TM_ROWCOV: raster_tri<TM_ROWCOV>(p, t); break;
                    case TM_ROWCOV | TM_COLOR: raster_tri<TM_ROWCOV | TM_COLOR>(p, t); break;
                    case TM_COLCOV: raster_tri<TM_COLCOV>(p, t); break;
                    case TM_COLCOV | TM_COLOR: raster_tri<TM_COLCOV | TM_COLOR>(p, t); break;
                    default: raster_tri<TM_RGBA | TM_COLOR>(p, t); break;
                    }
                    break;
                }
                default: raster_callback(*(const PrimCallback*)prim, t); break;
                }
            }
        }
    }
    if (uniform) {
        __m256i v = _mm256_set1_epi32((int)ucol);
        if (b.rgba_out) v = swizzle_rb(v);
        for (int y = 0; y < t.h; ++y) fill_row(out + (size_t)y * b.stride, v, t.w, stream, ls(y), rs(y));
    } else if (bx0 == 0 && by0 == 0 && bx1 == t.w && by1 == t.h) {
        for (int y = 0; y < t.h; ++y) store_row(out + (size_t)y * b.stride, t.buf + y * kTile, t.w, b.rgba_out, stream, ls(y), rs(y));
    } else {   // a box in a one-colour tile
        __m256i v = _mm256_set1_epi32((int)ucol);
        if (b.rgba_out) v = swizzle_rb(v);
        for (int y = 0; y < t.h; ++y) {
            uint8_t* d = out + (size_t)y * b.stride;
            if (y < by0 || y >= by1) { fill_row(d, v, t.w, stream, ls(y), rs(y)); continue; }
            // One pass over the row: the cache lines at the box's edges are streamed whole too (three separate
            // writes would leave them partial, written with ordinary stores).
            const uint32_t* src = t.buf + y * kTile;
            const __m256i lo = _mm256_set1_epi32(bx0), hi = _mm256_set1_epi32(bx1);
            write_row(d, t.w, stream, [&](int x) {
                if (x + 8 <= bx0 || x >= bx1) return v;
                __m256i p = _mm256_loadu_si256((const __m256i*)(src + x));
                if (b.rgba_out) p = swizzle_rb(p);
                if (x >= bx0 && x + 8 <= bx1) return p;
                const __m256i xi = _mm256_add_epi32(_mm256_set1_epi32(x), kLane);
                const __m256i in = _mm256_andnot_si256(_mm256_cmpgt_epi32(lo, xi), _mm256_cmpgt_epi32(hi, xi));
                return _mm256_blendv_epi8(v, p, in);
            }, ls(y), rs(y));
        }
    }
    if (stream) _mm_sfence();
}

// Raster work: one item per tile, except that a tile estimated to take more than one thread's
// share of the frame is split into row bands (multiples of 8 rows) drawn by several
// threads. Bands go first, so the dynamic scheduler starts the long work early.
void plan_raster(Backend& b, int threads)
{
    const bool all = (b.debug & ImGuiSoftDebugFlags_SplitTiles) != 0;
    b.work.resize(b.ntiles);
    b.split_tiles = 0;
    if (threads <= 1 && !all) {
        for (int i = 0; i < b.ntiles; ++i) b.work[i] = (uint32_t)i;
        return;
    }
    // Per tile: 4096 (clear and write-out) plus the costs of the chunks from the last one that
    // occludes it. Chunk by chunk, 8 tiles at a time (the work array has room past ntiles).
    b.work.resize(((size_t)b.ntiles + 7) & ~(size_t)7);
    uint32_t* cost = b.work.data;
    const __m256i base = _mm256_set1_epi32(4096);
    for (int i = 0; i < b.ntiles; i += 8) _mm256_storeu_si256((__m256i*)(cost + i), base);
    for (int k = 0; k < b.nchunks; ++k) {
        const Chunk& ch = b.chunks[k];
        int i = 0;
        for (; i + 8 <= b.ntiles; i += 8) {
            const __m256i occ = _mm256_cmpgt_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(ch.occluded + i))), _mm256_setzero_si256());
            const __m256i c = _mm256_blendv_epi8(_mm256_loadu_si256((const __m256i*)(cost + i)), base, occ);
            _mm256_storeu_si256((__m256i*)(cost + i), _mm256_add_epi32(c, _mm256_loadu_si256((const __m256i*)(ch.cost + i))));
        }
        for (; i < b.ntiles; ++i) cost[i] = (ch.occluded[i] ? 4096 : cost[i]) + ch.cost[i];
    }
    uint64_t total = 0;
    for (int tile = 0; tile < b.ntiles; ++tile) total += cost[tile];
    // A tile that alone is more than one thread's share is the critical path. Measured on the
    // corpus: splitting at half a share or never is the same, at an eighth 5 % slower (each band
    // walks the tile's whole list).
    const uint64_t limit = all ? 0 : max_(total / (uint64_t)threads, (uint64_t)16384);
    uint32_t nsplit = 0;
    for (int tile = 0; tile < b.ntiles; ++tile) nsplit += cost[tile] > limit;
    if (nsplit == 0) {
        b.work.resize(b.ntiles);   // drop the padding (a leftover cost would run as a work item)
        for (int i = 0; i < b.ntiles; ++i) b.work[i] = (uint32_t)i;
        return;
    }
    // Split tiles first (their bands), then the others in order. cost[] is overwritten in place:
    // the bands go to a second area past the tiles.
    Vec<uint32_t>& w = b.work;
    w.resize((size_t)b.ntiles * 2 + (size_t)nsplit * (kTile / 8));
    uint32_t* bands = w.data + b.ntiles;
    uint32_t nb = 0, no = 0;
    for (int tile = 0; tile < b.ntiles; ++tile) {
        const uint32_t c = w[tile];
        if (c <= limit) { w[b.ntiles + (size_t)nsplit * (kTile / 8) + no++] = (uint32_t)tile; continue; }
        const int h = min_(kTile, b.H - (tile / b.tiles_x) * kTile);
        const int k = all ? (h + 7) / 8 : (int)min_((uint64_t)(h + 7) / 8, (c + limit - 1) / max_(limit, (uint64_t)1));
        const int rows = ((h + k - 1) / k + 7) & ~7;
        for (int y = 0; y < h; y += rows) bands[nb++] = (uint32_t)tile | (uint32_t)(y >> 3) << 20 | (uint32_t)(min_(y + rows, kTile) >> 3) << 25;
        ++b.split_tiles;
    }
    // Compact: bands, then the other tiles, at the start.
    uint32_t* others = w.data + b.ntiles + (size_t)nsplit * (kTile / 8);
    memmove(w.data, bands, nb * 4);
    memmove(w.data + nb, others, no * 4);
    w.resize(nb + no);
}

// Assemble boundary k's shared lines for rows [y0, y0 + h) from both slots and stream them.
void edge_assemble(Backend& b, int k, int y0, int h)
{
    const size_t xk = (size_t)b.col_x0(k) * 4;
    for (int y = y0; y < y0 + h; ++y) {
        uint8_t* a = b.target + (size_t)y * b.stride + xk;
        const int off = (int)((uintptr_t)a & 63);
        if (!off) continue;   // this row's boundary is on a line: both tiles streamed it
        const uint8_t* sl = b.edgebuf.data + ((size_t)(k - 1) * b.H + y) * 128;
        const __m256i s = _mm256_set1_epi32(off >> 2);
        for (int half = 0; half < 2; ++half) {
            const __m256i from_left = _mm256_cmpgt_epi32(s, _mm256_add_epi32(kLane, _mm256_set1_epi32(half * 8)));
            const __m256i l = _mm256_load_si256((const __m256i*)(sl + half * 32)), r = _mm256_load_si256((const __m256i*)(sl + 64 + half * 32));
            _mm256_stream_si256((__m256i*)(a - off + half * 32), _mm256_blendv_epi8(r, l, from_left));
        }
    }
}

// A raster item wrote rows [ry0, ry1) of its tile: count them at both inner boundaries; the item that completes
// a boundary's tile row (both sides, all bands) assembles its lines.
void edge_done(Backend& b, int tile, int ry0, int ry1)
{
    const int tx = tile % b.tiles_x, ty = tile / b.tiles_x, tile_y0 = ty << kTileShift;
    const int hy = min_(kTile, b.H - tile_y0), h = min_(ry1, hy) - ry0;
    if (h <= 0) return;
    bool any = false;
    for (int k = tx; k <= tx + 1; ++k) {
        if (k == 0 || k == b.tiles_x) continue;
        if (reinterpret_cast<std::atomic<int32_t>*>(b.edge_count(k, ty))->fetch_add(h, std::memory_order_acq_rel) + h == 2 * hy) {
            edge_assemble(b, k, tile_y0, hy);
            any = true;
        }
    }
    if (any) _mm_sfence();
}

SOFT_INLINE void raster_item(Backend& b, uint32_t item, int thread)
{
    const int tile = (int)(item & 0xFFFFF), y0 = (int)((item >> 20) & 31) << 3, y1 = (int)(item >> 25) << 3;
    raster_tile(b, tile, thread, y0, y1 ? y1 : kTile);
    if (b.edges) edge_done(b, tile, y0, y1 ? y1 : kTile);
}

void run_parallel(int n, void (*fn)(void*, int, int), void* ctx)
{
    if (g_hooks.ThreadCount <= 1 || n <= 1 || (g_b->debug & ImGuiSoftDebugFlags_SingleThread)) { for (int i = 0; i < n; ++i) fn(ctx, i, 0); return; }
    if (g_pool) g_pool->parallel_for(n, fn, ctx);
    else g_hooks.ParallelFor(n, fn, ctx, g_hooks.User);
}

double ms_since(std::chrono::steady_clock::time_point t)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

}   // namespace

//-------------------------------------------------------------------------------------------------
// API
//-------------------------------------------------------------------------------------------------

// ImDrawList::AddCallback(ImDrawCallback_ResetRenderState) asks to reset the render state: nothing
// to reset here, so the command is skipped. Since 1.92.8 the backend provides the callback in
// ImGuiPlatformIO (the old constant is obsolete, and gone with IMGUI_DISABLE_OBSOLETE_FUNCTIONS).
#if IMGUI_VERSION_NUM >= 19280
static void reset_render_state(const ImDrawList*, const ImDrawCmd*) {}
static bool is_reset_render_state(ImDrawCallback cb) { return cb == &reset_render_state; }
#else
static bool is_reset_render_state(ImDrawCallback cb) { return cb == ImDrawCallback_ResetRenderState; }
#endif

bool ImGui_ImplSoft_Init(const ImGuiSoftHooks* hooks)
{
    ImGuiIO& io = ImGui::GetIO();
    IM_ASSERT(io.BackendRendererUserData == nullptr && "Already initialized a renderer backend!");
    g_hooks = hooks ? *hooks : ImGuiSoftHooks();
    if (g_hooks.ThreadCount < 1) g_hooks.ThreadCount = max_(1, (int)std::thread::hardware_concurrency());
    if (!g_hooks.ParallelFor && g_hooks.ThreadCount > 1) {   // the built-in pool
        g_pool = new (mem_alloc(sizeof(Pool))) Pool();
        g_pool->start(g_hooks.ThreadCount, g_hooks.SpinMs);
    }
    void* mem = mem_alloc(sizeof(Backend));
    g_b = new (mem) Backend();
    io.BackendRendererUserData = g_b;
    io.BackendRendererName = "imgui_impl_soft";
    io.BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset | ImGuiBackendFlags_RendererHasTextures;
    ImGuiPlatformIO& pio = ImGui::GetPlatformIO();
    pio.Renderer_TextureMaxWidth = pio.Renderer_TextureMaxHeight = 16384;
#if IMGUI_VERSION_NUM >= 19280
    pio.DrawCallback_ResetRenderState = &reset_render_state;
#endif
    return true;
}

void ImGui_ImplSoft_Shutdown()
{
    Backend* b = g_b;
    IM_ASSERT(b && "No renderer backend to shutdown, or already shutdown?");
    for (ImTextureData* td : ImGui::GetPlatformIO().Textures)
        if (td->RefCount == 1 && td->BackendUserData) {
            tex_free((SoftTex*)td->BackendUserData);
            td->SetTexID(ImTextureID_Invalid);
            td->BackendUserData = nullptr;
            td->SetStatus(ImTextureStatus_Destroyed);
        }
    for (int i = 0; i < b->chunk_cap; ++i) b->chunks[i].release();
    mem_free(b->chunks);
    mem_free(b->tilebuf);
    b->cmds.release();
    b->scratch.release();
    b->hrows.release();
    b->edgebuf.release();
    b->edgecnt.release();
    b->work.release();
    b->~Backend();
    mem_free(b);
    g_b = nullptr;
    if (g_pool) { g_pool->stop(); g_pool->~Pool(); mem_free(g_pool); g_pool = nullptr; }
    ImGuiIO& io = ImGui::GetIO();
#if IMGUI_VERSION_NUM >= 19280
    ImGui::GetPlatformIO().DrawCallback_ResetRenderState = nullptr;
#endif
    io.BackendRendererName = nullptr;
    io.BackendRendererUserData = nullptr;
    io.BackendFlags &= ~(ImGuiBackendFlags_RendererHasVtxOffset | ImGuiBackendFlags_RendererHasTextures);
}

void ImGui_ImplSoft_NewFrame()
{
    IM_ASSERT(g_b && "Context or backend not initialized! Did you call ImGui_ImplSoft_Init()?");
    if (g_pool) g_pool->wake();
    else if (g_hooks.Prepare) g_hooks.Prepare(g_hooks.User);
}

void ImGui_ImplSoft_SetDebugFlags(int flags) { if (g_b) g_b->debug = flags; }
const ImGuiSoftStats& ImGui_ImplSoft_GetStats() { return g_b->stats; }
const ImGuiSoftTile* ImGui_ImplSoft_GetCallbackTile() { return t_cb_tile; }

bool ImGui_ImplSoft_CreateTarget(ImGuiSoftTarget* target, int width, int height, ImGuiSoftFormat format)
{
    IM_ASSERT(g_b && "Call ImGui_ImplSoft_CreateTarget() after ImGui_ImplSoft_Init()");
    if (!target || width <= 0 || height <= 0) return false;
    const int stride = (width * 4 + 63) & ~63;
    target->Format = format;
    if (target->OwnedPixels && target->Pixels && target->Width == width && target->Height == height && target->Stride == stride)
        return true;
    ImGui_ImplSoft_DestroyTarget(target);
    void* pixels = mem_alloc((size_t)stride * (size_t)height, 64);
    if (!pixels) return false;
    target->Pixels = pixels;
    target->Width = width;
    target->Height = height;
    target->Stride = stride;
    target->OwnedPixels = true;
    return true;
}

void ImGui_ImplSoft_DestroyTarget(ImGuiSoftTarget* target)
{
    if (!target || !target->OwnedPixels) return;
    mem_free(target->Pixels);
    target->Pixels = nullptr;
    target->Width = target->Height = target->Stride = 0;
    target->OwnedPixels = false;
}

bool ImGui_ImplSoft_GetFrameInfo(ImGuiSoftFrameInfo* out)
{
    const Backend* b = g_b;
    if (!b || !out) return false;
    ImGuiSoftFrameInfo& f = *out;
    f.TilesX = b->tiles_x; f.TilesY = b->tiles_y; f.TileSize = kTile; f.GridOffset = b->gx;
    f.Threads = (b->debug & ImGuiSoftDebugFlags_SingleThread) ? 1 : g_hooks.ThreadCount;
    f.Chunks = b->nchunks;
    f.Commands = (int)b->cmds.size;
    f.RasterItems = (int)b->work.size;
    f.StreamStores = b->stream;
    f.EdgeBuffer = b->edges;
    f.ArenaBytes = f.BinBytes = 0;
    for (int c = 0; c < b->nchunks; ++c) {
        f.ArenaBytes += b->chunks[c].arena.size;
        f.BinBytes += b->chunks[c].blocks.size * sizeof(BinBlock);
    }
    return true;
}

int ImGui_ImplSoft_GetTileInfo(ImGuiSoftTileInfo* out, int max_tiles)
{
    const Backend* b = g_b;
    if (!b) return 0;
    const int n = min_(b->ntiles, max_tiles);
    for (int tile = 0; tile < n; ++tile) {
        ImGuiSoftTileInfo& o = out[tile];
        memset(&o, 0, sizeof o);
        const int tx = tile % b->tiles_x, ty = tile / b->tiles_x;
        o.X0 = b->col_x0(tx); o.X1 = b->col_x1(tx);
        o.Y0 = ty << kTileShift; o.Y1 = min_(o.Y0 + kTile, b->H);
        // As raster_tile and plan_raster see it.
        uint32_t cost = 4096;
        for (int c = 0; c < b->nchunks; ++c) {
            const Chunk& ch = b->chunks[c];
            if (ch.occluded[tile]) { o.FirstChunk = c; cost = 4096; }
            cost += ch.cost[tile];
        }
        o.Cost = cost;
        for (int c = o.FirstChunk; c < b->nchunks; ++c) {
            const Chunk& ch = b->chunks[c];
            o.Chunks += ch.head[tile] != kNone;
            for (uint32_t bi = ch.head[tile]; bi != kNone; bi = ch.blocks[bi].next) {
                const BinBlock& blk = ch.blocks[bi];
                for (uint32_t i = 0; i < blk.count; ++i) {
                    const uint32_t item = blk.items[i];
                    const uint8_t* prim = ch.arena.data + ((size_t)(item & ~kCovers) << 4);
                    const uint8_t type = prim[0];
                    ++o.Entries;
                    if (type == PT_RECT) {
                        const PrimRect& r = *(const PrimRect*)prim;
                        o.Covering += r.x0 <= o.X0 && r.y0 <= o.Y0 && r.x1 >= o.X1 && r.y1 >= o.Y1;
                    } else {
                        o.Covering += (item & kCovers) != 0;
                    }
                    o.Rects += type == PT_RECT; o.Polys += type == PT_POLY; o.Tris += type == PT_TRI; o.Callbacks += type == PT_CALLBACK;
                }
            }
        }
    }
    for (size_t i = 0; i < b->work.size; ++i) {
        const uint32_t w = b->work.data[i];
        if ((w >> 25) && (int)(w & 0xFFFFF) < n) out[w & 0xFFFFF].Bands++;
    }
    return b->ntiles;
}

ImTextureID ImGui_ImplSoft_CreateTexture(const void* rgba, int width, int height, int stride)
{
    if (!stride) stride = width * 4;
    SoftTex* t = tex_alloc(width, height, 4);
    for (int y = 0; y < height; ++y) {
        const uint8_t* s = (const uint8_t*)rgba + (size_t)y * stride;
        uint8_t* d = t->base + (size_t)y * t->stride;
        for (int x = 0; x < width; ++x) {
            d[x * 4 + 0] = s[x * 4 + 2]; d[x * 4 + 1] = s[x * 4 + 1]; d[x * 4 + 2] = s[x * 4 + 0]; d[x * 4 + 3] = s[x * 4 + 3];
        }
    }
    tex_fix_borders(t);
    return (ImTextureID)(intptr_t)t;
}

void ImGui_ImplSoft_DestroyTexture(ImTextureID tex) { tex_free((SoftTex*)(intptr_t)tex); }

void ImGui_ImplSoft_RenderDrawData(ImDrawData* dd, const ImGuiSoftTarget& tg)
{
    Backend& b = *g_b;
    const auto t_start = std::chrono::steady_clock::now();
    if (dd->Textures)
        for (ImTextureData* td : *dd->Textures)
            if (td->Status != ImTextureStatus_OK) update_texture(td);
    if (!tg.Pixels || tg.Width <= 0 || tg.Height <= 0) return;

    // Frame parameters
    b.W = tg.Width;
    b.H = tg.Height;
    b.target = (uint8_t*)tg.Pixels;
    b.stride = tg.Stride ? (size_t)tg.Stride : (size_t)tg.Width * 4;
    b.rgba_out = tg.Format == ImGuiSoftFormat_RGBA8;
    b.clear = tg.Clear;
    b.clear_bgra = col_to_bgra(tg.ClearColor) & 0x00FFFFFFu | (tg.ClearColor & 0xFF000000u);
    b.ox = dd->DisplayPos.x;
    b.oy = dd->DisplayPos.y;
    b.sx = dd->FramebufferScale.x > 0 ? dd->FramebufferScale.x : 1.0f;
    b.sy = dd->FramebufferScale.y > 0 ? dd->FramebufferScale.y : 1.0f;
    {
        const float L = dd->DisplayPos.x, Rr = dd->DisplayPos.x + dd->DisplaySize.x;
        const float T = dd->DisplayPos.y, Bb = dd->DisplayPos.y + dd->DisplaySize.y;
        b.pmx = 2.0f / (Rr - L); b.pcx = (Rr + L) / (L - Rr);
        b.pmy = 2.0f / (T - Bb); b.pcy = (T + Bb) / (Bb - T);
        b.vhw = dd->DisplaySize.x * b.sx * 0.5f;
        b.vhh = dd->DisplaySize.y * b.sy * 0.5f;
    }
    // Tile columns aligned to the target's cache lines: a target that is not 64-byte aligned (16
    // bytes from malloc or std::vector) otherwise has every tile row start and end inside a line
    // that the neighbouring tile, drawn by another thread, also writes (measured: 17 % slower on
    // the corpus than a 64-byte aligned target, 39 % for a 4-byte aligned one). Needs a stride of
    // whole lines, so that every row has the same offset; otherwise the grid stays at 0.
    b.gx = 0;
    if ((b.stride & 63) == 0 && ((uintptr_t)b.target & 3) == 0 && !(b.debug & ImGuiSoftDebugFlags_NoGridAlign)) b.gx = (int)(((uintptr_t)b.target & 63) >> 2);
    // Rows not on cache lines (a stride that is not a multiple of 64 bytes): the edge buffer needs every tile column
    // at least 16 pixels wide, so that a line spans at most two of them; shift the grid if the last one is narrower.
    const bool rows_aligned = (b.stride & 63) == 0 && (((uintptr_t)b.target - (uintptr_t)b.gx * 4) & 63) == 0;
    if (!rows_aligned && (b.W & (kTile - 1)) > 0 && (b.W & (kTile - 1)) < 16) b.gx = 16;
    if (b.debug & ImGuiSoftDebugFlags_GridOffset) b.gx = 40;   // any offset gives the same pixels
    b.tiles_x = (b.W + b.gx + kTile - 1) >> kTileShift;
    // Streaming stores only when every tile row starts on a cache line. Otherwise each tile row has partial lines
    // at both ends, written with ordinary stores (a read for ownership each, and the line shared with the next
    // tile's thread), and mixing those with streamed lines is slower than ordinary stores throughout: live demo,
    // 2558x1440 (stride 64n + 24 bytes), 16 threads 0.521 ms streaming vs 0.479 plain, one thread 3.82 vs 3.64;
    // 1366x768 0.254 vs 0.229. (Streaming the partial lines too, movnti, was slower still: 0.66 vs 0.49 ms in the
    // replay bench.)
    b.stream = !(b.debug & ImGuiSoftDebugFlags_NoStreamStore) && (b.stride & 63) == 0 && (((uintptr_t)b.target - (uintptr_t)b.gx * 4) & 63) == 0;
    b.tiles_y = (b.H + kTile - 1) >> kTileShift;
    b.ntiles = b.tiles_x * b.tiles_y;
    // ... except with the edge buffer, which streams every line whole (needs the clear: a tile that draws nothing
    // must still write its part of the shared lines).
    {
        const int last_w = b.W + b.gx - ((b.tiles_x - 1) << kTileShift);
        b.edges = !b.stream && b.clear && b.tiles_x >= 2 && kTile - b.gx >= 16 && last_w >= 16 && ((uintptr_t)b.target & 3) == 0 &&
                  (b.stride & 3) == 0 && !(b.debug & (ImGuiSoftDebugFlags_NoStreamStore | ImGuiSoftDebugFlags_NoEdgeBuffer));
        if (b.edges) {
            b.stream = true;
            b.edgebuf.resize((size_t)(b.tiles_x - 1) * b.H * 128);
            b.edgecnt.resize((size_t)(b.tiles_x + 1) * b.tiles_y * 16);
            memset(b.edgecnt.data, 0, b.edgecnt.size * 4);
        }
    }

    // Prepass: commands, clip rectangles (truncated, as the D3D/GL backends do), triangle counts.
    b.cmds.size = 0;
    int total = 0;
    for (const ImDrawList* list : dd->CmdLists) {
        for (const ImDrawCmd& cmd : list->CmdBuffer) {
            if (is_reset_render_state(cmd.UserCallback)) continue;
            CmdInfo& c = b.cmds.push();
            c.list = list;
            c.cmd = &cmd;
            c.vtx = list->VtxBuffer.Data + cmd.VtxOffset;
            c.idx = list->IdxBuffer.Data + cmd.IdxOffset;
            c.tex = (const SoftTex*)(intptr_t)cmd.GetTexID();
            const float cx0 = (cmd.ClipRect.x - b.ox) * b.sx, cy0 = (cmd.ClipRect.y - b.oy) * b.sy;
            const float cx1 = (cmd.ClipRect.z - b.ox) * b.sx, cy1 = (cmd.ClipRect.w - b.oy) * b.sy;
            c.cx0 = max_((int)max_(cx0, -1.0f), 0); c.cy0 = max_((int)max_(cy0, -1.0f), 0);
            c.cx1 = min_((int)min_(cx1, (float)b.W), b.W); c.cy1 = min_((int)min_(cy1, (float)b.H), b.H);
            c.first = total;
            c.count = cmd.UserCallback ? 1 : (int)(cmd.ElemCount / 3);
            total += c.count;
        }
    }
    b.total = total;

    // Chunks and per-thread buffers.
    // SingleThread also sets up as one thread would (other chunk boundaries): --check and --replay
    // compare it with the multithreaded frame, so the output must not depend on the boundaries.
    const int threads = (b.debug & ImGuiSoftDebugFlags_SingleThread) ? 1 : g_hooks.ThreadCount;
    // Four chunks per thread (measured with 128 x 128 tiles: 2, 4, 8, 16 are within 1 % except
    // text, 3 % faster at 4; with 64 x 64 tiles 2 was best).
    int nchunks = min_(threads * 4, max_(1, total / 256));
    if (nchunks > b.chunk_cap) {
        Chunk* nc = (Chunk*)mem_alloc(sizeof(Chunk) * nchunks, alignof(Chunk));
        for (int i = 0; i < nchunks; ++i) new (&nc[i]) Chunk();
        if (b.chunks) memcpy((void*)nc, (const void*)b.chunks, sizeof(Chunk) * b.chunk_cap);
        mem_free(b.chunks);
        b.chunks = nc;
        b.chunk_cap = nchunks;
    }
    b.nchunks = nchunks;
    for (int i = 0; i < nchunks; ++i) b.chunks[i].ensure_tiles(b.ntiles);
    if (b.tilebuf_threads < threads) {
        mem_free(b.tilebuf);
        b.tilebuf = (uint32_t*)mem_alloc((size_t)threads * kTileBufPx * 4);
        b.tilebuf_threads = threads;
        b.scratch.resize((size_t)threads * kTile * 4);
        b.hrows.resize((size_t)threads * kHRows * kTile * 4);
    }

    run_parallel(nchunks, [](void*, int i, int) { setup_chunk(*g_b, i); }, nullptr);
    const double setup_ms = ms_since(t_start);
    const auto t_raster = std::chrono::steady_clock::now();
    plan_raster(b, threads);
    run_parallel((int)b.work.size, [](void*, int i, int thread) { raster_item(*g_b, g_b->work[i], thread); }, nullptr);

    ImGuiSoftStats& s = b.stats;
    s.Triangles = total;
    s.Rects = s.Tris = s.Polys = s.BinEntries = 0;
    for (int i = 0; i < nchunks; ++i) {
        s.Rects += b.chunks[i].rects;
        s.Tris += b.chunks[i].tris;
        s.Polys += b.chunks[i].polys;
        s.BinEntries += b.chunks[i].entries;
    }
    s.Tiles = b.ntiles;
    s.SplitTiles = b.split_tiles;
    s.Bands = (int)b.work.size - b.ntiles + b.split_tiles;
    s.EmptyTiles = 0;
    for (int tile = 0; tile < b.ntiles; ++tile) {
        bool any = false;
        for (int i = 0; i < nchunks && !any; ++i) any = b.chunks[i].head[tile] != kNone;
        s.EmptyTiles += !any;
    }
    s.SetupMs = setup_ms;
    s.RasterMs = ms_since(t_raster);
    s.TotalMs = ms_since(t_start);
}
