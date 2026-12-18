// imgui_soft_play: the Dear ImGui demo window on the Win32 platform backend, rendered by
// imgui_impl_soft and presented with GDI, to play with interactively. A second window shows the
// renderer's statistics, debug flags, thread count, and an overlay of the screen tiles (bin
// entries, cost, chunks, row bands...).
//
// Nothing here changes how the backend renders: its timings come from ImGuiSoftStats, measured
// inside ImGui_ImplSoft_RenderDrawData; the tile data is read after it returns
// (ImGui_ImplSoft_GetTileInfo); the overlay is drawn into the framebuffer after that, before
// presenting. The stats window itself is part of the UI being rendered, like the demo window.
//
//   imgui_soft_play [--threads N] [--size WxH] [--overlay N] [--grid]   (F1: show/hide the stats window)
#include <windows.h>
#include <dwmapi.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "imgui.h"
#include "imgui_impl_soft.h"
#include "imgui_impl_win32.h"

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND, UINT, WPARAM, LPARAM);

namespace {

int g_w = 0, g_h = 0;   // client size
bool g_quit = false;

LRESULT CALLBACK wndproc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp)
{
    if (ImGui_ImplWin32_WndProcHandler(hwnd, msg, wp, lp)) return 1;
    switch (msg) {
    case WM_SIZE:
        if (wp != SIZE_MINIMIZED) { g_w = LOWORD(lp); g_h = HIWORD(lp); }
        return 0;
    case WM_DESTROY: g_quit = true; PostQuitMessage(0); return 0;
    case WM_ERASEBKGND: return 1;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

double now_ms()
{
    static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }();
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1000.0 / (double)f.QuadPart;
}

// Rolling history of one value.
struct History
{
    static constexpr int N = 240;
    float v[N] = {};
    int pos = 0, count = 0;
    void add(float x) { v[pos] = x; pos = (pos + 1) % N; count = std::min(count + 1, N); }
    float at(int i) const { return v[(pos - count + i + N) % N]; }   // oldest first
    float mean() const { float s = 0; for (int i = 0; i < count; ++i) s += at(i); return count ? s / count : 0; }
    float max() const { float m = 0; for (int i = 0; i < count; ++i) m = std::max(m, at(i)); return m; }
    float pct(float p) const
    {
        if (!count) return 0;
        float s[N];
        for (int i = 0; i < count; ++i) s[i] = at(i);
        std::sort(s, s + count);
        return s[std::min(count - 1, (int)(p * count))];
    }
};

enum Overlay { OV_NONE, OV_ENTRIES, OV_COST, OV_CHUNKS, OV_SKIPPED, OV_COVERING, OV_TRIS, OV_BANDS, OV_COUNT };
const char* kOverlayNames[OV_COUNT] = {
    "None", "Bin entries drawn", "Cost estimate", "Chunks with entries", "Chunks skipped (occluded)",
    "Covering entries", "Triangles", "Row bands (split tiles)"};

float overlay_value(const ImGuiSoftTileInfo& t, int mode)
{
    switch (mode) {
    case OV_ENTRIES: return (float)t.Entries;
    case OV_COST: return (float)t.Cost;
    case OV_CHUNKS: return (float)t.Chunks;
    case OV_SKIPPED: return (float)t.FirstChunk;
    case OV_COVERING: return (float)t.Covering;
    case OV_TRIS: return (float)t.Tris;
    case OV_BANDS: return (float)t.Bands;
    }
    return 0;
}

// Tints each tile in proportion to its value (one hue, none for 0), draws the tile grid and
// outlines the hovered tile. The framebuffer is BGRA8.
// stride in pixels
void draw_overlay(uint32_t* fb, int w, int h, int stride, const std::vector<ImGuiSoftTileInfo>& tiles, int mode, float vmax,
                  float opacity, bool grid, int hovered)
{
    const int tr = 255, tg = 120, tb = 0;   // tint
    if (mode != OV_NONE && vmax > 0) {
        for (const ImGuiSoftTileInfo& t : tiles) {
            const float v = overlay_value(t, mode);
            if (v <= 0) continue;
            const int a = (int)(256.0f * opacity * std::min(1.0f, v / vmax) + 0.5f);
            for (int y = t.Y0; y < t.Y1; ++y) {
                uint32_t* row = fb + (size_t)y * stride;
                for (int x = t.X0; x < t.X1; ++x) {
                    const uint32_t p = row[x];
                    const int b = p & 255, g = (p >> 8) & 255, r = (p >> 16) & 255;
                    row[x] = 0xFF000000u | (uint32_t)(r + (((tr - r) * a) >> 8)) << 16 | (uint32_t)(g + (((tg - g) * a) >> 8)) << 8 |
                             (uint32_t)(b + (((tb - b) * a) >> 8));
                }
            }
        }
    }
    auto hline = [&](int y, int x0, int x1, uint32_t c) { if (y >= 0 && y < h) for (int x = std::max(x0, 0); x < std::min(x1, w); ++x) fb[(size_t)y * stride + x] = c; };
    auto vline = [&](int x, int y0, int y1, uint32_t c) { if (x >= 0 && x < w) for (int y = std::max(y0, 0); y < std::min(y1, h); ++y) fb[(size_t)y * stride + x] = c; };
    if (grid)
        for (const ImGuiSoftTileInfo& t : tiles) {
            hline(t.Y0, t.X0, t.X1, 0xFF404040u);
            vline(t.X0, t.Y0, t.Y1, 0xFF404040u);
        }
    if (hovered >= 0 && hovered < (int)tiles.size()) {
        const ImGuiSoftTileInfo& t = tiles[hovered];
        for (int k = 0; k < 2; ++k) {
            hline(t.Y0 + k, t.X0, t.X1, 0xFFFFFFFFu);
            hline(t.Y1 - 1 - k, t.X0, t.X1, 0xFFFFFFFFu);
            vline(t.X0 + k, t.Y0, t.Y1, 0xFFFFFFFFu);
            vline(t.X1 - 1 - k, t.Y0, t.Y1, 0xFFFFFFFFu);
        }
    }
}

struct DebugFlag { int bit; const char* name; const char* help; };
const DebugFlag kFlags[] = {
    {ImGuiSoftDebugFlags_NoRects, "No rects", "Draw quads and fans as triangles"},
    {ImGuiSoftDebugFlags_NoOcclusion, "No occlusion", "No tile occlusion culling by opaque rectangles"},
    {ImGuiSoftDebugFlags_NoStreamStore, "No stream stores", "Ordinary stores to the target"},
    {ImGuiSoftDebugFlags_SingleThread, "Single thread", "Ignore ParallelFor, set up as with ThreadCount 1"},
    {ImGuiSoftDebugFlags_NoUniform, "No uniform tiles", "Clear and full-tile fills drawn per pixel"},
    {ImGuiSoftDebugFlags_NoStrips, "No strips", "Anti-aliased line/fringe quads drawn as triangles"},
    {ImGuiSoftDebugFlags_SplitTiles, "Split all tiles", "Raster every tile in bands of 8 rows"},
    {ImGuiSoftDebugFlags_GridOffset, "Grid offset", "Tile columns offset by 40 pixels (uses the edge buffer)"},
    {ImGuiSoftDebugFlags_NoGridAlign, "No grid align", "Tile columns at multiples of 128 even when lines are not"},
    {ImGuiSoftDebugFlags_NoEdgeBuffer, "No edge buffer", "Ordinary stores instead of the edge buffer"},
};

}   // namespace

int WINAPI wWinMain(HINSTANCE, HINSTANCE, LPWSTR, int)
{
    int threads = (int)std::thread::hardware_concurrency(), init_w = 1920, init_h = 1080, overlay = 0;
    bool grid = false;
    for (int i = 1; i < __argc; ++i) {
        const std::wstring a = __wargv[i];
        if (a == L"--threads" && i + 1 < __argc) threads = std::max(1, _wtoi(__wargv[++i]));
        else if (a == L"--size" && i + 1 < __argc) swscanf_s(__wargv[++i], L"%dx%d", &init_w, &init_h);
        else if (a == L"--overlay" && i + 1 < __argc) overlay = std::clamp(_wtoi(__wargv[++i]), 0, OV_COUNT - 1);
        else if (a == L"--grid") grid = true;
    }
    const int hw_threads = std::max(1, (int)std::thread::hardware_concurrency());

    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    WNDCLASSEXW wc{sizeof wc};
    wc.style = CS_OWNDC;
    wc.lpfnWndProc = wndproc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.lpszClassName = L"imgui_soft_play";
    RegisterClassExW(&wc);
    RECT r{0, 0, init_w, init_h};
    AdjustWindowRectEx(&r, WS_OVERLAPPEDWINDOW, FALSE, 0);
    HWND hwnd = CreateWindowExW(0, wc.lpszClassName, L"imgui_impl_soft - play", WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT,
                                r.right - r.left, r.bottom - r.top, nullptr, nullptr, wc.hInstance, nullptr);
    ShowWindow(hwnd, SW_SHOWDEFAULT);
    UpdateWindow(hwnd);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ImGui::StyleColorsDark();
    ImGui_ImplWin32_Init(hwnd);

    auto init_renderer = [&](int n) {   // the backend's built-in thread pool
        ImGuiSoftHooks hooks;
        hooks.ThreadCount = n;
        ImGui_ImplSoft_Init(&hooks);
    };
    init_renderer(threads);

    ImGuiSoftTarget target;   // pixels from ImGui_ImplSoft_CreateTarget (aligned rows), resized with the window
    ImVec4 clear = ImVec4(0.45f, 0.55f, 0.60f, 1.00f);
    bool show_demo = true, vsync = true, show_stats = true;
    int flags = 0, want_threads = threads;
    float opacity = 0.6f;
    History h_total, h_setup, h_raster;
    std::vector<ImGuiSoftTileInfo> tiles;
    ImGuiSoftFrameInfo finfo{};
    ImGuiSoftStats stats{};
    double info_ms = 0, overlay_ms = 0, present_ms = 0;
    int hovered = -1;

    while (!g_quit) {
        MSG msg;
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        if (g_quit) break;
        if (g_w <= 0 || g_h <= 0 || IsIconic(hwnd)) { Sleep(10); continue; }
        if (want_threads != threads) {   // the thread count is set at Init: restart the renderer (textures are recreated)
            ImGui_ImplSoft_DestroyTarget(&target);
            ImGui_ImplSoft_Shutdown();
            threads = want_threads;
            init_renderer(threads);
        }
        ImGui_ImplSoft_CreateTarget(&target, g_w, g_h);   // no-op unless the window size changed
        ImGui_ImplSoft_SetDebugFlags(flags);
        const int fb_w = target.Width, fb_h = target.Height;
        uint32_t* const fb = (uint32_t*)target.Pixels;

        ImGui_ImplSoft_NewFrame();
        ImGui_ImplWin32_NewFrame();
        ImGui::NewFrame();
        if (show_demo) ImGui::ShowDemoWindow(&show_demo);

        if (show_stats) {
            ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x - 440, 20), ImGuiCond_FirstUseEver);
            ImGui::SetNextWindowSize(ImVec2(420, 760), ImGuiCond_FirstUseEver);
            ImGui::Begin("imgui_impl_soft (F1)", &show_stats);
            ImGui::Text("%dx%d, %d threads, %.1f fps (%.2f ms per frame)", fb_w, fb_h, finfo.Threads, io.Framerate, 1000.0f / io.Framerate);
            ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
            ImGui::TextWrapped("Times are measured inside RenderDrawData; the overlay and these stats are gathered after it and do not change it.");
            ImGui::PopStyleColor();

            if (ImGui::CollapsingHeader("Render time", ImGuiTreeNodeFlags_DefaultOpen)) {
                ImGui::Text("last   %.3f ms  (setup %.3f + raster %.3f)", stats.TotalMs, stats.SetupMs, stats.RasterMs);
                ImGui::Text("mean   %.3f ms  (setup %.3f + raster %.3f)", h_total.mean(), h_setup.mean(), h_raster.mean());
                ImGui::Text("median %.3f   p99 %.3f   max %.3f ms", h_total.pct(0.5f), h_total.pct(0.99f), h_total.max());
                float plot[History::N];
                for (int i = 0; i < h_total.count; ++i) plot[i] = h_total.at(i);
                char label[64];
                snprintf(label, sizeof label, "max %.2f ms", h_total.max());
                ImGui::PlotLines("##total", plot, h_total.count, 0, label, 0.0f, std::max(1.0f, h_total.max() * 1.1f), ImVec2(-1, 70));
                ImGui::TextDisabled("Outside the render (ms): present %.2f, tile info %.2f, overlay %.2f", present_ms, info_ms, overlay_ms);
            }
            if (ImGui::CollapsingHeader("Frame", ImGuiTreeNodeFlags_DefaultOpen)) {
                if (ImGui::BeginTable("frame", 2, ImGuiTableFlags_SizingStretchSame)) {
                    auto row = [](const char* k, const char* fmt, auto... v) {
                        ImGui::TableNextRow();
                        ImGui::TableNextColumn(); ImGui::TextUnformatted(k);
                        ImGui::TableNextColumn(); ImGui::Text(fmt, v...);
                    };
                    row("Draw commands", "%d", finfo.Commands);
                    row("Input triangles", "%d", stats.Triangles);
                    row("  as rects", "%d", stats.Rects);
                    row("  as polygons", "%d", stats.Polys);
                    row("  as triangles", "%d", stats.Tris);
                    row("Setup chunks", "%d", finfo.Chunks);
                    row("Bin entries", "%d", stats.BinEntries);
                    row("Primitives / bins", "%.1f KB / %.1f KB", finfo.ArenaBytes / 1024.0, finfo.BinBytes / 1024.0);
                    row("Tiles", "%d x %d = %d (%d px)", finfo.TilesX, finfo.TilesY, stats.Tiles, finfo.TileSize);
                    row("  empty", "%d", stats.EmptyTiles);
                    row("  split into bands", "%d (%d bands)", stats.SplitTiles, stats.Bands);
                    row("Raster items", "%d", finfo.RasterItems);
                    row("Grid offset", "%d px", finfo.GridOffset);
                    row("Target writes", "%s", finfo.StreamStores ? "streaming stores" : finfo.EdgeBuffer ? "edge buffer" : "ordinary stores");
                    ImGui::EndTable();
                }
            }
            if (ImGui::CollapsingHeader("Tile overlay", ImGuiTreeNodeFlags_DefaultOpen)) {
                ImGui::Combo("Show", &overlay, kOverlayNames, OV_COUNT);
                ImGui::SliderFloat("Opacity", &opacity, 0.1f, 1.0f);
                ImGui::Checkbox("Tile grid", &grid);
                float vmax = 0;
                for (const ImGuiSoftTileInfo& t : tiles) vmax = std::max(vmax, overlay_value(t, overlay));
                if (overlay != OV_NONE) ImGui::Text("Tint: 0 (none) .. %.0f (full)", vmax);
                if (hovered >= 0 && hovered < (int)tiles.size()) {
                    const ImGuiSoftTileInfo& t = tiles[hovered];
                    ImGui::SeparatorText("Tile under the mouse");
                    ImGui::Text("#%d  (%d,%d)-(%d,%d)", hovered, t.X0, t.Y0, t.X1, t.Y1);
                    ImGui::Text("entries %d: %d rects, %d polys, %d tris, %d callbacks", t.Entries, t.Rects, t.Polys, t.Tris, t.Callbacks);
                    ImGui::Text("covering %d, chunks %d (from chunk %d)", t.Covering, t.Chunks, t.FirstChunk);
                    ImGui::Text("cost %u, %s", t.Cost, t.Bands ? "split" : "one raster item");
                    if (t.Bands) { ImGui::SameLine(0, 0); ImGui::Text(" into %d bands", t.Bands); }
                }
            }
            if (ImGui::CollapsingHeader("Settings", ImGuiTreeNodeFlags_DefaultOpen)) {
                ImGui::SliderInt("Threads", &want_threads, 1, hw_threads);
                ImGui::SetItemTooltip("Restarts the renderer with a new pool when changed");
                ImGui::Checkbox("Wait for vblank (DwmFlush)", &vsync);
                ImGui::Checkbox("Demo window", &show_demo);
                ImGui::ColorEdit3("Clear colour", &clear.x);
                ImGui::SeparatorText("Debug flags");
                for (const DebugFlag& f : kFlags) {
                    ImGui::CheckboxFlags(f.name, &flags, f.bit);
                    ImGui::SetItemTooltip("%s", f.help);
                }
                if (ImGui::Button("Reset flags")) flags = 0;
                ImGui::SameLine();
                if (ImGui::Button("Reset timings")) h_total = h_setup = h_raster = History();
            }
            ImGui::End();
        }
        if (ImGui::IsKeyPressed(ImGuiKey_F1, false)) show_stats = !show_stats;
        ImGui::Render();

        target.ClearColor = ImGui::ColorConvertFloat4ToU32(clear);
        ImGui_ImplSoft_RenderDrawData(ImGui::GetDrawData(), target);
        stats = ImGui_ImplSoft_GetStats();
        h_total.add((float)stats.TotalMs);
        h_setup.add((float)stats.SetupMs);
        h_raster.add((float)stats.RasterMs);

        // After the render: read its tile data, draw the overlay.
        double t0 = now_ms();
        ImGui_ImplSoft_GetFrameInfo(&finfo);
        tiles.resize((size_t)std::max(finfo.TilesX * finfo.TilesY, 0));
        ImGui_ImplSoft_GetTileInfo(tiles.data(), (int)tiles.size());
        hovered = -1;
        const ImVec2 mp = io.MousePos;
        if (ImGui::IsMousePosValid(&mp))
            for (int i = 0; i < (int)tiles.size(); ++i)
                if (mp.x >= tiles[i].X0 && mp.x < tiles[i].X1 && mp.y >= tiles[i].Y0 && mp.y < tiles[i].Y1) { hovered = i; break; }
        info_ms = now_ms() - t0;
        t0 = now_ms();
        float vmax = 0;
        for (const ImGuiSoftTileInfo& t : tiles) vmax = std::max(vmax, overlay_value(t, overlay));
        if (overlay != OV_NONE || grid) draw_overlay(fb, fb_w, fb_h, target.Stride / 4, tiles, overlay, vmax, opacity, grid, hovered);
        overlay_ms = now_ms() - t0;

        t0 = now_ms();
        BITMAPINFO bmi{};
        bmi.bmiHeader.biSize = sizeof bmi.bmiHeader;
        bmi.bmiHeader.biWidth = target.Stride / 4;   // the padded rows; Width columns are blitted
        bmi.bmiHeader.biHeight = -fb_h;
        bmi.bmiHeader.biPlanes = 1;
        bmi.bmiHeader.biBitCount = 32;
        bmi.bmiHeader.biCompression = BI_RGB;
        HDC dc = GetDC(hwnd);
        SetDIBitsToDevice(dc, 0, 0, fb_w, fb_h, 0, 0, 0, fb_h, fb, &bmi, DIB_RGB_COLORS);
        ReleaseDC(hwnd, dc);
        present_ms = now_ms() - t0;
        if (vsync) DwmFlush();
    }

    ImGui_ImplSoft_DestroyTarget(&target);
    ImGui_ImplSoft_Shutdown();
    ImGui_ImplWin32_Shutdown();
    ImGui::DestroyContext();
    DestroyWindow(hwnd);
    return 0;
}
