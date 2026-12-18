// imgui_soft demo and benchmark: the Dear ImGui demo scene rendered by imgui_impl_soft into a
// 2560x1440 window (presented with GDI, not part of the timing).
//
//   imgui_soft_demo                    interactive
//   imgui_soft_demo --bench [frames]   fixed time step, no input: live frames, then the last frame
//                                      re-rendered back to back; prints timings and exits
//   imgui_soft_demo --check [dir]      compares with the official D3D11 backend on the GPU (and WARP),
//                                      and its own output modes; writes soft.bmp, d3d11.bmp, diff.bmp to dir
//   imgui_soft_demo --replay DIR       like --check for every recorded frame (*.frame, see drawdata_io.h) in DIR:
//                                      soft vs D3D11 GPU and WARP plus the internal variants, one line per frame
//   imgui_soft_demo --replay DIR --bench [N]   per frame: median of N renders (default 20) of the soft backend
//     replay options: --no-gpu --no-warp --skip N --limit N --only SUBSTR --dump DIR (BMPs of frames with max diff > 3; --dump-all: of every frame)
//   --threads N    worker threads including the caller (default: all hardware threads)
//   --flags N      ImGuiSoftDebugFlags
//   --size WxH     target size (default 2560x1440)
//   --scene NAME   demo (default), demo-light, demo-noaa, demo-x2, text, shapes, overlap, images
#include <windows.h>
#include <dbghelp.h>
#pragma comment(lib, "dbghelp.lib")

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <atomic>
#include <vector>

#include <filesystem>

#include "demo_scene.h"
#include "drawdata_io.h"
#include "imgui.h"
#include "imgui_internal.h"   // ImDrawListSharedData (--edge-test)
#include "imgui_impl_soft.h"
#include "imgui_impl_win32.h"
#include "d3d11_reference.h"

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND, UINT, WPARAM, LPARAM);


namespace {

int g_w = 2560, g_h = 1440;
uint32_t* g_fb = nullptr;
bool g_quit = false;
const ImU32 kClear = IM_COL32(115, 140, 153, 255);   // the examples' clear colour (0.45, 0.55, 0.60)

LRESULT CALLBACK wndproc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp)
{
    if (ImGui_ImplWin32_WndProcHandler(hwnd, msg, wp, lp)) return 1;
    switch (msg) {
    case WM_DESTROY: g_quit = true; PostQuitMessage(0); return 0;
    case WM_ERASEBKGND: return 1;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

double qpc_ms()
{
    static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }();
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1000.0 / (double)f.QuadPart;
}

void present(HWND hwnd)
{
    BITMAPINFO bmi{};
    bmi.bmiHeader.biSize = sizeof bmi.bmiHeader;
    bmi.bmiHeader.biWidth = g_w;
    bmi.bmiHeader.biHeight = -g_h;
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 32;
    bmi.bmiHeader.biCompression = BI_RGB;
    HDC dc = GetDC(hwnd);
    SetDIBitsToDevice(dc, 0, 0, g_w, g_h, 0, 0, 0, g_h, g_fb, &bmi, DIB_RGB_COLORS);
    ReleaseDC(hwnd, dc);
}

bool pump()
{
    MSG msg;
    while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    return !g_quit;
}

struct Timings
{
    std::vector<double> v;
    void add(double x) { v.push_back(x); }
    double pct(double p) const
    {
        std::vector<double> s = v;
        std::sort(s.begin(), s.end());
        return s.empty() ? 0 : s[std::min(s.size() - 1, (size_t)(p * (s.size() - 1) + 0.5))];
    }
    double mean() const { double t = 0; for (double x : v) t += x; return v.empty() ? 0 : t / v.size(); }
    void print(const char* name) const
    {
        printf("%-28s min %.3f  median %.3f  mean %.3f  p99 %.3f ms  (%zu)\n", name, pct(0), pct(0.5), mean(), pct(0.99), v.size());
    }
};

// Overlay with the renderer's own numbers (part of the scene, bottom right).
void stats_window(const Timings& recent, int threads)
{
    const ImGuiSoftStats& s = ImGui_ImplSoft_GetStats();
    ImGui::SetNextWindowPos(ImVec2((float)g_w - 10, (float)g_h - 10), ImGuiCond_Always, ImVec2(1, 1));
    ImGui::SetNextWindowBgAlpha(0.6f);
    ImGui::Begin("imgui_impl_soft", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav);
    ImGui::Text("imgui_impl_soft  %dx%d  %d threads", g_w, g_h, threads);
    ImGui::Text("render %.3f ms (median of last %zu: %.3f)", s.TotalMs, recent.v.size(), recent.pct(0.5));
    ImGui::Text("setup %.3f ms  raster %.3f ms", s.SetupMs, s.RasterMs);
    ImGui::Text("%d triangles -> %d rects + %d polygons + %d tris, %d bin entries", s.Triangles, s.Rects, s.Polys, s.Tris, s.BinEntries);
    ImGui::End();
}

bool write_bmp(const std::string& path, const uint32_t* px, int w, int h)
{
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    BITMAPFILEHEADER fh{};
    BITMAPINFOHEADER ih{};
    ih.biSize = sizeof ih;
    ih.biWidth = w;
    ih.biHeight = -h;
    ih.biPlanes = 1;
    ih.biBitCount = 32;
    ih.biSizeImage = (DWORD)(w * h * 4);
    fh.bfType = 0x4D42;
    fh.bfOffBits = sizeof fh + sizeof ih;
    fh.bfSize = fh.bfOffBits + ih.biSizeImage;
    fwrite(&fh, sizeof fh, 1, f);
    fwrite(&ih, sizeof ih, 1, f);
    fwrite(px, 4, (size_t)w * h, f);
    fclose(f);
    return true;
}

struct DiffStats { size_t differ = 0; int maxd = 0; size_t hist[256] = {}; };

DiffStats compare(const uint32_t* a, const uint32_t* b, size_t n, uint32_t* vis)
{
    DiffStats d;
    for (size_t i = 0; i < n; ++i) {
        int m = 0;
        for (int c = 0; c < 4; ++c) m = std::max(m, std::abs((int)((a[i] >> (8 * c)) & 255) - (int)((b[i] >> (8 * c)) & 255)));
        d.hist[m]++;
        if (m) d.differ++;
        d.maxd = std::max(d.maxd, m);
        if (vis) {
            const uint32_t g = ((a[i] & 0xFF) + ((a[i] >> 8) & 0xFF) + ((a[i] >> 16) & 0xFF)) / 12;
            vis[i] = m == 0 ? (g * 0x010101u) : m == 1 ? 0x0000C0FFu : m <= 3 ? 0x00FFC000u : 0x00FF0000u;
        }
    }
    return d;
}

void print_diff(const char* name, const DiffStats& d, size_t n)
{
    printf("%-34s %zu of %zu pixels differ (%.4f%%), max %d", name, d.differ, n, 100.0 * d.differ / n, d.maxd);
    if (d.differ) {
        printf("  [");
        for (int k = 1; k <= d.maxd && k <= 8; ++k) printf("%s%d:%zu", k > 1 ? " " : "", k, d.hist[k]);
        if (d.maxd > 8) {
            size_t more = 0;
            for (int k = 9; k < 256; ++k) more += d.hist[k];
            printf(" >8:%zu", more);
        }
        printf("]");
    }
    printf("\n");
}

const char* g_current_frame = "";

// Prints the faulting call stack (with symbols from the PDB) on a crash.
LONG WINAPI crash_filter(EXCEPTION_POINTERS* ep)
{
    HANDLE proc = GetCurrentProcess();
    SymSetOptions(SYMOPT_LOAD_LINES | SYMOPT_UNDNAME);
    SymInitialize(proc, nullptr, TRUE);
    fprintf(stderr, "crash while rendering frame '%s'\n", g_current_frame);
    fprintf(stderr, "crash: exception 0x%08lX at %p\n", ep->ExceptionRecord->ExceptionCode, ep->ExceptionRecord->ExceptionAddress);
    if (ep->ExceptionRecord->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && ep->ExceptionRecord->NumberParameters >= 2)
        fprintf(stderr, "  %s address %p\n", ep->ExceptionRecord->ExceptionInformation[0] == 1 ? "writing" : ep->ExceptionRecord->ExceptionInformation[0] == 8 ? "executing" : "reading",
                (void*)ep->ExceptionRecord->ExceptionInformation[1]);
    CONTEXT ctx = *ep->ContextRecord;
    STACKFRAME64 f{};
    f.AddrPC.Offset = ctx.Rip; f.AddrPC.Mode = AddrModeFlat;
    f.AddrFrame.Offset = ctx.Rbp; f.AddrFrame.Mode = AddrModeFlat;
    f.AddrStack.Offset = ctx.Rsp; f.AddrStack.Mode = AddrModeFlat;
    for (int i = 0; i < 20 && StackWalk64(IMAGE_FILE_MACHINE_AMD64, proc, GetCurrentThread(), &f, &ctx, nullptr, SymFunctionTableAccess64, SymGetModuleBase64, nullptr); ++i) {
        alignas(SYMBOL_INFO) char buf[sizeof(SYMBOL_INFO) + 256];
        SYMBOL_INFO* sym = (SYMBOL_INFO*)buf;
        sym->SizeOfStruct = sizeof(SYMBOL_INFO);
        sym->MaxNameLen = 255;
        DWORD64 disp = 0;
        IMAGEHLP_LINE64 line{sizeof line};
        DWORD ldisp = 0;
        const bool has_sym = SymFromAddr(proc, f.AddrPC.Offset, &disp, sym);
        const bool has_line = SymGetLineFromAddr64(proc, f.AddrPC.Offset, &ldisp, &line);
        fprintf(stderr, "  %s+0x%llx  %s:%lu\n", has_sym ? sym->Name : "?", (unsigned long long)disp, has_line ? line.FileName : "", has_line ? line.LineNumber : 0);
    }
    fflush(stderr);
    return EXCEPTION_EXECUTE_HANDLER;
}


struct ReplayOptions
{
    std::string dir, dump_dir;
    int bench_reps = 0, limit = 0, skip = 0, threads = 1, flags = 0, size_w = 0, size_h = 0;
    int target_offset = 0, stride_pad = 0;   // bench target layout: bytes after a 64-byte boundary, extra pixels per row
    int ref_reps = 0;   // --ref-bench [N]: also time the D3D11 backend on the GPU and on WARP (N renders each)
    std::string csv;    // --csv FILE: one line per frame (bench)
    bool gpu = true, warp = true, dump_all = false;
    std::string only;
};

struct FrameResult
{
    std::string name;
    int w = 0, h = 0, tris = 0;
    int gpu_max = -1, warp_max = -1, var_max = 0;
    int var_each[4] = {};   // per internal variant (the order of `variants` in replay_main)
    size_t gpu_bad = 0, warp_bad = 0;   // pixels with a difference above 3
    size_t gpu_differ = 0, warp_differ = 0;
    double median_ms = 0, min_ms = 0;
};

size_t count_above(const DiffStats& d, int limit)
{
    size_t n = 0;
    for (int k = limit + 1; k < 256; ++k) n += d.hist[k];
    return n;
}

int run_replay(const ReplayOptions& o)
{
    namespace fs = std::filesystem;
    std::vector<std::string> files;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(o.dir, ec))
        if (e.path().extension() == ".frame" && (o.only.empty() || e.path().filename().string().find(o.only) != std::string::npos))
            files.push_back(e.path().string());
    std::sort(files.begin(), files.end());
    if (o.skip > 0) files.erase(files.begin(), files.begin() + std::min((size_t)o.skip, files.size()));
    if (o.limit > 0 && (int)files.size() > o.limit) files.resize((size_t)o.limit);
    if (files.empty()) { fprintf(stderr, "no .frame files in %s\n", o.dir.c_str()); return 2; }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::GetIO().IniFilename = nullptr;
    ImGuiSoftHooks hooks;
    hooks.ThreadCount = o.threads;
    static std::atomic<long long> allocs{0};   // the backend's allocations, counted over the timed renders
    hooks.Alloc = [](size_t size, size_t align, void*) -> void* { ++allocs; return _aligned_malloc(size, align); };
    hooks.Free = [](void* ptr, void*) { _aligned_free(ptr); };
    ImGui_ImplSoft_Init(&hooks);
    ImGui_ImplSoft_SetDebugFlags(o.flags);
    long long timed_allocs = 0;
    int split_frames = 0;
    if (!o.dump_dir.empty()) fs::create_directories(o.dump_dir, ec);

    DrawDataLoader loader;
    ReplayFrame frame;
    std::vector<uint32_t> fast, ref, warp, vis, tmp;
    std::vector<FrameResult> results;
    int load_errors = 0, dumped = 0;
    const bool bench = o.bench_reps > 0;
    FILE* csv_file = nullptr;
    if (bench && !o.csv.empty()) {
        csv_file = fopen(o.csv.c_str(), "w");
        if (csv_file) fprintf(csv_file, "frame,w,h,triangles,rects,polys,tris,bin_entries,soft_ms,soft_min_ms,gpu_device_ms,gpu_wall_ms,warp_device_ms,warp_wall_ms,split_tiles\n");
    }
    printf("replay %s: %zu frames, %d threads%s\n", o.dir.c_str(), files.size(), o.threads, bench ? " (bench)" : "");
    const double t_start = qpc_ms();

    for (const std::string& path : files) {
        std::string err;
        if (!loader.load(path, frame, &err)) {
            printf("%-40s LOAD ERROR: %s\n", fs::path(path).filename().string().c_str(), err.c_str());
            ++load_errors;
            continue;
        }
        g_current_frame = frame.name.c_str();
        const int w = o.size_w ? o.size_w : frame.width, h = o.size_h ? o.size_h : frame.height;
        const size_t n = (size_t)w * h;
        for (auto* v : {&fast, &ref, &warp, &vis, &tmp}) v->resize(n);
        ImGuiSoftTarget target;
        target.Pixels = fast.data();
        target.Width = w;
        target.Height = h;
        target.ClearColor = kClear;
        // Bench target: its own allocation with the layout asked for (--target-offset, --stride-pad), reused while
        // the frame size stays.
        static uint8_t* bench_mem = nullptr;
        static size_t bench_bytes = 0;
        const size_t bstride = ((size_t)w + o.stride_pad) * 4, bbytes = bstride * h + 64;
        if (bench && bench_bytes != bbytes) {
            _aligned_free(bench_mem);
            bench_mem = (uint8_t*)_aligned_malloc(bbytes, 64);
            memset(bench_mem, 0, bbytes);
            bench_bytes = bbytes;
        }

        FrameResult r;
        r.name = frame.name;
        r.w = w;
        r.h = h;
        ImGui_ImplSoft_SetDebugFlags(o.flags);
        ImGui_ImplSoft_RenderDrawData(&frame.dd, target);   // also creates the frame's textures
        r.tris = ImGui_ImplSoft_GetStats().Triangles;
        const ImGuiSoftStats st = ImGui_ImplSoft_GetStats();

        if (bench) {
            Timings t;
            ImGuiSoftTarget bt = target;
            bt.Pixels = bench_mem + o.target_offset;
            bt.Stride = (int)bstride;
            ImGui_ImplSoft_RenderDrawData(&frame.dd, bt);   // warm
            const long long a0 = allocs;
            for (int k = 0; k < o.bench_reps; ++k) {
                const double t0 = qpc_ms();
                ImGui_ImplSoft_RenderDrawData(&frame.dd, bt);
                t.add(qpc_ms() - t0);
            }
            timed_allocs += allocs - a0;
            r.median_ms = t.pct(0.5);
            r.min_ms = t.pct(0);
            D3D11RefTiming tg, tw;
            if (o.ref_reps > 0) {
                tg.reps = tw.reps = o.ref_reps;
                if (o.gpu) d3d11_reference_render(&frame.dd, ref.data(), w, h, kClear, false, &err, &tg);
                if (o.warp) d3d11_reference_render(&frame.dd, warp.data(), w, h, kClear, true, &err, &tw);
            }
            const ImGuiSoftStats sb = ImGui_ImplSoft_GetStats();   // of the last timed render
            if (csv_file) {
                fprintf(csv_file, "%s,%d,%d,%d,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%d\n", r.name.c_str(), w, h, r.tris, st.Rects, st.Polys, st.Tris,
                        st.BinEntries, r.median_ms, r.min_ms, tg.device_ms, tg.wall_ms, tw.device_ms, tw.wall_ms, sb.SplitTiles);
                fflush(csv_file);
            }
            printf("%-44s %4dx%-4d %6d tris -> %4d rects %3d polys %5d tris  median %.3f ms  min %.3f ms%s\n", r.name.c_str(), w, h, r.tris,
                   st.Rects, st.Polys, st.Tris, r.median_ms, r.min_ms, sb.SplitTiles ? "  (split tiles)" : "");
            split_frames += sb.SplitTiles != 0;
        } else {
            std::string line;
            char buf[256];
            snprintf(buf, sizeof buf, "%-44s %4dx%-4d %6d tris", r.name.c_str(), w, h, r.tris);
            line = buf;
            DiffStats dg, dw;
            bool dump = false;
            if (o.gpu && d3d11_reference_render(&frame.dd, ref.data(), w, h, kClear, false, &err)) {
                dg = compare(fast.data(), ref.data(), n, vis.data());
                r.gpu_max = dg.maxd; r.gpu_differ = dg.differ; r.gpu_bad = count_above(dg, 3);
                snprintf(buf, sizeof buf, "  gpu max %d (%zu px differ, %zu > 3)", r.gpu_max, r.gpu_differ, r.gpu_bad);
                line += buf;
                dump = r.gpu_max > 3;
            } else if (o.gpu) {
                line += "  gpu FAILED: " + err;
            }
            if (o.warp && d3d11_reference_render(&frame.dd, warp.data(), w, h, kClear, true, &err)) {
                dw = compare(fast.data(), warp.data(), n, nullptr);
                r.warp_max = dw.maxd; r.warp_differ = dw.differ; r.warp_bad = count_above(dw, 3);
                snprintf(buf, sizeof buf, "  warp max %d (%zu px differ, %zu > 3)", r.warp_max, r.warp_differ, r.warp_bad);
                line += buf;
                dump |= r.warp_max > 3 && !o.gpu;
            } else if (o.warp) {
                line += "  warp FAILED: " + err;
            }
            // Same pixels whatever the path (as --check): single thread; no occlusion/streaming/uniform; every tile in
            // row bands, tile columns offset; triangles only.
            const int variants[] = {ImGuiSoftDebugFlags_SingleThread, ImGuiSoftDebugFlags_NoOcclusion | ImGuiSoftDebugFlags_NoStreamStore | ImGuiSoftDebugFlags_NoUniform,
                                    ImGuiSoftDebugFlags_SplitTiles | ImGuiSoftDebugFlags_GridOffset, ImGuiSoftDebugFlags_NoRects};
            ImGuiSoftTarget vt = target;
            vt.Pixels = tmp.data();
            static std::vector<uint32_t> padded;   // bands + grid offset: a stride of 64n + 24 bytes (the edge buffer)
            for (int k = 0; k < 4; ++k) {
                ImGui_ImplSoft_SetDebugFlags(variants[k]);
                if (k == 2) {
                    padded.resize((size_t)(w + 6) * h);
                    ImGuiSoftTarget pt = target;
                    pt.Pixels = padded.data();
                    pt.Stride = (w + 6) * 4;
                    ImGui_ImplSoft_RenderDrawData(&frame.dd, pt);
                    for (int y = 0; y < h; ++y) memcpy(tmp.data() + (size_t)y * w, padded.data() + (size_t)y * (w + 6), (size_t)w * 4);
                } else
                ImGui_ImplSoft_RenderDrawData(&frame.dd, vt);
                const DiffStats dv = compare(fast.data(), tmp.data(), n, nullptr);
                r.var_each[k] = dv.maxd;
                r.var_max = std::max(r.var_max, dv.maxd);
            }
            ImGui_ImplSoft_SetDebugFlags(o.flags);
            snprintf(buf, sizeof buf, "  variants max %d", r.var_max);
            line += buf;
            puts(line.c_str());
            if ((dump || o.dump_all) && !o.dump_dir.empty() && dumped < (o.dump_all ? 100000 : 40)) {
                const std::string base = o.dump_dir + "/" + fs::path(r.name).stem().string();
                write_bmp(base + "_soft.bmp", fast.data(), w, h);
                if (o.gpu) { write_bmp(base + "_d3d11.bmp", ref.data(), w, h); write_bmp(base + "_diff.bmp", vis.data(), w, h); }
                if (o.warp) write_bmp(base + "_warp.bmp", warp.data(), w, h);
                ++dumped;
            }
        }
        results.push_back(r);
        fflush(stdout);
    }
    g_current_frame = "(summary)";
    const double wall_s = (qpc_ms() - t_start) / 1000.0;

    if (csv_file) fclose(csv_file);
    if (bench) {
        Timings med;
        double total = 0;
        const FrameResult* worst = nullptr;
        for (const FrameResult& r : results) {
            med.add(r.median_ms);
            total += r.median_ms;
            if (!worst || r.median_ms > worst->median_ms) worst = &r;
        }
        printf("summary: %zu frames, %d threads, %d renders each\n", results.size(), o.threads, o.bench_reps);
        printf("backend allocations during the timed renders: %lld; frames with tiles split into bands: %d\n", timed_allocs, split_frames);
        med.print("per-frame median (ms)");
        printf("total of per-frame medians %.1f ms, mean %.3f ms/frame, slowest %s (%.3f ms)\n", total, med.mean(), worst ? worst->name.c_str() : "-", worst ? worst->median_ms : 0.0);
    } else {
        std::vector<const FrameResult*> bad;
        int worst_gpu = 0, worst_warp = 0, worst_var = 0, over_gpu = 0, over_warp = 0, at_most_1 = 0, exact = 0;
        int var_worst[4] = {}, var_frames[4] = {};
        for (const FrameResult& r : results) {
            worst_gpu = std::max(worst_gpu, r.gpu_max);
            worst_warp = std::max(worst_warp, r.warp_max);
            worst_var = std::max(worst_var, r.var_max);
            for (int k = 0; k < 4; ++k) { var_worst[k] = std::max(var_worst[k], r.var_each[k]); var_frames[k] += r.var_each[k] != 0; }
            over_gpu += r.gpu_max > 3;
            over_warp += r.warp_max > 3;
            exact += r.gpu_max == 0;
            at_most_1 += r.gpu_max >= 0 && r.gpu_max <= 1;
            if (r.gpu_max > 3 || (!o.gpu && r.warp_max > 3) || r.var_max > 0) bad.push_back(&r);
        }
        std::sort(bad.begin(), bad.end(), [](const FrameResult* a, const FrameResult* b) {
            return a->gpu_max != b->gpu_max ? a->gpu_max > b->gpu_max : a->gpu_bad > b->gpu_bad; });
        printf("summary: %zu frames replayed (%d load errors) in %.1f s\n", results.size(), load_errors, wall_s);
        printf("  worst max diff: gpu %d, warp %d, internal variants %d\n", worst_gpu, worst_warp, worst_var);
        printf("  vs GPU: %d frames bit-exact, %d with max <= 1, %d with max > 3;  vs WARP: %d with max > 3\n", exact, at_most_1, over_gpu, over_warp);
        const char* vnames[4] = {"one thread", "no occlusion/streaming/uniform", "bands + grid offset", "triangles only"};
        for (int k = 0; k < 4; ++k) printf("  variant %-30s max %d, %d frames not bit-identical\n", vnames[k], var_worst[k], var_frames[k]);
        if (!bad.empty()) {
            printf("frames with max > 3 (or internal variant mismatch), worst first:\n");
            for (const FrameResult* r : bad)
                printf("  %-44s gpu max %3d (%zu px > 3)  warp max %3d (%zu px > 3)  variants %d\n", r->name.c_str(), r->gpu_max, r->gpu_bad, r->warp_max, r->warp_bad, r->var_max);
        }
        if (dumped) printf("images of %d frames written to %s\n", dumped, o.dump_dir.c_str());
    }

    d3d11_reference_shutdown();
    loader.release_all(frame);
    ImGuiSoftTarget none;
    ImGui_ImplSoft_RenderDrawData(&frame.dd, none);   // processes the WantDestroy textures
    frame.clear();
    ImGui_ImplSoft_Shutdown();
    ImGui::DestroyContext();
    return 0;
}

}   // namespace

int main(int argc, char** argv)
{
    SetUnhandledExceptionFilter(crash_filter);
    int threads = (int)std::thread::hardware_concurrency();
    int bench_frames = 0, flags = 0;
    bool check = false, edge_test = false;
    std::string check_dir = ".";
    std::string scene = "demo";
    ReplayOptions ro;
    bool replay = false, bench_explicit = false, size_given = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next_num = [&](int def) { return (i + 1 < argc && isdigit((unsigned char)argv[i + 1][0])) ? atoi(argv[++i]) : def; };
        if (a == "--bench") { bench_explicit = i + 1 < argc && isdigit((unsigned char)argv[i + 1][0]); bench_frames = next_num(600); }
        else if (a == "--replay" && i + 1 < argc) { replay = true; ro.dir = argv[++i]; }
        else if (a == "--no-gpu") ro.gpu = false;
        else if (a == "--no-warp") ro.warp = false;
        else if (a == "--limit") ro.limit = next_num(0);
        else if (a == "--skip") ro.skip = next_num(0);
        else if (a == "--only" && i + 1 < argc) ro.only = argv[++i];
        else if (a == "--dump" && i + 1 < argc) ro.dump_dir = argv[++i];
        else if (a == "--dump-all") ro.dump_all = true;
        else if (a == "--target-offset") ro.target_offset = next_num(0) & ~3;
        else if (a == "--stride-pad") ro.stride_pad = next_num(0);
        else if (a == "--ref-bench") ro.ref_reps = next_num(10);
        else if (a == "--csv" && i + 1 < argc) ro.csv = argv[++i];
        else if (a == "--threads") threads = next_num(threads);
        else if (a == "--flags") flags = next_num(0);
        else if (a == "--edge-test") { edge_test = true; check = true; }
        else if (a == "--check") { check = true; if (i + 1 < argc && argv[i + 1][0] != '-') check_dir = argv[++i]; }
        else if (a == "--size" && i + 1 < argc) { sscanf(argv[++i], "%dx%d", &g_w, &g_h); size_given = true; }
        else if (a == "--scene" && i + 1 < argc) {
            scene = argv[++i];
            if (!demo_scene_valid(scene.c_str())) { fprintf(stderr, "unknown scene %s (%s)\n", scene.c_str(), demo_scene_list()); return 2; }
        }
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (replay) {
        ro.threads = threads;
        ro.flags = flags;
        ro.bench_reps = bench_frames > 0 ? (bench_explicit ? bench_frames : 20) : 0;
        if (size_given) { ro.size_w = g_w; ro.size_h = g_h; }
        return run_replay(ro);
    }
    const bool scripted = bench_frames > 0 || check;

    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    WNDCLASSEXW wc{sizeof wc};
    wc.style = CS_OWNDC;
    wc.lpfnWndProc = wndproc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.lpszClassName = L"imgui_soft";
    RegisterClassExW(&wc);
    RECT r{0, 0, g_w, g_h};
    const DWORD style = WS_OVERLAPPEDWINDOW & ~(WS_THICKFRAME | WS_MAXIMIZEBOX);
    AdjustWindowRectEx(&r, style, FALSE, 0);
    HWND hwnd = CreateWindowExW(0, wc.lpszClassName, L"imgui_impl_soft - Dear ImGui software renderer", style, 0, 0,
                                r.right - r.left, r.bottom - r.top, nullptr, nullptr, wc.hInstance, nullptr);
    ShowWindow(hwnd, SW_SHOWDEFAULT);

    g_fb = (uint32_t*)_aligned_malloc((size_t)g_w * g_h * 4, 64);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ImGui::StyleColorsDark();
    demo_scene_setup(scene.c_str());
    ImGui_ImplWin32_Init(hwnd);
    ImGuiSoftHooks hooks;
    hooks.ThreadCount = threads;
    ImGui_ImplSoft_Init(&hooks);
    ImGui_ImplSoft_SetDebugFlags(flags);

    ImGuiSoftTarget target;
    target.Pixels = g_fb;
    target.Width = g_w;
    target.Height = g_h;
    target.ClearColor = kClear;

    Timings recent, live, live_setup, live_raster;
    const int warmup = 120;
    const int frames = scripted ? warmup + (check ? 0 : bench_frames) : INT_MAX;
    for (int frame = 0; frame < frames && pump(); ++frame) {
        ImGui_ImplSoft_NewFrame();
        if (scripted) {   // deterministic: fixed step, no mouse
            io.DisplaySize = ImVec2((float)g_w, (float)g_h);
            io.DeltaTime = 1.0f / 60.0f;
            io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
        } else {
            ImGui_ImplWin32_NewFrame();
        }
        ImGui::NewFrame();
        demo_scene(scene.c_str(), frame, ImVec2((float)g_w, (float)g_h));
        stats_window(recent, threads);
        ImGui::Render();

        const double t0 = qpc_ms();
        ImGui_ImplSoft_RenderDrawData(ImGui::GetDrawData(), target);
        const double t = qpc_ms() - t0;
        recent.add(t);
        if (recent.v.size() > 120) recent.v.erase(recent.v.begin());
        if (frame >= warmup) {
            live.add(t);
            live_setup.add(ImGui_ImplSoft_GetStats().SetupMs);
            live_raster.add(ImGui_ImplSoft_GetStats().RasterMs);
        }
        present(hwnd);
    }

    ImDrawData* dd = ImGui::GetDrawData();
    const size_t n = (size_t)g_w * g_h;
    if (bench_frames > 0 && !g_quit) {
        int vtx = 0, idx = 0, cmds = 0;
        for (const ImDrawList* l : dd->CmdLists) { vtx += l->VtxBuffer.Size; idx += l->IdxBuffer.Size; cmds += l->CmdBuffer.Size; }
        const ImGuiSoftStats s = ImGui_ImplSoft_GetStats();
        printf("scene %s: %dx%d, %d draw lists, %d commands, %d vertices, %d triangles\n", scene.c_str(), g_w, g_h, dd->CmdListsCount, cmds, vtx, idx / 3);
        printf("primitives: %d rects + %d polygons + %d triangles, %d bin entries, %d/%d tiles empty, %d threads, flags %d\n",
               s.Rects, s.Polys, s.Tris, s.BinEntries, s.EmptyTiles, s.Tiles, threads, flags);
        live.print("live frames (presented)");
        live_setup.print("  setup + binning");
        live_raster.print("  raster + write");
        Timings hot, hot_setup, hot_raster;
        for (int k = 0; k < 2000; ++k) {
            const double t0 = qpc_ms();
            ImGui_ImplSoft_RenderDrawData(dd, target);
            hot.add(qpc_ms() - t0);
            hot_setup.add(ImGui_ImplSoft_GetStats().SetupMs);
            hot_raster.add(ImGui_ImplSoft_GetStats().RasterMs);
        }
        hot.print("same frame, back to back");
        hot_setup.print("  setup + binning");
        hot_raster.print("  raster + write");
        Timings cold;   // workers asleep: what a frame costs without ImGui_ImplSoft_NewFrame's wake-up
        for (int k = 0; k < 50; ++k) {
            Sleep(10);
            const double t0 = qpc_ms();
            ImGui_ImplSoft_RenderDrawData(dd, target);
            cold.add(qpc_ms() - t0);
        }
        cold.print("after 10 ms idle, no prepare");
        ImDrawData empty;   // the floor: clear and write out every tile
        empty.Valid = true;
        empty.DisplaySize = dd->DisplaySize;
        empty.FramebufferScale = ImVec2(1, 1);
        Timings floor_t, floor_setup;
        for (int k = 0; k < 2000; ++k) {
            const double t0 = qpc_ms();
            ImGui_ImplSoft_RenderDrawData(&empty, target);
            floor_t.add(qpc_ms() - t0);
            floor_setup.add(ImGui_ImplSoft_GetStats().SetupMs);
        }
        floor_t.print("empty frame (clear + write)");
        floor_setup.print("  setup (nothing to set up)");
        printf("summary %-10s %4dx%-4d in %6d -> rects %5d polys %4d tris %5d | live %.3f (setup %.3f raster %.3f) hot %.3f p99 %.3f | empty %.3f ms\n",
               scene.c_str(), g_w, g_h, s.Triangles, s.Rects, s.Polys, s.Tris, live.pct(0.5), live_setup.pct(0.5), live_raster.pct(0.5),
               hot.pct(0.5), live.pct(0.99), floor_t.pct(0.5));
    }

    if (edge_test && !g_quit) {
        // Fill convention and vertex snapping against the GPU and WARP (D3D11.3 spec 3.4.1: exactly 8 subpixel
        // bits; 3.4.2.1: the top-left rule), with single white triangles on the clear colour.
        ImDrawList dl(ImGui::GetDrawListSharedData());
        const ImTextureRef tex = dd->CmdLists[0]->CmdBuffer[0].TexRef;
        const ImVec2 uv = ImGui::GetDrawListSharedData()->TexUvWhitePixel;
        std::vector<uint32_t> img(n);
        // Snapping: a left edge (or top edge) at pixel centre + f/256, f in 1/64 steps of a subpixel. The pixel is
        // drawn while the edge snaps onto the centre or before it, so the largest drawn f shows where the vertex
        // transform and the rounding put it (with a power-of-two width the transform is exact and this is 32:
        // round to nearest even). Every position must give the same f as the GPU.
        printf("snapping (largest f drawn, in 1/64 subpixel; nearest = 31 or 32):  soft / GPU / WARP\n");
        int edge_bad = 0, edge_n = 0;
        auto probe = [&](bool vertical_edge, int px, int f64, int which) {
            dl._ResetForNewFrame();
            dl.PushClipRect(ImVec2(0, 0), ImVec2((float)g_w, (float)g_h));
            dl.PushTexture(tex);
            dl.PrimReserve(3, 3);
            const float e = (float)px + 0.5f + (float)f64 / (64.0f * 256.0f);
            if (vertical_edge) { dl.PrimWriteVtx(ImVec2(e, 100.0f), uv, IM_COL32_WHITE); dl.PrimWriteVtx(ImVec2(e, 200.0f), uv, IM_COL32_WHITE); dl.PrimWriteVtx(ImVec2(e + 100.0f, 150.0f), uv, IM_COL32_WHITE); }
            else { dl.PrimWriteVtx(ImVec2(300.0f, e), uv, IM_COL32_WHITE); dl.PrimWriteVtx(ImVec2(500.0f, e), uv, IM_COL32_WHITE); dl.PrimWriteVtx(ImVec2(400.0f, e + 50.0f), uv, IM_COL32_WHITE); }
            dl.PrimWriteIdx(0); dl.PrimWriteIdx(1); dl.PrimWriteIdx(2);
            ImDrawData td;
            td.Valid = true;
            td.DisplaySize = ImVec2((float)g_w, (float)g_h);
            td.FramebufferScale = ImVec2(1, 1);
            td.Textures = dd->Textures;
            td.AddDrawList(&dl);
            const size_t at = vertical_edge ? 150 * (size_t)g_w + px : (size_t)px * g_w + 400;
            if (which == 0) { ImGui_ImplSoft_RenderDrawData(&td, target); return (g_fb[at] & 0xFFFFFF) == 0xFFFFFF; }
            if (!d3d11_reference_render(&td, img.data(), g_w, g_h, kClear, which == 2, nullptr)) return false;
            return (img[at] & 0xFFFFFF) == 0xFFFFFF;
        };
        for (int ax = 0; ax < 2; ++ax) {
            for (int px = 7; px < (ax == 0 ? g_w : g_h) - 60; px += 61) {
                int last[3];
                for (int w = 0; w < 3; ++w) {   // binary search: drawn for f <= threshold
                    int lo = -32, hi = 96;      // drawn at lo, not at hi
                    while (hi - lo > 1) { const int m = (lo + hi) / 2; (probe(ax == 0, px, m, w) ? lo : hi) = m; }
                    last[w] = lo;
                }
                printf("  %s %4d:  %d / %d / %d%s\n", ax == 0 ? "x" : "y", px, last[0], last[1], last[2], last[0] != last[1] ? "  differs" : "");
                edge_bad += last[0] != last[1] || last[0] != last[2];
                ++edge_n;
            }
        }
        // Exact edges through the centre (100.5, 150.5) in other directions; expected by the spec's top-left rule.
        struct Case { const char* name; ImVec2 a, b, c; int expect; };
        const Case cases[] = {
            {"'/' edge, interior upper-left (right side) ", {90.5f, 160.5f}, {110.5f, 140.5f}, {90.5f, 140.5f}, 0},
            {"'/' edge, interior lower-right (left side)", {90.5f, 160.5f}, {110.5f, 140.5f}, {110.5f, 160.5f}, 1},
            {"'\\' edge, interior upper-right (left side)", {90.5f, 140.5f}, {110.5f, 160.5f}, {110.5f, 140.5f}, 1},
            {"'\\' edge, interior lower-left (right side)", {90.5f, 140.5f}, {110.5f, 160.5f}, {90.5f, 160.5f}, 0},
            {"horizontal, interior below (top edge)     ", {80.0f, 150.5f}, {120.0f, 150.5f}, {100.0f, 170.0f}, 1},
            {"horizontal, interior above (bottom edge)  ", {80.0f, 150.5f}, {120.0f, 150.5f}, {100.0f, 130.0f}, 0},
        };
        printf("exact edges through the centre of (100,150): spec / soft / GPU / WARP\n");
        for (const Case& cs : cases) {
            dl._ResetForNewFrame();
            dl.PushClipRect(ImVec2(0, 0), ImVec2((float)g_w, (float)g_h));
            dl.PushTexture(tex);
            dl.PrimReserve(3, 3);
            dl.PrimWriteVtx(cs.a, uv, IM_COL32_WHITE); dl.PrimWriteVtx(cs.b, uv, IM_COL32_WHITE); dl.PrimWriteVtx(cs.c, uv, IM_COL32_WHITE);
            dl.PrimWriteIdx(0); dl.PrimWriteIdx(1); dl.PrimWriteIdx(2);
            ImDrawData td;
            td.Valid = true;
            td.DisplaySize = ImVec2((float)g_w, (float)g_h);
            td.FramebufferScale = ImVec2(1, 1);
            td.Textures = dd->Textures;
            td.AddDrawList(&dl);
            ImGui_ImplSoft_RenderDrawData(&td, target);
            const bool s0 = (g_fb[150 * (size_t)g_w + 100] & 0xFFFFFF) == 0xFFFFFF;
            bool rr[2] = {};
            for (int w = 0; w < 2; ++w)
                if (d3d11_reference_render(&td, img.data(), g_w, g_h, kClear, w == 1, nullptr)) rr[w] = (img[150 * (size_t)g_w + 100] & 0xFFFFFF) == 0xFFFFFF;
            printf("  %s  %d / %d / %d / %d\n", cs.name, cs.expect, s0, rr[0], rr[1]);
            edge_bad += (int)s0 != cs.expect || (int)rr[0] != cs.expect || (int)rr[1] != cs.expect;
            ++edge_n;
        }
        printf("edge test %dx%d: %d of %d cases differ\n", g_w, g_h, edge_bad, edge_n);
    }

    if (check && !edge_test && !g_quit) {
        std::vector<uint32_t> fast(g_fb, g_fb + n), ref(n), warp(n), vis(n), tmp(n);
        std::string err;
        printf("scene %s, %dx%d\n", scene.c_str(), g_w, g_h);
        if (!d3d11_reference_render(dd, ref.data(), g_w, g_h, kClear, false, &err)) printf("D3D11 reference failed: %s\n", err.c_str());
        const DiffStats d = compare(fast.data(), ref.data(), n, vis.data());
        print_diff("soft vs D3D11 (GPU)", d, n);
        if (d3d11_reference_render(dd, warp.data(), g_w, g_h, kClear, true, &err)) {
            print_diff("soft vs D3D11 (WARP)", compare(fast.data(), warp.data(), n, nullptr), n);
            print_diff("D3D11 WARP vs GPU", compare(warp.data(), ref.data(), n, nullptr), n);
        }
        write_bmp(check_dir + "/" + scene + "_soft.bmp", fast.data(), g_w, g_h);
        write_bmp(check_dir + "/" + scene + "_d3d11.bmp", ref.data(), g_w, g_h);
        write_bmp(check_dir + "/" + scene + "_diff.bmp", vis.data(), g_w, g_h);

        // Same pixels whatever the path: single thread (other setup chunk boundaries: independent of the thread
        // count), no occlusion/streaming/uniform tiles, every tile in row bands (as heavy tiles are split), tile
        // columns offset (as for targets that are not 64-byte aligned).
        const int variants[] = {ImGuiSoftDebugFlags_SingleThread, ImGuiSoftDebugFlags_NoOcclusion | ImGuiSoftDebugFlags_NoStreamStore | ImGuiSoftDebugFlags_NoUniform,
                                ImGuiSoftDebugFlags_SplitTiles, ImGuiSoftDebugFlags_GridOffset};
        for (int v : variants) {
            ImGui_ImplSoft_SetDebugFlags(v);
            memset(g_fb, 0, n * 4);   // a pixel the variant fails to write must show
            ImGui_ImplSoft_RenderDrawData(dd, target);
            char name[64];
            snprintf(name, sizeof name, "fast vs flags %d", v);
            print_diff(name, compare(fast.data(), g_fb, n, nullptr), n);
        }
        ImGui_ImplSoft_SetDebugFlags(ImGuiSoftDebugFlags_NoRects);
        ImGui_ImplSoft_RenderDrawData(dd, target);
        print_diff("triangles only vs soft", compare(g_fb, fast.data(), n, nullptr), n);
        ImGui_ImplSoft_SetDebugFlags(flags);
        // RGBA output = BGRA swizzled.
        ImGuiSoftTarget t2 = target;
        t2.Format = ImGuiSoftFormat_RGBA8;
        ImGui_ImplSoft_RenderDrawData(dd, t2);
        for (size_t i = 0; i < n; ++i) tmp[i] = (g_fb[i] & 0xFF00FF00u) | ((g_fb[i] & 0xFF) << 16) | ((g_fb[i] >> 16) & 0xFF);
        print_diff("RGBA output vs BGRA", compare(tmp.data(), fast.data(), n, nullptr), n);
        // No clear, drawn over the clear colour = cleared.
        const uint32_t cb = ((kClear & 0xFF) << 16) | (kClear & 0xFF00FF00) | ((kClear >> 16) & 0xFF);
        std::fill(g_fb, g_fb + n, cb);
        t2 = target;
        t2.Clear = false;
        ImGui_ImplSoft_RenderDrawData(dd, t2);
        print_diff("no clear vs clear", compare(g_fb, fast.data(), n, nullptr), n);
        // Unaligned stride and odd size.
        const int ow = g_w - 3, oh = g_h - 5;
        std::vector<uint32_t> odd((size_t)(ow + 1) * oh + 1);
        ImGuiSoftTarget t3 = target;
        t3.Pixels = odd.data() + 1;   // 4-byte aligned only
        t3.Width = ow;
        t3.Height = oh;
        t3.Stride = (ow + 1) * 4;
        ImGui_ImplSoft_RenderDrawData(dd, t3);
        size_t bad = 0;
        for (int y = 0; y < oh; ++y)
            for (int x = 0; x < ow; ++x) bad += odd[1 + (size_t)y * (ow + 1) + x] != fast[(size_t)y * g_w + x];
        printf("%-34s %zu pixels differ\n", "odd size + unaligned vs fast", bad);
        // Odd size from CreateTarget (padded stride, aligned rows).
        ImGuiSoftTarget t4 = target;
        t4.Pixels = nullptr;
        t4.OwnedPixels = false;
        ImGui_ImplSoft_CreateTarget(&t4, ow, oh);
        ImGui_ImplSoft_RenderDrawData(dd, t4);
        bad = 0;
        for (int y = 0; y < oh; ++y)
            for (int x = 0; x < ow; ++x) bad += ((const uint32_t*)t4.Pixels)[(size_t)y * (t4.Stride / 4) + x] != fast[(size_t)y * g_w + x];
        printf("%-34s %zu pixels differ (stride %d)\n", "odd size + CreateTarget vs fast", bad, t4.Stride);
        ImGui_ImplSoft_DestroyTarget(&t4);
        printf("images written to %s\n", check_dir.c_str());
    }

    ImGui_ImplSoft_Shutdown();
    ImGui_ImplWin32_Shutdown();
    ImGui::DestroyContext();
    DestroyWindow(hwnd);
    _aligned_free(g_fb);
    return 0;
}
