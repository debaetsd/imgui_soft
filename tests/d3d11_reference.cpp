// Known-good reference: the official Dear ImGui D3D11 backend (third_party/imgui/backends/imgui_impl_dx11.cpp,
// unmodified, v1.92.8) renders the same ImDrawData offscreen, and we read the pixels back.
//
// The draw data belongs to the main ImGui context, whose renderer backend is imgui_impl_soft. The
// D3D11 backend runs in a second context, and ImGui's textures are lent to it for the call: their
// status/ID are saved, the D3D11 backend creates its own copies, then destroys them, and the
// saved state is put back.
#include "d3d11_reference.h"

#include <d3d11.h>

#include <algorithm>
#include <vector>

#include "imgui_impl_dx11.h"

namespace {
template <class T> void release(T*& p) { if (p) { p->Release(); p = nullptr; } }
}

namespace {
// Device and targets are kept between calls (creating and destroying a device per frame hung after
// ~1200 frames in a corpus replay); d3d11_reference_shutdown() releases them.
struct Dev
{
    ID3D11Device* dev = nullptr;
    ID3D11DeviceContext* ctx = nullptr;
    ID3D11Texture2D *rt = nullptr, *staging = nullptr;
    ID3D11RenderTargetView* rtv = nullptr;
    int w = 0, h = 0;
    void release_targets() { release(staging); release(rtv); release(rt); w = h = 0; }
    void release_all() { release_targets(); release(ctx); release(dev); }
} g_dev[2];
}

void d3d11_reference_shutdown()
{
    for (Dev& d : g_dev) d.release_all();
}

static double qpc_now_ms()
{
    LARGE_INTEGER t, f;
    QueryPerformanceCounter(&t);
    QueryPerformanceFrequency(&f);
    return (double)t.QuadPart * 1000.0 / (double)f.QuadPart;
}

bool d3d11_reference_render(ImDrawData* dd, uint32_t* out, int w, int h, ImU32 clear, bool warp, std::string* error, D3D11RefTiming* timing)
{
    Dev& D = g_dev[warp ? 1 : 0];
    if (!D.dev) {
        const D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
        if (FAILED(D3D11CreateDevice(nullptr, warp ? D3D_DRIVER_TYPE_WARP : D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, &fl, 1,
                                     D3D11_SDK_VERSION, &D.dev, nullptr, &D.ctx))) {
            if (error) *error = "D3D11CreateDevice failed";
            return false;
        }
    }
    if (D.w != w || D.h != h) {
        D.release_targets();
        D3D11_TEXTURE2D_DESC td{};
        td.Width = (UINT)w;
        td.Height = (UINT)h;
        td.MipLevels = td.ArraySize = 1;
        td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;   // same byte order as our target
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_RENDER_TARGET;
        D.dev->CreateTexture2D(&td, nullptr, &D.rt);
        D.dev->CreateRenderTargetView(D.rt, nullptr, &D.rtv);
        td.Usage = D3D11_USAGE_STAGING;
        td.BindFlags = 0;
        td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        D.dev->CreateTexture2D(&td, nullptr, &D.staging);
        D.w = w;
        D.h = h;
    }
    ID3D11Device* dev = D.dev;
    ID3D11DeviceContext* ctx = D.ctx;
    ID3D11RenderTargetView* rtv = D.rtv;
    ID3D11Texture2D *rt = D.rt, *staging = D.staging;

    ImGuiContext* main_ctx = ImGui::GetCurrentContext();
    ImGuiContext* ref_ctx = ImGui::CreateContext();
    ImGui::SetCurrentContext(ref_ctx);
    ImGui_ImplDX11_Init(dev, ctx);
    ImGui_ImplDX11_NewFrame();   // creates its shaders and buffers

    struct Saved { ImTextureData* t; ImTextureStatus status; ImTextureID id; void* user; int unused; };
    std::vector<Saved> saved;
    if (dd->Textures)
        for (ImTextureData* t : *dd->Textures) {
            if (t->Status != ImTextureStatus_OK || t->Format != ImTextureFormat_RGBA32 || !t->Pixels) continue;
            saved.push_back({t, t->Status, t->TexID, t->BackendUserData, t->UnusedFrames});
            t->Status = ImTextureStatus_WantCreate;
            t->TexID = ImTextureID_Invalid;
            t->BackendUserData = nullptr;
            ImGui_ImplDX11_UpdateTexture(t);
        }

    const float cc[4] = {(clear & 255) / 255.0f, ((clear >> 8) & 255) / 255.0f, ((clear >> 16) & 255) / 255.0f, (clear >> 24) / 255.0f};
    ImVector<ImTextureData*>* textures = dd->Textures;   // pending updates are imgui_impl_soft's business
    dd->Textures = nullptr;
    if (timing && timing->reps > 0) {
        D3D11_QUERY_DESC qd{};
        ID3D11Query *disjoint = nullptr, *ts0 = nullptr, *ts1 = nullptr, *done = nullptr;
        qd.Query = D3D11_QUERY_TIMESTAMP_DISJOINT; dev->CreateQuery(&qd, &disjoint);
        qd.Query = D3D11_QUERY_TIMESTAMP; dev->CreateQuery(&qd, &ts0); dev->CreateQuery(&qd, &ts1);
        qd.Query = D3D11_QUERY_EVENT; dev->CreateQuery(&qd, &done);
        std::vector<double> dev_ms, wall_ms;
        for (int r = -1; r < timing->reps; ++r) {   // -1: warm-up
            const double t0 = qpc_now_ms();
            ctx->Begin(disjoint);
            ctx->End(ts0);
            ctx->ClearRenderTargetView(rtv, cc);
            ctx->OMSetRenderTargets(1, &rtv, nullptr);
            ImGui_ImplDX11_RenderDrawData(dd);
            ctx->End(ts1);
            ctx->End(disjoint);
            ctx->End(done);
            while (ctx->GetData(done, nullptr, 0, 0) != S_OK) {}
            const double t1 = qpc_now_ms();
            D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj{};
            UINT64 a = 0, b = 0;
            while (ctx->GetData(disjoint, &dj, sizeof dj, 0) != S_OK) {}
            while (ctx->GetData(ts0, &a, sizeof a, 0) != S_OK) {}
            while (ctx->GetData(ts1, &b, sizeof b, 0) != S_OK) {}
            if (r < 0) continue;
            wall_ms.push_back(t1 - t0);
            if (!dj.Disjoint && dj.Frequency) dev_ms.push_back((double)(b - a) * 1000.0 / (double)dj.Frequency);
        }
        auto median = [](std::vector<double>& v) { if (v.empty()) return 0.0; std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        timing->device_ms = median(dev_ms);
        timing->wall_ms = median(wall_ms);
        release(disjoint); release(ts0); release(ts1); release(done);
    }
    ctx->ClearRenderTargetView(rtv, cc);
    ctx->OMSetRenderTargets(1, &rtv, nullptr);
    ImGui_ImplDX11_RenderDrawData(dd);
    dd->Textures = textures;
    ctx->CopyResource(staging, rt);
    D3D11_MAPPED_SUBRESOURCE m{};
    bool ok = SUCCEEDED(ctx->Map(staging, 0, D3D11_MAP_READ, 0, &m));
    if (ok) {
        for (int y = 0; y < h; ++y) memcpy(out + (size_t)y * w, (const uint8_t*)m.pData + (size_t)y * m.RowPitch, (size_t)w * 4);
        ctx->Unmap(staging, 0);
    } else if (error) {
        *error = "Map failed";
    }

    for (Saved& s : saved) {
        s.t->Status = ImTextureStatus_WantDestroy;
        s.t->UnusedFrames = 1;
        ImGui_ImplDX11_UpdateTexture(s.t);
        s.t->Status = s.status;
        s.t->TexID = s.id;
        s.t->BackendUserData = s.user;
        s.t->UnusedFrames = s.unused;
    }
    ImGui_ImplDX11_Shutdown();
    ImGui::DestroyContext(ref_ctx);
    ImGui::SetCurrentContext(main_ctx);
    ctx->ClearState();
    ctx->Flush();
    return ok;
}
