#include "drawdata_io.h"

#include <stdio.h>
#include <string.h>

#include <algorithm>

namespace {

const uint32_t kFrameMagic = 0x46444D49;   // "IMDF"
const uint32_t kTexMagic   = 0x58544D49;   // "IMTX"
const uint32_t kVersion = 1;

enum CmdKind : uint32_t { Kind_Draw = 0, Kind_Callback = 1, Kind_Reset = 2 };

uint64_t hash_bytes(const void* p, size_t n, uint64_t h)
{
    const uint8_t* b = (const uint8_t*)p;
    for (; n >= 8; n -= 8, b += 8) {
        uint64_t w;
        memcpy(&w, b, 8);
        h = (h ^ w) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 29;
    }
    for (; n; --n, ++b) h = (h ^ *b) * 0x100000001B3ull;
    return h ^ (h >> 32);
}

template <class T> uint64_t hash_pod(const T& v, uint64_t h) { return hash_bytes(&v, sizeof v, h); }

uint64_t hash_texture(const ImTextureData* td)
{
    uint64_t h = 0xCBF29CE484222325ull;
    h = hash_pod((int)td->Format, h);
    h = hash_pod(td->Width, h);
    h = hash_pod(td->Height, h);
    return hash_bytes(td->Pixels, (size_t)td->Width * td->Height * td->BytesPerPixel, h);
}

void noop_callback(const ImDrawList*, const ImDrawCmd*) {}

struct Out
{
    std::vector<uint8_t> b;
    template <class T> void put(const T& v) { const uint8_t* p = (const uint8_t*)&v; b.insert(b.end(), p, p + sizeof v); }
    void put(const void* p, size_t n) { const uint8_t* q = (const uint8_t*)p; b.insert(b.end(), q, q + n); }
};

struct In
{
    const uint8_t* p; size_t n; size_t pos = 0; bool ok = true;
    template <class T> T get() { T v{}; if (pos + sizeof v > n) { ok = false; return v; } memcpy(&v, p + pos, sizeof v); pos += sizeof v; return v; }
    const uint8_t* take(size_t len) { if (pos + len > n) { ok = false; return nullptr; } const uint8_t* r = p + pos; pos += len; return r; }
};

bool read_file(const std::string& path, std::vector<uint8_t>& out)
{
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    const long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    out.resize((size_t)size);
    const bool ok = size == 0 || fread(out.data(), 1, (size_t)size, f) == (size_t)size;
    fclose(f);
    return ok;
}

bool write_file(const std::string& path, const std::vector<uint8_t>& data)
{
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = fwrite(data.data(), 1, data.size(), f) == data.size();
    return fclose(f) == 0 && ok;
}

std::string dir_of(const std::string& path)
{
    const size_t s = path.find_last_of("/\\");
    return s == std::string::npos ? std::string(".") : path.substr(0, s);
}

std::string tex_path(const std::string& dir, uint64_t hash)
{
    char name[64];
    snprintf(name, sizeof name, "/tex_%016llx.bin", (unsigned long long)hash);
    return dir + name;
}

bool is_reset_callback(ImDrawCallback cb)
{
    if (cb == (ImDrawCallback)(intptr_t)-8) return true;
    ImGuiContext* ctx = ImGui::GetCurrentContext();
    return ctx && ImGui::GetPlatformIO().DrawCallback_ResetRenderState && cb == ImGui::GetPlatformIO().DrawCallback_ResetRenderState;
}

}   // namespace

// Writer ---------------------------------------------------------------------------------------

DrawDataWriter::DrawDataWriter(const std::string& dir) : dir_(dir) {}

void DrawDataWriter::collect(const ImDrawData* dd, std::vector<Tex>& out)
{
    for (const ImDrawList* l : dd->CmdLists)
        for (const ImDrawCmd& c : l->CmdBuffer) {
            ImTextureData* td = c.TexRef._TexData;
            if (!td || !td->Pixels || td->Width <= 0 || td->Height <= 0) continue;
            bool seen = false;
            for (const Tex& t : out) seen |= t.td == td;
            if (!seen) out.push_back({td, hash_texture(td)});
        }
}

uint64_t DrawDataWriter::hash(const ImDrawData* dd)
{
    std::vector<Tex> tex;
    collect(dd, tex);
    uint64_t h = 0xCBF29CE484222325ull;
    h = hash_pod(dd->DisplayPos, h);
    h = hash_pod(dd->DisplaySize, h);
    h = hash_pod(dd->FramebufferScale, h);
    for (const Tex& t : tex) h = hash_pod(t.hash, h);
    for (const ImDrawList* l : dd->CmdLists) {
        h = hash_bytes(l->VtxBuffer.Data, (size_t)l->VtxBuffer.Size * sizeof(ImDrawVert), h);
        h = hash_bytes(l->IdxBuffer.Data, (size_t)l->IdxBuffer.Size * sizeof(ImDrawIdx), h);
        for (const ImDrawCmd& c : l->CmdBuffer) {
            h = hash_pod(c.ClipRect, h);
            h = hash_pod(c.VtxOffset, h);
            h = hash_pod(c.IdxOffset, h);
            h = hash_pod(c.ElemCount, h);
            h = hash_pod(c.TexRef._TexData ? c.TexRef._TexData->Width : -1, h);
            h = hash_pod((uint32_t)(c.UserCallback ? 1 : 0), h);
        }
    }
    return h;
}

bool DrawDataWriter::save(const std::string& name, const ImDrawData* dd, size_t* bytes_written)
{
    std::vector<Tex> tex;
    collect(dd, tex);
    size_t total = 0;
    for (const Tex& t : tex) {
        if (saved_tex_.count(t.hash)) continue;
        Out o;
        o.put(kTexMagic);
        o.put((uint32_t)t.td->Format);
        o.put((uint32_t)t.td->Width);
        o.put((uint32_t)t.td->Height);
        o.put(t.td->Pixels, (size_t)t.td->Width * t.td->Height * t.td->BytesPerPixel);
        if (!write_file(tex_path(dir_, t.hash), o.b)) return false;
        saved_tex_.insert(t.hash);
        tex_bytes_ += o.b.size();
        total += o.b.size();
    }

    Out o;
    o.put(kFrameMagic);
    o.put(kVersion);
    o.put((uint32_t)sizeof(ImDrawVert));
    o.put((uint32_t)sizeof(ImDrawIdx));
    o.put(dd->DisplayPos);
    o.put(dd->DisplaySize);
    o.put(dd->FramebufferScale);
    o.put((uint32_t)tex.size());
    for (const Tex& t : tex) o.put(t.hash);
    o.put((uint32_t)dd->CmdLists.Size);
    for (const ImDrawList* l : dd->CmdLists) {
        o.put((uint32_t)l->VtxBuffer.Size);
        o.put((uint32_t)l->IdxBuffer.Size);
        o.put((uint32_t)l->CmdBuffer.Size);
        o.put(l->VtxBuffer.Data, (size_t)l->VtxBuffer.Size * sizeof(ImDrawVert));
        o.put(l->IdxBuffer.Data, (size_t)l->IdxBuffer.Size * sizeof(ImDrawIdx));
        for (const ImDrawCmd& c : l->CmdBuffer) {
            int ti = -1;
            for (size_t k = 0; k < tex.size(); ++k)
                if (tex[k].td == c.TexRef._TexData) ti = (int)k;
            o.put(c.ClipRect);
            o.put((int32_t)ti);
            o.put((uint32_t)c.VtxOffset);
            o.put((uint32_t)c.IdxOffset);
            o.put((uint32_t)c.ElemCount);
            o.put((uint32_t)(!c.UserCallback ? Kind_Draw : is_reset_callback(c.UserCallback) ? Kind_Reset : Kind_Callback));
        }
    }
    if (!write_file(dir_ + "/" + name + ".frame", o.b)) return false;
    total += o.b.size();
    if (bytes_written) *bytes_written = total;
    return true;
}

// Loader ---------------------------------------------------------------------------------------

ReplayFrame::~ReplayFrame() { clear(); }

void ReplayFrame::clear()
{
    for (ImDrawList* l : lists_) IM_DELETE(l);
    lists_.clear();
    for (ImTextureData* t : dying_) IM_DELETE(t);
    dying_.clear();
    textures.clear();
    dd.Clear();
}

DrawDataLoader::~DrawDataLoader()
{
    for (auto& kv : cache_) IM_DELETE(kv.second.td);
    IM_DELETE(placeholder_);
}

ImTextureData* DrawDataLoader::get_texture(const std::string& dir, uint64_t hash, std::string* error)
{
    auto it = cache_.find(hash);
    if (it != cache_.end()) {
        it->second.last_use = clock_;
        return it->second.td;
    }
    std::vector<uint8_t> file;
    if (!read_file(tex_path(dir, hash), file)) {
        if (error) *error = "missing texture file " + tex_path(dir, hash);
        return nullptr;
    }
    In in{file.data(), file.size()};
    if (in.get<uint32_t>() != kTexMagic) { if (error) *error = "bad texture file"; return nullptr; }
    const uint32_t fmt = in.get<uint32_t>(), w = in.get<uint32_t>(), h = in.get<uint32_t>();
    const size_t bpp = fmt == (uint32_t)ImTextureFormat_Alpha8 ? 1 : 4;
    const uint8_t* px = in.take((size_t)w * h * bpp);
    if (!in.ok || !px) { if (error) *error = "truncated texture file"; return nullptr; }
    ImTextureData* td = IM_NEW(ImTextureData);
    td->Create((ImTextureFormat)fmt, (int)w, (int)h);
    memcpy(td->Pixels, px, (size_t)w * h * bpp);
    td->UpdateRect = ImTextureRect{0, 0, (unsigned short)std::min(w, 65535u), (unsigned short)std::min(h, 65535u)};
    td->UsedRect = td->UpdateRect;
    cache_[hash] = {td, clock_};
    return td;
}

bool DrawDataLoader::load(const std::string& path, ReplayFrame& out, std::string* error)
{
    out.clear();
    std::vector<uint8_t> file;
    if (!read_file(path, file)) { if (error) *error = "cannot read " + path; return false; }
    In in{file.data(), file.size()};
    if (in.get<uint32_t>() != kFrameMagic || in.get<uint32_t>() != kVersion) { if (error) *error = "not a frame file (or other version)"; return false; }
    if (in.get<uint32_t>() != sizeof(ImDrawVert) || in.get<uint32_t>() != sizeof(ImDrawIdx)) { if (error) *error = "vertex/index layout differs"; return false; }
    ++clock_;
    const std::string dir = dir_of(path);
    out.dd.Valid = true;
    out.dd.DisplayPos = in.get<ImVec2>();
    out.dd.DisplaySize = in.get<ImVec2>();
    out.dd.FramebufferScale = in.get<ImVec2>();
    out.width = (int)(out.dd.DisplaySize.x * out.dd.FramebufferScale.x + 0.5f);
    out.height = (int)(out.dd.DisplaySize.y * out.dd.FramebufferScale.y + 0.5f);
    out.name = path.substr(path.find_last_of("/\\") + 1);

    const uint32_t ntex = in.get<uint32_t>();
    if (!in.ok || ntex > 4096) { if (error) *error = "corrupt frame"; return false; }
    std::vector<ImTextureData*> tex(ntex);
    std::vector<ImTextureData*> fresh;
    for (uint32_t i = 0; i < ntex; ++i) {
        const uint64_t hash = in.get<uint64_t>();
        tex[i] = get_texture(dir, hash, error);
        if (!tex[i]) return false;
        fresh.push_back(tex[i]);
    }

    const uint32_t nlists = in.get<uint32_t>();
    if (!in.ok || nlists > (1u << 20)) { if (error) *error = "corrupt frame"; return false; }
    bool uses_placeholder = false;
    for (uint32_t li = 0; li < nlists; ++li) {
        const uint32_t nv = in.get<uint32_t>(), ni = in.get<uint32_t>(), nc = in.get<uint32_t>();
        const uint8_t* vp = in.take((size_t)nv * sizeof(ImDrawVert));
        const uint8_t* ip = in.take((size_t)ni * sizeof(ImDrawIdx));
        if (!in.ok) { if (error) *error = "truncated frame"; return false; }
        ImDrawList* l = IM_NEW(ImDrawList)(ImGui::GetDrawListSharedData());
        out.lists_.push_back(l);
        l->VtxBuffer.resize((int)nv);
        l->IdxBuffer.resize((int)ni);
        if (nv) memcpy(l->VtxBuffer.Data, vp, (size_t)nv * sizeof(ImDrawVert));
        if (ni) memcpy(l->IdxBuffer.Data, ip, (size_t)ni * sizeof(ImDrawIdx));
        l->CmdBuffer.resize((int)nc);
        for (uint32_t ci = 0; ci < nc; ++ci) {
            ImDrawCmd& c = l->CmdBuffer[(int)ci];
            c = ImDrawCmd();
            c.ClipRect = in.get<ImVec4>();
            const int32_t ti = in.get<int32_t>();
            c.VtxOffset = in.get<uint32_t>();
            c.IdxOffset = in.get<uint32_t>();
            c.ElemCount = in.get<uint32_t>();
            const uint32_t kind = in.get<uint32_t>();
            if (ti >= 0 && (uint32_t)ti < ntex) {
                c.TexRef._TexData = tex[ti];
            } else {
                if (!placeholder_) {   // opaque 8x8 checker
                    placeholder_ = IM_NEW(ImTextureData);
                    placeholder_->Create(ImTextureFormat_RGBA32, 8, 8);
                    for (int y = 0; y < 8; ++y)
                        for (int x = 0; x < 8; ++x) *(uint32_t*)placeholder_->GetPixelsAt(x, y) = ((x ^ y) & 1) ? 0xFFC8A040u : 0xFF303860u;
                }
                c.TexRef._TexData = placeholder_;
                uses_placeholder = true;
            }
            if (kind != Kind_Draw) c.UserCallback = noop_callback;
            if (!in.ok) { if (error) *error = "truncated frame"; return false; }
        }
        out.dd.CmdLists.push_back(l);
        out.dd.TotalVtxCount += (int)nv;
        out.dd.TotalIdxCount += (int)ni;
    }
    out.dd.CmdListsCount = out.dd.CmdLists.Size;
    if (uses_placeholder) fresh.push_back(placeholder_);
    // Every texture the frame uses is listed (the D3D11 reference lends the ones whose status is OK).
    for (ImTextureData* t : fresh)
        if (std::find(out.textures.begin(), out.textures.end(), t) == out.textures.end()) out.textures.push_back(t);

    // Evict textures no recent frame used (they were created by an earlier render).
    for (auto it = cache_.begin(); it != cache_.end();) {
        if (clock_ - it->second.last_use > (uint64_t)keep_ && it->second.td->Status == ImTextureStatus_OK) {
            ImTextureData* t = it->second.td;
            t->WantDestroyNextFrame = true;
            t->UnusedFrames = 1;
            t->SetStatus(ImTextureStatus_WantDestroy);
            out.textures.push_back(t);
            out.dying_.push_back(t);
            it = cache_.erase(it);
        } else {
            ++it;
        }
    }
    out.dd.Textures = &out.textures;
    return true;
}

void DrawDataLoader::release_all(ReplayFrame& out)
{
    out.clear();
    for (auto& kv : cache_) {
        ImTextureData* t = kv.second.td;
        if (t->Status == ImTextureStatus_OK) {
            t->UnusedFrames = 1;
            t->WantDestroyNextFrame = true;
            t->SetStatus(ImTextureStatus_WantDestroy);
            out.textures.push_back(t);
        }
    }
    if (placeholder_ && placeholder_->Status == ImTextureStatus_OK) {
        placeholder_->UnusedFrames = 1;
        placeholder_->WantDestroyNextFrame = true;
        placeholder_->SetStatus(ImTextureStatus_WantDestroy);
        out.textures.push_back(placeholder_);
    }
    out.dd.Valid = true;
    out.dd.Textures = &out.textures;
}
