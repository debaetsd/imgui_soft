// Draw data recorder and loader: one ImDrawData frame per file, textures stored once per content.
//
// A corpus directory holds
//   <name>.frame      display pos/size/scale, every draw list (vertices, indices, commands) and the
//                     textures the commands reference (by content hash)
//   tex_<hash>.bin    the full pixels and format of one texture (shared by all frames that use it)
//
// Callback commands are recorded as a marker only; on load they become a no-op callback (the
// ImDrawCallback_ResetRenderState kind is kept as a no-op too, so every renderer sees a valid
// function pointer). Textures referenced by raw ImTextureID (not by an ImTextureData) cannot be
// recorded; they load as a small opaque checker image.
#pragma once
#include <stdint.h>

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "imgui.h"

// Recording ------------------------------------------------------------------------------------

class DrawDataWriter
{
public:
    explicit DrawDataWriter(const std::string& dir);

    // Content hash of the frame (geometry, commands, display parameters, texture pixels).
    uint64_t hash(const ImDrawData* dd);
    // Writes <dir>/<name>.frame (and the textures it needs that are not on disk yet).
    bool save(const std::string& name, const ImDrawData* dd, size_t* bytes_written = nullptr);
    size_t texture_bytes() const { return tex_bytes_; }
    int    texture_count() const { return (int)saved_tex_.size(); }

private:
    struct Tex { ImTextureData* td; uint64_t hash; };
    void collect(const ImDrawData* dd, std::vector<Tex>& out);
    std::string dir_;
    std::unordered_set<uint64_t> saved_tex_;
    size_t tex_bytes_ = 0;
};

// Replay ---------------------------------------------------------------------------------------

// One loaded frame. The draw lists belong to the frame; textures belong to the loader (they stay
// alive across frames so the renderer creates each one once).
struct ReplayFrame
{
    ImDrawData                dd;
    ImVector<ImTextureData*>  textures;   // dd.Textures points here: new ones (WantCreate), evicted ones (WantDestroy)
    int                       width = 0, height = 0;   // framebuffer pixels
    std::string               name;

    ReplayFrame() = default;
    ReplayFrame(const ReplayFrame&) = delete;
    ReplayFrame& operator=(const ReplayFrame&) = delete;
    ~ReplayFrame();
    void clear();

private:
    friend class DrawDataLoader;
    std::vector<ImDrawList*>     lists_;
    std::vector<ImTextureData*>  dying_;   // owned here, deleted once rendered (status Destroyed)
};

// Needs a current ImGui context (draw lists use its shared draw data). The renderer must process
// frame.dd.Textures (ImGui_ImplSoft_RenderDrawData does), which creates/destroys the textures.
class DrawDataLoader
{
public:
    explicit DrawDataLoader(int keep_frames = 64) : keep_(keep_frames) {}
    ~DrawDataLoader();
    bool load(const std::string& path, ReplayFrame& out, std::string* error = nullptr);
    // Puts every cached texture into out.dd.Textures as WantDestroy: render it once, then drop `out`.
    void release_all(ReplayFrame& out);

private:
    struct Entry { ImTextureData* td; uint64_t last_use; };
    ImTextureData* get_texture(const std::string& dir, uint64_t hash, std::string* error);
    std::unordered_map<uint64_t, Entry> cache_;
    ImTextureData* placeholder_ = nullptr;
    uint64_t clock_ = 0;
    int keep_;
};
