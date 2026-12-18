// Benchmark scenes. "demo" is the Dear ImGui demo with several of its example windows open, laid
// out over the target; the others stress one kind of content each, or change the style.
// imgui_demo.cpp is compiled here (not in the imgui library) so its static example functions can
// be called directly.
#include "imgui_demo.cpp"
#include "imgui_internal.h"

#include "demo_scene.h"

#include <string.h>

namespace {

struct Placement { const char* name; ImVec2 pos, size; };

// Columns over 2560 x 1440 (the main menu bar takes the top ~20 px), scaled to the target.
const Placement kLayout[] = {
    {"Dear ImGui Demo",              {10, 30},    {640, 1400}},
    {"Example: Custom rendering",    {660, 30},   {640, 700}},
    {"Dear ImGui Style Editor",      {660, 740},  {640, 690}},
    {"Example: Assets Browser",      {1310, 30},  {620, 640}},
    {"Example: Console",             {1310, 680}, {620, 360}},
    {"Example: Log",                 {1310, 1050}, {620, 380}},
    {"Example: Image Viewer",        {1940, 30},  {610, 460}},
    {"Example: Property editor",     {1940, 500}, {610, 380}},
    {"Dear ImGui Metrics/Debugger",  {1940, 890}, {610, 540}},
};

const char* const kScenes[] = {"demo", "demo-light", "demo-noaa", "demo-x2", "text", "shapes", "overlap", "images"};

ImVec2 scaled(ImVec2 v, ImVec2 s) { return ImVec2(v.x * s.x, v.y * s.y); }

void demo_windows(int frame, ImVec2 display)
{
    static ImGuiDemoWindowData data;
    static bool open[9] = {true, true, true, true, true, true, true, true, true};
    ShowExampleAppMainMenuBar();
    ImGui::ShowDemoWindow(&open[0]);
    // Open the sections the scene shows (Widgets, and in it Basic, Color/Picker Widgets and
    // Plotting) through the demo window's tree node state, once the window exists.
    if (frame == 0)
        if (ImGuiWindow* w = ImGui::FindWindowByName("Dear ImGui Demo")) {
            const char* const ids[] = {"Widgets", "Basic", "Color/Picker Widgets", "Plotting"};
            for (const char* id : ids) w->StateStorage.SetInt(ImHashStr(id, 0, w->ID), 1);
        }
    if (open[1]) ShowExampleAppCustomRendering(&open[1]);
    if (open[2]) {
        ImGui::Begin("Dear ImGui Style Editor", &open[2]);
        ImGui::ShowStyleEditor();
        ImGui::End();
    }
    if (open[3]) ShowExampleAppAssetsBrowser(&open[3]);
    if (open[4]) ShowExampleAppConsole(&open[4]);
    if (open[5]) ShowExampleAppLog(&open[5]);
    if (open[6]) ShowExampleAppImageViewer(&open[6]);
    if (open[7]) ShowExampleAppPropertyEditor(&open[7], &data);
    if (open[8]) ImGui::ShowMetricsWindow(&open[8]);
    // The windows set their own first-use positions; move them once they exist.
    if (frame == 1) {
        const ImVec2 s(display.x / 2560.0f, display.y / 1440.0f);
        for (const Placement& p : kLayout) {
            ImGui::SetWindowPos(p.name, scaled(p.pos, s));
            ImGui::SetWindowSize(p.name, scaled(p.size, s));
        }
    }
}

// One window over the whole target: a table of text, ~20k glyphs at 1440p.
void text_scene(ImVec2 display)
{
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(display);
    ImGui::Begin("Text", nullptr, ImGuiWindowFlags_NoSavedSettings);
    const int cols = 6;
    if (ImGui::BeginTable("t", cols, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_Resizable)) {
        static const char* const words[] = {"lorem", "ipsum", "dolor", "sit", "amet", "consectetur", "adipiscing", "elit",
                                            "sed", "do", "eiusmod", "tempor", "incididunt", "ut", "labore", "et", "dolore", "magna"};
        for (int row = 0; row < 120; ++row) {
            ImGui::TableNextRow();
            for (int c = 0; c < cols; ++c) {
                ImGui::TableNextColumn();
                if (c == 0) { ImGui::Text("%05d  0x%08X", row, row * 2654435761u); continue; }
                char line[128];
                int n = 0;
                for (int w = 0; n < 60; ++w) n += snprintf(line + n, sizeof line - n, "%s ", words[(row * 7 + c * 3 + w * 5) % 18]);
                ImGui::TextUnformatted(line);
            }
        }
        ImGui::EndTable();
    }
    ImGui::End();
}

// One window of draw-list shapes: filled and outlined circles, n-gons, rounded rects, gradients,
// thick lines, Bezier curves and polylines (mostly anti-aliased triangles, few rects).
void shapes_scene(int frame, ImVec2 display)
{
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(display);
    ImGui::Begin("Shapes", nullptr, ImGuiWindowFlags_NoSavedSettings);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 o = ImGui::GetCursorScreenPos();
    const float cell = 80.0f;
    const int nx = (int)((display.x - 20) / cell), ny = (int)((display.y - 60) / cell);
    const float t = (float)frame * 0.02f;
    for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx; ++x) {
            const ImVec2 p0(o.x + x * cell, o.y + y * cell), c(p0.x + cell * 0.5f, p0.y + cell * 0.5f);
            const ImU32 col = ImColor::HSV(fmodf((x * 0.05f + y * 0.11f + t), 1.0f), 0.7f, 0.9f, 0.85f);
            const float r = cell * 0.4f;
            switch ((x + y * 3) % 8) {
            case 0: dl->AddCircleFilled(c, r, col); break;
            case 1: dl->AddCircle(c, r, col, 0, 3.0f); break;
            case 2: dl->AddNgonFilled(c, r, col, 6); break;
            case 3: dl->AddRectFilled(ImVec2(p0.x + 6, p0.y + 6), ImVec2(p0.x + cell - 6, p0.y + cell - 6), col, 14.0f); break;
            case 4: dl->AddRectFilledMultiColor(ImVec2(p0.x + 4, p0.y + 4), ImVec2(p0.x + cell - 4, p0.y + cell - 4), col, IM_COL32(255, 255, 255, 255), IM_COL32(0, 0, 0, 200), col); break;
            case 5: dl->AddLine(ImVec2(p0.x + 4, p0.y + 4 + 20 * sinf(t + x)), ImVec2(p0.x + cell - 4, p0.y + cell - 4), col, 4.0f); break;
            case 6: dl->AddBezierCubic(ImVec2(p0.x + 4, p0.y + cell - 4), ImVec2(p0.x + 20, p0.y), ImVec2(p0.x + cell - 20, p0.y + cell), ImVec2(p0.x + cell - 4, p0.y + 4), col, 2.5f); break;
            default: {
                ImVec2 pts[12];
                for (int k = 0; k < 12; ++k) {
                    const float a = k * (6.2831853f / 12) + t;
                    const float rr = (k & 1) ? r * 0.45f : r;
                    pts[k] = ImVec2(c.x + cosf(a) * rr, c.y + sinf(a) * rr);
                }
                dl->AddPolyline(pts, 12, col, 1.5f, ImDrawFlags_Closed);
                dl->AddConvexPolyFilled(pts, 12, (col & 0x00FFFFFFu) | 0x40000000u);   // concave star: fine for a stress test
            }
            }
        }
    ImGui::End();
}

// Many overlapping translucent windows with ordinary widgets (overdraw and blending).
void overlap_scene(int frame, ImVec2 display)
{
    const int n = 24;
    for (int i = 0; i < n; ++i) {
        char name[32];
        snprintf(name, sizeof name, "Window %02d", i);
        const float sx = display.x / 2560.0f, sy = display.y / 1440.0f;
        ImGui::SetNextWindowPos(ImVec2((40 + (i % 12) * 150 + (i / 12) * 400) * sx, (40 + (i % 12) * 60 + (i / 12) * 120) * sy), ImGuiCond_Once);
        ImGui::SetNextWindowSize(ImVec2(720 * sx, 560 * sy), ImGuiCond_Once);
        ImGui::SetNextWindowBgAlpha(0.75f);
        ImGui::Begin(name, nullptr, ImGuiWindowFlags_NoSavedSettings);
        static float f[24], v3[24][3];
        static int item[24];
        ImGui::Text("Window %d, frame %d", i, frame);
        ImGui::SliderFloat("slider", &f[i], 0.0f, 1.0f);
        ImGui::DragFloat3("drag", v3[i]);
        const char* items[] = {"alpha", "beta", "gamma", "delta"};
        ImGui::Combo("combo", &item[i], items, 4);
        ImGui::Button("Button");
        ImGui::SameLine();
        ImGui::SmallButton("small");
        ImGui::ProgressBar(fmodf(frame * 0.01f + i * 0.05f, 1.0f));
        float vals[64];
        for (int k = 0; k < 64; ++k) vals[k] = sinf(k * 0.2f + i + frame * 0.05f);
        ImGui::PlotLines("lines", vals, 64, 0, nullptr, -1, 1, ImVec2(0, 80));
        ImGui::PlotHistogram("histogram", vals, 64, 0, nullptr, -1, 1, ImVec2(0, 80));
        ImGui::TextWrapped("The quick brown fox jumps over the lazy dog. 0123456789 !@#$%%^&*() The five boxing wizards jump quickly.");
        ImGui::End();
    }
}

// Images through the RGBA path: the font atlas magnified, minified, at fractional offsets,
// tinted, and rotated (AddImageQuad, so triangles).
void images_scene(int frame, ImVec2 display)
{
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(display);
    ImGui::Begin("Images", nullptr, ImGuiWindowFlags_NoSavedSettings);
    ImTextureRef tex = ImGui::GetIO().Fonts->TexRef;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 o = ImGui::GetCursorScreenPos();
    const float t = frame * 0.01f;
    const float sizes[] = {96, 160, 256, 400, 640};
    float x = o.x;
    for (float s : sizes) {   // whole atlas, scaled
        dl->AddImage(tex, ImVec2(x, o.y), ImVec2(x + s, o.y + s));
        x += s + 10;
    }
    // Zoomed corner of the atlas (strong magnification), at a fractional offset.
    dl->AddImage(tex, ImVec2(o.x + 0.37f, o.y + 660.5f), ImVec2(o.x + 700.37f, o.y + 1360.5f), ImVec2(0, 0), ImVec2(0.08f, 0.08f));
    // Tinted, translucent copies.
    for (int k = 0; k < 4; ++k)
        dl->AddImage(tex, ImVec2(o.x + 720 + k * 130, o.y + 700), ImVec2(o.x + 1020 + k * 130, o.y + 1000), ImVec2(0, 0), ImVec2(0.5f, 0.5f),
                     ImColor::HSV(k * 0.25f, 0.6f, 1.0f, 0.7f));
    // Rotated quads.
    for (int k = 0; k < 6; ++k) {
        const ImVec2 c(o.x + 1400 + (k % 3) * 360, o.y + 800 + (k / 3) * 330);
        const float a = t + k * 0.5f, r = 150;
        ImVec2 p[4];
        for (int j = 0; j < 4; ++j) p[j] = ImVec2(c.x + cosf(a + j * 1.5707963f) * r, c.y + sinf(a + j * 1.5707963f) * r);
        dl->AddImageQuad(tex, p[0], p[1], p[2], p[3]);
    }
    ImGui::End();
}

}   // namespace

bool demo_scene_valid(const char* name)
{
    for (const char* s : kScenes) if (!strcmp(s, name)) return true;
    return false;
}

const char* demo_scene_list() { return "demo, demo-light, demo-noaa, demo-x2, text, shapes, overlap, images"; }

void demo_scene_setup(const char* name)
{
    ImGuiStyle& style = ImGui::GetStyle();
    if (!strcmp(name, "demo-light")) {
        ImGui::StyleColorsLight();
        style.WindowRounding = 10.0f;
        style.FrameRounding = 5.0f;
        style.GrabRounding = 5.0f;
        style.ChildRounding = 6.0f;
        style.PopupRounding = 6.0f;
        style.ScrollbarRounding = 9.0f;
        style.TabRounding = 6.0f;
        style.FrameBorderSize = 1.0f;
    } else if (!strcmp(name, "demo-noaa")) {
        style.AntiAliasedLines = false;
        style.AntiAliasedLinesUseTex = false;
        style.AntiAliasedFill = false;
    } else if (!strcmp(name, "demo-x2")) {
        style.ScaleAllSizes(2.0f);
        style.FontScaleMain = 2.0f;
    }
}

void demo_scene(const char* name, int frame, ImVec2 display)
{
    if (!strncmp(name, "demo", 4)) demo_windows(frame, display);
    else if (!strcmp(name, "text")) text_scene(display);
    else if (!strcmp(name, "shapes")) shapes_scene(frame, display);
    else if (!strcmp(name, "overlap")) overlap_scene(frame, display);
    else if (!strcmp(name, "images")) images_scene(frame, display);
}
