// imgui_soft_corpus: runs Dear ImGui Test Engine's test suite (third_party/imgui_test_engine) headless
// and records the draw data of the frames it renders, for `imgui_soft_demo --replay` (correctness
// against the D3D11 backend) and benchmarking on real UI frames.
//
//   imgui_soft_corpus [--out DIR] [--every N] [--max-frames N] [--max-mb N] [--size WxH]
//                     [--filter SPEC] [--list] [--count]
//
//   --out DIR       corpus directory (default build/corpus)
//   --every N       consider every Nth rendered frame (default 1); identical frames are never written twice
//   --max-frames N  stop after writing N frames (default 5000);  --max-mb N: stop after N MB (default 2000)
//   --size WxH      display size (default 2560x1440)
//   --filter SPEC   test selection as for imgui_test_suite (default "tests": every test, no perf tests)
//   --count         write nothing, only count rendered / unique frames
//
// This file follows imgui_test_suite.cpp's main(), with the null app backend inlined and the draw data
// recorded after ImGui::Render().
#ifdef _MSC_VER
#pragma warning(disable : 4996)
#endif
#define IMGUI_DEFINE_MATH_OPERATORS
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <filesystem>
#include <string>
#include <unordered_set>

#include "drawdata_io.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "imgui_test_engine/imgui_te_context.h"
#include "imgui_test_engine/imgui_te_engine.h"
#include "imgui_test_engine/imgui_te_exporters.h"
#include "imgui_test_engine/imgui_te_internal.h"
#include "imgui_test_engine/imgui_te_ui.h"
#include "imgui_test_engine/imgui_te_utils.h"

extern void RegisterTests_All(ImGuiTestEngine* e);   // imgui_test_suite/imgui_tests_core.cpp

void RegisterTests_Docking(ImGuiTestEngine*) {}   // the docking tests need the docking branch

#ifndef CORPUS_FONT_DIR
#define CORPUS_FONT_DIR "."
#endif

static std::string sanitize(const char* s)
{
    std::string r;
    for (; s && *s; ++s) r += (isalnum((unsigned char)*s) || *s == '_' || *s == '-') ? *s : '_';
    return r;
}

// What the null app of imgui_app does with the texture requests, so fonts get a TexID and a status.
static void process_textures(ImDrawData* dd)
{
    if (!dd->Textures) return;
    for (ImTextureData* tex : *dd->Textures) {
        if (tex->Status == ImTextureStatus_WantCreate) { tex->SetTexID(0x42424242); tex->SetStatus(ImTextureStatus_OK); }
        if (tex->Status == ImTextureStatus_WantUpdates) tex->SetStatus(ImTextureStatus_OK);
        if (tex->Status == ImTextureStatus_WantDestroy) { tex->SetTexID(ImTextureID_Invalid); tex->SetStatus(ImTextureStatus_Destroyed); }
    }
}

// The suite's own UI (imgui_test_suite.cpp, TestSuite_ShowUI): several tests expect the "Dear ImGui
// Demo" and "Hello, world!" windows to exist, and they are part of every recorded frame.
static void show_ui(ImGuiTestEngine* engine)
{
    ImGuiTestEngine_ShowTestEngineWindows(engine, nullptr);
    static bool show_demo_window = true, show_another_window = false;
    static float f = 0.0f, clear_color[4] = {0.45f, 0.55f, 0.60f, 1.00f};
    static int counter = 0;
    if (show_demo_window) ImGui::ShowDemoWindow(&show_demo_window);
    ImGui::Begin("Hello, world!");
    ImGui::Text("This is some useful text.");
    ImGui::Checkbox("Demo Window", &show_demo_window);
    ImGui::Checkbox("Another Window", &show_another_window);
    ImGui::SliderFloat("float", &f, 0.0f, 1.0f);
    ImGui::ColorEdit3("clear color", clear_color);
    if (ImGui::Button("Button")) counter++;
    ImGui::SameLine();
    ImGui::Text("counter = %d", counter);
    ImGui::Text("Application average %.3f ms/frame (%.1f FPS)", 1000.0f / ImGui::GetIO().Framerate, ImGui::GetIO().Framerate);
    ImGui::End();
    if (show_another_window) {
        ImGui::Begin("Another Window", &show_another_window);
        ImGui::Text("Hello from another window!");
        if (ImGui::Button("Close Me")) show_another_window = false;
        ImGui::End();
    }
}

int main(int argc, char** argv)
{
    std::string out_dir = "build/corpus", filter = "tests";
    int every = 1, max_frames = 5000, max_mb = 2000, width = 2560, height = 1440;
    bool count_only = false, list = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--every" && i + 1 < argc) every = std::max(1, atoi(argv[++i]));
        else if (a == "--max-frames" && i + 1 < argc) max_frames = atoi(argv[++i]);
        else if (a == "--max-mb" && i + 1 < argc) max_mb = atoi(argv[++i]);
        else if (a == "--size" && i + 1 < argc) sscanf(argv[++i], "%dx%d", &width, &height);
        else if (a == "--filter" && i + 1 < argc) filter = argv[++i];
        else if (a == "--count") count_only = true;
        else if (a == "--list") list = true;
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (!count_only && !list) std::filesystem::create_directories(out_dir);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    static std::string ini = out_dir + "_imgui.ini";
    io.IniFilename = ini.c_str();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.ConfigDebugIsDebuggerPresent = ImOsIsDebuggerPresent();
    ImGui::StyleColorsDark();
    // The null app backend.
    io.DisplaySize = ImVec2((float)width, (float)height);
    io.BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset | ImGuiBackendFlags_HasMouseCursors | ImGuiBackendFlags_RendererHasTextures;

    ImGuiTestEngine* engine = ImGuiTestEngine_CreateContext();
    ImGuiTestEngineIO& test_io = ImGuiTestEngine_GetIO(engine);
    test_io.ConfigRunSpeed = ImGuiTestRunSpeed_Fast;
    test_io.ConfigVerboseLevel = ImGuiTestVerboseLevel_Warning;
    test_io.ConfigVerboseLevelOnError = ImGuiTestVerboseLevel_Debug;
    test_io.ConfigCaptureEnabled = false;
    test_io.CheckDrawDataIntegrity = true;
    test_io.ConfigFixedDeltaTime = 1.0f / 60.0f;   // deterministic frames
    test_io.ConfigWatchdogWarning = 15.0f;
    test_io.ConfigWatchdogKillTest = 30.0f;
    test_io.ConfigWatchdogKillApp = 35.0f;
    test_io.ConfigLogToTTY = true;
    strcpy(test_io.GitBranchName, "v1.92.8");

    RegisterTests_All(engine);
    ImGuiTestEngine_QueueTests(engine, ImGuiTestGroup_Unknown, filter.c_str(), ImGuiTestRunFlags_RunFromCommandLine);
    if (list) {
        ImVector<ImGuiTestRunTask> tests;
        ImGuiTestEngine_GetTestQueue(engine, &tests);
        for (ImGuiTestRunTask& t : tests) printf("Test: '%s' '%s'\n", t.Test->Category, t.Test->Name);
        return 0;
    }
    ImGuiTestEngine_Start(engine, ImGui::GetCurrentContext());
    ImGuiTestEngine_InstallDefaultCrashHandler();

    ImGuiStyle& style = ImGui::GetStyle();
    style.FontSizeBase = 13.0f;
    style.FontScaleDpi = 1.0f;
    io.Fonts->AddFontDefault();
    io.Fonts->AddFontFromFileTTF(CORPUS_FONT_DIR "/NotoSans-Regular.ttf", 16.0f);
    io.Fonts->AddFontFromFileTTF(CORPUS_FONT_DIR "/Roboto-Medium.ttf", 16.0f);

    DrawDataWriter writer(out_dir);
    std::unordered_set<uint64_t> seen;
    int frames = 0, considered = 0, unique = 0, written = 0, empty = 0;
    size_t bytes = 0;
    bool stop = false;
    std::string last_test;
    printf("corpus: %dx%d, filter '%s', every %d, out %s\n", width, height, filter.c_str(), every, count_only ? "(count only)" : out_dir.c_str());
    fflush(stdout);

    bool aborted = false;
    while (!stop) {
        if (aborted && ImGuiTestEngine_TryAbortEngine(engine)) break;
        ImGui::NewFrame();
        show_ui(engine);
        if (!test_io.IsCapturing && ImGuiTestEngine_IsUsingSimulatedInputs(engine))
            ImGui::RenderMouseCursor(io.MousePos, 1.0f, ImGui::GetMouseCursor(), IM_COL32_WHITE, IM_COL32_BLACK, IM_COL32(0, 0, 0, 48));
        ImGui::Render();
        if (!test_io.IsRunningTests) break;

        ImDrawData* dd = ImGui::GetDrawData();
        ++frames;
        if (dd->TotalVtxCount > 0 && (frames - 1) % every == 0) {
            ++considered;
            if (seen.insert(writer.hash(dd)).second) {
                ++unique;
                const char* tname = engine->TestContext && engine->TestContext->Test ? engine->TestContext->Test->Name : "idle";
                if (!count_only) {
                    char name[256];
                    snprintf(name, sizeof name, "f%06d_%s", frames, sanitize(tname).c_str());
                    size_t b = 0;
                    if (!writer.save(name, dd, &b)) { fprintf(stderr, "cannot write %s\n", name); return 1; }
                    bytes += b;
                    ++written;
                    if (written >= max_frames || bytes >= (size_t)max_mb << 20) { printf("limit reached\n"); stop = true; }
                }
            }
        } else if (dd->TotalVtxCount == 0) {
            ++empty;
        }
        process_textures(dd);
        ImGuiTestEngine_PostSwap(engine);
        if (frames % 20000 == 0) { printf("  %d frames, %d unique, %d written, %.1f MB\n", frames, unique, written, bytes / 1048576.0); fflush(stdout); }
    }
    ImGuiTestEngine_Stop(engine);

    ImGuiTestEngineResultSummary summary;
    ImGuiTestEngine_GetResultSummary(engine, &summary);
    ImGuiTestEngine_PrintResultSummary(engine);
    printf("corpus: %d frames rendered (%d empty), %d considered, %d unique, %d written, %.1f MB (%d textures, %.1f MB of them)\n", frames, empty, considered, unique, written,
           bytes / 1048576.0, writer.texture_count(), writer.texture_bytes() / 1048576.0);
    printf("tests: %d tested, %d succeeded\n", summary.CountTested, summary.CountSuccess);

    ImGui::DestroyContext();
    ImGuiTestEngine_DestroyContext(engine);
    return 0;
}
