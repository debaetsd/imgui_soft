// imconfig for the corpus tool (imgui_soft_corpus): Dear ImGui built with the Test Engine enabled.
// Mirrors third_party/imgui_test_engine/imgui_test_suite/imgui_test_suite_imconfig.h, without the
// platform backends and without ImPlot (a separate git submodule of the Test Engine, not fetched). The normal
// imgui_soft build does not use this file.
#pragma once
#include "imconfig.h"

#ifndef IMGUI_HAS_IMSTR
#define IMGUI_DISABLE_OBSOLETE_FUNCTIONS
#endif

#define IMGUI_BROKEN_TESTS 0
#define IMGUI_TEST_ENGINE_ENABLE_COROUTINE_STDTHREAD_IMPL 1
#define IMGUI_TEST_ENGINE_ENABLE_IMPLOT 0

#include "imgui_test_engine/imgui_te_imconfig.h"

#ifndef IM_ASSERT
#define IM_ASSERT(_EXPR)                IM_TEST_ENGINE_ASSERT(_EXPR)
#endif
