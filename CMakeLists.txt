cmake_minimum_required(VERSION 3.25)
project(imgui_soft LANGUAGES CXX)

# The backend is imgui_impl_soft.h + imgui_impl_soft.cpp: add those two files to your own build
# (C++17, AVX2). This file builds them with the example and the test/benchmark tools (Windows,
# MSVC: they use the Win32 and D3D11 backends).

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

if(MSVC)
  add_compile_options(/permissive- /utf-8 /arch:AVX2 /Zi /Gy /O2 /GS-)
  add_compile_definitions(WIN32_LEAN_AND_MEAN NOMINMAX UNICODE _UNICODE _CRT_SECURE_NO_WARNINGS)
  add_link_options(/DEBUG /OPT:REF /OPT:ICF)
else()
  add_compile_options(-O2 -march=x86-64-v3)
endif()

# Dear ImGui (git submodule, tag v1.92.8).
set(IMGUI ${CMAKE_SOURCE_DIR}/third_party/imgui)
if(NOT EXISTS ${IMGUI}/imgui.h)
  message(FATAL_ERROR "third_party/imgui is missing: run  git submodule update --init")
endif()
add_library(imgui STATIC ${IMGUI}/imgui.cpp ${IMGUI}/imgui_draw.cpp ${IMGUI}/imgui_tables.cpp ${IMGUI}/imgui_widgets.cpp)
target_include_directories(imgui PUBLIC ${IMGUI} ${IMGUI}/backends)

# The backend, built as C++17 to keep it usable from C++17 projects.
add_library(imgui_impl_soft STATIC imgui_impl_soft.cpp imgui_impl_soft.h)
set_target_properties(imgui_impl_soft PROPERTIES CXX_STANDARD 17)
target_include_directories(imgui_impl_soft PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(imgui_impl_soft PUBLIC imgui)
if(MSVC)
  set(SOFT_WARNINGS /W4 /wd4324)
else()
  set(SOFT_WARNINGS -Wall -Wextra)
endif()
target_compile_options(imgui_impl_soft PRIVATE ${SOFT_WARNINGS})

if(WIN32 AND MSVC)
  # Example: the Dear ImGui demo window on the Win32 backend, drawn by imgui_impl_soft, with a
  # stats/debug window (F1).
  add_executable(imgui_soft_play WIN32 examples/play.cpp ${IMGUI}/imgui_demo.cpp ${IMGUI}/backends/imgui_impl_win32.cpp)
  set_source_files_properties(${IMGUI}/imgui_demo.cpp ${IMGUI}/backends/imgui_impl_win32.cpp PROPERTIES COMPILE_OPTIONS /W0)
  target_link_libraries(imgui_soft_play PRIVATE imgui_impl_soft dwmapi)

  # Benchmark and validation tool; the official D3D11 backend is the reference for --check and
  # --replay. imgui_demo.cpp is compiled by tests/demo_scene.cpp.
  add_executable(imgui_soft_demo tests/main.cpp tests/demo_scene.cpp tests/d3d11_reference.cpp tests/drawdata_io.cpp
    ${IMGUI}/backends/imgui_impl_dx11.cpp ${IMGUI}/backends/imgui_impl_win32.cpp)
  set_source_files_properties(tests/demo_scene.cpp ${IMGUI}/backends/imgui_impl_dx11.cpp ${IMGUI}/backends/imgui_impl_win32.cpp
    PROPERTIES COMPILE_OPTIONS /W0)
  set_source_files_properties(tests/main.cpp tests/d3d11_reference.cpp tests/drawdata_io.cpp examples/play.cpp PROPERTIES COMPILE_OPTIONS "${SOFT_WARNINGS}")
  target_link_libraries(imgui_soft_demo PRIVATE imgui_impl_soft d3d11 d3dcompiler)

  # Corpus generator (scripts/build.ps1 -Corpus): Dear ImGui Test Engine's test suite runs headless
  # and the draw data of its frames is recorded for `imgui_soft_demo --replay`. Separate imgui
  # build with IMGUI_ENABLE_TEST_ENGINE (tests/corpus_imconfig.h); nothing above is affected.
  option(IMGUI_SOFT_CORPUS "Build imgui_soft_corpus (needs the third_party/imgui_test_engine submodule)" OFF)
  if(IMGUI_SOFT_CORPUS)
    set(TE ${CMAKE_SOURCE_DIR}/third_party/imgui_test_engine)
    if(NOT EXISTS ${TE}/imgui_test_engine/imgui_te_engine.h)
      message(FATAL_ERROR "third_party/imgui_test_engine is missing: run  git submodule update --init")
    endif()
    file(GLOB TE_SOURCES ${TE}/imgui_test_engine/*.cpp)
    file(GLOB TE_SUITE_SOURCES ${TE}/imgui_test_suite/imgui_tests_*.cpp)
    list(FILTER TE_SUITE_SOURCES EXCLUDE REGEX "imgui_tests_docking\\.cpp$")   # docking branch only (needs imgui_impl_null.h); stubbed in corpus_main.cpp
    add_executable(imgui_soft_corpus tests/corpus_main.cpp tests/drawdata_io.cpp ${TE_SOURCES} ${TE_SUITE_SOURCES}
      ${IMGUI}/imgui.cpp ${IMGUI}/imgui_draw.cpp ${IMGUI}/imgui_tables.cpp ${IMGUI}/imgui_widgets.cpp ${IMGUI}/imgui_demo.cpp)
    target_include_directories(imgui_soft_corpus PRIVATE tests ${IMGUI} ${TE} ${TE}/imgui_test_suite)
    target_compile_definitions(imgui_soft_corpus PRIVATE IMGUI_USER_CONFIG="corpus_imconfig.h" CORPUS_FONT_DIR="${TE}/imgui_test_suite/assets/fonts")
    set_source_files_properties(${TE_SOURCES} ${TE_SUITE_SOURCES} ${IMGUI}/imgui.cpp ${IMGUI}/imgui_draw.cpp ${IMGUI}/imgui_tables.cpp
      ${IMGUI}/imgui_widgets.cpp ${IMGUI}/imgui_demo.cpp PROPERTIES COMPILE_OPTIONS /W0)
    target_compile_options(imgui_soft_corpus PRIVATE /Zc:char8_t-)   # the suite uses u8"" literals as const char*
    target_link_libraries(imgui_soft_corpus PRIVATE dbghelp)
  endif()
endif()
