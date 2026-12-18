#pragma once
#include "imgui.h"

// Benchmark scenes, by name (demo_scene_list()). demo_scene_setup() sets the style once after
// the context is created; demo_scene() builds the frame (between ImGui::NewFrame and
// ImGui::Render). Frame 1 moves the demo windows into their layout, scaled to the display.
bool demo_scene_valid(const char* name);
const char* demo_scene_list();
void demo_scene_setup(const char* name);
void demo_scene(const char* name, int frame, ImVec2 display);
