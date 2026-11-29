#pragma once
#include "imgui.h"

// The app logo: a glossy rounded-square "chip" tile with a chrome / neon rim, a Mandelbrot
// silhouette sliced into SIMD lanes (colour sweeps cyan to pink down the lanes) and a vector-register
// strip along the bottom. Entirely procedural and original.
//
// size   : edge length in pixels of the whole square the logo is drawn in.
// time   : seconds; > 0 animates (a glint sweeps across, lanes and register cells pulse), 0 = static icon.
// detail : 0..1 level of detail; use AppLogoDetailForPixels() with the final on-screen size.
void DrawAppLogo(ImDrawList* dl, ImVec2 center, float size, float time, float detail);

// 16 px or less -> 0 (bold, simplified), 64 px and up -> 1 (everything).
float AppLogoDetailForPixels(float px);

// Renders the logo into a set of PNGs plus a multi-image app.ico in `dir` (the --rendericon=<dir> switch).
int RenderLogoIcons(const wchar_t* dir);
