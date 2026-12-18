#pragma once
// Shared look for demo settings: colour palettes (CPU evaluation + a 256x1 GPU texture), a palette
// picker, a colour row, and a few layout helpers built on the Glass widgets.
#include <d3d11.h>
#include "imgui.h"

namespace Demos {

struct Tex2D;

// Palettes, index 0..kPaletteCount-1. 0 is the app's own neon lanes (cyan -> blue -> violet -> pink).
constexpr int kPaletteCount = 10;
const char* PaletteName(int i);
void PaletteColor(int i, float t, float rgb[3]);           // t in 0..1, clamped; linear-ish sRGB 0..1
// (Re)fills a 256x1 RGBA8 texture with palette i (creates it on first use). Sample it with u = t.
bool PaletteTexture(ID3D11Device* dev, ID3D11DeviceContext* ctx, Tex2D& tex, int i, bool reversed = false);

// A row of palette swatches; returns true when the choice changed. Width 0 = full row.
bool PalettePicker(const char* id, int* palette, bool* reversed = nullptr, const char* tip = nullptr);
// "Label ....... [swatch]" row that opens a colour picker popup; returns true on change.
bool ColorRow(const char* label, float rgb[3], const char* tip = nullptr);
// A grid of icon-ish tool buttons (text glyphs) like a paint program's tool palette. Returns true on change.
// glyphs/tips have `count` entries; *sel is the selected index.
bool ToolPalette(const char* id, int* sel, const char* const* glyphs, const char* const* tips, int count, int perRow = 6);
// Small inline "value" readout aligned right on the current line (for live stats inside the panel).
void Readout(const char* label, const char* fmt, ...);

} // namespace Demos
