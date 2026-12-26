#pragma once
// "Glass" UI layer: a frosted, translucent look in the spirit of current
// iOS/macOS design, built on Dear ImGui. Panels sample a GPU-blurred copy of
// whatever is behind them; widgets are capsule toggles, segmented controls,
// thin sliders, tiles and big-number cards.
#include <d3d11.h>
#include "imgui.h"

namespace Glass {

struct Fonts {
    ImFont* body = nullptr;      // Segoe UI Variable
    ImFont* semibold = nullptr;  // Segoe UI Semibold
    ImFont* bold = nullptr;      // Segoe UI Bold
    ImFont* black = nullptr;     // Segoe UI Black (big numbers)
};

// Palette (dark-mode system colours)
constexpr ImU32 kBlue   = IM_COL32(10, 132, 255, 255);
constexpr ImU32 kGreen  = IM_COL32(48, 209, 88, 255);
constexpr ImU32 kOrange = IM_COL32(255, 159, 10, 255);
constexpr ImU32 kRed    = IM_COL32(255, 69, 58, 255);
constexpr ImU32 kPurple = IM_COL32(191, 90, 242, 255);
constexpr ImU32 kTeal   = IM_COL32(100, 210, 255, 255);
constexpr ImU32 kYellow = IM_COL32(255, 214, 10, 255);
constexpr ImU32 kPink   = IM_COL32(255, 55, 95, 255);

bool Init(ID3D11Device* dev, ID3D11DeviceContext* ctx);
void Shutdown();
void LoadFonts(float dpi);
const Fonts& GetFonts();
void ApplyStyle(float dpi);

// Blur whatever the app shows full-screen; panels sample this each frame.
void UpdateBackdrop(ID3D11ShaderResourceView* fullscreenImage);

// Panels. Always pair Begin with End (like ImGui::Begin/End).
bool Begin(const char* title, bool* open = nullptr, ImGuiWindowFlags flags = 0, const char* subtitle = nullptr, ImU32 accent = kBlue);
void End();

// ---- Inspector layout. Demos, scenes and fractal options never lay anything out themselves: the app
// draws the tab bar and asks them for one pane at a time; they only group controls with these.
enum Pane { kQuick = 0, kMain = 1, kLook = 2, kEngine = 3 };
void BeginTabs(const char* id, int* pane);   // the fixed Main | Look | Engine bar (kQuick selects none)
bool Tab(int pane);                          // is this the selected tab?
void EndTabs();
// Collapsible section; open state is remembered in the ini. Returns true when its contents should be drawn.
bool Section(const char* title, bool defaultOpen);
// At most one per section: "More (n)" for the n advanced controls. Returns true when open.
bool More(int count);
extern bool expandAll;                       // --uiexpand: every section and More open (screenshots, coverage checks)
float Hit(float height);                     // height raised to the minimum pointer target (24 px at 100% scaling)

// Widgets
void Section(const char* title);             // plain heading (sheets and cards)
bool Toggle(const char* id, bool* v, bool enabled = true);
bool ToggleRow(const char* label, bool* v, bool enabled = true, const char* hint = nullptr);
bool Segmented(const char* id, int* v, const char* const* labels, int count, float width = 0, const char* tip = nullptr);
bool SliderFloat(const char* label, float* v, float lo, float hi, const char* fmt, bool logarithmic = false, bool enabled = true);
bool SliderInt(const char* label, int* v, int lo, int hi, const char* fmt, bool logarithmic = false, bool enabled = true);
bool Button(const char* label, bool primary = false, float width = 0, ImU32 color = kBlue);
bool Tile(const char* label, const char* glyph, bool* v, ImVec2 size, ImU32 color = kBlue);
void StatCard(const char* label, const char* value, const char* unit, ImU32 accent, float width);
void AreaChart(const float* values, int count, int offset, float maxValue, ImVec2 size, ImU32 color);
void Capsule(const char* text, ImU32 color, bool filled = false);
void Secondary(const char* fmt, ...);

// Hover explanations. Tip() explains the last item after a short stationary hover;
// TipBegin/TipEnd wrap richer tooltips. Both honour tooltipsEnabled (persisted in the ini).
extern bool tooltipsEnabled;
void Tip(const char* text);
bool TipBegin();
void TipEnd();

// Accessibility (persisted in the ImGui ini under [Glass][Prefs]).
// HighContrast raises panel opacity, strengthens borders/hairlines, and boosts text/highlight contrast.
// ReducedMotion snaps animated transitions immediately without smoothing lag.
bool HighContrast();
void SetHighContrast(bool on);
bool ReducedMotion();
void SetReducedMotion(bool on);

// Helpers
ImU32 Mix(ImU32 a, ImU32 b, float t);
ImU32 Alpha(ImU32 c, float a);
float Em();   // current font size in pixels

} // namespace Glass
