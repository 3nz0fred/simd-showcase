// The UI shell: a labelled rail, one inspector for the current subject, a HUD strip that expands into the
// Throughput card, and at most one sheet (tools, info, settings). All layout lives here; the panels, demos
// and visualizer scenes only draw controls (see Glass::Pane).
#include "app.h"

#include <windows.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include "glass_ui.h"
#include "shader_cache.h"
#include "startup.h"
#include "ui_common.h"
#include "updater.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "version.h"

using UiCommon::IconSquare;
using UiCommon::TierGlyph;

namespace {

constexpr ImGuiWindowFlags kFixed = ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings |
                                    ImGuiWindowFlags_NoFocusOnAppearing;

// Text cut with "..." to fit `width` at font size `size`.
std::string Fit(const std::string& s, ImFont* font, float size, float width)
{
    auto w = [&](const std::string& t) { return font->CalcTextSizeA(size, FLT_MAX, 0, t.c_str()).x; };
    if (w(s) <= width) return s;
    std::string t = s;
    while (!t.empty() && w(t + "...") > width) {
        while (!t.empty() && ((unsigned char)t.back() & 0xC0) == 0x80) t.pop_back();
        if (!t.empty()) t.pop_back();
    }
    return t + "...";
}

enum class Icon { Fractal, Visual, Demos, Bench, Labs, Info, Hide, Settings, Prev, Next, Reset, Up, Down };

// Line icons drawn with the draw list, so no icon font is needed.
void DrawIcon(ImDrawList* dl, Icon icon, ImVec2 c, float r, ImU32 col)
{
    const float th = std::max(1.5f, r * 0.16f);
    switch (icon) {
    case Icon::Fractal:   // the cardioid and its bulb
        dl->AddCircle(ImVec2(c.x + r * 0.22f, c.y), r * 0.7f, col, 24, th);
        dl->AddCircleFilled(ImVec2(c.x - r * 0.72f, c.y), r * 0.3f, col);
        break;
    case Icon::Visual: {
        static const float h[5] = { 0.45f, 0.9f, 0.65f, 1.0f, 0.35f };
        for (int i = 0; i < 5; ++i) {
            const float x = c.x + (i - 2) * r * 0.42f;
            dl->AddLine(ImVec2(x, c.y - r * h[i] * 0.85f), ImVec2(x, c.y + r * h[i] * 0.85f), col, th * 1.2f);
        }
        break;
    }
    case Icon::Demos:
        dl->AddRect(ImVec2(c.x - r, c.y - r * 0.8f), ImVec2(c.x + r, c.y + r * 0.8f), col, r * 0.3f, 0, th);
        dl->AddTriangleFilled(ImVec2(c.x - r * 0.28f, c.y - r * 0.4f), ImVec2(c.x + r * 0.45f, c.y), ImVec2(c.x - r * 0.28f, c.y + r * 0.4f), col);
        break;
    case Icon::Bench:     // stopwatch
        dl->AddCircle(ImVec2(c.x, c.y + r * 0.1f), r * 0.82f, col, 24, th);
        dl->AddLine(ImVec2(c.x, c.y + r * 0.1f), ImVec2(c.x + r * 0.35f, c.y - r * 0.3f), col, th);
        dl->AddLine(ImVec2(c.x - r * 0.3f, c.y - r), ImVec2(c.x + r * 0.3f, c.y - r), col, th * 1.3f);
        break;
    case Icon::Labs: {    // flask
        const ImVec2 p[6] = { { c.x - r * 0.3f, c.y - r }, { c.x - r * 0.3f, c.y - r * 0.2f }, { c.x - r * 0.85f, c.y + r * 0.9f },
                              { c.x + r * 0.85f, c.y + r * 0.9f }, { c.x + r * 0.3f, c.y - r * 0.2f }, { c.x + r * 0.3f, c.y - r } };
        dl->AddPolyline(p, 6, col, 0, th);
        dl->AddLine(ImVec2(c.x - r * 0.55f, c.y - r), ImVec2(c.x + r * 0.55f, c.y - r), col, th);
        dl->AddLine(ImVec2(c.x - r * 0.52f, c.y + r * 0.35f), ImVec2(c.x + r * 0.52f, c.y + r * 0.35f), col, th);
        break;
    }
    case Icon::Info:
        dl->AddCircle(c, r * 0.92f, col, 24, th);
        dl->AddCircleFilled(ImVec2(c.x, c.y - r * 0.4f), th * 0.85f, col);
        dl->AddLine(ImVec2(c.x, c.y - r * 0.08f), ImVec2(c.x, c.y + r * 0.52f), col, th * 1.2f);
        break;
    case Icon::Hide: {    // struck-through eye
        dl->AddBezierQuadratic(ImVec2(c.x - r, c.y), ImVec2(c.x, c.y - r * 1.15f), ImVec2(c.x + r, c.y), col, th);
        dl->AddBezierQuadratic(ImVec2(c.x - r, c.y), ImVec2(c.x, c.y + r * 1.15f), ImVec2(c.x + r, c.y), col, th);
        dl->AddCircleFilled(c, r * 0.24f, col);
        dl->AddLine(ImVec2(c.x - r * 0.75f, c.y + r * 0.8f), ImVec2(c.x + r * 0.75f, c.y - r * 0.8f), col, th);
        break;
    }
    case Icon::Settings:
        for (int k = 0; k < 8; ++k) {
            const float a = k * IM_PI / 4;
            dl->AddLine(ImVec2(c.x + std::cos(a) * r * 0.6f, c.y + std::sin(a) * r * 0.6f),
                        ImVec2(c.x + std::cos(a) * r, c.y + std::sin(a) * r), col, th * 1.8f);
        }
        dl->AddCircle(c, r * 0.55f, col, 24, th * 1.6f);
        break;
    case Icon::Prev: case Icon::Next: {
        const float s = icon == Icon::Prev ? -1.0f : 1.0f;
        const ImVec2 p[3] = { { c.x - s * r * 0.3f, c.y - r * 0.65f }, { c.x + s * r * 0.35f, c.y }, { c.x - s * r * 0.3f, c.y + r * 0.65f } };
        dl->AddPolyline(p, 3, col, 0, th * 1.2f);
        break;
    }
    case Icon::Reset:     // circular arrow
        dl->PathArcTo(c, r * 0.72f, -IM_PI * 0.2f, IM_PI * 1.45f, 24);
        dl->PathStroke(col, 0, th * 1.2f);
        dl->AddTriangleFilled(ImVec2(c.x + r * 0.05f, c.y - r * 1.05f), ImVec2(c.x + r * 0.55f, c.y - r * 0.68f), ImVec2(c.x + r * 0.02f, c.y - r * 0.38f), col);
        break;
    case Icon::Up: case Icon::Down: {
        const float s = icon == Icon::Up ? -1.0f : 1.0f;
        const ImVec2 p[3] = { { c.x - r * 0.65f, c.y - s * r * 0.3f }, { c.x, c.y + s * r * 0.35f }, { c.x + r * 0.65f, c.y - s * r * 0.3f } };
        dl->AddPolyline(p, 3, col, 0, th * 1.2f);
        break;
    }
    }
}

bool IconButton(const char* id, Icon icon, float size, const char* tip)
{
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const bool pressed = ImGui::InvisibleButton(id, ImVec2(size, size));
    const bool hov = ImGui::IsItemHovered();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(p, ImVec2(p.x + size, p.y + size), IM_COL32(255, 255, 255, hov ? 46 : 22), size * 0.3f);
    DrawIcon(dl, icon, ImVec2(p.x + size * 0.5f, p.y + size * 0.5f), size * 0.27f, IM_COL32(255, 255, 255, 235));
    Glass::Tip(tip);
    return pressed;
}

} // namespace

// ---------------------------------------------------------------------------
// State and layout
// ---------------------------------------------------------------------------
App::Layout App::ComputeLayout() const
{
    const float em = Glass::Em();
    Layout l{};
    l.m = std::floor(em * 0.5f);
    l.railW = std::floor(em * 4.6f);
    l.inspX = l.m + l.railW + l.m;
    l.inspW = std::floor(em * 23.0f);
    l.hudH = std::floor(em * 3.7f);
    static const float infoW[4] = { 34, 48, 40, 40 };
    const float want = sheet_ == Sheet::Bench ? 36.0f : sheet_ == Sheet::Labs ? 56.0f : sheet_ == Sheet::Info ? infoW[std::clamp(infoTab_, 0, 3)] : 38.0f;
    l.sheetW = std::floor(std::min(want * em, winW_ - l.inspX - l.m));
    l.sheetX = winW_ - l.m - l.sheetW;
    l.sheetH = winH_ - l.m * 2 - l.hudH;
    return l;
}

Demos::Rect App::SafeArea() const
{
    if (uiHidden_) return { 0, 0, winW_, winH_ };
    const Layout l = ComputeLayout();
    Demos::Rect r{ inspectorOpen_ ? l.inspX + l.inspW : l.m + l.railW, 0, winW_, winH_ - l.hudH - l.m };
    if (sheet_ != Sheet::None) r.x1 = l.sheetX;
    else if (pinWall_ && !noWall_) r.x1 = winW_ - l.m - l.inspW;
    if (r.x1 - r.x0 < winW_ * 0.2f) r.x1 = winW_;   // a sheet that covers nearly everything: ignore it
    return r;
}

void App::OpenSheet(Sheet s, int tab)
{
    sheet_ = s;
    if (tab < 0) return;
    if (s == Sheet::Labs) labTab_ = tab;
    else if (s == Sheet::Info) infoTab_ = tab;
    else if (s == Sheet::Settings) settingsTab_ = tab;
}

bool App::SheetIs(Sheet s, int tab) const
{
    if (sheet_ != s) return false;
    if (tab < 0) return true;
    return tab == (s == Sheet::Labs ? labTab_ : s == Sheet::Info ? infoTab_ : settingsTab_);
}

void App::ToggleSheet(Sheet s, int tab)
{
    if (SheetIs(s, tab)) sheet_ = Sheet::None;
    else OpenSheet(s, tab);
}

void App::StepSubject(int dir)
{
    if (demoMode_) {
        const int count = demos_.Count();
        int n = demos_.Current();
        do n = (n + dir + count) % count; while (!demos_.Visible(n) && n != demos_.Current());
        demos_.Select(n);
    } else if (visMode_) {
        scene_ = (VisScene)(((int)scene_ + dir + kVisSceneCount) % kVisSceneCount);
        sceneTitleT_ = 0; visCycleT_ = 0;
    } else {
        int n = (int)ActiveTier();
        for (int i = 0; i < kTierCount; ++i) {
            n = (n + dir + kTierCount) % kTierCount;
            if (TierSupported((Tier)n, cpu_, caps_)) { manualTier_ = (Tier)n; autoTier_ = false; break; }
        }
    }
}

void App::ResetSubject()
{
    if (demoMode_) { if (Demos::Demo* d = demos_.Cur()) d->Reset(); }
    else if (visMode_) {
        visPreset_ = 0; for (float& w : visWeight_) w = 1;
        visQuality_ = 0.6f; visRes_ = 0.75f; visIntensity_ = 1.0f;
    } else ResetFractalView();
}

// ---------------------------------------------------------------------------
// Rail
// ---------------------------------------------------------------------------
void App::UiRail()
{
    const float em = Glass::Em();
    const Layout l = ComputeLayout();
    ImGui::SetNextWindowPos(ImVec2(l.m, l.m));
    ImGui::SetNextWindowSize(ImVec2(l.railW, winH_ - l.m * 2));
    const float pad = std::floor(em * 0.3f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(pad, pad * 2));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0, pad * 0.5f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowMinSize, ImVec2(1, 1));
    Glass::Begin("##rail", nullptr, kFixed | ImGuiWindowFlags_NoScrollbar);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float w = l.railW - pad * 2;
    // Eight items and two dividers share the height; they only shrink in very short windows.
    const float h = std::max(Glass::Hit(em * 1.8f), std::min(em * 3.5f, (winH_ - l.m * 2 - pad * 8 - em * 2) / 8));

    auto item = [&](const char* label, Icon icon, bool active, ImU32 accent, const char* tip) {
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const bool pressed = ImGui::InvisibleButton(label, ImVec2(w, h));
        const bool hov = ImGui::IsItemHovered();
        const ImVec2 b(p.x + w, p.y + h);
        if (active) {
            dl->AddRectFilled(p, b, Glass::Alpha(accent, 0.34f), em * 0.6f);
            dl->AddRect(p, b, Glass::Alpha(accent, 0.85f), em * 0.6f, 0, 1.2f);
        } else if (hov) dl->AddRectFilled(p, b, IM_COL32(255, 255, 255, 24), em * 0.6f);
        const ImU32 col = IM_COL32(255, 255, 255, active || hov ? 255 : 215);
        const float fs = em * 0.74f;
        const bool labelled = h > em * 2.6f;
        DrawIcon(dl, icon, ImVec2(p.x + w * 0.5f, p.y + (labelled ? h * 0.37f : h * 0.5f)), std::min(em * 0.62f, h * 0.24f), col);
        if (labelled) {
            const ImVec2 ts = ImGui::GetFont()->CalcTextSizeA(fs, FLT_MAX, 0, label);
            dl->AddText(ImGui::GetFont(), fs, ImVec2(p.x + (w - ts.x) * 0.5f, p.y + h - fs - em * 0.28f), col, label);
        }
        Glass::Tip(tip);
        return pressed;
    };
    auto divider = [&] {
        const ImVec2 p = ImGui::GetCursorScreenPos();
        dl->AddLine(ImVec2(p.x + em * 0.6f, p.y + em * 0.3f), ImVec2(p.x + w - em * 0.6f, p.y + em * 0.3f), IM_COL32(255, 255, 255, 50));
        ImGui::Dummy(ImVec2(w, em * 0.6f));
    };
    auto mode = [&](int m) {
        const int cur = demoMode_ ? 2 : (visMode_ ? 1 : 0);
        if (m == cur) inspectorOpen_ = !inspectorOpen_;
        else { visMode_ = m == 1; demoMode_ = m == 2; sceneTitleT_ = 0; inspectorOpen_ = true; }
        ImGui::MarkIniSettingsDirty();
    };

    if (item("Fractal", Icon::Fractal, !visMode_ && !demoMode_, Glass::kBlue,
             "A Mandelbrot set on the chosen CPU or GPU path. Click again to fold the controls away.")) mode(0);
    if (item("Visual", Icon::Visual, visMode_, Glass::kPink, "Visualizer: GPU compute turned into music-reactive scenes (V).")) mode(1);
    if (item("Demos", Icon::Demos, demoMode_, Glass::kPurple, "Interactive simulations: wind tunnel, path tracer and more (D).")) mode(2);
    divider();
    if (item("Bench", Icon::Bench, sheet_ == Sheet::Bench, Glass::kOrange, "Benchmark: every supported mode on a fixed scene, ranked against scalar code (B).")) ToggleSheet(Sheet::Bench);
    if (item("Labs", Icon::Labs, sheet_ == Sheet::Labs, Glass::kPink, "Extensions Lab (L) and Low-Precision Lab (Q).")) ToggleSheet(Sheet::Labs);
    if (item("Info", Icon::Info, sheet_ == Sheet::Info, Glass::kGreen, "CPU features, badges, this machine's hardware cards, and About: version, build, credits and system info.")) ToggleSheet(Sheet::Info);

    const float bottom = winH_ - l.m * 2 - pad * 2 - h * 2 - pad * 0.5f;
    if (bottom > ImGui::GetCursorPosY()) ImGui::SetCursorPosY(bottom);
    if (item("Hide", Icon::Hide, false, Glass::kBlue, "Hide the whole UI (H). Move the mouse to get a button that brings it back.")) { uiHidden_ = true; restoreHintT_ = 3.0f; }
    if (item("Settings", Icon::Settings, sheet_ == Sheet::Settings, Glass::kBlue, "Settings (S): display, performance, updates, keyboard.")) ToggleSheet(Sheet::Settings);
    Glass::End();
    ImGui::PopStyleVar(3);
}

// ---------------------------------------------------------------------------
// Inspector: subject header, Quick controls, Main | Look | Engine
// ---------------------------------------------------------------------------
void App::UiSubjectHeader()
{
    const float em = Glass::Em();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const char* glyph = "";
    ImU32 color = Glass::kBlue;
    std::string name, sub, tip;
    if (demoMode_) {
        const Demos::Info& inf = demos_.InfoAt(demos_.Current());
        glyph = inf.glyph; color = inf.accent; name = inf.name; sub = "Demo  \xC2\xB7  click to change"; tip = inf.blurb;
    } else if (visMode_) {
        const VisSceneInfo& si = GetVisScene(scene_);
        glyph = si.glyph; color = si.color; name = si.name; sub = std::string("Scene  \xC2\xB7  ") + si.metric; tip = si.blurb;
    } else {
        const Tier t = ActiveTier();
        const TierInfo& ti = GetTier(t);
        glyph = TierGlyph(t); color = TierAccent(t); name = ti.name;
        sub = std::string(autoTier_ ? "Automatic  \xC2\xB7  " : "Pinned  \xC2\xB7  ") + ti.lanes;
        tip = std::string(ti.blurb) + "\nClick to pick another mode (1-9, 0).";
    }

    const float btn = Glass::Hit(em * 1.9f), gap = em * 0.3f, h = em * 2.7f;
    const float w = ImGui::GetContentRegionAvail().x - (btn + gap) * 3;
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const bool open = ImGui::InvisibleButton("subject", ImVec2(w, h));
    const bool hov = ImGui::IsItemHovered();
    Glass::Tip(tip.c_str());
    dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h), Glass::Alpha(color, hov ? 0.34f : 0.22f), em * 0.7f);
    dl->AddRect(p, ImVec2(p.x + w, p.y + h), Glass::Alpha(color, 0.75f), em * 0.7f, 0, 1.2f);
    const float icon = em * 1.9f;
    IconSquare(dl, ImVec2(p.x + em * 0.4f, p.y + (h - icon) * 0.5f), icon, color, glyph);
    const float tx = p.x + em * 0.4f + icon + em * 0.55f, tw = p.x + w - tx - em * 1.3f;
    ImFont* sb = Glass::GetFonts().semibold;
    dl->AddText(sb, em * 1.08f, ImVec2(tx, p.y + em * 0.28f), IM_COL32_WHITE, Fit(name, sb, em * 1.08f, tw).c_str());
    dl->AddText(ImGui::GetFont(), em * 0.8f, ImVec2(tx, p.y + em * 1.55f), IM_COL32(255, 255, 255, 200), Fit(sub, ImGui::GetFont(), em * 0.8f, tw).c_str());
    DrawIcon(dl, Icon::Down, ImVec2(p.x + w - em * 0.75f, p.y + h * 0.5f), em * 0.42f, IM_COL32(255, 255, 255, 230));
    if (open) ImGui::OpenPopup("##picker");

    const float by = p.y + (h - btn) * 0.5f;
    float x = p.x + w + gap;
    ImGui::SetCursorScreenPos(ImVec2(x, by));
    if (IconButton("prev", Icon::Prev, btn, demoMode_ ? "Previous demo" : visMode_ ? "Previous scene" : "Previous mode")) StepSubject(-1);
    x += btn + gap;
    ImGui::SetCursorScreenPos(ImVec2(x, by));
    if (IconButton("next", Icon::Next, btn, demoMode_ ? "Next demo (N)" : visMode_ ? "Next scene (N)" : "Next mode")) StepSubject(1);
    x += btn + gap;
    ImGui::SetCursorScreenPos(ImVec2(x, by));
    if (IconButton("reset", Icon::Reset, btn, demoMode_ ? "Restart this demo from its initial state (R). Your settings are kept."
                                            : visMode_ ? "Reset the audio reaction, quality and resolution to their defaults."
                                                       : "Jump back to the starting view of the Mandelbrot set.")) ResetSubject();
    ImGui::SetCursorScreenPos(ImVec2(p.x, p.y + h));
    ImGui::Dummy(ImVec2(0, 0));

    // Which hardware this is running on; opens the cards.
    {
        std::string hw = cpuCard_.model.empty() ? cpu_.brand : cpuCard_.model;
        if (!gpuCard_.model.empty()) hw += "  \xC2\xB7  " + gpuCard_.model;
        const float cw = ImGui::GetContentRegionAvail().x, ch = Glass::Hit(em * 1.4f), fs = em * 0.8f;
        const ImVec2 q = ImGui::GetCursorScreenPos();
        if (ImGui::InvisibleButton("hwchip", ImVec2(cw, ch))) OpenSheet(Sheet::Info, 2);
        const bool hh = ImGui::IsItemHovered();
        Glass::Tip("This machine: the CPU and GPU cards with live per-core load.");
        dl->AddRectFilled(q, ImVec2(q.x + cw, q.y + ch), IM_COL32(255, 255, 255, hh ? 34 : 14), ch * 0.5f);
        dl->AddCircleFilled(ImVec2(q.x + em * 0.7f, q.y + ch * 0.5f), em * 0.18f, Glass::kGreen);
        dl->AddText(ImGui::GetFont(), fs, ImVec2(q.x + em * 1.2f, q.y + (ch - fs) * 0.5f), IM_COL32(255, 255, 255, 210),
                    Fit(hw, ImGui::GetFont(), fs, cw - em * 1.8f).c_str());
    }
}

void App::UiInspector()
{
    const float em = Glass::Em();
    const Layout l = ComputeLayout();
    const ImU32 accent = demoMode_ ? demos_.InfoAt(demos_.Current()).accent : visMode_ ? GetVisScene(scene_).color : TierAccent(ActiveTier());
    ImGui::SetNextWindowPos(ImVec2(l.inspX, l.m));
    ImGui::SetNextWindowSizeConstraints(ImVec2(l.inspW, 0), ImVec2(l.inspW, winH_ - l.m * 2));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(std::floor(em * 0.8f), std::floor(em * 0.7f)));
    // One window per mode, so each keeps its own scroll position.
    Glass::Begin(demoMode_ ? "###inspDemo" : visMode_ ? "###inspVis" : "###inspFractal", nullptr, kFixed | ImGuiWindowFlags_AlwaysAutoResize, nullptr, accent);

    UiSubjectHeader();
    UiPicker();

    auto pane = [&](int p) {
        if (demoMode_) UiDemoControls(p);
        else if (visMode_) UiVisualizerControls(p);
        else UiFractalControls(p);
    };
    ImGui::PushID(demoMode_ ? 2 : visMode_ ? 1 : 0);
    ImGui::PushID("quick");
    pane(Glass::kQuick);
    ImGui::PopID();
    ImGui::Dummy(ImVec2(0, em * 0.1f));
    Glass::BeginTabs("tabs", &pane_);
    if (pane_ != Glass::kQuick) {
        ImGui::PushID(pane_);
        const float y = ImGui::GetCursorPosY();
        pane(pane_);
        if (ImGui::GetCursorPosY() == y) Glass::Secondary("Nothing to adjust here.");
        ImGui::PopID();
    }
    Glass::EndTabs();
    ImGui::PopID();
    Glass::End();
    ImGui::PopStyleVar();
}

// ---------------------------------------------------------------------------
// Subject picker popup (tiers, scenes, demos)
// ---------------------------------------------------------------------------
void App::UiPicker()
{
    const float em = Glass::Em();
    const Layout l = ComputeLayout();
    static ImGuiTextFilter filter;
    if (pickerArg_ && !Startup::SplashActive() && ImGui::GetFrameCount() > 10) { pickerArg_ = false; ImGui::OpenPopup("##picker"); }
    const float top = l.m + em * 4.2f;
    ImGui::SetNextWindowPos(ImVec2(l.inspX + em * 0.4f, top));
    ImGui::SetNextWindowSizeConstraints(ImVec2(l.inspW - em * 0.8f, 0), ImVec2(l.inspW - em * 0.8f, winH_ - top - l.m));
    // Opaque: the list sits on top of the inspector's own text.
    ImGui::PushStyleColor(ImGuiCol_PopupBg, IM_COL32(24, 25, 31, 255));
    const bool shown = ImGui::BeginPopup("##picker", ImGuiWindowFlags_AlwaysAutoResize);
    ImGui::PopStyleColor();
    if (!shown) return;
    if (ImGui::IsWindowAppearing()) filter.Clear();
    ImGui::SetNextItemWidth(-1);
    if (ImGui::InputTextWithHint("##filter", "Filter...", filter.InputBuf, IM_ARRAYSIZE(filter.InputBuf))) filter.Build();
    if (demoMode_) UiDemoPicker(filter);
    else if (visMode_) UiScenePicker(filter);
    else UiTierPicker(filter);
    if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
}

void App::UiTierPicker(const ImGuiTextFilter& filter)
{
    const float em = Glass::Em();
    const Tier active = ActiveTier();
    static const struct { const char* name; GpuApi a, b; } groups[] = {
        { "CPU SIMD", GpuApi::None, GpuApi::None }, { "DIRECT3D", GpuApi::D3D9, GpuApi::D3D12 }, { "OPENGL", GpuApi::OpenGL, GpuApi::OpenGL },
        { "OPENCL", GpuApi::OpenCL, GpuApi::OpenCL }, { "VULKAN", GpuApi::Vulkan, GpuApi::Vulkan }, { "CUDA", GpuApi::Cuda, GpuApi::Cuda },
        { "HIP", GpuApi::Hip, GpuApi::Hip } };
    const float rowH = em * 2.4f, icon = em * 1.75f, th = Glass::Hit(em * 1.35f), tw = em * 1.35f * 1.72f;
    for (const auto& g : groups) {
        bool header = false;
        for (int i = 0; i < kTierCount; ++i) {
            const Tier t = (Tier)i;
            const GpuApi api = TierGpuApi(t);
            if ((int)api < (int)g.a || (int)api > (int)g.b) continue;
            const TierInfo& ti = GetTier(t);
            const std::string hay = std::string(ti.name) + " " + g.name + " " + ti.vendor + " " + ti.precision + " " + ti.year;
            if (!filter.PassFilter(hay.c_str())) continue;
            if (!header) { Glass::Section(g.name); header = true; }
            const bool sup = TierSupported(t, cpu_, caps_);
            const ImU32 acc = TierAccent(t);
            ImDrawList* dl = ImGui::GetWindowDrawList();
            ImGui::PushID(i);
            const ImVec2 p = ImGui::GetCursorScreenPos();
            const float w = ImGui::GetContentRegionAvail().x;
            if (ImGui::InvisibleButton("row", ImVec2(w - tw - em * 0.6f, rowH)) && sup) { manualTier_ = t; autoTier_ = false; ImGui::CloseCurrentPopup(); }
            const bool hov = ImGui::IsItemHovered();
            if (hov && Glass::TipBegin()) {
                ImGui::Text("%s  \xC2\xB7  %s  \xC2\xB7  %s", ti.name, ti.vendor, ti.year);
                Glass::Secondary("%s  |  %s", ti.lanes, ti.precision);
                ImGui::TextUnformatted(ti.blurb);
                if (TierIsFp64Gpu(t)) Glass::Secondary("Double precision: deeper zooms before pixels go blocky, at a fraction of the FP32 rate on consumer GPUs.");
                if (!sup) Glass::Secondary("Not available on this machine.");
                Glass::TipEnd();
            }
            const ImVec2 b(p.x + w, p.y + rowH);
            if (t == active) {
                dl->AddRectFilled(p, b, Glass::Alpha(acc, 0.22f), em * 0.7f);
                dl->AddRect(p, b, Glass::Alpha(acc, 0.55f), em * 0.7f, 0, 1.2f);
            } else if (hov) dl->AddRectFilled(p, b, IM_COL32(255, 255, 255, 14), em * 0.7f);
            IconSquare(dl, ImVec2(p.x + em * 0.35f, p.y + (rowH - icon) * 0.5f), icon, acc, TierGlyph(t), sup ? 1.0f : 0.35f);
            const float tx = p.x + em * 0.35f + icon + em * 0.6f;
            dl->AddText(Glass::GetFonts().semibold, em, ImVec2(tx, p.y + em * 0.25f), IM_COL32(255, 255, 255, sup ? 240 : 120), ti.name);
            char subText[96];
            if (sup) std::snprintf(subText, sizeof(subText), "%s  \xC2\xB7  %s", ti.year, ti.lanes);
            else std::snprintf(subText, sizeof(subText), "%s  \xC2\xB7  not on this machine", ti.year);
            dl->AddText(nullptr, em * 0.82f, ImVec2(tx, p.y + em * 1.33f), IM_COL32(255, 255, 255, sup ? 190 : 105), subText);
            if (t == active) {   // live "engaged" dot
                const float k = 0.5f + 0.5f * std::sin(time_ * 4.0f);
                dl->AddCircleFilled(ImVec2(p.x + em * 0.35f + icon - 2, p.y + (rowH - icon) * 0.5f + 2), em * 0.22f + k * 1.5f, Glass::kGreen);
            }
            ImGui::SetCursorScreenPos(ImVec2(b.x - tw - em * 0.3f, p.y + (rowH - th) * 0.5f));
            Glass::Toggle("en", &enabled_[i], sup);
            Glass::Tip("Include this mode when Automatic picks the fastest one. Switch off to skip it in auto and the benchmark.");
            ImGui::SetCursorScreenPos(ImVec2(p.x, b.y + em * 0.15f));
            ImGui::Dummy(ImVec2(0, 0));
            ImGui::PopID();
        }
    }
}

void App::UiScenePicker(const ImGuiTextFilter& filter)
{
    const float em = Glass::Em();
    const Layout l = ComputeLayout();
    static int catFilter = 0;
    static const char* const kCatLabels[4] = { "All (26)", "Original (6)", "Classic (10)", "Modern (10)" };
    Glass::Segmented("##viscat", &catFilter, kCatLabels, 4);
    ImGui::Dummy(ImVec2(0, em * 0.15f));

    static const char* const kCatNames[3] = { "Original", "Classic", "Modern" };
    static const char* const kSecNames[3] = { "ORIGINAL (6)", "CLASSIC (10)", "MODERN (10)" };
    auto matches = [&](const VisSceneInfo& si) {
        if (catFilter > 0 && (int)si.category != catFilter - 1) return false;
        const std::string hay = std::string(si.name) + " " + kCatNames[(int)si.category] + " " + si.metric + " " + si.blurb;
        return filter.PassFilter(hay.c_str());
    };
    int count = 0;
    bool hasCat[3] = {};
    for (int i = 0; i < kVisSceneCount; ++i) {
        const VisSceneInfo& si = GetVisScene((VisScene)i);
        if (matches(si)) { ++count; hasCat[(int)si.category] = true; }
    }
    int headers = 0;
    if (catFilter == 0) for (bool h : hasCat) if (h) ++headers;

    const float rowH = em * 2.4f, rowGap = em * 0.15f, icon = em * 1.75f;
    const float maxListH = std::max(em * 8.0f, winH_ - (l.m + em * 4.2f) - l.m - em * 5.6f);
    const float desiredH = count > 0 ? (count * (rowH + rowGap) + headers * (em * 1.65f) + em * 0.25f) : em * 3.0f;
    const float listH = std::min(maxListH, desiredH);

    ImGui::BeginChild("##vislist", ImVec2(0.0f, listH), ImGuiChildFlags_None);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    if (count == 0) {
        Glass::Secondary("No matching visualizer scenes.");
    } else {
        int lastCat = -1;
        for (int i = 0; i < kVisSceneCount; ++i) {
            const VisSceneInfo& si = GetVisScene((VisScene)i);
            if (!matches(si)) continue;
            if (catFilter == 0 && (int)si.category != lastCat) {
                lastCat = (int)si.category;
                Glass::Section(kSecNames[lastCat]);
            }
            ImGui::PushID(i);
            const ImVec2 p = ImGui::GetCursorScreenPos();
            const float w = ImGui::GetContentRegionAvail().x;
            if (ImGui::InvisibleButton("scene", ImVec2(w, rowH))) { scene_ = (VisScene)i; sceneTitleT_ = 0; visCycleT_ = 0; ImGui::CloseCurrentPopup(); }
            const bool hov = ImGui::IsItemHovered();
            Glass::Tip(si.blurb);
            const ImVec2 b(p.x + w, p.y + rowH);
            if ((int)scene_ == i) {
                dl->AddRectFilled(p, b, Glass::Alpha(si.color, 0.22f), em * 0.7f);
                dl->AddRect(p, b, Glass::Alpha(si.color, 0.55f), em * 0.7f, 0, 1.2f);
            } else if (hov) dl->AddRectFilled(p, b, IM_COL32(255, 255, 255, 14), em * 0.7f);
            IconSquare(dl, ImVec2(p.x + em * 0.35f, p.y + (rowH - icon) * 0.5f), icon, si.color, si.glyph);
            const float tx = p.x + em * 0.35f + icon + em * 0.6f;
            const float tw = std::max(em * 4.0f, b.x - tx - em * 0.4f);
            dl->AddText(Glass::GetFonts().semibold, em, ImVec2(tx, p.y + em * 0.25f), IM_COL32(255, 255, 255, 240),
                        Fit(si.name, Glass::GetFonts().semibold, em, tw).c_str());
            char subText[80]; std::snprintf(subText, sizeof(subText), "%s  \xC2\xB7  %s", kCatNames[(int)si.category], si.metric);
            dl->AddText(nullptr, em * 0.82f, ImVec2(tx, p.y + em * 1.33f), IM_COL32(255, 255, 255, 190),
                        Fit(subText, ImGui::GetFont(), em * 0.82f, tw).c_str());
            ImGui::SetCursorScreenPos(ImVec2(p.x, b.y + rowGap));
            ImGui::Dummy(ImVec2(0, 0));
            ImGui::PopID();
        }
    }
    ImGui::EndChild();
}

void App::UiDemoPicker(const ImGuiTextFilter& filter)
{
    const float em = Glass::Em();
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    const float tw = (ImGui::GetContentRegionAvail().x - gap) * 0.5f;
    int shown = 0;
    for (int i = 0; i < demos_.Count(); ++i) {
        if (!demos_.Visible(i) && i != demos_.Current()) continue;
        const Demos::Info& inf = demos_.InfoAt(i);
        if (!filter.PassFilter((std::string(inf.name) + " " + inf.blurb).c_str())) continue;
        bool on = i == demos_.Current();
        if (shown++ % 2) ImGui::SameLine(0, gap);
        ImGui::PushID(i);
        if (Glass::Tile(inf.name, inf.glyph, &on, ImVec2(tw, em * 2.6f), inf.accent)) { demos_.Select(i); ImGui::CloseCurrentPopup(); }
        Glass::Tip(inf.blurb);
        ImGui::PopID();
    }
}

// ---------------------------------------------------------------------------
// Sheet: one at a time, on the right
// ---------------------------------------------------------------------------
void App::UiSheet()
{
    const float em = Glass::Em();
    const Layout l = ComputeLayout();
    ImGui::SetNextWindowPos(ImVec2(l.sheetX, l.m));
    ImGui::SetNextWindowSize(ImVec2(l.sheetW, l.sheetH));

    bool open = true;
    char title[64], sub[192] = {};
    ImU32 accent = Glass::kBlue;
    switch (sheet_) {
    case Sheet::Bench:
        std::snprintf(title, sizeof(title), "Benchmark###sheetBench");
        std::snprintf(sub, sizeof(sub), "Fixed scene %dx%d  \xC2\xB7  %d iterations  \xC2\xB7  best of %d  \xC2\xB7  ILP x%d", kBenchW, kBenchH, kBenchIter, kBenchReps, unroll_);
        accent = Glass::kOrange;
        break;
    case Sheet::Labs:
        std::snprintf(title, sizeof(title), "Labs###sheetLabs%d", labTab_);
        std::snprintf(sub, sizeof(sub), "%s", labTab_ == 0
            ? "Each oddball extension doing the job it was designed for, against portable C++. Single-threaded, results verified."
            : "Tensor-core matrix multiplies from TF32 down to 4-bit floats, checked against a CPU reference. FP32 accumulate.");
        accent = labTab_ == 0 ? Glass::kPink : Glass::kYellow;
        break;
    case Sheet::Info:
        std::snprintf(title, sizeof(title), "Info###sheetInfo%d", infoTab_);
        if (infoTab_ == 0) std::snprintf(sub, sizeof(sub), "%s  \xC2\xB7  AVX10 version %d", cpu_.vendor.c_str(), cpu_.avx10Version);
        else if (infoTab_ == 1) std::snprintf(sub, sizeof(sub), "Hover to tilt. Click a supported mode to engage it.");
        accent = infoTab_ == 1 ? Glass::kPurple : Glass::kGreen;
        break;
    default:
        std::snprintf(title, sizeof(title), "Settings###sheetSettings%d", settingsTab_);
        break;
    }
    Glass::Begin(title, &open, kFixed, sub[0] ? sub : nullptr, accent);

    if (sheet_ == Sheet::Bench) UiBenchmarkBody();
    else if (sheet_ == Sheet::Labs) {
        static const char* tabs[] = { "Extensions", "Low precision" };
        Glass::Segmented("labTabs", &labTab_, tabs, 2);
        if (labTab_ == 0) UiLabBody(); else UiPrecisionLabBody();
    } else if (sheet_ == Sheet::Info) {
        static const char* tabs[] = { "Features", "Badges", "This machine", "About" };
        Glass::Segmented("infoTabs", &infoTab_, tabs, 4);
        ImGui::Dummy(ImVec2(0, em * 0.2f));
        if (infoTab_ == 0) {
            if (Glass::ToggleRow("Pin as a floating card", &pinWall_, true, "Keeps the feature wall on screen while you use the app.")) { noWall_ = false; ImGui::MarkIniSettingsDirty(); }
            UiFeatureWallBody();
        } else if (infoTab_ == 1) UiGalleryBody();
        else if (infoTab_ == 2) UiThisMachineBody();
        else UiAboutBody();
    } else {
        static const char* tabs[] = { "General", "Performance", "Updates" };
        Glass::Segmented("settingsTabs", &settingsTab_, tabs, 3);
        ImGui::Dummy(ImVec2(0, em * 0.3f));
        UiSettingsBody(settingsTab_);
        ImGui::Dummy(ImVec2(0, em * 0.4f));
        Glass::Secondary("SIMD Showcase v" SIMD_SHOWCASE_VERSION "  \xC2\xB7  About and credits: Info > About");
    }
    Glass::End();
    if (!open) sheet_ = Sheet::None;
}

void App::UiThisMachineBody()
{
    DrawHardwareCards(ImGui::GetContentRegionAvail().x, true);
    if (Demos::Gpu12* gpu = demos_.D3D12()) {
        const Demos::Caps12& c = gpu->Caps();
        auto tier = [](int value, int one, int two, const char* label, const char* second = nullptr) {
            if (value >= two && second) return second;
            if (value >= one) return label;
            return "Not supported";
        };
        ImGui::Dummy(ImVec2(0, Glass::Em() * 1.3f));
        Glass::Secondary("DIRECT3D 12 ULTIMATE CAPABILITIES");
        if (ImGui::BeginTable("##d3d12caps", 2, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg)) {
            ImGui::TableSetupColumn("Capability", ImGuiTableColumnFlags_WidthFixed, Glass::Em() * 12.0f);
            ImGui::TableSetupColumn("Support", ImGuiTableColumnFlags_WidthStretch);
            auto row = [](const char* name, const char* value) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0); ImGui::TextUnformatted(name);
                ImGui::TableSetColumnIndex(1); ImGui::TextUnformatted(value);
            };
            row("Feature level", c.fl12_2 ? "12_2 (Direct3D 12 Ultimate)" : "Below 12_2");
            row("DXR", c.raytracingTier >= 12 ? "1.2" : c.raytracingTier >= 11 ? "1.1" : c.raytracingTier >= 10 ? "1.0" : "Not supported");
            row("Mesh shaders", c.meshShaderTier >= 10 ? "Tier 1" : "Not supported");
            row("Variable rate shading", tier(c.vrsTier, 1, 2, "Tier 1", "Tier 2"));
            row("Sampler feedback", tier(c.samplerFeedbackTier, 90, 100, "0.9", "1.0"));
            row("Work graphs", c.workGraphsTier >= 10 ? "Tier 1.0" : "Not supported or unavailable in this SDK");
            ImGui::EndTable();
        }
    } else {
        ImGui::Dummy(ImVec2(0, Glass::Em() * 1.3f));
        Glass::Secondary("Direct3D 12 capability details are unavailable on this adapter.");
    }
    ImGui::Dummy(ImVec2(0, Glass::Em() * 3.0f));   // room for the cards' reflections
    ImGui::PushTextWrapPos(0);
    Glass::Secondary("Hover a card to tilt it. The pill on the GPU card switches between fans and the die (also in Settings > General).");
    ImGui::PopTextWrapPos();
}

// ---------------------------------------------------------------------------
// Pinned feature wall
// ---------------------------------------------------------------------------
void App::UiPinnedWall()
{
    if (sheet_ != Sheet::None) return;
    const float em = Glass::Em();
    const Layout l = ComputeLayout();
    float reserve = l.hudH + l.m;
    if (statsOpen_)
        if (const ImGuiWindow* w = ImGui::FindWindowByName("Throughput###stats")) reserve += w->Size.y + l.m;
    ImGui::SetNextWindowPos(ImVec2(winW_ - l.m, l.m), ImGuiCond_Always, ImVec2(1, 0));
    ImGui::SetNextWindowSizeConstraints(ImVec2(l.inspW, 0), ImVec2(l.inspW, std::max(em * 8, winH_ - l.m - reserve)));
    bool open = true;
    char sub[96]; std::snprintf(sub, sizeof(sub), "%s  \xC2\xB7  AVX10 version %d", cpu_.vendor.c_str(), cpu_.avx10Version);
    Glass::Begin("Feature Wall###wall", &open, kFixed | ImGuiWindowFlags_AlwaysAutoResize, sub, Glass::kGreen);
    UiFeatureWallBody();
    Glass::End();
    if (!open) { pinWall_ = false; ImGui::MarkIniSettingsDirty(); }
}

// ---------------------------------------------------------------------------
// HUD strip and the Throughput card it expands into
// ---------------------------------------------------------------------------
void App::UiStatsCard()
{
    const Layout l = ComputeLayout();
    const TierInfo& ti = GetTier(shownTier_);
    ImU32 acc = TierAccent(shownTier_);
    char sub[160];
    if (demoMode_ && !benchRunning_) {
        std::snprintf(sub, sizeof(sub), "%s", demoStats_.subtitle.empty() ? "Demos" : demoStats_.subtitle.c_str());
        if (Demos::Demo* d = demos_.Cur()) acc = d->GetInfo().accent;
    } else if (visMode_ && !benchRunning_) std::snprintf(sub, sizeof(sub), "Visualizer  \xC2\xB7  %s  \xC2\xB7  D3D11 compute", GetVisScene(scene_).name);
    else std::snprintf(sub, sizeof(sub), "%s  \xC2\xB7  %s  \xC2\xB7  %s", ti.name, ti.lanes, ti.precision);

    const float right = sheet_ != Sheet::None && l.sheetX - l.m - l.inspW > l.inspX ? l.sheetX - l.m : winW_ - l.m;
    ImGui::SetNextWindowPos(ImVec2(right, winH_ - l.hudH - l.m), ImGuiCond_Always, ImVec2(1, 1));
    ImGui::SetNextWindowSizeConstraints(ImVec2(l.inspW, 0), ImVec2(l.inspW, winH_ - l.hudH - l.m * 2));
    bool open = true;
    Glass::Begin("Throughput###stats", &open, kFixed | ImGuiWindowFlags_AlwaysAutoResize, sub, acc);
    UiStatsBody();
    Glass::End();
    if (!open) { statsOpen_ = false; ImGui::MarkIniSettingsDirty(); }
}

void App::UiHud()
{
    const float em = Glass::Em();
    const ImGuiIO& io = ImGui::GetIO();
    const Layout l = ComputeLayout();
    const float d = std::floor(em * 2.4f);                        // button diameter; also the strip's row height
    const float pad = std::floor(em * 0.4f);
    ImGui::SetNextWindowPos(ImVec2(winW_ - l.m, winH_ - l.m), ImGuiCond_Always, ImVec2(1, 1));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(pad * 2, pad));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, (d + pad * 2) * 0.5f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowMinSize, ImVec2(d, d));
    Glass::Begin("##hud", nullptr, kFixed | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoNav);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float gap = em * 0.8f, row = ImGui::GetCursorPosY();
    ImFont* bold = Glass::GetFonts().bold;

    // A status chip with a click target as tall as the strip.
    auto chip = [&](const char* text, ImU32 color, const char* tip) {
        ImGui::SetCursorPosY(row + (d - em * 1.3f) * 0.5f);
        Glass::Capsule(text, color, true);
        const ImVec2 a = ImGui::GetItemRectMin(), size = ImGui::GetItemRectSize();
        ImGui::SetCursorScreenPos(ImVec2(a.x, a.y - (d - size.y) * 0.5f));
        const bool pressed = ImGui::InvisibleButton(text, ImVec2(size.x, d));
        Glass::Tip(tip);
        ImGui::SameLine(0, gap);
        ImGui::SetCursorPosY(row);
        return pressed;
    };

    // "Update available" chip: opens Settings > Updates.
    {
        const Updater::Status us = Updater::GetStatus();
        if (us.state == Updater::State::Available || us.state == Updater::State::Ready) {
            char t[64];
            std::snprintf(t, sizeof(t), us.state == Updater::State::Ready ? "Restart to update" : "Update %s",
                          us.latest.tag == "latest" ? "available" : us.latest.tag.c_str());
            if (chip(t, Glass::kBlue, "A newer build is on GitHub. Click to see what's new and install it.")) OpenSheet(Sheet::Settings, 2);
        }
    }
    if (!gpuFault_.empty() && chip("GPU fault", Glass::kRed, gpuFault_.c_str())) statsOpen_ = true;
    if (showCacheHud_) {
        const ShaderCache::Stats gs = ShaderCache::GlobalStats();
        const uint64_t lookups = gs.hits + gs.misses;
        char label[64];
        ImU32 col = Glass::kBlue;
        if (!ShaderCache::Enabled()) {
            std::snprintf(label, sizeof(label), "Cache OFF");
            col = Glass::kYellow;
        } else if (lookups > 0) {
            const double pct = 100.0 * double(gs.hits) / double(lookups);
            std::snprintf(label, sizeof(label), "Cache %lluH/%lluM (%.0f%%)",
                          (unsigned long long)gs.hits, (unsigned long long)gs.misses, pct);
            col = pct >= 70.0 ? Glass::kGreen : (pct >= 30.0 ? Glass::kYellow : Glass::kRed);
        } else {
            std::snprintf(label, sizeof(label), "Cache 0H/0M (--)");
        }
        std::string tip;
        char head[192];
        std::snprintf(head, sizeof(head),
                      "Shader cache: %s\nHits: %llu  \xC2\xB7  Misses: %llu  \xC2\xB7  Stores: %llu  \xC2\xB7  Bypassed: %llu",
                      ShaderCache::Enabled() ? "enabled" : "disabled",
                      (unsigned long long)gs.hits, (unsigned long long)gs.misses,
                      (unsigned long long)gs.stores, (unsigned long long)gs.bypassed);
        tip = head;
        static constexpr struct { const char* kind; const char* name; } kKinds[6] = {
            { "d3d", "D3D" }, { "vk", "Vulkan" }, { "gl", "OpenGL" },
            { "cl", "OpenCL" }, { "cuda", "CUDA" }, { "hip", "HIP" }
        };
        for (const auto& k : kKinds) {
            const ShaderCache::Stats ks = ShaderCache::KindStats(k.kind);
            if (ks.hits || ks.misses || ks.stores || ks.bypassed) {
                char rowTip[96];
                std::snprintf(rowTip, sizeof(rowTip), "\n%s: %lluH / %lluM / %lluS / %lluB",
                              k.name, (unsigned long long)ks.hits, (unsigned long long)ks.misses,
                              (unsigned long long)ks.stores, (unsigned long long)ks.bypassed);
                tip += rowTip;
            }
        }
        tip += "\nClick to open Settings > Performance.";
        if (chip(label, col, tip.c_str())) OpenSheet(Sheet::Settings, 1);
    }
    if (!benchRunning_ && !visMode_ && !demoMode_ && ssGuarded_ && fx_.look.supersample)
        chip("1x1 guard", Glass::kYellow, "2x2 supersampling stepped back to 1x1 because the last frame took over 450 ms. Lower iterations/resolution, zoom out, or switch tiers to re-enable.");
    if (!benchRunning_ && !visMode_ && !demoMode_) {
        const Tier t = ActiveTier();
        const TierInfo& ti = GetTier(t);
        const double pixelStep = span_ / std::max(64.0f, winW_ * resScale_);
        if (ti.epsilon > 0.0 && pixelStep < ti.epsilon * 2.0 && !(t == Tier::Perturb && pixelStep >= 1e-70)) {
            char tip[256];
            if (ti.epsilon >= 1e-12) {
                std::snprintf(tip, sizeof(tip),
                    "%s (%s) numeric precision exceeded at this zoom (pixel step %.2e < 2 * %.2e). "
                    "Switch to an FP64 tier or click to jump to Auto / FP64.",
                    ti.name, ti.precision, pixelStep, ti.epsilon);
                if (chip("Zoom limit", Glass::kOrange, tip)) {
                    autoTier_ = true;
                    if (GetTier(ActiveTier()).epsilon >= 1e-12) {
                        static const Tier kFp64Fallback[] = {
                            Tier::CudaFP64, Tier::HipFP64, Tier::VulkanFP64, Tier::D3D12FP64,
                            Tier::OpenCLFP64, Tier::OpenGLFP64, Tier::D3D11FP64,
                            Tier::AVX10_2, Tier::AVX10_1, Tier::AVX512, Tier::AVX512VL,
                            Tier::AVX2, Tier::FMA4, Tier::AVX, Tier::SSE41, Tier::SSE3, Tier::SSE2, Tier::Scalar
                        };
                        for (Tier cand : kFp64Fallback) {
                            if (TierSupported(cand, cpu_, caps_) && !TierFormulaReason(cand, fx_.formula)) {
                                manualTier_ = cand;
                                autoTier_ = false;
                                break;
                            }
                        }
                    }
                }
            } else {
                std::snprintf(tip, sizeof(tip),
                    "%s (%s) numeric precision limit reached at this zoom (pixel step %.2e). "
                    "Click to reset zoom and restore detail.",
                    ti.name, ti.precision, pixelStep);
                if (chip("Zoom limit", Glass::kOrange, tip)) { span_ = 3.5; SyncBigFromDoubleView(); }
            }
        }
    }

    // Two headline numbers for the current subject.
    auto stat = [&](const char* label, const char* value, const char* unit, const char* tip) {
        const float ls = em * 0.66f, vs = em * 1.15f, us = em * 0.74f;
        const float vw = bold->CalcTextSizeA(vs, FLT_MAX, 0, value).x;
        const float uw = ImGui::GetFont()->CalcTextSizeA(us, FLT_MAX, 0, unit).x;
        const float lw = ImGui::GetFont()->CalcTextSizeA(ls, FLT_MAX, 0, label).x;
        const float w = std::max({ em * 5.6f, vw + uw + em * 0.3f, lw });
        const ImVec2 p = ImGui::GetCursorScreenPos();
        ImGui::Dummy(ImVec2(w, d));
        dl->AddText(ImGui::GetFont(), ls, ImVec2(p.x, p.y + d * 0.5f - ls - em * 0.12f), IM_COL32(255, 255, 255, 190), label);
        dl->AddText(bold, vs, ImVec2(p.x, p.y + d * 0.5f - em * 0.1f), IM_COL32_WHITE, value);
        dl->AddText(ImGui::GetFont(), us, ImVec2(p.x + vw + em * 0.25f, p.y + d * 0.5f + em * 0.2f), IM_COL32(255, 255, 255, 190), unit);
        if (tip) Glass::Tip(tip);
        ImGui::SameLine(0, gap);
    };
    if (demoMode_ && !benchRunning_) {
        for (int i = 0; i < 2; ++i) {
            const Demos::Card& c = demoStats_.cards[i];
            stat(c.label && *c.label ? c.label : " ", c.value.empty() ? "-" : c.value.c_str(), c.unit ? c.unit : "", c.tip);
        }
    } else {
        const bool vis = visMode_ && !benchRunning_;
        char a[32], b[32];
        std::snprintf(a, sizeof(a), lastGiter_ >= 100 ? "%.0f" : "%.2f", lastGiter_);
        std::snprintf(b, sizeof(b), lastMs_ >= 10 ? "%.1f" : "%.2f", lastMs_);
        stat(vis ? "GPU RATE" : "ITERATIONS", a, vis ? "fps" : "G/s", vis ? "How many frames per second the GPU could produce for this scene." : "Billions of Mandelbrot iterations per second.");
        stat(vis ? "GPU TIME" : lastHostTiming_ ? "HOST TIME" : "FRAME", b, "ms", vis ? "Time the GPU spent on the last frame of this scene." : lastHostTiming_ ? "Host elapsed time including readback. Excluded from GPU rankings." : "Time to compute one full frame.");
    }

    // App frame rate (UI + display), colour-coded.
    {
        char fps[32], ms[32];
        std::snprintf(fps, sizeof(fps), "%.0f FPS", io.Framerate);
        std::snprintf(ms, sizeof(ms), "%.1f ms", 1000.0f / std::max(io.Framerate, 1.0f));
        const ImU32 fc = io.Framerate >= 100 ? Glass::kGreen : (io.Framerate >= 45 ? Glass::kYellow : Glass::kRed);
        const ImVec2 p = ImGui::GetCursorScreenPos();
        ImGui::Dummy(ImVec2(em * 5.0f, d));
        dl->AddCircleFilled(ImVec2(p.x + em * 0.3f, p.y + d * 0.5f - em * 0.45f), em * 0.2f, fc);
        dl->AddText(Glass::GetFonts().semibold, em * 0.9f, ImVec2(p.x + em * 0.75f, p.y + d * 0.5f - em * 0.92f), IM_COL32_WHITE, fps);
        dl->AddText(ImGui::GetFont(), em * 0.74f, ImVec2(p.x + em * 0.75f, p.y + d * 0.5f + em * 0.12f), IM_COL32(255, 255, 255, 190), ms);
        Glass::Tip("App frame rate: UI plus display, not the compute rate. Green is 100+ FPS, yellow 45+, red below.");
        ImGui::SameLine(0, gap * 0.5f);
    }

    // Pause / resume.
    {
        const ImVec2 bp = ImGui::GetCursorScreenPos();
        if (ImGui::InvisibleButton("pause", ImVec2(d, d))) paused_ = !paused_;
        const bool hov = ImGui::IsItemHovered();
        Glass::Tip(paused_ ? "Resume (P)" : "Pause the picture (P): stops zoom, animation and the compute load so you can inspect a frame. Panels, settings, the benchmark and the labs all keep working.");
        const ImVec2 c(bp.x + d * 0.5f, bp.y + d * 0.5f);
        dl->AddCircleFilled(c, d * 0.5f, paused_ ? Glass::Alpha(Glass::kGreen, hov ? 1.0f : 0.9f) : IM_COL32(255, 255, 255, hov ? 46 : 24), 40);
        dl->AddCircle(c, d * 0.5f, IM_COL32(255, 255, 255, 60), 40, 1.2f);
        if (paused_) {                                                // play triangle
            const float r = d * 0.22f;
            dl->AddTriangleFilled(ImVec2(c.x - r * 0.7f, c.y - r), ImVec2(c.x - r * 0.7f, c.y + r), ImVec2(c.x + r * 1.05f, c.y), IM_COL32_WHITE);
        } else {                                                      // pause bars
            const float h = d * 0.22f, w = d * 0.09f, g = d * 0.07f;
            dl->AddRectFilled(ImVec2(c.x - g - w, c.y - h), ImVec2(c.x - g, c.y + h), IM_COL32_WHITE, w * 0.4f);
            dl->AddRectFilled(ImVec2(c.x + g, c.y - h), ImVec2(c.x + g + w, c.y + h), IM_COL32_WHITE, w * 0.4f);
        }
        ImGui::SameLine(0, gap * 0.5f);
    }
    if (IconButton("expand", statsOpen_ ? Icon::Down : Icon::Up, d, statsOpen_ ? "Fold the Throughput card away." : "Show the Throughput card: four figures, history and per-thread load.")) {
        statsOpen_ = !statsOpen_;
        ImGui::MarkIniSettingsDirty();
    }
    hudW_ = ImGui::GetWindowWidth();   // the spectrum bars keep clear of it
    Glass::End();
    ImGui::PopStyleVar(3);

    if (paused_ || benchRunning_) {                               // status banner, bottom centre of the free picture area
        ImDrawList* fg = ImGui::GetForegroundDrawList();
        const char* t = benchRunning_ ? "BENCHMARK RUNNING  \xC2\xB7  everything else is paused" : "PAUSED  \xC2\xB7  press P or the button to resume";
        const ImVec2 s2 = ImGui::CalcTextSize(t);
        const Demos::Rect safe = SafeArea();
        const ImVec2 a((safe.x0 + safe.x1) * 0.5f - s2.x * 0.5f - em, safe.y1 - s2.y - em * 1.4f);
        const ImVec2 b(a.x + s2.x + em * 2, a.y + s2.y + em * 0.7f);
        fg->AddRectFilled(a, b, Glass::Alpha(benchRunning_ ? Glass::kOrange : Glass::kGreen, 0.92f), (b.y - a.y) * 0.5f);
        fg->AddText(ImVec2(a.x + em, a.y + em * 0.35f), IM_COL32(10, 20, 12, 255), t);
    }
}

// With the UI hidden, moving the mouse brings up a small button that restores it.
void App::UiCommandPalette()
{
    const bool wasOpen = palette_.IsOpen();
    palette_.HandleHotkey();
    if (!palette_.IsOpen()) return;
    if (!wasOpen) {
        std::vector<PaletteItem> items;
        // Demos
        for (int i = 0; i < demos_.Count(); ++i) {
            if (!demos_.Visible(i)) continue;
            const Demos::Info& info = demos_.InfoAt(i);
            items.push_back({ "Demo", info.name, std::string(info.id) + " " + info.blurb, "D", [this, i] {
                demoMode_ = true; visMode_ = false; demos_.Select(i);
            } });
        }
        // Fractal modes (supported)
        for (int i = 0; i < kTierCount; ++i) {
            const Tier t = (Tier)i;
            if (!TierSupported(t, cpu_, caps_)) continue;
            const TierInfo& ti = GetTier(t);
            items.push_back({ "Mode", ti.name, std::string(ti.lanes) + " " + ti.precision + " " + ti.vendor, "", [this, t] {
                demoMode_ = false; visMode_ = false; autoTier_ = false; manualTier_ = t;
            } });
        }
        // Visualizer scenes
        for (int i = 0; i < kVisSceneCount; ++i) {
            const VisScene sc = (VisScene)i;
            const VisSceneInfo& si = GetVisScene(sc);
            const char* catTag = si.category == VisCategory::Classic ? "Visualizer \xC2\xB7 Classic"
                               : si.category == VisCategory::Modern  ? "Visualizer \xC2\xB7 Modern"
                                                                     : "Visualizer \xC2\xB7 Original";
            const char* catWord = si.category == VisCategory::Classic ? "classic"
                                : si.category == VisCategory::Modern  ? "modern"
                                                                      : "original";
            items.push_back({ catTag, si.name, std::string("music audio fft visualizer ") + catWord + " " + si.metric + " " + si.blurb, "V", [this, sc] {
                visMode_ = true; demoMode_ = false; scene_ = sc; sceneTitleT_ = 0; visCycleT_ = 0;
            } });
        }
        // Sheets & Labs
        items.push_back({ "Sheet", "Benchmark", "run all modes speed csv compare", "B", [this] { OpenSheet(Sheet::Bench); } });
        items.push_back({ "Sheet", "Extensions Lab", "isa microbenchmarks vnni sha aes sm3 sm4", "L", [this] { OpenSheet(Sheet::Labs, 0); } });
        items.push_back({ "Sheet", "Low-Precision Lab", "tensor cores fp16 bf16 fp8 fp6 fp4 vulkan coopmat", "Q", [this] { OpenSheet(Sheet::Labs, 1); } });
        items.push_back({ "Sheet", "Feature Wall", "cpu features cpuid info", "", [this] { OpenSheet(Sheet::Info, 0); } });
        items.push_back({ "Sheet", "Badge Gallery", "badges hardware cards", "", [this] { OpenSheet(Sheet::Info, 1); } });
        items.push_back({ "Sheet", "Settings", "general performance updates accessibility", "S", [this] { OpenSheet(Sheet::Settings, 0); } });
        // Actions & Settings
        items.push_back({ "Action", paused_ ? "Resume Picture" : "Pause Picture", "pause resume freeze", "P", [this] { paused_ = !paused_; } });
        items.push_back({ "Action", "Auto Mode (Best Enabled)", "automatic best tier fractal", "A", [this] { demoMode_ = false; visMode_ = false; autoTier_ = true; } });
        items.push_back({ "Action", "Reset Current View / Demo", "reset default", "R", [this] { ResetSubject(); } });
        items.push_back({ "Action", uiHidden_ ? "Show Interface" : "Hide Interface", "hide show ui clean", "H", [this] { uiHidden_ = !uiHidden_; } });
        items.push_back({ "Setting", Glass::HighContrast() ? "Disable High-Contrast Glass" : "Enable High-Contrast Glass", "accessibility wcag contrast", "", [] { Glass::SetHighContrast(!Glass::HighContrast()); } });
        items.push_back({ "Setting", Glass::ReducedMotion() ? "Disable Reduced Motion" : "Enable Reduced Motion", "accessibility animation motion", "", [] { Glass::SetReducedMotion(!Glass::ReducedMotion()); } });
        palette_.SetItems(std::move(items));
    }
    palette_.Draw();
}

void App::UiRestoreHint()
{
    const ImGuiIO& io = ImGui::GetIO();
    if (io.MouseDelta.x != 0 || io.MouseDelta.y != 0) restoreHintT_ = 2.5f;
    if (restoreHintT_ <= 0) return;
    restoreHintT_ -= io.DeltaTime;
    const Layout l = ComputeLayout();
    const float em = Glass::Em();
    ImGui::SetNextWindowPos(ImVec2(winW_ - l.m, winH_ - l.m), ImGuiCond_Always, ImVec2(1, 1));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(em * 0.4f, em * 0.4f));
    Glass::Begin("##restore", nullptr, kFixed | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoNav);
    if (Glass::Button("Show UI  (H)")) uiHidden_ = false;
    if (ImGui::IsItemHovered()) restoreHintT_ = 2.5f;
    Glass::End();
    ImGui::PopStyleVar();
}
