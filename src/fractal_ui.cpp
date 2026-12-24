// Fractal mode options: settings persistence, command-line switches and their controls.
#include "app.h"

#include <windows.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <vector>

#include "demos/demo_ui.h"
#include "glass_ui.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "tiers.h"

namespace {

// Value of "--key=" on the command line, or an empty string.
std::string Arg(const std::wstring& cmd, const wchar_t* key)
{
    const size_t p = cmd.find(key);
    if (p == std::wstring::npos) return {};
    const size_t b = p + std::wcslen(key);
    std::string v;
    for (size_t i = b; i < cmd.size() && cmd[i] != L' ' && cmd[i] != L'"'; ++i) v += (char)cmd[i];
    return v;
}
bool Flag(const std::wstring& cmd, const wchar_t* flag)
{
    for (size_t p = cmd.find(flag); p != std::wstring::npos; p = cmd.find(flag, p + 1)) {
        const size_t e = p + std::wcslen(flag);
        if (e >= cmd.size() || cmd[e] == L' ' || cmd[e] == L'"') return true;
    }
    return false;
}
// "Neon lanes" == "neonlanes" == "neon-lanes"
std::string Squash(const char* s)
{
    std::string r;
    for (; *s; ++s)
        if (std::isalnum((unsigned char)*s)) r += (char)std::tolower((unsigned char)*s);
    return r;
}

const char* const kFormulaName[kFormulaCount] = { "Mandelbrot", "Julia", "Burning Ship", "Tricorn", "Multibrot 3", "Multibrot 4" };
const char* const kFormulaText[kFormulaCount] = {
    "z = z^2 + c, where c is the pixel.", "z = z^2 + c from z = pixel, with one constant c for the whole picture.",
    "z = (|Re z| + i |Im z|)^2 + c. Drawn with the imaginary axis down, as is usual.", "z = conj(z)^2 + c.",
    "z = z^3 + c.", "z = z^4 + c." };

// Centre and the extent that has to be visible.
struct Home { double cx, cy, w, h; };
const Home kHome[kFormulaCount] = {
    { -0.743643887037151, 0.131825904205330, 3.5, 0 },   // the bench's own start: Auto zoom dives from here
    { 0.0, 0.0, 3.4, 2.4 }, { -0.45, 0.5, 3.3, 2.3 }, { -0.3, 0.0, 3.8, 3.6 }, { 0.0, 0.0, 3.0, 2.8 }, { -0.15, 0.0, 3.0, 2.5 } };

// Locations and looks. span is the width of the view; palette is an index into FractalPaletteName.
struct Preset {
    const char* name; int formula; double jx, jy, cx, cy, span;
    int palette; float density, offset; bool smooth, histogram;
};
const Preset kPresets[] = {
    { "Classic set",     kMandelbrot,  0, 0,                  -0.70,         0.0,       3.6,    0, 1.0f, 0.00f, false, false },
    { "Seahorse valley", kMandelbrot,  0, 0,                  -0.7475,       0.1075,    0.016,  4, 1.0f, 0.00f, true,  false },
    { "Elephant valley", kMandelbrot,  0, 0,                   0.2825,       0.01,      0.028,  3, 1.0f, 0.10f, true,  false },
    { "Triple spiral",   kMandelbrot,  0, 0,                  -0.088,        0.654,     0.026,  2, 1.0f, 0.00f, true,  false },
    { "Mini Mandelbrot", kMandelbrot,  0, 0,                  -1.766,        0.0,       0.11,   6, 0.7f, 0.00f, true,  true  },
    { "Douady rabbit",   kJulia,      -0.123,     0.745,       0.0,          0.0,       3.4,    9, 1.0f, 0.00f, true,  false },
    { "Dendrite",        kJulia,       0.0,       1.0,         0.0,          0.0,       3.4,    4, 1.6f, 0.00f, true,  false },
    { "Siegel disc",     kJulia,      -0.390541, -0.586788,    0.0,          0.0,       3.4,    1, 1.0f, 0.00f, true,  false },
    { "Ship armada",     kBurningShip, 0, 0,                  -1.772,        0.030,     0.13,   5, 0.8f, 0.00f, true,  false },
    { "Tricorn neon",    kTricorn,     0, 0,                  -0.30,         0.0,       6.0,    7, 1.4f, 0.00f, true,  false },
    { "Three-fold",      kMultibrot3,  0, 0,                   0.0,          0.0,       4.8,    8, 1.2f, 0.00f, true,  false },
};
constexpr int kPresetCount = (int)(sizeof(kPresets) / sizeof(kPresets[0]));

// A small Mandelbrot set to pick the Julia constant on: c inside it gives a connected set.
bool JuliaPad(double* jx, double* jy)
{
    constexpr int W = 84, H = 64;
    constexpr double x0 = -2.05, x1 = 0.75, y1 = 1.2, y0 = -1.2;
    static std::vector<uint16_t> counts;
    if (counts.empty()) {
        counts.resize(W * H);
        FractalParams p{};
        p.width = W; p.height = H; p.scale = (x1 - x0) / W; p.cx = (x0 + x1) * 0.5; p.cy = 0; p.maxIter = 64; p.unroll = 1;
        kernel_scalar(p, 0, 0, W, H, counts.data());
    }
    const float width = ImGui::GetContentRegionAvail().x;
    const float height = width * (float)((y1 - y0) / (x1 - x0));
    const ImVec2 at = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton("juliapad", ImVec2(width, height));
    bool changed = false;
    if (ImGui::IsItemActive()) {
        const ImVec2 m = ImGui::GetIO().MousePos;
        const double u = std::clamp((m.x - at.x) / width, 0.0f, 1.0f), v = std::clamp((m.y - at.y) / height, 0.0f, 1.0f);
        const double nx = x0 + u * (x1 - x0), ny = y1 - v * (y1 - y0);
        changed = nx != *jx || ny != *jy;
        *jx = nx; *jy = ny;
    }
    Glass::Tip("Drag to choose the constant c. Inside the dark shape the Julia set is connected; outside it breaks into dust.");
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float cw = width / W, ch = height / H;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W;) {
            auto shade = [&](int i) { const int n = counts[(size_t)y * W + i]; return n >= 64 ? -1 : std::min(n, 12); };
            const int s = shade(x);
            int e = x + 1;
            while (e < W && shade(e) == s) ++e;
            const ImU32 col = s < 0 ? IM_COL32(8, 8, 14, 255) : IM_COL32(30 + s * 7, 40 + s * 10, 80 + s * 14, 255);
            dl->AddRectFilled(ImVec2(at.x + x * cw, at.y + y * ch), ImVec2(at.x + e * cw, at.y + (y + 1) * ch), col);
            x = e;
        }
    const ImVec2 c(at.x + (float)((*jx - x0) / (x1 - x0)) * width, at.y + (float)((y1 - *jy) / (y1 - y0)) * height);
    if (c.x >= at.x && c.x <= at.x + width && c.y >= at.y && c.y <= at.y + height) {
        dl->AddLine(ImVec2(c.x, at.y), ImVec2(c.x, at.y + height), IM_COL32(255, 255, 255, 60));
        dl->AddLine(ImVec2(at.x, c.y), ImVec2(at.x + width, c.y), IM_COL32(255, 255, 255, 60));
        dl->AddCircle(c, Glass::Em() * 0.3f, IM_COL32_WHITE, 16, 2.0f);
    }
    return changed;
}

// Buttons for the six formulas, three per row.
int FormulaPicker(int current)
{
    int picked = -1;
    const float gap = Glass::Em() * 0.35f, w = (ImGui::GetContentRegionAvail().x - gap * 2) / 3;
    for (int i = 0; i < kFormulaCount; ++i) {
        if (i % 3) ImGui::SameLine(0, gap);
        if (Glass::Button(kFormulaName[i], i == current, w)) picked = i;
        Glass::Tip(kFormulaText[i]);
    }
    return picked;
}

// Settings live in the ini as [SimdShowcaseFractal][Options].
void* IniOpen(ImGuiContext*, ImGuiSettingsHandler* h, const char*) { return h->UserData; }
void IniLine(ImGuiContext*, ImGuiSettingsHandler*, void* entry, const char* line)
{
    FractalSettings& s = *static_cast<FractalSettings*>(entry);
    FractalLook& l = s.look;
    int v; float f, g, b; double d, e;
    if (sscanf_s(line, "Formula=%d", &v) == 1) s.formula = std::clamp(v, 0, kFormulaCount - 1);
    else if (sscanf_s(line, "Julia=%lf,%lf", &d, &e) == 2) { s.jx = std::clamp(d, -2.0, 2.0); s.jy = std::clamp(e, -2.0, 2.0); }
    else if (sscanf_s(line, "Palette=%d", &v) == 1) l.palette = std::clamp(v, 0, kFractalPalettes - 1);
    else if (sscanf_s(line, "Offset=%f", &f) == 1) l.offset = std::clamp(f, 0.0f, 1.0f);
    else if (sscanf_s(line, "Density=%f", &f) == 1) l.density = std::clamp(f, 0.1f, 10.0f);
    else if (sscanf_s(line, "Reverse=%d", &v) == 1) l.reverse = v != 0;
    else if (sscanf_s(line, "Cycle=%d", &v) == 1) l.cycle = v != 0;
    else if (sscanf_s(line, "CycleSpeed=%f", &f) == 1) l.cycleSpeed = std::clamp(f, 0.01f, 2.0f);
    else if (sscanf_s(line, "Histogram=%d", &v) == 1) l.histogram = v != 0;
    else if (sscanf_s(line, "Supersample=%d", &v) == 1) l.supersample = v != 0;
    else if (sscanf_s(line, "Smooth=%d", &v) == 1) l.smooth = v != 0;
    else if (sscanf_s(line, "Interior=%f,%f,%f", &f, &g, &b) == 3) { l.interior[0] = f; l.interior[1] = g; l.interior[2] = b; }
}
void IniWrite(ImGuiContext*, ImGuiSettingsHandler* h, ImGuiTextBuffer* out)
{
    const FractalSettings& s = *static_cast<const FractalSettings*>(h->UserData);
    const FractalLook& l = s.look;
    out->appendf("[%s][Options]\nFormula=%d\nJulia=%.12f,%.12f\nPalette=%d\nOffset=%.3f\nDensity=%.3f\nReverse=%d\n", h->TypeName,
                 s.formula, s.jx, s.jy, l.palette, l.offset, l.density, l.reverse ? 1 : 0);
    out->appendf("Cycle=%d\nCycleSpeed=%.3f\nHistogram=%d\nSupersample=%d\nSmooth=%d\nInterior=%.3f,%.3f,%.3f\n\n",
                 l.cycle ? 1 : 0, l.cycleSpeed, l.histogram ? 1 : 0, l.supersample ? 1 : 0, l.smooth ? 1 : 0,
                 l.interior[0], l.interior[1], l.interior[2]);
}

// A grid of palette gradients; returns true when the choice changed.
bool PaletteSwatches(int* palette, bool reverse)
{
    const float em = Glass::Em();
    const int perRow = 6;
    const float gap = em * 0.35f, w = (ImGui::GetContentRegionAvail().x - gap * (perRow - 1)) / perRow, h = em * 1.25f;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    bool changed = false;
    ImGui::PushID("pal");
    for (int i = 0; i < kFractalPalettes; ++i) {
        if (i % perRow) ImGui::SameLine(0, gap);
        const ImVec2 p = ImGui::GetCursorScreenPos();
        ImGui::PushID(i);
        if (ImGui::InvisibleButton("sw", ImVec2(w, h))) { *palette = i; changed = true; }
        const bool hov = ImGui::IsItemHovered();
        ImGui::PopID();
        const int steps = 16;
        for (int s = 0; s < steps; ++s) {
            const float u = (s + 0.5f) / steps * (i == 0 ? 1.0f : 0.5f);
            const float x0 = p.x + w * s / steps, x1 = p.x + w * (s + 1) / steps;
            dl->AddRectFilled(ImVec2(x0, p.y), ImVec2(x1 + 0.5f, p.y + h), FractalPaletteRgba(i, u, reverse && i == *palette));
        }
        const bool sel = *palette == i;
        dl->AddRect(p, ImVec2(p.x + w, p.y + h), sel ? IM_COL32_WHITE : IM_COL32(255, 255, 255, hov ? 110 : 40), 2.0f, 0, sel ? 2.0f : 1.0f);
        if (hov) Glass::Tip(FractalPaletteName(i));
    }
    ImGui::PopID();
    return changed;
}

} // namespace

void App::InitFractalOptions()
{
    ImGuiSettingsHandler h;
    h.TypeName = "SimdShowcaseFractal";
    h.TypeHash = ImHashStr(h.TypeName);
    h.UserData = &fx_;
    h.ReadOpenFn = IniOpen;
    h.ReadLineFn = IniLine;
    h.WriteAllFn = IniWrite;
    ImGui::AddSettingsHandler(&h);
}

void App::ResetFractalView()
{
    const Home& h = kHome[std::clamp(fx_.formula, 0, kFormulaCount - 1)];
    const double aspect = winW_ > 0 && winH_ > 0 ? (double)winH_ / winW_ : 9.0 / 16.0;
    cx_ = h.cx; cy_ = h.cy;
    span_ = std::min(8.0, std::max(h.w, h.h / aspect));
}

void App::ApplyFractalPreset(int index)
{
    const Preset& p = kPresets[std::clamp(index, 0, kPresetCount - 1)];
    FractalLook& l = fx_.look;
    fx_.formula = p.formula;
    if (p.formula == kJulia) { fx_.jx = p.jx; fx_.jy = p.jy; }
    l.palette = p.palette; l.density = p.density; l.offset = p.offset;
    l.smooth = p.smooth; l.histogram = p.histogram; l.reverse = false;
    l.interior[0] = l.interior[1] = l.interior[2] = 0;
    cx_ = p.cx; cy_ = p.cy; span_ = p.span;
    autoZoom_ = false;
    autoIter_ = true;
    cyclePhase_ = 0;
    ImGui::MarkIniSettingsDirty();
}

void App::SetFractalFormula(int formula)
{
    if (formula == fx_.formula) return;
    fx_.formula = formula;
    autoZoom_ = false;
    ResetFractalView();
    ImGui::MarkIniSettingsDirty();
}

// Right button: on the Mandelbrot set, show the Julia set of the point under the cursor; on a Julia
// set, drag to change its constant. (Called only when the mouse is not over a panel.)
void App::FractalMouse()
{
    const ImGuiIO& io = ImGui::GetIO();
    if (!ImGui::IsMousePosValid()) return;
    if (fx_.formula == kMandelbrot && ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
        const double aspect = (double)winH_ / winW_;
        fx_.jx = std::clamp(cx_ + (io.MousePos.x / winW_ - 0.5) * span_, -2.0, 2.0);
        fx_.jy = std::clamp(cy_ - (io.MousePos.y / winH_ - 0.5) * span_ * aspect, -2.0, 2.0);
        SetFractalFormula(kJulia);
    } else if (fx_.formula == kJulia && ImGui::IsMouseDragging(ImGuiMouseButton_Right) &&
               (io.MouseDelta.x != 0 || io.MouseDelta.y != 0)) {
        fx_.jx = std::clamp(fx_.jx + io.MouseDelta.x / winW_ * 0.8, -2.0, 2.0);
        fx_.jy = std::clamp(fx_.jy - io.MouseDelta.y / winW_ * 0.8, -2.0, 2.0);
        ImGui::MarkIniSettingsDirty();
    }
}

// Called once a frame after the ini has loaded, so command-line switches win over saved settings.
void App::UpdateFractalOptions(float dt)
{
    if (!fxArgs_.empty()) {   // the whole command line, so never empty until consumed
        const std::wstring cmd = std::move(fxArgs_);
        fxArgs_.clear();
        FractalLook& l = fx_.look;
        if (const std::string v = Arg(cmd, L"--formula="); !v.empty()) {
            if (std::isdigit((unsigned char)v[0])) fx_.formula = std::clamp(std::atoi(v.c_str()), 0, kFormulaCount - 1);
            else
                for (int i = 0; i < kFormulaCount; ++i)
                    if (Squash(kFormulaName[i]).find(Squash(v.c_str())) != std::string::npos) fx_.formula = i;
        }
        if (const std::string v = Arg(cmd, L"--julia="); !v.empty()) {
            double x, y;
            if (sscanf_s(v.c_str(), "%lf,%lf", &x, &y) == 2) { fx_.jx = std::clamp(x, -2.0, 2.0); fx_.jy = std::clamp(y, -2.0, 2.0); }
        }
        if (fx_.formula != kMandelbrot) { autoZoom_ = false; ResetFractalView(); }   // also for a formula saved in the ini
        if (const std::string v = Arg(cmd, L"--preset="); !v.empty()) {   // number or (part of a) name; later switches override it
            if (std::isdigit((unsigned char)v[0])) ApplyFractalPreset(std::atoi(v.c_str()));
            else
                for (int i = 0; i < kPresetCount; ++i)
                    if (Squash(kPresets[i].name).find(Squash(v.c_str())) != std::string::npos) { ApplyFractalPreset(i); break; }
        }
        if (const std::string v = Arg(cmd, L"--palette="); !v.empty()) {
            if (std::isdigit((unsigned char)v[0])) l.palette = std::clamp(std::atoi(v.c_str()), 0, kFractalPalettes - 1);
            else
                for (int i = 0; i < kFractalPalettes; ++i)
                    if (Squash(FractalPaletteName(i)) == Squash(v.c_str())) l.palette = i;
        }
        if (const std::string v = Arg(cmd, L"--offset="); !v.empty()) l.offset = std::clamp((float)std::atof(v.c_str()), 0.0f, 1.0f);
        if (const std::string v = Arg(cmd, L"--density="); !v.empty()) l.density = std::clamp((float)std::atof(v.c_str()), 0.1f, 10.0f);
        if (Flag(cmd, L"--reverse")) l.reverse = true;
        if (Flag(cmd, L"--histogram")) l.histogram = true;
        if (Flag(cmd, L"--ss")) l.supersample = true;
        if (Flag(cmd, L"--smooth")) l.smooth = true;
        if (Flag(cmd, L"--cycle")) l.cycle = true;
        if (const std::string v = Arg(cmd, L"--interior="); !v.empty())
            sscanf_s(v.c_str(), "%f,%f,%f", &l.interior[0], &l.interior[1], &l.interior[2]);
        if (const std::string v = Arg(cmd, L"--view="); !v.empty()) {
            double x, y, span;
            if (sscanf_s(v.c_str(), "%lf,%lf,%lf", &x, &y, &span) == 3) { cx_ = x; cy_ = y; span_ = std::clamp(span, 1e-15, 8.0); autoZoom_ = false; }
        }
        if (const std::string v = Arg(cmd, L"--iters="); !v.empty()) { maxIter_ = std::clamp(std::atoi(v.c_str()), 32, 8000); autoIter_ = false; }
    }
    if (fx_.look.cycle && !paused_ && !benchRunning_)
        cyclePhase_ = std::fmod(cyclePhase_ + fx_.look.cycleSpeed * dt, 1.0f);
}

void App::UiFractalOptions(int pane)
{
    FractalLook& l = fx_.look;
    bool dirty = false;

    if (pane == Glass::kMain) {
        if (Glass::Section("FORMULA", true)) {
            if (const int f = FormulaPicker(fx_.formula); f >= 0) SetFractalFormula(f);
            ImGui::PushTextWrapPos(0);
            if (fx_.formula == kJulia) {
                dirty |= JuliaPad(&fx_.jx, &fx_.jy);
                Glass::Secondary("c = %+.4f %+.4fi  (right-drag the picture to fine-tune)", fx_.jx, fx_.jy);
            } else if (fx_.formula == kMandelbrot) {
                Glass::Secondary("Right-click a point to see its Julia set.");
            }
            ImGui::PopTextWrapPos();
        }
        if (Glass::Section("PRESETS", true)) {
            const float gap = Glass::Em() * 0.35f, w = (ImGui::GetContentRegionAvail().x - gap) / 2;
            for (int i = 0; i < kPresetCount; ++i) {
                if (i % 2) ImGui::SameLine(0, gap);
                if (Glass::Button(kPresets[i].name, false, w)) ApplyFractalPreset(i);
            }
        }
    } else if (pane == Glass::kLook) {
        if (Glass::Section("COLOUR", true)) {
            dirty |= PaletteSwatches(&l.palette, l.reverse);
            Glass::Secondary("%s", FractalPaletteName(l.palette));
            dirty |= Glass::ToggleRow("Smooth colouring", &l.smooth, true,
                                      "Blends between iteration bands using how far each point overshot. Not on MMX, 3DNow! or the low-precision CUDA formats.");
            dirty |= Glass::ToggleRow("Histogram equalisation", &l.histogram, true,
                                      "Colours pixels by rank rather than iteration count, so every part of the palette covers the same area. Works on every tier.");
            dirty |= Glass::ToggleRow("Palette cycling", &l.cycle, true, "Rotates the colours over time. Stops while paused.");
            if (l.cycle) dirty |= Glass::SliderFloat("Cycling speed", &l.cycleSpeed, 0.01f, 2.0f, "%.2f /s", true);
            if (Glass::More(4)) {
                dirty |= Glass::SliderFloat("Palette offset", &l.offset, 0.0f, 1.0f, "%.2f");
                Glass::Tip("Shifts every colour along the palette.");
                dirty |= Glass::SliderFloat("Palette density", &l.density, 0.1f, 10.0f, "%.2fx", true);
                Glass::Tip("How often the palette repeats. Higher packs more bands into the same range of iterations.");
                dirty |= Glass::ToggleRow("Reverse palette", &l.reverse, true);
                dirty |= Demos::ColorRow("Interior colour", l.interior, "Colour of the points that never escape.");
            }
        }
    } else if (pane == Glass::kEngine) {
        if (Glass::Section("QUALITY", true))
            dirty |= Glass::ToggleRow("2x2 supersampling", &l.supersample, true,
                                      "Four samples per pixel for clean edges, at four times the work.");
        // Which tiers can do what is chosen, and what happens otherwise.
        const Tier active = ActiveTier();
        ImGui::PushTextWrapPos(0);
        if (!autoTier_ && TierSupported(manualTier_, cpu_, caps_)) {
            if (const char* why = TierFormulaReason(manualTier_, fx_.formula))
                Glass::Secondary("%s cannot draw %s: %s. Showing %s instead.", GetTier(manualTier_).name, kFormulaName[fx_.formula], why, GetTier(active).name);
        } else if (fx_.formula != kMandelbrot && fx_.formula != kJulia)
            Glass::Secondary("Auto skips MMX and 3DNow!: their hand-written MASM loops only implement z^2 + c.");
        if (l.smooth)
            if (const char* why = TierSmoothReason(active)) Glass::Secondary("No smooth colouring on %s: %s.", GetTier(active).name, why);
        ImGui::PopTextWrapPos();
    }
    if (dirty) ImGui::MarkIniSettingsDirty();
}
