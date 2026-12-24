// Fractal mode options: settings persistence, command-line switches and their controls.
#include "app.h"

#include <windows.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cwchar>

#include "demos/demo_ui.h"
#include "glass_ui.h"
#include "imgui.h"
#include "imgui_internal.h"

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

// Called once a frame after the ini has loaded, so command-line switches win over saved settings.
void App::UpdateFractalOptions(float dt)
{
    if (!fxArgs_.empty()) {
        const std::wstring cmd = std::move(fxArgs_);
        fxArgs_.clear();
        FractalLook& l = fx_.look;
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
    if (pane != 2) return;

    Glass::Section("COLOUR");
    dirty |= PaletteSwatches(&l.palette, l.reverse);
    Glass::Secondary("%s", FractalPaletteName(l.palette));
    dirty |= Glass::SliderFloat("Palette offset", &l.offset, 0.0f, 1.0f, "%.2f");
    Glass::Tip("Shifts every colour along the palette.");
    dirty |= Glass::SliderFloat("Palette density", &l.density, 0.1f, 10.0f, "%.2fx", true);
    Glass::Tip("How often the palette repeats. Higher packs more bands into the same range of iterations.");
    dirty |= Glass::ToggleRow("Reverse palette", &l.reverse, true);
    dirty |= Glass::ToggleRow("Palette cycling", &l.cycle, true, "Rotates the colours over time. Stops while paused.");
    if (l.cycle) dirty |= Glass::SliderFloat("Cycling speed", &l.cycleSpeed, 0.01f, 2.0f, "%.2f /s", true);
    dirty |= Glass::ToggleRow("Histogram equalisation", &l.histogram, true,
                              "Colours pixels by rank rather than iteration count, so every part of the palette covers the same area. Works on every tier.");
    dirty |= Glass::ToggleRow("2x2 supersampling", &l.supersample, true,
                              "Four samples per pixel for clean edges, at four times the work.");
    dirty |= Demos::ColorRow("Interior colour", l.interior, "Colour of the points that never escape.");

    if (dirty) ImGui::MarkIniSettingsDirty();
}
