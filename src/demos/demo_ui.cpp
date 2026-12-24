#include "demo_ui.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>

#include "demo_gpu.h"
#include "../glass_ui.h"

namespace Demos {

namespace {
struct Stop { float t, r, g, b; };
struct Pal { const char* name; int n; Stop s[6]; };
// Hand-tuned gradients (sRGB 0..1). Keep 0 = the app's neon lanes.
const Pal kPals[kPaletteCount] = {
    { "Neon lanes", 5, { {0, .04f,.05f,.12f}, {.25f, .24f,.88f,1}, {.5f, .27f,.47f,1}, {.75f, .54f,.49f,1}, {1, 1,.24f,.62f} } },
    { "Aurora",     5, { {0, .02f,.04f,.08f}, {.3f, .05f,.45f,.40f}, {.55f, .20f,.95f,.55f}, {.8f, .55f,.40f,1}, {1, .95f,.85f,1} } },
    { "Inferno",    5, { {0, 0,0,.02f}, {.3f, .34f,.06f,.42f}, {.55f, .80f,.22f,.30f}, {.8f, .98f,.56f,.06f}, {1, .99f,.99f,.75f} } },
    { "Ocean",      5, { {0, .01f,.03f,.08f}, {.3f, .02f,.18f,.38f}, {.6f, .05f,.55f,.70f}, {.85f, .55f,.90f,.95f}, {1, .95f,1,1} } },
    { "Ember",      4, { {0, .03f,.01f,.01f}, {.4f, .55f,.08f,.02f}, {.75f, 1,.45f,.08f}, {1, 1,.92f,.65f} } },
    { "Viridis",    5, { {0, .27f,.00f,.33f}, {.25f, .23f,.32f,.55f}, {.5f, .13f,.57f,.55f}, {.75f, .37f,.79f,.38f}, {1, .99f,.91f,.14f} } },
    { "Synthwave",  5, { {0, .05f,.02f,.12f}, {.3f, .45f,.05f,.55f}, {.55f, 1,.18f,.55f}, {.8f, 1,.55f,.25f}, {1, 1,.92f,.45f} } },
    { "Ice",        4, { {0, .02f,.03f,.06f}, {.4f, .20f,.38f,.62f}, {.75f, .65f,.85f,.98f}, {1, 1,1,1} } },
    { "Toxic",      4, { {0, .01f,.04f,.02f}, {.4f, .05f,.40f,.10f}, {.75f, .55f,.98f,.20f}, {1, .95f,1,.75f} } },
    { "Mono",       2, { {0, .02f,.02f,.03f}, {1, .96f,.97f,1} } },
};
} // namespace

const char* PaletteName(int i) { return kPals[std::clamp(i, 0, kPaletteCount - 1)].name; }

void PaletteColor(int i, float t, float rgb[3])
{
    const Pal& p = kPals[std::clamp(i, 0, kPaletteCount - 1)];
    t = std::clamp(t, 0.0f, 1.0f);
    int k = 0;
    while (k + 1 < p.n - 1 && t > p.s[k + 1].t) ++k;
    const Stop& a = p.s[k]; const Stop& b = p.s[std::min(k + 1, p.n - 1)];
    const float f = b.t > a.t ? std::clamp((t - a.t) / (b.t - a.t), 0.0f, 1.0f) : 0.0f;
    const float s = f * f * (3 - 2 * f);   // smooth between stops
    rgb[0] = a.r + (b.r - a.r) * s; rgb[1] = a.g + (b.g - a.g) * s; rgb[2] = a.b + (b.b - a.b) * s;
}

bool PaletteTexture(ID3D11Device* dev, ID3D11DeviceContext* ctx, Tex2D& tex, int i, bool reversed)
{
    uint32_t px[256];
    for (int x = 0; x < 256; ++x) {
        float c[3]; PaletteColor(i, (reversed ? 255 - x : x) / 255.0f, c);
        const auto u8 = [](float v) { return (uint32_t)std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f); };
        px[x] = u8(c[0]) | (u8(c[1]) << 8) | (u8(c[2]) << 16) | 0xFF000000u;
    }
    if (!tex.tex) return tex.Create(dev, 256, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, px, sizeof(px));
    ctx->UpdateSubresource(tex.tex, 0, nullptr, px, sizeof(px), 0);
    return true;
}

bool PalettePicker(const char* id, int* palette, bool* reversed, const char* tip)
{
    const float em = Glass::Em();
    ImGui::PushID(id);
    bool changed = false;
    const float avail = ImGui::GetContentRegionAvail().x;
    const int perRow = 5;
    const float gap = em * 0.35f, w = (avail - gap * (perRow - 1)) / perRow, h = Glass::Hit(em * 1.25f);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    for (int i = 0; i < kPaletteCount; ++i) {
        if (i % perRow) ImGui::SameLine(0, gap);
        const ImVec2 p = ImGui::GetCursorScreenPos();
        ImGui::PushID(i);
        if (ImGui::InvisibleButton("sw", ImVec2(w, h))) { if (*palette == i && reversed) *reversed = !*reversed; else *palette = i; changed = true; }
        const bool hov = ImGui::IsItemHovered();
        ImGui::PopID();
        const int steps = 16;
        for (int s = 0; s < steps; ++s) {
            float c[3]; float t = (s + 0.5f) / steps; if (reversed && *reversed && *palette == i) t = 1 - t;
            PaletteColor(i, t, c);
            const float x0 = p.x + w * s / steps, x1 = p.x + w * (s + 1) / steps;
            dl->AddRectFilled(ImVec2(x0, p.y), ImVec2(x1 + 0.5f, p.y + h), ImGui::ColorConvertFloat4ToU32(ImVec4(c[0], c[1], c[2], 1)),
                              s == 0 ? h * 0.3f : (s == steps - 1 ? h * 0.3f : 0), s == 0 ? ImDrawFlags_RoundCornersLeft : (s == steps - 1 ? ImDrawFlags_RoundCornersRight : ImDrawFlags_RoundCornersNone));
        }
        const bool sel = *palette == i;
        dl->AddRect(p, ImVec2(p.x + w, p.y + h), sel ? IM_COL32_WHITE : IM_COL32(255, 255, 255, hov ? 110 : 40), h * 0.3f, 0, sel ? 2.0f : 1.0f);
        if (hov && Glass::TipBegin()) {
            ImGui::TextUnformatted(PaletteName(i));
            if (sel && reversed) Glass::Secondary("Click again to reverse it.");
            else if (tip) Glass::Secondary("%s", tip);
            Glass::TipEnd();
        }
    }
    ImGui::PopID();
    return changed;
}

bool ColorRow(const char* label, float rgb[3], const char* tip)
{
    const float em = Glass::Em();
    ImGui::PushID(label);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(label);
    if (tip) Glass::Tip(tip);
    ImGui::SameLine();
    ImGui::SetCursorPosX(ImGui::GetWindowContentRegionMax().x - em * 2.4f);
    const bool changed = ImGui::ColorEdit3("##c", rgb, ImGuiColorEditFlags_NoInputs | ImGuiColorEditFlags_NoLabel | ImGuiColorEditFlags_PickerHueWheel);
    ImGui::PopID();
    return changed;
}

bool ToolPalette(const char* id, int* sel, const char* const* glyphs, const char* const* tips, int count, int perRow)
{
    const float em = Glass::Em();
    ImGui::PushID(id);
    bool changed = false;
    const float avail = ImGui::GetContentRegionAvail().x, gap = em * 0.3f;
    const float w = (avail - gap * (perRow - 1)) / perRow, h = std::min(w, em * 2.2f);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    for (int i = 0; i < count; ++i) {
        if (i % perRow) ImGui::SameLine(0, gap);
        const ImVec2 p = ImGui::GetCursorScreenPos();
        ImGui::PushID(i);
        if (ImGui::InvisibleButton("t", ImVec2(w, h))) { *sel = i; changed = true; }
        const bool hov = ImGui::IsItemHovered(), on = *sel == i;
        ImGui::PopID();
        dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h), on ? Glass::Alpha(Glass::kBlue, 0.85f) : IM_COL32(255, 255, 255, hov ? 34 : 16), em * 0.45f);
        dl->AddRect(p, ImVec2(p.x + w, p.y + h), IM_COL32(255, 255, 255, on ? 120 : 40), em * 0.45f);
        const ImVec2 ts = ImGui::CalcTextSize(glyphs[i]);
        dl->AddText(ImVec2(p.x + (w - ts.x) * 0.5f, p.y + (h - ts.y) * 0.5f), on ? IM_COL32_WHITE : IM_COL32(225, 228, 240, 255), glyphs[i]);
        if (hov && tips && tips[i]) Glass::Tip(tips[i]);
    }
    ImGui::PopID();
    return changed;
}

void Readout(const char* label, const char* fmt, ...)
{
    char buf[128];
    va_list a; va_start(a, fmt); std::vsnprintf(buf, sizeof(buf), fmt, a); va_end(a);
    ImGui::TextUnformatted(label);
    ImGui::SameLine(ImGui::GetWindowContentRegionMax().x - ImGui::CalcTextSize(buf).x);
    Glass::Secondary("%s", buf);
}

} // namespace Demos
