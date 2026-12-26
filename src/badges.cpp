#include "badges.h"
#include "imgui_internal.h"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>

static BadgeFonts g_fonts;
void Badges_SetFonts(const BadgeFonts& f) { g_fonts = f; }

namespace {

float Clamp01(float v) { return v < 0 ? 0 : (v > 1 ? 1 : v); }
ImU32 Col(int r, int g, int b, float a = 1.0f) { return IM_COL32(r, g, b, (int)(Clamp01(a) * 255.0f + 0.5f)); }
ImU32 WithAlpha(ImU32 c, float a)
{
    const int ca = (c >> IM_COL32_A_SHIFT) & 0xFF;
    return (c & ~IM_COL32_A_MASK) | ((ImU32)(ca * Clamp01(a) + 0.5f) << IM_COL32_A_SHIFT);
}
ImU32 Mix32(ImU32 x, ImU32 y, float t)
{
    const ImVec4 a = ImGui::ColorConvertU32ToFloat4(x), b = ImGui::ColorConvertU32ToFloat4(y);
    return ImGui::ColorConvertFloat4ToU32(ImVec4(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t));
}
ImU32 Hsv(float h, float s, float v, float a)
{
    float r, g, b;
    ImGui::ColorConvertHSVtoRGB(h - std::floor(h), s, v, r, g, b);
    return ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, Clamp01(a)));
}
float EaseOutBack(float x) { const float c1 = 1.70158f, c3 = c1 + 1; return 1 + c3 * std::pow(x - 1, 3.0f) + c1 * std::pow(x - 1, 2.0f); }
float EaseInOut(float x) { return x < 0.5f ? 4 * x * x * x : 1 - std::pow(-2 * x + 2, 3.0f) / 2; }
ImVec2 Lerp(ImVec2 a, ImVec2 b, float t) { return ImVec2(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t); }

// Rounded rectangle with a vertical (or arbitrary) colour gradient.
void GradRect(ImDrawList* dl, ImVec2 a, ImVec2 b, float rounding, ImU32 c0, ImU32 c1, float alpha,
              ImVec2 g0 = ImVec2(-1, -1), ImVec2 g1 = ImVec2(-1, -1), ImDrawFlags flags = 0)
{
    const int v0 = dl->VtxBuffer.Size;
    dl->AddRectFilled(a, b, Col(255, 255, 255, alpha), rounding, flags);
    if (g0.x < 0) { g0 = a; g1 = ImVec2(a.x, b.y); }
    ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, v0, dl->VtxBuffer.Size, g0, g1, c0 | IM_COL32_A_MASK, c1 | IM_COL32_A_MASK);
}

struct TextStyle {
    ImFont* font = nullptr;
    float size = 60;
    ImU32 top = IM_COL32_WHITE, bottom = IM_COL32_WHITE;
    bool horizontal = false;    // gradient left->right instead of top->bottom
    float shear = 0;            // italic slant
    float depth = -1;           // extrusion in px (<0 = default for the size)
    bool bevel = true;          // light top edge
    ImU32 outline = 0; float outlineW = 0;
    ImU32 shadow = 0; ImVec2 shadowOff = ImVec2(0, 0);
    ImU32 glow = 0; float glowR = 0;
};

ImVec2 TextSize(const TextStyle& s, const char* text)
{
    ImFont* f = s.font ? s.font : ImGui::GetFont();
    return f->CalcTextSizeA(s.size, FLT_MAX, 0, text);
}

// Draws text centred at `c` with gradient fill, outline, shadow, glow and shear.
void FancyText(ImDrawList* dl, ImVec2 c, const char* text, const TextStyle& s, float alpha)
{
    ImFont* f = s.font ? s.font : ImGui::GetFont();
    const ImVec2 sz = f->CalcTextSizeA(s.size, FLT_MAX, 0, text);
    const ImVec2 p(std::floor(c.x - sz.x * 0.5f), std::floor(c.y - sz.y * 0.5f));
    const int vStart = dl->VtxBuffer.Size;

    if (s.glow && s.glowR > 0)
        for (int i = 0; i < 12; ++i) {
            const float a = i * 0.5235988f;
            dl->AddText(f, s.size, ImVec2(p.x + std::cos(a) * s.glowR, p.y + std::sin(a) * s.glowR), WithAlpha(s.glow, alpha), text);
        }
    if (s.shadow)
        dl->AddText(f, s.size, ImVec2(p.x + s.shadowOff.x, p.y + s.shadowOff.y), WithAlpha(s.shadow, alpha), text);
    // Extruded 3D lettering: stacked copies stepping down-right, darkening with depth.
    const float depth = s.depth >= 0 ? s.depth : std::round(s.size * 0.06f);
    if (depth >= 1) {
        const ImU32 deep = ImGui::ColorConvertFloat4ToU32([&] {
            ImVec4 c = ImGui::ColorConvertU32ToFloat4(s.bottom);
            return ImVec4(c.x * 0.32f, c.y * 0.32f, c.z * 0.32f, 1.0f);
        }());
        const int steps = (int)std::min(depth, 10.0f);
        for (int i = steps; i >= 1; --i) {
            const float k = depth * i / steps;
            dl->AddText(f, s.size, ImVec2(p.x + k * 0.55f, p.y + k), WithAlpha(deep, alpha * (0.85f + 0.15f * (1.0f - (float)i / steps))), text);
        }
    }
    if (s.outline && s.outlineW > 0)
        for (int i = 0; i < 8; ++i) {
            const float a = i * 0.7853982f;
            dl->AddText(f, s.size, ImVec2(p.x + std::cos(a) * s.outlineW, p.y + std::sin(a) * s.outlineW), WithAlpha(s.outline, alpha), text);
        }
    if (s.bevel)   // a bright sliver peeking above the face reads as a bevelled top edge
        dl->AddText(f, s.size, ImVec2(p.x - s.size * 0.012f, p.y - s.size * 0.022f), Col(255, 255, 255, 0.55f * alpha), text);
    const int vFill = dl->VtxBuffer.Size;
    dl->AddText(f, s.size, p, Col(255, 255, 255, alpha), text);
    const ImVec2 g1 = s.horizontal ? ImVec2(p.x + sz.x, p.y) : ImVec2(p.x, p.y + sz.y);
    ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, vFill, dl->VtxBuffer.Size, p, g1, s.top | IM_COL32_A_MASK, s.bottom | IM_COL32_A_MASK);

    if (s.shear != 0) {
        const float base = p.y + sz.y;
        for (int i = vStart; i < dl->VtxBuffer.Size; ++i) {
            ImDrawVert& v = dl->VtxBuffer[i];
            v.pos.x += (base - v.pos.y) * s.shear - sz.y * s.shear * 0.5f;
        }
    }
}

void Caption(ImDrawList* dl, ImVec2 c, const char* text, float size, ImU32 col, float alpha)
{
    ImFont* f = g_fonts.ui ? g_fonts.ui : ImGui::GetFont();
    const ImVec2 sz = f->CalcTextSizeA(size, FLT_MAX, 0, text);
    dl->AddText(f, size, ImVec2(std::floor(c.x - sz.x * 0.5f), std::floor(c.y - sz.y * 0.5f)), WithAlpha(col, alpha), text);
}

// Little row of SIMD lanes with a "firing" highlight running across.
void Lanes(ImDrawList* dl, ImVec2 topRight, float s, int count, ImU32 on, ImU32 off, float time, float alpha, float laneW = 9)
{
    const float w = laneW * s, h = 16 * s, gap = 3 * s;
    const float total = count * w + (count - 1) * gap;
    const float x0 = topRight.x - total;
    const float phase = std::fmod(time * 6.0f, (float)count + 3.0f);
    for (int i = 0; i < count; ++i) {
        const ImVec2 a(x0 + i * (w + gap), topRight.y), b(a.x + w, a.y + h);
        const float lit = Clamp01(1.0f - std::fabs(phase - 1.5f - i) * 0.6f);
        dl->AddRectFilled(a, b, WithAlpha(off, alpha), 2 * s);
        dl->AddRectFilled(a, b, WithAlpha(on, alpha * (0.45f + 0.55f * lit)), 2 * s);
    }
}

unsigned Hash(unsigned x) { x ^= x >> 16; x *= 0x7feb352d; x ^= x >> 15; x *= 0x846ca68b; x ^= x >> 16; return x; }

void Shine(ImDrawList* dl, ImVec2 a, ImVec2 b, float s, float shine, float alpha)
{
    if (shine < 0 || shine > 1) return;
    const float h = b.y - a.y;
    const float x = a.x - h + (b.x - a.x + 2 * h) * shine;
    dl->PushClipRect(a, b, true);
    const float w1 = 46 * s, w2 = 14 * s;
    dl->AddQuadFilled(ImVec2(x, a.y), ImVec2(x + w1, a.y), ImVec2(x + w1 - h * 0.5f, b.y), ImVec2(x - h * 0.5f, b.y), Col(255, 255, 255, 0.18f * alpha));
    dl->AddQuadFilled(ImVec2(x + 16 * s, a.y), ImVec2(x + 16 * s + w2, a.y), ImVec2(x + 16 * s + w2 - h * 0.5f, b.y), ImVec2(x + 16 * s - h * 0.5f, b.y), Col(255, 255, 255, 0.35f * alpha));
    dl->PopClipRect();
}

} // namespace

void DrawBadge(ImDrawList* dl, Tier t, ImVec2 c, float s, float A, float shine, float time)
{
    if (s <= 1e-4f || A <= 1e-4f) return;
    const ImVec2 a(c.x - kBadgeW * s * 0.5f, c.y - kBadgeH * s * 0.5f);
    const ImVec2 b(c.x + kBadgeW * s * 0.5f, c.y + kBadgeH * s * 0.5f);
    const float W = b.x - a.x, H = b.y - a.y;
    const ImVec2 textC(c.x, c.y - 10 * s);
    const float capY = b.y - 22 * s;
    const ImVec2 lanesAt(b.x - 16 * s, a.y + 14 * s);
    TextStyle ts;
    ts.font = g_fonts.heavy;

    // Drop shadow under every badge
    dl->AddRectFilled(ImVec2(a.x + 6 * s, a.y + 8 * s), ImVec2(b.x + 6 * s, b.y + 8 * s), Col(0, 0, 0, 0.35f * A), 14 * s);

    switch (t) {
    case Tier::Scalar: {
        GradRect(dl, a, b, 12 * s, Col(64, 66, 70), Col(26, 27, 30), A);
        dl->AddRect(a, b, Col(110, 112, 118, A), 12 * s, 0, 1.5f * s);
        Caption(dl, ImVec2(c.x, a.y + 24 * s), "x86-64", 18 * s, Col(150, 154, 160), A);
        ts.size = 58 * s; ts.top = Col(255, 255, 255); ts.bottom = Col(150, 152, 158);
        ts.shadow = Col(0, 0, 0, 0.6f); ts.shadowOff = ImVec2(2 * s, 3 * s);
        FancyText(dl, ImVec2(c.x, c.y + 2 * s), "SCALAR", ts, A);
        Caption(dl, ImVec2(c.x, capY), "ONE LANE  \xC2\xB7  FP64  \xC2\xB7  THE BASELINE", 15 * s, Col(170, 172, 178), A);
        Lanes(dl, lanesAt, s, 1, Col(200, 200, 205), Col(60, 60, 64), time, A);
    } break;

    case Tier::MMX: {
        GradRect(dl, a, b, 10 * s, Col(104, 30, 150), Col(36, 8, 66), A);
        // pixel-grid "multimedia" motif
        dl->PushClipRect(a, b, true);
        const float cell = 12 * s;
        for (int gy = 0; gy * cell < H; ++gy)
            for (int gx = 0; gx * cell < W; ++gx) {
                const unsigned hsh = Hash(gx * 73856093u ^ gy * 19349663u);
                if ((hsh & 7) > 1) continue;
                const float tw = 0.5f + 0.5f * std::sin(time * 2.0f + (hsh & 255) * 0.1f);
                const ImVec2 p0(a.x + gx * cell + 1, a.y + gy * cell + 1);
                dl->AddRectFilled(p0, ImVec2(p0.x + cell - 2, p0.y + cell - 2), Hsv(0.75f + (hsh & 63) / 400.0f, 0.6f, 1.0f, 0.10f * A * tw));
            }
        dl->PopClipRect();
        dl->AddRect(a, b, Col(212, 160, 23, A), 10 * s, 0, 5 * s);
        dl->AddRect(ImVec2(a.x + 4 * s, a.y + 4 * s), ImVec2(b.x - 4 * s, b.y - 4 * s), Col(255, 236, 150, 0.8f * A), 7 * s, 0, 1.2f * s);
        ts.font = g_fonts.impact ? g_fonts.impact : g_fonts.heavy;
        ts.size = 96 * s; ts.top = Col(255, 248, 196); ts.bottom = Col(214, 150, 20);
        ts.shear = 0.22f; ts.outline = Col(40, 6, 70); ts.outlineW = 3 * s;
        ts.shadow = Col(0, 0, 0, 0.6f); ts.shadowOff = ImVec2(4 * s, 5 * s);
        FancyText(dl, ImVec2(c.x, textC.y - 2 * s), "MMX", ts, A);
        Caption(dl, ImVec2(c.x, capY), "64-BIT INTEGER SIMD  \xC2\xB7  1997", 15 * s, Col(240, 222, 255), A);
        Lanes(dl, lanesAt, s, 4, Col(255, 214, 90), Col(70, 30, 90), time, A, 6);
    } break;

    case Tier::AMD3DNow: {
        GradRect(dl, a, b, 8 * s, Col(6, 10, 6), Col(10, 34, 12), A);
        dl->PushClipRect(a, b, true);
        for (int i = 0; i < 9; ++i) {            // speed streaks
            const float y = a.y + (18 + i * 14) * s;
            const float len = (60 + (Hash(i * 977u) % 120)) * s;
            const float x = a.x + std::fmod(time * 220.0f * s + i * 53.0f * s, W * 0.6f) - 40 * s;
            const int v0 = dl->VtxBuffer.Size;
            dl->AddRectFilled(ImVec2(x, y), ImVec2(x + len, y + 2.5f * s), Col(255, 255, 255, 0.5f * A));
            ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, v0, dl->VtxBuffer.Size, ImVec2(x, y), ImVec2(x + len, y), Col(10, 34, 12), Col(140, 255, 90));
        }
        dl->PopClipRect();
        dl->AddRect(a, b, Col(90, 220, 70, 0.9f * A), 8 * s, 0, 2 * s);
        ts.size = 70 * s; ts.top = Col(200, 255, 120); ts.bottom = Col(40, 190, 50);
        ts.shear = 0.32f; ts.outline = Col(0, 0, 0); ts.outlineW = 3 * s;
        ts.glow = Col(90, 255, 70, 0.10f); ts.glowR = 7 * s;
        FancyText(dl, ImVec2(c.x + 10 * s, textC.y), "3DNow!", ts, A);
        Caption(dl, ImVec2(c.x, capY), "AMD  \xC2\xB7  2 x FP32 IN MMX REGISTERS  \xC2\xB7  1998", 15 * s, Col(170, 255, 150), A);
        Lanes(dl, lanesAt, s, 2, Col(120, 255, 90), Col(20, 50, 20), time, A);
    } break;

    case Tier::SSE: {
        // Chrome: bright sky over a dark horizon line, reflected
        const ImVec2 mid(b.x, c.y + 4 * s);
        GradRect(dl, a, ImVec2(b.x, mid.y), 12 * s, Col(250, 252, 255), Col(140, 150, 162), A,
                 ImVec2(-1, -1), ImVec2(-1, -1), ImDrawFlags_RoundCornersTop);
        GradRect(dl, ImVec2(a.x, mid.y), b, 12 * s, Col(70, 80, 92), Col(214, 220, 228), A,
                 ImVec2(-1, -1), ImVec2(-1, -1), ImDrawFlags_RoundCornersBottom);
        dl->AddRect(a, b, Col(40, 50, 64, A), 12 * s, 0, 3 * s);
        dl->AddRect(ImVec2(a.x + 3 * s, a.y + 3 * s), ImVec2(b.x - 3 * s, b.y - 3 * s), Col(255, 255, 255, 0.7f * A), 10 * s, 0, 1.2f * s);
        ts.size = 84 * s; ts.top = Col(30, 50, 110); ts.bottom = Col(10, 20, 54);
        ts.outline = Col(255, 255, 255, 0.9f); ts.outlineW = 2.5f * s;
        ts.shadow = Col(0, 0, 0, 0.35f); ts.shadowOff = ImVec2(3 * s, 4 * s);
        FancyText(dl, textC, "SSE", ts, A);
        Caption(dl, ImVec2(c.x, capY), "STREAMING SIMD EXTENSIONS  \xC2\xB7  4 x FP32  \xC2\xB7  1999", 14 * s, Col(20, 30, 60), A);
        Lanes(dl, lanesAt, s, 4, Col(30, 60, 140), Col(150, 160, 170), time, A);
    } break;

    case Tier::SSE2: {
        const float r = H * 0.5f;
        GradRect(dl, a, b, r, Col(40, 110, 240), Col(4, 30, 100), A);
        // Glossy top highlight
        const ImVec2 ga(a.x + 10 * s, a.y + 5 * s), gb(b.x - 10 * s, c.y - 4 * s);
        const int v0 = dl->VtxBuffer.Size;
        dl->AddRectFilled(ga, gb, Col(255, 255, 255, A), r * 0.8f);
        for (int i = v0; i < dl->VtxBuffer.Size; ++i) {   // fade alpha top->bottom
            ImDrawVert& v = dl->VtxBuffer[i];
            const float k = Clamp01((v.pos.y - ga.y) / (gb.y - ga.y));
            v.col = WithAlpha(v.col, 0.55f * (1 - k) + 0.04f);
        }
        dl->AddRect(a, b, Col(150, 200, 255, 0.8f * A), r, 0, 2 * s);
        ts.size = 80 * s; ts.top = Col(255, 255, 255); ts.bottom = Col(190, 220, 255);
        ts.glow = Col(110, 190, 255, 0.10f); ts.glowR = 6 * s;
        ts.shadow = Col(0, 10, 50, 0.6f); ts.shadowOff = ImVec2(2 * s, 4 * s);
        FancyText(dl, textC, "SSE2", ts, A);
        Caption(dl, ImVec2(c.x, capY), "DOUBLE PRECISION SIMD  \xC2\xB7  2 x FP64  \xC2\xB7  2000", 14 * s, Col(210, 230, 255), A);
        Lanes(dl, ImVec2(lanesAt.x - 34 * s, lanesAt.y + 6 * s), s, 2, Col(170, 220, 255), Col(10, 40, 110), time, A, 16);
    } break;

    case Tier::AVX:
    case Tier::AVX2: {
        const bool two = t == Tier::AVX2;
        const ImU32 accent = two ? Col(255, 138, 31) : Col(41, 211, 255);
        GradRect(dl, a, b, 10 * s, Col(84, 90, 98), Col(38, 42, 48), A);
        dl->PushClipRect(a, b, true);                    // brushed metal
        for (int i = 0; i * 2 * s < H; ++i) {
            const float y = a.y + i * 2 * s;
            const float k = (Hash(i * 2654435761u) & 255) / 255.0f;
            dl->AddLine(ImVec2(a.x, y), ImVec2(b.x, y), Col(255, 255, 255, (0.015f + 0.05f * k) * A), 1.0f);
        }
        dl->PopClipRect();
        dl->AddRect(ImVec2(a.x - 3 * s, a.y - 3 * s), ImVec2(b.x + 3 * s, b.y + 3 * s), WithAlpha(accent, 0.25f * A), 13 * s, 0, 5 * s);
        dl->AddRect(a, b, WithAlpha(accent, A), 10 * s, 0, 2 * s);
        ts.size = 88 * s; ts.top = Col(255, 255, 255);
        ts.bottom = two ? Col(255, 190, 120) : Col(150, 236, 255);
        ts.shadow = Col(0, 0, 0, 0.7f); ts.shadowOff = ImVec2(3 * s, 4 * s);
        if (two) {
            FancyText(dl, ImVec2(textC.x - 40 * s, textC.y), "AVX2", ts, A);
            const ImVec2 ta(b.x - 118 * s, c.y - 30 * s), tb(b.x - 26 * s, c.y + 4 * s);
            GradRect(dl, ta, tb, 6 * s, Col(255, 170, 60), Col(210, 90, 10), A);
            TextStyle t2; t2.depth = 0; t2.bevel = false; t2.font = g_fonts.heavy; t2.size = 24 * s; t2.top = t2.bottom = Col(40, 16, 0);
            FancyText(dl, ImVec2((ta.x + tb.x) * 0.5f, (ta.y + tb.y) * 0.5f), "FMA3", t2, A);
            Caption(dl, ImVec2(c.x, capY), "FUSED MULTIPLY-ADD  \xC2\xB7  256-BIT INTEGER  \xC2\xB7  2013", 14 * s, Col(255, 214, 170), A);
        } else {
            FancyText(dl, textC, "AVX", ts, A);
            Caption(dl, ImVec2(c.x, capY), "ADVANCED VECTOR EXTENSIONS  \xC2\xB7  256-BIT  \xC2\xB7  2011", 14 * s, Col(190, 240, 255), A);
        }
        Lanes(dl, lanesAt, s, 4, accent, Col(30, 34, 40), time, A, 12);
    } break;

    case Tier::AVX512:
    case Tier::AVX512VL:
    case Tier::AVX512FP16: {
        const bool vl = t == Tier::AVX512VL;
        const bool fp16 = t == Tier::AVX512FP16;
        GradRect(dl, a, b, 12 * s, vl ? Col(8, 16, 28) : Col(12, 10, 24), vl ? Col(12, 30, 52) : Col(30, 14, 52), A);
        dl->PushClipRect(a, b, true);                    // faint hex lattice
        const float hr = 14 * s;
        for (int gy = -1; gy * hr * 1.5f < H + hr; ++gy)
            for (int gx = -1; gx * hr * 1.732f < W + hr; ++gx) {
                const ImVec2 hc(a.x + gx * hr * 1.732f + ((gy & 1) ? hr * 0.866f : 0), a.y + gy * hr * 1.5f);
                const float k = 0.5f + 0.5f * std::sin(time * 1.5f + gx * 0.4f + gy * 0.7f);
                dl->AddNgon(hc, hr * 0.92f, Hsv(time * 0.08f + gx * 0.02f, 0.7f, 1.0f, 0.07f * A * k), 6, 1.0f);
            }
        dl->PopClipRect();
        // Animated rainbow frame
        const int v0 = dl->VtxBuffer.Size;
        dl->AddRect(a, b, Col(255, 255, 255, A), 12 * s, 0, 3.5f * s);
        ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, v0, dl->VtxBuffer.Size, a, b,
            Hsv(time * 0.15f, 0.85f, 1, 1), Hsv(time * 0.15f + 0.5f, 0.85f, 1, 1));
        ts.size = 72 * s; ts.horizontal = true;
        ts.top = Hsv(time * 0.15f + 0.05f, 0.55f, 1, 1); ts.bottom = Hsv(time * 0.15f + 0.45f, 0.55f, 1, 1);
        ts.outline = Col(0, 0, 0); ts.outlineW = 2.5f * s;
        ts.glow = Hsv(time * 0.15f + 0.25f, 0.8f, 1, 0.08f); ts.glowR = 8 * s;
        if (vl) {
            ts.size = 62 * s;
            FancyText(dl, ImVec2(textC.x - 30 * s, textC.y), "AVX-512", ts, A);
            const ImVec2 ta(b.x - 92 * s, c.y - 30 * s), tb(b.x - 22 * s, c.y + 4 * s);
            dl->AddRectFilled(ta, tb, Hsv(time * 0.15f + 0.5f, 0.6f, 1, A), 6 * s);
            TextStyle t2; t2.depth = 0; t2.bevel = false; t2.font = g_fonts.heavy; t2.size = 24 * s; t2.top = t2.bottom = Col(10, 10, 30);
            FancyText(dl, ImVec2((ta.x + tb.x) * 0.5f, (ta.y + tb.y) * 0.5f), "/256", t2, A);
            Caption(dl, ImVec2(c.x, capY), "AVX-512VL  \xC2\xB7  OPMASKS ON YMM  \xC2\xB7  NO ZMM DOWNCLOCK", 14 * s, Col(200, 220, 255), A);
            Lanes(dl, lanesAt, s, 4, Hsv(time * 0.15f + 0.6f, 0.6f, 1, 1), Col(30, 40, 60), time, A, 7);
        } else if (fp16) {
            ts.size = 58 * s;
            FancyText(dl, ImVec2(textC.x - 42 * s, textC.y), "AVX-512", ts, A);
            const ImVec2 ta(b.x - 108 * s, c.y - 30 * s), tb(b.x - 22 * s, c.y + 4 * s);
            dl->AddRectFilled(ta, tb, Hsv(time * 0.15f + 0.5f, 0.6f, 1, A), 6 * s);
            TextStyle t2; t2.depth = 0; t2.bevel = false; t2.font = g_fonts.heavy; t2.size = 24 * s; t2.top = t2.bottom = Col(10, 10, 30);
            FancyText(dl, ImVec2((ta.x + tb.x) * 0.5f, (ta.y + tb.y) * 0.5f), "FP16", t2, A);
            Caption(dl, ImVec2(c.x, capY), "512-BIT ZMM  \xC2\xB7  32 x FP16 LANES  \xC2\xB7  2023", 14 * s, Col(230, 210, 255), A);
            Lanes(dl, lanesAt, s, 16, Hsv(time * 0.15f + 0.6f, 0.6f, 1, 1), Col(40, 30, 60), time, A, 3);
        } else {
            FancyText(dl, textC, "AVX-512", ts, A);
            Caption(dl, ImVec2(c.x, capY), "512-BIT ZMM  \xC2\xB7  32 REGISTERS  \xC2\xB7  OPMASKS  \xC2\xB7  2016", 14 * s, Col(220, 200, 255), A);
            Lanes(dl, lanesAt, s, 8, Hsv(time * 0.15f + 0.6f, 0.6f, 1, 1), Col(40, 30, 60), time, A, 7);
        }
    } break;

    case Tier::AVX10_1:
    case Tier::AVX10_2: {
        const bool two = t == Tier::AVX10_2;
        const ImU32 c0 = two ? Col(255, 196, 40) : Col(140, 70, 255);
        const ImU32 c1 = two ? Col(255, 40, 140) : Col(20, 220, 255);
        GradRect(dl, a, b, 6 * s, Col(10, 10, 16), Col(4, 4, 8), A);
        dl->PushClipRect(a, b, true);                    // slanted accent stripes
        for (int i = 0; i < 4; ++i) {
            const float x = a.x + (14 + i * 22) * s, w = (10 - i * 2) * s;
            const int v0 = dl->VtxBuffer.Size;
            dl->AddQuadFilled(ImVec2(x + 40 * s, a.y), ImVec2(x + 40 * s + w, a.y), ImVec2(x + w, b.y), ImVec2(x, b.y), Col(255, 255, 255, (0.9f - i * 0.2f) * A));
            ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, v0, dl->VtxBuffer.Size, a, ImVec2(a.x, b.y), c0, c1);
        }
        dl->PopClipRect();
        const int v1 = dl->VtxBuffer.Size;
        dl->AddRect(a, b, Col(255, 255, 255, A), 6 * s, 0, 1.5f * s);
        ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, v1, dl->VtxBuffer.Size, a, b, c0, c1);
        ts.size = 74 * s; ts.top = Col(255, 255, 255); ts.bottom = Col(200, 200, 214);
        const ImVec2 mainSz = TextSize(ts, "AVX10");
        TextStyle vs = ts; vs.top = c0; vs.bottom = c1;
        const ImVec2 verSz = TextSize(vs, two ? ".2" : ".1");
        const float startX = c.x + 22 * s - (mainSz.x + verSz.x) * 0.5f;
        FancyText(dl, ImVec2(startX + mainSz.x * 0.5f, textC.y), "AVX10", ts, A);
        FancyText(dl, ImVec2(startX + mainSz.x + verSz.x * 0.5f, textC.y), two ? ".2" : ".1", vs, A);
        const int v2 = dl->VtxBuffer.Size;           // underline
        dl->AddRectFilled(ImVec2(startX, textC.y + 38 * s), ImVec2(startX + mainSz.x + verSz.x, textC.y + 41 * s), Col(255, 255, 255, A));
        ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, v2, dl->VtxBuffer.Size, ImVec2(startX, 0), ImVec2(startX + mainSz.x + verSz.x, 0), c0, c1);
        Caption(dl, ImVec2(c.x + 22 * s, capY), two ? "CONVERGED VECTOR ISA  \xC2\xB7  SATURATING CONVERTS  \xC2\xB7  2026"
                                                    : "CONVERGED VECTOR ISA  \xC2\xB7  512-BIT  \xC2\xB7  2024", 14 * s, Col(200, 200, 220), A);
        Lanes(dl, lanesAt, s, 8, c1, Col(30, 30, 40), time, A, 7);
    } break;

    case Tier::Perturb: {
        const ImU32 accent = Col(48, 228, 216);
        GradRect(dl, a, b, 10 * s, Col(6, 26, 36), Col(2, 10, 16), A);
        dl->PushClipRect(a, b, true);
        const ImVec2 oc(a.x + 48 * s, c.y - 6 * s);
        for (int k = 1; k <= 4; ++k) {
            const float r = (10.0f * k + std::fmod(time * 8.0f, 10.0f)) * s;
            dl->AddCircle(oc, r, WithAlpha(accent, (0.32f - 0.06f * k) * A), 32, 1.3f * s);
        }
        dl->PopClipRect();
        dl->AddRect(a, b, WithAlpha(accent, A), 10 * s, 0, 2.0f * s);
        ts.size = 64 * s; ts.top = Col(230, 255, 255); ts.bottom = accent;
        ts.shadow = Col(0, 0, 0, 0.7f); ts.shadowOff = ImVec2(3 * s, 4 * s);
        FancyText(dl, ImVec2(textC.x - 24 * s, textC.y), "PERTURB", ts, A);
        const ImVec2 ta(b.x - 98 * s, c.y - 30 * s), tb(b.x - 20 * s, c.y + 4 * s);
        GradRect(dl, ta, tb, 6 * s, Col(100, 240, 255), Col(20, 170, 180), A);
        TextStyle t2; t2.depth = 0; t2.bevel = false; t2.font = g_fonts.heavy; t2.size = 24 * s; t2.top = t2.bottom = Col(2, 20, 26);
        FancyText(dl, ImVec2((ta.x + tb.x) * 0.5f, (ta.y + tb.y) * 0.5f), "256", t2, A);
        Caption(dl, ImVec2(c.x, capY), "256-BIT REF ORBIT  \xC2\xB7  ZHUORAN REBASE  \xC2\xB7  1e-75", 14 * s, Col(180, 248, 250), A);
        Lanes(dl, lanesAt, s, 4, accent, Col(8, 36, 44), time, A, 10);
    } break;

    case Tier::SSE3: {
        // Late chrome with a cool cyan cast, and a complex-plane motif
        const ImVec2 mid(b.x, c.y + 4 * s);
        GradRect(dl, a, ImVec2(b.x, mid.y), 12 * s, Col(236, 250, 255), Col(120, 160, 182), A,
                 ImVec2(-1, -1), ImVec2(-1, -1), ImDrawFlags_RoundCornersTop);
        GradRect(dl, ImVec2(a.x, mid.y), b, 12 * s, Col(50, 84, 104), Col(196, 226, 238), A,
                 ImVec2(-1, -1), ImVec2(-1, -1), ImDrawFlags_RoundCornersBottom);
        const ImVec2 o(a.x + 44 * s, c.y - 6 * s);       // little Argand diagram
        dl->AddLine(ImVec2(o.x - 26 * s, o.y), ImVec2(o.x + 26 * s, o.y), Col(20, 50, 80, 0.7f * A), 1.5f * s);
        dl->AddLine(ImVec2(o.x, o.y - 26 * s), ImVec2(o.x, o.y + 26 * s), Col(20, 50, 80, 0.7f * A), 1.5f * s);
        const float ang = time * 1.3f;
        dl->AddLine(o, ImVec2(o.x + std::cos(ang) * 20 * s, o.y - std::sin(ang) * 20 * s), Col(0, 140, 200, A), 2.5f * s);
        dl->AddCircle(o, 20 * s, Col(0, 120, 180, 0.6f * A), 32, 1.2f * s);
        dl->AddRect(a, b, Col(20, 60, 90, A), 12 * s, 0, 3 * s);
        ts.size = 80 * s; ts.top = Col(10, 70, 120); ts.bottom = Col(4, 30, 60);
        ts.outline = Col(255, 255, 255, 0.9f); ts.outlineW = 2.5f * s;
        ts.shadow = Col(0, 0, 0, 0.3f); ts.shadowOff = ImVec2(3 * s, 4 * s);
        FancyText(dl, ImVec2(textC.x + 24 * s, textC.y), "SSE3", ts, A);
        Caption(dl, ImVec2(c.x, capY), "ADDSUBPD + HADDPD  \xC2\xB7  COMPLEX MATHS  \xC2\xB7  2004", 14 * s, Col(10, 40, 70), A);
    } break;

    case Tier::SSE41: {
        // Mid-2000s glossy "aqua" capsule in deep teal
        const float r = H * 0.5f;
        GradRect(dl, a, b, r, Col(20, 170, 170), Col(2, 50, 60), A);
        const ImVec2 ga(a.x + 12 * s, a.y + 5 * s), gb(b.x - 12 * s, c.y - 6 * s);
        const int v0 = dl->VtxBuffer.Size;
        dl->AddRectFilled(ga, gb, Col(255, 255, 255, A), r * 0.8f);
        for (int i = v0; i < dl->VtxBuffer.Size; ++i) {
            ImDrawVert& v = dl->VtxBuffer[i];
            v.col = WithAlpha(v.col, 0.5f * (1 - Clamp01((v.pos.y - ga.y) / (gb.y - ga.y))) + 0.03f);
        }
        dl->AddRect(a, b, Col(140, 255, 240, 0.8f * A), r, 0, 2 * s);
        ts.size = 76 * s; ts.top = Col(255, 255, 255); ts.bottom = Col(180, 255, 240);
        ts.glow = Col(80, 255, 220, 0.08f); ts.glowR = 6 * s;
        ts.shadow = Col(0, 30, 30, 0.6f); ts.shadowOff = ImVec2(2 * s, 4 * s);
        FancyText(dl, textC, "SSE4.1", ts, A);
        Caption(dl, ImVec2(c.x, capY), "BLENDVPD  \xC2\xB7  PTEST  \xC2\xB7  DPPS  \xC2\xB7  2007", 14 * s, Col(200, 255, 245), A);
        Lanes(dl, ImVec2(lanesAt.x - 34 * s, lanesAt.y + 6 * s), s, 2, Col(160, 255, 235), Col(0, 60, 60), time, A, 16);
    } break;

    case Tier::FMA4: {
        // Heavy-industry: dark red steel with hazard stripes
        GradRect(dl, a, b, 6 * s, Col(70, 12, 12), Col(24, 4, 4), A);
        dl->PushClipRect(a, ImVec2(b.x, a.y + 16 * s), true);
        for (float x = a.x - 20 * s; x < b.x; x += 28 * s)
            dl->AddQuadFilled(ImVec2(x, a.y + 16 * s), ImVec2(x + 14 * s, a.y + 16 * s), ImVec2(x + 30 * s, a.y), ImVec2(x + 16 * s, a.y), Col(255, 190, 0, 0.85f * A));
        dl->PopClipRect();
        for (int i = 0; i < 4; ++i) {                    // rivets
            const ImVec2 rv((i & 1) ? b.x - 14 * s : a.x + 14 * s, (i & 2) ? b.y - 12 * s : a.y + 28 * s);
            dl->AddCircleFilled(rv, 4 * s, Col(150, 140, 130, A));
            dl->AddCircleFilled(ImVec2(rv.x - 1 * s, rv.y - 1 * s), 1.8f * s, Col(230, 220, 210, A));
        }
        dl->AddRect(a, b, Col(255, 90, 40, A), 6 * s, 0, 2.5f * s);
        ts.font = g_fonts.impact ? g_fonts.impact : g_fonts.heavy;
        ts.size = 92 * s; ts.top = Col(255, 240, 220); ts.bottom = Col(255, 110, 40);
        ts.shear = 0.12f; ts.outline = Col(20, 0, 0); ts.outlineW = 3 * s;
        ts.shadow = Col(0, 0, 0, 0.7f); ts.shadowOff = ImVec2(4 * s, 5 * s);
        FancyText(dl, ImVec2(textC.x, textC.y + 6 * s), "FMA4", ts, A);
        Caption(dl, ImVec2(c.x, capY), "AMD  \xC2\xB7  FOUR-OPERAND FMA  \xC2\xB7  BULLDOZER ERA  \xC2\xB7  2011", 14 * s, Col(255, 200, 170), A);
        Lanes(dl, lanesAt, s, 4, Col(255, 140, 40), Col(50, 10, 10), time, A, 12);
    } break;

    case Tier::D3D9FP32:  case Tier::D3D10FP32:
    case Tier::D3D11FP32: case Tier::D3D11FP64:
    case Tier::D3D12FP32: case Tier::D3D12FP64:
    case Tier::OpenGLFP32: case Tier::OpenGLFP64:
    case Tier::OpenCLFP32: case Tier::OpenCLFP64:
    case Tier::VulkanFP32: case Tier::VulkanFP64: case Tier::VulkanFP16:
    case Tier::HipFP32:   case Tier::HipFP64:
    case Tier::CudaFP16:  case Tier::CudaBF16: case Tier::CudaFP8: case Tier::CudaFP6: case Tier::CudaFP4:
    case Tier::CudaFP32:  case Tier::CudaFP64: {
        const GpuApi api = TierGpuApi(t);
        ImU32 accent, bg0, bg1, txtTop, txtBot;
        const char* label; const char* caption;
        float cellSize = 7, gap = 2;
        static const char* kPrecTags[] = { "FP64", "FP32", "FP16", "BF16", "FP8", "FP6", "FP4" };
        const int precIdx = TierGpuPrecision(t);
        const char* tag = (precIdx >= 0 && precIdx < (int)(sizeof(kPrecTags) / sizeof(kPrecTags[0]))) ? kPrecTags[precIdx] : "GPU";
        if (api == GpuApi::D3D9) {
            accent = Col(255, 120, 200); bg0 = Col(34, 8, 30); bg1 = Col(12, 2, 10);
            txtTop = Col(255, 235, 250); txtBot = Col(255, 120, 200);
            label = "D3D9"; caption = "PIXEL SHADER 3.0  \xC2\xB7  FULL-SCREEN QUAD  \xC2\xB7  2002"; tag = "PS3";
            cellSize = 16; gap = 1;   // big chunky "pixels"
        } else if (api == GpuApi::D3D10) {
            accent = Col(255, 170, 60); bg0 = Col(36, 20, 6); bg1 = Col(14, 7, 2);
            txtTop = Col(255, 245, 225); txtBot = Col(255, 170, 60);
            label = "D3D10"; caption = "UNIFIED SHADERS  \xC2\xB7  PIXEL SHADER 4.0  \xC2\xB7  2006"; tag = "PS4";
            cellSize = 12; gap = 2;
        } else if (api == GpuApi::OpenGL) {
            accent = Col(90, 160, 255); bg0 = Col(8, 18, 40); bg1 = Col(3, 7, 18);
            txtTop = Col(230, 240, 255); txtBot = Col(90, 160, 255);
            label = "OpenGL"; caption = "GLSL 4.3 COMPUTE  \xC2\xB7  DRIVER-COMPILED";
        } else if (api == GpuApi::OpenCL) {
            accent = Col(255, 90, 90); bg0 = Col(38, 8, 8); bg1 = Col(14, 3, 3);
            txtTop = Col(255, 235, 235); txtBot = Col(255, 90, 90);
            label = "OpenCL"; caption = "OPENCL C  \xC2\xB7  RUNTIME BUILD  \xC2\xB7  ANY VENDOR";
            cellSize = 10; gap = 3;
        } else if (api == GpuApi::Vulkan) {
            accent = Col(230, 40, 60); bg0 = Col(30, 6, 10); bg1 = Col(10, 2, 4);
            txtTop = Col(255, 230, 235); txtBot = Col(230, 60, 80);
            label = "Vulkan"; caption = "HAND-ASSEMBLED SPIR-V  \xC2\xB7  NO SDK";
            cellSize = 8; gap = 2;
        } else if (api == GpuApi::Hip) {
            accent = Col(255, 80, 40); bg0 = Col(34, 10, 4); bg1 = Col(12, 3, 1);
            txtTop = Col(255, 236, 225); txtBot = Col(255, 100, 50);
            label = "HIP"; caption = "AMD ROCm  \xC2\xB7  hipRTC  \xC2\xB7  MANTLE'S HEIRS";
            cellSize = 11; gap = 3;
        } else if (api == GpuApi::D3D11) {
            accent = Col(32, 224, 160); bg0 = Col(4, 26, 20); bg1 = Col(2, 12, 9);
            txtTop = Col(220, 255, 240); txtBot = Col(40, 220, 150);
            label = "D3D11"; caption = "DIRECT3D 11 COMPUTE  \xC2\xB7  ONE THREAD PER PIXEL";
        } else if (api == GpuApi::D3D12) {
            accent = Col(150, 120, 255); bg0 = Col(16, 10, 40); bg1 = Col(6, 4, 18);
            txtTop = Col(240, 236, 255); txtBot = Col(150, 120, 255);
            label = "D3D12"; caption = "COMMAND LISTS  \xC2\xB7  ROOT SIGNATURES  \xC2\xB7  FENCES";
            cellSize = 9; gap = 3;
        } else {
            accent = Col(170, 230, 40); bg0 = Col(22, 24, 18); bg1 = Col(8, 9, 6);
            txtTop = Col(246, 255, 220); txtBot = Col(170, 230, 40);
            label = "CUDA"; caption = "HAND-WRITTEN PTX  \xC2\xB7  DRIVER JIT  \xC2\xB7  NO TOOLKIT";
            cellSize = 13; gap = 4;   // chunkier "streaming multiprocessor" blocks
        }
        GradRect(dl, a, b, 10 * s, bg0, bg1, A);
        dl->PushClipRect(a, b, true);                    // a sea of tiny threads
        const float cell = cellSize * s;
        for (int gy = 0; gy * cell < H; ++gy)
            for (int gx = 0; gx * cell < W; ++gx) {
                const unsigned hsh = Hash(gx * 92837111u ^ gy * 689287499u ^ (unsigned)api * 7919u);
                const float k = 0.5f + 0.5f * std::sin(time * (3.0f + (hsh & 7)) + (hsh >> 8 & 255) * 0.05f);
                const ImVec2 p0(a.x + gx * cell + gap * 0.5f * s, a.y + gy * cell + gap * 0.5f * s);
                const ImVec2 p1(p0.x + cell - gap * s, p0.y + cell - gap * s);
                dl->PrimReserve(6, 4);
                dl->PrimRect(p0, p1, WithAlpha(accent, (0.03f + 0.10f * k * k) * A));
            }
        dl->PopClipRect();
        dl->AddRect(a, b, WithAlpha(accent, A), 10 * s, 0, 2 * s);
        ts.top = txtTop; ts.bottom = txtBot; ts.outline = Col(0, 0, 0, 0.8f); ts.outlineW = 3 * s;
        ts.size = 80 * s;
        const float maxW = W - 150 * s;
        const float tw = TextSize(ts, label).x;
        if (tw > maxW) ts.size *= maxW / tw;
        FancyText(dl, ImVec2(a.x + 18 * s + std::min(tw, maxW) * 0.5f, textC.y), label, ts, A);
        const ImVec2 ta(b.x - 122 * s, c.y - 32 * s), tb(b.x - 22 * s, c.y + 6 * s);
        dl->AddRectFilled(ta, tb, WithAlpha(accent, A), 6 * s);
        TextStyle t2; t2.depth = 0; t2.bevel = false; t2.font = g_fonts.heavy; t2.size = 26 * s; t2.top = t2.bottom = bg1;
        FancyText(dl, ImVec2((ta.x + tb.x) * 0.5f, (ta.y + tb.y) * 0.5f), tag, t2, A);
        Caption(dl, ImVec2(c.x, capY), caption, 14 * s, WithAlpha(txtTop, 0.85f), A);
    } break;

    default: break;
    }

    Shine(dl, a, b, s, shine, A);
}


// ===========================================================================
// Accent colours
// ===========================================================================
ImU32 TierAccent(Tier t)
{
    switch (t) {
    case Tier::Scalar:    return IM_COL32(170, 174, 184, 255);
    case Tier::MMX:       return IM_COL32(176, 92, 255, 255);
    case Tier::AMD3DNow:  return IM_COL32(110, 240, 80, 255);
    case Tier::SSE:       return IM_COL32(120, 160, 230, 255);
    case Tier::SSE2:      return IM_COL32(40, 120, 255, 255);
    case Tier::SSE3:      return IM_COL32(40, 190, 230, 255);
    case Tier::SSE41:     return IM_COL32(20, 210, 190, 255);
    case Tier::AVX:       return IM_COL32(41, 211, 255, 255);
    case Tier::FMA4:      return IM_COL32(255, 90, 40, 255);
    case Tier::AVX2:      return IM_COL32(255, 138, 31, 255);
    case Tier::AVX512VL:  return IM_COL32(120, 170, 255, 255);
    case Tier::AVX512:    return IM_COL32(236, 72, 200, 255);
    case Tier::AVX512FP16: return IM_COL32(255, 110, 220, 255);
    case Tier::AVX10_1:   return IM_COL32(120, 90, 255, 255);
    case Tier::AVX10_2:   return IM_COL32(255, 196, 40, 255);
    case Tier::Perturb:   return IM_COL32(48, 228, 216, 255);
    case Tier::D3D9FP32:  return IM_COL32(255, 120, 200, 255);
    case Tier::D3D10FP32: return IM_COL32(255, 170, 60, 255);
    case Tier::OpenGLFP32: case Tier::OpenGLFP64: return IM_COL32(90, 160, 255, 255);
    case Tier::OpenCLFP32: case Tier::OpenCLFP64: return IM_COL32(255, 90, 90, 255);
    case Tier::VulkanFP32: case Tier::VulkanFP64: case Tier::VulkanFP16: return IM_COL32(230, 50, 70, 255);
    case Tier::HipFP32:   case Tier::HipFP64:   return IM_COL32(255, 100, 50, 255);
    case Tier::D3D11FP32: case Tier::D3D11FP64: return IM_COL32(32, 224, 160, 255);
    case Tier::D3D12FP32: case Tier::D3D12FP64: return IM_COL32(150, 120, 255, 255);
    case Tier::CudaFP32:  case Tier::CudaFP64:  return IM_COL32(170, 230, 40, 255);
    case Tier::CudaFP16: return IM_COL32(120, 230, 120, 255);
    case Tier::CudaBF16: return IM_COL32(80, 220, 170, 255);
    case Tier::CudaFP8:  return IM_COL32(255, 200, 60, 255);
    case Tier::CudaFP6:  return IM_COL32(255, 140, 60, 255);
    case Tier::CudaFP4:  return IM_COL32(255, 80, 80, 255);
    default:              return IM_COL32(10, 132, 255, 255);
    }
}

// ===========================================================================
// Effects: perspective tilt, holo foil, glow, sparkles, rim comet, reflection
// ===========================================================================
namespace {

struct Tilt {
    ImVec2 c; float cy_, sy_, cp, sp, focal;
    Tilt(ImVec2 center, float yaw, float pitch, float focalLen)
        : c(center), cy_(std::cos(yaw)), sy_(std::sin(yaw)), cp(std::cos(pitch)), sp(std::sin(pitch)), focal(focalLen) {}
    ImVec2 Apply(ImVec2 v) const
    {
        const float dx = v.x - c.x, dy = v.y - c.y;
        const float x1 = dx * cy_, z1 = dx * sy_;
        const float y2 = dy * cp - z1 * sp, z2 = dy * sp + z1 * cp;
        const float k = focal / (focal + z2);
        return ImVec2(c.x + x1 * k, c.y + y2 * k);
    }
};

// Transform every vertex added since v0, and the badge-local clip rects of every
// command added since c0 (skipping commands whose clip rect matches the outer clip rect).
void TransformRange(ImDrawList* dl, int v0, int c0, ImVec2 a, ImVec2 b, const ImVec4& outerClip, const Tilt* tilt, float mirrorY, bool mirror)
{
    auto xf = [&](ImVec2 p) {
        if (mirror) p.y = 2 * mirrorY - p.y;
        return tilt ? tilt->Apply(p) : p;
    };
    auto sameRect = [](const ImVec4& u, const ImVec4& v) {
        return std::fabs(u.x - v.x) < 1e-3f && std::fabs(u.y - v.y) < 1e-3f &&
               std::fabs(u.z - v.z) < 1e-3f && std::fabs(u.w - v.w) < 1e-3f;
    };
    for (int i = v0; i < dl->VtxBuffer.Size; ++i) dl->VtxBuffer[i].pos = xf(dl->VtxBuffer[i].pos);
    for (int i = c0; i < dl->CmdBuffer.Size; ++i) {
        ImVec4& r = dl->CmdBuffer[i].ClipRect;
        if (sameRect(r, outerClip)) continue;
        if (r.x >= a.x - 1 && r.y >= a.y - 1 && r.z <= b.x + 1 && r.w <= b.y + 1) {
            const ImVec2 p[4] = { xf(ImVec2(r.x, r.y)), xf(ImVec2(r.z, r.y)), xf(ImVec2(r.x, r.w)), xf(ImVec2(r.z, r.w)) };
            ImVec4 o(FLT_MAX, FLT_MAX, -FLT_MAX, -FLT_MAX);
            for (const ImVec2& q : p) { o.x = std::min(o.x, q.x); o.y = std::min(o.y, q.y); o.z = std::max(o.z, q.x); o.w = std::max(o.w, q.y); }
            o.x = std::max(o.x, outerClip.x);
            o.y = std::max(o.y, outerClip.y);
            o.z = std::min(o.z, outerClip.z);
            o.w = std::min(o.w, outerClip.w);
            if (o.z < o.x) o.z = o.x;
            if (o.w < o.y) o.w = o.y;
            r = o;
        }
    }
}

void Star(ImDrawList* dl, ImVec2 c, float r, ImU32 col)
{
    const float t = r * 0.18f;
    dl->AddQuadFilled(ImVec2(c.x, c.y - r), ImVec2(c.x + t, c.y), ImVec2(c.x, c.y + r), ImVec2(c.x - t, c.y), col);
    dl->AddQuadFilled(ImVec2(c.x - r, c.y), ImVec2(c.x, c.y - t), ImVec2(c.x + r, c.y), ImVec2(c.x, c.y + t), col);
    dl->AddCircleFilled(c, t * 1.4f, col);
}

void HoloAndSparkles(ImDrawList* dl, ImVec2 a, ImVec2 b, float s, float A, float time, const BadgeFx& fx, ImU32 acc)
{
    const float W = b.x - a.x, H = b.y - a.y;
    dl->PushClipRect(a, b, true);
    if (fx.holo > 0) {
        // diagonal rainbow foil bands drifting with time and tilt
        const float off = std::fmod(time * 60.0f * s + fx.yaw * W * 1.5f, 80.0f * s);
        for (int k = -6; k < 12; ++k) {
            const float x = a.x - H + k * 80.0f * s + off;
            const ImU32 c = Hsv(k * 0.11f + time * 0.05f, 0.65f, 1.0f, 0.09f * fx.holo * A);
            dl->AddQuadFilled(ImVec2(x, a.y), ImVec2(x + 44 * s, a.y), ImVec2(x + 44 * s + H * 0.6f, b.y), ImVec2(x + H * 0.6f, b.y), c);
        }
        // tilt-driven specular hotspot
        const ImVec2 hp(a.x + W * (0.5f - fx.yaw * 1.1f), a.y + H * (0.35f + fx.pitch * 0.9f));
        for (int i = 5; i >= 1; --i)
            dl->AddCircleFilled(hp, H * 0.16f * i, Col(255, 255, 255, 0.028f * fx.holo * A), 40);
    }
    if (fx.sparkle > 0) {
        for (int i = 0; i < 9; ++i) {
            const unsigned h = Hash(i * 2654435761u + 17u);
            const ImVec2 p(a.x + W * ((h & 1023) / 1023.0f), a.y + H * (((h >> 10) & 1023) / 1023.0f));
            const float ph = (h >> 20 & 255) / 40.0f;
            const float tw = std::pow(std::max(0.0f, std::sin(time * 2.6f + ph)), 10.0f);
            if (tw > 0.02f) Star(dl, p, (5 + 7 * tw) * s, Col(255, 255, 255, tw * fx.sparkle * A));
        }
    }
    dl->PopClipRect();
    if (fx.comet) {
        // a bright point racing around the rounded-rect rim, with a short tail
        const float per = 2 * (W + H);
        for (int k = 0; k < 28; ++k) {
            float u = std::fmod(time * 0.35f * per - k * 2.2f * s, per);
            if (u < 0) u += per;
            ImVec2 p;
            if (u < W) p = ImVec2(a.x + u, a.y);
            else if (u < W + H) p = ImVec2(b.x, a.y + (u - W));
            else if (u < 2 * W + H) p = ImVec2(b.x - (u - W - H), b.y);
            else p = ImVec2(a.x, b.y - (u - 2 * W - H));
            const float f = 1.0f - k / 28.0f;
            if (k == 0) dl->AddCircleFilled(p, 7.0f * s, WithAlpha(acc, 0.25f * A));
            dl->AddCircleFilled(p, (1.0f + 2.6f * f) * s, WithAlpha(Mix32(acc, IM_COL32_WHITE, f * 0.7f), f * f * 0.9f * A));
        }
    }
}

} // namespace

namespace {
// Shared effect pipeline for any 420x160 card: reflection, glow, body, holo,
// sparkles, rim comet, then the perspective tilt over everything.
// body(alpha, shine) draws the card itself centred at c with scale s.
template <class Body>
void DrawCardFx(ImDrawList* dl, ImVec2 c, float s, float A, float shine, float time, const BadgeFx& fx, ImU32 acc, Body body)
{
    if (s <= 1e-4f || A <= 1e-4f) return;
    const ImVec2 a(c.x - kBadgeW * s * 0.5f, c.y - kBadgeH * s * 0.5f);
    const ImVec2 b(c.x + kBadgeW * s * 0.5f, c.y + kBadgeH * s * 0.5f);
    const bool tilted = std::fabs(fx.yaw) > 1e-4f || std::fabs(fx.pitch) > 1e-4f;
    const Tilt tilt(c, fx.yaw, fx.pitch, kBadgeW * s * 2.2f);
    const ImVec4 outerClip = !dl->_ClipRectStack.empty() ? dl->_ClipRectStack.back() : dl->_CmdHeader.ClipRect;

    // Reflection first (it sits behind): the badge mirrored about a floor line, fading out.
    if (fx.reflection) {
        const float floorY = b.y + 10 * s;
        const int v0 = dl->VtxBuffer.Size, c0 = dl->CmdBuffer.Size;
        body(A * 0.30f, -1.0f);
        TransformRange(dl, v0, c0, a, b, outerClip, nullptr, floorY, true);
        for (int i = v0; i < dl->VtxBuffer.Size; ++i) {
            ImDrawVert& v = dl->VtxBuffer[i];
            const float d = Clamp01((v.pos.y - floorY) / (kBadgeH * s * 0.42f));
            v.col = WithAlpha(v.col, (1.0f - d) * (1.0f - d));
        }
        if (tilted) {
            const Tilt rt(ImVec2(c.x, 2 * floorY - c.y), fx.yaw, -fx.pitch, kBadgeW * s * 2.2f);
            const ImVec2 ra(a.x, 2 * floorY - b.y), rb(b.x, 2 * floorY - a.y);
            TransformRange(dl, v0, c0, ra, rb, outerClip, &rt, 0, false);
        }
    }

    const int v0 = dl->VtxBuffer.Size, c0 = dl->CmdBuffer.Size;
    if (fx.glow > 0) {
        const float pulse = 0.75f + 0.25f * std::sin(time * 3.0f);
        for (int k = 10; k >= 1; --k) {
            const float g = k * 4.0f * s;
            dl->AddRectFilled(ImVec2(a.x - g, a.y - g), ImVec2(b.x + g, b.y + g), WithAlpha(acc, 0.045f * fx.glow * pulse * A * (1.0f - k / 11.0f)), 14 * s + g);
        }
    }
    body(A, shine);
    HoloAndSparkles(dl, a, b, s, A, time, fx, acc);
    if (tilted) TransformRange(dl, v0, c0, a, b, outerClip, &tilt, 0, false);
}
} // namespace

void DrawBadgeFx(ImDrawList* dl, Tier t, ImVec2 c, float s, float A, float shine, float time, const BadgeFx& fx)
{
    DrawCardFx(dl, c, s, A, shine, time, fx, TierAccent(t),
               [&](float alpha, float sh) { DrawBadge(dl, t, c, s, alpha, sh, time); });
}

// ===========================================================================
// Hardware cards: the detected CPU and GPU, drawn as original illustrations
// (a delidded chip showing the real core/L3 topology, and a graphics card).
// ===========================================================================
ImU32 VendorAccent(const std::string& vendor)
{
    if (vendor == "AMD") return IM_COL32(255, 86, 60, 255);
    if (vendor == "Intel") return IM_COL32(40, 150, 255, 255);
    if (vendor == "NVIDIA") return IM_COL32(170, 230, 40, 255);
    return IM_COL32(100, 210, 255, 255);
}

void SplitDeviceName(const std::string& full, std::string& vendor, std::string& model)
{
    std::string s = full;
    auto erase = [&](const char* what) { size_t p; while ((p = s.find(what)) != std::string::npos) s.erase(p, std::strlen(what)); };
    erase("(R)"); erase("(TM)"); erase("(tm)"); erase(" Processor"); erase(" CPU");
    // "13th Gen Intel Core i9-14900HX" -> drop the generation prefix
    const size_t gen = s.find("Gen ");
    if (gen != std::string::npos && gen < 8) s.erase(0, gen + 4);
    // "... @ 3.60GHz" and "... 24-Core"
    size_t at = s.find(" @");
    if (at != std::string::npos) s.erase(at);
    size_t core = s.find("-Core");
    if (core != std::string::npos) { size_t sp = s.rfind(' ', core); if (sp != std::string::npos) s.erase(sp); }
    vendor.clear();
    for (const char* v : { "AMD", "Intel", "NVIDIA", "Microsoft", "Qualcomm" }) {
        const size_t p = s.find(v);
        if (p != std::string::npos) { vendor = v; s.erase(p, std::strlen(v)); break; }
    }
    while (!s.empty() && s.front() == ' ') s.erase(0, 1);
    while (!s.empty() && s.back() == ' ') s.pop_back();
    size_t dbl;
    while ((dbl = s.find("  ")) != std::string::npos) s.erase(dbl, 1);
    model = s.empty() ? full : s;
}

namespace {

void CircuitTraces(ImDrawList* dl, ImVec2 a, ImVec2 b, float s, ImU32 acc, float A, float time, unsigned seed)
{
    dl->PushClipRect(a, b, true);
    for (int i = 0; i < 16; ++i) {
        const unsigned h = Hash(seed + i * 977u);
        float x = a.x + (h & 1023) / 1023.0f * (b.x - a.x);
        float y = a.y + ((h >> 10) & 1023) / 1023.0f * (b.y - a.y);
        const float len1 = (20 + (h >> 20 & 63)) * s, len2 = (14 + (h >> 26 & 31)) * s;
        const float pulse = 0.5f + 0.5f * std::sin(time * 2.0f + i);
        const ImU32 col = WithAlpha(acc, (0.10f + 0.10f * pulse) * A);
        const ImVec2 p1(x + len1, y), p2(x + len1 + len2 * 0.7f, y + ((h & 1) ? len2 : -len2) * 0.7f);
        dl->AddLine(ImVec2(x, y), p1, col, 1.2f * s);
        dl->AddLine(p1, p2, col, 1.2f * s);
        dl->AddCircleFilled(p2, 2.2f * s, col);
    }
    dl->PopClipRect();
}

void HardwareText(ImDrawList* dl, ImVec2 topLeft, float maxW, float s, float A, ImU32 acc,
                  const std::string& vendor, const std::string& model, const char* line1, const char* line2)
{
    std::string up = vendor;
    for (char& ch : up) ch = (char)toupper((unsigned char)ch);
    if (up.empty()) up = "PROCESSOR";
    ImFont* uif = g_fonts.ui ? g_fonts.ui : ImGui::GetFont();
    dl->AddText(uif, 15 * s, topLeft, WithAlpha(acc, A), up.c_str());
    TextStyle ts;
    ts.font = g_fonts.heavy;
    ts.size = 30 * s;
    ts.top = Col(255, 255, 255); ts.bottom = Col(190, 196, 210);
    ts.shadow = Col(0, 0, 0, 0.6f); ts.shadowOff = ImVec2(2 * s, 3 * s);
    // Wrap the model name onto two lines if needed, shrinking to fit.
    std::string l1 = model, l2;
    if (TextSize(ts, model.c_str()).x > maxW) {
        const size_t mid = model.size() / 2;
        size_t cut = model.rfind(' ', mid);
        if (cut == std::string::npos || cut == 0) cut = model.find(' ', mid);
        if (cut != std::string::npos) { l1 = model.substr(0, cut); l2 = model.substr(cut + 1); }
    }
    const float w1 = TextSize(ts, l1.c_str()).x, w2 = l2.empty() ? 0 : TextSize(ts, l2.c_str()).x;
    const float widest = std::max(w1, w2);
    if (widest > maxW) ts.size *= maxW / widest;
    const float lh = ts.size * 1.05f;
    float y = topLeft.y + 22 * s;
    FancyText(dl, ImVec2(topLeft.x + TextSize(ts, l1.c_str()).x * 0.5f, y + lh * 0.5f), l1.c_str(), ts, A);
    if (!l2.empty()) { y += lh; FancyText(dl, ImVec2(topLeft.x + TextSize(ts, l2.c_str()).x * 0.5f, y + lh * 0.5f), l2.c_str(), ts, A); }
    y += lh + 6 * s;
    // Never spill past the card: shorten with an ellipsis when a line is too long.
    auto fit = [&](const char* text, float size) {
        std::string t = text ? text : "";
        if (uif->CalcTextSizeA(size, FLT_MAX, 0, t.c_str()).x <= maxW) return t;
        while (!t.empty() && uif->CalcTextSizeA(size, FLT_MAX, 0, (t + "\xE2\x80\xA6").c_str()).x > maxW) {
            while (!t.empty() && ((unsigned char)t.back() & 0xC0) == 0x80) t.pop_back();   // whole UTF-8 characters
            if (!t.empty()) t.pop_back();
        }
        return t + "\xE2\x80\xA6";
    };
    dl->AddText(uif, 14 * s, ImVec2(topLeft.x, y), Col(220, 224, 235, 0.85f * A), fit(line1, 14 * s).c_str());
    if (line2 && *line2) dl->AddText(uif, 13 * s, ImVec2(topLeft.x, y + 17 * s), Col(180, 186, 200, 0.7f * A), fit(line2, 13 * s).c_str());
}

void DrawCpuBody(ImDrawList* dl, const CpuCardData& d, ImVec2 c, float s, float A, float shine, float time)
{
    if (s <= 1e-4f || A <= 1e-4f) return;
    const ImVec2 a(c.x - kBadgeW * s * 0.5f, c.y - kBadgeH * s * 0.5f), b(c.x + kBadgeW * s * 0.5f, c.y + kBadgeH * s * 0.5f);
    const ImU32 acc = VendorAccent(d.vendor);
    dl->AddRectFilled(ImVec2(a.x + 6 * s, a.y + 8 * s), ImVec2(b.x + 6 * s, b.y + 8 * s), Col(0, 0, 0, 0.35f * A), 14 * s);
    GradRect(dl, a, b, 14 * s, Col(34, 36, 44), Col(12, 13, 17), A);
    CircuitTraces(dl, a, b, s, acc, A, time, 1234u);

    // Chip package: substrate with gold contacts, and the dies (L3 domains) on top.
    const float P = 128 * s;
    const ImVec2 pa(a.x + 16 * s, c.y - P * 0.5f), pb(pa.x + P, pa.y + P);
    dl->AddRectFilled(ImVec2(pa.x + 3 * s, pa.y + 4 * s), ImVec2(pb.x + 3 * s, pb.y + 4 * s), Col(0, 0, 0, 0.5f * A), 8 * s);
    GradRect(dl, pa, pb, 8 * s, Col(22, 70, 58), Col(8, 34, 28), A);
    for (int i = 0; i < 14; ++i) {                                  // contact pads around the edge
        const float t = (i + 0.5f) / 14.0f;
        const ImU32 gold = Col(230, 190, 90, 0.9f * A);
        dl->AddRectFilled(ImVec2(pa.x + P * t - 2 * s, pa.y + 2 * s), ImVec2(pa.x + P * t + 2 * s, pa.y + 6 * s), gold);
        dl->AddRectFilled(ImVec2(pa.x + P * t - 2 * s, pb.y - 6 * s), ImVec2(pa.x + P * t + 2 * s, pb.y - 2 * s), gold);
        dl->AddRectFilled(ImVec2(pa.x + 2 * s, pa.y + P * t - 2 * s), ImVec2(pa.x + 6 * s, pa.y + P * t + 2 * s), gold);
        dl->AddRectFilled(ImVec2(pb.x - 6 * s, pa.y + P * t - 2 * s), ImVec2(pb.x - 2 * s, pa.y + P * t + 2 * s), gold);
    }
    // Lay the L3 domains out as dies in a near-square grid.
    const int groups = std::max(1, d.groups);
    const int cols = (int)std::ceil(std::sqrt((double)groups));
    const int rows = (groups + cols - 1) / cols;
    // Many cores (e.g. 3 processor groups of 64 threads): tighter dies and cells so every core stays visible.
    const bool dense = d.cores > 40;
    const float inner = P - (dense ? 14.0f : 22.0f) * s, gap = (dense ? 2.0f : 5.0f) * s;
    const float pad = (dense ? 0.8f : 2.0f) * s, cellGap = (dense ? 0.35f : 1.0f) * s, edge = (dense ? 7.0f : 11.0f) * s;
    const float dw = (inner - gap * (cols - 1)) / cols, dh = (inner - gap * (rows - 1)) / rows;
    for (int g = 0; g < groups; ++g) {
        const int gx = g % cols, gy = g / cols;
        const ImVec2 da(pa.x + edge + gx * (dw + gap), pa.y + edge + gy * (dh + gap)), db(da.x + dw, da.y + dh);
        const int v0 = dl->VtxBuffer.Size;                           // iridescent silicon
        dl->AddRectFilled(da, db, Col(255, 255, 255, A), 2.5f * s);
        ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, v0, dl->VtxBuffer.Size, da, db,
            Hsv(0.62f + 0.04f * std::sin(time + g), 0.45f, 0.30f, 1), Hsv(0.80f + 0.05f * std::sin(time * 0.7f + g), 0.40f, 0.20f, 1));
        {   // with several processor groups, tint each die's frame by the group it belongs to
            const int pg = g < (int)d.dieProcGroup.size() ? d.dieProcGroup[g] : 0;
            const ImU32 frame = d.procGroups > 1 ? WithAlpha(Hsv(0.08f + 0.31f * pg, 0.65f, 1.0f, 1), 0.75f * A) : Col(255, 255, 255, 0.18f * A);
            dl->AddRect(da, db, frame, 2.5f * s, 0, d.procGroups > 1 ? 1.2f * s : 1.0f);
        }
        // cores of this die
        std::vector<int> cores;
        for (int k = 0; k < (int)d.coreGroup.size(); ++k) if (d.coreGroup[k] == g) cores.push_back(k);
        const int n = std::max(1, (int)cores.size());
        const int cc = std::max(1, (int)std::ceil(std::sqrt(n * dw / std::max(dh, 1.0f))));
        const int cr = (n + cc - 1) / cc;
        const float cw = (dw - 2 * pad) / cc, ch = (dh - 2 * pad) / cr;
        for (int k = 0; k < (int)cores.size(); ++k) {
            const int core = cores[k];
            ImVec2 ca(da.x + pad + (k % cc) * cw + cellGap, da.y + pad + (k / cc) * ch + cellGap);
            ImVec2 cb(ca.x + cw - 2 * cellGap, ca.y + ch - 2 * cellGap);
            const bool eCore = core < (int)d.coreEff.size() && d.hybrid && d.coreEff[core] == 0;
            if (eCore) {                                                // efficiency cores: smaller, cooler tint
                const float ix = (cb.x - ca.x) * 0.13f, iy = (cb.y - ca.y) * 0.13f;
                ca.x += ix; ca.y += iy; cb.x -= ix; cb.y -= iy;
            }
            const ImU32 lit = eCore ? Mix32(acc, Col(120, 220, 255), 0.6f) : acc;
            const int smt = core < (int)d.coreSmt.size() ? d.coreSmt[core] : 1;
            const unsigned on = core < (int)d.threadOn.size() ? d.threadOn[core] : 3u;
            const bool side = (cb.x - ca.x) >= (cb.y - ca.y);           // split along the longer side
            const float hg = (dense ? 0.2f : 0.5f) * s;
            for (int th = 0; th < smt; ++th) {
                ImVec2 ha = ca, hb = cb;
                if (smt == 2) {
                    if (side) { const float mid = (ca.x + cb.x) * 0.5f; if (th == 0) hb.x = mid - hg; else ha.x = mid + hg; }
                    else      { const float mid = (ca.y + cb.y) * 0.5f; if (th == 0) hb.y = mid - hg; else ha.y = mid + hg; }
                }
                const bool allowed = (on >> th) & 1u;
                const float load = (2 * core + th < (int)d.threadLoad.size()) ? Clamp01(d.threadLoad[2 * core + th])
                                   : (core < (int)d.load.size() ? Clamp01(d.load[core]) : 0.0f);
                ImU32 fill = Mix32(Col(60, 62, 72, A), WithAlpha(lit, A), load);
                if (!allowed) fill = Mix32(fill, Col(14, 16, 22, A), 0.72f);   // switched off in the core selector
                dl->AddRectFilled(ha, hb, fill, 1.0f * s);
                if (allowed && load > 0.05f) dl->AddRect(ImVec2(ha.x - 1, ha.y - 1), ImVec2(hb.x + 1, hb.y + 1), WithAlpha(lit, 0.5f * load * A), 1.5f * s);
                if (!allowed && th == 1 && (on & 1u)) {                       // SMT off: hatch the sibling thread
                    dl->PushClipRect(ha, hb, true);
                    const float span = (hb.x - ha.x) + (hb.y - ha.y), step = 3.0f * s;
                    for (float o = step; o < span; o += step)
                        dl->AddLine(ImVec2(ha.x + o, ha.y), ImVec2(ha.x + o - (hb.y - ha.y), hb.y), Col(150, 156, 175, 0.38f * A), 1.0f);
                    dl->PopClipRect();
                }
            }
        }
    }
    dl->AddRect(pa, pb, Col(255, 255, 255, 0.12f * A), 8 * s);

    char l1[96], l2[96];
    if (d.procGroups > 1) std::snprintf(l1, sizeof(l1), "%d CORES  \xC2\xB7  %d THREADS  \xC2\xB7  %d L3  \xC2\xB7  %d GRP", d.cores, d.threads, d.groups, d.procGroups);
    else std::snprintf(l1, sizeof(l1), "%d CORES  \xC2\xB7  %d THREADS  \xC2\xB7  %d L3", d.cores, d.threads, d.groups);
    std::snprintf(l2, sizeof(l2), "%s", d.extra.c_str());
    HardwareText(dl, ImVec2(pb.x + 18 * s, a.y + 16 * s), b.x - pb.x - 32 * s, s, A, acc, d.vendor, d.model, l1, l2);
    // supported mode dots
    for (int i = 0; i < (int)d.tierDots.size(); ++i)
        dl->AddCircleFilled(ImVec2(pb.x + 22 * s + i * 11 * s, b.y - 16 * s), 3.6f * s, WithAlpha(d.tierDots[i], A));
    dl->AddRect(a, b, WithAlpha(acc, 0.75f * A), 14 * s, 0, 1.6f * s);
    Shine(dl, a, b, s, shine, A);
}

void Fan(ImDrawList* dl, ImVec2 c, float r, float angle, ImU32 acc, float A, float s)
{
    dl->AddCircleFilled(c, r, Col(10, 11, 14, A), 48);
    dl->AddCircle(c, r, Col(255, 255, 255, 0.15f * A), 48, 1.5f * s);
    for (int i = 0; i < 9; ++i) {                                    // swept blades
        const float t0 = angle + i * 6.2831853f / 9;
        auto P = [&](float rr, float off) { return ImVec2(c.x + std::cos(t0 + off) * rr, c.y + std::sin(t0 + off) * rr); };
        const ImVec2 q[4] = { P(r * 0.28f, 0.0f), P(r * 0.93f, 0.28f), P(r * 0.93f, 0.52f), P(r * 0.28f, 0.30f) };
        dl->AddQuadFilled(q[0], q[1], q[2], q[3], Col(70, 74, 86, 0.95f * A));
    }
    dl->AddCircleFilled(c, r * 0.3f, Col(30, 32, 38, A), 32);
    dl->AddCircle(c, r * 0.3f, WithAlpha(acc, 0.9f * A), 32, 2 * s);
    dl->AddCircleFilled(c, r * 0.12f, WithAlpha(acc, A), 16);
}

void DrawGpuBody(ImDrawList* dl, const GpuCardData& d, ImVec2 c, float s, float A, float shine, float time)
{
    if (s <= 1e-4f || A <= 1e-4f) return;
    const ImVec2 a(c.x - kBadgeW * s * 0.5f, c.y - kBadgeH * s * 0.5f), b(c.x + kBadgeW * s * 0.5f, c.y + kBadgeH * s * 0.5f);
    const ImU32 acc = VendorAccent(d.vendor);
    dl->AddRectFilled(ImVec2(a.x + 6 * s, a.y + 8 * s), ImVec2(b.x + 6 * s, b.y + 8 * s), Col(0, 0, 0, 0.35f * A), 14 * s);
    GradRect(dl, a, b, 14 * s, Col(30, 32, 40), Col(10, 11, 15), A);
    CircuitTraces(dl, a, b, s, acc, A, time, 777u);

    // The card: shroud with accent stripes, three fans, gold PCIe fingers.
    const ImVec2 ca(a.x + 14 * s, a.y + 22 * s), cb(a.x + 222 * s, b.y - 30 * s);
    GradRect(dl, ca, cb, 10 * s, Col(56, 60, 72), Col(24, 26, 32), A);
    dl->PushClipRect(ca, cb, true);
    for (int i = 0; i < 3; ++i) {
        const float x = ca.x + (40 + i * 16) * s;
        dl->AddQuadFilled(ImVec2(x, ca.y), ImVec2(x + 8 * s, ca.y), ImVec2(x - 30 * s, cb.y), ImVec2(x - 38 * s, cb.y), WithAlpha(acc, (0.55f - i * 0.15f) * A));
    }
    dl->PopClipRect();
    dl->AddRect(ca, cb, Col(255, 255, 255, 0.18f * A), 10 * s, 0, 1.2f * s);
    if (d.lastFanTime < 0.0f) d.lastFanTime = time;
    if (time != d.lastFanTime) {
        const float dt = std::clamp(time - d.lastFanTime, 0.0f, 0.1f);
        d.fanAngle = std::fmod(d.fanAngle + dt * (1.5f + 10.0f * d.activity), 6.2831853f);
        d.lastFanTime = time;
    }
    const float spin = d.fanAngle;
    const float fr = (cb.y - ca.y) * 0.40f;
    for (int i = 0; i < 3; ++i)
        Fan(dl, ImVec2(ca.x + (cb.x - ca.x) * (0.2f + 0.3f * i), (ca.y + cb.y) * 0.5f), fr, spin + i * 0.7f, acc, A, s);
    for (int i = 0; i < 22; ++i) {                                  // PCIe edge fingers
        const float x = ca.x + 30 * s + i * 6.2f * s;
        if (i == 5) continue;                                        // the key notch
        dl->AddRectFilled(ImVec2(x, cb.y + 1 * s), ImVec2(x + 4 * s, cb.y + 10 * s), Col(232, 188, 80, 0.95f * A), 1 * s);
    }
    // RGB strip along the top edge, breathing with activity
    {
        const int v0 = dl->VtxBuffer.Size;
        dl->AddRectFilled(ImVec2(ca.x + 12 * s, ca.y - 5 * s), ImVec2(cb.x - 12 * s, ca.y - 2 * s), Col(255, 255, 255, A), 2 * s);
        ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, v0, dl->VtxBuffer.Size, ImVec2(ca.x, 0), ImVec2(cb.x, 0),
                                                      Hsv(time * 0.1f, 0.8f, 1, 1), Hsv(time * 0.1f + 0.4f, 0.8f, 1, 1));
    }

    char l1[96];
    // Drivers report a little under the marketed size (e.g. 31.5 GB on a 32 GB card).
    if (d.vramMB >= 1024) std::snprintf(l1, sizeof(l1), "%.0f GB VRAM", std::ceil(d.vramMB / 1024.0 - 0.25));
    else std::snprintf(l1, sizeof(l1), "%s", "Graphics");
    HardwareText(dl, ImVec2(cb.x + 18 * s, a.y + 16 * s), b.x - cb.x - 32 * s, s, A, acc, d.vendor, d.model, l1, d.apis.c_str());

    // Compute-unit grid lighting up in waves while a GPU mode runs
    const int gc = 20, gr = 2;
    const float gx0 = cb.x + 18 * s, gy0 = b.y - 17 * s, cell = (b.x - 32 * s - gx0) / gc;
    for (int y = 0; y < gr; ++y)
        for (int x = 0; x < gc; ++x) {
            const float wave = 0.5f + 0.5f * std::sin(time * 6.0f - x * 0.6f + y * 1.3f);
            const float lit = d.activity * (0.35f + 0.65f * wave);
            const ImVec2 p0(gx0 + x * cell, gy0 + y * cell * 0.85f);
            dl->AddRectFilled(p0, ImVec2(p0.x + cell * 0.72f, p0.y + cell * 0.6f), Mix32(Col(60, 62, 72, A), WithAlpha(acc, A), lit), 1 * s);
        }
    dl->AddRect(a, b, WithAlpha(acc, 0.75f * A), 14 * s, 0, 1.6f * s);
    Shine(dl, a, b, s, shine, A);
}

// The GPU as a die: compute units (SMs / CUs / Xe-cores) grouped into GPCs, lit by real utilisation.
void DrawGpuDieBody(ImDrawList* dl, const GpuCardData& d, ImVec2 c, float s, float A, float shine, float time)
{
    if (s <= 1e-4f || A <= 1e-4f) return;
    const ImVec2 a(c.x - kBadgeW * s * 0.5f, c.y - kBadgeH * s * 0.5f), b(c.x + kBadgeW * s * 0.5f, c.y + kBadgeH * s * 0.5f);
    const ImU32 acc = VendorAccent(d.vendor);
    dl->AddRectFilled(ImVec2(a.x + 6 * s, a.y + 8 * s), ImVec2(b.x + 6 * s, b.y + 8 * s), Col(0, 0, 0, 0.35f * A), 14 * s);
    GradRect(dl, a, b, 14 * s, Col(34, 36, 44), Col(12, 13, 17), A);
    CircuitTraces(dl, a, b, s, acc, A, time, 777u);

    const float P = 128 * s;
    const ImVec2 pa(a.x + 16 * s, c.y - P * 0.5f), pb(pa.x + P, pa.y + P);
    dl->AddRectFilled(ImVec2(pa.x + 3 * s, pa.y + 4 * s), ImVec2(pb.x + 3 * s, pb.y + 4 * s), Col(0, 0, 0, 0.5f * A), 8 * s);
    GradRect(dl, pa, pb, 8 * s, Col(30, 34, 50), Col(10, 12, 24), A);
    for (int i = 0; i < 14; ++i) {                                  // contact pads around the edge
        const float t = (i + 0.5f) / 14.0f;
        const ImU32 gold = Col(230, 190, 90, 0.9f * A);
        dl->AddRectFilled(ImVec2(pa.x + P * t - 2 * s, pa.y + 2 * s), ImVec2(pa.x + P * t + 2 * s, pa.y + 6 * s), gold);
        dl->AddRectFilled(ImVec2(pa.x + P * t - 2 * s, pb.y - 6 * s), ImVec2(pa.x + P * t + 2 * s, pb.y - 2 * s), gold);
        dl->AddRectFilled(ImVec2(pa.x + 2 * s, pa.y + P * t - 2 * s), ImVec2(pa.x + 6 * s, pa.y + P * t + 2 * s), gold);
        dl->AddRectFilled(ImVec2(pb.x - 6 * s, pa.y + P * t - 2 * s), ImVec2(pb.x - 2 * s, pa.y + P * t + 2 * s), gold);
    }
    // The die: one slab of silicon holding the GPC blocks.
    const ImVec2 sa(pa.x + 10 * s, pa.y + 10 * s), sb(pb.x - 10 * s, pb.y - 10 * s);
    {
        const int v0 = dl->VtxBuffer.Size;
        dl->AddRectFilled(sa, sb, Col(255, 255, 255, A), 3 * s);
        ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, v0, dl->VtxBuffer.Size, sa, sb,
            Hsv(0.62f + 0.04f * std::sin(time), 0.45f, 0.26f, 1), Hsv(0.80f + 0.05f * std::sin(time * 0.7f), 0.40f, 0.17f, 1));
        dl->AddRect(sa, sb, Col(255, 255, 255, 0.2f * A), 3 * s);
    }
    const int units = std::max(1, d.units), groups = std::clamp(d.groups, 1, units);
    const float lvl = Clamp01(std::max(d.util, d.activity * 0.9f));
    const float pad = 3 * s, gap = 2.5f * s;
    const float iw = (sb.x - sa.x) - 2 * pad, ih = (sb.y - sa.y) - 2 * pad;
    const int gcols = std::max(1, (int)std::ceil(std::sqrt((double)groups * iw / std::max(ih, 1.0f))));
    const int grows = (groups + gcols - 1) / gcols;
    const float gw = (iw - gap * (gcols - 1)) / gcols, gh = (ih - gap * (grows - 1)) / grows;
    int unit = 0;
    for (int g = 0; g < groups; ++g) {
        const ImVec2 ga(sa.x + pad + (g % gcols) * (gw + gap), sa.y + pad + (g / gcols) * (gh + gap)), gb(ga.x + gw, ga.y + gh);
        dl->AddRectFilled(ga, gb, Col(0, 0, 0, 0.30f * A), 1.5f * s);
        const int n = units / groups + (g < units % groups ? 1 : 0);
        const int cc = std::max(1, (int)std::ceil(std::sqrt(n * gw / std::max(gh, 1.0f))));
        const int cr = (n + cc - 1) / cc;
        const float cw = (gw - 1.5f * s) / cc, ch = (gh - 1.5f * s) / cr;
        for (int k = 0; k < n; ++k, ++unit) {
            const ImVec2 ca(ga.x + 0.75f * s + (k % cc) * cw, ga.y + 0.75f * s + (k / cc) * ch);
            const ImVec2 cb(ca.x + cw - 0.8f * s, ca.y + ch - 0.8f * s);
            const unsigned h32 = Hash((unsigned)unit * 2654435761u + 17u);
            const float h = (h32 & 1023) / 1023.0f;
            float v = 0.05f + 0.04f * std::sin(time * 1.3f + h * 40.0f);             // idle: barely there
            if (h < lvl * 1.08f) {                                                       // this unit is busy
                const float shimmer = 0.5f + 0.5f * std::sin(time * (2.5f + h * 3.0f) + h * 40.0f);
                const float wave = 0.5f + 0.5f * std::sin(time * 4.0f - (g * 1.7f + k * 0.45f));
                v = Clamp01(0.45f + 0.35f * shimmer + 0.25f * wave * lvl);
            }
            dl->AddRectFilled(ca, cb, Mix32(Col(52, 55, 68, A), WithAlpha(acc, A), v), 0.8f * s);
            if (v > 0.6f) dl->AddRect(ImVec2(ca.x - 0.5f, ca.y - 0.5f), ImVec2(cb.x + 0.5f, cb.y + 0.5f), WithAlpha(acc, 0.35f * (v - 0.6f) * 2.5f * A), 1.0f * s);
        }
    }
    dl->AddRect(pa, pb, Col(255, 255, 255, 0.12f * A), 8 * s);

    char l1[96], l2[128];
    if (d.vramMB >= 1024) std::snprintf(l1, sizeof(l1), "%d %s  \xC2\xB7  %.0f GB VRAM", units, d.unitName.empty() ? "units" : d.unitName.c_str(), std::ceil(d.vramMB / 1024.0 - 0.25));
    else std::snprintf(l1, sizeof(l1), "%d %s", units, d.unitName.empty() ? "units" : d.unitName.c_str());
    std::snprintf(l2, sizeof(l2), "%d %s  \xC2\xB7  %d%% busy", groups, d.unitName == "SMs" ? "GPCs" : "clusters", (int)std::lround(lvl * 100.0f));
    HardwareText(dl, ImVec2(pb.x + 18 * s, a.y + 16 * s), b.x - pb.x - 32 * s, s, A, acc, d.vendor, d.model, l1, l2);
    for (int i = 0; i < 12; ++i) {                                  // load meter along the bottom
        const float on = Clamp01(lvl * 12.0f - i);
        dl->AddRectFilled(ImVec2(pb.x + 22 * s + i * 11 * s, b.y - 19 * s), ImVec2(pb.x + 22 * s + i * 11 * s + 8 * s, b.y - 13 * s),
                          Mix32(Col(60, 62, 72, A), WithAlpha(acc, A), on), 1.2f * s);
    }
    dl->AddRect(a, b, WithAlpha(acc, 0.75f * A), 14 * s, 0, 1.6f * s);
    Shine(dl, a, b, s, shine, A);
}

} // namespace

void DrawCpuCard(ImDrawList* dl, const CpuCardData& d, ImVec2 c, float s, float A, float shine, float time, const BadgeFx& fx)
{
    DrawCardFx(dl, c, s, A, shine, time, fx, VendorAccent(d.vendor),
               [&](float alpha, float sh) { DrawCpuBody(dl, d, c, s, alpha, sh, time); });
}

void DrawGpuCard(ImDrawList* dl, const GpuCardData& d, ImVec2 c, float s, float A, float shine, float time, const BadgeFx& fx)
{
    DrawCardFx(dl, c, s, A, shine, time, fx, VendorAccent(d.vendor),
               [&](float alpha, float sh) {
                   if (d.dieView && d.units > 0) DrawGpuDieBody(dl, d, c, s, alpha, sh, time);
                   else DrawGpuBody(dl, d, c, s, alpha, sh, time);
               });
}

// ===========================================================================
// "Mode engaged" animation
// ===========================================================================
void BadgeAnimator::Trigger(Tier t)
{
    if (has_ && t == tier_) return;
    tier_ = t; has_ = true; t_ = 0;
}

void BadgeAnimator::Draw(ImDrawList* dl, ImVec2 vpMin, ImVec2 vpSize, float dt, float time)
{
    if (!has_) return;
    t_ += dt;
    const ImU32 acc = TierAccent(tier_);
    const float bigS = std::fmin(1.4f, vpSize.x * 0.55f / kBadgeW);
    const float dockS = 0.48f;
    const ImVec2 mid(vpMin.x + vpSize.x * 0.5f, vpMin.y + vpSize.y * 0.42f);
    const ImVec2 dock(vpMin.x + vpSize.x - kBadgeW * dockS * 0.5f - 22, vpMin.y + kBadgeH * dockS * 0.5f + 22);

    const float tIn = 0.65f, tHold = 2.1f, tFly = 2.65f;
    BadgeFx fx;

    if (t_ < tFly) {
        // Dim the scene, with an accent-coloured bloom behind the hero badge.
        const float d = t_ < tHold ? Clamp01(t_ / 0.25f) : 1 - (t_ - tHold) / (tFly - tHold);
        dl->AddRectFilled(ImVec2(0, 0), ImGui::GetIO().DisplaySize, Col(0, 0, 0, 0.45f * d));   // the whole window: vpMin/vpSize only cover the free part
        for (int i = 8; i >= 1; --i)
            dl->AddCircleFilled(mid, kBadgeW * bigS * 0.12f * i, WithAlpha(acc, 0.035f * d), 64);
    }

    if (t_ < tHold) {
        // God rays rotating behind the badge
        const float ra = Clamp01(t_ / 0.3f) * Clamp01((tHold - t_) / 0.4f);
        const float R = vpSize.x * 0.75f;
        for (int i = 0; i < 18; ++i) {
            const float ang = i * 0.349f + time * 0.25f;
            const float w = 0.07f + 0.03f * std::sin(i * 1.7f);
            const ImVec2 p1(mid.x + std::cos(ang - w) * R, mid.y + std::sin(ang - w) * R);
            const ImVec2 p2(mid.x + std::cos(ang + w) * R, mid.y + std::sin(ang + w) * R);
            const int v0 = dl->VtxBuffer.Size;
            dl->AddTriangleFilled(mid, p1, p2, IM_COL32_WHITE);
            // fade from centre outward
            for (int k = v0; k < dl->VtxBuffer.Size; ++k) {
                ImDrawVert& v = dl->VtxBuffer[k];
                const bool centre = std::fabs(v.pos.x - mid.x) < 1 && std::fabs(v.pos.y - mid.y) < 1;
                v.col = centre ? WithAlpha(Mix32(acc, IM_COL32_WHITE, 0.3f), 0.20f * ra) : WithAlpha(acc, 0.0f);
            }
        }
    }

    // Shockwave rings and particle burst once the card has flipped to face us.
    const float tb = t_ - 0.28f;
    if (tb > 0 && tb < 1.4f) {
        for (int ring = 0; ring < 2; ++ring) {
            const float rt = tb - ring * 0.12f;
            if (rt <= 0 || rt > 0.8f) continue;
            const float p = rt / 0.8f;
            dl->AddCircle(mid, kBadgeW * bigS * (0.35f + p * 0.9f), WithAlpha(ring ? acc : IM_COL32_WHITE, 0.6f * (1 - p)), 128, (6 - ring * 2) * (1 - p) + 1);
        }
        for (int i = 0; i < 90; ++i) {
            const unsigned h = Hash(i * 7919u + (unsigned)tier_ * 104729u);
            const float ang = (h & 4095) / 4095.0f * 6.2831853f;
            const float spd = (380 + (h >> 12 & 511)) * bigS;
            const float life = 0.7f + (h >> 21 & 255) / 255.0f * 0.7f;
            if (tb > life) continue;
            const float k = tb / life;
            const ImVec2 dir(std::cos(ang), std::sin(ang));
            const ImVec2 p(mid.x + dir.x * spd * tb, mid.y + dir.y * spd * tb + 260 * tb * tb);
            const ImVec2 tail(p.x - dir.x * spd * 0.03f, p.y - dir.y * spd * 0.03f);
            const ImU32 col = (h & 3) ? acc : IM_COL32_WHITE;
            dl->AddLine(tail, p, WithAlpha(col, (1 - k) * 0.8f), (2.5f - 1.5f * k) * bigS);
            if ((h & 7) == 0) Star(dl, p, (6 - 4 * k) * bigS, WithAlpha(IM_COL32_WHITE, 1 - k));
        }
    }

    ImVec2 pos; float sc, alpha = 1, shine = -1;
    if (t_ < tIn) {
        // 3D flip-in: from edge-on to facing us, overshooting slightly
        const float p = Clamp01(t_ / tIn);
        pos = mid; sc = bigS * (0.55f + 0.45f * EaseOutBack(p));
        fx.yaw = (1.0f - EaseOutBack(p)) * 1.45f;
        fx.pitch = (1.0f - p) * -0.25f;
        alpha = Clamp01(p * 3);
        fx.glow = p; fx.holo = 1; fx.reflection = true;
        if (t_ < 0.12f) dl->AddRectFilled(ImVec2(0, 0), ImGui::GetIO().DisplaySize, Col(255, 255, 255, 0.35f * (1 - t_ / 0.12f)));
    } else if (t_ < tHold) {
        const float h = t_ - tIn;
        pos = mid; sc = bigS;
        fx.yaw = 0.13f * std::sin(h * 2.2f);
        fx.pitch = 0.06f * std::sin(h * 1.7f + 1.0f);
        fx.glow = 1; fx.holo = 0.9f; fx.sparkle = 1; fx.reflection = true;
        shine = (t_ - tIn) / 0.9f;
    } else if (t_ < tFly) {
        const float p = EaseInOut((t_ - tHold) / (tFly - tHold));
        pos = Lerp(mid, dock, p); sc = bigS + (dockS - bigS) * p;
        fx.yaw = -0.3f * std::sin(p * 3.14159f);
        fx.glow = 1 - p * 0.6f; fx.holo = 0.5f;
        // motion trail ghosts
        for (int g = 3; g >= 1; --g) {
            const float pg = EaseInOut(Clamp01((t_ - tHold - g * 0.035f) / (tFly - tHold)));
            BadgeFx gf; gf.yaw = fx.yaw; gf.comet = false;
            DrawBadgeFx(dl, tier_, Lerp(mid, dock, pg), bigS + (dockS - bigS) * pg, 0.12f * g, -1, time, gf);
        }
    } else {
        pos = dock; sc = dockS;
        const float h = t_ - tFly;
        fx.yaw = 0.08f * std::sin(h * 1.3f);
        fx.glow = 0.45f; fx.holo = 0.35f; fx.sparkle = 0.6f;
        const float cyc = std::fmod(h, 7.0f);
        shine = cyc < 0.9f ? cyc / 0.9f : -1;
    }

    DrawBadgeFx(dl, tier_, pos, sc, alpha, shine, time, fx);

    // Caption: letters fade/slide in one by one, then a tagline in the accent colour.
    if (t_ > tIn * 0.5f && t_ < tHold) {
        const float out = Clamp01((tHold - t_) * 4);
        const char* cap = "M O D E   E N G A G E D";
        ImFont* f = g_fonts.ui ? g_fonts.ui : ImGui::GetFont();
        const float fs = 26.0f * std::max(1.0f, bigS);
        const ImVec2 total = f->CalcTextSizeA(fs, FLT_MAX, 0, cap);
        float x = mid.x - total.x * 0.5f;
        const float y = mid.y + kBadgeH * bigS * 0.5f + kBadgeH * bigS * 0.55f;
        const int n = (int)std::strlen(cap);
        for (int i = 0; i < n; ++i) {
            const char ch[2] = { cap[i], 0 };
            const float w = f->CalcTextSizeA(fs, FLT_MAX, 0, ch).x;
            const float k = Clamp01((t_ - tIn * 0.5f - i * 0.025f) * 6) * out;
            if (k > 0) {
                dl->AddText(f, fs, ImVec2(x, y + (1 - k) * 14 + 1), WithAlpha(acc, 0.6f * k), ch);
                dl->AddText(f, fs, ImVec2(x, y + (1 - k) * 14), Col(255, 255, 255, k), ch);
            }
            x += w;
        }
        const TierInfo& ti = GetTier(tier_);
        char tag[128];
        std::snprintf(tag, sizeof(tag), "%s  \xC2\xB7  %s  \xC2\xB7  %s", ti.year, ti.lanes, ti.vendor);
        const float k2 = Clamp01((t_ - tIn - 0.35f) * 4) * out;
        Caption(dl, ImVec2(mid.x, y + fs * 1.65f), tag, fs * 0.72f, acc, k2);
    }
}
