#include "badges.h"
#include "imgui_internal.h"
#include <cmath>

static BadgeFonts g_fonts;
void Badges_SetFonts(const BadgeFonts& f) { g_fonts = f; }

namespace {

ImU32 Col(int r, int g, int b, float a = 1.0f) { return IM_COL32(r, g, b, (int)(a * 255.0f + 0.5f)); }
ImU32 WithAlpha(ImU32 c, float a)
{
    const int ca = (c >> IM_COL32_A_SHIFT) & 0xFF;
    return (c & ~IM_COL32_A_MASK) | ((ImU32)(ca * a + 0.5f) << IM_COL32_A_SHIFT);
}
ImU32 Hsv(float h, float s, float v, float a)
{
    float r, g, b;
    ImGui::ColorConvertHSVtoRGB(h - std::floor(h), s, v, r, g, b);
    return ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, a));
}
float Clamp01(float v) { return v < 0 ? 0 : (v > 1 ? 1 : v); }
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
    if (s.outline && s.outlineW > 0)
        for (int i = 0; i < 8; ++i) {
            const float a = i * 0.7853982f;
            dl->AddText(f, s.size, ImVec2(p.x + std::cos(a) * s.outlineW, p.y + std::sin(a) * s.outlineW), WithAlpha(s.outline, alpha), text);
        }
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
            TextStyle t2; t2.font = g_fonts.heavy; t2.size = 24 * s; t2.top = t2.bottom = Col(40, 16, 0);
            FancyText(dl, ImVec2((ta.x + tb.x) * 0.5f, (ta.y + tb.y) * 0.5f), "FMA3", t2, A);
            Caption(dl, ImVec2(c.x, capY), "FUSED MULTIPLY-ADD  \xC2\xB7  256-BIT INTEGER  \xC2\xB7  2013", 14 * s, Col(255, 214, 170), A);
        } else {
            FancyText(dl, textC, "AVX", ts, A);
            Caption(dl, ImVec2(c.x, capY), "ADVANCED VECTOR EXTENSIONS  \xC2\xB7  256-BIT  \xC2\xB7  2011", 14 * s, Col(190, 240, 255), A);
        }
        Lanes(dl, lanesAt, s, 4, accent, Col(30, 34, 40), time, A, 12);
    } break;

    case Tier::AVX512:
    case Tier::AVX512VL: {
        const bool vl = t == Tier::AVX512VL;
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
            TextStyle t2; t2.font = g_fonts.heavy; t2.size = 24 * s; t2.top = t2.bottom = Col(10, 10, 30);
            FancyText(dl, ImVec2((ta.x + tb.x) * 0.5f, (ta.y + tb.y) * 0.5f), "/256", t2, A);
            Caption(dl, ImVec2(c.x, capY), "AVX-512VL  \xC2\xB7  OPMASKS ON YMM  \xC2\xB7  NO ZMM DOWNCLOCK", 14 * s, Col(200, 220, 255), A);
            Lanes(dl, lanesAt, s, 4, Hsv(time * 0.15f + 0.6f, 0.6f, 1, 1), Col(30, 40, 60), time, A, 7);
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

    case Tier::D3D11FP32: case Tier::D3D11FP64:
    case Tier::D3D12FP32: case Tier::D3D12FP64:
    case Tier::CudaFP32:  case Tier::CudaFP64: {
        const GpuApi api = TierGpuApi(t);
        const bool dbl = TierIsFp64Gpu(t);
        ImU32 accent, bg0, bg1, txtTop, txtBot;
        const char* label; const char* caption;
        float cellSize = 7, gap = 2;
        if (api == GpuApi::D3D11) {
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
                dl->AddRectFilled(p0, ImVec2(p0.x + cell - gap * s, p0.y + cell - gap * s), WithAlpha(accent, (0.03f + 0.10f * k * k) * A),
                                  api == GpuApi::Cuda ? 2 * s : 0);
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
        TextStyle t2; t2.font = g_fonts.heavy; t2.size = 26 * s; t2.top = t2.bottom = bg1;
        FancyText(dl, ImVec2((ta.x + tb.x) * 0.5f, (ta.y + tb.y) * 0.5f), dbl ? "FP64" : "FP32", t2, A);
        Caption(dl, ImVec2(c.x, capY), caption, 14 * s, WithAlpha(txtTop, 0.85f), A);
    } break;

    default: break;
    }

    Shine(dl, a, b, s, shine, A);
}

void BadgeAnimator::Trigger(Tier t)
{
    if (has_ && t == tier_) return;
    tier_ = t; has_ = true; t_ = 0;
}

void BadgeAnimator::Draw(ImDrawList* dl, ImVec2 vpMin, ImVec2 vpSize, float dt, float time)
{
    if (!has_) return;
    t_ += dt;
    const float bigS = std::fmin(1.35f, vpSize.x * 0.6f / kBadgeW);
    const float dockS = 0.5f;
    const ImVec2 mid(vpMin.x + vpSize.x * 0.5f, vpMin.y + vpSize.y * 0.42f);
    const ImVec2 dock(vpMin.x + vpSize.x - kBadgeW * dockS * 0.5f - 18, vpMin.y + kBadgeH * dockS * 0.5f + 18);

    const float tIn = 0.45f, tHold = 1.6f, tFly = 2.1f;
    ImVec2 pos; float sc, alpha = 1, shine = -1;
    if (t_ < tIn) {
        const float p = t_ / tIn;
        pos = mid; sc = bigS * (0.25f + 0.75f * EaseOutBack(p)); alpha = Clamp01(p * 2);
        // shockwave ring
        const float r = (kBadgeW * 0.35f + p * kBadgeW * 0.6f) * bigS;
        dl->AddCircle(mid, r, Col(255, 255, 255, 0.5f * (1 - p)), 96, 6 * (1 - p) + 1);
        dl->AddRectFilled(vpMin, ImVec2(vpMin.x + vpSize.x, vpMin.y + vpSize.y), Col(255, 255, 255, 0.10f * (1 - p)));
    } else if (t_ < tHold) {
        pos = mid; sc = bigS; shine = (t_ - tIn) / 0.8f;
    } else if (t_ < tFly) {
        const float p = EaseInOut((t_ - tHold) / (tFly - tHold));
        pos = Lerp(mid, dock, p); sc = bigS + (dockS - bigS) * p;
    } else {
        pos = dock; sc = dockS;
        const float cyc = std::fmod(t_ - tFly, 7.0f);
        shine = cyc < 0.9f ? cyc / 0.9f : -1;
    }

    if (t_ < tFly) {   // dim the fractal behind the hero badge
        const float d = t_ < tHold ? Clamp01(t_ / tIn) : 1 - (t_ - tHold) / (tFly - tHold);
        dl->AddRectFilled(vpMin, ImVec2(vpMin.x + vpSize.x, vpMin.y + vpSize.y), Col(0, 0, 0, 0.35f * d));
    }
    DrawBadge(dl, tier_, pos, sc, alpha, shine, time);
    if (t_ > tIn * 0.6f && t_ < tHold) {
        const float k = Clamp01((t_ - tIn * 0.6f) * 4) * Clamp01((tHold - t_) * 5);
        Caption(dl, ImVec2(mid.x, mid.y + kBadgeH * bigS * 0.5f + 34), "M O D E    E N G A G E D", 22, Col(255, 255, 255), k);
    }
}
