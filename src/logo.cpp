// Procedural app logo (see logo.h).
#include "logo.h"
#include "imgui_internal.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace {

using Poly = std::vector<ImVec2>;
constexpr float kPi = 3.14159265f;

float Sat(float x) { return x < 0 ? 0 : (x > 1 ? 1 : x); }
float Lerp(float a, float b, float t) { return a + (b - a) * t; }
float Smooth(float a, float b, float x) { const float t = Sat((x - a) / (b - a)); return t * t * (3 - 2 * t); }

ImU32 Rgb(int r, int g, int b, int a = 255) { return IM_COL32(r, g, b, a); }
ImU32 Mix(ImU32 a, ImU32 b, float t)
{
    auto ch = [&](int sh) { return (ImU32)(Lerp((float)((a >> sh) & 255), (float)((b >> sh) & 255), t) + 0.5f) << sh; };
    return ch(IM_COL32_R_SHIFT) | ch(IM_COL32_G_SHIFT) | ch(IM_COL32_B_SHIFT) | ch(IM_COL32_A_SHIFT);
}
ImU32 Fade(ImU32 c, float a)   // multiply alpha
{
    const float v = Sat(((c >> IM_COL32_A_SHIFT) & 255) / 255.0f * a);
    return (c & ~IM_COL32_A_MASK) | ((ImU32)(v * 255.0f + 0.5f) << IM_COL32_A_SHIFT);
}

// Multi-stop gradient helper.
struct Stop { float t; ImU32 c; };
template <size_t N> ImU32 Ramp(const Stop (&s)[N], float t)
{
    if (t <= s[0].t) return s[0].c;
    for (size_t i = 1; i < N; ++i)
        if (t <= s[i].t) return Mix(s[i - 1].c, s[i].c, (t - s[i - 1].t) / (s[i].t - s[i - 1].t));
    return s[N - 1].c;
}

// Colour sweeping down the SIMD lanes: cyan -> blue -> violet -> hot pink.
ImU32 LaneColor(float t)
{
    static const Stop s[] = { { 0.0f, Rgb(110, 240, 255) }, { 0.35f, Rgb(50, 160, 255) }, { 0.7f, Rgb(170, 90, 255) }, { 1.0f, Rgb(255, 80, 175) } };
    return Ramp(s, t);
}

float Area(const Poly& p)
{
    float a = 0;
    for (size_t i = 0, n = p.size(); i < n; ++i) { const ImVec2 &u = p[i], &v = p[(i + 1) % n]; a += u.x * v.y - v.x * u.y; }
    return a * 0.5f;
}
ImVec2 Centroid(const Poly& p)
{
    ImVec2 c(0, 0);
    for (const ImVec2& v : p) { c.x += v.x; c.y += v.y; }
    return ImVec2(c.x / (float)p.size(), c.y / (float)p.size());
}

Poly RoundRect(ImVec2 c, float hw, float hh, float r, int seg)
{
    Poly p;
    const ImVec2 cc[4] = { { c.x + hw - r, c.y - hh + r }, { c.x + hw - r, c.y + hh - r }, { c.x - hw + r, c.y + hh - r }, { c.x - hw + r, c.y - hh + r } };
    for (int k = 0; k < 4; ++k)
        for (int j = 0; j <= seg; ++j) {
            const float a = (-0.5f + 0.5f * (float)k + 0.5f * (float)j / (float)seg) * kPi;
            p.push_back(ImVec2(cc[k].x + std::cos(a) * r, cc[k].y + std::sin(a) * r));
        }
    return p;
}
Poly Circle(ImVec2 c, float r, int n)
{
    Poly p;
    for (int i = 0; i < n; ++i) { const float a = 2 * kPi * (float)i / (float)n; p.push_back(ImVec2(c.x + std::cos(a) * r, c.y + std::sin(a) * r)); }
    return p;
}

// Triangle fan around `cen` (the polygon must be star-shaped about it). Per-vertex colour makes gradients.
template <class F> void Fan(ImDrawList* dl, const Poly& p, ImVec2 cen, ImU32 cenCol, F colorAt)
{
    const int n = (int)p.size();
    if (n < 3) return;
    const ImVec2 uv = dl->_Data->TexUvWhitePixel;
    dl->PrimReserve(n * 3, n + 1);
    const ImDrawIdx base = (ImDrawIdx)dl->_VtxCurrentIdx;
    dl->PrimWriteVtx(cen, uv, cenCol);
    for (int i = 0; i < n; ++i) dl->PrimWriteVtx(p[i], uv, colorAt(p[i]));
    for (int i = 0; i < n; ++i) {
        dl->PrimWriteIdx(base);
        dl->PrimWriteIdx((ImDrawIdx)(base + 1 + i));
        dl->PrimWriteIdx((ImDrawIdx)(base + 1 + (i + 1) % n));
    }
}

// Band along the outline between offsets o0 < o1 (positive = outward), with soft alpha fringes
// frIn / frOut beyond them (anti-aliasing, soft shadows). Colour by position.
template <class F> void Ring(ImDrawList* dl, const Poly& p, float o0, float o1, float frIn, float frOut, F colorAt)
{
    const int n = (int)p.size();
    if (n < 3) return;
    const float sg = Area(p) > 0 ? 1.0f : -1.0f;
    const ImVec2 uv = dl->_Data->TexUvWhitePixel;
    dl->PrimReserve(n * 18, n * 4);
    const ImDrawIdx base = (ImDrawIdx)dl->_VtxCurrentIdx;
    for (int i = 0; i < n; ++i) {
        const ImVec2 &a = p[(i + n - 1) % n], &b = p[(i + 1) % n];
        float dx = b.x - a.x, dy = b.y - a.y;
        const float l = std::sqrt(dx * dx + dy * dy);
        const ImVec2 nrm = l > 1e-6f ? ImVec2(sg * dy / l, -sg * dx / l) : ImVec2(0, 0);
        const float off[4] = { o0 - frIn, o0, o1, o1 + frOut };
        for (int k = 0; k < 4; ++k) {
            const ImVec2 q(p[i].x + nrm.x * off[k], p[i].y + nrm.y * off[k]);
            ImU32 c = colorAt(q);
            if (k == 0 || k == 3) c = Fade(c, 0.0f);
            dl->PrimWriteVtx(q, uv, c);
        }
    }
    for (int i = 0; i < n; ++i) {
        const int j = (i + 1) % n;
        for (int k = 0; k < 3; ++k) {
            const ImDrawIdx a = (ImDrawIdx)(base + i * 4 + k), b = (ImDrawIdx)(base + i * 4 + k + 1);
            const ImDrawIdx c = (ImDrawIdx)(base + j * 4 + k), d = (ImDrawIdx)(base + j * 4 + k + 1);
            dl->PrimWriteIdx(a); dl->PrimWriteIdx(b); dl->PrimWriteIdx(c);
            dl->PrimWriteIdx(b); dl->PrimWriteIdx(d); dl->PrimWriteIdx(c);
        }
    }
}

// Sutherland-Hodgman clip of `subj` against a convex polygon.
Poly ClipConvex(const Poly& subj, const Poly& clip)
{
    const float sg = Area(clip) > 0 ? 1.0f : -1.0f;
    Poly out = subj;
    for (size_t e = 0; e < clip.size() && !out.empty(); ++e) {
        const ImVec2 &a = clip[e], &b = clip[(e + 1) % clip.size()];
        auto side = [&](ImVec2 q) { return sg * ((b.x - a.x) * (q.y - a.y) - (b.y - a.y) * (q.x - a.x)); };
        Poly in = out; out.clear();
        for (size_t i = 0; i < in.size(); ++i) {
            const ImVec2 &s = in[i], &t = in[(i + 1) % in.size()];
            const float ds = side(s), dt = side(t);
            if (ds >= 0) out.push_back(s);
            if ((ds >= 0) != (dt >= 0)) { const float k = ds / (ds - dt); out.push_back(ImVec2(s.x + (t.x - s.x) * k, s.y + (t.y - s.y) * k)); }
        }
    }
    return out;
}

void FillConvexGrad(ImDrawList* dl, const Poly& p, ImU32 (*colorAt)(ImVec2, const void*), const void* ctx)
{
    if (p.size() < 3) return;
    const ImVec2 c = Centroid(p);
    Fan(dl, p, c, colorAt(c, ctx), [&](ImVec2 q) { return colorAt(q, ctx); });
}

struct Fractal {
    ImVec2 origin;   // pixel position of the unit (cxu, 0)
    float cxu, sc;   // x of the unit shown at origin, pixels per unit
    ImVec2 P(float x, float y) const { return ImVec2(origin.x + (x - cxu) * sc, origin.y + y * sc); }
};

// One lane's worth of the Mandelbrot silhouette (the caller clips to the lane).
void DrawSilhouette(ImDrawList* dl, const Fractal& f, ImU32 lc, bool rich, float S, int segs)
{
    const ImU32 hi = Mix(lc, Rgb(255, 255, 255), 0.32f);
    const ImU32 lo = Mix(lc, Rgb(10, 12, 70), 0.22f);
    auto shape = [&](const Poly& p, ImVec2 cen) { Fan(dl, p, cen, hi, [&](ImVec2) { return lo; }); };

    Poly card;
    for (int i = 0; i < segs; ++i) {
        const float t = 2 * kPi * (float)i / (float)segs;
        card.push_back(f.P(0.5f * std::cos(t) - 0.25f * std::cos(2 * t), 0.5f * std::sin(t) - 0.25f * std::sin(2 * t)));
    }
    shape(card, f.P(-0.2f, -0.06f));
    // The antialiasing fringe is what makes the silhouette crisp at 1x; the lane clip trims it per lane.
    Ring(dl, card, 0, 0, 0, 1.0f, [&](ImVec2) { return lo; });

    auto disc = [&](float ux, float uy, float ur, int n) {
        const ImVec2 c = f.P(ux, uy);
        const float r = ur * f.sc;
        shape(Circle(c, r, n), ImVec2(c.x - r * 0.3f, c.y - r * 0.3f));
        Ring(dl, Circle(c, r, n), 0, 0, 0, 1.0f, [&](ImVec2) { return lo; });
    };
    disc(-1.0f, 0, 0.25f, std::max(24, segs / 2));
    if (rich) {
        disc(-0.1226f, 0.7449f, 0.0943f, 22);    // period-3 bulbs
        disc(-0.1226f, -0.7449f, 0.0943f, 22);
        disc(0.2822f, 0.5309f, 0.048f, 16);      // period-4 bulbs
        disc(0.2822f, -0.5309f, 0.048f, 16);
        const float w = std::max(1.0f, 0.02f * S);
        dl->AddLine(f.P(-1.25f, 0), f.P(-1.62f, 0), lc, w);   // antenna
        disc(-1.7549f * 0.0f - 1.6f, 0, 0.03f, 14);           // the mini-brot at its tip
    }
}

} // namespace

float AppLogoDetailForPixels(float px) { return Sat((px - 16.0f) / 48.0f); }

void DrawAppLogo(ImDrawList* dl, ImVec2 c, float S, float time, float detail)
{
    detail = Sat(detail);
    const bool anim = time > 0.0f;
    const bool rich = detail >= 0.6f;
    const float dm = Smooth(0.25f, 0.8f, detail);   // 0 = simplified, 1 = full
    const float hh = 0.46f * S, r = Lerp(0.20f, 0.22f, dm) * S;
    const float aa = std::max(1.0f, 0.004f * S);
    const int seg = std::max(5, std::min(18, (int)(S * 0.1f)));
    const Poly tile = RoundRect(c, hh, hh, r, seg);
    const float top = c.y - hh, left = c.x - hh;

    // Soft drop shadow.
    if (dm > 0.2f) {
        const Poly sh = RoundRect(ImVec2(c.x, c.y + 0.014f * S), hh, hh, r, seg);
        const ImU32 sc = Rgb(0, 0, 20, (int)(70 * dm));
        Ring(dl, sh, -0.02f * S, 0, 0, 0.034f * S, [&](ImVec2) { return sc; });
    }

    // Body: deep indigo to violet.
    {
        const ImU32 c0 = Rgb(12, 18, 72), c1 = Rgb(44, 14, 100);
        auto body = [&](ImVec2 q) { return Mix(c0, c1, Sat(((q.y - top) / (2 * hh)) * 0.75f + ((q.x - left) / (2 * hh)) * 0.25f)); };
        Fan(dl, tile, c, Mix(c0, c1, 0.4f), body);
    }

    // Radial glow behind the silhouette, and faint lane guides.
    {
        const ImU32 g = Rgb(70, 120, 255, (int)(Lerp(80, 120, dm)));
        const Poly gp = Circle(ImVec2(c.x, c.y - 0.02f * S), 0.44f * S, 36);
        Fan(dl, gp, ImVec2(c.x, c.y - 0.02f * S), g, [&](ImVec2) { return Fade(g, 0.0f); });
    }

    // Silhouette geometry.
    const float sc = (rich ? 0.40f : 0.50f) * S;
    const float cxu = rich ? -0.58f : -0.44f;
    const float yc = c.y + (rich ? -0.03f : 0.0f) * S;
    const float half = (rich ? 0.85f : 0.65f) * sc;
    const Fractal f{ ImVec2(c.x, yc), cxu, sc };
    const int lanes = detail < 0.3f ? 3 : (detail < 0.65f ? 5 : 7);
    const float gap = S * Lerp(0.05f, 0.013f, dm);
    const float laneH = 2 * half / (float)lanes;
    const int segs = std::max(48, std::min(220, (int)(S * 0.5f)));

    if (dm > 0.5f) {   // lane guides running out to the tile edges
        for (int k = 0; k <= lanes; ++k) {
            const float y = yc - half + laneH * (float)k;
            dl->AddLine(ImVec2(c.x - hh * 0.9f, y), ImVec2(c.x + hh * 0.9f, y), Rgb(160, 190, 255, 26), std::max(1.0f, 0.004f * S));
        }
    }
    for (int k = 0; k < lanes; ++k) {
        const float y0 = yc - half + laneH * (float)k + gap * 0.5f, y1 = yc - half + laneH * (float)(k + 1) - gap * 0.5f;
        ImU32 lc = LaneColor(((float)k + 0.5f) / (float)lanes);
        if (anim) lc = Mix(lc, Rgb(255, 255, 255), 0.22f * (0.5f + 0.5f * std::sin(time * 2.6f - (float)k * 0.75f)));
        dl->PushClipRect(ImVec2(c.x - S, y0), ImVec2(c.x + S, y1), true);
        DrawSilhouette(dl, f, lc, rich, S, segs);
        dl->PopClipRect();
    }

    // Vector-register strip (the "lanes" again, as cells).
    if (dm > 0.55f) {
        const float a = Smooth(0.55f, 0.8f, dm);
        const float cy = c.y + 0.37f * S, ch = 0.044f * S, tw = 0.70f * S;
        dl->AddRectFilled(ImVec2(c.x - tw * 0.5f - 0.01f * S, cy - ch * 0.5f - 0.008f * S), ImVec2(c.x + tw * 0.5f + 0.01f * S, cy + ch * 0.5f + 0.008f * S),
                          Rgb(6, 8, 36, (int)(150 * a)), 0.02f * S);
        const int cells = 8;
        const float cg = 0.012f * S, cw = (tw - cg * (float)(cells - 1)) / (float)cells;
        for (int i = 0; i < cells; ++i) {
            float pulse = 0.88f;
            if (anim) pulse = 0.55f + 0.45f * std::max(0.0f, 1.0f - std::fabs(std::fmod(time * 7.0f, (float)cells + 5.0f) - (float)i) / 2.8f);
            const float x0 = c.x - tw * 0.5f + (cw + cg) * (float)i;
            const ImU32 col = Fade(LaneColor((float)i / (float)(cells - 1)), pulse * a);
            dl->AddRectFilled(ImVec2(x0, cy - ch * 0.5f), ImVec2(x0 + cw, cy + ch * 0.5f), col, 0.012f * S);
        }
    }

    // Glass gloss on the upper half.
    {
        Poly in = tile;
        for (ImVec2& v : in) { v.x = c.x + (v.x - c.x) * 0.965f; v.y = c.y + (v.y - c.y) * 0.965f; }
        const float midY = c.y - 0.02f * S;
        const Poly half_ = { ImVec2(c.x - S, top - S), ImVec2(c.x + S, top - S), ImVec2(c.x + S, midY), ImVec2(c.x - S, midY) };
        const Poly g = ClipConvex(in, half_);
        const float peak = Lerp(0.14f, 0.20f, dm);
        if (g.size() >= 3) {
            const ImVec2 cen = Centroid(g);
            auto ga = [&](ImVec2 q) { return Rgb(255, 255, 255, (int)(255 * peak * Sat(1.0f - (q.y - top) / (midY - top)))); };
            Fan(dl, g, cen, ga(cen), ga);
        }
    }

    // Glint sweeping across (a faint fixed streak when static).
    {
        float s = -0.12f * S, w = 0.075f * S, peak = 0.10f;
        bool show = true;
        if (anim) {
            const float u = std::fmod(time, 3.8f) / 1.3f;
            show = u < 1.0f;
            s = Lerp(-0.85f, 0.85f, u) * S; w = 0.11f * S; peak = 0.34f * std::sin(Sat(u) * kPi);
        }
        if (show && peak > 0.005f) {
            const float slant = 0.5f;
            auto band = [&](float u0, float u1) {
                Poly q;
                for (float y : { top - 0.1f * S, top + 2 * hh + 0.1f * S }) q.push_back(ImVec2(c.x + u0 - slant * (y - c.y), y));
                for (float y : { top + 2 * hh + 0.1f * S, top - 0.1f * S }) q.push_back(ImVec2(c.x + u1 - slant * (y - c.y), y));
                return q;
            };
            auto strip = [&](float u0, float u1, bool rising) {
                const Poly clipped = ClipConvex(band(u0, u1), tile);
                if (clipped.size() < 3) return;
                auto ca = [&](ImVec2 q) {
                    const float u = (q.x - c.x) + slant * (q.y - c.y);
                    const float t = Sat((u - s) / w);   // -> 0 at s-w side
                    const float a = rising ? 1.0f + (u - s) / w : 1.0f - (u - s) / w;
                    (void)t;
                    return Rgb(235, 245, 255, (int)(255 * peak * Sat(a)));
                };
                Fan(dl, clipped, Centroid(clipped), ca(Centroid(clipped)), ca);
            };
            strip(s - w, s, true);
            strip(s, s + w, false);
        }
    }

    // Chrome rim: bright top, dark horizon, magenta under-glow; plus a thin neon line inside it.
    {
        const float bw = Lerp(0.075f, 0.028f, dm) * S;
        static const Stop chrome[] = { { 0.0f, Rgb(246, 250, 255) }, { 0.28f, Rgb(160, 180, 235) }, { 0.52f, Rgb(64, 74, 150) }, { 0.78f, Rgb(140, 82, 220) }, { 1.0f, Rgb(255, 120, 205) } };
        auto rim = [&](ImVec2 q) { return Ramp(chrome, Sat((q.y - top) / (2 * hh) + (q.x - c.x) / (2 * hh) * 0.12f)); };
        Ring(dl, tile, -bw, 0, 0, aa, rim);
        if (dm > 0.55f) {
            const float a = Smooth(0.55f, 0.85f, dm);
            auto neon = [&](ImVec2 q) { return Fade(Mix(Rgb(100, 240, 255), Rgb(255, 90, 190), Sat((q.x - left) / (2 * hh))), 0.55f * a); };
            Ring(dl, tile, -bw - 0.016f * S, -bw - 0.007f * S, 0.004f * S, 0.004f * S, neon);
        }
    }

    // Twinkle in the top-right corner of the glass.
    if (dm > 0.5f) {
        const float a = Smooth(0.5f, 0.8f, dm);
        const float tw = anim ? 0.65f + 0.35f * std::sin(time * 3.1f) : 1.0f;
        const ImVec2 p(c.x + 0.325f * S, c.y - 0.325f * S);
        const float L = 0.075f * S * tw, th = 0.011f * S;
        const ImU32 wc = Rgb(255, 255, 255, (int)(235 * a));
        dl->AddConvexPolyFilled(std::vector<ImVec2>{ ImVec2(p.x - L, p.y), ImVec2(p.x, p.y - th), ImVec2(p.x + L, p.y), ImVec2(p.x, p.y + th) }.data(), 4, wc);
        dl->AddConvexPolyFilled(std::vector<ImVec2>{ ImVec2(p.x, p.y - L), ImVec2(p.x + th, p.y), ImVec2(p.x, p.y + L), ImVec2(p.x - th, p.y) }.data(), 4, wc);
        const Poly halo = Circle(p, L * 0.8f, 20);
        Fan(dl, halo, p, Rgb(190, 235, 255, (int)(110 * a)), [&](ImVec2) { return Rgb(190, 235, 255, 0); });
    }
}
