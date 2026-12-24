// Wind Tunnel: CPU-side obstacle mask - shape rasterisers (4-sample coverage), presets, outlines.
#include <algorithm>
#include <cmath>

#include "windtunnel.h"

namespace wt {

namespace {

constexpr float kDeg = 0.017453292519943295f;

template <class F>
void Paint(Canvas& c, float bx0, float by0, float bx1, float by1, bool erase, F inside)
{
    if (c.W <= 0 || c.H <= 0) return;
    int x0 = std::max(0, (int)std::floor(bx0)), x1 = std::min(c.W - 1, (int)std::ceil(bx1));
    const int y0 = std::max(0, (int)std::floor(by0)), y1 = std::min(c.H - 1, (int)std::ceil(by1));
    if (!erase) x0 = std::max(x0, kInflowCols);
    static const float ox[4] = { 0.125f, 0.625f, 0.375f, 0.875f }, oy[4] = { 0.375f, 0.125f, 0.875f, 0.625f };
    for (int y = y0; y <= y1; ++y) {
        uint8_t* row = &c.m[(size_t)y * c.W];
        for (int x = x0; x <= x1; ++x) {
            int cov = 0;
            for (int k = 0; k < 4; ++k) cov += inside(x + ox[k], y + oy[k]) ? 1 : 0;
            if (!cov) continue;
            if (erase) row[x] = (uint8_t)(row[x] * (4 - cov) / 4);
            else row[x] = std::max<uint8_t>(row[x], (uint8_t)((cov * 255 + 2) / 4));
        }
    }
}

float DistSeg(float px, float py, float x0, float y0, float x1, float y1)
{
    const float dx = x1 - x0, dy = y1 - y0, l2 = dx * dx + dy * dy;
    float t = l2 > 1e-6f ? ((px - x0) * dx + (py - y0) * dy) / l2 : 0.0f;
    t = std::clamp(t, 0.0f, 1.0f);
    const float ex = px - (x0 + dx * t), ey = py - (y0 + dy * t);
    return std::sqrt(ex * ex + ey * ey);
}

// Even-odd point-in-polygon; pts is x,y pairs.
bool InPoly(const float* pts, int n, float x, float y)
{
    bool in = false;
    for (int i = 0, j = n - 1; i < n; j = i++) {
        const float xi = pts[i * 2], yi = pts[i * 2 + 1], xj = pts[j * 2], yj = pts[j * 2 + 1];
        if (((yi > y) != (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi)) in = !in;
    }
    return in;
}

// NACA 4-digit: camber line height and half-thickness at chord fraction x (all in chord units, y up).
float NacaCamber(float x, float m, float p)
{
    if (m <= 0) return 0;
    return x < p ? m / (p * p) * (2 * p * x - x * x) : m / ((1 - p) * (1 - p)) * ((1 - 2 * p) + 2 * p * x - x * x);
}
float NacaHalfThick(float x, float t)
{
    return 5.0f * t * (0.2969f * std::sqrt(x) - 0.1260f * x - 0.3516f * x * x + 0.2843f * x * x * x - 0.1036f * x * x * x * x);
}

constexpr float kCarPoly[] = {
    0.00f, 0.09f, 0.01f, 0.16f, 0.07f, 0.22f, 0.27f, 0.255f, 0.42f, 0.36f, 0.60f, 0.385f,
    0.76f, 0.30f, 0.93f, 0.265f, 1.00f, 0.21f, 1.00f, 0.09f, 0.88f, 0.07f, 0.12f, 0.07f };
constexpr int kCarN = (int)(sizeof(kCarPoly) / sizeof(float) / 2);
constexpr float kCarGround = 0.2f;   // ground level sits this far (in car lengths) below the pivot

struct Lcg {
    uint32_t s;
    float Next() { s = s * 1664525u + 1013904223u; return (float)(s >> 8) / 16777216.0f; }
    float Range(float a, float b) { return a + (b - a) * Next(); }
};

} // namespace

void StampCapsule(Canvas& c, float x0, float y0, float x1, float y1, float r, bool erase)
{
    r = std::max(r, 0.6f);
    Paint(c, std::min(x0, x1) - r, std::min(y0, y1) - r, std::max(x0, x1) + r, std::max(y0, y1) + r, erase,
          [&](float x, float y) { return DistSeg(x, y, x0, y0, x1, y1) <= r; });
}

void StampRect(Canvas& c, float cx, float cy, float hw, float hh, float angleDeg, bool erase)
{
    const float ca = std::cos(angleDeg * kDeg), sa = std::sin(angleDeg * kDeg), R = std::sqrt(hw * hw + hh * hh) + 1;
    Paint(c, cx - R, cy - R, cx + R, cy + R, erase, [&](float x, float y) {
        const float dx = x - cx, dy = y - cy;
        const float lx = dx * ca + dy * sa, ly = -dx * sa + dy * ca;
        return std::fabs(lx) <= hw && std::fabs(ly) <= hh;
    });
}

void StampEllipse(Canvas& c, float cx, float cy, float rx, float ry, float angleDeg, bool erase)
{
    rx = std::max(rx, 0.7f); ry = std::max(ry, 0.7f);
    const float ca = std::cos(angleDeg * kDeg), sa = std::sin(angleDeg * kDeg), R = std::max(rx, ry) + 1;
    Paint(c, cx - R, cy - R, cx + R, cy + R, erase, [&](float x, float y) {
        const float dx = x - cx, dy = y - cy;
        const float lx = (dx * ca + dy * sa) / rx, ly = (-dx * sa + dy * ca) / ry;
        return lx * lx + ly * ly <= 1.0f;
    });
}

void StampWing(Canvas& c, float cx, float cy, float chord, float aoaDeg, float thickPct, float camberPct, bool erase)
{
    chord = std::max(chord, 6.0f);
    const float ca = std::cos(aoaDeg * kDeg), sa = std::sin(aoaDeg * kDeg), R = chord * 0.62f;
    const float t = thickPct * 0.01f, m = camberPct * 0.01f, minHalf = 1.3f / chord;
    Paint(c, cx - R, cy - R, cx + R, cy + R, erase, [&](float x, float y) {
        const float dx = x - cx, dy = y - cy;
        const float lx = dx * ca + dy * sa, ly = -dx * sa + dy * ca;
        const float xc = lx / chord + 0.5f;
        if (xc < 0.0f || xc > 1.0f) return false;
        const float yup = -ly / chord;
        const float ht = std::max(NacaHalfThick(xc, t), xc > 0.02f ? minHalf : 0.0f);
        return std::fabs(yup - NacaCamber(xc, m, 0.4f)) <= ht;
    });
}

void StampCar(Canvas& c, float cx, float cy, float len, float angleDeg, bool erase)
{
    len = std::max(len, 12.0f);
    const float ca = std::cos(angleDeg * kDeg), sa = std::sin(angleDeg * kDeg), R = len * 0.75f;
    Paint(c, cx - R, cy - R, cx + R, cy + R, erase, [&](float x, float y) {
        const float dx = x - cx, dy = y - cy;
        const float u = (dx * ca + dy * sa) / len + 0.5f, v = -(-dx * sa + dy * ca) / len + kCarGround;
        if (InPoly(kCarPoly, kCarN, u, v)) return true;
        const float w1x = u - 0.21f, w2x = u - 0.79f, wy = v - 0.075f;
        return w1x * w1x + wy * wy <= 0.078f * 0.078f || w2x * w2x + wy * wy <= 0.078f * 0.078f;
    });
}

std::vector<float> WingOutline(float cx, float cy, float chord, float aoaDeg, float thickPct, float camberPct)
{
    const float ca = std::cos(aoaDeg * kDeg), sa = std::sin(aoaDeg * kDeg);
    const float t = thickPct * 0.01f, m = camberPct * 0.01f;
    std::vector<float> out;
    auto add = [&](float x, float yup) {
        const float lx = (x - 0.5f) * chord, ly = -yup * chord;
        out.push_back(cx + lx * ca - ly * sa); out.push_back(cy + lx * sa + ly * ca);
    };
    const int n = 40;
    for (int i = 0; i <= n; ++i) { const float x = 0.5f - 0.5f * std::cos(3.14159265f * i / n); add(x, NacaCamber(x, m, 0.4f) + NacaHalfThick(x, t)); }
    for (int i = n - 1; i >= 1; --i) { const float x = 0.5f - 0.5f * std::cos(3.14159265f * i / n); add(x, NacaCamber(x, m, 0.4f) - NacaHalfThick(x, t)); }
    return out;
}

std::vector<float> CarOutline(float cx, float cy, float len, float angleDeg)
{
    const float ca = std::cos(angleDeg * kDeg), sa = std::sin(angleDeg * kDeg);
    std::vector<float> out;
    for (int i = 0; i < kCarN; ++i) {
        const float lx = (kCarPoly[i * 2] - 0.5f) * len, ly = -(kCarPoly[i * 2 + 1] - kCarGround) * len;
        out.push_back(cx + lx * ca - ly * sa); out.push_back(cy + lx * sa + ly * ca);
    }
    return out;
}

int FrontalRows(const Canvas& c)
{
    int rows = 0;
    for (int y = 0; y < c.H; ++y) {
        const uint8_t* r = &c.m[(size_t)y * c.W];
        for (int x = kInflowCols; x < c.W; ++x) if (r[x] > 127) { ++rows; break; }
    }
    return rows;
}

const char* PresetName(int p)
{
    static const char* n[] = { "Karman street", "Wing at AoA", "City skyline", "Porous block", "Nozzle / venturi", "Staggered pins", "Car", "Empty" };
    return n[std::clamp(p, 0, kPresetCount - 1)];
}

void LoadPreset(Canvas& c, int preset, float aoaDeg)
{
    std::fill(c.m.begin(), c.m.end(), (uint8_t)0);
    const float W = (float)c.W, H = (float)c.H;
    switch (preset) {
    case kPKarman:
        StampEllipse(c, W * 0.40f, H * 0.5f + 1.5f, H * 0.085f, H * 0.085f, 0, false);
        break;
    case kPWing:
        StampWing(c, W * 0.50f, H * 0.5f, H * 0.62f, aoaDeg, 12.0f, 3.0f, false);
        break;
    case kPCity: {
        Lcg r{ 12345u };
        float x = W * 0.36f;
        int i = 0;
        while (x < W * 0.93f) {
            const float w = r.Range(0.022f, 0.050f) * W;
            float h = r.Range(0.14f, 0.5f) * H;
            if (i % 5 == 2) h = r.Range(0.55f, 0.72f) * H;   // the odd tower
            StampRect(c, x + w * 0.5f, H - h * 0.5f, w * 0.5f, h * 0.5f + 1, 0, false);
            x += w + r.Range(0.010f, 0.020f) * W;
            ++i;
        }
        break;
    }
    case kPPorous: {
        Lcg r{ 777u };
        const float x0 = W * 0.46f, x1 = W * 0.68f, y0 = H * 0.2f, y1 = H * 0.8f;
        struct Disc { float x, y, r; };
        std::vector<Disc> d;
        for (int tries = 0; tries < 5000 && d.size() < 260; ++tries) {
            Disc q{ r.Range(x0, x1), r.Range(y0, y1), r.Range(0.010f, 0.024f) * H };
            bool ok = true;
            for (const Disc& o : d) { const float dx = o.x - q.x, dy = o.y - q.y, s = o.r + q.r + 0.012f * H; if (dx * dx + dy * dy < s * s) { ok = false; break; } }
            if (ok) d.push_back(q);
        }
        for (const Disc& o : d) StampEllipse(c, o.x, o.y, o.r, o.r, 0, false);
        break;
    }
    case kPNozzle: {
        const float xa = W * 0.30f, xb = W * 0.92f;
        for (int x = std::max(kInflowCols, (int)xa); x < std::min(c.W, (int)xb); ++x) {
            const float t = ((float)x + 0.5f - xa) / (xb - xa);
            const float bump = 0.5f - 0.5f * std::cos(6.2831853f * t);
            const float half = H * (0.5f - 0.34f * bump);
            const float top = H * 0.5f - half, bot = H * 0.5f + half;
            for (int y = 0; y < c.H; ++y) {
                float cov = 0;
                if (y + 1 <= top) cov = 1; else if (y < top) cov = top - y;
                if (y >= bot) cov = 1; else if (y + 1 > bot) cov = std::max(cov, y + 1 - bot);
                if (cov > 0) c.m[(size_t)y * c.W + x] = (uint8_t)(cov * 255.0f + 0.5f);
            }
        }
        break;
    }
    case kPPins: {
        for (int i = 0; i < 6; ++i)
            for (int j = -3; j <= 3; ++j) {
                const float y = H * 0.5f + (j * 0.16f + ((i & 1) ? 0.08f : 0.0f)) * H;
                if (y < H * 0.05f || y > H * 0.95f) continue;
                StampEllipse(c, W * (0.40f + 0.07f * i), y, H * 0.03f, H * 0.03f, 0, false);
            }
        break;
    }
    case kPCar: {
        const float len = H * 0.66f;
        const float ground = H * 0.9f;
        StampRect(c, W * 0.5f, ground + H * 0.05f + 1, W * 0.5f, H * 0.05f + 1, 0, false);
        // carry the road through the inflow columns, or the air entering below road level hits a dead end
        for (int y = 0; y < c.H; ++y)
            for (int x = 0; x < kInflowCols; ++x) c.m[(size_t)y * c.W + x] = c.m[(size_t)y * c.W + kInflowCols];
        StampCar(c, W * 0.58f, ground - kCarGround * len, len, 0, false);
        break;
    }
    default: break;
    }
}

} // namespace wt
