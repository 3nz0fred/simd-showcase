// Tier 0: plain scalar FP64 (x86-64 baseline: scalar SSE2 instructions, one lane).
#include "kernels.h"
#include <math.h>

namespace {
#include "kernel_template.inl"

struct VScalar {
    static constexpr int N = 1;
    using Real = double; using Mask = bool; using Count = uint32_t;
    static Real set1(double v) { return v; }
    static Real ramp(double base, double) { return base; }
    static Real add(Real a, Real b) { return a + b; }
    static Real sub(Real a, Real b) { return a - b; }
    static Real mul(Real a, Real b) { return a * b; }
    static Real fma(Real a, Real b, Real c) { return a * b + c; }
    static Mask le(Real a, Real b) { return a <= b; }
    static bool any(Mask m) { return m; }
    static Real sel(Mask m, Real a, Real b) { return m ? a : b; }
    static Real abs(Real a) { return a < 0 ? -a : a; }
    static void storeReal(Real a, double* out) { out[0] = a; }
    static Count czero() { return 0; }
    static Count inc(Count c, Mask m) { return c + (m ? 1u : 0u); }
    static void store(Count c, uint16_t* out) { out[0] = (uint16_t)c; }
};
}

void kernel_scalar(const FractalParams& p, int x0, int y0, int w, int h, uint16_t* it)
{
    mandel_dispatch<VScalar>(p, x0, y0, w, h, it);
}

void kernel_scalar_ex(const FractalParams& p, const FractalVariant& v, int x0, int y0, int w, int h, uint32_t* out)
{
    fractal_dispatch<VScalar>(p, v, x0, y0, w, h, out);
}

uint32_t fractal_pack_smooth(uint32_t count, double mag2, int formula)
{
    // count + 1 - log_p(ln|z| / ln 256): continuous across the bands for z^p.
    const double p = formula == kMultibrot3 ? 3.0 : (formula == kMultibrot4 ? 4.0 : 2.0);
    double f = 1.0 - log(log(mag2) / log(65536.0)) / log(p);
    if (!(f >= 0.0)) f = 0.0;          // also catches NaN
    if (f > 1.0) f = 1.0;
    return count | ((uint32_t)(f * 65535.0 + 0.5) << 16);
}
