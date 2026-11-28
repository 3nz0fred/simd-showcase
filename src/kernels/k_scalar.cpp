// Tier 0: plain scalar FP64 (x86-64 baseline: scalar SSE2 instructions, one lane).
#include "kernels.h"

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
    static Count czero() { return 0; }
    static Count inc(Count c, Mask m) { return c + (m ? 1u : 0u); }
    static void store(Count c, uint16_t* out) { out[0] = (uint16_t)c; }
};
}

void kernel_scalar(const FractalParams& p, int x0, int y0, int w, int h, uint16_t* it)
{
    mandel_dispatch<VScalar>(p, x0, y0, w, h, it);
}
