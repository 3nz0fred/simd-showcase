// Tier: SSE (1999) - 128-bit, 4 x FP32. SSE1 has no integer SIMD, so the
// iteration counters are kept as floats too, exactly as you'd have done on a P3.
#include "kernels.h"
#include <xmmintrin.h>

namespace {
#include "kernel_template.inl"

struct VSse {
    static constexpr int N = 4;
    using Real = __m128; using Mask = __m128; using Count = __m128;
    static Real set1(double v) { return _mm_set1_ps((float)v); }
    static Real ramp(double base, double step) {
        return _mm_add_ps(_mm_set1_ps((float)base),
                          _mm_mul_ps(_mm_set1_ps((float)step), _mm_set_ps(3, 2, 1, 0)));
    }
    static Real add(Real a, Real b) { return _mm_add_ps(a, b); }
    static Real sub(Real a, Real b) { return _mm_sub_ps(a, b); }
    static Real mul(Real a, Real b) { return _mm_mul_ps(a, b); }
    static Real fma(Real a, Real b, Real c) { return _mm_add_ps(_mm_mul_ps(a, b), c); }
    static Mask le(Real a, Real b) { return _mm_cmple_ps(a, b); }
    static bool any(Mask m) { return _mm_movemask_ps(m) != 0; }
    static Count czero() { return _mm_setzero_ps(); }
    static Count inc(Count c, Mask m) { return _mm_add_ps(c, _mm_and_ps(m, _mm_set1_ps(1.0f))); }
    static void store(Count c, uint16_t* out) {
        alignas(16) float f[4]; _mm_store_ps(f, c);
        for (int k = 0; k < 4; ++k) out[k] = (uint16_t)f[k];
    }
};
}

void kernel_sse(const FractalParams& p, int x0, int y0, int w, int h, uint16_t* it)
{
    mandel_dispatch<VSse>(p, x0, y0, w, h, it);
}
