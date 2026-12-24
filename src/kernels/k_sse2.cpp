// Tier: SSE2 (2000) - 128-bit, 2 x FP64, plus integer SIMD for the counters.
#include "kernels.h"
#include <emmintrin.h>

namespace {
#include "kernel_template.inl"

struct VSse2 {
    static constexpr int N = 2;
    using Real = __m128d; using Mask = __m128d; using Count = __m128i;
    static Real set1(double v) { return _mm_set1_pd(v); }
    static Real ramp(double base, double step) { return _mm_set_pd(base + step, base); }
    static Real add(Real a, Real b) { return _mm_add_pd(a, b); }
    static Real sub(Real a, Real b) { return _mm_sub_pd(a, b); }
    static Real mul(Real a, Real b) { return _mm_mul_pd(a, b); }
    static Real fma(Real a, Real b, Real c) { return _mm_add_pd(_mm_mul_pd(a, b), c); }
    static Mask le(Real a, Real b) { return _mm_cmple_pd(a, b); }
    static bool any(Mask m) { return _mm_movemask_pd(m) != 0; }
    static Real sel(Mask m, Real a, Real b) { return _mm_or_pd(_mm_and_pd(m, a), _mm_andnot_pd(m, b)); }
    static Real abs(Real a) { return _mm_andnot_pd(_mm_set1_pd(-0.0), a); }
    static void storeReal(Real a, double* out) { _mm_storeu_pd(out, a); }
    static Count czero() { return _mm_setzero_si128(); }
    // Mask lanes are all-ones (-1): subtracting them adds 1.
    static Count inc(Count c, Mask m) { return _mm_sub_epi64(c, _mm_castpd_si128(m)); }
    static void store(Count c, uint16_t* out) {
        alignas(16) int64_t v[2]; _mm_store_si128((__m128i*)v, c);
        out[0] = (uint16_t)v[0]; out[1] = (uint16_t)v[1];
    }
};
}

void kernel_sse2(const FractalParams& p, int x0, int y0, int w, int h, uint16_t* it)
{
    mandel_dispatch<VSse2>(p, x0, y0, w, h, it);
}

void kernel_sse2_ex(const FractalParams& p, const FractalVariant& v, int x0, int y0, int w, int h, uint32_t* out)
{
    fractal_dispatch<VSse2>(p, v, x0, y0, w, h, out);
}
