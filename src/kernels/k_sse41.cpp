// Tier: SSE4.1 (2007, Penryn / Bulldozer). 2 x FP64 like SSE2, but escaped
// lanes are frozen with BLENDVPD (so they never run off to infinity) and the
// "any lane still alive?" test is a single PTEST.
#include "kernels.h"
#include <smmintrin.h>

namespace {
#include "kernel_template.inl"

struct VSse41 {
    static constexpr int N = 2;
    using Real = __m128d; using Mask = __m128d; using Count = __m128i;
    static Real set1(double v) { return _mm_set1_pd(v); }
    static Real ramp(double base, double step) { return _mm_set_pd(base + step, base); }
    static Real add(Real a, Real b) { return _mm_add_pd(a, b); }
    static Real sub(Real a, Real b) { return _mm_sub_pd(a, b); }
    static Real mul(Real a, Real b) { return _mm_mul_pd(a, b); }
    static Real fma(Real a, Real b, Real c) { return _mm_add_pd(_mm_mul_pd(a, b), c); }
    static Mask le(Real a, Real b) { return _mm_cmple_pd(a, b); }
    static bool any(Mask m) { const __m128i mi = _mm_castpd_si128(m); return !_mm_testz_si128(mi, mi); }   // PTEST
    static Real sel(Mask m, Real a, Real b) { return _mm_blendv_pd(b, a, m); }
    static Real abs(Real a) { return _mm_andnot_pd(_mm_set1_pd(-0.0), a); }
    static void storeReal(Real a, double* out) { _mm_storeu_pd(out, a); }
    static Count czero() { return _mm_setzero_si128(); }
    static Count inc(Count c, Mask m) { return _mm_sub_epi64(c, _mm_castpd_si128(m)); }
    static Real keep(Mask m, Real n, Real o) { return _mm_blendv_pd(o, n, m); }                            // BLENDVPD
    static void store(Count c, uint16_t* out) {
        out[0] = (uint16_t)_mm_extract_epi64(c, 0);                                                         // PEXTRQ
        out[1] = (uint16_t)_mm_extract_epi64(c, 1);
    }
};
}

void kernel_sse41(const FractalParams& p, int x0, int y0, int w, int h, uint16_t* it)
{
    mandel_dispatch<VSse41>(p, x0, y0, w, h, it);
}

void kernel_sse41_ex(const FractalParams& p, const FractalVariant& v, int x0, int y0, int w, int h, uint32_t* out)
{
    fractal_dispatch<VSse41>(p, v, x0, y0, w, h, out);
}
