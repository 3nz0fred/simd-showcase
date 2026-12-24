// Tier: AVX (2011, Sandy Bridge / Bulldozer) - 256-bit, 4 x FP64.
// AVX1 has no 256-bit integer ops and no FMA, so counters stay in FP64 lanes
// and multiply-add is two instructions. Compiled with /arch:AVX.
#include "kernels.h"
#include <immintrin.h>

namespace {
#include "kernel_template.inl"

struct VAvx {
    static constexpr int N = 4;
    using Real = __m256d; using Mask = __m256d; using Count = __m256d;
    static Real set1(double v) { return _mm256_set1_pd(v); }
    static Real ramp(double base, double step) {
        return _mm256_add_pd(_mm256_set1_pd(base),
                             _mm256_mul_pd(_mm256_set1_pd(step), _mm256_set_pd(3, 2, 1, 0)));
    }
    static Real add(Real a, Real b) { return _mm256_add_pd(a, b); }
    static Real sub(Real a, Real b) { return _mm256_sub_pd(a, b); }
    static Real mul(Real a, Real b) { return _mm256_mul_pd(a, b); }
    static Real fma(Real a, Real b, Real c) { return _mm256_add_pd(_mm256_mul_pd(a, b), c); }
    static Mask le(Real a, Real b) { return _mm256_cmp_pd(a, b, _CMP_LE_OQ); }
    static bool any(Mask m) { return _mm256_movemask_pd(m) != 0; }
    static Real sel(Mask m, Real a, Real b) { return _mm256_blendv_pd(b, a, m); }
    static Real abs(Real a) { return _mm256_andnot_pd(_mm256_set1_pd(-0.0), a); }
    static void storeReal(Real a, double* out) { _mm256_storeu_pd(out, a); }
    static Count czero() { return _mm256_setzero_pd(); }
    static Count inc(Count c, Mask m) { return _mm256_add_pd(c, _mm256_and_pd(m, _mm256_set1_pd(1.0))); }
    static void store(Count c, uint16_t* out) {
        alignas(16) int32_t v[4]; _mm_store_si128((__m128i*)v, _mm256_cvttpd_epi32(c));
        for (int k = 0; k < 4; ++k) out[k] = (uint16_t)v[k];
    }
};
}

void kernel_avx(const FractalParams& p, int x0, int y0, int w, int h, uint16_t* it)
{
    mandel_dispatch<VAvx>(p, x0, y0, w, h, it);
    _mm256_zeroupper();
}

void kernel_avx_ex(const FractalParams& p, const FractalVariant& v, int x0, int y0, int w, int h, uint32_t* out)
{
    fractal_dispatch<VAvx>(p, v, x0, y0, w, h, out);
    _mm256_zeroupper();
}
