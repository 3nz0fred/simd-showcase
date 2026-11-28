// Tier: AVX-512VL at 256 bits. AVX-512's opmask registers and masked
// operations applied to YMM registers - the "prefer-vector-width=256" style
// compilers used on Skylake-SP/Ice Lake to dodge the 512-bit frequency
// penalty. Same 4 lanes as AVX2, but with k-mask escape tests and masked adds.
// Compiled with /arch:AVX512.
#include "kernels.h"
#include <immintrin.h>

namespace {
#include "kernel_template.inl"

struct VAvx512Vl {
    static constexpr int N = 4;
    using Real = __m256d; using Mask = __mmask8; using Count = __m256i;
    static Real set1(double v) { return _mm256_set1_pd(v); }
    static Real ramp(double base, double step) {
        return _mm256_fmadd_pd(_mm256_set1_pd(step), _mm256_set_pd(3, 2, 1, 0), _mm256_set1_pd(base));
    }
    static Real add(Real a, Real b) { return _mm256_add_pd(a, b); }
    static Real sub(Real a, Real b) { return _mm256_sub_pd(a, b); }
    static Real mul(Real a, Real b) { return _mm256_mul_pd(a, b); }
    static Real fma(Real a, Real b, Real c) { return _mm256_fmadd_pd(a, b, c); }
    static Mask le(Real a, Real b) { return _mm256_cmp_pd_mask(a, b, _CMP_LE_OQ); }               // k-mask from YMM
    static bool any(Mask m) { return m != 0; }
    static Count czero() { return _mm256_setzero_si256(); }
    static Count inc(Count c, Mask m) { return _mm256_mask_add_epi64(c, m, c, _mm256_set1_epi64x(1)); }
    static void store(Count c, uint16_t* out) {
        _mm_storel_epi64((__m128i*)out, _mm256_cvtepi64_epi16(c));                                  // VPMOVQW ymm
    }
};
}

void kernel_avx512vl(const FractalParams& p, int x0, int y0, int w, int h, uint16_t* it)
{
    mandel_dispatch<VAvx512Vl>(p, x0, y0, w, h, it);
    _mm256_zeroupper();
}
