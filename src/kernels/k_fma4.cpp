// Tier: FMA4 (2011, AMD Bulldozer / Piledriver only). AMD's four-operand
// fused multiply-add (d = a*b + c with a separate destination), which lost the
// standards battle to Intel's three-operand FMA3. Bulldozer-family CPUs had
// AVX1 only, so counters stay in FP64 lanes as in the AVX tier. Zen 1/2 can
// still execute FMA4 despite not advertising it; we only dispatch when CPUID
// says so. Compiled with /arch:AVX.
#include "kernels.h"
#include <immintrin.h>
#include <ammintrin.h>

namespace {
#include "kernel_template.inl"

struct VFma4 {
    static constexpr int N = 4;
    using Real = __m256d; using Mask = __m256d; using Count = __m256d;
    static Real set1(double v) { return _mm256_set1_pd(v); }
    static Real ramp(double base, double step) {
        return _mm256_macc_pd(_mm256_set1_pd(step), _mm256_set_pd(3, 2, 1, 0), _mm256_set1_pd(base));
    }
    static Real add(Real a, Real b) { return _mm256_add_pd(a, b); }
    static Real sub(Real a, Real b) { return _mm256_sub_pd(a, b); }
    static Real mul(Real a, Real b) { return _mm256_mul_pd(a, b); }
    static Real fma(Real a, Real b, Real c) { return _mm256_macc_pd(a, b, c); }                 // VFMADDPD (FMA4)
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

void kernel_fma4(const FractalParams& p, int x0, int y0, int w, int h, uint16_t* it)
{
    mandel_dispatch<VFma4>(p, x0, y0, w, h, it);
    _mm256_zeroupper();
}

void kernel_fma4_ex(const FractalParams& p, const FractalVariant& v, int x0, int y0, int w, int h, uint32_t* out)
{
    fractal_dispatch<VFma4>(p, v, x0, y0, w, h, out);
    _mm256_zeroupper();
}
