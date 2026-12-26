// Tier: AVX-512 FP16 (2023 Sapphire Rapids+) - compiled /arch:AVX512.
// Native half-precision vector maths: 32 x FP16 lanes per 512-bit ZMM register.
#include "kernels.h"
#include <immintrin.h>

namespace {
#include "kernel_template.inl"

struct VAvx512Fp16 {
    static constexpr int N = 32;
    using Real = __m512h;
    using Mask = __mmask32;
    using Count = __m512i;

    static Real set1(double v) {
        // MSVC does not expose _mm512_set1_ph(short float), so convert once via VCVTPS2PH and broadcast 16 bits.
        const __m128i h = _mm_cvtps_ph(_mm_set_ss((float)v), _MM_FROUND_TO_NEAREST_INT);
        return _mm512_castsi512_ph(_mm512_broadcastw_epi16(h));
    }

    static Real ramp(double base, double step) {
        const __m512 idx0 = _mm512_set_ps(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        const __m512 idx1 = _mm512_set_ps(31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16);
        const __m512 b = _mm512_set1_ps((float)base);
        const __m512 s = _mm512_set1_ps((float)step);
        const __m256i lo = _mm512_cvtps_ph(_mm512_fmadd_ps(s, idx0, b), _MM_FROUND_TO_NEAREST_INT);
        const __m256i hi = _mm512_cvtps_ph(_mm512_fmadd_ps(s, idx1, b), _MM_FROUND_TO_NEAREST_INT);
        return _mm512_castsi512_ph(_mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1));
    }

    static Real add(Real a, Real b) { return _mm512_add_ph(a, b); }
    static Real sub(Real a, Real b) { return _mm512_sub_ph(a, b); }
    static Real mul(Real a, Real b) { return _mm512_mul_ph(a, b); }
    static Real fma(Real a, Real b, Real c) { return _mm512_fmadd_ph(a, b, c); }
    static Mask le(Real a, Real b) { return _mm512_cmp_ph_mask(a, b, _CMP_LE_OQ); }
    static bool any(Mask m) { return m != 0; }
    static Real sel(Mask m, Real a, Real b) { return _mm512_mask_blend_ph(m, b, a); }
    // Freeze escaped lanes so zr^2 - zi^2 never diverges to Inf - Inf -> NaN in half precision.
    static Real keep(Mask m, Real n, Real o) { return _mm512_mask_blend_ph(m, o, n); }
    static Real abs(Real a) {
        return _mm512_castsi512_ph(_mm512_and_epi32(_mm512_castph_si512(a), _mm512_set1_epi32(0x7FFF7FFF)));
    }
    static void storeReal(Real, double*) {}   // FP16 path is counts-only (no smooth colouring)
    static Count czero() { return _mm512_setzero_si512(); }
    static Count inc(Count c, Mask m) { return _mm512_mask_add_epi16(c, m, c, _mm512_set1_epi16(1)); }
    static void store(Count c, uint16_t* out) { _mm512_storeu_si512(out, c); }
};
}

void kernel_avx512_fp16(const FractalParams& p, int x0, int y0, int w, int h, uint16_t* it)
{
    FractalParams cp = p;
    if (cp.maxIter > 65535) cp.maxIter = 65535;
    mandel_dispatch<VAvx512Fp16>(cp, x0, y0, w, h, it);
    _mm256_zeroupper();
}

void kernel_avx512_fp16_ex(const FractalParams& p, const FractalVariant& v, int x0, int y0, int w, int h, uint32_t* out)
{
    FractalParams cp = p;
    if (cp.maxIter > 65535) cp.maxIter = 65535;
    FractalVariant fv = v;
    fv.smooth = 0;   // bailout 65536 overflows FP16 (max 65504); counts-only
    fractal_dispatch<VAvx512Fp16>(cp, fv, x0, y0, w, h, out);
    _mm256_zeroupper();
}
