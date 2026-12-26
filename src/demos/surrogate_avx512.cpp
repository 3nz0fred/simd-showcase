// AVX-512F CPU tier for Neural Physics Surrogate (16 cells per ZMM register).
// Includes no STL headers on purpose (ODR safety across per-ISA TUs).
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "surrogate.h"

namespace {

static float quant_bits_scalar_a512(float x, float minN, float sub, float invSub, float maxV, uint32_t bias, uint32_t mask)
{
    uint32_t u;
    memcpy(&u, &x, 4);
    const uint32_t sign = u & 0x80000000u;
    const uint32_t au = u & 0x7FFFFFFFu;
    float ax;
    memcpy(&ax, &au, 4);
    if (!(ax < 1e30f)) return 0.0f;
    if (ax > maxV) ax = maxV;
    float q;
    if (ax < minN) {
        q = nearbyintf(ax * invSub) * sub;
    } else {
        uint32_t nu;
        memcpy(&nu, &ax, 4);
        nu = (nu + bias) & mask;
        memcpy(&q, &nu, 4);
    }
    uint32_t qu;
    memcpy(&qu, &q, 4);
    qu |= sign;
    float out;
    memcpy(&out, &qu, 4);
    return out;
}

static __m512 exp_ps_avx512(__m512 x)
{
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-20.0f)), _mm512_set1_ps(20.0f));
    const __m512 log2e = _mm512_set1_ps(1.4426950408889634f);
    const __m512 ln2hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 ln2lo = _mm512_set1_ps(1.4286068203094172e-6f);
    const __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(kf, ln2hi, x);
    r = _mm512_fnmadd_ps(kf, ln2lo, r);

    __m512 p = _mm512_set1_ps(1.0f / 120.0f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));

    __m512i ki = _mm512_cvtps_epi32(kf);
    ki = _mm512_slli_epi32(_mm512_add_epi32(ki, _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(ki));
}

static __m512 quant_bits_avx512(__m512 x, float minN, float sub, float invSub, float maxV, uint32_t bias, uint32_t mask)
{
    const __m512i xi = _mm512_castps_si512(x);
    const __m512i signMask = _mm512_set1_epi32((int)0x80000000u);
    const __m512i sign = _mm512_and_si512(xi, signMask);
    const __m512 ax = _mm512_castsi512_ps(_mm512_andnot_si512(signMask, xi));
    const __m512 clamped = _mm512_min_ps(ax, _mm512_set1_ps(maxV));

    const __m512 subQ = _mm512_mul_ps(
        _mm512_roundscale_ps(_mm512_mul_ps(clamped, _mm512_set1_ps(invSub)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
        _mm512_set1_ps(sub));
    const __m512i normU = _mm512_and_si512(
        _mm512_add_epi32(_mm512_castps_si512(clamped), _mm512_set1_epi32((int)bias)),
        _mm512_set1_epi32((int)mask));
    const __m512 normQ = _mm512_castsi512_ps(normU);

    const __mmask16 isSub = _mm512_cmp_ps_mask(clamped, _mm512_set1_ps(minN), _CMP_LT_OQ);
    const __m512 magQ = _mm512_mask_blend_ps(isSub, normQ, subQ);
    return _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(magQ), sign));
}

struct T {
    static constexpr int N = 16;
    using F = __m512;

    static F set1(float v) { return _mm512_set1_ps(v); }
    static F load(const float* p) { return _mm512_loadu_ps(p); }
    static void store(float* p, F v) { _mm512_storeu_ps(p, v); }

    static F add(F a, F b) { return _mm512_add_ps(a, b); }
    static F sub(F a, F b) { return _mm512_sub_ps(a, b); }
    static F mul(F a, F b) { return _mm512_mul_ps(a, b); }
    static F fmadd(F a, F b, F c) { return _mm512_fmadd_ps(a, b, c); }
    static F clamp(F v, F lo, F hi) { return _mm512_min_ps(_mm512_max_ps(v, lo), hi); }
    static float hsum(F v) { return _mm512_reduce_add_ps(v); }

    static F step_half(F keep, F half)
    {
        const __mmask16 m = _mm512_cmp_ps_mask(keep, half, _CMP_GT_OQ);
        return _mm512_maskz_mov_ps(m, _mm512_set1_ps(1.0f));
    }

    static float silu_scalar(float z)
    {
        float nz = -z;
        if (nz < -20.0f) nz = -20.0f;
        else if (nz > 20.0f) nz = 20.0f;
        return z / (1.0f + expf(nz));
    }

    static F silu(F z)
    {
        const __m512 nz = _mm512_sub_ps(_mm512_setzero_ps(), z);
        const __m512 denom = _mm512_add_ps(_mm512_set1_ps(1.0f), exp_ps_avx512(nz));
        return _mm512_div_ps(z, denom);
    }

    static float quant_scalar(float x, int mode, float scale)
    {
        if (mode == SurrogateK::kQuantFp16) {
            return quant_bits_scalar_a512(x, 6.103515625e-5f, 5.9604644775390625e-8f, 16777216.0f, 65504.0f, 0x1000u, 0xFFFFE000u);
        }
        if (mode == SurrogateK::kQuantFp8) {
            return quant_bits_scalar_a512(x, 0.015625f, 0.001953125f, 512.0f, 448.0f, 0x80000u, 0xFFF00000u);
        }
        if (mode == SurrogateK::kQuantFp4) {
            const float s = scale > 1e-6f ? scale : 1e-6f;
            return quant_bits_scalar_a512(x / s, 1.0f, 0.5f, 2.0f, 6.0f, 0x200000u, 0xFFC00000u) * s;
        }
        return x;
    }

    static F quant(F x, int mode, float scale)
    {
        if (mode == SurrogateK::kQuantFp16) {
            return quant_bits_avx512(x, 6.103515625e-5f, 5.9604644775390625e-8f, 16777216.0f, 65504.0f, 0x1000u, 0xFFFFE000u);
        }
        if (mode == SurrogateK::kQuantFp8) {
            return quant_bits_avx512(x, 0.015625f, 0.001953125f, 512.0f, 448.0f, 0x80000u, 0xFFF00000u);
        }
        if (mode == SurrogateK::kQuantFp4) {
            const float s = scale > 1e-6f ? scale : 1e-6f;
            const __m512 invS = _mm512_set1_ps(1.0f / s);
            const __m512 sV = _mm512_set1_ps(s);
            return _mm512_mul_ps(quant_bits_avx512(_mm512_mul_ps(x, invS), 1.0f, 0.5f, 2.0f, 6.0f, 0x200000u, 0xFFC00000u), sV);
        }
        return x;
    }
};

#define SURROGATE_SIMD_KERNEL
#include "surrogate.h"
} // namespace

namespace SurrogateK {

void InferRowsAvx512(const InferView& v, int y0, int y1)
{
    infer_rows(v, y0, y1);
    _mm256_zeroupper();
}

} // namespace SurrogateK
