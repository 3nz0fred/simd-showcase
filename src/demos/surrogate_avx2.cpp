// AVX2 + FMA CPU tier for Neural Physics Surrogate (8 cells per YMM register).
// Includes no STL headers on purpose (ODR safety across per-ISA TUs).
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "surrogate.h"

namespace {

static float quant_bits_scalar_a2(float x, float minN, float sub, float invSub, float maxV, uint32_t bias, uint32_t mask)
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

static __m256 exp_ps_avx2(__m256 x)
{
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-20.0f)), _mm256_set1_ps(20.0f));
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2lo = _mm256_set1_ps(1.4286068203094172e-6f);
    const __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(kf, ln2hi, x);
    r = _mm256_fnmadd_ps(kf, ln2lo, r);

    __m256 p = _mm256_set1_ps(1.0f / 120.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));

    __m256i ki = _mm256_cvtps_epi32(kf);
    ki = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(ki));
}

static __m256 quant_bits_avx2(__m256 x, float minN, float sub, float invSub, float maxV, uint32_t bias, uint32_t mask)
{
    const __m256 signMask = _mm256_castsi256_ps(_mm256_set1_epi32((int)0x80000000u));
    const __m256 sign = _mm256_and_ps(x, signMask);
    const __m256 ax = _mm256_andnot_ps(signMask, x);
    const __m256 clamped = _mm256_min_ps(ax, _mm256_set1_ps(maxV));

    const __m256 subQ = _mm256_mul_ps(
        _mm256_round_ps(_mm256_mul_ps(clamped, _mm256_set1_ps(invSub)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
        _mm256_set1_ps(sub));
    const __m256i normU = _mm256_and_si256(
        _mm256_add_epi32(_mm256_castps_si256(clamped), _mm256_set1_epi32((int)bias)),
        _mm256_set1_epi32((int)mask));
    const __m256 normQ = _mm256_castsi256_ps(normU);

    const __m256 isSub = _mm256_cmp_ps(clamped, _mm256_set1_ps(minN), _CMP_LT_OQ);
    const __m256 magQ = _mm256_blendv_ps(normQ, subQ, isSub);
    return _mm256_or_ps(magQ, sign);
}

struct T {
    static constexpr int N = 8;
    using F = __m256;

    static F set1(float v) { return _mm256_set1_ps(v); }
    static F load(const float* p) { return _mm256_loadu_ps(p); }
    static void store(float* p, F v) { _mm256_storeu_ps(p, v); }

    static F add(F a, F b) { return _mm256_add_ps(a, b); }
    static F sub(F a, F b) { return _mm256_sub_ps(a, b); }
    static F mul(F a, F b) { return _mm256_mul_ps(a, b); }
    static F fmadd(F a, F b, F c) { return _mm256_fmadd_ps(a, b, c); }
    static F clamp(F v, F lo, F hi) { return _mm256_min_ps(_mm256_max_ps(v, lo), hi); }

    static float hsum(F v)
    {
        __m128 lo = _mm256_castps256_ps128(v);
        __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        return _mm_cvtss_f32(s);
    }

    static F step_half(F keep, F half)
    {
        const __m256 m = _mm256_cmp_ps(keep, half, _CMP_GT_OQ);
        return _mm256_and_ps(m, _mm256_set1_ps(1.0f));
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
        const __m256 nz = _mm256_sub_ps(_mm256_setzero_ps(), z);
        const __m256 denom = _mm256_add_ps(_mm256_set1_ps(1.0f), exp_ps_avx2(nz));
        return _mm256_div_ps(z, denom);
    }

    static float quant_scalar(float x, int mode, float scale)
    {
        if (mode == SurrogateK::kQuantFp16) {
            return quant_bits_scalar_a2(x, 6.103515625e-5f, 5.9604644775390625e-8f, 16777216.0f, 65504.0f, 0x1000u, 0xFFFFE000u);
        }
        if (mode == SurrogateK::kQuantFp8) {
            return quant_bits_scalar_a2(x, 0.015625f, 0.001953125f, 512.0f, 448.0f, 0x80000u, 0xFFF00000u);
        }
        if (mode == SurrogateK::kQuantFp4) {
            const float s = scale > 1e-6f ? scale : 1e-6f;
            return quant_bits_scalar_a2(x / s, 1.0f, 0.5f, 2.0f, 6.0f, 0x200000u, 0xFFC00000u) * s;
        }
        return x;
    }

    static F quant(F x, int mode, float scale)
    {
        if (mode == SurrogateK::kQuantFp16) {
            return quant_bits_avx2(x, 6.103515625e-5f, 5.9604644775390625e-8f, 16777216.0f, 65504.0f, 0x1000u, 0xFFFFE000u);
        }
        if (mode == SurrogateK::kQuantFp8) {
            return quant_bits_avx2(x, 0.015625f, 0.001953125f, 512.0f, 448.0f, 0x80000u, 0xFFF00000u);
        }
        if (mode == SurrogateK::kQuantFp4) {
            const float s = scale > 1e-6f ? scale : 1e-6f;
            const __m256 invS = _mm256_set1_ps(1.0f / s);
            const __m256 sV = _mm256_set1_ps(s);
            return _mm256_mul_ps(quant_bits_avx2(_mm256_mul_ps(x, invS), 1.0f, 0.5f, 2.0f, 6.0f, 0x200000u, 0xFFC00000u), sV);
        }
        return x;
    }
};

#define SURROGATE_SIMD_KERNEL
#include "surrogate.h"
} // namespace

namespace SurrogateK {

void InferRowsAvx2(const InferView& v, int y0, int y1)
{
    infer_rows(v, y0, y1);
    _mm256_zeroupper();
}

} // namespace SurrogateK
