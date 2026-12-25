// AVX-512 CPU tier for Black Hole geodesic ray tracing (16 rays per ZMM register in FP32).
// Uses __mmask16 opmask active-ray tracking with early exit when all 16 lanes finish.
// Includes no STL headers on purpose (ODR safety across per-ISA TUs).
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include "blackhole.h"

namespace {
struct T {
    static constexpr int N = 16;
    using F = __m512;
    using I = __m512i;
    using M = __mmask16;

    static F set1(float v) { return _mm512_set1_ps(v); }
    static I set1_i(int32_t v) { return _mm512_set1_epi32(v); }
    static I iota() { return _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15); }

    static F add(F a, F b) { return _mm512_add_ps(a, b); }
    static F sub(F a, F b) { return _mm512_sub_ps(a, b); }
    static F mul(F a, F b) { return _mm512_mul_ps(a, b); }
    static F div(F a, F b) { return _mm512_div_ps(a, b); }
    static F fmadd(F a, F b, F c) { return _mm512_fmadd_ps(a, b, c); }
    static F fnmadd(F a, F b, F c) { return _mm512_fnmadd_ps(a, b, c); }
    static F min(F a, F b) { return _mm512_min_ps(a, b); }
    static F max(F a, F b) { return _mm512_max_ps(a, b); }
    static F abs(F a) { return _mm512_abs_ps(a); }
    static F sqrt(F a) { return _mm512_sqrt_ps(a); }
    static F inv_sqrt(F a) {
        F y = _mm512_rsqrt14_ps(a);
        F half = _mm512_set1_ps(0.5f);
        F threeHalf = _mm512_set1_ps(1.5f);
        return _mm512_mul_ps(y, _mm512_fnmadd_ps(_mm512_mul_ps(half, a), _mm512_mul_ps(y, y), threeHalf));
    }
    static F floor(F a) { return _mm512_roundscale_ps(a, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC); }

    static I to_int(F a) { return _mm512_cvttps_epi32(a); }
    static F to_float(I a) { return _mm512_cvtepi32_ps(a); }
    static I bitcast_i(F a) { return _mm512_castps_si512(a); }
    static F bitcast_f(I a) { return _mm512_castsi512_ps(a); }

    static I add_i(I a, I b) { return _mm512_add_epi32(a, b); }
    static I sub_i(I a, I b) { return _mm512_sub_epi32(a, b); }
    static I mul_i(I a, I b) { return _mm512_mullo_epi32(a, b); }
    static I xor_i(I a, I b) { return _mm512_xor_si512(a, b); }
    static I and_i(I a, I b) { return _mm512_and_si512(a, b); }
    static I or_i(I a, I b) { return _mm512_or_si512(a, b); }
    static I shl_i(I a, int s) { return _mm512_slli_epi32(a, s); }
    static I shr_i(I a, int s) { return _mm512_srli_epi32(a, s); }
    static I clamp_i(I a, int lo, int hi) {
        return _mm512_min_epi32(_mm512_max_epi32(a, _mm512_set1_epi32(lo)), _mm512_set1_epi32(hi));
    }

    static M mask_all() { return (M)0xFFFFu; }
    static M mask_none() { return (M)0u; }
    static M cmp_lt(F a, F b) { return _mm512_cmp_ps_mask(a, b, _CMP_LT_OQ); }
    static M cmp_le(F a, F b) { return _mm512_cmp_ps_mask(a, b, _CMP_LE_OQ); }
    static M cmp_gt(F a, F b) { return _mm512_cmp_ps_mask(a, b, _CMP_GT_OQ); }
    static M cmp_ge(F a, F b) { return _mm512_cmp_ps_mask(a, b, _CMP_GE_OQ); }
    static M and_m(M a, M b) { return (M)(a & b); }
    static M or_m(M a, M b) { return (M)(a | b); }
    static M andnot_m(M a, M b) { return (M)((~a) & b); }
    static F select(M m, F t, F f) { return _mm512_mask_blend_ps(m, f, t); }
    static I select_i(M m, I t, I f) { return _mm512_mask_blend_epi32(m, f, t); }
    static bool any(M m) { return m != 0; }
    static M lane_lt_i(I a, int b) { return _mm512_cmplt_epi32_mask(a, _mm512_set1_epi32(b)); }

    static F gather_pal(const float* tbl, I idx) {
        return _mm512_i32gather_ps(idx, tbl, 4);
    }

    static void pack_store_rgba(uint32_t* dst, M active, F r, F g, F b) {
        F zero = _mm512_setzero_ps();
        F one = _mm512_set1_ps(1.0f);
        F s = _mm512_set1_ps(255.0f);
        F half = _mm512_set1_ps(0.5f);
        I ri = _mm512_cvttps_epi32(_mm512_fmadd_ps(_mm512_min_ps(_mm512_max_ps(r, zero), one), s, half));
        I gi = _mm512_cvttps_epi32(_mm512_fmadd_ps(_mm512_min_ps(_mm512_max_ps(g, zero), one), s, half));
        I bi = _mm512_cvttps_epi32(_mm512_fmadd_ps(_mm512_min_ps(_mm512_max_ps(b, zero), one), s, half));
        I px = _mm512_or_si512(ri, _mm512_or_si512(_mm512_slli_epi32(gi, 8),
               _mm512_or_si512(_mm512_slli_epi32(bi, 16), _mm512_set1_epi32((int32_t)0xFF000000u))));
        _mm512_mask_storeu_epi32(dst, active, px);
    }
};

#include "blackhole_kernel.inl"
} // namespace

namespace BlackHoleK {
void TraceTileAvx512(const Job& job, int tileX, int tileY)
{
    trace_tile(job, tileX, tileY);
    _mm256_zeroupper();
}
} // namespace BlackHoleK
