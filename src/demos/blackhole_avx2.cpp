// AVX2 + FMA CPU tier for Black Hole geodesic ray tracing (8 rays per YMM register in FP32).
// Uses _mm256_blendv_ps and _mm256_movemask_ps active-lane tracking with early exit.
// Includes no STL headers on purpose (ODR safety across per-ISA TUs).
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include "blackhole.h"

namespace {
struct T {
    static constexpr int N = 8;
    using F = __m256;
    using I = __m256i;
    using M = __m256;

    static F set1(float v) { return _mm256_set1_ps(v); }
    static I set1_i(int32_t v) { return _mm256_set1_epi32(v); }
    static I iota() { return _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7); }

    static F add(F a, F b) { return _mm256_add_ps(a, b); }
    static F sub(F a, F b) { return _mm256_sub_ps(a, b); }
    static F mul(F a, F b) { return _mm256_mul_ps(a, b); }
    static F div(F a, F b) { return _mm256_div_ps(a, b); }
    static F fmadd(F a, F b, F c) { return _mm256_fmadd_ps(a, b, c); }
    static F fnmadd(F a, F b, F c) { return _mm256_fnmadd_ps(a, b, c); }
    static F min(F a, F b) { return _mm256_min_ps(a, b); }
    static F max(F a, F b) { return _mm256_max_ps(a, b); }
    static F abs(F a) { return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), a); }
    static F sqrt(F a) { return _mm256_sqrt_ps(a); }
    static F inv_sqrt(F a) {
        F y = _mm256_rsqrt_ps(a);
        // 1 Newton-Raphson refinement step for full FP32 precision
        F half = _mm256_set1_ps(0.5f);
        F threeHalf = _mm256_set1_ps(1.5f);
        return _mm256_mul_ps(y, _mm256_fnmadd_ps(_mm256_mul_ps(half, a), _mm256_mul_ps(y, y), threeHalf));
    }
    static F floor(F a) { return _mm256_floor_ps(a); }

    static I to_int(F a) { return _mm256_cvttps_epi32(a); }
    static F to_float(I a) { return _mm256_cvtepi32_ps(a); }
    static I bitcast_i(F a) { return _mm256_castps_si256(a); }
    static F bitcast_f(I a) { return _mm256_castsi256_ps(a); }

    static I add_i(I a, I b) { return _mm256_add_epi32(a, b); }
    static I sub_i(I a, I b) { return _mm256_sub_epi32(a, b); }
    static I mul_i(I a, I b) { return _mm256_mullo_epi32(a, b); }
    static I xor_i(I a, I b) { return _mm256_xor_si256(a, b); }
    static I and_i(I a, I b) { return _mm256_and_si256(a, b); }
    static I or_i(I a, I b) { return _mm256_or_si256(a, b); }
    static I shl_i(I a, int s) { return _mm256_slli_epi32(a, s); }
    static I shr_i(I a, int s) { return _mm256_srli_epi32(a, s); }
    static I clamp_i(I a, int lo, int hi) {
        return _mm256_min_epi32(_mm256_max_epi32(a, _mm256_set1_epi32(lo)), _mm256_set1_epi32(hi));
    }

    static M mask_all() { return _mm256_castsi256_ps(_mm256_set1_epi32(-1)); }
    static M mask_none() { return _mm256_setzero_ps(); }
    static M cmp_lt(F a, F b) { return _mm256_cmp_ps(a, b, _CMP_LT_OQ); }
    static M cmp_le(F a, F b) { return _mm256_cmp_ps(a, b, _CMP_LE_OQ); }
    static M cmp_gt(F a, F b) { return _mm256_cmp_ps(a, b, _CMP_GT_OQ); }
    static M cmp_ge(F a, F b) { return _mm256_cmp_ps(a, b, _CMP_GE_OQ); }
    static M and_m(M a, M b) { return _mm256_and_ps(a, b); }
    static M or_m(M a, M b) { return _mm256_or_ps(a, b); }
    static M andnot_m(M a, M b) { return _mm256_andnot_ps(a, b); }
    static F select(M m, F t, F f) { return _mm256_blendv_ps(f, t, m); }
    static I select_i(M m, I t, I f) {
        return _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(f), _mm256_castsi256_ps(t), m));
    }
    static bool any(M m) { return _mm256_movemask_ps(m) != 0; }
    static M lane_lt_i(I a, int b) {
        return _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(b), a));
    }

    static F gather_pal(const float* tbl, I idx) {
        return _mm256_i32gather_ps(tbl, idx, 4);
    }

    static void pack_store_rgba(uint32_t* dst, M active, F r, F g, F b) {
        F zero = _mm256_setzero_ps();
        F one = _mm256_set1_ps(1.0f);
        F s = _mm256_set1_ps(255.0f);
        F half = _mm256_set1_ps(0.5f);
        I ri = _mm256_cvttps_epi32(_mm256_fmadd_ps(_mm256_min_ps(_mm256_max_ps(r, zero), one), s, half));
        I gi = _mm256_cvttps_epi32(_mm256_fmadd_ps(_mm256_min_ps(_mm256_max_ps(g, zero), one), s, half));
        I bi = _mm256_cvttps_epi32(_mm256_fmadd_ps(_mm256_min_ps(_mm256_max_ps(b, zero), one), s, half));
        I px = _mm256_or_si256(ri, _mm256_or_si256(_mm256_slli_epi32(gi, 8),
               _mm256_or_si256(_mm256_slli_epi32(bi, 16), _mm256_set1_epi32((int32_t)0xFF000000u))));
        _mm256_maskstore_epi32((int*)dst, _mm256_castps_si256(active), px);
    }
};

#include "blackhole_kernel.inl"
} // namespace

namespace BlackHoleK {
void TraceTileAvx2(const Job& job, int tileX, int tileY)
{
    trace_tile(job, tileX, tileY);
    _mm256_zeroupper();
}
} // namespace BlackHoleK
