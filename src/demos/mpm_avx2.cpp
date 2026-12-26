// AVX2 + FMA CPU tier for Material Lab (MLS-MPM, 8 particles / grid nodes per YMM register).
// Includes no STL headers on purpose (ODR safety across per-ISA TUs).
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include "mpm.h"

namespace {
struct T {
    static constexpr int N = 8;
    using F = __m256;
    using I = __m256i;
    using M = __m256;

    static F set1(float v) { return _mm256_set1_ps(v); }
    static I set1_i(int32_t v) { return _mm256_set1_epi32(v); }
    static I iota() { return _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7); }

    static F load(const float* p) { return _mm256_loadu_ps(p); }
    static void store(float* p, F v) { _mm256_storeu_ps(p, v); }
    static F mask_load(const float* p, M m) { return _mm256_maskload_ps(p, _mm256_castps_si256(m)); }
    static void mask_store(float* p, M m, F v) { _mm256_maskstore_ps(p, _mm256_castps_si256(m), v); }
    static I load_i(const uint32_t* p) { return _mm256_loadu_si256((const __m256i*)p); }
    static I mask_load_i(const uint32_t* p, M m) { return _mm256_maskload_epi32((const int*)p, _mm256_castps_si256(m)); }
    static void store_i(int* p, I v) { _mm256_storeu_si256((__m256i*)p, v); }
    static F gather(const float* base, I idx) { return _mm256_i32gather_ps(base, idx, 4); }

    static F add(F a, F b) { return _mm256_add_ps(a, b); }
    static F sub(F a, F b) { return _mm256_sub_ps(a, b); }
    static F mul(F a, F b) { return _mm256_mul_ps(a, b); }
    static F div(F a, F b) { return _mm256_div_ps(a, b); }
    static F fmadd(F a, F b, F c) { return _mm256_fmadd_ps(a, b, c); }
    static F fnmadd(F a, F b, F c) { return _mm256_fnmadd_ps(a, b, c); }
    static F min(F a, F b) { return _mm256_min_ps(a, b); }
    static F max(F a, F b) { return _mm256_max_ps(a, b); }
    static F sqrt(F a) { return _mm256_sqrt_ps(a); }
    static F inv_sqrt(F a) {
        F y = _mm256_rsqrt_ps(a);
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
    static I and_i(I a, I b) { return _mm256_and_si256(a, b); }
    static I or_i(I a, I b) { return _mm256_or_si256(a, b); }
    static I shl_i(I a, int s) { return _mm256_slli_epi32(a, s); }
    static I shr_i(I a, int s) { return _mm256_srli_epi32(a, s); }
    static I clamp_i(I a, int lo, int hi) {
        return _mm256_min_epi32(_mm256_max_epi32(a, _mm256_set1_epi32(lo)), _mm256_set1_epi32(hi));
    }

    static M mask_all() { return _mm256_castsi256_ps(_mm256_set1_epi32(-1)); }
    static M lane_lt(int b) {
        return _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(b), iota()));
    }
    static M cmp_lt(F a, F b) { return _mm256_cmp_ps(a, b, _CMP_LT_OQ); }
    static M cmp_gt(F a, F b) { return _mm256_cmp_ps(a, b, _CMP_GT_OQ); }
    static M cmp_ge(F a, F b) { return _mm256_cmp_ps(a, b, _CMP_GE_OQ); }
    static M cmp_eq_i(I a, I b) { return _mm256_castsi256_ps(_mm256_cmpeq_epi32(a, b)); }
    static M and_m(M a, M b) { return _mm256_and_ps(a, b); }
    static M or_m(M a, M b) { return _mm256_or_ps(a, b); }
    static M andnot_m(M a, M b) { return _mm256_andnot_ps(a, b); }
    static F select(M m, F t, F f) { return _mm256_blendv_ps(f, t, m); }
    static bool any(M m) { return _mm256_movemask_ps(m) != 0; }
};

#define MPM_SIMD_KERNEL
#include "mpm.h"
} // namespace

namespace MpmK {

void P2GChunkAvx2(const Params& p, const StateSoA& s, int i0, int i1, GridBuf& g)
{
    p2g_chunk(p, s, i0, i1, g);
    _mm256_zeroupper();
}

void GridStepAvx2(const Params& p, const GridBuf* locals, int numLocals, GridBuf& dst, int n0, int n1)
{
    grid_step(p, locals, numLocals, dst, n0, n1);
    _mm256_zeroupper();
}

void G2PChunkAvx2(const Params& p, StateSoA& s, int i0, int i1, const GridBuf& g)
{
    g2p_chunk(p, s, i0, i1, g);
    _mm256_zeroupper();
}

} // namespace MpmK
