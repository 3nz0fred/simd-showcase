// AVX-512F CPU tier for Material Lab (MLS-MPM, 16 particles / grid nodes per ZMM register).
// Includes no STL headers on purpose (ODR safety across per-ISA TUs).
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include "mpm.h"

namespace {
struct T {
    static constexpr int N = 16;
    using F = __m512;
    using I = __m512i;
    using M = __mmask16;

    static F set1(float v) { return _mm512_set1_ps(v); }
    static I set1_i(int32_t v) { return _mm512_set1_epi32(v); }
    static I iota() { return _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15); }

    static F load(const float* p) { return _mm512_loadu_ps(p); }
    static void store(float* p, F v) { _mm512_storeu_ps(p, v); }
    static F mask_load(const float* p, M m) { return _mm512_maskz_loadu_ps(m, p); }
    static void mask_store(float* p, M m, F v) { _mm512_mask_storeu_ps(p, m, v); }
    static I load_i(const uint32_t* p) { return _mm512_loadu_si512((const void*)p); }
    static I mask_load_i(const uint32_t* p, M m) { return _mm512_maskz_loadu_epi32(m, (const void*)p); }
    static void store_i(int* p, I v) { _mm512_storeu_si512((void*)p, v); }
    static F gather(const float* base, I idx) { return _mm512_i32gather_ps(idx, base, 4); }

    static F add(F a, F b) { return _mm512_add_ps(a, b); }
    static F sub(F a, F b) { return _mm512_sub_ps(a, b); }
    static F mul(F a, F b) { return _mm512_mul_ps(a, b); }
    static F div(F a, F b) { return _mm512_div_ps(a, b); }
    static F fmadd(F a, F b, F c) { return _mm512_fmadd_ps(a, b, c); }
    static F fnmadd(F a, F b, F c) { return _mm512_fnmadd_ps(a, b, c); }
    static F min(F a, F b) { return _mm512_min_ps(a, b); }
    static F max(F a, F b) { return _mm512_max_ps(a, b); }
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
    static I and_i(I a, I b) { return _mm512_and_si512(a, b); }
    static I or_i(I a, I b) { return _mm512_or_si512(a, b); }
    static I shl_i(I a, int s) { return _mm512_slli_epi32(a, s); }
    static I shr_i(I a, int s) { return _mm512_srli_epi32(a, s); }
    static I clamp_i(I a, int lo, int hi) {
        return _mm512_min_epi32(_mm512_max_epi32(a, _mm512_set1_epi32(lo)), _mm512_set1_epi32(hi));
    }

    static M mask_all() { return (M)0xFFFFu; }
    static M lane_lt(int b) { return _mm512_cmplt_epi32_mask(iota(), _mm512_set1_epi32(b)); }
    static M cmp_lt(F a, F b) { return _mm512_cmp_ps_mask(a, b, _CMP_LT_OQ); }
    static M cmp_gt(F a, F b) { return _mm512_cmp_ps_mask(a, b, _CMP_GT_OQ); }
    static M cmp_ge(F a, F b) { return _mm512_cmp_ps_mask(a, b, _CMP_GE_OQ); }
    static M cmp_eq_i(I a, I b) { return _mm512_cmpeq_epi32_mask(a, b); }
    static M and_m(M a, M b) { return (M)(a & b); }
    static M or_m(M a, M b) { return (M)(a | b); }
    static M andnot_m(M a, M b) { return (M)((~a) & b); }
    static F select(M m, F t, F f) { return _mm512_mask_blend_ps(m, f, t); }
    static bool any(M m) { return m != 0; }
};

#define MPM_SIMD_KERNEL
#include "mpm.h"
} // namespace

namespace MpmK {

void P2GChunkAvx512(const Params& p, const StateSoA& s, int i0, int i1, GridBuf& g)
{
    p2g_chunk(p, s, i0, i1, g);
    _mm256_zeroupper();
}

void GridStepAvx512(const Params& p, const GridBuf* locals, int numLocals, GridBuf& dst, int n0, int n1)
{
    grid_step(p, locals, numLocals, dst, n0, n1);
    _mm256_zeroupper();
}

void G2PChunkAvx512(const Params& p, StateSoA& s, int i0, int i1, const GridBuf& g)
{
    g2p_chunk(p, s, i0, i1, g);
    _mm256_zeroupper();
}

} // namespace MpmK
