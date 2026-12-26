// AVX-512F CPU tier for Rigid-Body & Destruction Lab (16 lanes per ZMM register).
// Includes no STL headers on purpose (ODR safety across per-ISA TUs).
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include "rigidbody.h"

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
    static void mask_store_i(int* p, M m, I v) { _mm512_mask_storeu_epi32((void*)p, m, v); }

    static F add(F a, F b) { return _mm512_add_ps(a, b); }
    static F sub(F a, F b) { return _mm512_sub_ps(a, b); }
    static F mul(F a, F b) { return _mm512_mul_ps(a, b); }
    static F div(F a, F b) { return _mm512_div_ps(a, b); }
    static F fmadd(F a, F b, F c) { return _mm512_fmadd_ps(a, b, c); }
    static F fnmadd(F a, F b, F c) { return _mm512_fnmadd_ps(a, b, c); }
    static F min(F a, F b) { return _mm512_min_ps(a, b); }
    static F max(F a, F b) { return _mm512_max_ps(a, b); }
    static F sqrt(F a) { return _mm512_sqrt_ps(a); }
    static F floor(F a) { return _mm512_roundscale_ps(a, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC); }
    static F abs(F a) {
        return _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(a), _mm512_set1_epi32(0x7FFFFFFF)));
    }

    static I to_int(F a) { return _mm512_cvttps_epi32(a); }
    static F to_float(I a) { return _mm512_cvtepi32_ps(a); }

    static I add_i(I a, I b) { return _mm512_add_epi32(a, b); }
    static I mul_i(I a, I b) { return _mm512_mullo_epi32(a, b); }
    static I clamp_i(I a, int lo, int hi) {
        return _mm512_min_epi32(_mm512_max_epi32(a, _mm512_set1_epi32(lo)), _mm512_set1_epi32(hi));
    }

    static M mask_all() { return (M)0xFFFFu; }
    static M lane_lt(int b) { return _mm512_cmplt_epi32_mask(iota(), _mm512_set1_epi32(b)); }
    static M cmp_lt(F a, F b) { return _mm512_cmp_ps_mask(a, b, _CMP_LT_OQ); }
    static M cmp_gt(F a, F b) { return _mm512_cmp_ps_mask(a, b, _CMP_GT_OQ); }
    static M cmp_ge(F a, F b) { return _mm512_cmp_ps_mask(a, b, _CMP_GE_OQ); }
    static M cmp_eq_i(I a, I b) { return _mm512_cmpeq_epi32_mask(a, b); }
    static M cmp_neq_i(I a, I b) { return (M)(~_mm512_cmpeq_epi32_mask(a, b)); }
    static M cmp_lt_i(I a, I b) { return _mm512_cmplt_epi32_mask(a, b); }
    static M and_m(M a, M b) { return (M)(a & b); }
    static M or_m(M a, M b) { return (M)(a | b); }
    static F select(M m, F t, F f) { return _mm512_mask_blend_ps(m, f, t); }
    static I select_i(M m, I t, I f) { return _mm512_mask_blend_epi32(m, f, t); }
    static bool any(M m) { return m != 0; }
    static float hsum(F v) { return _mm512_reduce_add_ps(v); }
    static float hmax(F v) { return _mm512_reduce_max_ps(v); }
};

#define RIGIDBODY_SIMD_KERNEL
#include "rigidbody.h"
} // namespace

namespace RigidK {

void PredictHashAvx512(const Params& p, StateSoA& s, int i0, int i1)
{
    predict_hash_chunk(p, s, i0, i1);
    _mm256_zeroupper();
}

void SolveBondsAvx512(const Params& p, StateSoA& s, int i0, int i1, uint32_t* outActiveBonds)
{
    solve_bonds_chunk(p, s, i0, i1, outActiveBonds);
    _mm256_zeroupper();
}

void SolveContactsAvx512(const Params& p, StateSoA& s, const SortedSoA& sorted, const SortedSoA& large,
                         int k0, int k1, uint64_t* outChecks, uint32_t* outContacts)
{
    solve_contacts_chunk(p, s, sorted, large, k0, k1, outChecks, outContacts);
    _mm256_zeroupper();
}

void FinalizeVelAvx512(const Params& p, StateSoA& s, int i0, int i1)
{
    finalize_vel_chunk(p, s, i0, i1);
    _mm256_zeroupper();
}

} // namespace RigidK
