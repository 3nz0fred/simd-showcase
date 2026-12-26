// AVX-512F CPU tier for Cloth & Soft-Body Lab (XPBD, 16 vertices/constraints per ZMM register).
// Includes no STL headers on purpose (ODR safety across per-ISA TUs).
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include "cloth.h"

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
    static void store_i(uint32_t* p, I v) { _mm512_storeu_si512((void*)p, v); }
    static I mask_load_i(const uint32_t* p, M m) { return _mm512_maskz_loadu_epi32(m, (const void*)p); }
    static void mask_store_i(uint32_t* p, M m, I v) { _mm512_mask_storeu_epi32((void*)p, m, v); }

    static void deinterleave_eo(F v0, F v1, F& even, F& odd)
    {
        const I idxE = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        const I idxO = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
        even = _mm512_permutex2var_ps(v0, idxE, v1);
        odd  = _mm512_permutex2var_ps(v0, idxO, v1);
    }
    static void interleave_eo(F even, F odd, F& v0, F& v1)
    {
        const I idx0 = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
        const I idx1 = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
        v0 = _mm512_permutex2var_ps(even, idx0, odd);
        v1 = _mm512_permutex2var_ps(even, idx1, odd);
    }
    static void load_eo(const float* p, F& a, F& b)
    {
        deinterleave_eo(_mm512_loadu_ps(p), _mm512_loadu_ps(p + 16), a, b);
    }
    static void store_eo(float* p, F a, F b)
    {
        F v0, v1;
        interleave_eo(a, b, v0, v1);
        _mm512_storeu_ps(p, v0);
        _mm512_storeu_ps(p + 16, v1);
    }
    static void mask_load_eo(const float* p, M m0, M m1, F& a, F& b)
    {
        deinterleave_eo(mask_load(p, m0), mask_load(p + 16, m1), a, b);
    }
    static void mask_store_eo(float* p, M m0, M m1, F a, F b)
    {
        F v0, v1;
        interleave_eo(a, b, v0, v1);
        mask_store(p, m0, v0);
        mask_store(p + 16, m1, v1);
    }
    static void load_eo_i(const uint32_t* p, I& a, I& b)
    {
        F fa, fb;
        load_eo((const float*)p, fa, fb);
        a = _mm512_castps_si512(fa);
        b = _mm512_castps_si512(fb);
    }
    static void store_eo_i(uint32_t* p, I a, I b)
    {
        store_eo((float*)p, _mm512_castsi512_ps(a), _mm512_castsi512_ps(b));
    }
    static void mask_load_eo_i(const uint32_t* p, M m0, M m1, I& a, I& b)
    {
        F fa, fb;
        mask_load_eo((const float*)p, m0, m1, fa, fb);
        a = _mm512_castps_si512(fa);
        b = _mm512_castps_si512(fb);
    }
    static void mask_store_eo_i(uint32_t* p, M m0, M m1, I a, I b)
    {
        mask_store_eo((float*)p, m0, m1, _mm512_castsi512_ps(a), _mm512_castsi512_ps(b));
    }

    static void deinterleave_p2(F v0, F v1, F& a, F& b)
    {
        const I idxA = _mm512_setr_epi32(0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29);
        const I idxB = _mm512_setr_epi32(2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31);
        a = _mm512_permutex2var_ps(v0, idxA, v1);
        b = _mm512_permutex2var_ps(v0, idxB, v1);
    }
    static void interleave_p2(F a, F b, F& v0, F& v1)
    {
        const I idx0 = _mm512_setr_epi32(0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23);
        const I idx1 = _mm512_setr_epi32(8, 9, 24, 25, 10, 11, 26, 27, 12, 13, 28, 29, 14, 15, 30, 31);
        v0 = _mm512_permutex2var_ps(a, idx0, b);
        v1 = _mm512_permutex2var_ps(a, idx1, b);
    }
    static void load_p2(const float* p, F& a, F& b)
    {
        deinterleave_p2(_mm512_loadu_ps(p), _mm512_loadu_ps(p + 16), a, b);
    }
    static void store_p2(float* p, F a, F b)
    {
        F v0, v1;
        interleave_p2(a, b, v0, v1);
        _mm512_storeu_ps(p, v0);
        _mm512_storeu_ps(p + 16, v1);
    }
    static void mask_load_p2(const float* p, M m0, M m1, F& a, F& b)
    {
        deinterleave_p2(mask_load(p, m0), mask_load(p + 16, m1), a, b);
    }
    static void mask_store_p2(float* p, M m0, M m1, F a, F b)
    {
        F v0, v1;
        interleave_p2(a, b, v0, v1);
        mask_store(p, m0, v0);
        mask_store(p + 16, m1, v1);
    }
    static void load_p2_i(const uint32_t* p, I& a, I& b)
    {
        F fa, fb;
        load_p2((const float*)p, fa, fb);
        a = _mm512_castps_si512(fa);
        b = _mm512_castps_si512(fb);
    }
    static void mask_load_p2_i(const uint32_t* p, M m0, M m1, I& a, I& b)
    {
        F fa, fb;
        mask_load_p2((const float*)p, m0, m1, fa, fb);
        a = _mm512_castps_si512(fa);
        b = _mm512_castps_si512(fb);
    }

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
    static F inv_sqrt(F a)
    {
        const F y = _mm512_rsqrt14_ps(a);
        const F half = _mm512_set1_ps(0.5f);
        const F threeHalf = _mm512_set1_ps(1.5f);
        return _mm512_mul_ps(y, _mm512_fnmadd_ps(_mm512_mul_ps(half, a), _mm512_mul_ps(y, y), threeHalf));
    }
    static F floor(F a) { return _mm512_roundscale_ps(a, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC); }
    static float hsum(F v) { return _mm512_reduce_add_ps(v); }

    static I and_i(I a, I b) { return _mm512_and_si512(a, b); }
    static M cmp_neq_i(I a, I b) { return _mm512_cmpneq_epi32_mask(a, b); }
    static I select_i(M m, I t, I f) { return _mm512_mask_blend_epi32(m, f, t); }

    static M mask_all() { return (M)0xFFFFu; }
    static M lane_lt(int b) { return (b <= 0) ? (M)0u : _mm512_cmplt_epi32_mask(iota(), _mm512_set1_epi32(b)); }
    static M cmp_lt(F a, F b) { return _mm512_cmp_ps_mask(a, b, _CMP_LT_OQ); }
    static M cmp_gt(F a, F b) { return _mm512_cmp_ps_mask(a, b, _CMP_GT_OQ); }
    static M and_m(M a, M b) { return (M)(a & b); }
    static M andnot_m(M a, M b) { return (M)((~a) & b); }
    static F select(M m, F t, F f) { return _mm512_mask_blend_ps(m, f, t); }
    static bool any(M m) { return m != 0; }
};

#define CLOTH_SIMD_KERNEL
#include "cloth.h"
} // namespace

namespace ClothK {

void IntegrateAvx512(const Params& p, StateSoA& s, int iy0, int iy1) { integrate_chunk(p, s, iy0, iy1); _mm256_zeroupper(); }
void SolveHAvx512(const Params& p, StateSoA& s, int color, int iy0, int iy1) { solve_h_chunk(p, s, color, iy0, iy1); _mm256_zeroupper(); }
void SolveBHAvx512(const Params& p, StateSoA& s, int color, int iy0, int iy1) { solve_bh_chunk(p, s, color, iy0, iy1); _mm256_zeroupper(); }
void SolveVAvx512(const Params& p, StateSoA& s, int color, int k0, int k1) { solve_v_chunk(p, s, color, k0, k1); _mm256_zeroupper(); }
void SolveDAvx512(const Params& p, StateSoA& s, int color, int k0, int k1) { solve_diag_chunk(p, s, color, k0, k1, false); _mm256_zeroupper(); }
void SolveAAvx512(const Params& p, StateSoA& s, int color, int k0, int k1) { solve_diag_chunk(p, s, color, k0, k1, true); _mm256_zeroupper(); }
void SolveBVAvx512(const Params& p, StateSoA& s, int color, int g0, int g1) { solve_bv_chunk(p, s, color, g0, g1); _mm256_zeroupper(); }
void CollideAvx512(const Params& p, StateSoA& s, int iy0, int iy1, BallImpulse& impOut) { collide_chunk(p, s, iy0, iy1, impOut); _mm256_zeroupper(); }
void NormalsAvx512(const Params& p, StateSoA& s, int iy0, int iy1) { normals_chunk(p, s, iy0, iy1); _mm256_zeroupper(); }

} // namespace ClothK
