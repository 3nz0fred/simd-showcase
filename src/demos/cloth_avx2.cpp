// AVX2 + FMA CPU tier for Cloth & Soft-Body Lab (XPBD, 8 vertices/constraints per YMM register).
// Includes no STL headers on purpose (ODR safety across per-ISA TUs).
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include "cloth.h"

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
    static void store_i(uint32_t* p, I v) { _mm256_storeu_si256((__m256i*)p, v); }
    static I mask_load_i(const uint32_t* p, M m) { return _mm256_maskload_epi32((const int*)p, _mm256_castps_si256(m)); }
    static void mask_store_i(uint32_t* p, M m, I v) { _mm256_maskstore_epi32((int*)p, _mm256_castps_si256(m), v); }

    static void deinterleave_eo(F v0, F v1, F& even, F& odd)
    {
        const F t0 = _mm256_shuffle_ps(v0, v1, _MM_SHUFFLE(2, 0, 2, 0));
        const F t1 = _mm256_shuffle_ps(v0, v1, _MM_SHUFFLE(3, 1, 3, 1));
        even = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(t0), _MM_SHUFFLE(3, 1, 2, 0)));
        odd  = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(t1), _MM_SHUFFLE(3, 1, 2, 0)));
    }
    static void interleave_eo(F even, F odd, F& v0, F& v1)
    {
        const F ulo = _mm256_unpacklo_ps(even, odd);
        const F uhi = _mm256_unpackhi_ps(even, odd);
        v0 = _mm256_permute2f128_ps(ulo, uhi, 0x20);
        v1 = _mm256_permute2f128_ps(ulo, uhi, 0x31);
    }

    static void load_eo(const float* p, F& a, F& b)
    {
        deinterleave_eo(_mm256_loadu_ps(p), _mm256_loadu_ps(p + 8), a, b);
    }
    static void store_eo(float* p, F a, F b)
    {
        F v0, v1;
        interleave_eo(a, b, v0, v1);
        _mm256_storeu_ps(p, v0);
        _mm256_storeu_ps(p + 8, v1);
    }
    static void mask_load_eo(const float* p, M m0, M m1, F& a, F& b)
    {
        deinterleave_eo(mask_load(p, m0), mask_load(p + 8, m1), a, b);
    }
    static void mask_store_eo(float* p, M m0, M m1, F a, F b)
    {
        F v0, v1;
        interleave_eo(a, b, v0, v1);
        mask_store(p, m0, v0);
        mask_store(p + 8, m1, v1);
    }
    static void load_eo_i(const uint32_t* p, I& a, I& b)
    {
        F fa, fb;
        load_eo((const float*)p, fa, fb);
        a = _mm256_castps_si256(fa);
        b = _mm256_castps_si256(fb);
    }
    static void store_eo_i(uint32_t* p, I a, I b)
    {
        store_eo((float*)p, _mm256_castsi256_ps(a), _mm256_castsi256_ps(b));
    }
    static void mask_load_eo_i(const uint32_t* p, M m0, M m1, I& a, I& b)
    {
        F fa, fb;
        mask_load_eo((const float*)p, m0, m1, fa, fb);
        a = _mm256_castps_si256(fa);
        b = _mm256_castps_si256(fb);
    }
    static void mask_store_eo_i(uint32_t* p, M m0, M m1, I a, I b)
    {
        mask_store_eo((float*)p, m0, m1, _mm256_castsi256_ps(a), _mm256_castsi256_ps(b));
    }

    static void deinterleave_p2(F v0, F v1, F& a, F& b)
    {
        const F lo = _mm256_permute2f128_ps(v0, v1, 0x20);
        const F hi = _mm256_permute2f128_ps(v0, v1, 0x31);
        a = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(lo), _mm256_castps_pd(hi)));
        b = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(lo), _mm256_castps_pd(hi)));
    }
    static void interleave_p2(F a, F b, F& v0, F& v1)
    {
        const F lo = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(a), _mm256_castps_pd(b)));
        const F hi = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(a), _mm256_castps_pd(b)));
        v0 = _mm256_permute2f128_ps(lo, hi, 0x20);
        v1 = _mm256_permute2f128_ps(lo, hi, 0x31);
    }
    static void load_p2(const float* p, F& a, F& b)
    {
        deinterleave_p2(_mm256_loadu_ps(p), _mm256_loadu_ps(p + 8), a, b);
    }
    static void store_p2(float* p, F a, F b)
    {
        F v0, v1;
        interleave_p2(a, b, v0, v1);
        _mm256_storeu_ps(p, v0);
        _mm256_storeu_ps(p + 8, v1);
    }
    static void mask_load_p2(const float* p, M m0, M m1, F& a, F& b)
    {
        deinterleave_p2(mask_load(p, m0), mask_load(p + 8, m1), a, b);
    }
    static void mask_store_p2(float* p, M m0, M m1, F a, F b)
    {
        F v0, v1;
        interleave_p2(a, b, v0, v1);
        mask_store(p, m0, v0);
        mask_store(p + 8, m1, v1);
    }
    static void load_p2_i(const uint32_t* p, I& a, I& b)
    {
        F fa, fb;
        load_p2((const float*)p, fa, fb);
        a = _mm256_castps_si256(fa);
        b = _mm256_castps_si256(fb);
    }
    static void mask_load_p2_i(const uint32_t* p, M m0, M m1, I& a, I& b)
    {
        F fa, fb;
        mask_load_p2((const float*)p, m0, m1, fa, fb);
        a = _mm256_castps_si256(fa);
        b = _mm256_castps_si256(fb);
    }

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
    static F inv_sqrt(F a)
    {
        const F y = _mm256_rsqrt_ps(a);
        const F half = _mm256_set1_ps(0.5f);
        const F threeHalf = _mm256_set1_ps(1.5f);
        return _mm256_mul_ps(y, _mm256_fnmadd_ps(_mm256_mul_ps(half, a), _mm256_mul_ps(y, y), threeHalf));
    }
    static F floor(F a) { return _mm256_floor_ps(a); }
    static float hsum(F v)
    {
        const __m128 hi = _mm256_extractf128_ps(v, 1);
        const __m128 lo = _mm256_castps256_ps128(v);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        return _mm_cvtss_f32(s);
    }

    static I and_i(I a, I b) { return _mm256_and_si256(a, b); }
    static M cmp_neq_i(I a, I b)
    {
        return _mm256_castsi256_ps(_mm256_xor_si256(_mm256_cmpeq_epi32(a, b), _mm256_set1_epi32(-1)));
    }
    static I select_i(M m, I t, I f)
    {
        return _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(f), _mm256_castsi256_ps(t), m));
    }

    static M mask_all() { return _mm256_castsi256_ps(_mm256_set1_epi32(-1)); }
    static M lane_lt(int b) { return _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(b), iota())); }
    static M cmp_lt(F a, F b) { return _mm256_cmp_ps(a, b, _CMP_LT_OQ); }
    static M cmp_gt(F a, F b) { return _mm256_cmp_ps(a, b, _CMP_GT_OQ); }
    static M and_m(M a, M b) { return _mm256_and_ps(a, b); }
    static M andnot_m(M a, M b) { return _mm256_andnot_ps(a, b); }
    static F select(M m, F t, F f) { return _mm256_blendv_ps(f, t, m); }
    static bool any(M m) { return _mm256_movemask_ps(m) != 0; }
};

#define CLOTH_SIMD_KERNEL
#include "cloth.h"
} // namespace

namespace ClothK {

void IntegrateAvx2(const Params& p, StateSoA& s, int iy0, int iy1) { integrate_chunk(p, s, iy0, iy1); _mm256_zeroupper(); }
void SolveHAvx2(const Params& p, StateSoA& s, int color, int iy0, int iy1) { solve_h_chunk(p, s, color, iy0, iy1); _mm256_zeroupper(); }
void SolveBHAvx2(const Params& p, StateSoA& s, int color, int iy0, int iy1) { solve_bh_chunk(p, s, color, iy0, iy1); _mm256_zeroupper(); }
void SolveVAvx2(const Params& p, StateSoA& s, int color, int k0, int k1) { solve_v_chunk(p, s, color, k0, k1); _mm256_zeroupper(); }
void SolveDAvx2(const Params& p, StateSoA& s, int color, int k0, int k1) { solve_diag_chunk(p, s, color, k0, k1, false); _mm256_zeroupper(); }
void SolveAAvx2(const Params& p, StateSoA& s, int color, int k0, int k1) { solve_diag_chunk(p, s, color, k0, k1, true); _mm256_zeroupper(); }
void SolveBVAvx2(const Params& p, StateSoA& s, int color, int g0, int g1) { solve_bv_chunk(p, s, color, g0, g1); _mm256_zeroupper(); }
void CollideAvx2(const Params& p, StateSoA& s, int iy0, int iy1, BallImpulse& impOut) { collide_chunk(p, s, iy0, iy1, impOut); _mm256_zeroupper(); }
void NormalsAvx2(const Params& p, StateSoA& s, int iy0, int iy1) { normals_chunk(p, s, iy0, iy1); _mm256_zeroupper(); }

} // namespace ClothK
