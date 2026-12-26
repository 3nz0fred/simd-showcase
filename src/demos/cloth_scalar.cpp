// Scalar CPU tier for Cloth & Soft-Body Lab (XPBD).
// Includes no STL headers on purpose (ODR safety across per-ISA TUs).
#include <math.h>
#include <stdint.h>
#include "cloth.h"

namespace {
struct T {
    static constexpr int N = 1;
    using F = float;
    using I = int32_t;
    using M = bool;

    static F set1(float v) { return v; }
    static I set1_i(int32_t v) { return v; }

    static F load(const float* p) { return *p; }
    static void store(float* p, F v) { *p = v; }
    static F mask_load(const float* p, M m) { return m ? *p : 0.0f; }
    static void mask_store(float* p, M m, F v) { if (m) *p = v; }
    static I load_i(const uint32_t* p) { return (I)*p; }
    static void store_i(uint32_t* p, I v) { *p = (uint32_t)v; }
    static I mask_load_i(const uint32_t* p, M m) { return m ? (I)*p : 0; }
    static void mask_store_i(uint32_t* p, M m, I v) { if (m) *p = (uint32_t)v; }

    static void load_eo(const float* p, F& a, F& b) { a = p[0]; b = p[1]; }
    static void store_eo(float* p, F a, F b) { p[0] = a; p[1] = b; }
    static void mask_load_eo(const float* p, M m0, M m1, F& a, F& b) { a = m0 ? p[0] : 0.0f; b = m1 ? p[1] : 0.0f; }
    static void mask_store_eo(float* p, M m0, M m1, F a, F b) { if (m0) p[0] = a; if (m1) p[1] = b; }
    static void load_eo_i(const uint32_t* p, I& a, I& b) { a = (I)p[0]; b = (I)p[1]; }
    static void store_eo_i(uint32_t* p, I a, I b) { p[0] = (uint32_t)a; p[1] = (uint32_t)b; }
    static void mask_load_eo_i(const uint32_t* p, M m0, M m1, I& a, I& b) { a = m0 ? (I)p[0] : 0; b = m1 ? (I)p[1] : 0; }
    static void mask_store_eo_i(uint32_t* p, M m0, M m1, I a, I b) { if (m0) p[0] = (uint32_t)a; if (m1) p[1] = (uint32_t)b; }

    static void load_p2(const float* p, F& a, F& b) { a = p[0]; b = p[2]; }
    static void store_p2(float* p, F a, F b) { p[0] = a; p[2] = b; }
    static void mask_load_p2(const float* p, M m0, M m1, F& a, F& b) { a = m0 ? p[0] : 0.0f; b = m1 ? p[2] : 0.0f; }
    static void mask_store_p2(float* p, M m0, M m1, F a, F b) { if (m0) p[0] = a; if (m1) p[2] = b; }
    static void load_p2_i(const uint32_t* p, I& a, I& b) { a = (I)p[0]; b = (I)p[2]; }
    static void mask_load_p2_i(const uint32_t* p, M m0, M m1, I& a, I& b) { a = m0 ? (I)p[0] : 0; b = m1 ? (I)p[2] : 0; }

    static F add(F a, F b) { return a + b; }
    static F sub(F a, F b) { return a - b; }
    static F mul(F a, F b) { return a * b; }
    static F div(F a, F b) { return a / b; }
    static F fmadd(F a, F b, F c) { return a * b + c; }
    static F fnmadd(F a, F b, F c) { return c - a * b; }
    static F min(F a, F b) { return a < b ? a : b; }
    static F max(F a, F b) { return a > b ? a : b; }
    static F abs(F a) { return fabsf(a); }
    static F sqrt(F a) { return sqrtf(a); }
    static F inv_sqrt(F a) { return 1.0f / sqrtf(a); }
    static F floor(F a) { return floorf(a); }
    static float hsum(F a) { return a; }

    static I and_i(I a, I b) { return a & b; }
    static M cmp_neq_i(I a, I b) { return a != b; }
    static I select_i(M m, I t, I f) { return m ? t : f; }

    static M mask_all() { return true; }
    static M lane_lt(int b) { return 0 < b; }
    static M cmp_lt(F a, F b) { return a < b; }
    static M cmp_gt(F a, F b) { return a > b; }
    static M and_m(M a, M b) { return a && b; }
    static M andnot_m(M a, M b) { return (!a) && b; }
    static F select(M m, F t, F f) { return m ? t : f; }
    static bool any(M m) { return m; }
};

#define CLOTH_SIMD_KERNEL
#include "cloth.h"
} // namespace

namespace ClothK {

void IntegrateScalar(const Params& p, StateSoA& s, int iy0, int iy1) { integrate_chunk(p, s, iy0, iy1); }
void SolveHScalar(const Params& p, StateSoA& s, int color, int iy0, int iy1) { solve_h_chunk(p, s, color, iy0, iy1); }
void SolveBHScalar(const Params& p, StateSoA& s, int color, int iy0, int iy1) { solve_bh_chunk(p, s, color, iy0, iy1); }
void SolveVScalar(const Params& p, StateSoA& s, int color, int k0, int k1) { solve_v_chunk(p, s, color, k0, k1); }
void SolveDScalar(const Params& p, StateSoA& s, int color, int k0, int k1) { solve_diag_chunk(p, s, color, k0, k1, false); }
void SolveAScalar(const Params& p, StateSoA& s, int color, int k0, int k1) { solve_diag_chunk(p, s, color, k0, k1, true); }
void SolveBVScalar(const Params& p, StateSoA& s, int color, int g0, int g1) { solve_bv_chunk(p, s, color, g0, g1); }
void CollideScalar(const Params& p, StateSoA& s, int iy0, int iy1, BallImpulse& impOut) { collide_chunk(p, s, iy0, iy1, impOut); }
void NormalsScalar(const Params& p, StateSoA& s, int iy0, int iy1) { normals_chunk(p, s, iy0, iy1); }

} // namespace ClothK
