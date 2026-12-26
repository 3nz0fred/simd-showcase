// Scalar CPU tier for Rigid-Body & Destruction Lab.
// Includes no STL headers on purpose (ODR safety across per-ISA TUs).
#include <math.h>
#include <stdint.h>
#include "rigidbody.h"

namespace {
struct T {
    static constexpr int N = 1;
    using F = float;
    using I = int32_t;
    using M = bool;

    static F set1(float v) { return v; }
    static I set1_i(int32_t v) { return v; }
    static I iota() { return 0; }

    static F load(const float* p) { return *p; }
    static void store(float* p, F v) { *p = v; }
    static F mask_load(const float* p, M m) { return m ? *p : 0.0f; }
    static void mask_store(float* p, M m, F v) { if (m) *p = v; }
    static I load_i(const uint32_t* p) { return (I)*p; }
    static I mask_load_i(const uint32_t* p, M m) { return m ? (I)*p : 0; }
    static void store_i(int* p, I v) { *p = v; }
    static void mask_store_i(int* p, M m, I v) { if (m) *p = v; }

    static F add(F a, F b) { return a + b; }
    static F sub(F a, F b) { return a - b; }
    static F mul(F a, F b) { return a * b; }
    static F div(F a, F b) { return a / b; }
    static F fmadd(F a, F b, F c) { return a * b + c; }
    static F fnmadd(F a, F b, F c) { return c - a * b; }
    static F min(F a, F b) { return a < b ? a : b; }
    static F max(F a, F b) { return a > b ? a : b; }
    static F sqrt(F a) { return sqrtf(a); }
    static F floor(F a) { return floorf(a); }
    static F abs(F a) { return fabsf(a); }

    static I to_int(F a) { return (I)a; }
    static F to_float(I a) { return (F)a; }

    static I add_i(I a, I b) { return a + b; }
    static I mul_i(I a, I b) { return a * b; }
    static I clamp_i(I a, int lo, int hi) { return a < lo ? lo : (a > hi ? hi : a); }

    static M mask_all() { return true; }
    static M lane_lt(int b) { return 0 < b; }
    static M cmp_lt(F a, F b) { return a < b; }
    static M cmp_gt(F a, F b) { return a > b; }
    static M cmp_ge(F a, F b) { return a >= b; }
    static M cmp_eq_i(I a, I b) { return a == b; }
    static M cmp_neq_i(I a, I b) { return a != b; }
    static M cmp_lt_i(I a, I b) { return a < b; }
    static M and_m(M a, M b) { return a && b; }
    static M or_m(M a, M b) { return a || b; }
    static F select(M m, F t, F f) { return m ? t : f; }
    static I select_i(M m, I t, I f) { return m ? t : f; }
    static bool any(M m) { return m; }
    static float hsum(F v) { return v; }
    static float hmax(F v) { return v; }
};

#define RIGIDBODY_SIMD_KERNEL
#include "rigidbody.h"
} // namespace

namespace RigidK {

void PredictHashScalar(const Params& p, StateSoA& s, int i0, int i1)
{
    predict_hash_chunk(p, s, i0, i1);
}

void SolveBondsScalar(const Params& p, StateSoA& s, int i0, int i1, uint32_t* outActiveBonds)
{
    solve_bonds_chunk(p, s, i0, i1, outActiveBonds);
}

void SolveContactsScalar(const Params& p, StateSoA& s, const SortedSoA& sorted, const SortedSoA& large,
                         int k0, int k1, uint64_t* outChecks, uint32_t* outContacts)
{
    solve_contacts_chunk(p, s, sorted, large, k0, k1, outChecks, outContacts);
}

void FinalizeVelScalar(const Params& p, StateSoA& s, int i0, int i1)
{
    finalize_vel_chunk(p, s, i0, i1);
}

} // namespace RigidK
