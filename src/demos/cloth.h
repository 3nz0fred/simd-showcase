// Shared CPU kernel interface and SIMD kernel template for Cloth & Soft-Body Lab (XPBD).
// Included by cloth.cpp as well as the per-ISA translation units (scalar, AVX2, AVX-512),
// so this header intentionally includes NO STL headers (ODR safety across /arch flags).
#ifndef CLOTH_H_DECLS
#define CLOTH_H_DECLS
#include <stdint.h>

namespace ClothK {

constexpr int kMaxRes = 192;
constexpr int kMaxVerts = kMaxRes * kMaxRes; // 36,864 vertices

enum FlagBits : uint32_t {
    kFlagH   = 1u << 0,
    kFlagV   = 1u << 1,
    kFlagD   = 1u << 2,
    kFlagA   = 1u << 3,
    kFlagBH  = 1u << 4,
    kFlagBV  = 1u << 5,
    kFlagAllConstraints = kFlagH | kFlagV | kFlagD | kFlagA | kFlagBH | kFlagBV,
    kFlagPin    = 1u << 8,
    kFlagNoTear = 1u << 9,
};

struct Params {
    int res = 128;
    int count = 128 * 128;
    float dt = 0.0016f;
    float time = 0.0f;

    float restDx = 0.017f;
    float restDy = 0.017f;
    float restDiag = 0.024f;
    float gravity = 9.8f;

    float damping = 0.35f;
    float windX = 0.8f;
    float windY = 0.0f;
    float windZ = 0.4f;

    float windTurb = 0.8f;
    float dragCoeff = 0.45f;
    float liftCoeff = 1.15f;
    float stretchAlpha = 0.0f; // stretchCompliance / (dt * dt)

    float shearAlpha = 0.0f;
    float bendAlpha = 0.0f;    // bendCompliance / (dt * dt)
    float tearRatio = 1.75f;
    int tearingEnabled = 0;

    float friction = 0.35f;
    float groundY = -0.85f;
    float groundFriction = 0.45f;
    float clothThickness = 0.014f;

    float ballX = 0.0f;
    float ballY = 0.25f;
    float ballZ = 0.0f;
    float ballR = 0.40f;

    float ballVx = 0.0f;
    float ballVy = 0.0f;
    float ballVz = 0.0f;
    float ballInvMass = 0.0f; // > 0 for two-way dynamic trampoline ball

    int pullActive = 0;
    float pullX = 0.0f;
    float pullY = 0.0f;
    float pullZ = 0.0f;

    float pullRadius = 0.28f;
    float pullStrength = 48.0f;
    float gustActive = 0.0f;
    float gustX = 0.0f;

    float gustY = 0.0f;
    float gustZ = 0.0f;
    float gustOriginX = 0.0f;
    float gustOriginY = 0.0f;

    float gustOriginZ = 0.0f;
    float gustRadius = 0.45f;
    float vertMassScale = 1.0f; // (128/res)^2 for resolution-independent ball impulse
    float maxSpeed = 24.0f;
};

struct StateSoA {
    float* px = nullptr;
    float* py = nullptr;
    float* pz = nullptr;
    float* ox = nullptr;
    float* oy = nullptr;
    float* oz = nullptr;
    float* vx = nullptr;
    float* vy = nullptr;
    float* vz = nullptr;
    float* nx = nullptr;
    float* ny = nullptr;
    float* nz = nullptr;
    float* invMass = nullptr;
    float* strain = nullptr;
    uint32_t* flags = nullptr;
};

struct BallImpulse {
    float ix = 0.0f;
    float iy = 0.0f;
    float iz = 0.0f;
};

using IntegrateFn = void (*)(const Params& p, StateSoA& s, int iy0, int iy1);
using SolveRowFn  = void (*)(const Params& p, StateSoA& s, int color, int iy0, int iy1);
using SolvePairFn = void (*)(const Params& p, StateSoA& s, int color, int k0, int k1);
using CollideFn   = void (*)(const Params& p, StateSoA& s, int iy0, int iy1, BallImpulse& impOut);
using NormalsFn   = void (*)(const Params& p, StateSoA& s, int iy0, int iy1);

void IntegrateScalar(const Params& p, StateSoA& s, int iy0, int iy1);
void IntegrateAvx2(const Params& p, StateSoA& s, int iy0, int iy1);
void IntegrateAvx512(const Params& p, StateSoA& s, int iy0, int iy1);

void SolveHScalar(const Params& p, StateSoA& s, int color, int iy0, int iy1);
void SolveHAvx2(const Params& p, StateSoA& s, int color, int iy0, int iy1);
void SolveHAvx512(const Params& p, StateSoA& s, int color, int iy0, int iy1);

void SolveBHScalar(const Params& p, StateSoA& s, int color, int iy0, int iy1);
void SolveBHAvx2(const Params& p, StateSoA& s, int color, int iy0, int iy1);
void SolveBHAvx512(const Params& p, StateSoA& s, int color, int iy0, int iy1);

void SolveVScalar(const Params& p, StateSoA& s, int color, int k0, int k1);
void SolveVAvx2(const Params& p, StateSoA& s, int color, int k0, int k1);
void SolveVAvx512(const Params& p, StateSoA& s, int color, int k0, int k1);

void SolveDScalar(const Params& p, StateSoA& s, int color, int k0, int k1);
void SolveDAvx2(const Params& p, StateSoA& s, int color, int k0, int k1);
void SolveDAvx512(const Params& p, StateSoA& s, int color, int k0, int k1);

void SolveAScalar(const Params& p, StateSoA& s, int color, int k0, int k1);
void SolveAAvx2(const Params& p, StateSoA& s, int color, int k0, int k1);
void SolveAAvx512(const Params& p, StateSoA& s, int color, int k0, int k1);

void SolveBVScalar(const Params& p, StateSoA& s, int color, int g0, int g1);
void SolveBVAvx2(const Params& p, StateSoA& s, int color, int g0, int g1);
void SolveBVAvx512(const Params& p, StateSoA& s, int color, int g0, int g1);

void CollideScalar(const Params& p, StateSoA& s, int iy0, int iy1, BallImpulse& impOut);
void CollideAvx2(const Params& p, StateSoA& s, int iy0, int iy1, BallImpulse& impOut);
void CollideAvx512(const Params& p, StateSoA& s, int iy0, int iy1, BallImpulse& impOut);

void NormalsScalar(const Params& p, StateSoA& s, int iy0, int iy1);
void NormalsAvx2(const Params& p, StateSoA& s, int iy0, int iy1);
void NormalsAvx512(const Params& p, StateSoA& s, int iy0, int iy1);

} // namespace ClothK

#endif // CLOTH_H_DECLS

#ifdef CLOTH_SIMD_KERNEL
// Included inside anonymous namespace after `struct T` is defined in each per-ISA TU.
// Implements identical XPBD cloth physics across Scalar, AVX2, and AVX-512.

static inline typename T::F clamp_f(typename T::F x, typename T::F lo, typename T::F hi)
{
    return T::min(T::max(x, lo), hi);
}

static inline typename T::F fast_sin(typename T::F x)
{
    using F = typename T::F;
    const F inv2Pi = T::set1(0.15915494309189535f);
    const F twoPi  = T::set1(6.28318530717958648f);
    const F k = T::floor(T::fmadd(x, inv2Pi, T::set1(0.5f)));
    x = T::fnmadd(k, twoPi, x);
    const F b = T::set1(1.27323954473516269f);
    const F c = T::set1(-0.40528473456935109f);
    const F q = T::fmadd(b, x, T::mul(c, T::mul(x, T::abs(x))));
    const F p = T::set1(0.225f);
    return T::fmadd(p, T::sub(T::mul(q, T::abs(q)), q), q);
}

static inline typename T::F fast_cos(typename T::F x)
{
    return fast_sin(T::add(x, T::set1(1.57079632679489662f)));
}

static void integrate_chunk(const ClothK::Params& p, ClothK::StateSoA& s, int iy0, int iy1)
{
    using F = typename T::F;
    using M = typename T::M;

    const int res = p.res;
    const F dt = T::set1(p.dt);
    const F damp = T::max(T::set1(0.0f), T::set1(1.0f - p.damping * p.dt));
    const F grav = T::set1(p.gravity);
    const F windX = T::set1(p.windX);
    const F windY = T::set1(p.windY);
    const F windZ = T::set1(p.windZ);
    const F turb  = T::set1(p.windTurb);
    const F timeV = T::set1(p.time);
    const F dragC = T::set1(p.dragCoeff);
    const F liftC = T::set1(p.liftCoeff);
    const F zero  = T::set1(0.0f);
    const F eps   = T::set1(1e-6f);
    const F strainDecay = T::set1(0.88f);

    const bool pullOn = p.pullActive != 0;
    const F pullX = T::set1(p.pullX);
    const F pullY = T::set1(p.pullY);
    const F pullZ = T::set1(p.pullZ);
    const F pullR2 = T::set1(p.pullRadius * p.pullRadius);
    const F invPullR2 = T::set1(1.0f / (p.pullRadius * p.pullRadius + 1e-6f));
    const F pullK = T::set1(p.pullStrength);

    const bool gustOn = p.gustActive > 0.5f;
    const F gustX = T::set1(p.gustX);
    const F gustY = T::set1(p.gustY);
    const F gustZ = T::set1(p.gustZ);
    const F gustOX = T::set1(p.gustOriginX);
    const F gustOY = T::set1(p.gustOriginY);
    const F gustOZ = T::set1(p.gustOriginZ);
    const F invGustR2 = T::set1(1.0f / (p.gustRadius * p.gustRadius + 1e-6f));

    for (int iy = iy0; iy < iy1; ++iy) {
        const int row = iy * res;
        for (int ix = 0; ix < res; ix += T::N) {
            const int idx = row + ix;
            const F px = T::load(s.px + idx);
            const F py = T::load(s.py + idx);
            const F pz = T::load(s.pz + idx);
            T::store(s.ox + idx, px);
            T::store(s.oy + idx, py);
            T::store(s.oz + idx, pz);

            const F st = T::load(s.strain + idx);
            T::store(s.strain + idx, T::mul(st, strainDecay));

            const F w = T::load(s.invMass + idx);
            const M freeM = T::cmp_gt(w, zero);
            if (!T::any(freeM)) continue;

            F vx = T::load(s.vx + idx);
            F vy = T::load(s.vy + idx);
            F vz = T::load(s.vz + idx);
            const F nx = T::load(s.nx + idx);
            const F ny = T::load(s.ny + idx);
            const F nz = T::load(s.nz + idx);

            // Spatially varying turbulent wind field
            const F ph1 = T::fmadd(pz, T::set1(3.1f), T::mul(timeV, T::set1(4.2f)));
            const F ph2 = T::fnmadd(timeV, T::set1(3.1f), T::mul(py, T::set1(2.7f)));
            const F ph3 = T::fnmadd(timeV, T::set1(3.7f), T::mul(px, T::set1(2.9f)));
            const F ph4 = T::fmadd(px, T::set1(3.3f), T::mul(timeV, T::set1(4.5f)));
            const F ph5 = T::fmadd(py, T::set1(2.5f), T::mul(timeV, T::set1(2.9f)));

            F wx = T::fmadd(turb, T::mul(fast_sin(ph1), fast_cos(ph2)), windX);
            F wy = T::fmadd(T::mul(turb, T::set1(0.45f)), fast_sin(ph3), windY);
            F wz = T::fmadd(turb, T::mul(fast_cos(ph4), fast_sin(ph5)), windZ);

            if (gustOn) {
                const F gdx = T::sub(px, gustOX);
                const F gdy = T::sub(py, gustOY);
                const F gdz = T::sub(pz, gustOZ);
                const F gd2 = T::fmadd(gdx, gdx, T::fmadd(gdy, gdy, T::mul(gdz, gdz)));
                const F gw  = T::max(zero, T::fnmadd(gd2, invGustR2, T::set1(1.0f)));
                const F gw2 = T::mul(gw, gw);
                wx = T::fmadd(gustX, gw2, wx);
                wy = T::fmadd(gustY, gw2, wy);
                wz = T::fmadd(gustZ, gw2, wz);
            }

            // Relative wind velocity & aerodynamic lift + drag: F_aero ~ |v_rel|*(v_rel . n)*n + drag*v_tan
            const F rvx = T::sub(wx, vx);
            const F rvy = T::sub(wy, vy);
            const F rvz = T::sub(wz, vz);
            const F vn  = T::fmadd(rvx, nx, T::fmadd(rvy, ny, T::mul(rvz, nz)));
            const F v2  = T::fmadd(rvx, rvx, T::fmadd(rvy, rvy, T::mul(rvz, rvz)));
            const F spd = T::sqrt(T::add(v2, eps));

            const F liftS = T::mul(liftC, T::mul(spd, vn));
            const F vtx = T::fnmadd(vn, nx, rvx);
            const F vty = T::fnmadd(vn, ny, rvy);
            const F vtz = T::fnmadd(vn, nz, rvz);

            F ax = T::fmadd(liftS, nx, T::mul(dragC, vtx));
            F ay = T::sub(T::fmadd(liftS, ny, T::mul(dragC, vty)), grav);
            F az = T::fmadd(liftS, nz, T::mul(dragC, vtz));

            if (pullOn) {
                const F pdx = T::sub(pullX, px);
                const F pdy = T::sub(pullY, py);
                const F pdz = T::sub(pullZ, pz);
                const F pd2 = T::fmadd(pdx, pdx, T::fmadd(pdy, pdy, T::mul(pdz, pdz)));
                const M inR = T::cmp_lt(pd2, pullR2);
                const F fw  = T::select(inR, T::mul(pullK, T::fnmadd(pd2, invPullR2, T::set1(1.0f))), zero);
                ax = T::fmadd(fw, pdx, ax);
                ay = T::fmadd(fw, pdy, ay);
                az = T::fmadd(fw, pdz, az);
            }

            vx = T::fmadd(ax, dt, T::mul(vx, damp));
            vy = T::fmadd(ay, dt, T::mul(vy, damp));
            vz = T::fmadd(az, dt, T::mul(vz, damp));

            const F npx = T::select(freeM, T::fmadd(vx, dt, px), px);
            const F npy = T::select(freeM, T::fmadd(vy, dt, py), py);
            const F npz = T::select(freeM, T::fmadd(vz, dt, pz), pz);

            T::store(s.vx + idx, T::select(freeM, vx, zero));
            T::store(s.vy + idx, T::select(freeM, vy, zero));
            T::store(s.vz + idx, T::select(freeM, vz, zero));
            T::store(s.px + idx, npx);
            T::store(s.py + idx, npy);
            T::store(s.pz + idx, npz);
        }
    }
}

static inline void solve_pair_simd(
    typename T::F& ax, typename T::F& ay, typename T::F& az, typename T::F wa,
    typename T::F& bx, typename T::F& by, typename T::F& bz, typename T::F wb,
    typename T::I& flagsA, uint32_t bitMask, typename T::F& strainA,
    typename T::F restLen, typename T::F alpha, typename T::F tearLen,
    bool tearing, typename T::M validMask, bool updateStrain)
{
    using F = typename T::F;
    using I = typename T::I;
    using M = typename T::M;

    const F zero = T::set1(0.0f);
    const M intact = T::cmp_neq_i(T::and_i(flagsA, T::set1_i((int32_t)bitMask)), T::set1_i(0));
    M active = T::and_m(validMask, intact);
    if (!T::any(active)) return;

    const F dx = T::sub(bx, ax);
    const F dy = T::sub(by, ay);
    const F dz = T::sub(bz, az);
    const F d2 = T::fmadd(dx, dx, T::fmadd(dy, dy, T::mul(dz, dz)));
    const F d  = T::sqrt(T::max(d2, T::set1(1e-12f)));

    if (tearing) {
        const M bothFree = T::and_m(T::cmp_gt(wa, zero), T::cmp_gt(wb, zero));
        const M noTearM  = T::cmp_neq_i(T::and_i(flagsA, T::set1_i((int32_t)ClothK::kFlagNoTear)), T::set1_i(0));
        const M torn     = T::and_m(T::andnot_m(noTearM, active), T::and_m(bothFree, T::cmp_gt(d, tearLen)));
        if (T::any(torn)) {
            const I cleared = T::and_i(flagsA, T::set1_i((int32_t)~bitMask));
            flagsA = T::select_i(torn, cleared, flagsA);
            active = T::andnot_m(torn, active);
        }
    }

    const F wsum = T::add(T::add(wa, wb), alpha);
    const M ok = T::and_m(active, T::and_m(T::cmp_gt(wsum, T::set1(1e-12f)), T::cmp_gt(d, T::set1(1e-6f))));
    const F c  = T::sub(d, restLen);
    const F s  = T::select(ok, T::div(c, T::mul(d, wsum)), zero);

    const F waS = T::mul(wa, s);
    const F wbS = T::mul(wb, s);
    ax = T::fmadd(waS, dx, ax);
    ay = T::fmadd(waS, dy, ay);
    az = T::fmadd(waS, dz, az);
    bx = T::fnmadd(wbS, dx, bx);
    by = T::fnmadd(wbS, dy, by);
    bz = T::fnmadd(wbS, dz, bz);

    if (updateStrain) {
        const F rel = T::div(T::abs(c), T::max(restLen, T::set1(1e-5f)));
        strainA = T::select(ok, T::max(strainA, rel), strainA);
    }
}

static void solve_h_chunk(const ClothK::Params& p, ClothK::StateSoA& s, int color, int iy0, int iy1)
{
    using F = typename T::F;
    using I = typename T::I;
    using M = typename T::M;

    const int res = p.res;
    const F restLen = T::set1(p.restDx);
    const F alpha   = T::set1(p.stretchAlpha);
    const F tearLen = T::set1(p.restDx * p.tearRatio);
    const bool tear = p.tearingEnabled != 0;
    const int xStart = color; // 0 or 1

    for (int iy = iy0; iy < iy1; ++iy) {
        const int row = iy * res;
        int ix = xStart;
        for (; ix + 2 * T::N <= res - color; ix += 2 * T::N) {
            const int idx = row + ix;
            F ax, bx, ay, by, az, bz, wa, wb, sa, sb;
            I fa, fb;
            T::load_eo(s.px + idx, ax, bx);
            T::load_eo(s.py + idx, ay, by);
            T::load_eo(s.pz + idx, az, bz);
            T::load_eo(s.invMass + idx, wa, wb);
            T::load_eo_i(s.flags + idx, fa, fb);
            T::load_eo(s.strain + idx, sa, sb);

            solve_pair_simd(ax, ay, az, wa, bx, by, bz, wb, fa, ClothK::kFlagH, sa,
                            restLen, alpha, tearLen, tear, T::mask_all(), true);

            T::store_eo(s.px + idx, ax, bx);
            T::store_eo(s.py + idx, ay, by);
            T::store_eo(s.pz + idx, az, bz);
            if (tear) T::store_eo_i(s.flags + idx, fa, fb);
            T::store_eo(s.strain + idx, sa, sb);
        }

        if (color == 1 && ix < res - 1) {
            const int idx = row + ix;
            const int remFloats = (res - 1) - ix;
            const int remPairs = remFloats / 2;
            const M m0 = T::lane_lt(remFloats);
            const M m1 = T::lane_lt(remFloats - T::N);
            const M pm = T::lane_lt(remPairs);

            F ax, bx, ay, by, az, bz, wa, wb, sa, sb;
            I fa, fb;
            T::mask_load_eo(s.px + idx, m0, m1, ax, bx);
            T::mask_load_eo(s.py + idx, m0, m1, ay, by);
            T::mask_load_eo(s.pz + idx, m0, m1, az, bz);
            T::mask_load_eo(s.invMass + idx, m0, m1, wa, wb);
            T::mask_load_eo_i(s.flags + idx, m0, m1, fa, fb);
            T::mask_load_eo(s.strain + idx, m0, m1, sa, sb);

            solve_pair_simd(ax, ay, az, wa, bx, by, bz, wb, fa, ClothK::kFlagH, sa,
                            restLen, alpha, tearLen, tear, pm, true);

            T::mask_store_eo(s.px + idx, m0, m1, ax, bx);
            T::mask_store_eo(s.py + idx, m0, m1, ay, by);
            T::mask_store_eo(s.pz + idx, m0, m1, az, bz);
            if (tear) T::mask_store_eo_i(s.flags + idx, m0, m1, fa, fb);
            T::mask_store_eo(s.strain + idx, m0, m1, sa, sb);
        }
    }
}

static void solve_bh_chunk(const ClothK::Params& p, ClothK::StateSoA& s, int color, int iy0, int iy1)
{
    using F = typename T::F;
    using I = typename T::I;
    using M = typename T::M;

    const int res = p.res;
    const F restLen = T::set1(2.0f * p.restDx);
    const F alpha   = T::set1(p.bendAlpha);
    const F tearLen = T::set1(2.0f * p.restDx * p.tearRatio);
    const int xStart = (color == 0) ? 0 : 2;
    const int xEnd   = (color == 0) ? res : (res - 2);

    for (int iy = iy0; iy < iy1; ++iy) {
        const int row = iy * res;
        int ix = xStart;
        for (; ix + 2 * T::N <= xEnd; ix += 2 * T::N) {
            const int idx = row + ix;
            F ax, bx, ay, by, az, bz, wa, wb, dummyS = T::set1(0.0f);
            I fa, fb, ma, mb;
            T::load_p2(s.px + idx, ax, bx);
            T::load_p2(s.py + idx, ay, by);
            T::load_p2(s.pz + idx, az, bz);
            T::load_p2(s.invMass + idx, wa, wb);
            T::load_p2_i(s.flags + idx, fa, fb);
            T::load_p2_i(s.flags + idx + 1, ma, mb);

            // Require bending bit AND both spanned structural H bits intact
            const M intactH0 = T::cmp_neq_i(T::and_i(fa, T::set1_i((int32_t)ClothK::kFlagH)), T::set1_i(0));
            const M intactH1 = T::cmp_neq_i(T::and_i(ma, T::set1_i((int32_t)ClothK::kFlagH)), T::set1_i(0));
            const M valid = T::and_m(intactH0, intactH1);

            solve_pair_simd(ax, ay, az, wa, bx, by, bz, wb, fa, ClothK::kFlagBH, dummyS,
                            restLen, alpha, tearLen, false, valid, false);

            T::store_p2(s.px + idx, ax, bx);
            T::store_p2(s.py + idx, ay, by);
            T::store_p2(s.pz + idx, az, bz);
        }

        if (color == 1 && ix < xEnd) {
            const int idx = row + ix;
            const int remFloats = xEnd - ix;
            const int remPairs = remFloats / 2;
            const M m0 = T::lane_lt(remFloats);
            const M m1 = T::lane_lt(remFloats - T::N);
            const M pm = T::lane_lt(remPairs);

            F ax, bx, ay, by, az, bz, wa, wb, dummyS = T::set1(0.0f);
            I fa, fb, ma, mb;
            T::mask_load_p2(s.px + idx, m0, m1, ax, bx);
            T::mask_load_p2(s.py + idx, m0, m1, ay, by);
            T::mask_load_p2(s.pz + idx, m0, m1, az, bz);
            T::mask_load_p2(s.invMass + idx, m0, m1, wa, wb);
            T::mask_load_p2_i(s.flags + idx, m0, m1, fa, fb);
            T::mask_load_p2_i(s.flags + idx + 1, m0, m1, ma, mb);

            const M intactH0 = T::cmp_neq_i(T::and_i(fa, T::set1_i((int32_t)ClothK::kFlagH)), T::set1_i(0));
            const M intactH1 = T::cmp_neq_i(T::and_i(ma, T::set1_i((int32_t)ClothK::kFlagH)), T::set1_i(0));
            const M valid = T::and_m(pm, T::and_m(intactH0, intactH1));

            solve_pair_simd(ax, ay, az, wa, bx, by, bz, wb, fa, ClothK::kFlagBH, dummyS,
                            restLen, alpha, tearLen, false, valid, false);

            T::mask_store_p2(s.px + idx, m0, m1, ax, bx);
            T::mask_store_p2(s.py + idx, m0, m1, ay, by);
            T::mask_store_p2(s.pz + idx, m0, m1, az, bz);
        }
    }
}

static void solve_v_chunk(const ClothK::Params& p, ClothK::StateSoA& s, int color, int k0, int k1)
{
    using F = typename T::F;
    using I = typename T::I;

    const int res = p.res;
    const F restLen = T::set1(p.restDy);
    const F alpha   = T::set1(p.stretchAlpha);
    const F tearLen = T::set1(p.restDy * p.tearRatio);
    const bool tear = p.tearingEnabled != 0;

    for (int k = k0; k < k1; ++k) {
        const int iy = 2 * k + color;
        const int rowA = iy * res;
        const int rowB = (iy + 1) * res;
        for (int ix = 0; ix < res; ix += T::N) {
            const int ia = rowA + ix;
            const int ib = rowB + ix;
            F ax = T::load(s.px + ia), ay = T::load(s.py + ia), az = T::load(s.pz + ia), wa = T::load(s.invMass + ia);
            F bx = T::load(s.px + ib), by = T::load(s.py + ib), bz = T::load(s.pz + ib), wb = T::load(s.invMass + ib);
            I fa = T::load_i(s.flags + ia);
            F sa = T::load(s.strain + ia);

            solve_pair_simd(ax, ay, az, wa, bx, by, bz, wb, fa, ClothK::kFlagV, sa,
                            restLen, alpha, tearLen, tear, T::mask_all(), true);

            T::store(s.px + ia, ax); T::store(s.py + ia, ay); T::store(s.pz + ia, az);
            T::store(s.px + ib, bx); T::store(s.py + ib, by); T::store(s.pz + ib, bz);
            if (tear) T::store_i(s.flags + ia, fa);
            T::store(s.strain + ia, sa);
        }
    }
}

static void solve_diag_chunk(const ClothK::Params& p, ClothK::StateSoA& s, int color, int k0, int k1, bool antiDiag)
{
    using F = typename T::F;
    using I = typename T::I;
    using M = typename T::M;

    const int res = p.res;
    const F restLen = T::set1(p.restDiag);
    const F alpha   = T::set1(p.shearAlpha);
    const F tearLen = T::set1(p.restDiag * p.tearRatio);
    const bool tear = p.tearingEnabled != 0;
    const uint32_t bit = antiDiag ? ClothK::kFlagA : ClothK::kFlagD;

    for (int k = k0; k < k1; ++k) {
        const int iy = 2 * k + color;
        const int rowA = iy * res;
        const int rowB = (iy + 1) * res;
        const int offA = antiDiag ? 1 : 0;
        const int offB = antiDiag ? 0 : 1;

        for (int ix = 0; ix < res - 1; ix += T::N) {
            const int rem = (res - 1) - ix;
            const int ia = rowA + ix + offA;
            const int ib = rowB + ix + offB;
            const int iflag = rowA + ix; // both D and A bits are stored on (ix, iy)

            if (rem >= T::N) {
                F ax = T::load(s.px + ia), ay = T::load(s.py + ia), az = T::load(s.pz + ia), wa = T::load(s.invMass + ia);
                F bx = T::load(s.px + ib), by = T::load(s.py + ib), bz = T::load(s.pz + ib), wb = T::load(s.invMass + ib);
                I fa = T::load_i(s.flags + iflag);
                F dummyS = T::set1(0.0f);

                solve_pair_simd(ax, ay, az, wa, bx, by, bz, wb, fa, bit, dummyS,
                                restLen, alpha, tearLen, tear, T::mask_all(), false);

                T::store(s.px + ia, ax); T::store(s.py + ia, ay); T::store(s.pz + ia, az);
                T::store(s.px + ib, bx); T::store(s.py + ib, by); T::store(s.pz + ib, bz);
                if (tear) T::store_i(s.flags + iflag, fa);
            } else {
                const M m = T::lane_lt(rem);
                F ax = T::mask_load(s.px + ia, m), ay = T::mask_load(s.py + ia, m), az = T::mask_load(s.pz + ia, m), wa = T::mask_load(s.invMass + ia, m);
                F bx = T::mask_load(s.px + ib, m), by = T::mask_load(s.py + ib, m), bz = T::mask_load(s.pz + ib, m), wb = T::mask_load(s.invMass + ib, m);
                I fa = T::mask_load_i(s.flags + iflag, m);
                F dummyS = T::set1(0.0f);

                solve_pair_simd(ax, ay, az, wa, bx, by, bz, wb, fa, bit, dummyS,
                                restLen, alpha, tearLen, tear, m, false);

                T::mask_store(s.px + ia, m, ax); T::mask_store(s.py + ia, m, ay); T::mask_store(s.pz + ia, m, az);
                T::mask_store(s.px + ib, m, bx); T::mask_store(s.py + ib, m, by); T::mask_store(s.pz + ib, m, bz);
                if (tear) T::mask_store_i(s.flags + iflag, m, fa);
            }
        }
    }
}

static void solve_bv_chunk(const ClothK::Params& p, ClothK::StateSoA& s, int color, int g0, int g1)
{
    using F = typename T::F;
    using I = typename T::I;
    using M = typename T::M;

    const int res = p.res;
    const F restLen = T::set1(2.0f * p.restDy);
    const F alpha   = T::set1(p.bendAlpha);
    const F tearLen = T::set1(2.0f * p.restDy * p.tearRatio);

    for (int g = g0; g < g1; ++g) {
        const int baseY = 4 * g + (color == 0 ? 0 : 2);
        for (int sub = 0; sub < 2; ++sub) {
            const int iy = baseY + sub;
            if (iy + 2 >= res) continue;
            const int rowA = iy * res;
            const int rowM = (iy + 1) * res;
            const int rowB = (iy + 2) * res;
            for (int ix = 0; ix < res; ix += T::N) {
                const int ia = rowA + ix;
                const int im = rowM + ix;
                const int ib = rowB + ix;
                F ax = T::load(s.px + ia), ay = T::load(s.py + ia), az = T::load(s.pz + ia), wa = T::load(s.invMass + ia);
                F bx = T::load(s.px + ib), by = T::load(s.py + ib), bz = T::load(s.pz + ib), wb = T::load(s.invMass + ib);
                I fa = T::load_i(s.flags + ia);
                I fm = T::load_i(s.flags + im);
                F dummyS = T::set1(0.0f);

                const M intactV0 = T::cmp_neq_i(T::and_i(fa, T::set1_i((int32_t)ClothK::kFlagV)), T::set1_i(0));
                const M intactV1 = T::cmp_neq_i(T::and_i(fm, T::set1_i((int32_t)ClothK::kFlagV)), T::set1_i(0));
                const M valid = T::and_m(intactV0, intactV1);

                solve_pair_simd(ax, ay, az, wa, bx, by, bz, wb, fa, ClothK::kFlagBV, dummyS,
                                restLen, alpha, tearLen, false, valid, false);

                T::store(s.px + ia, ax); T::store(s.py + ia, ay); T::store(s.pz + ia, az);
                T::store(s.px + ib, bx); T::store(s.py + ib, by); T::store(s.pz + ib, bz);
            }
        }
    }
}

static void collide_chunk(const ClothK::Params& p, ClothK::StateSoA& s, int iy0, int iy1, ClothK::BallImpulse& impOut)
{
    using F = typename T::F;
    using M = typename T::M;

    const int res = p.res;
    const F invDt = T::set1(1.0f / (p.dt > 1e-6f ? p.dt : 1e-6f));
    const F dtV   = T::set1(p.dt);
    const F zero  = T::set1(0.0f);
    const F one   = T::set1(1.0f);
    const F maxSpd = T::set1(p.maxSpeed);

    const bool hasBall = p.ballR > 0.001f;
    const float effR = p.ballR + p.clothThickness;
    const F bx = T::set1(p.ballX), by = T::set1(p.ballY), bz = T::set1(p.ballZ);
    const F bvx = T::set1(p.ballVx), bvy = T::set1(p.ballVy), bvz = T::set1(p.ballVz);
    const F rEff = T::set1(effR);
    const F rEff2 = T::set1(effR * effR);
    const F fricScale = T::set1(1.0f - p.friction);

    const F gndY = T::set1(p.groundY + 0.008f);
    const F gndFric = T::set1(1.0f - p.groundFriction);

    F accIx = zero, accIy = zero, accIz = zero;

    for (int iy = iy0; iy < iy1; ++iy) {
        const int row = iy * res;
        for (int ix = 0; ix < res; ix += T::N) {
            const int idx = row + ix;
            const F w = T::load(s.invMass + idx);
            const M freeM = T::cmp_gt(w, zero);

            F px = T::load(s.px + idx);
            F py = T::load(s.py + idx);
            F pz = T::load(s.pz + idx);
            const F ox = T::load(s.ox + idx);
            const F oy = T::load(s.oy + idx);
            const F oz = T::load(s.oz + idx);

            if (hasBall) {
                const F dx = T::sub(px, bx);
                const F dy = T::sub(py, by);
                const F dz = T::sub(pz, bz);
                const F d2 = T::fmadd(dx, dx, T::fmadd(dy, dy, T::mul(dz, dz)));
                const M hit = T::and_m(freeM, T::cmp_lt(d2, rEff2));
                if (T::any(hit)) {
                    const F d = T::sqrt(T::max(d2, T::set1(1e-10f)));
                    const F invD = T::div(one, d);
                    const F nx = T::mul(dx, invD);
                    const F ny = T::mul(dy, invD);
                    const F nz = T::mul(dz, invD);

                    const F pushX = T::fmadd(nx, rEff, bx);
                    const F pushY = T::fmadd(ny, rEff, by);
                    const F pushZ = T::fmadd(nz, rEff, bz);

                    // Relative displacement minus ball motion for tangential Coulomb-like friction
                    const F relDx = T::fnmadd(bvx, dtV, T::sub(pushX, ox));
                    const F relDy = T::fnmadd(bvy, dtV, T::sub(pushY, oy));
                    const F relDz = T::fnmadd(bvz, dtV, T::sub(pushZ, oz));
                    const F vn = T::fmadd(relDx, nx, T::fmadd(relDy, ny, T::mul(relDz, nz)));
                    const F tx = T::fnmadd(vn, nx, relDx);
                    const F ty = T::fnmadd(vn, ny, relDy);
                    const F tz = T::fnmadd(vn, nz, relDz);

                    // Damped tangential slip: subtract (1 - fricScale) * tangent
                    const F dampF = T::sub(one, fricScale);
                    const F fx = T::fnmadd(dampF, tx, pushX);
                    const F fy = T::fnmadd(dampF, ty, pushY);
                    const F fz = T::fnmadd(dampF, tz, pushZ);

                    accIx = T::select(hit, T::add(accIx, T::sub(px, fx)), accIx);
                    accIy = T::select(hit, T::add(accIy, T::sub(py, fy)), accIy);
                    accIz = T::select(hit, T::add(accIz, T::sub(pz, fz)), accIz);

                    px = T::select(hit, fx, px);
                    py = T::select(hit, fy, py);
                    pz = T::select(hit, fz, pz);
                }
            }

            // Ground plane collision
            const M hitGnd = T::and_m(freeM, T::cmp_lt(py, gndY));
            if (T::any(hitGnd)) {
                py = T::select(hitGnd, gndY, py);
                const F gdx = T::sub(px, ox);
                const F gdz = T::sub(pz, oz);
                px = T::select(hitGnd, T::fmadd(gdx, gndFric, ox), px);
                pz = T::select(hitGnd, T::fmadd(gdz, gndFric, oz), pz);
            }

            // Derive velocity from position delta (XPBD) with speed clamp
            F vx = T::mul(T::sub(px, ox), invDt);
            F vy = T::mul(T::sub(py, oy), invDt);
            F vz = T::mul(T::sub(pz, oz), invDt);
            const F sp2 = T::fmadd(vx, vx, T::fmadd(vy, vy, T::mul(vz, vz)));
            const M tooFast = T::cmp_gt(sp2, T::mul(maxSpd, maxSpd));
            if (T::any(tooFast)) {
                const F scale = T::div(maxSpd, T::sqrt(T::max(sp2, T::set1(1e-8f))));
                vx = T::select(tooFast, T::mul(vx, scale), vx);
                vy = T::select(tooFast, T::mul(vy, scale), vy);
                vz = T::select(tooFast, T::mul(vz, scale), vz);
            }

            T::store(s.px + idx, T::select(freeM, px, ox));
            T::store(s.py + idx, T::select(freeM, py, oy));
            T::store(s.pz + idx, T::select(freeM, pz, oz));
            T::store(s.vx + idx, T::select(freeM, vx, zero));
            T::store(s.vy + idx, T::select(freeM, vy, zero));
            T::store(s.vz + idx, T::select(freeM, vz, zero));
        }
    }

    if (p.ballInvMass > 0.0f) {
        const float sImp = p.vertMassScale / (p.dt > 1e-6f ? p.dt : 1e-6f);
        impOut.ix = T::hsum(accIx) * sImp;
        impOut.iy = T::hsum(accIy) * sImp;
        impOut.iz = T::hsum(accIz) * sImp;
    } else {
        impOut.ix = impOut.iy = impOut.iz = 0.0f;
    }
}

static void normals_chunk(const ClothK::Params& p, ClothK::StateSoA& s, int iy0, int iy1)
{
    using F = typename T::F;

    const int res = p.res;
    const F eps = T::set1(1e-10f);

    for (int iy = iy0; iy < iy1; ++iy) {
        const int yUp = (iy > 0) ? (iy - 1) : 0;
        const int yDn = (iy + 1 < res) ? (iy + 1) : (res - 1);
        const int row = iy * res;
        const int rowU = yUp * res;
        const int rowD = yDn * res;

        for (int ix = 0; ix < res; ix += T::N) {
            const int idx = row + ix;
            F lx, ly, lz, rx, ry, rz;

            if (ix > 0) {
                lx = T::load(s.px + idx - 1);
                ly = T::load(s.py + idx - 1);
                lz = T::load(s.pz + idx - 1);
            } else {
                // Boundary ix == 0: scalar lane 0 uses idx, lanes 1..N-1 use idx-1
                alignas(64) float bufX[T::N], bufY[T::N], bufZ[T::N];
                for (int l = 0; l < T::N; ++l) {
                    const int cx = (ix + l > 0) ? (ix + l - 1) : 0;
                    bufX[l] = s.px[row + cx];
                    bufY[l] = s.py[row + cx];
                    bufZ[l] = s.pz[row + cx];
                }
                lx = T::load(bufX); ly = T::load(bufY); lz = T::load(bufZ);
            }

            if (ix + T::N < res) {
                rx = T::load(s.px + idx + 1);
                ry = T::load(s.py + idx + 1);
                rz = T::load(s.pz + idx + 1);
            } else {
                alignas(64) float bufX[T::N], bufY[T::N], bufZ[T::N];
                for (int l = 0; l < T::N; ++l) {
                    const int cx = (ix + l + 1 < res) ? (ix + l + 1) : (res - 1);
                    bufX[l] = s.px[row + cx];
                    bufY[l] = s.py[row + cx];
                    bufZ[l] = s.pz[row + cx];
                }
                rx = T::load(bufX); ry = T::load(bufY); rz = T::load(bufZ);
            }

            const F ux = T::load(s.px + rowU + ix), uy = T::load(s.py + rowU + ix), uz = T::load(s.pz + rowU + ix);
            const F dx = T::load(s.px + rowD + ix), dy = T::load(s.py + rowD + ix), dz = T::load(s.pz + rowD + ix);

            const F tx = T::sub(rx, lx), ty = T::sub(ry, ly), tz = T::sub(rz, lz);
            const F bx = T::sub(dx, ux), by = T::sub(dy, uy), bz = T::sub(dz, uz);

            // Cross(T, B) -> +Y for horizontal XZ cloth (T=+X, B=+Z => B x T = +Y)
            const F nx = T::fnmadd(by, tz, T::mul(bz, ty));
            const F ny = T::fnmadd(bz, tx, T::mul(bx, tz));
            const F nz = T::fnmadd(bx, ty, T::mul(by, tx));

            const F n2 = T::fmadd(nx, nx, T::fmadd(ny, ny, T::mul(nz, nz)));
            const F invL = T::inv_sqrt(T::max(n2, eps));

            T::store(s.nx + idx, T::mul(nx, invL));
            T::store(s.ny + idx, T::mul(ny, invL));
            T::store(s.nz + idx, T::mul(nz, invL));
        }
    }
}

#endif // CLOTH_SIMD_KERNEL
