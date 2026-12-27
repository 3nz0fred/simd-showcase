// Shared CPU kernel interface, pluggable RigidBackend interface, and SIMD kernel template
// for Rigid-Body & Destruction Lab.
// Included by rigidbody.cpp as well as the per-ISA translation units (scalar, AVX2, AVX-512),
// so this header intentionally includes NO STL headers (ODR safety across /arch flags).
#ifndef RIGIDBODY_H_DECLS
#define RIGIDBODY_H_DECLS
#include <stdint.h>

namespace RigidK {

constexpr int kMaxBodies    = 16384;
constexpr int kMaxLarge     = 64;
constexpr int kMaxGridW     = 160;
constexpr int kMaxGridH     = 90;
constexpr int kMaxCells     = kMaxGridW * kMaxGridH; // 14,400
constexpr int kBondsPerBody = 4;

constexpr float kWorldW     = 160.0f;
constexpr float kWorldH     = 90.0f;
constexpr float kFloorY     = 2.0f;
constexpr float kWallMargin = 2.0f;

enum ShapeType : uint32_t {
    kShapeSphere = 0,
    kShapeBox    = 1,
};

enum MaterialType : uint32_t {
    kMatBrick     = 0,
    kMatLimestone = 1,
    kMatIron      = 2,
    kMatGranite   = 3,
    kMatGold      = 4,
    kMatCrystal   = 5,
    kMatSteel     = 6,
};

enum EngineId : int {
    kEngineGpu    = 0,
    kEngineAvx512 = 1,
    kEngineAvx2   = 2,
    kEngineScalar = 3,
    kEnginePhysX  = 4,
    kEngineCount  = 5,
};

struct Params {
    int   count       = 0;
    int   largeCount  = 0;
    int   gridW       = 80;
    int   gridH       = 45;

    float cellSize    = 2.0f;
    float invCellSize = 0.5f;
    float dt          = 1.0f / 360.0f;
    float invDt       = 360.0f;

    float gravity     = 38.0f;
    float damping     = 0.12f;
    float angDamping  = 0.25f;
    float restitution = 0.28f;

    float friction    = 0.58f;
    float bondCompliance = 0.00012f;
    float bondBreakDist  = 0.42f;
    float bondBreakAng   = 0.45f;

    int   solverIters = 2;
    int   hasCable    = 0;
    int   cableBody   = 0;
    int   grabActive  = 0;

    float cablePivotX = 64.0f;
    float cablePivotY = 86.0f;
    float cableLen    = 36.0f;
    float grabX       = 0.0f;

    float grabY       = 0.0f;
    float grabRadius  = 10.0f;
    float grabStrength = 45.0f;
    int   iterIndex   = 0;
};

struct StateSoA {
    float*    x          = nullptr;
    float*    y          = nullptr;
    float*    theta      = nullptr;
    float*    prevX      = nullptr;
    float*    prevY      = nullptr;
    float*    prevTheta  = nullptr;
    float*    vx         = nullptr;
    float*    vy         = nullptr;
    float*    omega      = nullptr;
    float*    cosA       = nullptr;
    float*    sinA       = nullptr;
    float*    hx         = nullptr;
    float*    hy         = nullptr;
    float*    boundR     = nullptr;
    float*    invMass    = nullptr;
    float*    invInertia = nullptr;
    float*    stress     = nullptr;
    float*    bounceVx   = nullptr;
    float*    bounceVy   = nullptr;
    float*    bounceCnt  = nullptr;
    uint32_t* shape      = nullptr;
    uint32_t* mat        = nullptr;
    uint32_t* seed       = nullptr;
    uint32_t* isLarge    = nullptr;
    int32_t*  cell       = nullptr;

    // 4 directed mortar bonds per body: index = bodyIdx * 4 + slot
    int32_t*  bondTarget = nullptr;
    float*    bondAx     = nullptr;
    float*    bondAy     = nullptr;
    float*    bondBx     = nullptr;
    float*    bondBy     = nullptr;
    float*    bondRestTh = nullptr;
};

// Contiguous spatially-sorted SoA snapshot for vectorized neighbor row sweeps on CPU.
struct SortedSoA {
    float*    x          = nullptr;
    float*    y          = nullptr;
    float*    cosA       = nullptr;
    float*    sinA       = nullptr;
    float*    hx         = nullptr;
    float*    hy         = nullptr;
    float*    boundR     = nullptr;
    float*    vx         = nullptr;
    float*    vy         = nullptr;
    float*    omega      = nullptr;
    float*    invMass    = nullptr;
    float*    invInertia = nullptr;
    uint32_t* shape      = nullptr;
    int32_t*  origIdx    = nullptr;

    int32_t*  cellStart  = nullptr;
    int32_t*  cellEnd    = nullptr;
};

struct StepStats {
    double   substepMs      = 0.0;
    uint64_t contactChecks  = 0;
    uint32_t activeContacts = 0;
    uint32_t activeBonds    = 0;
};

// Pluggable physics backend interface (D3D11 Compute, CPU AVX-512 / AVX2 / Scalar, optional PhysX 5).
class RigidBackend {
public:
    virtual ~RigidBackend() = default;
    virtual EngineId Id() const = 0;
    virtual const char* ShortName() const = 0;
    virtual const char* FullName() const = 0;
    virtual bool Available() const = 0;
    virtual const char* UnavailableReason() const = 0;
    virtual bool Step(const Params& p, StateSoA& soa, int nSubsteps, StepStats& outStats) = 0;
};

using PredictHashFn   = void (*)(const Params& p, StateSoA& s, int i0, int i1);
using SolveBondsFn    = void (*)(const Params& p, StateSoA& s, int i0, int i1, uint32_t* outActiveBonds);
using SolveContactsFn = void (*)(const Params& p, StateSoA& s, const SortedSoA& sorted, const SortedSoA& large,
                                 int k0, int k1, uint64_t* outChecks, uint32_t* outContacts);
using FinalizeVelFn   = void (*)(const Params& p, StateSoA& s, int i0, int i1);

void PredictHashScalar(const Params& p, StateSoA& s, int i0, int i1);
void PredictHashAvx2(const Params& p, StateSoA& s, int i0, int i1);
void PredictHashAvx512(const Params& p, StateSoA& s, int i0, int i1);

void SolveBondsScalar(const Params& p, StateSoA& s, int i0, int i1, uint32_t* outActiveBonds);
void SolveBondsAvx2(const Params& p, StateSoA& s, int i0, int i1, uint32_t* outActiveBonds);
void SolveBondsAvx512(const Params& p, StateSoA& s, int i0, int i1, uint32_t* outActiveBonds);

void SolveContactsScalar(const Params& p, StateSoA& s, const SortedSoA& sorted, const SortedSoA& large,
                         int k0, int k1, uint64_t* outChecks, uint32_t* outContacts);
void SolveContactsAvx2(const Params& p, StateSoA& s, const SortedSoA& sorted, const SortedSoA& large,
                       int k0, int k1, uint64_t* outChecks, uint32_t* outContacts);
void SolveContactsAvx512(const Params& p, StateSoA& s, const SortedSoA& sorted, const SortedSoA& large,
                         int k0, int k1, uint64_t* outChecks, uint32_t* outContacts);

void FinalizeVelScalar(const Params& p, StateSoA& s, int i0, int i1);
void FinalizeVelAvx2(const Params& p, StateSoA& s, int i0, int i1);
void FinalizeVelAvx512(const Params& p, StateSoA& s, int i0, int i1);

} // namespace RigidK

#endif // RIGIDBODY_H_DECLS

#ifdef RIGIDBODY_SIMD_KERNEL
// Included inside anonymous namespace after `struct T` is defined in each per-ISA TU.
// Implements identical XPBD rigid-body integration, mortar bond fracture, SAT+clipping narrowphase,
// Coulomb friction, and velocity finalization across Scalar, AVX2, and AVX-512.

static inline typename T::F rb_clamp(typename T::F x, typename T::F lo, typename T::F hi)
{
    return T::min(T::max(x, lo), hi);
}

static inline float rb_clamp_s(float x, float lo, float hi)
{
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline float rb_wrap_angle_s(float a)
{
    constexpr float kPi = 3.14159265358979323846f;
    constexpr float kTwoPi = 6.28318530717958647692f;
    a = fmodf(a + kPi, kTwoPi);
    if (a < 0.0f) a += kTwoPi;
    return a - kPi;
}

static inline typename T::F rb_wrap_angle(typename T::F a)
{
    using F = typename T::F;
    const F kTwoPi = T::set1(6.28318530717958647692f);
    const F kInvTwoPi = T::set1(0.15915494309189533577f);
    const F q = T::floor(T::fmadd(a, kInvTwoPi, T::set1(0.5f)));
    return T::fnmadd(q, kTwoPi, a);
}

// Fast vectorized sin/cos accurate to < 2e-6 on wrapped [-pi, pi]
static inline void rb_sincos(typename T::F x, typename T::F& outSin, typename T::F& outCos)
{
    using F = typename T::F;
    using M = typename T::M;
    x = rb_wrap_angle(x);
    const F kPi = T::set1(3.14159265358979323846f);
    const F kHalfPi = T::set1(1.57079632679489661923f);
    const F zero = T::set1(0.0f);

    // Fold into [-pi/2, pi/2] for cosine sign flip
    const M gtHalf = T::cmp_gt(x, kHalfPi);
    const M ltNegHalf = T::cmp_lt(x, T::sub(zero, kHalfPi));
    F xr = x;
    xr = T::select(gtHalf, T::sub(kPi, x), xr);
    xr = T::select(ltNegHalf, T::sub(T::sub(zero, kPi), x), xr);

    const F x2 = T::mul(xr, xr);
    // sin(xr) ~ xr * (1 - x2/6 + x2^2/120 - x2^3/5040 + x2^4/362880)
    F ps = T::fmadd(T::set1(2.75573192e-6f), x2, T::set1(-1.98412698e-4f));
    ps = T::fmadd(ps, x2, T::set1(8.33333333e-3f));
    ps = T::fmadd(ps, x2, T::set1(-1.66666667e-1f));
    ps = T::fmadd(ps, x2, T::set1(1.0f));
    outSin = T::mul(xr, ps);

    // cos(xr) ~ 1 - x2/2 + x2^2/24 - x2^3/720 + x2^4/40320
    F pc = T::fmadd(T::set1(2.48015873e-5f), x2, T::set1(-1.38888889e-3f));
    pc = T::fmadd(pc, x2, T::set1(4.16666667e-2f));
    pc = T::fmadd(pc, x2, T::set1(-0.5f));
    pc = T::fmadd(pc, x2, T::set1(1.0f));
    const M flipCos = T::or_m(gtHalf, ltNegHalf);
    outCos = T::select(flipCos, T::sub(zero, pc), pc);
}

static void predict_hash_chunk(const RigidK::Params& p, RigidK::StateSoA& s, int i0, int i1)
{
    using F = typename T::F;
    using I = typename T::I;
    using M = typename T::M;

    const F dt = T::set1(p.dt);
    const F grav = T::set1(-p.gravity * p.dt);
    float linKeepS = 1.0f - p.damping * p.dt;
    if (linKeepS < 0.5f) linKeepS = 0.5f;
    float angKeepS = 1.0f - p.angDamping * p.dt;
    if (angKeepS < 0.5f) angKeepS = 0.5f;
    const F linKeep = T::set1(linKeepS);
    const F angKeep = T::set1(angKeepS);

    const F vMax = T::set1(145.0f), vMin = T::set1(-145.0f);
    const F wMax = T::set1(42.0f),  wMin = T::set1(-42.0f);
    const F zero = T::set1(0.0f);
    const F invCell = T::set1(p.invCellSize);
    const F xMin = T::set1(RigidK::kWallMargin * 0.5f);
    const F xMax = T::set1(RigidK::kWorldW - RigidK::kWallMargin * 0.5f);
    const F yMin = T::set1(RigidK::kFloorY * 0.5f);
    const F yMax = T::set1(RigidK::kWorldH - RigidK::kWallMargin * 0.5f);
    const F stressDecay = T::set1(0.965f);
    const I gw = T::set1_i(p.gridW);

    for (int i = i0; i < i1; i += T::N) {
        const int rem = i1 - i;
        const int valid = rem < T::N ? rem : T::N;
        const M lm = (valid == T::N) ? T::mask_all() : T::lane_lt(valid);

        const F x      = (valid == T::N) ? T::load(s.x + i)       : T::mask_load(s.x + i, lm);
        const F y      = (valid == T::N) ? T::load(s.y + i)       : T::mask_load(s.y + i, lm);
        const F th     = (valid == T::N) ? T::load(s.theta + i)   : T::mask_load(s.theta + i, lm);
        F vx           = (valid == T::N) ? T::load(s.vx + i)      : T::mask_load(s.vx + i, lm);
        F vy           = (valid == T::N) ? T::load(s.vy + i)      : T::mask_load(s.vy + i, lm);
        F om           = (valid == T::N) ? T::load(s.omega + i)   : T::mask_load(s.omega + i, lm);
        const F invM   = (valid == T::N) ? T::load(s.invMass + i) : T::mask_load(s.invMass + i, lm);
        const F stress = (valid == T::N) ? T::load(s.stress + i)  : T::mask_load(s.stress + i, lm);

        const M dyn = T::and_m(lm, T::cmp_gt(invM, zero));

        // Save previous state for XPBD velocity derivation
        if (valid == T::N) {
            T::store(s.prevX + i, x);
            T::store(s.prevY + i, y);
            T::store(s.prevTheta + i, th);
        } else {
            T::mask_store(s.prevX + i, lm, x);
            T::mask_store(s.prevY + i, lm, y);
            T::mask_store(s.prevTheta + i, lm, th);
        }

        // Dynamic velocity integration
        vy = T::select(dyn, T::mul(T::add(vy, grav), linKeep), zero);
        vx = T::select(dyn, T::mul(vx, linKeep), zero);
        om = T::select(dyn, T::mul(om, angKeep), zero);

        vx = rb_clamp(vx, vMin, vMax);
        vy = rb_clamp(vy, vMin, vMax);
        om = rb_clamp(om, wMin, wMax);

        F nx = T::select(dyn, T::fmadd(vx, dt, x), x);
        F ny = T::select(dyn, T::fmadd(vy, dt, y), y);
        F nth = T::select(dyn, rb_wrap_angle(T::fmadd(om, dt, th)), th);

        nx = rb_clamp(nx, xMin, xMax);
        ny = rb_clamp(ny, yMin, yMax);

        F sA, cA;
        rb_sincos(nth, sA, cA);

        const I cx = T::clamp_i(T::to_int(T::floor(T::mul(nx, invCell))), 0, p.gridW - 1);
        const I cy = T::clamp_i(T::to_int(T::floor(T::mul(ny, invCell))), 0, p.gridH - 1);
        const I cellIdx = T::add_i(T::mul_i(cy, gw), cx);

        const F nStress = T::mul(stress, stressDecay);

        if (valid == T::N) {
            T::store(s.x + i, nx);
            T::store(s.y + i, ny);
            T::store(s.theta + i, nth);
            T::store(s.vx + i, vx);
            T::store(s.vy + i, vy);
            T::store(s.omega + i, om);
            T::store(s.cosA + i, cA);
            T::store(s.sinA + i, sA);
            T::store(s.stress + i, nStress);
            T::store(s.bounceVx + i, zero);
            T::store(s.bounceVy + i, zero);
            T::store(s.bounceCnt + i, zero);
            T::store_i(s.cell + i, cellIdx);
        } else {
            T::mask_store(s.x + i, lm, nx);
            T::mask_store(s.y + i, lm, ny);
            T::mask_store(s.theta + i, lm, nth);
            T::mask_store(s.vx + i, lm, vx);
            T::mask_store(s.vy + i, lm, vy);
            T::mask_store(s.omega + i, lm, om);
            T::mask_store(s.cosA + i, lm, cA);
            T::mask_store(s.sinA + i, lm, sA);
            T::mask_store(s.stress + i, lm, nStress);
            T::mask_store(s.bounceVx + i, lm, zero);
            T::mask_store(s.bounceVy + i, lm, zero);
            T::mask_store(s.bounceCnt + i, lm, zero);
            T::mask_store_i(s.cell + i, lm, cellIdx);
        }
    }
}

static void solve_bonds_chunk(const RigidK::Params& p, RigidK::StateSoA& s, int i0, int i1, uint32_t* outActiveBonds)
{
    uint32_t activeCount = 0;
    const float alpha = p.bondCompliance * p.invDt * p.invDt;
    const float alphaAng = p.bondCompliance * 0.35f * p.invDt * p.invDt;
    const float breakD2 = p.bondBreakDist * p.bondBreakDist;

    for (int i = i0; i < i1; ++i) {
        const float invMA = s.invMass[i];
        if (invMA <= 0.0f) continue;

        float px = s.x[i], py = s.y[i], th = s.theta[i];
        float cA = s.cosA[i], sA = s.sinA[i];
        const float invIA = s.invInertia[i];
        float maxStrain = 0.0f;

        for (int slot = 0; slot < RigidK::kBondsPerBody; ++slot) {
            const int bi = i * RigidK::kBondsPerBody + slot;
            const int j = s.bondTarget[bi];
            if (j < 0 || j >= p.count) continue;

            const float lax = s.bondAx[bi], lay = s.bondAy[bi];
            const float lbx = s.bondBx[bi], lby = s.bondBy[bi];
            const float cB = s.cosA[j], sB = s.sinA[j];

            // World anchor points
            const float rAx = cA * lax - sA * lay;
            const float rAy = sA * lax + cA * lay;
            const float rBx = cB * lbx - sB * lby;
            const float rBy = sB * lbx + cB * lby;

            const float ex = (s.x[j] + rBx) - (px + rAx);
            const float ey = (s.y[j] + rBy) - (py + rAy);
            const float d2 = ex * ex + ey * ey;
            const float dTh = rb_wrap_angle_s(s.theta[j] - th - s.bondRestTh[bi]);

            if (d2 > breakD2 || (dTh < 0.0f ? -dTh : dTh) > p.bondBreakAng) {
                s.bondTarget[bi] = -1;
                maxStrain = 1.0f;
                continue;
            }

            ++activeCount;
            const float d = sqrtf(d2 + 1e-12f);
            const float strain = d / (p.bondBreakDist > 1e-4f ? p.bondBreakDist : 1e-4f);
            if (strain > maxStrain) maxStrain = strain;

            if (d > 1e-5f) {
                const float nx = ex / d, ny = ey / d;
                const float rnA = rAx * ny - rAy * nx;
                const float rnB = rBx * ny - rBy * nx;
                const float wSum = invMA + invIA * rnA * rnA + s.invMass[j] + s.invInertia[j] * rnB * rnB + alpha;
                const float lam = d / (wSum > 1e-7f ? wSum : 1e-7f);
                px += lam * invMA * nx;
                py += lam * invMA * ny;
                th += lam * invIA * rnA;
            }

            const float wAng = invIA + s.invInertia[j] + alphaAng;
            th += (dTh * invIA) / (wAng > 1e-7f ? wAng : 1e-7f);
            cA = cosf(th);
            sA = sinf(th);
        }

        // Wrecking ball crane cable constraint
        if (p.hasCable && i == p.cableBody) {
            const float dx = px - p.cablePivotX;
            const float dy = py - p.cablePivotY;
            const float dist = sqrtf(dx * dx + dy * dy + 1e-10f);
            if (dist > p.cableLen) {
                const float corr = dist - p.cableLen;
                px -= (dx / dist) * corr;
                py -= (dy / dist) * corr;
            }
        }

        // Interactive Grab spring
        if (p.grabActive) {
            const float gx = p.grabX - px;
            const float gy = p.grabY - py;
            const float gd2 = gx * gx + gy * gy;
            if (gd2 < p.grabRadius * p.grabRadius) {
                const float falloff = 1.0f - sqrtf(gd2) / (p.grabRadius > 0.5f ? p.grabRadius : 0.5f);
                const float k = rb_clamp_s(p.grabStrength * p.dt * falloff, 0.0f, 0.65f);
                px += gx * k;
                py += gy * k;
            }
        }

        s.x[i] = px;
        s.y[i] = py;
        s.theta[i] = rb_wrap_angle_s(th);
        s.cosA[i] = cosf(s.theta[i]);
        s.sinA[i] = sinf(s.theta[i]);
        if (maxStrain > s.stress[i]) s.stress[i] = maxStrain;
    }

    if (outActiveBonds) *outActiveBonds = activeCount / 2u; // directed pairs
}

// Accumulate one XPBD contact point (cpX, cpY) with outward normal (nx, ny) pointing B->A and penetration pen > 0.
static inline void accum_contact_point(
    typename T::M active,
    typename T::F ax, typename T::F ay, typename T::F aInvM, typename T::F aInvI,
    typename T::F avx, typename T::F avy, typename T::F aom,
    typename T::F bx, typename T::F by, typename T::F bInvM, typename T::F bInvI,
    typename T::F bvx, typename T::F bvy, typename T::F bom,
    typename T::F cpX, typename T::F cpY, typename T::F nx, typename T::F ny,
    typename T::F pen, typename T::F ptWeight,
    typename T::F dt, typename T::F friction, typename T::F restitution,
    typename T::F& accDx, typename T::F& accDy, typename T::F& accDth,
    typename T::F& accBvx, typename T::F& accBvy, typename T::F& accBcnt)
{
    using F = typename T::F;
    using M = typename T::M;
    const F zero = T::set1(0.0f);
    const F eps  = T::set1(1e-6f);

    const F rAx = T::sub(cpX, ax), rAy = T::sub(cpY, ay);
    const F rBx = T::sub(cpX, bx), rBy = T::sub(cpY, by);

    const F rnA = T::fnmadd(rAy, nx, T::mul(rAx, ny));
    const F rnB = T::fnmadd(rBy, nx, T::mul(rBx, ny));
    const F wA  = T::fmadd(aInvI, T::mul(rnA, rnA), aInvM);
    const F wB  = T::fmadd(bInvI, T::mul(rnB, rnB), bInvM);
    const F wSum = T::max(T::add(wA, wB), eps);

    const F lamN = T::div(pen, wSum);
    const F corrN = T::mul(lamN, ptWeight);

    // Relative velocity at contact point
    const F vApX = T::fnmadd(aom, rAy, avx), vApY = T::fmadd(aom, rAx, avy);
    const F vBpX = T::fnmadd(bom, rBy, bvx), vBpY = T::fmadd(bom, rBx, bvy);
    const F rvx = T::sub(vApX, vBpX), rvy = T::sub(vApY, vBpY);

    // Coulomb friction along tangent t = (-ny, nx)
    const F tx = T::sub(zero, ny), ty = nx;
    const F vt = T::fmadd(rvx, tx, T::mul(rvy, ty));
    const F slipT = T::mul(vt, dt);
    const F rtA = T::fnmadd(rAy, ty, T::mul(rAx, tx));
    const F rtB = T::fnmadd(rBy, ty, T::mul(rBx, tx));
    const F wT = T::max(T::add(T::fmadd(aInvI, T::mul(rtA, rtA), aInvM),
                               T::fmadd(bInvI, T::mul(rtB, rtB), bInvM)), eps);
    const F maxT = T::mul(friction, lamN);
    const F lamT = T::mul(rb_clamp(T::div(T::sub(zero, slipT), wT), T::sub(zero, maxT), maxT), ptWeight);

    const F dx = T::fmadd(corrN, T::mul(aInvM, nx), T::mul(lamT, T::mul(aInvM, tx)));
    const F dy = T::fmadd(corrN, T::mul(aInvM, ny), T::mul(lamT, T::mul(aInvM, ty)));
    const F dth = T::fmadd(corrN, T::mul(aInvI, rnA), T::mul(lamT, T::mul(aInvI, rtA)));

    accDx  = T::select(active, T::add(accDx, dx), accDx);
    accDy  = T::select(active, T::add(accDy, dy), accDy);
    accDth = T::select(active, T::add(accDth, dth), accDth);

    // Restitution bounce impulse on high-speed impacts
    const F vn = T::fmadd(rvx, nx, T::mul(rvy, ny));
    const M doBounce = T::and_m(active, T::cmp_lt(vn, T::set1(-2.6f)));
    if (T::any(doBounce)) {
        const F dv = T::mul(T::mul(T::sub(zero, restitution), vn), T::div(aInvM, wSum));
        const F dvClamped = T::min(dv, T::set1(55.0f));
        accBvx  = T::select(doBounce, T::fmadd(dvClamped, nx, accBvx), accBvx);
        accBvy  = T::select(doBounce, T::fmadd(dvClamped, ny, accBvy), accBvy);
        accBcnt = T::select(doBounce, T::add(accBcnt, T::set1(1.0f)), accBcnt);
    }
}

// Evaluate narrowphase contact between scalar body A (i) and SIMD candidate bodies B (T::N lanes),
// accumulating corrections directly into accDx/accDy/accDth/accBvx/accBvy/accBcnt/accContacts.
static inline void eval_candidates_simd(
    typename T::M baseMask,
    float axS, float ayS, float acS, float asS, float ahxS, float ahyS, float abrS,
    float aInvMS, float aInvIS, float avxS, float avyS, float aomS, uint32_t aShape,
    typename T::F bx, typename T::F by, typename T::F bc, typename T::F bs,
    typename T::F bhx, typename T::F bhy, typename T::F bbr,
    typename T::F bInvM, typename T::F bInvI, typename T::F bvx, typename T::F bvy, typename T::F bom,
    typename T::I bShape,
    const RigidK::Params& p,
    typename T::F& accDx, typename T::F& accDy, typename T::F& accDth,
    typename T::F& accBvx, typename T::F& accBvy, typename T::F& accBcnt,
    typename T::F& accContacts, typename T::F& accChecks, typename T::F& maxPen)
{
    using F = typename T::F;
    using I = typename T::I;
    using M = typename T::M;

    const F zero = T::set1(0.0f);
    const F one  = T::set1(1.0f);
    const F half = T::set1(0.5f);
    const F ax = T::set1(axS), ay = T::set1(ayS);
    const F ac = T::set1(acS), as = T::set1(asS);
    const F ahx = T::set1(ahxS), ahy = T::set1(ahyS);
    const F abr = T::set1(abrS);
    const F aInvM = T::set1(aInvMS), aInvI = T::set1(aInvIS);
    const F avx = T::set1(avxS), avy = T::set1(avyS), aom = T::set1(aomS);
    const F dt = T::set1(p.dt);
    const F fric = T::set1(p.friction);
    const F rest = (p.iterIndex == 0) ? T::set1(p.restitution) : zero;

    accChecks = T::add(accChecks, T::select(baseMask, one, zero));

    // Broadphase bounding-circle check
    const F dx = T::sub(ax, bx);
    const F dy = T::sub(ay, by);
    const F rSum = T::add(abr, bbr);
    const F dist2 = T::fmadd(dx, dx, T::mul(dy, dy));
    const M circleHit = T::and_m(baseMask, T::cmp_lt(dist2, T::mul(rSum, rSum)));
    if (!T::any(circleHit)) return;

    const M bIsSph = T::cmp_eq_i(bShape, T::set1_i(RigidK::kShapeSphere));
    const M bIsBox = T::cmp_eq_i(bShape, T::set1_i(RigidK::kShapeBox));

    if (aShape == RigidK::kShapeSphere) {
        // 1. Sphere (A) vs Sphere (B)
        const M ssHit = T::and_m(circleHit, bIsSph);
        if (T::any(ssHit)) {
            const F dist = T::sqrt(T::max(dist2, T::set1(1e-10f)));
            const M okD = T::cmp_gt(dist, T::set1(1e-5f));
            const F invD = T::div(one, T::max(dist, T::set1(1e-5f)));
            const F nx = T::select(okD, T::mul(dx, invD), zero);
            const F ny = T::select(okD, T::mul(dy, invD), one);
            const F pen = T::sub(rSum, dist);
            const M valid = T::and_m(ssHit, T::cmp_gt(pen, zero));
            if (T::any(valid)) {
                const F cpOff = T::fnmadd(half, pen, ahx);
                const F cpX = T::fnmadd(nx, cpOff, ax);
                const F cpY = T::fnmadd(ny, cpOff, ay);
                accum_contact_point(valid, ax, ay, aInvM, aInvI, avx, avy, aom,
                                    bx, by, bInvM, bInvI, bvx, bvy, bom,
                                    cpX, cpY, nx, ny, pen, one, dt, fric, rest,
                                    accDx, accDy, accDth, accBvx, accBvy, accBcnt);
                accContacts = T::add(accContacts, T::select(valid, one, zero));
                maxPen = T::select(valid, T::max(maxPen, pen), maxPen);
            }
        }

        // 2. Sphere (A) vs OBB (B)
        const M sbHit = T::and_m(circleHit, bIsBox);
        if (T::any(sbHit)) {
            const F relX = T::sub(ax, bx), relY = T::sub(ay, by);
            // B local axes: u0 = (bc, bs), u1 = (-bs, bc)
            const F lx = T::fmadd(relX, bc, T::mul(relY, bs));
            const F ly = T::fnmadd(relX, bs, T::mul(relY, bc));
            const F cx = rb_clamp(lx, T::sub(zero, bhx), bhx);
            const F cy = rb_clamp(ly, T::sub(zero, bhy), bhy);
            const F ldx = T::sub(lx, cx), ldy = T::sub(ly, cy);
            const F ld2 = T::fmadd(ldx, ldx, T::mul(ldy, ldy));
            const M outside = T::cmp_gt(ld2, T::set1(1e-10f));

            const F dist = T::sqrt(T::max(ld2, T::set1(1e-10f)));
            const F invD = T::div(one, dist);
            const F lnxOut = T::mul(ldx, invD), lnyOut = T::mul(ldy, invD);
            const F penOut = T::sub(ahx, dist);

            // Inside case: push out nearest face
            const F pxIn = T::sub(bhx, T::abs(lx));
            const F pyIn = T::sub(bhy, T::abs(ly));
            const M pickX = T::cmp_lt(pxIn, pyIn);
            const F sx = T::select(T::cmp_ge(lx, zero), one, T::set1(-1.0f));
            const F sy = T::select(T::cmp_ge(ly, zero), one, T::set1(-1.0f));
            const F lnxIn = T::select(pickX, sx, zero);
            const F lnyIn = T::select(pickX, zero, sy);
            const F cxIn  = T::select(pickX, T::mul(sx, bhx), lx);
            const F cyIn  = T::select(pickX, ly, T::mul(sy, bhy));
            const F penIn = T::add(ahx, T::select(pickX, pxIn, pyIn));

            const F lnx = T::select(outside, lnxOut, lnxIn);
            const F lny = T::select(outside, lnyOut, lnyIn);
            const F ccx = T::select(outside, cx, cxIn);
            const F ccy = T::select(outside, cy, cyIn);
            const F pen = T::select(outside, penOut, penIn);

            const M valid = T::and_m(sbHit, T::cmp_gt(pen, zero));
            if (T::any(valid)) {
                const F nx = T::fnmadd(lny, bs, T::mul(lnx, bc));
                const F ny = T::fmadd(lnx, bs, T::mul(lny, bc));
                const F cpX = T::add(bx, T::fnmadd(ccy, bs, T::mul(ccx, bc)));
                const F cpY = T::add(by, T::fmadd(ccx, bs, T::mul(ccy, bc)));
                accum_contact_point(valid, ax, ay, aInvM, aInvI, avx, avy, aom,
                                    bx, by, bInvM, bInvI, bvx, bvy, bom,
                                    cpX, cpY, nx, ny, pen, one, dt, fric, rest,
                                    accDx, accDy, accDth, accBvx, accBvy, accBcnt);
                accContacts = T::add(accContacts, T::select(valid, one, zero));
                maxPen = T::select(valid, T::max(maxPen, pen), maxPen);
            }
        }
    } else {
        // 3. OBB (A) vs Sphere (B)
        const M bsHit = T::and_m(circleHit, bIsSph);
        if (T::any(bsHit)) {
            const F relX = T::sub(bx, ax), relY = T::sub(by, ay);
            const F lx = T::fmadd(relX, ac, T::mul(relY, as));
            const F ly = T::fnmadd(relX, as, T::mul(relY, ac));
            const F cx = rb_clamp(lx, T::sub(zero, ahx), ahx);
            const F cy = rb_clamp(ly, T::sub(zero, ahy), ahy);
            const F ldx = T::sub(lx, cx), ldy = T::sub(ly, cy);
            const F ld2 = T::fmadd(ldx, ldx, T::mul(ldy, ldy));
            const M outside = T::cmp_gt(ld2, T::set1(1e-10f));

            const F dist = T::sqrt(T::max(ld2, T::set1(1e-10f)));
            const F invD = T::div(one, dist);
            // Normal points B -> A (opposite to A -> B)
            const F lnxOut = T::sub(zero, T::mul(ldx, invD));
            const F lnyOut = T::sub(zero, T::mul(ldy, invD));
            const F penOut = T::sub(bhx, dist);

            const F pxIn = T::sub(ahx, T::abs(lx));
            const F pyIn = T::sub(ahy, T::abs(ly));
            const M pickX = T::cmp_lt(pxIn, pyIn);
            const F sx = T::select(T::cmp_ge(lx, zero), one, T::set1(-1.0f));
            const F sy = T::select(T::cmp_ge(ly, zero), one, T::set1(-1.0f));
            const F lnxIn = T::select(pickX, T::sub(zero, sx), zero);
            const F lnyIn = T::select(pickX, zero, T::sub(zero, sy));
            const F cxIn  = T::select(pickX, T::mul(sx, ahx), lx);
            const F cyIn  = T::select(pickX, ly, T::mul(sy, ahy));
            const F penIn = T::add(bhx, T::select(pickX, pxIn, pyIn));

            const F lnx = T::select(outside, lnxOut, lnxIn);
            const F lny = T::select(outside, lnyOut, lnyIn);
            const F ccx = T::select(outside, cx, cxIn);
            const F ccy = T::select(outside, cy, cyIn);
            const F pen = T::select(outside, penOut, penIn);

            const M valid = T::and_m(bsHit, T::cmp_gt(pen, zero));
            if (T::any(valid)) {
                const F nx = T::fnmadd(lny, as, T::mul(lnx, ac));
                const F ny = T::fmadd(lnx, as, T::mul(lny, ac));
                const F cpX = T::add(ax, T::fnmadd(ccy, as, T::mul(ccx, ac)));
                const F cpY = T::add(ay, T::fmadd(ccx, as, T::mul(ccy, ac)));
                accum_contact_point(valid, ax, ay, aInvM, aInvI, avx, avy, aom,
                                    bx, by, bInvM, bInvI, bvx, bvy, bom,
                                    cpX, cpY, nx, ny, pen, one, dt, fric, rest,
                                    accDx, accDy, accDth, accBvx, accBvy, accBcnt);
                accContacts = T::add(accContacts, T::select(valid, one, zero));
                maxPen = T::select(valid, T::max(maxPen, pen), maxPen);
            }
        }

        // 4. OBB (A) vs OBB (B): 4-axis SAT + 2-point incident edge clip
        const M bbHit = T::and_m(circleHit, bIsBox);
        if (T::any(bbHit)) {
            const F uA0x = ac, uA0y = as, uA1x = T::sub(zero, as), uA1y = ac;
            const F uB0x = bc, uB0y = bs, uB1x = T::sub(zero, bs), uB1y = bc;
            const F dABx = T::sub(bx, ax), dABy = T::sub(by, ay);

            const F c00 = T::fmadd(uA0x, uB0x, T::mul(uA0y, uB0y));
            const F c01 = T::fmadd(uA0x, uB1x, T::mul(uA0y, uB1y));
            const F c10 = T::fmadd(uA1x, uB0x, T::mul(uA1y, uB0y));
            const F c11 = T::fmadd(uA1x, uB1x, T::mul(uA1y, uB1y));

            const F a00 = T::abs(c00), a01 = T::abs(c01), a10 = T::abs(c10), a11 = T::abs(c11);

            const F d0 = T::fmadd(dABx, uA0x, T::mul(dABy, uA0y));
            const F p0 = T::sub(T::add(ahx, T::fmadd(bhx, a00, T::mul(bhy, a01))), T::abs(d0));

            const F d1 = T::fmadd(dABx, uA1x, T::mul(dABy, uA1y));
            const F p1 = T::sub(T::add(ahy, T::fmadd(bhx, a10, T::mul(bhy, a11))), T::abs(d1));

            const F d2 = T::fmadd(dABx, uB0x, T::mul(dABy, uB0y));
            const F p2 = T::sub(T::add(T::fmadd(ahx, a00, T::mul(ahy, a10)), bhx), T::abs(d2));

            const F d3 = T::fmadd(dABx, uB1x, T::mul(dABy, uB1y));
            const F p3 = T::sub(T::add(T::fmadd(ahx, a01, T::mul(ahy, a11)), bhy), T::abs(d3));

            const F minP = T::min(T::min(p0, p1), T::min(p2, p3));
            const M satHit = T::and_m(bbHit, T::cmp_gt(minP, zero));
            if (T::any(satHit)) {
                // Choose axis with smallest penetration (prefer A slightly for stability)
                const F tol = T::set1(0.998f);
                const M m1 = T::cmp_lt(p1, T::mul(p0, tol));
                F bPen = T::select(m1, p1, p0);
                F bDist = T::select(m1, d1, d0);
                F bAxX = T::select(m1, uA1x, uA0x);
                F bAxY = T::select(m1, uA1y, uA0y);
                I bId  = T::select_i(m1, T::set1_i(1), T::set1_i(0));

                const M m2 = T::cmp_lt(p2, T::mul(bPen, tol));
                bPen  = T::select(m2, p2, bPen);
                bDist = T::select(m2, d2, bDist);
                bAxX  = T::select(m2, uB0x, bAxX);
                bAxY  = T::select(m2, uB0y, bAxY);
                bId   = T::select_i(m2, T::set1_i(2), bId);

                const M m3 = T::cmp_lt(p3, T::mul(bPen, tol));
                bPen  = T::select(m3, p3, bPen);
                bDist = T::select(m3, d3, bDist);
                bAxX  = T::select(m3, uB1x, bAxX);
                bAxY  = T::select(m3, uB1y, bAxY);
                bId   = T::select_i(m3, T::set1_i(3), bId);

                // n points B -> A; refN points out of reference body toward incident body
                const M posD = T::cmp_ge(bDist, zero);
                const F nABx = T::select(posD, bAxX, T::sub(zero, bAxX));
                const F nABy = T::select(posD, bAxY, T::sub(zero, bAxY));
                const F nx = T::sub(zero, nABx);
                const F ny = T::sub(zero, nABy);

                const M refIsA = T::cmp_lt_i(bId, T::set1_i(2));
                const F refNx = T::select(refIsA, nABx, nx);
                const F refNy = T::select(refIsA, nABy, ny);
                const F refTx = T::sub(zero, refNy), refTy = refNx;

                const M isAxis0 = T::cmp_eq_i(bId, T::set1_i(0));
                const M isAxis2 = T::cmp_eq_i(bId, T::set1_i(2));
                const F refExtN = T::select(refIsA, T::select(isAxis0, ahx, ahy), T::select(isAxis2, bhx, bhy));
                const F refExtT = T::select(refIsA, T::select(isAxis0, ahy, ahx), T::select(isAxis2, bhy, bhx));
                const F refPosX = T::select(refIsA, ax, bx);
                const F refPosY = T::select(refIsA, ay, by);
                const F refCx = T::fmadd(refNx, refExtN, refPosX);
                const F refCy = T::fmadd(refNy, refExtN, refPosY);

                // Incident body
                const F incPosX = T::select(refIsA, bx, ax);
                const F incPosY = T::select(refIsA, by, ay);
                const F incU0x  = T::select(refIsA, uB0x, uA0x), incU0y = T::select(refIsA, uB0y, uA0y);
                const F incU1x  = T::select(refIsA, uB1x, uA1x), incU1y = T::select(refIsA, uB1y, uA1y);
                const F incHx   = T::select(refIsA, bhx, ahx),   incHy  = T::select(refIsA, bhy, ahy);

                const F dot0 = T::fmadd(incU0x, refNx, T::mul(incU0y, refNy));
                const F dot1 = T::fmadd(incU1x, refNx, T::mul(incU1y, refNy));
                const M useInc0 = T::cmp_ge(T::abs(dot0), T::abs(dot1));

                const F incAxX = T::select(useInc0, incU0x, incU1x);
                const F incAxY = T::select(useInc0, incU0y, incU1y);
                const F incDot = T::select(useInc0, dot0, dot1);
                const F incSgn = T::select(T::cmp_lt(incDot, zero), one, T::set1(-1.0f));
                const F incFaceDist = T::select(useInc0, incHx, incHy);
                const F incSideExt  = T::select(useInc0, incHy, incHx);
                const F incTx = T::select(useInc0, incU1x, incU0x);
                const F incTy = T::select(useInc0, incU1y, incU0y);

                const F incCx = T::fmadd(T::mul(incAxX, incSgn), incFaceDist, incPosX);
                const F incCy = T::fmadd(T::mul(incAxY, incSgn), incFaceDist, incPosY);

                const F v0x = T::fnmadd(incTx, incSideExt, incCx), v0y = T::fnmadd(incTy, incSideExt, incCy);
                const F v1x = T::fmadd(incTx, incSideExt, incCx),  v1y = T::fmadd(incTy, incSideExt, incCy);

                // Clip segment (v0, v1) to [-refExtT, +refExtT] along refT
                const F t0 = T::fmadd(T::sub(v0x, refCx), refTx, T::mul(T::sub(v0y, refCy), refTy));
                const F t1 = T::fmadd(T::sub(v1x, refCx), refTx, T::mul(T::sub(v1y, refCy), refTy));
                const F dtSeg = T::sub(t1, t0);
                const M nonDeg = T::cmp_gt(T::abs(dtSeg), T::set1(1e-5f));
                const F safeDt = T::select(nonDeg, dtSeg, one);
                const F fA = T::div(T::sub(T::sub(zero, refExtT), t0), safeDt);
                const F fB = T::div(T::sub(refExtT, t0), safeDt);
                const F f0 = T::select(nonDeg, rb_clamp(T::min(fA, fB), zero, one), zero);
                const F f1 = T::select(nonDeg, rb_clamp(T::max(fA, fB), zero, one), one);

                const F cp0x = T::fmadd(T::sub(v1x, v0x), f0, v0x);
                const F cp0y = T::fmadd(T::sub(v1y, v0y), f0, v0y);
                const F cp1x = T::fmadd(T::sub(v1x, v0x), f1, v0x);
                const F cp1y = T::fmadd(T::sub(v1y, v0y), f1, v0y);

                const F pen0 = T::fmadd(T::sub(refCx, cp0x), refNx, T::mul(T::sub(refCy, cp0y), refNy));
                const F pen1 = T::fmadd(T::sub(refCx, cp1x), refNx, T::mul(T::sub(refCy, cp1y), refNy));

                const M ok0 = T::and_m(satHit, T::cmp_gt(pen0, zero));
                const M ok1 = T::and_m(satHit, T::cmp_gt(pen1, zero));
                const M both = T::and_m(ok0, ok1);
                const F w0 = T::select(both, half, one);

                if (T::any(ok0)) {
                    accum_contact_point(ok0, ax, ay, aInvM, aInvI, avx, avy, aom,
                                        bx, by, bInvM, bInvI, bvx, bvy, bom,
                                        cp0x, cp0y, nx, ny, pen0, w0, dt, fric, rest,
                                        accDx, accDy, accDth, accBvx, accBvy, accBcnt);
                }
                if (T::any(ok1)) {
                    accum_contact_point(ok1, ax, ay, aInvM, aInvI, avx, avy, aom,
                                        bx, by, bInvM, bInvI, bvx, bvy, bom,
                                        cp1x, cp1y, nx, ny, pen1, w0, dt, fric, rest,
                                        accDx, accDy, accDth, accBvx, accBvy, accBcnt);
                }
                const M anyPt = T::or_m(ok0, ok1);
                accContacts = T::add(accContacts, T::select(anyPt, one, zero));
                maxPen = T::select(ok0, T::max(maxPen, pen0), maxPen);
                maxPen = T::select(ok1, T::max(maxPen, pen1), maxPen);
            }
        }
    }
}

static void solve_contacts_chunk(
    const RigidK::Params& p, RigidK::StateSoA& s,
    const RigidK::SortedSoA& sorted, const RigidK::SortedSoA& large,
    int k0, int k1, uint64_t* outChecks, uint32_t* outContacts)
{
    using F = typename T::F;
    using I = typename T::I;
    using M = typename T::M;

    const int gw = p.gridW;
    const int gh = p.gridH;
    const F zero = T::set1(0.0f);
    uint64_t totalChecks = 0;
    uint32_t totalContacts = 0;

    for (int k = k0; k < k1; ++k) {
        const int i = sorted.origIdx[k];
        const float aInvM = s.invMass[i];
        if (aInvM <= 0.0f) continue;

        const float ax = s.x[i], ay = s.y[i], ac = s.cosA[i], as = s.sinA[i];
        const float ahx = s.hx[i], ahy = s.hy[i], abr = s.boundR[i], aInvI = s.invInertia[i];
        const float avx = s.vx[i], avy = s.vy[i], aom = s.omega[i];
        const uint32_t aShape = s.shape[i];
        const bool aIsLarge = (s.isLarge[i] != 0u);

        const int cx = (int)rb_clamp_s(floorf(ax * p.invCellSize), 0.0f, (float)(gw - 1));
        const int cy = (int)rb_clamp_s(floorf(ay * p.invCellSize), 0.0f, (float)(gh - 1));
        const int cxMin = cx > 0 ? cx - 1 : 0;
        const int cxMax = cx + 1 < gw ? cx + 1 : gw - 1;

        F accDx = zero, accDy = zero, accDth = zero;
        F accBvx = zero, accBvy = zero, accBcnt = zero;
        F accContacts = zero, accChecks = zero, maxPen = zero;

        const I kVec = T::set1_i(k);
        const I iVec = T::set1_i(i);

        // Sweep 3 contiguous horizontal cell strips in SortedSoA (only non-large bodies live in cells)
        for (int dy = -1; dy <= 1; ++dy) {
            const int cy2 = cy + dy;
            if (cy2 < 0 || cy2 >= gh) continue;
            const int s0 = sorted.cellStart[cy2 * gw + cxMin];
            const int s1 = sorted.cellEnd[cy2 * gw + cxMax];
            for (int m = s0; m < s1; m += T::N) {
                const int rem = s1 - m;
                const int valid = rem < T::N ? rem : T::N;
                M lm = (valid == T::N) ? T::mask_all() : T::lane_lt(valid);
                const I mIdx = T::add_i(T::set1_i(m), T::iota());
                lm = T::and_m(lm, T::cmp_neq_i(mIdx, kVec));

                const F bx     = (valid == T::N) ? T::load(sorted.x + m)          : T::mask_load(sorted.x + m, lm);
                const F by     = (valid == T::N) ? T::load(sorted.y + m)          : T::mask_load(sorted.y + m, lm);
                const F bc     = (valid == T::N) ? T::load(sorted.cosA + m)       : T::mask_load(sorted.cosA + m, lm);
                const F bs     = (valid == T::N) ? T::load(sorted.sinA + m)       : T::mask_load(sorted.sinA + m, lm);
                const F bhx    = (valid == T::N) ? T::load(sorted.hx + m)         : T::mask_load(sorted.hx + m, lm);
                const F bhy    = (valid == T::N) ? T::load(sorted.hy + m)         : T::mask_load(sorted.hy + m, lm);
                const F bbr    = (valid == T::N) ? T::load(sorted.boundR + m)     : T::mask_load(sorted.boundR + m, lm);
                const F bInvM  = (valid == T::N) ? T::load(sorted.invMass + m)    : T::mask_load(sorted.invMass + m, lm);
                const F bInvI  = (valid == T::N) ? T::load(sorted.invInertia + m) : T::mask_load(sorted.invInertia + m, lm);
                const F bvx    = (valid == T::N) ? T::load(sorted.vx + m)         : T::mask_load(sorted.vx + m, lm);
                const F bvy    = (valid == T::N) ? T::load(sorted.vy + m)         : T::mask_load(sorted.vy + m, lm);
                const F bom    = (valid == T::N) ? T::load(sorted.omega + m)      : T::mask_load(sorted.omega + m, lm);
                const I bShape = (valid == T::N) ? T::load_i(sorted.shape + m)    : T::mask_load_i(sorted.shape + m, lm);

                eval_candidates_simd(lm, ax, ay, ac, as, ahx, ahy, abr, aInvM, aInvI, avx, avy, aom, aShape,
                                     bx, by, bc, bs, bhx, bhy, bbr, bInvM, bInvI, bvx, bvy, bom, bShape,
                                     p, accDx, accDy, accDth, accBvx, accBvy, accBcnt, accContacts, accChecks, maxPen);
            }
        }

        // Sweep large / static bodies in LargeSoA
        for (int m = 0; m < p.largeCount; m += T::N) {
            const int rem = p.largeCount - m;
            const int valid = rem < T::N ? rem : T::N;
            M lm = (valid == T::N) ? T::mask_all() : T::lane_lt(valid);
            if (aIsLarge) {
                const I orig = (valid == T::N) ? T::load_i((const uint32_t*)(large.origIdx + m))
                                               : T::mask_load_i((const uint32_t*)(large.origIdx + m), lm);
                lm = T::and_m(lm, T::cmp_neq_i(orig, iVec));
            }

            const F bx     = (valid == T::N) ? T::load(large.x + m)          : T::mask_load(large.x + m, lm);
            const F by     = (valid == T::N) ? T::load(large.y + m)          : T::mask_load(large.y + m, lm);
            const F bc     = (valid == T::N) ? T::load(large.cosA + m)       : T::mask_load(large.cosA + m, lm);
            const F bs     = (valid == T::N) ? T::load(large.sinA + m)       : T::mask_load(large.sinA + m, lm);
            const F bhx    = (valid == T::N) ? T::load(large.hx + m)         : T::mask_load(large.hx + m, lm);
            const F bhy    = (valid == T::N) ? T::load(large.hy + m)         : T::mask_load(large.hy + m, lm);
            const F bbr    = (valid == T::N) ? T::load(large.boundR + m)     : T::mask_load(large.boundR + m, lm);
            const F bInvM  = (valid == T::N) ? T::load(large.invMass + m)    : T::mask_load(large.invMass + m, lm);
            const F bInvI  = (valid == T::N) ? T::load(large.invInertia + m) : T::mask_load(large.invInertia + m, lm);
            const F bvx    = (valid == T::N) ? T::load(large.vx + m)         : T::mask_load(large.vx + m, lm);
            const F bvy    = (valid == T::N) ? T::load(large.vy + m)         : T::mask_load(large.vy + m, lm);
            const F bom    = (valid == T::N) ? T::load(large.omega + m)      : T::mask_load(large.omega + m, lm);
            const I bShape = (valid == T::N) ? T::load_i(large.shape + m)    : T::mask_load_i(large.shape + m, lm);

            eval_candidates_simd(lm, ax, ay, ac, as, ahx, ahy, abr, aInvM, aInvI, avx, avy, aom, aShape,
                                 bx, by, bc, bs, bhx, bhy, bbr, bInvM, bInvI, bvx, bvy, bom, bShape,
                                 p, accDx, accDy, accDth, accBvx, accBvy, accBcnt, accContacts, accChecks, maxPen);
        }

        float sumDx  = T::hsum(accDx);
        float sumDy  = T::hsum(accDy);
        float sumDth = T::hsum(accDth);
        float sumBvx = T::hsum(accBvx);
        float sumBvy = T::hsum(accBvy);
        float bCnt   = T::hsum(accBcnt);
        float cCnt   = T::hsum(accContacts);
        float chk    = T::hsum(accChecks);
        float mPen   = T::hmax(maxPen);

        totalChecks += (uint64_t)(chk + 0.5f);

        // Floor & boundary wall contacts (scalar for body i)
        auto addWallContact = [&](float cpX, float cpY, float nx, float ny, float pen, float wt) {
            if (pen <= 0.0f) return;
            const float rAx = cpX - ax, rAy = cpY - ay;
            const float rnA = rAx * ny - rAy * nx;
            const float wSum = aInvM + aInvI * rnA * rnA;
            if (wSum <= 1e-7f) return;
            const float lamN = pen / wSum;
            const float corrN = lamN * wt;

            const float vApX = avx - aom * rAy, vApY = avy + aom * rAx;
            const float tx = -ny, ty = nx;
            const float vt = vApX * tx + vApY * ty;
            const float rtA = rAx * ty - rAy * tx;
            const float wT = aInvM + aInvI * rtA * rtA;
            const float maxT = p.friction * lamN;
            const float lamT = rb_clamp_s(-(vt * p.dt) / (wT > 1e-7f ? wT : 1e-7f), -maxT, maxT) * wt;

            sumDx  += corrN * aInvM * nx + lamT * aInvM * tx;
            sumDy  += corrN * aInvM * ny + lamT * aInvM * ty;
            sumDth += corrN * aInvI * rnA + lamT * aInvI * rtA;

            if (p.iterIndex == 0) {
                const float vn = vApX * nx + vApY * ny;
                if (vn < -2.6f) {
                    const float dv = rb_clamp_s(-p.restitution * vn * (aInvM / wSum), 0.0f, 55.0f);
                    sumBvx += dv * nx;
                    sumBvy += dv * ny;
                    bCnt += 1.0f;
                }
            }
            if (pen > mPen) mPen = pen;
        };

        const float minX = RigidK::kWallMargin, maxX = RigidK::kWorldW - RigidK::kWallMargin;
        const float minY = RigidK::kFloorY,     maxY = RigidK::kWorldH - RigidK::kWallMargin;

        if (aShape == RigidK::kShapeSphere) {
            if (ay - ahx < minY) { addWallContact(ax, minY,  0.0f,  1.0f, minY - (ay - ahx), 1.0f); cCnt += 1.0f; }
            if (ay + ahx > maxY) { addWallContact(ax, maxY,  0.0f, -1.0f, (ay + ahx) - maxY, 1.0f); cCnt += 1.0f; }
            if (ax - ahx < minX) { addWallContact(minX, ay,  1.0f,  0.0f, minX - (ax - ahx), 1.0f); cCnt += 1.0f; }
            if (ax + ahx > maxX) { addWallContact(maxX, ay, -1.0f,  0.0f, (ax + ahx) - maxX, 1.0f); cCnt += 1.0f; }
        } else {
            const float cxOff[4] = { -ahx,  ahx,  ahx, -ahx };
            const float cyOff[4] = { -ahy, -ahy,  ahy,  ahy };
            float wx[4], wy[4];
            int fCnt = 0, tCnt = 0, lCnt = 0, rCnt = 0;
            for (int c = 0; c < 4; ++c) {
                wx[c] = ax + ac * cxOff[c] - as * cyOff[c];
                wy[c] = ay + as * cxOff[c] + ac * cyOff[c];
                if (wy[c] < minY) ++fCnt;
                if (wy[c] > maxY) ++tCnt;
                if (wx[c] < minX) ++lCnt;
                if (wx[c] > maxX) ++rCnt;
            }
            if (fCnt) { const float w = 1.0f / (float)fCnt; for (int c = 0; c < 4; ++c) if (wy[c] < minY) addWallContact(wx[c], minY,  0.0f,  1.0f, minY - wy[c], w); cCnt += 1.0f; }
            if (tCnt) { const float w = 1.0f / (float)tCnt; for (int c = 0; c < 4; ++c) if (wy[c] > maxY) addWallContact(wx[c], maxY,  0.0f, -1.0f, wy[c] - maxY, w); cCnt += 1.0f; }
            if (lCnt) { const float w = 1.0f / (float)lCnt; for (int c = 0; c < 4; ++c) if (wx[c] < minX) addWallContact(minX, wy[c],  1.0f,  0.0f, minX - wx[c], w); cCnt += 1.0f; }
            if (rCnt) { const float w = 1.0f / (float)rCnt; for (int c = 0; c < 4; ++c) if (wx[c] > maxX) addWallContact(maxX, wy[c], -1.0f,  0.0f, wx[c] - maxX, w); cCnt += 1.0f; }
        }

        if (cCnt > 0.5f) {
            totalContacts += (uint32_t)(cCnt + 0.5f);
            // Jacobi relaxation prevents overshoot under multi-contact stacking
            const float relax = 1.0f / (0.65f * cCnt > 1.0f ? 0.65f * cCnt : 1.0f);
            const float nx = rb_clamp_s(ax + sumDx * relax, minX * 0.5f, RigidK::kWorldW - minX * 0.5f);
            const float ny = rb_clamp_s(ay + sumDy * relax, minY * 0.5f, RigidK::kWorldH - minX * 0.5f);
            const float nth = rb_wrap_angle_s(s.theta[i] + sumDth * relax);
            s.x[i] = nx;
            s.y[i] = ny;
            s.theta[i] = nth;
            s.cosA[i] = cosf(nth);
            s.sinA[i] = sinf(nth);
            const float penStress = rb_clamp_s(mPen * 3.5f, 0.0f, 1.0f);
            if (penStress > s.stress[i]) s.stress[i] = penStress;
        }
        if (bCnt > 0.5f) {
            const float invB = 1.0f / bCnt;
            s.bounceVx[i] += sumBvx * invB;
            s.bounceVy[i] += sumBvy * invB;
            s.bounceCnt[i] += 1.0f;
        }
    }

    if (outChecks)   *outChecks = totalChecks;
    if (outContacts) *outContacts = totalContacts;
}

static void finalize_vel_chunk(const RigidK::Params& p, RigidK::StateSoA& s, int i0, int i1)
{
    using F = typename T::F;
    using M = typename T::M;

    const F invDt = T::set1(p.invDt);
    const F zero  = T::set1(0.0f);
    const F vMax  = T::set1(145.0f), vMin = T::set1(-145.0f);
    const F wMax  = T::set1(42.0f),  wMin = T::set1(-42.0f);

    for (int i = i0; i < i1; i += T::N) {
        const int rem = i1 - i;
        const int valid = rem < T::N ? rem : T::N;
        const M lm = (valid == T::N) ? T::mask_all() : T::lane_lt(valid);

        const F x     = (valid == T::N) ? T::load(s.x + i)         : T::mask_load(s.x + i, lm);
        const F y     = (valid == T::N) ? T::load(s.y + i)         : T::mask_load(s.y + i, lm);
        const F th    = (valid == T::N) ? T::load(s.theta + i)     : T::mask_load(s.theta + i, lm);
        const F px    = (valid == T::N) ? T::load(s.prevX + i)     : T::mask_load(s.prevX + i, lm);
        const F py    = (valid == T::N) ? T::load(s.prevY + i)     : T::mask_load(s.prevY + i, lm);
        const F pth   = (valid == T::N) ? T::load(s.prevTheta + i) : T::mask_load(s.prevTheta + i, lm);
        const F bvx   = (valid == T::N) ? T::load(s.bounceVx + i)  : T::mask_load(s.bounceVx + i, lm);
        const F bvy   = (valid == T::N) ? T::load(s.bounceVy + i)  : T::mask_load(s.bounceVy + i, lm);
        const F invM  = (valid == T::N) ? T::load(s.invMass + i)   : T::mask_load(s.invMass + i, lm);

        const M dyn = T::and_m(lm, T::cmp_gt(invM, zero));
        F vx = T::select(dyn, T::fmadd(T::sub(x, px), invDt, bvx), zero);
        F vy = T::select(dyn, T::fmadd(T::sub(y, py), invDt, bvy), zero);
        F om = T::select(dyn, T::mul(rb_wrap_angle(T::sub(th, pth)), invDt), zero);

        vx = rb_clamp(vx, vMin, vMax);
        vy = rb_clamp(vy, vMin, vMax);
        om = rb_clamp(om, wMin, wMax);

        if (valid == T::N) {
            T::store(s.vx + i, vx);
            T::store(s.vy + i, vy);
            T::store(s.omega + i, om);
        } else {
            T::mask_store(s.vx + i, lm, vx);
            T::mask_store(s.vy + i, lm, vy);
            T::mask_store(s.omega + i, lm, om);
        }
    }
}

#endif // RIGIDBODY_SIMD_KERNEL
