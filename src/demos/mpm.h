// Shared CPU kernel interface and SIMD kernel template for Material Lab (MLS-MPM).
// Included by mpm.cpp as well as the per-ISA translation units (scalar, AVX2, AVX-512),
// so this header intentionally includes NO STL headers (ODR safety across /arch flags).
#ifndef MPM_H_DECLS
#define MPM_H_DECLS
#include <stdint.h>

namespace MpmK {

constexpr int kGridW = 192;
constexpr int kGridH = 108;
constexpr int kGridNodes = kGridW * kGridH;
constexpr int kMaxParticles = 120000;

enum Material : uint32_t {
    kWater = 0,
    kSnow  = 1,
    kSand  = 2,
    kJelly = 3,
};

struct Params {
    int count = 0;
    int gridW = kGridW;
    int gridH = kGridH;
    float dt = 0.00026f;

    float gravity = 42.0f;
    float waterK = 45.0f;
    float snowE = 40.0f;
    float snowNu = 0.20f;

    float snowHardening = 10.0f;
    float sandE = 85.0f;
    float sandNu = 0.25f;
    float sandFriction = 0.30f;

    float jellyE = 65.0f;
    float jellyNu = 0.22f;
    float damping = 0.15f;
    int boundarySticky = 0;

    int rampEnabled = 0;
    float mouseX = 0.0f;
    float mouseY = 0.0f;
    float mouseVX = 0.0f;

    float mouseVY = 0.0f;
    float mouseRadius = 12.0f;
    float mouseForce = 0.0f;
    float pad0 = 0.0f;
};

struct StateSoA {
    float* x = nullptr;
    float* y = nullptr;
    float* vx = nullptr;
    float* vy = nullptr;
    float* C00 = nullptr;
    float* C01 = nullptr;
    float* C10 = nullptr;
    float* C11 = nullptr;
    float* F00 = nullptr;
    float* F01 = nullptr;
    float* F10 = nullptr;
    float* F11 = nullptr;
    float* Jp = nullptr;
    float* mass = nullptr;
    uint32_t* mat = nullptr;
    uint32_t* seed = nullptr;
};

struct GridBuf {
    float* m = nullptr;
    float* vx = nullptr;
    float* vy = nullptr;
};

using P2GChunkFn  = void (*)(const Params& p, const StateSoA& s, int i0, int i1, GridBuf& g);
using GridStepFn  = void (*)(const Params& p, const GridBuf* locals, int numLocals, GridBuf& dst, int n0, int n1);
using G2PChunkFn  = void (*)(const Params& p, StateSoA& s, int i0, int i1, const GridBuf& g);

void P2GChunkScalar(const Params& p, const StateSoA& s, int i0, int i1, GridBuf& g);
void P2GChunkAvx2(const Params& p, const StateSoA& s, int i0, int i1, GridBuf& g);
void P2GChunkAvx512(const Params& p, const StateSoA& s, int i0, int i1, GridBuf& g);

void GridStepScalar(const Params& p, const GridBuf* locals, int numLocals, GridBuf& dst, int n0, int n1);
void GridStepAvx2(const Params& p, const GridBuf* locals, int numLocals, GridBuf& dst, int n0, int n1);
void GridStepAvx512(const Params& p, const GridBuf* locals, int numLocals, GridBuf& dst, int n0, int n1);

void G2PChunkScalar(const Params& p, StateSoA& s, int i0, int i1, const GridBuf& g);
void G2PChunkAvx2(const Params& p, StateSoA& s, int i0, int i1, const GridBuf& g);
void G2PChunkAvx512(const Params& p, StateSoA& s, int i0, int i1, const GridBuf& g);

} // namespace MpmK

#endif // MPM_H_DECLS

#ifdef MPM_SIMD_KERNEL
// Included inside anonymous namespace after `struct T` is defined in each per-ISA TU.
// Implements identical MLS-MPM P2G, GridStep, and G2P across Scalar, AVX2, and AVX-512.

static inline typename T::F clamp_f(typename T::F x, typename T::F lo, typename T::F hi)
{
    return T::min(T::max(x, lo), hi);
}

// Fast range-reduced exp(x) for x clamped to [-20, 20]. Accurate to ~3e-6.
static inline typename T::F fast_exp(typename T::F x)
{
    using F = typename T::F;
    using I = typename T::I;
    x = clamp_f(x, T::set1(-20.0f), T::set1(20.0f));
    const F log2e = T::set1(1.4426950408889634f);
    const F ln2   = T::set1(0.6931471805599453f);
    const F fx = T::floor(T::fmadd(x, log2e, T::set1(0.5f)));
    const F r  = T::fnmadd(fx, ln2, x);
    // Degree-5 polynomial on [-0.347, 0.347]
    F p = T::fmadd(T::set1(0.0083333334f), r, T::set1(0.041666667f));
    p = T::fmadd(p, r, T::set1(0.16666667f));
    p = T::fmadd(p, r, T::set1(0.5f));
    p = T::fmadd(p, r, T::set1(1.0f));
    p = T::fmadd(p, r, T::set1(1.0f));
    const I k = T::add_i(T::to_int(fx), T::set1_i(127));
    const F scale = T::bitcast_f(T::shl_i(k, 23));
    return T::mul(p, scale);
}

// Fast ln(x) for x > 0. Accurate to ~2e-7.
static inline typename T::F fast_log(typename T::F x)
{
    using F = typename T::F;
    using I = typename T::I;
    using M = typename T::M;
    x = T::max(x, T::set1(1e-6f));
    const I ix = T::bitcast_i(x);
    F e = T::to_float(T::sub_i(T::shr_i(ix, 23), T::set1_i(127)));
    F m = T::bitcast_f(T::or_i(T::and_i(ix, T::set1_i(0x007FFFFF)), T::set1_i(0x3F800000)));
    const M gtSqrt2 = T::cmp_gt(m, T::set1(1.41421356237f));
    m = T::select(gtSqrt2, T::mul(m, T::set1(0.5f)), m);
    e = T::select(gtSqrt2, T::add(e, T::set1(1.0f)), e);
    const F one = T::set1(1.0f);
    const F u = T::div(T::sub(m, one), T::add(m, one));
    const F u2 = T::mul(u, u);
    F poly = T::fmadd(T::set1(0.14285714f), u2, T::set1(0.2f));
    poly = T::fmadd(poly, u2, T::set1(0.33333333f));
    poly = T::fmadd(poly, u2, one);
    const F lnM = T::mul(T::mul(T::set1(2.0f), u), poly);
    return T::fmadd(e, T::set1(0.6931471805599453f), lnM);
}

// Polar decomposition F = R * S for 2x2 matrix. Returns R = [[rc, -rs], [rs, rc]] and symmetric S.
static inline void polar_2x2(typename T::F f00, typename T::F f01, typename T::F f10, typename T::F f11,
                             typename T::F& rc, typename T::F& rs,
                             typename T::F& s00, typename T::F& s01, typename T::F& s11)
{
    using F = typename T::F;
    using M = typename T::M;
    const F x = T::add(f00, f11);
    const F y = T::sub(f10, f01);
    const F d2 = T::fmadd(x, x, T::mul(y, y));
    const M ok = T::cmp_gt(d2, T::set1(1e-12f));
    const F invD = T::inv_sqrt(T::max(d2, T::set1(1e-12f)));
    rc = T::select(ok, T::mul(x, invD), T::set1(1.0f));
    rs = T::select(ok, T::mul(y, invD), T::set1(0.0f));
    s00 = T::fmadd(rc, f00, T::mul(rs, f10));
    s11 = T::fnmadd(rs, f01, T::mul(rc, f11));
    const F s01a = T::fmadd(rc, f01, T::mul(rs, f11));
    const F s10a = T::fnmadd(rs, f00, T::mul(rc, f10));
    s01 = T::mul(T::set1(0.5f), T::add(s01a, s10a));
}

// Full 2x2 SVD: F = U * diag(sig0, sig1) * V^T, where U, V are pure rotations (uc, us), (vc, vs).
static inline void svd_2x2(typename T::F f00, typename T::F f01, typename T::F f10, typename T::F f11,
                           typename T::F& uc, typename T::F& us,
                           typename T::F& sig0, typename T::F& sig1,
                           typename T::F& vc, typename T::F& vs)
{
    using F = typename T::F;
    using M = typename T::M;
    F rc, rs, a, k, b;
    polar_2x2(f00, f01, f10, f11, rc, rs, a, k, b);
    const F half = T::set1(0.5f);
    const F avg = T::mul(half, T::add(a, b));
    const F p = T::mul(half, T::sub(a, b));
    const F q2 = T::fmadd(p, p, T::mul(k, k));
    const F q = T::sqrt(T::max(q2, T::set1(0.0f)));
    sig0 = T::add(avg, q);
    sig1 = T::sub(avg, q);

    const M pNonNeg = T::cmp_ge(p, T::set1(0.0f));
    const F ux = T::select(pNonNeg, T::add(q, p), k);
    const F uy = T::select(pNonNeg, k, T::sub(q, p));
    const F u2 = T::fmadd(ux, ux, T::mul(uy, uy));
    const M okV = T::cmp_gt(u2, T::set1(1e-14f));
    const F invU = T::inv_sqrt(T::max(u2, T::set1(1e-14f)));
    vc = T::select(okV, T::mul(ux, invU), T::set1(1.0f));
    vs = T::select(okV, T::mul(uy, invU), T::set1(0.0f));

    // U = R * V
    uc = T::fnmadd(rs, vs, T::mul(rc, vc));
    us = T::fmadd(rs, vc, T::mul(rc, vs));
}

static inline void reconstruct_svd_2x2(typename T::F uc, typename T::F us,
                                       typename T::F sig0, typename T::F sig1,
                                       typename T::F vc, typename T::F vs,
                                       typename T::F& f00, typename T::F& f01,
                                       typename T::F& f10, typename T::F& f11)
{
    using F = typename T::F;
    // (U * diag(sig0, sig1)) = [[uc*sig0, -us*sig1], [us*sig0, uc*sig1]]
    const F a00 = T::mul(uc, sig0);
    const F a01 = T::mul(T::sub(T::set1(0.0f), us), sig1);
    const F a10 = T::mul(us, sig0);
    const F a11 = T::mul(uc, sig1);
    // Multiply by V^T = [[vc, vs], [-vs, vc]]
    f00 = T::fnmadd(a01, vs, T::mul(a00, vc));
    f01 = T::fmadd(a00, vs, T::mul(a01, vc));
    f10 = T::fnmadd(a11, vs, T::mul(a10, vc));
    f11 = T::fmadd(a10, vs, T::mul(a11, vc));
}

static void p2g_chunk(const MpmK::Params& p, const MpmK::StateSoA& s, int i0, int i1, MpmK::GridBuf& g)
{
    using F = typename T::F;
    using I = typename T::I;
    using M = typename T::M;

    const int gw = p.gridW;
    const int gh = p.gridH;
    const float stScaleVal = -p.dt * (float)(gh * gh); // -dt * 4 * V0(=0.25) * inv_dx^2(=gh^2)
    const F stScale = T::set1(stScaleVal);

    const F snowMu0 = T::set1(p.snowE / (2.0f * (1.0f + p.snowNu)));
    const F snowLa0 = T::set1(p.snowE * p.snowNu / ((1.0f + p.snowNu) * (1.0f - 2.0f * p.snowNu)));
    const F sandMu  = T::set1(p.sandE / (2.0f * (1.0f + p.sandNu)));
    const F sandLa  = T::set1(p.sandE * p.sandNu / ((1.0f + p.sandNu) * (1.0f - 2.0f * p.sandNu)));
    const F jellyMu = T::set1(p.jellyE / (2.0f * (1.0f + p.jellyNu)));
    const F jellyLa = T::set1(p.jellyE * p.jellyNu / ((1.0f + p.jellyNu) * (1.0f - 2.0f * p.jellyNu)));

    alignas(64) int   s_bx[T::N], s_by[T::N];
    alignas(64) float s_fx[T::N], s_fy[T::N];
    alignas(64) float s_wx0[T::N], s_wx1[T::N], s_wx2[T::N];
    alignas(64) float s_wy0[T::N], s_wy1[T::N], s_wy2[T::N];
    alignas(64) float s_m[T::N], s_mvx[T::N], s_mvy[T::N];
    alignas(64) float s_a00[T::N], s_a01[T::N], s_a10[T::N], s_a11[T::N];

    for (int i = i0; i < i1; i += T::N) {
        const int rem = i1 - i;
        const int valid = rem < T::N ? rem : T::N;
        const M lm = (valid == T::N) ? T::mask_all() : T::lane_lt(valid);

        const F x   = (valid == T::N) ? T::load(s.x + i)   : T::mask_load(s.x + i, lm);
        const F y   = (valid == T::N) ? T::load(s.y + i)   : T::mask_load(s.y + i, lm);
        const F vx  = (valid == T::N) ? T::load(s.vx + i)  : T::mask_load(s.vx + i, lm);
        const F vy  = (valid == T::N) ? T::load(s.vy + i)  : T::mask_load(s.vy + i, lm);
        const F C00 = (valid == T::N) ? T::load(s.C00 + i) : T::mask_load(s.C00 + i, lm);
        const F C01 = (valid == T::N) ? T::load(s.C01 + i) : T::mask_load(s.C01 + i, lm);
        const F C10 = (valid == T::N) ? T::load(s.C10 + i) : T::mask_load(s.C10 + i, lm);
        const F C11 = (valid == T::N) ? T::load(s.C11 + i) : T::mask_load(s.C11 + i, lm);
        const F F00 = (valid == T::N) ? T::load(s.F00 + i) : T::mask_load(s.F00 + i, lm);
        const F F01 = (valid == T::N) ? T::load(s.F01 + i) : T::mask_load(s.F01 + i, lm);
        const F F10 = (valid == T::N) ? T::load(s.F10 + i) : T::mask_load(s.F10 + i, lm);
        const F F11 = (valid == T::N) ? T::load(s.F11 + i) : T::mask_load(s.F11 + i, lm);
        const F Jp  = (valid == T::N) ? T::load(s.Jp + i)  : T::mask_load(s.Jp + i, lm);
        const F pm  = (valid == T::N) ? T::load(s.mass + i): T::mask_load(s.mass + i, lm);
        const I mat = (valid == T::N) ? T::load_i(s.mat + i) : T::mask_load_i(s.mat + i, lm);

        // Quadratic B-spline base & weights
        const I bx = T::clamp_i(T::to_int(T::floor(T::sub(x, T::set1(0.5f)))), 0, gw - 3);
        const I by = T::clamp_i(T::to_int(T::floor(T::sub(y, T::set1(0.5f)))), 0, gh - 3);
        const F fx = T::sub(x, T::to_float(bx));
        const F fy = T::sub(y, T::to_float(by));

        const F half = T::set1(0.5f);
        const F one  = T::set1(1.0f);
        const F c15  = T::set1(1.5f);
        const F c075 = T::set1(0.75f);

        const F tx0 = T::sub(c15, fx), tx1 = T::sub(fx, one), tx2 = T::sub(fx, half);
        const F wx0 = T::mul(half, T::mul(tx0, tx0));
        const F wx1 = T::fnmadd(tx1, tx1, c075);
        const F wx2 = T::mul(half, T::mul(tx2, tx2));

        const F ty0 = T::sub(c15, fy), ty1 = T::sub(fy, one), ty2 = T::sub(fy, half);
        const F wy0 = T::mul(half, T::mul(ty0, ty0));
        const F wy1 = T::fnmadd(ty1, ty1, c075);
        const F wy2 = T::mul(half, T::mul(ty2, ty2));

        // Material stress P * F^T
        const M isWater = T::and_m(lm, T::cmp_eq_i(mat, T::set1_i(MpmK::kWater)));
        const M isSnow  = T::and_m(lm, T::cmp_eq_i(mat, T::set1_i(MpmK::kSnow)));
        const M isSand  = T::and_m(lm, T::cmp_eq_i(mat, T::set1_i(MpmK::kSand)));
        const M isJelly = T::and_m(lm, T::cmp_eq_i(mat, T::set1_i(MpmK::kJelly)));

        F s00 = T::set1(0.0f), s01 = T::set1(0.0f), s10 = T::set1(0.0f), s11 = T::set1(0.0f);

        // Water EOS
        if (T::any(isWater)) {
            const F Jw = clamp_f(Jp, T::set1(0.65f), T::set1(1.5f));
            const F K = T::set1(p.waterK);
            const F pres = T::max(T::mul(T::set1(-0.04f), K), T::mul(K, T::sub(one, Jw)));
            const F negP = T::sub(T::set1(0.0f), pres);
            s00 = T::select(isWater, negP, s00);
            s11 = T::select(isWater, negP, s11);
        }

        // Fixed-Corotated (Snow & Jelly)
        const M isCorot = T::or_m(isSnow, isJelly);
        if (T::any(isCorot)) {
            F rc, rs, sym00, sym01, sym11;
            polar_2x2(F00, F01, F10, F11, rc, rs, sym00, sym01, sym11);
            const F R00 = rc, R01 = T::sub(T::set1(0.0f), rs), R10 = rs, R11 = rc;

            const F hardArg = clamp_f(T::mul(T::set1(p.snowHardening), T::sub(one, Jp)), T::set1(-2.0f), T::set1(2.2f));
            const F hSnow = clamp_f(fast_exp(hardArg), T::set1(0.15f), T::set1(9.0f));
            const F mu = T::select(isSnow, T::mul(snowMu0, hSnow), jellyMu);
            const F la = T::select(isSnow, T::mul(snowLa0, hSnow), jellyLa);

            const F J = clamp_f(T::fnmadd(F01, F10, T::mul(F00, F11)), T::set1(0.1f), T::set1(6.0f));
            // 2 * mu * (F - R) * F^T + la * (J - 1) * J * I
            const F d00 = T::sub(F00, R00), d01 = T::sub(F01, R01);
            const F d10 = T::sub(F10, R10), d11 = T::sub(F11, R11);
            const F twoMu = T::add(mu, mu);
            const F jTerm = T::mul(la, T::mul(T::sub(J, one), J));

            const F c00 = T::fmadd(twoMu, T::fmadd(d00, F00, T::mul(d01, F01)), jTerm);
            const F c01 = T::mul(twoMu, T::fmadd(d00, F10, T::mul(d01, F11)));
            const F c10 = T::mul(twoMu, T::fmadd(d10, F00, T::mul(d11, F01)));
            const F c11 = T::fmadd(twoMu, T::fmadd(d10, F10, T::mul(d11, F11)), jTerm);

            s00 = T::select(isCorot, c00, s00);
            s01 = T::select(isCorot, c01, s01);
            s10 = T::select(isCorot, c10, s10);
            s11 = T::select(isCorot, c11, s11);
        }

        // Sand (Hencky logarithmic strain)
        if (T::any(isSand)) {
            F uc, us, sig0, sig1, vc, vs;
            svd_2x2(F00, F01, F10, F11, uc, us, sig0, sig1, vc, vs);
            sig0 = clamp_f(sig0, T::set1(0.05f), T::set1(4.0f));
            sig1 = clamp_f(sig1, T::set1(0.05f), T::set1(4.0f));
            const F e0 = fast_log(sig0);
            const F e1 = fast_log(sig1);
            const F tr = T::add(e0, e1);
            const F twoMu = T::add(sandMu, sandMu);
            const F lTr = T::mul(sandLa, tr);
            const F tau0 = T::fmadd(twoMu, e0, lTr);
            const F tau1 = T::fmadd(twoMu, e1, lTr);

            // U * diag(tau0, tau1) * U^T
            const F uc2 = T::mul(uc, uc), us2 = T::mul(us, us), ucs = T::mul(uc, us);
            const F p00 = T::fmadd(uc2, tau0, T::mul(us2, tau1));
            const F p11 = T::fmadd(us2, tau0, T::mul(uc2, tau1));
            const F p01 = T::mul(ucs, T::sub(tau0, tau1));

            s00 = T::select(isSand, p00, s00);
            s01 = T::select(isSand, p01, s01);
            s10 = T::select(isSand, p01, s10);
            s11 = T::select(isSand, p11, s11);
        }

        // Affine momentum matrix = mass * C + stScale * stress
        const F a00 = T::fmadd(pm, C00, T::mul(stScale, s00));
        const F a01 = T::fmadd(pm, C01, T::mul(stScale, s01));
        const F a10 = T::fmadd(pm, C10, T::mul(stScale, s10));
        const F a11 = T::fmadd(pm, C11, T::mul(stScale, s11));
        const F mvx = T::mul(pm, vx);
        const F mvy = T::mul(pm, vy);

        T::store_i(s_bx, bx); T::store_i(s_by, by);
        T::store(s_fx, fx);   T::store(s_fy, fy);
        T::store(s_wx0, wx0); T::store(s_wx1, wx1); T::store(s_wx2, wx2);
        T::store(s_wy0, wy0); T::store(s_wy1, wy1); T::store(s_wy2, wy2);
        T::store(s_m, pm);    T::store(s_mvx, mvx); T::store(s_mvy, mvy);
        T::store(s_a00, a00); T::store(s_a01, a01);
        T::store(s_a10, a10); T::store(s_a11, a11);

        for (int lane = 0; lane < valid; ++lane) {
            const int lbx = s_bx[lane];
            const int lby = s_by[lane];
            const float lfx = s_fx[lane], lfy = s_fy[lane];
            const float wx[3] = { s_wx0[lane], s_wx1[lane], s_wx2[lane] };
            const float wy[3] = { s_wy0[lane], s_wy1[lane], s_wy2[lane] };
            const float lm0 = s_m[lane], lmvx = s_mvx[lane], lmvy = s_mvy[lane];
            const float la00 = s_a00[lane], la01 = s_a01[lane], la10 = s_a10[lane], la11 = s_a11[lane];
            for (int oy = 0; oy < 3; ++oy) {
                const float dy = (float)oy - lfy;
                const float wyv = wy[oy];
                const int row = (lby + oy) * gw + lbx;
                for (int ox = 0; ox < 3; ++ox) {
                    const float w = wx[ox] * wyv;
                    const float dx = (float)ox - lfx;
                    const int idx = row + ox;
                    g.m[idx]  += w * lm0;
                    g.vx[idx] += w * (lmvx + la00 * dx + la01 * dy);
                    g.vy[idx] += w * (lmvy + la10 * dx + la11 * dy);
                }
            }
        }
    }
}

static void grid_step(const MpmK::Params& p, const MpmK::GridBuf* locals, int numLocals, MpmK::GridBuf& dst, int n0, int n1)
{
    using F = typename T::F;
    using I = typename T::I;
    using M = typename T::M;

    const int gw = p.gridW;
    const int gh = p.gridH;
    const F gravImpulse = T::set1(p.dt * p.gravity * (float)gh);
    // Damping exp(-damping * dt) approximated linearly for small dt: 1 - min(0.5, damping * dt)
    float dampKeepVal = 1.0f - p.damping * p.dt;
    if (dampKeepVal < 0.5f) dampKeepVal = 0.5f;
    if (dampKeepVal > 1.0f) dampKeepVal = 1.0f;
    const F dampKeep = T::set1(dampKeepVal);
    const F vMax = T::set1(0.45f / (p.dt > 1e-6f ? p.dt : 1e-6f));
    const F vMin = T::sub(T::set1(0.0f), vMax);

    const bool hasMouse = p.mouseForce != 0.0f;
    const F mX = T::set1(p.mouseX), mY = T::set1(p.mouseY);
    const F mVX = T::set1(p.mouseVX), mVY = T::set1(p.mouseVY);
    const F mR = T::set1(p.mouseRadius > 0.5f ? p.mouseRadius : 0.5f);
    const F mR2 = T::mul(mR, mR);
    const F mForce = T::set1(p.mouseForce * p.dt);

    const F vGw = T::set1((float)gw);
    const F invGw = T::set1(1.0f / (float)gw);
    const F zero = T::set1(0.0f);

    for (int n = n0; n < n1; n += T::N) {
        const int rem = n1 - n;
        const int valid = rem < T::N ? rem : T::N;
        const M lm = (valid == T::N) ? T::mask_all() : T::lane_lt(valid);

        F sumM = T::set1(0.0f), sumVx = T::set1(0.0f), sumVy = T::set1(0.0f);
        for (int t = 0; t < numLocals; ++t) {
            const F lm_t  = (valid == T::N) ? T::load(locals[t].m + n)  : T::mask_load(locals[t].m + n, lm);
            const F lvx_t = (valid == T::N) ? T::load(locals[t].vx + n) : T::mask_load(locals[t].vx + n, lm);
            const F lvy_t = (valid == T::N) ? T::load(locals[t].vy + n) : T::mask_load(locals[t].vy + n, lm);
            sumM  = T::add(sumM, lm_t);
            sumVx = T::add(sumVx, lvx_t);
            sumVy = T::add(sumVy, lvy_t);
        }

        const M active = T::and_m(lm, T::cmp_gt(sumM, T::set1(1e-7f)));
        const F safeM = T::max(sumM, T::set1(1e-7f));
        F vx = T::select(active, T::div(sumVx, safeM), zero);
        F vy = T::select(active, T::div(sumVy, safeM), zero);

        vy = T::select(active, T::add(vy, gravImpulse), zero);
        vx = T::mul(vx, dampKeep);
        vy = T::mul(vy, dampKeep);

        // Node coordinates ix, iy
        const I idx = T::add_i(T::set1_i(n), T::iota());
        const F fidx = T::to_float(idx);
        const F fy = T::floor(T::mul(fidx, invGw));
        const F fx = T::fnmadd(fy, vGw, fidx);
        const I ix = T::to_int(fx);
        const I iy = T::to_int(fy);

        if (hasMouse) {
            const F dx = T::sub(fx, mX);
            const F dy = T::sub(fy, mY);
            const F d2 = T::fmadd(dx, dx, T::mul(dy, dy));
            const M inBrush = T::and_m(active, T::cmp_lt(d2, mR2));
            if (T::any(inBrush)) {
                const F falloff = T::sub(T::set1(1.0f), T::div(T::sqrt(d2), mR));
                const F k = T::mul(mForce, falloff);
                vx = T::select(inBrush, T::fmadd(mVX, k, vx), vx);
                vy = T::select(inBrush, T::fmadd(mVY, k, vy), vy);
            }
        }

        // Avalanche ramp obstacle: y >= 26 + 0.46875 * x for x < 128
        if (p.rampEnabled) {
            const F rampY = T::fmadd(T::set1(0.46875f), fx, T::set1(26.0f));
            const M inRamp = T::and_m(T::cmp_lt(fx, T::set1(128.0f)), T::cmp_ge(fy, rampY));
            if (T::any(inRamp)) {
                const F nx = T::set1(0.4244f), ny = T::set1(-0.9055f);
                const F vn = T::fmadd(vx, nx, T::mul(vy, ny));
                const M into = T::and_m(inRamp, T::cmp_lt(vn, zero));
                const F vxProj = T::mul(T::fnmadd(vn, nx, vx), T::set1(0.97f));
                const F vyProj = T::mul(T::fnmadd(vn, ny, vy), T::set1(0.97f));
                vx = T::select(into, vxProj, vx);
                vy = T::select(into, vyProj, vy);
            }
        }

        // Boundary walls (3-cell margin)
        const M wallL = T::cmp_lt(T::to_float(ix), T::set1(3.0f));
        const M wallR = T::cmp_ge(T::to_float(ix), T::set1((float)(gw - 3)));
        const M wallT = T::cmp_lt(T::to_float(iy), T::set1(3.0f));
        const M wallB = T::cmp_ge(T::to_float(iy), T::set1((float)(gh - 3)));

        if (p.boundarySticky) {
            const M anyWall = T::or_m(T::or_m(wallL, wallR), T::or_m(wallT, wallB));
            vx = T::select(anyWall, zero, vx);
            vy = T::select(anyWall, zero, vy);
        } else {
            vx = T::select(T::and_m(wallL, T::cmp_lt(vx, zero)), zero, vx);
            vx = T::select(T::and_m(wallR, T::cmp_gt(vx, zero)), zero, vx);
            vy = T::select(T::and_m(wallT, T::cmp_lt(vy, zero)), zero, vy);
            const M hitB = T::and_m(wallB, T::cmp_gt(vy, zero));
            vy = T::select(hitB, zero, vy);
            vx = T::select(wallB, T::mul(vx, T::set1(0.94f)), vx);
        }

        vx = clamp_f(vx, vMin, vMax);
        vy = clamp_f(vy, vMin, vMax);

        if (valid == T::N) {
            T::store(dst.m + n, sumM);
            T::store(dst.vx + n, vx);
            T::store(dst.vy + n, vy);
        } else {
            T::mask_store(dst.m + n, lm, sumM);
            T::mask_store(dst.vx + n, lm, vx);
            T::mask_store(dst.vy + n, lm, vy);
        }
    }
}

static void g2p_chunk(const MpmK::Params& p, MpmK::StateSoA& s, int i0, int i1, const MpmK::GridBuf& g)
{
    using F = typename T::F;
    using I = typename T::I;
    using M = typename T::M;

    const int gw = p.gridW;
    const int gh = p.gridH;
    const F dt = T::set1(p.dt);
    const F half = T::set1(0.5f);
    const F one  = T::set1(1.0f);
    const F c15  = T::set1(1.5f);
    const F c075 = T::set1(0.75f);
    const F four = T::set1(4.0f);
    const F xLo  = T::set1(2.15f), xHi = T::set1((float)gw - 2.15f);
    const F yLo  = T::set1(2.15f), yHi = T::set1((float)gh - 2.15f);
    const F vMax = T::set1(0.45f / (p.dt > 1e-6f ? p.dt : 1e-6f));
    const F vMin = T::sub(T::set1(0.0f), vMax);

    // Sand Drucker-Prager ratio: (lambda + mu) / mu * friction
    const float sandMuVal = p.sandE / (2.0f * (1.0f + p.sandNu));
    const float sandLaVal = p.sandE * p.sandNu / ((1.0f + p.sandNu) * (1.0f - 2.0f * p.sandNu));
    const F sandSlope = T::set1(((sandLaVal + sandMuVal) / sandMuVal) * p.sandFriction);

    for (int i = i0; i < i1; i += T::N) {
        const int rem = i1 - i;
        const int valid = rem < T::N ? rem : T::N;
        const M lm = (valid == T::N) ? T::mask_all() : T::lane_lt(valid);

        const F x   = (valid == T::N) ? T::load(s.x + i)   : T::mask_load(s.x + i, lm);
        const F y   = (valid == T::N) ? T::load(s.y + i)   : T::mask_load(s.y + i, lm);
        const F F00 = (valid == T::N) ? T::load(s.F00 + i) : T::mask_load(s.F00 + i, lm);
        const F F01 = (valid == T::N) ? T::load(s.F01 + i) : T::mask_load(s.F01 + i, lm);
        const F F10 = (valid == T::N) ? T::load(s.F10 + i) : T::mask_load(s.F10 + i, lm);
        const F F11 = (valid == T::N) ? T::load(s.F11 + i) : T::mask_load(s.F11 + i, lm);
        F Jp        = (valid == T::N) ? T::load(s.Jp + i)  : T::mask_load(s.Jp + i, lm);
        const I mat = (valid == T::N) ? T::load_i(s.mat + i) : T::mask_load_i(s.mat + i, lm);

        const I bx = T::clamp_i(T::to_int(T::floor(T::sub(x, half))), 0, gw - 3);
        const I by = T::clamp_i(T::to_int(T::floor(T::sub(y, half))), 0, gh - 3);
        const F fx = T::sub(x, T::to_float(bx));
        const F fy = T::sub(y, T::to_float(by));

        const F tx0 = T::sub(c15, fx), tx1 = T::sub(fx, one), tx2 = T::sub(fx, half);
        const F wx[3] = {
            T::mul(half, T::mul(tx0, tx0)),
            T::fnmadd(tx1, tx1, c075),
            T::mul(half, T::mul(tx2, tx2))
        };
        const F ty0 = T::sub(c15, fy), ty1 = T::sub(fy, one), ty2 = T::sub(fy, half);
        const F wy[3] = {
            T::mul(half, T::mul(ty0, ty0)),
            T::fnmadd(ty1, ty1, c075),
            T::mul(half, T::mul(ty2, ty2))
        };

        F newVx = T::set1(0.0f), newVy = T::set1(0.0f);
        F c00 = T::set1(0.0f), c01 = T::set1(0.0f), c10 = T::set1(0.0f), c11 = T::set1(0.0f);

        const I baseIdx = T::add_i(T::mul_i(by, T::set1_i(gw)), bx);
        for (int oy = 0; oy < 3; ++oy) {
            const F dy = T::sub(T::set1((float)oy), fy);
            const F wyv = wy[oy];
            const I rowIdx = T::add_i(baseIdx, T::set1_i(oy * gw));
            for (int ox = 0; ox < 3; ++ox) {
                const F w = T::mul(wx[ox], wyv);
                const F dx = T::sub(T::set1((float)ox), fx);
                const I nodeIdx = T::add_i(rowIdx, T::set1_i(ox));
                const F gvx = T::gather(g.vx, nodeIdx);
                const F gvy = T::gather(g.vy, nodeIdx);
                newVx = T::fmadd(w, gvx, newVx);
                newVy = T::fmadd(w, gvy, newVy);

                const F wgvx = T::mul(w, gvx);
                const F wgvy = T::mul(w, gvy);
                c00 = T::fmadd(wgvx, dx, c00);
                c01 = T::fmadd(wgvx, dy, c01);
                c10 = T::fmadd(wgvy, dx, c10);
                c11 = T::fmadd(wgvy, dy, c11);
            }
        }

        c00 = T::mul(four, c00); c01 = T::mul(four, c01);
        c10 = T::mul(four, c10); c11 = T::mul(four, c11);

        newVx = clamp_f(newVx, vMin, vMax);
        newVy = clamp_f(newVy, vMin, vMax);
        F newX = clamp_f(T::fmadd(dt, newVx, x), xLo, xHi);
        F newY = clamp_f(T::fmadd(dt, newVy, y), yLo, yHi);

        // Ramp safety push-out on particles
        if (p.rampEnabled) {
            const F rampY = T::fmadd(T::set1(0.46875f), newX, T::set1(26.0f));
            const M inRamp = T::and_m(T::cmp_lt(newX, T::set1(128.0f)), T::cmp_gt(newY, rampY));
            newY = T::select(inRamp, rampY, newY);
        }

        // F_trial = (I + dt * C) * F_old
        const F m00 = T::fmadd(dt, c00, one), m01 = T::mul(dt, c01);
        const F m10 = T::mul(dt, c10),      m11 = T::fmadd(dt, c11, one);
        F nF00 = T::fmadd(m00, F00, T::mul(m01, F10));
        F nF01 = T::fmadd(m00, F01, T::mul(m01, F11));
        F nF10 = T::fmadd(m10, F00, T::mul(m11, F10));
        F nF11 = T::fmadd(m10, F01, T::mul(m11, F11));

        const M isWater = T::and_m(lm, T::cmp_eq_i(mat, T::set1_i(MpmK::kWater)));
        const M isSnow  = T::and_m(lm, T::cmp_eq_i(mat, T::set1_i(MpmK::kSnow)));
        const M isSand  = T::and_m(lm, T::cmp_eq_i(mat, T::set1_i(MpmK::kSand)));
        const M isJelly = T::and_m(lm, T::cmp_eq_i(mat, T::set1_i(MpmK::kJelly)));

        if (T::any(isWater)) {
            const F trC = T::add(c00, c11);
            const F Jw = clamp_f(T::mul(Jp, T::fmadd(dt, trC, one)), T::set1(0.65f), T::set1(1.5f));
            Jp = T::select(isWater, Jw, Jp);
            nF00 = T::select(isWater, one, nF00);
            nF01 = T::select(isWater, T::set1(0.0f), nF01);
            nF10 = T::select(isWater, T::set1(0.0f), nF10);
            nF11 = T::select(isWater, one, nF11);
        }

        const M needSvd = T::or_m(isSnow, T::or_m(isSand, isJelly));
        if (T::any(needSvd)) {
            F uc, us, sig0, sig1, vc, vs;
            svd_2x2(nF00, nF01, nF10, nF11, uc, us, sig0, sig1, vc, vs);

            if (T::any(isSnow)) {
                const F s0c = clamp_f(sig0, T::set1(1.0f - 2.5e-2f), T::set1(1.0f + 7.5e-3f));
                const F s1c = clamp_f(sig1, T::set1(1.0f - 2.5e-2f), T::set1(1.0f + 7.5e-3f));
                const F oldDet = T::mul(sig0, sig1);
                const F newDet = T::max(T::mul(s0c, s1c), T::set1(1e-4f));
                const F newJp = clamp_f(T::mul(Jp, T::div(oldDet, newDet)), T::set1(0.15f), T::set1(5.0f));
                Jp = T::select(isSnow, newJp, Jp);
                sig0 = T::select(isSnow, s0c, sig0);
                sig1 = T::select(isSnow, s1c, sig1);
            }

            if (T::any(isSand)) {
                const F ss0 = T::max(sig0, T::set1(0.05f));
                const F ss1 = T::max(sig1, T::set1(0.05f));
                const F e0 = fast_log(ss0);
                const F e1 = fast_log(ss1);
                const F tr = T::add(e0, e1);
                const F dev0 = T::fnmadd(half, tr, e0);
                const F dev1 = T::fnmadd(half, tr, e1);
                const F devNorm = T::sqrt(T::max(T::fmadd(dev0, dev0, T::mul(dev1, dev1)), T::set1(0.0f)));
                const F dg = T::fmadd(tr, sandSlope, devNorm);

                const M tension = T::cmp_ge(tr, T::set1(0.0f));
                const M yield   = T::andnot_m(tension, T::cmp_gt(dg, T::set1(0.0f)));
                const F scale = T::div(dg, T::max(devNorm, T::set1(1e-8f)));
                const F h0 = clamp_f(T::fnmadd(scale, dev0, e0), T::set1(-1.5f), T::set1(1.5f));
                const F h1 = clamp_f(T::fnmadd(scale, dev1, e1), T::set1(-1.5f), T::set1(1.5f));
                const F y0 = fast_exp(h0);
                const F y1 = fast_exp(h1);

                F sandS0 = T::select(yield, y0, ss0);
                F sandS1 = T::select(yield, y1, ss1);
                sandS0 = T::select(tension, one, sandS0);
                sandS1 = T::select(tension, one, sandS1);
                sig0 = T::select(isSand, sandS0, sig0);
                sig1 = T::select(isSand, sandS1, sig1);
            }

            if (T::any(isJelly)) {
                sig0 = T::select(isJelly, clamp_f(sig0, T::set1(0.20f), T::set1(3.5f)), sig0);
                sig1 = T::select(isJelly, clamp_f(sig1, T::set1(0.20f), T::set1(3.5f)), sig1);
            }

            F r00, r01, r10, r11;
            reconstruct_svd_2x2(uc, us, sig0, sig1, vc, vs, r00, r01, r10, r11);
            nF00 = T::select(needSvd, r00, nF00);
            nF01 = T::select(needSvd, r01, nF01);
            nF10 = T::select(needSvd, r10, nF10);
            nF11 = T::select(needSvd, r11, nF11);
        }

        if (valid == T::N) {
            T::store(s.x + i, newX);    T::store(s.y + i, newY);
            T::store(s.vx + i, newVx);  T::store(s.vy + i, newVy);
            T::store(s.C00 + i, c00);   T::store(s.C01 + i, c01);
            T::store(s.C10 + i, c10);   T::store(s.C11 + i, c11);
            T::store(s.F00 + i, nF00);  T::store(s.F01 + i, nF01);
            T::store(s.F10 + i, nF10);  T::store(s.F11 + i, nF11);
            T::store(s.Jp + i, Jp);
        } else {
            T::mask_store(s.x + i, lm, newX);    T::mask_store(s.y + i, lm, newY);
            T::mask_store(s.vx + i, lm, newVx);  T::mask_store(s.vy + i, lm, newVy);
            T::mask_store(s.C00 + i, lm, c00);   T::mask_store(s.C01 + i, lm, c01);
            T::mask_store(s.C10 + i, lm, c10);   T::mask_store(s.C11 + i, lm, c11);
            T::mask_store(s.F00 + i, lm, nF00);  T::mask_store(s.F01 + i, lm, nF01);
            T::mask_store(s.F10 + i, lm, nF10);  T::mask_store(s.F11 + i, lm, nF11);
            T::mask_store(s.Jp + i, lm, Jp);
        }
    }
}

#endif // MPM_SIMD_KERNEL
