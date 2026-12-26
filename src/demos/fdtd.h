// Shared CPU kernel interface and SIMD kernel template for EM Wave Lab (2D TMz Yee-Grid FDTD).
// Included by fdtd.cpp as well as the per-ISA translation units (scalar, AVX2, AVX-512),
// so this header intentionally includes NO STL headers (ODR safety across /arch flags).
#ifndef FDTD_H_DECLS
#define FDTD_H_DECLS
#include <stdint.h>

namespace FdtdK {

struct GridView {
    int w = 0;
    int h = 0;
    float* ez = nullptr;
    float* hx = nullptr;
    float* hy = nullptr;
    const float* ca = nullptr;
    const float* cb = nullptr;
    const float* da = nullptr;
    const float* db = nullptr;
    float* e2 = nullptr;       // optional time-averaged Ez^2 (null when skipped)
    float e2Alpha = 0.08f;
};

using StepRowsFn = void (*)(const GridView& g, int y0, int y1);

void UpdateHScalar(const GridView& g, int y0, int y1);
void UpdateHAvx2(const GridView& g, int y0, int y1);
void UpdateHAvx512(const GridView& g, int y0, int y1);

void UpdateEScalar(const GridView& g, int y0, int y1);
void UpdateEAvx2(const GridView& g, int y0, int y1);
void UpdateEAvx512(const GridView& g, int y0, int y1);

} // namespace FdtdK

#endif // FDTD_H_DECLS

#ifdef FDTD_SIMD_KERNEL
// Included inside anonymous namespace after `struct T` is defined in each per-ISA TU.
// Implements identical 2D TMz Yee-grid leapfrog curl updates across Scalar, AVX2, and AVX-512.

static void update_h(const FdtdK::GridView& g, int y0, int y1)
{
    using F = typename T::F;
    const int W = g.w;
    const int H = g.h;
    if (y0 < 0) y0 = 0;
    if (y1 > H - 1) y1 = H - 1;
    const int xMax = W - 1;

    for (int y = y0; y < y1; ++y) {
        const int row = y * W;
        const float* ez0 = g.ez + row;
        const float* ez1 = g.ez + row + W;
        const float* da  = g.da + row;
        const float* db  = g.db + row;
        float* hx = g.hx + row;
        float* hy = g.hy + row;

        int x = 0;
        for (; x + T::N <= xMax; x += T::N) {
            const F ezC = T::load(ez0 + x);
            const F ezR = T::load(ez0 + x + 1);
            const F ezD = T::load(ez1 + x);
            const F daV = T::load(da + x);
            const F dbV = T::load(db + x);
            const F hxV = T::load(hx + x);
            const F hyV = T::load(hy + x);

            const F dEy = T::sub(ezD, ezC);
            const F dEx = T::sub(ezR, ezC);
            const F hxN = T::fnmadd(dbV, dEy, T::mul(daV, hxV));
            const F hyN = T::fmadd(dbV, dEx, T::mul(daV, hyV));

            T::store(hx + x, hxN);
            T::store(hy + x, hyN);
        }
        for (; x < xMax; ++x) {
            const float ezC = ez0[x];
            const float daV = da[x];
            const float dbV = db[x];
            hx[x] = daV * hx[x] - dbV * (ez1[x] - ezC);
            hy[x] = daV * hy[x] + dbV * (ez0[x + 1] - ezC);
        }
    }
}

static void update_e(const FdtdK::GridView& g, int y0, int y1)
{
    using F = typename T::F;
    const int W = g.w;
    const int H = g.h;
    if (y0 < 1) y0 = 1;
    if (y1 > H - 1) y1 = H - 1;
    const int xMax = W - 1;

    const bool doE2 = (g.e2 != nullptr);
    const F alpha = T::set1(g.e2Alpha);
    const F oneMinusAlpha = T::set1(1.0f - g.e2Alpha);

    for (int y = y0; y < y1; ++y) {
        const int row = y * W;
        const float* ca   = g.ca + row;
        const float* cb   = g.cb + row;
        const float* hy   = g.hy + row;
        const float* hx   = g.hx + row;
        const float* hxUp = g.hx + row - W;
        float* ez = g.ez + row;
        float* e2 = doE2 ? (g.e2 + row) : nullptr;

        int x = 1;
        if (!doE2) {
            for (; x + T::N <= xMax; x += T::N) {
                const F hyC  = T::load(hy + x);
                const F hyL  = T::load(hy + x - 1);
                const F hxC  = T::load(hx + x);
                const F hxU  = T::load(hxUp + x);
                const F curl = T::sub(T::sub(hyC, hyL), T::sub(hxC, hxU));

                const F caV = T::load(ca + x);
                const F cbV = T::load(cb + x);
                const F ezV = T::load(ez + x);
                const F ezN = T::fmadd(cbV, curl, T::mul(caV, ezV));
                T::store(ez + x, ezN);
            }
            for (; x < xMax; ++x) {
                const float curl = (hy[x] - hy[x - 1]) - (hx[x] - hxUp[x]);
                ez[x] = ca[x] * ez[x] + cb[x] * curl;
            }
        } else {
            for (; x + T::N <= xMax; x += T::N) {
                const F hyC  = T::load(hy + x);
                const F hyL  = T::load(hy + x - 1);
                const F hxC  = T::load(hx + x);
                const F hxU  = T::load(hxUp + x);
                const F curl = T::sub(T::sub(hyC, hyL), T::sub(hxC, hxU));

                const F caV = T::load(ca + x);
                const F cbV = T::load(cb + x);
                const F ezV = T::load(ez + x);
                const F ezN = T::fmadd(cbV, curl, T::mul(caV, ezV));
                T::store(ez + x, ezN);

                const F e2V = T::load(e2 + x);
                const F e2N = T::fmadd(alpha, T::mul(ezN, ezN), T::mul(oneMinusAlpha, e2V));
                T::store(e2 + x, e2N);
            }
            for (; x < xMax; ++x) {
                const float curl = (hy[x] - hy[x - 1]) - (hx[x] - hxUp[x]);
                const float ezN = ca[x] * ez[x] + cb[x] * curl;
                ez[x] = ezN;
                e2[x] = (1.0f - g.e2Alpha) * e2[x] + g.e2Alpha * (ezN * ezN);
            }
        }
    }
}

#endif // FDTD_SIMD_KERNEL
