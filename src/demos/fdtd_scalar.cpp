// Scalar CPU tier for EM Wave Lab (2D TMz Yee-Grid FDTD).
// Includes no STL headers on purpose (ODR safety across per-ISA TUs).
#include <math.h>
#include <stdint.h>
#include "fdtd.h"

namespace {
struct T {
    static constexpr int N = 1;
    using F = float;

    static F set1(float v) { return v; }
    static F load(const float* p) { return *p; }
    static void store(float* p, F v) { *p = v; }

    static F add(F a, F b) { return a + b; }
    static F sub(F a, F b) { return a - b; }
    static F mul(F a, F b) { return a * b; }
    static F fmadd(F a, F b, F c) { return a * b + c; }
    static F fnmadd(F a, F b, F c) { return c - a * b; }
};

#define FDTD_SIMD_KERNEL
#include "fdtd.h"
} // namespace

namespace FdtdK {

void UpdateHScalar(const GridView& g, int y0, int y1)
{
    update_h(g, y0, y1);
}

void UpdateEScalar(const GridView& g, int y0, int y1)
{
    update_e(g, y0, y1);
}

} // namespace FdtdK
