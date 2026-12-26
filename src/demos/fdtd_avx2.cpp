// AVX2 + FMA CPU tier for EM Wave Lab (2D TMz Yee-Grid FDTD, 8 cells per YMM register).
// Includes no STL headers on purpose (ODR safety across per-ISA TUs).
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include "fdtd.h"

namespace {
struct T {
    static constexpr int N = 8;
    using F = __m256;

    static F set1(float v) { return _mm256_set1_ps(v); }
    static F load(const float* p) { return _mm256_loadu_ps(p); }
    static void store(float* p, F v) { _mm256_storeu_ps(p, v); }

    static F add(F a, F b) { return _mm256_add_ps(a, b); }
    static F sub(F a, F b) { return _mm256_sub_ps(a, b); }
    static F mul(F a, F b) { return _mm256_mul_ps(a, b); }
    static F fmadd(F a, F b, F c) { return _mm256_fmadd_ps(a, b, c); }
    static F fnmadd(F a, F b, F c) { return _mm256_fnmadd_ps(a, b, c); }
};

#define FDTD_SIMD_KERNEL
#include "fdtd.h"
} // namespace

namespace FdtdK {

void UpdateHAvx2(const GridView& g, int y0, int y1)
{
    update_h(g, y0, y1);
    _mm256_zeroupper();
}

void UpdateEAvx2(const GridView& g, int y0, int y1)
{
    update_e(g, y0, y1);
    _mm256_zeroupper();
}

} // namespace FdtdK
