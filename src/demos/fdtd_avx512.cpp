// AVX-512F CPU tier for EM Wave Lab (2D TMz Yee-Grid FDTD, 16 cells per ZMM register).
// Includes no STL headers on purpose (ODR safety across per-ISA TUs).
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include "fdtd.h"

namespace {
struct T {
    static constexpr int N = 16;
    using F = __m512;

    static F set1(float v) { return _mm512_set1_ps(v); }
    static F load(const float* p) { return _mm512_loadu_ps(p); }
    static void store(float* p, F v) { _mm512_storeu_ps(p, v); }

    static F add(F a, F b) { return _mm512_add_ps(a, b); }
    static F sub(F a, F b) { return _mm512_sub_ps(a, b); }
    static F mul(F a, F b) { return _mm512_mul_ps(a, b); }
    static F fmadd(F a, F b, F c) { return _mm512_fmadd_ps(a, b, c); }
    static F fnmadd(F a, F b, F c) { return _mm512_fnmadd_ps(a, b, c); }
};

#define FDTD_SIMD_KERNEL
#include "fdtd.h"
} // namespace

namespace FdtdK {

void UpdateHAvx512(const GridView& g, int y0, int y1)
{
    update_h(g, y0, y1);
    _mm256_zeroupper();
}

void UpdateEAvx512(const GridView& g, int y0, int y1)
{
    update_e(g, y0, y1);
    _mm256_zeroupper();
}

} // namespace FdtdK
