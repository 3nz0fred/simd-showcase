// Tier: AVX10.1 (Granite Rapids, 2024). The same 512-bit instructions as the
// AVX-512 tier, compiled with /arch:AVX10.1 and dispatched only when CPUID
// leaf 0x24 reports AVX10 version >= 1.
#include "kernels.h"
#include <immintrin.h>

namespace {
#include "kernel_template.inl"
#include "traits_avx512.inl"
}

void kernel_avx10_1(const FractalParams& p, int x0, int y0, int w, int h, uint16_t* it)
{
    mandel_dispatch<VAvx512>(p, x0, y0, w, h, it);
    _mm256_zeroupper();
}

void kernel_avx10_1_ex(const FractalParams& p, const FractalVariant& v, int x0, int y0, int w, int h, uint32_t* out)
{
    fractal_dispatch<VAvx512>(p, v, x0, y0, w, h, out);
    _mm256_zeroupper();
}
