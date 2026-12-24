// Tier: AVX-512 (2016 Xeon Phi / 2017 Skylake-SP, Zen 4/5) - compiled /arch:AVX512.
#include "kernels.h"
#include <immintrin.h>

namespace {
#include "kernel_template.inl"
#include "traits_avx512.inl"
}

void kernel_avx512(const FractalParams& p, int x0, int y0, int w, int h, uint16_t* it)
{
    mandel_dispatch<VAvx512>(p, x0, y0, w, h, it);
    _mm256_zeroupper();
}

void kernel_avx512_ex(const FractalParams& p, const FractalVariant& v, int x0, int y0, int w, int h, uint32_t* out)
{
    fractal_dispatch<VAvx512>(p, v, x0, y0, w, h, out);
    _mm256_zeroupper();
}
