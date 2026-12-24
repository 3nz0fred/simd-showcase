// Tier: AVX10.2 (Diamond Rapids / Nova Lake era). Compiled /arch:AVX10.2.
// The Mandelbrot inner loop has nothing for AVX10.2's new instructions to
// improve, so this tier uses one where it fits naturally: the counters are kept
// in FP64 lanes (masked VADDPD) and converted with the new saturating
// truncation VCVTTPD2QQS, which only exists in AVX10.2. On a CPU without
// AVX10.2 (or outside Intel SDE) this kernel would fault, which is why it is
// only dispatched when CPUID reports AVX10 version >= 2.
#include "kernels.h"
#include <immintrin.h>

namespace {
#include "kernel_template.inl"
#include "traits_avx512.inl"

struct VAvx10_2 : VAvx512 {
    using Count = __m512d;
    static Count czero() { return _mm512_setzero_pd(); }
    static Count inc(Count c, Mask m) { return _mm512_mask_add_pd(c, m, c, _mm512_set1_pd(1.0)); }
    static void store(Count c, uint16_t* out) {
        const __m512i q = _mm512_cvtts_pd_epi64(c);                  // VCVTTPD2QQS (AVX10.2)
        _mm_storeu_si128((__m128i*)out, _mm512_cvtepi64_epi16(q));   // VPMOVQW
    }
};
}

void kernel_avx10_2(const FractalParams& p, int x0, int y0, int w, int h, uint16_t* it)
{
    mandel_dispatch<VAvx10_2>(p, x0, y0, w, h, it);
    _mm256_zeroupper();
}

void kernel_avx10_2_ex(const FractalParams& p, const FractalVariant& v, int x0, int y0, int w, int h, uint32_t* out)
{
    fractal_dispatch<VAvx10_2>(p, v, x0, y0, w, h, out);
    _mm256_zeroupper();
}
