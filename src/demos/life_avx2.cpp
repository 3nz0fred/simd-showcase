// AVX2 tier: 256-bit vectors, 4 words = 256 cells per VPAND/VPXOR/VPOR.
// Build with /arch:AVX2 (see the report); MSVC also accepts the intrinsics without the flag.
#include <immintrin.h>
#include <cstring>
#include "life_kernels.h"

namespace {
struct A2 {
    using V = __m256i;
    static constexpr int N = 4;
    static V load(const uint64_t* p) { return _mm256_loadu_si256((const __m256i*)p); }
    static void store(uint64_t* p, V v) { _mm256_storeu_si256((__m256i*)p, v); }
    static V and_(V a, V b) { return _mm256_and_si256(a, b); }
    static V or_(V a, V b) { return _mm256_or_si256(a, b); }
    static V xor_(V a, V b) { return _mm256_xor_si256(a, b); }
    static V andn(V a, V b) { return _mm256_andnot_si256(a, b); }
    static V zero() { return _mm256_setzero_si256(); }
    static V ones() { return _mm256_set1_epi64x(-1); }
    static V shl1(V x) { return _mm256_slli_epi64(x, 1); }
    static V shr1(V x) { return _mm256_srli_epi64(x, 1); }
    static V shl63(V x) { return _mm256_slli_epi64(x, 63); }
    static V shr63(V x) { return _mm256_srli_epi64(x, 63); }
    static V xor3(V a, V b, V c) { return _mm256_xor_si256(_mm256_xor_si256(a, b), c); }
    static V maj(V a, V b, V c) { return _mm256_or_si256(_mm256_and_si256(a, b), _mm256_and_si256(c, _mm256_xor_si256(a, b))); }
    static V lifeA(V u0, V k1, V u1) { return _mm256_andnot_si256(u1, _mm256_xor_si256(u0, k1)); }
    static V lifeB(V t, V s0, V alive) { return _mm256_and_si256(t, _mm256_or_si256(s0, alive)); }
};
#include "life_kernel_impl.h"
} // namespace

namespace LifeK {
void StepAvx2(const Job& j, int y0, int y1, uint64_t* s)
{
    if (j.life) StepBandT<A2, true>(j, y0, y1, s); else StepBandT<A2, false>(j, y0, y1, s);
    _mm256_zeroupper();
}
} // namespace LifeK
