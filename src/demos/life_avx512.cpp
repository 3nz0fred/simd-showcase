// AVX-512 tier: 512-bit vectors, 8 words = 512 cells per instruction, and VPTERNLOGQ folds any
// three-input boolean function (full-adder sum = 0x96, carry/majority = 0xE8, ...) into ONE instruction.
// Build with /arch:AVX512 (see the report). Only ever called when the CPU and OS report AVX-512F.
#include <immintrin.h>
#include <cstring>
#include "life_kernels.h"

namespace {
struct A5 {
    using V = __m512i;
    static constexpr int N = 8;
    static V load(const uint64_t* p) { return _mm512_loadu_si512((const void*)p); }
    static void store(uint64_t* p, V v) { _mm512_storeu_si512((void*)p, v); }
    static V and_(V a, V b) { return _mm512_and_si512(a, b); }
    static V or_(V a, V b) { return _mm512_or_si512(a, b); }
    static V xor_(V a, V b) { return _mm512_xor_si512(a, b); }
    static V andn(V a, V b) { return _mm512_andnot_si512(a, b); }
    static V zero() { return _mm512_setzero_si512(); }
    static V ones() { return _mm512_set1_epi64(-1); }
    static V shl1(V x) { return _mm512_slli_epi64(x, 1); }
    static V shr1(V x) { return _mm512_srli_epi64(x, 1); }
    static V shl63(V x) { return _mm512_slli_epi64(x, 63); }
    static V shr63(V x) { return _mm512_srli_epi64(x, 63); }
    static V xor3(V a, V b, V c) { return _mm512_ternarylogic_epi64(a, b, c, 0x96); }
    static V maj(V a, V b, V c) { return _mm512_ternarylogic_epi64(a, b, c, 0xE8); }
    static V lifeA(V u0, V k1, V u1) { return _mm512_ternarylogic_epi64(u0, k1, u1, 0x14); }   // (a^b)&~c
    static V lifeB(V t, V s0, V alive) { return _mm512_ternarylogic_epi64(t, s0, alive, 0xE0); } // a&(b|c)
};
#include "life_kernel_impl.h"
} // namespace

namespace LifeK {
void StepAvx512(const Job& j, int y0, int y1, uint64_t* s)
{
    if (j.life) StepBandT<A5, true>(j, y0, y1, s); else StepBandT<A5, false>(j, y0, y1, s);
    _mm256_zeroupper();
}
} // namespace LifeK
