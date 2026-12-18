// Scalar tier: one uint64_t word (64 cells) at a time.
#include <cstring>
#include "life_kernels.h"

namespace {
struct Sc {
    using V = uint64_t;
    static constexpr int N = 1;
    static V load(const uint64_t* p) { return *p; }
    static void store(uint64_t* p, V v) { *p = v; }
    static V and_(V a, V b) { return a & b; }
    static V or_(V a, V b) { return a | b; }
    static V xor_(V a, V b) { return a ^ b; }
    static V andn(V a, V b) { return ~a & b; }
    static V zero() { return 0; }
    static V ones() { return ~0ull; }
    static V shl1(V x) { return x << 1; }
    static V shr1(V x) { return x >> 1; }
    static V shl63(V x) { return x << 63; }
    static V shr63(V x) { return x >> 63; }
    static V xor3(V a, V b, V c) { return a ^ b ^ c; }
    static V maj(V a, V b, V c) { return (a & b) | (c & (a ^ b)); }
    static V lifeA(V u0, V k1, V u1) { return (u0 ^ k1) & ~u1; }
    static V lifeB(V t, V s0, V alive) { return t & (s0 | alive); }
};
#include "life_kernel_impl.h"
} // namespace

namespace LifeK {
void StepScalar(const Job& j, int y0, int y1, uint64_t* s)
{
    if (j.life) StepBandT<Sc, true>(j, y0, y1, s); else StepBandT<Sc, false>(j, y0, y1, s);
}
} // namespace LifeK
