// Scalar CPU tier for Black Hole geodesic ray tracing (1 ray at a time, multi-threaded across tiles).
// Includes no STL headers on purpose (ODR safety across per-ISA TUs).
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "blackhole.h"

namespace {
struct T {
    static constexpr int N = 1;
    using F = float;
    using I = int32_t;
    using M = uint32_t;

    static F set1(float v) { return v; }
    static I set1_i(int32_t v) { return v; }
    static I iota() { return 0; }

    static F add(F a, F b) { return a + b; }
    static F sub(F a, F b) { return a - b; }
    static F mul(F a, F b) { return a * b; }
    static F div(F a, F b) { return a / b; }
    static F fmadd(F a, F b, F c) { return a * b + c; }
    static F fnmadd(F a, F b, F c) { return c - a * b; }
    static F min(F a, F b) { return a < b ? a : b; }
    static F max(F a, F b) { return a > b ? a : b; }
    static F abs(F a) { return fabsf(a); }
    static F sqrt(F a) { return sqrtf(a); }
    static F inv_sqrt(F a) { return 1.0f / sqrtf(a); }
    static F floor(F a) { return floorf(a); }

    static I to_int(F a) { return (I)a; }
    static F to_float(I a) { return (F)a; }
    static I bitcast_i(F a) { I r; memcpy(&r, &a, sizeof(r)); return r; }
    static F bitcast_f(I a) { F r; memcpy(&r, &a, sizeof(r)); return r; }

    static I add_i(I a, I b) { return a + b; }
    static I sub_i(I a, I b) { return a - b; }
    static I mul_i(I a, I b) { return a * b; }
    static I xor_i(I a, I b) { return a ^ b; }
    static I and_i(I a, I b) { return a & b; }
    static I or_i(I a, I b) { return a | b; }
    static I shl_i(I a, int s) { return (I)((uint32_t)a << s); }
    static I shr_i(I a, int s) { return (I)((uint32_t)a >> s); }
    static I clamp_i(I a, int lo, int hi) { return a < lo ? lo : (a > hi ? hi : a); }

    static M mask_all() { return 0xFFFFFFFFu; }
    static M mask_none() { return 0u; }
    static M cmp_lt(F a, F b) { return a < b ? 0xFFFFFFFFu : 0u; }
    static M cmp_le(F a, F b) { return a <= b ? 0xFFFFFFFFu : 0u; }
    static M cmp_gt(F a, F b) { return a > b ? 0xFFFFFFFFu : 0u; }
    static M cmp_ge(F a, F b) { return a >= b ? 0xFFFFFFFFu : 0u; }
    static M and_m(M a, M b) { return a & b; }
    static M or_m(M a, M b) { return a | b; }
    static M andnot_m(M a, M b) { return (~a) & b; }
    static F select(M m, F t, F f) { return m ? t : f; }
    static I select_i(M m, I t, I f) { return m ? t : f; }
    static bool any(M m) { return m != 0u; }
    static M lane_lt_i(I a, int b) { return a < b ? 0xFFFFFFFFu : 0u; }

    static F gather_pal(const float* tbl, I idx) { return tbl[idx]; }

    static void pack_store_rgba(uint32_t* dst, M active, F r, F g, F b) {
        if (!active) return;
        auto u8 = [](float v) -> uint32_t {
            if (v < 0.0f) v = 0.0f;
            if (v > 1.0f) v = 1.0f;
            return (uint32_t)(v * 255.0f + 0.5f);
        };
        *dst = u8(r) | (u8(g) << 8) | (u8(b) << 16) | 0xFF000000u;
    }
};

#include "blackhole_kernel.inl"
} // namespace

namespace BlackHoleK {
void TraceTileScalar(const Job& job, int tileX, int tileY)
{
    trace_tile(job, tileX, tileY);
}
} // namespace BlackHoleK
