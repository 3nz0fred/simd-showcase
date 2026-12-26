// Scalar CPU tier for Neural Physics Surrogate (1 cell per pass).
// Includes no STL headers on purpose (ODR safety across per-ISA TUs).
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "surrogate.h"

namespace {

static float quant_bits_scalar(float x, float minN, float sub, float invSub, float maxV, uint32_t bias, uint32_t mask)
{
    uint32_t u;
    memcpy(&u, &x, 4);
    const uint32_t sign = u & 0x80000000u;
    const uint32_t au = u & 0x7FFFFFFFu;
    float ax;
    memcpy(&ax, &au, 4);
    if (!(ax < 1e30f)) return 0.0f;
    if (ax > maxV) ax = maxV;
    float q;
    if (ax < minN) {
        q = nearbyintf(ax * invSub) * sub;
    } else {
        uint32_t nu;
        memcpy(&nu, &ax, 4);
        nu = (nu + bias) & mask;
        memcpy(&q, &nu, 4);
    }
    uint32_t qu;
    memcpy(&qu, &q, 4);
    qu |= sign;
    float out;
    memcpy(&out, &qu, 4);
    return out;
}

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
    static F clamp(F v, F lo, F hi) { return v < lo ? lo : (v > hi ? hi : v); }
    static float hsum(F v) { return v; }
    static F step_half(F keep, F half) { return keep > half ? 1.0f : 0.0f; }

    static float silu_scalar(float z)
    {
        float nz = -z;
        if (nz < -20.0f) nz = -20.0f;
        else if (nz > 20.0f) nz = 20.0f;
        return z / (1.0f + expf(nz));
    }

    static F silu(F z) { return silu_scalar(z); }

    static float quant_scalar(float x, int mode, float scale)
    {
        if (mode == SurrogateK::kQuantFp16) {
            return quant_bits_scalar(x, 6.103515625e-5f, 5.9604644775390625e-8f, 16777216.0f, 65504.0f, 0x1000u, 0xFFFFE000u);
        }
        if (mode == SurrogateK::kQuantFp8) {
            return quant_bits_scalar(x, 0.015625f, 0.001953125f, 512.0f, 448.0f, 0x80000u, 0xFFF00000u);
        }
        if (mode == SurrogateK::kQuantFp4) {
            const float s = scale > 1e-6f ? scale : 1e-6f;
            return quant_bits_scalar(x / s, 1.0f, 0.5f, 2.0f, 6.0f, 0x200000u, 0xFFC00000u) * s;
        }
        return x;
    }

    static F quant(F x, int mode, float scale) { return quant_scalar(x, mode, scale); }
};

#define SURROGATE_SIMD_KERNEL
#include "surrogate.h"
} // namespace

namespace SurrogateK {

void InferRowsScalar(const InferView& v, int y0, int y1)
{
    infer_rows(v, y0, y1);
}

} // namespace SurrogateK
