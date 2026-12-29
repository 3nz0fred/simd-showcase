// Tier: ARM64 NEON (2011, ARMv8-A AArch64) - 128-bit Advanced SIMD with fused
// multiply-add (VFMA): 2 x FP64 and 4 x FP32 Mandelbrot/fractal kernels.
#include "kernels.h"

#if defined(_M_ARM64) || defined(__aarch64__)
#include <arm_neon.h>

namespace {
#include "kernel_template.inl"

struct VNeon64 {
    static constexpr int N = 2;
    using Real = float64x2_t; using Mask = uint64x2_t; using Count = uint64x2_t;
    static Real set1(double v) { return vdupq_n_f64(v); }
    static Real ramp(double base, double step) {
        const double lanes[2] = { base, base + step };
        return vld1q_f64(lanes);
    }
    static Real add(Real a, Real b) { return vaddq_f64(a, b); }
    static Real sub(Real a, Real b) { return vsubq_f64(a, b); }
    static Real mul(Real a, Real b) { return vmulq_f64(a, b); }
    // ARM NEON vfmaq_f64(c, a, b) computes c + a * b.
    static Real fma(Real a, Real b, Real c) { return vfmaq_f64(c, a, b); }
    static Mask le(Real a, Real b) { return vcleq_f64(a, b); }
    static bool any(Mask m) { return vmaxvq_u32(vreinterpretq_u32_u64(m)) != 0; }
    static Real keep(Mask m, Real n, Real o) { return vbslq_f64(m, n, o); }
    static Real sel(Mask m, Real a, Real b) { return vbslq_f64(m, a, b); }
    static Real abs(Real a) { return vabsq_f64(a); }
    static void storeReal(Real a, double* out) { vst1q_f64(out, a); }
    static Count czero() { return vdupq_n_u64(0); }
    // Mask lanes are all-ones (~0ULL == -1): subtracting them adds 1.
    static Count inc(Count c, Mask m) { return vsubq_u64(c, m); }
    static void store(Count c, uint16_t* out) {
        alignas(16) uint64_t v[2];
        vst1q_u64(v, c);
        out[0] = (uint16_t)v[0];
        out[1] = (uint16_t)v[1];
    }
};

struct VNeon32 {
    static constexpr int N = 4;
    using Real = float32x4_t; using Mask = uint32x4_t; using Count = uint32x4_t;
    static Real set1(double v) { return vdupq_n_f32((float)v); }
    static Real ramp(double base, double step) {
        const float b = (float)base, s = (float)step;
        const float lanes[4] = { b, b + s, b + 2.0f * s, b + 3.0f * s };
        return vld1q_f32(lanes);
    }
    static Real add(Real a, Real b) { return vaddq_f32(a, b); }
    static Real sub(Real a, Real b) { return vsubq_f32(a, b); }
    static Real mul(Real a, Real b) { return vmulq_f32(a, b); }
    // ARM NEON vfmaq_f32(c, a, b) computes c + a * b.
    static Real fma(Real a, Real b, Real c) { return vfmaq_f32(c, a, b); }
    static Mask le(Real a, Real b) { return vcleq_f32(a, b); }
    static bool any(Mask m) { return vmaxvq_u32(m) != 0; }
    static Real keep(Mask m, Real n, Real o) { return vbslq_f32(m, n, o); }
    static Real sel(Mask m, Real a, Real b) { return vbslq_f32(m, a, b); }
    static Real abs(Real a) { return vabsq_f32(a); }
    static void storeReal(Real a, double* out) {
        alignas(16) float f[4];
        vst1q_f32(f, a);
        for (int k = 0; k < 4; ++k) out[k] = f[k];
    }
    static Count czero() { return vdupq_n_u32(0); }
    // Mask lanes are all-ones (~0u == -1): subtracting them adds 1.
    static Count inc(Count c, Mask m) { return vsubq_u32(c, m); }
    static void store(Count c, uint16_t* out) {
        alignas(16) uint32_t v[4];
        vst1q_u32(v, c);
        for (int k = 0; k < 4; ++k) out[k] = (uint16_t)v[k];
    }
};
} // namespace

void kernel_neon(const FractalParams& p, int x0, int y0, int w, int h, uint16_t* it)
{
    mandel_dispatch<VNeon64>(p, x0, y0, w, h, it);
}

void kernel_neon_ex(const FractalParams& p, const FractalVariant& v, int x0, int y0, int w, int h, uint32_t* out)
{
    fractal_dispatch<VNeon64>(p, v, x0, y0, w, h, out);
}

void kernel_neon_fp32(const FractalParams& p, int x0, int y0, int w, int h, uint16_t* it)
{
    mandel_dispatch<VNeon32>(p, x0, y0, w, h, it);
}

void kernel_neon_fp32_ex(const FractalParams& p, const FractalVariant& v, int x0, int y0, int w, int h, uint32_t* out)
{
    fractal_dispatch<VNeon32>(p, v, x0, y0, w, h, out);
}
#endif
