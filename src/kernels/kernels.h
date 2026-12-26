#pragma once
// Shared kernel interface. Deliberately free of STL headers: this file is
// included by translation units compiled with different /arch flags.
#include <stdint.h>

struct FractalParams {
    double cx, cy;      // view centre in the complex plane
    double scale;       // complex units per pixel
    int width, height;  // full image size in pixels
    int maxIter;        // iteration cap (<= 65535)
    int unroll;         // independent vector chains interleaved per loop (1, 2 or 4)
};

// Fractal mode formulas. Julia iterates z^2 + c from the pixel with a fixed c; the others start at
// z = 0 with c from the pixel.
enum FractalFormula { kMandelbrot, kJulia, kBurningShip, kTricorn, kMultibrot3, kMultibrot4, kFormulaCount };

// A fractal other than the plain escape-time Mandelbrot the KernelFn loops compute. These run through
// separate kernels so the benchmarked loops are untouched.
struct FractalVariant {
    int formula;        // FractalFormula
    int smooth;         // 1: bailout 256 and a smooth fraction in the high 16 bits of each result
    double jx, jy;      // Julia constant
};
inline bool IsPlain(const FractalVariant& v) { return v.formula == kMandelbrot && !v.smooth; }

// Like KernelFn but with 32-bit results: count | (fraction * 65535) << 16.
using KernelExFn = void (*)(const FractalParams& p, const FractalVariant& v, int x0, int y0, int w, int h, uint32_t* out);

void kernel_scalar_ex  (const FractalParams&, const FractalVariant&, int, int, int, int, uint32_t*);
void kernel_mmx_ex     (const FractalParams&, const FractalVariant&, int, int, int, int, uint32_t*);   // Julia only
void kernel_3dnow_ex   (const FractalParams&, const FractalVariant&, int, int, int, int, uint32_t*);   // Julia only
void kernel_3dnow_logic_check_ex(const FractalParams&, const FractalVariant&, int, int, int, int, uint32_t*);
void kernel_sse_ex     (const FractalParams&, const FractalVariant&, int, int, int, int, uint32_t*);
void kernel_sse2_ex    (const FractalParams&, const FractalVariant&, int, int, int, int, uint32_t*);
void kernel_sse3_ex    (const FractalParams&, const FractalVariant&, int, int, int, int, uint32_t*);
void kernel_sse41_ex   (const FractalParams&, const FractalVariant&, int, int, int, int, uint32_t*);
void kernel_avx_ex     (const FractalParams&, const FractalVariant&, int, int, int, int, uint32_t*);
void kernel_fma4_ex    (const FractalParams&, const FractalVariant&, int, int, int, int, uint32_t*);
void kernel_avx2_ex    (const FractalParams&, const FractalVariant&, int, int, int, int, uint32_t*);
void kernel_avx512vl_ex(const FractalParams&, const FractalVariant&, int, int, int, int, uint32_t*);
void kernel_avx512_ex  (const FractalParams&, const FractalVariant&, int, int, int, int, uint32_t*);
void kernel_avx512_fp16_ex(const FractalParams&, const FractalVariant&, int, int, int, int, uint32_t*);
void kernel_avx10_1_ex (const FractalParams&, const FractalVariant&, int, int, int, int, uint32_t*);
void kernel_avx10_2_ex (const FractalParams&, const FractalVariant&, int, int, int, int, uint32_t*);
void kernel_perturb_ex (const FractalParams&, const FractalVariant&, int, int, int, int, uint32_t*);

// Packs a smooth result from the |z|^2 an escaped lane stopped at. Defined in the baseline-ISA
// translation unit so no kernel needs its own copy of log().
uint32_t fractal_pack_smooth(uint32_t count, double mag2, int formula);

// Computes iteration counts for the rectangle [x0, x0+w) x [y0, y0+h) into
// `iters`, which is the full image (row stride = params.width).
using KernelFn = void (*)(const FractalParams& p, int x0, int y0, int w, int h, uint16_t* iters);

void kernel_scalar (const FractalParams&, int, int, int, int, uint16_t*);
void kernel_mmx    (const FractalParams&, int, int, int, int, uint16_t*);
void kernel_3dnow  (const FractalParams&, int, int, int, int, uint16_t*);
void kernel_3dnow_logic_check(const FractalParams&, int, int, int, int, uint16_t*);   // SSE stand-in, self-test only
void kernel_sse    (const FractalParams&, int, int, int, int, uint16_t*);
void kernel_sse2   (const FractalParams&, int, int, int, int, uint16_t*);
void kernel_sse3   (const FractalParams&, int, int, int, int, uint16_t*);
void kernel_sse41  (const FractalParams&, int, int, int, int, uint16_t*);
void kernel_avx    (const FractalParams&, int, int, int, int, uint16_t*);
void kernel_fma4   (const FractalParams&, int, int, int, int, uint16_t*);
void kernel_avx2   (const FractalParams&, int, int, int, int, uint16_t*);
void kernel_avx512vl(const FractalParams&, int, int, int, int, uint16_t*);
void kernel_avx512 (const FractalParams&, int, int, int, int, uint16_t*);
void kernel_avx512_fp16(const FractalParams&, int, int, int, int, uint16_t*);
void kernel_avx10_1(const FractalParams&, int, int, int, int, uint16_t*);
void kernel_avx10_2(const FractalParams&, int, int, int, int, uint16_t*);
void kernel_perturb(const FractalParams&, int, int, int, int, uint16_t*);
