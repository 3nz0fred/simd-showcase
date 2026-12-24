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
void kernel_avx10_1(const FractalParams&, int, int, int, int, uint16_t*);
void kernel_avx10_2(const FractalParams&, int, int, int, int, uint16_t*);
