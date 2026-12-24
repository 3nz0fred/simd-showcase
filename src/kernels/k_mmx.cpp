// C++ driver for the MASM MMX kernel: converts coordinates to fixed point and
// feeds the assembly two pixels at a time.
#include "kernels.h"

extern "C" {
struct MmxPair {
    int32_t cr24[2];
    int32_t ci24[2];
    int32_t maxIter;
    int32_t pad;
    int32_t count[2];
    int16_t z0[4];              // Julia only: starting z as [zr0, zi0, zr1, zi1] in Q3.12
};
void mmx_mandel_pair(MmxPair* p);
void mmx_julia_pair(MmxPair* p);
}

static int32_t to_q24(double v)
{
    // Clamp to [-3.99, +3.99] in Q.24 so pmaddwd / paddd cannot overflow int32;
    // anything beyond |c| > 2 escapes immediately anyway.
    if (v > 3.99) v = 3.99;
    if (v < -3.99) v = -3.99;
    return (int32_t)(v * 16777216.0);
}

void kernel_mmx(const FractalParams& p, int x0, int y0, int w, int h, uint16_t* iters)
{
    const double halfW = p.width * 0.5, halfH = p.height * 0.5;
    MmxPair pair = {};
    pair.maxIter = p.maxIter;
    for (int y = y0; y < y0 + h; ++y) {
        const int32_t ci = to_q24(p.cy - (y - halfH) * p.scale);
        pair.ci24[0] = pair.ci24[1] = ci;
        uint16_t* row = iters + (size_t)y * (size_t)p.width;
        for (int x = x0; x < x0 + w; x += 2) {
            pair.cr24[0] = to_q24(p.cx + (x - halfW) * p.scale);
            pair.cr24[1] = to_q24(p.cx + (x + 1 - halfW) * p.scale);
            mmx_mandel_pair(&pair);
            row[x] = (uint16_t)pair.count[0];
            if (x + 1 < x0 + w) row[x + 1] = (uint16_t)pair.count[1];
        }
    }
}

// Julia sets: c is the constant, the pixel is the starting z. The MASM loop implements nothing else
// (v.formula must be kJulia).
void kernel_mmx_ex(const FractalParams& p, const FractalVariant& v, int x0, int y0, int w, int h, uint32_t* out)
{
    const double halfW = p.width * 0.5, halfH = p.height * 0.5;
    MmxPair pair = {};
    pair.maxIter = p.maxIter;
    pair.cr24[0] = pair.cr24[1] = to_q24(v.jx);
    pair.ci24[0] = pair.ci24[1] = to_q24(v.jy);
    for (int y = y0; y < y0 + h; ++y) {
        const int16_t zi = (int16_t)(to_q24(p.cy - (y - halfH) * p.scale) >> 12);
        uint32_t* row = out + (size_t)y * (size_t)p.width;
        for (int x = x0; x < x0 + w; x += 2) {
            pair.z0[0] = (int16_t)(to_q24(p.cx + (x - halfW) * p.scale) >> 12);
            pair.z0[2] = (int16_t)(to_q24(p.cx + (x + 1 - halfW) * p.scale) >> 12);
            pair.z0[1] = pair.z0[3] = zi;
            mmx_julia_pair(&pair);
            row[x] = (uint32_t)pair.count[0];
            if (x + 1 < x0 + w) row[x + 1] = (uint32_t)pair.count[1];
        }
    }
}
