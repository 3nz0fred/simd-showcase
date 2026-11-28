// C++ driver for the MASM 3DNow! kernel: two FP32 pixels per call.
#include "kernels.h"

extern "C" {
struct AmdPair {
    float cr[2];
    float ci[2];
    int32_t maxIter;
    int32_t pad;
    int32_t count[2];
};
void amd3dnow_mandel_pair(AmdPair* p);
void amd3dnow_logic_check_pair(AmdPair* p);
}

template <void (*Pair)(AmdPair*)>
static void run(const FractalParams& p, int x0, int y0, int w, int h, uint16_t* iters)
{
    const double halfW = p.width * 0.5, halfH = p.height * 0.5;
    AmdPair pair = {};
    pair.maxIter = p.maxIter;
    for (int y = y0; y < y0 + h; ++y) {
        const float ci = (float)(p.cy - (y - halfH) * p.scale);
        pair.ci[0] = pair.ci[1] = ci;
        uint16_t* row = iters + (size_t)y * (size_t)p.width;
        for (int x = x0; x < x0 + w; x += 2) {
            pair.cr[0] = (float)(p.cx + (x - halfW) * p.scale);
            pair.cr[1] = (float)(p.cx + (x + 1 - halfW) * p.scale);
            Pair(&pair);
            row[x] = (uint16_t)pair.count[0];
            if (x + 1 < x0 + w) row[x + 1] = (uint16_t)pair.count[1];
        }
    }
}

void kernel_3dnow(const FractalParams& p, int x0, int y0, int w, int h, uint16_t* it)
{
    run<amd3dnow_mandel_pair>(p, x0, y0, w, h, it);
}

void kernel_3dnow_logic_check(const FractalParams& p, int x0, int y0, int w, int h, uint16_t* it)
{
    run<amd3dnow_logic_check_pair>(p, x0, y0, w, h, it);
}
