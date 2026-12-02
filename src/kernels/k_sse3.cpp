// Tier: SSE3 (2004, Prescott / Athlon 64 "Venice"). SSE3 added ADDSUBPD and
// HADDPD specifically for complex arithmetic, so this tier does NOT use the
// lanes-of-pixels layout: each XMM register holds one complex number [re, im]
// and z^2 is a textbook SSE3 complex multiply:
//   [zr*zr, zr*zi] ADDSUB [zi*zi, zi*zr]  ->  [zr^2 - zi^2, 2*zr*zi]
// |z|^2 is a single HADDPD. Several pixels are interleaved for ILP.
#include "kernels.h"
#include <pmmintrin.h>

namespace {
template <int U>
void run(const FractalParams& p, int x0, int y0, int w, int h, uint16_t* iters)
{
    const double halfW = p.width * 0.5, halfH = p.height * 0.5;
    for (int y = y0; y < y0 + h; ++y) {
        const double ci = p.cy - (y - halfH) * p.scale;
        uint16_t* row = iters + (size_t)y * (size_t)p.width;
        for (int x = x0; x < x0 + w; x += U) {
            __m128d c[U], z[U];
            int cnt[U];
            bool alive[U];
            for (int u = 0; u < U; ++u) {
                c[u] = _mm_set_pd(ci, p.cx + (x + u - halfW) * p.scale);   // [re, im]
                z[u] = _mm_setzero_pd();
                cnt[u] = 0;
                alive[u] = (x + u) < (x0 + w);
            }
            for (int i = 0; i < p.maxIter; ++i) {
                bool any = false;
                for (int u = 0; u < U; ++u) {
                    if (!alive[u]) continue;
                    const __m128d sq = _mm_mul_pd(z[u], z[u]);            // [zr^2, zi^2]
                    if (!(_mm_cvtsd_f64(_mm_hadd_pd(sq, sq)) <= 4.0)) { alive[u] = false; continue; }
                    ++cnt[u];
                    any = true;
                    const __m128d re = _mm_movedup_pd(z[u]);              // [zr, zr]
                    const __m128d im = _mm_unpackhi_pd(z[u], z[u]);       // [zi, zi]
                    const __m128d sw = _mm_shuffle_pd(z[u], z[u], 1);     // [zi, zr]
                    const __m128d z2 = _mm_addsub_pd(_mm_mul_pd(re, z[u]), _mm_mul_pd(im, sw));
                    z[u] = _mm_add_pd(z2, c[u]);
                }
                if (!any) break;
            }
            for (int u = 0; u < U && x + u < x0 + w; ++u) row[x + u] = (uint16_t)cnt[u];
        }
    }
}
}

void kernel_sse3(const FractalParams& p, int x0, int y0, int w, int h, uint16_t* it)
{
    switch (p.unroll) {
    case 4:  run<4>(p, x0, y0, w, h, it); break;
    case 2:  run<2>(p, x0, y0, w, h, it); break;
    default: run<1>(p, x0, y0, w, h, it); break;
    }
}
