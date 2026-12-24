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

// Other formulas and smooth colouring in the same complex-per-register layout.
template <int F>
inline __m128d step(__m128d z)
{
    const auto cmul = [](__m128d a, __m128d b) {        // (a.re + i a.im)(b.re + i b.im) with ADDSUBPD
        return _mm_addsub_pd(_mm_mul_pd(_mm_movedup_pd(a), b), _mm_mul_pd(_mm_unpackhi_pd(a, a), _mm_shuffle_pd(b, b, 1)));
    };
    const __m128d z2 = cmul(z, z);
    if constexpr (F == kMultibrot3) return cmul(z2, z);
    else if constexpr (F == kMultibrot4) return cmul(z2, z2);
    else if constexpr (F == kBurningShip) return _mm_or_pd(z2, _mm_set_pd(-0.0, 0.0));    // im = -|im|
    else if constexpr (F == kTricorn) return _mm_xor_pd(z2, _mm_set_pd(-0.0, 0.0));       // im = -im
    else return z2;
}

template <int U, int F, bool Smooth>
void run_ex(const FractalParams& p, const FractalVariant& v, int x0, int y0, int w, int h, uint32_t* out)
{
    const double halfW = p.width * 0.5, halfH = p.height * 0.5;
    const double bail = Smooth ? 65536.0 : 4.0;
    const bool julia = v.formula == kJulia;
    const __m128d jc = _mm_set_pd(v.jy, v.jx);
    for (int y = y0; y < y0 + h; ++y) {
        const double py = p.cy - (y - halfH) * p.scale;
        uint32_t* row = out + (size_t)y * (size_t)p.width;
        for (int x = x0; x < x0 + w; x += U) {
            __m128d c[U], z[U];
            int cnt[U];
            bool alive[U];
            double mag[U];
            for (int u = 0; u < U; ++u) {
                const __m128d px = _mm_set_pd(py, p.cx + (x + u - halfW) * p.scale);
                c[u] = julia ? jc : px;
                z[u] = julia ? px : _mm_setzero_pd();
                cnt[u] = 0;
                mag[u] = 0;
                alive[u] = (x + u) < (x0 + w);
            }
            for (int i = 0; i < p.maxIter; ++i) {
                bool any = false;
                for (int u = 0; u < U; ++u) {
                    if (!alive[u]) continue;
                    const __m128d sq = _mm_mul_pd(z[u], z[u]);
                    const double m = _mm_cvtsd_f64(_mm_hadd_pd(sq, sq));
                    if (!(m <= bail)) { alive[u] = false; mag[u] = m; continue; }
                    ++cnt[u];
                    any = true;
                    z[u] = _mm_add_pd(step<F>(z[u]), c[u]);
                }
                if (!any) break;
            }
            for (int u = 0; u < U && x + u < x0 + w; ++u)
                row[x + u] = Smooth && cnt[u] < p.maxIter ? fractal_pack_smooth((uint32_t)cnt[u], mag[u], v.formula) : (uint32_t)cnt[u];
        }
    }
}

template <int F>
void dispatch_ex(const FractalParams& p, const FractalVariant& v, int x0, int y0, int w, int h, uint32_t* out)
{
    switch (p.unroll) {
    case 4:  if (v.smooth) run_ex<4, F, true>(p, v, x0, y0, w, h, out); else run_ex<4, F, false>(p, v, x0, y0, w, h, out); break;
    case 2:  if (v.smooth) run_ex<2, F, true>(p, v, x0, y0, w, h, out); else run_ex<2, F, false>(p, v, x0, y0, w, h, out); break;
    default: if (v.smooth) run_ex<1, F, true>(p, v, x0, y0, w, h, out); else run_ex<1, F, false>(p, v, x0, y0, w, h, out); break;
    }
}
}

void kernel_sse3_ex(const FractalParams& p, const FractalVariant& v, int x0, int y0, int w, int h, uint32_t* out)
{
    switch (v.formula) {
    case kBurningShip: dispatch_ex<kBurningShip>(p, v, x0, y0, w, h, out); break;
    case kTricorn:     dispatch_ex<kTricorn>(p, v, x0, y0, w, h, out); break;
    case kMultibrot3:  dispatch_ex<kMultibrot3>(p, v, x0, y0, w, h, out); break;
    case kMultibrot4:  dispatch_ex<kMultibrot4>(p, v, x0, y0, w, h, out); break;
    default:           dispatch_ex<kMandelbrot>(p, v, x0, y0, w, h, out); break;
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
