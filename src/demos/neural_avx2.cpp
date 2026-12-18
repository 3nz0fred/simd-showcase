// Neural Paint CPU engine: the same Fourier-feature MLP the GPU trains, as a multithreaded AVX2 + FMA
// reference. Each pool worker runs per-sample forward/backward with 8-wide FMA matrix-vector kernels into its own
// gradient accumulator; a second parallel pass reduces the accumulators and applies Adam.
// Built with intrinsics only, so it needs no special /arch flag (MSVC allows _mm256_* anywhere); if the PM adds
// "/arch:AVX2" to this file the scalar glue (init, trig, tails) gets AVX2 code generation too.
#include "neural_cpu.h"

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <intrin.h>

#include "../thread_pool.h"

namespace NeuralCpu {

bool CpuHasAvx2Fma()
{
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    const bool fma = (r[2] >> 12) & 1, osx = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1;
    if (!(fma && osx && avx)) return false;
    if ((_xgetbv(0) & 6) != 6) return false;
    __cpuidex(r, 7, 0);
    return (r[1] >> 5) & 1;   // AVX2
}

namespace {

inline uint32_t Hash32(uint32_t x)
{
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    return x;
}

// z[0..N) = bias + sum_i x[i] * W[i][0..N)      (W is (K+1) x N, bias in the last row, N % 8 == 0)
inline void MatVec(const float* x, int K, const float* W, int N, float* z)
{
    const float* bias = W + (size_t)K * N;
    for (int j = 0; j < N; j += 8) _mm256_storeu_ps(z + j, _mm256_loadu_ps(bias + j));
    int i = 0;
    for (; i + 4 <= K; i += 4) {
        const __m256 x0 = _mm256_set1_ps(x[i]), x1 = _mm256_set1_ps(x[i + 1]), x2 = _mm256_set1_ps(x[i + 2]), x3 = _mm256_set1_ps(x[i + 3]);
        const float* w0 = W + (size_t)i * N;
        for (int j = 0; j < N; j += 8) {
            __m256 a = _mm256_loadu_ps(z + j);
            a = _mm256_fmadd_ps(x0, _mm256_loadu_ps(w0 + j), a);
            a = _mm256_fmadd_ps(x1, _mm256_loadu_ps(w0 + N + j), a);
            a = _mm256_fmadd_ps(x2, _mm256_loadu_ps(w0 + 2 * N + j), a);
            a = _mm256_fmadd_ps(x3, _mm256_loadu_ps(w0 + 3 * N + j), a);
            _mm256_storeu_ps(z + j, a);
        }
    }
    for (; i < K; ++i) {
        const __m256 x0 = _mm256_set1_ps(x[i]);
        const float* w0 = W + (size_t)i * N;
        for (int j = 0; j < N; j += 8) _mm256_storeu_ps(z + j, _mm256_fmadd_ps(x0, _mm256_loadu_ps(w0 + j), _mm256_loadu_ps(z + j)));
    }
}

inline float HSum(__m256 v)
{
    const __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 t = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(t, _mm_shuffle_ps(t, t, 1)));
}

// Backward through one hidden layer (N % 8 == 0): g += ain (x) dz, dain = W * dz.
inline void LayerBwd(const float* ain, int K, const float* W, int N, const float* dz, float* g, float* dain)
{
    float* gb = g + (size_t)K * N;
    for (int j = 0; j < N; j += 8) _mm256_storeu_ps(gb + j, _mm256_add_ps(_mm256_loadu_ps(gb + j), _mm256_loadu_ps(dz + j)));
    for (int i = 0; i < K; ++i) {
        const __m256 a = _mm256_set1_ps(ain[i]);
        float* gi = g + (size_t)i * N;
        const float* wi = W + (size_t)i * N;
        __m256 acc = _mm256_setzero_ps();
        for (int j = 0; j < N; j += 8) {
            const __m256 d = _mm256_loadu_ps(dz + j);
            _mm256_storeu_ps(gi + j, _mm256_fmadd_ps(a, d, _mm256_loadu_ps(gi + j)));
            if (dain) acc = _mm256_fmadd_ps(_mm256_loadu_ps(wi + j), d, acc);
        }
        if (dain) dain[i] = HSum(acc);
    }
}

constexpr int kMaxW = 128;

struct Scratch {
    alignas(32) float act[8][kMaxW + 8];   // act[l] = output of hidden layer l-1 (act[0] unused)
    alignas(32) float z[kMaxW + 8];
    alignas(32) float dz[2][kMaxW + 8];
    alignas(32) float dain[kMaxW + 8];
};

inline void Forward(const Engine& e, const float* x, Scratch& s, float o[3])
{
    const float* in = x;
    for (int l = 0; l < e.D; ++l) {
        float* out = s.act[l + 1];
        MatVec(in, e.K[l], e.P.data() + e.off[l], e.N[l], out);
        for (int j = 0; j < e.N[l]; j += 8) _mm256_storeu_ps(out + j, _mm256_max_ps(_mm256_loadu_ps(out + j), _mm256_setzero_ps()));
        in = out;
    }
    const int l = e.D;
    const float* W = e.P.data() + e.off[l];
    float o0 = W[(size_t)e.K[l] * 3], o1 = W[(size_t)e.K[l] * 3 + 1], o2 = W[(size_t)e.K[l] * 3 + 2];
    for (int i = 0; i < e.K[l]; ++i) { const float a = in[i]; o0 += a * W[i * 3]; o1 += a * W[i * 3 + 1]; o2 += a * W[i * 3 + 2]; }
    o[0] = o0; o[1] = o1; o[2] = o2;
}

} // namespace

void Engine::Reinit(uint32_t seed)
{
    uint32_t s = seed * 2654435761u + 1;
    auto rnd = [&]() { s = Hash32(s + 0x9E3779B9u); return (s >> 8) * (1.0f / 16777216.0f); };
    for (int l = 0; l < nl; ++l) {
        const float lim = std::sqrt(6.0f / (float)K[l]) * (l == nl - 1 ? 0.4f : 1.0f);
        float* p = P.data() + off[l];
        for (int i = 0; i < K[l] * N[l]; ++i) p[i] = (rnd() * 2 - 1) * lim;
        for (int j = 0; j < N[l]; ++j) p[(size_t)K[l] * N[l] + j] = l == nl - 1 ? 0.5f : 0.0f;
    }
    std::fill(M.begin(), M.end(), 0.0f);
    std::fill(V.begin(), V.end(), 0.0f);
    step = 0;
}

void Engine::Setup(ThreadPool& pool, int res_, const float* tgt, int bands_, int width, int depth, uint32_t seed)
{
    res = res_; bands = bands_; F = 2 + 4 * bands;
    W = std::clamp((width + 7) & ~7, 8, kMaxW); D = std::clamp(depth, 1, 6);
    nl = D + 1;
    NP = 0;
    for (int l = 0; l < nl; ++l) {
        K[l] = l == 0 ? F : W;
        N[l] = l == D ? 3 : W;
        off[l] = NP;
        NP += (size_t)(K[l] + 1) * N[l];
    }
    P.assign(NP, 0.0f); M.assign(NP, 0.0f); V.assign(NP, 0.0f);
    const size_t npx = (size_t)res * res;
    target.assign(tgt, tgt + npx * 3);
    feats.assign(npx * F, 0.0f);
    const int rows = res;
    pool.Start(rows, [this](int py, int) {
        for (int px = 0; px < res; ++px) {
            const float x = (px + 0.5f) / res * 2 - 1, y = (py + 0.5f) / res * 2 - 1;
            float* f = &feats[((size_t)py * res + px) * F];
            f[0] = x; f[1] = y;
            for (int k = 0; k < bands; ++k) {
                const float fr = 3.14159265358979f * (float)(1 << k);
                f[2 + 4 * k] = std::sin(fr * x); f[3 + 4 * k] = std::cos(fr * x);
                f[4 + 4 * k] = std::sin(fr * y); f[5 + 4 * k] = std::cos(fr * y);
            }
        }
    });
    pool.Wait();
    grad.clear();
    Reinit(seed);
}

double Engine::Step(ThreadPool& pool, int batch, float lr, uint32_t stepSeed)
{
    const int T = std::max(1, pool.Threads());
    if ((int)grad.size() != T) { grad.assign(T, std::vector<float>(NP, 0.0f)); }
    used.assign(T, 0);
    const int tiles = T * 4;
    std::vector<double> tileLoss(tiles, 0.0);
    const uint32_t npx = (uint32_t)res * res;
    pool.Start(tiles, [&](int tile, int w) {
        if (w < 0 || w >= T) return;
        if (!used[w]) { std::fill(grad[w].begin(), grad[w].end(), 0.0f); used[w] = 1; }
        float* g = grad[w].data();
        Scratch s;
        const int b0 = (int)((int64_t)batch * tile / tiles), b1 = (int)((int64_t)batch * (tile + 1) / tiles);
        double loss = 0;
        for (int b = b0; b < b1; ++b) {
            const uint32_t pix = Hash32(stepSeed * 0x9E3779B1u + (uint32_t)b * 0x85EBCA6Bu + 12345u) % npx;
            const float* x = &feats[(size_t)pix * F];
            float o[3];
            Forward(*this, x, s, o);
            const float* t = &target[(size_t)pix * 3];
            const float e0 = o[0] - t[0], e1 = o[1] - t[1], e2 = o[2] - t[2];
            loss += (e0 * e0 + e1 * e1 + e2 * e2) * (1.0f / 3.0f);
            const float d0 = e0 * (2.0f / 3.0f), d1 = e1 * (2.0f / 3.0f), d2 = e2 * (2.0f / 3.0f);
            // output layer (N = 3)
            {
                const int l = D;
                const float* in = s.act[D];
                const float* Wl = P.data() + off[l];
                float* gl = g + off[l];
                gl[(size_t)K[l] * 3] += d0; gl[(size_t)K[l] * 3 + 1] += d1; gl[(size_t)K[l] * 3 + 2] += d2;
                float* dz = s.dz[0];
                for (int i = 0; i < K[l]; ++i) {
                    const float a = in[i];
                    gl[i * 3] += a * d0; gl[i * 3 + 1] += a * d1; gl[i * 3 + 2] += a * d2;
                    dz[i] = a > 0 ? Wl[i * 3] * d0 + Wl[i * 3 + 1] * d1 + Wl[i * 3 + 2] * d2 : 0.0f;
                }
            }
            int cur = 0;
            for (int l = D - 1; l >= 0; --l) {
                const float* in = l == 0 ? x : s.act[l];
                float* dnext = s.dz[cur ^ 1];
                LayerBwd(in, K[l], P.data() + off[l], N[l], s.dz[cur], g + off[l], l > 0 ? dnext : nullptr);
                if (l > 0) {
                    for (int i = 0; i < K[l]; i += 8) {
                        const __m256 m = _mm256_cmp_ps(_mm256_loadu_ps(in + i), _mm256_setzero_ps(), _CMP_GT_OQ);
                        _mm256_storeu_ps(dnext + i, _mm256_and_ps(m, _mm256_loadu_ps(dnext + i)));
                    }
                    cur ^= 1;
                }
            }
        }
        tileLoss[tile] = loss;
    });
    pool.Wait();

    ++step;
    const float c1 = 1.0f - std::pow(0.9f, (float)step), c2 = 1.0f - std::pow(0.999f, (float)step);
    const float lrt = lr * std::sqrt(c2) / c1, inv = 1.0f / (float)batch;
    const int chunk = 2048, atiles = (int)((NP + chunk - 1) / chunk);
    pool.Start(atiles, [&](int tile, int) {
        const size_t k0 = (size_t)tile * chunk, k1 = std::min(NP, k0 + chunk);
        const __m256 b1v = _mm256_set1_ps(0.9f), b1c = _mm256_set1_ps(0.1f), b2v = _mm256_set1_ps(0.999f), b2c = _mm256_set1_ps(0.001f);
        const __m256 lrv = _mm256_set1_ps(lrt), eps = _mm256_set1_ps(1e-8f), invv = _mm256_set1_ps(inv);
        size_t k = k0;
        for (; k + 8 <= k1; k += 8) {
            __m256 g = _mm256_setzero_ps();
            for (int w = 0; w < T; ++w) if (used[w]) g = _mm256_add_ps(g, _mm256_loadu_ps(grad[w].data() + k));
            g = _mm256_mul_ps(g, invv);
            __m256 m = _mm256_fmadd_ps(b1c, g, _mm256_mul_ps(b1v, _mm256_loadu_ps(M.data() + k)));
            __m256 v = _mm256_fmadd_ps(b2c, _mm256_mul_ps(g, g), _mm256_mul_ps(b2v, _mm256_loadu_ps(V.data() + k)));
            _mm256_storeu_ps(M.data() + k, m); _mm256_storeu_ps(V.data() + k, v);
            const __m256 upd = _mm256_div_ps(_mm256_mul_ps(lrv, m), _mm256_add_ps(_mm256_sqrt_ps(v), eps));
            _mm256_storeu_ps(P.data() + k, _mm256_sub_ps(_mm256_loadu_ps(P.data() + k), upd));
        }
        for (; k < k1; ++k) {
            float g = 0;
            for (int w = 0; w < T; ++w) if (used[w]) g += grad[w][k];
            g *= inv;
            const float m = M[k] = 0.9f * M[k] + 0.1f * g, v = V[k] = 0.999f * V[k] + 0.001f * g * g;
            P[k] -= lrt * m / (std::sqrt(v) + 1e-8f);
        }
    });
    pool.Wait();
    double loss = 0;
    for (double l : tileLoss) loss += l;
    return loss / std::max(1, batch);
}

double Engine::Eval(ThreadPool& pool, uint8_t* rgba)
{
    std::vector<double> rowErr(res, 0.0);
    pool.Start(res, [&](int py, int) {
        Scratch s;
        double se = 0;
        for (int px = 0; px < res; ++px) {
            const size_t pix = (size_t)py * res + px;
            float o[3];
            Forward(*this, &feats[pix * F], s, o);
            for (int c = 0; c < 3; ++c) {
                const float v = std::min(1.0f, std::max(0.0f, o[c]));
                const float e = v - target[pix * 3 + c];
                se += (double)e * e;
                rgba[pix * 4 + c] = (uint8_t)(v * 255.0f + 0.5f);
            }
            rgba[pix * 4 + 3] = 255;
        }
        rowErr[py] = se;
    });
    pool.Wait();
    double se = 0;
    for (double r : rowErr) se += r;
    return se / ((double)res * res * 3);
}

} // namespace NeuralCpu
