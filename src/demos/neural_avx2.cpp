// Neural Paint CPU engine: the same Fourier-feature MLP the GPU trains, as a multithreaded AVX2 + FMA
// reference. Each pool worker runs per-sample forward/backward with 8-wide FMA matrix-vector kernels into its own
// gradient accumulator; a second parallel pass reduces the accumulators and applies Adam.
// Compiled with /arch:AVX2; includes ZERO STL headers so no AVX2-compiled std:: inline COMDATs can leak into
// baseline code.
#define NEURAL_AVX2_KERNEL_ONLY
#include "neural_cpu.h"

#include <immintrin.h>
#include <intrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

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

struct Scratch {
    alignas(32) float act[8][kMaxW + 8];   // act[l] = output of hidden layer l-1 (act[0] unused)
    alignas(32) float z[kMaxW + 8];
    alignas(32) float dz[2][kMaxW + 8];
    alignas(32) float dain[kMaxW + 8];
};

inline void Forward(const KernelView& e, const float* x, Scratch& s, float o[3])
{
    const float* in = x;
    for (int l = 0; l < e.D; ++l) {
        float* out = s.act[l + 1];
        MatVec(in, e.K[l], e.P + e.off[l], e.N[l], out);
        for (int j = 0; j < e.N[l]; j += 8) _mm256_storeu_ps(out + j, _mm256_max_ps(_mm256_loadu_ps(out + j), _mm256_setzero_ps()));
        in = out;
    }
    const int l = e.D;
    const float* W = e.P + e.off[l];
    float o0 = W[(size_t)e.K[l] * 3], o1 = W[(size_t)e.K[l] * 3 + 1], o2 = W[(size_t)e.K[l] * 3 + 2];
    for (int i = 0; i < e.K[l]; ++i) { const float a = in[i]; o0 += a * W[i * 3]; o1 += a * W[i * 3 + 1]; o2 += a * W[i * 3 + 2]; }
    o[0] = o0; o[1] = o1; o[2] = o2;
}

} // namespace

void BuildFeaturesRow(int py, int res, int bands, int F, float* featsRow)
{
    const float y = (py + 0.5f) / res * 2.0f - 1.0f;
    for (int px = 0; px < res; ++px) {
        const float x = (px + 0.5f) / res * 2.0f - 1.0f;
        float* f = featsRow + (size_t)px * F;
        f[0] = x; f[1] = y;
        for (int k = 0; k < bands; ++k) {
            const float fr = 3.14159265358979f * (float)(1 << k);
            f[2 + 4 * k] = sinf(fr * x); f[3 + 4 * k] = cosf(fr * x);
            f[4 + 4 * k] = sinf(fr * y); f[5 + 4 * k] = cosf(fr * y);
        }
    }
}

void StepBatchRange(const KernelView& e, int b0, int b1, uint32_t stepSeed, float* g, double* outLoss)
{
    Scratch s;
    const uint32_t npx = (uint32_t)e.res * (uint32_t)e.res;
    double loss = 0.0;
    for (int b = b0; b < b1; ++b) {
        const uint32_t pix = Hash32(stepSeed * 0x9E3779B1u + (uint32_t)b * 0x85EBCA6Bu + 12345u) % npx;
        const float* x = &e.feats[(size_t)pix * e.F];
        float o[3];
        Forward(e, x, s, o);
        const float* t = &e.target[(size_t)pix * 3];
        const float e0 = o[0] - t[0], e1 = o[1] - t[1], e2 = o[2] - t[2];
        loss += (e0 * e0 + e1 * e1 + e2 * e2) * (1.0f / 3.0f);
        const float d0 = e0 * (2.0f / 3.0f), d1 = e1 * (2.0f / 3.0f), d2 = e2 * (2.0f / 3.0f);
        // output layer (N = 3)
        {
            const int l = e.D;
            const float* in = s.act[e.D];
            const float* Wl = e.P + e.off[l];
            float* gl = g + e.off[l];
            gl[(size_t)e.K[l] * 3] += d0; gl[(size_t)e.K[l] * 3 + 1] += d1; gl[(size_t)e.K[l] * 3 + 2] += d2;
            float* dz = s.dz[0];
            for (int i = 0; i < e.K[l]; ++i) {
                const float a = in[i];
                gl[i * 3] += a * d0; gl[i * 3 + 1] += a * d1; gl[i * 3 + 2] += a * d2;
                dz[i] = a > 0 ? Wl[i * 3] * d0 + Wl[i * 3 + 1] * d1 + Wl[i * 3 + 2] * d2 : 0.0f;
            }
        }
        int cur = 0;
        for (int l = e.D - 1; l >= 0; --l) {
            const float* in = l == 0 ? x : s.act[l];
            float* dnext = s.dz[cur ^ 1];
            LayerBwd(in, e.K[l], e.P + e.off[l], e.N[l], s.dz[cur], g + e.off[l], l > 0 ? dnext : nullptr);
            if (l > 0) {
                for (int i = 0; i < e.K[l]; i += 8) {
                    const __m256 m = _mm256_cmp_ps(_mm256_loadu_ps(in + i), _mm256_setzero_ps(), _CMP_GT_OQ);
                    _mm256_storeu_ps(dnext + i, _mm256_and_ps(m, _mm256_loadu_ps(dnext + i)));
                }
                cur ^= 1;
            }
        }
    }
    *outLoss = loss;
}

void AdamRange(const KernelView& e, size_t k0, size_t k1, const float* const* grads, const uint8_t* used,
               int T, float lrt, float invBatch)
{
    const __m256 b1v = _mm256_set1_ps(0.9f), b1c = _mm256_set1_ps(0.1f), b2v = _mm256_set1_ps(0.999f), b2c = _mm256_set1_ps(0.001f);
    const __m256 lrv = _mm256_set1_ps(lrt), eps = _mm256_set1_ps(1e-8f), invv = _mm256_set1_ps(invBatch);
    size_t k = k0;
    for (; k + 8 <= k1; k += 8) {
        __m256 g = _mm256_setzero_ps();
        for (int w = 0; w < T; ++w) if (used[w]) g = _mm256_add_ps(g, _mm256_loadu_ps(grads[w] + k));
        g = _mm256_mul_ps(g, invv);
        __m256 m = _mm256_fmadd_ps(b1c, g, _mm256_mul_ps(b1v, _mm256_loadu_ps(e.M + k)));
        __m256 v = _mm256_fmadd_ps(b2c, _mm256_mul_ps(g, g), _mm256_mul_ps(b2v, _mm256_loadu_ps(e.V + k)));
        _mm256_storeu_ps(e.M + k, m); _mm256_storeu_ps(e.V + k, v);
        const __m256 upd = _mm256_div_ps(_mm256_mul_ps(lrv, m), _mm256_add_ps(_mm256_sqrt_ps(v), eps));
        _mm256_storeu_ps(e.P + k, _mm256_sub_ps(_mm256_loadu_ps(e.P + k), upd));
    }
    for (; k < k1; ++k) {
        float g = 0.0f;
        for (int w = 0; w < T; ++w) if (used[w]) g += grads[w][k];
        g *= invBatch;
        const float m = e.M[k] = 0.9f * e.M[k] + 0.1f * g;
        const float v = e.V[k] = 0.999f * e.V[k] + 0.001f * g * g;
        e.P[k] -= lrt * m / (sqrtf(v) + 1e-8f);
    }
}

void EvalRow(const KernelView& e, int py, uint8_t* rgba, double* outSe)
{
    Scratch s;
    double se = 0.0;
    for (int px = 0; px < e.res; ++px) {
        const size_t pix = (size_t)py * e.res + px;
        float o[3];
        Forward(e, &e.feats[pix * e.F], s, o);
        for (int c = 0; c < 3; ++c) {
            float v = o[c];
            if (v < 0.0f) v = 0.0f;
            if (v > 1.0f) v = 1.0f;
            const float err = v - e.target[pix * 3 + c];
            se += (double)err * err;
            rgba[pix * 4 + c] = (uint8_t)(v * 255.0f + 0.5f);
        }
        rgba[pix * 4 + 3] = 255;
    }
    *outSe = se;
}

} // namespace NeuralCpu
