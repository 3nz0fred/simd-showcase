#pragma once
// Neural Paint: the multithreaded AVX2+FMA CPU trainer (Fourier-feature MLP, FP32), implemented in
// neural_avx2.cpp. The GPU version in neural.cpp trains the same kind of network on compute shaders.
//
// neural_avx2.cpp is compiled with /arch:AVX2 and defines NEURAL_AVX2_KERNEL_ONLY before including this
// header so it sees only the pure-C-types kernel interface and includes zero STL headers (preventing
// /arch:AVX2 STL inline COMDATs from leaking into baseline code).
#include <stddef.h>
#include <stdint.h>

namespace NeuralCpu {

constexpr int kMaxW = 128;

struct KernelView {
    int res = 0, bands = 6, F = 26, W = 64, D = 2, nl = 0;
    int K[8] = {}, N[8] = {};
    size_t off[8] = {};
    size_t NP = 0;
    float* P = nullptr;
    float* M = nullptr;
    float* V = nullptr;
    float* feats = nullptr;
    const float* target = nullptr;
};

bool CpuHasAvx2Fma();
void BuildFeaturesRow(int py, int res, int bands, int F, float* featsRow);
void StepBatchRange(const KernelView& kv, int b0, int b1, uint32_t stepSeed, float* gradAccum, double* outLoss);
void AdamRange(const KernelView& kv, size_t k0, size_t k1, const float* const* grads, const uint8_t* used,
               int T, float lrt, float invBatch);
void EvalRow(const KernelView& kv, int py, uint8_t* rgba, double* outSe);

} // namespace NeuralCpu

#ifndef NEURAL_AVX2_KERNEL_ONLY
#include <algorithm>
#include <cmath>
#include <vector>

#include "../thread_pool.h"

namespace NeuralCpu {

struct Engine {
    int res = 0, bands = 6, F = 26, W = 64, D = 2;       // D hidden layers (>= 1), width a multiple of 8
    int nl = 0;                                           // layers = D + 1 (the last has 3 outputs)
    int K[8] = {}, N[8] = {};
    size_t off[8] = {};
    size_t NP = 0;
    std::vector<float> P, M, V;                           // layer l: (K+1) x N row-major, bias in the last row
    std::vector<float> feats;                             // res*res*F
    std::vector<float> target;                            // res*res*3
    std::vector<std::vector<float>> grad;                 // one accumulator per pool worker
    std::vector<uint8_t> used;
    int64_t step = 0;

    inline KernelView View()
    {
        KernelView kv{};
        kv.res = res; kv.bands = bands; kv.F = F; kv.W = W; kv.D = D; kv.nl = nl;
        for (int i = 0; i < 8; ++i) { kv.K[i] = K[i]; kv.N[i] = N[i]; kv.off[i] = off[i]; }
        kv.NP = NP;
        kv.P = P.data(); kv.M = M.data(); kv.V = V.data();
        kv.feats = feats.data(); kv.target = target.data();
        return kv;
    }

    inline void Reinit(uint32_t seed)
    {
        uint32_t s = seed * 2654435761u + 1;
        auto hash32 = [](uint32_t x) {
            x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
            return x;
        };
        auto rnd = [&]() { s = hash32(s + 0x9E3779B9u); return (s >> 8) * (1.0f / 16777216.0f); };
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

    // Builds the feature table and (re)initialises the weights. target: res*res*3 floats in 0..1.
    inline void Setup(ThreadPool& pool, int res_, const float* tgt, int bands_, int width, int depth, uint32_t seed)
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
        pool.Start(res, [this](int py, int) {
            BuildFeaturesRow(py, res, bands, F, &feats[(size_t)py * res * F]);
        });
        pool.Wait();
        grad.clear();
        Reinit(seed);
    }

    // One Adam step on `batch` random pixels. Returns the mean batch loss.
    inline double Step(ThreadPool& pool, int batch, float lr, uint32_t stepSeed)
    {
        const int T = std::max(1, pool.Threads());
        if ((int)grad.size() != T) grad.assign(T, std::vector<float>(NP, 0.0f));
        used.assign(T, 0);
        const int tiles = T * 4;
        std::vector<double> tileLoss(tiles, 0.0);
        const KernelView kv = View();
        pool.Start(tiles, [&](int tile, int w) {
            if (w < 0 || w >= T) return;
            if (!used[w]) { std::fill(grad[w].begin(), grad[w].end(), 0.0f); used[w] = 1; }
            const int b0 = (int)((int64_t)batch * tile / tiles);
            const int b1 = (int)((int64_t)batch * (tile + 1) / tiles);
            StepBatchRange(kv, b0, b1, stepSeed, grad[w].data(), &tileLoss[tile]);
        });
        pool.Wait();

        ++step;
        const float c1 = 1.0f - std::pow(0.9f, (float)step), c2 = 1.0f - std::pow(0.999f, (float)step);
        const float lrt = lr * std::sqrt(c2) / c1, inv = 1.0f / (float)batch;
        std::vector<const float*> gradPtrs(T);
        for (int w = 0; w < T; ++w) gradPtrs[w] = grad[w].data();
        const size_t chunk = 2048;
        const int atiles = (int)((NP + chunk - 1) / chunk);
        pool.Start(atiles, [&](int tile, int) {
            const size_t k0 = (size_t)tile * chunk;
            const size_t k1 = std::min(NP, k0 + chunk);
            AdamRange(kv, k0, k1, gradPtrs.data(), used.data(), T, lrt, inv);
        });
        pool.Wait();
        double loss = 0.0;
        for (double l : tileLoss) loss += l;
        return loss / std::max(1, batch);
    }

    // Renders the whole image into rgba (res*res*4 bytes); returns the MSE against the target.
    inline double Eval(ThreadPool& pool, uint8_t* rgba)
    {
        std::vector<double> rowErr(res, 0.0);
        const KernelView kv = View();
        pool.Start(res, [&](int py, int) {
            EvalRow(kv, py, rgba, &rowErr[py]);
        });
        pool.Wait();
        double se = 0.0;
        for (double r : rowErr) se += r;
        return se / ((double)res * res * 3);
    }
};

} // namespace NeuralCpu
#endif
