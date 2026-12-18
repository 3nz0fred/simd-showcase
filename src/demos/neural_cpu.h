#pragma once
// Neural Paint: the multithreaded AVX2+FMA CPU trainer (Fourier-feature MLP, FP32), implemented in
// neural_avx2.cpp. The GPU version in neural.cpp trains the same kind of network on compute shaders.
#include <cstdint>
#include <vector>

class ThreadPool;

namespace NeuralCpu {

bool CpuHasAvx2Fma();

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
    std::vector<char> used;
    int64_t step = 0;

    // Builds the feature table and (re)initialises the weights. target: res*res*3 floats in 0..1.
    void Setup(ThreadPool& pool, int res, const float* targetRgb, int bands, int width, int depth, uint32_t seed);
    void Reinit(uint32_t seed);
    // One Adam step on `batch` random pixels. Returns the mean batch loss.
    double Step(ThreadPool& pool, int batch, float lr, uint32_t stepSeed);
    // Renders the whole image into rgba (res*res*4 bytes); returns the MSE against the target.
    double Eval(ThreadPool& pool, uint8_t* rgba);
};

} // namespace NeuralCpu
