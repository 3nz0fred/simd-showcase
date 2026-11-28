#pragma once
#include "kernels/kernels.h"
#include "cpu_features.h"

enum class Tier : int {
    Scalar, MMX, AMD3DNow, SSE, SSE2, SSE3, SSE41, AVX, FMA4, AVX2, AVX512VL, AVX512, AVX10_1, AVX10_2,
    D3D11FP32, D3D11FP64, D3D12FP32, D3D12FP64, CudaFP32, CudaFP64,
    Count
};
constexpr int kTierCount = (int)Tier::Count;

enum class GpuApi { None, D3D11, D3D12, Cuda };

struct TierInfo {
    Tier tier;
    const char* name;        // short UI name
    const char* year;
    const char* vendor;      // "Intel", "AMD", "Intel + AMD", "GPU"
    const char* lanes;       // e.g. "8 x FP64"
    const char* precision;   // "FP64", "FP32", "Q3.12 fixed"
    const char* blurb;       // one-line explanation
    KernelFn kernel;         // nullptr for GPU and kernel-less tiers
    double epsilon;          // smallest useful pixel step before precision runs out
    const char* features[4]; // feature-wall chips this tier exercises
};

// What the GPU backends report about themselves.
struct GpuCaps {
    bool d3d11 = false, d3d11Fp64 = false;
    bool d3d12 = false, d3d12Fp64 = false;
    bool cuda = false;       // CUDA always has FP64
};

const TierInfo& GetTier(Tier t);
bool TierSupported(Tier t, const CpuFeatures& f, const GpuCaps& g);
GpuApi TierGpuApi(Tier t);
inline bool IsGpuTier(Tier t) { return TierGpuApi(t) != GpuApi::None; }
inline bool TierIsFp64Gpu(Tier t) { return t == Tier::D3D11FP64 || t == Tier::D3D12FP64 || t == Tier::CudaFP64; }
