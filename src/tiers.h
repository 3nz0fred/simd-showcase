#pragma once
#include "kernels/kernels.h"
#include "cpu_features.h"

enum class Tier : int {
    Scalar, MMX, AMD3DNow, SSE, SSE2, AVX, AVX2, AVX512, AVX10_1, AVX10_2, GpuFP32, GpuFP64, Count
};
constexpr int kTierCount = (int)Tier::Count;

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

const TierInfo& GetTier(Tier t);
bool TierSupported(Tier t, const CpuFeatures& f, bool gpu, bool gpuDoubles);
inline bool IsGpuTier(Tier t) { return t == Tier::GpuFP32 || t == Tier::GpuFP64; }
