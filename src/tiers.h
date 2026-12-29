#pragma once
#include "kernels/kernels.h"
#include "cpu_features.h"

enum class Tier : int {
    Scalar, MMX, AMD3DNow, SSE, SSE2, SSE3, SSE41, AVX, FMA4, AVX2, AVX512VL, AVX512, AVX512FP16, AVX10_1, AVX10_2, Perturb,
    D3D9FP32, D3D10FP32, D3D11FP32, D3D11FP64, D3D12FP32, D3D12FP64,
    OpenGLFP32, OpenGLFP64, OpenCLFP32, OpenCLFP64, VulkanFP32, VulkanFP64, VulkanFP16,
    CudaFP32, CudaFP64, CudaFP16, CudaBF16, CudaFP8, CudaFP6, CudaFP4, HipFP32, HipFP64,
    NEON,
    Count
};
constexpr int kTierCount = (int)Tier::Count;

// GPU APIs. D3D11 renders straight into a texture; every other API is a
// ComputeBackend that returns raw iteration counts (see gpu_backend.h).
enum class GpuApi { None, D3D9, D3D10, D3D11, D3D12, OpenGL, OpenCL, Vulkan, Cuda, Hip, Count };
constexpr int kGpuApiCount = (int)GpuApi::Count;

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

// What the GPU backends report about themselves, indexed by GpuApi.
struct GpuCaps {
    bool ok[kGpuApiCount] = {};
    bool fp64[kGpuApiCount] = {};
    bool vulkanFP16 = false;
    bool cudaLowp[8] = {};   // indexed by GpuPrecision (FP16, BF16, FP8, FP6, FP4 on CUDA)
    bool Has(GpuApi a) const { return ok[(int)a]; }
};

const TierInfo& GetTier(Tier t);
bool TierSupported(Tier t, const CpuFeatures& f, const GpuCaps& g);
GpuApi TierGpuApi(Tier t);
bool TierIsFp64Gpu(Tier t);
int TierGpuPrecision(Tier t);
// Why a tier cannot draw a formula / cannot do smooth colouring (nullptr when it can).
const char* TierFormulaReason(Tier t, int formula);
const char* TierSmoothReason(Tier t);
KernelExFn TierKernelEx(Tier t);   // CPU tiers: the kernel for anything but the plain Mandelbrot   // a GpuPrecision value (see gpu_backend.h)
const char* GpuApiName(GpuApi a);
inline bool IsGpuTier(Tier t) { return TierGpuApi(t) != GpuApi::None; }

#if defined(_M_ARM64) || defined(__aarch64__)
void kernel_neon(const FractalParams&, int, int, int, int, uint16_t*);
void kernel_neon_ex(const FractalParams&, const FractalVariant&, int, int, int, int, uint32_t*);
void kernel_neon_fp32(const FractalParams&, int, int, int, int, uint16_t*);
void kernel_neon_fp32_ex(const FractalParams&, const FractalVariant&, int, int, int, int, uint32_t*);
#endif
