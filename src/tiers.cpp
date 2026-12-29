#include "tiers.h"

#if defined(_M_ARM64) || defined(__aarch64__)
#define SIMD_X86_KERNEL(fn) nullptr
#define SIMD_ARM64_KERNEL(fn) fn
#else
#define SIMD_X86_KERNEL(fn) fn
#define SIMD_ARM64_KERNEL(fn) nullptr
#endif

// epsilon = 2^-mantissa_bits (one ulp relative to 1.0), e.g. FP32 1.19e-7, FP16 9.8e-4, FP8 E4M3 0.125.
// MMX is the exception: Q3.12 fixed point, so its epsilon is an absolute step (1/4096).
static const TierInfo kTiers[kTierCount] = {
    { Tier::Scalar,  "Scalar",  "2003", "Intel + AMD", "1 x FP64",  "FP64",
      "One pixel at a time. The baseline everything else is measured against.",
      kernel_scalar, 2.2e-16, {} },
    { Tier::MMX,     "MMX",     "1997", "Intel + AMD", "4 x INT16 (2 px)", "Q3.12 fixed",
      "64-bit integer SIMD, hand-written MASM. Fixed point only - watch it go blocky when you zoom.",
      SIMD_X86_KERNEL(kernel_mmx), 1.0 / 4096.0, { "MMX" } },
    { Tier::AMD3DNow, "3DNow!", "1998", "AMD", "2 x FP32", "FP32",
      "AMD's first floating point SIMD: 2 x FP32 in MMX registers, hand-written MASM (PFMUL/PFADD/PFCMPGT). "
      "Runs on K6-2 to Phenom II only - removed from Bulldozer onwards.",
      SIMD_X86_KERNEL(kernel_3dnow), 1.19e-7, { "3DNow!", "MMX" } },
    { Tier::SSE,     "SSE",     "1999", "Intel + AMD", "4 x FP32",  "FP32",
      "128-bit XMM registers, single precision only. Counters kept in float lanes.",
      SIMD_X86_KERNEL(kernel_sse), 1.19e-7, { "SSE" } },
    { Tier::SSE2,    "SSE2",    "2000", "Intel + AMD", "2 x FP64",  "FP64",
      "Double precision and integer SIMD in XMM. The x86-64 baseline.",
      SIMD_X86_KERNEL(kernel_sse2), 2.2e-16, { "SSE2" } },
    { Tier::SSE3,    "SSE3",    "2004", "Intel + AMD", "1 complex / XMM", "FP64",
      "ADDSUBPD + HADDPD: built for complex maths. One [re,im] pair per register.",
      SIMD_X86_KERNEL(kernel_sse3), 2.2e-16, { "SSE3" } },
    { Tier::SSE41,   "SSE4.1",  "2007", "Intel + AMD", "2 x FP64",  "FP64",
      "BLENDVPD freezes escaped lanes, PTEST checks them in one instruction.",
      SIMD_X86_KERNEL(kernel_sse41), 2.2e-16, { "SSE4.1" } },
    { Tier::AVX,     "AVX",     "2011", "Intel + AMD", "4 x FP64",  "FP64",
      "256-bit YMM, VEX encoding. No FMA and no 256-bit integers yet.",
      SIMD_X86_KERNEL(kernel_avx), 2.2e-16, { "AVX" } },
    { Tier::FMA4,    "FMA4",    "2011", "AMD", "4 x FP64 + FMA4", "FP64",
      "AMD Bulldozer's 4-operand fused multiply-add. Lost to Intel's FMA3; Bulldozer-family only.",
      SIMD_X86_KERNEL(kernel_fma4), 2.2e-16, { "FMA4", "AVX" } },
    { Tier::AVX2,    "AVX2",    "2013", "Intel + AMD", "4 x FP64 + FMA", "FP64",
      "Fused multiply-add and 256-bit integer ops.",
      SIMD_X86_KERNEL(kernel_avx2), 2.2e-16, { "AVX2", "FMA3" } },
    { Tier::AVX512VL, "AVX-512/256", "2017", "Intel + AMD", "4 x FP64 + k-masks", "FP64",
      "AVX-512VL: opmasks and masked ops on 256-bit YMM - avoids the old 512-bit downclock.",
      SIMD_X86_KERNEL(kernel_avx512vl), 2.2e-16, { "512F", "512VL" } },
    { Tier::AVX512,  "AVX-512", "2016", "Intel + AMD", "8 x FP64",  "FP64",
      "512-bit ZMM, 32 registers, opmask registers for per-lane escape.",
      SIMD_X86_KERNEL(kernel_avx512), 2.2e-16, { "512F", "512DQ", "512BW", "512VL" } },
    { Tier::AVX512FP16, "AVX-512 FP16", "2023", "Intel", "32 x FP16", "FP16",
      "Native half-precision maths in 512-bit ZMM (Sapphire Rapids+). 32 pixels per register, 10-bit mantissa.",
      SIMD_X86_KERNEL(kernel_avx512_fp16), 9.8e-4, { "512F", "512BW", "FP16" } },
    { Tier::AVX10_1, "AVX10.1", "2024", "Intel", "8 x FP64",  "FP64",
      "Converged AVX-512 with version-based CPUID enumeration.",
      SIMD_X86_KERNEL(kernel_avx10_1), 2.2e-16, { "AVX10", "AVX10/512" } },
    { Tier::AVX10_2, "AVX10.2", "2026", "Intel", "8 x FP64",  "FP64",
      "Adds saturating converts, minmax and more. Uses VCVTTPD2QQS for counters.",
      SIMD_X86_KERNEL(kernel_avx10_2), 2.2e-16, { "AVX10", "AVX10/512" } },
    { Tier::Perturb, "Perturb 256", "2026", "Intel + AMD", "256-bit ref + FP64", "256-bit",
      "Perturbation theory with 256-bit reference orbit and Zhuoran rebasing. The kernel works past FP64's 1e-15 wall; zooming in the app stops there for now.",
      kernel_perturb, 1e-75, {} },
    // GPU tiers. Graphics-pipeline APIs (D3D9, D3D10) run the kernel in a pixel shader.
    { Tier::D3D9FP32,  "D3D9 PS3",   "2002", "GPU", "pixel shader 3.0", "FP32",
      "Direct3D 9: no compute shaders, so the fractal runs in a ps_3_0 pixel shader on a full-screen quad.",
      nullptr, 1.19e-7, {} },
    { Tier::D3D10FP32, "D3D10 PS4",  "2006", "GPU", "pixel shader 4.0", "FP32",
      "Direct3D 10: unified shaders and integer maths, still no compute - a ps_4_0 pixel shader writes counts to an R32_UINT target.",
      nullptr, 1.19e-7, {} },
    { Tier::D3D11FP32, "D3D11 FP32", "2009", "GPU", "1000s x FP32", "FP32",
      "Direct3D 11 compute shader, one GPU thread per pixel, single precision.",
      nullptr, 1.19e-7, {} },
    { Tier::D3D11FP64, "D3D11 FP64", "2009", "GPU", "1000s x FP64", "FP64",
      "Same shader in double precision. Consumer GPUs run FP64 at a fraction of FP32 speed.",
      nullptr, 2.2e-16, {} },
    { Tier::D3D12FP32, "D3D12 FP32", "2015", "GPU", "1000s x FP32", "FP32",
      "Direct3D 12: explicit command lists, root signatures, fences and readback heaps.",
      nullptr, 1.19e-7, {} },
    { Tier::D3D12FP64, "D3D12 FP64", "2015", "GPU", "1000s x FP64", "FP64",
      "Direct3D 12 in double precision.",
      nullptr, 2.2e-16, {} },
    { Tier::OpenGLFP32, "OpenGL FP32", "2012", "GPU", "1000s x FP32", "FP32",
      "OpenGL 4.3 compute shader in GLSL, compiled by the driver at runtime.",
      nullptr, 1.19e-7, {} },
    { Tier::OpenGLFP64, "OpenGL FP64", "2012", "GPU", "1000s x FP64", "FP64",
      "The GLSL kernel with ARB_gpu_shader_fp64 doubles.",
      nullptr, 2.2e-16, {} },
    { Tier::OpenCLFP32, "OpenCL FP32", "2009", "GPU", "1000s x FP32", "FP32",
      "OpenCL C kernel built by the vendor's ICD at runtime - the cross-vendor compute API.",
      nullptr, 1.19e-7, {} },
    { Tier::OpenCLFP64, "OpenCL FP64", "2009", "GPU", "1000s x FP64", "FP64",
      "The OpenCL kernel with cl_khr_fp64 doubles.",
      nullptr, 2.2e-16, {} },
    { Tier::VulkanFP32, "Vulkan FP32", "2016", "GPU", "1000s x FP32", "FP32",
      "Vulkan compute with hand-assembled SPIR-V - no SDK, no shader compiler. Vulkan grew out of AMD's Mantle.",
      nullptr, 1.19e-7, {} },
    { Tier::VulkanFP64, "Vulkan FP64", "2016", "GPU", "1000s x FP64", "FP64",
      "The SPIR-V kernel with the Float64 capability.",
      nullptr, 2.2e-16, {} },
    { Tier::VulkanFP16, "Vulkan FP16", "2018", "GPU", "1000s x FP16", "FP16",
      "Vulkan SPIR-V compute with native Float16 (VK_KHR_shader_float16_int8): half precision across AMD, Intel and NVIDIA.",
      nullptr, 9.8e-4, {} },
    { Tier::CudaFP32, "CUDA FP32", "2007", "GPU", "1000s x FP32", "FP32",
      "Hand-written PTX, JIT-compiled by the NVIDIA driver at startup. No CUDA toolkit needed.",
      nullptr, 1.19e-7, {} },
    { Tier::CudaFP64, "CUDA FP64", "2007", "GPU", "1000s x FP64", "FP64",
      "The PTX kernel in double precision.",
      nullptr, 2.2e-16, {} },
    { Tier::CudaFP16, "CUDA FP16", "2016", "GPU", "2 px / instr (half2)", "FP16",
      "Real half-precision maths: packed half2 FMA, two pixels per instruction. 10-bit mantissa - blocky fast.",
      nullptr, 9.8e-4, {} },
    { Tier::CudaBF16, "CUDA BF16", "2020", "GPU", "2 px / instr (bf16x2)", "BF16",
      "bfloat16: FP32's range with only a 7-bit mantissa. The AI training format, as real packed maths.",
      nullptr, 7.8e-3, {} },
    { Tier::CudaFP8, "CUDA FP8", "2022", "GPU", "emulated E4M3", "FP8 E4M3",
      "FP8 has no scalar maths on NVIDIA GPUs (tensor cores only), so FP32 maths is rounded through the hardware FP8 converter after every step.",
      nullptr, 0.125, {} },
    { Tier::CudaFP6, "CUDA FP6", "2024", "GPU", "emulated E3M2", "FP6 E3M2",
      "Blackwell's 6-bit float, emulated by rounding every step through the hardware FP6 converter.",
      nullptr, 0.25, {} },
    { Tier::CudaFP4, "CUDA FP4", "2024", "GPU", "emulated E2M1", "FP4 E2M1",
      "4-bit float: just 16 values (0, 0.5, 1, 1.5, 2, 3, 4, 6). Emulated through the hardware FP4 converter.",
      nullptr, 0.5, {} },
    { Tier::HipFP32, "HIP FP32", "2016", "GPU", "1000s x FP32", "FP32",
      "AMD's CUDA-style API (ROCm). Kernel compiled at runtime with hipRTC when AMD's HIP runtime is installed.",
      nullptr, 1.19e-7, {} },
    { Tier::HipFP64, "HIP FP64", "2016", "GPU", "1000s x FP64", "FP64",
      "The HIP kernel in double precision.",
      nullptr, 2.2e-16, {} },
    { Tier::NEON, "NEON", "2011", "ARM", "2 x FP64", "FP64",
      "ARM64 Advanced SIMD (NEON): 128-bit vector registers with fused multiply-add (VFMA).",
      SIMD_ARM64_KERNEL(kernel_neon), 2.2e-16, { "NEON" } },
};

const TierInfo& GetTier(Tier t) { return kTiers[(int)t]; }

static_assert(sizeof(kTiers) / sizeof(kTiers[0]) == kTierCount, "tier table out of sync with enum");

GpuApi TierGpuApi(Tier t)
{
    switch (t) {
    case Tier::D3D9FP32:  return GpuApi::D3D9;
    case Tier::D3D10FP32: return GpuApi::D3D10;
    case Tier::D3D11FP32: case Tier::D3D11FP64: return GpuApi::D3D11;
    case Tier::D3D12FP32: case Tier::D3D12FP64: return GpuApi::D3D12;
    case Tier::OpenGLFP32: case Tier::OpenGLFP64: return GpuApi::OpenGL;
    case Tier::OpenCLFP32: case Tier::OpenCLFP64: return GpuApi::OpenCL;
    case Tier::VulkanFP32: case Tier::VulkanFP64: case Tier::VulkanFP16: return GpuApi::Vulkan;
    case Tier::CudaFP32:  case Tier::CudaFP64:  return GpuApi::Cuda;
    case Tier::CudaFP16: case Tier::CudaBF16: case Tier::CudaFP8: case Tier::CudaFP6: case Tier::CudaFP4: return GpuApi::Cuda;
    case Tier::HipFP32:   case Tier::HipFP64:   return GpuApi::Hip;
    default: return GpuApi::None;
    }
}

bool TierIsFp64Gpu(Tier t)
{
    switch (t) {
    case Tier::D3D11FP64: case Tier::D3D12FP64: case Tier::OpenGLFP64: case Tier::OpenCLFP64:
    case Tier::VulkanFP64: case Tier::CudaFP64: case Tier::HipFP64: return true;
    default: return false;
    }
}

int TierGpuPrecision(Tier t)
{
    // Values match GpuPrecision: FP64 0, FP32 1, FP16 2, BF16 3, FP8 4, FP6 5, FP4 6.
    switch (t) {
    case Tier::VulkanFP16: return 2;
    case Tier::CudaFP16: return 2; case Tier::CudaBF16: return 3; case Tier::CudaFP8: return 4;
    case Tier::CudaFP6: return 5;  case Tier::CudaFP4: return 6;
    default: return TierIsFp64Gpu(t) ? 0 : 1;
    }
}

const char* TierFormulaReason(Tier t, int formula)
{
    if ((t == Tier::MMX || t == Tier::AMD3DNow) && formula != kMandelbrot && formula != kJulia)
        return "its hand-written MASM loop only implements z^2 + c (Mandelbrot and Julia)";
    if (t == Tier::Perturb && formula != kMandelbrot)
        return "perturbation reference orbit is implemented for Mandelbrot only";
    return nullptr;
}

const char* TierSmoothReason(Tier t)
{
    if (t == Tier::MMX) return "Q3.12 fixed point cannot hold the large bailout smooth colouring needs";
    if (t == Tier::AMD3DNow) return "its MASM loop returns iteration counts only";
    if (t == Tier::AVX512FP16) return "FP16 returns counts only: the bailout of 256 / log2 precision does not fit half precision";
    if (TierGpuPrecision(t) >= 2 && IsGpuTier(t)) return "the low-precision kernels return counts only: the bailout of 256 does not fit these formats";
    return nullptr;
}

KernelExFn TierKernelEx(Tier t)
{
    switch (t) {
    case Tier::Scalar:   return kernel_scalar_ex;
    case Tier::MMX:      return SIMD_X86_KERNEL(kernel_mmx_ex);
    case Tier::AMD3DNow: return SIMD_X86_KERNEL(kernel_3dnow_ex);
    case Tier::SSE:      return SIMD_X86_KERNEL(kernel_sse_ex);
    case Tier::SSE2:     return SIMD_X86_KERNEL(kernel_sse2_ex);
    case Tier::SSE3:     return SIMD_X86_KERNEL(kernel_sse3_ex);
    case Tier::SSE41:    return SIMD_X86_KERNEL(kernel_sse41_ex);
    case Tier::AVX:      return SIMD_X86_KERNEL(kernel_avx_ex);
    case Tier::FMA4:     return SIMD_X86_KERNEL(kernel_fma4_ex);
    case Tier::AVX2:     return SIMD_X86_KERNEL(kernel_avx2_ex);
    case Tier::AVX512VL: return SIMD_X86_KERNEL(kernel_avx512vl_ex);
    case Tier::AVX512:   return SIMD_X86_KERNEL(kernel_avx512_ex);
    case Tier::AVX512FP16: return SIMD_X86_KERNEL(kernel_avx512_fp16_ex);
    case Tier::AVX10_1:  return SIMD_X86_KERNEL(kernel_avx10_1_ex);
    case Tier::AVX10_2:  return SIMD_X86_KERNEL(kernel_avx10_2_ex);
    case Tier::Perturb:  return kernel_perturb_ex;
    case Tier::NEON:     return SIMD_ARM64_KERNEL(kernel_neon_ex);
    default:             return nullptr;
    }
}

const char* GpuApiName(GpuApi a)
{
    switch (a) {
    case GpuApi::D3D9: return "D3D9";     case GpuApi::D3D10: return "D3D10";   case GpuApi::D3D11: return "D3D11";
    case GpuApi::D3D12: return "D3D12";   case GpuApi::OpenGL: return "OpenGL"; case GpuApi::OpenCL: return "OpenCL";
    case GpuApi::Vulkan: return "Vulkan"; case GpuApi::Cuda: return "CUDA";     case GpuApi::Hip: return "HIP";
    default: return "";
    }
}

bool TierSupported(Tier t, const CpuFeatures& f, const GpuCaps& g)
{
    const GpuApi api = TierGpuApi(t);
    if (api != GpuApi::None) {
        const int i = (int)api;
        const int p = TierGpuPrecision(t);
        if (api == GpuApi::Cuda && p >= 2) return g.ok[i] && g.cudaLowp[p];
        if (t == Tier::VulkanFP16) return g.ok[i] && g.vulkanFP16;
        return g.ok[i] && (!TierIsFp64Gpu(t) || g.fp64[i]);
    }
    switch (t) {
    case Tier::Scalar:    return true;
    case Tier::MMX:       return f.mmx;
    case Tier::AMD3DNow:  return f.amd3dnow && f.mmx;
    case Tier::SSE:       return f.sse;
    case Tier::SSE2:      return f.sse2;
    case Tier::SSE3:      return f.sse3;
    case Tier::SSE41:     return f.sse41;
    case Tier::AVX:       return f.avx;
    case Tier::FMA4:      return f.fma4 && f.avx;
    case Tier::AVX2:      return f.avx2 && f.fma && f.bmi1 && f.bmi2;
    case Tier::AVX512VL:
    case Tier::AVX512:    return f.avx512f && f.avx512cd && f.avx512dq && f.avx512bw && f.avx512vl;
    case Tier::AVX512FP16: return f.osAvx512 && f.avx512f && f.avx512bw && f.avx512fp16;
    case Tier::AVX10_1:   return f.avx10 && f.avx10Version >= 1 && f.avx10_512;
    case Tier::AVX10_2:   return f.avx10 && f.avx10Version >= 2 && f.avx10_512;
    case Tier::Perturb:   return true;
    case Tier::NEON:
#if defined(_M_ARM64) || defined(__aarch64__)
        return f.hasNeon;
#else
        return false;
#endif
    default:              return false;
    }
}
