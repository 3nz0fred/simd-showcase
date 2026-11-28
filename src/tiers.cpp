#include "tiers.h"

static const TierInfo kTiers[kTierCount] = {
    { Tier::Scalar,  "Scalar",  "2003", "Intel + AMD", "1 x FP64",  "FP64",
      "One pixel at a time. The baseline everything else is measured against.",
      kernel_scalar, 1e-16, {} },
    { Tier::MMX,     "MMX",     "1997", "Intel + AMD", "4 x INT16 (2 px)", "Q3.12 fixed",
      "64-bit integer SIMD, hand-written MASM. Fixed point only - watch it go blocky when you zoom.",
      kernel_mmx, 1.0 / 4096.0, { "MMX" } },
    { Tier::AMD3DNow, "3DNow!", "1998", "AMD", "2 x FP32", "FP32",
      "AMD's first floating point SIMD. Removed after the Phenom II era; no kernel (nothing you own can run it).",
      nullptr, 1e-7, { "3DNow!" } },
    { Tier::SSE,     "SSE",     "1999", "Intel + AMD", "4 x FP32",  "FP32",
      "128-bit XMM registers, single precision only. Counters kept in float lanes.",
      kernel_sse, 1.2e-7, { "SSE" } },
    { Tier::SSE2,    "SSE2",    "2000", "Intel + AMD", "2 x FP64",  "FP64",
      "Double precision and integer SIMD in XMM. The x86-64 baseline.",
      kernel_sse2, 1e-16, { "SSE2" } },
    { Tier::AVX,     "AVX",     "2011", "Intel + AMD", "4 x FP64",  "FP64",
      "256-bit YMM, VEX encoding. No FMA and no 256-bit integers yet.",
      kernel_avx, 1e-16, { "AVX" } },
    { Tier::AVX2,    "AVX2",    "2013", "Intel + AMD", "4 x FP64 + FMA", "FP64",
      "Fused multiply-add and 256-bit integer ops.",
      kernel_avx2, 1e-16, { "AVX2", "FMA3" } },
    { Tier::AVX512,  "AVX-512", "2016", "Intel + AMD", "8 x FP64",  "FP64",
      "512-bit ZMM, 32 registers, opmask registers for per-lane escape.",
      kernel_avx512, 1e-16, { "512F", "512DQ", "512BW", "512VL" } },
    { Tier::AVX10_1, "AVX10.1", "2024", "Intel", "8 x FP64",  "FP64",
      "Converged AVX-512 with version-based CPUID enumeration.",
      kernel_avx10_1, 1e-16, { "AVX10", "AVX10/512" } },
    { Tier::AVX10_2, "AVX10.2", "2026", "Intel", "8 x FP64",  "FP64",
      "Adds saturating converts, minmax and more. Uses VCVTTPD2QQS for counters.",
      kernel_avx10_2, 1e-16, { "AVX10", "AVX10/512" } },
    { Tier::GpuFP32, "GPU FP32", "now",  "GPU", "1000s x FP32", "FP32",
      "D3D11 compute shader, one GPU thread per pixel, single precision.",
      nullptr, 1.2e-7, {} },
    { Tier::GpuFP64, "GPU FP64", "now",  "GPU", "1000s x FP64", "FP64",
      "Same shader in double precision. Consumer GPUs run FP64 at a fraction of FP32 speed.",
      nullptr, 1e-16, {} },
};

const TierInfo& GetTier(Tier t) { return kTiers[(int)t]; }

bool TierSupported(Tier t, const CpuFeatures& f, bool gpu, bool gpuDoubles)
{
    switch (t) {
    case Tier::Scalar:   return true;
    case Tier::MMX:      return f.mmx;
    case Tier::AMD3DNow: return false;   // no kernel: detection shown on the feature wall
    case Tier::SSE:      return f.sse;
    case Tier::SSE2:     return f.sse2;
    case Tier::AVX:      return f.avx;
    case Tier::AVX2:     return f.avx2 && f.fma;
    case Tier::AVX512:   return f.avx512f && f.avx512cd && f.avx512dq && f.avx512bw && f.avx512vl;
    case Tier::AVX10_1:  return f.avx10 && f.avx10Version >= 1 && f.avx10_512;
    case Tier::AVX10_2:  return f.avx10 && f.avx10Version >= 2;
    case Tier::GpuFP32:  return gpu;
    case Tier::GpuFP64:  return gpu && gpuDoubles;
    default:             return false;
    }
}
