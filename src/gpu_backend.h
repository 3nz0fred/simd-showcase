#pragma once
#include <cstdint>
#include <string>

#include "kernels/kernels.h"

// A GPU compute path that produces raw iteration counts (one uint32 per pixel)
// which the app then colours on the CPU thread pool. Used by D3D12 and CUDA;
// asynchronous: Begin() submits, Poll() returns true once results are back.
// Arithmetic precision for a fractal kernel. FP16/BF16 are real packed
// half-precision maths; FP8 (E4M3), FP6 (E3M2) and FP4 (E2M1) have no
// scalar arithmetic on NVIDIA GPUs, so those kernels compute in FP32 and round
// every intermediate through the hardware format converters (emulation).
// All low-precision kernels test escape with setp.gtu, so a NaN magnitude counts
// as escaped (the pixel stops iterating) rather than running to maxIter.
// Poll() contract: returns false while the job is running; returns true with a
// valid `counts` on success, or true with counts == nullptr if the job failed
// (Error() then describes why and Busy() is false) - callers must check for null.
enum class GpuPrecision { FP64, FP32, FP16, BF16, FP8, FP6, FP4, Count };
constexpr int kGpuPrecisionCount = (int)GpuPrecision::Count;

class ComputeBackend {
public:
    virtual ~ComputeBackend() = default;
    // Low-precision support (only the CUDA backend implements the extra formats).
    virtual bool SupportsPrecision(GpuPrecision p) const { return p == GpuPrecision::FP32 || (p == GpuPrecision::FP64 && SupportsFp64()); }
    virtual bool BeginPrecision(double cx, double cy, double scale, int width, int height, int maxIter, GpuPrecision p)
    {
        if (p == GpuPrecision::FP32 || p == GpuPrecision::FP64) return Begin(cx, cy, scale, width, height, maxIter, p == GpuPrecision::FP64);
        return false;
    }
    // Other formulas, Julia and smooth colouring. Results are count | (fraction << 16). The plain
    // Mandelbrot goes through the kernels above, unchanged.
    virtual bool SupportsVariant(const FractalVariant& v, GpuPrecision p) const
    {
        return IsPlain(v) && SupportsPrecision(p);
    }
    virtual bool BeginVariant(const FractalVariant& v, double cx, double cy, double scale, int width, int height, int maxIter, GpuPrecision p)
    {
        return IsPlain(v) && BeginPrecision(cx, cy, scale, width, height, maxIter, p);
    }
    virtual bool Ok() const = 0;
    virtual bool SupportsFp64() const = 0;
    virtual const std::string& DeviceName() const = 0;
    virtual const std::string& Error() const = 0;
    virtual bool Begin(double cx, double cy, double scale, int width, int height, int maxIter, bool fp64) = 0;
    // kernelMs is GPU kernel time only (timestamps/events), not the readback.
    // `counts` stays valid until the next Begin().
    // True if the most recent completed job used host elapsed time instead of a GPU query.
    virtual bool LastTimingIsHost() const { return false; }
    virtual bool Poll(double& kernelMs, const uint32_t*& counts) = 0;
    virtual bool Busy() const = 0;
};

// A backend that reports why it can't run (missing driver, no device, ...).
class UnavailableBackend final : public ComputeBackend {
public:
    explicit UnavailableBackend(std::string why) : error_(std::move(why)) {}
    bool Ok() const override { return false; }
    bool SupportsFp64() const override { return false; }
    const std::string& DeviceName() const override { return name_; }
    const std::string& Error() const override { return error_; }
    bool Begin(double, double, double, int, int, int, bool) override { return false; }
    bool Poll(double&, const uint32_t*&) override { return false; }
    bool Busy() const override { return false; }
private:
    std::string name_, error_;
};

// Factories. Each returns a backend whose Ok() is false (with Error() set) when
// the API, driver or device isn't available - they never throw or crash.
ComputeBackend* CreateD3D9Backend();    // gpu_d3d9.cpp   - ps_3_0 pixel shader, FP32 only
ComputeBackend* CreateD3D10Backend();   // gpu_d3d10.cpp  - ps_4_0 pixel shader, FP32 only
ComputeBackend* CreateD3D12Backend();   // gpu_d3d12.cpp
ComputeBackend* CreateOpenGLBackend();  // gpu_opengl.cpp - GL 4.3 compute shader
ComputeBackend* CreateOpenCLBackend();  // gpu_opencl.cpp
ComputeBackend* CreateVulkanBackend();  // gpu_vulkan.cpp - hand-assembled SPIR-V
ComputeBackend* CreateCudaBackend();    // gpu_cuda.cpp   - hand-written PTX
ComputeBackend* CreateHipBackend();     // gpu_hip.cpp    - AMD HIP + hipRTC

// Kernel contract every backend must match (see the PTX in gpu_cuda.cpp):
//   cr = cx + (x - width/2) * scale;  ci = cy - (y - height/2) * scale
//   z = 0; for i < maxIter: if (zr^2 + zi^2 > 4) break; zi = 2 zr zi + ci; zr = zr^2 - zi^2 + cr
//   counts[y * width + x] = i
// fp64 = false must use FP32 for everything (including the coordinates).
