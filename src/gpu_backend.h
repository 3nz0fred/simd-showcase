#pragma once
#include <cstdint>
#include <string>

// A GPU compute path that produces raw iteration counts (one uint32 per pixel)
// which the app then colours on the CPU thread pool. Used by D3D12 and CUDA;
// asynchronous: Begin() submits, Poll() returns true once results are back.
class ComputeBackend {
public:
    virtual ~ComputeBackend() = default;
    virtual bool Ok() const = 0;
    virtual bool SupportsFp64() const = 0;
    virtual const std::string& DeviceName() const = 0;
    virtual const std::string& Error() const = 0;
    virtual bool Begin(double cx, double cy, double scale, int width, int height, int maxIter, bool fp64) = 0;
    // kernelMs is GPU kernel time only (timestamps/events), not the readback.
    // `counts` stays valid until the next Begin().
    virtual bool Poll(double& kernelMs, const uint32_t*& counts) = 0;
    virtual bool Busy() const = 0;
};

ComputeBackend* CreateD3D12Backend();
ComputeBackend* CreateCudaBackend();
