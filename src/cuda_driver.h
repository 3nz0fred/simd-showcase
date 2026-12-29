#pragma once
// Runtime dynamic loader for NVIDIA's CUDA Driver API (nvcuda.dll) with
// zero compile-time CUDA SDK dependency. Provides a thread-safe process-wide
// singleton and DXGI LUID device selection.
#include <windows.h>
#include <cstddef>
#include <string>

struct GpuAdapterTarget;

using CUresult = int;
using CUdevice = int;
using CUdeviceptr = unsigned long long;
struct CUctx_st;
struct CUmod_st;
struct CUfunc_st;
struct CUstream_st;
struct CUevent_st;
using CUcontext = CUctx_st*;
using CUmodule = CUmod_st*;
using CUfunction = CUfunc_st*;
using CUstream = CUstream_st*;
using CUevent = CUevent_st*;

inline constexpr CUresult CUDA_SUCCESS = 0;
inline constexpr CUresult kCudaErrorNotReady = 600;   // CUDA_ERROR_NOT_READY
inline constexpr int CU_JIT_ERROR_LOG_BUFFER = 5;
inline constexpr int CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6;

struct CudaApi {
    CUresult (__stdcall* cuInit)(unsigned) = nullptr;
    CUresult (__stdcall* cuDriverGetVersion)(int*) = nullptr;
    CUresult (__stdcall* cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (__stdcall* cuDeviceGetCount)(int*) = nullptr;
    CUresult (__stdcall* cuDeviceGetLuid)(char*, unsigned int*, CUdevice) = nullptr;
    CUresult (__stdcall* cuDeviceGetName)(char*, int, CUdevice) = nullptr;
    CUresult (__stdcall* cuDeviceGetAttribute)(int*, int, CUdevice) = nullptr;
    CUresult (__stdcall* cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice) = nullptr;
    CUresult (__stdcall* cuDevicePrimaryCtxRelease)(CUdevice) = nullptr;
    CUresult (__stdcall* cuCtxCreate)(CUcontext*, unsigned, CUdevice) = nullptr;
    CUresult (__stdcall* cuCtxDestroy)(CUcontext) = nullptr;
    CUresult (__stdcall* cuCtxSetCurrent)(CUcontext) = nullptr;
    CUresult (__stdcall* cuModuleLoadData)(CUmodule*, const void*) = nullptr;
    CUresult (__stdcall* cuModuleLoadDataEx)(CUmodule*, const void*, unsigned, int*, void**) = nullptr;
    CUresult (__stdcall* cuModuleUnload)(CUmodule) = nullptr;
    CUresult (__stdcall* cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (__stdcall* cuMemAlloc)(CUdeviceptr*, size_t) = nullptr;
    CUresult (__stdcall* cuMemFree)(CUdeviceptr) = nullptr;
    CUresult (__stdcall* cuMemAllocHost)(void**, size_t) = nullptr;
    CUresult (__stdcall* cuMemFreeHost)(void*) = nullptr;
    CUresult (__stdcall* cuMemcpyHtoD)(CUdeviceptr, const void*, size_t) = nullptr;
    CUresult (__stdcall* cuMemcpyDtoH)(void*, CUdeviceptr, size_t) = nullptr;
    CUresult (__stdcall* cuMemcpyDtoHAsync)(void*, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (__stdcall* cuMemsetD32Async)(CUdeviceptr, unsigned, size_t, CUstream) = nullptr;
    CUresult (__stdcall* cuStreamCreate)(CUstream*, unsigned) = nullptr;
    CUresult (__stdcall* cuStreamDestroy)(CUstream) = nullptr;
    CUresult (__stdcall* cuStreamSynchronize)(CUstream) = nullptr;
    CUresult (__stdcall* cuEventCreate)(CUevent*, unsigned) = nullptr;
    CUresult (__stdcall* cuEventDestroy)(CUevent) = nullptr;
    CUresult (__stdcall* cuEventRecord)(CUevent, CUstream) = nullptr;
    CUresult (__stdcall* cuEventSynchronize)(CUevent) = nullptr;
    CUresult (__stdcall* cuEventQuery)(CUevent) = nullptr;
    CUresult (__stdcall* cuEventElapsedTime)(float*, CUevent, CUevent) = nullptr;
    CUresult (__stdcall* cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                         unsigned, CUstream, void**, void**) = nullptr;
};

class CudaDriver {
public:
    static const CudaDriver& Instance();

    CudaDriver(const CudaDriver&) = delete;
    CudaDriver& operator=(const CudaDriver&) = delete;
    CudaDriver(CudaDriver&&) = delete;
    CudaDriver& operator=(CudaDriver&&) = delete;

    bool Ok() const { return ok_; }
    HMODULE Module() const { return lib_; }
    const std::string& Error() const { return error_; }
    const CudaApi& Api() const { return api_; }

    // Selects the CUDA device matching the active DXGI adapter target (or device 0
    // if LUID matching is unavailable) and returns its name.
    bool PickDevice(CUdevice& outDev, std::string& outName, std::string* outError = nullptr) const;
    bool PickDeviceForTarget(const GpuAdapterTarget& target, CUdevice& outDev, std::string& outName,
                             std::string* outError = nullptr) const;

private:
    CudaDriver();
    ~CudaDriver() = default;

    template <class F> bool LoadRequired(F& fn, const char* name);
    template <class F> void LoadOptional(F& fn, const char* name);

    HMODULE lib_ = nullptr;
    CudaApi api_ = {};
    bool ok_ = false;
    std::string error_;
};
