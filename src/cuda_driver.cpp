#include "cuda_driver.h"
#include "gpu_adapter.h"

const CudaDriver& CudaDriver::Instance()
{
    static const CudaDriver instance;
    return instance;
}

template <class F> bool CudaDriver::LoadRequired(F& fn, const char* name)
{
    fn = reinterpret_cast<F>(GetProcAddress(lib_, name));
    if (!fn) error_ = std::string("nvcuda.dll lacks ") + name;
    return fn != nullptr;
}

template <class F> void CudaDriver::LoadOptional(F& fn, const char* name)
{
    fn = reinterpret_cast<F>(GetProcAddress(lib_, name));
}

CudaDriver::CudaDriver()
{
    // nvcuda.dll is loaded once per process and deliberately kept loaded:
    // NVIDIA's driver owns process-global state/threads that can crash on FreeLibrary.
    lib_ = LoadLibraryW(L"nvcuda.dll");
    if (!lib_) {
        error_ = "No NVIDIA driver (nvcuda.dll not found)";
        return;
    }

    if (!(LoadRequired(api_.cuInit, "cuInit") &&
          LoadRequired(api_.cuDeviceGet, "cuDeviceGet") &&
          LoadRequired(api_.cuDeviceGetName, "cuDeviceGetName") &&
          LoadRequired(api_.cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain") &&
          LoadRequired(api_.cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2") &&
          LoadRequired(api_.cuCtxSetCurrent, "cuCtxSetCurrent") &&
          LoadRequired(api_.cuModuleLoadDataEx, "cuModuleLoadDataEx") &&
          LoadRequired(api_.cuModuleUnload, "cuModuleUnload") &&
          LoadRequired(api_.cuModuleGetFunction, "cuModuleGetFunction") &&
          LoadRequired(api_.cuMemAlloc, "cuMemAlloc_v2") &&
          LoadRequired(api_.cuMemFree, "cuMemFree_v2") &&
          LoadRequired(api_.cuMemAllocHost, "cuMemAllocHost_v2") &&
          LoadRequired(api_.cuMemFreeHost, "cuMemFreeHost") &&
          LoadRequired(api_.cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2") &&
          LoadRequired(api_.cuMemsetD32Async, "cuMemsetD32Async") &&
          LoadRequired(api_.cuStreamCreate, "cuStreamCreate") &&
          LoadRequired(api_.cuStreamDestroy, "cuStreamDestroy_v2") &&
          LoadRequired(api_.cuStreamSynchronize, "cuStreamSynchronize") &&
          LoadRequired(api_.cuEventCreate, "cuEventCreate") &&
          LoadRequired(api_.cuEventDestroy, "cuEventDestroy_v2") &&
          LoadRequired(api_.cuEventRecord, "cuEventRecord") &&
          LoadRequired(api_.cuEventQuery, "cuEventQuery") &&
          LoadRequired(api_.cuEventElapsedTime, "cuEventElapsedTime") &&
          LoadRequired(api_.cuLaunchKernel, "cuLaunchKernel"))) {
        return;
    }

    LoadOptional(api_.cuDriverGetVersion, "cuDriverGetVersion");
    LoadOptional(api_.cuDeviceGetCount, "cuDeviceGetCount");
    LoadOptional(api_.cuDeviceGetLuid, "cuDeviceGetLuid");
    LoadOptional(api_.cuDeviceGetAttribute, "cuDeviceGetAttribute");
    LoadOptional(api_.cuCtxCreate, "cuCtxCreate_v2");
    LoadOptional(api_.cuCtxDestroy, "cuCtxDestroy_v2");
    LoadOptional(api_.cuModuleLoadData, "cuModuleLoadData");
    LoadOptional(api_.cuMemcpyHtoD, "cuMemcpyHtoD_v2");
    LoadOptional(api_.cuMemcpyDtoH, "cuMemcpyDtoH_v2");
    LoadOptional(api_.cuEventSynchronize, "cuEventSynchronize");

    if (api_.cuInit(0) != CUDA_SUCCESS) {
        error_ = "cuInit failed";
        return;
    }
    ok_ = true;
}

bool CudaDriver::PickDevice(CUdevice& outDev, std::string& outName, std::string* outError) const
{
    return PickDeviceForTarget(GpuAdapter::Get(), outDev, outName, outError);
}

bool CudaDriver::PickDeviceForTarget(const GpuAdapterTarget& target, CUdevice& outDev, std::string& outName,
                                     std::string* outError) const
{
    if (!ok_) {
        if (outError) *outError = error_;
        return false;
    }
    if (api_.cuDeviceGet(&outDev, 0) != CUDA_SUCCESS) {
        if (outError) *outError = "No CUDA device";
        return false;
    }
    if (target.valid && api_.cuDeviceGetCount && api_.cuDeviceGetLuid) {
        int count = 0;
        if (api_.cuDeviceGetCount(&count) == CUDA_SUCCESS && count > 0) {
            for (int i = 0; i < count; ++i) {
                CUdevice cand = 0;
                char luid[8] = {};
                unsigned int nodeMask = 0;
                if (api_.cuDeviceGet(&cand, i) == CUDA_SUCCESS &&
                    api_.cuDeviceGetLuid(luid, &nodeMask, cand) == CUDA_SUCCESS &&
                    GpuAdapter::MatchesLuid(reinterpret_cast<const uint8_t*>(luid), target.luid)) {
                    outDev = cand;
                    break;
                }
            }
        }
    }
    char name[128] = {};
    api_.cuDeviceGetName(name, sizeof(name) - 1, outDev);
    outName = name;
    return true;
}
