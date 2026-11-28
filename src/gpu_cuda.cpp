// CUDA backend with no CUDA toolkit dependency: nvcuda.dll ships with every
// NVIDIA driver, so we load it at runtime, hand it hand-written PTX (NVIDIA's
// virtual GPU assembly) and let the driver JIT-compile it for whatever GPU is
// installed. If there's no NVIDIA driver the tier simply reports unsupported.
#include "gpu_backend.h"

#include <windows.h>
#include <cstring>
#include <vector>

namespace {

// One kernel per precision. Threads are 16x16 blocks, one pixel each.
const char* kPtx = R"(
.version 7.0
.target sm_52
.address_size 64

.visible .entry mandel_f32(
    .param .u64 p_out, .param .f32 p_cx, .param .f32 p_cy, .param .f32 p_scale,
    .param .u32 p_width, .param .u32 p_height, .param .u32 p_maxIter)
{
    .reg .pred  %p<4>;
    .reg .b32   %r<12>;
    .reg .f32   %f<16>;
    .reg .b64   %rd<4>;

    ld.param.u64    %rd1, [p_out];
    cvta.to.global.u64 %rd1, %rd1;
    ld.param.f32    %f1, [p_cx];
    ld.param.f32    %f2, [p_cy];
    ld.param.f32    %f3, [p_scale];
    ld.param.u32    %r1, [p_width];
    ld.param.u32    %r2, [p_height];
    ld.param.u32    %r3, [p_maxIter];

    mov.u32         %r4, %ctaid.x;
    mov.u32         %r5, %ntid.x;
    mov.u32         %r6, %tid.x;
    mad.lo.u32      %r7, %r4, %r5, %r6;          // x
    mov.u32         %r4, %ctaid.y;
    mov.u32         %r5, %ntid.y;
    mov.u32         %r6, %tid.y;
    mad.lo.u32      %r8, %r4, %r5, %r6;          // y
    setp.ge.u32     %p1, %r7, %r1;
    setp.ge.u32     %p2, %r8, %r2;
    or.pred         %p1, %p1, %p2;
    @%p1 bra        $F_EXIT;

    cvt.rn.f32.u32  %f4, %r7;
    cvt.rn.f32.u32  %f5, %r1;
    mul.rn.f32      %f5, %f5, 0f3F000000;        // width * 0.5
    sub.rn.f32      %f4, %f4, %f5;
    fma.rn.f32      %f6, %f4, %f3, %f1;          // cr = cx + (x - w/2) * scale
    cvt.rn.f32.u32  %f4, %r8;
    cvt.rn.f32.u32  %f5, %r2;
    mul.rn.f32      %f5, %f5, 0f3F000000;
    sub.rn.f32      %f4, %f5, %f4;               // (h/2 - y)
    fma.rn.f32      %f7, %f4, %f3, %f2;          // ci = cy - (y - h/2) * scale

    mov.f32         %f8, 0f00000000;             // zr
    mov.f32         %f9, 0f00000000;             // zi
    mov.u32         %r9, 0;                      // i
$F_LOOP:
    setp.ge.u32     %p3, %r9, %r3;
    @%p3 bra        $F_DONE;
    mul.rn.f32      %f10, %f8, %f8;              // zr^2
    mul.rn.f32      %f11, %f9, %f9;              // zi^2
    add.rn.f32      %f12, %f10, %f11;
    setp.gt.f32     %p3, %f12, 0f40800000;       // > 4.0
    @%p3 bra        $F_DONE;
    add.rn.f32      %f13, %f8, %f8;              // 2*zr
    fma.rn.f32      %f9, %f13, %f9, %f7;         // zi = 2*zr*zi + ci
    sub.rn.f32      %f14, %f10, %f11;
    add.rn.f32      %f8, %f14, %f6;              // zr = zr^2 - zi^2 + cr
    add.u32         %r9, %r9, 1;
    bra             $F_LOOP;
$F_DONE:
    mad.lo.u32      %r10, %r8, %r1, %r7;         // y * width + x
    mul.wide.u32    %rd2, %r10, 4;
    add.s64         %rd3, %rd1, %rd2;
    st.global.u32   [%rd3], %r9;
$F_EXIT:
    ret;
}

.visible .entry mandel_f64(
    .param .u64 p_out, .param .f64 p_cx, .param .f64 p_cy, .param .f64 p_scale,
    .param .u32 p_width, .param .u32 p_height, .param .u32 p_maxIter)
{
    .reg .pred  %p<4>;
    .reg .b32   %r<12>;
    .reg .f64   %fd<16>;
    .reg .b64   %rd<4>;

    ld.param.u64    %rd1, [p_out];
    cvta.to.global.u64 %rd1, %rd1;
    ld.param.f64    %fd1, [p_cx];
    ld.param.f64    %fd2, [p_cy];
    ld.param.f64    %fd3, [p_scale];
    ld.param.u32    %r1, [p_width];
    ld.param.u32    %r2, [p_height];
    ld.param.u32    %r3, [p_maxIter];

    mov.u32         %r4, %ctaid.x;
    mov.u32         %r5, %ntid.x;
    mov.u32         %r6, %tid.x;
    mad.lo.u32      %r7, %r4, %r5, %r6;
    mov.u32         %r4, %ctaid.y;
    mov.u32         %r5, %ntid.y;
    mov.u32         %r6, %tid.y;
    mad.lo.u32      %r8, %r4, %r5, %r6;
    setp.ge.u32     %p1, %r7, %r1;
    setp.ge.u32     %p2, %r8, %r2;
    or.pred         %p1, %p1, %p2;
    @%p1 bra        $D_EXIT;

    cvt.rn.f64.u32  %fd4, %r7;
    cvt.rn.f64.u32  %fd5, %r1;
    mul.rn.f64      %fd5, %fd5, 0d3FE0000000000000;
    sub.rn.f64      %fd4, %fd4, %fd5;
    fma.rn.f64      %fd6, %fd4, %fd3, %fd1;
    cvt.rn.f64.u32  %fd4, %r8;
    cvt.rn.f64.u32  %fd5, %r2;
    mul.rn.f64      %fd5, %fd5, 0d3FE0000000000000;
    sub.rn.f64      %fd4, %fd5, %fd4;
    fma.rn.f64      %fd7, %fd4, %fd3, %fd2;

    mov.f64         %fd8, 0d0000000000000000;
    mov.f64         %fd9, 0d0000000000000000;
    mov.u32         %r9, 0;
$D_LOOP:
    setp.ge.u32     %p3, %r9, %r3;
    @%p3 bra        $D_DONE;
    mul.rn.f64      %fd10, %fd8, %fd8;
    mul.rn.f64      %fd11, %fd9, %fd9;
    add.rn.f64      %fd12, %fd10, %fd11;
    setp.gt.f64     %p3, %fd12, 0d4010000000000000;
    @%p3 bra        $D_DONE;
    add.rn.f64      %fd13, %fd8, %fd8;
    fma.rn.f64      %fd9, %fd13, %fd9, %fd7;
    sub.rn.f64      %fd14, %fd10, %fd11;
    add.rn.f64      %fd8, %fd14, %fd6;
    add.u32         %r9, %r9, 1;
    bra             $D_LOOP;
$D_DONE:
    mad.lo.u32      %r10, %r8, %r1, %r7;
    mul.wide.u32    %rd2, %r10, 4;
    add.s64         %rd3, %rd1, %rd2;
    st.global.u32   [%rd3], %r9;
$D_EXIT:
    ret;
}
)";

// Minimal slice of the CUDA driver API, resolved from nvcuda.dll at runtime.
using CUresult = int;
using CUdevice = int;
using CUdeviceptr = unsigned long long;
struct CUctx_st; struct CUmod_st; struct CUfunc_st; struct CUstream_st; struct CUevent_st;
using CUcontext = CUctx_st*; using CUmodule = CUmod_st*; using CUfunction = CUfunc_st*;
using CUstream = CUstream_st*; using CUevent = CUevent_st*;
constexpr CUresult CUDA_SUCCESS = 0;
constexpr int CU_JIT_ERROR_LOG_BUFFER = 5, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6;

struct CudaApi {
    CUresult (__stdcall* cuInit)(unsigned);
    CUresult (__stdcall* cuDeviceGet)(CUdevice*, int);
    CUresult (__stdcall* cuDeviceGetName)(char*, int, CUdevice);
    CUresult (__stdcall* cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice);
    CUresult (__stdcall* cuDevicePrimaryCtxRelease)(CUdevice);
    CUresult (__stdcall* cuCtxSetCurrent)(CUcontext);
    CUresult (__stdcall* cuModuleLoadDataEx)(CUmodule*, const void*, unsigned, int*, void**);
    CUresult (__stdcall* cuModuleUnload)(CUmodule);
    CUresult (__stdcall* cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
    CUresult (__stdcall* cuMemAlloc)(CUdeviceptr*, size_t);
    CUresult (__stdcall* cuMemFree)(CUdeviceptr);
    CUresult (__stdcall* cuMemAllocHost)(void**, size_t);
    CUresult (__stdcall* cuMemFreeHost)(void*);
    CUresult (__stdcall* cuMemcpyDtoHAsync)(void*, CUdeviceptr, size_t, CUstream);
    CUresult (__stdcall* cuStreamCreate)(CUstream*, unsigned);
    CUresult (__stdcall* cuStreamDestroy)(CUstream);
    CUresult (__stdcall* cuStreamSynchronize)(CUstream);
    CUresult (__stdcall* cuEventCreate)(CUevent*, unsigned);
    CUresult (__stdcall* cuEventDestroy)(CUevent);
    CUresult (__stdcall* cuEventRecord)(CUevent, CUstream);
    CUresult (__stdcall* cuEventQuery)(CUevent);
    CUresult (__stdcall* cuEventElapsedTime)(float*, CUevent, CUevent);
    CUresult (__stdcall* cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                         unsigned, CUstream, void**, void**);
};

class CudaBackend final : public ComputeBackend {
public:
    CudaBackend() { ok_ = Init(); }
    ~CudaBackend() override
    {
        if (!lib_) return;
        if (ctx_) {
            api_.cuCtxSetCurrent(ctx_);
            if (stream_) api_.cuStreamSynchronize(stream_);
            if (dOut_) api_.cuMemFree(dOut_);
            if (hOut_) api_.cuMemFreeHost(hOut_);
            for (CUevent e : { evStart_, evStop_, evDone_ }) if (e) api_.cuEventDestroy(e);
            if (stream_) api_.cuStreamDestroy(stream_);
            if (module_) api_.cuModuleUnload(module_);
            api_.cuDevicePrimaryCtxRelease(dev_);
        }
        FreeLibrary(lib_);
    }

    bool Ok() const override { return ok_; }
    bool SupportsFp64() const override { return ok_; }
    const std::string& DeviceName() const override { return name_; }
    const std::string& Error() const override { return error_; }
    bool Busy() const override { return busy_; }

    bool Begin(double cx, double cy, double scale, int w, int h, int maxIter, bool fp64) override
    {
        if (!ok_ || busy_) return false;
        api_.cuCtxSetCurrent(ctx_);
        const size_t bytes = (size_t)w * h * 4;
        if (bytes > capacity_) {
            if (dOut_) api_.cuMemFree(dOut_);
            if (hOut_) api_.cuMemFreeHost(hOut_);
            dOut_ = 0; hOut_ = nullptr; capacity_ = 0;
            if (api_.cuMemAlloc(&dOut_, bytes) != CUDA_SUCCESS || api_.cuMemAllocHost(&hOut_, bytes) != CUDA_SUCCESS) {
                error_ = "CUDA allocation failed";
                return false;
            }
            capacity_ = bytes;
        }
        unsigned uw = w, uh = h, ui = maxIter;
        float fx = (float)cx, fy = (float)cy, fs = (float)scale;
        void* argsF[] = { &dOut_, &fx, &fy, &fs, &uw, &uh, &ui };
        void* argsD[] = { &dOut_, &cx, &cy, &scale, &uw, &uh, &ui };
        api_.cuEventRecord(evStart_, stream_);
        const CUresult r = api_.cuLaunchKernel(fp64 ? fnD_ : fnF_, (w + 15) / 16, (h + 15) / 16, 1, 16, 16, 1, 0, stream_,
                                               fp64 ? argsD : argsF, nullptr);
        if (r != CUDA_SUCCESS) { error_ = "cuLaunchKernel failed (" + std::to_string(r) + ")"; return false; }
        api_.cuEventRecord(evStop_, stream_);
        api_.cuMemcpyDtoHAsync(hOut_, dOut_, bytes, stream_);
        api_.cuEventRecord(evDone_, stream_);
        busy_ = true;
        return true;
    }

    bool Poll(double& kernelMs, const uint32_t*& counts) override
    {
        if (!busy_) return false;
        api_.cuCtxSetCurrent(ctx_);
        if (api_.cuEventQuery(evDone_) != CUDA_SUCCESS) return false;
        busy_ = false;
        float ms = 0;
        api_.cuEventElapsedTime(&ms, evStart_, evStop_);
        kernelMs = ms;
        counts = (const uint32_t*)hOut_;
        return true;
    }

private:
    template <class F> bool Load(F& fn, const char* name)
    {
        fn = reinterpret_cast<F>(GetProcAddress(lib_, name));
        if (!fn) error_ = std::string("nvcuda.dll lacks ") + name;
        return fn != nullptr;
    }

    bool Init()
    {
        lib_ = LoadLibraryW(L"nvcuda.dll");
        if (!lib_) { error_ = "No NVIDIA driver (nvcuda.dll not found)"; return false; }
        if (!(Load(api_.cuInit, "cuInit") && Load(api_.cuDeviceGet, "cuDeviceGet") &&
              Load(api_.cuDeviceGetName, "cuDeviceGetName") &&
              Load(api_.cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain") &&
              Load(api_.cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2") &&
              Load(api_.cuCtxSetCurrent, "cuCtxSetCurrent") &&
              Load(api_.cuModuleLoadDataEx, "cuModuleLoadDataEx") && Load(api_.cuModuleUnload, "cuModuleUnload") &&
              Load(api_.cuModuleGetFunction, "cuModuleGetFunction") &&
              Load(api_.cuMemAlloc, "cuMemAlloc_v2") && Load(api_.cuMemFree, "cuMemFree_v2") &&
              Load(api_.cuMemAllocHost, "cuMemAllocHost_v2") && Load(api_.cuMemFreeHost, "cuMemFreeHost") &&
              Load(api_.cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2") &&
              Load(api_.cuStreamCreate, "cuStreamCreate") && Load(api_.cuStreamDestroy, "cuStreamDestroy_v2") &&
              Load(api_.cuStreamSynchronize, "cuStreamSynchronize") &&
              Load(api_.cuEventCreate, "cuEventCreate") && Load(api_.cuEventDestroy, "cuEventDestroy_v2") &&
              Load(api_.cuEventRecord, "cuEventRecord") && Load(api_.cuEventQuery, "cuEventQuery") &&
              Load(api_.cuEventElapsedTime, "cuEventElapsedTime") && Load(api_.cuLaunchKernel, "cuLaunchKernel")))
            return false;

        if (api_.cuInit(0) != CUDA_SUCCESS) { error_ = "cuInit failed"; return false; }
        if (api_.cuDeviceGet(&dev_, 0) != CUDA_SUCCESS) { error_ = "No CUDA device"; return false; }
        char name[128] = {};
        api_.cuDeviceGetName(name, sizeof(name) - 1, dev_);
        name_ = name;
        if (api_.cuDevicePrimaryCtxRetain(&ctx_, dev_) != CUDA_SUCCESS) { error_ = "No CUDA context"; ctx_ = nullptr; return false; }
        api_.cuCtxSetCurrent(ctx_);

        char log[4096] = {};
        int opts[] = { CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES };
        void* vals[] = { log, (void*)(uintptr_t)sizeof(log) };
        if (api_.cuModuleLoadDataEx(&module_, kPtx, 2, opts, vals) != CUDA_SUCCESS) {
            error_ = std::string("PTX JIT failed: ") + log;
            OutputDebugStringA(error_.c_str());
            return false;
        }
        if (api_.cuModuleGetFunction(&fnF_, module_, "mandel_f32") != CUDA_SUCCESS ||
            api_.cuModuleGetFunction(&fnD_, module_, "mandel_f64") != CUDA_SUCCESS) { error_ = "Kernel not found"; return false; }
        api_.cuStreamCreate(&stream_, 0);
        api_.cuEventCreate(&evStart_, 0);
        api_.cuEventCreate(&evStop_, 0);
        api_.cuEventCreate(&evDone_, 0);
        return stream_ && evStart_ && evStop_ && evDone_;
    }

    HMODULE lib_ = nullptr;
    CudaApi api_ = {};
    bool ok_ = false, busy_ = false;
    std::string name_, error_;
    CUdevice dev_ = 0;
    CUcontext ctx_ = nullptr;
    CUmodule module_ = nullptr;
    CUfunction fnF_ = nullptr, fnD_ = nullptr;
    CUstream stream_ = nullptr;
    CUevent evStart_ = nullptr, evStop_ = nullptr, evDone_ = nullptr;
    CUdeviceptr dOut_ = 0;
    void* hOut_ = nullptr;
    size_t capacity_ = 0;
};

} // namespace

ComputeBackend* CreateCudaBackend() { return new CudaBackend(); }
