// OpenCL backend with no SDK dependency: OpenCL.dll ships with GPU drivers, so
// we load it at runtime, declare the tiny slice of the API we need ourselves
// and compile the kernels from source with the driver's own compiler.
#include "gpu_backend.h"
#include "gpu_adapter.h"
#include "shader_cache.h"
#include "fractal_shader.h"

#include <windows.h>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

const char* kSrcF32 = R"CL(
#pragma OPENCL FP_CONTRACT OFF
__kernel void mandel_f32(__global uint* out, float cx, float cy, float scale,
                         uint width, uint height, uint maxIter)
{
    uint x = (uint)get_global_id(0), y = (uint)get_global_id(1);
    if (x >= width || y >= height) return;
    float cr = fma((float)x - (float)width * 0.5f, scale, cx);
    float ci = fma((float)height * 0.5f - (float)y, scale, cy);
    float zr = 0.0f, zi = 0.0f;
    uint i = 0;
    for (; i < maxIter; ++i) {
        float zr2 = zr * zr, zi2 = zi * zi;
        if (zr2 + zi2 > 4.0f) break;
        zi = fma(zr + zr, zi, ci);
        zr = (zr2 - zi2) + cr;
    }
    out[y * width + x] = i;
}
)CL";

const char* kSrcF64 = R"CL(
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF
__kernel void mandel_f64(__global uint* out, double cx, double cy, double scale,
                         uint width, uint height, uint maxIter)
{
    uint x = (uint)get_global_id(0), y = (uint)get_global_id(1);
    if (x >= width || y >= height) return;
    double cr = fma((double)x - (double)width * 0.5, scale, cx);
    double ci = fma((double)height * 0.5 - (double)y, scale, cy);
    double zr = 0.0, zi = 0.0;
    uint i = 0;
    for (; i < maxIter; ++i) {
        double zr2 = zr * zr, zi2 = zi * zi;
        if (zr2 + zi2 > 4.0) break;
        zi = fma(zr + zr, zi, ci);
        zr = (zr2 - zi2) + cr;
    }
    out[y * width + x] = i;
}
)CL";

// Kernel "fractal" for the other formulas (results: count | fraction << 16).
std::string VariantSource(const FractalVariant& v, bool fp64)
{
    const std::string real = fp64 ? "double" : "float";
    return std::string(fp64 ? "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n" : "") +
           "#pragma OPENCL FP_CONTRACT OFF\n#define TOF(x) ((float)(x))\n#define TOU(x) ((uint)(x))\n"
           "__kernel void fractal(__global uint* out, " + real + " cx, " + real + " cy, " + real + " scale,\n"
           "                      uint width, uint height, uint maxIter, " + real + " jx, " + real + " jy)\n{\n"
           "uint x = (uint)get_global_id(0), y = (uint)get_global_id(1);\n"
           "if (x >= width || y >= height) return;\n" +
           real + " px = fma((" + real + ")x - (" + real + ")width / 2, scale, cx);\n" +
           real + " py = fma((" + real + ")height / 2 - (" + real + ")y, scale, cy);\n" +
           FractalLoopSrc(v.formula, v.smooth != 0, real) + "out[y * width + x] = v;\n}\n";
}

// Minimal OpenCL declarations.
using cl_int = int; using cl_uint = unsigned; using cl_ulong = unsigned long long;
using cl_bool = cl_uint; using cl_bitfield = cl_ulong;
using cl_platform_id = struct _cl_platform_id*; using cl_device_id = struct _cl_device_id*;
using cl_context = struct _cl_context*; using cl_command_queue = struct _cl_command_queue*;
using cl_mem = struct _cl_mem*; using cl_program = struct _cl_program*;
using cl_kernel = struct _cl_kernel*; using cl_event = struct _cl_event*;
constexpr cl_int CL_SUCCESS = 0;
constexpr cl_uint CL_DEVICE_TYPE_GPU = 1 << 2;
constexpr cl_uint CL_DEVICE_VENDOR_ID = 0x1001;
constexpr cl_uint CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002, CL_DEVICE_MAX_WORK_GROUP_SIZE = 0x1004;
constexpr cl_uint CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F;
constexpr cl_uint CL_DEVICE_NAME = 0x102B, CL_DEVICE_EXTENSIONS = 0x1030, CL_DEVICE_HOST_UNIFIED_MEMORY = 0x1035;
constexpr intptr_t CL_CONTEXT_PLATFORM = 0x1084;
constexpr cl_uint CL_PROGRAM_BUILD_LOG = 0x1183;
constexpr cl_uint CL_KERNEL_WORK_GROUP_SIZE = 0x11B0;
constexpr cl_uint CL_QUEUE_PROFILING_ENABLE = 1 << 1;
constexpr cl_uint CL_MEM_WRITE_ONLY = 1 << 1;
constexpr cl_uint CL_EVENT_COMMAND_EXECUTION_STATUS = 0x11D3;
constexpr cl_int CL_COMPLETE = 0;
constexpr cl_uint CL_PROFILING_COMMAND_START = 0x1282, CL_PROFILING_COMMAND_END = 0x1283;

HMODULE LoadOpenClOnce()
{
    static HMODULE h = LoadLibraryW(L"OpenCL.dll");
    return h;
}

#define CLAPI __stdcall
struct ClApi {
    cl_int (CLAPI* clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*);
    cl_int (CLAPI* clGetDeviceIDs)(cl_platform_id, cl_bitfield, cl_uint, cl_device_id*, cl_uint*);
    cl_int (CLAPI* clGetDeviceInfo)(cl_device_id, cl_uint, size_t, void*, size_t*);
    cl_context (CLAPI* clCreateContext)(const void*, cl_uint, const cl_device_id*, void*, void*, cl_int*);
    cl_int (CLAPI* clReleaseContext)(cl_context);
    cl_command_queue (CLAPI* clCreateCommandQueue)(cl_context, cl_device_id, cl_bitfield, cl_int*);
    cl_int (CLAPI* clReleaseCommandQueue)(cl_command_queue);
    cl_program (CLAPI* clCreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
    cl_int (CLAPI* clBuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*);
    cl_program (CLAPI* clCreateProgramWithBinary)(cl_context, cl_uint, const cl_device_id*, const size_t*, const unsigned char**, cl_int*, cl_int*);
    cl_int (CLAPI* clGetProgramInfo)(cl_program, cl_uint, size_t, void*, size_t*);
    cl_int (CLAPI* clGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*);
    cl_int (CLAPI* clReleaseProgram)(cl_program);
    cl_kernel (CLAPI* clCreateKernel)(cl_program, const char*, cl_int*);
    cl_int (CLAPI* clReleaseKernel)(cl_kernel);
    cl_int (CLAPI* clSetKernelArg)(cl_kernel, cl_uint, size_t, const void*);
    cl_int (CLAPI* clGetKernelWorkGroupInfo)(cl_kernel, cl_device_id, cl_uint, size_t, void*, size_t*);
    cl_mem (CLAPI* clCreateBuffer)(cl_context, cl_bitfield, size_t, void*, cl_int*);
    cl_int (CLAPI* clReleaseMemObject)(cl_mem);
    cl_int (CLAPI* clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*,
                                           const size_t*, cl_uint, const cl_event*, cl_event*);
    cl_int (CLAPI* clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void*, cl_uint,
                                        const cl_event*, cl_event*);
    cl_int (CLAPI* clFlush)(cl_command_queue);
    cl_int (CLAPI* clFinish)(cl_command_queue);
    cl_int (CLAPI* clGetEventInfo)(cl_event, cl_uint, size_t, void*, size_t*);
    cl_int (CLAPI* clGetEventProfilingInfo)(cl_event, cl_uint, size_t, void*, size_t*);
    cl_int (CLAPI* clReleaseEvent)(cl_event);
};

class OpenCLBackend final : public ComputeBackend {
public:
    OpenCLBackend() { ok_ = Init(); }
    ~OpenCLBackend() override
    {
        if (!lib_) return;
        if (queue_) api_.clFinish(queue_);
        ReleaseEvents();
        if (kF_) api_.clReleaseKernel(kF_);
        if (kD_) api_.clReleaseKernel(kD_);
        if (progF_) api_.clReleaseProgram(progF_);
        if (progD_) api_.clReleaseProgram(progD_);
        for (auto& [key, vk] : variants_) {
            if (vk.kernel) api_.clReleaseKernel(vk.kernel);
            if (vk.program) api_.clReleaseProgram(vk.program);
        }
        if (dOut_) api_.clReleaseMemObject(dOut_);
        if (queue_) api_.clReleaseCommandQueue(queue_);
        if (ctx_) api_.clReleaseContext(ctx_);
        // OpenCL.dll is loaded once via LoadOpenClOnce() and kept loaded to avoid ICD teardown crashes on exit.
    }

    bool Ok() const override { return ok_; }
    bool SupportsFp64() const override { return ok_ && fp64_; }
    const std::string& DeviceName() const override { return name_; }
    const std::string& Error() const override { return error_; }
    bool Busy() const override { return busy_; }

    bool Begin(double cx, double cy, double scale, int w, int h, int maxIter, bool fp64) override
    {
        return Submit({}, cx, cy, scale, w, h, maxIter, fp64);
    }

    bool SupportsVariant(const FractalVariant& v, GpuPrecision p) const override
    {
        if (!SupportsPrecision(p) || !ok_) return false;
        if (IsPlain(v)) return true;
        const auto it = variants_.find(FractalVariantKey(v, p == GpuPrecision::FP64));
        return it == variants_.end() || !it->second.failed;
    }

    bool BeginVariant(const FractalVariant& v, double cx, double cy, double scale, int w, int h, int maxIter, GpuPrecision p) override
    {
        if (p != GpuPrecision::FP32 && p != GpuPrecision::FP64) return false;
        return Submit(v, cx, cy, scale, w, h, maxIter, p == GpuPrecision::FP64);
    }

    bool Submit(const FractalVariant& v, double cx, double cy, double scale, int w, int h, int maxIter, bool fp64)
    {
        if (!ok_ || busy_ || w <= 0 || h <= 0) return false;
        if (fp64 && !fp64_) { error_ = "Device has no FP64 support"; return false; }
        cl_kernel k = fp64 ? kD_ : kF_;
        const size_t* local = fp64 ? localD_ : localF_;
        if (!IsPlain(v)) {
            Variant& vk = variants_[FractalVariantKey(v, fp64)];
            if (vk.failed) return false;
            if (!vk.kernel) {
                const std::string src = VariantSource(v, fp64);
                std::string log;
                vk.program = Build(src.c_str(), "", log);
                if (!vk.program) { vk.failed = true; error_ = "OpenCL variant build failed: " + log; return false; }
                cl_int ke = 0;
                vk.kernel = api_.clCreateKernel(vk.program, "fractal", &ke);
                if (!vk.kernel || ke != CL_SUCCESS) {
                    vk.kernel = nullptr; vk.failed = true;
                    api_.clReleaseProgram(vk.program); vk.program = nullptr;
                    error_ = "OpenCL variant kernel not found"; return false;
                }
                PickLocal(vk.kernel, vk.local);
            }
            k = vk.kernel;
            local = vk.local;
        }
        const size_t bytes = (size_t)w * h * 4;
        if (bytes > capacity_) {
            if (dOut_) api_.clReleaseMemObject(dOut_);
            dOut_ = nullptr; capacity_ = 0;
            cl_int e = 0;
            dOut_ = api_.clCreateBuffer(ctx_, CL_MEM_WRITE_ONLY, bytes, nullptr, &e);
            if (!dOut_ || e != CL_SUCCESS) { dOut_ = nullptr; error_ = "OpenCL buffer allocation failed"; return false; }
            host_.resize(bytes / 4);
            capacity_ = bytes;
        }
        cl_uint uw = (cl_uint)w, uh = (cl_uint)h, ui = (cl_uint)maxIter;
        cl_int e = api_.clSetKernelArg(k, 0, sizeof(cl_mem), &dOut_);
        if (fp64) {
            e |= api_.clSetKernelArg(k, 1, sizeof(double), &cx);
            e |= api_.clSetKernelArg(k, 2, sizeof(double), &cy);
            e |= api_.clSetKernelArg(k, 3, sizeof(double), &scale);
        } else {
            float fx = (float)cx, fy = (float)cy, fs = (float)scale;
            e |= api_.clSetKernelArg(k, 1, sizeof(float), &fx);
            e |= api_.clSetKernelArg(k, 2, sizeof(float), &fy);
            e |= api_.clSetKernelArg(k, 3, sizeof(float), &fs);
        }
        e |= api_.clSetKernelArg(k, 4, sizeof(cl_uint), &uw);
        e |= api_.clSetKernelArg(k, 5, sizeof(cl_uint), &uh);
        e |= api_.clSetKernelArg(k, 6, sizeof(cl_uint), &ui);
        if (!IsPlain(v)) {
            const float jxf = (float)v.jx, jyf = (float)v.jy;
            e |= api_.clSetKernelArg(k, 7, fp64 ? sizeof(double) : sizeof(float), fp64 ? (const void*)&v.jx : (const void*)&jxf);
            e |= api_.clSetKernelArg(k, 8, fp64 ? sizeof(double) : sizeof(float), fp64 ? (const void*)&v.jy : (const void*)&jyf);
        }
        if (e != CL_SUCCESS) { error_ = "clSetKernelArg failed"; return false; }

        ReleaseEvents();
        const size_t global[2] = {
            (((size_t)w + local[0] - 1) / local[0]) * local[0],
            (((size_t)h + local[1] - 1) / local[1]) * local[1]
        };
        e = api_.clEnqueueNDRangeKernel(queue_, k, 2, nullptr, global, local, 0, nullptr, &evKernel_);
        if (e != CL_SUCCESS) { error_ = "clEnqueueNDRangeKernel failed (" + std::to_string(e) + ")"; ReleaseEvents(); return false; }
        e = api_.clEnqueueReadBuffer(queue_, dOut_, 0, 0, bytes, host_.data(), 0, nullptr, &evRead_);
        if (e != CL_SUCCESS) {
            error_ = "clEnqueueReadBuffer failed (" + std::to_string(e) + ")";
            api_.clFinish(queue_);
            ReleaseEvents();
            return false;
        }
        api_.clFlush(queue_);
        busy_ = true;
        return true;
    }

    bool Poll(double& kernelMs, const uint32_t*& counts) override
    {
        if (!busy_) return false;
        cl_int st = 1;
        if (api_.clGetEventInfo(evRead_, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(st), &st, nullptr) != CL_SUCCESS) {
            busy_ = false;
            ReleaseEvents();
            error_ = "clGetEventInfo failed";
            counts = nullptr;
            return true;
        }
        if (st > CL_COMPLETE) return false;
        busy_ = false;
        if (st < 0) {
            error_ = "OpenCL execution failed (" + std::to_string(st) + ")";
            ReleaseEvents();
            counts = nullptr;
            return true;
        }
        cl_ulong t0 = 0, t1 = 0;
        if (api_.clGetEventProfilingInfo(evKernel_, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, nullptr) == CL_SUCCESS &&
            api_.clGetEventProfilingInfo(evKernel_, CL_PROFILING_COMMAND_END, sizeof(t1), &t1, nullptr) == CL_SUCCESS &&
            t1 >= t0)
            kernelMs = (double)(t1 - t0) * 1e-6;
        else
            kernelMs = 0.0;
        counts = host_.data();
        ReleaseEvents();
        return true;
    }

private:
    template <class F> bool Load(F& fn, const char* name)
    {
        fn = reinterpret_cast<F>(GetProcAddress(lib_, name));
        if (!fn) error_ = std::string("OpenCL.dll lacks ") + name;
        return fn != nullptr;
    }

    void ReleaseEvents()
    {
        if (evKernel_) { api_.clReleaseEvent(evKernel_); evKernel_ = nullptr; }
        if (evRead_) { api_.clReleaseEvent(evRead_); evRead_ = nullptr; }
    }

    std::string GetStr(cl_device_id d, cl_uint param)
    {
        size_t n = 0;
        if (api_.clGetDeviceInfo(d, param, 0, nullptr, &n) != CL_SUCCESS || n == 0) return {};
        std::string s(n, '\0');
        if (api_.clGetDeviceInfo(d, param, n, s.data(), nullptr) != CL_SUCCESS) return {};
        while (!s.empty() && s.back() == '\0') s.pop_back();
        return s;
    }

    // Device binaries are cached on disk, keyed by source + options + device / driver version. A binary
    // the driver rejects falls through to a normal source build.
    cl_program Build(const char* src, const char* opts, std::string& log)
    {
        cl_int e = 0;
        const std::string key = ShaderCache::MakeKey({ src, opts, driverId_ });
        std::vector<uint8_t> blob;
        if (ShaderCache::Load("cl", key, blob) && !blob.empty()) {
            const size_t len = blob.size();
            const unsigned char* bin = blob.data();
            cl_int st = 0;
            cl_program p = api_.clCreateProgramWithBinary(ctx_, 1, &dev_, &len, &bin, &st, &e);
            if (p && e == CL_SUCCESS && st == CL_SUCCESS && api_.clBuildProgram(p, 1, &dev_, opts, nullptr, nullptr) == CL_SUCCESS) return p;
            if (p) api_.clReleaseProgram(p);
        }
        cl_program p = api_.clCreateProgramWithSource(ctx_, 1, &src, nullptr, &e);
        if (!p || e != CL_SUCCESS) { log = "clCreateProgramWithSource failed"; return nullptr; }
        if (api_.clBuildProgram(p, 1, &dev_, opts, nullptr, nullptr) != CL_SUCCESS) {
            size_t n = 0;
            api_.clGetProgramBuildInfo(p, dev_, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
            log.assign(n, '\0');
            if (n) api_.clGetProgramBuildInfo(p, dev_, CL_PROGRAM_BUILD_LOG, n, log.data(), nullptr);
            api_.clReleaseProgram(p);
            return nullptr;
        }
        size_t binSize = 0;
        if (api_.clGetProgramInfo(p, 0x1165 /*CL_PROGRAM_BINARY_SIZES*/, sizeof(binSize), &binSize, nullptr) == CL_SUCCESS && binSize > 0) {
            std::vector<uint8_t> bin(binSize);
            unsigned char* ptr = bin.data();
            if (api_.clGetProgramInfo(p, 0x1166 /*CL_PROGRAM_BINARIES*/, sizeof(ptr), &ptr, nullptr) == CL_SUCCESS)
                ShaderCache::Store("cl", key, bin.data(), bin.size());
        }
        return p;
    }

    void PickLocal(cl_kernel k, size_t (&out)[2])
    {
        size_t devMaxWg = 256;
        api_.clGetDeviceInfo(dev_, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(devMaxWg), &devMaxWg, nullptr);
        size_t kwg = devMaxWg;
        if (k && api_.clGetKernelWorkGroupInfo(k, dev_, CL_KERNEL_WORK_GROUP_SIZE, sizeof(kwg), &kwg, nullptr) == CL_SUCCESS && kwg > 0)
            kwg = (kwg < devMaxWg) ? kwg : devMaxWg;
        else
            kwg = devMaxWg;
        if (kwg >= 256)      { out[0] = 16; out[1] = 16; }
        else if (kwg >= 128) { out[0] = 16; out[1] = 8; }
        else if (kwg >= 64)  { out[0] = 8;  out[1] = 8; }
        else                 { out[0] = 1;  out[1] = 1; }
    }

    bool Init()
    {
        lib_ = LoadOpenClOnce();
        if (!lib_) { error_ = "No OpenCL runtime (OpenCL.dll not found)"; return false; }
        if (!(Load(api_.clGetPlatformIDs, "clGetPlatformIDs") && Load(api_.clGetDeviceIDs, "clGetDeviceIDs") &&
              Load(api_.clGetDeviceInfo, "clGetDeviceInfo") && Load(api_.clCreateContext, "clCreateContext") &&
              Load(api_.clReleaseContext, "clReleaseContext") &&
              Load(api_.clCreateCommandQueue, "clCreateCommandQueue") &&
              Load(api_.clReleaseCommandQueue, "clReleaseCommandQueue") &&
              Load(api_.clCreateProgramWithSource, "clCreateProgramWithSource") &&
              Load(api_.clBuildProgram, "clBuildProgram") && Load(api_.clGetProgramBuildInfo, "clGetProgramBuildInfo") &&
              Load(api_.clCreateProgramWithBinary, "clCreateProgramWithBinary") && Load(api_.clGetProgramInfo, "clGetProgramInfo") &&
              Load(api_.clReleaseProgram, "clReleaseProgram") && Load(api_.clCreateKernel, "clCreateKernel") &&
              Load(api_.clReleaseKernel, "clReleaseKernel") && Load(api_.clSetKernelArg, "clSetKernelArg") &&
              Load(api_.clGetKernelWorkGroupInfo, "clGetKernelWorkGroupInfo") &&
              Load(api_.clCreateBuffer, "clCreateBuffer") && Load(api_.clReleaseMemObject, "clReleaseMemObject") &&
              Load(api_.clEnqueueNDRangeKernel, "clEnqueueNDRangeKernel") &&
              Load(api_.clEnqueueReadBuffer, "clEnqueueReadBuffer") && Load(api_.clFlush, "clFlush") &&
              Load(api_.clFinish, "clFinish") && Load(api_.clGetEventInfo, "clGetEventInfo") &&
              Load(api_.clGetEventProfilingInfo, "clGetEventProfilingInfo") &&
              Load(api_.clReleaseEvent, "clReleaseEvent")))
            return false;

        cl_uint np = 0;
        if (api_.clGetPlatformIDs(0, nullptr, &np) != CL_SUCCESS || np == 0) { error_ = "No OpenCL platforms installed"; return false; }
        std::vector<cl_platform_id> plats(np);
        api_.clGetPlatformIDs(np, plats.data(), nullptr);

        const GpuAdapterTarget target = GpuAdapter::Get();
        cl_platform_id bestPlat = nullptr;
        int bestMatchTier = -1;
        bool bestDiscrete = false;
        cl_ulong bestMem = 0;
        cl_uint bestCu = 0;
        for (cl_platform_id p : plats) {
            cl_uint nd = 0;
            if (api_.clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nullptr, &nd) != CL_SUCCESS || nd == 0) continue;
            std::vector<cl_device_id> devs(nd);
            if (api_.clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, nd, devs.data(), nullptr) != CL_SUCCESS) continue;
            for (cl_device_id d : devs) {
                cl_bool unified = 0;
                api_.clGetDeviceInfo(d, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified), &unified, nullptr);
                const bool discrete = (unified == 0);
                cl_ulong mem = 0;
                api_.clGetDeviceInfo(d, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(mem), &mem, nullptr);
                cl_uint cu = 0;
                api_.clGetDeviceInfo(d, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, nullptr);
                int matchTier = 0;
                if (target.valid) {
                    cl_uint vendorId = 0;
                    api_.clGetDeviceInfo(d, CL_DEVICE_VENDOR_ID, sizeof(vendorId), &vendorId, nullptr);
                    const std::string devName = GetStr(d, CL_DEVICE_NAME);
                    const bool vendorMatch = (target.vendorId != 0 && vendorId == target.vendorId);
                    const bool nameMatch = GpuAdapter::NameMatches(devName, target.name);
                    if (vendorMatch && nameMatch) matchTier = 3;
                    else if (vendorMatch)         matchTier = 2;
                    else if (nameMatch)           matchTier = 1;
                }
                const bool better = !dev_ ||
                    (matchTier != bestMatchTier ? matchTier > bestMatchTier :
                     (discrete != bestDiscrete ? discrete : (mem != bestMem ? mem > bestMem : cu > bestCu)));
                if (better) {
                    dev_ = d; bestPlat = p; bestMatchTier = matchTier;
                    bestDiscrete = discrete; bestMem = mem; bestCu = cu;
                }
            }
        }
        if (!dev_) { error_ = "No OpenCL GPU device found"; return false; }
        name_ = GetStr(dev_, CL_DEVICE_NAME);
        const std::string ext = GetStr(dev_, CL_DEVICE_EXTENSIONS);
        const bool hasFp64 = ext.find("cl_khr_fp64") != std::string::npos;
        // 0x102D = CL_DRIVER_VERSION, 0x102F = CL_DEVICE_VERSION
        driverId_ = name_ + "|" + GetStr(dev_, 0x102D) + "|" + GetStr(dev_, 0x102F);

        cl_int e = 0;
        const intptr_t ctxProps[] = { CL_CONTEXT_PLATFORM, (intptr_t)bestPlat, 0 };
        ctx_ = api_.clCreateContext(ctxProps, 1, &dev_, nullptr, nullptr, &e);
        if (!ctx_ || e != CL_SUCCESS) { ctx_ = nullptr; error_ = "clCreateContext failed"; return false; }
        queue_ = api_.clCreateCommandQueue(ctx_, dev_, CL_QUEUE_PROFILING_ENABLE, &e);
        if (!queue_ || e != CL_SUCCESS) { queue_ = nullptr; error_ = "clCreateCommandQueue failed"; return false; }

        std::string log;
        progF_ = Build(kSrcF32, "", log);
        if (!progF_) { error_ = "OpenCL FP32 build failed: " + log; return false; }
        kF_ = api_.clCreateKernel(progF_, "mandel_f32", &e);
        if (!kF_ || e != CL_SUCCESS) { kF_ = nullptr; error_ = "OpenCL kernel mandel_f32 not found"; return false; }
        PickLocal(kF_, localF_);

        if (hasFp64) {
            progD_ = Build(kSrcF64, "", log);
            if (progD_) {
                kD_ = api_.clCreateKernel(progD_, "mandel_f64", &e);
                if (!kD_ || e != CL_SUCCESS) kD_ = nullptr;
            }
            fp64_ = kD_ != nullptr;
            if (fp64_) PickLocal(kD_, localD_);
            else OutputDebugStringA(("OpenCL FP64 build failed: " + log).c_str());
        }
        return true;
    }

    struct Variant { cl_program program = nullptr; cl_kernel kernel = nullptr; size_t local[2] = { 16, 16 }; bool failed = false; };
    std::map<int, Variant> variants_;   // compiled on first use
    HMODULE lib_ = nullptr;
    ClApi api_ = {};
    bool ok_ = false, busy_ = false, fp64_ = false;
    std::string name_, error_, driverId_;
    cl_device_id dev_ = nullptr;
    cl_context ctx_ = nullptr;
    cl_command_queue queue_ = nullptr;
    cl_program progF_ = nullptr, progD_ = nullptr;
    cl_kernel kF_ = nullptr, kD_ = nullptr;
    size_t localF_[2] = { 16, 16 }, localD_[2] = { 16, 16 };
    cl_mem dOut_ = nullptr;
    cl_event evKernel_ = nullptr, evRead_ = nullptr;
    std::vector<uint32_t> host_;
    size_t capacity_ = 0;
};

} // namespace

ComputeBackend* CreateOpenCLBackend() { return new OpenCLBackend(); }
