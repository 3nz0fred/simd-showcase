// AMD HIP backend with no SDK dependency: the HIP runtime (amdhip64*.dll) and the
// runtime compiler (hiprtc*.dll) ship with the AMD driver / HIP SDK, so we load
// them at runtime, compile the kernel source for the installed GPU with hipRTC and
// load the resulting code object. Mirrors the CUDA driver-API backend. If no HIP
// runtime is present the tier simply reports unsupported.
#include "gpu_backend.h"
#include "gpu_adapter.h"
#include "shader_cache.h"
#include "fractal_shader.h"

#include <windows.h>
#include <algorithm>
#include <cstring>
#include <map>
#include <string>
#include <vector>

ComputeBackend* CreateHipBackend();

namespace {

// HIP C++ source. Mirrors the PTX in gpu_cuda.cpp operation for operation
// (separate mul/add with explicit fma where the PTX uses fma).
const char* kHipSource = R"(
extern "C" __global__ void mandel_f32(unsigned* out, float cx, float cy, float scale,
                                      unsigned width, unsigned height, unsigned maxIter)
{
    unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    float cr = __builtin_fmaf((float)x - (float)width * 0.5f, scale, cx);
    float ci = __builtin_fmaf((float)height * 0.5f - (float)y, scale, cy);
    float zr = 0.0f, zi = 0.0f;
    unsigned i = 0;
    while (i < maxIter) {
        float zr2 = zr * zr;
        float zi2 = zi * zi;
        if (zr2 + zi2 > 4.0f) break;
        zi = __builtin_fmaf(zr + zr, zi, ci);
        zr = (zr2 - zi2) + cr;
        ++i;
    }
    out[y * width + x] = i;
}

extern "C" __global__ void mandel_f64(unsigned* out, double cx, double cy, double scale,
                                      unsigned width, unsigned height, unsigned maxIter)
{
    unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    double cr = __builtin_fma((double)x - (double)width * 0.5, scale, cx);
    double ci = __builtin_fma((double)height * 0.5 - (double)y, scale, cy);
    double zr = 0.0, zi = 0.0;
    unsigned i = 0;
    while (i < maxIter) {
        double zr2 = zr * zr;
        double zi2 = zi * zi;
        if (zr2 + zi2 > 4.0) break;
        zi = __builtin_fma(zr + zr, zi, ci);
        zr = (zr2 - zi2) + cr;
        ++i;
    }
    out[y * width + x] = i;
}
)";

// Kernel "fractal" for the other formulas (results: count | fraction << 16).
std::string VariantSource(const FractalVariant& v, bool fp64)
{
    const std::string real = fp64 ? "double" : "float", fma = fp64 ? "__builtin_fma" : "__builtin_fmaf";
    return "#define uint unsigned\n#define TOF(x) ((float)(x))\n#define TOU(x) ((unsigned)(x))\n"
           "#define log2(x) __builtin_log2f(x)\n#define clamp(x, a, b) __builtin_fminf(__builtin_fmaxf((x), (a)), (b))\n"
           "extern \"C\" __global__ void fractal(unsigned* out, " + real + " cx, " + real + " cy, " + real + " scale,\n"
           "    unsigned width, unsigned height, unsigned maxIter, " + real + " jx, " + real + " jy)\n{\n"
           "unsigned x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;\n"
           "if (x >= width || y >= height) return;\n" +
           real + " px = " + fma + "((" + real + ")x - (" + real + ")width / 2, scale, cx);\n" +
           real + " py = " + fma + "((" + real + ")height / 2 - (" + real + ")y, scale, cy);\n" +
           FractalLoopSrc(v.formula, v.smooth != 0, real) + "out[y * width + x] = v;\n}\n";
}

// Minimal slice of the HIP runtime / hipRTC APIs, resolved at runtime.
using hipError_t = int;
using hiprtcResult = int;
using hipDevice_t = int;
using hipDeviceptr_t = void*;
struct ihipModule_t; struct ihipModuleSymbol_t; struct ihipStream_t; struct ihipEvent_t; struct _hiprtcProgram;
using hipModule_t = ihipModule_t*; using hipFunction_t = ihipModuleSymbol_t*;
using hipStream_t = ihipStream_t*; using hipEvent_t = ihipEvent_t*;
using hiprtcProgram = _hiprtcProgram*;
constexpr hipError_t hipSuccess = 0;
constexpr hipError_t hipErrorNotReady = 600;
constexpr hiprtcResult HIPRTC_SUCCESS = 0;
constexpr int kHipDeviceAttributeIntegrated = 16;          // hipDeviceAttributeIntegrated
constexpr int kHipDeviceAttributeMultiprocessorCount = 63; // hipDeviceAttributeMultiprocessorCount

struct HipApi {
    hipError_t (__cdecl* hipInit)(unsigned);
    hipError_t (__cdecl* hipGetDeviceCount)(int*);
    hipError_t (__cdecl* hipDeviceGet)(hipDevice_t*, int);
    hipError_t (__cdecl* hipDeviceGetName)(char*, int, hipDevice_t);
    hipError_t (__cdecl* hipDeviceGetAttribute)(int*, int, int);
    hipError_t (__cdecl* hipSetDevice)(int);
    hipError_t (__cdecl* hipModuleLoadData)(hipModule_t*, const void*);
    hipError_t (__cdecl* hipModuleUnload)(hipModule_t);
    hipError_t (__cdecl* hipModuleGetFunction)(hipFunction_t*, hipModule_t, const char*);
    hipError_t (__cdecl* hipModuleLaunchKernel)(hipFunction_t, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                                unsigned, hipStream_t, void**, void**);
    hipError_t (__cdecl* hipMalloc)(void**, size_t);
    hipError_t (__cdecl* hipFree)(void*);
    hipError_t (__cdecl* hipHostMalloc)(void**, size_t, unsigned);
    hipError_t (__cdecl* hipHostFree)(void*);
    hipError_t (__cdecl* hipMemcpyDtoHAsync)(void*, hipDeviceptr_t, size_t, hipStream_t);
    hipError_t (__cdecl* hipStreamCreate)(hipStream_t*);
    hipError_t (__cdecl* hipStreamDestroy)(hipStream_t);
    hipError_t (__cdecl* hipStreamSynchronize)(hipStream_t);
    hipError_t (__cdecl* hipEventCreate)(hipEvent_t*);
    hipError_t (__cdecl* hipEventDestroy)(hipEvent_t);
    hipError_t (__cdecl* hipEventRecord)(hipEvent_t, hipStream_t);
    hipError_t (__cdecl* hipEventQuery)(hipEvent_t);
    hipError_t (__cdecl* hipEventElapsedTime)(float*, hipEvent_t, hipEvent_t);
};

struct RtcApi {
    hiprtcResult (__cdecl* hiprtcCreateProgram)(hiprtcProgram*, const char*, const char*, int, const char**, const char**);
    hiprtcResult (__cdecl* hiprtcCompileProgram)(hiprtcProgram, int, const char**);
    hiprtcResult (__cdecl* hiprtcGetProgramLogSize)(hiprtcProgram, size_t*);
    hiprtcResult (__cdecl* hiprtcGetProgramLog)(hiprtcProgram, char*);
    hiprtcResult (__cdecl* hiprtcGetCodeSize)(hiprtcProgram, size_t*);
    hiprtcResult (__cdecl* hiprtcGetCode)(hiprtcProgram, char*);
    hiprtcResult (__cdecl* hiprtcDestroyProgram)(hiprtcProgram*);
};

std::wstring EnvVar(const wchar_t* name)
{
    wchar_t buf[MAX_PATH * 2] = {};
    const DWORD cap = (DWORD)(sizeof(buf) / sizeof(buf[0]));
    const DWORD n = GetEnvironmentVariableW(name, buf, cap);
    return (n > 0 && n < cap) ? std::wstring(buf, n) : std::wstring();
}

std::wstring SystemDir()
{
    wchar_t buf[MAX_PATH] = {};
    const UINT n = GetSystemDirectoryW(buf, MAX_PATH);
    return n ? std::wstring(buf, n) : std::wstring();
}

std::wstring ModuleDir(HMODULE m)
{
    wchar_t buf[MAX_PATH * 2] = {};
    const DWORD cap = (DWORD)(sizeof(buf) / sizeof(buf[0]));
    const DWORD n = GetModuleFileNameW(m, buf, cap);
    if (!n || n >= cap) return {};
    std::wstring p(buf, n);
    const size_t slash = p.find_last_of(L"\\/");
    return slash == std::wstring::npos ? std::wstring() : p.substr(0, slash);
}

HMODULE LoadFrom(const std::wstring& path)
{
    return LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
}

class HipBackend final : public ComputeBackend {
public:
    HipBackend() { ok_ = Init(); }
    ~HipBackend() override
    {
        if (lib_) {
            if (stream_) api_.hipStreamSynchronize(stream_);
            if (dOut_) api_.hipFree(dOut_);
            if (hOut_) api_.hipHostFree(hOut_);
            for (hipEvent_t e : { evStart_, evStop_, evDone_ }) if (e) api_.hipEventDestroy(e);
            if (stream_) api_.hipStreamDestroy(stream_);
            if (module_) api_.hipModuleUnload(module_);
            // The HIP runtime is deliberately not unloaded: it owns driver threads
            // whose teardown at FreeLibrary time is not reliable on all releases.
        }
        if (rtcLib_) FreeLibrary(rtcLib_);
    }

    bool Ok() const override { return ok_; }
    bool SupportsFp64() const override { return ok_ && fnD_ != nullptr; }
    const std::string& DeviceName() const override { return name_; }
    const std::string& Error() const override { return error_; }
    bool Busy() const override { return busy_; }

    bool Begin(double cx, double cy, double scale, int w, int h, int maxIter, bool fp64) override
    {
        return Submit({}, fp64 ? fnD_ : fnF_, cx, cy, scale, w, h, maxIter, fp64);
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
        const bool fp64 = p == GpuPrecision::FP64;
        if (IsPlain(v)) return Begin(cx, cy, scale, w, h, maxIter, fp64);
        if (!ok_ || busy_ || (fp64 && !fnD_)) return false;
        api_.hipSetDevice(devIndex_);
        Variant& hv = variants_[FractalVariantKey(v, fp64)];
        if (hv.failed) return false;
        if (!hv.fn) {
            const std::string src = VariantSource(v, fp64);
            const std::string key = ShaderCache::MakeKey({ src, name_, rtcId_ });
            std::vector<uint8_t> cached;
            if (ShaderCache::Load("hip", key, cached) && !cached.empty()) hv.code.assign(cached.begin(), cached.end());
            if (hv.code.empty() || api_.hipModuleLoadData(&hv.module, hv.code.data()) != hipSuccess) {
                if (!Compile(src.c_str(), hv.code)) { hv.failed = true; return false; }
                ShaderCache::Store("hip", key, hv.code.data(), hv.code.size());
                if (api_.hipModuleLoadData(&hv.module, hv.code.data()) != hipSuccess) { hv.module = nullptr; hv.failed = true; error_ = "hipModuleLoadData failed"; return false; }
            }
            if (api_.hipModuleGetFunction(&hv.fn, hv.module, "fractal") != hipSuccess) {
                api_.hipModuleUnload(hv.module); hv.module = nullptr;
                hv.fn = nullptr; hv.failed = true; error_ = "Kernel not found"; return false;
            }
        }
        return Submit(v, hv.fn, cx, cy, scale, w, h, maxIter, fp64);
    }

    bool Submit(const FractalVariant& v, hipFunction_t fn, double cx, double cy, double scale, int w, int h, int maxIter, bool fp64)
    {
        if (!ok_ || busy_ || w <= 0 || h <= 0 || !fn) return false;
        api_.hipSetDevice(devIndex_);
        const size_t bytes = (size_t)w * h * 4;
        if (bytes > capacity_) {
            if (dOut_) api_.hipFree(dOut_);
            if (hOut_) api_.hipHostFree(hOut_);
            dOut_ = nullptr; hOut_ = nullptr; capacity_ = 0;
            if (api_.hipMalloc(&dOut_, bytes) != hipSuccess) {
                dOut_ = nullptr;
                error_ = "HIP device allocation failed";
                return false;
            }
            if (api_.hipHostMalloc(&hOut_, bytes, 0) != hipSuccess) {
                api_.hipFree(dOut_);
                dOut_ = nullptr; hOut_ = nullptr;
                error_ = "HIP host allocation failed";
                return false;
            }
            capacity_ = bytes;
        }
        unsigned uw = w, uh = h, ui = maxIter;
        float fx = (float)cx, fy = (float)cy, fs = (float)scale;
        float fjx = (float)v.jx, fjy = (float)v.jy;
        double djx = v.jx, djy = v.jy;
        void* argsF[] = { &dOut_, &fx, &fy, &fs, &uw, &uh, &ui, &fjx, &fjy };   // the plain kernels ignore the last two
        void* argsD[] = { &dOut_, &cx, &cy, &scale, &uw, &uh, &ui, &djx, &djy };
        api_.hipEventRecord(evStart_, stream_);
        const hipError_t r = api_.hipModuleLaunchKernel(fn, (w + 15) / 16, (h + 15) / 16, 1, 16, 16, 1, 0,
                                                        stream_, fp64 ? argsD : argsF, nullptr);
        if (r != hipSuccess) { error_ = "hipModuleLaunchKernel failed (" + std::to_string(r) + ")"; return false; }
        api_.hipEventRecord(evStop_, stream_);
        const hipError_t cr = api_.hipMemcpyDtoHAsync(hOut_, dOut_, bytes, stream_);
        if (cr != hipSuccess) {
            api_.hipStreamSynchronize(stream_);
            error_ = "hipMemcpyDtoHAsync failed (" + std::to_string(cr) + ")";
            return false;
        }
        api_.hipEventRecord(evDone_, stream_);
        busy_ = true;
        return true;
    }

    bool Poll(double& kernelMs, const uint32_t*& counts) override
    {
        if (!busy_) return false;
        api_.hipSetDevice(devIndex_);
        const hipError_t qr = api_.hipEventQuery(evDone_);
        if (qr == hipErrorNotReady) return false;
        busy_ = false;
        if (qr != hipSuccess) {
            error_ = "HIP job failed (hipEventQuery " + std::to_string(qr) + ")";
            counts = nullptr;
            return true;
        }
        float ms = 0;
        kernelMs = (api_.hipEventElapsedTime(&ms, evStart_, evStop_) == hipSuccess) ? (double)ms : 0.0;
        counts = (const uint32_t*)hOut_;
        return true;
    }

private:
    template <class F> bool Load(HMODULE lib, F& fn, const char* name)
    {
        fn = reinterpret_cast<F>(GetProcAddress(lib, name));
        if (!fn) error_ = std::string("HIP runtime lacks ") + name;
        return fn != nullptr;
    }

    // Finds the newest hiprtc*.dll (not the -builtins helper) in `dir`.
    static std::wstring FindRtc(const std::wstring& dir)
    {
        if (dir.empty()) return {};
        std::vector<std::wstring> found;
        WIN32_FIND_DATAW fd;
        HANDLE h = FindFirstFileW((dir + L"\\hiprtc*.dll").c_str(), &fd);
        if (h == INVALID_HANDLE_VALUE) return {};
        do {
            std::wstring n = fd.cFileName;
            if (n.find(L"builtins") != std::wstring::npos) continue;
            found.push_back(n);
        } while (FindNextFileW(h, &fd));
        FindClose(h);
        if (found.empty()) return {};
        std::sort(found.begin(), found.end());
        return dir + L"\\" + found.back();
    }

    bool LoadRuntime()
    {
        const std::wstring hipPath = EnvVar(L"HIP_PATH");
        std::wstring hipBin;
        if (!hipPath.empty()) hipBin = hipPath + (hipPath.back() == L'\\' ? L"bin" : L"\\bin");
        static const wchar_t* names[] = { L"amdhip64_7.dll", L"amdhip64_6.dll", L"amdhip64.dll" };
        for (const wchar_t* n : names) {
            lib_ = LoadLibraryW(n);
            if (lib_) break;
            if (!hipBin.empty()) { lib_ = LoadFrom(hipBin + L"\\" + n); if (lib_) break; }
        }
        if (!lib_) { error_ = "AMD HIP runtime not found"; return false; }

        std::wstring rtc = FindRtc(ModuleDir(lib_));
        if (rtc.empty()) rtc = FindRtc(SystemDir());
        if (rtc.empty()) rtc = FindRtc(hipBin);
        if (rtc.empty()) { error_ = "AMD HIP runtime compiler (hiprtc) not found"; return false; }
        rtcLib_ = LoadFrom(rtc);
        if (!rtcLib_) { error_ = "Could not load hipRTC"; return false; }
        {
            WIN32_FILE_ATTRIBUTE_DATA fa = {};
            GetFileAttributesExW(rtc.c_str(), GetFileExInfoStandard, &fa);
            rtcId_ = std::string((const char*)rtc.c_str(), rtc.size() * sizeof(wchar_t)) + "|" + std::to_string(fa.nFileSizeLow) + "|" +
                     std::to_string(fa.ftLastWriteTime.dwLowDateTime) + "|" + std::to_string(fa.ftLastWriteTime.dwHighDateTime);
        }
        return true;
    }

    // Compiles kHipSource with hipRTC; fills code_ on success.
    bool Compile(const char* source, std::vector<char>& out)
    {
        hiprtcProgram prog = nullptr;
        if (rtc_.hiprtcCreateProgram(&prog, source, "mandel.hip", 0, nullptr, nullptr) != HIPRTC_SUCCESS) {
            error_ = "hiprtcCreateProgram failed";
            return false;
        }
        // Keep mul/add unfused so results match the other backends; retry with
        // defaults if this compiler rejects the option.
        const char* opts[] = { "-ffp-contract=off" };
        hiprtcResult r = rtc_.hiprtcCompileProgram(prog, 1, opts);
        if (r != HIPRTC_SUCCESS) {
            rtc_.hiprtcDestroyProgram(&prog);
            prog = nullptr;
            if (rtc_.hiprtcCreateProgram(&prog, source, "mandel.hip", 0, nullptr, nullptr) != HIPRTC_SUCCESS) {
                error_ = "hiprtcCreateProgram failed";
                return false;
            }
            r = rtc_.hiprtcCompileProgram(prog, 0, nullptr);
        }
        if (r != HIPRTC_SUCCESS) {
            size_t n = 0;
            std::string log;
            if (rtc_.hiprtcGetProgramLogSize(prog, &n) == HIPRTC_SUCCESS && n > 1) {
                log.assign(n, '\0');
                rtc_.hiprtcGetProgramLog(prog, &log[0]);
                log.resize(strnlen(log.c_str(), n));
            }
            error_ = "hipRTC compile failed: " + log.substr(0, 1024);
            OutputDebugStringA(error_.c_str());
            rtc_.hiprtcDestroyProgram(&prog);
            return false;
        }
        size_t sz = 0;
        if (rtc_.hiprtcGetCodeSize(prog, &sz) != HIPRTC_SUCCESS || sz == 0) {
            error_ = "hipRTC produced no code";
            rtc_.hiprtcDestroyProgram(&prog);
            return false;
        }
        out.assign(sz, '\0');
        const bool got = rtc_.hiprtcGetCode(prog, out.data()) == HIPRTC_SUCCESS;
        rtc_.hiprtcDestroyProgram(&prog);
        if (!got) { error_ = "hiprtcGetCode failed"; return false; }
        return true;
    }

    bool Init()
    {
        if (!LoadRuntime()) return false;
        if (!(Load(lib_, api_.hipInit, "hipInit") && Load(lib_, api_.hipGetDeviceCount, "hipGetDeviceCount") &&
              Load(lib_, api_.hipDeviceGet, "hipDeviceGet") && Load(lib_, api_.hipDeviceGetName, "hipDeviceGetName") &&
              Load(lib_, api_.hipSetDevice, "hipSetDevice") &&
              Load(lib_, api_.hipModuleLoadData, "hipModuleLoadData") && Load(lib_, api_.hipModuleUnload, "hipModuleUnload") &&
              Load(lib_, api_.hipModuleGetFunction, "hipModuleGetFunction") &&
              Load(lib_, api_.hipModuleLaunchKernel, "hipModuleLaunchKernel") &&
              Load(lib_, api_.hipMalloc, "hipMalloc") && Load(lib_, api_.hipFree, "hipFree") &&
              Load(lib_, api_.hipHostMalloc, "hipHostMalloc") && Load(lib_, api_.hipHostFree, "hipHostFree") &&
              Load(lib_, api_.hipMemcpyDtoHAsync, "hipMemcpyDtoHAsync") &&
              Load(lib_, api_.hipStreamCreate, "hipStreamCreate") && Load(lib_, api_.hipStreamDestroy, "hipStreamDestroy") &&
              Load(lib_, api_.hipStreamSynchronize, "hipStreamSynchronize") &&
              Load(lib_, api_.hipEventCreate, "hipEventCreate") && Load(lib_, api_.hipEventDestroy, "hipEventDestroy") &&
              Load(lib_, api_.hipEventRecord, "hipEventRecord") && Load(lib_, api_.hipEventQuery, "hipEventQuery") &&
              Load(lib_, api_.hipEventElapsedTime, "hipEventElapsedTime") &&
              Load(rtcLib_, rtc_.hiprtcCreateProgram, "hiprtcCreateProgram") &&
              Load(rtcLib_, rtc_.hiprtcCompileProgram, "hiprtcCompileProgram") &&
              Load(rtcLib_, rtc_.hiprtcGetProgramLogSize, "hiprtcGetProgramLogSize") &&
              Load(rtcLib_, rtc_.hiprtcGetProgramLog, "hiprtcGetProgramLog") &&
              Load(rtcLib_, rtc_.hiprtcGetCodeSize, "hiprtcGetCodeSize") &&
              Load(rtcLib_, rtc_.hiprtcGetCode, "hiprtcGetCode") &&
              Load(rtcLib_, rtc_.hiprtcDestroyProgram, "hiprtcDestroyProgram")))
            return false;

        api_.hipDeviceGetAttribute = reinterpret_cast<decltype(api_.hipDeviceGetAttribute)>(GetProcAddress(lib_, "hipDeviceGetAttribute"));

        if (api_.hipInit(0) != hipSuccess) { error_ = "hipInit failed"; return false; }
        int count = 0;
        if (api_.hipGetDeviceCount(&count) != hipSuccess || count <= 0) { error_ = "No AMD HIP device"; return false; }
        devIndex_ = 0;
        const GpuAdapterTarget target = GpuAdapter::Get();
        if (count > 1) {
            bool bestMatched = false;
            bool bestDiscrete = false;
            int bestMp = -1;
            for (int i = 0; i < count; ++i) {
                bool matched = false;
                if (target.valid) {
                    hipDevice_t cand = 0;
                    if (api_.hipDeviceGet(&cand, i) == hipSuccess) {
                        char candName[256] = {};
                        if (api_.hipDeviceGetName(candName, sizeof(candName) - 1, cand) == hipSuccess) {
                            matched = GpuAdapter::NameMatches(candName, target.name);
                        }
                    }
                }
                int integrated = 0, mp = 0;
                if (api_.hipDeviceGetAttribute) {
                    api_.hipDeviceGetAttribute(&integrated, kHipDeviceAttributeIntegrated, i);
                    api_.hipDeviceGetAttribute(&mp, kHipDeviceAttributeMultiprocessorCount, i);
                }
                const bool discrete = (integrated == 0);
                const bool better = (i == 0) ||
                    (matched != bestMatched ? matched : (discrete != bestDiscrete ? discrete : mp > bestMp));
                if (better) {
                    devIndex_ = i;
                    bestMatched = matched;
                    bestDiscrete = discrete;
                    bestMp = mp;
                }
            }
        }
        hipDevice_t dev = 0;
        if (api_.hipDeviceGet(&dev, devIndex_) != hipSuccess) { error_ = "No AMD HIP device"; return false; }
        char name[256] = {};
        api_.hipDeviceGetName(name, sizeof(name) - 1, dev);
        name_ = name;
        if (api_.hipSetDevice(devIndex_) != hipSuccess) { error_ = "hipSetDevice failed"; return false; }

        // The code object is cached on disk, keyed by source + device + hipRTC build (path, size, timestamp).
        const std::string cacheKey = ShaderCache::MakeKey({ kHipSource, name_, rtcId_ });
        std::vector<uint8_t> cached;
        bool fromCache = false;
        if (ShaderCache::Load("hip", cacheKey, cached) && !cached.empty()) {
            code_.assign(cached.begin(), cached.end());
            if (api_.hipModuleLoadData(&module_, code_.data()) == hipSuccess) fromCache = true;
            else module_ = nullptr;
        }
        if (!fromCache) {
            if (!Compile(kHipSource, code_)) return false;
            ShaderCache::Store("hip", cacheKey, code_.data(), code_.size());
        }
        if (!module_ && api_.hipModuleLoadData(&module_, code_.data()) != hipSuccess) {
            module_ = nullptr;
            error_ = "hipModuleLoadData failed";
            return false;
        }
        code_.clear();
        code_.shrink_to_fit();
        if (api_.hipModuleGetFunction(&fnF_, module_, "mandel_f32") != hipSuccess) { fnF_ = nullptr; error_ = "Kernel not found"; return false; }
        if (api_.hipModuleGetFunction(&fnD_, module_, "mandel_f64") != hipSuccess) fnD_ = nullptr;
        if (api_.hipStreamCreate(&stream_) != hipSuccess) stream_ = nullptr;
        if (api_.hipEventCreate(&evStart_) != hipSuccess) evStart_ = nullptr;
        if (api_.hipEventCreate(&evStop_) != hipSuccess) evStop_ = nullptr;
        if (api_.hipEventCreate(&evDone_) != hipSuccess) evDone_ = nullptr;
        if (!(stream_ && evStart_ && evStop_ && evDone_)) { error_ = "HIP stream/event creation failed"; return false; }
        return true;
    }

    struct Variant { hipModule_t module = nullptr; hipFunction_t fn = nullptr; std::vector<char> code; bool failed = false; };
    std::map<int, Variant> variants_;   // compiled on first use; modules live as long as the process
    HMODULE lib_ = nullptr, rtcLib_ = nullptr;
    HipApi api_ = {};
    RtcApi rtc_ = {};
    bool ok_ = false, busy_ = false;
    std::string name_, error_, rtcId_;
    std::vector<char> code_;
    int devIndex_ = 0;
    hipModule_t module_ = nullptr;
    hipFunction_t fnF_ = nullptr, fnD_ = nullptr;
    hipStream_t stream_ = nullptr;
    hipEvent_t evStart_ = nullptr, evStop_ = nullptr, evDone_ = nullptr;
    void* dOut_ = nullptr;
    void* hOut_ = nullptr;
    size_t capacity_ = 0;
};

} // namespace

ComputeBackend* CreateHipBackend() { return new HipBackend(); }
