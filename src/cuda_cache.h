#pragma once
// PTX -> cubin cache for the CUDA driver API backends (gpu_cuda.cpp, tensor_lab.cpp).
// The first run links the PTX with cuLink* (which JITs it for the current device),
// stores the resulting cubin through ShaderCache (kind "cuda"), and loads that.
// Later runs cuModuleLoadData the cached cubin directly. A cubin the driver rejects
// is deleted and the PTX is JIT-compiled again. Header-only; modules are opaque void*.
#include <windows.h>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <string>
#include <vector>

#include "shader_cache.h"

// Loads nvcuda.dll at most once per process and never unloads it: NVIDIA's driver
// owns process-global state/threads that can crash on FreeLibrary or leak refcounts.
inline HMODULE LoadNvCudaOnce()
{
    static HMODULE h = LoadLibraryW(L"nvcuda.dll");
    return h;
}

class CudaModuleCache {
public:
    // Call once after cuInit / context creation. Missing optional entry points only disable caching.
    void Init(HMODULE lib, int dev, const char* deviceName)
    {
        auto get = [&](auto& fn, const char* n) { fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(GetProcAddress(lib, n)); return fn != nullptr; };
        get(loadEx_, "cuModuleLoadDataEx");
        const bool link = get(linkCreate_, "cuLinkCreate_v2") && get(linkAdd_, "cuLinkAddData_v2") &&
                          get(linkComplete_, "cuLinkComplete") && get(linkDestroy_, "cuLinkDestroy");
        int drv = 0, ccMaj = 0, ccMin = 0;
        auto getVer = reinterpret_cast<int (__stdcall*)(int*)>(GetProcAddress(lib, "cuDriverGetVersion"));
        auto getAttr = reinterpret_cast<int (__stdcall*)(int*, int, int)>(GetProcAddress(lib, "cuDeviceGetAttribute"));
        if (getVer) getVer(&drv);
        if (getAttr) { getAttr(&ccMaj, 75, dev); getAttr(&ccMin, 76, dev); }
        std::string dllStamp;
        wchar_t dllPath[MAX_PATH * 2] = {};
        const DWORD cap = (DWORD)(sizeof(dllPath) / sizeof(dllPath[0]));
        const DWORD len = GetModuleFileNameW(lib, dllPath, cap);
        if (len > 0 && len < cap) {
            WIN32_FILE_ATTRIBUTE_DATA fa = {};
            if (GetFileAttributesExW(dllPath, GetFileExInfoStandard, &fa)) {
                const uint64_t fsz = (uint64_t(fa.nFileSizeHigh) << 32) | fa.nFileSizeLow;
                const uint64_t fwt = (uint64_t(fa.ftLastWriteTime.dwHighDateTime) << 32) | fa.ftLastWriteTime.dwLowDateTime;
                dllStamp = "|dll" + std::to_string(fsz) + ":" + std::to_string(fwt);
            }
        }
        devKey_ = std::string(deviceName ? deviceName : "") + "|sm" + std::to_string(ccMaj) + "." + std::to_string(ccMin) +
                  "|drv" + std::to_string(drv) + dllStamp;
        // Cache policy can change after device creation. Load and Store consult it per request.
        usable_ = loadEx_ && link && getVer && getAttr;
    }

    // Loads `ptx` into *mod (a CUmodule). Returns the CUresult (0 = success); `log` receives the JIT error log on failure.
    int Load(const std::string& ptx, void** mod, char* log, size_t logSize)
    {
        *mod = nullptr;
        if (!loadEx_) return -1;
        std::string key;
        if (usable_) {
            key = ShaderCache::MakeKey({ ptx, devKey_ });
            std::vector<uint8_t> cubin;
            if (ShaderCache::Load("cuda", key, cubin) && !cubin.empty()) {
                if (loadEx_(mod, cubin.data(), 0, nullptr, nullptr) == 0) return 0;
                *mod = nullptr;
                ShaderCache::Remove("cuda", key);   // stale / rejected by this driver: rebuild below
            }
            void* state = nullptr;
            char llog[2048] = {};
            int opts[] = { 5, 6 };   // CU_JIT_ERROR_LOG_BUFFER, ..._SIZE_BYTES
            void* vals[] = { llog, (void*)(uintptr_t)sizeof(llog) };
            if (ShaderCache::KindEnabled("cuda") && linkCreate_(2, opts, vals, &state) == 0) {
                void* out = nullptr; size_t outSize = 0;
                if (linkAdd_(state, 1 /*CU_JIT_INPUT_PTX*/, (void*)ptx.c_str(), ptx.size() + 1, "mandel.ptx", 0, nullptr, nullptr) == 0 &&
                    linkComplete_(state, &out, &outSize) == 0 && out && outSize) {
                    std::vector<uint8_t> copy((const uint8_t*)out, (const uint8_t*)out + outSize);   // owned by `state`
                    if (loadEx_(mod, copy.data(), 0, nullptr, nullptr) == 0) {
                        ShaderCache::Store("cuda", key, copy.data(), copy.size());
                        linkDestroy_(state);
                        return 0;
                    }
                    *mod = nullptr;
                }
                linkDestroy_(state);
            }
            // fall through: plain JIT gives the authoritative error code and log
        }
        int opts[] = { 5, 6 };
        void* vals[] = { log, (void*)(uintptr_t)logSize };
        return loadEx_(mod, ptx.c_str(), 2, opts, vals);
    }

private:
    int (__stdcall* loadEx_)(void**, const void*, unsigned, int*, void**) = nullptr;
    int (__stdcall* linkCreate_)(unsigned, int*, void**, void**) = nullptr;
    int (__stdcall* linkAdd_)(void*, int, void*, size_t, const char*, unsigned, int*, void**) = nullptr;
    int (__stdcall* linkComplete_)(void*, void**, size_t*) = nullptr;
    int (__stdcall* linkDestroy_)(void*) = nullptr;
    std::string devKey_;
    bool usable_ = false;
};
