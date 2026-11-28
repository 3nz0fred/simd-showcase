#include "hw_stats.h"

#include <windows.h>
#include <pdh.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <cwctype>

#pragma comment(lib, "pdh.lib")

// ---------------------------------------------------------------------------
// Per-logical-processor CPU load
// ---------------------------------------------------------------------------
namespace {
struct ProcPerfInfo {            // SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION
    LARGE_INTEGER IdleTime, KernelTime, UserTime, DpcTime, InterruptTime;
    ULONG InterruptCount;
};
using NtQuerySystemInformationFn = LONG(WINAPI*)(ULONG, PVOID, ULONG, PULONG);
}

bool CpuLoadSampler::Sample(std::vector<float>& busy)
{
    static NtQuerySystemInformationFn nq = (NtQuerySystemInformationFn)GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtQuerySystemInformation");
    if (!nq) return false;
    // The array covers every processor group, in global order (group 0 first).
    const DWORD n = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    if (n == 0) return false;
    std::vector<ProcPerfInfo> info(n);
    ULONG ret = 0;
    if (nq(8 /*SystemProcessorPerformanceInformation*/, info.data(), (ULONG)(info.size() * sizeof(ProcPerfInfo)), &ret) < 0) return false;
    const size_t got = std::min<size_t>(n, ret / sizeof(ProcPerfInfo));
    std::vector<uint64_t> idle(got), total(got);
    for (size_t i = 0; i < got; ++i) {
        idle[i] = (uint64_t)info[i].IdleTime.QuadPart;
        total[i] = (uint64_t)(info[i].KernelTime.QuadPart + info[i].UserTime.QuadPart);   // kernel time includes idle
    }
    bool ok = prevIdle_.size() == got;
    busy.assign(got, 0.0f);
    if (ok)
        for (size_t i = 0; i < got; ++i) {
            const uint64_t dt = total[i] - prevTotal_[i], di = idle[i] - prevIdle_[i];
            busy[i] = dt ? std::clamp(1.0f - (float)((double)di / (double)dt), 0.0f, 1.0f) : 0.0f;
        }
    prevIdle_ = std::move(idle);
    prevTotal_ = std::move(total);
    return ok;
}

// ---------------------------------------------------------------------------
// GPU engine utilisation (PDH)
// ---------------------------------------------------------------------------
void GpuUtilSampler::Start(uint32_t luidLow, int32_t luidHigh, bool haveLuid)
{
    if (th_.joinable()) return;
    luidLow_ = luidLow; luidHigh_ = luidHigh; haveLuid_ = haveLuid;
    stop_ = false;
    th_ = std::thread([this] { Run(); });
}

void GpuUtilSampler::Stop()
{
    stop_ = true;
    if (th_.joinable()) th_.join();
}

void GpuUtilSampler::Run()
{
    wchar_t want[48] = {};
    if (haveLuid_) std::swprintf(want, 48, L"luid_0x%08x_0x%08x", (unsigned)luidHigh_, (unsigned)luidLow_);
    PDH_HQUERY q = nullptr;
    PDH_HCOUNTER ctr = nullptr;
    int age = 1000;
    std::vector<char> buf;
    while (!stop_) {
        // Wildcard instances (one per process/engine) are fixed when the counter is added: rebuild now and then.
        if (!q || age >= 5) {
            if (q) PdhCloseQuery(q);
            q = nullptr; ctr = nullptr; age = 0;
            if (PdhOpenQueryW(nullptr, 0, &q) != ERROR_SUCCESS ||
                PdhAddEnglishCounterW(q, L"\\GPU Engine(*)\\Utilization Percentage", 0, &ctr) != ERROR_SUCCESS) {
                if (q) PdhCloseQuery(q);
                q = nullptr;
                for (int i = 0; i < 50 && !stop_; ++i) Sleep(100);   // no GPU counters on this system: retry slowly
                continue;
            }
            PdhCollectQueryData(q);
        }
        for (int i = 0; i < 10 && !stop_; ++i) Sleep(100);
        if (stop_) break;
        ++age;
        if (PdhCollectQueryData(q) != ERROR_SUCCESS) { age = 1000; continue; }
        DWORD bytes = 0, count = 0;
        PDH_STATUS st = PdhGetFormattedCounterArrayW(ctr, PDH_FMT_DOUBLE, &bytes, &count, nullptr);
        if (st != (PDH_STATUS)0x800007D2L || !bytes) continue;
        buf.resize(bytes);
        auto* items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(buf.data());
        if (PdhGetFormattedCounterArrayW(ctr, PDH_FMT_DOUBLE, &bytes, &count, items) != ERROR_SUCCESS) continue;
        double sum3d = 0, sumCompute = 0;
        for (DWORD i = 0; i < count; ++i) {
            std::wstring name = items[i].szName ? items[i].szName : L"";
            for (auto& ch : name) ch = (wchar_t)std::towlower(ch);
            if (haveLuid_ && name.find(want) == std::wstring::npos) continue;
            const size_t et = name.find(L"engtype_");
            if (et == std::wstring::npos) continue;
            const std::wstring type = name.substr(et + 8);
            const double v = items[i].FmtValue.CStatus == ERROR_SUCCESS ? items[i].FmtValue.doubleValue : 0.0;
            if (type.rfind(L"3d", 0) == 0 || type.rfind(L"graphics", 0) == 0) sum3d += v;
            else if (type.rfind(L"compute", 0) == 0 || type.rfind(L"cuda", 0) == 0) sumCompute += v;
        }
        util_ = (float)std::clamp(std::max(sum3d, sumCompute) / 100.0, 0.0, 1.0);
    }
    if (q) PdhCloseQuery(q);
}

// ---------------------------------------------------------------------------
// Compute-unit counts
// ---------------------------------------------------------------------------
namespace {

bool Has(const std::string& s, const char* k)
{
    auto low = [](std::string x) { for (char& c : x) c = (char)tolower((unsigned char)c); return x; };
    return low(s).find(low(k)) != std::string::npos;
}

// SMs from the CUDA driver API (nvcuda.dll loaded dynamically, no CUDA backend needed).
int CudaSmCount(const std::string& model)
{
    HMODULE h = LoadLibraryW(L"nvcuda.dll");
    if (!h) return 0;
    using FInit = int(__stdcall*)(unsigned);
    using FCount = int(__stdcall*)(int*);
    using FGet = int(__stdcall*)(int*, int, int);
    using FName = int(__stdcall*)(char*, int, int);
    auto init = (FInit)GetProcAddress(h, "cuInit");
    auto count = (FCount)GetProcAddress(h, "cuDeviceGetCount");
    auto attr = (FGet)GetProcAddress(h, "cuDeviceGetAttribute");
    auto name = (FName)GetProcAddress(h, "cuDeviceGetName");
    int result = 0, n = 0;
    if (init && count && attr && name && init(0) == 0 && count(&n) == 0 && n > 0) {
        int pick = 0;
        for (int d = 0; d < n; ++d) {
            char nm[128] = {};
            if (name(nm, sizeof(nm), d) == 0 && Has(nm, model.c_str())) { pick = d; break; }
        }
        int sms = 0;
        if (attr(&sms, 16 /*CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT*/, pick) == 0) result = sms;
    }
    FreeLibrary(h);
    return result;
}

struct UnitRow { const char* key; int units, groups; };

// Marketed unit counts by adapter name; the first matching row wins, so list specific names first.
const UnitRow kNvidia[] = {   // groups = GPCs
    { "5090", 170, 11 }, { "5080", 84, 7 }, { "5070 Ti", 70, 6 }, { "5070", 48, 5 }, { "5060 Ti", 36, 3 }, { "5060", 30, 3 },
    { "4090", 128, 11 }, { "4080", 76, 7 }, { "4070 Ti", 60, 5 }, { "4070", 46, 5 }, { "4060", 24, 3 },
    { "3090", 82, 7 }, { "3080", 68, 6 }, { "3070", 46, 6 }, { "3060", 28, 3 },
    { "2080", 46, 6 }, { "2070", 36, 3 }, { "2060", 30, 3 }, { "1080", 20, 4 }, { "1070", 15, 3 }, { "1060", 10, 2 },
};
const UnitRow kAmd[] = {      // CUs, groups = shader engines
    { "9070 XT", 64, 4 }, { "9070", 56, 4 }, { "9060", 32, 2 },
    { "7900 XTX", 96, 6 }, { "7900 XT", 84, 6 }, { "7900 GRE", 80, 6 }, { "7800 XT", 60, 3 }, { "7700 XT", 54, 3 }, { "7600", 32, 2 },
    { "6950", 80, 4 }, { "6900", 80, 4 }, { "6800", 60, 4 }, { "6750", 40, 2 }, { "6700", 40, 2 }, { "6650", 32, 2 }, { "6600", 28, 2 },
    { "5700", 40, 2 }, { "5600", 36, 2 }, { "Vega 64", 64, 4 }, { "Radeon VII", 60, 4 },
    { "780M", 12, 1 }, { "760M", 8, 1 }, { "890M", 16, 2 }, { "880M", 12, 1 }, { "8060S", 40, 2 },
};
const UnitRow kIntel[] = {    // Xe-cores, groups = render slices
    { "B580", 20, 5 }, { "B570", 18, 5 }, { "A770", 32, 8 }, { "A750", 28, 7 }, { "A580", 24, 6 }, { "A380", 8, 2 }, { "A310", 6, 2 },
    { "Arc 140", 8, 2 }, { "Arc 130", 7, 2 }, { "Iris", 12, 1 }, { "Arc", 8, 2 },
};

const UnitRow* Lookup(const UnitRow* t, size_t n, const std::string& name)
{
    for (size_t i = 0; i < n; ++i) if (Has(name, t[i].key)) return &t[i];
    return nullptr;
}
} // namespace

GpuUnits QueryGpuUnits(const std::string& vendor, const std::string& model, uint64_t vramMB)
{
    GpuUnits u;
    const std::string name = vendor + " " + model;
    if (vendor == "NVIDIA") {
        u.unitName = "SMs";
        const UnitRow* r = Lookup(kNvidia, std::size(kNvidia), name);
        const int sm = CudaSmCount(model);
        if (sm > 0) { u.units = sm; u.exact = true; }
        else if (r) u.units = r->units;
        if (u.units) {
            // Prefer the table's GPC count when it describes the same chip, else ~12 SMs per GPC.
            u.groups = (r && (u.units == r->units || !u.exact)) ? r->groups : std::max(1, (int)std::lround(u.units / (u.units >= 40 ? 12.0 : 8.0)));
            return u;
        }
    } else if (vendor == "AMD") {
        u.unitName = "CUs";
        if (const UnitRow* r = Lookup(kAmd, std::size(kAmd), name)) { u.units = r->units; u.groups = r->groups; return u; }
    } else if (vendor == "Intel") {
        u.unitName = "Xe-cores";
        if (const UnitRow* r = Lookup(kIntel, std::size(kIntel), name)) { u.units = r->units; u.groups = r->groups; return u; }
    }
    // Unknown part: scale with video memory so a big card still looks big.
    u.units = std::clamp((int)std::lround(vramMB / 1024.0 * 5.0), 8, 96);
    u.groups = std::max(1, u.units / 12);
    return u;
}
