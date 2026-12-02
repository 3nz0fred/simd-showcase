#include "hw_stats.h"

#include <windows.h>
#include <pdh.h>
#include <pdhmsg.h>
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
using NtQuerySystemInformationExFn = LONG(WINAPI*)(ULONG, PVOID, ULONG, PVOID, ULONG, PULONG);

const wchar_t* FindI(const wchar_t* hay, const wchar_t* needle)
{
    if (!hay || !needle || !*needle) return nullptr;
    const size_t nlen = std::wcslen(needle);
    for (const wchar_t* p = hay; *p; ++p)
        if (_wcsnicmp(p, needle, nlen) == 0) return p;
    return nullptr;
}
}

bool CpuLoadSampler::Sample(std::vector<float>& busy)
{
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    if (!ntdll) return false;
    static NtQuerySystemInformationFn nq = (NtQuerySystemInformationFn)GetProcAddress(ntdll, "NtQuerySystemInformation");
    static NtQuerySystemInformationExFn nqEx = (NtQuerySystemInformationExFn)GetProcAddress(ntdll, "NtQuerySystemInformationEx");
    const WORD groups = std::max<WORD>(1, GetActiveProcessorGroupCount());
    const DWORD totalCpus = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    if (totalCpus == 0) return false;

    curIdle_.clear();
    curTotal_.clear();
    curIdle_.reserve(totalCpus);
    curTotal_.reserve(totalCpus);

    if (groups > 1 && nqEx) {
        // Multi-group (>64 logical CPUs): query each processor group explicitly in global order.
        for (WORD g = 0; g < groups; ++g) {
            const DWORD cnt = GetActiveProcessorCount(g);
            if (cnt == 0) continue;
            const size_t needBytes = (size_t)cnt * sizeof(ProcPerfInfo);
            if (rawBuf_.size() < needBytes) rawBuf_.resize(needBytes);
            USHORT grp = g;
            ULONG ret = 0;
            if (nqEx(8 /*SystemProcessorPerformanceInformation*/, &grp, sizeof(grp), rawBuf_.data(), (ULONG)needBytes, &ret) < 0)
                return false;
            const size_t got = std::min<size_t>(cnt, ret / sizeof(ProcPerfInfo));
            const auto* info = reinterpret_cast<const ProcPerfInfo*>(rawBuf_.data());
            for (size_t i = 0; i < got; ++i) {
                curIdle_.push_back((uint64_t)info[i].IdleTime.QuadPart);
                curTotal_.push_back((uint64_t)(info[i].KernelTime.QuadPart + info[i].UserTime.QuadPart));   // kernel time includes idle
            }
        }
    } else {
        if (!nq) return false;
        const size_t needBytes = (size_t)totalCpus * sizeof(ProcPerfInfo);
        if (rawBuf_.size() < needBytes) rawBuf_.resize(needBytes);
        ULONG ret = 0;
        if (nq(8 /*SystemProcessorPerformanceInformation*/, rawBuf_.data(), (ULONG)needBytes, &ret) < 0)
            return false;
        const size_t got = std::min<size_t>(totalCpus, ret / sizeof(ProcPerfInfo));
        const auto* info = reinterpret_cast<const ProcPerfInfo*>(rawBuf_.data());
        for (size_t i = 0; i < got; ++i) {
            curIdle_.push_back((uint64_t)info[i].IdleTime.QuadPart);
            curTotal_.push_back((uint64_t)(info[i].KernelTime.QuadPart + info[i].UserTime.QuadPart));
        }
    }

    const size_t got = curIdle_.size();
    const bool ok = prevIdle_.size() == got;
    busy.assign(got, 0.0f);
    if (ok) {
        for (size_t i = 0; i < got; ++i) {
            const uint64_t dt = curTotal_[i] - prevTotal_[i], di = curIdle_[i] - prevIdle_[i];
            busy[i] = dt ? std::clamp(1.0f - (float)((double)di / (double)dt), 0.0f, 1.0f) : 0.0f;
        }
    }
    prevIdle_.swap(curIdle_);
    prevTotal_.swap(curTotal_);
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
    if (!stopEvt_) stopEvt_ = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    else ResetEvent((HANDLE)stopEvt_);
    th_ = std::thread([this] { Run(); });
}

void GpuUtilSampler::Stop()
{
    stop_ = true;
    if (stopEvt_) SetEvent((HANDLE)stopEvt_);
    if (th_.joinable()) th_.join();
    if (stopEvt_) { CloseHandle((HANDLE)stopEvt_); stopEvt_ = nullptr; }
}

void GpuUtilSampler::Run()
{
    auto waitStop = [&](DWORD ms) {
        if (stopEvt_) WaitForSingleObject((HANDLE)stopEvt_, ms);
        else {
            const DWORD slices = std::max<DWORD>(1, ms / 50);
            for (DWORD i = 0; i < slices && !stop_; ++i) Sleep(50);
        }
    };
    wchar_t want[48] = {};
    if (haveLuid_) std::swprintf(want, 48, L"luid_0x%08x_0x%08x", (unsigned)luidHigh_, (unsigned)luidLow_);
    PDH_HQUERY q = nullptr;
    PDH_HCOUNTER ctr = nullptr;
    int age = 1000;
    std::vector<char> buf;
    while (!stop_) {
        // Wildcard instances (one per process/engine) are fixed when the counter is added: rebuild periodically.
        if (!q || age >= 30) {
            if (q) PdhCloseQuery(q);
            q = nullptr; ctr = nullptr; age = 0;
            if (PdhOpenQueryW(nullptr, 0, &q) != ERROR_SUCCESS ||
                PdhAddEnglishCounterW(q, L"\\GPU Engine(*)\\Utilization Percentage", 0, &ctr) != ERROR_SUCCESS) {
                if (q) PdhCloseQuery(q);
                q = nullptr;
                waitStop(5000);   // no GPU counters on this system: retry slowly
                continue;
            }
            PdhCollectQueryData(q);
        }
        waitStop(1000);
        if (stop_) break;
        ++age;
        if (PdhCollectQueryData(q) != ERROR_SUCCESS) { age = 1000; continue; }
        DWORD bytes = 0, count = 0;
        PDH_STATUS st = PdhGetFormattedCounterArrayW(ctr, PDH_FMT_DOUBLE, &bytes, &count, nullptr);
        if (st != (PDH_STATUS)PDH_MORE_DATA || !bytes) continue;
        buf.resize(bytes);
        auto* items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(buf.data());
        if (PdhGetFormattedCounterArrayW(ctr, PDH_FMT_DOUBLE, &bytes, &count, items) != ERROR_SUCCESS) continue;
        double sum3d = 0, sumCompute = 0;
        for (DWORD i = 0; i < count; ++i) {
            const wchar_t* name = items[i].szName;
            if (!name) continue;
            if (haveLuid_ && !FindI(name, want)) continue;
            const wchar_t* et = FindI(name, L"engtype_");
            if (!et) continue;
            const wchar_t* type = et + 8;
            const double v = items[i].FmtValue.CStatus == ERROR_SUCCESS ? items[i].FmtValue.doubleValue : 0.0;
            if (_wcsnicmp(type, L"3d", 2) == 0 || _wcsnicmp(type, L"graphics", 8) == 0) sum3d += v;
            else if (_wcsnicmp(type, L"compute", 7) == 0 || _wcsnicmp(type, L"cuda", 4) == 0) sumCompute += v;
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
        if (const UnitRow* r = Lookup(kNvidia, std::size(kNvidia), name)) {
            u.units = r->units;
            u.groups = r->groups;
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
