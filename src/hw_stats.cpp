#include "hw_stats.h"
#include "cuda_driver.h"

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
    auto norm = [](const std::string& x) {
        std::string r;
        r.reserve(x.size());
        for (size_t i = 0; i < x.size();) {
            if (i + 3 <= x.size() && x[i] == '(' && (x[i + 1] == 'R' || x[i + 1] == 'r') && x[i + 2] == ')') { i += 3; continue; }
            if (i + 4 <= x.size() && x[i] == '(' && (x[i + 1] == 'T' || x[i + 1] == 't') && (x[i + 2] == 'M' || x[i + 2] == 'm') && x[i + 3] == ')') { i += 4; continue; }
            r.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(x[i]))));
            ++i;
        }
        return r;
    };
    return norm(s).find(norm(k)) != std::string::npos;
}

struct UnitRow {
    const char* key;
    int units, groups;
    const char* archName;
    int coresPerUnit, tensorPerUnit, rtPerUnit, l2CacheMB, l1PerUnitKB, memBusBits;
    int encodeEngines, decodeEngines, displayEngines;
    const char* memType;
    const char* displayOutputs;
    const char* maxDisplaySpec;
};

// Marketed unit counts by adapter name; the first matching row wins, so list specific & mobile/laptop names first.
const UnitRow kNvidiaMobile[] = { // Laptop / Mobile / Max-Q SKUs (checked before desktop table when mobile keyword present)
    // Blackwell Laptop (RTX 50xx Mobile)
    { "5090",      82,  6, "Blackwell",    128, 4, 1, 64, 128, 256, 3, 2, 4, "GDDR7",  "DP 2.1b / HDMI 2.1b",        "4K 240Hz · 8K 60Hz DSC" },
    { "5080",      60,  5, "Blackwell",    128, 4, 1, 64, 128, 256, 2, 2, 4, "GDDR7",  "DP 2.1b / HDMI 2.1b",        "4K 240Hz · 8K 60Hz DSC" },
    { "5070 Ti",   46,  4, "Blackwell",    128, 4, 1, 48, 128, 192, 2, 1, 4, "GDDR7",  "DP 2.1b / HDMI 2.1b",        "4K 240Hz · 8K 60Hz DSC" },
    { "5070",      36,  3, "Blackwell",    128, 4, 1, 32, 128, 128, 1, 1, 4, "GDDR7",  "DP 2.1b / HDMI 2.1b",        "4K 240Hz · 8K 60Hz DSC" },
    { "5060",      26,  3, "Blackwell",    128, 4, 1, 32, 128, 128, 1, 1, 4, "GDDR7",  "DP 2.1b / HDMI 2.1b",        "4K 240Hz · 8K 60Hz DSC" },
    // Ada Lovelace Laptop (RTX 40xx Mobile)
    { "4090",      76,  7, "Ada Lovelace", 128, 4, 1, 64, 128, 256, 2, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1a",        "4K 240Hz · 8K 60Hz DSC" },
    { "4080",      58,  5, "Ada Lovelace", 128, 4, 1, 48, 128, 192, 2, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1a",        "4K 240Hz · 8K 60Hz DSC" },
    { "4070",      36,  3, "Ada Lovelace", 128, 4, 1, 32, 128, 128, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1a",        "4K 240Hz · 8K 60Hz DSC" },
    { "4060",      24,  2, "Ada Lovelace", 128, 4, 1, 32, 128, 128, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1a",        "4K 240Hz · 8K 60Hz DSC" },
    { "4050",      20,  2, "Ada Lovelace", 128, 4, 1, 24, 128,  96, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1a",        "4K 240Hz · 8K 60Hz DSC" },
    // Ampere Laptop (RTX 30xx Mobile)
    { "3080 Ti",   58,  6, "Ampere",       128, 4, 1,  4, 128, 256, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    { "3080",      48,  6, "Ampere",       128, 4, 1,  4, 128, 256, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    { "3070 Ti",   46,  6, "Ampere",       128, 4, 1,  4, 128, 256, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    { "3070",      40,  5, "Ampere",       128, 4, 1,  4, 128, 256, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    { "3060",      30,  3, "Ampere",       128, 4, 1,  3, 128, 192, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    { "3050 Ti",   20,  2, "Ampere",       128, 4, 1,  2, 128, 128, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    { "3050",      16,  2, "Ampere",       128, 4, 1,  2, 128, 128, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    // Turing Mobile (RTX 20xx Mobile / Max-Q)
    { "2080 Super",48,  6, "Turing",        64, 8, 1,  4,  96, 256, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.0b",        "4K 144Hz · 8K 30Hz" },
    { "2080",      46,  6, "Turing",        64, 8, 1,  4,  96, 256, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.0b",        "4K 144Hz · 8K 30Hz" },
    { "2070 Super",40,  5, "Turing",        64, 8, 1,  4,  96, 256, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.0b",        "4K 144Hz · 8K 30Hz" },
    { "2070",      36,  4, "Turing",        64, 8, 1,  4,  96, 256, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.0b",        "4K 144Hz · 8K 30Hz" },
    { "2060",      30,  3, "Turing",        64, 8, 1,  3,  96, 192, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.0b",        "4K 144Hz · 8K 30Hz" },
};

const UnitRow kNvidia[] = {   // groups = GPCs (Desktop & Workstation)
    // Blackwell (RTX 50xx)
    { "5090",     170, 11, "Blackwell",    128, 4, 1, 96, 128, 512, 3, 2, 4, "GDDR7",  "DP 2.1b UHBR20 / HDMI 2.1b", "4K 480Hz · 8K 165Hz DSC · Dual-4K 240Hz" },
    { "5080",      84,  7, "Blackwell",    128, 4, 1, 64, 128, 256, 2, 2, 4, "GDDR7",  "DP 2.1b UHBR20 / HDMI 2.1b", "4K 480Hz · 8K 165Hz DSC · Dual-4K 240Hz" },
    { "5070 Ti",   70,  6, "Blackwell",    128, 4, 1, 48, 128, 256, 2, 1, 4, "GDDR7",  "DP 2.1b UHBR20 / HDMI 2.1b", "4K 480Hz · 8K 165Hz DSC · Dual-4K 240Hz" },
    { "5070",      48,  5, "Blackwell",    128, 4, 1, 48, 128, 192, 1, 1, 4, "GDDR7",  "DP 2.1b UHBR20 / HDMI 2.1b", "4K 480Hz · 8K 165Hz DSC · Dual-4K 240Hz" },
    { "5060 Ti",   36,  3, "Blackwell",    128, 4, 1, 32, 128, 128, 1, 1, 4, "GDDR7",  "DP 2.1b UHBR20 / HDMI 2.1b", "4K 480Hz · 8K 165Hz DSC · Dual-4K 240Hz" },
    { "5060",      30,  3, "Blackwell",    128, 4, 1, 32, 128, 128, 1, 1, 4, "GDDR7",  "DP 2.1b UHBR20 / HDMI 2.1b", "4K 480Hz · 8K 165Hz DSC · Dual-4K 240Hz" },
    // Ada Lovelace (RTX 40xx)
    { "4090",     128, 11, "Ada Lovelace", 128, 4, 1, 72, 128, 384, 2, 1, 4, "GDDR6X", "DP 1.4a / HDMI 2.1a",        "4K 240Hz · 8K 60Hz DSC" },
    { "4080 Super",80,  7, "Ada Lovelace", 128, 4, 1, 64, 128, 256, 2, 1, 4, "GDDR6X", "DP 1.4a / HDMI 2.1a",        "4K 240Hz · 8K 60Hz DSC" },
    { "4080",      76,  7, "Ada Lovelace", 128, 4, 1, 64, 128, 256, 2, 1, 4, "GDDR6X", "DP 1.4a / HDMI 2.1a",        "4K 240Hz · 8K 60Hz DSC" },
    { "4070 Ti Super",66,6,"Ada Lovelace", 128, 4, 1, 48, 128, 256, 2, 1, 4, "GDDR6X", "DP 1.4a / HDMI 2.1a",        "4K 240Hz · 8K 60Hz DSC" },
    { "4070 Ti",   60,  5, "Ada Lovelace", 128, 4, 1, 48, 128, 192, 2, 1, 4, "GDDR6X", "DP 1.4a / HDMI 2.1a",        "4K 240Hz · 8K 60Hz DSC" },
    { "4070 Super",56,  5, "Ada Lovelace", 128, 4, 1, 48, 128, 192, 1, 1, 4, "GDDR6X", "DP 1.4a / HDMI 2.1a",        "4K 240Hz · 8K 60Hz DSC" },
    { "4070",      46,  4, "Ada Lovelace", 128, 4, 1, 36, 128, 192, 1, 1, 4, "GDDR6X", "DP 1.4a / HDMI 2.1a",        "4K 240Hz · 8K 60Hz DSC" },
    { "4060 Ti",   34,  3, "Ada Lovelace", 128, 4, 1, 32, 128, 128, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1a",        "4K 240Hz · 8K 60Hz DSC" },
    { "4060",      24,  3, "Ada Lovelace", 128, 4, 1, 24, 128, 128, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1a",        "4K 240Hz · 8K 60Hz DSC" },
    { "4050",      20,  2, "Ada Lovelace", 128, 4, 1, 24, 128,  96, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1a",        "4K 240Hz · 8K 60Hz DSC" },
    // Ampere (RTX 30xx)
    { "3090 Ti",   84,  7, "Ampere",       128, 4, 1,  6, 128, 384, 1, 1, 4, "GDDR6X", "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    { "3090",      82,  7, "Ampere",       128, 4, 1,  6, 128, 384, 1, 1, 4, "GDDR6X", "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    { "3080 Ti",   80,  7, "Ampere",       128, 4, 1,  6, 128, 384, 1, 1, 4, "GDDR6X", "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    { "3080",      68,  6, "Ampere",       128, 4, 1,  5, 128, 320, 1, 1, 4, "GDDR6X", "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    { "3070 Ti",   48,  6, "Ampere",       128, 4, 1,  4, 128, 256, 1, 1, 4, "GDDR6X", "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    { "3070",      46,  6, "Ampere",       128, 4, 1,  4, 128, 256, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    { "3060 Ti",   38,  5, "Ampere",       128, 4, 1,  4, 128, 256, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    { "3060",      28,  3, "Ampere",       128, 4, 1,  3, 128, 192, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    { "3050",      20,  2, "Ampere",       128, 4, 1,  2, 128, 128, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    // Turing (RTX 20xx / GTX 16xx)
    { "2080 Ti",   68,  6, "Turing",        64, 8, 1,  6,  96, 352, 1, 2, 4, "GDDR6",  "DP 1.4a / HDMI 2.0b",        "4K 144Hz · 8K 30Hz" },
    { "2080 Super",48,  6, "Turing",        64, 8, 1,  4,  96, 256, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.0b",        "4K 144Hz · 8K 30Hz" },
    { "2080",      46,  6, "Turing",        64, 8, 1,  4,  96, 256, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.0b",        "4K 144Hz · 8K 30Hz" },
    { "2070 Super",40,  5, "Turing",        64, 8, 1,  4,  96, 256, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.0b",        "4K 144Hz · 8K 30Hz" },
    { "2070",      36,  4, "Turing",        64, 8, 1,  4,  96, 256, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.0b",        "4K 144Hz · 8K 30Hz" },
    { "2060 Super",34,  3, "Turing",        64, 8, 1,  4,  96, 256, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.0b",        "4K 144Hz · 8K 30Hz" },
    { "2060",      30,  3, "Turing",        64, 8, 1,  3,  96, 192, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.0b",        "4K 144Hz · 8K 30Hz" },
    { "1660 Ti",   24,  3, "Turing",        64, 0, 0,  2,  96, 192, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.0b",        "4K 144Hz · 8K 30Hz" },
    { "1660 Super",22,  3, "Turing",        64, 0, 0,  2,  96, 192, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.0b",        "4K 144Hz · 8K 30Hz" },
    { "1660",      22,  3, "Turing",        64, 0, 0,  2,  96, 192, 1, 1, 4, "GDDR5",  "DP 1.4a / HDMI 2.0b",        "4K 144Hz · 8K 30Hz" },
    { "1650",      14,  2, "Turing",        64, 0, 0,  1,  96, 128, 1, 1, 4, "GDDR5",  "DP 1.4a / HDMI 2.0b",        "4K 144Hz · 8K 30Hz" },
    // Pascal (GTX 10xx)
    { "1080 Ti",   28,  6, "Pascal",       128, 0, 0,  3,  96, 352, 2, 1, 4, "GDDR5X", "DP 1.4 / HDMI 2.0b",         "4K 120Hz · 8K 30Hz" },
    { "1080",      20,  4, "Pascal",       128, 0, 0,  2,  96, 256, 2, 1, 4, "GDDR5X", "DP 1.4 / HDMI 2.0b",         "4K 120Hz · 8K 30Hz" },
    { "1070 Ti",   19,  4, "Pascal",       128, 0, 0,  2,  96, 256, 2, 1, 4, "GDDR5",  "DP 1.4 / HDMI 2.0b",         "4K 120Hz · 8K 30Hz" },
    { "1070",      15,  3, "Pascal",       128, 0, 0,  2,  96, 256, 2, 1, 4, "GDDR5",  "DP 1.4 / HDMI 2.0b",         "4K 120Hz · 8K 30Hz" },
    { "1060",      10,  2, "Pascal",       128, 0, 0,  2,  96, 192, 1, 1, 4, "GDDR5",  "DP 1.4 / HDMI 2.0b",         "4K 120Hz · 8K 30Hz" },
    { "1050 Ti",    6,  2, "Pascal",       128, 0, 0,  1,  96, 128, 1, 1, 4, "GDDR5",  "DP 1.4 / HDMI 2.0b",         "4K 120Hz · 8K 30Hz" },
    { "1050",       5,  2, "Pascal",       128, 0, 0,  1,  96, 128, 1, 1, 4, "GDDR5",  "DP 1.4 / HDMI 2.0b",         "4K 120Hz · 8K 30Hz" },
    // Maxwell (GTX 9xx)
    { "980 Ti",    22,  6, "Maxwell",      128, 0, 0,  3,  96, 384, 2, 1, 4, "GDDR5",  "DP 1.2 / HDMI 2.0",          "4K 60Hz · 5K 60Hz" },
    { "980",       16,  4, "Maxwell",      128, 0, 0,  2,  96, 256, 2, 1, 4, "GDDR5",  "DP 1.2 / HDMI 2.0",          "4K 60Hz · 5K 60Hz" },
    { "970",       13,  4, "Maxwell",      128, 0, 0,  2,  96, 256, 2, 1, 4, "GDDR5",  "DP 1.2 / HDMI 2.0",          "4K 60Hz · 5K 60Hz" },
    { "960",        8,  2, "Maxwell",      128, 0, 0,  1,  96, 128, 1, 1, 4, "GDDR5",  "DP 1.2 / HDMI 2.0",          "4K 60Hz · 5K 60Hz" },
    { "950",        6,  2, "Maxwell",      128, 0, 0,  1,  96, 128, 1, 1, 4, "GDDR5",  "DP 1.2 / HDMI 2.0",          "4K 60Hz · 5K 60Hz" },
    // Data Center / Workstation
    { "H200",     132,  8, "Hopper",       128, 4, 0, 50, 256,6144, 0, 7, 0, "HBM3e",  "None",                       "Headless Compute" },
    { "H100",     132,  8, "Hopper",       128, 4, 0, 50, 256,5120, 0, 7, 0, "HBM3",   "None",                       "Headless Compute" },
    { "A100",     108,  8, "Ampere",        64, 4, 0, 40, 192,5120, 0, 5, 0, "HBM2e",  "None",                       "Headless Compute" },
};
const UnitRow kAmd[] = {      // CUs, groups = Shader Engines
    // RDNA 4 (RX 9000)
    { "9070 XT",   64,  4, "RDNA 4",        64, 2, 1, 64, 128, 256, 2, 2, 4, "GDDR6",  "DP 2.1a / HDMI 2.1b",        "4K 480Hz · 8K 165Hz DSC" },
    { "9070",      56,  4, "RDNA 4",        64, 2, 1, 64, 128, 256, 2, 2, 4, "GDDR6",  "DP 2.1a / HDMI 2.1b",        "4K 480Hz · 8K 165Hz DSC" },
    { "9060 XT",   32,  2, "RDNA 4",        64, 2, 1, 32, 128, 128, 1, 1, 4, "GDDR6",  "DP 2.1a / HDMI 2.1b",        "4K 240Hz · 8K 60Hz DSC" },
    { "9060",      32,  2, "RDNA 4",        64, 2, 1, 32, 128, 128, 1, 1, 4, "GDDR6",  "DP 2.1a / HDMI 2.1b",        "4K 240Hz · 8K 60Hz DSC" },
    // RDNA 3 / 3.5 Mobile (RX 7000M/S) — listed before desktop RX 7000
    { "7900M",     72,  4, "RDNA 3",        64, 2, 1, 64, 128, 256, 2, 2, 4, "GDDR6",  "DP 2.1 / HDMI 2.1a",         "4K 240Hz · 8K 60Hz" },
    { "7700S",     32,  2, "RDNA 3",        64, 2, 1, 32, 128, 128, 1, 1, 4, "GDDR6",  "DP 2.1 / HDMI 2.1a",         "4K 240Hz · 8K 60Hz" },
    { "7600M XT",  32,  2, "RDNA 3",        64, 2, 1, 32, 128, 128, 1, 1, 4, "GDDR6",  "DP 2.1 / HDMI 2.1a",         "4K 240Hz · 8K 60Hz" },
    { "7600S",     28,  2, "RDNA 3",        64, 2, 1, 32, 128, 128, 1, 1, 4, "GDDR6",  "DP 2.1 / HDMI 2.1a",         "4K 240Hz · 8K 60Hz" },
    { "7600M",     28,  2, "RDNA 3",        64, 2, 1, 32, 128, 128, 1, 1, 4, "GDDR6",  "DP 2.1 / HDMI 2.1a",         "4K 240Hz · 8K 60Hz" },
    // RDNA 3 / 3.5 (RX 7000 & Radeon 700M/800M/8060S)
    { "7900 XTX",  96,  6, "RDNA 3",        64, 2, 1, 96, 128, 384, 2, 2, 4, "GDDR6",  "DP 2.1 / HDMI 2.1a",         "4K 480Hz · 8K 165Hz" },
    { "7900 XT",   84,  6, "RDNA 3",        64, 2, 1, 80, 128, 320, 2, 2, 4, "GDDR6",  "DP 2.1 / HDMI 2.1a",         "4K 480Hz · 8K 165Hz" },
    { "7900 GRE",  80,  6, "RDNA 3",        64, 2, 1, 64, 128, 256, 2, 2, 4, "GDDR6",  "DP 2.1 / HDMI 2.1a",         "4K 480Hz · 8K 165Hz" },
    { "7800 XT",   60,  4, "RDNA 3",        64, 2, 1, 64, 128, 256, 2, 2, 4, "GDDR6",  "DP 2.1 / HDMI 2.1a",         "4K 480Hz · 8K 165Hz" },
    { "7700 XT",   54,  3, "RDNA 3",        64, 2, 1, 48, 128, 192, 2, 2, 4, "GDDR6",  "DP 2.1 / HDMI 2.1a",         "4K 480Hz · 8K 165Hz" },
    { "7600",      32,  2, "RDNA 3",        64, 2, 1, 32, 128, 128, 1, 1, 4, "GDDR6",  "DP 2.1 / HDMI 2.1a",         "4K 480Hz · 8K 165Hz" },
    { "8060S",     40,  2, "RDNA 3.5",      64, 2, 1, 32, 128, 256, 2, 2, 4, "Unified LPDDR5X", "DP 2.1 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    { "8050S",     32,  2, "RDNA 3.5",      64, 2, 1, 32, 128, 256, 2, 2, 4, "Unified LPDDR5X", "DP 2.1 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    { "890M",      16,  2, "RDNA 3.5",      64, 2, 1,  4, 128, 128, 1, 1, 4, "Unified LPDDR5X", "DP 2.1 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    { "880M",      12,  1, "RDNA 3.5",      64, 2, 1,  4, 128, 128, 1, 1, 4, "Unified LPDDR5X", "DP 2.1 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    { "860M",       8,  1, "RDNA 3.5",      64, 2, 1,  2, 128, 128, 1, 1, 4, "Unified LPDDR5X", "DP 2.1 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    { "840M",       4,  1, "RDNA 3.5",      64, 2, 1,  2, 128, 128, 1, 1, 4, "Unified LPDDR5X", "DP 2.1 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    { "780M",      12,  1, "RDNA 3",        64, 2, 1,  4, 128, 128, 1, 1, 4, "Unified LPDDR5X", "DP 2.1 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    { "760M",       8,  1, "RDNA 3",        64, 2, 1,  2, 128, 128, 1, 1, 4, "Unified LPDDR5X", "DP 2.1 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    { "740M",       4,  1, "RDNA 3",        64, 2, 1,  2, 128, 128, 1, 1, 4, "Unified LPDDR5X", "DP 2.1 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    // RDNA 2 Mobile (RX 6000M) — listed before desktop RX 6000
    { "6850M XT",  40,  2, "RDNA 2",        64, 0, 1, 96, 128, 192, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    { "6800M",     40,  2, "RDNA 2",        64, 0, 1, 96, 128, 192, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    { "6700M",     36,  2, "RDNA 2",        64, 0, 1, 80, 128, 160, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    { "6600M",     28,  2, "RDNA 2",        64, 0, 1, 32, 128, 128, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    // RDNA 2 (RX 6000)
    { "6950",      80,  4, "RDNA 2",        64, 0, 1,128, 128, 256, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    { "6900",      80,  4, "RDNA 2",        64, 0, 1,128, 128, 256, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    { "6800 XT",   72,  4, "RDNA 2",        64, 0, 1,128, 128, 256, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    { "6800",      60,  4, "RDNA 2",        64, 0, 1,128, 128, 256, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    { "6750",      40,  2, "RDNA 2",        64, 0, 1, 96, 128, 192, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    { "6700",      40,  2, "RDNA 2",        64, 0, 1, 96, 128, 192, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    { "6650",      32,  2, "RDNA 2",        64, 0, 1, 32, 128, 128, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    { "6600 XT",   32,  2, "RDNA 2",        64, 0, 1, 32, 128, 128, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    { "6600",      28,  2, "RDNA 2",        64, 0, 1, 32, 128, 128, 1, 1, 4, "GDDR6",  "DP 1.4a / HDMI 2.1",         "4K 240Hz · 8K 60Hz DSC" },
    { "6500",      16,  1, "RDNA 2",        64, 0, 1, 16, 128,  64, 0, 0, 2, "GDDR6",  "DP 1.4a / HDMI 2.1",         "4K 120Hz · 8K 60Hz DSC" },
    { "680M",      12,  1, "RDNA 2",        64, 0, 1,  2, 128, 128, 1, 1, 4, "Unified LPDDR5",  "DP 1.4a / HDMI 2.1", "4K 120Hz · 8K 60Hz" },
    { "660M",       6,  1, "RDNA 2",        64, 0, 1,  1, 128, 128, 1, 1, 4, "Unified LPDDR5",  "DP 1.4a / HDMI 2.1", "4K 120Hz · 8K 60Hz" },
    { "610M",       2,  1, "RDNA 2",        64, 0, 1,  1, 128, 128, 1, 1, 4, "Unified DDR5",    "DP 2.0 / HDMI 2.1",  "4K 120Hz · 8K 60Hz" },
    // RDNA 1 (RX 5000)
    { "5700 XT",   40,  2, "RDNA 1",        64, 0, 0,  4, 128, 256, 1, 1, 4, "GDDR6",  "DP 1.4 / HDMI 2.0b",         "4K 144Hz · 8K 30Hz" },
    { "5700",      36,  2, "RDNA 1",        64, 0, 0,  4, 128, 256, 1, 1, 4, "GDDR6",  "DP 1.4 / HDMI 2.0b",         "4K 144Hz · 8K 30Hz" },
    { "5600",      36,  2, "RDNA 1",        64, 0, 0,  3, 128, 192, 1, 1, 4, "GDDR6",  "DP 1.4 / HDMI 2.0b",         "4K 144Hz · 8K 30Hz" },
    { "5500",      22,  2, "RDNA 1",        64, 0, 0,  2, 128, 128, 1, 1, 4, "GDDR6",  "DP 1.4 / HDMI 2.0b",         "4K 144Hz · 8K 30Hz" },
    // GCN (Vega / Polaris)
    { "Radeon VII",60,  4, "GCN",           64, 0, 0,  4,  64,4096, 1, 1, 4, "HBM2",   "DP 1.4 / HDMI 2.0b",         "4K 120Hz" },
    { "Vega 64",   64,  4, "GCN",           64, 0, 0,  4,  64,2048, 1, 1, 4, "HBM2",   "DP 1.4 / HDMI 2.0b",         "4K 120Hz" },
    { "Vega 56",   56,  4, "GCN",           64, 0, 0,  4,  64,2048, 1, 1, 4, "HBM2",   "DP 1.4 / HDMI 2.0b",         "4K 120Hz" },
    { "590",       36,  4, "GCN",           64, 0, 0,  2,  64, 256, 1, 1, 4, "GDDR5",  "DP 1.4 / HDMI 2.0b",         "4K 120Hz" },
    { "580",       36,  4, "GCN",           64, 0, 0,  2,  64, 256, 1, 1, 4, "GDDR5",  "DP 1.4 / HDMI 2.0b",         "4K 120Hz" },
    { "570",       32,  4, "GCN",           64, 0, 0,  2,  64, 256, 1, 1, 4, "GDDR5",  "DP 1.4 / HDMI 2.0b",         "4K 120Hz" },
    { "480",       36,  4, "GCN",           64, 0, 0,  2,  64, 256, 1, 1, 4, "GDDR5",  "DP 1.4 / HDMI 2.0b",         "4K 120Hz" },
    { "Vega 11",   11,  1, "GCN",           64, 0, 0,  1,  64, 128, 1, 1, 4, "System DDR4", "DP 1.4 / HDMI 2.0b",     "4K 60Hz" },
    { "Vega 8",     8,  1, "GCN",           64, 0, 0,  1,  64, 128, 1, 1, 4, "System DDR4", "DP 1.4 / HDMI 2.0b",     "4K 60Hz" },
    { "Vega 7",     7,  1, "GCN",           64, 0, 0,  1,  64, 128, 1, 1, 4, "System DDR4", "DP 1.4 / HDMI 2.0b",     "4K 60Hz" },
    { "Vega 6",     6,  1, "GCN",           64, 0, 0,  1,  64, 128, 1, 1, 4, "System DDR4", "DP 1.4 / HDMI 2.0b",     "4K 60Hz" },
    { "Vega 3",     3,  1, "GCN",           64, 0, 0,  1,  64, 128, 1, 1, 4, "System DDR4", "DP 1.4 / HDMI 2.0b",     "4K 60Hz" },
    { "Vega",       8,  1, "GCN",           64, 0, 0,  1,  64, 128, 1, 1, 4, "System DDR4", "DP 1.4 / HDMI 2.0b",     "4K 60Hz" },
};
const UnitRow kIntel[] = {    // Xe-cores / Subslices, groups = Render Slices
    // Xe2 Battlemage (Arc B-series & Lunar Lake / Arrow Lake iGPU)
    { "B580",      20,  5, "Xe2 Battlemage",128, 8, 1, 18, 256, 192, 2, 2, 4, "GDDR6",           "DP 2.1 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    { "B570",      18,  5, "Xe2 Battlemage",128, 8, 1, 18, 256, 160, 2, 2, 4, "GDDR6",           "DP 2.1 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    { "140V",       8,  2, "Xe2 Lunar Lake",128, 8, 1,  8, 256, 128, 2, 2, 4, "Unified LPDDR5X", "DP 2.1 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    { "140T",       8,  2, "Xe-LPG+",       128, 8, 1,  8, 192, 128, 2, 2, 4, "Unified LPDDR5X", "DP 2.1 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    { "130V",       7,  2, "Xe2 Lunar Lake",128, 8, 1,  8, 256, 128, 2, 2, 4, "Unified LPDDR5X", "DP 2.1 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    { "130T",       7,  2, "Xe-LPG+",       128, 8, 1,  8, 192, 128, 2, 2, 4, "Unified LPDDR5X", "DP 2.1 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    { "Arc 140",    8,  2, "Xe2 Battlemage",128, 8, 1,  8, 256, 128, 2, 2, 4, "Unified LPDDR5X", "DP 2.1 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    { "Arc 130",    7,  2, "Xe2 Battlemage",128, 8, 1,  8, 256, 128, 2, 2, 4, "Unified LPDDR5X", "DP 2.1 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    // Xe-HPG Alchemist Mobile (Arc A-series Mobile) — listed before desktop Arc A-series
    { "A770M",     32,  8, "Xe-HPG Alchemist",128,16,1,16, 192, 256, 2, 2, 4, "GDDR6",           "DP 2.0 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    { "A730M",     24,  6, "Xe-HPG Alchemist",128,16,1,12, 192, 192, 2, 2, 4, "GDDR6",           "DP 2.0 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    { "A550M",     16,  4, "Xe-HPG Alchemist",128,16,1, 8, 192, 128, 2, 2, 4, "GDDR6",           "DP 2.0 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    { "A370M",      8,  2, "Xe-HPG Alchemist",128,16,1, 4, 192,  64, 2, 2, 4, "GDDR6",           "DP 2.0 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    { "A350M",      6,  2, "Xe-HPG Alchemist",128,16,1, 4, 192,  64, 2, 2, 4, "GDDR6",           "DP 2.0 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    // Xe-HPG Alchemist (Arc A-series)
    { "A770",      32,  8, "Xe-HPG Alchemist",128,16,1,16, 192, 256, 2, 2, 4, "GDDR6",           "DP 2.0 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    { "A750",      28,  7, "Xe-HPG Alchemist",128,16,1,16, 192, 256, 2, 2, 4, "GDDR6",           "DP 2.0 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    { "A580",      24,  6, "Xe-HPG Alchemist",128,16,1, 8, 192, 256, 2, 2, 4, "GDDR6",           "DP 2.0 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    { "A380",       8,  2, "Xe-HPG Alchemist",128,16,1, 4, 192,  96, 2, 2, 4, "GDDR6",           "DP 2.0 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    { "A310",       6,  2, "Xe-HPG Alchemist",128,16,1, 4, 192,  64, 2, 2, 4, "GDDR6",           "DP 2.0 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    // Intel UHD / Iris Xe iGPUs
    { "Iris Xe",          6,  1, "Xe-LP (96 EU)",  128, 0, 0,  4,  64, 128, 2, 2, 4, "Unified LPDDR5X", "DP 1.4 / HDMI 2.0b","4K 120Hz · 8K 60Hz" },
    { "Iris",             6,  1, "Xe-LP",          128, 0, 0,  4,  64, 128, 2, 2, 4, "Unified LPDDR5X", "DP 1.4 / HDMI 2.0b","4K 120Hz · 8K 60Hz" },
    { "UHD Graphics 770", 2,  1, "Xe-LP (32 EU)",  128, 0, 0,  2,  64, 128, 2, 2, 4, "System DDR5/4",   "DP 1.4a / HDMI 2.1","4K 60Hz · 8K 60Hz" },
    { "UHD 770",          2,  1, "Xe-LP (32 EU)",  128, 0, 0,  2,  64, 128, 2, 2, 4, "System DDR5/4",   "DP 1.4a / HDMI 2.1","4K 60Hz · 8K 60Hz" },
    { "UHD Graphics 750", 2,  1, "Xe-LP (32 EU)",  128, 0, 0,  2,  64, 128, 2, 2, 4, "System DDR4",     "DP 1.4 / HDMI 2.0b","4K 60Hz" },
    { "UHD 750",          2,  1, "Xe-LP (32 EU)",  128, 0, 0,  2,  64, 128, 2, 2, 4, "System DDR4",     "DP 1.4 / HDMI 2.0b","4K 60Hz" },
    { "UHD Graphics 730", 2,  1, "Xe-LP (24 EU)",   96, 0, 0,  2,  64, 128, 2, 2, 4, "System DDR5/4",   "DP 1.4a / HDMI 2.1","4K 60Hz" },
    { "UHD 730",          2,  1, "Xe-LP (24 EU)",   96, 0, 0,  2,  64, 128, 2, 2, 4, "System DDR5/4",   "DP 1.4a / HDMI 2.1","4K 60Hz" },
    { "UHD Graphics 710", 1,  1, "Xe-LP (16 EU)",  128, 0, 0,  1,  64, 128, 1, 1, 4, "System DDR5/4",   "DP 1.4a / HDMI 2.1","4K 60Hz" },
    { "UHD 710",          1,  1, "Xe-LP (16 EU)",  128, 0, 0,  1,  64, 128, 1, 1, 4, "System DDR5/4",   "DP 1.4a / HDMI 2.1","4K 60Hz" },
    { "UHD Graphics 630", 3,  1, "Gen9.5 (24 EU)",  64, 0, 0,  1,  64, 128, 1, 1, 3, "System DDR4",     "DP 1.2 / HDMI 1.4", "4K 60Hz" },
    { "UHD 630",          3,  1, "Gen9.5 (24 EU)",  64, 0, 0,  1,  64, 128, 1, 1, 3, "System DDR4",     "DP 1.2 / HDMI 1.4", "4K 60Hz" },
    { "UHD Graphics 620", 3,  1, "Gen9.5 (24 EU)",  64, 0, 0,  1,  64, 128, 1, 1, 3, "System DDR4",     "DP 1.2 / HDMI 1.4", "4K 60Hz" },
    { "UHD 620",          3,  1, "Gen9.5 (24 EU)",  64, 0, 0,  1,  64, 128, 1, 1, 3, "System DDR4",     "DP 1.2 / HDMI 1.4", "4K 60Hz" },
    { "Arc",        8,  2, "Xe-LPG iGPU",    128, 0, 1,  4, 192, 128, 2, 2, 4, "Unified LPDDR5X", "DP 2.1 / HDMI 2.1", "4K 240Hz · 8K 60Hz" },
    { "UHD",        2,  1, "Xe-LP",          128, 0, 0,  2,  64, 128, 2, 2, 4, "System DDR",      "DP 1.4 / HDMI 2.0b","4K 60Hz" },
};
const UnitRow kQualcomm[] = { // SPs, groups = Shader Clusters
    { "X1-85",     12,  3, "Adreno",        128, 0, 0,  3, 128, 128, 1, 1, 3, "Unified LPDDR5X", "DP 1.4",            "4K 120Hz" },
    { "X Elite",   12,  3, "Adreno",        128, 0, 0,  3, 128, 128, 1, 1, 3, "Unified LPDDR5X", "DP 1.4",            "4K 120Hz" },
    { "X1-45",      8,  2, "Adreno",        128, 0, 0,  2, 128, 128, 1, 1, 3, "Unified LPDDR5X", "DP 1.4",            "4K 120Hz" },
    { "X Plus",     8,  2, "Adreno",        128, 0, 0,  2, 128, 128, 1, 1, 3, "Unified LPDDR5X", "DP 1.4",            "4K 120Hz" },
    { "Adreno",     8,  2, "Adreno",        128, 0, 0,  2, 128, 128, 1, 1, 3, "Unified LPDDR5X", "DP 1.4",            "4K 120Hz" },
};

const UnitRow* Lookup(const UnitRow* t, size_t n, const std::string& name)
{
    for (size_t i = 0; i < n; ++i) if (Has(name, t[i].key)) return &t[i];
    return nullptr;
}

void ApplyRow(GpuUnits& u, const UnitRow& r)
{
    u.units = r.units;
    u.groups = r.groups;
    u.archName = r.archName;
    u.coresPerUnit = r.coresPerUnit;
    u.tensorPerUnit = r.tensorPerUnit;
    u.rtPerUnit = r.rtPerUnit;
    u.l2CacheMB = r.l2CacheMB;
    u.l1PerUnitKB = r.l1PerUnitKB;
    u.memBusBits = r.memBusBits;
    u.encodeEngines = r.encodeEngines;
    u.decodeEngines = r.decodeEngines;
    u.displayEngines = r.displayEngines;
    u.memType = r.memType;
    u.displayOutputs = r.displayOutputs;
    u.maxDisplaySpec = r.maxDisplaySpec;
}
void TryApplyLiveCudaSpecs(GpuUnits& u, const std::string& model)
{
    const auto& cu = CudaDriver::Instance();
    if (!cu.Ok()) return;
    const auto& api = cu.Api();
    if (!api.cuDeviceGetCount || !api.cuDeviceGet || !api.cuDeviceGetName || !api.cuDeviceGetAttribute) return;

    int count = 0;
    if (api.cuDeviceGetCount(&count) != CUDA_SUCCESS || count <= 0) return;

    auto norm = [](const std::string& s) {
        std::string r;
        r.reserve(s.size());
        for (unsigned char c : s) {
            if (std::isalnum(c)) r.push_back(static_cast<char>(std::tolower(c)));
        }
        return r;
    };
    const std::string want = norm(model);
    if (want.empty()) return;

    for (int i = 0; i < count; ++i) {
        CUdevice dev = 0;
        if (api.cuDeviceGet(&dev, i) != CUDA_SUCCESS) continue;
        char devName[256] = {};
        if (api.cuDeviceGetName(devName, static_cast<int>(sizeof(devName)), dev) != CUDA_SUCCESS) continue;
        const std::string got = norm(devName);
        if (got.empty()) continue;

        // Require exact normalized match (or same laptop/desktop class containment) so synthetic queries don't cross-match
        const bool sameClass = (Has(model, "laptop") == Has(devName, "laptop")) &&
                               (Has(model, "mobile") == Has(devName, "mobile"));
        if (!sameClass) continue;
        if (got != want && got.find(want) == std::string::npos && want.find(got) == std::string::npos) continue;

        int sms = 0, l2Bytes = 0, busBits = 0;
        constexpr int kCuAttrMultiprocessorCount = 16;
        constexpr int kCuAttrGlobalMemBusWidth   = 37;
        constexpr int kCuAttrL2CacheSize         = 38;
        if (api.cuDeviceGetAttribute(&sms, kCuAttrMultiprocessorCount, dev) == CUDA_SUCCESS && sms > 0) {
            u.units = sms;
            u.exact = true;
        }
        if (api.cuDeviceGetAttribute(&l2Bytes, kCuAttrL2CacheSize, dev) == CUDA_SUCCESS && l2Bytes > 0) {
            u.l2CacheMB = std::max(1, static_cast<int>(std::lround(static_cast<double>(l2Bytes) / (1024.0 * 1024.0))));
        }
        if (api.cuDeviceGetAttribute(&busBits, kCuAttrGlobalMemBusWidth, dev) == CUDA_SUCCESS && busBits > 0) {
            u.memBusBits = busBits;
        }
        return;
    }
}
} // namespace

GpuUnits QueryGpuUnits(const std::string& vendor, const std::string& model, uint64_t vramMB)
{
    GpuUnits u;
    const std::string name = vendor + " " + model;
    if (vendor == "NVIDIA" || Has(name, "NVIDIA") || Has(name, "GeForce") || Has(name, "RTX ") || Has(name, "GTX ")) {
        u.unitName = "SMs";
        u.groupName = "GPCs";
        u.mediaEngine = "NVENC / NVDEC";
        u.archName = "NVIDIA";
        u.coresPerUnit = 128;
        u.l1PerUnitKB = 128;
        u.encodeEngines = 1;
        u.decodeEngines = 1;
        u.displayEngines = 4;
        u.displayOutputs = "DP 1.4a / HDMI 2.1";
        u.maxDisplaySpec = "4K 240Hz · 8K 60Hz DSC";
        u.memType = "GDDR6";
        const bool isMobile = Has(name, "Laptop") || Has(name, "Mobile") || Has(name, "Max-Q");
        const UnitRow* r = isMobile ? Lookup(kNvidiaMobile, std::size(kNvidiaMobile), name) : nullptr;
        if (!r) r = Lookup(kNvidia, std::size(kNvidia), name);
        if (r) {
            ApplyRow(u, *r);
            // RTX 3080 12GB desktop variant has 70 SMs & 384-bit bus vs 10GB (68 SMs / 320-bit)
            if (!isMobile && std::strcmp(r->key, "3080") == 0 && (Has(name, "12GB") || vramMB > 11000)) {
                u.units = 70;
                u.memBusBits = 384;
                u.l2CacheMB = 6;
            }
            TryApplyLiveCudaSpecs(u, model);
            return u;
        }
        TryApplyLiveCudaSpecs(u, model);
        if (u.exact) {
            u.groups = std::max(1, u.units / 12);
            return u;
        }
    } else if (vendor == "AMD" || Has(name, "AMD") || Has(name, "Radeon")) {
        u.unitName = "CUs";
        u.groupName = "Shader Engines";
        u.mediaEngine = "VCN";
        u.archName = "RDNA";
        u.coresPerUnit = 64;
        u.l1PerUnitKB = 128;
        u.encodeEngines = 1;
        u.decodeEngines = 1;
        u.displayEngines = 4;
        u.displayOutputs = "DP 2.1 / HDMI 2.1a";
        u.maxDisplaySpec = "4K 240Hz · 8K 60Hz DSC";
        u.memType = vramMB <= 2048 ? "Unified LPDDR5X" : "GDDR6";
        if (const UnitRow* r = Lookup(kAmd, std::size(kAmd), name)) {
            ApplyRow(u, *r);
            return u;
        }
        // Generic Ryzen 7000/9000 Desktop cIOD iGPU ("AMD Radeon(TM) Graphics" with <= 2GB carved-out UMA)
        if (vramMB <= 2048 && !Has(name, "RX ")) {
            u.units = 2;
            u.groups = 1;
            u.archName = "RDNA 2 iGPU";
            u.coresPerUnit = 64;
            u.tensorPerUnit = 0;
            u.rtPerUnit = 1;
            u.l2CacheMB = 1;
            u.l1PerUnitKB = 128;
            u.memBusBits = 128;
            u.encodeEngines = 1;
            u.decodeEngines = 1;
            u.displayEngines = 4;
            u.memType = "Unified DDR5";
            u.displayOutputs = "DP 2.0 / HDMI 2.1";
            u.maxDisplaySpec = "4K 120Hz · 8K 60Hz";
            return u;
        }
    } else if (vendor == "Intel" || Has(name, "Intel") || Has(name, "Arc") || Has(name, "Iris") || Has(name, "UHD")) {
        u.unitName = "Xe-cores";
        u.groupName = "Render Slices";
        u.mediaEngine = "QuickSync AV1";
        u.archName = "Xe";
        u.coresPerUnit = 128;
        u.l1PerUnitKB = 192;
        u.encodeEngines = 2;
        u.decodeEngines = 2;
        u.displayEngines = 4;
        u.displayOutputs = "DP 2.1 / HDMI 2.1";
        u.maxDisplaySpec = "4K 240Hz · 8K 60Hz";
        u.memType = "Unified LPDDR5X";
        if (const UnitRow* r = Lookup(kIntel, std::size(kIntel), name)) {
            ApplyRow(u, *r);
            return u;
        }
    } else if (vendor == "Qualcomm" || Has(name, "Qualcomm") || Has(name, "Adreno")) {
        u.unitName = "SPs";
        u.groupName = "Shader Clusters";
        u.mediaEngine = "Adreno VPU";
        u.archName = "Adreno";
        u.coresPerUnit = 128;
        u.l1PerUnitKB = 128;
        u.memBusBits = 128;
        u.encodeEngines = 1;
        u.decodeEngines = 1;
        u.displayEngines = 3;
        u.displayOutputs = "DP 1.4";
        u.maxDisplaySpec = "4K 120Hz";
        u.memType = "Unified LPDDR5X";
        if (const UnitRow* r = Lookup(kQualcomm, std::size(kQualcomm), name)) {
            ApplyRow(u, *r);
            return u;
        }
    } else {
        u.groupName = "Clusters";
        u.mediaEngine = "Media Engine";
        u.archName = "GPU";
        u.encodeEngines = 1;
        u.decodeEngines = 1;
        u.displayEngines = 4;
        u.memType = vramMB > 0 ? "GDDR6" : "Shared";
    }
    // Unknown part: scale with video memory so a big card still looks big.
    u.units = std::clamp((int)std::lround(vramMB / 1024.0 * 5.0), 8, 96);
    u.groups = std::max(1, u.units / 12);
    u.l2CacheMB = std::max(2, u.units / 4);
    u.memBusBits = vramMB >= 12288 ? 256 : (vramMB >= 6144 ? 192 : 128);
    return u;
}
