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

struct UnitRow {
    const char* key;
    int units, groups;
    const char* archName;
    int coresPerUnit, tensorPerUnit, rtPerUnit, l2CacheMB;
    const char* memType;
};

// Marketed unit counts by adapter name; the first matching row wins, so list specific names first.
const UnitRow kNvidia[] = {   // groups = GPCs
    // Blackwell (RTX 50xx)
    { "5090",     170, 11, "Blackwell",    128, 4, 1, 96, "GDDR7" },
    { "5080",      84,  7, "Blackwell",    128, 4, 1, 64, "GDDR7" },
    { "5070 Ti",   70,  6, "Blackwell",    128, 4, 1, 48, "GDDR7" },
    { "5070",      48,  5, "Blackwell",    128, 4, 1, 48, "GDDR7" },
    { "5060 Ti",   36,  3, "Blackwell",    128, 4, 1, 32, "GDDR7" },
    { "5060",      30,  3, "Blackwell",    128, 4, 1, 32, "GDDR7" },
    // Ada Lovelace (RTX 40xx)
    { "4090",     128, 11, "Ada Lovelace", 128, 4, 1, 72, "GDDR6X" },
    { "4080 Super",80,  7, "Ada Lovelace", 128, 4, 1, 64, "GDDR6X" },
    { "4080",      76,  7, "Ada Lovelace", 128, 4, 1, 64, "GDDR6X" },
    { "4070 Ti Super",66,6,"Ada Lovelace", 128, 4, 1, 48, "GDDR6X" },
    { "4070 Ti",   60,  5, "Ada Lovelace", 128, 4, 1, 48, "GDDR6X" },
    { "4070 Super",56,  5, "Ada Lovelace", 128, 4, 1, 48, "GDDR6X" },
    { "4070",      46,  5, "Ada Lovelace", 128, 4, 1, 36, "GDDR6X" },
    { "4060 Ti",   34,  3, "Ada Lovelace", 128, 4, 1, 32, "GDDR6" },
    { "4060",      24,  3, "Ada Lovelace", 128, 4, 1, 24, "GDDR6" },
    { "4050",      20,  2, "Ada Lovelace", 128, 4, 1, 12, "GDDR6" },
    // Ampere (RTX 30xx)
    { "3090 Ti",   84,  7, "Ampere",       128, 4, 1,  6, "GDDR6X" },
    { "3090",      82,  7, "Ampere",       128, 4, 1,  6, "GDDR6X" },
    { "3080 Ti",   80,  7, "Ampere",       128, 4, 1,  6, "GDDR6X" },
    { "3080",      68,  6, "Ampere",       128, 4, 1,  5, "GDDR6X" },
    { "3070 Ti",   48,  6, "Ampere",       128, 4, 1,  4, "GDDR6X" },
    { "3070",      46,  6, "Ampere",       128, 4, 1,  4, "GDDR6" },
    { "3060 Ti",   38,  5, "Ampere",       128, 4, 1,  4, "GDDR6" },
    { "3060",      28,  3, "Ampere",       128, 4, 1,  3, "GDDR6" },
    { "3050",      20,  2, "Ampere",       128, 4, 1,  2, "GDDR6" },
    // Turing (RTX 20xx / GTX 16xx)
    { "2080 Ti",   68,  6, "Turing",        64, 8, 1,  6, "GDDR6" },
    { "2080 Super",48,  6, "Turing",        64, 8, 1,  4, "GDDR6" },
    { "2080",      46,  6, "Turing",        64, 8, 1,  4, "GDDR6" },
    { "2070 Super",40,  5, "Turing",        64, 8, 1,  4, "GDDR6" },
    { "2070",      36,  3, "Turing",        64, 8, 1,  4, "GDDR6" },
    { "2060 Super",34,  3, "Turing",        64, 8, 1,  4, "GDDR6" },
    { "2060",      30,  3, "Turing",        64, 8, 1,  3, "GDDR6" },
    { "1660 Ti",   24,  3, "Turing",        64, 0, 0,  2, "GDDR6" },
    { "1660 Super",22,  3, "Turing",        64, 0, 0,  2, "GDDR6" },
    { "1660",      22,  3, "Turing",        64, 0, 0,  2, "GDDR5" },
    { "1650",      14,  2, "Turing",        64, 0, 0,  1, "GDDR5" },
    // Pascal (GTX 10xx)
    { "1080 Ti",   28,  6, "Pascal",       128, 0, 0,  3, "GDDR5X" },
    { "1080",      20,  4, "Pascal",       128, 0, 0,  2, "GDDR5X" },
    { "1070 Ti",   19,  4, "Pascal",       128, 0, 0,  2, "GDDR5" },
    { "1070",      15,  3, "Pascal",       128, 0, 0,  2, "GDDR5" },
    { "1060",      10,  2, "Pascal",       128, 0, 0,  2, "GDDR5" },
    { "1050 Ti",    6,  2, "Pascal",       128, 0, 0,  1, "GDDR5" },
    { "1050",       5,  2, "Pascal",       128, 0, 0,  1, "GDDR5" },
    // Maxwell (GTX 9xx)
    { "980 Ti",    22,  6, "Maxwell",      128, 0, 0,  3, "GDDR5" },
    { "980",       16,  4, "Maxwell",      128, 0, 0,  2, "GDDR5" },
    { "970",       13,  4, "Maxwell",      128, 0, 0,  2, "GDDR5" },
    { "960",        8,  2, "Maxwell",      128, 0, 0,  1, "GDDR5" },
    { "950",        6,  2, "Maxwell",      128, 0, 0,  1, "GDDR5" },
    // Data Center / Workstation
    { "H200",     132,  8, "Hopper",       128, 4, 0, 50, "HBM3e" },
    { "H100",     132,  8, "Hopper",       128, 4, 0, 50, "HBM3" },
    { "A100",     108,  8, "Ampere",        64, 4, 0, 40, "HBM2e" },
};
const UnitRow kAmd[] = {      // CUs, groups = Shader Engines
    // RDNA 4 (RX 9000)
    { "9070 XT",   64,  4, "RDNA 4",        64, 2, 1, 64, "GDDR6" },
    { "9070",      56,  4, "RDNA 4",        64, 2, 1, 64, "GDDR6" },
    { "9060 XT",   32,  2, "RDNA 4",        64, 2, 1, 32, "GDDR6" },
    { "9060",      32,  2, "RDNA 4",        64, 2, 1, 32, "GDDR6" },
    // RDNA 3 / 3.5 (RX 7000 & Radeon 700M/800M/8060S)
    { "7900 XTX",  96,  6, "RDNA 3",        64, 2, 1, 96, "GDDR6" },
    { "7900 XT",   84,  6, "RDNA 3",        64, 2, 1, 80, "GDDR6" },
    { "7900 GRE",  80,  6, "RDNA 3",        64, 2, 1, 64, "GDDR6" },
    { "7800 XT",   60,  3, "RDNA 3",        64, 2, 1, 64, "GDDR6" },
    { "7700 XT",   54,  3, "RDNA 3",        64, 2, 1, 48, "GDDR6" },
    { "7600",      32,  2, "RDNA 3",        64, 2, 1, 32, "GDDR6" },
    { "8060S",     40,  2, "RDNA 3",        64, 2, 1, 32, "Unified LPDDR5X" },
    { "890M",      16,  2, "RDNA 3",        64, 2, 1,  4, "Unified LPDDR5X" },
    { "880M",      12,  1, "RDNA 3",        64, 2, 1,  4, "Unified LPDDR5X" },
    { "780M",      12,  1, "RDNA 3",        64, 2, 1,  4, "Unified LPDDR5X" },
    { "760M",       8,  1, "RDNA 3",        64, 2, 1,  2, "Unified LPDDR5X" },
    // RDNA 2 (RX 6000)
    { "6950",      80,  4, "RDNA 2",        64, 0, 1,128, "GDDR6" },
    { "6900",      80,  4, "RDNA 2",        64, 0, 1,128, "GDDR6" },
    { "6800 XT",   72,  4, "RDNA 2",        64, 0, 1,128, "GDDR6" },
    { "6800",      60,  4, "RDNA 2",        64, 0, 1,128, "GDDR6" },
    { "6750",      40,  2, "RDNA 2",        64, 0, 1, 96, "GDDR6" },
    { "6700",      40,  2, "RDNA 2",        64, 0, 1, 96, "GDDR6" },
    { "6650",      32,  2, "RDNA 2",        64, 0, 1, 32, "GDDR6" },
    { "6600 XT",   32,  2, "RDNA 2",        64, 0, 1, 32, "GDDR6" },
    { "6600",      28,  2, "RDNA 2",        64, 0, 1, 32, "GDDR6" },
    { "6500",      16,  1, "RDNA 2",        64, 0, 1, 16, "GDDR6" },
    { "680M",      12,  1, "RDNA 2",        64, 0, 1,  2, "Unified LPDDR5X" },
    // RDNA 1 (RX 5000)
    { "5700 XT",   40,  2, "RDNA 1",        64, 0, 0,  4, "GDDR6" },
    { "5700",      36,  2, "RDNA 1",        64, 0, 0,  4, "GDDR6" },
    { "5600",      36,  2, "RDNA 1",        64, 0, 0,  3, "GDDR6" },
    { "5500",      22,  2, "RDNA 1",        64, 0, 0,  2, "GDDR6" },
    // GCN (Vega / Polaris)
    { "Radeon VII",60,  4, "GCN",           64, 0, 0,  4, "HBM2" },
    { "Vega 64",   64,  4, "GCN",           64, 0, 0,  4, "HBM2" },
    { "Vega 56",   56,  4, "GCN",           64, 0, 0,  4, "HBM2" },
    { "590",       36,  4, "GCN",           64, 0, 0,  2, "GDDR5" },
    { "580",       36,  4, "GCN",           64, 0, 0,  2, "GDDR5" },
    { "570",       32,  4, "GCN",           64, 0, 0,  2, "GDDR5" },
    { "480",       36,  4, "GCN",           64, 0, 0,  2, "GDDR5" },
    { "Vega",      10,  1, "GCN",           64, 0, 0,  1, "System DDR" },
};
const UnitRow kIntel[] = {    // Xe-cores, groups = Render Slices
    // Xe2 Battlemage (Arc B-series & Lunar Lake)
    { "B580",      20,  5, "Xe2 Battlemage",128, 8, 1, 18, "GDDR6" },
    { "B570",      18,  5, "Xe2 Battlemage",128, 8, 1, 18, "GDDR6" },
    { "Arc 140",    8,  2, "Xe2 Battlemage",128, 8, 1,  8, "Unified LPDDR5X" },
    { "Arc 130",    7,  2, "Xe2 Battlemage",128, 8, 1,  8, "Unified LPDDR5X" },
    // Xe-HPG Alchemist (Arc A-series)
    { "A770",      32,  8, "Xe-HPG Alchemist",128,16,1,16, "GDDR6" },
    { "A750",      28,  7, "Xe-HPG Alchemist",128,16,1,16, "GDDR6" },
    { "A580",      24,  6, "Xe-HPG Alchemist",128,16,1, 8, "GDDR6" },
    { "A380",       8,  2, "Xe-HPG Alchemist",128,16,1, 4, "GDDR6" },
    { "A310",       6,  2, "Xe-HPG Alchemist",128,16,1, 4, "GDDR6" },
    // Xe-LP / UHD
    { "Iris",      12,  1, "Xe-LP",          64, 0, 0,  4, "Unified LPDDR5X" },
    { "Arc",        8,  2, "Xe-HPG Alchemist",128,16,1, 4, "Unified LPDDR5X" },
    { "UHD",        4,  1, "Xe-LP",          64, 0, 0,  2, "System DDR" },
};
const UnitRow kQualcomm[] = { // SPs, groups = Shader Clusters
    { "X1-85",     12,  3, "Adreno",        128, 0, 0,  3, "Unified LPDDR5X" },
    { "X Elite",   12,  3, "Adreno",        128, 0, 0,  3, "Unified LPDDR5X" },
    { "X1-45",      8,  2, "Adreno",        128, 0, 0,  2, "Unified LPDDR5X" },
    { "X Plus",     8,  2, "Adreno",        128, 0, 0,  2, "Unified LPDDR5X" },
    { "Adreno",     8,  2, "Adreno",        128, 0, 0,  2, "Unified LPDDR5X" },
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
    u.memType = r.memType;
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
        u.memType = "GDDR6";
        if (const UnitRow* r = Lookup(kNvidia, std::size(kNvidia), name)) {
            ApplyRow(u, *r);
            return u;
        }
    } else if (vendor == "AMD" || Has(name, "AMD") || Has(name, "Radeon")) {
        u.unitName = "CUs";
        u.groupName = "Shader Engines";
        u.mediaEngine = "VCN";
        u.archName = "RDNA";
        u.coresPerUnit = 64;
        u.memType = vramMB <= 2048 ? "Unified LPDDR5X" : "GDDR6";
        if (const UnitRow* r = Lookup(kAmd, std::size(kAmd), name)) {
            ApplyRow(u, *r);
            return u;
        }
    } else if (vendor == "Intel" || Has(name, "Intel") || Has(name, "Arc") || Has(name, "Iris") || Has(name, "UHD")) {
        u.unitName = "Xe-cores";
        u.groupName = "Render Slices";
        u.mediaEngine = "QuickSync";
        u.archName = "Xe";
        u.coresPerUnit = 128;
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
        u.memType = "Unified LPDDR5X";
        if (const UnitRow* r = Lookup(kQualcomm, std::size(kQualcomm), name)) {
            ApplyRow(u, *r);
            return u;
        }
    } else {
        u.groupName = "Clusters";
        u.mediaEngine = "Media Engine";
        u.archName = "GPU";
        u.memType = vramMB > 0 ? "GDDR6" : "Shared";
    }
    // Unknown part: scale with video memory so a big card still looks big.
    u.units = std::clamp((int)std::lround(vramMB / 1024.0 * 5.0), 8, 96);
    u.groups = std::max(1, u.units / 12);
    u.l2CacheMB = std::max(2, u.units / 4);
    return u;
}
