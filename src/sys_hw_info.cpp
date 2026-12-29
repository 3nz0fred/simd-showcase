#include "sys_hw_info.h"
#include "gpu_adapter.h"

#include <windows.h>
#include <dxgi1_4.h>
#include <d3d12.h>
#include <wrl/client.h>
#include <setupapi.h>
#include <cfgmgr32.h>
#include <devpropdef.h>
#include <winioctl.h>
#include <ntddstor.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#pragma comment(lib, "setupapi.lib")
#pragma comment(lib, "cfgmgr32.lib")
#pragma comment(lib, "dxgi.lib")

namespace {

// ---------------------------------------------------------------------------
// DEVPROPKEY constants (defined explicitly so older SDKs need no <pciprop.h>)
// ---------------------------------------------------------------------------
constexpr DEVPROPKEY kPropDeviceDesc = {
    { 0xa45c254e, 0xdf1c, 0x4efd, { 0x80, 0x20, 0x67, 0xd1, 0x46, 0xa8, 0x50, 0xe0 } }, 2
};
constexpr DEVPROPKEY kPropCompatibleIds = {
    { 0xa45c254e, 0xdf1c, 0x4efd, { 0x80, 0x20, 0x67, 0xd1, 0x46, 0xa8, 0x50, 0xe0 } }, 4
};
constexpr DEVPROPKEY kPropDeviceClass = {
    { 0xa45c254e, 0xdf1c, 0x4efd, { 0x80, 0x20, 0x67, 0xd1, 0x46, 0xa8, 0x50, 0xe0 } }, 9
};
constexpr DEVPROPKEY kPropManufacturer = {
    { 0xa45c254e, 0xdf1c, 0x4efd, { 0x80, 0x20, 0x67, 0xd1, 0x46, 0xa8, 0x50, 0xe0 } }, 13
};
constexpr DEVPROPKEY kPropFriendlyName = {
    { 0xa45c254e, 0xdf1c, 0x4efd, { 0x80, 0x20, 0x67, 0xd1, 0x46, 0xa8, 0x50, 0xe0 } }, 14
};
constexpr DEVPROPKEY kPropBusNumber = {
    { 0xa45c254e, 0xdf1c, 0x4efd, { 0x80, 0x20, 0x67, 0xd1, 0x46, 0xa8, 0x50, 0xe0 } }, 23
};
constexpr DEVPROPKEY kPropAddress = {
    { 0xa45c254e, 0xdf1c, 0x4efd, { 0x80, 0x20, 0x67, 0xd1, 0x46, 0xa8, 0x50, 0xe0 } }, 30
};

// {3ab22e31-8264-4b4e-9af5-a8d2d8e33e62} (verified against Windows SDK <pciprop.h>)
constexpr DEVPROPKEY kPropPciDeviceType = {
    { 0x3ab22e31, 0x8264, 0x4b4e, { 0x9a, 0xf5, 0xa8, 0xd2, 0xd8, 0xe3, 0x3e, 0x62 } }, 1
};
constexpr DEVPROPKEY kPropPciBaseClass = {
    { 0x3ab22e31, 0x8264, 0x4b4e, { 0x9a, 0xf5, 0xa8, 0xd2, 0xd8, 0xe3, 0x3e, 0x62 } }, 3
};
constexpr DEVPROPKEY kPropPciSubClass = {
    { 0x3ab22e31, 0x8264, 0x4b4e, { 0x9a, 0xf5, 0xa8, 0xd2, 0xd8, 0xe3, 0x3e, 0x62 } }, 4
};
constexpr DEVPROPKEY kPropPciCurLinkSpeed = {
    { 0x3ab22e31, 0x8264, 0x4b4e, { 0x9a, 0xf5, 0xa8, 0xd2, 0xd8, 0xe3, 0x3e, 0x62 } }, 9
};
constexpr DEVPROPKEY kPropPciCurLinkWidth = {
    { 0x3ab22e31, 0x8264, 0x4b4e, { 0x9a, 0xf5, 0xa8, 0xd2, 0xd8, 0xe3, 0x3e, 0x62 } }, 10
};
constexpr DEVPROPKEY kPropPciMaxLinkSpeed = {
    { 0x3ab22e31, 0x8264, 0x4b4e, { 0x9a, 0xf5, 0xa8, 0xd2, 0xd8, 0xe3, 0x3e, 0x62 } }, 11
};
constexpr DEVPROPKEY kPropPciMaxLinkWidth = {
    { 0x3ab22e31, 0x8264, 0x4b4e, { 0x9a, 0xf5, 0xa8, 0xd2, 0xd8, 0xe3, 0x3e, 0x62 } }, 12
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
std::string TrimAscii(std::string s)
{
    auto isSpace = [](unsigned char c) { return std::isspace(c) != 0; };
    while (!s.empty() && isSpace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && isSpace(static_cast<unsigned char>(s.back())))  s.pop_back();
    return s;
}

bool ContainsCI(const std::string& hay, const char* needle)
{
    if (!needle || !*needle) return true;
    const size_t nlen = std::strlen(needle);
    if (hay.size() < nlen) return false;
    for (size_t i = 0; i + nlen <= hay.size(); ++i) {
        bool match = true;
        for (size_t j = 0; j < nlen; ++j) {
            if (std::tolower(static_cast<unsigned char>(hay[i + j])) !=
                std::tolower(static_cast<unsigned char>(needle[j]))) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

std::string WideToUtf8(const wchar_t* ws)
{
    if (!ws || !*ws) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string out(static_cast<size_t>(n - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws, -1, out.data(), n, nullptr, nullptr);
    return out;
}

// ---------------------------------------------------------------------------
// SMBIOS Type 17 parsing
// ---------------------------------------------------------------------------
struct RawSmbiosHeader {
    uint8_t used20CallingMethod;
    uint8_t majorVersion;
    uint8_t minorVersion;
    uint8_t dmiRevision;
    uint32_t length;
};

const char* SmbiosMemTypeName(uint8_t code)
{
    switch (code) {
    case 0x12: return "DDR";
    case 0x13: return "DDR2";
    case 0x14: return "DDR2 FB-DIMM";
    case 0x18: return "DDR3";
    case 0x1A: return "DDR4";
    case 0x1B: return "LPDDR";
    case 0x1C: return "LPDDR2";
    case 0x1D: return "LPDDR3";
    case 0x1E: return "LPDDR4";
    case 0x20: return "HBM";
    case 0x21: return "HBM2";
    case 0x22: return "DDR5";
    case 0x23: return "LPDDR5";
    default:   return "DRAM";
    }
}

// Extract canonical channel tag (e.g. "CH_A", "CH_0") from bankLocator / deviceLocator.
// Carefully avoids matching letters inside words like "DIMM", "BANK", "CHANNEL", "NODE".
std::string ExtractChannelTag(const std::string& bankLocator, const std::string& deviceLocator)
{
    auto tryExtractFromKeywords = [](const std::string& s) -> std::string {
        std::string u;
        u.reserve(s.size());
        for (unsigned char c : s) u.push_back(static_cast<char>(std::toupper(c)));

        const char* keys[] = { "CHANNEL", "CHAN", "CH" };
        for (const char* k : keys) {
            const size_t klen = std::strlen(k);
            size_t pos = 0;
            while ((pos = u.find(k, pos)) != std::string::npos) {
                // Ensure keyword starts at a boundary
                if (pos > 0 && std::isalpha(static_cast<unsigned char>(u[pos - 1]))) {
                    pos += klen;
                    continue;
                }
                size_t p = pos + klen;
                while (p < u.size() && (u[p] == ' ' || u[p] == '_' || u[p] == '-' || u[p] == ':')) ++p;
                if (p < u.size()) {
                    if (u[p] >= 'A' && u[p] <= 'H') {
                        return std::string("CH_") + u[p];
                    }
                    if (std::isdigit(static_cast<unsigned char>(u[p]))) {
                        size_t e = p;
                        while (e < u.size() && std::isdigit(static_cast<unsigned char>(u[e]))) ++e;
                        return "CH_" + u.substr(p, e - p);
                    }
                }
                pos += klen;
            }
        }
        return {};
    };

    if (std::string tag = tryExtractFromKeywords(bankLocator); !tag.empty()) return tag;
    if (std::string tag = tryExtractFromKeywords(deviceLocator); !tag.empty()) return tag;

    // Look for slot patterns in deviceLocator such as "DIMM_A1", "DIMMA1", "P0-DIMMB2", "A1", "C0"
    std::string u;
    u.reserve(deviceLocator.size());
    for (unsigned char c : deviceLocator) u.push_back(static_cast<char>(std::toupper(c)));

    // Strip common prefix tokens so "DIMM" or "NODE" letters aren't misread
    auto hasAlphaNumSlot = [&](size_t idx) -> bool {
        if (idx >= u.size()) return false;
        if (u[idx] < 'A' || u[idx] > 'H') return false;
        // Must be followed by a digit (e.g. A1, B2, C0) or end/separator after an explicit separator/DIMM
        if (idx + 1 < u.size() && std::isdigit(static_cast<unsigned char>(u[idx + 1]))) {
            // Ensure preceding char isn't an unrelated word letter (allow start, separator, or "DIMM"/"SLOT")
            if (idx == 0) return true;
            const char prev = u[idx - 1];
            if (!std::isalnum(static_cast<unsigned char>(prev))) return true;
            if (idx >= 4 && u.compare(idx - 4, 4, "DIMM") == 0) return true;
            if (idx >= 4 && u.compare(idx - 4, 4, "SLOT") == 0) return true;
        }
        return false;
    };

    for (size_t i = 0; i < u.size(); ++i) {
        if (hasAlphaNumSlot(i)) {
            return std::string("CH_") + u[i];
        }
    }
    return {};
}

std::string InterleavingLabel(int channels)
{
    switch (channels) {
    case 0:  return "Unknown";
    case 1:  return "Single Channel";
    case 2:  return "2-Way Dual-Channel Interleave";
    case 3:  return "3-Way Triple-Channel Interleave";
    case 4:  return "4-Way Quad-Channel Interleave";
    case 6:  return "6-Way Hexa-Channel Interleave";
    case 8:  return "8-Way Octa-Channel Interleave";
    case 12: return "12-Way Channel Interleave";
    default: return std::to_string(channels) + "-Way Channel Interleave";
    }
}

void PopulateSystemMemoryInfo(SystemMemoryInfo& info)
{
    info = SystemMemoryInfo{};
    info.queried = true;

    const DWORD needed = GetSystemFirmwareTable('RSMB', 0, nullptr, 0);
    if (needed > sizeof(RawSmbiosHeader)) {
        std::vector<uint8_t> buf(needed);
        const DWORD got = GetSystemFirmwareTable('RSMB', 0, buf.data(), needed);
        if (got >= sizeof(RawSmbiosHeader) && got <= buf.size()) {
            RawSmbiosHeader hdr{};
            std::memcpy(&hdr, buf.data(), sizeof(hdr));
            const size_t tableStart = sizeof(RawSmbiosHeader);
            const size_t tableEnd = std::min<size_t>(got, tableStart + static_cast<size_t>(hdr.length));

            size_t pos = tableStart;
            while (pos + 4 <= tableEnd) {
                const uint8_t type = buf[pos];
                const uint8_t len = buf[pos + 1];
                if (len < 4 || pos + len > tableEnd) break;

                // Parse unformatted string section safely
                size_t p = pos + len;
                std::vector<std::string> strings;
                if (p + 1 < tableEnd && buf[p] == 0 && buf[p + 1] == 0) {
                    p += 2;
                } else {
                    while (p < tableEnd) {
                        if (buf[p] == 0) {
                            ++p;
                            break;
                        }
                        const size_t start = p;
                        while (p < tableEnd && buf[p] != 0) ++p;
                        strings.emplace_back(reinterpret_cast<const char*>(buf.data() + start), p - start);
                        if (p < tableEnd) ++p;
                    }
                }

                if (type == 17) {
                    auto u8 = [&](size_t off) -> uint8_t {
                        return (off + 1 <= len) ? buf[pos + off] : 0;
                    };
                    auto u16 = [&](size_t off) -> uint16_t {
                        if (off + 2 > len) return 0;
                        uint16_t v = 0;
                        std::memcpy(&v, buf.data() + pos + off, 2);
                        return v;
                    };
                    auto u32 = [&](size_t off) -> uint32_t {
                        if (off + 4 > len) return 0;
                        uint32_t v = 0;
                        std::memcpy(&v, buf.data() + pos + off, 4);
                        return v;
                    };
                    auto str = [&](size_t off) -> std::string {
                        const uint8_t idx = u8(off);
                        if (idx == 0 || idx > strings.size()) return {};
                        return TrimAscii(strings[idx - 1]);
                    };

                    DimmSlotInfo d{};
                    const uint16_t totW = u16(0x08);
                    const uint16_t datW = u16(0x0A);
                    d.totalWidthBits = (totW == 0xFFFF) ? 0 : totW;
                    d.dataWidthBits = (datW == 0xFFFF) ? 0 : datW;

                    const uint16_t rawSize = u16(0x0C);
                    if (rawSize != 0 && rawSize != 0xFFFF) {
                        if (rawSize == 0x7FFF) {
                            const uint32_t extSize = u32(0x1C) & 0x7FFFFFFFu;
                            d.sizeMB = extSize;
                        } else if ((rawSize & 0x8000u) != 0) {
                            d.sizeMB = (rawSize & 0x7FFFu) / 1024u;
                        } else {
                            d.sizeMB = (rawSize & 0x7FFFu);
                        }
                    }
                    d.populated = d.sizeMB > 0;
                    d.deviceLocator = str(0x10);
                    d.bankLocator = str(0x11);
                    d.typeName = SmbiosMemTypeName(u8(0x12));

                    uint16_t spd = u16(0x15);
                    if (spd == 0xFFFF) {
                        const uint32_t extSpd = u32(0x54);
                        d.speedMTs = (extSpd != 0 && extSpd != 0xFFFFFFFFu) ? extSpd : 0;
                    } else {
                        d.speedMTs = spd;
                    }

                    d.manufacturer = str(0x17);
                    d.partNumber = str(0x1A);
                    d.rank = u8(0x1B) & 0x0Fu;

                    const uint16_t cfgSpd = u16(0x20);
                    if (cfgSpd == 0xFFFF) {
                        const uint32_t extCfg = u32(0x58);
                        d.configuredSpeedMTs = (extCfg != 0 && extCfg != 0xFFFFFFFFu) ? extCfg : 0;
                    } else {
                        d.configuredSpeedMTs = cfgSpd;
                    }

                    info.slots.push_back(std::move(d));
                }

                pos = p;
                if (type == 127) break;
            }
            info.smbiosOk = !info.slots.empty();
        }
    }

    uint64_t sumMB = 0;
    std::unordered_set<std::string> channelTags;
    uint32_t bestSpeed = 0;
    std::string bestType;

    info.totalSlots = static_cast<int>(info.slots.size());
    for (const DimmSlotInfo& d : info.slots) {
        if (!d.populated) continue;
        ++info.populatedSlots;
        sumMB += d.sizeMB;
        if (d.totalWidthBits > d.dataWidthBits && d.totalWidthBits > 0 && d.dataWidthBits > 0) {
            info.ecc = true;
        }
        const uint32_t effSpd = d.configuredSpeedMTs ? d.configuredSpeedMTs : d.speedMTs;
        if (effSpd > bestSpeed) bestSpeed = effSpd;
        if (bestType.empty() && !d.typeName.empty() && d.typeName != "DRAM") {
            bestType = d.typeName;
        }
        const std::string tag = ExtractChannelTag(d.bankLocator, d.deviceLocator);
        if (!tag.empty()) channelTags.insert(tag);
    }

    if (info.smbiosOk && sumMB > 0) {
        info.totalMB = sumMB;
    } else {
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) {
            info.totalMB = ms.ullTotalPhys / (1024ull * 1024ull);
        }
    }

    info.speedMTs = bestSpeed;
    info.typeName = bestType.empty() ? "DRAM" : bestType;

    if (!channelTags.empty()) {
        info.channels = static_cast<int>(channelTags.size());
    } else if (info.populatedSlots > 0) {
        if (info.populatedSlots == 1) info.channels = 1;
        else if (info.populatedSlots == 2) info.channels = 2;
        else if (info.populatedSlots == 4) info.channels = (info.totalSlots >= 8) ? 4 : 2;
        else if (info.populatedSlots >= 8) info.channels = (info.totalSlots >= 16) ? 8 : 4;
        else info.channels = info.populatedSlots;
    }

    info.interleaving = InterleavingLabel(info.channels);
    // Compute exact aggregate system memory bus width from channel count & DIMM data width.
    // Note: DDR5 DIMMs have 2x 32-bit sub-channels (64-bit per channel), and some BIOSes report 32 or 64.
    int perChanBits = 64;
    if (ContainsCI(info.typeName, "LPDDR")) {
        int dimmW = 0;
        for (const DimmSlotInfo& d : info.slots) {
            if (d.populated && d.dataWidthBits >= 16 && d.dataWidthBits <= 128) { dimmW = d.dataWidthBits; break; }
        }
        if (dimmW > 0 && info.populatedSlots > 0) {
            info.totalBusBits = dimmW * info.populatedSlots;
            if (info.channels > 0 && info.totalBusBits < info.channels * 32) info.totalBusBits = info.channels * 64;
        }
    }
    if (info.totalBusBits <= 0 && info.channels > 0) {
        info.totalBusBits = info.channels * perChanBits;
    }
    if (info.channels > 0 && info.speedMTs > 0) {
        const double bytesPerTransfer = (info.totalBusBits > 0) ? (static_cast<double>(info.totalBusBits) / 8.0)
                                                                : (static_cast<double>(info.channels) * 8.0);
        info.theoreticalGBs = bytesPerTransfer * static_cast<double>(info.speedMTs) / 1000.0;
    }
}

// ---------------------------------------------------------------------------
// Async DRAM latency + bandwidth probe (trivially-destructible atomics)
// ---------------------------------------------------------------------------
std::atomic<bool>   g_probeStarted{false};
std::atomic<bool>   g_probeMeasuring{false};
std::atomic<bool>   g_probeMeasured{false};
std::atomic<double> g_probeLatencyNs{0.0};
std::atomic<double> g_probeReadGBs{0.0};

void RunMemoryProbeWorker(uint32_t l3TotalKB)
{
    const double targetBytes = static_cast<double>(l3TotalKB) * 1024.0 * 2.5;
    constexpr size_t kMinBytes = 64ull * 1024ull * 1024ull;
    constexpr size_t kMaxBytes = 256ull * 1024ull * 1024ull;
    const size_t rawBytes = static_cast<size_t>(std::clamp(targetBytes, static_cast<double>(kMinBytes), static_cast<double>(kMaxBytes)));
    const size_t lineCount = rawBytes / 64;
    const size_t bufBytes = lineCount * 64;

    void* mem = VirtualAlloc(nullptr, bufBytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!mem) {
        g_probeMeasuring.store(false, std::memory_order_release);
        return;
    }

    auto* buf = static_cast<uint64_t*>(mem);

    // Build Sattolo single-cycle permutation across all 64-byte cache lines.
    {
        std::vector<uint32_t> perm(lineCount);
        for (size_t i = 0; i < lineCount; ++i) perm[i] = static_cast<uint32_t>(i);
        uint64_t rng = 0x9E3779B97F4A7C15ull ^ static_cast<uint64_t>(GetTickCount64());
        for (size_t i = lineCount - 1; i > 0; --i) {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            const uint64_t r = rng * 0x2545F4914F6CDD1Dull;
            const size_t j = static_cast<size_t>(r % i);   // strictly < i -> single cycle
            std::swap(perm[i], perm[j]);
        }
        for (size_t i = 0; i < lineCount; ++i) {
            buf[i * 8] = static_cast<uint64_t>(perm[i]) * 8ull;
        }
    }

    // 1. Measure DRAM pointer-chase latency over ~2M dependent hops.
    constexpr int kHops = 2000000;
    uint64_t idx = 0;
    for (int w = 0; w < 4096; ++w) idx = buf[idx];

    const auto tLat0 = std::chrono::steady_clock::now();
    for (int h = 0; h < kHops; ++h) {
        idx = buf[idx];
    }
    const auto tLat1 = std::chrono::steady_clock::now();
    volatile uint64_t sink = idx;
    (void)sink;

    const double latNs = std::chrono::duration<double, std::nano>(tLat1 - tLat0).count() / static_cast<double>(kHops);

    // 2. Measure multi-threaded sequential 64-byte-strided read bandwidth.
    const DWORD procCount = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    const unsigned nThreads = std::clamp<unsigned>(procCount ? procCount : std::thread::hardware_concurrency(), 1u, 64u);
    const int passes = (bufBytes <= 128ull * 1024ull * 1024ull) ? 6 : 4;

    std::atomic<unsigned> ready{0};
    std::atomic<bool> go{false};
    std::atomic<uint64_t> totalSink{0};
    std::vector<std::thread> workers;
    workers.reserve(nThreads);

    for (unsigned t = 0; t < nThreads; ++t) {
        const size_t beginLine = (lineCount * t) / nThreads;
        const size_t endLine = (lineCount * (t + 1)) / nThreads;
        workers.emplace_back([&, beginLine, endLine]() {
            ready.fetch_add(1, std::memory_order_acq_rel);
            while (!go.load(std::memory_order_acquire)) {
                YieldProcessor();
            }
            uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            const size_t alignedEnd = beginLine + ((endLine - beginLine) & ~size_t(3));
            for (int p = 0; p < passes; ++p) {
                size_t i = beginLine;
                for (; i < alignedEnd; i += 4) {
                    s0 += buf[i * 8];
                    s1 += buf[(i + 1) * 8];
                    s2 += buf[(i + 2) * 8];
                    s3 += buf[(i + 3) * 8];
                }
                for (; i < endLine; ++i) {
                    s0 += buf[i * 8];
                }
            }
            totalSink.fetch_add(s0 ^ s1 ^ s2 ^ s3, std::memory_order_relaxed);
        });
    }

    while (ready.load(std::memory_order_acquire) < nThreads) {
        Sleep(0);
    }
    const auto tBw0 = std::chrono::steady_clock::now();
    go.store(true, std::memory_order_release);
    for (auto& w : workers) w.join();
    const auto tBw1 = std::chrono::steady_clock::now();

    VirtualFree(mem, 0, MEM_RELEASE);

    const double bwSec = std::chrono::duration<double>(tBw1 - tBw0).count();
    const double bytesRead = static_cast<double>(bufBytes) * static_cast<double>(passes);
    const double readGBs = (bwSec > 0.0) ? (bytesRead / (bwSec * 1e9)) : 0.0;

    g_probeLatencyNs.store(latNs, std::memory_order_relaxed);
    g_probeReadGBs.store(readGBs, std::memory_order_relaxed);
    g_probeMeasured.store(true, std::memory_order_release);
    g_probeMeasuring.store(false, std::memory_order_release);
}

// ---------------------------------------------------------------------------
// SetupDi PCIe Topology helpers
// ---------------------------------------------------------------------------
bool QueryDevPropString(HDEVINFO set, SP_DEVINFO_DATA* dev, const DEVPROPKEY& key, std::string& out)
{
    DEVPROPTYPE propType = 0;
    DWORD reqBytes = 0;
    SetupDiGetDevicePropertyW(set, dev, &key, &propType, nullptr, 0, &reqBytes, 0);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || reqBytes < 2) return false;
    std::vector<wchar_t> buf(reqBytes / sizeof(wchar_t) + 1, L'\0');
    if (!SetupDiGetDevicePropertyW(set, dev, &key, &propType, reinterpret_cast<PBYTE>(buf.data()), reqBytes, nullptr, 0)) {
        return false;
    }
    if (propType != DEVPROP_TYPE_STRING && propType != DEVPROP_TYPE_STRING_LIST) return false;
    out = TrimAscii(WideToUtf8(buf.data()));
    return !out.empty();
}

bool QueryDevPropStringList(HDEVINFO set, SP_DEVINFO_DATA* dev, const DEVPROPKEY& key, std::vector<std::string>& out)
{
    DEVPROPTYPE propType = 0;
    DWORD reqBytes = 0;
    SetupDiGetDevicePropertyW(set, dev, &key, &propType, nullptr, 0, &reqBytes, 0);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || reqBytes < 2) return false;
    std::vector<wchar_t> buf(reqBytes / sizeof(wchar_t) + 2, L'\0');
    if (!SetupDiGetDevicePropertyW(set, dev, &key, &propType, reinterpret_cast<PBYTE>(buf.data()), reqBytes, nullptr, 0)) {
        return false;
    }
    if (propType != DEVPROP_TYPE_STRING_LIST && propType != DEVPROP_TYPE_STRING) return false;
    out.clear();
    for (const wchar_t* p = buf.data(); *p; p += std::wcslen(p) + 1) {
        out.push_back(WideToUtf8(p));
    }
    return !out.empty();
}

bool QueryDevPropUInt(HDEVINFO set, SP_DEVINFO_DATA* dev, const DEVPROPKEY& key, uint32_t& out)
{
    DEVPROPTYPE propType = 0;
    uint8_t buf[8] = {};
    DWORD reqBytes = 0;
    if (!SetupDiGetDevicePropertyW(set, dev, &key, &propType, buf, sizeof(buf), &reqBytes, 0)) {
        return false;
    }
    if (propType == DEVPROP_TYPE_UINT32 || propType == DEVPROP_TYPE_INT32) {
        if (reqBytes < 4) return false;
        std::memcpy(&out, buf, 4);
        return true;
    }
    if (propType == DEVPROP_TYPE_UINT16 || propType == DEVPROP_TYPE_INT16) {
        if (reqBytes < 2) return false;
        uint16_t v = 0;
        std::memcpy(&v, buf, 2);
        out = v;
        return true;
    }
    if (propType == DEVPROP_TYPE_BYTE || propType == DEVPROP_TYPE_SBYTE) {
        if (reqBytes < 1) return false;
        out = buf[0];
        return true;
    }
    return false;
}

int DeviceSortBucket(const PcieDeviceInfo& d)
{
    if (d.linkKind == PcieLinkKind::BridgeOrRoot) return 8;
    if (d.linkKind == PcieLinkKind::ConventionalPci) return 7;
    if (d.linkKind == PcieLinkKind::InternalFabric) return 6;
    if (d.sharedSlotFunction) return 5;
    if (ContainsCI(d.deviceClass, "Display") || d.baseClass == 0x03) return 0;
    if (d.baseClass == 0x01 || ContainsCI(d.deviceClass, "SCSIAdapter") || ContainsCI(d.deviceClass, "DiskDrive") ||
        ContainsCI(d.deviceClass, "HDC") || ContainsCI(d.deviceClass, "NVMe") ||
        ContainsCI(d.name, "NVMe") || ContainsCI(d.name, "NVM Express")) {
        return 1;
    }
    if (d.baseClass == 0x02 || ContainsCI(d.deviceClass, "Net")) return 2;
    if (d.baseClass == 0x0C || ContainsCI(d.deviceClass, "USB")) return 3;
    return 4;
}

void PopulatePcieTopologyInfo(PcieTopologyInfo& topo)
{
    topo = PcieTopologyInfo{};
    topo.queried = true;

    HDEVINFO hDev = SetupDiGetClassDevsW(nullptr, L"PCI", nullptr, DIGCF_PRESENT | DIGCF_ALLCLASSES);
    if (hDev == INVALID_HANDLE_VALUE) return;

    struct RawEntry {
        PcieDeviceInfo d;
        uint32_t pciDevType = 0;
        bool hasPciType = false;
        bool isBridgeByCompat = false;
    };
    std::vector<RawEntry> raw;
    std::unordered_set<uint32_t> nbifBusDev;   // (bus << 8) | device containing BaseClass 0x13 (NBIF dummy)

    SP_DEVINFO_DATA devData{};
    devData.cbSize = sizeof(devData);

    for (DWORD idx = 0; SetupDiEnumDeviceInfo(hDev, idx, &devData); ++idx) {
        RawEntry re{};
        PcieDeviceInfo& d = re.d;
        if (!QueryDevPropString(hDev, &devData, kPropFriendlyName, d.name)) {
            QueryDevPropString(hDev, &devData, kPropDeviceDesc, d.name);
        }
        QueryDevPropString(hDev, &devData, kPropDeviceClass, d.deviceClass);
        QueryDevPropString(hDev, &devData, kPropManufacturer, d.manufacturer);

        uint32_t val = 0;
        if (QueryDevPropUInt(hDev, &devData, kPropBusNumber, val)) d.bus = val;
        if (QueryDevPropUInt(hDev, &devData, kPropAddress, val)) {
            d.device = (val >> 16) & 0xFFFFu;
            d.function = val & 0xFFFFu;
        }
        if (QueryDevPropUInt(hDev, &devData, kPropPciBaseClass, val)) d.baseClass = static_cast<uint8_t>(val & 0xFFu);
        if (QueryDevPropUInt(hDev, &devData, kPropPciSubClass, val))  d.subClass  = static_cast<uint8_t>(val & 0xFFu);
        if (QueryDevPropUInt(hDev, &devData, kPropPciCurLinkSpeed, val) && val <= 6)  d.currentGen   = static_cast<int>(val);
        if (QueryDevPropUInt(hDev, &devData, kPropPciCurLinkWidth, val) && val <= 64) d.currentWidth = static_cast<int>(val);
        if (QueryDevPropUInt(hDev, &devData, kPropPciMaxLinkSpeed, val) && val <= 6)  d.maxGen       = static_cast<int>(val);
        if (QueryDevPropUInt(hDev, &devData, kPropPciMaxLinkWidth, val) && val <= 64) d.maxWidth     = static_cast<int>(val);

        re.hasPciType = QueryDevPropUInt(hDev, &devData, kPropPciDeviceType, re.pciDevType);
        if (d.baseClass == 0x13) {
            nbifBusDev.insert((d.bus << 8) | (d.device & 0xFFu));
        }

        std::vector<std::string> compatIds;
        if (QueryDevPropStringList(hDev, &devData, kPropCompatibleIds, compatIds)) {
            for (const auto& cid : compatIds) {
                if (ContainsCI(cid, "CC_0604") || ContainsCI(cid, "CC_0600") ||
                    ContainsCI(cid, "CC_0601") || ContainsCI(cid, "CC_0602") ||
                    ContainsCI(cid, "CC_0603")) {
                    re.isBridgeByCompat = true;
                    break;
                }
            }
        }
        raw.push_back(std::move(re));
    }

    SetupDiDestroyDeviceInfoList(hDev);

    // Universal classification based on PCIe Base Spec + Windows <pciprop.h> DeviceType:
    //   0 = PciConventional, 1 = PciX, 2 = PciExpressEndpoint, 3 = PciExpressLegacyEndpoint,
    //   4 = PciExpressRootComplexIntegratedEndpoint (RCiEP), 5 = PciExpressTreatedAsPci,
    //   6..11 = RootPort / SwitchPort / Bridge / RCEC.
    std::unordered_set<uint32_t> discreteSlotPrimary;
    for (auto& re : raw) {
        PcieDeviceInfo& d = re.d;
        const uint32_t busDevKey = (d.bus << 8) | (d.device & 0xFFu);

        const bool isBridge = (re.hasPciType && re.pciDevType >= 6) ||
                              re.isBridgeByCompat ||
                              d.baseClass == 0x06 ||
                              (ContainsCI(d.deviceClass, "System") &&
                               (ContainsCI(d.name, "Root Port") || ContainsCI(d.name, "Bridge") ||
                                ContainsCI(d.name, "Switch") || ContainsCI(d.name, "Root Complex")));

        const bool isConventional = (re.hasPciType && (re.pciDevType == 0 || re.pciDevType == 1 || re.pciDevType == 5)) ||
                                    (!isBridge && d.currentGen == 0 && d.maxGen == 0);

        const bool isOnDiePeripheralWide =
            (d.currentWidth >= 8 || d.maxWidth >= 8) &&
            (d.baseClass == 0x13 ||                                       // Non-Essential Instrumentation (NBIF dummy)
             (d.baseClass == 0x01 && d.subClass == 0x06) ||               // On-die SATA AHCI
             (d.baseClass == 0x0C && d.subClass == 0x03) ||               // On-die USB xHCI
             (d.baseClass == 0x04 && d.subClass == 0x03) ||               // On-die HD Audio (non-GPU)
             d.baseClass == 0x10 ||                                       // Encryption / PSP / Security
             d.baseClass == 0x08);                                        // Generic System Peripheral

        const bool isInternalFabric = !isBridge && !isConventional &&
                                      ((re.hasPciType && re.pciDevType == 4) ||       // RCiEP (no external PCIe link)
                                       d.baseClass == 0x13 ||                         // NBIF dummy function
                                       nbifBusDev.count(busDevKey) > 0 ||             // Sibling on an NBIF internal bus
                                       (isOnDiePeripheralWide && d.function == 0 &&   // Standalone wide SATA/USB/PSP on SoC fabric
                                        d.baseClass != 0x04));                        // (keep GPU .1 HD Audio checked below)

        if (isBridge) {
            d.linkKind = PcieLinkKind::BridgeOrRoot;
            d.isRootOrBridge = true;
        } else if (isConventional) {
            d.linkKind = PcieLinkKind::ConventionalPci;
            d.currentGen = d.currentWidth = d.maxGen = d.maxWidth = 0;
        } else if (isInternalFabric) {
            d.linkKind = PcieLinkKind::InternalFabric;
            // Internal SoC / NBIF fabric width is not a physical external PCIe slot.
            d.currentBwGBs = 0.0;
            d.maxBwGBs = 0.0;
        } else {
            d.linkKind = PcieLinkKind::DiscretePcie;
            d.currentBwGBs = PcieBandwidthGBs(d.currentGen, d.currentWidth);
            d.maxBwGBs = PcieBandwidthGBs(d.maxGen, d.maxWidth);
            if (d.function == 0) discreteSlotPrimary.insert(busDevKey);
        }
    }

    // Deduplicate physical lanes & aggregate bandwidth per unique (bus, device) slot.
    std::unordered_set<uint32_t> countedSlots;
    for (auto& re : raw) {
        PcieDeviceInfo& d = re.d;
        const uint32_t busDevKey = (d.bus << 8) | (d.device & 0xFFu);

        if (d.linkKind == PcieLinkKind::DiscretePcie) {
            if (d.function > 0 && discreteSlotPrimary.count(busDevKey) > 0) {
                d.sharedSlotFunction = true;
            }
            d.downgraded = !d.sharedSlotFunction &&
                           ((d.currentGen > 0 && d.maxGen > 0 && d.currentGen < d.maxGen) ||
                            (d.currentWidth > 0 && d.maxWidth > 0 && d.currentWidth < d.maxWidth));
            if (d.currentGen > topo.highestGen) topo.highestGen = d.currentGen;
            if (countedSlots.insert(busDevKey).second) {
                topo.activeLanes += d.currentWidth;
                topo.totalEndpointBwGBs += d.currentBwGBs;
            }
        } else {
            d.downgraded = false;
        }
        topo.devices.push_back(std::move(d));
    }

    topo.totalDevices = static_cast<int>(topo.devices.size());
    std::sort(topo.devices.begin(), topo.devices.end(), [](const PcieDeviceInfo& a, const PcieDeviceInfo& b) {
        const int ba = DeviceSortBucket(a);
        const int bb = DeviceSortBucket(b);
        if (ba != bb) return ba < bb;
        if (a.currentBwGBs != b.currentBwGBs) return a.currentBwGBs > b.currentBwGBs;
        if (a.maxBwGBs != b.maxBwGBs) return a.maxBwGBs > b.maxBwGBs;
        if (a.bus != b.bus) return a.bus < b.bus;
        if (a.device != b.device) return a.device < b.device;
        return a.function < b.function;
    });
}

// ---------------------------------------------------------------------------
// Storage / NVMe / SATA / HDD enumeration + PCIe controller cross-linking
// ---------------------------------------------------------------------------
constexpr GUID kGuidDevInterfaceDisk = {
    0x53f56307, 0xb6bf, 0x11d0, { 0x94, 0xf2, 0x00, 0xa0, 0xc9, 0x1e, 0xfb, 0x8b }
};

std::string CleanStorageString(const char* raw, size_t maxLen)
{
    if (!raw || maxLen == 0) return {};
    size_t len = 0;
    while (len < maxLen && raw[len] != '\0') ++len;
    std::string s;
    s.reserve(len);
    for (size_t i = 0; i < len; ++i) {
        const unsigned char c = static_cast<unsigned char>(raw[i]);
        if (c >= 0x20 && c < 0x7F) s.push_back(static_cast<char>(c));
    }
    return TrimAscii(std::move(s));
}

const char* StorageBusTypeName(STORAGE_BUS_TYPE bt)
{
    switch (bt) {
    case BusTypeNvme:              return "NVMe";
    case BusTypeSata:              return "SATA";
    case BusTypeAta:               return "SATA";
    case BusTypeAtapi:             return "SATA";
    case BusTypeUsb:               return "USB";
    case BusTypeScsi:              return "SCSI";
    case BusTypeSas:               return "SAS";
    case BusTypeRAID:              return "RAID";
    case BusTypeSCM:               return "SCM";
    case BusTypeSd:                return "SD";
    case BusTypeMmc:               return "MMC";
    case BusTypeVirtual:           return "Virtual";
    case BusTypeFileBackedVirtual: return "Virtual";
    case BusTypeSpaces:            return "Storage Spaces";
    default:                       return "Storage";
    }
}

std::string FormatShortCapacity(uint64_t bytes)
{
    if (bytes == 0) return {};
    char buf[32];
    const double tb = static_cast<double>(bytes) / 1e12;
    const double gb = static_cast<double>(bytes) / 1e9;
    if (tb >= 0.95) std::snprintf(buf, sizeof(buf), "%.1f TB", tb);
    else if (gb >= 1.0) std::snprintf(buf, sizeof(buf), "%.0f GB", gb);
    else return {};
    return buf;
}

bool QueryCmDevPropUInt(DEVINST devInst, const DEVPROPKEY& key, uint32_t& out)
{
    DEVPROPTYPE propType = 0;
    uint8_t buf[8] = {};
    ULONG reqBytes = sizeof(buf);
    if (CM_Get_DevNode_PropertyW(devInst, &key, &propType, buf, &reqBytes, 0) != CR_SUCCESS) {
        return false;
    }
    if (propType == DEVPROP_TYPE_UINT32 || propType == DEVPROP_TYPE_INT32) {
        if (reqBytes < 4) return false;
        std::memcpy(&out, buf, 4);
        return true;
    }
    if (propType == DEVPROP_TYPE_UINT16 || propType == DEVPROP_TYPE_INT16) {
        if (reqBytes < 2) return false;
        uint16_t v = 0;
        std::memcpy(&v, buf, 2);
        out = v;
        return true;
    }
    if (propType == DEVPROP_TYPE_BYTE || propType == DEVPROP_TYPE_SBYTE) {
        if (reqBytes < 1) return false;
        out = buf[0];
        return true;
    }
    return false;
}

bool FindAncestorPcieBdf(DEVINST startInst, uint32_t& bus, uint32_t& dev, uint32_t& func)
{
    DEVINST cur = startInst;
    for (int depth = 0; depth < 8; ++depth) {
        DEVINST parent = 0;
        if (CM_Get_Parent(&parent, cur, 0) != CR_SUCCESS || parent == 0) break;
        cur = parent;
        wchar_t idBuf[256] = {};
        if (CM_Get_Device_IDW(cur, idBuf, static_cast<ULONG>(std::size(idBuf)), 0) == CR_SUCCESS) {
            if (_wcsnicmp(idBuf, L"PCI\\", 4) == 0) {
                uint32_t b = 0, addr = 0;
                if (QueryCmDevPropUInt(cur, kPropBusNumber, b) && QueryCmDevPropUInt(cur, kPropAddress, addr)) {
                    bus = b;
                    dev = (addr >> 16) & 0xFFFFu;
                    func = addr & 0xFFFFu;
                    return true;
                }
            }
        }
    }
    return false;
}

uint64_t QueryDiskCapacityBytes(HANDLE hDev, const wchar_t* devPath)
{
    auto tryHandle = [](HANDLE h) -> uint64_t {
        if (h == INVALID_HANDLE_VALUE) return 0;
        GET_LENGTH_INFORMATION lenInfo{};
        DWORD bytesRet = 0;
        if (DeviceIoControl(h, IOCTL_DISK_GET_LENGTH_INFO, nullptr, 0,
                            &lenInfo, sizeof(lenInfo), &bytesRet, nullptr) &&
            lenInfo.Length.QuadPart > 0) {
            return static_cast<uint64_t>(lenInfo.Length.QuadPart);
        }
        uint8_t geomBuf[256] = {};
        if (DeviceIoControl(h, IOCTL_DISK_GET_DRIVE_GEOMETRY_EX, nullptr, 0,
                            geomBuf, sizeof(geomBuf), &bytesRet, nullptr) &&
            bytesRet >= sizeof(DISK_GEOMETRY_EX)) {
            const auto* g = reinterpret_cast<const DISK_GEOMETRY_EX*>(geomBuf);
            if (g->DiskSize.QuadPart > 0) return static_cast<uint64_t>(g->DiskSize.QuadPart);
        }
        return 0;
    };

    if (uint64_t sz = tryHandle(hDev); sz > 0) return sz;
    if (devPath && *devPath) {
        HANDLE hRead = CreateFileW(devPath, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                   nullptr, OPEN_EXISTING, 0, nullptr);
        if (hRead != INVALID_HANDLE_VALUE) {
            const uint64_t sz = tryHandle(hRead);
            CloseHandle(hRead);
            if (sz > 0) return sz;
        }
    }
    return 0;
}

int StorageSortBucket(const StorageDriveInfo& d)
{
    if (d.isNvme) return 0;
    if (d.isSsd && d.busType == "SATA") return 1;
    if (!d.isSsd) return 2;
    return 3;
}

void PopulateStorageTopologyInfo(StorageTopologyInfo& stor, PcieTopologyInfo& pcie)
{
    stor = StorageTopologyInfo{};
    stor.queried = true;

    HDEVINFO hDev = SetupDiGetClassDevsW(&kGuidDevInterfaceDisk, nullptr, nullptr,
                                         DIGCF_PRESENT | DIGCF_DEVICEINTERFACE);
    if (hDev == INVALID_HANDLE_VALUE) return;

    std::unordered_map<uint32_t, size_t> pcieByBdf;
    auto bdfKey = [](uint32_t b, uint32_t d, uint32_t f) -> uint32_t {
        return (b << 16) | ((d & 0xFFu) << 8) | (f & 0xFFu);
    };
    for (size_t i = 0; i < pcie.devices.size(); ++i) {
        const auto& pd = pcie.devices[i];
        pcieByBdf[bdfKey(pd.bus, pd.device, pd.function)] = i;
    }

    std::unordered_map<size_t, std::vector<std::string>> pcieAttachedNames;

    SP_DEVICE_INTERFACE_DATA ifData{};
    ifData.cbSize = sizeof(ifData);

    for (DWORD idx = 0; SetupDiEnumDeviceInterfaces(hDev, nullptr, &kGuidDevInterfaceDisk, idx, &ifData); ++idx) {
        DWORD reqBytes = 0;
        SetupDiGetDeviceInterfaceDetailW(hDev, &ifData, nullptr, 0, &reqBytes, nullptr);
        if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || reqBytes < sizeof(SP_DEVICE_INTERFACE_DETAIL_DATA_W)) {
            continue;
        }
        std::vector<uint8_t> detailBuf(reqBytes, 0);
        auto* detail = reinterpret_cast<SP_DEVICE_INTERFACE_DETAIL_DATA_W*>(detailBuf.data());
        detail->cbSize = sizeof(SP_DEVICE_INTERFACE_DETAIL_DATA_W);

        SP_DEVINFO_DATA devInfo{};
        devInfo.cbSize = sizeof(devInfo);
        if (!SetupDiGetDeviceInterfaceDetailW(hDev, &ifData, detail, reqBytes, nullptr, &devInfo)) {
            continue;
        }

        StorageDriveInfo drv{};
        std::string friendlyName;
        if (!QueryDevPropString(hDev, &devInfo, kPropFriendlyName, friendlyName)) {
            QueryDevPropString(hDev, &devInfo, kPropDeviceDesc, friendlyName);
        }

        bool seekPenaltyKnown = false;
        STORAGE_BUS_TYPE rawBus = BusTypeUnknown;

        HANDLE hDisk = CreateFileW(detail->DevicePath, 0, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                   nullptr, OPEN_EXISTING, 0, nullptr);
        if (hDisk != INVALID_HANDLE_VALUE) {
            STORAGE_DEVICE_NUMBER sdn{};
            DWORD bytesRet = 0;
            if (DeviceIoControl(hDisk, IOCTL_STORAGE_GET_DEVICE_NUMBER, nullptr, 0,
                                &sdn, sizeof(sdn), &bytesRet, nullptr)) {
                drv.driveIndex = static_cast<int>(sdn.DeviceNumber);
            }

            {
                STORAGE_PROPERTY_QUERY q{};
                q.PropertyId = StorageDeviceProperty;
                q.QueryType = PropertyStandardQuery;
                uint8_t outBuf[1024] = {};
                if (DeviceIoControl(hDisk, IOCTL_STORAGE_QUERY_PROPERTY, &q, sizeof(q),
                                    outBuf, sizeof(outBuf), &bytesRet, nullptr) &&
                    bytesRet >= sizeof(STORAGE_DEVICE_DESCRIPTOR)) {
                    const auto* desc = reinterpret_cast<const STORAGE_DEVICE_DESCRIPTOR*>(outBuf);
                    rawBus = desc->BusType;
                    drv.busType = StorageBusTypeName(rawBus);
                    drv.isNvme = (rawBus == BusTypeNvme);

                    auto readOff = [&](DWORD off) -> std::string {
                        if (off == 0 || off >= bytesRet) return {};
                        return CleanStorageString(reinterpret_cast<const char*>(outBuf + off), bytesRet - off);
                    };
                    drv.vendor   = readOff(desc->VendorIdOffset);
                    const std::string prod = readOff(desc->ProductIdOffset);
                    drv.firmware = readOff(desc->ProductRevisionOffset);
                    drv.serial   = readOff(desc->SerialNumberOffset);

                    if (!drv.vendor.empty() && !prod.empty()) {
                        if (ContainsCI(prod, drv.vendor.c_str())) drv.model = prod;
                        else drv.model = drv.vendor + " " + prod;
                    } else if (!prod.empty()) {
                        drv.model = prod;
                    } else {
                        drv.model = drv.vendor;
                    }
                }
            }

            {
                STORAGE_PROPERTY_QUERY q{};
                q.PropertyId = StorageDeviceSeekPenaltyProperty;
                q.QueryType = PropertyStandardQuery;
                DEVICE_SEEK_PENALTY_DESCRIPTOR spd{};
                if (DeviceIoControl(hDisk, IOCTL_STORAGE_QUERY_PROPERTY, &q, sizeof(q),
                                    &spd, sizeof(spd), &bytesRet, nullptr) &&
                    bytesRet >= sizeof(spd)) {
                    drv.isSsd = (spd.IncursSeekPenalty == FALSE);
                    seekPenaltyKnown = true;
                }
            }

            {
                STORAGE_PROPERTY_QUERY q{};
                q.PropertyId = StorageDeviceTrimProperty;
                q.QueryType = PropertyStandardQuery;
                DEVICE_TRIM_DESCRIPTOR trim{};
                if (DeviceIoControl(hDisk, IOCTL_STORAGE_QUERY_PROPERTY, &q, sizeof(q),
                                    &trim, sizeof(trim), &bytesRet, nullptr) &&
                    bytesRet >= sizeof(trim)) {
                    drv.trimSupported = (trim.TrimEnabled != FALSE);
                }
            }

            drv.sizeBytes = QueryDiskCapacityBytes(hDisk, detail->DevicePath);
            CloseHandle(hDisk);
        }

        if (drv.model.empty()) drv.model = friendlyName.empty() ? "Storage Drive" : friendlyName;
        if (drv.busType.empty()) {
            if (ContainsCI(drv.model, "NVMe")) { drv.busType = "NVMe"; drv.isNvme = true; }
            else if (ContainsCI(drv.model, "USB")) drv.busType = "USB";
            else drv.busType = "Storage";
        }
        if (drv.isNvme) {
            drv.isSsd = true;
        } else if (!seekPenaltyKnown) {
            const bool looksHdd = ContainsCI(drv.model, "HDD") || ContainsCI(drv.model, "Barracuda") ||
                                  ContainsCI(drv.model, "IronWolf") || ContainsCI(drv.model, "SkyHawk") ||
                                  ContainsCI(drv.model, "Exos") || ContainsCI(drv.model, "WDC WD") ||
                                  ContainsCI(drv.model, "ST1000") || ContainsCI(drv.model, "ST2000") ||
                                  ContainsCI(drv.model, "ST4000") || ContainsCI(drv.model, "ST8000") ||
                                  ContainsCI(drv.model, "Toshiba HD");
            const bool looksSsd = ContainsCI(drv.model, "SSD") || ContainsCI(drv.model, "NVMe") ||
                                  ContainsCI(drv.model, "Flash") || ContainsCI(drv.model, "Solid State");
            drv.isSsd = looksSsd || !looksHdd;
        }

        uint32_t pBus = 0, pDev = 0, pFunc = 0;
        if (FindAncestorPcieBdf(devInfo.DevInst, pBus, pDev, pFunc)) {
            const auto it = pcieByBdf.find(bdfKey(pBus, pDev, pFunc));
            if (it != pcieByBdf.end()) {
                const PcieDeviceInfo& pd = pcie.devices[it->second];
                drv.hasPcieLink = true;
                drv.pcieBus = pd.bus;
                drv.pcieDevice = pd.device;
                drv.pcieFunction = pd.function;
                if (pd.linkKind == PcieLinkKind::DiscretePcie) {
                    drv.pcieCurGen = pd.currentGen;
                    drv.pcieCurWidth = pd.currentWidth;
                    drv.pcieMaxGen = pd.maxGen;
                    drv.pcieMaxWidth = pd.maxWidth;
                    drv.pcieBwGBs = pd.currentBwGBs > 0.0 ? pd.currentBwGBs : PcieBandwidthGBs(pd.currentGen, pd.currentWidth);
                }

                std::string label = drv.model;
                const std::string cap = FormatShortCapacity(drv.sizeBytes);
                if (!cap.empty() && !ContainsCI(label, "TB") && !ContainsCI(label, "GB")) {
                    label += " (" + cap + ")";
                }
                pcieAttachedNames[it->second].push_back(std::move(label));
            }
        }

        stor.totalBytes += drv.sizeBytes;
        if (drv.isNvme) {
            ++stor.nvmeCount;
            if (drv.pcieCurGen > stor.highestNvmeGen) stor.highestNvmeGen = drv.pcieCurGen;
            if (drv.pcieBwGBs > 0.0) stor.totalNvmeBwGBs += drv.pcieBwGBs;
        } else if (!drv.isSsd) {
            ++stor.hddCount;
        } else if (drv.busType == "SATA") {
            ++stor.sataCount;
        } else {
            ++stor.otherCount;
        }

        stor.drives.push_back(std::move(drv));
    }

    SetupDiDestroyDeviceInfoList(hDev);

    for (const auto& [pcieIdx, names] : pcieAttachedNames) {
        if (names.empty() || pcieIdx >= pcie.devices.size()) continue;
        if (names.size() == 1) {
            pcie.devices[pcieIdx].attachedDriveName = names[0];
        } else {
            pcie.devices[pcieIdx].attachedDriveName =
                names[0] + " (+" + std::to_string(names.size() - 1) + " more)";
        }
    }

    stor.totalDrives = static_cast<int>(stor.drives.size());
    std::sort(stor.drives.begin(), stor.drives.end(), [](const StorageDriveInfo& a, const StorageDriveInfo& b) {
        const int ba = StorageSortBucket(a);
        const int bb = StorageSortBucket(b);
        if (ba != bb) return ba < bb;
        if (a.sizeBytes != b.sizeBytes) return a.sizeBytes > b.sizeBytes;
        return a.driveIndex < b.driveIndex;
    });
}

struct PcieAndStorageCache {
    PcieTopologyInfo pcie;
    StorageTopologyInfo storage;
};

const PcieAndStorageCache& GetPcieAndStorageCache()
{
    static std::once_flag s_once;
    static PcieAndStorageCache s_cache;
    std::call_once(s_once, []() {
        PopulatePcieTopologyInfo(s_cache.pcie);
        PopulateStorageTopologyInfo(s_cache.storage, s_cache.pcie);
    });
    return s_cache;
}

} // namespace

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------
double PcieBandwidthGBs(int gen, int width)
{
    if (width <= 0) return 0.0;
    double perLane = 0.0;
    switch (gen) {
    case 1: perLane = 0.250;  break;   // 2.5 GT/s * 8/10
    case 2: perLane = 0.500;  break;   // 5.0 GT/s * 8/10
    case 3: perLane = 0.9846; break;   // 8.0 GT/s * 128/130
    case 4: perLane = 1.9692; break;   // 16.0 GT/s * 128/130
    case 5: perLane = 3.9385; break;   // 32.0 GT/s * 128/130
    case 6: perLane = 7.563;  break;   // 64.0 GT/s FLIT
    default: return 0.0;
    }
    return perLane * static_cast<double>(width);
}

const SystemMemoryInfo& GetSystemMemoryInfo()
{
    static std::mutex s_mtx;
    static SystemMemoryInfo s_info;
    static bool s_inited = false;

    std::lock_guard<std::mutex> lock(s_mtx);
    if (!s_inited) {
        PopulateSystemMemoryInfo(s_info);
        s_inited = true;
    }
    s_info.measuring = g_probeMeasuring.load(std::memory_order_acquire);
    const bool done = g_probeMeasured.load(std::memory_order_acquire);
    if (done && !s_info.measured) {
        s_info.measuredLatencyNs = g_probeLatencyNs.load(std::memory_order_relaxed);
        s_info.measuredReadGBs = g_probeReadGBs.load(std::memory_order_relaxed);
        s_info.measured = true;
    }
    return s_info;
}

void StartMemoryBenchmarkProbe(uint32_t l3TotalKB)
{
    if (g_probeStarted.exchange(true, std::memory_order_acq_rel)) return;
    g_probeMeasuring.store(true, std::memory_order_release);
    std::thread([l3TotalKB]() {
        RunMemoryProbeWorker(l3TotalKB);
    }).detach();
}

const PcieTopologyInfo& GetPcieTopologyInfo()
{
    return GetPcieAndStorageCache().pcie;
}

const StorageTopologyInfo& GetStorageTopologyInfo()
{
    return GetPcieAndStorageCache().storage;
}

namespace {

const char* VendorNameFromPciId(uint32_t vid)
{
    switch (vid) {
    case 0x10DE: return "NVIDIA";
    case 0x1002: return "AMD";
    case 0x8086: return "Intel";
    case 0x5143:
    case 0x4D4F: return "Qualcomm";
    default:     return "Other";
    }
}

bool ProbeAdapterUmaViaD3D12(IDXGIAdapter1* adapter, bool& outUma)
{
    outUma = false;
    if (!adapter) return false;
    static HMODULE s_d3d12 = LoadLibraryW(L"d3d12.dll");
    if (!s_d3d12) return false;
    using CreateDevFn = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
    static auto s_create = reinterpret_cast<CreateDevFn>(GetProcAddress(s_d3d12, "D3D12CreateDevice"));
    if (!s_create) return false;

    Microsoft::WRL::ComPtr<ID3D12Device> dev;
    if (FAILED(s_create(adapter, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev))) || !dev) return false;

    D3D12_FEATURE_DATA_ARCHITECTURE1 arch1{};
    arch1.NodeIndex = 0;
    if (SUCCEEDED(dev->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1, &arch1, sizeof(arch1)))) {
        outUma = (arch1.UMA != FALSE);
        return true;
    }
    D3D12_FEATURE_DATA_ARCHITECTURE arch0{};
    arch0.NodeIndex = 0;
    if (SUCCEEDED(dev->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE, &arch0, sizeof(arch0)))) {
        outUma = (arch0.UMA != FALSE);
        return true;
    }
    return false;
}

bool HeuristicIsIntegratedGpu(uint32_t vendorId, const std::string& name, uint64_t dedicatedMB, uint64_t sharedMB)
{
    if (vendorId == 0x10DE) return false; // NVIDIA desktop/laptop GPUs on Windows x64 are discrete
    if (vendorId == 0x5143 || vendorId == 0x4D4F || ContainsCI(name, "Adreno")) return true; // Qualcomm SoC iGPU
    // Explicit Intel discrete Arc A/B cards vs Intel iGPUs
    if (vendorId == 0x8086) {
        if (ContainsCI(name, "UHD") || ContainsCI(name, "Iris") || ContainsCI(name, "HD Graphics") ||
            ContainsCI(name, "140V") || ContainsCI(name, "130V") || ContainsCI(name, "140T") || ContainsCI(name, "130T")) {
            return true;
        }
        return dedicatedMB <= 2048 && sharedMB >= 2048;
    }
    // AMD iGPUs: Radeon 780M/890M/680M/610M/8060S, Vega iGPU, or Ryzen 7000/9000 "AMD Radeon(TM) Graphics"
    if (vendorId == 0x1002) {
        if (ContainsCI(name, "890M") || ContainsCI(name, "880M") || ContainsCI(name, "860M") || ContainsCI(name, "840M") ||
            ContainsCI(name, "780M") || ContainsCI(name, "760M") || ContainsCI(name, "740M") ||
            ContainsCI(name, "680M") || ContainsCI(name, "660M") || ContainsCI(name, "610M") ||
            ContainsCI(name, "8060S") || ContainsCI(name, "8050S")) {
            return true;
        }
        return dedicatedMB <= 2048 && sharedMB >= 2048 && !ContainsCI(name, "RX ");
    }
    return dedicatedMB <= 1024 && sharedMB >= 2048;
}

void PopulateSystemGpuAdapters(std::vector<SystemGpuAdapterInfo>& out)
{
    out.clear();
    Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) || !factory) return;

    // Count physical PCI/PCIe display controllers so Windows WDDM virtual/clone adapters
    // (e.g. indirect display / RDP clones of the same GPU) aren't listed twice.
    int physicalDisplayCount = 0;
    for (const auto& pd : GetPcieTopologyInfo().devices) {
        if (pd.baseClass == 0x03 || ContainsCI(pd.deviceClass, "Display")) ++physicalDisplayCount;
    }

    const GpuAdapterTarget active = GpuAdapter::Get();
    std::unordered_set<uint64_t> seenLuids;
    std::unordered_map<std::string, int> seenSigCounts;

    for (UINT i = 0;; ++i) {
        Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
        if (factory->EnumAdapters1(i, &adapter) == DXGI_ERROR_NOT_FOUND) break;
        if (!adapter) continue;

        DXGI_ADAPTER_DESC1 desc{};
        if (FAILED(adapter->GetDesc1(&desc))) continue;
        if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0) continue; // skip Microsoft Basic Render Driver
        if (desc.VendorId == 0x1414) continue;                        // Microsoft WARP

        const uint64_t luidKey = (static_cast<uint64_t>(static_cast<uint32_t>(desc.AdapterLuid.HighPart)) << 32) |
                                 static_cast<uint32_t>(desc.AdapterLuid.LowPart);
        if (!seenLuids.insert(luidKey).second) continue;

        const std::string name = TrimAscii(WideToUtf8(desc.Description));
        const uint64_t dedMB = static_cast<uint64_t>(desc.DedicatedVideoMemory / (1024ull * 1024ull));
        const std::string sig = std::to_string(desc.VendorId) + ":" + std::to_string(desc.DeviceId) + ":" +
                                std::to_string(dedMB) + ":" + name;
        int& sigCount = seenSigCounts[sig];
        if (sigCount >= 1 && physicalDisplayCount > 0 && static_cast<int>(out.size()) >= physicalDisplayCount) {
            continue; // skip WDDM virtual/clone duplicate of the same physical GPU
        }
        ++sigCount;

        SystemGpuAdapterInfo info{};
        info.name = name;
        info.vendorId = desc.VendorId;
        info.deviceId = desc.DeviceId;
        info.vendor = VendorNameFromPciId(desc.VendorId);
        info.luidLow = static_cast<uint32_t>(desc.AdapterLuid.LowPart);
        info.luidHigh = static_cast<int32_t>(desc.AdapterLuid.HighPart);
        info.dedicatedVramMB = dedMB;
        info.sharedSysMemMB = static_cast<uint64_t>(desc.SharedSystemMemory / (1024ull * 1024ull));

        bool uma = false;
        if (ProbeAdapterUmaViaD3D12(adapter.Get(), uma)) {
            info.isIntegrated = uma;
            info.umaVerified = true;
        } else {
            info.isIntegrated = HeuristicIsIntegratedGpu(info.vendorId, info.name, info.dedicatedVramMB, info.sharedSysMemMB);
        }

        uint8_t luidBytes[8] = {};
        std::memcpy(luidBytes, &desc.AdapterLuid, 8);
        if (active.valid) {
            info.isActive = GpuAdapter::MatchesLuid(luidBytes, active.luid);
        }

        info.units = QueryGpuUnits(info.vendor, info.name, info.dedicatedVramMB);
        // Correlate integrated GPU (UMA) memory bus width & memory type directly with actual system RAM!
        if (info.isIntegrated) {
            const SystemMemoryInfo& sysMem = GetSystemMemoryInfo();
            if (sysMem.totalBusBits > 0) {
                info.units.memBusBits = sysMem.totalBusBits;
            }
            if (!sysMem.typeName.empty() && sysMem.typeName != "DRAM") {
                if (sysMem.typeName == "DDR5")         info.units.memType = "Unified DDR5";
                else if (sysMem.typeName == "DDR4")    info.units.memType = "Unified DDR4";
                else if (sysMem.typeName == "DDR3")    info.units.memType = "Unified DDR3";
                else if (sysMem.typeName == "LPDDR5")  info.units.memType = "Unified LPDDR5";
                else if (sysMem.typeName == "LPDDR4")  info.units.memType = "Unified LPDDR4";
            }
        }
        out.push_back(std::move(info));
    }

    // Ensure at least one adapter is marked active if GpuAdapter::Get() wasn't set yet
    if (!out.empty()) {
        bool anyActive = false;
        for (const auto& a : out) if (a.isActive) { anyActive = true; break; }
        if (!anyActive) out[0].isActive = true;
    }

    // Sort: active GPU first, then discrete GPUs (by VRAM desc), then integrated GPUs
    std::sort(out.begin(), out.end(), [](const SystemGpuAdapterInfo& a, const SystemGpuAdapterInfo& b) {
        if (a.isActive != b.isActive) return a.isActive > b.isActive;
        if (a.isIntegrated != b.isIntegrated) return a.isIntegrated < b.isIntegrated;
        return a.dedicatedVramMB > b.dedicatedVramMB;
    });
}

} // namespace

const std::vector<SystemGpuAdapterInfo>& GetSystemGpuAdapters()
{
    static std::once_flag s_once;
    static std::vector<SystemGpuAdapterInfo> s_gpus;
    std::call_once(s_once, []() {
        PopulateSystemGpuAdapters(s_gpus);
    });
    return s_gpus;
}
