#include "cpu_features.h"

#include <windows.h>
#include <setupapi.h>
#include <devpropdef.h>
#if defined(_M_AMD64) || defined(_M_IX86)
#include <intrin.h>
#include <immintrin.h>
#endif
#include <algorithm>
#include <bit>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#pragma comment(lib, "setupapi.lib")

#if defined(_M_AMD64) || defined(_M_IX86)
namespace {
struct Regs { int a, b, c, d; };
Regs cpuid(int leaf, int sub = 0) { Regs r; __cpuidex(&r.a, leaf, sub); return r; }
bool bit(int v, int n) { return (v >> n) & 1; }
}
#endif

namespace {
// SIMD_FAKE_TOPOLOGY=<cores>x<smt>[,groups=<n>][,ecores=<k>]: a synthetic topology for testing
// the card, the thread pool and the core selector without the hardware.
bool FakeTopology(CpuFeatures& f)
{
    char buf[128];
    if (!GetEnvironmentVariableA("SIMD_FAKE_TOPOLOGY", buf, sizeof(buf)) || !buf[0]) return false;
    int cores = 0, smt = 1, groups = 0, ecores = 0;
    if (sscanf_s(buf, "%dx%d", &cores, &smt) < 1 || cores < 1) return false;
    cores = std::min(cores, 512); smt = std::clamp(smt, 1, 2);
    if (const char* g = std::strstr(buf, "groups=")) groups = std::atoi(g + 7);
    if (const char* e = std::strstr(buf, "ecores=")) ecores = std::clamp(std::atoi(e + 7), 0, 512);
    const int total = cores + ecores, logicalTotal = cores * smt + ecores;
    if (groups < 1) groups = (logicalTotal + 63) / 64;
    groups = std::clamp(groups, 1, 64);
    f.fakeTopology = true;
    f.groupCount = groups;
    f.groupSize.assign(groups, 0);
    int idx = 0;
    for (int c = 0; c < total; ++c) {
        const bool e = c >= cores;
        const int grp = std::min(groups - 1, (int)((long long)c * groups / total));
        const int n = e ? 1 : smt;
        for (int t = 0; t < n; ++t) {
            f.logical.push_back({ idx++, c, e ? 0 : 1, ecores ? 0 : c / 8, grp, f.groupSize[grp]++, t });
        }
    }
    f.physicalCores = total;
    f.l3Groups = ecores ? 1 : (cores + 7) / 8;
    f.numaNodes = 1;
    f.packages = 1;
    f.caches = {
        { 1, 1, 32, 64, 8, total, smt },
        { 1, 2, 32, 64, 8, total, smt },
        { 2, 0, 512, 64, 8, total, smt },
        { 3, 0, 16384, 64, 16, std::max(1, f.l3Groups), std::max(1, logicalTotal / std::max(1, f.l3Groups)) },
    };
    return true;
}

void QueryCaches(CpuFeatures& f)
{
    f.caches.clear();
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationCache, nullptr, &len);
    if (!len) return;
    std::vector<uint64_t> buf((len + sizeof(uint64_t) - 1) / sizeof(uint64_t));
    auto* base = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data());
    if (!GetLogicalProcessorInformationEx(RelationCache, base, &len)) return;

    const auto* bytes = reinterpret_cast<const char*>(buf.data());
    for (DWORD off = 0; off < len;) {
        auto* e = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(bytes + off);
        if (e->Size == 0 || e->Size > len - off) break;
        if (e->Relationship == RelationCache) {
            const CACHE_RELATIONSHIP& c = e->Cache;
            const int level = static_cast<int>(c.Level);
            const int type = static_cast<int>(c.Type);   // 0=Unified, 1=Inst, 2=Data
            if (level > 0 && type >= 0 && type <= 2) {
                const uint32_t sizeKB = static_cast<uint32_t>(c.CacheSize / 1024u);
                const uint16_t lineBytes = static_cast<uint16_t>(c.LineSize);
                const uint16_t ways = static_cast<uint16_t>(c.Associativity);
                int shared = 0;
                if (c.GroupCount > 1) {
                    for (WORD k = 0; k < c.GroupCount; ++k)
                        shared += std::popcount(static_cast<uint64_t>(c.GroupMasks[k].Mask));
                } else {
                    shared += std::popcount(static_cast<uint64_t>(c.GroupMask.Mask));
                }
                shared = std::max(1, shared);

                bool merged = false;
                for (auto& d : f.caches) {
                    if (d.level == level && d.type == type && d.sizeKB == sizeKB &&
                        d.lineBytes == lineBytes && d.ways == ways && d.sharedByLogical == shared) {
                        ++d.instanceCount;
                        merged = true;
                        break;
                    }
                }
                if (!merged) {
                    f.caches.push_back({ level, type, sizeKB, lineBytes, ways, 1, shared });
                }
            }
        }
        off += e->Size;
    }

    std::sort(f.caches.begin(), f.caches.end(), [](const CpuFeatures::CacheDesc& a, const CpuFeatures::CacheDesc& b) {
        if (a.level != b.level) return a.level < b.level;
        if (a.type != b.type) return a.type < b.type;
        return a.sizeKB > b.sizeKB;
    });
}

void RealTopology(CpuFeatures& f)
{
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationAll, nullptr, &len);
    std::vector<uint64_t> buf((len + sizeof(uint64_t) - 1) / sizeof(uint64_t));
    auto* base = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data());
    f.groupCount = std::max<int>(1, GetActiveProcessorGroupCount());
    f.groupSize.assign(f.groupCount, 0);
    for (int g = 0; g < f.groupCount; ++g) f.groupSize[g] = (int)GetActiveProcessorCount((WORD)g);
    std::vector<int> groupBase(f.groupCount + 1, 0);
    for (int g = 0; g < f.groupCount; ++g) groupBase[g + 1] = groupBase[g] + f.groupSize[g];
    const int total = groupBase[f.groupCount];
    std::vector<int> coreOf(total, -1), effOf(total, 0), l3Of(total, -1), smtOf(total, 0);
    int numa = 0, pkg = 0;
    if (len && GetLogicalProcessorInformationEx(RelationAll, base, &len)) {
        int core = 0, l3 = 0;
        auto forMask = [&](const GROUP_AFFINITY& ga, auto&& fn) {
            if (ga.Group >= f.groupCount) return;
            for (int i = 0; i < 64; ++i)
                if (ga.Mask & (KAFFINITY(1) << i)) {
                    const int g = groupBase[ga.Group] + i;
                    if (i < f.groupSize[ga.Group]) fn(g);
                }
        };
        const auto* bytes = reinterpret_cast<const char*>(buf.data());
        for (DWORD off = 0; off < len;) {
            auto* e = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(bytes + off);
            if (e->Size == 0 || e->Size > len - off) break;
            if (e->Relationship == RelationProcessorCore) {
                int sib = 0;
                for (WORD k = 0; k < std::max<WORD>(1, e->Processor.GroupCount); ++k)
                    forMask(e->Processor.GroupMask[k], [&](int g) { coreOf[g] = core; effOf[g] = e->Processor.EfficiencyClass; smtOf[g] = sib++; });
                ++core;
            } else if (e->Relationship == RelationCache && e->Cache.Level == 3) {
                if (e->Cache.GroupCount > 1)
                    for (WORD k = 0; k < e->Cache.GroupCount; ++k) forMask(e->Cache.GroupMasks[k], [&](int g) { l3Of[g] = l3; });
                else
                    forMask(e->Cache.GroupMask, [&](int g) { l3Of[g] = l3; });
                ++l3;
            } else if (e->Relationship == RelationNumaNode) {
                ++numa;
            } else if (e->Relationship == RelationProcessorPackage) {
                ++pkg;
            }
            off += e->Size;
        }
        f.physicalCores = core;
        f.l3Groups = l3;
    }
    f.numaNodes = std::max(1, numa);
    f.packages = std::max(1, pkg);
    QueryCaches(f);
    for (int g = 0, idx = 0; g < f.groupCount; ++g)
        for (int i = 0; i < f.groupSize[g]; ++i, ++idx)
            if (coreOf[idx] >= 0) f.logical.push_back({ idx, coreOf[idx], effOf[idx], l3Of[idx], g, i, smtOf[idx] });
    if (f.logical.empty()) {   // API failed: one core per logical processor
        for (int g = 0, idx = 0; g < f.groupCount; ++g)
            for (int i = 0; i < f.groupSize[g]; ++i, ++idx) f.logical.push_back({ idx, idx, 0, 0, g, i, 0 });
        f.physicalCores = (int)f.logical.size();
    }
}

bool HasCI(const std::string& hay, const char* needle)
{
    if (!needle || !*needle) return false;
    auto low = [](const std::string& s) {
        std::string r = s;
        for (char& ch : r) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        return r;
    };
    return low(hay).find(low(needle)) != std::string::npos;
}

bool HasWordCI(const std::string& hay, const char* needle)
{
    if (!needle || !*needle) return false;
    std::string h = hay, n = needle;
    for (char& ch : h) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    for (char& ch : n) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    size_t pos = 0;
    while ((pos = h.find(n, pos)) != std::string::npos) {
        const bool leftOk = (pos == 0) || !std::isalpha(static_cast<unsigned char>(h[pos - 1]));
        const size_t end = pos + n.size();
        const bool rightOk = (end >= h.size()) || !std::isalpha(static_cast<unsigned char>(h[end]));
        if (leftOk && rightOk) return true;
        pos += 1;
    }
    return false;
}

constexpr DEVPROPKEY kPropDeviceDesc = {
    { 0xa45c254e, 0xdf1c, 0x4efd, { 0x80, 0x20, 0x67, 0xd1, 0x46, 0xa8, 0x50, 0xe0 } }, 2
};
constexpr DEVPROPKEY kPropDeviceClass = {
    { 0xa45c254e, 0xdf1c, 0x4efd, { 0x80, 0x20, 0x67, 0xd1, 0x46, 0xa8, 0x50, 0xe0 } }, 9
};
constexpr DEVPROPKEY kPropFriendlyName = {
    { 0xa45c254e, 0xdf1c, 0x4efd, { 0x80, 0x20, 0x67, 0xd1, 0x46, 0xa8, 0x50, 0xe0 } }, 14
};

std::string WideToUtf8Trimmed(const wchar_t* ws)
{
    if (!ws || !*ws) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string out(static_cast<size_t>(n - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws, -1, out.data(), n, nullptr, nullptr);
    const size_t first = out.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const size_t last = out.find_last_not_of(" \t\r\n");
    return out.substr(first, last - first + 1);
}

bool QueryDevPropString(HDEVINFO set, SP_DEVINFO_DATA* dev, const DEVPROPKEY& key, std::string& out)
{
    out.clear();
    DEVPROPTYPE propType = 0;
    DWORD reqBytes = 0;
    SetupDiGetDevicePropertyW(set, dev, &key, &propType, nullptr, 0, &reqBytes, 0);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || reqBytes < 2) return false;
    std::vector<wchar_t> buf(reqBytes / sizeof(wchar_t) + 1, L'\0');
    if (!SetupDiGetDevicePropertyW(set, dev, &key, &propType, reinterpret_cast<PBYTE>(buf.data()), reqBytes, nullptr, 0)) {
        return false;
    }
    if (propType != DEVPROP_TYPE_STRING && propType != DEVPROP_TYPE_STRING_LIST) return false;
    out = WideToUtf8Trimmed(buf.data());
    return !out.empty();
}

void DetectOnboardAi(CpuFeatures& f)
{
    HDEVINFO hDev = SetupDiGetClassDevsW(nullptr, nullptr, nullptr, DIGCF_PRESENT | DIGCF_ALLCLASSES);
    if (hDev != INVALID_HANDLE_VALUE) {
        SP_DEVINFO_DATA devData{};
        devData.cbSize = sizeof(devData);

        std::string bestName;
        int bestScore = 0;

        for (DWORD idx = 0; SetupDiEnumDeviceInfo(hDev, idx, &devData); ++idx) {
            std::string devClass, friendly, desc;
            QueryDevPropString(hDev, &devData, kPropDeviceClass, devClass);
            QueryDevPropString(hDev, &devData, kPropFriendlyName, friendly);
            QueryDevPropString(hDev, &devData, kPropDeviceDesc, desc);

            const std::string& name = !friendly.empty() ? friendly : desc;
            if (HasCI(devClass, "Display") || HasCI(devClass, "HIDClass")) continue;
            if (HasCI(name, "RTX") || HasCI(name, "GTX") || HasCI(name, "GeForce") ||
                HasCI(name, "Radeon") || HasCI(name, "Quadro") ||
                HasCI(name, "Intel(R) Arc") || HasCI(name, "Graphics")) {
                continue;
            }

            const bool isComputeAccel = HasCI(devClass, "ComputeAccelerator");
            const bool isKnownNpuName =
                HasWordCI(name, "NPU") ||
                HasCI(name, "Neural Processing") ||
                HasCI(name, "Intel(R) AI Boost") ||
                HasCI(name, "Intel AI Boost") ||
                HasCI(name, "AMD IPU") ||
                HasCI(name, "AMD NPU") ||
                HasCI(name, "Ryzen AI") ||
                HasCI(name, "Hexagon") ||
                (HasCI(name, "Snapdragon") && HasWordCI(name, "NPU"));

            if (!isComputeAccel && !isKnownNpuName) continue;

            int score = (isComputeAccel ? 2 : 0) + (isKnownNpuName ? 2 : 0);
            if (HasCI(name, "AI Boost") || HasCI(name, "AMD IPU") || HasCI(name, "AMD NPU") ||
                HasCI(name, "Ryzen AI") || HasCI(name, "Hexagon") || HasWordCI(name, "NPU")) {
                score += 1;
            }
            if (score > bestScore) {
                bestScore = score;
                bestName = name.empty() ? "On-Die NPU" : name;
            }
        }
        SetupDiDestroyDeviceInfoList(hDev);

        if (bestScore > 0) {
            f.ai.hasNpu = true;
            f.ai.npuName = bestName;

            if (f.vendor == "AuthenticAMD" || HasCI(bestName, "AMD") ||
                HasCI(bestName, "Ryzen AI") || HasCI(bestName, "XDNA")) {
                if (HasCI(bestName, "XDNA 2") || HasCI(bestName, "XDNA2") ||
                    f.microarch == "Zen 5" || HasCI(f.brand, "Ryzen AI 3") ||
                    HasCI(f.brand, "Ryzen AI Max")) {
                    f.ai.npuArch = "AMD XDNA 2";
                    f.ai.npuTops = 50;
                } else {
                    f.ai.npuArch = "AMD XDNA";
                    f.ai.npuTops = 16;
                }
            } else if (f.vendor == "GenuineIntel" || HasCI(bestName, "Intel") ||
                       HasCI(bestName, "AI Boost")) {
                f.ai.npuArch = "Intel AI Boost";
                if (f.microarch == "Lunar Lake" || HasCI(f.brand, "200V") || HasCI(bestName, "NPU 4")) {
                    f.ai.npuTops = 48;
                } else if (f.microarch == "Meteor Lake" || f.microarch == "Arrow Lake") {
                    f.ai.npuTops = 13;
                }
            } else if (HasCI(f.vendor, "Qualcomm") || HasCI(f.brand, "Snapdragon") ||
                       HasCI(f.brand, "Oryon") || HasCI(bestName, "Hexagon") ||
                       HasCI(bestName, "Qualcomm")) {
                f.ai.npuArch = "Qualcomm Hexagon NPU";
                if (f.microarch == "Qualcomm Oryon" || HasCI(f.brand, "Snapdragon X") ||
                    HasCI(f.brand, "X1E") || HasCI(f.brand, "X1P")) {
                    f.ai.npuTops = 45;
                }
            } else {
                f.ai.npuArch = "On-Die NPU";
            }
        }
    }

    f.ai.hasMatrixUnit = (f.amxTile || f.amxInt8 || f.amxBf16);
    f.ai.hasVectorAi = (f.avxVnni || f.avxVnniInt8 || f.avxVnniInt16 ||
                        f.avx512vnni || f.avx512bf16 || f.avx512fp16 || f.armDotProd);

    std::vector<std::string> parts;
    if (f.ai.hasNpu) {
        std::string npuPart;
        if (f.ai.npuArch == "AMD XDNA 2") npuPart = "XDNA 2 NPU";
        else if (f.ai.npuArch == "AMD XDNA") npuPart = "XDNA NPU";
        else if (f.ai.npuArch == "Intel AI Boost") npuPart = "Intel AI Boost NPU";
        else if (f.ai.npuArch == "Qualcomm Hexagon NPU") npuPart = "Hexagon NPU";
        else npuPart = "On-Die NPU";
        if (f.ai.npuTops > 0) npuPart += " (" + std::to_string(f.ai.npuTops) + " TOPS)";
        parts.push_back(std::move(npuPart));
    }
    if (f.ai.hasMatrixUnit) {
        parts.push_back("AMX Matrix Tiles");
    }
    if (f.ai.hasVectorAi) {
        if (f.avx512vnni || f.avx512bf16 || f.avx512fp16) {
            std::string v = "AVX-512 ";
            bool first = true;
            auto addTok = [&](const char* tok) {
                if (!first) v += '/';
                v += tok;
                first = false;
            };
            if (f.avx512vnni) addTok("VNNI");
            if (f.avx512bf16) addTok("BF16");
            if (f.avx512fp16) addTok("FP16");
            parts.push_back(std::move(v));
        } else if (f.avxVnni || f.avxVnniInt8 || f.avxVnniInt16) {
            std::string v = "AVX-VNNI";
            if (f.avxVnniInt8) v += "/INT8";
            if (f.avxVnniInt16) v += "/INT16";
            parts.push_back(std::move(v));
        } else if (f.armDotProd) {
            parts.push_back("ARM DotProd");
        }
    }

    if (parts.empty()) {
        if (f.avx2 && f.fma) f.ai.summary = "AVX2 Vector FMA (no dedicated NPU/AMX)";
        else if (f.avx2) f.ai.summary = "AVX2 Vector (no dedicated NPU/AMX)";
        else if (f.avx) f.ai.summary = "AVX Vector (no dedicated NPU/AMX)";
        else if (f.hasNeon) f.ai.summary = "ARM NEON Vector (no dedicated NPU)";
        else f.ai.summary = "Scalar / SSE Baseline (no dedicated NPU/AMX)";
    } else {
        for (size_t i = 0; i < parts.size(); ++i) {
            if (i > 0) f.ai.summary += " \xC2\xB7 ";
            f.ai.summary += parts[i];
        }
    }
}

#if defined(_M_AMD64) || defined(_M_IX86)
std::string ClassifyX86Microarch(const CpuFeatures& f, uint32_t eax1)
{
    const uint32_t stepping   = eax1 & 0xFu;
    const uint32_t baseModel  = (eax1 >> 4) & 0xFu;
    const uint32_t baseFamily = (eax1 >> 8) & 0xFu;
    const uint32_t extModel   = (eax1 >> 16) & 0xFu;
    const uint32_t extFamily  = (eax1 >> 20) & 0xFFu;
    const uint32_t family     = (baseFamily == 0xFu) ? (baseFamily + extFamily) : baseFamily;
    const uint32_t model      = (baseFamily == 0x6u || baseFamily == 0xFu) ? ((extModel << 4) | baseModel) : baseModel;

    if (f.vendor == "AuthenticAMD") {
        switch (family) {
        case 0x10: return "K10";
        case 0x11: return "K8 / Griffin";
        case 0x12: return "K10 (Llano)";
        case 0x14: return "Bobcat";
        case 0x15:
            if (model <= 0x01u) return "Bulldozer";
            if (model == 0x02u || (model >= 0x10u && model <= 0x1Fu)) return "Piledriver";
            if (model >= 0x30u && model <= 0x3Fu) return "Steamroller";
            if (model >= 0x60u && model <= 0x7Fu) return "Excavator";
            return "Bulldozer";
        case 0x16: return "Jaguar / Puma";
        case 0x17:
            if (model == 0x08u || model == 0x18u) return "Zen+";
            if (model == 0x01u || model == 0x11u || model == 0x20u) return "Zen 1";
            if (model >= 0x30u) return "Zen 2";
            return "Zen 1";
        case 0x18: return "Zen 1 (Dhyana)";
        case 0x19:
            if (model >= 0x40u && model <= 0x4Fu) return "Zen 3+";
            if ((model >= 0x10u && model <= 0x1Fu) || (model >= 0x60u && model <= 0xAFu)) return "Zen 4";
            return "Zen 3";
        case 0x1A: return "Zen 5";
        default:   return family < 0x10u ? "AMD K8" : "AMD x86-64";
        }
    }

    if (f.vendor == "GenuineIntel") {
        if (family == 0x06u) {
            switch (model) {
            case 0x0Fu: case 0x16u: case 0x17u: case 0x1Du: return "Core 2";
            case 0x1Au: case 0x1Eu: case 0x1Fu: case 0x2Eu: return "Nehalem";
            case 0x25u: case 0x2Cu: case 0x2Fu:             return "Westmere";
            case 0x2Au: case 0x2Du:                         return "Sandy Bridge";
            case 0x3Au: case 0x3Eu:                         return "Ivy Bridge";
            case 0x3Cu: case 0x3Fu: case 0x45u: case 0x46u: return "Haswell";
            case 0x3Du: case 0x47u: case 0x4Fu: case 0x56u: return "Broadwell";
            case 0x4Eu: case 0x5Eu:                         return "Skylake";
            case 0x55u: return stepping >= 5u ? "Cascade Lake" : "Skylake-X";
            case 0x8Eu: case 0x9Eu: return stepping >= 10u ? "Coffee Lake" : "Kaby Lake";
            case 0xA5u: case 0xA6u:                         return "Comet Lake";
            case 0x66u:                                     return "Cannon Lake";
            case 0x6Au: case 0x6Cu: case 0x7Du: case 0x7Eu: return "Ice Lake";
            case 0x8Cu: case 0x8Du:                         return "Tiger Lake";
            case 0xA7u:                                     return "Rocket Lake";
            case 0x97u: case 0x9Au: case 0xBEu:             return "Alder Lake";
            case 0xB7u: case 0xBAu: case 0xBFu:             return "Raptor Lake";
            case 0xAAu: case 0xACu:                         return "Meteor Lake";
            case 0xB5u: case 0xC5u: case 0xC6u:             return "Arrow Lake";
            case 0xBDu:                                     return "Lunar Lake";
            case 0xCCu:                                     return "Panther Lake";
            case 0x8Fu:                                     return "Sapphire Rapids";
            case 0xCFu:                                     return "Emerald Rapids";
            case 0xADu: case 0xAEu:                         return "Granite Rapids";
            case 0xAFu:                                     return "Sierra Forest";
            case 0xDDu:                                     return "Clearwater Forest";
            case 0x7Au:                                     return "Goldmont Plus";
            case 0x86u: case 0x96u: case 0x9Cu:             return "Tremont";
            default: break;
            }
        }
        if (f.avx10)    return "Intel AVX10";
        if (f.avx512f)  return "Intel Core (AVX-512)";
        if (f.avx2)     return "Intel Core (AVX2)";
        return "Intel x86-64";
    }

    if (HasCI(f.brand, "Virtual") || HasCI(f.vendor, "KVM") || HasCI(f.vendor, "Microsoft Hv"))
        return "Virtual x86-64";
    return "x86-64";
}
#elif defined(_M_ARM64) || defined(__aarch64__)
std::string ClassifyArm64Microarch(const CpuFeatures& f)
{
    if (HasCI(f.brand, "Oryon") || HasCI(f.brand, "Snapdragon X") || HasCI(f.brand, "X1E") || HasCI(f.brand, "X1P"))
        return "Qualcomm Oryon";
    if (HasCI(f.brand, "SQ3")) return "Microsoft SQ3 (Kryo)";
    if (HasCI(f.brand, "SQ2")) return "Microsoft SQ2 (Kryo)";
    if (HasCI(f.brand, "SQ1")) return "Microsoft SQ1 (Kryo)";
    if (HasCI(f.brand, "Apple")) return "Apple Silicon";
    if (HasCI(f.brand, "Ampere") || HasCI(f.brand, "Altra")) return "Ampere Altra (ARMv8.2)";
    if (HasCI(f.brand, "Cobalt")) return "Microsoft Cobalt (ARMv9)";
    if (HasCI(f.brand, "Snapdragon") || HasCI(f.brand, "Qualcomm") || HasCI(f.brand, "Kryo"))
        return "Qualcomm Kryo";
    if (f.armDotProd) return "ARMv8.2+ (Generic)";
    return "ARMv8-A";
}
#endif
}

CpuFeatures DetectCpu()
{
    CpuFeatures f;

#if defined(_M_AMD64) || defined(_M_IX86)
    Regs r0 = cpuid(0);
    const uint32_t maxLeaf = static_cast<uint32_t>(r0.a);
    char vendor[13] = {};
    std::memcpy(vendor + 0, &r0.b, 4);
    std::memcpy(vendor + 4, &r0.d, 4);
    std::memcpy(vendor + 8, &r0.c, 4);
    f.vendor = vendor;

    const uint32_t maxExt = static_cast<uint32_t>(cpuid(static_cast<int>(0x80000000u)).a);
    if (maxExt >= 0x80000004u) {
        char brand[49] = {};
        for (int i = 0; i < 3; ++i) {
            Regs r = cpuid(static_cast<int>(0x80000002u + static_cast<uint32_t>(i)));
            std::memcpy(brand + i * 16, &r, 16);
        }
        f.brand = brand;
        const size_t first = f.brand.find_first_not_of(' ');
        if (first == std::string::npos) f.brand.clear();
        else f.brand.erase(0, first);
        while (!f.brand.empty() && f.brand.back() == ' ') f.brand.pop_back();
    }

    unsigned long long xcr0 = 0;
    uint32_t eax1 = 0;
    if (maxLeaf >= 1u) {
        Regs r1 = cpuid(1);
        eax1 = static_cast<uint32_t>(r1.a);
        f.mmx    = bit(r1.d, 23);
        f.sse    = bit(r1.d, 25);
        f.sse2   = bit(r1.d, 26);
        f.sse3   = bit(r1.c, 0);
        f.pclmul = bit(r1.c, 1);
        f.ssse3  = bit(r1.c, 9);
        f.fma    = bit(r1.c, 12);
        f.sse41  = bit(r1.c, 19);
        f.sse42  = bit(r1.c, 20);
        f.movbe  = bit(r1.c, 22);
        f.rdrand = bit(r1.c, 30);
        f.popcnt = bit(r1.c, 23);
        f.aes    = bit(r1.c, 25);
        const bool osxsave = bit(r1.c, 27);
        f.avx    = bit(r1.c, 28);
        f.f16c   = bit(r1.c, 29);

        if (osxsave) {
            xcr0 = _xgetbv(0);
            f.osAvx    = (xcr0 & 0x6ULL) == 0x6ULL;               // XMM + YMM state
            f.osAvx512 = (xcr0 & 0xE6ULL) == 0xE6ULL;             // + opmask, ZMM_Hi256, Hi16_ZMM
            f.osAmx    = (xcr0 & 0x60000ULL) == 0x60000ULL;       // XTILECFG + XTILEDATA
            f.osApx    = (xcr0 & (1ULL << 19)) != 0;              // APX EGPRs state
        }
    }

    if (maxLeaf >= 7u) {
        Regs r7 = cpuid(7, 0);
        f.bmi1         = bit(r7.b, 3);
        f.avx2         = bit(r7.b, 5);
        f.bmi2         = bit(r7.b, 8);
        f.avx512f      = bit(r7.b, 16);
        f.avx512dq     = bit(r7.b, 17);
        f.rdseed       = bit(r7.b, 18);
        f.adx          = bit(r7.b, 19);
        f.avx512ifma   = bit(r7.b, 21);
        f.avx512cd     = bit(r7.b, 28);
        f.sha          = bit(r7.b, 29);
        f.avx512bw     = bit(r7.b, 30);
        f.avx512vl     = bit(r7.b, 31);
        f.avx512vbmi   = bit(r7.c, 1);
        f.avx512vbmi2  = bit(r7.c, 6);
        f.gfni         = bit(r7.c, 8);
        f.vaes         = bit(r7.c, 9);
        f.vpclmul      = bit(r7.c, 10);
        f.avx512vnni   = bit(r7.c, 11);
        f.avx512bitalg = bit(r7.c, 12);
        f.avx512vpopcntdq = bit(r7.c, 14);
        f.amxBf16      = bit(r7.d, 22);
        f.avx512fp16   = bit(r7.d, 23);
        f.amxTile      = bit(r7.d, 24);
        f.amxInt8      = bit(r7.d, 25);

        if (static_cast<uint32_t>(r7.a) >= 1u) {
            Regs r71 = cpuid(7, 1);
            f.sha512       = bit(r71.a, 0);
            f.sm3          = bit(r71.a, 1);
            f.sm4          = bit(r71.a, 2);
            f.avxVnni      = bit(r71.a, 4);
            f.avx512bf16   = bit(r71.a, 5);
            f.avxIfma      = bit(r71.a, 23);
            f.avxVnniInt8  = bit(r71.d, 4);
            f.avxVnniInt16 = bit(r71.d, 10);
            f.avx10        = bit(r71.d, 19);
            f.apx          = bit(r71.d, 21);

            if (f.avx10 && maxLeaf >= 0x24u) {
                Regs r24 = cpuid(0x24, 0);
                f.avx10Version = r24.b & 0xFF;
                // Bit 18 = 512-bit vectors. (AVX10.2 made 512-bit mandatory, so
                // newer parts may treat these bits as reserved-set.)
                f.avx10_512 = bit(r24.b, 18) || f.avx10Version >= 2;
            }
        }
    }

    if (maxExt >= 0x80000001u) {
        Regs re = cpuid(static_cast<int>(0x80000001u));
        f.lzcnt       = bit(re.c, 5);
        f.sse4a       = bit(re.c, 6);
        f.tbm         = bit(re.c, 21);
        f.xop         = bit(re.c, 11);
        f.fma4        = bit(re.c, 16);
        f.mmxExt      = bit(re.d, 22);
        f.amd3dnowExt = bit(re.d, 30);
        f.amd3dnow    = bit(re.d, 31);
    }

    // Windows AMX XFD / Optional XState opt-in: verify palette 1 geometry, OS XState
    // mask, process opt-in and thread-enabled state so AMX cannot fault with #NM.
    if (f.amxTile && (xcr0 & 0x60000ULL) == 0x60000ULL) {
        bool amxOk = true;
        if (maxLeaf >= 0x1Du) {
            Regs r1d0 = cpuid(0x1D, 0);
            if (static_cast<uint32_t>(r1d0.a) < 1u) {
                amxOk = false;
            } else {
                Regs r1d1 = cpuid(0x1D, 1);
                const uint32_t bytesPerTile = (static_cast<uint32_t>(r1d1.a) >> 16) & 0xFFFFu;
                const uint32_t maxRows = static_cast<uint32_t>(r1d1.c) & 0xFFFFu;
                if (maxRows < 16u || bytesPerTile < 1024u) amxOk = false;
            }
        }
        constexpr DWORD64 kAmxMask = 0x60000ULL; // XSTATE_MASK_AMX_TILE_CONFIG | XSTATE_MASK_AMX_TILE_DATA
        if (amxOk && (GetEnabledXStateFeatures() & kAmxMask) != kAmxMask) amxOk = false;
        if (amxOk) {
            using EnableOptFn = BOOL(WINAPI*)(DWORD64);
            using GetThreadXStateFn = DWORD64(WINAPI*)();
            HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
            auto enableOpt = k32 ? reinterpret_cast<EnableOptFn>(GetProcAddress(k32, "EnableProcessOptionalXStateFeatures")) : nullptr;
            auto getThreadXState = k32 ? reinterpret_cast<GetThreadXStateFn>(GetProcAddress(k32, "GetThreadEnabledXStateFeatures")) : nullptr;
            if (!enableOpt || !getThreadXState ||
                !enableOpt(kAmxMask) ||
                (getThreadXState() & kAmxMask) != kAmxMask) {
                amxOk = false;
            }
        }
        if (!amxOk) f.osAmx = false;
    }

    // Without OS support the instructions fault, so mask them off.
    if (!f.osAvx) {
        f.avx = f.avx2 = f.fma = f.fma4 = f.xop = f.f16c = f.avxVnni = f.avxVnniInt8 = f.avxVnniInt16 =
        f.avxIfma = f.vaes = f.vpclmul = f.sha512 = f.sm3 = f.sm4 = false;
    }
    if (!f.osAvx512) {
        f.avx512f = f.avx512cd = f.avx512dq = f.avx512bw = f.avx512vl = f.avx512ifma = f.avx512vbmi =
        f.avx512vbmi2 = f.avx512vnni = f.avx512bitalg = f.avx512vpopcntdq = f.avx512bf16 = f.avx512fp16 = false;
        f.avx10 = false; f.avx10Version = 0; f.avx10_512 = false;
    }
    if (!f.osApx) { f.apx = false; }
    if (!f.osAmx) { f.amxTile = f.amxBf16 = f.amxInt8 = false; }
    f.microarch = ClassifyX86Microarch(f, eax1);
#elif defined(_M_ARM64) || defined(__aarch64__)
#ifndef PF_ARM_NEON_INSTRUCTIONS_AVAILABLE
#define PF_ARM_NEON_INSTRUCTIONS_AVAILABLE 19
#endif
#ifndef PF_ARM_V8_CRYPTO_INSTRUCTIONS_AVAILABLE
#define PF_ARM_V8_CRYPTO_INSTRUCTIONS_AVAILABLE 30
#endif
#ifndef PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE
#define PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE 43
#endif
    f.hasNeon = IsProcessorFeaturePresent(PF_ARM_NEON_INSTRUCTIONS_AVAILABLE) != 0;
    f.armCrypto = IsProcessorFeaturePresent(PF_ARM_V8_CRYPTO_INSTRUCTIONS_AVAILABLE) != 0;
    f.armDotProd = IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE) != 0;

    auto readRegStr = [](const wchar_t* value) -> std::string {
        wchar_t wbuf[256] = {};
        DWORD sz = sizeof(wbuf);
        if (RegGetValueW(HKEY_LOCAL_MACHINE, L"HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
                         value, RRF_RT_REG_SZ, nullptr, wbuf, &sz) != ERROR_SUCCESS || !wbuf[0]) {
            return {};
        }
        char u8[512] = {};
        const int len = WideCharToMultiByte(CP_UTF8, 0, wbuf, -1, u8, sizeof(u8), nullptr, nullptr);
        std::string s = len > 1 ? std::string(u8) : std::string();
        while (!s.empty() && s.back() == ' ') s.pop_back();
        return s;
    };
    f.vendor = readRegStr(L"VendorIdentifier");
    if (f.vendor.empty()) f.vendor = "ARM64";
    f.brand = readRegStr(L"ProcessorNameString");
    if (f.brand.empty()) f.brand = "ARM64 Processor";
    f.microarch = ClassifyArm64Microarch(f);
#endif

    // ---- Topology (all processor groups) -----------------------------------
    if (!FakeTopology(f)) RealTopology(f);

    // Classify physical cores into Big / Medium / Small / Soc tiers from efficiency class & L3 membership.
    f.pCoreCount = 0;
    f.eCoreCount = 0;
    f.lpECoreCount = 0;
    f.hybrid = false;
    f.isZenCompactHybrid = false;

    if (f.physicalCores > 0 && !f.logical.empty()) {
        std::vector<int> coreEff(f.physicalCores, -1);
        std::vector<bool> coreHasL3(f.physicalCores, false);
        for (const auto& l : f.logical) {
            if (l.core >= 0 && l.core < f.physicalCores) {
                if (coreEff[l.core] < 0) coreEff[l.core] = l.efficiencyClass;
                if (l.l3Group >= 0) coreHasL3[l.core] = true;
            }
        }
        std::vector<int> classes;
        bool anyHasL3 = false, anyNoL3 = false;
        for (int c = 0; c < f.physicalCores; ++c) {
            const int e = coreEff[c];
            if (e >= 0) {
                if (std::find(classes.begin(), classes.end(), e) == classes.end()) classes.push_back(e);
                if (coreHasL3[c]) anyHasL3 = true;
                else anyNoL3 = true;
            }
        }
        std::sort(classes.begin(), classes.end());

        std::vector<CpuFeatures::CoreTier> coreTier(f.physicalCores, CpuFeatures::CoreTier::Medium);
        const bool sameL3Membership = !(anyHasL3 && anyNoL3);

        if (classes.size() <= 1 && sameL3Membership) {
            // Case 1: Homogeneous CPU
            f.pCoreCount = f.physicalCores;
        } else if (classes.size() <= 1) {
            // 1 efficiency class, mixed L3 membership (e.g. L3-attached vs SoC L3-less)
            f.hybrid = true;
            for (int c = 0; c < f.physicalCores; ++c) {
                if (coreEff[c] < 0) continue;
                if (coreHasL3[c]) { coreTier[c] = CpuFeatures::CoreTier::Big; ++f.pCoreCount; }
                else              { coreTier[c] = CpuFeatures::CoreTier::Soc; ++f.lpECoreCount; }
            }
        } else if (classes.size() >= 3) {
            // Case 2a: 3+ distinct efficiency classes (P / E / LP-E or Prime / Big / Little)
            f.hybrid = true;
            const int bigClass = classes.back();
            const int smallClass = classes[classes.size() - 2];
            for (int c = 0; c < f.physicalCores; ++c) {
                const int e = coreEff[c];
                if (e < 0) continue;
                if (e == bigClass)        { coreTier[c] = CpuFeatures::CoreTier::Big;   ++f.pCoreCount; }
                else if (e == smallClass) { coreTier[c] = CpuFeatures::CoreTier::Small; ++f.eCoreCount; }
                else                      { coreTier[c] = CpuFeatures::CoreTier::Soc;   ++f.lpECoreCount; }
            }
        } else {
            // 2 distinct efficiency classes
            f.hybrid = true;
            const int highClass = classes[1];
            const int lowClass = classes[0];
            bool lowClassHasNoL3 = false;
            if (anyHasL3) {
                for (int c = 0; c < f.physicalCores; ++c) {
                    if (coreEff[c] == lowClass && !coreHasL3[c]) {
                        lowClassHasNoL3 = true;
                        break;
                    }
                }
            }
            if (lowClassHasNoL3) {
                // Case 2b: Meteor Lake / Lunar Lake with 2 efficiency classes and L3-less SoC LP-E cores
                for (int c = 0; c < f.physicalCores; ++c) {
                    const int e = coreEff[c];
                    if (e < 0) continue;
                    if (e == highClass)      { coreTier[c] = CpuFeatures::CoreTier::Big;   ++f.pCoreCount; }
                    else if (coreHasL3[c])   { coreTier[c] = CpuFeatures::CoreTier::Small; ++f.eCoreCount; }
                    else                     { coreTier[c] = CpuFeatures::CoreTier::Soc;   ++f.lpECoreCount; }
                }
            } else {
                // Case 3: 2 distinct tiers (P+E, Zen+ZenC, ARM big.LITTLE)
                for (int c = 0; c < f.physicalCores; ++c) {
                    const int e = coreEff[c];
                    if (e < 0) continue;
                    if (e == highClass) { coreTier[c] = CpuFeatures::CoreTier::Big;   ++f.pCoreCount; }
                    else                { coreTier[c] = CpuFeatures::CoreTier::Small; ++f.eCoreCount; }
                }
            }
        }

        if (f.vendor == "AuthenticAMD" && f.hybrid) {
            f.isZenCompactHybrid = true;
        }

        for (auto& l : f.logical) {
            if (l.core >= 0 && l.core < f.physicalCores) {
                l.tier = coreTier[l.core];
            }
        }
    }

    // 3D V-Cache, bLLC, and L4+ detection
    uint32_t maxL3PerInstanceKB = 0;
    for (const auto& c : f.caches) {
        if (c.level == 3 && c.sizeKB > maxL3PerInstanceKB) {
            maxL3PerInstanceKB = c.sizeKB;
        }
        if (c.level >= 4 && c.sizeKB > 0) {
            f.hasL4OrHigher = true;
        }
    }
    if (f.vendor == "AuthenticAMD" &&
        (maxL3PerInstanceKB >= 98304u || HasCI(f.brand, "X3D") || HasCI(f.brand, "3D"))) {
        f.has3DVCache = true;
    }
    if (f.vendor == "GenuineIntel" &&
        (maxL3PerInstanceKB >= 147456u || HasCI(f.brand, "bLLC") ||
         (f.microarch == "Nova Lake" && maxL3PerInstanceKB >= 65536u))) {
        f.hasBllc = true;
    }

    // Onboard CPU AI accelerators (NPU, AMX matrix units, VNNI/BF16/FP16 vector AI)
    DetectOnboardAi(f);

    // Spread order: first logical of each core (fastest tier / highest efficiency class
    // first), then remaining SMT siblings. Indices are global (group 0 first).
    std::vector<CpuFeatures::Logical> sorted = f.logical;
    std::stable_sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
        if (a.efficiencyClass != b.efficiencyClass) return a.efficiencyClass > b.efficiencyClass;
        return static_cast<int>(a.tier) < static_cast<int>(b.tier);
    });
    int maxIdx = 0;
    for (auto& l : f.logical) maxIdx = std::max(maxIdx, std::max(l.index, l.core));
    std::vector<bool> coreSeen(maxIdx + 1, false), used(maxIdx + 1, false);
    for (auto& l : sorted)
        if (!coreSeen[l.core]) { coreSeen[l.core] = true; used[l.index] = true; f.spreadOrder.push_back(l.index); }
    for (auto& l : sorted)
        if (!used[l.index]) f.spreadOrder.push_back(l.index);

    return f;
}

std::vector<FeatureChip> FeatureWall(const CpuFeatures& f)
{
#if defined(_M_ARM64) || defined(__aarch64__)
    return {
        { "NEON", &f.hasNeon, "ARM64" },
        { "ARM Crypto", &f.armCrypto, "ARM64" },
        { "DotProd", &f.armDotProd, "ARM64" },
    };
#else
    return {
        { "MMX", &f.mmx, "Classic" }, { "SSE", &f.sse, "Classic" }, { "SSE2", &f.sse2, "Classic" },
        { "SSE3", &f.sse3, "Classic" }, { "SSSE3", &f.ssse3, "Classic" }, { "SSE4.1", &f.sse41, "Classic" },
        { "SSE4.2", &f.sse42, "Classic" }, { "POPCNT", &f.popcnt, "Classic" },

        { "3DNow!", &f.amd3dnow, "AMD only" }, { "3DNow!+", &f.amd3dnowExt, "AMD only" },
        { "MMX+", &f.mmxExt, "AMD only" }, { "SSE4a", &f.sse4a, "AMD only" },
        { "XOP", &f.xop, "AMD only" }, { "FMA4", &f.fma4, "AMD only" }, { "TBM", &f.tbm, "AMD only" },

        { "LZCNT", &f.lzcnt, "Bits & misc" }, { "BMI1", &f.bmi1, "Bits & misc" }, { "BMI2", &f.bmi2, "Bits & misc" },
        { "ADX", &f.adx, "Bits & misc" }, { "MOVBE", &f.movbe, "Bits & misc" }, { "RDRAND", &f.rdrand, "Bits & misc" },
        { "RDSEED", &f.rdseed, "Bits & misc" },

        { "AVX", &f.avx, "AVX" }, { "F16C", &f.f16c, "AVX" }, { "FMA3", &f.fma, "AVX" },
        { "AVX2", &f.avx2, "AVX" }, { "AVX-VNNI", &f.avxVnni, "AVX" }, { "AVX-VNNI-INT8", &f.avxVnniInt8, "AVX" },
        { "AVX-VNNI-INT16", &f.avxVnniInt16, "AVX" }, { "AVX-IFMA", &f.avxIfma, "AVX" },

        { "512F", &f.avx512f, "AVX-512" }, { "512CD", &f.avx512cd, "AVX-512" }, { "512DQ", &f.avx512dq, "AVX-512" },
        { "512BW", &f.avx512bw, "AVX-512" }, { "512VL", &f.avx512vl, "AVX-512" }, { "IFMA", &f.avx512ifma, "AVX-512" },
        { "VBMI", &f.avx512vbmi, "AVX-512" }, { "VBMI2", &f.avx512vbmi2, "AVX-512" }, { "VNNI", &f.avx512vnni, "AVX-512" },
        { "BITALG", &f.avx512bitalg, "AVX-512" }, { "VPOPCNTDQ", &f.avx512vpopcntdq, "AVX-512" },
        { "BF16", &f.avx512bf16, "AVX-512" }, { "FP16", &f.avx512fp16, "AVX-512" },

        { "AVX10", &f.avx10, "Next gen" }, { "AVX10/512", &f.avx10_512, "Next gen" }, { "APX", &f.apx, "Next gen" },
        { "AMX-TILE", &f.amxTile, "Next gen" }, { "AMX-BF16", &f.amxBf16, "Next gen" }, { "AMX-INT8", &f.amxInt8, "Next gen" },

        { "AES-NI", &f.aes, "Crypto" }, { "PCLMUL", &f.pclmul, "Crypto" }, { "SHA", &f.sha, "Crypto" },
        { "SHA-512", &f.sha512, "Crypto" }, { "SM3", &f.sm3, "Crypto" }, { "SM4", &f.sm4, "Crypto" },
        { "GFNI", &f.gfni, "Crypto" }, { "VAES", &f.vaes, "Crypto" }, { "VPCLMUL", &f.vpclmul, "Crypto" },
    };
#endif
}
