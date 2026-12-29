#include "cpu_features.h"

#include <windows.h>
#if defined(_M_AMD64) || defined(_M_IX86)
#include <intrin.h>
#include <immintrin.h>
#endif
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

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
    if (std::sscanf(buf, "%dx%d", &cores, &smt) < 1 || cores < 1) return false;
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
    return true;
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
    std::vector<int> coreOf(total, -1), effOf(total, 0), l3Of(total, 0), smtOf(total, 0);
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
            }
            off += e->Size;
        }
        f.physicalCores = core;
        f.l3Groups = l3;
    }
    for (int g = 0, idx = 0; g < f.groupCount; ++g)
        for (int i = 0; i < f.groupSize[g]; ++i, ++idx)
            if (coreOf[idx] >= 0) f.logical.push_back({ idx, coreOf[idx], effOf[idx], l3Of[idx], g, i, smtOf[idx] });
    if (f.logical.empty()) {   // API failed: one core per logical processor
        for (int g = 0, idx = 0; g < f.groupCount; ++g)
            for (int i = 0; i < f.groupSize[g]; ++i, ++idx) f.logical.push_back({ idx, idx, 0, 0, g, i, 0 });
        f.physicalCores = (int)f.logical.size();
    }
}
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
    if (maxLeaf >= 1u) {
        Regs r1 = cpuid(1);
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
#endif

    // ---- Topology (all processor groups) -----------------------------------
    if (!FakeTopology(f)) RealTopology(f);
    int minEff = 255, maxEff = 0;
    for (auto& l : f.logical) { minEff = std::min(minEff, l.efficiencyClass); maxEff = std::max(maxEff, l.efficiencyClass); }
    f.hybrid = !f.logical.empty() && maxEff != minEff;

    // Spread order: first logical of each core (high efficiency class = P-core
    // first), then remaining SMT siblings. Indices are global (group 0 first).
    std::vector<CpuFeatures::Logical> sorted = f.logical;
    std::stable_sort(sorted.begin(), sorted.end(), [](auto& a, auto& b) { return a.efficiencyClass > b.efficiencyClass; });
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
