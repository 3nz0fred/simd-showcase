#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct CpuFeatures {
    std::string vendor;   // "GenuineIntel", "AuthenticAMD", ...
    std::string brand;
    std::string microarch;

    // OS support for saving the register state (XGETBV / XCR0)
    bool osAvx = false, osAvx512 = false, osAmx = false, osApx = false;

    // Classic
    bool mmx = false, mmxExt = false, amd3dnow = false, amd3dnowExt = false;
    bool sse = false, sse2 = false, sse3 = false, ssse3 = false, sse41 = false, sse42 = false, sse4a = false;
    bool popcnt = false;
    // AVX family
    bool avx = false, f16c = false, fma = false, fma4 = false, xop = false, avx2 = false;
    bool bmi1 = false, bmi2 = false, avxVnni = false, avxVnniInt8 = false, avxVnniInt16 = false, avxIfma = false;
    // AVX-512
    bool avx512f = false, avx512cd = false, avx512dq = false, avx512bw = false, avx512vl = false;
    bool avx512ifma = false, avx512vbmi = false, avx512vbmi2 = false, avx512vnni = false;
    bool avx512bitalg = false, avx512vpopcntdq = false, avx512bf16 = false, avx512fp16 = false;
    // AVX10 / next
    bool avx10 = false; int avx10Version = 0; bool avx10_512 = false;
    bool apx = false, amxTile = false, amxBf16 = false, amxInt8 = false;
    // Crypto / bit / misc
    bool aes = false, pclmul = false, sha = false, sha512 = false, sm3 = false, sm4 = false, gfni = false, vaes = false, vpclmul = false;
    bool lzcnt = false, movbe = false, rdrand = false, rdseed = false, adx = false, tbm = false;
    // ARM64 (Windows on ARM)
    bool hasNeon = false, armCrypto = false, armDotProd = false;

    // Topology
    // index = global logical processor number (group 0 first, then group 1, ...), the same order as the
    // load sampler. group / number = the Windows processor group and the CPU number inside it.
    struct Logical { int index; int core; int efficiencyClass; int l3Group; int group; int number; int smt; };
    std::vector<Logical> logical;   // one per logical processor, all processor groups, ascending index
    int groupCount = 1;
    std::vector<int> groupSize;     // logical processors per processor group
    bool fakeTopology = false;      // SIMD_FAKE_TOPOLOGY test hook is active
    int physicalCores = 0;
    int l3Groups = 0;
    int numaNodes = 1;
    int packages = 1;
    int pCoreCount = 0;
    int eCoreCount = 0;
    int lpECoreCount = 0;
    bool hybrid = false;            // more than one efficiency class (Intel P/E cores)
    bool has3DVCache = false;       // AMD Zen 3/4/5 with >= 96 MB L3 per CCX/CCD

    struct CacheDesc {
        int level = 0;
        int type = 0;               // 0=Unified, 1=Inst, 2=Data
        uint32_t sizeKB = 0;
        uint16_t lineBytes = 0;
        uint16_t ways = 0;
        int instanceCount = 0;
        int sharedByLogical = 1;
    };
    std::vector<CacheDesc> caches;

    // Logical processor order for pinning: one thread per core first (fastest
    // cores first), then the SMT siblings.
    std::vector<int> spreadOrder;
};

CpuFeatures DetectCpu();

// A display entry for the feature wall.
struct FeatureChip {
    const char* name;
    const bool* flag;
    const char* group;
};
std::vector<FeatureChip> FeatureWall(const CpuFeatures& f);
