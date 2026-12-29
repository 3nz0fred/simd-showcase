#pragma once
#include <atomic>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

// Live hardware activity for the cards: per-logical-processor CPU load
// (NtQuerySystemInformation, system-wide, all processor groups in global order)
// and GPU engine utilisation (PDH "GPU Engine" counters on a background thread).
class CpuLoadSampler {
public:
    // Fills busy[i] (0..1) for global logical processor i, averaged since the last call.
    // Returns false until two samples exist or if the query is unavailable.
    bool Sample(std::vector<float>& busy);
private:
    std::vector<uint64_t> prevIdle_, prevTotal_;
    std::vector<uint64_t> curIdle_, curTotal_;
    std::vector<uint8_t> rawBuf_;
};

class GpuUtilSampler {
public:
    ~GpuUtilSampler() { Stop(); }
    void Start(uint32_t luidLow, int32_t luidHigh, bool haveLuid);
    void Stop();
    float Get() const { return util_.load(); }   // 0..1
private:
    void Run();
    std::thread th_;
    void* stopEvt_ = nullptr;   // Win32 manual-reset event HANDLE
    std::atomic<bool> stop_{false};
    std::atomic<float> util_{0};
    uint32_t luidLow_ = 0; int32_t luidHigh_ = 0; bool haveLuid_ = false;
};

// Compute-unit layout of a GPU: how many SMs / CUs / Xe-cores, grouped into GPCs / shader arrays.
struct GpuUnits {
    int units = 0, groups = 1;
    const char* unitName = "units";   // "SMs", "CUs", "Xe-cores"
    bool exact = false;               // read from the driver rather than guessed
    const char* archName = "";        // e.g. "Blackwell", "Ada Lovelace", "RDNA 3", "Xe2 Battlemage"
    const char* groupName = "GPCs";   // "GPCs", "Shader Engines", "Render Slices", "Shader Clusters"
    int coresPerUnit = 128;           // FP32 ALUs per SM/CU/Xe-Core
    int tensorPerUnit = 0;            // Tensor Cores / AI Accelerators / XMX per unit
    int rtPerUnit = 0;                // RT Cores / Ray Accelerators / RTUs per unit
    int l2CacheMB = 0;                // L2 / Infinity Cache MB estimate from known architecture table
    int l1PerUnitKB = 128;            // L1 / Shared memory KB per SM/CU/Xe-Core
    int memBusBits = 0;               // memory bus width in bits (e.g. 512, 384, 256, 128)
    int encodeEngines = 0;            // hardware video encode engines (NVENC / VCN / MFX)
    int decodeEngines = 0;            // hardware video decode engines (NVDEC / VCN / MFX)
    int displayEngines = 0;           // concurrent display heads / pipes (e.g. 4)
    const char* mediaEngine = "";     // e.g. "NVENC / NVDEC", "VCN", "QuickSync", "Adreno VPU"
    const char* displayOutputs = "";  // e.g. "DP 2.1b UHBR20 / HDMI 2.1b"
    const char* maxDisplaySpec = "";  // e.g. "4K 480Hz · 8K 165Hz DSC · Dual-4K 240Hz"
    const char* memType = "";         // e.g. "GDDR7", "GDDR6X", "GDDR6", "HBM3", "Unified LPDDR5X"
};
GpuUnits QueryGpuUnits(const std::string& vendor, const std::string& model, uint64_t vramMB);
