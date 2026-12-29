#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "hw_stats.h"

struct DimmSlotInfo {
    bool populated = false;
    uint32_t sizeMB = 0;
    uint32_t speedMTs = 0;
    uint32_t configuredSpeedMTs = 0;
    uint16_t dataWidthBits = 64;
    uint16_t totalWidthBits = 64;
    uint8_t  rank = 0;
    std::string typeName;        // "DDR4", "DDR5", "LPDDR5X", etc.
    std::string deviceLocator;   // e.g. "DIMM_A1"
    std::string bankLocator;     // e.g. "BANK 0" / "P0 CHANNEL A"
    std::string manufacturer;
    std::string partNumber;
};

struct SystemMemoryInfo {
    bool queried = false;
    bool smbiosOk = false;
    uint64_t totalMB = 0;
    int populatedSlots = 0;
    int totalSlots = 0;
    int channels = 0;
    int totalBusBits = 0;            // aggregate system memory bus width (e.g. 128-bit dual, 256-bit quad)
    uint32_t speedMTs = 0;           // active configured MT/s
    std::string typeName;            // "DDR4", "DDR5", etc.
    bool ecc = false;
    std::string interleaving;        // e.g. "4-Way Quad-Channel Interleave"
    double theoreticalGBs = 0.0;     // channels * 8 * MT/s / 1000
    // Live measured probe (optional, run once asynchronously or on demand)
    bool measured = false;
    bool measuring = false;
    double measuredLatencyNs = 0.0;  // DRAM pointer-chase latency (ns)
    double measuredReadGBs = 0.0;    // multi-threaded sequential read (GB/s)
    std::vector<DimmSlotInfo> slots;
};

enum class PcieLinkKind : int {
    DiscretePcie = 0,     // Real physical PCIe slot / M.2 / discrete card endpoint
    InternalFabric = 1,   // On-die RCiEP / NBIF / SoC internal fabric peripheral
    ConventionalPci = 2,  // Conventional PCI / PCI-X / SMBus / non-PCIe legacy
    BridgeOrRoot = 3,     // Root Port, Switch Port, Host/PCI Bridge, RCEC
};

struct PcieDeviceInfo {
    std::string name;
    std::string attachedDriveName;   // Real NVMe SSD model attached to this controller (if any)
    std::string deviceClass;         // "Display", "SCSIAdapter", "Net", "USB", "System", etc.
    std::string manufacturer;
    uint32_t bus = 0;
    uint32_t device = 0;
    uint32_t function = 0;
    uint8_t baseClass = 0;
    uint8_t subClass = 0;
    int currentGen = 0;              // 1..6 (0 = unknown / non-PCIe)
    int currentWidth = 0;            // 1, 2, 4, 8, 16 (0 = unknown / non-PCIe)
    int maxGen = 0;
    int maxWidth = 0;
    double currentBwGBs = 0.0;       // unidirectional GB/s
    double maxBwGBs = 0.0;           // unidirectional GB/s
    PcieLinkKind linkKind = PcieLinkKind::DiscretePcie;
    bool isRootOrBridge = false;
    bool sharedSlotFunction = false; // secondary function (fn > 0) sharing a discrete card's physical slot
    bool downgraded = false;         // discrete PCIe endpoint running below max gen or width
};

struct PcieTopologyInfo {
    bool queried = false;
    int totalDevices = 0;
    int activeLanes = 0;             // sum of endpoint currentWidth
    int highestGen = 0;              // highest active PCIe gen on the system
    double totalEndpointBwGBs = 0.0;
    std::vector<PcieDeviceInfo> devices;
};

struct StorageDriveInfo {
    int driveIndex = -1;             // PhysicalDriveN index (if known)
    std::string model;               // e.g. "Samsung SSD 990 PRO 2TB"
    std::string vendor;
    std::string firmware;
    std::string serial;
    std::string busType;             // "NVMe", "SATA", "USB", "SCSI", "SAS", "RAID", "Storage"
    bool isSsd = true;               // false if rotational HDD (seek penalty)
    bool isNvme = false;
    bool trimSupported = false;
    uint64_t sizeBytes = 0;
    // Linked PCIe controller info (populated for NVMe / PCIe storage via CM_Get_Parent)
    bool hasPcieLink = false;
    uint32_t pcieBus = 0;
    uint32_t pcieDevice = 0;
    uint32_t pcieFunction = 0;
    int pcieCurGen = 0;
    int pcieCurWidth = 0;
    int pcieMaxGen = 0;
    int pcieMaxWidth = 0;
    double pcieBwGBs = 0.0;
};

struct StorageTopologyInfo {
    bool queried = false;
    int totalDrives = 0;
    int nvmeCount = 0;
    int sataCount = 0;
    int hddCount = 0;
    int otherCount = 0;
    uint64_t totalBytes = 0;
    int highestNvmeGen = 0;
    double totalNvmeBwGBs = 0.0;
    std::vector<StorageDriveInfo> drives;
};

struct SystemGpuAdapterInfo {
    std::string name;
    std::string vendor;              // "NVIDIA", "AMD", "Intel", "Qualcomm", "Other"
    uint32_t vendorId = 0;
    uint32_t deviceId = 0;
    uint32_t luidLow = 0;
    int32_t  luidHigh = 0;
    uint64_t dedicatedVramMB = 0;
    uint64_t sharedSysMemMB = 0;
    bool isIntegrated = false;       // true for UMA / on-die iGPU
    bool umaVerified = false;        // true when confirmed via D3D12_FEATURE_ARCHITECTURE1.UMA
    bool isActive = false;           // true for the adapter currently driving SIMD Showcase
    GpuUnits units;
};

// Cached live system memory (SMBIOS Type 17 + GlobalMemoryStatusEx), PCIe topology (SetupDi), Storage/NVMe drives, and DXGI GPUs (dGPU + iGPU).
const SystemMemoryInfo& GetSystemMemoryInfo();
void StartMemoryBenchmarkProbe(uint32_t l3TotalKB); // async one-shot DRAM latency + read bandwidth probe
const PcieTopologyInfo& GetPcieTopologyInfo();
const StorageTopologyInfo& GetStorageTopologyInfo();
const std::vector<SystemGpuAdapterInfo>& GetSystemGpuAdapters();
double PcieBandwidthGBs(int gen, int width);        // exact unidirectional GB/s accounting for encoding
