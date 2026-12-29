#include "sys_hw_info.h"

const SystemMemoryInfo& GetSystemMemoryInfo()
{
    static SystemMemoryInfo s;
    return s;
}

void StartMemoryBenchmarkProbe(uint32_t) {}

const PcieTopologyInfo& GetPcieTopologyInfo()
{
    static PcieTopologyInfo s;
    return s;
}

double PcieBandwidthGBs(int, int) { return 0.0; }
