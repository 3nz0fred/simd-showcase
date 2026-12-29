#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct CpuFeatures;
struct GpuUnits;

struct SiliconViewContext {
    const CpuFeatures& cpu;
    const std::vector<float>& cpuLoad;
    const GpuUnits& gpuUnits;
    const std::string& gpuName;
    const std::string& gpuVendor;
    uint64_t gpuVramMB = 0;
    float gpuUtil = 0.0f;
    const std::string& d3d12CapsSummary;
    float time = 0.0f;
};

// Interactive full-canvas CPU & GPU Silicon Architecture Explorer.
void DrawSiliconExplorer(const SiliconViewContext& ctx);
