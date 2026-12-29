#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "badges.h"
#include "bench_profile.h"
#include "cpu_features.h"
#include "gpu_backend.h"
#include "tiers.h"

// Benchmark scene: the whole set, fixed size, so results compare across machines.
inline constexpr int kBenchW = 1280, kBenchH = 720, kBenchIter = 1024, kBenchReps = 3;
inline constexpr double kBenchCx = -0.65, kBenchCy = 0.0, kBenchSpan = 3.2;

std::string FormatGpuDeviceName(const GpuCardData& gpu);

struct BenchItem {
    Tier tier = Tier::Scalar;
    int threads = 0;
};

struct BenchResult {
    Tier tier = Tier::Scalar;
    int threads = 0;
    int unroll = 1;
    double ms = 0.0;
    double giter = 0.0;
};

// Orchestrates benchmark mode queuing, sample collection, CSV/JSON export,
// cross-machine CSV import, and Thread/ILP scaling sweeps.
class BenchmarkSuite {
public:
    bool running = false;
    bool singleThread = true;
    bool pending = false;
    std::wstring cliOut;
    uint64_t runId = 0;
    std::vector<BenchItem> queue;
    size_t idx = 0;
    int rep = 0;
    int badSamples = 0;
    double bestMs = 0.0;
    double bestGiter = 0.0;
    std::vector<BenchResult> results;
    std::string status;
    std::map<std::string, std::map<int, double>> imported;

    ScalingRunner scaling;
    bool scalingPending = false;

    void Start(bool includeDisabled, const bool enabled[kTierCount], const CpuFeatures& cpu, const GpuCaps& caps, int threads);
    void Stop();
    bool DropGpuApi(GpuApi api);
    bool RecordSample(uint64_t jobRunId, int unroll, double ms, double giter, bool validMs, bool hostTiming, bool& outFinishedRun);
    int ActiveCpuThreads(int defaultThreads) const;
    const BenchItem* CurrentItem() const;

    void ExportCsv(const CpuFeatures& cpu, const GpuCardData& gpuCard);
    void ExportJson(const CpuFeatures& cpu, const GpuCardData& gpuCard);
    void ImportCsvs();
    bool FinishCli();

    void RequestScalingSweep() { scalingPending = true; }
    void CancelScalingSweep() { scalingPending = false; scaling.Cancel(); }
    bool ScalingSweepRunning() const { return scaling.IsRunning(); }
    void TickScalingSweep(bool canStart, const CpuFeatures& cpu);

private:
    bool CommitCurrentAndAdvance(int unroll, bool requirePositiveBest);
};
