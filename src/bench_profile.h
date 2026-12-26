#pragma once
#include <atomic>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "cpu_features.h"
#include "tiers.h"

inline constexpr int kScaleW = 640, kScaleH = 360, kScaleIter = 500;

struct BenchProfile {
    struct Mode {
        std::string tier;
        int threads = 0;
        int unroll = 1;
        double ms = 0.0;
        double giter = 0.0;
    };

    struct ThreadPoint {
        int threads = 0;
        double ms = 0.0;
        double giter = 0.0;
        double efficiency = 0.0; // giter(N) / (N * giter(1))
    };

    struct IlpPoint {
        int unroll = 1;
        int threads = 1;
        double ms = 0.0;
        double giter = 0.0;
    };

    int schemaVersion = 1;
    unsigned duplicateIndex = 1; // display only, assigned in sorted file order on import
    std::string appVersion;
    std::string gitHash;
    std::string timestampUtc;
    std::string cpuBrand;
    int physicalCores = 0;
    int logicalThreads = 0;
    std::string gpuName;
    std::string scalingTier;
    // Workload provenance for apples-to-apples comparisons. Zero means legacy/unknown.
    int modeWidth = 0, modeHeight = 0, modeIterations = 0;
    int scalingWidth = 0, scalingHeight = 0, scalingIterations = 0;
    std::vector<Mode> modes;
    std::vector<ThreadPoint> threadScaling;
    std::vector<IlpPoint> ilpScaling;
};

// RFC-8259-compliant JSON serialization and parsing for BenchProfile.
std::string SerializeBenchProfileJson(const BenchProfile& profile);
bool ParseBenchProfileJson(const std::string& jsonText, BenchProfile& out, std::string* error = nullptr);
bool SaveBenchProfileJson(const std::filesystem::path& path, const BenchProfile& profile, std::string* error = nullptr);
bool LoadBenchProfileJson(const std::filesystem::path& path, BenchProfile& out, std::string* error = nullptr);
std::vector<BenchProfile> LoadAllBenchProfiles(const std::filesystem::path& dir);

// Helpers for profile metadata, filenames, and CPU scaling tier selection.
std::string CurrentUtcTimestampIso8601();
std::string SanitizeProfileFilename(const std::string& name);
std::filesystem::path UniqueProfilePath(const std::filesystem::path& dir, const std::string& stem, const std::string& extension);
std::string BenchProfileDisplayLabel(const BenchProfile& profile);
bool HasComparableModes(const BenchProfile& profile, int width, int height, int iterations);
bool IsCompatibleScalingWorkload(const BenchProfile& profile, int width, int height, int iterations);
Tier BestCpuTier(const CpuFeatures& cpu);
std::vector<int> BuildThreadSweepCounts(int physicalCores, int logicalThreads);

// Runs a fast Thread & ILP scaling sweep asynchronously on a background thread.
class ScalingRunner {
public:
    ScalingRunner() = default;
    ~ScalingRunner();

    ScalingRunner(const ScalingRunner&) = delete;
    ScalingRunner& operator=(const ScalingRunner&) = delete;

    void Start(const CpuFeatures& cpu);
    void Cancel();
    bool IsRunning() const { return running_.load(std::memory_order_acquire); }
    bool HasResults() const;

    std::string ProgressText() const;
    float ProgressFraction() const;
    std::string StatusText() const;
    Tier ActiveScalingTier() const;
    std::vector<BenchProfile::ThreadPoint> ThreadScaling() const;
    std::vector<BenchProfile::IlpPoint> IlpScaling() const;

private:
    void WorkerMain(CpuFeatures cpu);

    std::thread worker_;
    mutable std::mutex mutex_;
    std::atomic<bool> running_{false};
    std::atomic<bool> cancel_{false};

    Tier activeTier_ = Tier::Scalar;
    std::vector<BenchProfile::ThreadPoint> threadScaling_;
    std::vector<BenchProfile::IlpPoint> ilpScaling_;
    std::string progressText_;
    std::string statusText_;
    float progressFrac_ = 0.0f;
};
