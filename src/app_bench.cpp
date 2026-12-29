#include "app_bench.h"

#include "app.h"
#include "app_paths.h"
#include "version.h"

#include <windows.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace fs = std::filesystem;

namespace {

fs::path ResultsDir()
{
    return fs::path(AppPaths::ResultsDir());
}

int TierFromName(const std::string& n)
{
    for (int i = 0; i < kTierCount; ++i) {
        if (n == GetTier((Tier)i).name) return i;
    }
    return -1;
}

} // namespace

std::string FormatGpuDeviceName(const GpuCardData& gpu)
{
    if (gpu.vendor.empty()) return gpu.model;
    if (gpu.model.empty()) return gpu.vendor;
    if (gpu.model.find(gpu.vendor) != std::string::npos) return gpu.model;
    return gpu.vendor + " " + gpu.model;
}

void BenchmarkSuite::Start(bool includeDisabled, const bool enabled[kTierCount], const CpuFeatures& cpu, const GpuCaps& caps, int threads)
{
    ++runId;
    queue.clear();
    results.clear();
    for (int i = 0; i < kTierCount; ++i) {
        const Tier t = (Tier)i;
        if ((!includeDisabled && !enabled[i]) || !TierSupported(t, cpu, caps)) continue;
        if (IsGpuTier(t)) {
            queue.push_back({ t, 0 });
            continue;
        }
        if (singleThread && threads > 1) queue.push_back({ t, 1 });
        queue.push_back({ t, threads });
    }
    idx = 0;
    rep = 0;
    badSamples = 0;
    bestMs = 0.0;
    bestGiter = 0.0;
    running = !queue.empty();
    status = running ? "Running..." : "No enabled modes to benchmark.";
}

void BenchmarkSuite::Stop()
{
    running = false;
    status = "Stopped.";
}

bool BenchmarkSuite::DropGpuApi(GpuApi api)
{
    if (!running) return false;
    // Drop this API's remaining items and carry on with the next one.
    const size_t from = std::min(idx, queue.size());
    queue.erase(std::remove_if(queue.begin() + from, queue.end(),
        [&](const BenchItem& b) { return IsGpuTier(b.tier) && TierGpuApi(b.tier) == api; }), queue.end());
    rep = 0;
    badSamples = 0;
    bestMs = 0.0;
    bestGiter = 0.0;
    if (idx >= queue.size()) {
        running = false;
        status = "Finished.";
        return true;
    }
    return false;
}

bool BenchmarkSuite::CommitCurrentAndAdvance(int unroll, bool requirePositiveBest)
{
    if ((!requirePositiveBest || bestMs > 0.0) && idx < queue.size()) {
        const BenchItem& item = queue[idx];
        results.push_back({ item.tier, item.threads, unroll, bestMs, bestGiter });
    }
    rep = 0;
    bestMs = 0.0;
    bestGiter = 0.0;
    if (++idx >= queue.size()) {
        running = false;
        status = "Finished.";
        return true;
    }
    return false;
}

bool BenchmarkSuite::RecordSample(uint64_t jobRunId, int unroll, double ms, double giter, bool validMs, bool hostTiming, bool& outFinishedRun)
{
    outFinishedRun = false;
    if (!running || jobRunId != runId) return false;
    if (!validMs || hostTiming) {
        // Host elapsed time includes queueing and readback, so never rank it as GPU time.
        // Disjoint/corrupt GPU timestamp: skip sample and retry without recording a fake spike.
        if (++badSamples <= 3) return true;
        // Too many consecutive invalid timings on this tier: move on without corrupting results.
        badSamples = 0;
        outFinishedRun = CommitCurrentAndAdvance(unroll, true);
        return true;
    }
    badSamples = 0;
    if (bestMs <= 0.0 || ms < bestMs) {
        bestMs = ms;
        bestGiter = giter;
    }
    if (++rep < kBenchReps) return true;
    outFinishedRun = CommitCurrentAndAdvance(unroll, false);
    return true;
}

int BenchmarkSuite::ActiveCpuThreads(int defaultThreads) const
{
    if (running && idx < queue.size() && !IsGpuTier(queue[idx].tier)) {
        return queue[idx].threads;
    }
    return defaultThreads;
}

const BenchItem* BenchmarkSuite::CurrentItem() const
{
    if (!running || idx >= queue.size()) return nullptr;
    return &queue[idx];
}

void BenchmarkSuite::ExportCsv(const CpuFeatures& cpu, const GpuCardData& gpuCard)
{
    std::error_code ec;
    fs::create_directories(ResultsDir(), ec);
    const std::string brand = SanitizeProfileFilename(cpu.brand.empty() ? "Unknown CPU" : cpu.brand);
    const std::string timestamp = CurrentUtcTimestampIso8601();
    const std::string gpu = SanitizeProfileFilename(FormatGpuDeviceName(gpuCard));
    const fs::path file = UniqueProfilePath(ResultsDir(), brand + "-" + gpu + "-" + timestamp, ".csv");
    std::ofstream out(file);
    out << "cpu,gpu,timestamp_utc,tier,threads,unroll,ms,giter_per_s,app_version,width,height,iterations\n";
    for (const auto& r : results) {
        out << brand << ',' << gpu << ',' << timestamp << ',' << GetTier(r.tier).name << ',' << r.threads << ','
            << r.unroll << ',' << r.ms << ',' << r.giter << ',' << SIMD_SHOWCASE_VERSION << ','
            << kBenchW << ',' << kBenchH << ',' << kBenchIter << '\n';
    }
    out.flush();
    status = out.good() ? ("Saved " + file.string()) : ("Error: failed to write " + file.string());
}

void BenchmarkSuite::ExportJson(const CpuFeatures& cpu, const GpuCardData& gpuCard)
{
    BenchProfile profile;
    profile.schemaVersion = 2;
    profile.appVersion = SIMD_SHOWCASE_VERSION;
    profile.gitHash = SIMD_SHOWCASE_GIT_HASH;
    profile.timestampUtc = CurrentUtcTimestampIso8601();
    profile.cpuBrand = cpu.brand.empty() ? "Unknown CPU" : cpu.brand;
    profile.physicalCores = cpu.physicalCores > 0 ? cpu.physicalCores : (int)cpu.logical.size();
    profile.logicalThreads = !cpu.logical.empty() ? (int)cpu.logical.size() : 1;
    profile.gpuName = FormatGpuDeviceName(gpuCard);
    profile.modeWidth = kBenchW;
    profile.modeHeight = kBenchH;
    profile.modeIterations = kBenchIter;
    profile.scalingWidth = kScaleW;
    profile.scalingHeight = kScaleH;
    profile.scalingIterations = kScaleIter;
    if (scaling.HasResults()) profile.scalingTier = GetTier(scaling.ActiveScalingTier()).name;
    for (const auto& r : results) {
        profile.modes.push_back({ GetTier(r.tier).name, r.threads, r.unroll, r.ms, r.giter });
    }
    profile.threadScaling = scaling.ThreadScaling();
    profile.ilpScaling = scaling.IlpScaling();

    const fs::path dir = ResultsDir();
    const fs::path file = UniqueProfilePath(dir, profile.cpuBrand + "-" + profile.gpuName + "-" + profile.timestampUtc, ".json");
    std::string err;
    if (SaveBenchProfileJson(file, profile, &err)) {
        status = "Saved " + file.string();
    } else {
        status = "Error: " + err;
    }
}

void BenchmarkSuite::ImportCsvs()
{
    imported.clear();
    std::map<std::string, unsigned> runCounts;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(ResultsDir(), ec)) {
        if (e.path().extension() != ".csv") continue;
        std::ifstream in(e.path());
        std::string line;
        std::getline(in, line); // header
        std::map<std::string, std::string> fileLabels;
        const bool modern = line.find("cpu,gpu,timestamp_utc,") == 0;
        while (std::getline(in, line)) {
            std::stringstream ss(line);
            std::string cpu, gpu, timestamp, tier, threads, unroll, ms, giter;
            if (!std::getline(ss, cpu, ',')) continue;
            if (modern) {
                if (!std::getline(ss, gpu, ',') || !std::getline(ss, timestamp, ',') || !std::getline(ss, tier, ',') ||
                    !std::getline(ss, threads, ',') || !std::getline(ss, unroll, ',') || !std::getline(ss, ms, ',') || !std::getline(ss, giter, ',')) continue;
            } else if (!std::getline(ss, tier, ',') || !std::getline(ss, threads, ',') || !std::getline(ss, unroll, ',') ||
                       !std::getline(ss, ms, ',') || !std::getline(ss, giter, ',')) continue;
            if (modern) {
                std::string version, w, h, it;
                if (!std::getline(ss, version, ',') || !std::getline(ss, w, ',') ||
                    !std::getline(ss, h, ',') || !std::getline(ss, it, ',') ||
                    w != std::to_string(kBenchW) || h != std::to_string(kBenchH) || it != std::to_string(kBenchIter)) continue;
            }
            const int ti = TierFromName(tier);
            if (ti < 0) continue;
            char* end = nullptr;
            const double val = std::strtod(giter.c_str(), &end);
            if (end == giter.c_str() || !std::isfinite(val) || val <= 0.0) continue;
            std::string label = cpu;
            if (modern) {
                if (!gpu.empty()) label += " / " + gpu;
                if (!timestamp.empty()) label += " / " + timestamp;
            }
            auto& run = fileLabels[label];
            if (run.empty()) {
                const unsigned index = ++runCounts[label];
                run = label + (index > 1 ? " #" + std::to_string(index) : "") + " [CSV]";
            }
            double& best = imported[run][ti];
            best = std::max(best, val);
        }
    }
    status = "Loaded " + std::to_string(imported.size()) + " run(s) from " + ResultsDir().string();
}

bool BenchmarkSuite::FinishCli()
{
    if (cliOut.empty() || pending || running || results.empty()) return false;
    std::ofstream out{ fs::path(cliOut) };
    out << "tier,threads,ms,giter_per_s\n";
    for (const auto& r : results) {
        out << GetTier(r.tier).name << ',' << r.threads << ',' << r.ms << ',' << r.giter << '\n';
    }
    cliOut.clear();
    return true;
}

void BenchmarkSuite::TickScalingSweep(bool canStart, const CpuFeatures& cpu)
{
    if (scalingPending && canStart) {
        scalingPending = false;
        scaling.Start(cpu);
    }
}

void App::BenchStart(bool includeDisabled)
{
    bench_.Start(includeDisabled, enabled_, cpu_, caps_, threads_);
}

void App::BenchExport()
{
    bench_.ExportCsv(cpu_, gpuCard_);
}

void App::BenchExportJson()
{
    bench_.ExportJson(cpu_, gpuCard_);
}

void App::BenchImport()
{
    bench_.ImportCsvs();
}

void App::BenchFinishCli()
{
    if (bench_.FinishCli()) PostQuitMessage(0);
}
