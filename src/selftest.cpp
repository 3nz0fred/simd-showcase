// --selftest: render a small scene with every supported CPU tier and compare
// against the scalar reference. Useful on new hardware and under Intel SDE
// (e.g.  sde64 -dmr -- simd_showcase.exe --selftest  to emulate AVX10.2).
#include <windows.h>
#include <d3dcompiler.h>
#include <wrl/client.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstring>
#include <functional>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#include <memory>

#include "cpu_features.h"
#include "bench_profile.h"
#include "demos/demo_gpu12.h"
#include "ext_lab.h"
#include "gpu_backend.h"
#include "gpu_fractal.h"
#include "hdr_output.h"
#include "perturb.h"
#include "shader_cache.h"
#include "vulkan_timing.h"
#include "tensor_lab.h"
#include "startup.h"
#include "thread_pool.h"
#include "tiers.h"
#include "version.h"

#include <cstdarg>
static FILE* g_log = nullptr;
static void Out(const char* fmt, ...)
{
    va_list a; va_start(a, fmt); std::vprintf(fmt, a); va_end(a);
    if (g_log) { va_start(a, fmt); std::vfprintf(g_log, fmt, a); va_end(a); }
}

// ---- Other formulas, Julia and smooth colouring ----
static const char* const kFormulaTag[kFormulaCount] = { "Mandel", "Julia", "Ship", "Tricorn", "Multi3", "Multi4" };

static FractalParams VariantView(int formula)
{
    FractalParams p{};
    p.width = 320; p.height = 180; p.maxIter = 256; p.unroll = 1;
    p.cx = formula == kBurningShip ? -0.4 : (formula == kMandelbrot ? -0.65 : 0.0);
    p.cy = formula == kBurningShip ? 0.5 : 0.0;
    p.scale = 3.4 / p.width;
    return p;
}

// An independent statement of each formula, so the scalar kernel has something to be checked against.
static uint32_t ReferenceCount(int formula, double px, double py, double jx, double jy, int maxIter)
{
    double zr = formula == kJulia ? px : 0, zi = formula == kJulia ? py : 0;
    const double cr = formula == kJulia ? jx : px, ci = formula == kJulia ? jy : py;
    int n = 0;
    for (; n < maxIter && zr * zr + zi * zi <= 4.0; ++n) {
        double r = zr, i = zi;
        if (formula == kBurningShip) { r = fabs(zr); i = -fabs(zi); }
        if (formula == kTricorn) i = -zi;
        const int power = formula == kMultibrot3 ? 3 : (formula == kMultibrot4 ? 4 : 2);
        double a = r, b = i;
        for (int k = 1; k < power; ++k) { const double t = a * r - b * i; b = a * i + b * r; a = t; }
        zr = a + cr; zi = b + ci;
    }
    return (uint32_t)n;
}

struct VariantDiff { double countPct, valuePct; };   // pixels with a different count / a smooth value off by > 0.05
static VariantDiff Compare(const uint32_t* got, const std::vector<uint32_t>& ref, int maxIter)
{
    size_t count = 0, value = 0, same = 0;
    for (size_t k = 0; k < ref.size(); ++k) {
        if ((got[k] & 0xFFFF) != (ref[k] & 0xFFFF)) { ++count; continue; }
        if ((int)(ref[k] & 0xFFFF) >= maxIter) continue;
        ++same;
        if (fabs((double)(got[k] >> 16) - (double)(ref[k] >> 16)) > 0.05 * 65535) ++value;
    }
    return { 100.0 * count / ref.size(), same ? 100.0 * value / same : 0.0 };
}

static std::vector<uint32_t> RenderEx(KernelExFn fn, const FractalParams& p, const FractalVariant& v)
{
    std::vector<uint32_t> out((size_t)p.width * p.height, 0xFFFFFFFFu);
    for (int y = 0; y < p.height; y += 37)
        for (int x = 0; x < p.width; x += 61)
            fn(p, v, x, y, std::min(61, p.width - x), std::min(37, p.height - y), out.data());
    return out;
}

static bool Collect(ComputeBackend& be, const uint32_t*& counts)
{
    double ms = 0;
    const auto t0 = std::chrono::steady_clock::now();
    counts = nullptr;
    while (!be.Poll(ms, counts)) {
        if (!be.Busy() || std::chrono::steady_clock::now() - t0 > std::chrono::seconds(20)) return false;
        Sleep(1);
    }
    return counts != nullptr;
}

static int TestVariants(const CpuFeatures& cpu, const std::function<bool(const char*)>& wanted, bool all)
{
    int failures = 0;
    std::vector<uint32_t> ref[kFormulaCount][2], refF[kFormulaCount][2];
    Out("\nFractal formulas and smooth colouring (%% of pixels whose count differs from scalar)\n");
    for (int f = 0; f < kFormulaCount; ++f)
        for (int s = 0; s < 2; ++s) {
            const FractalParams p = VariantView(f);
            const FractalVariant v{ f, s, -0.8, 0.156 };
            ref[f][s] = RenderEx(kernel_scalar_ex, p, v);
            refF[f][s] = RenderEx(kernel_sse_ex, p, v);
        }
    // The scalar kernel against the independent statement of each formula.
    Out("%-11s", "reference");
    for (int f = 0; f < kFormulaCount; ++f) {
        const FractalParams p = VariantView(f);
        size_t diff = 0, inside = 0, smoothMismatch = 0;
        for (int y = 0; y < p.height; ++y)
            for (int x = 0; x < p.width; ++x) {
                const size_t k = (size_t)y * p.width + x;
                const uint32_t n = ReferenceCount(f, p.cx + (x - p.width * 0.5) * p.scale, p.cy - (y - p.height * 0.5) * p.scale,
                                                  -0.8, 0.156, p.maxIter);
                if (n != ref[f][0][k]) ++diff;
                if (n >= (uint32_t)p.maxIter) ++inside;
                // With the larger smooth bailout the count can only go up, by a few steps.
                const int up = (int)(ref[f][1][k] & 0xFFFF) - (int)ref[f][0][k];
                if (up < 0 || (up > 6 && ref[f][0][k] < 64)) ++smoothMismatch;
            }
        const double pct = 100.0 * diff / ref[f][0].size();
        const bool ok = pct <= 0.5 && inside > 0 && inside < ref[f][0].size() && smoothMismatch * 100 < ref[f][0].size();
        if (!ok) ++failures;
        Out("  %s %.3f%s", kFormulaTag[f], pct, ok ? "" : " FAIL");
    }
    Out("\n");

    // CPU tiers: every formula, plain and smooth, every unroll factor.
    for (int i = 0; i < kTierCount && all; ++i) {
        const Tier t = (Tier)i;
        const TierInfo& ti = GetTier(t);
        KernelExFn fn = TierKernelEx(t);
        if (!fn) continue;
        const bool standIn = t == Tier::AMD3DNow;
        if (!standIn && !TierSupported(t, cpu, GpuCaps{})) { Out("%-12s  skipped (not supported on this CPU: compiled, not run)\n", ti.name); continue; }
        if (standIn) fn = kernel_3dnow_logic_check_ex;
        const bool fp32 = t == Tier::SSE || standIn || t == Tier::AVX512FP16;
        Out("%-12s", standIn ? "3DNow!(SSE)" : ti.name);
        for (int f = 0; f < kFormulaCount; ++f) {
            if (TierFormulaReason(t, f)) continue;
            for (int s = 0; s < 2; ++s) {
                if (s && TierSmoothReason(t)) continue;
                if (f == kMandelbrot && !s && (t == Tier::MMX || standIn)) continue;   // their ex path is Julia only
                double worstCount = 0, worstValue = 0;
                for (int u : { 1, 2, 4 }) {
                    FractalParams p = VariantView(f);
                    p.unroll = u;
                    const auto out = RenderEx(fn, p, { f, s, -0.8, 0.156 });
                    const VariantDiff d = Compare(out.data(), fp32 ? refF[f][s] : ref[f][s], p.maxIter);
                    worstCount = std::max(worstCount, d.countPct);
                    worstValue = std::max(worstValue, d.valuePct);
                }
                const double allowed = (t == Tier::MMX || t == Tier::AVX512FP16) ? 50.0 : (t == Tier::Perturb ? 0.05 : 1.0);
                const bool ok = worstCount <= allowed && worstValue <= (t == Tier::Perturb ? 0.05 : 1.0);
                if (!ok) ++failures;
                Out("  %s%s %.3f%s", kFormulaTag[f], s ? "~" : "", worstCount, ok ? "" : " FAIL");
                if (!ok) Out(" (smooth %.2f)", worstValue);
            }
        }
        Out("\n");
    }

    // GPU backends.
    struct { const char* name; ComputeBackend* (*make)(); Tier f32, f64; } backends[] = {
        { "D3D9", CreateD3D9Backend, Tier::D3D9FP32, Tier::D3D9FP32 }, { "D3D10", CreateD3D10Backend, Tier::D3D10FP32, Tier::D3D10FP32 },
        { "D3D12", CreateD3D12Backend, Tier::D3D12FP32, Tier::D3D12FP64 }, { "OpenGL", CreateOpenGLBackend, Tier::OpenGLFP32, Tier::OpenGLFP64 },
        { "OpenCL", CreateOpenCLBackend, Tier::OpenCLFP32, Tier::OpenCLFP64 }, { "Vulkan", CreateVulkanBackend, Tier::VulkanFP32, Tier::VulkanFP64 },
        { "CUDA", CreateCudaBackend, Tier::CudaFP32, Tier::CudaFP64 }, { "HIP", CreateHipBackend, Tier::HipFP32, Tier::HipFP64 } };
    for (auto& b : backends) {
        if (!wanted(b.name)) continue;
        // Exercise the same CUDA helper across a saved-off -> live-on transition.
        const bool toggleCuda = std::string(b.name) == "CUDA" && ShaderCache::Enabled();
        const auto beforeInit = ShaderCache::KindStats("cuda");
        if (toggleCuda) ShaderCache::SetEnabled(false);
        std::unique_ptr<ComputeBackend> be(b.make());
        if (toggleCuda) ShaderCache::SetEnabled(true);
        const auto afterInit = ShaderCache::KindStats("cuda");
        if (!be->Ok()) { Out("%-11s  skipped (%s)\n", b.name, be->Error().c_str()); continue; }
        for (bool fp64 : { false, true }) {
            if (fp64 && !be->SupportsFp64()) continue;
            Out("%-6s %s", b.name, fp64 ? "FP64" : "FP32");
            for (int f = 0; f < kFormulaCount; ++f)
                for (int s = 0; s < 2; ++s) {
                    if (f == kMandelbrot && !s) continue;   // the plain kernels are tested above
                    const FractalParams p = VariantView(f);
                    const uint32_t* counts = nullptr;
                    if (!be->BeginVariant({ f, s, -0.8, 0.156 }, p.cx, p.cy, p.scale, p.width, p.height, p.maxIter,
                                          fp64 ? GpuPrecision::FP64 : GpuPrecision::FP32) || !Collect(*be, counts)) {
                        Out("  %s%s FAIL (%s)", kFormulaTag[f], s ? "~" : "", be->Error().substr(0, 600).c_str());
                        ++failures;
                        continue;
                    }
                    if (toggleCuda && !fp64 && f == kMandelbrot && s && afterInit.bypassed > beforeInit.bypassed) {
                        const auto stats = ShaderCache::KindStats("cuda");
                        const bool lookedUp = stats.hits > afterInit.hits || stats.misses > afterInit.misses;
                        Out("  cache re-enable %s", lookedUp ? "OK" : "FAIL");
                        if (!lookedUp) ++failures;
                    }
                    const VariantDiff d = Compare(counts, fp64 ? ref[f][s] : refF[f][s], p.maxIter);
                    const bool ok = d.countPct <= (fp64 ? 1.0 : 10.0) && d.valuePct <= (fp64 ? 1.0 : 5.0);
                    if (!ok) ++failures;
                    Out("  %s%s %.3f%s", kFormulaTag[f], s ? "~" : "", d.countPct, ok ? "" : " FAIL");
                    if (!ok) Out(" (smooth %.2f)", d.valuePct);
                }
            Out("\n");
        }
        // Low-precision formats: counts only; check each formula runs and stays recognisable.
        static const char* kPrecNames[] = { "FP64", "FP32", "FP16", "BF16", "FP8", "FP6", "FP4" };
        for (int pi = 2; pi < kGpuPrecisionCount; ++pi) {
            if (!be->SupportsPrecision((GpuPrecision)pi)) continue;
            Out("%-6s %-4s", b.name, kPrecNames[pi]);
            for (int f = 1; f < kFormulaCount; ++f) {
                const FractalParams p = VariantView(f);
                const uint32_t* counts = nullptr;
                if (!be->BeginVariant({ f, 0, -0.8, 0.156 }, p.cx, p.cy, p.scale, p.width, p.height, p.maxIter, (GpuPrecision)pi) ||
                    !Collect(*be, counts)) {
                    Out("  %s FAIL (%s)", kFormulaTag[f], be->Error().substr(0, 600).c_str());
                    ++failures;
                    continue;
                }
                size_t inside = 0, refInside = 0, unwritten = 0;
                for (size_t k = 0; k < refF[f][0].size(); ++k) {
                    if (counts[k] == 0xFFFFFFFFu) ++unwritten;
                    else if (counts[k] >= (uint32_t)p.maxIter) ++inside;
                    if (refF[f][0][k] >= (uint32_t)p.maxIter) ++refInside;
                }
                const double pct = Compare(counts, refF[f][0], p.maxIter).countPct;
                const double ratio = refInside ? (double)inside / refInside : 0.0;
                // The area of a thin Julia set, and of anything in FP8/6/4, moves a lot with rounding; only the
                // 16-bit formats are held to the reference's set area.
                const bool ok = unwritten == 0 && pct < 90.0 && inside < refF[f][0].size() &&
                                (pi > 3 || f == kJulia || (ratio > 0.5 && ratio < 2.0));
                if (!ok) ++failures;
                Out("  %s %.1f/x%.2f%s", kFormulaTag[f], pct, ratio, ok ? "" : " FAIL");
            }
            Out("\n");
        }
    }

    // D3D11 has its own renderer (gpu_fractal.cpp). Without the splash it compiles inline.
    if (wanted("D3D11")) {
        Microsoft::WRL::ComPtr<ID3D11Device> dev;
        Microsoft::WRL::ComPtr<ID3D11DeviceContext> ctx;
        if (SUCCEEDED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &dev, nullptr, &ctx))) {
            GpuFractal gpu;
            gpu.Init(dev.Get(), ctx.Get());
            for (bool fp64 : { false, true }) {
                if (!gpu.Ok() || (fp64 && !gpu.SupportsDoubles())) continue;
                Out("%-6s %s", "D3D11", fp64 ? "FP64" : "FP32");
                for (int f = 0; f < kFormulaCount; ++f)
                    for (int s = 0; s < 2; ++s) {
                        const FractalParams p = VariantView(f);
                        const bool plain = f == kMandelbrot && !s;
                        bool begun = plain ? gpu.Begin(p.cx, p.cy, p.scale, p.width, p.height, p.maxIter, fp64, nullptr)
                                           : gpu.BeginVariant({ f, s, -0.8, 0.156 }, p.cx, p.cy, p.scale, p.width, p.height, p.maxIter, fp64);
                        const uint32_t* counts = nullptr;
                        double ms = 0; uint64_t iters = 0;
                        ctx->Flush();
                        const auto t0 = std::chrono::steady_clock::now();
                        while (begun && !gpu.Poll(ms, iters, counts)) {
                            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(20)) break;
                            Sleep(1);
                        }
                        if (!counts) { Out("  %s%s FAIL", kFormulaTag[f], s ? "~" : ""); ++failures; continue; }
                        const VariantDiff d = Compare(counts, fp64 ? ref[f][s] : refF[f][s], p.maxIter);
                        const bool ok = d.countPct <= (fp64 ? 1.0 : 10.0) && d.valuePct <= (fp64 ? 1.0 : 5.0);
                        if (!ok) ++failures;
                        Out("  %s%s %.3f%s", kFormulaTag[f], s ? "~" : "", d.countPct, ok ? "" : " FAIL");
                    }
                Out("\n");
            }
        } else Out("%-11s  skipped (no D3D11 device)\n", "D3D11");
    }
    return failures;
}

static void TestScalingRunnerCancelResume(const CpuFeatures& cpu, int& failures)
{
    const auto tStart = std::chrono::steady_clock::now();
    ScalingRunner runner;
    runner.Start(cpu);
    Sleep(25);
    const auto c1 = std::chrono::steady_clock::now();
    runner.Cancel();
    const double cancel1Ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c1).count();
    const bool afterCancel1 = !runner.IsRunning() && cancel1Ms < 1000.0;

    // Fresh Start() after cancellation, wait briefly for progress or completion, then rapid restart + Cancel().
    runner.Start(cpu);
    const auto wait0 = std::chrono::steady_clock::now();
    while (runner.IsRunning() && !runner.HasResults() &&
           std::chrono::steady_clock::now() - wait0 < std::chrono::milliseconds(300)) {
        Sleep(10);
    }
    const bool resumedOk = runner.ActiveScalingTier() == BestCpuTier(cpu);
    runner.Start(cpu);
    Sleep(10);
    const auto c2 = std::chrono::steady_clock::now();
    runner.Cancel();
    const double cancel2Ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c2).count();
    const bool afterCancel2 = !runner.IsRunning() && cancel2Ms < 1000.0;

    bool resultsSane = true;
    for (const auto& tp : runner.ThreadScaling()) {
        if (tp.threads < 1 || !std::isfinite(tp.ms) || tp.ms <= 0.0 ||
            !std::isfinite(tp.giter) || tp.giter <= 0.0 || !std::isfinite(tp.efficiency)) {
            resultsSane = false;
        }
    }
    for (const auto& ip : runner.IlpScaling()) {
        if (ip.unroll < 1 || ip.threads < 1 || !std::isfinite(ip.ms) || ip.ms <= 0.0 ||
            !std::isfinite(ip.giter) || ip.giter <= 0.0) {
            resultsSane = false;
        }
    }
    const float frac = runner.ProgressFraction();
    const std::string ptxt = runner.ProgressText();
    const std::string stxt = runner.StatusText();
    const double totalMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tStart).count();
    const bool ok = afterCancel1 && resumedOk && afterCancel2 && resultsSane &&
                    frac >= 0.0f && frac <= 1.0f && (!ptxt.empty() || !stxt.empty()) && totalMs < 1500.0;
    if (!ok) ++failures;
    Out("ScalingRunner: cancel/resume (%.1f ms total, cancel %.1f/%.1f ms)   %s\n",
        totalMs, cancel1Ms, cancel2Ms, ok ? "OK" : "FAIL");
}

static void TestVulkanTimestampAndFenceGuards(int& failures)
{
    // 1) Extended timestamp availability & rollover invariants (zero bits -> 0 / host fallback).
    const float fnan = std::numeric_limits<float>::quiet_NaN();
    const float finf = std::numeric_limits<float>::infinity();
    const bool tsMathOk =
        VulkanTimestampMs(0, 1.0f, 10, 500) == 0.0 &&
        VulkanTimestampMs(65, 1.0f, 0, 100) == 0.0 &&
        VulkanTimestampMs(32, -1.0f, 0, 100) == 0.0 &&
        VulkanTimestampMs(32, fnan, 0, 100) == 0.0 &&
        VulkanTimestampMs(32, finf, 0, 100) == 0.0 &&
        VulkanTimestampMs(32, 1.0f, 42, 42) == 0.0 &&
        std::abs(VulkanTimestampMs(36, 2.0f, (1ULL << 36) - 2ULL, 3ULL) - 0.000010) < 1e-12 &&
        std::abs(VulkanTimestampMs(64, 2.0f, ~0ULL - 1ULL, 3ULL) - 0.000010) < 1e-12;

    // 2) Timestamp-write guard & delayed-fence state machine matching gpu_vulkan.cpp / vkcompute.cpp.
    auto shouldWriteTimestamps = [](uint32_t tsBits, float tsPeriod) -> int {
        return (tsBits > 0 && tsBits <= 64 && std::isfinite(tsPeriod) && tsPeriod > 0.0f) ? 2 : 0;
    };
    struct VkFenceGuard {
        bool ok = true;
        bool busy = false;
        bool fault = false;
        bool hostTiming = false;
        int tsWrites = 0;

        void Submit(uint32_t tsBits, float tsPeriod) {
            if (!ok || busy) return;
            tsWrites = (tsBits > 0 && tsBits <= 64 && std::isfinite(tsPeriod) && tsPeriod > 0.0f) ? 2 : 0;
            busy = true;
        }
        // VkResult: VK_SUCCESS=0, VK_NOT_READY=1, VK_TIMEOUT=2, VK_ERROR_DEVICE_LOST=-4
        void PollResult(int32_t vkRes, uint32_t tsBits, float tsPeriod, uint64_t t0, uint64_t t1) {
            if (!busy) return;
            if (vkRes == 1 || vkRes == 2) return; // VK_NOT_READY / VK_TIMEOUT: stay busy, do not clear ok_
            busy = false;
            if (vkRes == -4) { ok = false; fault = true; return; } // VK_ERROR_DEVICE_LOST
            if (vkRes != 0) { ok = false; return; }
            const double gpuMs = (tsWrites == 2) ? VulkanTimestampMs(tsBits, tsPeriod, t0, t1) : 0.0;
            hostTiming = !(gpuMs > 0.0);
        }
    };

    VkFenceGuard zeroTs;
    zeroTs.Submit(0, 1.0f);
    zeroTs.PollResult(2 /* VK_TIMEOUT */, 0, 1.0f, 0, 0);
    const bool delayZeroOk = zeroTs.busy && zeroTs.ok && !zeroTs.fault && zeroTs.tsWrites == 0;
    zeroTs.PollResult(0 /* VK_SUCCESS */, 0, 1.0f, 100, 900);
    const bool zeroCompleteOk = !zeroTs.busy && zeroTs.ok && !zeroTs.fault && zeroTs.hostTiming &&
                                shouldWriteTimestamps(0, 1.0f) == 0 && shouldWriteTimestamps(32, 1.0f) == 2;

    VkFenceGuard lost;
    lost.Submit(64, 1.0f);
    lost.PollResult(1 /* VK_NOT_READY */, 64, 1.0f, 0, 0);
    const bool notReadyOk = lost.busy && lost.ok && !lost.fault;
    lost.PollResult(-4 /* VK_ERROR_DEVICE_LOST */, 64, 1.0f, 0, 0);
    const bool lostOk = !lost.busy && !lost.ok && lost.fault;

    // 3) Live Vulkan backend sanity (when Vulkan loader/device is present).
    bool liveOk = true;
    std::string liveTag = "skipped";
    {
        std::unique_ptr<ComputeBackend> vk(CreateVulkanBackend());
        if (vk && vk->Ok()) {
            const uint32_t* counts = nullptr;
            double ms = -1.0;
            const bool begun = vk->Begin(-0.65, 0.0, 3.2 / 64.0, 64, 64, 128, false);
            const auto t0 = std::chrono::steady_clock::now();
            bool polled = false;
            while (begun && !(polled = vk->Poll(ms, counts))) {
                if (!vk->Busy() || std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) break;
                Sleep(1);
            }
            liveOk = begun && polled && counts != nullptr && !vk->Busy() && vk->Ok() &&
                     (vk->LastTimingIsHost() ? (ms >= 0.0) : (ms > 0.0));
            liveTag = vk->LastTimingIsHost() ? "live:host-fallback" : "live:gpu-ts";
        }
    }

    const bool ok = tsMathOk && delayZeroOk && zeroCompleteOk && notReadyOk && lostOk && liveOk;
    if (!ok) ++failures;
    Out("Vulkan zero-timestamp & delayed-fence guards (%s)   %s\n", liveTag.c_str(), ok ? "OK" : "FAIL");
}

static bool BenchProfilesEqual(const BenchProfile& a, const BenchProfile& b)
{
    if (a.schemaVersion != b.schemaVersion || a.duplicateIndex != b.duplicateIndex ||
        a.appVersion != b.appVersion || a.gitHash != b.gitHash || a.timestampUtc != b.timestampUtc ||
        a.cpuBrand != b.cpuBrand || a.physicalCores != b.physicalCores || a.logicalThreads != b.logicalThreads ||
        a.gpuName != b.gpuName || a.scalingTier != b.scalingTier ||
        a.modeWidth != b.modeWidth || a.modeHeight != b.modeHeight || a.modeIterations != b.modeIterations ||
        a.scalingWidth != b.scalingWidth || a.scalingHeight != b.scalingHeight || a.scalingIterations != b.scalingIterations ||
        a.modes.size() != b.modes.size() || a.threadScaling.size() != b.threadScaling.size() ||
        a.ilpScaling.size() != b.ilpScaling.size()) {
        return false;
    }
    for (size_t i = 0; i < a.modes.size(); ++i) {
        const auto& x = a.modes[i]; const auto& y = b.modes[i];
        if (x.tier != y.tier || x.threads != y.threads || x.unroll != y.unroll || x.ms != y.ms || x.giter != y.giter)
            return false;
    }
    for (size_t i = 0; i < a.threadScaling.size(); ++i) {
        const auto& x = a.threadScaling[i]; const auto& y = b.threadScaling[i];
        if (x.threads != y.threads || x.ms != y.ms || x.giter != y.giter || x.efficiency != y.efficiency)
            return false;
    }
    for (size_t i = 0; i < a.ilpScaling.size(); ++i) {
        const auto& x = a.ilpScaling[i]; const auto& y = b.ilpScaling[i];
        if (x.unroll != y.unroll || x.threads != y.threads || x.ms != y.ms || x.giter != y.giter)
            return false;
    }
    return true;
}

static void TestBenchProfileJsonRobustness(int& failures)
{
    BenchProfile baseline;
    baseline.schemaVersion = 2;
    baseline.appVersion = "0.10";
    baseline.cpuBrand = "Baseline CPU";
    baseline.physicalCores = 8;
    baseline.logicalThreads = 16;
    baseline.gpuName = "Baseline GPU";
    baseline.scalingTier = "AVX2";
    baseline.modeWidth = 1280; baseline.modeHeight = 720; baseline.modeIterations = 1024;
    baseline.scalingWidth = kScaleW; baseline.scalingHeight = kScaleH; baseline.scalingIterations = kScaleIter;
    baseline.modes.push_back({ "AVX2", 16, 2, 1.25, 40.0 });
    baseline.threadScaling.push_back({ 1, 10.0, 5.0, 1.0 });
    baseline.ilpScaling.push_back({ 2, 1, 8.0, 6.0 });

    const std::string deepNest = std::string(80, '[') + std::string(80, ']');
    const std::string ctrlStr = std::string("{\"schemaVersion\":2,\"cpuBrand\":\"bad\nctrl\"}");
    const std::string badCases[] = {
        "",
        "   \r\n\t ",
        "{not json",
        R"({"schemaVersion":2,"cpuBrand":"Truncated")",
        R"({"schemaVersion":2,"cpuBrand":"X"} trailing)",
        "[1, 2, 3]",
        "null",
        R"({"schemaVersion":2,"cpuBrand":"\uD800"})",
        ctrlStr,
        deepNest,
        R"({"schemaVersion":2,"cpuBrand":"X","modes":[{"tier":"AVX2","ms":NaN,"giter":1}]})",
        R"({"schemaVersion":2,"cpuBrand":"X","modes":[{"tier":"AVX2","ms":Infinity,"giter":1}]})",
        R"({"schemaVersion":2,"cpuBrand":"X","modes":[{"tier":"AVX2","ms":1e500,"giter":1}]})",
        R"({"schemaVersion":2,"cpuBrand":"X","modes":[{"tier":"AVX2","ms":-0.5,"giter":1}]})",
        R"({"schemaVersion":2,"cpuBrand":"X","modes":[{"tier":"AVX2","ms":1.0,"giter":-2.0}]})",
        R"({"schemaVersion":2,"cpuBrand":"X","physicalCores":-1})",
        R"({"schemaVersion":2,"cpuBrand":"X","threadScaling":[{"threads":0,"ms":1,"giter":1}]})",
        R"({"schemaVersion":2,"cpuBrand":"X","threadScaling":[{"threads":1,"ms":1,"giter":1,"efficiency":-0.1}]})",
        R"({"schemaVersion":2,"cpuBrand":"X","ilpScaling":[{"unroll":0,"threads":1,"ms":1,"giter":1}]})",
        R"({"schemaVersion":0,"cpuBrand":"X"})",
        R"({"schemaVersion":3,"cpuBrand":"X"})",
        R"({"schemaVersion":2,"cpuBrand":123})",
        R"({"schemaVersion":2,"cpuBrand":"X","modes":"not-array"})",
    };

    bool rejectOk = true;
    for (const std::string& bad : badCases) {
        BenchProfile probe = baseline;
        std::string err;
        if (ParseBenchProfileJson(bad, probe, &err) || err.empty() || !BenchProfilesEqual(probe, baseline)) {
            rejectOk = false;
        }
    }

    // Non-finite numbers in memory must serialize cleanly to valid JSON ("0") and control chars must round-trip.
    BenchProfile edge = baseline;
    edge.cpuBrand = "Edge\"CPU\\\n\t\x01";
    edge.modes.push_back({ "Scalar", 1, 1, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity() });
    edge.threadScaling.push_back({ 2, 5.0, 10.0, -std::numeric_limits<double>::infinity() });
    BenchProfile parsedEdge;
    std::string edgeErr;
    const bool edgeOk = ParseBenchProfileJson(SerializeBenchProfileJson(edge), parsedEdge, &edgeErr) &&
                        parsedEdge.cpuBrand == edge.cpuBrand &&
                        parsedEdge.modes.size() == 2 &&
                        parsedEdge.modes[1].ms == 0.0 &&
                        parsedEdge.modes[1].giter == 0.0 &&
                        parsedEdge.threadScaling.size() == 2 &&
                        parsedEdge.threadScaling[1].efficiency == 0.0 &&
                        parsedEdge.ilpScaling.size() == 1 &&
                        parsedEdge.ilpScaling[0].unroll == 2 &&
                        parsedEdge.ilpScaling[0].giter == 6.0;

    // Legacy v1 profile with omitted optional fields and zero provenance.
    BenchProfile v1, v1Rt;
    std::string v1Err;
    const bool v1Ok = ParseBenchProfileJson(
                          R"({"schemaVersion":1,"cpuBrand":"Legacy v1 CPU","modes":[{"tier":"SSE2","ms":12.5,"giter":3.25}],"threadScaling":[{"threads":4,"ms":4.0,"giter":10.0}]})",
                          v1, &v1Err) &&
                      v1.schemaVersion == 1 && v1.modes.size() == 1 && v1.modes[0].unroll == 1 &&
                      v1.modes[0].threads == 0 && v1.threadScaling[0].efficiency == 0.0 &&
                      HasComparableModes(v1, 1920, 1080, 2048) &&
                      IsCompatibleScalingWorkload(v1, kScaleW, kScaleH, kScaleIter) &&
                      ParseBenchProfileJson(SerializeBenchProfileJson(v1), v1Rt, &v1Err) &&
                      BenchProfilesEqual(v1, v1Rt);

    const bool ok = rejectOk && edgeOk && v1Ok;
    if (!ok) ++failures;
    Out("BenchProfile JSON v2 corruption/NaN/v1 round-trip (%zu bad cases)   %s\n",
        sizeof(badCases) / sizeof(badCases[0]), ok ? "OK" : "FAIL");
}

static float Fp16ToFloat(uint16_t h)
{
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static void TestHdrCompositorScRgb(int& failures)
{
    Microsoft::WRL::ComPtr<ID3D11Device> dev;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> ctx;
    const D3D_FEATURE_LEVEL levels[] = { D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0 };
    D3D_FEATURE_LEVEL got{};
    HRESULT hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, levels, 2, D3D11_SDK_VERSION, &dev, &got, &ctx);
    if (FAILED(hr)) {
        hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, levels, 2, D3D11_SDK_VERSION, &dev, &got, &ctx);
    }
    if (FAILED(hr) || !dev || !ctx) {
        Out("HDR scRGB FP16 compositor (paper 200 / peak 1000 nits)   FAIL (no D3D11 device)\n");
        ++failures;
        return;
    }

    const HdrConfig savedCfg = HdrOutput::Config();
    const HdrDisplayInfo savedInfo = HdrOutput::Info();
    HdrOutput::Config().paperWhiteNits = 200.0f;
    HdrOutput::Config().peakNits = 1000.0f;
    HdrOutput::Config().highlightBoost = 1.5f;
    HdrOutput::Info().maxNits = 1000.0f;

    constexpr UINT kW = 64, kH = 64;
    HdrCompositor compositor;
    bool ok = compositor.EnsureSize(dev.Get(), kW, kH);

    // Fill intermediate R8G8B8A8_UNORM texture with dark (0), mid-gray (128), bright highlight (235), and white (255).
    if (ok) {
        Microsoft::WRL::ComPtr<ID3D11Resource> interRes;
        compositor.IntermediateRtv()->GetResource(&interRes);
        std::vector<uint32_t> srcPixels(static_cast<size_t>(kW) * kH);
        for (UINT y = 0; y < kH; ++y) {
            for (UINT x = 0; x < kW; ++x) {
                uint8_t c = 0;
                if (x >= 48) c = 255;
                else if (x >= 32) c = 235;
                else if (x >= 16) c = 128;
                srcPixels[static_cast<size_t>(y) * kW + x] =
                    static_cast<uint32_t>(c) | (static_cast<uint32_t>(c) << 8) |
                    (static_cast<uint32_t>(c) << 16) | (0xFFu << 24);
            }
        }
        ctx->UpdateSubresource(interRes.Get(), 0, nullptr, srcPixels.data(), kW * 4, 0);
    }

    D3D11_TEXTURE2D_DESC td = {};
    td.Width = kW;
    td.Height = kH;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET;

    Microsoft::WRL::ComPtr<ID3D11Texture2D> scRgbTex, stagingTex;
    Microsoft::WRL::ComPtr<ID3D11RenderTargetView> scRgbRtv;
    if (ok) {
        ok = SUCCEEDED(dev->CreateTexture2D(&td, nullptr, &scRgbTex)) && scRgbTex &&
             SUCCEEDED(dev->CreateRenderTargetView(scRgbTex.Get(), nullptr, &scRgbRtv)) && scRgbRtv;
        td.Usage = D3D11_USAGE_STAGING;
        td.BindFlags = 0;
        td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        ok = ok && SUCCEEDED(dev->CreateTexture2D(&td, nullptr, &stagingTex)) && stagingTex;
    }

    float darkVal = -1.0f, grayVal = -1.0f, hiVal = -1.0f, peakVal = -1.0f;
    size_t nonFiniteCount = 0;
    if (ok) {
        compositor.PresentToScRgb(ctx.Get(), scRgbRtv.Get());
        ctx->CopyResource(stagingTex.Get(), scRgbTex.Get());
        D3D11_MAPPED_SUBRESOURCE mapped = {};
        if (SUCCEEDED(ctx->Map(stagingTex.Get(), 0, D3D11_MAP_READ, 0, &mapped))) {
            const float paperScale = 200.0f / 80.0f; // 2.5
            const float maxScale = 1000.0f / 80.0f;  // 12.5
            for (UINT y = 0; y < kH; ++y) {
                const uint16_t* row = reinterpret_cast<const uint16_t*>(
                    static_cast<const uint8_t*>(mapped.pData) + static_cast<size_t>(y) * mapped.RowPitch);
                for (UINT x = 0; x < kW; ++x) {
                    const float r = Fp16ToFloat(row[x * 4 + 0]);
                    const float g = Fp16ToFloat(row[x * 4 + 1]);
                    const float b = Fp16ToFloat(row[x * 4 + 2]);
                    const float a = Fp16ToFloat(row[x * 4 + 3]);
                    if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b) || !std::isfinite(a)) {
                        ++nonFiniteCount;
                        continue;
                    }
                    if (x < 16) {
                        if (r > 0.002f || r < -0.0001f) ok = false;
                        if (y == 32 && x == 8) darkVal = r;
                    } else if (x < 32) {
                        if (std::abs(r - 0.5396f) > 0.02f) ok = false;
                        if (y == 32 && x == 24) grayVal = r;
                    } else if (x < 48) {
                        if (r <= paperScale || r >= maxScale) ok = false;
                        if (y == 32 && x == 40) hiVal = r;
                    } else {
                        if (r <= paperScale || r > maxScale + 0.001f) ok = false;
                        if (y == 32 && x == 56) peakVal = r;
                    }
                }
            }
            ctx->Unmap(stagingTex.Get(), 0);
        } else {
            ok = false;
        }
    }

    compositor.Shutdown();
    HdrOutput::Config() = savedCfg;
    HdrOutput::Info() = savedInfo;

    if (nonFiniteCount > 0) ok = false;
    if (!ok) ++failures;
    Out("HDR scRGB FP16 compositor (paper 200 / peak 1000 nits)   %s   [dark=%.3f gray=%.3f hi=%.2f peak=%.2f]\n",
        ok ? "OK" : "FAIL", darkVal, grayVal, hiVal, peakVal);
}

int RunSelfTest()
{
    wchar_t exe[MAX_PATH];
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    std::wstring logPath(exe);
    logPath = logPath.substr(0, logPath.find_last_of(L'\\') + 1) + L"selftest.txt";
    _wfopen_s(&g_log, logPath.c_str(), L"w");
    HANDLE hOut = GetStdHandle(STD_OUTPUT_HANDLE);
    if (!hOut || hOut == INVALID_HANDLE_VALUE || GetFileType(hOut) == FILE_TYPE_UNKNOWN) {
        if (AttachConsole(ATTACH_PARENT_PROCESS) || AllocConsole()) {
            FILE* f = nullptr;
            freopen_s(&f, "CONOUT$", "w", stdout);
        }
    }
    const CpuFeatures cpu = DetectCpu();
    Out("SIMD Showcase %s (%s) self-test\n", SIMD_SHOWCASE_VERSION, SIMD_SHOWCASE_GIT_HASH);
    Out("CPU: %s (%s)\n", cpu.brand.c_str(), cpu.vendor.c_str());
    Out("AVX10 version %d, 512-bit %d, OS AVX-512 state %d\n\n", cpu.avx10Version, cpu.avx10_512, cpu.osAvx512);

    FractalParams p{};
    p.cx = -0.65; p.cy = 0.0; p.width = 640; p.height = 360; p.scale = 3.2 / p.width; p.maxIter = 512; p.unroll = 1;
    const size_t n = (size_t)p.width * p.height;
    std::vector<uint16_t> ref(n), out(n);
    kernel_scalar(p, 0, 0, p.width, p.height, ref.data());

    // --backend=NAME runs only that GPU backend (handy while developing one).
    std::string only;
    {
        const std::wstring cl = GetCommandLineW();
        const size_t at = cl.find(L"--backend=");
        if (at != std::wstring::npos) {
            const std::wstring v = cl.substr(at + 10, cl.find(L' ', at) - (at + 10));
            for (wchar_t ch : v)
                if (ch < 128) only += (char)std::toupper((unsigned char)ch);
        }
    }
    auto wanted = [&](const char* name) {
        if (only.empty()) return true;
        std::string up(name);
        for (char& ch : up) ch = (char)std::toupper((unsigned char)ch);
        return up == only;
    };

    int failures = 0;
    for (int i = 0; i < kTierCount && only.empty(); ++i) {
        const Tier t = (Tier)i;
        const TierInfo& ti = GetTier(t);
        if (!ti.kernel) continue;
        if (!TierSupported(t, cpu, GpuCaps{})) { Out("%-12s  skipped (not supported)\n", ti.name); continue; }
        for (int u : { 1, 2, 4 }) {
            p.unroll = u;
            std::fill(out.begin(), out.end(), (uint16_t)0xFFFF);
            const auto t0 = std::chrono::high_resolution_clock::now();
            // Odd-sized tiles exercise the tail handling.
            for (int y = 0; y < p.height; y += 37)
                for (int x = 0; x < p.width; x += 61)
                    ti.kernel(p, x, y, std::min(61, p.width - x), std::min(37, p.height - y), out.data());
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
            size_t diff = 0, untouched = 0;
            for (size_t k = 0; k < n; ++k) {
                if (out[k] == 0xFFFF) ++untouched;
                else if (out[k] != ref[k]) ++diff;
            }
            const double pct = 100.0 * diff / n;
            // FP64 tiers should match almost exactly (FMA rounding can flip a
            // few boundary pixels); FP32, FP16, and fixed point are allowed to drift.
            const double allowed = (t == Tier::MMX) ? 50.0 : ((t == Tier::AVX512FP16) ? 20.0 : ((t == Tier::SSE || t == Tier::AMD3DNow) ? 10.0 : ((t == Tier::Perturb) ? 0.05 : 0.5)));
            const bool ok = untouched == 0 && pct <= allowed;
            if (!ok) ++failures;
            Out("%-12s  ILPx%d  %8.2f ms   %6.3f%% pixels differ   %s\n", ti.name, u, ms, pct, ok ? "OK" : "FAIL");
        }
    }

    std::vector<uint16_t> refF(n);
    p.unroll = 1;
    kernel_sse(p, 0, 0, p.width, p.height, refF.data());   // FP32 reference for 3DNow! and the FP32 GPU kernels

    // 3DNow! can't run on anything modern; check its exact control flow via
    // the 1:1 SSE translation in k_3dnow.asm against the FP32 reference.
    if (only.empty()) {
        std::vector<uint16_t> o(n, 0xFFFF);
        for (int y = 0; y < p.height; y += 37)
            for (int x = 0; x < p.width; x += 61)
                kernel_3dnow_logic_check(p, x, y, std::min(61, p.width - x), std::min(37, p.height - y), o.data());
        size_t diff = 0;
        for (size_t k = 0; k < n; ++k) if (o[k] != refF[k]) ++diff;
        const double pct = 100.0 * diff / n;
        const bool ok = pct <= 1.0;
        if (!ok) ++failures;
        Out("3DNow! logic (SSE stand-in)          %6.3f%% pixels differ vs FP32   %s\n", pct, ok ? "OK" : "FAIL");
    }

    // GPU backends (D3D12 / CUDA) produce raw counts we can compare directly.
    Out("\n");
    bool cudaOk = false;
    struct { const char* name; ComputeBackend* (*make)(); } backends[] = {
        { "D3D9", CreateD3D9Backend }, { "D3D10", CreateD3D10Backend }, { "D3D12", CreateD3D12Backend },
        { "OpenGL", CreateOpenGLBackend }, { "OpenCL", CreateOpenCLBackend }, { "Vulkan", CreateVulkanBackend },
        { "CUDA", CreateCudaBackend }, { "HIP", CreateHipBackend } };
    for (auto& b : backends) {
        if (!wanted(b.name)) continue;
        std::unique_ptr<ComputeBackend> be(b.make());
        if (!be->Ok()) { Out("%-11s  skipped (%s)\n", b.name, be->Error().c_str()); continue; }
        if (std::string(b.name) == "CUDA") cudaOk = true;
        for (bool fp64 : { false, true }) {
            if (fp64 && !be->SupportsFp64()) { Out("%s FP64    skipped (no FP64)\n", b.name); continue; }
            if (!be->Begin(p.cx, p.cy, p.scale, p.width, p.height, p.maxIter, fp64)) { Out("%s Begin failed: %s\n", b.name, be->Error().c_str()); ++failures; continue; }
            double ms = 0; const uint32_t* counts = nullptr;
            bool done = false;
            const auto t0 = std::chrono::steady_clock::now();
            while (!(done = be->Poll(ms, counts))) {
                if (!be->Busy()) break;
                if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) break;
                Sleep(1);
            }
            if (!counts) {
                const bool failed = done || !be->Busy();
                Out("%s %s  %s\n", b.name, fp64 ? "FP64" : "FP32", failed ? ("failed: " + be->Error()).c_str() : "timed out");
                ++failures;
                continue;
            }
            const std::vector<uint16_t>& r = fp64 ? ref : refF;
            size_t diff = 0;
            for (size_t k = 0; k < n; ++k) if (counts[k] != r[k]) ++diff;
            const double pct = 100.0 * diff / n;
            const bool ok = pct <= (fp64 ? 0.5 : 10.0);
            if (!ok) {
                ++failures;
                int shown = 0;
                for (size_t k = 0; k < n && shown < 6; ++k)
                    if (counts[k] != r[k]) { Out("    pixel (%d,%d): got %u, expected %u\n", (int)(k % p.width), (int)(k / p.width), counts[k], r[k]); ++shown; }
            }
            Out("%-6s %s   %8.3f ms   %6.3f%% pixels differ   %s   [%s]\n", b.name, fp64 ? "FP64" : "FP32", ms, pct,
                ok ? "OK" : "FAIL", be->DeviceName().c_str());
        }
        // Low-precision formats: images are expected to differ from FP32 (that's the
        // point), so check they run, produce structure, and stay roughly recognisable.
        static const char* kPrecNames[] = { "FP64", "FP32", "FP16", "BF16", "FP8", "FP6", "FP4" };
        // Runs every supported low-precision format at the given size and checks it against `fp32ref`.
        // Backends fill their output with 0xFFFFFFFF before each job, so any pixel left at that value
        // (e.g. the odd-width tail of the 2-pixel-per-thread FP16/BF16 kernels) was never written.
        auto lowPrecision = [&](const FractalParams& q, const std::vector<uint16_t>& fp32ref, const char* tag) {
            const size_t nq = (size_t)q.width * q.height;
            for (int pi = 2; pi < kGpuPrecisionCount; ++pi) {
                if (!be->SupportsPrecision((GpuPrecision)pi)) continue;
                if (!be->BeginPrecision(q.cx, q.cy, q.scale, q.width, q.height, q.maxIter, (GpuPrecision)pi)) {
                    Out("%s %s%s Begin failed: %s\n", b.name, kPrecNames[pi], tag, be->Error().c_str()); ++failures; continue;
                }
                double ms = 0; const uint32_t* counts = nullptr;
                bool done = false;
                const auto t0 = std::chrono::steady_clock::now();
                while (!(done = be->Poll(ms, counts))) {
                    if (!be->Busy()) break;
                    if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) break;
                    Sleep(1);
                }
                if (!counts) {
                    const bool failed = done || !be->Busy();
                    Out("%s %s%s  %s\n", b.name, kPrecNames[pi], tag, failed ? ("failed: " + be->Error()).c_str() : "timed out");
                    ++failures;
                    continue;
                }
                size_t diff = 0, inside = 0, refInside = 0, unwritten = 0, lastDiff = 0;
                for (size_t k = 0; k < nq; ++k) {
                    if (counts[k] == 0xFFFFFFFFu) { ++unwritten; continue; }
                    if (counts[k] != fp32ref[k]) ++diff;
                    if (counts[k] >= (uint32_t)q.maxIter) ++inside;
                    if (fp32ref[k] >= (uint16_t)q.maxIter) ++refInside;
                }
                for (int y = 0; y < q.height; ++y) {
                    const size_t k = (size_t)y * q.width + (q.width - 1);
                    if (counts[k] != 0xFFFFFFFFu && counts[k] != fp32ref[k]) ++lastDiff;
                }
                const double pct = 100.0 * diff / nq, lastPct = 100.0 * lastDiff / q.height;
                // Recognisable = the "inside the set" area is within a factor of two of FP32's (three for FP8/6/4).
                const double ratio = refInside ? (double)inside / refInside : 0.0;
                bool ok;
                if (pi <= 3) ok = unwritten == 0 && pct <= 70.0 && ratio > 0.5 && ratio < 2.0 && lastPct <= 90.0;
                else         ok = unwritten == 0 && inside > 0 && inside < nq && pct < 90.0 && ratio > 0.5 && ratio < 3.0;
                if (!ok) ++failures;
                Out("%-6s %-5s%s %8.3f ms   %6.2f%% differ from FP32 (last column %.0f%%), set area x%.2f, %zu unwritten   %s\n",
                    b.name, kPrecNames[pi], tag, ms, pct, lastPct, ratio, unwritten, ok ? "OK" : "FAIL");
            }
        };
        lowPrecision(p, refF, "");
        // Odd size: verify tail-column handling on FP16/BF16 kernels (including Vulkan FP16).
        if (std::string(b.name) == "CUDA" || std::string(b.name) == "Vulkan") {
            FractalParams q = p;
            q.width = 641; q.height = 363;
            std::vector<uint16_t> refQ((size_t)q.width * q.height);
            kernel_sse(q, 0, 0, q.width, q.height, refQ.data());
            lowPrecision(q, refQ, " 641x363");
        }
    }

    failures += TestVariants(cpu, wanted, only.empty());

    // Low-Precision Lab (tensor cores): every format the GPU supports must match its CPU reference,
    // including the per-block scales of MXFP4/NVFP4. Unsupported formats are skipped, not failed.
    if (only.empty() && cudaOk) {
        Out("\nLow-Precision Lab (tensor cores)\n");
        for (const TensorResult& r : RunTensorLab()) {
            if (!r.supported) { Out("  %-9s skipped (%s)\n", r.format.name, r.note.c_str()); continue; }
            if (!r.verified) ++failures;
            Out("  %-9s %8.1f TFLOPS  maxRelErr %.2e  %s\n", r.format.name, r.tflops, r.maxRelErr, r.verified ? "OK" : "FAIL");
        }
    }

    // Start-up worker jobs (the D3D11, visualizer and glass-blur shaders compile through these):
    // exercise real threaded Startup::Async workers and verify Ready/Failed states + Shutdown() join.
    if (only.empty()) {
        Startup::InitForTest();
        std::atomic<int> ran{0};
        Startup::Async("selftest ok", [&ran] { ++ran; return true; });
        Startup::Async("selftest fail", [&ran] { ++ran; return false; });
        Startup::Shutdown();   // joins the jobs
        int ready = 0, failed = 0;
        Startup::QueryForTest(ready, failed);
        const bool ok = ran == 2 && ready == 1 && failed == 1;
        if (!ok) ++failures;
        Out("\nStart-up jobs: %d of 2 ran (%d ready, %d failed)   %s\n", ran.load(), ready, failed, ok ? "OK" : "FAIL");

        {
            BenchProfile a, b;
            a.cpuBrand = "Test CPU"; a.gpuName = "Device A"; a.schemaVersion = 2;
            a.modeWidth = 1280; a.modeHeight = 720; a.modeIterations = 1024;
            a.scalingWidth = kScaleW; a.scalingHeight = kScaleH; a.scalingIterations = kScaleIter;
            a.threadScaling.push_back({1, 10.0, 5.0, 1.0});
            bool ok = ParseBenchProfileJson(SerializeBenchProfileJson(a), b) &&
                !HasComparableModes(b, 1280, 720, 1024) &&
                IsCompatibleScalingWorkload(b, kScaleW, kScaleH, kScaleIter) &&
                !IsCompatibleScalingWorkload(b, kScaleW, kScaleH, kScaleIter + 1);
            a.modes.push_back({"Scalar", 1, 1, 2.0, 3.0});
            ok = ok && ParseBenchProfileJson(SerializeBenchProfileJson(a), b) &&
                HasComparableModes(b, 1280, 720, 1024) && !HasComparableModes(b, 640, 360, 500);
            b.gpuName = "Device B";
            ok = ok && BenchProfileDisplayLabel(a) != BenchProfileDisplayLabel(b);
            b = a; b.duplicateIndex = 2;
            ok = ok && BenchProfileDisplayLabel(a) != BenchProfileDisplayLabel(b) &&
                ParseBenchProfileJson(R"({"schemaVersion":1,"cpuBrand":"Legacy","modes":[{"tier":"Scalar","ms":1,"giter":1}]})", b) &&
                HasComparableModes(b, 1280, 720, 1024);
            if (!ok) ++failures;
            Out("Benchmark profiles: legacy, workload isolation and run identity   %s\n", ok ? "OK" : "FAIL");
        }
        TestBenchProfileJsonRobustness(failures);
        TestHdrCompositorScRgb(failures);
        TestScalingRunnerCancelResume(cpu, failures);
        // Timestamp counters may wrap during a dispatch, or be absent entirely.
        {
            const bool ok = VulkanTimestampMs(0, 1, 0, 100) == 0 &&
                VulkanTimestampMs(64, 0, 0, 100) == 0 &&
                std::abs(VulkanTimestampMs(32, 2, 0xfffffffeULL, 3) - 0.000010) < 1e-12 &&
                std::abs(VulkanTimestampMs(64, 1, 0, 1000000) - 1.0) < 1e-12;
            if (!ok) ++failures;
            Out("Vulkan timestamp availability and rollover   %s\n", ok ? "OK" : "FAIL");
        }
        TestVulkanTimestampAndFenceGuards(failures);
        // ThreadPool: 4,096 tiles across worker threads, each tile runs once and worker index in [0, Threads()).
        {
            ThreadPool pool;
            const int nThreads = std::clamp((int)cpu.logical.size(), 2, 16);
            pool.Resize(nThreads, {});
            constexpr int kTiles = 4096;
            std::vector<std::atomic<int>> hits(kTiles);
            std::atomic<int> badWorker{ 0 };
            const int activeThreads = pool.Threads();
            pool.Start(kTiles, [&](int tile, int worker) {
                if (tile >= 0 && tile < kTiles) hits[tile].fetch_add(1, std::memory_order_relaxed);
                if (worker < 0 || worker >= activeThreads) badWorker.fetch_add(1, std::memory_order_relaxed);
            });
            pool.Wait();
            pool.Stop();
            int badTiles = 0;
            for (int i = 0; i < kTiles; ++i) if (hits[i].load(std::memory_order_relaxed) != 1) ++badTiles;
            const bool poolOk = activeThreads == nThreads && badTiles == 0 && badWorker.load() == 0;
            if (!poolOk) ++failures;
            Out("ThreadPool: %d tiles on %d threads (%d bad tiles, %d bad workers)   %s\n",
                kTiles, activeThreads, badTiles, badWorker.load(), poolOk ? "OK" : "FAIL");
        }

        // ShaderCache: compile a trivial HLSL compute shader twice, verify valid bytecode and identical bytes on cache hit.
        {
            static const char kTrivialCs[] =
                "RWStructuredBuffer<uint> outBuf : register(u0);\n"
                "[numthreads(1, 1, 1)] void CSMain(uint3 id : SV_DispatchThreadID) { outBuf[id.x] = id.x; }\n";
            Microsoft::WRL::ComPtr<ID3DBlob> b1, e1;
            Microsoft::WRL::ComPtr<ID3DBlob> b2, e2;
            const HRESULT hr1 = ShaderCache::CompileHlsl(kTrivialCs, sizeof(kTrivialCs) - 1, "selftest_cache.hlsl",
                                                         "CSMain", "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, &b1, &e1);
            const int hitsBefore2 = ShaderCache::ThreadCounters().hits;
            const HRESULT hr2 = ShaderCache::CompileHlsl(kTrivialCs, sizeof(kTrivialCs) - 1, "selftest_cache.hlsl",
                                                         "CSMain", "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, &b2, &e2);
            const int hitsAfter2 = ShaderCache::ThreadCounters().hits;
            const bool validBlobs = SUCCEEDED(hr1) && SUCCEEDED(hr2) && b1 && b2 && b1->GetBufferSize() > 0 &&
                                    b1->GetBufferSize() == b2->GetBufferSize() &&
                                    std::memcmp(b1->GetBufferPointer(), b2->GetBufferPointer(), b1->GetBufferSize()) == 0;
            const bool cacheHit = !ShaderCache::Enabled() || hitsAfter2 == hitsBefore2 + 1;
            const bool cacheOk = validBlobs && cacheHit;
            if (!cacheOk) ++failures;
            Out("ShaderCache: %zu bytes (%s)   %s\n", b1 ? b1->GetBufferSize() : 0,
                cacheHit ? "cache hit verified" : "cache hit mismatch", cacheOk ? "OK" : "FAIL");
        }

        // MMX Q3.12 fixed-point reference: verify kernel_mmx is bit-exact against scalar Q3.12 arithmetic matching k_mmx.asm.
        if (!cpu.mmx) {
            Out("MMX Q3.12 reference: skipped (no MMX)\n");
        } else {
            auto toQ24 = [](double v) -> int32_t {
                if (v > 3.99) v = 3.99;
                if (v < -3.99) v = -3.99;
                return (int32_t)(v * 16777216.0);
            };
            auto mmxRefPixel = [](int32_t cr24, int32_t ci24, int maxIter) -> uint16_t {
                int16_t zr = 0, zi = 0;
                uint16_t count = 0;
                for (int iter = 0; iter < maxIter; ++iter) {
                    const int32_t mag2 = (int32_t)((int64_t)zr * zr + (int64_t)zi * zi);
                    if (mag2 > 0x04000000) break;
                    ++count;
                    const int16_t negZi = (int16_t)(-(int32_t)zi);
                    const int32_t nr = ((int32_t)((int64_t)zr * zr + (int64_t)negZi * zi) + cr24) >> 12;
                    const int32_t ni = ((int32_t)((int64_t)zi * zr + (int64_t)zr * zi) + ci24) >> 12;
                    zr = (int16_t)std::clamp<int32_t>(nr, -32768, 32767);
                    zi = (int16_t)std::clamp<int32_t>(ni, -32768, 32767);
                }
                return count;
            };
            FractalParams mp{};
            mp.cx = -0.65; mp.cy = 0.0; mp.width = 160; mp.height = 90; mp.scale = 3.2 / mp.width; mp.maxIter = 256; mp.unroll = 1;
            constexpr int tx = 13, ty = 7, tw = 97, th = 53;   // odd width exercises tail pixel handling
            std::vector<uint16_t> mmxOut((size_t)mp.width * mp.height, 0xFFFF);
            kernel_mmx(mp, tx, ty, tw, th, mmxOut.data());
            size_t mismatches = 0;
            const double halfW = mp.width * 0.5, halfH = mp.height * 0.5;
            for (int y = ty; y < ty + th; ++y) {
                const int32_t ci24 = toQ24(mp.cy - (y - halfH) * mp.scale);
                for (int x = tx; x < tx + tw; ++x) {
                    const int32_t cr24 = toQ24(mp.cx + (x - halfW) * mp.scale);
                    const uint16_t expected = mmxRefPixel(cr24, ci24, mp.maxIter);
                    if (mmxOut[(size_t)y * mp.width + x] != expected) ++mismatches;
                }
            }
            const bool mmxOk = mismatches == 0;
            if (!mmxOk) ++failures;
            Out("MMX Q3.12 reference (%dx%d tile): %zu mismatched pixels   %s\n", tw, th, mismatches, mmxOk ? "OK" : "FAIL");
        }

        // Perturbation deep-zoom check at span = 1e-18 (beyond FP64's 2.2e-16 wall).
        {
            const BigReal one = BigReal::FromDouble(1.0);
            const BigReal eps = BigReal::FromString("1e-40");
            const bool bigOk = ((one + eps) - one - eps).Abs() < BigReal::FromString("1e-70");

            FractalParams dp{};
            dp.width = 64; dp.height = 64; dp.scale = 1e-18 / dp.width; dp.maxIter = 8192; dp.unroll = 1;
            const BigReal dcx = BigReal::FromString("-0.743643887037158704752191506114774");
            const BigReal dcy = BigReal::FromString("0.131825904205311970493132056385139");
            dp.cx = dcx.ToDouble();
            dp.cy = dcy.ToDouble();
            std::vector<uint16_t> deepOut((size_t)dp.width * dp.height, 0xFFFF);
            kernel_perturb_big(dp, dcx, dcy, 0, 0, dp.width, dp.height, deepOut.data());
            uint16_t minIt = 65535, maxIt = 0;
            std::vector<uint8_t> seen(dp.maxIter + 1, 0);
            int distinct = 0;
            for (uint16_t v : deepOut) {
                if (v < minIt) minIt = v;
                if (v > maxIt) maxIt = v;
                if (v <= dp.maxIter && !seen[v]) { seen[v] = 1; ++distinct; }
            }
            const bool deepOk = bigOk && distinct >= 20 && maxIt > minIt + 20;
            if (!deepOk) ++failures;
            Out("Perturb 256 deep zoom (span=1e-18): %d distinct iters [%u..%u]   %s\n",
                distinct, minIt, maxIt, deepOk ? "OK" : "FAIL");
        }

        // Perturbation BigReal pan/zoom + Perturb_SetViewCenter hook check at span = 1e-20.
        {
            const BigReal dcx = BigReal::FromString("-0.743643887037158704752191506114774");
            const BigReal dcy = BigReal::FromString("0.131825904205311970493132056385139");
            const BigReal dspan = BigReal::FromString("1e-20");
            const BigReal step1px = dspan / BigReal::FromDouble(1920.0);
            const BigReal panCx = dcx - step1px;
            const BigReal backCx = panCx + step1px;

            auto hashBig = [](uint64_t seed, const BigReal& v) {
                struct { uint64_t l[4]; int32_t exp; uint32_t neg; } b{
                    { v.limb[0], v.limb[1], v.limb[2], v.limb[3] }, v.exp, v.neg ? 1u : 0u
                };
                return ShaderCache::Hash64(&b, sizeof(b), seed);
            };
            const uint64_t k0 = hashBig(hashBig(hashBig(1u, dcx), dcy), dspan) | 1;
            const uint64_t k1 = hashBig(hashBig(hashBig(1u, panCx), dcy), dspan) | 1;
            const bool keyDiff = (panCx != dcx) && (k0 != k1);
            const bool roundTripOk = (backCx - dcx).Abs() < BigReal::FromString("1e-70");

            FractalParams dp{};
            dp.width = 64; dp.height = 64;
            dp.scale = (dspan / BigReal::FromUInt64((uint64_t)dp.width)).ToDouble();
            dp.maxIter = 16384; dp.unroll = 1;
            dp.cx = dcx.ToDouble();
            dp.cy = dcy.ToDouble();

            std::vector<uint16_t> baseOut((size_t)dp.width * dp.height, 0xFFFF);
            std::vector<uint16_t> panOut((size_t)dp.width * dp.height, 0xFFFF);
            Perturb_SetViewCenter(dp.cx, dp.cy, dcx, dcy);
            kernel_perturb(dp, 0, 0, dp.width, dp.height, baseOut.data());

            uint16_t minIt = 65535, maxIt = 0;
            std::vector<uint8_t> seen(dp.maxIter + 1, 0);
            int distinct = 0;
            for (uint16_t v : baseOut) {
                if (v < minIt) minIt = v;
                if (v > maxIt) maxIt = v;
                if (v <= dp.maxIter && !seen[v]) { seen[v] = 1; ++distinct; }
            }

            Perturb_SetViewCenter(dp.cx, dp.cy, panCx, dcy);
            kernel_perturb(dp, 0, 0, dp.width, dp.height, panOut.data());
            Perturb_ClearViewCenter();

            const bool panPixelChanged = (baseOut != panOut);
            const bool hookOk = keyDiff && roundTripOk && distinct >= 20 && maxIt > minIt + 20 && panPixelChanged;
            if (!hookOk) ++failures;
            Out("Perturb 256 view hook + 1px pan (span=1e-20): %d distinct iters [%u..%u], keyDiff=%d, panDiff=%d   %s\n",
                distinct, minIt, maxIt, keyDiff ? 1 : 0, panPixelChanged ? 1 : 0, hookOk ? "OK" : "FAIL");
        }
    }

    if (only.empty()) failures += Demos::Gpu12SelfTest(Out);

    // Extensions Lab: correctness of every supported oddball-extension test.
    if (only.empty()) Out("\nExtensions Lab\n");
    for (const LabTest& t : LabTests()) {
        if (!only.empty()) break;
        if (!t.supported(cpu)) { Out("  %-12s %-20s skipped\n", t.ext, t.name); continue; }
        const LabResult r = t.run();
        if (!r.verified) ++failures;
        Out("  %-12s %-20s %9.3f ms -> %9.3f ms  (%6.2fx)  %s\n", t.ext, t.name, r.scalarMs, r.extMs,
            r.scalarMs / std::max(r.extMs, 1e-9), r.verified ? "OK" : ("FAIL: " + r.note).c_str());
    }

    Out("\n%s\n", failures ? "SELFTEST FAILED" : "SELFTEST PASSED");
    std::fflush(stdout);
    if (g_log) std::fclose(g_log);
    return failures ? 1 : 0;
}
