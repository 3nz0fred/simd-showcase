// --selftest: render a small scene with every supported CPU tier and compare
// against the scalar reference. Useful on new hardware and under Intel SDE
// (e.g.  sde64 -dmr -- simd_showcase.exe --selftest  to emulate AVX10.2).
#include <windows.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <memory>

#include "cpu_features.h"
#include "demos/demo_gpu12.h"
#include "ext_lab.h"
#include "gpu_backend.h"
#include "tensor_lab.h"
#include "startup.h"
#include "tiers.h"
#include "version.h"

#include <cstdarg>
static FILE* g_log = nullptr;
static void Out(const char* fmt, ...)
{
    va_list a; va_start(a, fmt); std::vprintf(fmt, a); va_end(a);
    if (g_log) { va_start(a, fmt); std::vfprintf(g_log, fmt, a); va_end(a); }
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
        if (!TierSupported(t, cpu, GpuCaps{})) { Out("%-11s  skipped (not supported)\n", ti.name); continue; }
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
            // few boundary pixels); FP32 and fixed point are allowed to drift.
            const double allowed = (t == Tier::MMX) ? 50.0 : ((t == Tier::SSE || t == Tier::AMD3DNow) ? 10.0 : 0.5);
            const bool ok = untouched == 0 && pct <= allowed;
            if (!ok) ++failures;
            Out("%-11s  ILPx%d  %8.2f ms   %6.3f%% pixels differ   %s\n", ti.name, u, ms, pct, ok ? "OK" : "FAIL");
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
        // Odd size: the 2-pixel FP16/BF16 kernels must write the final column.
        if (std::string(b.name) == "CUDA") {
            FractalParams q = p;
            q.width = 641; q.height = 363;
            std::vector<uint16_t> refQ((size_t)q.width * q.height);
            kernel_sse(q, 0, 0, q.width, q.height, refQ.data());
            lowPrecision(q, refQ, " 641x363");
        }
    }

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
