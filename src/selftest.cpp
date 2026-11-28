// --selftest: render a small scene with every supported CPU tier and compare
// against the scalar reference. Useful on new hardware and under Intel SDE
// (e.g.  sde64 -dmr -- simd_showcase.exe --selftest  to emulate AVX10.2).
#include <windows.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "cpu_features.h"
#include "tiers.h"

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
    if (AttachConsole(ATTACH_PARENT_PROCESS) || AllocConsole()) {
        FILE* f;
        freopen_s(&f, "CONOUT$", "w", stdout);
    }
    const CpuFeatures cpu = DetectCpu();
    Out("CPU: %s (%s)\n", cpu.brand.c_str(), cpu.vendor.c_str());
    Out("AVX10 version %d, 512-bit %d, OS AVX-512 state %d\n\n", cpu.avx10Version, cpu.avx10_512, cpu.osAvx512);

    FractalParams p{};
    p.cx = -0.65; p.cy = 0.0; p.width = 640; p.height = 360; p.scale = 3.2 / p.width; p.maxIter = 512; p.unroll = 1;
    const size_t n = (size_t)p.width * p.height;
    std::vector<uint16_t> ref(n), out(n);
    kernel_scalar(p, 0, 0, p.width, p.height, ref.data());

    int failures = 0;
    for (int i = 0; i < kTierCount; ++i) {
        const Tier t = (Tier)i;
        const TierInfo& ti = GetTier(t);
        if (!ti.kernel) continue;
        if (!TierSupported(t, cpu, false, false)) { Out("%-9s  skipped (not supported)\n", ti.name); continue; }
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
            const double allowed = (t == Tier::MMX) ? 50.0 : (t == Tier::SSE ? 10.0 : 0.5);
            const bool ok = untouched == 0 && pct <= allowed;
            if (!ok) ++failures;
            Out("%-9s  ILPx%d  %8.2f ms   %6.3f%% pixels differ   %s\n", ti.name, u, ms, pct, ok ? "OK" : "FAIL");
        }
    }
    Out("\n%s\n", failures ? "SELFTEST FAILED" : "SELFTEST PASSED");
    std::fflush(stdout);
    if (g_log) std::fclose(g_log);
    return failures ? 1 : 0;
}
