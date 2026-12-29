// Settings window: general and performance options, the self-updater, and
// About / credits / diagnostics. Settings persist in the ImGui ini under
// [SimdShowcase][Settings] (see CardSettingsAccess in app_ui.cpp).
#include "app.h"

#include <windows.h>
#include <shellapi.h>
#include <timeapi.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

#include "app_paths.h"
#include "glass_ui.h"
#include "hdr_output.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "logo.h"
#include "release_key.h"
#include "shader_cache.h"
#include "updater.h"
#include "version.h"

namespace fs = std::filesystem;

namespace {

constexpr const char* kRepoUrl = "https://github.com/3nz0fred/simd-showcase";

std::wstring ExeDir()
{
    wchar_t buf[MAX_PATH];
    GetModuleFileNameW(nullptr, buf, MAX_PATH);
    std::wstring s(buf);
    return s.substr(0, s.find_last_of(L'\\'));
}

void OpenPath(const std::wstring& p) { ShellExecuteW(nullptr, L"open", p.c_str(), nullptr, nullptr, SW_SHOWNORMAL); }

std::string Bytes(uint64_t b)
{
    char t[32];
    if (b >= (1ull << 30)) std::snprintf(t, sizeof(t), "%.2f GB", b / double(1ull << 30));
    else if (b >= (1ull << 20)) std::snprintf(t, sizeof(t), "%.1f MB", b / double(1ull << 20));
    else std::snprintf(t, sizeof(t), "%.0f KB", b / 1024.0);
    return t;
}

std::string OsVersion()
{
    using RtlGetVersionFn = LONG(WINAPI*)(OSVERSIONINFOW*);
    OSVERSIONINFOW v{ sizeof(v) };
    if (auto f = (RtlGetVersionFn)GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "RtlGetVersion")) f(&v);
    char t[64];
    std::snprintf(t, sizeof(t), "Windows %s build %lu", v.dwBuildNumber >= 22000 ? "11" : "10", v.dwBuildNumber);
    return t;
}

// A label on the left, the control on the right (like an iOS settings row).
void RowLabel(const char* label, const char* hint = nullptr)
{
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(label);
    if (hint) Glass::Tip(hint);
}

void Credit(const char* who, const char* what)
{
    ImGui::PushFont(Glass::GetFonts().semibold, 0.0f);
    ImGui::TextUnformatted(who);
    ImGui::PopFont();
    ImGui::SameLine(Glass::Em() * 8.5f);
    ImGui::PushTextWrapPos(0);
    Glass::Secondary("%s", what);
    ImGui::PopTextWrapPos();
}

} // namespace

// ---------------------------------------------------------------------------

void App::ApplyPerfSettings()
{
    if (priority_ != appliedPriority_) {
        static const DWORD cls[] = { NORMAL_PRIORITY_CLASS, ABOVE_NORMAL_PRIORITY_CLASS, HIGH_PRIORITY_CLASS };
        SetPriorityClass(GetCurrentProcess(), cls[std::clamp(priority_, 0, 2)]);
        appliedPriority_ = priority_;
    }
    if (hiResTimer_ != appliedTimer_) {
        if (hiResTimer_) timeBeginPeriod(1); else timeEndPeriod(1);
        appliedTimer_ = hiResTimer_;
    }
}

std::string App::SystemInfoText() const
{
    std::string s;
    char t[512];
    std::snprintf(t, sizeof(t), "SIMD Showcase %s (%s), built %s %s, MSVC %d, Dear ImGui %s\n", SIMD_SHOWCASE_VERSION,
                  SIMD_SHOWCASE_GIT_HASH, __DATE__, __TIME__, _MSC_FULL_VER, IMGUI_VERSION);
    s += t;
    s += OsVersion() + "\n";
    std::snprintf(t, sizeof(t), "CPU: %s (%s), %d cores / %d threads%s", cpu_.brand.c_str(), cpu_.vendor.c_str(),
                  cpu_.physicalCores, (int)cpu_.logical.size(), cpu_.hybrid ? ", hybrid" : "");
    s += t;
    if (cpu_.avx10Version) { std::snprintf(t, sizeof(t), ", AVX10.%d", cpu_.avx10Version); s += t; }
    s += "\n";
    std::snprintf(t, sizeof(t), "GPU: %s %s, %llu MB, %d %s\n", gpuCard_.vendor.c_str(), gpuCard_.model.c_str(),
                  (unsigned long long)gpuCard_.vramMB, gpuCard_.units, gpuCard_.unitName.c_str());
    s += t;
    s += "GPU APIs:";
    for (int i = 1; i < kGpuApiCount; ++i)
        if (caps_.ok[i]) { s += " "; s += GpuApiName((GpuApi)i); if (caps_.fp64[i]) s += "(fp64)"; }
    s += "\nCPU tiers:";
    for (int i = 0; i < kTierCount; ++i)
        if (!IsGpuTier((Tier)i) && TierSupported((Tier)i, cpu_, caps_)) { s += " "; s += GetTier((Tier)i).name; }
    s += "\nRelease signing: ECDSA P-256 v2 manifest, key ";
    s += kReleaseKeys[0].id;
    s += "\n";
    s += DisplayHdrSummary();
    s += "\n";
    return s;
}

void App::SelfTestStart()
{
    if (selfTestState_ == 1) return;
    if (selfTestThread_.joinable()) selfTestThread_.join();
    HANDLE cancelEvt = nullptr;
    {
        std::lock_guard<std::mutex> lk(selfTestProcMutex_);
        selfTestCancel_ = false;
        if (!selfTestCancelEvt_) selfTestCancelEvt_ = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        else ResetEvent(selfTestCancelEvt_);
        cancelEvt = selfTestCancelEvt_;
    }
    selfTestState_ = 1;
    selfTestThread_ = std::thread([this, cancelEvt] {
        wchar_t exe[MAX_PATH];
        GetModuleFileNameW(nullptr, exe, MAX_PATH);
        std::wstring cmd = L"\"" + std::wstring(exe) + L"\" --selftest";
        const std::wstring log = ExeDir() + L"\\selftest.txt";
        DeleteFileW(log.c_str());   // never report a stale log
        STARTUPINFOW si{ sizeof(si) };
        PROCESS_INFORMATION pi{};
        DWORD code = 1;
        const char* outcome = nullptr;
        if (!CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
            outcome = "Could not start the self-test";
        } else {
            bool alreadyCancelled = false;
            {
                std::lock_guard<std::mutex> lk(selfTestProcMutex_);
                if (selfTestCancel_) alreadyCancelled = true;
                else selfTestProcess_ = pi.hProcess;   // Shutdown() can safely terminate it while stored under mutex
            }
            if (alreadyCancelled) {
                TerminateProcess(pi.hProcess, 1);
                WaitForSingleObject(pi.hProcess, 5000);
                outcome = "Cancelled";
            } else {
                DWORD w = WAIT_FAILED;
                if (cancelEvt) {
                    HANDLE hs[2] = { pi.hProcess, cancelEvt };
                    w = WaitForMultipleObjects(2, hs, FALSE, 180000);
                } else {
                    w = WaitForSingleObject(pi.hProcess, 180000);
                }
                bool cancelled = false;
                {
                    std::lock_guard<std::mutex> lk(selfTestProcMutex_);
                    cancelled = selfTestCancel_;
                    selfTestProcess_ = nullptr;
                }
                if (w == WAIT_OBJECT_0 && !cancelled) {
                    GetExitCodeProcess(pi.hProcess, &code);
                } else if (cancelled || w == WAIT_OBJECT_0 + 1) {
                    TerminateProcess(pi.hProcess, 1);
                    WaitForSingleObject(pi.hProcess, 5000);
                    outcome = "Cancelled";
                } else {
                    TerminateProcess(pi.hProcess, 1);
                    WaitForSingleObject(pi.hProcess, 5000);
                    outcome = "Timed out";
                }
            }
            CloseHandle(pi.hProcess);
            CloseHandle(pi.hThread);
        }
        char t[96];
        if (outcome) {
            std::snprintf(t, sizeof(t), "%s", outcome);
            code = 1;
        } else {
            int checks = 0, fails = 0;
            std::ifstream f(log);
            for (std::string l; std::getline(f, l);) {
                if (l.find("SELFTEST") != std::string::npos) continue;
                const bool isFail = l.find("  FAIL") != std::string::npos || l.find("Begin failed") != std::string::npos ||
                                    l.find("timed out") != std::string::npos || l.find("  failed:") != std::string::npos;
                const size_t okPos = l.rfind("  OK");
                const bool isOk = !isFail && okPos != std::string::npos &&
                                  (okPos + 4 == l.size() || l.compare(okPos + 4, 4, "   [") == 0 || l[okPos + 4] == '\r');
                if (isOk) ++checks;
                else if (isFail) { ++checks; ++fails; }
            }
            std::snprintf(t, sizeof(t), code == 0 ? "Passed (%d checks)" : "%d failed - see selftest.txt", code == 0 ? checks : std::max(1, fails));
        }
        { std::lock_guard<std::mutex> lock(selfTestMutex_); selfTestSummary_ = t; }
        selfTestState_ = code == 0 ? 2 : 3;
    });
}

void App::ScanShaderCache()
{
    cacheBytes_ = 0; cacheFiles_ = 0;
    const std::wstring dirStr = ShaderCache::Directory();
    if (dirStr.empty()) return;
    std::error_code ec;
    const fs::path dir(dirStr);
    for (auto it = fs::directory_iterator(dir, ec); !ec && it != fs::directory_iterator(); it.increment(ec))
        if (it->is_regular_file(ec)) { cacheBytes_ += it->file_size(ec); ++cacheFiles_; }
}

void App::UiSettingsBody(int tab)
{
    const float em = Glass::Em();
    const float right = ImGui::GetContentRegionAvail().x;
    auto rightAlign = [&](float w) { ImGui::SameLine(std::max(em * 10.0f, right - w)); };
    bool dirty = false;

    // ---------------------------------------------------------------- General
    if (tab == 0) {
        Glass::Section("INTERFACE");
        dirty |= Glass::ToggleRow("Tooltips", &Glass::tooltipsEnabled, true, "Explain each control when you hover over it.");
        RowLabel("GPU card style", "Spinning fans, or the chip's compute units drawn as a die lit by GPU load.");
        rightAlign(em * 10);
        {
            static const char* styles[] = { "Fans", "Die" };
            int s = gpuCard_.dieView ? 1 : 0;
            if (Glass::Segmented("cardStyle", &s, styles, 2, em * 10)) { gpuCard_.dieView = s == 1; dirty = true; }
        }
        Glass::Section("DISPLAY MODE");
        {
            static const char* modes[] = { "Windowed", "Borderless", "Exclusive" };
            int m = static_cast<int>(HdrOutput::Display().requested);
            if (Glass::Segmented("displayMode", &m, modes, 3, 0,
                                 "Windowed: resizable desktop window.\n"
                                 "Borderless: fullscreen borderless window with instant Alt-Tab and HDR.\n"
                                 "Exclusive: DXGI fullscreen takeover for lowest display latency.")) {
                HdrOutput::RequestDisplayMode(static_cast<DisplayMode>(std::clamp(m, 0, 2)));
                dirty = true;
            }
            Glass::Secondary("F11: Borderless \xC2\xB7 Alt+Enter: Exclusive");
        }
        Glass::Section("HDR DISPLAY (scRGB FP16)");
        {
            const HdrDisplayInfo& hdrInfo = HdrOutput::Info();
            HdrConfig& hdrCfg = HdrOutput::Config();
            char statusBuf[128];
            if (hdrInfo.hdrActive) {
                std::snprintf(statusBuf, sizeof(statusBuf),
                              "HDR Active \xC2\xB7 scRGB FP16 \xC2\xB7 Max %.0f nits",
                              hdrInfo.maxNits);
                Glass::Capsule(statusBuf, Glass::kGreen, true);
            } else if (hdrCfg.enabled && !hdrInfo.hdrSupported) {
                Glass::Capsule("HDR Armed \xC2\xB7 Press Win+Alt+B to enable Windows HDR", Glass::kOrange);
            } else if (hdrInfo.hdrSupported) {
                std::snprintf(statusBuf, sizeof(statusBuf),
                              "HDR Ready \xC2\xB7 Max %.0f nits",
                              hdrInfo.maxNits);
                Glass::Capsule(statusBuf, Glass::kTeal);
            } else {
                Glass::Capsule("SDR Display \xC2\xB7 Press Win+Alt+B for Windows HDR", IM_COL32(150, 150, 160, 255));
            }
            if (!hdrInfo.monitorName.empty()) {
                ImGui::SameLine();
                Glass::Secondary("%s", hdrInfo.monitorName.c_str());
            }

            if (Glass::ToggleRow("Enable HDR output (scRGB FP16)", &hdrCfg.enabled, true,
                                 hdrInfo.hdrSupported
                                     ? "Switches the swapchain to 16-bit floating-point scRGB with calibrated UI paper white and luminous specular highlights."
                                     : "Arms HDR output (scRGB FP16) and saves your preference so it activates automatically when Windows HDR (Win+Alt+B) is turned on.")) {
                hdrCfg.dirty = true;
                HdrOutput::MarkUserModified();
                dirty = true;
            }

            const bool slidersEnabled = hdrCfg.enabled;
            if (Glass::SliderFloat("Peak brightness (nits)", &hdrCfg.peakNits, 200.0f, 2000.0f, "%.0f nits", false, slidersEnabled)) {
                HdrOutput::MarkUserModified();
                dirty = true;
            }
            Glass::Tip("Maximum display peak luminance targeted by HDR highlight expansion (auto-seeded from monitor capabilities when available).");

            if (Glass::SliderFloat("UI paper white (nits)", &hdrCfg.paperWhiteNits, 80.0f, 400.0f, "%.0f nits", false, slidersEnabled)) {
                HdrOutput::MarkPaperWhiteUserModified();
                dirty = true;
            }
            Glass::Tip("Calibrated white level in nits for UI panels and SDR midtones (auto-synced to Windows SDR brightness until adjusted).");

            if (Glass::SliderFloat("Highlight boost", &hdrCfg.highlightBoost, 1.0f, 2.5f, "%.2fx", false, slidersEnabled)) {
                dirty = true;
            }
            Glass::Tip("Smooth soft-knee boost for bright emissive and specular highlights above 0.78 luminance.");
        }
        Glass::Section("ACCESSIBILITY");
        {
            bool hc = Glass::HighContrast();
            if (Glass::ToggleRow("High-contrast glass", &hc, true,
                                 "Raises panel background opacity, strengthens borders and hairlines, and boosts secondary text and active highlights to WCAG AA contrast.")) {
                Glass::SetHighContrast(hc);
                dirty = true;
            }
            bool rm = Glass::ReducedMotion();
            if (Glass::ToggleRow("Reduced motion", &rm, true,
                                 "Snaps toggle, pill, and overlay transitions immediately without animation lag.")) {
                Glass::SetReducedMotion(rm);
                dirty = true;
            }
        }
        Glass::Section("PANELS");
        if (Glass::ToggleRow("Pin the feature wall", &pinWall_, true, "Feature wall: every CPU instruction-set extension this machine supports, and which ones the current mode uses. Pinning keeps it on screen as a floating card.")) { noWall_ = false; dirty = true; }
        {
            const float bw = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
            if (Glass::Button("Benchmark", false, bw)) OpenSheet(Sheet::Bench);
            Glass::Tip("Runs every supported mode on a fixed scene and ranks them against scalar code (B).");
            ImGui::SameLine();
            if (Glass::Button("Badge gallery", false, bw)) OpenSheet(Sheet::Info, 1);
            Glass::Tip("Gallery of a badge per mode. Click a supported one to engage it.");
            if (Glass::Button("Extensions Lab", false, bw)) OpenSheet(Sheet::Labs, 0);
            Glass::Tip("Extensions Lab: oddball extensions doing the job they were designed for, against portable C++ (L).");
            ImGui::SameLine();
            if (Glass::Button("Low-Precision Lab", false, bw)) OpenSheet(Sheet::Labs, 1);
            Glass::Tip("Tensor-core matrix multiplies from TF32 down to FP4, and how deep each GPU fractal precision can zoom (Q).");
        }

        Glass::Section("KEYBOARD");
        static const char* keys[][2] = {
            { "1-9, 0", "Pick a mode" }, { "A", "Automatic: fastest enabled mode" }, { "Space", "Auto-zoom on / off" },
            { "Mouse wheel / drag", "Zoom / pan the fractal" }, { "T", "Tile heatmap" }, { "B", "Benchmark" },
            { "L", "Extensions Lab" }, { "Q", "Low-Precision Lab" }, { "V", "Visualizer" }, { "N", "Next visualizer scene" },
            { "P / Pause", "Pause the picture (panels keep working)" }, { "S", "Settings" }, { "Ctrl+K", "Command palette" },
            { "H", "Hide / show the whole UI" }, { "F11 / Alt+Enter", "Borderless / Exclusive fullscreen" }, { "Esc", "Close the open sheet" }, { "D", "Demos" },
            { "N (demos)", "Next demo" }, { "R (demos)", "Restart the demo" }, { "Ctrl+Z / Ctrl+Y", "Wind tunnel undo / redo" } };
        if (ImGui::BeginTable("keys", 2, ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_RowBg)) {
            ImGui::TableSetupColumn("k", ImGuiTableColumnFlags_WidthFixed, em * 9);
            ImGui::TableSetupColumn("d", ImGuiTableColumnFlags_WidthStretch);
            for (auto& k : keys) {
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::PushFont(Glass::GetFonts().semibold, 0.0f); ImGui::TextUnformatted(k[0]); ImGui::PopFont();
                ImGui::TableNextColumn(); Glass::Secondary("%s", k[1]);
            }
            ImGui::EndTable();
        }
        ImGui::Dummy(ImVec2(0, em * 0.4f));
        if (Glass::Button("Reset settings to defaults", false, ImGui::GetContentRegionAvail().x)) {
            Glass::tooltipsEnabled = true; Glass::SetHighContrast(false); Glass::SetReducedMotion(false); gpuCard_.dieView = false;
            vsyncInterval_ = 1; fpsCap_ = 0; priority_ = 0; hiResTimer_ = false;
            showCacheHud_ = false;
            ShaderCache::SetDisabledMask(0);
            checkUpdates_ = true; updateChannel_ = 0;
            HdrOutput::ResetToDefaults();
            dirty = true;
        }
        Glass::Tip("Restores the options in this sheet. Window layout and demo settings are kept.");
    }

    // ------------------------------------------------------------ Performance
    if (tab == 1) {
        Glass::Section("DISPLAY");
        RowLabel("VSync interval", "Wait for 1..4 vertical blanks before presenting. Off allows tearing/VRR for lowest latency; 1/2, 1/3, 1/4 divide your monitor's refresh rate.");
        rightAlign(em * 17);
        {
            static const char* vsLabels[] = { "Off", "1x", "1/2", "1/3", "1/4" };
            int vsIdx = std::clamp(vsyncInterval_, 0, 4);
            if (Glass::Segmented("vsync_int", &vsIdx, vsLabels, 5, em * 17)) { vsyncInterval_ = vsIdx; dirty = true; }
        }

        RowLabel("Frame-rate cap", "Target frame rate from 24 Hz up to 1 kHz (1000 Hz). Pick a common preset or enter any manual Hz below.");
        {
            char capBuf[48];
            if (fpsCap_ <= 0) std::snprintf(capBuf, sizeof(capBuf), "Unlimited");
            else if (fpsCap_ == 1000) std::snprintf(capBuf, sizeof(capBuf), "1 kHz (1000 Hz)");
            else std::snprintf(capBuf, sizeof(capBuf), "%d Hz", fpsCap_);
            rightAlign(ImGui::CalcTextSize(capBuf).x + em * 0.4f);
            ImGui::TextUnformatted(capBuf);
        }
        {
            static const struct { const char* label; int hz; } kPresets[12] = {
                { "Unlimited", 0 }, { "24 Hz", 24 }, { "30 Hz", 30 }, { "60 Hz", 60 }, { "120 Hz", 120 }, { "144 Hz", 144 },
                { "165 Hz", 165 }, { "240 Hz", 240 }, { "360 Hz", 360 }, { "480 Hz", 480 }, { "500 Hz", 500 }, { "1 kHz", 1000 }
            };
            const float gap = ImGui::GetStyle().ItemSpacing.x;
            const float bw = (ImGui::GetContentRegionAvail().x - gap * 5.0f) / 6.0f;
            for (int i = 0; i < 12; ++i) {
                if (i % 6 != 0) ImGui::SameLine();
                const bool active = (fpsCap_ == kPresets[i].hz);
                ImGui::PushID(i);
                if (Glass::Button(kPresets[i].label, active, bw)) { fpsCap_ = kPresets[i].hz; dirty = true; }
                ImGui::PopID();
            }
        }
        {
            int manualHz = (fpsCap_ > 0) ? std::clamp(fpsCap_, 24, 1000) : 240;
            const float inputW = em * 6.5f;
            const float gap = ImGui::GetStyle().ItemSpacing.x;
            const float sliderW = std::max(em * 8.0f, ImGui::GetContentRegionAvail().x - inputW - gap);
            ImGui::SetNextItemWidth(sliderW);
            if (ImGui::SliderInt("##fps_manual_slider", &manualHz, 24, 1000, "Manual: %d Hz")) {
                fpsCap_ = std::clamp(manualHz, 24, 1000);
                dirty = true;
            }
            Glass::Tip("Drag or type any manual frame-rate limit between 24 Hz and 1000 Hz (1 kHz).");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(inputW);
            if (ImGui::InputInt("##fps_manual_input", &manualHz, 0, 0)) {
                fpsCap_ = std::clamp(manualHz, 24, 1000);
                dirty = true;
            }
        }

        Glass::Section("SCHEDULING");
        RowLabel("Process priority", "How Windows schedules this app against everything else. Higher can steady benchmark runs, "
                                     "at the expense of other programs while it's busy.");
        rightAlign(em * 17);
        {
            static const char* pr[] = { "Normal", "Above", "High" };
            dirty |= Glass::Segmented("prio", &priority_, pr, 3, em * 17);
        }
        dirty |= Glass::ToggleRow("1 ms timer resolution", &hiResTimer_, true,
                                  "Asks Windows for 1 ms timer ticks (timeBeginPeriod) so sleeps and the frame-rate cap are more precise. "
                                  "Costs a little battery life on laptops.");

        Glass::Section("SHADER CACHE");
        {
            bool cacheOn = ShaderCache::Enabled();
            if (Glass::ToggleRow("Enable shader disk cache", &cacheOn, !ShaderCache::ForcedOff(),
                                 ShaderCache::ForcedOff() ? "Disabled for this session by --nocache." :
                                 "Master switch for reading and writing compiled shaders on disk. Turning off bypasses the cache without deleting stored files.")) {
                ShaderCache::SetEnabled(cacheOn);
                dirty = true;
            }

            struct CacheBackendBtn { const char* kind; const char* label; };
            static constexpr CacheBackendBtn kBackends[6] = {
                { "d3d", "D3D" }, { "vk", "Vulkan" }, { "gl", "OpenGL" },
                { "cl", "OpenCL" }, { "cuda", "CUDA" }, { "hip", "HIP" }
            };
            const float sp = ImGui::GetStyle().ItemSpacing.x;
            const float availW = ImGui::GetContentRegionAvail().x;
            const float kbw = std::floor((availW - sp * 5.0f) / 6.0f);
            ImGui::BeginDisabled(!cacheOn);
            for (int i = 0; i < 6; ++i) {
                if (i > 0) ImGui::SameLine();
                const bool kindOn = ShaderCache::KindEnabled(kBackends[i].kind);
                char btnId[32];
                std::snprintf(btnId, sizeof(btnId), "%s##sc_%s", kBackends[i].label, kBackends[i].kind);
                if (Glass::Button(btnId, cacheOn && kindOn, kbw, Glass::kBlue) && cacheOn) {
                    ShaderCache::SetKindEnabled(kBackends[i].kind, !kindOn);
                    dirty = true;
                }
                char tipBuf[96];
                std::snprintf(tipBuf, sizeof(tipBuf), "%s disk cache: %s. Click to %s.",
                              kBackends[i].label, !cacheOn ? "disabled by master switch" : (kindOn ? "enabled" : "bypassed"),
                              kindOn ? "bypass" : "enable");
                Glass::Tip(tipBuf);
            }
            ImGui::EndDisabled();

            const ShaderCache::Stats gs = ShaderCache::GlobalStats();
            const uint64_t lookups = gs.hits + gs.misses;
            const float hitFrac = lookups ? float(double(gs.hits) / double(lookups)) : 0.0f;
            char rateStr[16];
            if (lookups) std::snprintf(rateStr, sizeof(rateStr), "%.0f%%", hitFrac * 100.0f);
            else std::snprintf(rateStr, sizeof(rateStr), "--");

            ImGui::Dummy(ImVec2(0, em * 0.15f));
            ImGui::Text("Hits: %llu  \xC2\xB7  Misses: %llu  \xC2\xB7  Hit rate: %s  \xC2\xB7  Stores: %llu  \xC2\xB7  Bypassed: %llu",
                        (unsigned long long)gs.hits, (unsigned long long)gs.misses, rateStr,
                        (unsigned long long)gs.stores, (unsigned long long)gs.bypassed);
            {
                const ImVec2 p = ImGui::GetCursorScreenPos();
                const float w = availW, h = em * 0.45f;
                ImDrawList* dl = ImGui::GetWindowDrawList();
                dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h), IM_COL32(255, 255, 255, 25), h);
                if (lookups > 0 && hitFrac > 0.0f) {
                    const ImU32 barCol = hitFrac >= 0.70f ? Glass::kGreen : (hitFrac >= 0.30f ? Glass::kYellow : Glass::kRed);
                    dl->AddRectFilled(p, ImVec2(p.x + std::max(h, w * hitFrac), p.y + h), barCol, h);
                }
                ImGui::Dummy(ImVec2(w, h + em * 0.25f));
            }

            std::string breakdown;
            for (int i = 0; i < 6; ++i) {
                const ShaderCache::Stats ks = ShaderCache::KindStats(kBackends[i].kind);
                const uint64_t kl = ks.hits + ks.misses;
                if (kl == 0 && ks.bypassed == 0 && ks.stores == 0) continue;
                if (!breakdown.empty()) breakdown += "  \xC2\xB7  ";
                char seg[64];
                if (kl > 0 && ks.bypassed > 0)
                    std::snprintf(seg, sizeof(seg), "%s %lluH/%lluM (%.0f%%, %lluB)", kBackends[i].label,
                                  (unsigned long long)ks.hits, (unsigned long long)ks.misses, 100.0 * ks.hits / double(kl), (unsigned long long)ks.bypassed);
                else if (kl > 0)
                    std::snprintf(seg, sizeof(seg), "%s %lluH/%lluM (%.0f%%)", kBackends[i].label,
                                  (unsigned long long)ks.hits, (unsigned long long)ks.misses, 100.0 * ks.hits / double(kl));
                else if (ks.bypassed > 0)
                    std::snprintf(seg, sizeof(seg), "%s %lluB", kBackends[i].label, (unsigned long long)ks.bypassed);
                else
                    std::snprintf(seg, sizeof(seg), "%s %lluS", kBackends[i].label, (unsigned long long)ks.stores);
                breakdown += seg;
            }
            if (!breakdown.empty()) {
                ImGui::PushTextWrapPos(0);
                Glass::Secondary("%s", breakdown.c_str());
                ImGui::PopTextWrapPos();
            }

            dirty |= Glass::ToggleRow("Show cache hits/misses in HUD", &showCacheHud_, true,
                                      "Show a compact shader cache hit/miss chip in the bottom-right HUD strip.");

            if (cacheScanT_ <= 0) { ScanShaderCache(); cacheScanT_ = 2.0f; }
            cacheScanT_ -= ImGui::GetIO().DeltaTime;
            Glass::Secondary("%d compiled shaders, %s, in %s.", cacheFiles_, Bytes(cacheBytes_).c_str(),
                             AppPaths::Portable() ? "SimdShowcaseData\\shadercache" : "%LOCALAPPDATA%\\SimdShowcase\\shadercache");
            const float bw3 = std::floor((availW - sp * 2.0f) / 3.0f);
            const std::wstring cacheDir = ShaderCache::Directory();
            if (Glass::Button("Open folder", false, bw3) && !cacheDir.empty()) OpenPath(cacheDir);
            Glass::Tip("Show the cached shaders in Explorer.");
            ImGui::SameLine();
            if (Glass::Button("Clear cache", false, bw3) && !cacheDir.empty()) {
                std::error_code ec;
                const fs::path dir(cacheDir);
                for (auto it = fs::directory_iterator(dir, ec); !ec && it != fs::directory_iterator(); it.increment(ec))
                    if (it->is_regular_file(ec)) fs::remove(it->path(), ec);
                cacheScanT_ = 0;
            }
            Glass::Tip("Delete the cached shaders. The next launch compiles everything again (a few seconds), then caches it.");
            ImGui::SameLine();
            if (Glass::Button("Reset counters", false, bw3)) ShaderCache::ResetStats();
            Glass::Tip("Reset the session hit, miss, store, and bypass counters to zero.");
        }

        Glass::Section("DIAGNOSTICS");
        {
            const int st = selfTestState_;
            if (st == 1) Glass::Capsule("Self-test running...", Glass::kYellow);
            else if (Glass::Button("Run self-test", true, em * 10)) SelfTestStart();
            Glass::Tip("Runs every CPU and GPU kernel on a test scene in a background process and checks the results against "
                       "reference images (the same check CI runs on every build).");
            if (st >= 2) {
                ImGui::SameLine();
                std::lock_guard<std::mutex> lock(selfTestMutex_);
                Glass::Capsule(selfTestSummary_.c_str(), st == 2 ? Glass::kGreen : Glass::kRed);
                ImGui::SameLine();
                if (Glass::Button("Log", false, em * 4)) OpenPath(ExeDir() + L"\\selftest.txt");
            }
        }
    }

    // ---------------------------------------------------------------- Updates
    if (tab == 2) {
        const Updater::Status us = Updater::GetStatus();
        Glass::Section("THIS BUILD");
        ImGui::Text("Version %s", SIMD_SHOWCASE_VERSION);
        ImGui::SameLine();
        Glass::Secondary("commit %s", SIMD_SHOWCASE_GIT_HASH);

        Glass::Section("CHANNEL");
        {
            static const char* ch[] = { "Stable releases", "Nightly (main)" };
            if (Glass::Segmented("channel", &updateChannel_, ch, 2)) dirty = true;
            Glass::Tip("Stable follows tagged releases. Nightly follows the automatic build of every change on main: newest features, least tested.");
        }
        dirty |= Glass::ToggleRow("Check for updates at start-up", &checkUpdates_, true,
                                  "One request to GitHub when the app starts. Nothing is downloaded until you choose to install.");

        Glass::Section("STATUS");
        const bool busy = us.state == Updater::State::Checking || us.state == Updater::State::Downloading || us.state == Updater::State::Installing;
        switch (us.state) {
        case Updater::State::Idle:        Glass::Secondary("Not checked yet."); break;
        case Updater::State::Checking:    Glass::Capsule("Checking GitHub...", Glass::kYellow); break;
        case Updater::State::UpToDate:    Glass::Capsule("You're up to date", Glass::kGreen); break;
        case Updater::State::Available: {
            char t[96]; std::snprintf(t, sizeof(t), "Update available: %s", us.latest.tag == "latest" ? ("nightly " + us.latest.commit).c_str() : us.latest.tag.c_str());
            Glass::Capsule(t, Glass::kBlue, true);
            break;
        }
        case Updater::State::Downloading: Glass::Capsule("Downloading...", Glass::kYellow); break;
        case Updater::State::Ready: {
            const bool isNightly = updateChannel_ != 0 || us.latest.tag == "latest";
            if (!us.latest.verified)
                Glass::Capsule("Downloaded (not verified)", Glass::kOrange, true);
            else if (isNightly)
                Glass::Capsule("Unsigned nightly (SHA-256 only)", Glass::kOrange, true);
            else
                Glass::Capsule("Downloaded and SHA-256 verified", Glass::kGreen, true);
            break;
        }
        case Updater::State::Installing:  Glass::Capsule("Installing...", Glass::kYellow); break;
        case Updater::State::Error:       Glass::Capsule("Update failed", Glass::kRed, true); break;
        }
        {   // Signature: known once the download has been checked (Ready), or when it failed (Error); before that, say what applies.
            const bool nightly = updateChannel_ != 0 || us.latest.tag == "latest";
            using SS = Updater::SignatureStatus;
            const SS ss = us.latest.signatureStatus;
            if (us.state == Updater::State::Ready || (us.state == Updater::State::Error && ss == SS::Invalid)) {
                if (ss == SS::Verified)         Glass::Capsule("Signed by the maintainer (ECDSA P-256)", Glass::kGreen, true);
                else if (ss == SS::Invalid)     Glass::Capsule("Signature invalid", Glass::kRed, true);
                else if (nightly)               Glass::Secondary("Nightly builds are unsigned; verified by SHA-256 digest only.");
                else                            Glass::Capsule("Unsigned release (refused)", Glass::kRed, true);
            } else if (us.state == Updater::State::Available) {
                if (nightly) Glass::Secondary("Nightly builds are not signed; the download is checked against its SHA-256 digest only.");
                else Glass::Secondary("Stable releases require a v2 maintainer signature (binding tag, asset and SHA-256) plus in-process ZIP validation before install.");
            }
        }
        if (!us.message.empty() && us.state != Updater::State::UpToDate) { ImGui::PushTextWrapPos(0); Glass::Secondary("%s", us.message.c_str()); ImGui::PopTextWrapPos(); }
        if (!us.lastChecked.empty()) Glass::Secondary("Last checked %s via %s", us.lastChecked.c_str(), Updater::AuthSource().c_str());

        if (us.state == Updater::State::Downloading) {
            const ImVec2 p = ImGui::GetCursorScreenPos();
            const float w = ImGui::GetContentRegionAvail().x, h = em * 0.45f;
            ImDrawList* dl = ImGui::GetWindowDrawList();
            dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h), IM_COL32(255, 255, 255, 25), h);
            dl->AddRectFilled(p, ImVec2(p.x + std::max(h, w * us.progress), p.y + h), Glass::kBlue, h);
            ImGui::Dummy(ImVec2(w, h + em * 0.3f));
        }
        if (us.state == Updater::State::Available || us.state == Updater::State::Ready) {
            if (us.latest.assetSize) Glass::Secondary("%s  \xC2\xB7  %s  \xC2\xB7  published %s", us.latest.assetName.c_str(),
                                                      Bytes(us.latest.assetSize).c_str(), us.latest.publishedAt.substr(0, 10).c_str());
            if (!us.latest.notes.empty()) {
                ImGui::BeginChild("notes", ImVec2(0, em * 9), ImGuiChildFlags_Borders);
                ImGui::PushTextWrapPos(0);
                ImGui::TextUnformatted(us.latest.notes.c_str());
                ImGui::PopTextWrapPos();
                ImGui::EndChild();
            }
        }
        ImGui::Dummy(ImVec2(0, em * 0.2f));
        const float bw = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
        if (!busy && us.state != Updater::State::Ready && Glass::Button("Check now", us.state != Updater::State::Available, bw))
            Updater::CheckAsync(updateChannel_ ? Updater::Channel::Nightly : Updater::Channel::Stable);
        if (us.state == Updater::State::Available) {
            ImGui::SameLine();
            if (Glass::Button("Download update", true, bw)) Updater::DownloadAsync();
            Glass::Tip("Downloads the release zip, checks its size and SHA-256 digest, and unpacks it next to the app. Nothing is replaced until you restart.");
        }
        if (us.state == Updater::State::Ready) {
            ImGui::SameLine();
            if (Glass::Button("Restart and update", true, bw, Glass::kGreen)) restartForUpdate_ = true;
            Glass::Tip("Swaps the new files in (the old ones are kept as .old until the next launch) and restarts the app.");
        }

        Glass::Section("GITHUB ACCESS");
        ImGui::PushTextWrapPos(0);
        Glass::Secondary("Public releases need no login. A token only helps if GitHub rate-limits your connection, or for a private fork: "
                         "the app falls back to the GitHub CLI (gh) if it's signed in, then to a token pasted here, stored encrypted for your Windows account only.");
        ImGui::PopTextWrapPos();
        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - em * 8.8f - ImGui::GetStyle().ItemSpacing.x * 2);
        ImGui::InputTextWithHint("##token", Updater::HasToken() ? "token saved (paste to replace)" : "paste a token (optional)",
                                 tokenBuf_, sizeof(tokenBuf_), ImGuiInputTextFlags_Password);
        ImGui::SameLine();
        if (Glass::Button("Save", false, em * 4.4f) && tokenBuf_[0]) { Updater::SetToken(tokenBuf_); SecureZeroMemory(tokenBuf_, sizeof(tokenBuf_)); }
        ImGui::SameLine();
        if (Glass::Button("Clear", false, em * 4.4f)) { Updater::SetToken(""); SecureZeroMemory(tokenBuf_, sizeof(tokenBuf_)); }
        Glass::Tip("Forget the saved token.");
    }

    if (dirty) { ImGui::MarkIniSettingsDirty(); ApplyPerfSettings(); }
}

// About, credits and diagnostics: a tab of the Info sheet.
void App::UiAboutBody()
{
    ImGui::PushTextWrapPos(0);
    const float logoPx = Glass::Em() * 4.6f;
    const ImVec2 logoPos = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(logoPx, logoPx));
    DrawAppLogo(ImGui::GetWindowDrawList(), ImVec2(logoPos.x + logoPx * 0.5f, logoPos.y + logoPx * 0.5f), logoPx,
                (float)ImGui::GetTime() + 0.001f, AppLogoDetailForPixels(logoPx));
    ImGui::SameLine();
    ImGui::BeginGroup();
    ImGui::PushFont(Glass::GetFonts().black, ImGui::GetStyle().FontSizeBase * 1.9f);
    ImGui::TextUnformatted("SIMD Showcase");
    ImGui::PopFont();
    Glass::Capsule("v" SIMD_SHOWCASE_VERSION, Glass::kBlue, true); ImGui::SameLine();
    Glass::Capsule(SIMD_SHOWCASE_GIT_HASH, IM_COL32(200, 200, 210, 255)); ImGui::SameLine();
    Glass::Capsule("Built " __DATE__, IM_COL32(200, 200, 210, 255));
    ImGui::EndGroup();
    Glass::Secondary("14 x86 SIMD paths (MMX to AVX10.2), nine GPU APIs, tensor cores down to FP4, 30 extension microbenchmarks, and an audio-reactive visualizer - all in one exe.");

    Glass::Section("THIS MACHINE");
    {
        const std::string info = SystemInfoText();
        ImGui::PushTextWrapPos(0);
        Glass::Secondary("%s", info.c_str());
        ImGui::PopTextWrapPos();
        const float bw = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
        if (Glass::Button("Copy system info", false, bw)) ImGui::SetClipboardText(info.c_str());
        Glass::Tip("Copies the build, OS, CPU, GPU, supported modes and release-signing key info, for bug reports.");
        ImGui::SameLine();
        if (Glass::Button("Project on GitHub", false, bw)) ShellExecuteA(nullptr, "open", kRepoUrl, nullptr, nullptr, SW_SHOWNORMAL);
    }

    Glass::Section("DATA");
    {
        static const std::string cfg = [] { const std::wstring& w = AppPaths::ConfigDir(); auto u = fs::path(w).u8string(); return std::string(u.begin(), u.end()); }();
        static const std::string loc = [] { const std::wstring& w = AppPaths::DataRoot(); auto u = fs::path(w).u8string(); return std::string(u.begin(), u.end()); }();
        if (AppPaths::Portable())
            Glass::Secondary("Portable mode: everything (settings, shader cache, updater files, results) is kept in %s. Nothing is written to AppData or the registry.", loc.c_str());
        else
            Glass::Secondary("Installed mode. Settings: %s. Shader cache and updater files: %s.", cfg.c_str(), loc.c_str());
        const float bw2 = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
        if (Glass::Button("Open data folder", false, bw2)) OpenPath(AppPaths::DataRoot());
        Glass::Tip("Open the folder holding the shader cache and updater files in Explorer.");
        ImGui::SameLine();
        if (Glass::Button("Open settings folder", false, bw2)) OpenPath(AppPaths::ConfigDir());
        Glass::Tip("Open the folder holding the saved window layout and settings in Explorer.");
    }

    Glass::Section("CREDITS");
    Credit("Made by", "3nz0fred, with AI pair programming (Claude & Gemini). Open source under the MIT licence.");
    Credit("Dear ImGui", "Omar Cornut and contributors - the immediate-mode UI under the glass (MIT licence)");
    Credit("Microsoft", "Direct3D 9-12, DXGI, the HLSL compiler, WIC, WASAPI, WinHTTP, Windows CNG (ECDSA P-256 / SHA-256); Segoe UI, Arial Black and Impact fonts");
    Credit("Khronos Group", "Vulkan (hand-assembled SPIR-V, device-local + GPU timestamps), OpenGL and OpenCL");
    Credit("NVIDIA", "CUDA driver API and hand-written PTX (FP64 down to FP4 & tensor-core MMA), JIT-compiled with no toolkit needed");
    Credit("AMD", "HIP runtime and hipRTC; 3DNow!, SSE4a, XOP and FMA4, remembered fondly");
    Credit("Intel", "MMX through AVX10.2 and AMX (with Windows XFD opt-in); the Software Development Emulator for testing what this CPU lacks");
    Credit("Fractal maths", "Benoit Mandelbrot and Gaston Julia; the Mandelbulb (Daniel White, Paul Nylander); "
                            "the Buddhabrot / Nebulabrot (Melinda Green); fractal flames (Scott Draves)");
    Credit("Inspiration", "Winamp's visualizer plug-ins, and every CPU box-art badge of the 1990s");

    Glass::Section("LICENCES");
    ImGui::PushTextWrapPos(0);
    Glass::Secondary("Dear ImGui is MIT-licensed: Copyright (c) 2014-2026 Omar Cornut. Windows, DirectX and Segoe are trademarks of "
                     "Microsoft; CUDA and GeForce of NVIDIA; Ryzen, Radeon and 3DNow! of AMD; Intel, Core and AVX-512 of Intel; "
                     "Vulkan, OpenGL and OpenCL of the Khronos Group and Apple. The badges are original artwork in era-inspired styles; no vendor logos are reproduced.");
    ImGui::PopTextWrapPos();
    ImGui::PopTextWrapPos();
}
