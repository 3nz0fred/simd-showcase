// All of the app's panels, drawn with the Glass widget set.
#include "app.h"
#include "shader_cache.h"
#include "sys_hw_info.h"

#include <windows.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>

#include "app_paths.h"
#include "bench_profile.h"
#include "glass_ui.h"
#include "updater.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "version.h"
#include "ui_common.h"

using UiCommon::IconSquare;
using UiCommon::TierGlyph;
using Microsoft::WRL::ComPtr;

namespace {

struct DisplayHdrInfo {
    bool available = false;
    bool hasOutput6 = false;
    std::string outputName;
    int width = 0;
    int height = 0;
    int bitsPerColor = 0;
    std::string colorSpace;
    bool isHdr = false;
    float minLuminance = 0.0f;
    float maxLuminance = 0.0f;
    float maxFullFrameLuminance = 0.0f;
};

std::string WideToUtf8(const wchar_t* ws)
{
    if (!ws || !ws[0]) return {};
    const int needed = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
    if (needed <= 1) return {};
    std::string out((size_t)needed, '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws, -1, out.data(), needed, nullptr, nullptr);
    while (!out.empty() && out.back() == '\0') out.pop_back();
    return out;
}

std::string FormatDxgiColorSpace(DXGI_COLOR_SPACE_TYPE cs, bool& outIsHdr)
{
    outIsHdr = false;
    switch (cs) {
    case DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020:
        outIsHdr = true;
        return "HDR10 / PQ (BT.2020)";
    case DXGI_COLOR_SPACE_RGB_STUDIO_G2084_NONE_P2020:
        outIsHdr = true;
        return "HDR10 / PQ (Studio BT.2020)";
    case DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709:
        outIsHdr = true;
        return "HDR / scRGB (FP16)";
    case DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709:
        return "SDR / sRGB";
    case DXGI_COLOR_SPACE_RGB_STUDIO_G22_NONE_P709:
        return "SDR / sRGB (Studio)";
    case DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P2020:
        return "SDR / BT.2020";
    default:
        return "DXGI ColorSpace #" + std::to_string((int)cs);
    }
}

void QueryAdapterPrimaryOutput(IDXGIAdapter* adapter, DisplayHdrInfo& best, bool& bestAttached, bool& bestPrimaryOrigin)
{
    if (!adapter) return;
    for (UINT i = 0; ; ++i) {
        ComPtr<IDXGIOutput> output;
        if (adapter->EnumOutputs(i, &output) == DXGI_ERROR_NOT_FOUND) break;
        if (!output) continue;

        DisplayHdrInfo cand;
        bool attached = false;
        bool primaryOrigin = false;

        ComPtr<IDXGIOutput6> output6;
        if (SUCCEEDED(output.As(&output6)) && output6) {
            DXGI_OUTPUT_DESC1 d1{};
            if (SUCCEEDED(output6->GetDesc1(&d1))) {
                cand.available = true;
                cand.hasOutput6 = true;
                cand.outputName = WideToUtf8(d1.DeviceName);
                cand.width = (int)(d1.DesktopCoordinates.right - d1.DesktopCoordinates.left);
                cand.height = (int)(d1.DesktopCoordinates.bottom - d1.DesktopCoordinates.top);
                cand.bitsPerColor = (int)d1.BitsPerColor;
                cand.colorSpace = FormatDxgiColorSpace(d1.ColorSpace, cand.isHdr);
                cand.minLuminance = d1.MinLuminance;
                cand.maxLuminance = d1.MaxLuminance;
                cand.maxFullFrameLuminance = d1.MaxFullFrameLuminance;
                attached = d1.AttachedToDesktop != FALSE;
                primaryOrigin = attached && d1.DesktopCoordinates.left == 0 && d1.DesktopCoordinates.top == 0;
            }
        }
        if (!cand.available) {
            DXGI_OUTPUT_DESC d{};
            if (SUCCEEDED(output->GetDesc(&d))) {
                cand.available = true;
                cand.hasOutput6 = false;
                cand.outputName = WideToUtf8(d.DeviceName);
                cand.width = (int)(d.DesktopCoordinates.right - d.DesktopCoordinates.left);
                cand.height = (int)(d.DesktopCoordinates.bottom - d.DesktopCoordinates.top);
                cand.colorSpace = "SDR / sRGB (DXGI < 1.6)";
                attached = d.AttachedToDesktop != FALSE;
                primaryOrigin = attached && d.DesktopCoordinates.left == 0 && d.DesktopCoordinates.top == 0;
            }
        }
        if (!cand.available) continue;

        if (primaryOrigin) {
            best = std::move(cand);
            bestAttached = true;
            bestPrimaryOrigin = true;
            return;
        }
        if (!best.available || (attached && !bestAttached)) {
            best = std::move(cand);
            bestAttached = attached;
        }
    }
}

DisplayHdrInfo QueryDisplayHdrInfo(ID3D11Device* dev)
{
    DisplayHdrInfo best;
    bool bestAttached = false;
    bool bestPrimaryOrigin = false;

    if (dev) {
        ComPtr<IDXGIDevice> dxgiDev;
        if (SUCCEEDED(dev->QueryInterface(IID_PPV_ARGS(&dxgiDev))) && dxgiDev) {
            ComPtr<IDXGIAdapter> adapter;
            if (SUCCEEDED(dxgiDev->GetAdapter(&adapter)) && adapter) {
                QueryAdapterPrimaryOutput(adapter.Get(), best, bestAttached, bestPrimaryOrigin);
                if (bestPrimaryOrigin) return best;
            }
        }
    }

    // Hybrid GPU / render-only fallback: inspect all adapters so the primary desktop display is still reported.
    ComPtr<IDXGIFactory1> factory;
    if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) && factory) {
        for (UINT a = 0; ; ++a) {
            ComPtr<IDXGIAdapter1> ad;
            if (factory->EnumAdapters1(a, &ad) == DXGI_ERROR_NOT_FOUND) break;
            QueryAdapterPrimaryOutput(ad.Get(), best, bestAttached, bestPrimaryOrigin);
            if (bestPrimaryOrigin) break;
        }
    }
    return best;
}

std::string FormatNits(float nits)
{
    char buf[32];
    if (nits <= 0.0f) return "0 nits";
    if (nits < 1.0f) std::snprintf(buf, sizeof(buf), "%.3f nits", nits);
    else if (nits < 10.0f) std::snprintf(buf, sizeof(buf), "%.1f nits", nits);
    else std::snprintf(buf, sizeof(buf), "%.0f nits", nits);
    return buf;
}

} // namespace

// ---------------------------------------------------------------------------
// Hardware cards (CPU + GPU side by side, tilting toward the mouse)
// ---------------------------------------------------------------------------
void App::DrawHardwareCards(float width, bool reflection)
{
    const float em = Glass::Em();
    const float gap = em * 0.6f;
    const float colW = (width - gap) * 0.5f;
    const float s = colW / (kBadgeW * 1.06f);
    const float h = kBadgeH * s * (reflection ? 1.55f : 1.12f);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    for (int i = 0; i < 2; ++i) {
        if (i) ImGui::SameLine(0, gap);
        const ImVec2 p = ImGui::GetCursorScreenPos();
        ImGui::PushID(i + 1000);
        ImGui::InvisibleButton("hw", ImVec2(colW, h));
        const bool hov = ImGui::IsItemHovered();
        ImGui::PopID();
        const ImVec2 c(p.x + colW * 0.5f, p.y + kBadgeH * s * 0.55f);
        BadgeFx fx;
        if (hov) {
            const ImVec2 m = ImGui::GetIO().MousePos;
            fx.yaw = std::clamp((m.x - c.x) / (colW * 0.5f), -1.0f, 1.0f) * 0.42f;
            fx.pitch = std::clamp((m.y - c.y) / (kBadgeH * s), -1.0f, 1.0f) * -0.35f;
            fx.holo = 1; fx.sparkle = 1; fx.glow = 1;
        } else {
            fx.yaw = 0.05f * std::sin(time_ * 0.6f + i * 2.0f);
            fx.holo = 0.25f; fx.glow = i == 0 ? 0.2f + 0.6f * (!IsGpuTier(shownTier_)) : 0.2f + 0.6f * gpuCard_.activity;
        }
        fx.reflection = reflection;
        const float shine = hov ? std::fmod(time_ * 0.8f, 1.4f) : -1;
        if (i == 0) DrawCpuCard(dl, cpuCard_, c, s, 1.0f, shine, time_, fx);
        else DrawGpuCard(dl, gpuCard_, c, s, caps_.Has(GpuApi::D3D11) ? 1.0f : 0.4f, shine, time_, fx);
        bool onPill = false;
        if (i == 1) {   // "Fans | Die" switch, in screen space on the card's top-right corner
            const float pw = em * 1.9f, ph = Glass::Hit(em * 1.2f);
            const ImVec2 pr1(c.x + kBadgeW * s * 0.5f - em * 0.6f, c.y - kBadgeH * s * 0.5f + ph * 0.5f);
            const ImVec2 pr0(pr1.x - pw * 2, pr1.y - ph);
            const ImVec2 mp = ImGui::GetIO().MousePos;
            onPill = hov && mp.x >= pr0.x && mp.x < pr1.x && mp.y >= pr0.y && mp.y < pr1.y;
            if (onPill) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                if (ImGui::IsMouseClicked(0)) { gpuCard_.dieView = mp.x >= pr0.x + pw; ImGui::MarkIniSettingsDirty(); }
            }
            const float pa = hov ? 1.0f : 0.7f;
            dl->AddRectFilled(pr0, pr1, IM_COL32(8, 10, 16, (int)(190 * pa)), ph * 0.5f);
            dl->AddRect(pr0, pr1, IM_COL32(255, 255, 255, (int)(60 * pa)), ph * 0.5f);
            const ImU32 acc = VendorAccent(gpuCard_.vendor);
            for (int k = 0; k < 2; ++k) {
                const bool sel = (k == 1) == gpuCard_.dieView;
                const ImVec2 q0(pr0.x + k * pw + 2, pr0.y + 2), q1(pr0.x + (k + 1) * pw - 2, pr1.y - 2);
                if (sel) dl->AddRectFilled(q0, q1, Glass::Alpha(acc, 0.85f * pa), (ph - 4) * 0.5f);
                const char* lab = k ? "Die" : "Fans";
                const ImVec2 ts = ImGui::CalcTextSize(lab);
                const float fs = em * 0.74f, k2 = fs / ImGui::GetFontSize();
                dl->AddText(nullptr, fs, ImVec2((q0.x + q1.x - ts.x * k2) * 0.5f, (q0.y + q1.y - ts.y * k2) * 0.5f),
                            sel ? IM_COL32(10, 12, 16, 255) : IM_COL32(255, 255, 255, (int)(170 * pa)), lab);
            }
        }
        if (hov && Glass::TipBegin()) {
            if (onPill) ImGui::Text("GPU card style: spinning fans, or the chip's %s as a die lit by GPU load.",
                                    gpuCard_.unitName.empty() ? "compute units" : gpuCard_.unitName.c_str());
            else if (i == 0) ImGui::Text("%s\n%d cores, %d threads, %d L3 domains%s\nEach core shows its hardware threads, lit by live per-thread load. Hatched = SMT switched off, dim = excluded by the core selector%s.",
                                         cpu_.brand.c_str(), cpu_.physicalCores, (int)cpu_.logical.size(), cpu_.l3Groups,
                                         cpu_.hybrid ? ", hybrid P+E" : "", cpu_.hybrid ? ", small cores = E" : "");
            else ImGui::Text("%s %s\n%s\n%s",
                             gpuCard_.vendor.c_str(), gpuCard_.model.c_str(), gpuCard_.apis.c_str(),
                             gpuCard_.dieView ? "Compute units light with live GPU utilisation (more while a GPU mode runs)."
                                              : "Fans spin up and the compute grid lights while a GPU mode runs.");
            Glass::TipEnd();
        }
    }
    if (sheet_ == Sheet::Info && infoTab_ == 2) {
        DrawDisplayHdrSection();
    }
}

std::string App::DisplayHdrSummary() const
{
    const DisplayHdrInfo info = QueryDisplayHdrInfo(dev_);
    if (!info.available) return "Display: unavailable";
    char buf[256];
    if (info.hasOutput6) {
        std::snprintf(buf, sizeof(buf), "%s, %dx%d, %d-bit, %s, %s - %s (full-frame %s)",
                      info.outputName.empty() ? "Primary display" : info.outputName.c_str(),
                      info.width, info.height, info.bitsPerColor, info.colorSpace.c_str(),
                      FormatNits(info.minLuminance).c_str(), FormatNits(info.maxLuminance).c_str(),
                      FormatNits(info.maxFullFrameLuminance).c_str());
    } else {
        std::snprintf(buf, sizeof(buf), "%s, %dx%d, %s",
                      info.outputName.empty() ? "Primary display" : info.outputName.c_str(),
                      info.width, info.height, info.colorSpace.c_str());
    }
    return buf;
}

void App::DrawDisplayHdrSection()
{
    const auto& gpus = GetSystemGpuAdapters();
    if (!gpus.empty()) {
        ImGui::Dummy(ImVec2(0, Glass::Em() * 1.1f));
        Glass::Secondary("GRAPHICS ADAPTERS (dGPU / iGPU)");
        if (ImGui::BeginTable("##gpuadapters", 4, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg)) {
            ImGui::TableSetupColumn("Adapter", ImGuiTableColumnFlags_WidthStretch, 2.2f);
            ImGui::TableSetupColumn("Type", ImGuiTableColumnFlags_WidthFixed, Glass::Em() * 6.4f);
            ImGui::TableSetupColumn("Compute", ImGuiTableColumnFlags_WidthFixed, Glass::Em() * 8.5f);
            ImGui::TableSetupColumn("Memory", ImGuiTableColumnFlags_WidthFixed, Glass::Em() * 8.8f);
            ImGui::TableHeadersRow();
            for (const auto& g : gpus) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                if (g.isActive) ImGui::Text("%s  [Active]", g.name.c_str());
                else ImGui::TextUnformatted(g.name.c_str());

                ImGui::TableSetColumnIndex(1);
                if (g.isIntegrated) ImGui::TextColored(ImVec4(0.35f, 0.90f, 0.85f, 1.0f), "iGPU (UMA)");
                else ImGui::TextColored(ImVec4(0.55f, 0.82f, 1.0f, 1.0f), "Discrete");

                ImGui::TableSetColumnIndex(2);
                ImGui::Text("%d %s · %s", g.units.units, g.units.unitName,
                            (g.units.archName && *g.units.archName) ? g.units.archName : g.vendor.c_str());

                ImGui::TableSetColumnIndex(3);
                if (g.isIntegrated) {
                    ImGui::Text("%.1f GB Shared", static_cast<double>(g.sharedSysMemMB) / 1024.0);
                } else if (g.dedicatedVramMB >= 1024) {
                    ImGui::Text("%.0f GB VRAM", std::ceil(g.dedicatedVramMB / 1024.0 - 0.25));
                } else {
                    ImGui::Text("%llu MB", static_cast<unsigned long long>(g.dedicatedVramMB));
                }
            }
            ImGui::EndTable();
        }
    }

    static DisplayHdrInfo s_cached;
    static double s_lastQueryTime = -10.0;
    if (!s_cached.available || time_ - s_lastQueryTime > 0.5 || time_ < s_lastQueryTime) {
        s_cached = QueryDisplayHdrInfo(dev_);
        s_lastQueryTime = time_;
    }

    ImGui::Dummy(ImVec2(0, Glass::Em() * 1.3f));
    Glass::Secondary("DISPLAY & HDR");
    if (!s_cached.available) {
        Glass::Secondary("Display output details are unavailable on this adapter.");
        return;
    }

    if (ImGui::BeginTable("##displayhdr", 2, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg)) {
        ImGui::TableSetupColumn("Property", ImGuiTableColumnFlags_WidthFixed, Glass::Em() * 12.0f);
        ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthStretch);
        auto row = [](const char* name, const char* value) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0); ImGui::TextUnformatted(name);
            ImGui::TableSetColumnIndex(1); ImGui::TextUnformatted(value);
        };

        row("Primary output", s_cached.outputName.empty() ? "Unknown" : s_cached.outputName.c_str());
        char resBuf[48];
        std::snprintf(resBuf, sizeof(resBuf), "%d x %d", s_cached.width, s_cached.height);
        row("Resolution", resBuf);

        if (s_cached.hasOutput6) {
            char bpcBuf[32];
            std::snprintf(bpcBuf, sizeof(bpcBuf), "%d-bit", s_cached.bitsPerColor);
            row("Bit depth", s_cached.bitsPerColor > 0 ? bpcBuf : "Unknown");
            row("Color space", s_cached.colorSpace.c_str());
            const std::string minL = FormatNits(s_cached.minLuminance);
            const std::string maxL = FormatNits(s_cached.maxLuminance);
            const std::string fullL = FormatNits(s_cached.maxFullFrameLuminance);
            row("Min luminance", minL.c_str());
            row("Max luminance", maxL.c_str());
            row("Max full-frame", fullL.c_str());
        } else {
            row("Color space", s_cached.colorSpace.c_str());
            row("HDR metadata", "IDXGIOutput6 unavailable");
        }
        ImGui::EndTable();
    }
}

// The GPU card style lives in the ImGui ini:  [SimdShowcase][Cards]  GpuDie=0/1
struct CardSettingsAccess {
    // All sections ([Cards], [Settings], [UI]) share one handler; keys are unique across them.
    static void* Open(ImGuiContext*, ImGuiSettingsHandler* h, const char* name)
    {
        return (std::strcmp(name, "Cards") == 0 || std::strcmp(name, "Settings") == 0 || std::strcmp(name, "UI") == 0) ? h->UserData : nullptr;
    }
    static void Line(ImGuiContext*, ImGuiSettingsHandler*, void* entry, const char* line)
    {
        App* app = static_cast<App*>(entry);
        int v;
        float f;
        if (sscanf_s(line, "GpuDie=%d", &v) == 1) { if (!app->dieArg_) app->gpuCard_.dieView = v != 0; }
        else if (sscanf_s(line, "VSync=%d", &v) == 1) app->vsyncInterval_ = std::clamp(v, 0, 4);
        else if (sscanf_s(line, "FpsCap=%d", &v) == 1) app->fpsCap_ = (v <= 0) ? 0 : std::clamp(v, 24, 1000);
        else if (sscanf_s(line, "Priority=%d", &v) == 1) app->priority_ = std::clamp(v, 0, 2);
        else if (sscanf_s(line, "HiResTimer=%d", &v) == 1) app->hiResTimer_ = v != 0;
        else if (sscanf_s(line, "ShowCacheHud=%d", &v) == 1) app->showCacheHud_ = v != 0;
        else if (sscanf_s(line, "CheckUpdates=%d", &v) == 1) app->checkUpdates_ = v != 0;
        else if (sscanf_s(line, "UpdateChannel=%d", &v) == 1) app->updateChannel_ = std::clamp(v, 0, 1);
        else if (sscanf_s(line, "ViewportPreset=%d", &v) == 1) app->viewportPreset_ = std::clamp(v, 0, 12);
        else if (sscanf_s(line, "ViewportCustomW=%d", &v) == 1) app->viewportCustomW_ = std::clamp(v, 320, 7680);
        else if (sscanf_s(line, "ViewportCustomH=%d", &v) == 1) app->viewportCustomH_ = std::clamp(v, 240, 4320);
        else if (sscanf_s(line, "ViewportScale=%f", &f) == 1) app->viewportScale_ = std::clamp(f, 0.25f, 1.0f);
        else if (sscanf_s(line, "Inspector=%d", &v) == 1) app->inspectorOpen_ = v != 0;
        else if (sscanf_s(line, "Tab=%d", &v) == 1) app->pane_ = std::clamp(v, (int)Glass::kMain, (int)Glass::kEngine);
        else if (sscanf_s(line, "Throughput=%d", &v) == 1) app->statsOpen_ = v != 0;
        else if (sscanf_s(line, "PinWall=%d", &v) == 1) app->pinWall_ = v != 0;
    }
    static void Write(ImGuiContext*, ImGuiSettingsHandler* h, ImGuiTextBuffer* out)
    {
        const App* app = static_cast<const App*>(h->UserData);
        out->appendf("[%s][Cards]\nGpuDie=%d\n\n", h->TypeName, app->gpuCard_.dieView ? 1 : 0);
        out->appendf("[%s][Settings]\nVSync=%d\nFpsCap=%d\nPriority=%d\nHiResTimer=%d\nCheckUpdates=%d\nUpdateChannel=%d\nShowCacheHud=%d\nShaderCacheDisabled=%u\nViewportPreset=%d\nViewportCustomW=%d\nViewportCustomH=%d\nViewportScale=%.3f\n\n", h->TypeName,
                     app->vsyncInterval_, app->fpsCap_, app->priority_, app->hiResTimer_ ? 1 : 0, app->checkUpdates_ ? 1 : 0, app->updateChannel_,
                     app->showCacheHud_ ? 1 : 0, ShaderCache::DisabledMask(),
                     app->viewportPreset_, app->viewportCustomW_, app->viewportCustomH_, app->viewportScale_);
        out->appendf("[%s][UI]\nInspector=%d\nTab=%d\nThroughput=%d\nPinWall=%d\n\n", h->TypeName, app->inspectorOpen_ ? 1 : 0,
                     std::clamp(app->pane_, (int)Glass::kMain, (int)Glass::kEngine), app->statsOpen_ ? 1 : 0, app->pinWall_ ? 1 : 0);
    }
};

void App::RegisterCardSettings()
{
    ImGuiSettingsHandler h;
    h.TypeName = "SimdShowcase";
    h.TypeHash = ImHashStr(h.TypeName);
    h.UserData = this;
    h.ReadOpenFn = CardSettingsAccess::Open;
    h.ReadLineFn = CardSettingsAccess::Line;
    h.WriteAllFn = CardSettingsAccess::Write;
    ImGui::AddSettingsHandler(&h);
}

// ---------------------------------------------------------------------------
// Visualizer controls
// ---------------------------------------------------------------------------
// Device picker: system output (loopback) by default, any other output, or a mic / line-in.
void App::AudioDeviceCombo()
{
    const float em = Glass::Em();
    if (audioDevices_.empty()) audioDevices_ = AudioAnalyzer::ListDevices();
    {
        const char* cur = (audioDev_ >= 0 && audioDev_ < (int)audioDevices_.size()) ? audioDevices_[audioDev_].name.c_str() : "System output (default)";
        ImGui::SetNextItemWidth(-1);
        ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, em * 0.7f);
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(em * 0.7f, em * 0.45f));
        if (ImGui::BeginCombo("##audiodev", cur)) {
            if (ImGui::IsWindowAppearing()) {
                audioDevices_ = AudioAnalyzer::ListDevices();     // refresh once when opened (devices come and go)
                audioDev_ = 0;
                for (int i = 0; i < (int)audioDevices_.size(); ++i) {
                    if (audioDevices_[i].id == audioDevId_) { audioDev_ = i; break; }
                }
            }
            bool shownOutputs = false, shownCapture = false;
            for (int i = 0; i < (int)audioDevices_.size(); ++i) {
                const AudioDevice& d = audioDevices_[i];
                if (i > 0 && d.loopback && !shownOutputs) { ImGui::Separator(); ImGui::TextDisabled("What a specific output is playing"); shownOutputs = true; }
                if (!d.loopback && !shownCapture) { ImGui::Separator(); ImGui::TextDisabled("Microphones and line-in"); shownCapture = true; }
                ImGui::PushID(i);
                const bool sel = audioDevId_.empty() ? (i == audioDev_) : (d.id == audioDevId_);
                if (ImGui::Selectable(d.name.c_str(), sel)) { audioDev_ = i; audioDevId_ = d.id; audio_.Start(d); }
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
        ImGui::PopStyleVar(2);
        Glass::Tip("Where the visuals get their sound. System output (loopback) listens to whatever you are playing, no cable needed; or pick a specific output, microphone or line-in.");
    }
}

void App::UiVisualizerControls(int pane)
{
    const float em = Glass::Em();
    static const char* bandNames[4] = { "BASS", "MID", "TREBLE", "BEAT" };
    static const ImU32 bandCols[4] = { Glass::kPink, Glass::kOrange, Glass::kTeal, IM_COL32_WHITE };
    const float vals[4] = { bands_.bass, bands_.mid, bands_.treble, bands_.beat };
    static const char* meterTip = "Live analysis of the audio: bass, mids and treble energy, and a beat detector. These drive the scenes, scaled by the weights.";

    if (pane == Glass::kQuick) {
        static const char* presets[] = { "Balanced", "Beat", "Bass", "Mids", "Highs" };
        static const float presetW[5][4] = { { 1, 1, 1, 1 }, { 0.5f, 0.4f, 0.4f, 2 }, { 2, 0.5f, 0.4f, 1 }, { 0.5f, 2, 0.6f, 0.6f }, { 0.4f, 0.6f, 2, 0.6f } };
        ImGui::TextUnformatted("React to");
        if (Glass::Segmented("react", &visPreset_, presets, 5, 0, "Presets for what the visuals respond to most. Pick one, then fine-tune with the weights in the Main tab; changing a weight makes it custom."))
            for (int k = 0; k < 4; ++k) visWeight_[k] = presetW[visPreset_][k];
        Glass::SliderFloat("Audio intensity", &visIntensity_, 0.0f, 2.0f, "%.2f");
        Glass::Tip("Overall gain on how hard the audio pushes the visuals, on top of the per-band weights.");
        AudioDeviceCombo();
        const std::string status = audio_.Status();
        if (bands_.live) Glass::Capsule(("Live  \xC2\xB7  " + status).c_str(), Glass::kGreen);
        else Glass::Capsule((status + "  \xC2\xB7  play some music").c_str(), status.rfind("Device error", 0) == 0 ? Glass::kRed : Glass::kOrange);
        Glass::Tip(status.c_str());
        {   // compact level meters, one row
            const ImVec2 p = ImGui::GetCursorScreenPos();
            const float W = ImGui::GetContentRegionAvail().x, gap = em * 0.5f, w = (W - gap * 3) / 4, h = em * 0.4f;
            ImDrawList* dl = ImGui::GetWindowDrawList();
            for (int i = 0; i < 4; ++i) {
                const float x = p.x + i * (w + gap);
                dl->AddText(nullptr, em * 0.72f, ImVec2(x, p.y), IM_COL32(255, 255, 255, 190), bandNames[i]);
                const float y = p.y + em * 0.95f;
                dl->AddRectFilled(ImVec2(x, y), ImVec2(x + w, y + h), IM_COL32(255, 255, 255, 30), h);
                dl->AddRectFilled(ImVec2(x, y), ImVec2(x + w * std::clamp(vals[i], 0.0f, 1.0f), y + h), bandCols[i], h);
            }
            ImGui::Dummy(ImVec2(W, em * 0.95f + h));
            Glass::Tip(meterTip);
        }
        if (vis_.Finished() && !vis_.Ok()) Glass::Capsule(vis_.Error(), Glass::kRed);
    } else if (pane == Glass::kMain) {
        if (Glass::Section("REACT WEIGHTS", true)) {
            static const char* wNames[4] = { "Bass weight", "Mids weight", "Treble weight", "Beat weight" };
            static const char* wTips[4] = {
                "How strongly low frequencies (kick, bass lines) push the visuals. Raise it for punchy, heavy music.",
                "How strongly mid frequencies (vocals, guitars, snares) drive the visuals.",
                "How strongly high frequencies (hi-hats, cymbals, sparkle) drive the visuals.",
                "How strongly detected beats trigger flashes and pulses. Higher makes the scene hit on every kick." };
            for (int k = 0; k < 4; ++k) {
                if (Glass::SliderFloat(wNames[k], &visWeight_[k], 0.0f, 2.0f, "%.2fx")) visPreset_ = -1;   // custom mix
                Glass::Tip(wTips[k]);
            }
        }
        if (Glass::Section("SCENES", true))
            Glass::ToggleRow("Auto-cycle scenes (30 s)", &visCycle_, true, "Switches to the next scene every 30 seconds so you can sit back and watch.");
    } else if (pane == Glass::kLook) {
        if (Glass::Section("TONE GRADING", true)) {
            int toneMode = vis_.ToneMode();
            float hdrHeadroom = vis_.HdrHeadroom();
            static const char* toneNames[] = { "Standard", "AgX", "HDR Vivid" };
            ImGui::TextUnformatted("Tone");
            bool changed = Glass::Segmented("vis_tone", &toneMode, toneNames, 3, 0,
                "Post-pass colour grading across all 26 visualizers:\n"
                "Standard: raw scene output (zero GPU overhead).\n"
                "AgX: smooth filmic contrast, chroma preservation and highlight rolloff.\n"
                "HDR Vivid: deeper shadows and expanded neon highlights for HDR scRGB displays.");
            if (toneMode != 0) {
                changed |= Glass::SliderFloat("Highlight punch", &hdrHeadroom, 0.6f, 2.0f, "%.2fx");
                Glass::Tip("Adjusts highlight rolloff and emissive headroom (0.60x to 2.00x).");
            }
            if (changed) {
                vis_.SetToneGrading(toneMode, hdrHeadroom);
                visWarm_ = std::max(visWarm_, 3);
            }
        }
        if (Glass::Section("OVERLAY", true))
            Glass::ToggleRow("Spectrum bars", &visSpectrum_, true, "Overlays a frequency spectrum along the bottom of the scene.");
    } else if (pane == Glass::kEngine) {
        if (Glass::Section("RENDERING", true)) {
            Glass::SliderFloat("Quality", &visQuality_, 0.0f, 2.0f, visQuality_ > 1.0f ? "%.2f  extreme" : "%.2f");
            Glass::Tip("Supersampling, iteration counts and sample budgets.\nAbove 1.0 is the extreme range (up to 36 samples per pixel), which costs GPU time.");
            Glass::SliderFloat("Resolution", &visRes_, 0.25f, 1.0f, "%.2fx");
            Glass::Tip("Internal render size relative to the window. Lower is faster but softer; the GPU cost scales with pixel count.");
        }
        if (!vis_.Finished()) Glass::Capsule("Compiling shaders...", Glass::kBlue);
        else if (!vis_.Ok()) Glass::Capsule(vis_.Error(), Glass::kRed);
    }
}

// ---------------------------------------------------------------------------
// Fractal controls (the tier itself is picked from the inspector header)
// ---------------------------------------------------------------------------
void App::UiFractalControls(int pane)
{
    if (pane == Glass::kMain) UiFractalOptions(pane);   // formula and presets come first
    if (pane == Glass::kQuick) {
        Glass::ToggleRow("Automatic: best enabled", &autoTier_, true, "Picks the fastest mode you've left switched on (A). Switch it off to pin a mode: pick one from the list above to compare paths.");
        Glass::ToggleRow("Auto zoom", &autoZoom_, true, "Keeps zooming into the set. Eventually the precision limit of the chosen mode shows up as blocky pixels (Space).");
        Glass::SliderFloat("Zoom speed", &zoomSpeed_, 0.05f, 1.5f, "%.2f", false, autoZoom_);
        Glass::Tip("How fast Auto zoom dives. Available when Auto zoom is on.");
        Glass::SliderFloat("Resolution", &resScale_, 0.25f, 1.0f, "%.2fx");
        Glass::Tip("Render size relative to the window. Lower is faster but softer; work scales with pixel count.");
        Glass::ToggleRow("Tile heatmap", &showTiles_, true, "Colours each tile by the thread that rendered it, showing how work is shared across cores (T).");
        if (Glass::Button("Reset view", false, ImGui::GetContentRegionAvail().x)) ResetSubject();
        Glass::Tip("Jump back to the starting view of the current formula.");
    } else if (pane == Glass::kMain) {
        if (Glass::Section("ITERATIONS", true)) {
            Glass::ToggleRow("Auto iterations", &autoIter_, true, "Raises the iteration cap as you zoom in, since deeper views need more iterations to resolve detail.");
            Glass::SliderInt("Iterations", &maxIter_, 32, 8000, "%d", true, !autoIter_);
            Glass::Tip("Maximum iterations per pixel. More means finer detail near the set's edge but proportionally more work.");
        }
    } else if (pane == Glass::kEngine) {
        if (Glass::Section("THREADS", true)) {
            if (IsGpuTier(ActiveTier())) {
                ImGui::PushTextWrapPos(0);
                Glass::Secondary("A GPU mode is active: these apply to the CPU modes and the benchmark.");
                ImGui::PopTextWrapPos();
            }
    // Which cores may run work: big/small (hybrid CPUs) and SMT / Hyper-Threading.
    ImGui::PushTextWrapPos(0);
    Glass::Secondary(cpu_.hybrid ? "Cores" : "Cores  (not a hybrid CPU: all cores are the same type)");
    ImGui::PopTextWrapPos();
    static const char* coreOpts[] = { "All", "Big (P)", "Small (E)" };
    if (cpu_.hybrid && !benchRunning_) Glass::Segmented("cores", &coreSel_, coreOpts, 3, 0, "Which cores may run work. Big (P) cores are fast and wide; Small (E) cores are efficient. Compare them to see the performance gap.");
    if (!cpu_.hybrid) coreSel_ = 0;
    Glass::ToggleRow(cpu_.vendor == "GenuineIntel" ? "Hyper-Threading" : "SMT (2 threads per core)", &smt_, !benchRunning_,
                     "SMT: two threads share one core's execution units. Off = one thread per physical core. Compare to see how much the second thread helps.");
    const int maxThreads = (int)AllowedCpus().size();
    threads_ = std::clamp(threads_, 1, maxThreads);
    Glass::SliderInt("Threads", &threads_, 1, maxThreads, "%d", false, !benchRunning_);
    Glass::Tip("Worker threads rendering tiles in parallel. Scaling is near-linear until you run out of physical cores, then SMT adds a smaller bonus.");
            if (Glass::More(2)) {
    Glass::Secondary("Affinity");
    static const char* pins[] = { "OS", "Spread", "Packed" };
    if (!benchRunning_) Glass::Segmented("aff", &pinMode_, pins, 3, 0, "Thread pinning. OS lets Windows schedule freely; Spread puts one thread per core first; Packed fills SMT siblings and neighbours. Matters for caches and SMT.");
    Glass::Secondary("ILP interleave");
    static const char* ilp[] = { "x1", "x2", "x4" };
    int ilpIdx = unroll_ == 4 ? 2 : (unroll_ == 2 ? 1 : 0);
    if (Glass::Segmented("ilp", &ilpIdx, ilp, 3, 0, "Instruction-level parallelism: independent vector chains per loop. One chain is latency-bound; several keep the FMA pipes full by hiding dependency latency.") && !benchRunning_) unroll_ = ilpIdx == 2 ? 4 : (ilpIdx == 1 ? 2 : 1);
            }
        }
    }
    if (pane == Glass::kLook || pane == Glass::kEngine) UiFractalOptions(pane);
}

// ---------------------------------------------------------------------------
// Throughput (the expanded HUD card)
// ---------------------------------------------------------------------------
void App::UiStatsBody()
{
    const float em = Glass::Em();
    const TierInfo& ti = GetTier(shownTier_);
    const ImU32 acc = TierAccent(shownTier_);
    const bool vis = visMode_ && !benchRunning_;
    if (demoMode_ && !benchRunning_) { UiDemoStats(); return; }

    const float cw = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
    char v[32];
    std::snprintf(v, sizeof(v), lastGiter_ >= 100 ? "%.0f" : "%.2f", lastGiter_);
    Glass::StatCard(vis ? "GPU RATE" : "ITERATIONS", v, vis ? "fps" : "G/s", acc, cw);
    Glass::Tip(vis ? "How many frames per second the GPU could produce for this scene." : "Billions of Mandelbrot iterations per second: the raw throughput of the chosen mode, the headline number for comparing SIMD widths."); ImGui::SameLine();
    std::snprintf(v, sizeof(v), "%.0f", lastGiter_ * 8.0);
    if (vis) { std::snprintf(v, sizeof(v), "%.0f", bands_.level * 100.0f); Glass::StatCard("AUDIO LEVEL", v, "%", Glass::kOrange, cw); Glass::Tip("Current loudness of the captured audio."); }
    else { Glass::StatCard("COMPUTE", v, "GFLOP/s", Glass::kOrange, cw); Glass::Tip("Estimated floating-point operations per second (about 8 per iteration). Compare with your CPU's or GPU's theoretical peak."); }
    std::snprintf(v, sizeof(v), lastMs_ >= 10 ? "%.1f" : "%.2f", lastMs_);
    Glass::StatCard(vis ? "GPU TIME" : lastHostTiming_ ? "HOST TIME" : "FRAME", v, "ms", Glass::kTeal, cw);
    Glass::Tip(vis ? "Time the GPU spent on the last frame of this scene." : lastHostTiming_ ? "Host elapsed time includes submission and readback. Excluded from GPU rankings." : "Time to compute one full frame. Lower is better; this is what the SIMD width and thread count shrink."); ImGui::SameLine();
    std::snprintf(v, sizeof(v), "%.0f", lastMpix_);
    Glass::StatCard("PIXELS", v, "Mpix/s", Glass::kPurple, cw);
    Glass::Tip("Millions of pixels finished per second. Differs from iterations because deep pixels need more iterations than shallow ones.");

    float hmax = 0;
    for (float h : history_) hmax = std::max(hmax, h);
    Glass::AreaChart(history_.data(), (int)history_.size(), histPos_, hmax * 1.15f + 0.01f, ImVec2(ImGui::GetContentRegionAvail().x, em * 3.2f), acc);
    Glass::Tip("Recent throughput over time. Dips usually mean a heavier view, a mode switch or a throttling clock.");

    const double pixelStep = span_ / std::max(64.0f, (float)RenderWidth() * resScale_);
    const double mag = std::max({ std::fabs(cx_), std::fabs(cy_), 0.5 });
    const double limit = (shownTier_ == Tier::MMX) ? ti.epsilon : ti.epsilon * mag;
    char cap[96];
    if (vis) {
        std::snprintf(cap, sizeof(cap), "up to %.2f G %s per frame", vis_.WorkPerFrame() / 1e9, GetVisScene(scene_).metric);
        Glass::Capsule(cap, acc);
    } else if (!benchRunning_ && pixelStep < limit * 4) {
        std::snprintf(cap, sizeof(cap), "Precision limit  \xC2\xB7  %s", ti.precision);
        Glass::Capsule(cap, Glass::kRed);
        Glass::Tip("The pixel spacing is now near this precision's smallest resolvable step, so the image goes blocky. Pick a wider format (FP64) to zoom deeper.");
    } else {
        std::snprintf(cap, sizeof(cap), "Zoom %.1e", 3.5 / span_);
        Glass::Capsule(cap, Glass::kGreen);
        Glass::Tip("Magnification relative to the full set. Deep zoom is where number precision starts to matter.");
    }
    if (!vis) {
        ImGui::SameLine();
        std::snprintf(cap, sizeof(cap), "step %.1e", pixelStep);
        Glass::Capsule(cap, IM_COL32(200, 200, 210, 255));
        Glass::Tip("Distance between neighbouring pixels in the complex plane. Compare to the precision's epsilon to see how close to the limit you are.");
    }
    if (!gpuFault_.empty()) {
        ImGui::PushTextWrapPos(0);
        ImGui::PushStyleColor(ImGuiCol_Text, Glass::kRed);
        ImGui::TextUnformatted(gpuFault_.c_str());
        ImGui::PopStyleColor();
        ImGui::PopTextWrapPos();
        Glass::Tip("A GPU API failed mid-frame (driver reset or device error), so the app switched to another mode instead of freezing. Restart the app to try that API again. Click to dismiss.");
        if (ImGui::IsItemClicked()) gpuFault_.clear();
    }

    if (!vis && !IsGpuTier(shownTier_) && !lastWorkers_.empty()) {
        const int n = (int)lastWorkers_.size();
        int maxTiles = 1; double busySum = 0, busyMax = 0;
        for (auto& w : lastWorkers_) { maxTiles = std::max(maxTiles, w.tiles); busySum += w.busyMs; busyMax = std::max(busyMax, w.busyMs); }
        char sec[64]; std::snprintf(sec, sizeof(sec), "%d THREADS  \xC2\xB7  %.0f%% EFFICIENT", n, busyMax > 0 ? 100.0 * busySum / (busyMax * n) : 0.0);
        Glass::Section(sec);
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const float W = ImGui::GetContentRegionAvail().x, H = em * 2.6f;
        if (W > 0.0f) {
            const float bw = W / n;
            ImDrawList* dl = ImGui::GetWindowDrawList();
            dl->AddRectFilled(p, ImVec2(p.x + W, p.y + H), IM_COL32(255, 255, 255, 10), em * 0.5f);
            for (int i = 0; i < n; ++i) {
                const float h = (H - 6) * lastWorkers_[i].tiles / (float)maxTiles;
                const ImVec2 a(p.x + i * bw + bw * 0.18f, p.y + H - 3 - h), b(p.x + (i + 1) * bw - bw * 0.18f, p.y + H - 3);
                const int v0 = dl->VtxBuffer.Size;
                dl->AddRectFilled(a, b, IM_COL32_WHITE, std::min(bw * 0.3f, 4.0f));
                ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, v0, dl->VtxBuffer.Size, a, ImVec2(a.x, b.y), WorkerColor(i, n, 1.0f), WorkerColor(i, n, 0.35f));
            }
            ImGui::InvisibleButton("##workers", ImVec2(W, H));
            if (Glass::TipBegin()) {
                const int i = std::clamp((int)((ImGui::GetIO().MousePos.x - p.x) / bw), 0, n - 1);
                const auto& w = lastWorkers_[i];
                std::string where = w.cpu >= 0 ? "CPU " + std::to_string(w.cpu) : "unpinned";
                if (w.cpu >= 0 && cpu_.hybrid)
                    for (auto& l : cpu_.logical) if (l.index == w.cpu) where += l.efficiencyClass > 0 ? " (P-core)" : " (E-core)";
                ImGui::Text("Thread %d  |  %s\n%d tiles, busy %.2f ms\nEven bars mean the work was shared well; efficiency compares total busy time to the slowest thread.", i, where.c_str(), w.tiles, w.busyMs);
                Glass::TipEnd();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Feature wall
// ---------------------------------------------------------------------------
void App::UiFeatureWallBody()
{
    const float em = Glass::Em();
    const TierInfo& active = GetTier(shownTier_);
    const ImU32 acc = TierAccent(shownTier_);
    const auto chips = FeatureWall(cpu_);
    const char* group = "";
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float right = ImGui::GetWindowPos().x + ImGui::GetWindowContentRegionMax().x;
    bool first = true;
    for (auto& c : chips) {
        if (std::strcmp(group, c.group) != 0) {
            group = c.group;
            char up[64]; int k = 0;
            for (const char* s = group; *s && k < 62; ++s) up[k++] = (char)toupper((unsigned char)*s);
            up[k] = 0;
            Glass::Section(up);
            first = true;
        }
        bool used = false;
        for (const char* f : active.features) if (f && std::strcmp(f, c.name) == 0) used = true;
        const bool on = *c.flag;
        const ImVec2 ts = ImGui::CalcTextSize(c.name);
        const ImVec2 sz(ts.x + em * (on ? 1.45f : 1.0f), ts.y + em * 0.42f);
        if (!first) {
            ImGui::SameLine(0, em * 0.3f);
            if (ImGui::GetCursorScreenPos().x + sz.x > right) ImGui::NewLine();
        }
        first = false;
        const ImVec2 p = ImGui::GetCursorScreenPos();
        ImGui::InvisibleButton(c.name, sz);
        const ImVec2 b(p.x + sz.x, p.y + sz.y);
        const float r = sz.y * 0.5f;
        if (used && on) {
            const float k = 0.5f + 0.5f * std::sin(time_ * 4.0f);
            dl->AddRect(ImVec2(p.x - 2.5f, p.y - 2.5f), ImVec2(b.x + 2.5f, b.y + 2.5f), Glass::Alpha(acc, 0.35f + 0.5f * k), r + 2.5f, 0, 2.0f);
            const int v0 = dl->VtxBuffer.Size;
            dl->AddRectFilled(p, b, IM_COL32_WHITE, r);
            ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, v0, dl->VtxBuffer.Size, p, ImVec2(b.x, p.y),
                                                          Glass::Mix(acc, IM_COL32_WHITE, 0.2f), Glass::Mix(acc, IM_COL32_BLACK, 0.2f));
            dl->AddText(ImVec2(p.x + em * 0.5f, p.y + em * 0.21f), IM_COL32_WHITE, c.name);
        } else if (on) {
            dl->AddRectFilled(p, b, IM_COL32(255, 255, 255, 26), r);
            dl->AddCircleFilled(ImVec2(p.x + em * 0.55f, p.y + sz.y * 0.5f), em * 0.17f, Glass::kGreen);
            dl->AddText(ImVec2(p.x + em * 0.95f, p.y + em * 0.21f), IM_COL32(255, 255, 255, 235), c.name);
        } else {
            dl->AddRectFilled(p, b, IM_COL32(255, 255, 255, 8), r);
            dl->AddText(ImVec2(p.x + em * 0.5f, p.y + em * 0.21f), IM_COL32(255, 255, 255, 80), c.name);
        }
        if (Glass::TipBegin()) {
            ImGui::Text("%s: %s%s", c.name, on ? "supported" : "not supported", used && on ? " - in use right now" : "");
            Glass::Secondary("CPU instruction-set extension; a lit chip means this CPU reports it.");
            Glass::TipEnd();
        }
    }
}

// ---------------------------------------------------------------------------
// Benchmark
// ---------------------------------------------------------------------------
namespace {

struct BenchUiState {
    std::vector<BenchProfile> jsonProfiles;
    int ilpScope = 0;            // 0 = 1 thread (latency hiding), 1 = all threads
    int compareProfileIdx = -1;  // -1 = none, >= 0 = overlay imported JSON profile on scaling chart
};

BenchUiState& GetBenchUiState()
{
    static BenchUiState state;
    return state;
}

int TierIndexByName(const std::string& name)
{
    for (int i = 0; i < kTierCount; ++i) {
        if (name == GetTier((Tier)i).name) return i;
    }
    return -1;
}

void DrawDashedLine(ImDrawList* dl, ImVec2 a, ImVec2 b, ImU32 col, float thickness, float dashLen, float gapLen)
{
    const float dx = b.x - a.x, dy = b.y - a.y;
    const float len = std::sqrt(dx * dx + dy * dy);
    if (len < 1.0f) return;
    const float ux = dx / len, uy = dy / len;
    const float step = dashLen + gapLen;
    for (float t = 0.0f; t < len; t += step) {
        const float t1 = std::min(len, t + dashLen);
        dl->AddLine(ImVec2(a.x + ux * t, a.y + uy * t), ImVec2(a.x + ux * t1, a.y + uy * t1), col, thickness);
    }
}

void DrawThreadScalingChart(const std::vector<BenchProfile::ThreadPoint>& pts,
                            const std::vector<BenchProfile::ThreadPoint>* overlayPts,
                            const char* overlayLabel,
                            int physicalCores,
                            float width)
{
    const float em = Glass::Em();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    if (pts.empty()) {
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const float h = em * 5.2f;
        const ImVec2 b(p.x + width, p.y + h);
        dl->AddRectFilled(p, b, Glass::HighContrast() ? IM_COL32(14, 16, 22, 215) : IM_COL32(255, 255, 255, 10), em * 0.6f);
        dl->AddRect(p, b, IM_COL32(255, 255, 255, 24), em * 0.6f);
        const char* msg = "Click \"Run scaling sweep\" to measure thread & ILP scaling (640x360).";
        const ImVec2 ts = ImGui::CalcTextSize(msg);
        dl->AddText(ImVec2(p.x + std::max(em * 0.6f, (width - ts.x) * 0.5f), p.y + (h - ts.y) * 0.5f),
                    IM_COL32(255, 255, 255, 130), msg);
        ImGui::Dummy(ImVec2(width, h));
        return;
    }

    // Legend row
    {
        const ImVec2 lp = ImGui::GetCursorScreenPos();
        const float cy = lp.y + em * 0.5f;
        dl->AddLine(ImVec2(lp.x, cy), ImVec2(lp.x + em * 1.1f, cy), Glass::kTeal, 2.2f);
        dl->AddText(nullptr, em * 0.8f, ImVec2(lp.x + em * 1.4f, lp.y), IM_COL32(255, 255, 255, 210), "Actual");
        float ox = lp.x + em * 5.2f;
        DrawDashedLine(dl, ImVec2(ox, cy), ImVec2(ox + em * 1.3f, cy), IM_COL32(255, 255, 255, 120), 1.4f, 4.0f, 3.0f);
        dl->AddText(nullptr, em * 0.8f, ImVec2(ox + em * 1.6f, lp.y), IM_COL32(255, 255, 255, 150), "Ideal linear");
        if (overlayPts && !overlayPts->empty() && overlayLabel) {
            ox += em * 7.8f;
            if (ox + em * 3.0f < lp.x + width) {
                dl->AddLine(ImVec2(ox, cy), ImVec2(ox + em * 1.1f, cy), Glass::kOrange, 2.0f);
                dl->PushClipRect(ImVec2(ox + em * 1.3f, lp.y - 2.0f), ImVec2(lp.x + width, lp.y + em * 1.4f), true);
                dl->AddText(nullptr, em * 0.8f, ImVec2(ox + em * 1.4f, lp.y), Glass::Alpha(Glass::kOrange, 0.95f), overlayLabel);
                dl->PopClipRect();
            }
        }
        ImGui::Dummy(ImVec2(width, em * 1.25f));
    }

    const ImVec2 p = ImGui::GetCursorScreenPos();
    const float H = em * 11.2f;
    const ImVec2 b(p.x + width, p.y + H);
    dl->AddRectFilled(p, b, Glass::HighContrast() ? IM_COL32(14, 16, 22, 215) : IM_COL32(255, 255, 255, 10), em * 0.6f);
    dl->AddRect(p, b, IM_COL32(255, 255, 255, Glass::HighContrast() ? 90 : 24), em * 0.6f);

    const float padL = em * 3.2f, padR = em * 1.1f, padT = em * 1.0f, padB = em * 1.75f;
    const float px0 = p.x + padL, py0 = p.y + padT;
    const float px1 = std::max(px0 + 16.0f, b.x - padR), py1 = std::max(py0 + 16.0f, b.y - padB);

    int maxThreads = 2;
    double actualMax = 0.0;
    for (const auto& pt : pts) {
        maxThreads = std::max(maxThreads, pt.threads);
        actualMax = std::max(actualMax, pt.giter);
    }
    if (overlayPts) {
        for (const auto& pt : *overlayPts) {
            maxThreads = std::max(maxThreads, pt.threads);
            actualMax = std::max(actualMax, pt.giter);
        }
    }
    const double g1 = (pts.front().threads == 1) ? pts.front().giter : 0.0;
    double maxY = std::max(0.1, actualMax * 1.15);
    if (g1 > 0.0 && maxThreads > 1) {
        maxY = std::max(maxY, std::min(actualMax * 1.4, g1 * (double)maxThreads * 1.04));
    }

    auto mapX = [&](int t) -> float {
        if (maxThreads <= 1) return (px0 + px1) * 0.5f;
        return px0 + (px1 - px0) * (float)(t - 1) / (float)(maxThreads - 1);
    };
    auto mapY = [&](double g) -> float {
        return py1 - (py1 - py0) * (float)(g / maxY);
    };

    // Y-axis gridlines & labels
    for (int g = 0; g <= 3; ++g) {
        const float frac = (float)g / 3.0f;
        const float gy = py1 - (py1 - py0) * frac;
        dl->AddLine(ImVec2(px0, gy), ImVec2(px1, gy), IM_COL32(255, 255, 255, g == 0 ? 45 : 18), 1.0f);
        const double val = maxY * frac;
        char lbl[24];
        if (val >= 100.0) std::snprintf(lbl, sizeof(lbl), "%.0f", val);
        else std::snprintf(lbl, sizeof(lbl), "%.1f", val);
        const ImVec2 ts = ImGui::CalcTextSize(lbl);
        const float fs = em * 0.75f, k = fs / ImGui::GetFontSize();
        dl->AddText(nullptr, fs, ImVec2(px0 - em * 0.35f - ts.x * k, gy - ts.y * k * 0.5f),
                    IM_COL32(255, 255, 255, 130), lbl);
    }

    // X-axis labels for measured points (avoid overlapping adjacent labels)
    float lastLblRight = -1e9f;
    for (size_t i = 0; i < pts.size(); ++i) {
        const float x = mapX(pts[i].threads);
        dl->AddLine(ImVec2(x, py1), ImVec2(x, py1 + 3.0f), IM_COL32(255, 255, 255, 70), 1.0f);
        char lbl[16];
        std::snprintf(lbl, sizeof(lbl), "%d", pts[i].threads);
        const ImVec2 ts = ImGui::CalcTextSize(lbl);
        const float fs = em * 0.75f, k = fs / ImGui::GetFontSize();
        const float lw = ts.x * k;
        const float lx = std::clamp(x - lw * 0.5f, px0 - lw * 0.5f, px1 - lw * 0.5f);
        const bool isLast = (i + 1 == pts.size());
        if (lx > lastLblRight + em * 0.35f || isLast) {
            dl->AddText(nullptr, fs, ImVec2(lx, py1 + em * 0.3f), IM_COL32(255, 255, 255, 145), lbl);
            lastLblRight = lx + lw;
        }
    }

    // Physical-core / SMT boundary marker when applicable
    if (physicalCores > 1 && physicalCores < maxThreads) {
        const float sx = mapX(physicalCores);
        DrawDashedLine(dl, ImVec2(sx, py0), ImVec2(sx, py1), IM_COL32(255, 255, 255, 38), 1.0f, 3.0f, 4.0f);
        const char* smtTag = "SMT";
        const float tagX = (sx + em * 2.2f < px1) ? (sx + 3.0f) : (sx - em * 1.8f);
        dl->AddText(nullptr, em * 0.68f, ImVec2(tagX, py0 + 1.0f), IM_COL32(255, 255, 255, 95), smtTag);
    }

    dl->PushClipRect(ImVec2(px0 - 3.0f, py0 - 3.0f), ImVec2(px1 + 3.0f, py1 + 3.0f), true);

    // Ideal linear reference line: y = t * g1
    if (g1 > 0.0 && maxThreads > 1) {
        const ImVec2 idealA(mapX(1), mapY(g1));
        const ImVec2 idealB(mapX(maxThreads), mapY(g1 * (double)maxThreads));
        DrawDashedLine(dl, idealA, idealB, IM_COL32(255, 255, 255, 100), 1.4f, 6.0f, 5.0f);
    }

    // Optional imported JSON comparison curve
    if (overlayPts && !overlayPts->empty()) {
        std::vector<ImVec2> ov;
        ov.reserve(overlayPts->size());
        for (const auto& pt : *overlayPts) ov.emplace_back(mapX(pt.threads), mapY(pt.giter));
        if (ov.size() >= 2) dl->AddPolyline(ov.data(), (int)ov.size(), Glass::Alpha(Glass::kOrange, 0.8f), ImDrawFlags_None, 1.8f);
        for (const ImVec2& pt : ov) dl->AddCircleFilled(pt, 2.8f, Glass::kOrange);
    }

    // Actual cyan scaling curve + gradient area fill
    std::vector<ImVec2> screenPts;
    screenPts.reserve(pts.size());
    for (const auto& pt : pts) screenPts.emplace_back(mapX(pt.threads), mapY(pt.giter));

    if (screenPts.size() >= 2) {
        const int v0 = dl->VtxBuffer.Size;
        const ImVec2 uv = dl->_Data->TexUvWhitePixel;
        for (size_t i = 0; i + 1 < screenPts.size(); ++i) {
            const ImVec2 a0 = screenPts[i], a1 = screenPts[i + 1];
            dl->PrimReserve(6, 4);
            const ImDrawIdx idx = (ImDrawIdx)dl->_VtxCurrentIdx;
            dl->PrimWriteIdx(idx); dl->PrimWriteIdx(idx + 1); dl->PrimWriteIdx(idx + 2);
            dl->PrimWriteIdx(idx); dl->PrimWriteIdx(idx + 2); dl->PrimWriteIdx(idx + 3);
            dl->PrimWriteVtx(a0, uv, IM_COL32_WHITE);
            dl->PrimWriteVtx(a1, uv, IM_COL32_WHITE);
            dl->PrimWriteVtx(ImVec2(a1.x, py1), uv, IM_COL32_WHITE);
            dl->PrimWriteVtx(ImVec2(a0.x, py1), uv, IM_COL32_WHITE);
        }
        ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, v0, dl->VtxBuffer.Size,
            ImVec2(px0, py0), ImVec2(px0, py1),
            Glass::Alpha(Glass::kTeal, 0.30f), Glass::Alpha(Glass::kTeal, 0.0f));

        dl->AddPolyline(screenPts.data(), (int)screenPts.size(), Glass::Alpha(Glass::kTeal, 0.24f), ImDrawFlags_None, 5.5f);
        dl->AddPolyline(screenPts.data(), (int)screenPts.size(), Glass::kTeal, ImDrawFlags_None, 2.2f);
    }

    for (const ImVec2& sp : screenPts) {
        dl->AddCircleFilled(sp, 3.8f, Glass::kTeal);
        dl->AddCircleFilled(sp, 1.9f, IM_COL32_WHITE);
    }
    dl->PopClipRect();

    // Interactive hover over data points
    ImGui::InvisibleButton("##thread_scaling_chart", ImVec2(width, H));
    if (ImGui::IsItemHovered() && !pts.empty()) {
        const ImVec2 mp = ImGui::GetIO().MousePos;
        int bestIdx = -1;
        float bestDist = em * 3.0f;
        for (size_t i = 0; i < screenPts.size(); ++i) {
            const float dx = mp.x - screenPts[i].x, dy = mp.y - screenPts[i].y;
            const float d = std::sqrt(dx * dx + dy * dy * 0.35f);
            if (d < bestDist) {
                bestDist = d;
                bestIdx = (int)i;
            }
        }
        if (bestIdx >= 0) {
            const ImVec2 sp = screenPts[(size_t)bestIdx];
            const auto& pt = pts[(size_t)bestIdx];
            dl->AddLine(ImVec2(sp.x, py0), ImVec2(sp.x, py1), IM_COL32(255, 255, 255, 65), 1.0f);
            dl->AddCircleFilled(sp, 7.5f, Glass::Alpha(Glass::kTeal, 0.32f));
            dl->AddCircle(sp, 5.2f, IM_COL32_WHITE, 0, 1.5f);
            if (Glass::TipBegin()) {
                ImGui::Text("%d thread%s%s", pt.threads, pt.threads == 1 ? "" : "s",
                            (physicalCores > 0 && pt.threads > physicalCores) ? "  (SMT)" : "");
                ImGui::Text("Throughput: %.2f Giter/s", pt.giter);
                ImGui::Text("Frame time: %.2f ms", pt.ms);
                ImGui::Text("Scaling efficiency: %.1f%%", pt.efficiency * 100.0);
                Glass::TipEnd();
            }
        }
    }
}

void DrawIlpBarChart(const std::vector<BenchProfile::IlpPoint>& ilpPts, int& ilpScope, float width)
{
    if (ilpPts.empty()) return;
    const float em = Glass::Em();

    std::vector<BenchProfile::IlpPoint> singleT, allT;
    for (const auto& pt : ilpPts) {
        if (pt.threads <= 1) singleT.push_back(pt);
        else allT.push_back(pt);
    }

    if (!singleT.empty() && !allT.empty()) {
        static const char* kScopeLabels[] = { "1 Thread", "All Threads" };
        Glass::Segmented("##ilp_scope", &ilpScope, kScopeLabels, 2, std::min(width, em * 13.0f),
                         "1 Thread isolates pure instruction-level parallelism (FMA/ALU latency hiding); All Threads shows full-chip throughput.");
    } else if (singleT.empty()) {
        ilpScope = 1;
    } else {
        ilpScope = 0;
    }

    std::vector<BenchProfile::IlpPoint> active = (ilpScope == 1 && !allT.empty()) ? allT : singleT;
    if (active.empty()) active = allT;
    std::sort(active.begin(), active.end(), [](const auto& a, const auto& b) { return a.unroll < b.unroll; });

    double baseGiter = active.front().giter;
    double maxGiter = 0.0;
    for (const auto& pt : active) {
        if (pt.unroll == 1) baseGiter = pt.giter;
        maxGiter = std::max(maxGiter, pt.giter);
    }

    ImDrawList* dl = ImGui::GetWindowDrawList();
    for (const auto& pt : active) {
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const float H = em * 1.85f;
        const ImU32 acc = pt.unroll == 1 ? Glass::kPurple : (pt.unroll == 2 ? Glass::kTeal : Glass::kGreen);

        char title[24];
        std::snprintf(title, sizeof(title), "ILP x%d", pt.unroll);
        dl->AddText(Glass::GetFonts().semibold, em * 0.92f, ImVec2(p.x, p.y + em * 0.12f), IM_COL32_WHITE, title);
        char sub[24];
        std::snprintf(sub, sizeof(sub), "%d chain%s  \xC2\xB7  %dT", pt.unroll, pt.unroll == 1 ? "" : "s", pt.threads);
        dl->AddText(nullptr, em * 0.74f, ImVec2(p.x, p.y + em * 1.02f), IM_COL32(255, 255, 255, 120), sub);

        const float bx = p.x + em * 6.8f;
        const float bw = std::max(0.0f, width - em * 6.8f - em * 3.4f);
        const float frac = maxGiter > 0.0 ? (float)(pt.giter / maxGiter) : 0.0f;
        if (bw > 0.0f) {
            dl->AddRectFilled(ImVec2(bx, p.y + em * 0.32f), ImVec2(bx + bw, p.y + H - em * 0.32f),
                              IM_COL32(255, 255, 255, 14), em);
            const ImVec2 fa(bx, p.y + em * 0.32f);
            const ImVec2 fb(bx + std::min(bw, std::max(em * 1.1f, bw * frac)), p.y + H - em * 0.32f);
            const int v0 = dl->VtxBuffer.Size;
            dl->AddRectFilled(fa, fb, IM_COL32_WHITE, em);
            ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, v0, dl->VtxBuffer.Size, fa, ImVec2(fb.x, fa.y),
                                                          Glass::Mix(acc, IM_COL32_BLACK, 0.3f), acc);
            char val[64];
            std::snprintf(val, sizeof(val), "%.2f G/s  \xC2\xB7  %.2f ms", pt.giter, pt.ms);
            dl->AddText(nullptr, em * 0.78f, ImVec2(bx + em * 0.55f, p.y + (H - em * 0.78f) * 0.5f - 1.0f),
                        IM_COL32_WHITE, val);
        }
        if (baseGiter > 0.0) {
            char sp[24];
            std::snprintf(sp, sizeof(sp), "%.2fx", pt.giter / baseGiter);
            const ImVec2 ss = Glass::GetFonts().bold->CalcTextSizeA(em * 1.02f, FLT_MAX, 0, sp);
            dl->AddText(Glass::GetFonts().bold, em * 1.02f, ImVec2(p.x + width - ss.x, p.y + (H - ss.y) * 0.5f), acc, sp);
        }
        ImGui::Dummy(ImVec2(width, H + em * 0.18f));
        Glass::Tip("Interleaving independent pixel chains per loop lets the CPU hide FMA/ALU instruction latency.");
    }
}

} // namespace

void App::UiBenchmarkBody()
{
    const float em = Glass::Em();
    BenchUiState& ui = GetBenchUiState();
    const bool scalingRunning = ScalingSweepRunning() || bench_.scalingPending;

    if (!benchRunning_) {
        ImGui::BeginDisabled(scalingRunning || bench_.pending || labRunning_ || precRunning_ || labPending_ || precPending_);
        if (Glass::Button("Run all modes", true, em * 9, Glass::kOrange)) BenchStart();
        ImGui::EndDisabled();
        Glass::Tip("Renders one fixed scene in every supported mode, best of several runs, and ranks them against scalar code. Results are comparable across machines.");
    } else {
        if (Glass::Button("Stop", true, em * 9, Glass::kRed)) { bench_.Stop(); appliedThreads_ = -1; }
        Glass::Tip("Abort the benchmark and keep the results so far.");
        ImGui::SameLine();
        char prog[48]; std::snprintf(prog, sizeof(prog), "%d / %d", (int)bench_.idx + 1, (int)bench_.queue.size());
        ImGui::SetCursorPosY(ImGui::GetCursorPosY() + em * 0.3f);
        Glass::Capsule(prog, Glass::kOrange);
    }
    Glass::ToggleRow("Include single-thread pass", &bench_.singleThread, !benchRunning_, "Also runs each CPU mode on one thread, to isolate SIMD width from thread scaling.");
    if (!bench_.status.empty()) Glass::Secondary("%s", bench_.status.c_str());

    double scalar1 = 0, best = 0;
    for (auto& r : bench_.results) {
        if (r.tier == Tier::Scalar && (r.threads == 1 || scalar1 == 0)) scalar1 = r.giter;
        best = std::max(best, r.giter);
    }
    ImGui::BeginChild("results", ImVec2(0, -em * 2.6f), ImGuiChildFlags_None, ImGuiWindowFlags_NoBackground);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    for (auto& r : bench_.results) {
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const float W = ImGui::GetContentRegionAvail().x, H = em * 1.9f;
        const ImU32 acc = TierAccent(r.tier);
        IconSquare(dl, ImVec2(p.x, p.y + (H - em * 1.5f) * 0.5f), em * 1.5f, acc, TierGlyph(r.tier));
        dl->AddText(Glass::GetFonts().semibold, em * 0.92f, ImVec2(p.x + em * 1.9f, p.y + em * 0.15f), IM_COL32_WHITE, GetTier(r.tier).name);
        char thr[16]; std::snprintf(thr, sizeof(thr), IsGpuTier(r.tier) ? "GPU" : "%dT", r.threads);
        dl->AddText(nullptr, em * 0.78f, ImVec2(p.x + em * 1.9f, p.y + em * 1.05f), IM_COL32(255, 255, 255, 120), thr);
        const float bx = p.x + em * 8.2f, bw = std::max(0.0f, W - em * 8.2f - em * 3.4f);
        const float frac = best > 0 ? (float)(std::log10(1 + r.giter * 100) / std::log10(1 + best * 100)) : 0;
        if (bw > 0.0f) {
            dl->AddRectFilled(ImVec2(bx, p.y + em * 0.35f), ImVec2(bx + bw, p.y + H - em * 0.35f), IM_COL32(255, 255, 255, 14), em);
            const ImVec2 fa(bx, p.y + em * 0.35f), fb(bx + std::min(bw, std::max(em, bw * frac)), p.y + H - em * 0.35f);
            const int v0 = dl->VtxBuffer.Size;
            dl->AddRectFilled(fa, fb, IM_COL32_WHITE, em);
            ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, v0, dl->VtxBuffer.Size, fa, ImVec2(fb.x, fa.y), Glass::Mix(acc, IM_COL32_BLACK, 0.3f), acc);
            char val[64]; std::snprintf(val, sizeof(val), "%.2f G/s  \xC2\xB7  %.1f ms", r.giter, r.ms);
            dl->AddText(nullptr, em * 0.8f, ImVec2(bx + em * 0.6f, p.y + (H - em * 0.8f) * 0.5f - 1), IM_COL32_WHITE, val);
        }
        if (scalar1 > 0) {
            char sp[32]; std::snprintf(sp, sizeof(sp), "%.0fx", r.giter / scalar1);
            if (r.giter / scalar1 < 10) std::snprintf(sp, sizeof(sp), "%.1fx", r.giter / scalar1);
            const ImVec2 ss = Glass::GetFonts().bold->CalcTextSizeA(em * 1.05f, FLT_MAX, 0, sp);
            dl->AddText(Glass::GetFonts().bold, em * 1.05f, ImVec2(p.x + W - ss.x, p.y + (H - ss.y) * 0.5f), acc, sp);
        }
        ImGui::Dummy(ImVec2(W, H + em * 0.2f));
        Glass::Tip("Bar: throughput in billions of iterations per second (log scale). Right: speed-up over single-thread scalar code.");
    }

    if (Glass::Section("THREAD & ILP SCALING", true)) {
        if (!scalingRunning) {
            ImGui::BeginDisabled(benchRunning_ || bench_.pending || labPending_ || precPending_ || labRunning_ || precRunning_);
            if (Glass::Button("Run scaling sweep", false, em * 11, Glass::kTeal)) RequestScalingSweep();
            ImGui::EndDisabled();
            Glass::Tip("Measures thread scaling (1 to logical threads) and ILP unrolling (x1, x2, x4) on a 640x360 Mandelbrot scene.");
            const std::string status = bench_.scaling.StatusText();
            if (!status.empty()) {
                ImGui::SameLine();
                ImGui::SetCursorPosY(ImGui::GetCursorPosY() + em * 0.3f);
                Glass::Capsule(status.c_str(), Glass::kTeal);
            }
        } else {
            if (Glass::Button("Stop sweep", false, em * 11, Glass::kRed)) CancelScalingSweep();
            Glass::Tip("Cancel the running thread and ILP scaling sweep.");
            ImGui::SameLine();
            ImGui::SetCursorPosY(ImGui::GetCursorPosY() + em * 0.3f);
            Glass::Capsule(bench_.scalingPending ? "Waiting for idle" : bench_.scaling.ProgressText().c_str(), Glass::kTeal);
        }

        // Collect imported JSON profiles that contain scaling data for optional chart overlay
        std::vector<int> jsonWithScaling;
        for (size_t i = 0; i < ui.jsonProfiles.size(); ++i) {
            if (!ui.jsonProfiles[i].threadScaling.empty() && IsCompatibleScalingWorkload(ui.jsonProfiles[i], kScaleW, kScaleH, kScaleIter)) jsonWithScaling.push_back((int)i);
        }
        if (ui.compareProfileIdx >= (int)ui.jsonProfiles.size() ||
            (ui.compareProfileIdx >= 0 && (ui.jsonProfiles[(size_t)ui.compareProfileIdx].threadScaling.empty() ||
             !IsCompatibleScalingWorkload(ui.jsonProfiles[(size_t)ui.compareProfileIdx], kScaleW, kScaleH, kScaleIter)))) {
            ui.compareProfileIdx = -1;
        }
        if (!jsonWithScaling.empty()) {
            ImGui::SetNextItemWidth(em * 16.0f);
            const std::string previewLabel = ui.compareProfileIdx >= 0 ? BenchProfileDisplayLabel(ui.jsonProfiles[(size_t)ui.compareProfileIdx]) : "None (local only)";
            const char* preview = previewLabel.c_str();
            if (ImGui::BeginCombo("Compare scaling", preview)) {
                if (ImGui::Selectable("None (local only)", ui.compareProfileIdx < 0)) ui.compareProfileIdx = -1;
                for (int idx : jsonWithScaling) {
                    const bool sel = (ui.compareProfileIdx == idx);
                    const std::string label = BenchProfileDisplayLabel(ui.jsonProfiles[(size_t)idx]);
                    ImGui::PushID(idx);
                    if (ImGui::Selectable(label.c_str(), sel)) ui.compareProfileIdx = idx;
                    ImGui::PopID();
                }
                ImGui::EndCombo();
            }
        }

        const auto liveThreadPts = bench_.scaling.ThreadScaling();
        const auto liveIlpPts = bench_.scaling.IlpScaling();
        const std::vector<BenchProfile::ThreadPoint>* mainThreadPts = &liveThreadPts;
        const std::vector<BenchProfile::IlpPoint>* mainIlpPts = &liveIlpPts;
        const std::vector<BenchProfile::ThreadPoint>* overlayThreadPts = nullptr;
        std::string overlayLabelStorage;
        const char* overlayLabel = nullptr;
        int chartPhysCores = cpu_.physicalCores;

        if (mainThreadPts->empty() && ui.compareProfileIdx >= 0) {
            const BenchProfile& jp = ui.jsonProfiles[(size_t)ui.compareProfileIdx];
            mainThreadPts = &jp.threadScaling;
            if (mainIlpPts->empty()) mainIlpPts = &jp.ilpScaling;
            chartPhysCores = jp.physicalCores;
        } else if (ui.compareProfileIdx >= 0) {
            const BenchProfile& jp = ui.jsonProfiles[(size_t)ui.compareProfileIdx];
            overlayThreadPts = &jp.threadScaling;
            overlayLabelStorage = BenchProfileDisplayLabel(jp);
            overlayLabel = overlayLabelStorage.c_str();
        }

        const float availW = std::max(em * 12.0f, ImGui::GetContentRegionAvail().x);
        DrawThreadScalingChart(*mainThreadPts, overlayThreadPts, overlayLabel, chartPhysCores, availW);
        if (!mainIlpPts->empty()) {
            ImGui::Spacing();
            Glass::Secondary("ILP INTERLEAVE (UNROLL X1 / X2 / X4)");
            DrawIlpBarChart(*mainIlpPts, ui.ilpScope, availW);
        }
    }

    // Merge CSV imports (bench_.imported) and loaded JSON profiles cleanly for side-by-side comparison.
    std::map<std::string, std::map<int, double>> combined = bench_.imported;
    for (const BenchProfile& jp : ui.jsonProfiles) {
        if (!HasComparableModes(jp, kBenchW, kBenchH, kBenchIter)) continue;
        const std::string label = BenchProfileDisplayLabel(jp) + " [JSON]";
        for (const BenchProfile::Mode& m : jp.modes) {
            const int ti = TierIndexByName(m.tier);
            if (ti < 0) continue;
            double& bestVal = combined[label][ti];
            bestVal = std::max(bestVal, m.giter);
        }
    }

    if (!combined.empty()) {
        Glass::Section("BEST G ITER/S PER RUN");
        const int cols = std::min<int>(1 + (int)combined.size(), IMGUI_TABLE_MAX_COLUMNS);
        const int maxMachines = cols - 1;
        if (ImGui::BeginTable("cmp", cols, ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_ScrollX)) {
            ImGui::TableSetupColumn("Mode");
            int mc = 0;
            for (auto& [cpu, _] : combined) { if (mc++ >= maxMachines) break; ImGui::TableSetupColumn(cpu.c_str()); }
            ImGui::TableHeadersRow();
            for (int i = 0; i < kTierCount; ++i) {
                bool any = false;
                mc = 0;
                for (auto& [cpu, m] : combined) { if (mc++ >= maxMachines) break; if (m.count(i)) any = true; }
                if (!any) continue;
                ImGui::TableNextRow();
                ImGui::TableNextColumn(); ImGui::TextUnformatted(GetTier((Tier)i).name);
                mc = 0;
                for (auto& [cpu, m] : combined) {
                    if (mc++ >= maxMachines) break;
                    ImGui::TableNextColumn();
                    auto it = m.find(i);
                    if (it != m.end()) ImGui::Text("%.2f", it->second); else ImGui::TextDisabled("-");
                }
            }
            ImGui::EndTable();
        }
    }
    ImGui::EndChild();

    const bool hasAnyData = !bench_.results.empty() || bench_.scaling.HasResults();
    ImGui::BeginDisabled(benchRunning_ || bench_.results.empty());
    if (Glass::Button("Export CSV")) BenchExport();
    Glass::Tip("Save these results to a CSV file so you can compare machines later.");
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(benchRunning_ || scalingRunning || !hasAnyData);
    if (Glass::Button("Export JSON")) BenchExportJson();
    Glass::Tip("Save benchmark modes and Thread/ILP scaling sweeps to a JSON profile.");
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (Glass::Button("Compare machines")) BenchImport();
    Glass::Tip("Load CSVs exported on other computers and show their best results side by side.");
    ImGui::SameLine();
    if (Glass::Button("Import JSON")) {
        const std::filesystem::path dir(AppPaths::ResultsDir());
        ui.jsonProfiles = LoadAllBenchProfiles(dir);
        ui.compareProfileIdx = -1;
        bench_.status = "Loaded " + std::to_string(ui.jsonProfiles.size()) + " JSON profile(s) from " + dir.string();
    }
    Glass::Tip("Load JSON benchmark profiles from your results folder into the comparison table and scaling overlay.");
}

// ---------------------------------------------------------------------------
// Badge gallery
// ---------------------------------------------------------------------------
void App::UiGalleryBody()
{
    const float em = Glass::Em();
    ImGui::BeginChild("grid", ImVec2(0, 0), ImGuiChildFlags_None, ImGuiWindowFlags_NoBackground);
    Glass::Section("YOUR HARDWARE");
    DrawHardwareCards(ImGui::GetContentRegionAvail().x, true);
    Glass::Section("MODES");
    const float colW = (ImGui::GetContentRegionAvail().x - em) * 0.5f;
    const float s = std::clamp(colW / (kBadgeW * 1.08f), 0.25f, 1.0f);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    for (int i = 0; i < kTierCount; ++i) {
        const Tier t = (Tier)i;
        const bool sup = TierSupported(t, cpu_, caps_);
        if (i % 2) ImGui::SameLine(0, em);
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const ImVec2 cell(colW, kBadgeH * s * 1.12f + em * 2.4f);
        ImGui::PushID(i);
        if (ImGui::InvisibleButton("badge", cell) && sup) { manualTier_ = t; autoTier_ = false; }
        const bool hov = ImGui::IsItemHovered();
        if (hov && Glass::TipBegin()) {
            const TierInfo& gt = GetTier(t);
            ImGui::Text("%s  \xC2\xB7  %s  \xC2\xB7  %s", gt.name, gt.vendor, gt.year);
            ImGui::TextUnformatted(gt.blurb);
            Glass::Secondary(sup ? "Click to engage this mode." : "Not available on this machine.");
            Glass::TipEnd();
        }
        ImGui::PopID();
        if (!ImGui::IsRectVisible(p, ImVec2(p.x + cell.x, p.y + cell.y))) continue;
        const ImVec2 c(p.x + colW * 0.5f, p.y + kBadgeH * s * 0.62f);
        BadgeFx fx;
        if (hov) {
            const ImVec2 m = ImGui::GetIO().MousePos;
            fx.yaw = std::clamp((m.x - c.x) / (colW * 0.5f), -1.0f, 1.0f) * 0.42f;
            fx.pitch = std::clamp((m.y - c.y) / (kBadgeH * s), -1.0f, 1.0f) * -0.35f;
            fx.holo = 1.0f; fx.sparkle = 1.0f; fx.glow = 1.0f;
        } else {
            fx.yaw = 0.06f * std::sin(time_ * 0.7f + i);
            fx.holo = 0.3f; fx.glow = 0.25f;
        }
        fx.reflection = false;   // a tight grid reads better; the hardware cards keep their reflections
        DrawBadgeFx(dl, t, c, s, sup ? 1.0f : 0.32f, hov ? std::fmod(time_ * 0.8f, 1.4f) : -1, time_, fx);
        const char* name = GetTier(t).name;
        const ImVec2 ns = ImGui::CalcTextSize(name);
        const float capY = c.y + kBadgeH * s * 0.5f + em * 0.45f;   // caption right under the badge
        dl->AddText(Glass::GetFonts().semibold, em, ImVec2(c.x - ns.x * 0.5f, capY), IM_COL32(255, 255, 255, sup ? 230 : 110), name);
        if (!sup) {
            const char* ns2 = "not on this machine";
            const ImVec2 n2 = ImGui::CalcTextSize(ns2);
            dl->AddText(nullptr, em * 0.8f, ImVec2(c.x - n2.x * 0.4f, capY + em * 1.15f), IM_COL32(255, 140, 120, 200), ns2);
        }
    }
    ImGui::EndChild();
}

// ---------------------------------------------------------------------------
// Extensions Lab
// ---------------------------------------------------------------------------
void App::UiLabBody()
{
    const float em = Glass::Em();
    if (labRunning_) {
        const int c = labCurrent_;
        char t[96]; std::snprintf(t, sizeof(t), "Running  \xC2\xB7  %s", c >= 0 ? LabTests()[c].ext : "");
        Glass::Capsule(t, Glass::kPink);
    } else if (Glass::Button("Run all supported tests", true, em * 12, Glass::kPink)) {
        labPending_ = true;
    }
    if (!labRunning_) Glass::Tip("Runs each supported extension on the task it was designed for, single-threaded, against portable C++, and verifies the results match.");

    const auto& tests = LabTests();
    std::vector<LabResult> results;
    { std::lock_guard<std::mutex> lock(labMutex_); results = labResults_; }
    double maxLog = 1;
    for (auto& r : results) if (r.ran && r.extMs > 0) maxLog = std::max(maxLog, std::fabs(std::log10(std::max(r.scalarMs, 1e-9) / std::max(r.extMs, 1e-9))));
    if (ImGui::BeginTable("lab", 6, ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn("Extension", ImGuiTableColumnFlags_WidthFixed, em * 8.5f);
        ImGui::TableSetupColumn("Task", ImGuiTableColumnFlags_WidthFixed, em * 9.5f);
        ImGui::TableSetupColumn("Reference", ImGuiTableColumnFlags_WidthFixed, em * 5.5f);
        ImGui::TableSetupColumn("Extension ", ImGuiTableColumnFlags_WidthFixed, em * 5.5f);
        ImGui::TableSetupColumn("Speed-up", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed, em * 3.2f);
        ImGui::TableHeadersRow();
        static const LabResult kEmpty{};
        for (size_t i = 0; i < tests.size(); ++i) {
            const LabTest& t = tests[i];
            const LabResult& r = i < results.size() ? results[i] : kEmpty;
            const bool sup = t.supported(cpu_);
            ImGui::TableNextRow(0, em * 1.7f);
            ImGui::TableNextColumn();
            Glass::Capsule(t.ext, sup ? Glass::kGreen : IM_COL32(150, 150, 160, 255));
            if (Glass::TipBegin()) {
                ImGui::Text("%s  (%s)", t.ext, t.year);
                ImGui::TextUnformatted(t.blurb);
                Glass::Secondary("Reference: %s", t.reference);
                if (!r.note.empty()) ImGui::TextUnformatted(r.note.c_str());
                Glass::TipEnd();
            }
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(t.name);
            if (!sup) {
                ImGui::TableNextColumn(); Glass::Secondary("-");
                ImGui::TableNextColumn(); Glass::Secondary("-");
                ImGui::TableNextColumn(); Glass::Secondary("not on this CPU");
                ImGui::TableNextColumn();
                continue;
            }
            if (!r.ran) {
                ImGui::TableNextColumn(); Glass::Secondary("...");
                ImGui::TableNextColumn(); Glass::Secondary("...");
                ImGui::TableNextColumn(); if ((int)i == labCurrent_) Glass::Capsule("running", Glass::kPink);
                ImGui::TableNextColumn();
                continue;
            }
            ImGui::TableNextColumn(); ImGui::Text("%.3f ms", r.scalarMs);
            ImGui::TableNextColumn(); ImGui::Text("%.3f ms", r.extMs);
            ImGui::TableNextColumn();
            {
                const double sp = std::max(r.scalarMs, 1e-9) / std::max(r.extMs, 1e-9);
                const ImVec2 p = ImGui::GetCursorScreenPos();
                const float w = ImGui::GetContentRegionAvail().x, h = em * 1.1f;
                ImDrawList* dl = ImGui::GetWindowDrawList();
                const float mid = p.x + w * 0.5f;
                const float len = (float)(std::log10(sp) / maxLog) * w * 0.5f;
                const ImU32 col = sp >= 1 ? Glass::kGreen : Glass::kRed;
                dl->AddRectFilled(ImVec2(p.x, p.y + h * 0.3f), ImVec2(p.x + w, p.y + h * 0.7f), IM_COL32(255, 255, 255, 10), h);
                const ImVec2 a(std::min(mid, mid + len), p.y + h * 0.18f), b(std::max(mid, mid + len), p.y + h * 0.82f);
                const int v0 = dl->VtxBuffer.Size;
                dl->AddRectFilled(a, b, IM_COL32_WHITE, h);
                ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, v0, dl->VtxBuffer.Size, ImVec2(mid, a.y), ImVec2(mid + len, a.y),
                                                              Glass::Alpha(col, 0.35f), col);
                dl->AddLine(ImVec2(mid, p.y), ImVec2(mid, p.y + h), IM_COL32(255, 255, 255, 90));
                char buf[32]; std::snprintf(buf, sizeof(buf), sp >= 10 ? "%.0fx" : "%.2fx", sp);
                const float tw = ImGui::CalcTextSize(buf).x;
                dl->AddText(Glass::GetFonts().semibold, em, ImVec2(sp >= 1 ? mid - tw - 6 : mid + 6, p.y + (h - em) * 0.5f), IM_COL32_WHITE, buf);
                ImGui::Dummy(ImVec2(w, h));
                Glass::Tip(!r.note.empty() ? r.note.c_str() : "Speed-up of the extension over portable C++ for this task. Bars right of centre are faster, left are slower; the scale is logarithmic.");
            }
            ImGui::TableNextColumn();
            Glass::Capsule(r.verified ? "OK" : "FAIL", r.verified ? Glass::kGreen : Glass::kRed, true);
            Glass::Tip(r.verified ? "The extension's output matched the reference exactly." : "The extension's output differed from the reference: the speed-up is not trustworthy.");
        }
        ImGui::EndTable();
    }
}

// ---------------------------------------------------------------------------
// Low-Precision Lab: tensor-core throughput per number format, the formats'
// bit layouts, and how deep each CUDA-core fractal precision can zoom.
// ---------------------------------------------------------------------------
static void DrawBitLayout(ImDrawList* dl, ImVec2 p, float cell, float h, int bits, int expBits, int manBits)
{
    const int sign = bits - expBits - manBits;   // 1 for every format here
    const float gap = std::max(1.0f, cell * 0.12f);
    for (int b = 0; b < bits; ++b) {
        const ImU32 col = b < sign ? Glass::kRed : (b < sign + expBits ? Glass::kTeal : Glass::kPurple);
        const ImVec2 a(p.x + b * cell, p.y), z(a.x + cell - gap, p.y + h);
        dl->AddRectFilled(a, z, Glass::Alpha(col, 0.55f), cell * 0.18f);
        dl->AddRect(a, z, Glass::Alpha(col, 0.95f), cell * 0.18f);
    }
}

void App::UiPrecisionLabBody()
{
    const float em = Glass::Em();
    if (precRunning_) Glass::Capsule("Running on the tensor cores...", Glass::kYellow);
    else if (Glass::Button("Run tensor-core tests", true, em * 12, Glass::kYellow)) precPending_ = true;
    ImGui::SameLine();
    {
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const float c = em * 0.55f, y = p.y + em * 0.35f;
        const struct { const char* t; ImU32 col; } keys[] = { { "sign", Glass::kRed }, { "exponent", Glass::kTeal }, { "mantissa", Glass::kPurple } };
        float x = p.x + em * 0.5f;
        for (auto& k : keys) {
            dl->AddRectFilled(ImVec2(x, y), ImVec2(x + c, y + c), Glass::Alpha(k.col, 0.75f), c * 0.2f);
            dl->AddText(ImVec2(x + c + 4, y + (c - ImGui::GetFontSize()) * 0.5f), IM_COL32(220, 220, 230, 255), k.t);
            x += c + 10 + ImGui::CalcTextSize(k.t).x + em;
        }
        ImGui::Dummy(ImVec2(x - p.x, em * 1.2f));
    }

    std::vector<TensorResult> results;
    { std::lock_guard<std::mutex> lock(precMutex_); results = precResults_; }
    double maxTf = 1;
    for (auto& r : results) if (r.supported) maxTf = std::max(maxTf, r.tflops);

    const auto& formats = TensorFormats();
    const float rowH = em * 1.7f;
    const float tableH = rowH * (formats.size() + 1.4f);
    if (ImGui::BeginTable("lowp", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingFixedFit, ImVec2(0, tableH))) {
        ImGui::TableSetupColumn("Format", ImGuiTableColumnFlags_WidthFixed, em * 6.5f);
        ImGui::TableSetupColumn("Bit layout", ImGuiTableColumnFlags_WidthFixed, em * 14.0f);
        ImGui::TableSetupColumn("Tensor-core throughput", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed, em * 3.2f);
        ImGui::TableHeadersRow();
        for (const TensorFormat& f : formats) {
            const TensorResult* r = nullptr;
            for (auto& x : results) if (std::strcmp(x.format.name, f.name) == 0) r = &x;
            const bool scaled = std::strstr(f.name, "MX") || std::strstr(f.name, "NV");
            ImGui::TableNextRow(0, rowH);
            ImGui::TableNextColumn();
            Glass::Capsule(f.name, r && r->supported ? Glass::kYellow : IM_COL32(150, 150, 160, 255));
            if (Glass::TipBegin()) {
                ImGui::Text("%s  -  %d bits: 1 sign, %d exponent, %d mantissa", f.name, f.bits, f.expBits, f.manBits);
                ImGui::TextUnformatted(f.blurb);
                if (r) {
                    if (!r->instruction.empty()) Glass::Secondary("%s", r->instruction.c_str());
                    if (r->supported) Glass::Secondary("max relative error vs CPU: %.2e", r->maxRelErr);
                    if (!r->note.empty()) Glass::Secondary("%s", r->note.c_str());
                }
                Glass::TipEnd();
            }
            ImGui::TableNextColumn();
            {
                ImDrawList* dl = ImGui::GetWindowDrawList();
                const ImVec2 p = ImGui::GetCursorScreenPos();
                const float cell = em * 0.56f, h = em * 1.0f;
                DrawBitLayout(dl, ImVec2(p.x, p.y + (rowH - h) * 0.5f - em * 0.2f), cell, h, f.bits, f.expBits, f.manBits);
                float w = cell * f.bits;
                if (scaled) {
                    const char* s = std::strstr(f.name, "MX") ? "+ E8M0 / 32" : "+ E4M3 / 16";
                    dl->AddText(ImVec2(p.x + w + em * 0.4f, p.y + (rowH - em) * 0.5f - em * 0.2f), IM_COL32(200, 200, 210, 255), s);
                    w += em * 0.4f + ImGui::CalcTextSize(s).x;
                }
                ImGui::Dummy(ImVec2(w, rowH * 0.8f));
                if (scaled && Glass::TipBegin()) {
                    ImGui::Text("Block-scaled: every %s elements share one %s scale factor, so 4-bit values cover a much wider range.",
                                std::strstr(f.name, "MX") ? "32" : "16", std::strstr(f.name, "MX") ? "power-of-two (E8M0)" : "FP8 (E4M3)");
                    Glass::TipEnd();
                }
            }
            ImGui::TableNextColumn();
            if (!r) { Glass::Secondary(precRunning_ ? "..." : "not run yet"); ImGui::TableNextColumn(); continue; }
            if (!r->supported) { Glass::Secondary("not supported here"); ImGui::TableNextColumn(); continue; }
            {
                ImDrawList* dl = ImGui::GetWindowDrawList();
                const ImVec2 p = ImGui::GetCursorScreenPos();
                const float w = ImGui::GetContentRegionAvail().x, h = em * 1.1f;
                const float len = (float)(r->tflops / maxTf) * w;
                const ImU32 col = f.bits >= 16 ? Glass::kTeal : (f.bits >= 8 ? Glass::kOrange : Glass::kYellow);
                dl->AddRectFilled(ImVec2(p.x, p.y + h * 0.3f), ImVec2(p.x + w, p.y + h * 0.7f), IM_COL32(255, 255, 255, 10), h);
                const int v0 = dl->VtxBuffer.Size;
                dl->AddRectFilled(ImVec2(p.x, p.y + h * 0.18f), ImVec2(p.x + std::max(len, h), p.y + h * 0.82f), IM_COL32_WHITE, h);
                ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, v0, dl->VtxBuffer.Size, p, ImVec2(p.x + std::max(len, h), p.y),
                                                              Glass::Alpha(col, 0.35f), col);
                char buf[32]; std::snprintf(buf, sizeof(buf), "%.0f TFLOPS", r->tflops);
                const float tw = ImGui::CalcTextSize(buf).x;
                const float tx = len > tw + em ? p.x + len - tw - em * 0.4f : p.x + len + em * 0.4f;
                dl->AddText(Glass::GetFonts().semibold, em, ImVec2(tx, p.y + (h - em) * 0.5f), len > tw + em ? IM_COL32(20, 20, 24, 255) : IM_COL32_WHITE, buf);
                ImGui::Dummy(ImVec2(w, h));
                if (Glass::TipBegin()) { ImGui::Text("%.1f TFLOPS dense", r->tflops); Glass::Secondary("%s", r->instruction.c_str()); Glass::TipEnd(); }
            }
            ImGui::TableNextColumn();
            Glass::Capsule(r->verified ? "OK" : "FAIL", r->verified ? Glass::kGreen : Glass::kRed, true);
        }
        ImGui::EndTable();
    }

    // Fractal side: the CUDA-core precision ladder and where each one runs out.
    Glass::Section("FRACTAL PRECISION LADDER  \xC2\xB7  CUDA CORES");
    ImGui::PushTextWrapPos(ImGui::GetContentRegionAvail().x);
    Glass::Secondary("CUDA cores only do arithmetic in FP64, FP32 and packed FP16/BF16. FP8, FP6 and FP4 exist only inside the tensor cores, "
                     "so those fractal tiers are emulated: FP32 maths rounded to the narrow format after every operation.");
    ImGui::PopTextWrapPos();
    const double width = std::max(64.0f, (float)RenderWidth() * resScale_);
    const double pixelStep = span_ / width;
    const double mag = std::max({ std::fabs(cx_), std::fabs(cy_), 0.5 });
    static const struct { Tier t; const char* kind; } ladder[] = {
        { Tier::CudaFP64, "native" }, { Tier::CudaFP32, "native" }, { Tier::CudaFP16, "native, 2 px / instr" },
        { Tier::CudaBF16, "native, 2 px / instr" }, { Tier::CudaFP8, "emulated E4M3" }, { Tier::CudaFP6, "emulated E3M2" },
        { Tier::CudaFP4, "emulated E2M1" } };
    if (ImGui::BeginTable("ladder", 5, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupColumn("Tier", ImGuiTableColumnFlags_WidthFixed, em * 7.5f);
        ImGui::TableSetupColumn("Maths", ImGuiTableColumnFlags_WidthFixed, em * 9.0f);
        ImGui::TableSetupColumn("Deepest zoom", ImGuiTableColumnFlags_WidthFixed, em * 7.0f);
        ImGui::TableSetupColumn("At this view", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed, em * 3.6f);
        ImGui::TableHeadersRow();
        for (auto& l : ladder) {
            const TierInfo& ti = GetTier(l.t);
            const bool sup = TierSupported(l.t, cpu_, caps_);
            const double limit = ti.epsilon * mag;
            const double zoomMax = 3.5 / (limit * width);   // pixel step = one unit of precision
            ImGui::TableNextRow(0, em * 1.6f);
            ImGui::TableNextColumn();
            Glass::Capsule(ti.name, sup ? (l.t == shownTier_ ? Glass::kYellow : Glass::kGreen) : IM_COL32(150, 150, 160, 255), l.t == shownTier_);
            if (Glass::TipBegin()) {
                ImGui::TextUnformatted(ti.blurb);
                ImGui::Text("The pixel step must stay above ~%.1e x |c|, or neighbouring pixels collapse onto the same number and the image goes blocky.", ti.epsilon);
                Glass::TipEnd();
            }
            ImGui::TableNextColumn(); ImGui::TextUnformatted(l.kind);
            ImGui::TableNextColumn();
            if (zoomMax < 1) Glass::Secondary("none");
            else ImGui::Text(zoomMax >= 1000 ? "%.1e" : "%.0fx", zoomMax);
            ImGui::TableNextColumn();
            char t[64];
            if (zoomMax < 1) {
                Glass::Capsule("blocky at any zoom", Glass::kOrange);
            } else if (pixelStep < limit) {
                std::snprintf(t, sizeof(t), "past its limit (%.0fx too deep)", limit / pixelStep);
                Glass::Capsule(t, Glass::kRed);
            } else if (pixelStep < limit * 4) {
                Glass::Capsule("near its limit: grainy", Glass::kYellow);
            } else {
                const double head = pixelStep / limit;
                std::snprintf(t, sizeof(t), head >= 1e4 ? "OK  \xC2\xB7  %.0e x headroom" : "OK  \xC2\xB7  %.0fx headroom", head);
                Glass::Capsule(t, Glass::kGreen);
            }
            ImGui::TableNextColumn();
            ImGui::PushID((int)l.t);
            if (sup && Glass::Button("Use", false, em * 3.2f)) { manualTier_ = l.t; autoTier_ = false; }
            else if (!sup) Glass::Secondary("n/a");
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
}
