// All of the app's panels, drawn with the Glass widget set.
#include "app.h"

#include <windows.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "glass_ui.h"
#include "updater.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "version.h"

namespace {

// Tallest an auto-sized panel may get without running off the bottom of the
// screen, given where it currently sits (it scrolls beyond that).
float MaxHeightFor(const char* window, float defaultTop, float bottomReserve = 0)
{
    const ImGuiWindow* w = ImGui::FindWindowByName(window);
    const float top = w ? w->Pos.y : defaultTop;
    return std::max(Glass::Em() * 10.0f, ImGui::GetIO().DisplaySize.y - top - 14.0f - bottomReserve);
}

const char* TierGlyph(Tier t)
{
    switch (t) {
    case Tier::Scalar: return "x1";    case Tier::MMX: return "MMX";    case Tier::AMD3DNow: return "3D!";
    case Tier::SSE: return "SSE";      case Tier::SSE2: return "S2";    case Tier::SSE3: return "S3";
    case Tier::SSE41: return "4.1";    case Tier::AVX: return "AVX";    case Tier::FMA4: return "F4";
    case Tier::AVX2: return "AV2";     case Tier::AVX512VL: return "VL";   case Tier::AVX512: return "512";
    case Tier::AVX10_1: return "10.1"; case Tier::AVX10_2: return "10.2";
    case Tier::D3D9FP32: return "9";      case Tier::D3D10FP32: return "10";
    case Tier::OpenGLFP32: case Tier::OpenGLFP64: return "GL";
    case Tier::OpenCLFP32: case Tier::OpenCLFP64: return "CL";
    case Tier::VulkanFP32: case Tier::VulkanFP64: return "VK";
    case Tier::HipFP32: case Tier::HipFP64: return "HIP";
    case Tier::D3D11FP32: case Tier::D3D11FP64: return "11";
    case Tier::D3D12FP32: case Tier::D3D12FP64: return "12";
    case Tier::CudaFP32: case Tier::CudaFP64: return "CU";
    case Tier::CudaFP16: return "F16"; case Tier::CudaBF16: return "BF";
    case Tier::CudaFP8: return "F8";   case Tier::CudaFP6: return "F6"; case Tier::CudaFP4: return "F4";
    default: return "?";
    }
}

// App-icon style rounded square with a vertical gradient and a glyph.
void IconSquare(ImDrawList* dl, ImVec2 p, float size, ImU32 color, const char* glyph, float alpha = 1.0f)
{
    const ImVec2 b(p.x + size, p.y + size);
    const float r = size * 0.28f;
    const int v0 = dl->VtxBuffer.Size;
    dl->AddRectFilled(p, b, IM_COL32_WHITE, r);
    ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, v0, dl->VtxBuffer.Size, p, ImVec2(p.x, b.y),
        Glass::Alpha(Glass::Mix(color, IM_COL32_WHITE, 0.25f), alpha), Glass::Alpha(Glass::Mix(color, IM_COL32_BLACK, 0.25f), alpha));
    dl->AddRect(p, b, IM_COL32(255, 255, 255, (int)(60 * alpha)), r);
    ImFont* f = Glass::GetFonts().bold;
    const float fs = size * (std::strlen(glyph) >= 4 ? 0.34f : (std::strlen(glyph) == 3 ? 0.38f : 0.46f));
    const ImVec2 ts = f->CalcTextSizeA(fs, FLT_MAX, 0, glyph);
    dl->AddText(f, fs, ImVec2(p.x + (size - ts.x) * 0.5f, p.y + (size - ts.y) * 0.5f), IM_COL32(255, 255, 255, (int)(255 * alpha)), glyph);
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
            const float pw = em * 1.55f, ph = em * 0.95f;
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
                const float fs = em * 0.62f, k2 = fs / ImGui::GetFontSize();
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
}

// The GPU card style lives in the ImGui ini:  [SimdShowcase][Cards]  GpuDie=0/1
struct CardSettingsAccess {
    // Both sections ([Cards] and [Settings]) share one handler; keys are unique across them.
    static void* Open(ImGuiContext*, ImGuiSettingsHandler* h, const char* name)
    {
        return (std::strcmp(name, "Cards") == 0 || std::strcmp(name, "Settings") == 0) ? h->UserData : nullptr;
    }
    static void Line(ImGuiContext*, ImGuiSettingsHandler*, void* entry, const char* line)
    {
        App* app = static_cast<App*>(entry);
        int v;
        if (sscanf_s(line, "GpuDie=%d", &v) == 1) { if (!app->dieArg_) app->gpuCard_.dieView = v != 0; }
        else if (sscanf_s(line, "VSync=%d", &v) == 1) app->vsync_ = v != 0;
        else if (sscanf_s(line, "FpsCap=%d", &v) == 1) app->fpsCap_ = std::clamp(v, 0, 1000);
        else if (sscanf_s(line, "Priority=%d", &v) == 1) app->priority_ = std::clamp(v, 0, 2);
        else if (sscanf_s(line, "HiResTimer=%d", &v) == 1) app->hiResTimer_ = v != 0;
        else if (sscanf_s(line, "CheckUpdates=%d", &v) == 1) app->checkUpdates_ = v != 0;
        else if (sscanf_s(line, "UpdateChannel=%d", &v) == 1) app->updateChannel_ = std::clamp(v, 0, 1);
    }
    static void Write(ImGuiContext*, ImGuiSettingsHandler* h, ImGuiTextBuffer* out)
    {
        const App* app = static_cast<const App*>(h->UserData);
        out->appendf("[%s][Cards]\nGpuDie=%d\n\n", h->TypeName, app->gpuCard_.dieView ? 1 : 0);
        out->appendf("[%s][Settings]\nVSync=%d\nFpsCap=%d\nPriority=%d\nHiResTimer=%d\nCheckUpdates=%d\nUpdateChannel=%d\n\n", h->TypeName,
                     app->vsync_ ? 1 : 0, app->fpsCap_, app->priority_, app->hiResTimer_ ? 1 : 0, app->checkUpdates_ ? 1 : 0, app->updateChannel_);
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
// Visualizer controls (shown in the main panel in Visualizer mode)
// ---------------------------------------------------------------------------
void App::UiVisualizerControls()
{
    const float em = Glass::Em();
    static const ImU32 sceneCol[kVisSceneCount] = { Glass::kTeal, Glass::kPurple, Glass::kPink, Glass::kOrange, Glass::kGreen, Glass::kYellow };
    static const char* sceneGlyph[kVisSceneCount] = { "J", "MB", "NB", "FF", "LT", "RC" };

    Glass::Section("AUDIO INPUT");
    // Device picker: system output (loopback) by default, any other output, or a mic / line-in.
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
    const std::string status = audio_.Status();
    if (bands_.live) Glass::Capsule(("Live  \xC2\xB7  " + status).c_str(), Glass::kGreen);
    else Glass::Capsule((status + "  \xC2\xB7  play some music").c_str(), status.rfind("Device error", 0) == 0 ? Glass::kRed : Glass::kOrange);
    {   // mini level meters
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const float W = ImGui::GetContentRegionAvail().x, h = em * 0.45f;
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const float vals[4] = { bands_.bass, bands_.mid, bands_.treble, bands_.beat };
        const ImU32 cols[4] = { Glass::kPink, Glass::kOrange, Glass::kTeal, IM_COL32_WHITE };
        const char* names[4] = { "BASS", "MID", "TREBLE", "BEAT" };
        for (int i = 0; i < 4; ++i) {
            const float y = p.y + i * (h + em * 0.35f);
            dl->AddText(nullptr, em * 0.7f, ImVec2(p.x, y - em * 0.12f), IM_COL32(255, 255, 255, 130), names[i]);
            const float x0 = p.x + em * 3.6f, x1 = p.x + W;
            dl->AddRectFilled(ImVec2(x0, y), ImVec2(x1, y + h), IM_COL32(255, 255, 255, 18), h);
            dl->AddRectFilled(ImVec2(x0, y), ImVec2(x0 + (x1 - x0) * std::clamp(vals[i], 0.0f, 1.0f), y + h), cols[i], h);
        }
        ImGui::Dummy(ImVec2(W, 4 * (h + em * 0.35f)));
        Glass::Tip("Live analysis of the audio: bass, mids and treble energy, and a beat detector. These drive the scenes, scaled by the weights below.");
    }

    // Reactivity weights: what the visuals respond to.
    Glass::Section("REACT TO");
    static const char* presets[] = { "Balanced", "Beat", "Bass", "Mids", "Highs" };
    static const float presetW[5][4] = { { 1, 1, 1, 1 }, { 0.5f, 0.4f, 0.4f, 2 }, { 2, 0.5f, 0.4f, 1 }, { 0.5f, 2, 0.6f, 0.6f }, { 0.4f, 0.6f, 2, 0.6f } };
    if (Glass::Segmented("react", &visPreset_, presets, 5, 0, "Presets for what the visuals respond to most. Pick one, then fine-tune with the sliders; changing a slider makes it custom."))
        for (int k = 0; k < 4; ++k) visWeight_[k] = presetW[visPreset_][k];
    static const char* wNames[4] = { "Bass weight", "Mids weight", "Treble weight", "Beat weight" };
    for (int k = 0; k < 4; ++k)
    {
        static const char* wTips[4] = {
            "How strongly low frequencies (kick, bass lines) push the visuals. Raise it for punchy, heavy music.",
            "How strongly mid frequencies (vocals, guitars, snares) drive the visuals.",
            "How strongly high frequencies (hi-hats, cymbals, sparkle) drive the visuals.",
            "How strongly detected beats trigger flashes and pulses. Higher makes the scene hit on every kick." };
        if (Glass::SliderFloat(wNames[k], &visWeight_[k], 0.0f, 2.0f, "%.2fx")) visPreset_ = -1;   // custom mix
        Glass::Tip(wTips[k]);
    }

    Glass::Section("SCENE");
    const float rowH = em * 2.4f, icon = em * 1.75f;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    for (int i = 0; i < kVisSceneCount; ++i) {
        const VisSceneInfo& si = GetVisScene((VisScene)i);
        ImGui::PushID(i + 500);
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const float w = ImGui::GetContentRegionAvail().x;
        if (ImGui::InvisibleButton("scene", ImVec2(w, rowH))) { scene_ = (VisScene)i; sceneTitleT_ = 0; visCycleT_ = 0; }
        const bool hov = ImGui::IsItemHovered();
        Glass::Tip(si.blurb);
        const ImVec2 b(p.x + w, p.y + rowH);
        if ((int)scene_ == i) {
            dl->AddRectFilled(p, b, Glass::Alpha(sceneCol[i], 0.22f), em * 0.7f);
            dl->AddRect(p, b, Glass::Alpha(sceneCol[i], 0.55f), em * 0.7f, 0, 1.2f);
        } else if (hov) dl->AddRectFilled(p, b, IM_COL32(255, 255, 255, 14), em * 0.7f);
        IconSquare(dl, ImVec2(p.x + em * 0.35f, p.y + (rowH - icon) * 0.5f), icon, sceneCol[i], sceneGlyph[i]);
        const float tx = p.x + em * 0.35f + icon + em * 0.6f;
        dl->AddText(Glass::GetFonts().semibold, em, ImVec2(tx, p.y + em * 0.25f), IM_COL32(255, 255, 255, 240), si.name);
        char sub[64]; std::snprintf(sub, sizeof(sub), "GPU compute  \xC2\xB7  %s", si.metric);
        dl->AddText(nullptr, em * 0.82f, ImVec2(tx, p.y + em * 1.33f), IM_COL32(255, 255, 255, 125), sub);
        ImGui::SetCursorScreenPos(ImVec2(p.x, b.y + em * 0.15f));
        ImGui::Dummy(ImVec2(0, 0));
        ImGui::PopID();
    }
    Glass::ToggleRow("Auto-cycle scenes (30 s)", &visCycle_, true, "Switches to the next scene every 30 seconds so you can sit back and watch.");

    Glass::Section("LOOK");
    Glass::SliderFloat("Quality", &visQuality_, 0.0f, 2.0f, visQuality_ > 1.0f ? "%.2f  extreme" : "%.2f");
    Glass::Tip("Supersampling, iteration counts and sample budgets.\nAbove 1.0 is the extreme range (up to 36 samples per pixel), which costs GPU time.");
    Glass::SliderFloat("Resolution", &visRes_, 0.25f, 1.0f, "%.2fx");
    Glass::Tip("Internal render size relative to the window. Lower is faster but softer; the GPU cost scales with pixel count.");
    Glass::SliderFloat("Audio intensity", &visIntensity_, 0.0f, 2.0f, "%.2f");
    Glass::Tip("Overall gain on how hard the audio pushes the visuals, on top of the per-band weights.");
    Glass::ToggleRow("Spectrum bars", &visSpectrum_, true, "Overlays a frequency spectrum along the bottom of the scene.");
    if (!vis_.Finished()) Glass::Capsule("Compiling shaders...", Glass::kBlue);
    else if (!vis_.Ok()) Glass::Capsule(vis_.Error(), Glass::kRed);
}

// ---------------------------------------------------------------------------
// HUD: FPS counter and the big pause / resume button (bottom-right)
// ---------------------------------------------------------------------------
void App::UiHud()
{
    const float em = Glass::Em();
    const ImGuiIO& io = ImGui::GetIO();
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    const float d = em * 3.4f;                                    // button diameter
    ImGui::SetNextWindowPos(ImVec2(vp->Size.x - 18, vp->Size.y - 18), ImGuiCond_Always, ImVec2(1, 1));
    ImGui::Begin("##hud", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_AlwaysAutoResize |
                                   ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav);
    ImDrawList* dl = ImGui::GetWindowDrawList();

    // "Update available" chip: opens Settings > Updates.
    {
        const Updater::Status us = Updater::GetStatus();
        if (us.state == Updater::State::Available || us.state == Updater::State::Ready) {
            char t[64];
            std::snprintf(t, sizeof(t), us.state == Updater::State::Ready ? "Restart to update" : "Update %s",
                          us.latest.tag == "latest" ? "available" : us.latest.tag.c_str());
            ImGui::SetCursorPosY(ImGui::GetCursorPosY() + (d - ImGui::GetFrameHeight()) * 0.5f);
            Glass::Capsule(t, Glass::kBlue, true);
            if (ImGui::IsItemClicked()) { showSettings_ = true; settingsTab_ = 2; }
            Glass::Tip("A newer build is on GitHub. Click to see what's new and install it.");
            ImGui::SameLine(0, em * 0.6f);
            ImGui::SetCursorPosY(ImGui::GetCursorPosY() - (d - ImGui::GetFrameHeight()) * 0.5f);
        }
    }

    // FPS capsule: app frame rate (UI + display), colour-coded.
    char fps[64];
    std::snprintf(fps, sizeof(fps), "%.0f FPS  \xC2\xB7  %.1f ms", io.Framerate, 1000.0f / std::max(io.Framerate, 1.0f));
    const ImU32 fc = io.Framerate >= 100 ? Glass::kGreen : (io.Framerate >= 45 ? Glass::kYellow : Glass::kRed);
    const ImVec2 ts = ImGui::CalcTextSize(fps);
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const ImVec2 ca(p.x, p.y + (d - ts.y - em * 0.6f) * 0.5f), cb(ca.x + ts.x + em * 1.6f, ca.y + ts.y + em * 0.6f);
    dl->AddRectFilled(ca, cb, IM_COL32(16, 16, 22, 190), (cb.y - ca.y) * 0.5f);
    dl->AddRect(ca, cb, IM_COL32(255, 255, 255, 40), (cb.y - ca.y) * 0.5f);
    dl->AddCircleFilled(ImVec2(ca.x + em * 0.55f, (ca.y + cb.y) * 0.5f), em * 0.2f, fc);
    dl->AddText(ImVec2(ca.x + em * 0.95f, ca.y + em * 0.3f), IM_COL32_WHITE, fps);
    ImGui::Dummy(ImVec2(cb.x - ca.x, d));
    Glass::Tip("App frame rate: UI plus display, not the compute rate (see the Throughput panel). Green is 100+ FPS, yellow 45+, red below.");
    ImGui::SameLine(0, em * 0.6f);

    // Big round pause / resume button.
    const ImVec2 bp = ImGui::GetCursorScreenPos();
    if (ImGui::InvisibleButton("pause", ImVec2(d, d))) paused_ = !paused_;
    const bool hov = ImGui::IsItemHovered();
    Glass::Tip(paused_ ? "Resume (P)" : "Pause the picture (P): stops zoom, animation and the compute load so you can inspect a frame. Panels, settings, the benchmark and the labs all keep working.");
    const ImVec2 c(bp.x + d * 0.5f, bp.y + d * 0.5f);
    for (int i = 4; i >= 1; --i) dl->AddCircleFilled(ImVec2(c.x, c.y + 3), d * 0.5f + i * 2.0f, IM_COL32(0, 0, 0, 18));
    dl->AddCircleFilled(c, d * 0.5f, paused_ ? Glass::Alpha(Glass::kGreen, hov ? 1.0f : 0.9f) : IM_COL32(28, 28, 36, hov ? 240 : 215), 48);
    dl->AddCircle(c, d * 0.5f, IM_COL32(255, 255, 255, 60), 48, 1.5f);
    if (paused_) {                                                // play triangle
        const float r = d * 0.22f;
        dl->AddTriangleFilled(ImVec2(c.x - r * 0.7f, c.y - r), ImVec2(c.x - r * 0.7f, c.y + r), ImVec2(c.x + r * 1.05f, c.y), IM_COL32_WHITE);
    } else {                                                      // pause bars
        const float h = d * 0.22f, w = d * 0.09f, g = d * 0.07f;
        dl->AddRectFilled(ImVec2(c.x - g - w, c.y - h), ImVec2(c.x - g, c.y + h), IM_COL32_WHITE, w * 0.4f);
        dl->AddRectFilled(ImVec2(c.x + g, c.y - h), ImVec2(c.x + g + w, c.y + h), IM_COL32_WHITE, w * 0.4f);
    }
    ImGui::End();

    if (paused_ || benchRunning_) {                               // status banner, top centre: clear of the windows docked along the bottom
        ImDrawList* fg = ImGui::GetForegroundDrawList();
        const char* t = benchRunning_ ? "BENCHMARK RUNNING  \xC2\xB7  everything else is paused" : "PAUSED  \xC2\xB7  press P or the button to resume";
        const ImVec2 s2 = ImGui::CalcTextSize(t);
        const ImVec2 a(vp->Size.x * 0.5f - s2.x * 0.5f - em, 14.0f);
        const ImVec2 b(a.x + s2.x + em * 2, a.y + s2.y + em * 0.7f);
        fg->AddRectFilled(a, b, Glass::Alpha(benchRunning_ ? Glass::kOrange : Glass::kGreen, 0.85f), (b.y - a.y) * 0.5f);
        fg->AddText(ImVec2(a.x + em, a.y + em * 0.35f), IM_COL32(10, 20, 12, 255), t);
    }
}

// ---------------------------------------------------------------------------
// Controls
// ---------------------------------------------------------------------------
void App::UiControls()
{
    const float em = Glass::Em();
    const Tier active = ActiveTier();
    ImGui::SetNextWindowPos(ImVec2(14, 14), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSizeConstraints(ImVec2(em * 24, 0), ImVec2(em * 24, MaxHeightFor("SIMD Showcase", 14)));
    Glass::Begin("SIMD Showcase", nullptr, ImGuiWindowFlags_AlwaysAutoResize, nullptr, TierAccent(active));
    ImDrawList* dl = ImGui::GetWindowDrawList();
    {
        const ImVec2 back = ImGui::GetCursorPos();   // version capsule + settings gear up beside the title
        const float gd = em * 1.55f;
        const float vx = ImGui::GetWindowContentRegionMax().x - gd - em * 0.5f;
        ImGui::SetCursorPos(ImVec2(vx - ImGui::CalcTextSize("v" SIMD_SHOWCASE_VERSION).x - em * 1.6f, ImGui::GetStyle().WindowPadding.y + em * 0.35f));
        Glass::Capsule("v" SIMD_SHOWCASE_VERSION, Glass::kBlue);
        if (ImGui::IsItemClicked()) { showSettings_ = true; settingsTab_ = 3; }
        Glass::Tip("Version and build. Click for About, credits and system info.");
        ImGui::SetCursorPos(ImVec2(vx, ImGui::GetStyle().WindowPadding.y + em * 0.32f));
        const ImVec2 gp = ImGui::GetCursorScreenPos();
        if (ImGui::InvisibleButton("gear", ImVec2(gd, gd))) showSettings_ = !showSettings_;
        const bool gh = ImGui::IsItemHovered();
        Glass::Tip("Settings (S): display, performance, updates, credits.");
        {   // gear: a toothed ring
            const ImVec2 c(gp.x + gd * 0.5f, gp.y + gd * 0.5f);
            const ImU32 col = gh || showSettings_ ? IM_COL32_WHITE : IM_COL32(220, 220, 230, 200);
            const float r = gd * 0.30f;
            for (int k = 0; k < 8; ++k) {
                const float a = k * IM_PI / 4 + time_ * (gh ? 1.5f : 0.0f);
                const ImVec2 d(std::cos(a), std::sin(a)), n(-d.y, d.x);
                const float t0 = r * 0.85f, t1 = r * 1.45f, w = r * 0.28f;
                dl->AddQuadFilled(ImVec2(c.x + d.x * t0 - n.x * w, c.y + d.y * t0 - n.y * w), ImVec2(c.x + d.x * t1 - n.x * w, c.y + d.y * t1 - n.y * w),
                                  ImVec2(c.x + d.x * t1 + n.x * w, c.y + d.y * t1 + n.y * w), ImVec2(c.x + d.x * t0 + n.x * w, c.y + d.y * t0 + n.y * w), col);
            }
            dl->AddCircle(c, r * 0.78f, col, 24, r * 0.55f);
        }
        ImGui::SetCursorPos(back);
    }
    DrawHardwareCards(ImGui::GetContentRegionAvail().x, false);

    static const char* modes[] = { "Fractal", "Visualizer", "Demos" };
    int mode = demoMode_ ? 2 : (visMode_ ? 1 : 0);
    if (Glass::Segmented("mode", &mode, modes, 3, 0, "Fractal renders a Mandelbrot set on the chosen CPU or GPU path. Visualizer turns GPU compute into music-reactive scenes. Demos are interactive simulations: wind tunnel, path tracer and more (D).")) {
        visMode_ = mode == 1; demoMode_ = mode == 2; sceneTitleT_ = 0;
    }
    if (demoMode_) UiDemoControls();
    else if (visMode_) UiVisualizerControls();
    else {
    Glass::Section("ACCELERATOR");
    Glass::ToggleRow("Automatic: best enabled", &autoTier_, true, "Picks the fastest mode you've left switched on (A). Switch it off to pin a mode by clicking it and compare paths.");

    const float rowH = em * 2.4f, icon = em * 1.75f;
    ImGui::BeginChild("modes", ImVec2(0, (rowH + em * 0.15f) * 5), ImGuiChildFlags_None, ImGuiWindowFlags_NoBackground);
    {
        ImDrawList* cdl = ImGui::GetWindowDrawList();
        const float th = em * 1.35f, tw = th * 1.72f;
        for (int i = 0; i < kTierCount; ++i) {
            const Tier t = (Tier)i;
            const TierInfo& ti = GetTier(t);
            const bool sup = TierSupported(t, cpu_, caps_);
            const ImU32 acc = TierAccent(t);
            ImGui::PushID(i);
            const ImVec2 p = ImGui::GetCursorScreenPos();
            const float w = ImGui::GetContentRegionAvail().x;
            if (ImGui::InvisibleButton("row", ImVec2(w - tw - em * 0.6f, rowH)) && sup) { manualTier_ = t; autoTier_ = false; }
            const bool hov = ImGui::IsItemHovered();
            if (hov && Glass::TipBegin()) {
                ImGui::Text("%s  \xC2\xB7  %s  \xC2\xB7  %s", ti.name, ti.vendor, ti.year);
                Glass::Secondary("%s  |  %s", ti.lanes, ti.precision);
                ImGui::TextUnformatted(ti.blurb);
                if (TierIsFp64Gpu(t)) Glass::Secondary("Double precision: deeper zooms before pixels go blocky, at a fraction of the FP32 rate on consumer GPUs.");
                if (!sup) Glass::Secondary("Not available on this machine.");
                Glass::TipEnd();
            }
            const ImVec2 b(p.x + w, p.y + rowH);
            if (t == active) {
                cdl->AddRectFilled(p, b, Glass::Alpha(acc, 0.22f), em * 0.7f);
                cdl->AddRect(p, b, Glass::Alpha(acc, 0.55f), em * 0.7f, 0, 1.2f);
            } else if (hov) {
                cdl->AddRectFilled(p, b, IM_COL32(255, 255, 255, 14), em * 0.7f);
            }
            IconSquare(cdl, ImVec2(p.x + em * 0.35f, p.y + (rowH - icon) * 0.5f), icon, acc, TierGlyph(t), sup ? 1.0f : 0.35f);
            const float tx = p.x + em * 0.35f + icon + em * 0.6f;
            cdl->AddText(Glass::GetFonts().semibold, em, ImVec2(tx, p.y + em * 0.25f), IM_COL32(255, 255, 255, sup ? 240 : 110), ti.name);
            char sub[96];
            if (sup) std::snprintf(sub, sizeof(sub), "%s  \xC2\xB7  %s", ti.year, ti.lanes);
            else std::snprintf(sub, sizeof(sub), "%s  \xC2\xB7  not on this machine", ti.year);
            cdl->AddText(nullptr, em * 0.82f, ImVec2(tx, p.y + em * 1.33f), IM_COL32(255, 255, 255, sup ? 125 : 70), sub);
            if (t == active) {   // live "engaged" dot
                const float k = 0.5f + 0.5f * std::sin(time_ * 4.0f);
                cdl->AddCircleFilled(ImVec2(p.x + em * 0.35f + icon - 2, p.y + (rowH - icon) * 0.5f + 2), em * 0.22f + k * 1.5f, Glass::kGreen);
            }
            ImGui::SetCursorScreenPos(ImVec2(b.x - tw - em * 0.3f, p.y + (rowH - th) * 0.5f));
            Glass::Toggle("en", &enabled_[i], sup);
            Glass::Tip("Include this mode when Automatic picks the fastest one. Switch off to skip it in auto and the benchmark.");
            ImGui::SetCursorScreenPos(ImVec2(p.x, b.y + em * 0.15f));
            ImGui::Dummy(ImVec2(0, 0));
            ImGui::PopID();
        }
    }
    ImGui::EndChild();

    Glass::Section("THREADS");
    // Which cores may run work: big/small (hybrid CPUs) and SMT / Hyper-Threading.
    Glass::Secondary(cpu_.hybrid ? "Cores" : "Cores  (not a hybrid CPU: all cores are the same type)");
    static const char* coreOpts[] = { "All", "Big (P)", "Small (E)" };
    if (cpu_.hybrid && !benchRunning_) Glass::Segmented("cores", &coreSel_, coreOpts, 3, 0, "Which cores may run work. Big (P) cores are fast and wide; Small (E) cores are efficient. Compare them to see the performance gap.");
    if (!cpu_.hybrid) coreSel_ = 0;
    Glass::ToggleRow(cpu_.vendor == "GenuineIntel" ? "Hyper-Threading" : "SMT (2 threads per core)", &smt_, !benchRunning_,
                     "SMT: two threads share one core's execution units. Off = one thread per physical core. Compare to see how much the second thread helps.");
    const int maxThreads = (int)AllowedCpus().size();
    threads_ = std::clamp(threads_, 1, maxThreads);
    Glass::SliderInt("Threads", &threads_, 1, maxThreads, "%d", false, !benchRunning_);
    Glass::Tip("Worker threads rendering tiles in parallel. Scaling is near-linear until you run out of physical cores, then SMT adds a smaller bonus.");
    Glass::Secondary("Affinity");
    static const char* pins[] = { "OS", "Spread", "Packed" };
    if (!benchRunning_) Glass::Segmented("aff", &pinMode_, pins, 3, 0, "Thread pinning. OS lets Windows schedule freely; Spread puts one thread per core first; Packed fills SMT siblings and neighbours. Matters for caches and SMT.");
    Glass::Secondary("ILP interleave");
    static const char* ilp[] = { "x1", "x2", "x4" };
    int ilpIdx = unroll_ == 4 ? 2 : (unroll_ == 2 ? 1 : 0);
    if (Glass::Segmented("ilp", &ilpIdx, ilp, 3, 0, "Instruction-level parallelism: independent vector chains per loop. One chain is latency-bound; several keep the FMA pipes full by hiding dependency latency.") && !benchRunning_) unroll_ = ilpIdx == 2 ? 4 : (ilpIdx == 1 ? 2 : 1);

    UiFractalOptions(1);
    UiFractalOptions(2);

    Glass::Section("VIEW");
    Glass::ToggleRow("Auto iterations", &autoIter_, true, "Raises the iteration cap as you zoom in, since deeper views need more iterations to resolve detail.");
    Glass::SliderInt("Iterations", &maxIter_, 32, 8000, "%d", true, !autoIter_);
    Glass::Tip("Maximum iterations per pixel. More means finer detail near the set's edge but proportionally more work.");
    Glass::SliderFloat("Resolution", &resScale_, 0.25f, 1.0f, "%.2fx");
    Glass::Tip("Render size relative to the window. Lower is faster but softer; work scales with pixel count.");
    Glass::ToggleRow("Auto zoom", &autoZoom_, true, "Keeps zooming into the set. Eventually the precision limit of the chosen mode shows up as blocky pixels (Space).");
    Glass::SliderFloat("Zoom speed", &zoomSpeed_, 0.05f, 1.5f, "%.2f", false, autoZoom_);
    Glass::Tip("How fast Auto zoom dives. Available when Auto zoom is on.");
    Glass::ToggleRow("Tile heatmap", &showTiles_, true, "Colours each tile by the thread that rendered it, showing how work is shared across cores (T).");
    if (Glass::Button("Reset view", false, ImGui::GetContentRegionAvail().x)) { cx_ = -0.743643887037151; cy_ = 0.131825904205330; span_ = 3.5; }
    Glass::Tip("Jump back to the starting view of the Mandelbrot set.");
    }   // fractal-bench controls

    Glass::Section("PANELS");
    const float tileW = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
    const ImVec2 ts(tileW, em * 2.6f);
    Glass::Tile("Features", "F", &showWall_, ts, Glass::kGreen);  Glass::Tip("Feature wall: every CPU instruction-set extension this machine supports, and which ones the current mode uses."); ImGui::SameLine();
    Glass::Tile("Benchmark", "B", &showBench_, ts, Glass::kOrange); Glass::Tip("Runs every supported mode on a fixed scene and ranks them against scalar code (B).");
    Glass::Tile("Badges", "G", &showGallery_, ts, Glass::kPurple); Glass::Tip("Gallery of a badge per mode. Click a supported one to engage it."); ImGui::SameLine();
    Glass::Tile("Lab", "L", &showLab_, ts, Glass::kPink); Glass::Tip("Extensions Lab: oddball extensions doing the job they were designed for, against portable C++ (L).");
    Glass::Tile("Low-Precision Lab", "Q", &showPrec_, ImVec2(ImGui::GetContentRegionAvail().x, ts.y), Glass::kYellow);
    Glass::Tip("Tensor-core matrix multiplies from TF32 down to FP4, and how deep each GPU fractal precision can zoom (Q).");
    if (Glass::ToggleRow("Tooltips", &Glass::tooltipsEnabled, true, "Show these explanations when you hover a control.")) ImGui::MarkIniSettingsDirty();
    ImGui::Dummy(ImVec2(0, em * 0.2f));
    ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 0.78f);
    Glass::Secondary("1-9, 0 modes  \xC2\xB7  A auto  \xC2\xB7  Space zoom  \xC2\xB7  T tiles  \xC2\xB7  B bench  \xC2\xB7  L lab  \xC2\xB7  Q low-prec  \xC2\xB7  S settings");
    ImGui::PopFont();
    (void)dl;
    Glass::End();
}

// ---------------------------------------------------------------------------
// Throughput
// ---------------------------------------------------------------------------
void App::UiStats()
{
    const float em = Glass::Em();
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    const TierInfo& ti = GetTier(shownTier_);
    const ImU32 acc = TierAccent(shownTier_);
    ImGui::SetNextWindowPos(ImVec2(vp->Size.x * 0.5f, 14), ImGuiCond_FirstUseEver, ImVec2(0.5f, 0));
    ImGui::SetNextWindowSizeConstraints(ImVec2(em * 22, 0), ImVec2(em * 22, MaxHeightFor("Throughput", 14)));
    const bool vis = visMode_ && !benchRunning_;
    char sub[128];
    if (demoMode_ && !benchRunning_) {
        std::snprintf(sub, sizeof(sub), "%s", demoStats_.subtitle.empty() ? "Demos" : demoStats_.subtitle.c_str());
        Demos::Demo* dd = demos_.Cur();
        Glass::Begin("Throughput", nullptr, ImGuiWindowFlags_AlwaysAutoResize, sub, dd ? dd->GetInfo().accent : acc);
        UiDemoStats();
        Glass::End();
        return;
    }
    if (vis) std::snprintf(sub, sizeof(sub), "Visualizer  \xC2\xB7  %s  \xC2\xB7  D3D11 compute", GetVisScene(scene_).name);
    else std::snprintf(sub, sizeof(sub), "%s  \xC2\xB7  %s  \xC2\xB7  %s", ti.name, ti.lanes, ti.precision);
    Glass::Begin("Throughput", nullptr, ImGuiWindowFlags_AlwaysAutoResize, sub, acc);

    const float cw = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
    char v[32];
    std::snprintf(v, sizeof(v), lastGiter_ >= 100 ? "%.0f" : "%.2f", lastGiter_);
    Glass::StatCard(vis ? "GPU RATE" : "ITERATIONS", v, vis ? "fps" : "G/s", acc, cw);
    Glass::Tip(vis ? "How many frames per second the GPU could produce for this scene." : "Billions of Mandelbrot iterations per second: the raw throughput of the chosen mode, the headline number for comparing SIMD widths."); ImGui::SameLine();
    std::snprintf(v, sizeof(v), "%.0f", lastGiter_ * 8.0);
    if (vis) { std::snprintf(v, sizeof(v), "%.0f", bands_.level * 100.0f); Glass::StatCard("AUDIO LEVEL", v, "%", Glass::kOrange, cw); Glass::Tip("Current loudness of the captured audio."); }
    else { Glass::StatCard("COMPUTE", v, "GFLOP/s", Glass::kOrange, cw); Glass::Tip("Estimated floating-point operations per second (about 8 per iteration). Compare with your CPU's or GPU's theoretical peak."); }
    std::snprintf(v, sizeof(v), lastMs_ >= 10 ? "%.1f" : "%.2f", lastMs_);
    Glass::StatCard(vis ? "GPU TIME" : "FRAME", v, "ms", Glass::kTeal, cw);
    Glass::Tip(vis ? "Time the GPU spent on the last frame of this scene." : "Time to compute one full frame. Lower is better; this is what the SIMD width and thread count shrink."); ImGui::SameLine();
    std::snprintf(v, sizeof(v), "%.0f", lastMpix_);
    Glass::StatCard("PIXELS", v, "Mpix/s", Glass::kPurple, cw);
    Glass::Tip("Millions of pixels finished per second. Differs from iterations because deep pixels need more iterations than shallow ones.");

    float hmax = 0;
    for (float h : history_) hmax = std::max(hmax, h);
    Glass::AreaChart(history_.data(), (int)history_.size(), histPos_, hmax * 1.15f + 0.01f, ImVec2(ImGui::GetContentRegionAvail().x, em * 3.2f), acc);
    Glass::Tip("Recent throughput over time. Dips usually mean a heavier view, a mode switch or a throttling clock.");

    const double pixelStep = span_ / std::max(64.0f, winW_ * resScale_);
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
    Glass::End();
}

// ---------------------------------------------------------------------------
// Feature wall
// ---------------------------------------------------------------------------
void App::UiFeatureWall()
{
    const float em = Glass::Em();
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(ImVec2(vp->Size.x - 14, em * 7), ImGuiCond_FirstUseEver, ImVec2(1, 0));
    ImGui::SetNextWindowSizeConstraints(ImVec2(em * 24, 0), ImVec2(em * 24, MaxHeightFor("Feature Wall", em * 7, em * 4.2f)));
    char sub[96]; std::snprintf(sub, sizeof(sub), "%s  \xC2\xB7  AVX10 version %d", cpu_.vendor.c_str(), cpu_.avx10Version);
    Glass::Begin("Feature Wall", &showWall_, ImGuiWindowFlags_AlwaysAutoResize, sub, Glass::kGreen);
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
    Glass::End();
}

// ---------------------------------------------------------------------------
// Benchmark
// ---------------------------------------------------------------------------
void App::UiBenchmark()
{
    const float em = Glass::Em();
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(ImVec2(vp->Size.x * 0.5f, vp->Size.y - 14), ImGuiCond_FirstUseEver, ImVec2(0.5f, 1));
    ImGui::SetNextWindowSize(ImVec2(em * 32, em * 26), ImGuiCond_FirstUseEver);
    char sub[128];
    std::snprintf(sub, sizeof(sub), "Fixed scene %dx%d  \xC2\xB7  %d iterations  \xC2\xB7  best of %d  \xC2\xB7  ILP x%d", kBenchW, kBenchH, kBenchIter, kBenchReps, unroll_);
    Glass::Begin("Benchmark", &showBench_, 0, sub, Glass::kOrange);

    if (!benchRunning_) {
        if (Glass::Button("Run all modes", true, em * 9, Glass::kOrange)) BenchStart();
        Glass::Tip("Renders one fixed scene in every supported mode, best of several runs, and ranks them against scalar code. Results are comparable across machines.");
    } else {
        if (Glass::Button("Stop", true, em * 9, Glass::kRed)) { benchRunning_ = false; benchStatus_ = "Stopped."; appliedThreads_ = -1; }
        Glass::Tip("Abort the benchmark and keep the results so far.");
        ImGui::SameLine();
        char prog[48]; std::snprintf(prog, sizeof(prog), "%d / %d", (int)benchIdx_ + 1, (int)benchQueue_.size());
        ImGui::SetCursorPosY(ImGui::GetCursorPosY() + em * 0.3f);
        Glass::Capsule(prog, Glass::kOrange);
    }
    Glass::ToggleRow("Include single-thread pass", &benchSingleThread_, !benchRunning_, "Also runs each CPU mode on one thread, to isolate SIMD width from thread scaling.");
    if (!benchStatus_.empty()) Glass::Secondary("%s", benchStatus_.c_str());

    double scalar1 = 0, best = 0;
    for (auto& r : benchResults_) {
        if (r.tier == Tier::Scalar && (r.threads == 1 || scalar1 == 0)) scalar1 = r.giter;
        best = std::max(best, r.giter);
    }
    ImGui::BeginChild("results", ImVec2(0, -em * 2.6f), ImGuiChildFlags_None, ImGuiWindowFlags_NoBackground);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    for (auto& r : benchResults_) {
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
    if (!imported_.empty()) {
        Glass::Section("BEST G ITER/S PER MACHINE");
        const int cols = std::min<int>(1 + (int)imported_.size(), IMGUI_TABLE_MAX_COLUMNS);
        const int maxMachines = cols - 1;
        if (ImGui::BeginTable("cmp", cols, ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_ScrollX)) {
            ImGui::TableSetupColumn("Mode");
            int mc = 0;
            for (auto& [cpu, _] : imported_) { if (mc++ >= maxMachines) break; ImGui::TableSetupColumn(cpu.c_str()); }
            ImGui::TableHeadersRow();
            for (int i = 0; i < kTierCount; ++i) {
                bool any = false;
                mc = 0;
                for (auto& [cpu, m] : imported_) { if (mc++ >= maxMachines) break; if (m.count(i)) any = true; }
                if (!any) continue;
                ImGui::TableNextRow();
                ImGui::TableNextColumn(); ImGui::TextUnformatted(GetTier((Tier)i).name);
                mc = 0;
                for (auto& [cpu, m] : imported_) {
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
    ImGui::BeginDisabled(benchRunning_ || benchResults_.empty());
    if (Glass::Button("Export CSV")) BenchExport();
    Glass::Tip("Save these results to a CSV file so you can compare machines later.");
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (Glass::Button("Compare machines")) BenchImport();
    Glass::Tip("Load CSVs exported on other computers and show their best results side by side.");
    Glass::End();
}

// ---------------------------------------------------------------------------
// Badge gallery
// ---------------------------------------------------------------------------
void App::UiGallery()
{
    const float em = Glass::Em();
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(ImVec2(vp->Size.x * 0.5f, vp->Size.y * 0.5f), ImGuiCond_FirstUseEver, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(em * 46, em * 40), ImGuiCond_FirstUseEver);
    Glass::Begin("Badge Gallery", &showGallery_, 0, "Hover to tilt. Click a supported mode to engage it.", Glass::kPurple);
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
    Glass::End();
}

// ---------------------------------------------------------------------------
// Extensions Lab
// ---------------------------------------------------------------------------
void App::UiLab()
{
    const float em = Glass::Em();
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(ImVec2(vp->Size.x * 0.5f, vp->Size.y * 0.5f), ImGuiCond_FirstUseEver, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(em * 50, em * 36), ImGuiCond_FirstUseEver);
    Glass::Begin("Extensions Lab", &showLab_, 0,
                 "Each oddball extension doing the job it was designed for, against portable C++. Single-threaded, results verified.",
                 Glass::kPink);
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
    Glass::End();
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

void App::UiPrecisionLab()
{
    const float em = Glass::Em();
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(ImVec2(vp->Size.x * 0.5f, vp->Size.y * 0.5f), ImGuiCond_FirstUseEver, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(em * 54, std::min(em * 52, vp->Size.y - 40)), ImGuiCond_FirstUseEver);
    Glass::Begin("Low-Precision Lab", &showPrec_, 0,
                 "Tensor-core matrix multiplies from TF32 down to 4-bit floats, checked against a CPU reference. FP32 accumulate.",
                 Glass::kYellow);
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
    const double width = std::max(64.0f, winW_ * resScale_);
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
    Glass::End();
}
