// D3D12.2 Work Graphs (SM 6.8) GPU-Driven Procedural Fracture & Cascade Lab
// Real multi-node Work Graphs pipeline (NodeEmit -> NodeFracture -> NodeSpark) via ID3D12GraphicsCommandList10,
// with identical Compute Fallback (cs_6_6 / D3D11 cs_5_0) and automatic SIMD_D3D12_KILL lost-device recovery.
#include <d3d11_4.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "demo.h"
#include "demo_gpu.h"
#include "demo_gpu12.h"
#include "demo_shaders.h"
#include "demo_ui.h"
#include "../glass_ui.h"

namespace {

using Microsoft::WRL::ComPtr;

constexpr float kPi = 3.14159265359f;
constexpr uint32_t kMaxCores = 4096u;
constexpr uint32_t kMaxFracQueue = 32768u;
constexpr uint32_t kMaxSparkQueue = 262144u;
constexpr uint32_t kCoreStride = 48u;
constexpr uint32_t kFracStride = 32u;
constexpr uint32_t kSparkStride = 16u;
constexpr uint32_t kCounterBytes = 32u; // 8 uints

struct V3 {
    float x = 0, y = 0, z = 0;
    V3() = default;
    V3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    V3 operator+(V3 o) const { return { x + o.x, y + o.y, z + o.z }; }
    V3 operator-(V3 o) const { return { x - o.x, y - o.y, z - o.z }; }
    V3 operator*(float s) const { return { x * s, y * s, z * s }; }
};
float Dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 Cross(V3 a, V3 b) { return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x }; }
float Len(V3 a) { return std::sqrt(Dot(a, a)); }
V3 Norm(V3 a) { const float l = Len(a); return l > 1e-8f ? a * (1.0f / l) : V3(0, 1, 0); }

// Matches WgCB in workgraph.hlsl (160 bytes)
struct WgCB {
    float camR0[4];
    float camR1[4];
    float camR2[4];
    float camR3[4];
    float camPos[4];
    float impulse[4];
    float simParams[4];
    float viewParams[4];
    uint32_t counts[4];
    float audioParams[4];
    float postParams[4];
};
static_assert(sizeof(WgCB) == 176, "WgCB size");

struct CpuEmitRecord {
    uint32_t dispatchGrid[3];
    uint32_t coreCount;
};

struct PresetDef {
    const char* key;
    const char* name;
    const char* desc;
    float yaw, pitch, dist, fov;
    float drive, amp, shardScale, decay, glow, exposure;
    int cores;
};

const PresetDef kPresets[] = {
    { "crystal", "Crystal Shatter",
      "Faceted 3D geodesic crystal shells fracturing along cleavage planes with cyan-sapphire prism shards.",
      0.38f, 0.22f, 7.6f, 44.0f,
      1.10f, 1.15f, 1.05f, 0.60f, 0.35f, -0.35f, 1536 },
    { "chain", "Chain Reaction",
      "Unstable plasma reactor cores detonating in cascading shockwaves and branching arc filaments.",
      0.22f, 0.30f, 7.8f, 45.0f,
      1.25f, 1.25f, 1.10f, 0.64f, 0.40f, -0.35f, 1536 },
    { "supernova", "Supernova Cascade",
      "Collapsing stellar accretion disk & bipolar jets amplifying relativistic shock tendrils and plasma ejecta.",
      0.55f, 0.34f, 8.2f, 46.0f,
      1.35f, 1.35f, 1.15f, 0.66f, 0.42f, -0.35f, 2048 },
    { "lightning", "Fractal Lightning",
      "High-voltage 3D dielectric breakdown with stepped-leader Lichtenberg forks and ionized corona sparks.",
      0.15f, 0.16f, 7.6f, 46.0f,
      1.30f, 1.25f, 1.18f, 0.58f, 0.38f, -0.30f, 1536 },
};
constexpr int kPresetCount = (int)(sizeof(kPresets) / sizeof(kPresets[0]));

struct XPingPong {
    Demos::XTex t[2];
    int cur = 0;
    bool Create(Demos::XCompute& xc, int w, int h, DXGI_FORMAT fmt)
    {
        cur = 0;
        return xc.Create(t[0], w, h, fmt) && xc.Create(t[1], w, h, fmt);
    }
    void Release(Demos::XCompute& xc) { xc.Release(t[0]); xc.Release(t[1]); }
    Demos::XTex& Src() { return t[cur]; }
    Demos::XTex& Dst() { return t[cur ^ 1]; }
    void Swap() { cur ^= 1; }
    int W() const { return t[0].w; }
    int H() const { return t[0].h; }
};

class WorkGraphDemo : public Demos::Demo {
public:
    WorkGraphDemo() { SelectPreset(0, true); }

    const Demos::Info& GetInfo() const override
    {
        static const Demos::Info i{
            "workgraph", "Work Graphs Lab", "WG",
            "D3D12.2 Work Graphs (SM 6.8) GPU-driven procedural fracture & cascade with dynamic multi-node amplification and D3D11 compute fallback.",
            Glass::kTeal
        };
        return i;
    }

    bool WantsGpu12() const override { return true; }

    void Init(const Demos::Context& c) override
    {
        c_ = c;
        xc_.Init(c);
        timer_.Create(c.dev);

        std::vector<Demos::XShaders::Entry> entries = {
            { "CSInitCores", &kInitCores_ },
            { "CSEmitFallback", &kEmitFb_ },
            { "CSFractureFallback", &kFracFb_ },
            { "CSSparkFallback", &kSparkFb_ },
            { "CSResolve", &kResolve_ },
        };
        shaders_.Start(c.dev, c.gpu12, "workgraph", std::move(entries));
    }

    void Shutdown() override
    {
        FlushLog();
        shaders_.Join();
        for (Demos::XKernel* k : { &kInitCores_, &kEmitFb_, &kFracFb_, &kSparkFb_, &kResolve_ })
            Demos::XShaders::Release(*k);
        ReleaseWorkGraph();
        ReleaseResources();
        ReleaseStaging11();
        xc_.Shutdown();
        timer_.Release();
    }

    bool Ready() const override
    {
        if (!ok_) return false;
        if (Want12()) {
            if (!shaders_.Done12()) return false;
            if (shaders_.Ready12()) return true;
        }
        return shaders_.Ready11();
    }

    const char* Status() const override
    {
        if (!ok_) return "Work Graphs resource creation failed";
        if (shaders_.Failed11()) return "Shader compile failed";
        return "Compiling Work Graphs & compute shaders...";
    }

    ID3D11ShaderResourceView* Frame(const Demos::FrameArgs& a) override
    {
        if (!Ready()) return nullptr;

        Demos::Gpu12* want = Want12() && shaders_.Ready12() ? c_.gpu12 : nullptr;
        if (want != xc_.G()) SwitchApi(want);

        const float rs = std::clamp(resScale_, 0.50f, 1.00f);
        const int w = std::clamp((int)(a.width * rs), 64, 4096);
        const int h = std::clamp((int)(a.height * rs), 64, 4096);

        if (a.width > 0 && a.height > 0 && a.safe.x1 > a.safe.x0 && a.safe.y1 > a.safe.y0) {
            safeShiftX_ = (0.5f * (a.safe.x0 + a.safe.x1) - 0.5f * (float)a.width) * rs;
            safeShiftY_ = (0.5f * (a.safe.y0 + a.safe.y1) - 0.5f * (float)a.height) * rs;
        } else {
            safeShiftX_ = 0.0f;
            safeShiftY_ = 0.0f;
        }

        if (trail_.W() != w || trail_.H() != h || !out_.w || !coreBuf_.count) {
            if (!EnsureResources(w, h)) {
                if (!xc_.D3D12()) { ok_ = false; return nullptr; }
                api_ = 0;
                SwitchApi(nullptr);
                if (!EnsureResources(w, h)) { ok_ = false; return nullptr; }
            }
        }

        HandleInput(a, w, h);

        const bool paused = a.paused && !a.refresh;
        if (paused && !coresDirty_ && !forceDraw_) return out_.Srv();

        if (xc_.D3D12() && wantWg_ && !wgAttempted_) {
            InitWorkGraph();
        }

        PollCounters();

        const float dt = a.paused ? 0.0f : std::min(a.dt, 0.05f);
        if (!a.paused) {
            simTime_ += dt;
            impulseTimer_ = std::max(0.0f, impulseTimer_ - dt);
            if (impulseTimer_ <= 0.0f) impulseStrength_ = 0.0f;
        }

        const float audioBoost = std::clamp(a.audio.beat * 0.8f + a.audio.bass * 0.5f, 0.0f, 1.5f);
        const WgCB cb = MakeCB(w, h, dt, audioBoost);

        if (UsingWorkGraphs()) {
            if (!RunWorkGraphFrame(w, h, cb)) {
                // If Work Graph submission failed or device lost, fall back cleanly on next check
                if (c_.gpu12 && c_.gpu12->Lost()) {
                    SwitchApi(nullptr);
                    return out_.Srv();
                }
                ReleaseWorkGraph();
                wgAvailable_ = false;
            }
        }

        if (!UsingWorkGraphs()) {
            if (!RunFallbackFrame(w, h, cb)) {
                if (xc_.D3D12() && c_.gpu12 && c_.gpu12->Lost()) {
                    SwitchApi(nullptr);
                }
                return out_.Srv();
            }
        }

        forceDraw_ = false;
        ++frameIdx_;
        const double msLog = UsingWorkGraphs() ? wgMs_ : xc_.TimerMs(0, timer_);
        log_.Add(msLog);
        return out_.Srv();
    }

    void Ui(Demos::Pane pane) override
    {
        if (pane == Glass::kQuick) {
            const float gap = ImGui::GetStyle().ItemSpacing.x;
            const float bw = (ImGui::GetContentRegionAvail().x - gap) * 0.5f;
            for (int i = 0; i < kPresetCount; ++i) {
                if (i % 2) ImGui::SameLine(0, gap);
                ImGui::PushID(i);
                if (Glass::Button(kPresets[i].name, preset_ == i, bw)) SelectPreset(i, true);
                Glass::Tip(kPresets[i].desc);
                ImGui::PopID();
            }
            ImGui::PushTextWrapPos(0);
            Glass::Secondary("%s", kPresets[preset_].desc);
            ImGui::PopTextWrapPos();

            if (Glass::Button("Trigger Shatter Impulse", true, ImGui::GetContentRegionAvail().x, Glass::kTeal)) {
                TriggerCenterImpulse(3.2f);
            }
            Glass::Tip("Inject a 3D radial shockwave to trigger dynamic multi-node work amplification.");

            Glass::SliderInt("Primary cores", &coreCount_, 256, (int)kMaxCores, "%d", true);
            Glass::Tip("Initial NodeEmit core threads. Each core dynamically emits 0..6 fracture records.");
            Glass::SliderFloat("Amplification", &ampScale_, 0.25f, 2.00f, "%.2fx");
            Glass::Tip("Dynamic work amplification multiplier across NodeEmit -> NodeFracture -> NodeSpark.");
            if (Glass::SliderFloat("Exposure", &exposure_, -2.0f, 2.5f, "%+.2f EV")) forceDraw_ = true;

            Demos::Readout("Backend", UsingWorkGraphs() ? "D3D12.2 Work Graphs" : (xc_.D3D12() ? "D3D12 Compute" : "D3D11 Compute"));
            Demos::Readout("Amplified", "%u rec/frame", lastTotalRecords_);
        } else if (pane == Glass::kMain) {
            if (Glass::Section("CASCADE SIMULATION", true)) {
                Glass::SliderFloat("Stress / Drive", &driveRate_, 0.20f, 2.50f, "%.2fx");
                Glass::Tip("Rate at which primary cores accumulate stress toward fracture thresholds.");
                Glass::SliderFloat("Shard scale", &shardScale_, 0.40f, 2.00f, "%.2fx");
                Glass::SliderFloat("Trail persistence", &trailDecay_, 0.00f, 0.90f, "%.2f");
                Glass::SliderFloat("Bloom glow", &glowStrength_, 0.00f, 1.20f, "%.2f");
                if (Glass::Button("Reset simulation", false, ImGui::GetContentRegionAvail().x)) Reset();
            }
            if (Glass::Section("CAMERA", true)) {
                if (Glass::SliderFloat("Field of view", &fov_, 24.0f, 85.0f, "%.0f deg")) forceDraw_ = true;
                if (Glass::Button("Reset camera", false, ImGui::GetContentRegionAvail().x)) { ResetCamera(); forceDraw_ = true; }
                ImGui::PushTextWrapPos(0);
                Glass::Secondary("Left-click = shatter impulse, drag = orbit, scroll wheel = zoom.");
                ImGui::PopTextWrapPos();
            }
        } else if (pane == Glass::kLook) {
            if (Glass::Section("TONEMAPPING & EXPOSURE", true)) {
                static const char* const kToneNames[3] = { "ACES", "AgX", "HDR" };
                if (Glass::Segmented("tonemap", &tonemap_, kToneNames, 3, 0,
                    "ACES: punchy filmic curve. AgX: preserves saturated cyan/violet/gold hues in dense lightning & crystal sparks. HDR: extended highlight shoulder.")) {
                    forceDraw_ = true;
                }
                if (Glass::SliderFloat("Exposure", &exposure_, -2.0f, 2.5f, "%+.2f EV")) forceDraw_ = true;
                Glass::Tip("Brightness in photographic stops.");
                if (Glass::SliderFloat("Highlight shoulder", &shoulder_, 0.5f, 2.5f, "%.2fx")) forceDraw_ = true;
                Glass::Tip("Highlight compression knee / headroom. Higher values preserve detail in intense lightning cores and fracture cascades.");
            }
        } else if (pane == Glass::kEngine) {
            if (Glass::Section("WORK GRAPH ENGINE", true)) {
                Demos::ApiSelector(c_.gpu12, xc_.G(), &api_);
                if (c_.gpu12) {
                    ImGui::PushTextWrapPos(0);
                    if (UsingWorkGraphs()) {
                        Glass::Capsule("D3D12.2 Work Graphs Tier 1.0 (SM 6.8)", Glass::kGreen);
                    } else if (xc_.D3D12()) {
                        Glass::Capsule("D3D12.2 Compute Fallback (SM 6.6)", Glass::kTeal);
                    } else {
                        Glass::Capsule("D3D11 Compute Fallback (cs_5_0)", Glass::kOrange);
                    }
                    ImGui::PopTextWrapPos();
                    if (c_.gpu12->Caps().workGraphsTier >= 10 && xc_.D3D12()) {
                        if (Glass::ToggleRow("Use SM 6.8 Work Graphs", &wantWg_, true,
                                             "Toggle between real ID3D12GraphicsCommandList10::DispatchGraph and cs_6_6 Compute Fallback")) {
                            forceDraw_ = true;
                        }
                    }
                }
                Glass::SliderFloat("Resolution", &resScale_, 0.50f, 1.00f, "%.2fx");
                if (Glass::Section("NODE GRAPH TELEMETRY", true)) {
                    Demos::Readout("NodeEmit [broadcast]", "%u cores", lastEmitCount_);
                    Demos::Readout("NodeFracture [thread]", "%u shards", lastFracCount_);
                    Demos::Readout("NodeSpark [thread]", "%u sparks", lastSparkCount_);
                    if (UsingWorkGraphs() && wgBackingSize_ > 0) {
                        Demos::Readout("Backing memory", "%.1f KB", (double)wgBackingSize_ / 1024.0);
                    }
                }
            }
        }
    }

    void Settings(Demos::SettingsIO& io) override
    {
        int preset = preset_;
        io.Int("api", api_);
        io.Int("preset", preset);
        io.Bool("wantwg", wantWg_);
        io.Int("cores", coreCount_);
        io.Float("amp", ampScale_);
        io.Float("drive", driveRate_);
        io.Float("shard", shardScale_);
        io.Float("decay", trailDecay_);
        io.Float("glow", glowStrength_);
        io.Float("expo", exposure_);
        io.Int("tonemap", tonemap_);
        io.Float("shoulder", shoulder_);
        io.Float("res", resScale_);
        io.Float("yaw", yaw_);
        io.Float("pitch", pitch_);
        io.Float("dist", dist_);
        io.Float("fov", fov_);
        if (io.Loading()) {
            api_ = std::clamp(api_, 0, 1);
            preset = std::clamp(preset, 0, kPresetCount - 1);
            coreCount_ = std::clamp(coreCount_, 256, (int)kMaxCores);
            ampScale_ = std::clamp(ampScale_, 0.25f, 2.00f);
            driveRate_ = std::clamp(driveRate_, 0.20f, 2.50f);
            shardScale_ = std::clamp(shardScale_, 0.40f, 2.00f);
            trailDecay_ = std::clamp(trailDecay_, 0.00f, 0.90f);
            glowStrength_ = std::clamp(glowStrength_, 0.00f, 1.20f);
            exposure_ = std::clamp(exposure_, -2.0f, 2.5f);
            tonemap_ = std::clamp(tonemap_, 0, 2);
            shoulder_ = std::clamp(shoulder_, 0.5f, 2.5f);
            resScale_ = std::clamp(resScale_, 0.50f, 1.00f);
            pitch_ = std::clamp(pitch_, -1.2f, 1.2f);
            dist_ = std::clamp(dist_, 2.2f, 16.0f);
            fov_ = std::clamp(fov_, 24.0f, 85.0f);
            if (preset != preset_) {
                preset_ = preset;
                coresDirty_ = true;
            }
            forceDraw_ = true;
        }
    }

    void GetStats(Demos::Stats& s) const override
    {
        const bool wg = UsingWorkGraphs();
        const double simMs = wg ? wgMs_ : xc_.TimerMs(0, timer_);
        const double resMs = xc_.D3D12() ? xc_.TimerMs(1, timer_) : 0.0;
        const double totalMs = simMs + resMs;
        const double ampRatio = lastEmitCount_ > 0
            ? (double)(lastFracCount_ + lastSparkCount_) / (double)lastEmitCount_
            : 0.0;
        const double mrecPerSec = (lastTotalRecords_ > 0 && simMs > 0.001)
            ? (double)lastTotalRecords_ / (simMs * 1000.0)
            : 0.0;

        char b[64];
        std::snprintf(b, sizeof b, "%.2f", simMs);
        s.cards[0] = {
            wg ? "GRAPH TIME" : "COMPUTE TIME", b, "ms",
            wg ? "GPU execution time of ID3D12GraphicsCommandList10::DispatchGraph (NodeEmit -> NodeFracture -> NodeSpark)."
               : "GPU execution time of the 3-pass Compute Fallback (Emit -> Fracture -> Spark)."
        };

        if (lastTotalRecords_ >= 1000u) {
            std::snprintf(b, sizeof b, "%.1fK", (double)lastTotalRecords_ * 0.001);
        } else {
            std::snprintf(b, sizeof b, "%u", lastTotalRecords_);
        }
        s.cards[1] = {
            "RECORDS/FRAME", b, "nodes",
            "Live GPU-amplified node records executed this frame across NodeEmit, NodeFracture, and NodeSpark."
        };

        std::snprintf(b, sizeof b, "%.1fx", ampRatio);
        s.cards[2] = {
            "AMPLIFICATION", b, "",
            "Dynamic GPU work amplification factor from primary cores to child fracture & spark records."
        };

        std::snprintf(b, sizeof b, "%.1f", mrecPerSec);
        s.cards[3] = {
            "THROUGHPUT", b, "Mrec/s",
            "Effective node-record processing rate (total GPU-amplified records / graph time)."
        };

        s.history = (float)mrecPerSec;

        std::snprintf(b, sizeof b, "%u -> %u -> %u  (%.2f ms total)",
                      lastEmitCount_, lastFracCount_, lastSparkCount_, totalMs);
        s.capsule = std::string(kPresets[preset_].name) + "  -  " + b;

        s.subtitle = std::string("Work Graphs Lab  \xC2\xB7  ") +
                     (wg ? "D3D12.2 Work Graphs (SM 6.8)"
                         : (xc_.D3D12() ? "D3D12.2 Compute Fallback (SM 6.6)" : "D3D11 Compute Fallback")) +
                     "  \xC2\xB7  " + kPresets[preset_].name;
    }

    void Reset() override
    {
        coresDirty_ = true;
        forceDraw_ = true;
        TriggerCenterImpulse(2.0f);
    }

    void Arg(const std::string& kv) override
    {
        size_t start = 0;
        while (start < kv.size()) {
            size_t split = kv.find(',', start);
            while (split != std::string::npos) {
                const size_t nextComma = kv.find(',', split + 1);
                const size_t eq = kv.find('=', split + 1);
                if (eq != std::string::npos && (nextComma == std::string::npos || eq < nextComma)) break;
                split = nextComma;
            }
            ArgOne(split == std::string::npos ? kv.substr(start) : kv.substr(start, split - start));
            if (split == std::string::npos) break;
            start = split + 1;
        }
    }

    void ArgOne(const std::string& kv)
    {
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) return;
        std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
        for (char& c : k) c = (char)std::tolower((unsigned char)c);
        std::string lv = v;
        for (char& c : lv) c = (char)std::tolower((unsigned char)c);
        if (k == "api") {
            if (lv == "11" || lv == "d3d11") api_ = 0;
            else if (lv == "12" || lv == "d3d12" || lv == "wg") api_ = 1;
            else if (lv == "fb12" || lv == "compute12") { api_ = 1; wantWg_ = false; }
        } else if (k == "wg") {
            wantWg_ = (lv == "1" || lv == "true" || lv == "on" || lv == "yes");
        } else if (k == "preset") {
            int p = -1;
            for (int i = 0; i < kPresetCount; ++i) if (lv == kPresets[i].key) p = i;
            if (p < 0 && !lv.empty() && std::isdigit((unsigned char)lv[0])) p = std::atoi(lv.c_str());
            if (p >= 0 && p < kPresetCount) SelectPreset(p, true);
        } else if (k == "cores") {
            coreCount_ = std::clamp(std::atoi(v.c_str()), 256, (int)kMaxCores);
        } else if (k == "amp") {
            ampScale_ = std::clamp((float)std::atof(v.c_str()), 0.25f, 2.00f);
        } else if (k == "drive") {
            driveRate_ = std::clamp((float)std::atof(v.c_str()), 0.20f, 2.50f);
        } else if (k == "expo") {
            exposure_ = std::clamp((float)std::atof(v.c_str()), -2.0f, 2.5f);
            forceDraw_ = true;
        } else if (k == "tonemap") {
            if (lv == "aces") tonemap_ = 0;
            else if (lv == "agx") tonemap_ = 1;
            else if (lv == "hdr") tonemap_ = 2;
            else tonemap_ = std::clamp(std::atoi(v.c_str()), 0, 2);
            forceDraw_ = true;
        } else if (k == "shoulder") {
            shoulder_ = std::clamp((float)std::atof(v.c_str()), 0.5f, 2.5f);
            forceDraw_ = true;
        } else if (k == "res") {
            resScale_ = std::clamp((float)std::atof(v.c_str()), 0.50f, 1.00f);
        } else if (k == "pulse") {
            TriggerCenterImpulse(3.2f);
        } else if (k == "cam") {
            float y = 0, p = 0, d = 0;
            if (sscanf_s(v.c_str(), "%f,%f,%f", &y, &p, &d) == 3) {
                yaw_ = y * kPi / 180.0f;
                pitch_ = std::clamp(p * kPi / 180.0f, -1.2f, 1.2f);
                dist_ = std::clamp(d, 2.2f, 16.0f);
                forceDraw_ = true;
            }
        }
    }

private:
    bool Want12() const { return api_ == 1 && c_.gpu12 && !c_.gpu12->Lost(); }

    bool UsingWorkGraphs() const
    {
        return xc_.D3D12() && wantWg_ && wgAvailable_ && c_.gpu12 && !c_.gpu12->Lost();
    }

    void ResetCamera()
    {
        const PresetDef& d = kPresets[preset_];
        yaw_ = d.yaw;
        pitch_ = d.pitch;
        dist_ = d.dist;
        fov_ = d.fov;
    }

    void SelectPreset(int p, bool applyDefaults)
    {
        preset_ = std::clamp(p, 0, kPresetCount - 1);
        if (applyDefaults) {
            ResetCamera();
            driveRate_ = kPresets[preset_].drive;
            ampScale_ = kPresets[preset_].amp;
            shardScale_ = kPresets[preset_].shardScale;
            trailDecay_ = kPresets[preset_].decay;
            glowStrength_ = kPresets[preset_].glow;
            exposure_ = kPresets[preset_].exposure;
            coreCount_ = kPresets[preset_].cores;
        }
        coresDirty_ = true;
        forceDraw_ = true;
        TriggerCenterImpulse(2.2f);
    }

    void TriggerCenterImpulse(float strength)
    {
        impulsePos_[0] = 0.0f;
        impulsePos_[1] = 0.0f;
        impulsePos_[2] = 0.0f;
        impulseStrength_ = strength;
        impulseTimer_ = 0.14f;
        forceDraw_ = true;
    }

    void FlushLog()
    {
        const char* tag = UsingWorkGraphs() ? "d3d12_wg" : (xc_.D3D12() ? "d3d12_fb" : "d3d11_fb");
        log_.Flush("workgraph", tag);
    }

    void SwitchApi(Demos::Gpu12* g)
    {
        FlushLog();
        ReleaseWorkGraph();
        ReleaseResources();
        ReleaseStaging11();
        xc_.Use(g);
        coresDirty_ = true;
        forceDraw_ = true;
        wgAttempted_ = false;
        wgAvailable_ = false;
        wgMs_ = 0.0;
    }

    void ReleaseResources()
    {
        if (c_.gpu12) c_.gpu12->Release(counterRb_);
        xc_.Release(coreBuf_);
        xc_.Release(hdrAccBuf_);
        xc_.Release(counterBuf_);
        xc_.Release(fracQueueBuf_);
        xc_.Release(sparkQueueBuf_);
        trail_.Release(xc_);
        xc_.Release(out_);
    }

    void ReleaseStaging11()
    {
        for (auto*& b : cntStg11_) Demos::SafeRelease(b);
        cntWr_ = 0;
        cntPending_ = 0;
    }

    bool EnsureResources(int w, int h)
    {
        const bool dimChanged = (trail_.W() != w || trail_.H() != h || !out_.w);
        if (dimChanged) {
            xc_.Release(hdrAccBuf_);
            trail_.Release(xc_);
            xc_.Release(out_);
            const UINT pxCount = (UINT)w * (UINT)h;
            if (!xc_.Create(hdrAccBuf_, 16, pxCount, nullptr, true) ||
                !trail_.Create(xc_, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT) ||
                !xc_.Create(out_, w, h, DXGI_FORMAT_R8G8B8A8_UNORM)) {
                ReleaseResources();
                return false;
            }
            const UINT zero[4] = {};
            if (xc_.D3D12()) {
                if (!xc_.Begin()) { ReleaseResources(); return false; }
                xc_.G()->ClearUint(hdrAccBuf_.b, zero);
                xc_.Clear(trail_.Src());
                xc_.Clear(trail_.Dst());
                xc_.End();
            } else {
                c_.ctx->ClearUnorderedAccessViewUint(hdrAccBuf_.a.uav, zero);
                trail_.Src().a.Clear(c_.ctx);
                trail_.Dst().a.Clear(c_.ctx);
            }
        }

        if (!coreBuf_.count) {
            if (!xc_.Create(coreBuf_, kCoreStride, kMaxCores) ||
                !xc_.Create(counterBuf_, 4, kCounterBytes / 4, nullptr, true) ||
                !xc_.Create(fracQueueBuf_, kFracStride, kMaxFracQueue) ||
                !xc_.Create(sparkQueueBuf_, kSparkStride, kMaxSparkQueue)) {
                ReleaseResources();
                return false;
            }
            coresDirty_ = true;

            if (xc_.D3D12()) {
                if (!xc_.G()->CreateReadback(counterRb_, 16)) { ReleaseResources(); return false; }
            } else {
                ReleaseStaging11();
                D3D11_BUFFER_DESC sd = {};
                sd.ByteWidth = 16;
                sd.Usage = D3D11_USAGE_STAGING;
                sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
                for (auto*& b : cntStg11_) {
                    if (FAILED(c_.dev->CreateBuffer(&sd, nullptr, &b))) { ReleaseStaging11(); break; }
                }
            }
        }
        return true;
    }

    // ---- D3D12.2 Work Graphs Pipeline Lifecycle ----

    void WaitWgIdle()
    {
#ifdef D3D12_WORK_GRAPHS_BACKING_MEMORY_ALIGNMENT_IN_BYTES
        if (!wgQueue_ || !wgFence_ || !wgEvent_) return;
        if (c_.gpu12 && (c_.gpu12->Lost() || (c_.gpu12->Device() && c_.gpu12->Device()->GetDeviceRemovedReason() != S_OK)))
            return;
        if (wgFence_->GetCompletedValue() >= wgNext_) return;
        if (SUCCEEDED(wgFence_->SetEventOnCompletion(wgNext_, wgEvent_)))
            WaitForSingleObject(wgEvent_, 5000);
#endif
    }

    void ReleaseWorkGraph()
    {
#ifdef D3D12_WORK_GRAPHS_BACKING_MEMORY_ALIGNMENT_IN_BYTES
        WaitWgIdle();
        if (c_.gpu12 && !c_.gpu12->Lost()) c_.gpu12->WaitIdle();
        wgBacking_.Reset();
        wgProps_.Reset();
        wgProps1_.Reset();
        wgStateObj_.Reset();
        wgRootSig_.Reset();
        wgHeap_.Reset();
        wgCpuHeap_.Reset();
        wgQueries_.Reset();
        wgQueryBuf_.Reset();
        for (int i = 0; i < 3; ++i) {
            if (wgCbUpload_[i] && wgCbMapped_[i]) {
                wgCbUpload_[i]->Unmap(0, nullptr);
                wgCbMapped_[i] = nullptr;
            }
            wgCbUpload_[i].Reset();
            wgAlloc_[i].Reset();
            wgFrameFence_[i] = 0;
        }
        wgList_.Reset();
        wgQueue_.Reset();
        wgFence_.Reset();
        wgInFence_.Reset();
        wgFence11_.Reset();
        wgInFence11_.Reset();
        ctx11_.Reset();
        if (wgEvent_) { CloseHandle(wgEvent_); wgEvent_ = nullptr; }
        wgBackingSize_ = 0;
        wgInitialized_ = false;
        wgAvailable_ = false;
        wgNext_ = 0;
        wgInVal_ = 0;
        wgCur_ = 0;
#endif
    }

    bool InitWorkGraph()
    {
        wgAttempted_ = true;
        wgAvailable_ = false;
#ifdef D3D12_WORK_GRAPHS_BACKING_MEMORY_ALIGNMENT_IN_BYTES
        if (!c_.gpu12 || c_.gpu12->Lost()) return false;
        ID3D12Device* dev = c_.gpu12->Device();
        if (!dev || dev->GetDeviceRemovedReason() != S_OK) return false;

        auto diag = [&](const char* msg, HRESULT hr = S_OK) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "%s (hr=0x%08X)", msg, (unsigned)hr);
            wgStatus_ = buf;
            if (GetEnvironmentVariableA("SIMD_WG_DIAG", nullptr, 0) > 0) {
                FILE* f = nullptr;
                if (fopen_s(&f, "build\\wg_diag.txt", "w") == 0 && f) { std::fprintf(f, "%s\n", buf); std::fclose(f); }
            }
            return false;
        };

        D3D12_FEATURE_DATA_D3D12_OPTIONS21 o21 = {};
        HRESULT hr = dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS21, &o21, sizeof o21);
        if (FAILED(hr) || o21.WorkGraphsTier < D3D12_WORK_GRAPHS_TIER_1_0) {
            return diag("WorkGraphsTier < 1.0", hr);
        }

        const Demos::Shaders::Blob libBlob = Demos::Shaders::Dxil("workgraph", "lib", "wg");
        if (!libBlob.data || !libBlob.size) return diag("lib_6_8 DXIL missing");

        ComPtr<ID3D12Device5> dev5;
        if (FAILED(hr = dev->QueryInterface(IID_PPV_ARGS(&dev5)))) return diag("No ID3D12Device5", hr);

        D3D12_COMMAND_QUEUE_DESC qd = {};
        qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        if (FAILED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&wgQueue_))) ||
            FAILED(wgQueue_->GetTimestampFrequency(&wgTsFreq_)) || !wgTsFreq_) {
            ReleaseWorkGraph();
            return false;
        }
        for (int i = 0; i < 3; ++i) {
            if (FAILED(dev->CreateCommandAllocator(qd.Type, IID_PPV_ARGS(&wgAlloc_[i])))) {
                ReleaseWorkGraph();
                return false;
            }
        }
        ComPtr<ID3D12GraphicsCommandList> baseList;
        if (FAILED(dev->CreateCommandList(0, qd.Type, wgAlloc_[0].Get(), nullptr, IID_PPV_ARGS(&baseList))) ||
            FAILED(baseList.As(&wgList_)) ||
            FAILED(wgList_->Close())) {
            ReleaseWorkGraph();
            return false;
        }

        // Shared fences between wgQueue_ and D3D11 immediate context (which coordinates with Gpu12)
        ComPtr<ID3D11Device5> dev5_11;
        if (FAILED(c_.dev->QueryInterface(IID_PPV_ARGS(&dev5_11))) ||
            FAILED(c_.ctx->QueryInterface(IID_PPV_ARGS(&ctx11_)))) {
            ReleaseWorkGraph();
            return false;
        }
        const auto makeSharedFence = [&](ComPtr<ID3D12Fence>& f12, ComPtr<ID3D11Fence>& f11) {
            HANDLE h = nullptr;
            if (FAILED(dev->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&f12))) ||
                FAILED(dev->CreateSharedHandle(f12.Get(), nullptr, GENERIC_ALL, nullptr, &h))) {
                return false;
            }
            const HRESULT hr = dev5_11->OpenSharedFence(h, IID_PPV_ARGS(&f11));
            CloseHandle(h);
            return SUCCEEDED(hr);
        };
        if (!makeSharedFence(wgFence_, wgFence11_) || !makeSharedFence(wgInFence_, wgInFence11_)) {
            ReleaseWorkGraph();
            return false;
        }
        wgEvent_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!wgEvent_) { ReleaseWorkGraph(); return false; }

        // Timestamp query heap & readback buffer
        D3D12_QUERY_HEAP_DESC qh = {};
        qh.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        qh.Count = 6; // 3 frames * 2 timestamps
        D3D12_HEAP_PROPERTIES rbHp = {}; rbHp.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC rbDesc = {};
        rbDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rbDesc.Width = 6 * 8; rbDesc.Height = 1; rbDesc.DepthOrArraySize = 1; rbDesc.MipLevels = 1;
        rbDesc.SampleDesc.Count = 1; rbDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (FAILED(dev->CreateQueryHeap(&qh, IID_PPV_ARGS(&wgQueries_))) ||
            FAILED(dev->CreateCommittedResource(&rbHp, D3D12_HEAP_FLAG_NONE, &rbDesc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&wgQueryBuf_)))) {
            ReleaseWorkGraph();
            return false;
        }

        // Triple-buffered constant upload buffers
        D3D12_HEAP_PROPERTIES upHp = {}; upHp.Type = D3D12_HEAP_TYPE_UPLOAD;
        D3D12_RESOURCE_DESC cbDesc = rbDesc;
        cbDesc.Width = 256;
        const D3D12_RANGE none = {};
        for (int i = 0; i < 3; ++i) {
            if (FAILED(dev->CreateCommittedResource(&upHp, D3D12_HEAP_FLAG_NONE, &cbDesc, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&wgCbUpload_[i]))) ||
                FAILED(wgCbUpload_[i]->Map(0, &none, (void**)&wgCbMapped_[i]))) {
                ReleaseWorkGraph();
                return false;
            }
        }

        // Shader-visible + CPU mirror descriptor heaps (3 frames * 4 descriptors = 12)
        D3D12_DESCRIPTOR_HEAP_DESC hd = {};
        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.NumDescriptors = 12;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        if (FAILED(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&wgHeap_)))) { ReleaseWorkGraph(); return false; }
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
        if (FAILED(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&wgCpuHeap_)))) { ReleaseWorkGraph(); return false; }
        wgDescStep_ = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

        // Global Root Signature: Param 0 = CBV(b0), Param 1 = DescriptorTable(UAV u0..u2)
        typedef HRESULT(WINAPI* SerializeFn)(const D3D12_ROOT_SIGNATURE_DESC*, D3D_ROOT_SIGNATURE_VERSION, ID3DBlob**, ID3DBlob**);
        const HMODULE d3d12Mod = GetModuleHandleW(L"d3d12.dll");
        const SerializeFn serialize = d3d12Mod ? (SerializeFn)GetProcAddress(d3d12Mod, "D3D12SerializeRootSignature") : nullptr;
        if (!serialize) { ReleaseWorkGraph(); return false; }

        D3D12_DESCRIPTOR_RANGE uavRange = {};
        uavRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
        uavRange.NumDescriptors = 3;
        uavRange.BaseShaderRegister = 0;
        uavRange.RegisterSpace = 0;
        uavRange.OffsetInDescriptorsFromTableStart = 0;

        D3D12_ROOT_PARAMETER rp[2] = {};
        rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        rp[0].Descriptor = { 0, 0 };
        rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        rp[1].DescriptorTable = { 1, &uavRange };

        D3D12_ROOT_SIGNATURE_DESC rsDesc = {};
        rsDesc.NumParameters = 2;
        rsDesc.pParameters = rp;
        rsDesc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;

        ComPtr<ID3DBlob> rsBlob, rsErr;
        if (FAILED(serialize(&rsDesc, D3D_ROOT_SIGNATURE_VERSION_1, &rsBlob, &rsErr)) ||
            FAILED(dev->CreateRootSignature(0, rsBlob->GetBufferPointer(), rsBlob->GetBufferSize(), IID_PPV_ARGS(&wgRootSig_)))) {
            ReleaseWorkGraph();
            return false;
        }

        // Work Graph State Object (DXIL Library + Global Root Signature + Work Graph subobject)
        D3D12_DXIL_LIBRARY_DESC dxilLib = {};
        dxilLib.DXILLibrary = { libBlob.data, libBlob.size };

        D3D12_GLOBAL_ROOT_SIGNATURE globalRs = { wgRootSig_.Get() };

        D3D12_WORK_GRAPH_DESC wgDesc = {};
        wgDesc.ProgramName = L"WorkGraphCascade";
        wgDesc.Flags = D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES;

        const D3D12_STATE_SUBOBJECT subs[3] = {
            { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &dxilLib },
            { D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE, &globalRs },
            { D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH, &wgDesc },
        };
        D3D12_STATE_OBJECT_DESC soDesc = {};
        soDesc.Type = D3D12_STATE_OBJECT_TYPE_EXECUTABLE;
        soDesc.NumSubobjects = 3;
        soDesc.pSubobjects = subs;

        if (FAILED(hr = dev5->CreateStateObject(&soDesc, IID_PPV_ARGS(&wgStateObj_)))) {
            ReleaseWorkGraph();
            return diag("CreateStateObject failed", hr);
        }
        if (FAILED(hr = wgStateObj_.As(&wgProps1_)) || FAILED(hr = wgStateObj_.As(&wgProps_))) {
            ReleaseWorkGraph();
            return diag("Query WorkGraphProperties failed", hr);
        }

        wgProgId_ = wgProps1_->GetProgramIdentifier(L"WorkGraphCascade");
        wgIndex_ = wgProps_->GetWorkGraphIndex(L"WorkGraphCascade");
        if (wgIndex_ == UINT_MAX) { ReleaseWorkGraph(); return diag("GetWorkGraphIndex failed"); }

        wgEntryIdx_ = wgProps_->GetEntrypointIndex(wgIndex_, { L"NodeEmit", 0 });
        if (wgEntryIdx_ == UINT_MAX) { ReleaseWorkGraph(); return diag("GetEntrypointIndex(NodeEmit) failed"); }

        D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS memReq = {};
        wgProps_->GetWorkGraphMemoryRequirements(wgIndex_, &memReq);
        const UINT64 align = std::max<UINT64>(D3D12_WORK_GRAPHS_BACKING_MEMORY_ALIGNMENT_IN_BYTES, 256);
        wgBackingSize_ = memReq.MaxSizeInBytes > 0 ? ((memReq.MaxSizeInBytes + align - 1) & ~(align - 1)) : 0;

        if (wgBackingSize_ > 0) {
            D3D12_HEAP_PROPERTIES defHp = {}; defHp.Type = D3D12_HEAP_TYPE_DEFAULT;
            D3D12_RESOURCE_DESC bkDesc = rbDesc;
            bkDesc.Width = wgBackingSize_;
            bkDesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            if (FAILED(hr = dev->CreateCommittedResource(&defHp, D3D12_HEAP_FLAG_NONE, &bkDesc, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&wgBacking_)))) {
                ReleaseWorkGraph();
                return diag("CreateCommittedResource(backing) failed", hr);
            }
        }

        wgInitialized_ = false;
        wgAvailable_ = true;
        wgStatus_ = "OK";
        if (GetEnvironmentVariableA("SIMD_WG_DIAG", nullptr, 0) > 0) {
            FILE* f = nullptr;
            if (fopen_s(&f, "build\\wg_diag.txt", "w") == 0 && f) {
                std::fprintf(f, "OK wgIdx=%u entryIdx=%u backing=%llu\n", wgIndex_, wgEntryIdx_, (unsigned long long)wgBackingSize_);
                std::fclose(f);
            }
        }
        return true;
#else
        return false;
#endif
    }

    void WriteWgDescriptors(int slot)
    {
#ifdef D3D12_WORK_GRAPHS_BACKING_MEMORY_ALIGNMENT_IN_BYTES
        ID3D12Device* dev = c_.gpu12->Device();
        const UINT baseIdx = (UINT)slot * 4u;
        const auto gpuCpu = [&](UINT offset) {
            D3D12_CPU_DESCRIPTOR_HANDLE h = wgHeap_->GetCPUDescriptorHandleForHeapStart();
            h.ptr += (SIZE_T)(baseIdx + offset) * wgDescStep_;
            return h;
        };
        const auto mirrorCpu = [&](UINT offset) {
            D3D12_CPU_DESCRIPTOR_HANDLE h = wgCpuHeap_->GetCPUDescriptorHandleForHeapStart();
            h.ptr += (SIZE_T)(baseIdx + offset) * wgDescStep_;
            return h;
        };

        // u0: gCores (StructuredBuffer)
        D3D12_UNORDERED_ACCESS_VIEW_DESC d0 = {};
        d0.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        d0.Format = DXGI_FORMAT_UNKNOWN;
        d0.Buffer.NumElements = coreBuf_.count;
        d0.Buffer.StructureByteStride = kCoreStride;
        dev->CreateUnorderedAccessView(coreBuf_.b.res, nullptr, &d0, gpuCpu(0));
        dev->CreateUnorderedAccessView(coreBuf_.b.res, nullptr, &d0, mirrorCpu(0));

        // u1: gHdrAcc (RWByteAddressBuffer)
        D3D12_UNORDERED_ACCESS_VIEW_DESC d1 = {};
        d1.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        d1.Format = DXGI_FORMAT_R32_TYPELESS;
        d1.Buffer.NumElements = (UINT)(hdrAccBuf_.b.bytes / 4);
        d1.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        dev->CreateUnorderedAccessView(hdrAccBuf_.b.res, nullptr, &d1, gpuCpu(1));
        dev->CreateUnorderedAccessView(hdrAccBuf_.b.res, nullptr, &d1, mirrorCpu(1));

        // u2: gCounters (RWByteAddressBuffer)
        D3D12_UNORDERED_ACCESS_VIEW_DESC d2 = {};
        d2.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        d2.Format = DXGI_FORMAT_R32_TYPELESS;
        d2.Buffer.NumElements = (UINT)(counterBuf_.b.bytes / 4);
        d2.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        dev->CreateUnorderedAccessView(counterBuf_.b.res, nullptr, &d2, gpuCpu(2));
        dev->CreateUnorderedAccessView(counterBuf_.b.res, nullptr, &d2, mirrorCpu(2));
#else
        (void)slot;
#endif
    }

    bool RunWorkGraphFrame(int w, int h, const WgCB& cb)
    {
#ifdef D3D12_WORK_GRAPHS_BACKING_MEMORY_ALIGNMENT_IN_BYTES
        if (!wgAvailable_ || !c_.gpu12 || c_.gpu12->Lost()) return false;

        // 1. If cores need initialization, run CSInitCores on Gpu12 first (before wgQueue_ reads coreBuf_)
        if (coresDirty_) {
            if (!xc_.Begin()) return false;
            WgCB initCb = cb;
            initCb.counts[0] = kMaxCores;
            xc_.Run(kInitCores_, {}, { coreBuf_ }, &initCb, sizeof initCb, (kMaxCores + 63) / 64, 1, 1);
            xc_.End();
            coresDirty_ = false;
        }

        // 2. Wait for frame slot (3 frames ago) & harvest timestamp
        if (wgFrameFence_[wgCur_] > 0 && wgFence_->GetCompletedValue() < wgFrameFence_[wgCur_]) {
            if (FAILED(wgFence_->SetEventOnCompletion(wgFrameFence_[wgCur_], wgEvent_)) ||
                WaitForSingleObject(wgEvent_, 5000) != WAIT_OBJECT_0) {
                return false;
            }
        }
        if (wgFrameFence_[wgCur_] > 0) {
            const D3D12_RANGE r = { (SIZE_T)wgCur_ * 16, (SIZE_T)(wgCur_ + 1) * 16 };
            uint64_t* ts = nullptr;
            if (SUCCEEDED(wgQueryBuf_->Map(0, &r, (void**)&ts))) {
                const uint64_t a = ts[wgCur_ * 2], b = ts[wgCur_ * 2 + 1];
                if (b > a) wgMs_ = (double)(b - a) * 1000.0 / (double)wgTsFreq_;
                const D3D12_RANGE none = {};
                wgQueryBuf_->Unmap(0, &none);
            }
        }

        // 3. Synchronize wgQueue_ after previous frame's Gpu12/D3D11 work
        ctx11_->Signal(wgInFence11_.Get(), ++wgInVal_);
        ctx11_->Flush();
        if (FAILED(wgQueue_->Wait(wgInFence_.Get(), wgInVal_))) return false;

        if (FAILED(wgAlloc_[wgCur_]->Reset()) || FAILED(wgList_->Reset(wgAlloc_[wgCur_].Get(), nullptr))) return false;

        std::memcpy(wgCbMapped_[wgCur_], &cb, sizeof cb);
        WriteWgDescriptors(wgCur_);

        ID3D12DescriptorHeap* heaps[] = { wgHeap_.Get() };
        wgList_->SetDescriptorHeaps(1, heaps);
        wgList_->SetComputeRootSignature(wgRootSig_.Get());

        const UINT baseIdx = (UINT)wgCur_ * 4u;
        D3D12_GPU_DESCRIPTOR_HANDLE gpuBase = wgHeap_->GetGPUDescriptorHandleForHeapStart();
        gpuBase.ptr += (UINT64)baseIdx * wgDescStep_;
        D3D12_GPU_DESCRIPTOR_HANDLE gpuCounter = gpuBase;
        gpuCounter.ptr += (UINT64)2u * wgDescStep_;
        D3D12_CPU_DESCRIPTOR_HANDLE cpuCounter = wgCpuHeap_->GetCPUDescriptorHandleForHeapStart();
        cpuCounter.ptr += (SIZE_T)(baseIdx + 2u) * wgDescStep_;

        const UINT zero[4] = {};
        wgList_->ClearUnorderedAccessViewUint(gpuCounter, cpuCounter, counterBuf_.b.res, zero, 0, nullptr);

        D3D12_RESOURCE_BARRIER uavBar = {};
        uavBar.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        uavBar.UAV.pResource = counterBuf_.b.res;
        wgList_->ResourceBarrier(1, &uavBar);

        D3D12_SET_PROGRAM_DESC setProg = {};
        setProg.Type = D3D12_PROGRAM_TYPE_WORK_GRAPH;
        setProg.WorkGraph.ProgramIdentifier = wgProgId_;
        setProg.WorkGraph.Flags = wgInitialized_ ? D3D12_SET_WORK_GRAPH_FLAG_NONE : D3D12_SET_WORK_GRAPH_FLAG_INITIALIZE;
        if (wgBackingSize_ > 0 && wgBacking_) {
            setProg.WorkGraph.BackingMemory.StartAddress = wgBacking_->GetGPUVirtualAddress();
            setProg.WorkGraph.BackingMemory.SizeInBytes = wgBackingSize_;
        }
        wgList_->SetProgram(&setProg);
        wgInitialized_ = true;

        wgList_->SetComputeRootConstantBufferView(0, wgCbUpload_[wgCur_]->GetGPUVirtualAddress());
        wgList_->SetComputeRootDescriptorTable(1, gpuBase);

        const CpuEmitRecord rec = { { ((uint32_t)coreCount_ + 31u) / 32u, 1u, 1u }, (uint32_t)coreCount_ };
        D3D12_DISPATCH_GRAPH_DESC disp = {};
        disp.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        disp.NodeCPUInput.EntrypointIndex = wgEntryIdx_;
        disp.NodeCPUInput.NumRecords = 1;
        disp.NodeCPUInput.pRecords = &rec;
        disp.NodeCPUInput.RecordStrideInBytes = sizeof rec;

        wgList_->EndQuery(wgQueries_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, (UINT)(wgCur_ * 2));
        wgList_->DispatchGraph(&disp);
        wgList_->EndQuery(wgQueries_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, (UINT)(wgCur_ * 2 + 1));
        wgList_->ResolveQueryData(wgQueries_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, (UINT)(wgCur_ * 2), 2, wgQueryBuf_.Get(), (UINT64)wgCur_ * 16);

        if (FAILED(wgList_->Close())) return false;

        ID3D12CommandList* lists[] = { wgList_.Get() };
        wgQueue_->ExecuteCommandLists(1, lists);
        wgFrameFence_[wgCur_] = ++wgNext_;
        if (FAILED(wgQueue_->Signal(wgFence_.Get(), wgNext_))) return false;
        ctx11_->Wait(wgFence11_.Get(), wgNext_);

        wgCur_ = (wgCur_ + 1) % 3;

        // 4. Resolve & tonemap on Gpu12 + readback node counters
        if (!xc_.Begin()) return false;
        xc_.TimerBegin(1, timer_);
        xc_.Run(kResolve_, { trail_.Src() }, { nullptr, hdrAccBuf_, nullptr, nullptr, nullptr, out_, trail_.Dst() },
                &cb, sizeof cb, (UINT)(w + 7) / 8, (UINT)(h + 7) / 8, 1);
        xc_.TimerEnd(1, timer_);
        xc_.G()->Copy(counterRb_, counterBuf_.b, 0, 0, 16);
        xc_.G()->Issue(counterRb_);
        xc_.End();
        trail_.Swap();
        return !c_.gpu12->Lost();
#else
        (void)w; (void)h; (void)cb;
        return false;
#endif
    }

    bool RunFallbackFrame(int w, int h, const WgCB& cb)
    {
        if (!xc_.Begin()) return false;
        struct Submit { Demos::XCompute& x; ~Submit() { x.End(); } } submit{ xc_ };

        if (coresDirty_) {
            WgCB initCb = cb;
            initCb.counts[0] = kMaxCores;
            xc_.Run(kInitCores_, {}, { coreBuf_ }, &initCb, sizeof initCb, (kMaxCores + 63) / 64, 1, 1);
            coresDirty_ = false;
        }

        const UINT zero[4] = {};
        if (xc_.D3D12()) xc_.G()->ClearUint(counterBuf_.b, zero);
        else c_.ctx->ClearUnorderedAccessViewUint(counterBuf_.a.uav, zero);

        xc_.TimerBegin(0, timer_);
        xc_.Run(kEmitFb_, {}, { coreBuf_, hdrAccBuf_, counterBuf_, fracQueueBuf_ },
                &cb, sizeof cb, ((UINT)coreCount_ + 31u) / 32u, 1, 1);
        xc_.Run(kFracFb_, {}, { nullptr, hdrAccBuf_, counterBuf_, fracQueueBuf_, sparkQueueBuf_ },
                &cb, sizeof cb, (kMaxFracQueue + 63u) / 64u, 1, 1);
        xc_.Run(kSparkFb_, {}, { nullptr, hdrAccBuf_, counterBuf_, nullptr, sparkQueueBuf_ },
                &cb, sizeof cb, (kMaxSparkQueue + 63u) / 64u, 1, 1);
        xc_.TimerEnd(0, timer_);

        if (xc_.D3D12()) xc_.TimerBegin(1, timer_);
        xc_.Run(kResolve_, { trail_.Src() }, { nullptr, hdrAccBuf_, nullptr, nullptr, nullptr, out_, trail_.Dst() },
                &cb, sizeof cb, (UINT)(w + 7) / 8, (UINT)(h + 7) / 8, 1);
        if (xc_.D3D12()) xc_.TimerEnd(1, timer_);

        if (xc_.D3D12()) {
            xc_.G()->Copy(counterRb_, counterBuf_.b, 0, 0, 16);
            xc_.G()->Issue(counterRb_);
        } else if (cntStg11_[0]) {
            c_.ctx->CopySubresourceRegion(cntStg11_[cntWr_], 0, 0, 0, 0, counterBuf_.a.buf, 0, nullptr);
            cntWr_ = (cntWr_ + 1) % 3;
            cntPending_ = std::min(cntPending_ + 1, 3);
        }

        trail_.Swap();
        return !(xc_.D3D12() && c_.gpu12->Lost());
    }

    void PollCounters()
    {
        uint32_t vals[4] = {};
        if (xc_.D3D12()) {
            if (xc_.G()->Poll(counterRb_, vals)) {
                lastEmitCount_ = vals[0];
                lastFracCount_ = vals[1];
                lastSparkCount_ = vals[2];
                lastTotalRecords_ = vals[0] + vals[1] + vals[2];
            }
            return;
        }
        while (cntPending_ > 0) {
            const int i = (cntWr_ + 3 - cntPending_) % 3;
            D3D11_MAPPED_SUBRESOURCE m = {};
            if (FAILED(c_.ctx->Map(cntStg11_[i], 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &m))) break;
            std::memcpy(vals, m.pData, sizeof vals);
            c_.ctx->Unmap(cntStg11_[i], 0);
            lastEmitCount_ = vals[0];
            lastFracCount_ = vals[1];
            lastSparkCount_ = vals[2];
            lastTotalRecords_ = vals[0] + vals[1] + vals[2];
            --cntPending_;
        }
    }

    // ---- Camera & Input ----

    struct Cam { V3 pos, f, r, u; float tanHalf; };
    Cam MakeCam() const
    {
        Cam c;
        c.pos = V3(std::sin(yaw_) * std::cos(pitch_), std::sin(pitch_), std::cos(yaw_) * std::cos(pitch_)) * dist_;
        c.f = Norm(V3(0, 0, 0) - c.pos);
        c.r = Norm(Cross(c.f, V3(0, 1, 0)));
        c.u = Cross(c.r, c.f);
        c.tanHalf = std::tan(fov_ * kPi / 360.0f);
        return c;
    }

    void InjectCursorImpulse(float u, float v, float aspect, int w, int h)
    {
        const Cam c = MakeCam();
        // Convert window-normalized (u, v) to NDC relative to safe-area shifted projection center
        const float px = u * (float)w - safeShiftX_;
        const float py = v * (float)h - safeShiftY_;
        const float ndcX = (px / (float)w) * 2.0f - 1.0f;
        const float ndcY = 1.0f - (py / (float)h) * 2.0f;
        const V3 rayDir = Norm(c.f + c.r * (ndcX * c.tanHalf * aspect) + c.u * (ndcY * c.tanHalf));
        const float denom = Dot(rayDir, c.f);
        const float t = std::abs(denom) > 1e-4f ? (Dot(V3(0, 0, 0) - c.pos, c.f) / denom) : dist_;
        const V3 hit = c.pos + rayDir * std::clamp(t, 0.5f, dist_ * 2.0f);
        impulsePos_[0] = hit.x;
        impulsePos_[1] = hit.y;
        impulsePos_[2] = hit.z;
        impulseStrength_ = 3.0f;
        impulseTimer_ = 0.14f;
        forceDraw_ = true;
    }

    void HandleInput(const Demos::FrameArgs& a, int w, int h)
    {
        const Demos::Input& in = a.input;
        if (in.pressed[0]) dragDist_ = 0.0f;
        if (in.down[0]) {
            dragDist_ += std::fabs(in.du) + std::fabs(in.dv);
            if (in.du != 0.0f || in.dv != 0.0f) {
                yaw_ -= in.du * in.aspect * 2.6f;
                pitch_ = std::clamp(pitch_ + in.dv * 2.6f, -1.2f, 1.2f);
                forceDraw_ = true;
            }
        }
        if ((in.released[0] && dragDist_ < 0.015f) || in.pressed[1]) {
            InjectCursorImpulse(in.u, in.v, in.aspect, w, h);
        }
        if (in.wheel != 0.0f) {
            dist_ = std::clamp(dist_ * std::pow(0.9f, in.wheel), 2.2f, 16.0f);
            forceDraw_ = true;
        }
    }

    WgCB MakeCB(int w, int h, float dt, float audioBoost) const
    {
        WgCB cb = {};
        const Cam c = MakeCam();
        const float aspect = (float)w / (float)std::max(1, h);
        const float zn = 0.05f, zf = 100.0f;
        const float sy = 1.0f / c.tanHalf;
        const float sx = sy / aspect;
        const float q = zf / (zf - zn);

        // View matrix rows: r, u, f
        // Projection * View rows
        cb.camR0[0] = c.r.x * sx; cb.camR0[1] = c.r.y * sx; cb.camR0[2] = c.r.z * sx; cb.camR0[3] = -Dot(c.r, c.pos) * sx;
        cb.camR1[0] = c.u.x * sy; cb.camR1[1] = c.u.y * sy; cb.camR1[2] = c.u.z * sy; cb.camR1[3] = -Dot(c.u, c.pos) * sy;
        cb.camR2[0] = c.f.x * q;  cb.camR2[1] = c.f.y * q;  cb.camR2[2] = c.f.z * q;  cb.camR2[3] = -Dot(c.f, c.pos) * q - zn * q;
        cb.camR3[0] = c.f.x;      cb.camR3[1] = c.f.y;      cb.camR3[2] = c.f.z;      cb.camR3[3] = -Dot(c.f, c.pos);

        cb.camPos[0] = c.pos.x; cb.camPos[1] = c.pos.y; cb.camPos[2] = c.pos.z; cb.camPos[3] = (float)simTime_;
        cb.impulse[0] = impulsePos_[0]; cb.impulse[1] = impulsePos_[1]; cb.impulse[2] = impulsePos_[2]; cb.impulse[3] = impulseStrength_;
        cb.simParams[0] = dt; cb.simParams[1] = driveRate_; cb.simParams[2] = ampScale_; cb.simParams[3] = exposure_;
        cb.viewParams[0] = (float)w; cb.viewParams[1] = (float)h; cb.viewParams[2] = safeShiftX_; cb.viewParams[3] = safeShiftY_;
        cb.counts[0] = (uint32_t)coreCount_;
        cb.counts[1] = (uint32_t)preset_;
        cb.counts[2] = frameIdx_;
        cb.counts[3] = 0u;
        cb.audioParams[0] = trailDecay_;
        cb.audioParams[1] = glowStrength_;
        cb.audioParams[2] = audioBoost;
        cb.audioParams[3] = shardScale_;
        cb.postParams[0] = (float)tonemap_;
        cb.postParams[1] = shoulder_;
        cb.postParams[2] = 0.0f;
        cb.postParams[3] = 0.0f;
        return cb;
    }

    Demos::Context c_;
    Demos::XCompute xc_;
    Demos::XShaders shaders_;
    Demos::XKernel kInitCores_, kEmitFb_, kFracFb_, kSparkFb_, kResolve_;
    Demos::XBuf coreBuf_, hdrAccBuf_, counterBuf_, fracQueueBuf_, sparkQueueBuf_;
    XPingPong trail_;
    Demos::XOut out_;
    Demos::Readback12 counterRb_;
    ID3D11Buffer* cntStg11_[3] = {};
    int cntWr_ = 0, cntPending_ = 0;
    Demos::GpuTimer timer_;
    Demos::GpuLog log_;

    // Work Graphs D3D12.2 objects (released after fence wait in ReleaseWorkGraph)
    ComPtr<ID3D12CommandQueue> wgQueue_;
    ComPtr<ID3D12CommandAllocator> wgAlloc_[3];
#ifdef D3D12_WORK_GRAPHS_BACKING_MEMORY_ALIGNMENT_IN_BYTES
    ComPtr<ID3D12GraphicsCommandList10> wgList_;
    ComPtr<ID3D12StateObjectProperties1> wgProps1_;
    ComPtr<ID3D12WorkGraphProperties> wgProps_;
    D3D12_PROGRAM_IDENTIFIER wgProgId_{};
#endif
    ComPtr<ID3D12StateObject> wgStateObj_;
    ComPtr<ID3D12RootSignature> wgRootSig_;
    ComPtr<ID3D12DescriptorHeap> wgHeap_, wgCpuHeap_;
    ComPtr<ID3D12Resource> wgBacking_, wgQueryBuf_, wgCbUpload_[3];
    ComPtr<ID3D12QueryHeap> wgQueries_;
    ComPtr<ID3D12Fence> wgFence_, wgInFence_;
    ComPtr<ID3D11Fence> wgFence11_, wgInFence11_;
    ComPtr<ID3D11DeviceContext4> ctx11_;
    HANDLE wgEvent_ = nullptr;
    uint8_t* wgCbMapped_[3] = {};
    uint64_t wgFrameFence_[3] = {};
    uint64_t wgNext_ = 0, wgInVal_ = 0, wgTsFreq_ = 0, wgBackingSize_ = 0;
    UINT wgDescStep_ = 0, wgIndex_ = UINT_MAX, wgEntryIdx_ = UINT_MAX;
    int wgCur_ = 0;
    bool wgAttempted_ = false, wgAvailable_ = false, wgInitialized_ = false;
    double wgMs_ = 0.0;
    std::string wgStatus_;

    // Parameters
    int api_ = 1;
    bool wantWg_ = true;
    int preset_ = 0;
    int coreCount_ = 1024;
    float ampScale_ = 1.0f;
    float driveRate_ = 1.05f;
    float shardScale_ = 1.05f;
    float trailDecay_ = 0.72f;
    float glowStrength_ = 0.42f;
    float exposure_ = 0.10f;
    int tonemap_ = 0;
    float shoulder_ = 1.0f;
    float resScale_ = 1.0f;

    float yaw_ = 0.38f, pitch_ = 0.24f, dist_ = 6.2f, fov_ = 44.0f;
    float safeShiftX_ = 0.0f, safeShiftY_ = 0.0f;
    float dragDist_ = 0.0f;
    float impulsePos_[3] = {};
    float impulseStrength_ = 0.0f, impulseTimer_ = 0.0f;

    double simTime_ = 0.0;
    uint32_t frameIdx_ = 1;
    uint32_t lastEmitCount_ = 0, lastFracCount_ = 0, lastSparkCount_ = 0, lastTotalRecords_ = 0;
    bool ok_ = true, coresDirty_ = true, forceDraw_ = true;
};

} // namespace

REGISTER_DEMO(17, "workgraph", WorkGraphDemo);
