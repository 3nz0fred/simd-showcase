// Galaxy Collider: GPU all-pairs gravity (tiled through groupshared memory, GPU Gems 3 style) with a
// leapfrog (kick-drift-kick) integrator, a compute-shader star splatter into a fixed-point accumulation
// buffer, HDR glow, tone mapping, trails, and an FP32 vs FP16 storage comparison.
//
// "Massive" bodies (the first M) attract everything; the millions of "tracer" stars are massless test
// particles that only feel the massive ones, so the cost is N x M interactions per step, not N x N.
// Units: G = 1, 1 length = 5 kpc, 1 time = 30 Myr.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

#include "demo.h"
#include "demo_gpu.h"
#include "demo_gpu12.h"
#include "demo_shaders.h"
#include "demo_ui.h"
#include "galaxy_ic.h"
#include "../glass_ui.h"

namespace {

constexpr float kFrameK = 1.9f;
constexpr float kKpc = 5.0f, kMyr = 30.0f, kBaseDt = 0.010f;

struct SimCB { uint32_t N, M; float dt, eps2; uint32_t quant, nCores, p0, p1; uint32_t cores[4]; float haloV2[4]; float haloRc2[4]; float haloRt2[4]; };
struct StatCB { uint32_t M, N, S, stride; };
struct SplatCB {
    float vp[16]; uint32_t N, accW, x0, vw; uint32_t vh, mode; float sigma, bright; float speedScale, massRef; uint32_t nGal; float shiftX; float shiftY, pad0[3]; float galT[4];
};
struct ResCB { uint32_t W, H, mode; float decay; float fix, densK, q0, q1; };
struct BlurCB { uint32_t dw, dh; float dx, dy; float tx, ty, u0, u1; };
struct ToneCB { uint32_t W, H, bg, split; float exposure, glow, yaw, gmix; float neb1[4]; float neb2[4]; float centre[2], tonemap, shoulder; };

constexpr int kMassiveChoices[5] = { 1024, 2048, 4096, 8192, 16384 };

const char* kColorNames[3] = { "Population", "Speed", "Density" };
const char* kBgNames[3] = { "Black", "Deep ink", "Nebula" };
const char* kPrecNames[2] = { "FP32", "FP16" };
const char* kFollowNames[4] = { "Off", "Centre", "Core A", "Core B" };

class GalaxyDemo : public Demos::Demo {
public:
    const Demos::Info& GetInfo() const override
    {
        static const Demos::Info i{ "galaxy", "Galaxy Collider", "GC",
            "Millions of stars falling through all-pairs GPU gravity: galaxy collisions, mergers, spirals and star clusters - with an FP32 vs FP16 precision comparison.",
            Glass::kPurple };
        return i;
    }

    bool WantsGpu12() const override { return true; }

    void Init(const Demos::Context& c) override
    {
        c_ = c;
        xc_.Init(c);
        const bool ok = timerSim_.Create(c.dev) && timerGfx_.Create(c.dev);
        regenPending_ = true;
        if (!ok) failed_ = true;
        D3D11_FEATURE_DATA_DOUBLES fd = {};
        hasDoubles_ = SUCCEEDED(c.dev->CheckFeatureSupport(D3D11_FEATURE_DOUBLES, &fd, sizeof fd)) && fd.DoublePrecisionFloatShaderOps;
        std::vector<Demos::XShaders::Entry> sim{ { "CSKick", &kKick_ }, { "CSAcc", &kAcc_[0] } };
        if (c.gpu12) {   // other forms of the force kernel (D3D12 only)
            const Demos::Caps12& caps = c.gpu12->Caps();
            if (caps.waveOps) sim.push_back({ "CSAcc", &kAcc_[1], "wave" });
            if (caps.fp16) sim.push_back({ "CSAcc", &kAcc_[2], "fp16" });
            if (caps.fp16 && caps.waveOps) sim.push_back({ "CSAcc", &kAcc_[3], "fp16wave" });
        }
        shSim_.Start(c.dev, c.gpu12, "galaxy_sim", std::move(sim));
        shStat_.Start(c.dev, c.gpu12, "galaxy_stat", { { "CSStat", &kStat_ } });
        shRender_.Start(c.dev, c.gpu12, "galaxy_render", { { "CSSplat", &kSplat_ }, { "CSResolve", &kResolve_ } });
        shPost_.Start(c.dev, c.gpu12, "galaxy_post", { { "CSDown", &kDown_ }, { "CSBlur", &kBlur_ }, { "CSTone", &kTone_ } });
        regenAt_ = 0;
    }

    void Shutdown() override
    {
        if (gen_.joinable()) gen_.join();
        shSim_.Join(); shStat_.Join(); shRender_.Join(); shPost_.Join();
        FlushLog();
        ReleaseResources();
        for (Demos::XKernel* k : { &kKick_, &kAcc_[0], &kAcc_[1], &kAcc_[2], &kAcc_[3], &kStat_, &kSplat_, &kResolve_, &kDown_, &kBlur_, &kTone_ })
            Demos::XShaders::Release(*k);
        xc_.Shutdown();
        timerSim_.Release(); timerGfx_.Release();
    }

    bool Ready() const override
    {
        if (failed_) return false;
        if (Want12()) {
            if (!(shSim_.Done12() && shStat_.Done12() && shRender_.Done12() && shPost_.Done12())) return false;
            if (Ready12()) return true;
        }
        return shSim_.Ready11() && shStat_.Ready11() && shRender_.Ready11() && shPost_.Ready11();
    }
    const char* Status() const override
    {
        if (failed_) return "GPU resource creation failed";
        if (shSim_.Failed11() || shStat_.Failed11() || shRender_.Failed11() || shPost_.Failed11()) return "Shader compile failed";
        return "Compiling shaders...";
    }

    // ------------------------------------------------------------------ frame
    ID3D11ShaderResourceView* Frame(const Demos::FrameArgs& a) override
    {
        if (!Ready()) return nullptr;
        Demos::Gpu12* want = Want12() && Ready12() ? c_.gpu12 : nullptr;
        if (want != xc_.G()) SwitchApi(want);
        clock_ += a.dt;
        const int W = std::max(64, (int)(a.width * res_)), H = std::max(64, (int)(a.height * res_));
        const bool moved = UpdateCentre(a, W, H);
        // Paused: no GPU work unless a setting or the canvas just changed (or a new scenario is on its way).
        if (a.paused && !a.refresh && !moved && out_.w == W && out_.h == H && !palDirty_ && !regenPending_ && !reupload_ &&
            !genBusy_.load() && !genDone_.load())
            return out_.Srv();
        if (!xc_.Begin()) return out_.Srv();   // device lost: the next frame runs on D3D11
        struct Submit { Demos::XCompute& x; ~Submit() { x.End(); } } submit{ xc_ };   // on every way out
        if (!EnsureTargets(W, H)) return out_.Srv();
        if (palDirty_) { MakePalette(); palDirty_ = false; }

        PollGeneration(a);
        if (reupload_ && !Upload()) return out_.Srv();
        if (!uni_[0].pos.count) return out_.Srv();     // first generation still running

        UpdateCamera(a);
        const bool cmp = cmpActive_;
        const int nUni = cmp ? 2 : 1;

        // ---- simulate: subs_ steps per 1/60 s whatever the display rate, but never more than subs_ in one frame,
        // so a GPU that cannot keep up runs the encounter slower instead of piling up work.
        int steps = 0;
        if (!a.paused) {
            if (preRun_ > 0) steps = std::clamp((int)(4.0e9 / ((double)ic_.N * ic_.M * nUni)), 1, std::min(preRun_, 48));
            else if (!freeze_) {
                stepAcc_ = std::min(stepAcc_ + a.dt * 60.0f * (float)subs_, (float)subs_ + 0.999f);
                steps = std::min((int)stepAcc_, subs_);
                stepAcc_ -= (float)steps;
            }
            preRun_ = std::max(0, preRun_ - steps);
        }
        if (steps > 0) xc_.TimerBegin(0, timerSim_);
        if (!a.paused) {
            const float dt = kBaseDt * speed_;
            for (int s = 0; s < steps; ++s) { StepSim(dt); t_ += dt; }
            const double work = (double)steps * ic_.N * ic_.M * nUni;
            const double inst = a.dt > 0 ? work / a.dt : 0;
            rate_ = rate_ <= 0 ? inst : rate_ + (inst - rate_) * 0.03;
            simMs_ += ((steps > 0 ? xc_.TimerMs(0, timerSim_) : 0.0) - simMs_) * 0.03;   // most frames at a high frame rate have no step
        }
        if (steps > 0) xc_.TimerEnd(0, timerSim_);
        // ---- render
        xc_.TimerBegin(1, timerGfx_);
        Render(a, cmp, W, H);
        xc_.TimerEnd(1, timerGfx_);
        if (steps > 0) { log_.Add(xc_.TimerMs(0, timerSim_) / steps); }
        logGfx_.Add(xc_.TimerMs(1, timerGfx_));

        Readback(cmp);
        return out_.Srv();
    }

    // ------------------------------------------------------------------ UI
    void Ui(Demos::Pane pane) override
    {
        if (pane == Glass::kQuick) {
            const float gap = ImGui::GetStyle().ItemSpacing.x, bw = (ImGui::GetContentRegionAvail().x - gap) * 0.5f;
            for (int i = 0; i < GalaxyIC::kScenarioCount; ++i) {
                if (i % 2) ImGui::SameLine(0, gap);
                const GalaxyIC::Preset& p = GalaxyIC::GetPreset(i);
                if (Glass::Button(p.name, scenario_ == i, bw, Glass::kPurple)) SelectScenario(i, true);
                Glass::Tip(p.blurb);
            }
            if (Glass::Button("Restart with new geometry", false, ImGui::GetContentRegionAvail().x)) { seed_ = (seed_ * 1664525u + 1013904223u) ^ (uint32_t)(ImGui::GetTime() * 1000); RequestRegen(0); }
            Glass::Tip("Throws a fresh random draw of the same scenario: different tilts, spins and impact parameters, so every collision plays out differently. The Antennae and the Mice keep their published geometry and only redraw the stars.");
            if (Glass::SliderInt("Tracer stars", &tracers_, 1000, 4000000, "%d", true)) RequestRegen(clock_ + 0.45f);
            Glass::Tip("Massless test-particle stars that only feel the massive bodies. They cost the same per star as massive bodies' force pass but add the beauty: millions of them trace the tidal tails.");
            Glass::SliderFloat("Time step", &speed_, 0.1f, 3.0f, "%.2fx");
            Glass::Tip("Leapfrog step size multiplier. Faster simulation but the integration error grows; below 1x is the accurate regime.");
            Glass::SliderFloat("Exposure", &exposure_, 0.3f, 4.0f, "%.2f", true); Glass::Tip("Overall exposure before the tone-mapping curve.");
            ImGui::TextUnformatted("Follow"); Glass::Tip("Keep the view centred on the system's centre of mass or on one galaxy's core.");
            Glass::Segmented("follow", &follow_, kFollowNames, 4, 0, "Centre of mass, or the core of the first/second galaxy.");
        } else if (pane == Glass::kMain) {
            if (Glass::Section("BODIES", true)) {
                static const char* mLabels[5] = { "1k", "2k", "4k", "8k", "16k" };
                ImGui::TextUnformatted("Massive bodies"); Glass::Tip("Bodies that attract everything (stars of the galaxies plus their dark cores). The force loop costs tracers x massive per step, so this is the main cost knob.");
                if (Glass::Segmented("massive", &massIdx_, mLabels, 5, 0, "Number of gravitating bodies. More massive bodies give a smoother, more realistic potential but cost proportionally more.")) RequestRegen(0);
                Demos::Readout("Total", "%d", MassiveCount() + tracers_);
                if (genBusy_.load()) Glass::Secondary("Generating initial conditions...");
            }
            if (Glass::Section("PHYSICS", true)) {
                if (Glass::SliderFloat("Dark halo", &halo_, 0.0f, 1.5f, "%.2f")) RequestRegen(clock_ + 0.45f);
                Glass::Tip("Strength of an invisible dark-matter halo around each galaxy (a logarithmic potential, cut off just outside the disc). It flattens the rotation curve and keeps discs stable; the galaxies are re-seeded to match. The Antennae, the Mice, the cluster and the solar system have none.");
                if (Glass::More(2)) {
                    Glass::SliderFloat("Softening", &eps_, 0.005f, 0.3f, "%.3f", true);
                    Glass::Tip("Plummer softening length (5 kpc units). Smaller = sharper close encounters but needs a smaller time step; larger = smoother, collisionless galaxies.");
                    Glass::SliderInt("Steps per 1/60 s", &subs_, 1, 8, "%d");
                    Glass::Tip("How many integration steps run every 1/60 of a second, whatever the frame rate. Raises the simulated speed and the GPU load linearly.");
                }
            }
        } else if (pane == Glass::kLook) {
            if (Glass::Section("LOOK", true)) {
                if (Demos::PalettePicker("pal", &palette_, &reversed_, "Colours used by the 'Speed' and 'Density' modes and for the galaxies in 'Population' mode.")) palDirty_ = true;
                ImGui::TextUnformatted("Colour by"); Glass::Tip("Population: warm bulge, palette-coloured discs per galaxy. Speed: stars coloured by their current speed. Density: coloured by how crowded the pixel is.");
                Glass::Segmented("colorby", &colorMode_, kColorNames, 3, 0, "How stars are coloured.");
                ImGui::TextUnformatted("Background");
                Glass::Segmented("bg", &bg_, kBgNames, 3, 0, "Black, a deep-ink gradient with faint distant stars, or a soft procedural nebula tinted by the palette.");
                Glass::SliderFloat("Brightness", &bright_, 0.2f, 4.0f, "%.2f", true); Glass::Tip("Brightness of each star sprite before tone mapping.");
                Glass::SliderFloat("Glow", &glow_, 0.0f, 3.0f, "%.2f"); Glass::Tip("Amount of HDR bloom added from the blurred, downsampled image.");
                Glass::SliderFloat("Trails", &trail_, 0.0f, 0.97f, "%.2f"); Glass::Tip("Persistence of previous frames (motion-blur feedback). Long trails draw each star's path.");
                if (Glass::More(1)) {
                    Glass::SliderFloat("Star size", &size_, 0.5f, 3.0f, "%.2f px"); Glass::Tip("Radius of the Gaussian star sprite in pixels.");
                }
            }
            if (Glass::Section("TONEMAPPING", true)) {
                static const char* const kToneNames[3] = { "ACES", "AgX", "HDR" };
                Glass::Segmented("tonemap", &tonemap_, kToneNames, 3, 0,
                    "ACES: punchy filmic curve. AgX: preserves saturated star & nebula hues in dense cores. HDR: extended highlight shoulder for wider core headroom.");
                Glass::SliderFloat("Highlight shoulder", &shoulder_, 0.5f, 2.5f, "%.2fx");
                Glass::Tip("Highlight compression knee / headroom. Higher values retain more detail and colour in bright galactic cores.");
            }
            if (Glass::Section("CAMERA", true)) {
                Glass::ToggleRow("Auto-frame", &autoFrame_, true, "Fit view to system");
                Glass::Tip("Keeps the whole system filling the view as it spreads out (uses the RMS radius of the massive bodies). The wheel then adjusts the zoom relative to that.");
                Glass::SliderFloat("Auto-orbit", &autoOrbit_, 0.0f, 1.0f, "%.2f"); Glass::Tip("Slow automatic rotation around the system. Pauses while you drag, resumes after a moment.");
                {
                    const float gap = ImGui::GetStyle().ItemSpacing.x, bw = (ImGui::GetContentRegionAvail().x - gap * 2) / 3.0f;
                    if (Glass::Button("Top", false, bw)) { pitchT_ = 1.55f; }
                    Glass::Tip("Snap to a top-down view of the XY plane.");
                    ImGui::SameLine(0, gap);
                    if (Glass::Button("Edge-on", false, bw)) { pitchT_ = 0.02f; }
                    Glass::Tip("Snap to a side-on view along the XY plane.");
                    ImGui::SameLine(0, gap);
                    if (Glass::Button("3/4", false, bw)) { pitchT_ = 0.75f; }
                    Glass::Tip("Snap to the default three-quarter view.");
                }
                Glass::Secondary("Drag: orbit   Right-drag: pan   Wheel: zoom");
            }
        } else if (pane == Glass::kEngine) {
            if (Glass::Section("PRECISION", true)) {
                ImGui::TextUnformatted("Precision"); Glass::Tip("How positions and velocities are stored between steps.");
                int p = precision_;
                if (Glass::Segmented("prec", &p, kPrecNames, 2, 0, "FP32 is full float. FP16 rounds every stored position and velocity to binary16 each step (about 3 decimal digits): small kicks are lost and the orbits visibly drift.")) { precision_ = p; reupload_ = true; }
                if (Glass::ToggleRow("Compare FP32 | FP16", &compare_, true, "Split screen")) reupload_ = true;
                Glass::Tip("Runs both precisions side by side from identical initial conditions and shows the RMS position drift between them. Doubles the GPU work.");
                if (hasDoubles_) Glass::Secondary("FP64 shader ops are available on this GPU.");
            }
            if (Glass::Section("QUALITY", true)) {
                Demos::ApiSelector(c_.gpu12, xc_.G(), &api_);
                Glass::SliderFloat("Resolution", &res_, 0.4f, 1.0f, "%.2fx"); Glass::Tip("Internal render resolution as a fraction of the window. Lower it on modest GPUs.");
            }
            if (Glass::Section("LIVE", true)) {
                Demos::Readout("Simulated", "%.0f Myr", t_ * kMyr);
                if (cmpActive_) Demos::Readout("FP16 drift", "%.3f kpc rms", drift_ * kKpc);
            }
        }
    }

    // Labels over the two halves in compare mode, centred in the part of each half the UI leaves open.
    void Overlay(const Demos::Rect& safe) override
    {
        const float em = Glass::Em();
        if (compare_ || cmpActive_) {   // labels over the two halves
            ImDrawList* dl = ImGui::GetBackgroundDrawList();
            const ImVec2 ds = ImGui::GetIO().DisplaySize;
            const char* l[2] = { "FP32 reference", "FP16 half precision" };
            const ImU32 col[2] = { IM_COL32(62, 224, 255, 255), IM_COL32(255, 62, 157, 255) };
            for (int k = 0; k < 2; ++k) {
                const ImVec2 ts = ImGui::CalcTextSize(l[k]);
                const float cx = k == 0 ? (safe.x0 + ds.x * 0.5f) * 0.5f : (ds.x * 0.5f + std::min(safe.x1, ds.x)) * 0.5f, y = std::min(safe.y1, ds.y) - em * 2.0f;
                dl->AddRectFilled(ImVec2(cx - ts.x * 0.5f - em * 0.8f, y - em * 0.2f), ImVec2(cx + ts.x * 0.5f + em * 0.8f, y + ts.y + em * 0.2f), IM_COL32(11, 13, 26, 180), em);
                dl->AddText(ImVec2(cx - ts.x * 0.5f, y), col[k], l[k]);
            }
        }
    }

    void Settings(Demos::SettingsIO& io) override
    {
        io.Int("api", api_); io.Int("scenario", scenario_); io.Int("massive", massIdx_); io.Int("tracers", tracers_);
        io.Float("halo", halo_); io.Float("eps", eps_); io.Float("speed", speed_); io.Int("subs", subs_);
        io.Int("precision", precision_); io.Bool("compare", compare_);
        io.Int("palette", palette_); io.Bool("reversed", reversed_); io.Int("colorby", colorMode_); io.Int("bg", bg_);
        io.Float("bright", bright_); io.Float("size", size_); io.Float("glow", glow_); io.Float("exposure", exposure_); io.Float("trails", trail_);
        io.Int("tonemap", tonemap_); io.Float("shoulder", shoulder_);
        io.Bool("autoframe", autoFrame_); io.Float("autoorbit", autoOrbit_); io.Int("follow", follow_); io.Float("res", res_);
        if (io.Loading()) {
            api_ = std::clamp(api_, 0, 1); scenario_ = std::clamp(scenario_, 0, GalaxyIC::kScenarioCount - 1); massIdx_ = std::clamp(massIdx_, 0, 4);
            tonemap_ = std::clamp(tonemap_, 0, 2); shoulder_ = std::clamp(shoulder_, 0.5f, 2.5f);
            tracers_ = std::clamp(tracers_, 1000, 4000000); palette_ = std::clamp(palette_, 0, Demos::kPaletteCount - 1);
            colorMode_ = std::clamp(colorMode_, 0, 2); bg_ = std::clamp(bg_, 0, 2); follow_ = std::clamp(follow_, 0, 3);
            precision_ = std::clamp(precision_, 0, 1); subs_ = std::clamp(subs_, 1, 8);
            res_ = std::clamp(res_, 0.4f, 1.0f); palDirty_ = true;
            const GalaxyIC::Preset& p = GalaxyIC::GetPreset(scenario_);
            camDist_ = p.camDist; pitch_ = p.camPitch;
            regenAt_ = 0;
        }
    }

    void GetStats(Demos::Stats& s) const override
    {
        char b[48];
        const double ms = simMs_ + xc_.TimerMs(1, timerGfx_);
        std::snprintf(b, sizeof b, "%.2f", ms); s.cards[0] = { "GPU TIME", b, "ms", "GPU time for one frame: gravity steps, star splatting, glow and tone mapping." };
        std::snprintf(b, sizeof b, "%.1f", rate_ * 1e-9); s.cards[1] = { "INTERACTIONS", b, "G/s", "Pairwise gravitational interactions evaluated per second (tracers x massive bodies x steps, both universes in compare mode)." };
        std::snprintf(b, sizeof b, "%.0f", t_ * kMyr); s.cards[2] = { "SIM TIME", b, "Myr", "Simulated time since the scenario started (1 time unit = 30 Myr)." };
        if (cmpActive_) { std::snprintf(b, sizeof b, "%.3f", drift_ * kKpc); s.cards[3] = { "FP16 DRIFT", b, "kpc rms", "RMS position difference between the FP32 and FP16 universes over a sample of bodies." }; }
        else {
            const int n = ic_.N ? ic_.N : MassiveCount() + tracers_;
            if (n >= 1000000) std::snprintf(b, sizeof b, "%.2fM", n / 1e6); else std::snprintf(b, sizeof b, "%.1fk", n / 1e3);
            s.cards[3] = { "BODIES", b, "", "Total bodies: massive plus tracer stars." };
        }
        s.history = (float)(rate_ * 1e-9);
        char cap[160];
        std::snprintf(cap, sizeof cap, "%s  -  %s  -  %d massive", GalaxyIC::GetPreset(scenario_).name, cmpActive_ ? "FP32 vs FP16" : (precision_ ? "FP16" : "FP32"), ic_.M ? ic_.M : MassiveCount());
        s.capsule = genBusy_.load() ? "Generating initial conditions..." : cap;
        s.subtitle = std::string("Galaxy Collider  \xC2\xB7  ") + Demos::ApiName(xc_.G()) + " compute  \xC2\xB7  " +
                     (xc_.D3D12() && (Kernel() & 1) ? "wave-op" : "tiled") + " all-pairs gravity" + (xc_.D3D12() && (Kernel() & 2) ? ", FP16 pairs" : "");
    }

    void Reset() override { reupload_ = true; }

    void Arg(const std::string& kv) override
    {
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) return;
        const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
        const float f = (float)std::atof(v.c_str());
        if (k == "api") { api_ = v == "12" || v == "d3d12" ? 1 : 0; }
        else if (k == "kernel") { kernelArg_ = v == "tiled" ? 0 : v == "wave" ? 1 : v == "fp16" ? 2 : v == "fp16wave" ? 3 : -1; }
        else if (k == "scenario") { int i = GalaxyIC::FindPreset(v.c_str()); if (i < 0 && !v.empty() && std::isdigit((unsigned char)v[0])) i = std::clamp(std::atoi(v.c_str()), 0, GalaxyIC::kScenarioCount - 1); if (i >= 0) SelectScenario(i, false); }
        else if (k == "bodies") {
            const int n = std::max(2048, std::atoi(v.c_str()));
            int mi = 0; while (mi < 4 && kMassiveChoices[mi + 1] <= n / 16) ++mi;
            massIdx_ = mi; tracers_ = std::max(1000, n - kMassiveChoices[mi]); RequestRegen(0);
        }
        else if (k == "massive") { for (int i = 0; i < 5; ++i) if (kMassiveChoices[i] == std::atoi(v.c_str())) massIdx_ = i; RequestRegen(0); }
        else if (k == "tracers") { tracers_ = std::clamp(std::atoi(v.c_str()), 1000, 4000000); RequestRegen(0); }
        else if (k == "compare") { compare_ = f != 0; reupload_ = true; }
        else if (k == "precision") { precision_ = (v == "fp16" || v == "16" || v == "1") ? 1 : 0; reupload_ = true; }
        else if (k == "cam") {
            float q[3] = { 0, 0, 0 }; int n = 0; const char* s = v.c_str();
            while (n < 3 && *s) { char* e = nullptr; q[n++] = (float)std::strtod(s, &e); if (e == s) break; s = (*e == ',') ? e + 1 : e; }
            const float y = q[0], p = q[1], d = q[2];
            if (n >= 2) { yaw_ = y * 0.0174533f; pitch_ = std::clamp(p * 0.0174533f, -1.55f, 1.55f); if (d > 0) { camDist_ = d; autoFrame_ = false; } autoOrbit_ = 0; pitchT_ = NAN; }
        }
        else if (k == "time") { argSteps_ = std::max(0, std::atoi(v.c_str())); reupload_ = true; }
        else if (k == "seed") { seed_ = (uint32_t)std::atoi(v.c_str()); RequestRegen(0); }
        else if (k == "palette") { palette_ = std::clamp(std::atoi(v.c_str()), 0, Demos::kPaletteCount - 1); palDirty_ = true; }
        else if (k == "colorby") { colorMode_ = std::clamp(std::atoi(v.c_str()), 0, 2); }
        else if (k == "bg") { bg_ = std::clamp(std::atoi(v.c_str()), 0, 2); }
        else if (k == "halo") { halo_ = f; RequestRegen(0); }
        else if (k == "trails") { trail_ = f; }
        else if (k == "autoorbit") { autoOrbit_ = f; }
        else if (k == "follow") { follow_ = std::clamp(std::atoi(v.c_str()), 0, 3); }
        else if (k == "glow") { glow_ = f; }
        else if (k == "bright") { bright_ = f; }
        else if (k == "exposure") { exposure_ = f; }
        else if (k == "tonemap") {
            std::string lv = v; for (char& ch : lv) ch = (char)std::tolower((unsigned char)ch);
            if (lv == "aces") tonemap_ = 0;
            else if (lv == "agx") tonemap_ = 1;
            else if (lv == "hdr") tonemap_ = 2;
            else tonemap_ = std::clamp(std::atoi(v.c_str()), 0, 2);
        }
        else if (k == "shoulder") { shoulder_ = std::clamp(f, 0.5f, 2.5f); }
        else if (k == "size") { size_ = f; }
        else if (k == "subs") { subs_ = std::clamp(std::atoi(v.c_str()), 1, 8); }
        else if (k == "speed") { speed_ = f; }
        else if (k == "eps") { eps_ = f; }
        else if (k == "autoframe") { autoFrame_ = f != 0; }
        else if (k == "freeze") { freeze_ = f != 0; }
    }

private:
    // ------------------------------------------------------------------ state helpers
    struct Uni { Demos::XBuf pos, vel, acc; };

    bool Want12() const { return api_ == 1 && c_.gpu12 && !c_.gpu12->Lost(); }
    bool Ready12() const { return shSim_.Ready12() && shStat_.Ready12() && shRender_.Ready12() && shPost_.Ready12(); }
    // Form of the force kernel: bit 0 = wave ops, bit 1 = FP16 pair maths. D3D11 has only the tiled FP32 one.
    int Kernel() const
    {
        if (!xc_.D3D12()) return 0;
        const int k = kernelArg_ >= 0 ? kernelArg_ : kDefaultKernel;
        return kAcc_[k].pso ? k : 0;
    }
    void FlushLog()
    {
        const std::string api = std::string(Demos::ApiName(xc_.G())) + " kernel" + std::to_string(Kernel());
        log_.Flush("galaxy_step", api.c_str()); logGfx_.Flush("galaxy_render", api.c_str());
    }
    void SwitchApi(Demos::Gpu12* g)
    {
        FlushLog();
        ReleaseResources();   // on the API that made them
        xc_.Use(g);
        palDirty_ = true;
        reupload_ = haveIc_;  // back to the initial conditions
        readPending_ = false;
    }
    void ReleaseResources()
    {
        ReleaseUnis(); ReleaseTargets();
        xc_.Release(pal12_); pal_.Release(); xc_.Release(partial_);
        Demos::SafeRelease(staging_); if (xc_.G()) xc_.G()->Release(rb12_);
    }
    void MakePalette()
    {
        if (!xc_.D3D12()) { Demos::PaletteTexture(c_.dev, c_.ctx, pal_, palette_, reversed_); return; }
        uint32_t px[256];
        for (int x = 0; x < 256; ++x) {
            float c[3]; Demos::PaletteColor(palette_, (reversed_ ? 255 - x : x) / 255.0f, c);
            const auto u8 = [](float v) { return (uint32_t)std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f); };
            px[x] = u8(c[0]) | (u8(c[1]) << 8) | (u8(c[2]) << 16) | 0xFF000000u;
        }
        if (!pal12_.w && !xc_.Create(pal12_, 256, 1, DXGI_FORMAT_R8G8B8A8_UNORM)) return;
        xc_.UploadTexture(pal12_, px, sizeof(px));
    }
    Demos::XRef Pal() { Demos::XRef x; x.srv = pal_.srv; x.r = &pal12_.b; return x; }
    bool EnsureReadback()
    {
        if (!partial_.count && !xc_.Create(partial_, 16, 256)) return false;
        const UINT bytes = 128 * 32 + 4 * 16;
        if (xc_.D3D12()) return rb12_.bytes || xc_.G()->CreateReadback(rb12_, bytes);
        if (staging_) return true;
        D3D11_BUFFER_DESC d = {};
        d.ByteWidth = bytes; d.Usage = D3D11_USAGE_STAGING; d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        d.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED; d.StructureByteStride = 16;
        return SUCCEEDED(c_.dev->CreateBuffer(&d, nullptr, &staging_));
    }

    int MassiveCount() const { return kMassiveChoices[std::clamp(massIdx_, 0, 4)]; }

    void SelectScenario(int i, bool fromUi)
    {
        (void)fromUi;
        scenario_ = i;
        const GalaxyIC::Preset& p = GalaxyIC::GetPreset(i);
        eps_ = p.eps; speed_ = p.speed; subs_ = p.subs; camDist_ = p.camDist; pitch_ = p.camPitch;
        pitchT_ = NAN; zoomMul_ = 1.0f; if (i == GalaxyIC::Cluster) tracers_ = std::min(tracers_, 60000);
        seed_ = seed_ * 747796405u + 2891336453u;
        RequestRegen(0);
    }
    void RequestRegen(double at) { regenAt_ = at; regenPending_ = true; }

    void ReleaseUnis() { for (Uni& u : uni_) { xc_.Release(u.pos); xc_.Release(u.vel); xc_.Release(u.acc); } }
    void ReleaseTargets()
    {
        for (Demos::XTex* t : { &hdr_[0], &hdr_[1], &g1_, &g2_, &s1_, &s2_ }) xc_.Release(*t);
        xc_.Release(out_); xc_.Release(accum_); tW_ = tH_ = 0;
    }

    bool EnsureTargets(int W, int H)
    {
        if (W == tW_ && H == tH_ && out_.w) return true;
        ReleaseTargets();
        const int w1 = std::max(8, W / 4), h1 = std::max(8, H / 4), w2 = std::max(4, W / 16), h2 = std::max(4, H / 16);
        const DXGI_FORMAT fmt = DXGI_FORMAT_R16G16B16A16_FLOAT;
        const bool ok = xc_.Create(hdr_[0], W, H, fmt) && xc_.Create(hdr_[1], W, H, fmt) && xc_.Create(g1_, w1, h1, fmt)
                     && xc_.Create(g2_, w2, h2, fmt) && xc_.Create(out_, W, H, DXGI_FORMAT_R8G8B8A8_UNORM)
                     && xc_.Create(accum_, 16, (UINT)W * (UINT)H, nullptr, true);
        // The blur chain ping-pongs g1/g2 through their own pair: allocate the partners lazily below.
        if (!ok) {
            if (xc_.D3D12()) api_ = 0; else failed_ = true;   // D3D12 falls back to D3D11
            ReleaseTargets(); return false;
        }
        ClearHistory();
        tW_ = W; tH_ = H;
        return true;
    }

    void ClearHistory() { xc_.Clear(hdr_[0]); xc_.Clear(hdr_[1]); }

    // ------------------------------------------------------------------ generation / upload
    void PollGeneration(const Demos::FrameArgs&)
    {
        if (genDone_.load(std::memory_order_acquire)) {
            if (gen_.joinable()) gen_.join();
            genDone_ = false; genBusy_ = false;
            ic_ = std::move(genRes_);
            icScenario_ = genScenario_;
            reupload_ = true;
            haveIc_ = true;
        }
        if (regenPending_ && !genBusy_.load() && clock_ >= regenAt_) {
            regenPending_ = false;
            GalaxyIC::Params p;
            p.scenario = scenario_; p.massive = MassiveCount(); p.total = p.massive + tracers_;
            p.halo = GalaxyIC::GetPreset(scenario_).halo ? halo_ : 0.0f; p.seed = seed_; p.eps = eps_;
            genScenario_ = scenario_;
            genBusy_ = true; genDone_ = false;
            if (gen_.joinable()) gen_.join();
            gen_ = std::thread([this, p] { GalaxyIC::Generate(p, genRes_); genDone_.store(true, std::memory_order_release); });
        }
    }

    bool Upload()
    {
        reupload_ = false;
        if (!haveIc_ || ic_.N <= 0) return true;
        ReleaseUnis();
        cmpActive_ = compare_;
        const int nUni = cmpActive_ ? 2 : 1;
        for (int u = 0; u < nUni; ++u) {
            if (!xc_.Create(uni_[u].pos, 16, (UINT)ic_.N, ic_.pos.data()) || !xc_.Create(uni_[u].vel, 16, (UINT)ic_.N, ic_.vel.data())
                || !xc_.Create(uni_[u].acc, 16, (UINT)ic_.N)) {
                if (xc_.D3D12()) api_ = 0; else failed_ = true;
                ReleaseUnis(); return false;
            }
        }
        t_ = 0; drift_ = 0; rate_ = 0;
        simEps_ = eps_;
        // a(x0) for the first kick: run CSAcc with dt = 0.
        for (int u = 0; u < nUni; ++u) RunSim(u, 0.0f, false);
        CheckKernel();
        preRun_ = argSteps_; argSteps_ = 0;
        ClearHistory();
        drift_ = 0; haveCom_ = false; readPending_ = false;
        if (follow_ == 0 || true) { comTarget_[0] = comTarget_[1] = comTarget_[2] = 0; }
        return true;
    }

    // ------------------------------------------------------------------ simulation
    void FillSim(SimCB& cb, int u, float dt, bool kickOnly) const
    {
        (void)kickOnly;
        cb = {};
        cb.N = (uint32_t)ic_.N; cb.M = (uint32_t)ic_.M; cb.dt = dt; cb.eps2 = simEps_ * simEps_;
        cb.quant = (cmpActive_ ? u == 1 : precision_ == 1) ? 1u : 0u;
        cb.nCores = (uint32_t)ic_.nCores;
        for (int g = 0; g < 4; ++g) { cb.cores[g] = ic_.cores[g]; cb.haloV2[g] = ic_.haloV2[g]; cb.haloRc2[g] = ic_.haloRc2[g]; cb.haloRt2[g] = ic_.haloRt2[g]; }
    }
    void RunSim(int u, float dt, bool withKick)
    {
        SimCB cb; FillSim(cb, u, dt, withKick);
        Uni& s = uni_[u];
        const UINT groups = ((UINT)ic_.N + 255) / 256;
        if (withKick) xc_.Run(kKick_, {}, { s.pos, s.vel, s.acc }, &cb, sizeof cb, groups);
        xc_.Run(kAcc_[Kernel()], {}, { s.pos, s.vel, s.acc }, &cb, sizeof cb, groups);
    }
    // Measurement log only (SIMD_GPU_LOG): how far the chosen force kernel's accelerations are from the tiled
    // FP32 kernel's, on the same initial positions.
    void CheckKernel()
    {
        char path[MAX_PATH] = {};
        if (Kernel() == 0 || !GetEnvironmentVariableA("SIMD_GPU_LOG", path, MAX_PATH)) return;
        const int chosen = Kernel(), keep = kernelArg_;
        const UINT n = (UINT)std::min(ic_.N, 1 << 16);
        std::vector<float> a((size_t)n * 4), b((size_t)n * 4);
        const auto read = [&](std::vector<float>& out) {
            xc_.End();
            const bool ok = xc_.G()->ReadNow(uni_[0].acc.b, out.data(), (uint64_t)n * 16);
            return xc_.Begin() && ok;
        };
        const bool got = read(a);
        kernelArg_ = 0; RunSim(0, 0.0f, false);
        const bool ref = read(b);
        kernelArg_ = keep;
        if (!got || !ref) return;
        double sum = 0, worst = 0;
        for (UINT i = 0; i < n; ++i) {
            const float* x = &a[i * 4], *y = &b[i * 4];
            const double len = std::sqrt((double)y[0] * y[0] + (double)y[1] * y[1] + (double)y[2] * y[2]) + 1e-12;
            const double e = std::sqrt((double)(x[0] - y[0]) * (x[0] - y[0]) + (double)(x[1] - y[1]) * (x[1] - y[1]) + (double)(x[2] - y[2]) * (x[2] - y[2])) / len;
            sum += e; worst = std::max(worst, e);
        }
        FILE* f = nullptr;
        if (!fopen_s(&f, path, "a") && f) {
            std::fprintf(f, "galaxy_force_error,kernel%d,mean=%.2e,max=%.2e,n=%u\n", chosen, sum / n, worst, n);
            std::fclose(f);
        }
    }
    void StepSim(float dt)
    {
        simEps_ = eps_;
        const int nUni = cmpActive_ ? 2 : 1;
        for (int u = 0; u < nUni; ++u) RunSim(u, dt, true);
    }

    // ------------------------------------------------------------------ camera
    void UpdateCamera(const Demos::FrameArgs& a)
    {
        const Demos::Input& in = a.input;
        bool touched = false;
        if (in.hover && in.down[0]) { yaw_ -= in.du * 6.0f; pitch_ = std::clamp(pitch_ + in.dv * 3.5f, -1.55f, 1.55f); pitchT_ = NAN; touched = true; }
        if (in.hover && (in.down[1] || in.down[2])) {
            const float sc = 0.966f * camDist_;
            float r[3], u[3], f[3]; CamBasis(r, u, f);
            for (int k = 0; k < 3; ++k) tgt_[k] += -r[k] * in.du * in.aspect * sc + u[k] * in.dv * sc;
            follow_ = 0; touched = true;
        }
        if (in.hover && in.wheel != 0) {
            if (autoFrame_) zoomMul_ = std::clamp(zoomMul_ * std::exp(-in.wheel * 0.12f), 0.15f, 6.0f);
            else camDist_ = std::clamp(camDist_ * std::exp(-in.wheel * 0.12f), 0.4f, 80.0f);
        }
        if (autoFrame_ && haveCom_ && rmsR_ > 0) {
            // The Toomre encounters get more room: their tails reach far beyond the bodies that set the radius.
            const bool toomre = scenario_ == GalaxyIC::Antennae || scenario_ == GalaxyIC::Mice;
            const float open = std::clamp((float)a.height / std::max(1.0f, std::min(a.safe.x1 - a.safe.x0, a.safe.y1 - a.safe.y0)), 1.0f, 1.6f);
            const float want = std::clamp((scenario_ == GalaxyIC::Cluster ? 2.8f : (toomre ? kFrameK * 1.85f : kFrameK) * rmsR_) * open * zoomMul_ * (cmpActive_ ? 1.8f : 1.0f), 0.8f, 60.0f);
            camDist_ += (want - camDist_) * (1.0f - std::exp(-a.dt * 2.5f));
        }
        if (touched) lastTouch_ = clock_;
        if (!std::isnan(pitchT_)) {
            pitch_ += (pitchT_ - pitch_) * (1.0f - std::exp(-a.dt * 6.0f));
            if (std::fabs(pitchT_ - pitch_) < 0.003f) pitchT_ = NAN;
        }
        if (autoOrbit_ > 0 && !a.paused && clock_ - lastTouch_ > 2.0) yaw_ += a.dt * 0.12f * autoOrbit_ * 2.0f;
        if (follow_ != 0 && haveCom_) {
            const float k = 1.0f - std::exp(-a.dt * 4.0f);
            const float* want = follow_ == 1 ? com_ : (follow_ == 2 || ic_.nCores < 2 ? core_[0] : core_[1]);
            for (int i = 0; i < 3; ++i) tgt_[i] += (want[i] - tgt_[i]) * k;
        }
        yaw_ = std::fmod(yaw_, 6.2831853f);
    }
    void CamBasis(float* r, float* u, float* f) const
    {
        const float cp = std::cos(pitch_), sp = std::sin(pitch_), cy = std::cos(yaw_), sy = std::sin(yaw_);
        const float e[3] = { camDist_ * cp * cy, camDist_ * cp * sy, camDist_ * sp };
        float fw[3] = { -e[0], -e[1], -e[2] };
        const float fl = std::sqrt(fw[0] * fw[0] + fw[1] * fw[1] + fw[2] * fw[2]);
        for (float& x : fw) x /= fl;
        // right = normalize(cross(fwd, worldUp(0,0,1)))
        float rr[3] = { fw[1], -fw[0], 0 };
        float rl = std::sqrt(rr[0] * rr[0] + rr[1] * rr[1]); if (rl < 1e-5f) { rr[0] = 1; rr[1] = 0; rl = 1; }
        for (float& x : rr) x /= rl;
        const float uu[3] = { rr[1] * fw[2] - rr[2] * fw[1], rr[2] * fw[0] - rr[0] * fw[2], rr[0] * fw[1] - rr[1] * fw[0] };
        // up = cross(right, fwd) -> already computed above as right x fwd
        for (int i = 0; i < 3; ++i) { r[i] = rr[i]; u[i] = uu[i]; f[i] = fw[i]; }
    }
    void ViewRows(float aspect, float* rows) const
    {
        float r[3], u[3], f[3]; CamBasis(r, u, f);
        const float cp = std::cos(pitch_), sp = std::sin(pitch_), cy = std::cos(yaw_), sy = std::sin(yaw_);
        const float e[3] = { tgt_[0] + camDist_ * cp * cy, tgt_[1] + camDist_ * cp * sy, tgt_[2] + camDist_ * sp };
        const float fy = 1.0f / std::tan(0.45f), fx = fy / aspect;
        auto dot3 = [](const float* a, const float* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
        for (int i = 0; i < 3; ++i) { rows[i] = r[i] * fx; rows[4 + i] = u[i] * fy; rows[8 + i] = 0; rows[12 + i] = f[i]; }
        rows[3] = -dot3(r, e) * fx; rows[7] = -dot3(u, e) * fy; rows[11] = 0; rows[15] = -dot3(f, e);
    }

    // ------------------------------------------------------------------ rendering
    // The UI covers part of the window: slide the view so the system sits in the middle of the open part (in
    // compare mode, each universe in the open part of its half). Offsets are in render pixels; they glide when
    // a panel opens or closes, and jump while paused. Returns true when they changed.
    bool UpdateCentre(const Demos::FrameArgs& a, int W, int H)
    {
        const float kx = (float)W / std::max(1, a.width), ky = (float)H / std::max(1, a.height);
        const float x0 = std::clamp(a.safe.x0 * kx, 0.0f, W * 0.45f), x1 = std::clamp(a.safe.x1 * kx, W * 0.55f, (float)W);
        const float y0 = std::clamp(a.safe.y0 * ky, 0.0f, H * 0.3f), y1 = std::clamp(a.safe.y1 * ky, H * 0.7f, (float)H);
        const bool cmp = compare_;
        const float want[3] = { (cmp ? (x0 + W * 0.5f) * 0.5f - W * 0.25f : (x0 + x1 - W) * 0.5f), (cmp ? (W * 0.5f + x1) * 0.5f - W * 0.75f : 0.0f), (y0 + y1 - H) * 0.5f };
        const float k = a.paused || !centred_ ? 1.0f : 1.0f - std::exp(-a.dt * 8.0f);
        bool moved = false;
        for (int i = 0; i < 3; ++i) {
            const float d = (want[i] - shift_[i]) * k;
            if (std::fabs(d) > 0.05f) { shift_[i] += d; moved = true; }
        }
        centred_ = true;
        return moved;
    }
    void Render(const Demos::FrameArgs& a, bool cmp, int W, int H)
    {
        const int nUni = cmp ? 2 : 1;
        const float nvis = (float)std::max(1, ic_.N);
        const float bright = bright_ * ic_.brightMul * 2.2f * std::min(3.0f, std::pow(32768.0f / nvis, 0.6f));
        const float sigma = std::max(0.5f, size_ * res_ * (scenario_ == GalaxyIC::Cluster ? 0.55f : 1.0f));
        for (int u = 0; u < nUni; ++u) {
            const int vw = cmp ? W / 2 : W, x0 = cmp ? u * (W / 2) : 0;
            SplatCB cb = {};
            ViewRows((float)vw / H, cb.vp);
            cb.N = (uint32_t)ic_.N; cb.accW = (uint32_t)W; cb.x0 = (uint32_t)x0; cb.vw = (uint32_t)vw; cb.vh = (uint32_t)H;
            cb.mode = (uint32_t)colorMode_ | (scenario_ == GalaxyIC::Cluster ? 4u : 0u); cb.sigma = sigma; cb.bright = bright;
            cb.speedScale = 1.6f; cb.massRef = ic_.massRef; cb.nGal = (uint32_t)ic_.nGal;
            cb.shiftX = shift_[cmp ? u : 0]; cb.shiftY = shift_[2];
            for (int g = 0; g < 4; ++g) cb.galT[g] = ic_.galT[g];
            xc_.Run(kSplat_, { uni_[u].pos, uni_[u].vel, Pal() }, { accum_ }, &cb, sizeof cb, ((UINT)ic_.N + 255) / 256);
        }
        // accumulation -> HDR with persistence
        const ResCB rc = { (uint32_t)W, (uint32_t)H, (uint32_t)colorMode_, trail_ > 0 ? std::pow(trail_, std::max(0.2f, a.dt * 60.0f)) : 0.0f, 4096.0f, 60.0f, 0, 0 };
        xc_.Run(kResolve_, { hdr_[cur_], Pal() }, { hdr_[cur_ ^ 1], accum_ }, &rc, sizeof rc, (W + 7) / 8, (H + 7) / 8);
        cur_ ^= 1;
        // glow: 1/4 and 1/16 resolution chains
        ID3D11SamplerState* lin = Demos::LinearClamp(c_.dev);
        auto pass = [&](const Demos::XKernel& k, const Demos::XTex& src, const Demos::XTex& dst, float dx, float dy, float tx, float ty) {
            BlurCB b = { (uint32_t)dst.w, (uint32_t)dst.h, dx, dy, tx, ty, 0, 0 };
            xc_.Run(k, { src }, { dst }, &b, sizeof b, (dst.w + 7) / 8, (dst.h + 7) / 8, 1, { lin });
        };
        // temp textures for the separable blur: reuse out_ is wrong size, so keep two scratch images
        if (!EnsureScratch()) return;
        pass(kDown_, hdr_[cur_], g1_, 0, 0, 1.0f / W, 1.0f / H);
        pass(kBlur_, g1_, s1_, 1.0f, 0, 0, 0);
        pass(kBlur_, s1_, g1_, 0, 1.0f, 0, 0);
        pass(kDown_, g1_, g2_, 0, 0, 1.0f / g1_.w, 1.0f / g1_.h);
        pass(kBlur_, g2_, s2_, 1.0f, 0, 0, 0);
        pass(kBlur_, s2_, g2_, 0, 1.0f, 0, 0);
        // tone map
        ToneCB tc = {};
        tc.W = (uint32_t)W; tc.H = (uint32_t)H; tc.bg = (uint32_t)bg_; tc.split = cmp ? 1u : 0u;
        tc.exposure = exposure_; tc.glow = glow_ * 0.7f; tc.yaw = yaw_; tc.gmix = 0.2f;
        float c1[3], c2[3]; Demos::PaletteColor(palette_, reversed_ ? 0.75f : 0.25f, c1); Demos::PaletteColor(palette_, reversed_ ? 0.25f : 0.8f, c2);
        for (int i = 0; i < 3; ++i) { tc.neb1[i] = c1[i] * 0.22f; tc.neb2[i] = c2[i] * 0.22f; }
        tc.centre[0] = 0.5f + shift_[0] / W; tc.centre[1] = 0.5f + shift_[2] / H;
        tc.tonemap = (float)tonemap_; tc.shoulder = shoulder_;
        xc_.Run(kTone_, { hdr_[cur_], g1_, g2_ }, { out_ }, &tc, sizeof tc, (W + 7) / 8, (H + 7) / 8, 1, { lin });
    }

    bool EnsureScratch()
    {
        if (s1_.w && s1_.w == g1_.w && s1_.h == g1_.h && s2_.w == g2_.w && s2_.h == g2_.h) return true;
        if (!xc_.Create(s1_, g1_.w, g1_.h, DXGI_FORMAT_R16G16B16A16_FLOAT) || !xc_.Create(s2_, g2_.w, g2_.h, DXGI_FORMAT_R16G16B16A16_FLOAT)) { failed_ = true; return false; }
        return true;
    }

    // ------------------------------------------------------------------ readback (drift, centre of mass, cores)
    void Readback(bool cmp)
    {
        ID3D11DeviceContext* ctx = c_.ctx;
        if (!EnsureReadback()) return;
        if (readPending_) {
            D3D11_MAPPED_SUBRESOURCE m = {};
            float copy[(128 * 32 + 4 * 16) / 4];
            bool got = false;
            if (xc_.D3D12()) { got = xc_.G()->Poll(rb12_, copy); m.pData = copy; }
            else got = SUCCEEDED(ctx->Map(staging_, 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &m));
            if (got) {
                const float* f = (const float*)m.pData;
                double cm[4] = {}, d2 = 0, r2 = 0;
                for (int g = 0; g < readGroups_; ++g) {
                    for (int k = 0; k < 4; ++k) cm[k] += f[g * 8 + k];
                    d2 += f[g * 8 + 4]; r2 += f[g * 8 + 5];
                }
                if (cm[3] > 0) { com_[0] = (float)(cm[0] / cm[3]); com_[1] = (float)(cm[1] / cm[3]); com_[2] = (float)(cm[2] / cm[3]); }
                const float* cr = (const float*)((const char*)m.pData + 128 * 32);
                for (int g = 0; g < 2; ++g) for (int k = 0; k < 3; ++k) core_[g][k] = cr[g * 4 + k];
                const int denom = std::max(1, readN_);
                drift_ = (float)std::sqrt(d2 / denom);
                rmsR_ = (float)std::sqrt(r2 / std::max(1, ic_.M)); haveCom_ = true;
                if (!xc_.D3D12()) ctx->Unmap(staging_, 0);
                readPending_ = false;
            }
        }
        if (readPending_ || ++readTick_ < 6) return;
        if (!cmp && follow_ == 0 && !autoFrame_) return;
        readTick_ = 0;
        const int M = ic_.M, S = std::min(8192, ic_.N - M), stride = S > 0 ? std::max(1, (ic_.N - M) / S) : 1;
        const int T = M + S, groups = (T + 255) / 256;
        if (groups > 128) return;
        StatCB sc = { (uint32_t)M, (uint32_t)ic_.N, (uint32_t)S, (uint32_t)stride };
        Uni& B = uni_[cmp ? 1 : 0];
        xc_.Run(kStat_, { uni_[0].pos, B.pos }, { partial_ }, &sc, sizeof sc, ((UINT)T + 255) / 256);
        // copy a range of one of our buffers into the readback buffer
        const auto copy = [&](Demos::XBuf& src, UINT from, UINT to, UINT bytes) {
            if (xc_.D3D12()) { xc_.G()->Copy(rb12_, src.b, from, to, bytes); return; }
            D3D11_BOX box = { from, 0, 0, from + bytes, 1, 1 };
            ctx->CopySubresourceRegion(staging_, 0, to, 0, 0, src.a.buf, 0, &box);
        };
        copy(partial_, 0, 0, (UINT)groups * 32);
        for (int g = 0; g < 2; ++g) {
            const uint32_t ci = ic_.cores[std::min(g, std::max(0, ic_.nGal - 1))];
            copy(uni_[0].pos, ci * 16u, 128 * 32 + g * 16, 16);
        }
        if (xc_.D3D12()) xc_.G()->Issue(rb12_);
        readGroups_ = groups; readN_ = T; readPending_ = true;
    }

    // ------------------------------------------------------------------ members
    Demos::Context c_;
    Demos::XCompute xc_;
    Demos::XShaders shSim_, shStat_, shRender_, shPost_;
    Demos::XKernel kKick_, kAcc_[4], kStat_, kSplat_, kResolve_, kDown_, kBlur_, kTone_;
    static constexpr int kDefaultKernel = 0;
    int api_ = 0, kernelArg_ = -1;   // D3D11 by default: D3D12 measured about 6% slower per gravity step here
    Demos::GpuTimer timerSim_, timerGfx_;
    Demos::GpuLog log_, logGfx_;
    Uni uni_[2];
    Demos::XTex hdr_[2], g1_, g2_, s1_, s2_, pal12_;
    int cur_ = 0;
    Demos::XOut out_;
    Demos::Tex2D pal_;
    Demos::XBuf accum_, partial_;
    ID3D11Buffer* staging_ = nullptr;
    Demos::Readback12 rb12_;
    int tW_ = 0, tH_ = 0;
    bool failed_ = false, hasDoubles_ = false;

    // generation
    GalaxyIC::Result ic_, genRes_;
    std::thread gen_;
    std::atomic<bool> genDone_{ false }, genBusy_{ false };
    bool haveIc_ = false, regenPending_ = false, reupload_ = false, cmpActive_ = false;
    int genScenario_ = 0, icScenario_ = 0;
    double regenAt_ = 0, clock_ = 0;
    uint32_t seed_ = 7;
    int argSteps_ = 0, preRun_ = 0;

    // sim state
    float t_ = 0, simEps_ = 0.07f;
    double rate_ = 0, simMs_ = 0;
    float stepAcc_ = 0;      // integration steps owed
    float drift_ = 0;
    float com_[3] = {}, core_[2][3] = {};
    bool haveCom_ = false, readPending_ = false;
    float rmsR_ = 0, zoomMul_ = 1.0f;
    int readTick_ = 0, readGroups_ = 0, readN_ = 1;

    // camera
    float yaw_ = 0.6f, pitch_ = 0.75f, camDist_ = 8.5f, tgt_[3] = {}, comTarget_[3] = {}, pitchT_ = NAN;
    double lastTouch_ = -10;
    bool panned_ = false;
    float shift_[3] = {};   // view centre offset: x (left or only view), x (right view), y
    bool centred_ = false;

    // settings
    int scenario_ = 0, massIdx_ = 2, tracers_ = 500000, subs_ = 2, precision_ = 0, palette_ = 0, colorMode_ = 0, bg_ = 1, follow_ = 0;
    float halo_ = 0.8f, eps_ = 0.07f, speed_ = 1.0f, bright_ = 1.0f, size_ = 1.0f, glow_ = 0.3f, exposure_ = 1.1f, trail_ = 0.0f, autoOrbit_ = 0.5f, res_ = 1.0f;
    int tonemap_ = 0; float shoulder_ = 1.0f;
    bool autoFrame_ = true, compare_ = false, reversed_ = false, palDirty_ = true, freeze_ = false;
};

} // namespace

REGISTER_DEMO(4, "galaxy", GalaxyDemo);
