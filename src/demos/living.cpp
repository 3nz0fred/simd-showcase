// Living Patterns: GPU slime-mould agents (Physarum), multi-species slime, and Gray-Scott reaction-diffusion.
//  - Slime / Multi: millions of agents in a structured buffer sense a trail grid, steer, move and deposit
//    into it with InterlockedAdd (fixed point); a second pass diffuses + decays the trail and applies the brush.
//  - Reaction: Gray-Scott on a two-channel float grid, bump-lit like glossy wet paint.
#include <algorithm>
#include <cctype>
#include <cmath>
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

// ------------------------------------------------------------------------------------------ data
struct CB {
    float res[2]; uint32_t nAgents, frame;
    float sa, sd, turn, speed;
    float swirl, dep, decay, diff;
    uint32_t nSpec, heading, initMode, mode;
    float jitter, depBoost, foodAmt, time;
    float w[3][4];
    float brushA[4], brushB[4], brushC[4];
    float exposure, glow, kick, treble;
    float bg[3], invert;
    float invMean[3], bump;
    float spec, lightAng, rdF, rdK;
    float rdDu, rdDv, rdDt, grad;
    float specT[4];
    float aspect; uint32_t seed; float p0, p1;
};

struct SP {   // slime parameters
    const char* name;
    float sa, sd, turn, speed, dep, decay, diff, swirl;   // sa/turn in degrees
    int init;                                              // 0 random, 1 galaxy, 2 ring, 3 blob
    float K, glow;
    float inter, chase;                                    // multi-species: other-trail response, cyclic chase
};
const SP kSlimePresets[] = {
    { "Veins",    24, 13, 30, 1.0f, 1, .045f, .55f, 0,   0, .42f, 1.0f, 0, 0 },
    { "Networks", 40, 30, 28, 1.3f, 1, .060f, .50f, 0,   0, .40f, 1.0f, 0, 0 },
    { "Cells",   105, 12, 58, 1.0f, 1, .060f, .60f, 0,   0, .34f, 1.1f, 0, 0 },
    { "Galaxy",   22, 24, 26, 1.1f, 1, .040f, .50f, 0, 1, .36f, 1.3f, 0, 0 },
    { "Fibres",   12, 40,  9, 1.3f, 1, .030f, .45f, 0, 0, .34f, 1.1f, 0, 0 },
    { "Spores",   70,  9, 45, 0.9f, 1, .070f, .60f, 0,   0, .34f, 1.1f, 0, 0 },
};
const SP kMultiPresets[] = {
    { "Rivals",      30, 18, 30, 1.1f, 1, .050f, .50f, 0, 0, .28f, 1.0f, -0.8f, 0 },
    { "Chase",       28, 22, 28, 1.2f, 1, .055f, .50f, 0, 0, .28f, 1.0f, -0.2f, 0.9f },
    { "Symbiosis",   26, 16, 30, 1.0f, 1, .045f, .55f, 0, 0, .28f, 1.0f,  0.35f, 0 },
    { "Territories", 40, 25, 32, 1.1f, 1, .050f, .55f, 0, 0, .28f, 1.0f, -1.0f, 0 },
};
struct RP { const char* name; float f, k; };
const RP kRdPresets[] = {
    { "Coral", .0545f, .0620f }, { "Mitosis", .0367f, .0649f }, { "Fingerprints", .0290f, .0570f },
    { "Worms", .0780f, .0610f }, { "Solitons", .0300f, .0620f }, { "Holes", .0390f, .0580f },
    { "U-Skate", .0620f, .0609f }, { "Waves", .0140f, .0450f },
};
constexpr int kNSlime = (int)(sizeof kSlimePresets / sizeof *kSlimePresets);
constexpr int kNMulti = (int)(sizeof kMultiPresets / sizeof *kMultiPresets);
constexpr int kNRd = (int)(sizeof kRdPresets / sizeof *kRdPresets);

enum Mode { kSlime = 0, kReaction = 1, kMulti = 2 };

bool IEq(const std::string& a, const char* b)
{
    size_t n = std::strlen(b);
    if (a.size() != n) return false;
    for (size_t i = 0; i < n; i++) if (std::tolower((unsigned char)a[i]) != std::tolower((unsigned char)b[i])) return false;
    return true;
}

struct XPingPong {
    Demos::XTex t[2];
    int cur = 0;
    bool Create(Demos::XCompute& xc, int w, int h, DXGI_FORMAT fmt) { cur = 0; return xc.Create(t[0], w, h, fmt) && xc.Create(t[1], w, h, fmt); }
    void Release(Demos::XCompute& xc) { xc.Release(t[0]); xc.Release(t[1]); }
    Demos::XTex& Src() { return t[cur]; }
    Demos::XTex& Dst() { return t[cur ^ 1]; }
    void Swap() { cur ^= 1; }
    int W() const { return t[0].w; }
    int H() const { return t[0].h; }
};

class LivingDemo : public Demos::Demo {
public:
    const Demos::Info& GetInfo() const override
    {
        static const Demos::Info i{ "living", "Living Patterns", "LP",
            "Millions of slime-mould agents carve glowing networks; or watch reaction-diffusion grow coral, fingerprints and cells. Paint to steer them.",
            Glass::kGreen };
        return i;
    }

    bool WantsGpu12() const override { return true; }

    void Init(const Demos::Context& c) override
    {
        c_ = c;
        xc_.Init(c);
        timer_.Create(c.dev);
        ApplySlimePreset(0, false);
        ApplyMultiPreset(0, false);
        ApplyRd(0);
        shaders_.Start(c.dev, c.gpu12, "living",
            { { "CSClearDep", &kClearDep_ }, { "CSAgentInit", &kInit_ }, { "CSAgent", &kAgent_ },
              { "CSDiffuse", &kDiff_ }, { "CSSlimeDisp", &kSlimeDisp_ },
              { "CSRdInit", &kRdInit_ }, { "CSRdStep", &kRdStep_ }, { "CSRdDisp", &kRdDisp_ } });
    }
    void Shutdown() override
    {
        shaders_.Join();
        log_.Flush("living", Demos::ApiName(xc_.G()));
        for (Demos::XKernel* k : { &kClearDep_, &kInit_, &kAgent_, &kDiff_, &kSlimeDisp_, &kRdInit_, &kRdStep_, &kRdDisp_ })
            Demos::XShaders::Release(*k);
        ReleaseAll();
        xc_.Shutdown();
        timer_.Release();
    }
    bool Ready() const override
    {
        if (gpuFailed_) return false;
        if (Want12()) {
            if (!shaders_.Done12()) return false;
            if (shaders_.Ready12()) return true;
        }
        return shaders_.Ready11();
    }
    const char* Status() const override
    {
        if (shaders_.Failed11()) return "Shader compile failed";
        if (gpuFailed_) return "GPU resource creation failed";
        return "Compiling shaders...";
    }

    // ------------------------------------------------------------------------------ frame
    ID3D11ShaderResourceView* Frame(const Demos::FrameArgs& a) override
    {
        if (!Ready()) return nullptr;
        Demos::Gpu12* want = Want12() && shaders_.Ready12() ? c_.gpu12 : nullptr;
        if (want != xc_.G()) SwitchApi(want);

        // audio / synthetic beat
        float bass = 0, kickV = 0, treb = 0, slow = 0;
        if (audioOn_) {
            if (a.audio.live) { bass = a.audio.bass; kickV = a.audio.beat; treb = a.audio.treble; slow = a.audio.mid * 2 - 1; }
            else if (synth_) {
                const float p = (float)(a.time / 0.625), f = p - std::floor(p), q = p + 0.5f - std::floor(p + 0.5f);
                kickV = std::max(std::exp(-7 * f), 0.45f * std::exp(-10 * q));
                slow = std::sin((float)a.time * 0.9f);
                bass = 0.5f * kickV + 0.2f * (slow * 0.5f + 0.5f);
                treb = 0.5f + 0.5f * std::sin((float)a.time * 7.3f) * kickV;
            }
        }
        const float amt = audioOn_ ? audioAmt_ : 0.0f;
        kick_ = kickV * amt; bass_ = bass * amt; treb_ = treb * amt; slow_ = slow * amt;
        live_ = audioOn_ && a.audio.live;

        // painting
        Stroke stroke = ReadStroke(a);

        // allocate before Begin() so a D3D12 failure can fall back cleanly to D3D11
        int W = 0, H = 0, N = 0;
        if (mode_ == kReaction) {
            W = std::clamp((int)(a.width * rdRes_), 128, 2560);
            H = std::clamp((int)(a.height * rdRes_), 96, 1440);
            if (!EnsureRd(W, H)) {
                if (!xc_.D3D12()) { gpuFailed_ = true; return nullptr; }
                api_ = 0; SwitchApi(nullptr);
                if (!EnsureRd(W, H)) { gpuFailed_ = true; return nullptr; }
            }
        } else {
            W = std::clamp((int)(a.width * gridRes_), 128, 3840);
            H = std::clamp((int)(a.height * gridRes_), 96, 2160);
            N = agentsK_ * 1000;
            if (!EnsureSlime(W, H, N)) {
                if (!xc_.D3D12()) { gpuFailed_ = true; return nullptr; }
                api_ = 0; SwitchApi(nullptr);
                if (!EnsureSlime(W, H, N)) { gpuFailed_ = true; return nullptr; }
            }
        }

        if (!xc_.Begin()) return out_.Srv();
        struct Submit { Demos::XCompute& x; ~Submit() { x.End(); } } submit{ xc_ };
        if (palDirty_ || (!xc_.D3D12() && !pal_.srv) || (xc_.D3D12() && !pal12_.w)) { MakePalette(); palDirty_ = false; }

        xc_.TimerBegin(0, timer_);
        if (mode_ == kReaction) FrameRd(a, stroke, rd_.W(), rd_.H());
        else FrameSlime(a, stroke, trail_.W(), trail_.H());
        xc_.TimerEnd(0, timer_);
        log_.Add(xc_.TimerMs(0, timer_));
        return out_.Srv();
    }

    // ------------------------------------------------------------------------------ UI
    void Ui(Demos::Pane pane) override
    {
        const bool rd = mode_ == kReaction;
        if (pane == Glass::kQuick) {
            static const char* kModes[] = { "Slime", "Reaction", "Multi" };
            int m = mode_;
            if (Glass::Segmented("mode", &m, kModes, 3, 0, "Slime: millions of Physarum agents. Reaction: Gray-Scott chemistry. Multi: 2-3 slime species that attract or repel each other's trails.")) SetMode(m);
            PresetGrid();
            static const char* gl3[] = { "Food", "Walls", "Erase" };
            static const char* tp3[] = { "Paint attractive trail: agents flock to it.", "Paint solid walls that agents bounce off.", "Erase trails and walls." };
            static const char* gl2[] = { "Seed", "Erase" };
            static const char* tp2[] = { "Drop reagent: patterns grow outward from your stroke.", "Wipe the reagent clean." };
            if (rd) { int t = std::min(tool_, 1); if (Demos::ToolPalette("tool", &t, gl2, tp2, 2, 2)) tool_ = t; if (tool_ > 1) tool_ = 0; }
            else { Demos::ToolPalette("tool", &tool_, gl3, tp3, 3, 3); }
            Glass::SliderFloat("Brush size", &brush_, 0.5f, 15.0f, "%.1f%%");
            Glass::Tip("Brush radius as a percentage of the screen height. Left-drag paints; hold Shift or use the right button to erase.");
            if (rd) {
                Glass::SliderInt("Speed", &rdSteps_, 60, 6000, "%d steps/s", true);
                Glass::Tip("Simulation steps per second (capped at 64 per frame). More steps grow the pattern faster and cost more GPU time.");
            } else {
                Glass::SliderInt("Speed", &steps_, 20, 900, "%d steps/s", true);
                Glass::Tip("Agent steps per second (capped at 16 per frame): faster evolution at the cost of GPU time.");
            }
            if (Demos::PalettePicker("pal", &palette_, &reversed_, "Colour ramp used for trails, species and the glossy surface.")) palDirty_ = true;
        } else if (pane == Glass::kMain) {
            if (mode_ == kMulti && Glass::Section("PAINT", true)) {
                {
                    static const char* sp[] = { "A", "B", "C" };
                    Glass::Segmented("paintsp", &paintSpecies_, sp, nSpec_, 0, "Which species the Food brush feeds.");
                    paintSpecies_ = std::min(paintSpecies_, nSpec_ - 1);
                }
            }
            if (!rd) {
                if (Glass::Section(mode_ == kMulti ? "MULTI-SPECIES" : "AGENTS", true)) {
                    SP& s = sp_[mode_ == kMulti ? 1 : 0];
                    if (mode_ == kMulti) {
                        if (Glass::SliderInt("Species", &nSpec_, 2, 3, "%d")) needReset_ = true;
                        Glass::Tip("How many competing species. Each has its own colour and trail.");
                        Glass::SliderFloat("Interaction", &s.inter, -1.0f, 1.0f, "%+.2f");
                        Glass::Tip("How a species reacts to the others' trails: negative repels (territories), positive attracts (symbiosis).");
                        Glass::SliderFloat("Chase", &s.chase, -1.0f, 1.0f, "%+.2f");
                        Glass::Tip("Cyclic predator/prey pull: A chases B chases C chases A. Negative reverses the cycle.");
                    }
                    Glass::SliderFloat("Sensor angle", &s.sa, 2.0f, 130.0f, "%.0f deg");
                    Glass::Tip("How far apart the left/right sensors look. Small angles give long veins, large angles give cells and foam.");
                    Glass::SliderFloat("Sensor distance", &s.sd, 2.0f, 60.0f, "%.0f px");
                    Glass::Tip("How far ahead agents sense the trail. Sets the scale of the pattern.");
                    Glass::SliderFloat("Turn speed", &s.turn, 2.0f, 90.0f, "%.0f deg");
                    Glass::Tip("How sharply agents steer toward stronger trail.");
                    Glass::SliderFloat("Move speed", &s.speed, 0.2f, 4.0f, "%.2f px");
                    Glass::Tip("Distance each agent moves per step.");
                    Glass::SliderInt("Agents", &agentsK_, 50, 6000, "%d k", true);
                    Glass::Tip("Number of agents, in thousands (up to 6 million). More agents fill the grid more densely; applied when you release the slider.");
                    if (Glass::More(4)) {
                        Glass::SliderFloat("Deposit", &s.dep, 0.1f, 4.0f, "%.2f");
                        Glass::Tip("How much trail each agent leaves per step. Stronger trails make tighter networks.");
                        Glass::SliderFloat("Decay", &s.decay, 0.005f, 0.2f, "%.3f");
                        Glass::Tip("Fraction of trail that evaporates each step: low = long memory, high = short-lived lines.");
                        Glass::SliderFloat("Diffusion", &s.diff, 0.0f, 1.0f, "%.2f");
                        Glass::Tip("How much trail spreads to neighbours each step: blurs and widens the lanes.");
                        Glass::SliderFloat("Swirl", &s.swirl, 0.0f, 0.2f, "%.3f");
                        Glass::Tip("Steers agents around the screen centre, as in the Galaxy preset.");
                    }
                }
            } else if (Glass::Section("CHEMISTRY", true)) {
                Glass::SliderFloat("Feed", &rf_, 0.01f, 0.1f, "%.4f");
                Glass::Tip("Rate at which fresh reagent U is added. Together with Kill it selects the pattern family.");
                Glass::SliderFloat("Kill", &rk_, 0.04f, 0.075f, "%.4f");
                Glass::Tip("Rate at which reagent V is removed.");
                if (Glass::More(4)) {
                    Glass::SliderFloat("Diffusion U", &rdu_, 0.2f, 1.0f, "%.2f");
                    Glass::Tip("How fast the feed chemical spreads. The ratio of U to V diffusion creates the patterns.");
                    Glass::SliderFloat("Diffusion V", &rdv_, 0.05f, 0.9f, "%.2f");
                    Glass::Tip("How fast the activator spreads. Keep it below U diffusion.");
                    Glass::SliderFloat("Time step", &rdt_, 0.2f, 1.0f, "%.2f");
                    Glass::Tip("Simulation step size. Lower is smoother but slower to evolve; above ~1 becomes unstable.");
                    Glass::SliderFloat("Gradient", &grad_, 0.0f, 1.0f, "%.2f");
                    Glass::Tip("Varies feed across the screen horizontally and kill vertically, so different pattern types blend into each other.");
                }
            }
            if (Glass::Section("AUDIO", true)) {
                Glass::ToggleRow("Audio reactive", &audioOn_, true, "Bass boosts deposit/feed, beats kick the parameters, treble adds shimmer.");
                Glass::SliderFloat("Amount", &audioAmt_, 0.0f, 2.0f, "%.2f", false, audioOn_);
                Glass::Tip("How strongly sound drives the simulation.");
                Glass::ToggleRow("Synthetic beat", &synth_, audioOn_, "Used when no audio is playing: a steady 96 bpm pulse.");
                if (audioOn_) Glass::Secondary(live_ ? "Listening to live audio" : (synth_ ? "No audio - synthetic beat" : "No audio"));
            }
        } else if (pane == Glass::kLook) {
            if (Glass::Section("LOOK", true)) {
                if (rd) {
                    Glass::SliderFloat("Intensity", &rdExp_, 0.3f, 2.5f, "%.2f");
                } else {
                    Glass::SliderFloat("Intensity", &K_, 0.08f, 1.5f, "%.2f");
                }
                Glass::Tip("Exposure: how quickly trails (or the lit surface) saturate toward white.");
                Glass::SliderFloat("Glow", &glow_, 0.0f, 3.0f, "%.2f");
                Glass::Tip("Bloom amount: soft light around bright trails.");
                Demos::ColorRow("Background", bg_, "Colour of empty space.");
                Glass::ToggleRow("Invert", &invert_, true, "Flip to a light-on-white print look.");
                if (mode_ == kSlime) { Glass::ToggleRow("Colour by heading", &heading_, true, "Tint trails by the direction agents travel."); }
                if (rd && Glass::More(3)) {
                    Glass::SliderFloat("Bump", &bump_, 0.2f, 6.0f, "%.2f");
                    Glass::Tip("How strongly the surface is embossed.");
                    Glass::SliderFloat("Specular", &spec_, 0.0f, 2.5f, "%.2f");
                    Glass::Tip("Strength of the glossy highlights.");
                    Glass::SliderFloat("Light angle", &lightAng_, 0.0f, 6.283f, "%.2f rad");
                    Glass::Tip("Direction the light comes from.");
                }
            }
        } else if (pane == Glass::kEngine) {
            if (Glass::Section("QUALITY", true)) {
                Demos::ApiSelector(c_.gpu12, xc_.G(), &api_);
                if (rd) {
                    Glass::SliderFloat("Resolution", &rdRes_, 0.2f, 1.0f, "%.2fx");
                    Glass::Tip("Grid size relative to the window. Higher shows finer detail but changes the pattern scale. Applied when released.");
                } else {
                    Glass::SliderFloat("Grid resolution", &gridRes_, 0.25f, 1.0f, "%.2fx");
                    Glass::Tip("Trail grid size relative to the window. Applied when released; changes the pattern scale.");
                }
            }
        }
    }

    void Settings(Demos::SettingsIO& io) override
    {
        io.Int("api", api_); io.Int("mode", mode_); io.Int("preset_s", preset_[0]); io.Int("preset_r", preset_[1]); io.Int("preset_m", preset_[2]);
        io.Int("agentsk", agentsK_); io.Float("gridres", gridRes_); io.Int("steps", steps_); io.Int("species", nSpec_);
        io.Bool("heading", heading_);
        SaveSP(io, "s_", sp_[0]); SaveSP(io, "m_", sp_[1]);
        io.Float("rf", rf_); io.Float("rk", rk_); io.Float("rdu", rdu_); io.Float("rdv", rdv_); io.Float("rdt", rdt_);
        io.Float("grad", grad_); io.Int("rdsteps", rdSteps_); io.Float("rdres", rdRes_);
        io.Int("palette", palette_); io.Bool("reversed", reversed_);
        io.Float("k", K_); io.Float("rdexp", rdExp_); io.Float("glow", glow_); io.Color("bg", bg_); io.Bool("invert", invert_);
        io.Float("bump", bump_); io.Float("spec", spec_); io.Float("light", lightAng_);
        io.Int("tool", tool_); io.Float("brush", brush_);
        io.Bool("audio", audioOn_); io.Float("audioamt", audioAmt_); io.Bool("synth", synth_);
        if (io.Loading()) {
            api_ = std::clamp(api_, 0, 1);
            mode_ = std::clamp(mode_, 0, 2);
            preset_[0] = std::clamp(preset_[0], 0, kNSlime - 1); preset_[1] = std::clamp(preset_[1], 0, kNRd - 1); preset_[2] = std::clamp(preset_[2], 0, kNMulti - 1);
            agentsK_ = std::clamp(agentsK_, 50, 6000); steps_ = std::clamp(steps_, 20, 900); nSpec_ = std::clamp(nSpec_, 2, 3);
            gridRes_ = std::clamp(gridRes_, 0.25f, 1.0f); rdRes_ = std::clamp(rdRes_, 0.2f, 1.0f); rdSteps_ = std::clamp(rdSteps_, 60, 6000);
            palette_ = std::clamp(palette_, 0, Demos::kPaletteCount - 1); tool_ = std::clamp(tool_, 0, 2);
            palDirty_ = true; needReset_ = true;
        }
    }

    void GetStats(Demos::Stats& s) const override
    {
        const double ms = xc_.TimerMs(0, timer_);
        char b[48];
        std::snprintf(b, sizeof b, "%.2f", ms); s.cards[0] = { "GPU TIME", b, "ms", "GPU time for the whole frame." };
        if (mode_ == kReaction) {
            std::snprintf(b, sizeof b, "%.2f", (double)rd_.W() * rd_.H() / 1e6);
            s.cards[1] = { "CELLS", b, "M", "Reaction-diffusion grid cells." };
        } else {
            std::snprintf(b, sizeof b, "%.2f", (double)agents_.count / 1e6);
            s.cards[1] = { "AGENTS", b, "M", "Slime agents simulated on the GPU." };
        }
        std::snprintf(b, sizeof b, "%.0f", stepsPerSec_); s.cards[2] = { "STEPS/S", b, "", "Simulation steps per second." };
        const int gw = mode_ == kReaction ? rd_.W() : trail_.W(), gh = mode_ == kReaction ? rd_.H() : trail_.H();
        s.cards[3] = { "GRID", std::to_string(gw) + "x" + std::to_string(gh), "", "Simulation grid size." };
        s.history = (float)ms;
        static const char* nm[] = { "Slime", "Reaction", "Multi-species slime" };
        s.capsule = std::string(nm[mode_]) + "  -  " + (mode_ == kReaction ? kRdPresets[preset_[1]].name : mode_ == kMulti ? kMultiPresets[preset_[2]].name : kSlimePresets[preset_[0]].name);
        s.subtitle = std::string("Living Patterns  \xC2\xB7  ") + (xc_.D3D12() ? Demos::ApiName(xc_.G()) : "D3D11 compute");
    }

    void Reset() override { needReset_ = true; }

    void Arg(const std::string& kv) override
    {
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) return;
        const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
        auto eqv = [&](const char* s) { return IEq(k, s); };
        if (eqv("api")) {
            api_ = (IEq(v, "12") || IEq(v, "d3d12")) ? 1 : 0;
        } else if (eqv("mode")) {
            if (IEq(v, "slime")) SetMode(kSlime); else if (IEq(v, "reaction") || IEq(v, "rd")) SetMode(kReaction); else if (IEq(v, "multi")) SetMode(kMulti);
        } else if (eqv("preset")) {
            const int n = Mode2Count();
            for (int i = 0; i < n; i++) if (IEq(v, PresetName(i))) { SelectPreset(i); break; }
        } else if (eqv("agents")) {
            double x = std::atof(v.c_str());
            if (x > 100000) x /= 1000.0;   // accept a raw count or thousands
            agentsK_ = std::clamp((int)x, 50, 6000);
        } else if (eqv("pulse")) {
            audioOn_ = std::atoi(v.c_str()) != 0; synth_ = true;
        } else if (eqv("palette")) { palette_ = std::clamp(std::atoi(v.c_str()), 0, Demos::kPaletteCount - 1); palDirty_ = true; }
        else if (eqv("species")) { nSpec_ = std::clamp(std::atoi(v.c_str()), 2, 3); needReset_ = true; }
        else if (eqv("heading")) heading_ = std::atoi(v.c_str()) != 0;
        else if (eqv("invert")) invert_ = std::atoi(v.c_str()) != 0;
        else if (eqv("tool")) {
            if (IEq(v, "food") || IEq(v, "seed")) tool_ = 0; else if (IEq(v, "wall") || IEq(v, "walls")) tool_ = 1; else if (IEq(v, "erase")) tool_ = (mode_ == kReaction ? 1 : 2);
        } else if (eqv("steps")) { rdSteps_ = std::clamp(std::atoi(v.c_str()), 60, 6000); steps_ = std::clamp(std::atoi(v.c_str()), 20, 900); }
        else if (eqv("paint")) {
            float q[4] = {}; const char* p = v.c_str(); int n = 0;
            for (; n < 4 && *p; n++) { char* e = nullptr; q[n] = std::strtof(p, &e); if (e == p) break; p = (*e == ',') ? e + 1 : e; }
            // strokes can be queued: several paint= args are replayed one after another
            if (n == 4) strokes_.push_back({ { q[0], q[1], q[2], q[3] }, tool_, 40 });
        } else if (eqv("brush")) brush_ = std::clamp((float)std::atof(v.c_str()), 0.5f, 15.0f);
    }

private:
    struct Stroke { bool active = false; float a[4] = {}; int tool = 0; };
    struct ArgStroke { float a[4]; int tool; int frames; };

    // ------------------------------------------------------------------ state helpers
    int Mode2Count() const { return mode_ == kReaction ? kNRd : mode_ == kMulti ? kNMulti : kNSlime; }
    const char* PresetName(int i) const { return mode_ == kReaction ? kRdPresets[i].name : mode_ == kMulti ? kMultiPresets[i].name : kSlimePresets[i].name; }
    int PresetSlot() const { return mode_ == kSlime ? 0 : mode_ == kReaction ? 1 : 2; }

    void SetMode(int m)
    {
        if (m == mode_) return;
        mode_ = m;
        if (mode_ == kReaction && tool_ > 1) tool_ = 0;
        if (mode_ != kReaction && sp_[mode_ == kMulti ? 1 : 0].dep <= 0) ApplyPresetIdx();
        needReset_ = true; lastW_ = -1;
    }
    void SelectPreset(int i)
    {
        preset_[PresetSlot()] = i;
        ApplyPresetIdx();
        needReset_ = true;
    }
    void ApplyPresetIdx()
    {
        if (mode_ == kReaction) ApplyRd(preset_[1]);
        else if (mode_ == kMulti) ApplyMultiPreset(preset_[2], true);
        else ApplySlimePreset(preset_[0], true);
    }
    void ApplySlimePreset(int i, bool globals)
    {
        const SP& p = kSlimePresets[i]; sp_[0] = p;
        if (globals) { K_ = p.K; glow_ = p.glow; }
    }
    void ApplyMultiPreset(int i, bool globals)
    {
        const SP& p = kMultiPresets[i]; sp_[1] = p;
        if (globals) { K_ = p.K; glow_ = p.glow; }
    }
    void ApplyRd(int i) { rf_ = kRdPresets[i].f; rk_ = kRdPresets[i].k; rdu_ = 1.0f; rdv_ = 0.5f; rdt_ = 1.0f; grad_ = 0.0f; }

    static void SaveSP(Demos::SettingsIO& io, const char* pre, SP& s)
    {
        auto key = [&](const char* n) { static char buf[4][32]; static int i = 0; char* b = buf[i++ & 3]; std::snprintf(b, 32, "%s%s", pre, n); return (const char*)b; };
        io.Float(key("sa"), s.sa); io.Float(key("sd"), s.sd); io.Float(key("turn"), s.turn); io.Float(key("speed"), s.speed);
        io.Float(key("dep"), s.dep); io.Float(key("decay"), s.decay); io.Float(key("diff"), s.diff); io.Float(key("swirl"), s.swirl);
        io.Int(key("init"), s.init); io.Float(key("inter"), s.inter); io.Float(key("chase"), s.chase);
    }

    void PresetGrid()
    {
        const int n = Mode2Count(), per = 3;
        const float gap = ImGui::GetStyle().ItemSpacing.x;
        const float w = (ImGui::GetContentRegionAvail().x - gap * (per - 1)) / per;
        for (int i = 0; i < n; i++) {
            if (i % per) ImGui::SameLine();
            ImGui::PushID(i);
            if (Glass::Button(PresetName(i), preset_[PresetSlot()] == i, w)) SelectPreset(i);
            ImGui::PopID();
            Glass::Tip(mode_ == kReaction ? "Feed/kill preset for a distinct Gray-Scott pattern family. Tweak Feed and Kill afterwards."
                                           : "Parameter preset (sensor, turning, decay) with a matching start layout. Everything stays tweakable below.");
        }
    }

    Stroke ReadStroke(const Demos::FrameArgs& a)
    {
        Stroke s;
        const Demos::Input& in = a.input;
        if (in.hover && (in.down[0] || in.down[1])) {
            const float u = in.u, v = in.v;
            const float pu = penDown_ ? lastU_ : u, pv = penDown_ ? lastV_ : v;
            s.active = true; s.a[0] = pu; s.a[1] = pv; s.a[2] = u; s.a[3] = v;
            s.tool = (in.shift || in.down[1]) ? EraseTool() : tool_;
            lastU_ = u; lastV_ = v; penDown_ = true;
        } else penDown_ = false;
        if (!s.active && !strokes_.empty() && Ready()) {
            ArgStroke& as = strokes_.front();
            s.active = true; std::memcpy(s.a, as.a, sizeof s.a); s.tool = as.tool;
            if (!a.paused && --as.frames <= 0) strokes_.erase(strokes_.begin());
        }
        return s;
    }
    void Merge(const Stroke& s)
    {
        if (!s.active) return;
        if (!pend_.active) pend_ = s; else { pend_.a[2] = s.a[2]; pend_.a[3] = s.a[3]; pend_.tool = s.tool; }
    }
    int EraseTool() const { return mode_ == kReaction ? 1 : 2; }

    void FillCommon(CB& cb, int W, int H) const
    {
        std::memset(&cb, 0, sizeof cb);
        cb.res[0] = (float)W; cb.res[1] = (float)H; cb.aspect = (float)W / (float)H; cb.seed = seed_;
        cb.kick = kick_; cb.treble = treb_; cb.glow = glow_; cb.time = t_;
        std::memcpy(cb.bg, bg_, sizeof cb.bg); cb.invert = invert_ ? 1.0f : 0.0f;
        cb.frame = frame_;
    }
    void SetBrush(CB& cb, const Stroke& st, int W, int H, float tool, float foodMask[3]) const
    {
        if (!st.active) return;
        cb.brushA[0] = st.a[0] * W; cb.brushA[1] = st.a[1] * H; cb.brushA[2] = st.a[2] * W; cb.brushA[3] = st.a[3] * H;
        cb.brushB[0] = std::max(2.0f, brush_ * 0.01f * H); cb.brushB[1] = tool; cb.brushB[3] = 1.0f;
        if (foodMask) std::memcpy(cb.brushC, foodMask, 3 * sizeof(float));
    }

    // ------------------------------------------------------------------ API + palette
    bool Want12() const { return api_ == 1 && c_.gpu12 && !c_.gpu12->Lost(); }
    void ReleaseAll()
    {
        trail_.Release(xc_); rd_.Release(xc_);
        xc_.Release(dep_); xc_.Release(agents_);
        xc_.Release(out_); xc_.Release(pal12_); pal_.Release();
    }
    void SwitchApi(Demos::Gpu12* g)
    {
        log_.Flush("living", Demos::ApiName(xc_.G()));
        ReleaseAll();
        xc_.Use(g);
        palDirty_ = true; needReset_ = true;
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

    // ------------------------------------------------------------------ slime
    bool EnsureSlime(int W, int H, int nAgents)
    {
        const bool held = ImGui::IsMouseDown(0);
        const bool wantAlloc = !agents_.count || W != trail_.W() || H != trail_.H() || (nAgents != (int)agents_.count && !held);
        if (!wantAlloc) return true;
        rd_.Release(xc_);
        xc_.Release(agents_); xc_.Release(dep_); trail_.Release(xc_); xc_.Release(out_);
        const bool ok = trail_.Create(xc_, W, H, DXGI_FORMAT_R16G16B16A16_FLOAT)
            && xc_.Create(dep_, 4, (UINT)W * H * 4)
            && xc_.Create(agents_, 16, (UINT)nAgents)
            && xc_.Create(out_, W, H, DXGI_FORMAT_R16G16B16A16_FLOAT);
        if (!ok) { trail_.Release(xc_); xc_.Release(dep_); xc_.Release(agents_); xc_.Release(out_); return false; }
        needReset_ = true;
        return true;
    }

    void SlimeCB(CB& cb, int W, int H, float stepsPerFrame) const
    {
        FillCommon(cb, W, H);
        const SP& s = sp_[mode_ == kMulti ? 1 : 0];
        const float sc = std::clamp(H / 700.0f, 0.6f, 1.6f);
        cb.nAgents = agents_.count; cb.mode = mode_ == kMulti ? 1u : 0u;
        cb.nSpec = mode_ == kMulti ? (uint32_t)nSpec_ : 1u; cb.heading = (mode_ == kSlime && heading_) ? 1u : 0u;
        const float deg = 3.14159265f / 180.0f;
        cb.sa = s.sa * deg;
        cb.sd = s.sd * sc * (1.0f + 0.22f * slow_ + 0.25f * kick_);
        cb.turn = s.turn * deg * (1.0f + 0.3f * kick_);
        cb.speed = s.speed * sc; cb.swirl = s.swirl; cb.dep = s.dep; cb.decay = s.decay; cb.diff = s.diff;
        cb.depBoost = 1.0f + 1.2f * kick_ + 0.8f * bass_;
        cb.jitter = 0.25f * treb_;
        cb.initMode = (uint32_t)s.init;
        // interaction matrix rows: response of species i to the trail of species j
        float w[3][3] = {};
        const int n = nSpec_;
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) w[i][j] = (i == j) ? 1.0f : (mode_ == kMulti ? s.inter : 0.0f);
        if (mode_ == kMulti) for (int i = 0; i < n; i++) { w[i][(i + 1) % n] += s.chase; w[(i + 1) % n][i] -= s.chase; }
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) cb.w[i][j] = (j < n || mode_ != kMulti) ? w[i][j] : 0.0f;
        const float perSpecies = mode_ == kMulti ? (float)agents_.count / n : (float)agents_.count;
        const float mean = perSpecies * s.dep / ((float)W * H * s.decay);
        for (int i = 0; i < 3; i++) cb.invMean[i] = 1.0f / std::max(mean, 1e-6f);
        cb.exposure = K_;
        cb.foodAmt = 2.5f * mean / std::max(1.0f, stepsPerFrame);
        const float t[3][4] = { { .30f, .95f, 0, 0 }, { .28f, .62f, .95f, 0 }, { 0, 0, 0, 0 } };
        std::memcpy(cb.specT, t[n == 2 ? 0 : 1], sizeof cb.specT);
    }

    void ClearDep(int W, int H)
    {
        CB cb; FillCommon(cb, W, H);
        xc_.Run(kClearDep_, {}, { nullptr, dep_ }, &cb, sizeof cb, ((UINT)W * H * 4 + 255) / 256, 1, 1);
    }

    void InitAgents(int W, int H)
    {
        CB cb; SlimeCB(cb, W, H, 1);
        cb.seed = ++seed_;
        xc_.Run(kInit_, {}, { agents_ }, &cb, sizeof cb, (agents_.count + 255) / 256, 1, 1);
    }

    void SlimeStep(int W, int H, const Stroke& st, float stepsPerFrame, bool allowBrush)
    {
        CB cb; SlimeCB(cb, W, H, stepsPerFrame);
        cb.frame = frame_++;
        if (allowBrush) {
            float mask[3] = { 1, 0.5f, 0.5f };
            if (mode_ == kMulti) { mask[0] = mask[1] = mask[2] = 0; mask[std::min(paintSpecies_, 2)] = 1; }
            SetBrush(cb, st, W, H, (float)st.tool, mask);
        }
        ID3D11SamplerState* sc = Demos::LinearClamp(c_.dev);
        ID3D11SamplerState* sp = Demos::PointClamp(c_.dev);
        ID3D11SamplerState* sw = Demos::LinearWrap(c_.dev);
        // agents: UAV0 agents, UAV1 deposit
        xc_.Run(kAgent_, { trail_.Src() }, { agents_, dep_ }, &cb, sizeof cb, (agents_.count + 255) / 256, 1, 1, { sc, sp, sw });
        // diffuse: reads trail src, writes dst (UAV slot 2), clears deposit (UAV1)
        xc_.Run(kDiff_, { trail_.Src() }, { nullptr, dep_, trail_.Dst() }, &cb, sizeof cb, (UINT)(W + 7) / 8, (UINT)(H + 7) / 8, 1);
        trail_.Swap();
    }

    void FrameSlime(const Demos::FrameArgs& a, const Stroke& stroke, int W, int H)
    {
        if (needReset_) {
            ClearDep(W, H);
            xc_.Clear(trail_.Src()); xc_.Clear(trail_.Dst());
            InitAgents(W, H);
            for (int i = 0; i < 50; i++) SlimeStep(W, H, Stroke(), 1, false);
            needReset_ = false;
        }
        int steps = 0;
        if (!a.paused) {
            t_ += a.dt;
            accS_ = std::min(accS_ + a.dt * steps_, 16.0f); const int ns = (int)accS_; accS_ -= ns; Merge(stroke);
            for (int i = 0; i < ns; i++) { SlimeStep(W, H, pend_, 1, true); pend_.active = false; steps++; }
            if (a.dt > 0) { const float sps = steps / a.dt; stepsPerSec_ += (sps - stepsPerSec_) * 0.1f; }
        } else if (stroke.active) { SlimeStep(W, H, stroke, 1, true); }
        // display
        CB cb; SlimeCB(cb, W, H, 1);
        cb.frame = frame_;
        xc_.Run(kSlimeDisp_, { trail_.Src(), Pal() }, { nullptr, nullptr, nullptr, out_ }, &cb, sizeof cb,
                (UINT)(W + 7) / 8, (UINT)(H + 7) / 8, 1,
                { Demos::LinearClamp(c_.dev), Demos::PointClamp(c_.dev), Demos::LinearWrap(c_.dev) });
    }

    // ------------------------------------------------------------------ reaction-diffusion
    bool EnsureRd(int W, int H)
    {
        const bool held = ImGui::IsMouseDown(0);
        const bool alloc = !rd_.W() || (!held && (W != rd_.W() || H != rd_.H()));
        if (!alloc) return true;
        trail_.Release(xc_); xc_.Release(dep_); xc_.Release(agents_);
        rd_.Release(xc_); xc_.Release(out_);
        if (!rd_.Create(xc_, W, H, DXGI_FORMAT_R32G32_FLOAT) || !xc_.Create(out_, W, H, DXGI_FORMAT_R16G16B16A16_FLOAT)) {
            rd_.Release(xc_); xc_.Release(out_);
            return false;
        }
        needReset_ = true;
        return true;
    }

    void RdStep(int W, int H, const Stroke& st, bool allowBrush)
    {
        CB cb; FillCommon(cb, W, H);
        cb.frame = frame_++;
        cb.rdF = rf_ + 0.0016f * kick_ + 0.0012f * bass_ + 0.0005f * slow_;
        cb.rdK = rk_; cb.rdDu = rdu_; cb.rdDv = rdv_; cb.rdDt = rdt_; cb.grad = grad_;
        if (allowBrush) SetBrush(cb, st, W, H, (float)st.tool, nullptr);
        xc_.Run(kRdStep_, { nullptr, nullptr, rd_.Src() }, { nullptr, nullptr, nullptr, nullptr, rd_.Dst() },
                &cb, sizeof cb, (UINT)(W + 7) / 8, (UINT)(H + 7) / 8, 1);
        rd_.Swap();
    }

    void FrameRd(const Demos::FrameArgs& a, const Stroke& stroke, int gw, int gh)
    {
        if (needReset_) {
            CB cb; FillCommon(cb, gw, gh); cb.seed = ++seed_;
            xc_.Run(kRdInit_, {}, { nullptr, nullptr, nullptr, nullptr, rd_.Src() }, &cb, sizeof cb,
                    (UINT)(gw + 7) / 8, (UINT)(gh + 7) / 8, 1);
            for (int i = 0; i < 250; i++) RdStep(gw, gh, Stroke(), false);
            needReset_ = false;
        }
        int steps = 0;
        if (!a.paused) {
            t_ += a.dt;
            accR_ = std::min(accR_ + a.dt * rdSteps_, 64.0f); const int nr = (int)accR_; accR_ -= nr; Merge(stroke);
            for (int i = 0; i < nr; i++) { RdStep(gw, gh, pend_, true); pend_.active = false; steps++; }
            if (a.dt > 0) { const float sps = steps / a.dt; stepsPerSec_ += (sps - stepsPerSec_) * 0.1f; }
        } else if (stroke.active) { RdStep(gw, gh, stroke, true); }
        CB cb; FillCommon(cb, gw, gh);
        cb.exposure = rdExp_; cb.bump = bump_; cb.spec = spec_; cb.lightAng = lightAng_;
        cb.glow = glow_;
        xc_.Run(kRdDisp_, { nullptr, Pal(), rd_.Src() }, { nullptr, nullptr, nullptr, out_ }, &cb, sizeof cb,
                (UINT)(gw + 7) / 8, (UINT)(gh + 7) / 8, 1, { Demos::LinearClamp(c_.dev) });
    }

    // ------------------------------------------------------------------ members
    Demos::Context c_;
    Demos::XCompute xc_;
    Demos::XShaders shaders_;
    Demos::XKernel kClearDep_, kInit_, kAgent_, kDiff_, kSlimeDisp_;
    Demos::XKernel kRdInit_, kRdStep_, kRdDisp_;
    Demos::GpuLog log_;
    int api_ = 1;
    XPingPong trail_, rd_;
    Demos::XBuf agents_, dep_;
    Demos::XTex pal12_;
    Demos::XOut out_;
    Demos::Tex2D pal_;
    Demos::GpuTimer timer_;

    int mode_ = kSlime;
    int preset_[3] = { 0, 0, 0 };
    SP sp_[2] = {};
    int agentsK_ = 1000, steps_ = 180, nSpec_ = 3;
    float gridRes_ = 0.8f;
    bool heading_ = false;
    float rf_ = .0545f, rk_ = .062f, rdu_ = 1.0f, rdv_ = 0.5f, rdt_ = 1.0f, grad_ = 0;
    int rdSteps_ = 900; float rdRes_ = 0.5f; float accS_ = 0, accR_ = 0;
    int palette_ = 0; bool reversed_ = false, palDirty_ = true;
    float K_ = 0.42f, rdExp_ = 1.0f, glow_ = 1.0f;
    float bg_[3] = { 0.02f, 0.025f, 0.06f };
    bool invert_ = false;
    float bump_ = 2.6f, spec_ = 1.0f, lightAng_ = 2.3f;
    int tool_ = 0, paintSpecies_ = 0; float brush_ = 4.0f;
    bool audioOn_ = false, synth_ = true; float audioAmt_ = 1.0f;

    bool needReset_ = true, gpuFailed_ = false, live_ = false;
    int lastW_ = -1;
    uint32_t frame_ = 0, seed_ = 1;
    float t_ = 0, stepsPerSec_ = 0;
    float kick_ = 0, bass_ = 0, treb_ = 0, slow_ = 0;
    bool penDown_ = false; float lastU_ = 0, lastV_ = 0;
    std::vector<ArgStroke> strokes_;
    Stroke pend_;
};

} // namespace

REGISTER_DEMO(3, "living", LivingDemo);
