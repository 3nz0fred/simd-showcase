#pragma once
// Wind Tunnel demo: 2D incompressible stable-fluids solver on D3D11 / D3D12 SM 6.6 compute, with drawable obstacles.
//   windtunnel.cpp        - GPU resources, solver stepping, input / tools, display
//   windtunnel_ui.cpp     - left-panel UI, settings persistence, stats, --demoarg
//   windtunnel_scene.cpp  - CPU obstacle mask: shape rasterisers, presets, undo
//   shaders/windtunnel*.hlsl - the compute shaders
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <string>
#include <vector>

#include "demo.h"
#include "demo_gpu.h"
#include "demo_gpu12.h"
#include "demo_ui.h"
#include "../glass_ui.h"

namespace wt {

enum Tool { kBrush, kEraser, kLine, kRect, kEllipse, kWing, kCylinder, kCar, kFan, kSmoke, kToolCount };
enum View { kVDye, kVSmoke, kVSpeed, kVVort, kVPress, kVParts, kVLines, kViewCount };
enum Preset { kPKarman, kPWing, kPCity, kPPorous, kPNozzle, kPPins, kPCar, kPEmpty, kPresetCount };

constexpr int kInflowCols = 5;     // columns at the left edge that stay fluid (the inflow)
constexpr int kMaxParticles = 1000000;
constexpr int kQualityCount = 6;
constexpr int kMaxLevels = 12;       // multigrid pressure levels (2048 wide needs 9)
enum Solver { kMultigrid, kGaussSeidel };
constexpr int kQualityWidth[kQualityCount] = { 256, 512, 768, 1024, 1536, 2048 };

// ---- the obstacle mask (CPU copy; 0..255 coverage, > 127 is solid) -------------------------------
struct Canvas {
    int W = 0, H = 0;
    std::vector<uint8_t> m;
    void Resize(int w, int h) { W = w; H = h; m.assign((size_t)w * h, 0); }
};
// Shapes are given in grid cells. `erase` removes coverage instead of adding it.
void StampCapsule(Canvas& c, float x0, float y0, float x1, float y1, float r, bool erase);
void StampRect(Canvas& c, float cx, float cy, float hw, float hh, float angleDeg, bool erase);
void StampEllipse(Canvas& c, float cx, float cy, float rx, float ry, float angleDeg, bool erase);
// NACA 4-digit style: thickness / camber in percent of the chord. aoa > 0 = nose up. Pivot = mid-chord.
void StampWing(Canvas& c, float cx, float cy, float chord, float aoaDeg, float thickPct, float camberPct, bool erase);
void StampCar(Canvas& c, float cx, float cy, float length, float angleDeg, bool erase);
void LoadPreset(Canvas& c, int preset, float aoaDeg);
// Outlines (cell coordinates) for the on-screen placement ghost.
std::vector<float> WingOutline(float cx, float cy, float chord, float aoaDeg, float thickPct, float camberPct);
std::vector<float> CarOutline(float cx, float cy, float length, float angleDeg);
// Number of grid rows containing any obstacle (the frontal height used for the Reynolds estimate).
int FrontalRows(const Canvas& c);

const char* PresetName(int p);

// ---- constant buffers (mirror the HLSL cbuffers; every row is 16 bytes) ---------------------------
struct TunnelCB {
    int gridW, gridH, dyeW, dyeH;
    int outW, outH, periodic, sharp;
    float dt, inflow, wobble, time;
    float vort, viscK, velKeep, dyeKeep;
    float buoy, vmax; int lanes, colorMode;
    float laneDuty, omega, fanX, fanY;
    float fanVX, fanVY, fanR, fanK;
    float smokeX, smokeY, smokeR, smokeAmt;
    float dyeR, dyeG, dyeB, lanePhase;
    float smokeIn, partDt; int sharpV; float avgAlpha;
    int probeCellX, probeCellY; float cpScale, frontal;
    float spongeCells, spongeRate, pad5, pad6;

    int view, partOverlay, partCount, partColorMode;
    float expo, glow, trailDecay, partGain;
    float bgR, bgG, bgB, rimGlow;
    float pressScale, vortScale, licLen, licWave;
    float cpRange; int cpAvg; float partLife, frameNo;
    float partSigma, partSeed, dispPad3, dispPad4;
};
struct MgCB {
    int lw, lh, cw, ch;
    float smoothW, outFine, outCoarse;
    int mgPeriodic;
};
static_assert(sizeof(MgCB) % 16 == 0 && sizeof(TunnelCB) % 16 == 0, "constant buffer layout");

enum Kernel {
    kInitVel, kInitDye, kAdvVel, kMcVel, kCurl, kForce, kDiv, kPressR, kPressB, kProj, kCoef, kCoarsen, kResidual, kRestrict, kProlong, kAdvDye, kMcDye,
    kRef, kAvgCp, kRowStats, kSumStats, kPartInit, kClearAccum, kPartStep, kTrail, kDisplay, kKernelCount
};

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

class WindTunnel : public Demos::Demo {
public:
    const Demos::Info& GetInfo() const override;
    bool WantsGpu12() const override { return true; }
    void Init(const Demos::Context& c) override;
    void Shutdown() override;
    bool Ready() const override;
    const char* Status() const override;
    ID3D11ShaderResourceView* Frame(const Demos::FrameArgs& a) override;
    void Ui(Demos::Pane pane) override;
    void Settings(Demos::SettingsIO& io) override;
    void GetStats(Demos::Stats& s) const override;
    void Reset() override { resetPending_ = true; }
    void Arg(const std::string& kv) override;

private:
    // ---- grid / resources (windtunnel.cpp)
    bool Want12() const { return api_ == 1 && c_.gpu12 && !c_.gpu12->Lost(); }
    bool Ready12() const { return shSim_.Ready12() && shRender_.Ready12(); }
    void SwitchApi(Demos::Gpu12* g);
    void MakePalette();
    Demos::XRef Pal() { Demos::XRef x; x.srv = pal_.srv; x.r = &pal12_.b; return x; }
    bool EnsureResources(const Demos::FrameArgs& a);
    bool BuildGrid(int w, int h);
    bool BuildDisplay(int w, int h);
    void ReleaseGrid();
    void ReleaseDisplay();
    void ResetFlow();
    void UploadMask();
    TunnelCB MakeTunnelCB(float dt, float dtFrame) const;
    void Step(float dt, const Demos::FrameArgs& a);
    void StepParticles(float dtFrame);
    void Display(const Demos::FrameArgs& a);
    void SetLevel(int l, float smoothW);
    void Smooth(int l, int sweeps);
    void SolvePressure();
    void Readback();
    void ApplyReadback(const float f[16]);

    void Run(Kernel k, std::initializer_list<Demos::XRef> srv, std::initializer_list<Demos::XRef> uav, int nx, int ny, int tx = 8, int ty = 8);
    void RunMg(Kernel k, std::initializer_list<Demos::XRef> srv, std::initializer_list<Demos::XRef> uav, int nx, int ny);

    // ---- interaction / scene (windtunnel.cpp, windtunnel_scene.cpp)
    void ProcessArgs();
    void HandleInput(const Demos::FrameArgs& a);
    void DrawOverlay(const Demos::FrameArgs& a);
    void PushUndo();
    void Undo();
    void Redo();
    void ClearObstacles();
    void SetPreset(int p);
    void ApplyShape(int tool, float x0, float y0, float x1, float y1, bool erase);
    void RecountObstacle();
    bool Rotatable() const;

    // ---- state
    Demos::Context c_{};
    Demos::XCompute xc_;
    Demos::XShaders shSim_, shRender_;
    Demos::XKernel cs_[kKernelCount] = {};
    Demos::GpuLog logGpu_;
    int api_ = 1;
    bool fatal_ = false;
    std::string err_;
    std::vector<std::string> args_;

    // GPU resources
    XPingPong vel_, dye_, trail_;
    Demos::XTex velTmp_, dyeTmp_, prs_, div_, curl_, maskTex_, pal12_, ref_, cpAvg_, coef_;
    Demos::Tex2D pal_;
    Demos::XOut out_;
    Demos::XBuf parts_, accum_, stat_, rows_;
    // multigrid: level 0 is the simulation grid (prs_, div_, coef_), each further one half as fine
    struct Level { int w = 0, h = 0; Demos::XTex p, rhs, coef, res; MgCB cb{}; float omega = 0; int periodic = -1; };
    Level lv_[kMaxLevels];
    int levels_ = 0, curLevel_ = 0;
    Demos::GpuTimer timer_;
    struct Readbk { ID3D11Buffer* s = nullptr; bool pending = false; };
    Readbk rb_[3];
    Demos::Readback12 rb12_;
    int rbIdx_ = 0;
    int gw_ = 0, gh_ = 0, dw_ = 0, dh_ = 0, ow_ = 0, oh_ = 0;
    int builtQuality_ = -1;
    float gridAspect_ = 0;
    TunnelCB cb_{};
    bool trailDirty_ = true, accumDirty_ = true;
    float dtFrame_ = 1.0f / 60.0f;

    // obstacle mask
    Canvas mask_;
    std::vector<std::vector<uint8_t>> undo_, redo_;
    bool maskDirty_ = true, haveScene_ = false, coefDirty_ = true;
    bool coefWrap_ = false;
    int frontalRows_ = 0;

    // interaction
    bool resetPending_ = false, presetPending_ = true;
    int warm_ = 0;
    float simTime_ = 0;
    uint32_t frame_ = 0;
    bool dragging_ = false, dragErase_ = false, dragLine_ = false;
    float dragX0_ = 0, dragY0_ = 0, lastX_ = 0, lastY_ = 0;
    std::vector<uint8_t> base_;
    bool fanOn_ = false, smokeOn_ = false;
    float fanX_ = 0, fanY_ = 0, fanVX_ = 0, fanVY_ = 0, smokeX_ = 0, smokeY_ = 0;
    bool havePointer_ = false;
    float ptrU_ = 0, ptrV_ = 0;
    bool probeFromArg_ = false;
    struct ScriptFan { float x0 = 0, y0 = 0, x1 = 0, y1 = 0; int frames = 0, total = 1; } scriptFan_;

    // settings: scene / tools
    int preset_ = kPKarman, tool_ = kBrush;
    float brush_ = 0.025f, size_ = 0.2f, angle_ = 0, aoa_ = 12.0f, thick_ = 12.0f, camber_ = 2.0f;
    // flow
    float speed_ = 0.20f, wobble_ = 0.15f, visc_ = 0.0f, vort_ = 0.30f, damp_ = 0.0f, fade_ = 0.15f;
    float buoy_ = 0.0f, fanStr_ = 1.0f, tscale_ = 1.0f;
    bool wrap_ = false;
    float sponge_ = 0.08f;                 // outflow damping zone, fraction of the width (0 = off)
    // solver
    int quality_ = 3, subs_ = 2, iters_ = 40;
    int solver_ = kMultigrid, cycles_ = 1;
    float omega_ = 1.85f;
    bool sharp_ = true, sharpV_ = false;
    bool cpAverage_ = false;
    float cpRange_ = 1.5f, cpTau_ = 4.0f;
    // look
    int view_ = kVDye, palette_ = 0, colorMode_ = 0, lanes_ = 20;
    bool reversed_ = false, palDirty_ = true, overlay_ = false, probeOn_ = true;
    float exps_[kViewCount] = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
    float glow_ = 0.5f, duty_ = 0.32f, rim_ = 1.0f;
    float bg_[3] = { 0.030f, 0.036f, 0.080f };
    float dyeCol_[3] = { 0.24f, 0.88f, 1.0f };
    float smokeIn_ = 1.0f;
    // particles
    int pcount_ = 300000, pcol_ = 0;
    float psize_ = 1.0f, pgain_ = 0.6f, ptrail_ = 0.2f, plife_ = 8.0f;

    // stats / probe (written during Frame, read by GetStats / Ui)
    float stepCellsPerStep_ = 0, lastDtSub_ = 1.0f / 120.0f;
    float itersPerSec_ = 0, maxSpeedRel_ = 0, probeSpeed_ = 0, probeCp_ = 0, probeCpAvg_ = 0;
    float divRms_ = 0, divMax_ = 0, cd_ = 0, cl_ = 0, cdMean_ = 0, clMean_ = 0, noise_ = 0, backflow_ = 0;
    int avgFrames_ = 0;
    std::FILE* log_ = nullptr;
    bool probeValid_ = false;
    int obsCells_ = 0;
    double frameDtEma_ = 0.016;
};

} // namespace wt
