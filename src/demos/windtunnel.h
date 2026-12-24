#pragma once
// Wind Tunnel demo: 2D incompressible stable-fluids solver on D3D11 compute, with drawable obstacles.
//   windtunnel.cpp        - GPU resources, solver stepping, input / tools, display
//   windtunnel_ui.cpp     - left-panel UI, settings persistence, stats, --demoarg
//   windtunnel_scene.cpp  - CPU obstacle mask: shape rasterisers, presets, undo
//   windtunnel_hlsl.cpp   - the compute shaders
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "demo.h"
#include "demo_gpu.h"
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

std::string HlslSource();
const char* PresetName(int p);

// ---- constant buffers (mirror the HLSL cbuffers; every row is 16 bytes) ---------------------------
struct SimCB {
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
};
struct DispCB {
    int view, partOverlay, partCount, partColorMode;
    float expo, glow, trailDecay, partGain;
    float bgR, bgG, bgB, rimGlow;
    float pressScale, vortScale, licLen, licWave;
    float cpRange; int cpAvg; float partLife, frameNo;
    float partSigma, partSeed, pad3, pad4;
};
struct MgCB {
    int lw, lh, cw, ch;
    float smoothW, outFine, outCoarse, pad;
};
static_assert(sizeof(MgCB) % 16 == 0 && sizeof(SimCB) % 16 == 0 && sizeof(DispCB) % 16 == 0, "constant buffer layout");

enum Kernel {
    kInitVel, kInitDye, kAdvVel, kMcVel, kCurl, kForce, kDiv, kPressR, kPressB, kProj, kCoef, kCoarsen, kResidual, kRestrict, kProlong, kRef, kRowStats, kSumStats, kAvgCp,
    kAdvDye, kMcDye, kPartInit, kPartStep, kTrail, kDisplay, kKernelCount
};

class WindTunnel : public Demos::Demo {
public:
    const Demos::Info& GetInfo() const override;
    void Init(const Demos::Context& c) override;
    void Shutdown() override;
    bool Ready() const override { return shaders_.Ready() && !fatal_; }
    const char* Status() const override;
    ID3D11ShaderResourceView* Frame(const Demos::FrameArgs& a) override;
    void Ui(Demos::Pane pane) override;
    void Settings(Demos::SettingsIO& io) override;
    void GetStats(Demos::Stats& s) const override;
    void Reset() override { resetPending_ = true; }
    void Arg(const std::string& kv) override { args_.push_back(kv); }

private:
    // ---- grid / resources (windtunnel.cpp)
    bool EnsureResources(const Demos::FrameArgs& a);
    bool BuildGrid(int w, int h);
    bool BuildDisplay(int w, int h);
    void ReleaseGrid();
    void ReleaseDisplay();
    void ResetFlow();
    void UploadMask();
    SimCB MakeSimCB(float dt) const;
    DispCB MakeDispCB(float dtFrame) const;
    void Step(float dt, const Demos::FrameArgs& a);
    void StepParticles(float dtFrame);
    void Display(const Demos::FrameArgs& a);
    void SetLevel(int l, float smoothW);
    void Smooth(int l, int sweeps);
    void SolvePressure();
    void Readback();

    struct Bnd {
        ID3D11ShaderResourceView* t[16] = {};
        ID3D11UnorderedAccessView* u[8] = {};
        int nt = 0, nu = 0;
        Bnd& T(int s, ID3D11ShaderResourceView* v) { t[s] = v; if (s + 1 > nt) nt = s + 1; return *this; }
        Bnd& U(int s, ID3D11UnorderedAccessView* v) { u[s] = v; if (s + 1 > nu) nu = s + 1; return *this; }
    };
    void Run(Kernel k, const Bnd& b, int nx, int ny, int gx = 8, int gy = 8);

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
    void PlaceShapeGhost(float cx, float cy, bool erase);
    void RecountObstacle();
    bool Rotatable() const;

    // ---- state
    Demos::Context c_{};
    Demos::AsyncShaders shaders_;
    ID3D11ComputeShader* cs_[kKernelCount] = {};
    ID3D11SamplerState* sY_ = nullptr;
    bool fatal_ = false;
    std::string err_;
    std::vector<std::string> args_;

    // GPU resources
    Demos::PingPong vel_, dye_, trail_;
    Demos::Tex2D velTmp_, dyeTmp_, prs_, div_, curl_, maskTex_, pal_, out_, ref_, cpAvg_, coef_;
    Demos::Buffer parts_, accum_, stat_, rows_;
    Demos::ConstBuf<SimCB> cbSim_;
    Demos::ConstBuf<DispCB> cbDisp_;
    // multigrid: level 0 is the simulation grid (prs_, div_, coef_), each further one half as fine
    struct Level { int w = 0, h = 0; Demos::Tex2D p, rhs, coef, res; Demos::ConstBuf<MgCB> cb; float omega = 0; };
    Level lv_[kMaxLevels];
    int levels_ = 0, curLevel_ = 0;
    Demos::GpuTimer timer_;
    struct Readbk { ID3D11Buffer* s = nullptr; bool pending = false; };
    Readbk rb_[3];
    int rbIdx_ = 0;
    int gw_ = 0, gh_ = 0, dw_ = 0, dh_ = 0, ow_ = 0, oh_ = 0;
    int builtQuality_ = -1;
    float gridAspect_ = 0;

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
