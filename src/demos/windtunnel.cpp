// Wind Tunnel demo: GPU resources, solver stepping, tools / input and display.
#include "windtunnel.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace wt {

namespace {
const char* const kSimNames[] = {
    "CSInitVel", "CSInitDye", "CSAdvVel", "CSMcVel", "CSCurl", "CSForce", "CSDiv", "CSPressR", "CSPressB",
    "CSProj", "CSCoef", "CSCoarsen", "CSResidual", "CSRestrict", "CSProlong", "CSAdvDye", "CSMcDye"
};
const char* const kRenderNames[] = {
    "CSRef", "CSAvgCp", "CSRowStats", "CSSumStats", "CSPartInit", "CSClearAccum", "CSPartStep", "CSTrail", "CSDisplay"
};
}

const Demos::Info& WindTunnel::GetInfo() const
{
    static const Demos::Info i{ "windtunnel", "Wind Tunnel", "WT",
        "A 2D stable-fluids wind tunnel on GPU compute: draw wings, cars and cities into the flow and watch dye, smoke, vortices and pressure respond.",
        IM_COL32(62, 224, 255, 255) };
    return i;
}

bool WindTunnel::Ready() const
{
    if (fatal_) return false;
    if (Want12()) {
        if (!(shSim_.Done12() && shRender_.Done12())) return false;
        if (Ready12()) return true;
    }
    return shSim_.Ready11() && shRender_.Ready11();
}

const char* WindTunnel::Status() const
{
    static std::string s;
    if (fatal_) { s = "Wind Tunnel: " + (err_.empty() ? std::string("GPU resource creation failed") : err_); return s.c_str(); }
    if (shSim_.Failed11() || shRender_.Failed11()) return "Wind Tunnel: shader compile failed";
    return "Compiling shaders...";
}

void WindTunnel::Init(const Demos::Context& c)
{
    c_ = c;
    xc_.Init(c);
    timer_.Create(c.dev);
    std::vector<Demos::XShaders::Entry> simEntries, renderEntries;
    for (int i = 0; i <= kMcDye; ++i) simEntries.push_back({ kSimNames[i], &cs_[i] });
    for (int i = kRef; i < kKernelCount; ++i) renderEntries.push_back({ kRenderNames[i - kRef], &cs_[i] });
    shSim_.Start(c.dev, c.gpu12, "windtunnel_sim", std::move(simEntries));
    shRender_.Start(c.dev, c.gpu12, "windtunnel_render", std::move(renderEntries));
}

void WindTunnel::Shutdown()
{
    shSim_.Join();
    shRender_.Join();
    logGpu_.Flush("windtunnel", Demos::ApiName(xc_.G()));
    for (Demos::XKernel& k : cs_) Demos::XShaders::Release(k);
    ReleaseGrid();
    ReleaseDisplay();
    pal_.Release();
    xc_.Release(pal12_);
    xc_.Release(parts_);
    if (log_) { std::fclose(log_); log_ = nullptr; }
    xc_.Shutdown();
    timer_.Release();
}

void WindTunnel::SwitchApi(Demos::Gpu12* g)
{
    logGpu_.Flush("windtunnel", Demos::ApiName(xc_.G()));
    ReleaseGrid();
    ReleaseDisplay();
    pal_.Release();
    xc_.Release(pal12_);
    xc_.Release(parts_);
    xc_.Use(g);
    palDirty_ = true;
    maskDirty_ = true;
    resetPending_ = true;
    builtQuality_ = -1;
    gridAspect_ = 0;
}

void WindTunnel::MakePalette()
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

void WindTunnel::ReleaseGrid()
{
    vel_.Release(xc_); dye_.Release(xc_);
    xc_.Release(velTmp_); xc_.Release(dyeTmp_); xc_.Release(prs_); xc_.Release(div_); xc_.Release(curl_);
    xc_.Release(maskTex_); xc_.Release(stat_); xc_.Release(ref_); xc_.Release(cpAvg_); xc_.Release(rows_); xc_.Release(coef_);
    for (Level& l : lv_) {
        xc_.Release(l.p); xc_.Release(l.rhs); xc_.Release(l.coef); xc_.Release(l.res);
        l.omega = 0; l.periodic = -1;
    }
    levels_ = 0;
    for (Readbk& r : rb_) { Demos::SafeRelease(r.s); r.pending = false; }
    if (xc_.G()) xc_.G()->Release(rb12_);
}

void WindTunnel::ReleaseDisplay()
{
    trail_.Release(xc_); xc_.Release(out_); xc_.Release(accum_);
    ow_ = oh_ = 0;
}

// ------------------------------------------------------------------------------------------ resources
bool WindTunnel::BuildDisplay(int w, int h)
{
    ReleaseDisplay();
    if (!xc_.Create(out_, w, h, DXGI_FORMAT_R8G8B8A8_UNORM) || !trail_.Create(xc_, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT) ||
        !xc_.Create(accum_, 4, (UINT)w * (UINT)h * 2)) {
        ReleaseDisplay();
        err_ = "could not create display targets (" + std::to_string(w) + "x" + std::to_string(h) + ")";
        return false;
    }
    trailDirty_ = true;
    accumDirty_ = true;
    ow_ = w; oh_ = h;
    return true;
}

bool WindTunnel::BuildGrid(int w, int h)
{
    ReleaseGrid();
    // keep the obstacles across a resolution change: nearest-neighbour resample of the CPU mask
    if (mask_.W > 0 && (mask_.W != w || mask_.H != h)) {
        Canvas n; n.Resize(w, h);
        for (int y = 0; y < h; ++y) {
            const int sy = std::min(mask_.H - 1, (int)((y + 0.5f) * mask_.H / h));
            for (int x = 0; x < w; ++x) n.m[(size_t)y * w + x] = mask_.m[(size_t)sy * mask_.W + std::min(mask_.W - 1, (int)((x + 0.5f) * mask_.W / w))];
        }
        mask_ = std::move(n);
        undo_.clear(); redo_.clear();
    } else if (mask_.W == 0) {
        mask_.Resize(w, h);
        presetPending_ = true;
    }
    gw_ = w; gh_ = h;
    dw_ = w <= 1024 ? w * 2 : w; dh_ = w <= 1024 ? h * 2 : h;
    // staggered velocity: one face more than cells in each direction
    bool ok = vel_.Create(xc_, w + 1, h + 1, DXGI_FORMAT_R32G32_FLOAT) && xc_.Create(velTmp_, w + 1, h + 1, DXGI_FORMAT_R32G32_FLOAT) &&
              xc_.Create(coef_, w, h, DXGI_FORMAT_R32G32B32A32_FLOAT) &&
              xc_.Create(prs_, w, h, DXGI_FORMAT_R32_FLOAT) && xc_.Create(div_, w, h, DXGI_FORMAT_R32_FLOAT) &&
              xc_.Create(curl_, w, h, DXGI_FORMAT_R32_FLOAT) && xc_.Create(maskTex_, w, h, DXGI_FORMAT_R8_UNORM) &&
              dye_.Create(xc_, dw_, dh_, DXGI_FORMAT_R16G16B16A16_FLOAT) && xc_.Create(dyeTmp_, dw_, dh_, DXGI_FORMAT_R16G16B16A16_FLOAT) &&
              xc_.Create(ref_, 1, 1, DXGI_FORMAT_R32_FLOAT) && xc_.Create(cpAvg_, w, h, DXGI_FORMAT_R32_FLOAT) &&
              xc_.Create(stat_, 4, 16) && xc_.Create(rows_, 16, (UINT)h * 3);
    // pressure levels, halving (rounding up) until the grid is a handful of cells
    for (int lw = w, lh = h; ok && levels_ < kMaxLevels; lw = (lw + 1) / 2, lh = (lh + 1) / 2) {
        Level& l = lv_[levels_];
        l.w = lw; l.h = lh; l.omega = 0; l.periodic = -1;
        ok = xc_.Create(l.res, lw, lh, DXGI_FORMAT_R32_FLOAT);
        if (ok && levels_ > 0)
            ok = xc_.Create(l.p, lw, lh, DXGI_FORMAT_R32_FLOAT) && xc_.Create(l.rhs, lw, lh, DXGI_FORMAT_R32_FLOAT) &&
                 xc_.Create(l.coef, lw, lh, DXGI_FORMAT_R32G32B32A32_FLOAT);
        ++levels_;
        if (std::min(lw, lh) <= 8) break;
    }
    if (ok && !parts_.count) ok = xc_.Create(parts_, 16, kMaxParticles);
    if (ok) {
        if (xc_.D3D12()) {
            ok = xc_.G()->CreateReadback(rb12_, 64);
        } else {
            for (Readbk& r : rb_) {
                D3D11_BUFFER_DESC bd = {}; bd.ByteWidth = 64; bd.Usage = D3D11_USAGE_STAGING; bd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
                ok = ok && SUCCEEDED(c_.dev->CreateBuffer(&bd, nullptr, &r.s));
            }
        }
    }
    if (!ok) {
        ReleaseGrid();
        err_ = "could not allocate a " + std::to_string(w) + "x" + std::to_string(h) + " grid - try a lower Quality";
        return false;
    }
    maskDirty_ = true;
    resetPending_ = true;
    return true;
}

bool WindTunnel::EnsureResources(const Demos::FrameArgs& a)
{
    const int ow = std::clamp(a.width, 64, 2560);
    const int oh = std::max(64, (int)((long long)a.height * ow / std::max(1, a.width)));
    if (ow != ow_ || oh != oh_) {
        if (!BuildDisplay(ow, oh)) return false;
    }
    const float aspect = (float)a.width / (float)std::max(1, a.height);
    const int W = kQualityWidth[std::clamp(quality_, 0, kQualityCount - 1)];
    const bool need = !vel_.W() || builtQuality_ != quality_ || std::fabs(aspect - gridAspect_) > 0.06f * gridAspect_;
    if (need) {
        const int H = std::max(64, (int)std::lround(W / aspect / 8.0f) * 8);
        if (!BuildGrid(W, H)) return false;
        builtQuality_ = quality_; gridAspect_ = aspect;
    }
    return true;
}

void WindTunnel::Run(Kernel k, std::initializer_list<Demos::XRef> srv, std::initializer_list<Demos::XRef> uav, int nx, int ny, int tx, int ty)
{
    xc_.Run(cs_[k], srv, uav, &cb_, sizeof(cb_),
            ((UINT)nx + (UINT)tx - 1u) / (UINT)tx, ((UINT)ny + (UINT)ty - 1u) / (UINT)ty, 1,
            { Demos::LinearClamp(c_.dev), Demos::PointClamp(c_.dev), Demos::LinearWrap(c_.dev) }, 0);
}

void WindTunnel::RunMg(Kernel k, std::initializer_list<Demos::XRef> srv, std::initializer_list<Demos::XRef> uav, int nx, int ny)
{
    xc_.Run(cs_[k], srv, uav, &lv_[curLevel_].cb, sizeof(MgCB),
            ((UINT)nx + 7u) / 8u, ((UINT)ny + 7u) / 8u, 1, {}, 1);
}

void WindTunnel::UploadMask()
{
    maskDirty_ = false;
    avgFrames_ = 0;
    coefDirty_ = true;
    if (!maskTex_.w || mask_.W != maskTex_.w || mask_.H != maskTex_.h) return;
    xc_.UploadTexture(maskTex_, mask_.m.data(), (UINT)mask_.W);
    RecountObstacle();
}

void WindTunnel::RecountObstacle()
{
    frontalRows_ = FrontalRows(mask_);
    int n = 0;
    for (uint8_t v : mask_.m) n += v > 127;
    obsCells_ = n;
}

// ------------------------------------------------------------------------------------------ constants
TunnelCB WindTunnel::MakeTunnelCB(float dt, float dtFrame) const
{
    TunnelCB c = {};
    const float U = speed_ * (float)gw_;
    c.gridW = gw_; c.gridH = gh_; c.dyeW = dw_; c.dyeH = dh_; c.outW = ow_; c.outH = oh_;
    c.periodic = wrap_ ? 1 : 0; c.sharp = sharp_ ? 1 : 0; c.sharpV = sharpV_ ? 1 : 0;
    c.dt = dt; c.inflow = U; c.wobble = wobble_; c.time = simTime_;
    c.vort = vort_;
    c.viscK = std::min(0.24f, visc_ * 20.0f * dt);
    c.velKeep = std::exp(-damp_ * dt);
    c.dyeKeep = std::exp(-fade_ * dt);
    c.buoy = buoy_ * (float)gh_ * 0.8f;
    c.vmax = std::min(6.0f / dt, std::max(U * 5.0f, 40.0f));
    c.lanes = std::max(1, lanes_); c.colorMode = colorMode_;
    c.laneDuty = duty_; c.omega = omega_;
    if (fanOn_) {
        c.fanX = fanX_; c.fanY = fanY_; c.fanVX = fanVX_; c.fanVY = fanVY_;
        c.fanR = std::max(4.0f, brush_ * (float)gh_ * 2.2f);
        c.fanK = 1.0f - std::exp(-fanStr_ * 10.0f * dt);
    }
    if (smokeOn_) { c.smokeX = smokeX_; c.smokeY = smokeY_; c.smokeR = std::max(3.0f, brush_ * (float)gh_ * 1.4f); c.smokeAmt = 9.0f; }
    c.dyeR = dyeCol_[0]; c.dyeG = dyeCol_[1]; c.dyeB = dyeCol_[2];
    c.lanePhase = simTime_ * 0.02f;
    c.smokeIn = smokeIn_;
    c.probeCellX = std::clamp((int)(ptrU_ * gw_), 0, std::max(0, gw_ - 1));
    c.probeCellY = std::clamp((int)(ptrV_ * gh_), 0, std::max(0, gh_ - 1));
    c.cpScale = 1.0f / std::max(1e-6f, 0.5f * U * U * dt);   // projection pressure is dt-scaled
    c.frontal = (float)std::max(frontalRows_, 1);
    c.spongeCells = sponge_ * (float)gw_;
    c.spongeRate = c.spongeCells >= 1.0f ? 8.0f * U / c.spongeCells : 0.0f;   // about e^-3 of a disturbance survives the crossing

    c.view = view_;
    c.partOverlay = overlay_ ? 1 : 0;
    c.partCount = pcount_;
    c.partColorMode = pcol_;
    c.expo = exps_[std::clamp(view_, 0, kViewCount - 1)];
    c.glow = glow_;
    c.trailDecay = std::exp(-dtFrame / (0.02f + ptrail_ * 1.8f));
    c.partGain = pgain_;
    c.bgR = bg_[0]; c.bgG = bg_[1]; c.bgB = bg_[2];
    c.rimGlow = rim_;
    c.cpRange = cpRange_;
    c.cpAvg = cpAverage_ ? 1 : 0;
    c.vortScale = 3.0f / std::max(1.0f, U);
    c.licLen = 22.0f;
    c.licWave = 5.0f;
    c.partLife = plife_;
    c.frameNo = (float)(frame_ & 0xFFFF);
    c.partSigma = 0.45f + 0.4f * psize_;
    c.partSeed = (float)(frame_ & 0xFFFF);
    return c;
}

// ------------------------------------------------------------------------------------------ pressure
// Make level l current: the constants of the pressure kernels describe it and the next coarser one.
void WindTunnel::SetLevel(int l, float smoothW)
{
    curLevel_ = l;
    Level& a = lv_[l];
    // wrapped with an odd row count, the first and last rows share a colour: over-relaxing them would blow up
    if (wrap_ && (a.h & 1)) smoothW = std::min(smoothW, 0.9f);
    const int per = wrap_ ? 1 : 0;
    if (a.omega == smoothW && a.periodic == per) return;
    a.omega = smoothW;
    a.periodic = per;
    const auto outlet = [](int level) { const float h = (float)(1 << level); return h / (0.5f * h + 0.5f); };
    const Level& b = lv_[std::min(l + 1, levels_ - 1)];
    a.cb = MgCB{ a.w, a.h, b.w, b.h, smoothW, outlet(l), outlet(l + 1), per };
}

void WindTunnel::Smooth(int l, int sweeps)
{
    Level& a = lv_[l];
    const Demos::XRef rhs = l ? Demos::XRef(a.rhs) : Demos::XRef(div_);
    const Demos::XRef coef = l ? Demos::XRef(a.coef) : Demos::XRef(coef_);
    const Demos::XRef p = l ? Demos::XRef(a.p) : Demos::XRef(prs_);
    for (int i = 0; i < sweeps; ++i) {
        RunMg(kPressR, { nullptr, nullptr, coef, nullptr, nullptr, nullptr, rhs }, { nullptr, nullptr, nullptr, p }, (a.w + 1) / 2, a.h);
        RunMg(kPressB, { nullptr, nullptr, coef, nullptr, nullptr, nullptr, rhs }, { nullptr, nullptr, nullptr, p }, (a.w + 1) / 2, a.h);
    }
}

// div_ and the previous step's pressure in, prs_ out.
void WindTunnel::SolvePressure()
{
    if (solver_ == kGaussSeidel) {
        SetLevel(0, omega_);
        Smooth(0, iters_);
        return;
    }
    constexpr float kSmoothW = 1.15f;
    // Wrapped, the grid only halves cleanly while the row count is even: an odd level is the coarsest one.
    int last = levels_ - 1;
    if (wrap_) for (last = 0; last < levels_ - 1 && !(lv_[last].h & 1); ++last) {}
    for (int cycle = 0; cycle < cycles_; ++cycle) {
        for (int l = 0; l < last; ++l) {
            Level& a = lv_[l];
            Level& b = lv_[l + 1];
            SetLevel(l, kSmoothW);
            Smooth(l, 2);
            RunMg(kResidual, { nullptr, nullptr, l ? a.coef : coef_, nullptr, nullptr, l ? a.p : prs_, l ? a.rhs : div_ },
                  { nullptr, nullptr, a.res }, a.w, a.h);
            RunMg(kRestrict, { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, a.res },
                  { nullptr, nullptr, b.rhs }, b.w, b.h);
            xc_.Clear(b.p);
        }
        SetLevel(last, kSmoothW);
        Smooth(last, wrap_ ? 80 : 30);   // the coarsest level: just solve it
        for (int l = last - 1; l >= 0; --l) {
            Level& a = lv_[l];
            Level& b = lv_[l + 1];
            SetLevel(l, kSmoothW);
            RunMg(kProlong, { nullptr, nullptr, l ? a.coef : coef_, b.coef, nullptr, b.p },
                  { nullptr, nullptr, nullptr, l ? a.p : prs_ }, a.w, a.h);
            Smooth(l, 2);
        }
    }
    SetLevel(0, kSmoothW);
}

// ------------------------------------------------------------------------------------------ simulation
void WindTunnel::ResetFlow()
{
    if (!vel_.W()) return;
    if (maskDirty_) UploadMask();
    cb_ = MakeTunnelCB(lastDtSub_, dtFrame_);
    for (int i = 0; i < 2; ++i) {
        Run(kInitVel, { nullptr, nullptr, nullptr, nullptr, maskTex_ }, { vel_.t[i] }, gw_ + 1, gh_ + 1);
        Run(kInitDye, { nullptr, nullptr, nullptr, nullptr, maskTex_, nullptr, nullptr, Pal() }, { nullptr, dye_.t[i] }, dw_, dh_);
        xc_.Clear(trail_.t[i]);
    }
    trailDirty_ = false;
    accumDirty_ = true;
    vel_.cur = dye_.cur = trail_.cur = 0;
    xc_.Clear(prs_); xc_.Clear(div_); xc_.Clear(curl_);
    xc_.Clear(ref_); xc_.Clear(cpAvg_); avgFrames_ = 0;
    if (pcount_ > 0) Run(kPartInit, {}, { nullptr, nullptr, parts_ }, pcount_, 1, 64, 1);
    warm_ = 360;
    simTime_ = 0;
}

void WindTunnel::Step(float dt, const Demos::FrameArgs&)
{
    cb_ = MakeTunnelCB(dt, dtFrame_);
    lastDtSub_ = dt;
    if (coefDirty_ || coefWrap_ != wrap_) {
        Run(kCoef, { nullptr, nullptr, nullptr, nullptr, maskTex_ }, { nullptr, coef_ }, gw_, gh_);
        for (int l = 0; l + 1 < levels_; ++l) {
            SetLevel(l, 1.0f);
            RunMg(kCoarsen, { nullptr, nullptr, l ? lv_[l].coef : coef_ }, { nullptr, lv_[l + 1].coef }, lv_[l + 1].w, lv_[l + 1].h);
        }
        curLevel_ = 0;
        coefDirty_ = false; coefWrap_ = wrap_;
    }
    // 1. advect velocity (semi-Lagrangian, optional MacCormack correction)
    if (sharpV_) {
        Run(kAdvVel, { vel_.Src(), nullptr, nullptr, nullptr, maskTex_ }, { velTmp_ }, gw_ + 1, gh_ + 1);
        Run(kMcVel, { vel_.Src(), velTmp_, nullptr, nullptr, maskTex_ }, { vel_.Dst() }, gw_ + 1, gh_ + 1);
    } else {
        Run(kAdvVel, { vel_.Src(), nullptr, nullptr, nullptr, maskTex_ }, { vel_.Dst() }, gw_ + 1, gh_ + 1);
    }
    vel_.Swap();
    // 2. vorticity confinement, viscosity, buoyancy, fan, inflow
    Run(kCurl, { vel_.Src(), nullptr, nullptr, nullptr, maskTex_ }, { nullptr, nullptr, curl_ }, gw_, gh_);
    Run(kForce, { vel_.Src(), nullptr, dye_.Src(), nullptr, maskTex_, nullptr, curl_ }, { vel_.Dst() }, gw_ + 1, gh_ + 1);
    vel_.Swap();
    // 3. pressure projection (multigrid or red-black SOR, warm started from the previous step)
    Run(kDiv, { vel_.Src(), nullptr, nullptr, nullptr, maskTex_ }, { nullptr, nullptr, div_ }, gw_, gh_);
    SolvePressure();
    Run(kProj, { vel_.Src(), nullptr, nullptr, nullptr, maskTex_, prs_ }, { vel_.Dst() }, gw_ + 1, gh_ + 1);
    vel_.Swap();
    // 4. advect dye / smoke
    if (sharp_) {
        Run(kAdvDye, { vel_.Src(), nullptr, dye_.Src(), nullptr, maskTex_, nullptr, nullptr, Pal() }, { nullptr, dyeTmp_ }, dw_, dh_);
        Run(kMcDye, { vel_.Src(), nullptr, dye_.Src(), dyeTmp_, maskTex_, nullptr, nullptr, Pal() }, { nullptr, dye_.Dst() }, dw_, dh_);
    } else {
        Run(kAdvDye, { vel_.Src(), nullptr, dye_.Src(), nullptr, maskTex_, nullptr, nullptr, Pal() }, { nullptr, dye_.Dst() }, dw_, dh_);
    }
    dye_.Swap();
    simTime_ += dt;
}

void WindTunnel::StepParticles(float dtFrame)
{
    cb_ = MakeTunnelCB(lastDtSub_, dtFrame_);
    cb_.partDt = dtFrame;
    if (accumDirty_) {
        accumDirty_ = false;
        Run(kClearAccum, {}, { nullptr, nullptr, nullptr, accum_ }, ow_ * oh_ * 2, 1, 256, 1);
    }
    Run(kPartStep, { vel_.Src(), nullptr, nullptr, nullptr, maskTex_, nullptr, curl_ }, { nullptr, nullptr, parts_, accum_ }, pcount_, 1, 64, 1);
    Run(kTrail, { nullptr, nullptr, nullptr, trail_.Src(), nullptr, nullptr, nullptr, Pal() }, { nullptr, trail_.Dst(), nullptr, accum_ }, ow_, oh_);
    trail_.Swap();
}

void WindTunnel::Display(const Demos::FrameArgs&)
{
    Run(kDisplay, { vel_.Src(), ref_, dye_.Src(), trail_.Src(), maskTex_, cpAverage_ ? cpAvg_ : prs_, curl_, Pal() },
        { nullptr, out_ }, ow_, oh_);
}

void WindTunnel::ApplyReadback(const float f[16])
{
    maxSpeedRel_ = f[0]; divRms_ = f[2]; divMax_ = f[3];
    cd_ = f[4]; cl_ = f[5]; noise_ = f[6]; backflow_ = f[7];
    probeSpeed_ = std::sqrt(f[8] * f[8] + f[9] * f[9]); probeCp_ = f[10]; probeCpAvg_ = f[11];
    // smoothed values for the readouts (the raw ones oscillate with every shed vortex)
    cdMean_ += (cd_ - cdMean_) * 0.01f; clMean_ += (cl_ - clMean_) * 0.01f;
    probeValid_ = true;
    if (log_ && f[12] > 0)
        std::fprintf(log_, "%.4f,%.5f,%.5f,%.4e,%.4e,%.4e,%.5f,%.5f,%.3f\n", f[12], cd_, cl_, divRms_, divMax_, noise_, backflow_, f[13], xc_.TimerMs(0, timer_));
}

void WindTunnel::Readback()
{
    if (!stat_.count) return;
    Run(kRowStats, { vel_.Src(), ref_, nullptr, nullptr, maskTex_, prs_ }, { nullptr, nullptr, nullptr, nullptr, rows_ }, 1, gh_, 1, 1);
    Run(kSumStats, { vel_.Src(), ref_, nullptr, nullptr, maskTex_, prs_, cpAvg_ }, { nullptr, nullptr, nullptr, nullptr, rows_, stat_ }, 1, 1, 1, 1);
    if (xc_.D3D12()) {
        if (!rb12_.bytes && !xc_.G()->CreateReadback(rb12_, 64)) return;
        float f[16];
        if (xc_.G()->Poll(rb12_, f)) ApplyReadback(f);
        if (rb12_.pending < 3) {
            xc_.G()->Copy(rb12_, stat_.b, 0, 0, 64);
            xc_.G()->Issue(rb12_);
        }
        return;
    }
    Readbk& r = rb_[rbIdx_];
    rbIdx_ = (rbIdx_ + 1) % 3;
    if (r.pending) {
        D3D11_MAPPED_SUBRESOURCE ms = {};
        if (c_.ctx->Map(r.s, 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &ms) == S_OK) {
            float f[16]; std::memcpy(f, ms.pData, sizeof f);
            c_.ctx->Unmap(r.s, 0);
            r.pending = false;
            ApplyReadback(f);
        }
    }
    if (!r.pending) {
        const D3D11_BOX sb = { 0, 0, 0, 64, 1, 1 };
        c_.ctx->CopySubresourceRegion(r.s, 0, 0, 0, 0, stat_.a.buf, 0, &sb);
        r.pending = true;
    }
}

// ------------------------------------------------------------------------------------------ scene / undo
void WindTunnel::PushUndo()
{
    if (mask_.m.empty()) return;
    undo_.push_back(mask_.m);
    if (undo_.size() > 32) undo_.erase(undo_.begin());
    redo_.clear();
}
void WindTunnel::Undo()
{
    if (undo_.empty()) return;
    redo_.push_back(mask_.m);
    mask_.m = std::move(undo_.back()); undo_.pop_back();
    maskDirty_ = true;
}
void WindTunnel::Redo()
{
    if (redo_.empty()) return;
    undo_.push_back(mask_.m);
    mask_.m = std::move(redo_.back()); redo_.pop_back();
    maskDirty_ = true;
}
void WindTunnel::ClearObstacles()
{
    PushUndo();
    std::fill(mask_.m.begin(), mask_.m.end(), (uint8_t)0);
    maskDirty_ = true;
}
void WindTunnel::SetPreset(int p)
{
    preset_ = std::clamp(p, 0, kPresetCount - 1);
    if (mask_.W <= 0) { presetPending_ = true; return; }
    if (haveScene_) PushUndo();
    haveScene_ = true;
    LoadPreset(mask_, preset_, aoa_);
    if (preset_ == kPCity || preset_ == kPNozzle || preset_ == kPCar) wrap_ = false;
    maskDirty_ = true;
    resetPending_ = true;
}

bool WindTunnel::Rotatable() const { return tool_ == kWing || tool_ == kRect || tool_ == kEllipse || tool_ == kCar; }

void WindTunnel::ApplyShape(int tool, float x0, float y0, float x1, float y1, bool erase)
{
    const float H = (float)gh_;
    switch (tool) {
    case kBrush: case kEraser: case kLine:
        StampCapsule(mask_, x0, y0, x1, y1, brush_ * H, erase || tool == kEraser);
        break;
    case kRect:
        StampRect(mask_, (x0 + x1) * 0.5f, (y0 + y1) * 0.5f, std::fabs(x1 - x0) * 0.5f + 0.5f, std::fabs(y1 - y0) * 0.5f + 0.5f, angle_, erase);
        break;
    case kEllipse:
        StampEllipse(mask_, (x0 + x1) * 0.5f, (y0 + y1) * 0.5f, std::fabs(x1 - x0) * 0.5f, std::fabs(y1 - y0) * 0.5f, angle_, erase);
        break;
    case kWing: StampWing(mask_, x1, y1, size_ * H * 2.5f, aoa_, thick_, camber_, erase); break;
    case kCylinder: StampEllipse(mask_, x1, y1, size_ * H * 0.5f, size_ * H * 0.5f, 0, erase); break;
    case kCar: StampCar(mask_, x1, y1, size_ * H * 2.8f, angle_, erase); break;
    default: break;
    }
    maskDirty_ = true;
}

// ------------------------------------------------------------------------------------------ input
void WindTunnel::HandleInput(const Demos::FrameArgs& a)
{
    const Demos::Input& in = a.input;
    ImGuiIO& io = ImGui::GetIO();
    if (!io.WantTextInput && io.KeyCtrl) {
        if (ImGui::IsKeyPressed(ImGuiKey_Z, false)) { if (io.KeyShift) Redo(); else Undo(); }
        if (ImGui::IsKeyPressed(ImGuiKey_Y, false)) Redo();
    }
    if (in.hover) { ptrU_ = in.u; ptrV_ = in.v; havePointer_ = true; }
    else havePointer_ = false;
    if (!mask_.W) return;
    const float gx = in.u * (float)gw_, gy = in.v * (float)gh_;
    const bool maskTool = tool_ <= kCar;

    // wheel: rotate shapes / change size
    if (in.hover && in.wheel != 0.0f && !dragging_) {
        if (!in.ctrl && Rotatable()) {
            if (tool_ == kWing) aoa_ = std::clamp(aoa_ + in.wheel * 2.0f, -45.0f, 45.0f);
            else { angle_ += in.wheel * 5.0f; if (angle_ > 180) angle_ -= 360; if (angle_ < -180) angle_ += 360; }
        } else if (tool_ == kBrush || tool_ == kEraser || tool_ == kLine || tool_ == kFan || tool_ == kSmoke)
            brush_ = std::clamp(brush_ * std::pow(1.1f, in.wheel), 0.003f, 0.15f);
        else size_ = std::clamp(size_ * std::pow(1.08f, in.wheel), 0.04f, 0.8f);
    }

    // fan / smoke
    fanOn_ = smokeOn_ = false;
    if (tool_ == kFan && in.hover && in.down[0]) {
        const float vx = in.du * (float)gw_ / std::max(1e-3f, a.dt), vy = in.dv * (float)gh_ / std::max(1e-3f, a.dt);
        const float U = speed_ * (float)gw_, lim = U * 3.0f, l = std::sqrt(vx * vx + vy * vy);
        const float s = l > lim ? lim / l : 1.0f;
        fanVX_ = fanVX_ * 0.6f + vx * s * 0.4f; fanVY_ = fanVY_ * 0.6f + vy * s * 0.4f;
        fanX_ = gx; fanY_ = gy;
        fanOn_ = std::sqrt(fanVX_ * fanVX_ + fanVY_ * fanVY_) > 0.04f * U;
    } else if (tool_ == kFan) { fanVX_ = fanVY_ = 0; }
    if (tool_ == kSmoke && in.hover && in.down[0]) { smokeOn_ = true; smokeX_ = gx; smokeY_ = gy; }
    if (scriptFan_.frames > 0) {
        const float t = 1.0f - (float)scriptFan_.frames / (float)scriptFan_.total;
        fanX_ = (scriptFan_.x0 + (scriptFan_.x1 - scriptFan_.x0) * t) * gw_; fanY_ = (scriptFan_.y0 + (scriptFan_.y1 - scriptFan_.y0) * t) * gh_;
        const float inv = 1.0f / ((float)scriptFan_.total * (1.0f / 60.0f));
        fanVX_ = (scriptFan_.x1 - scriptFan_.x0) * gw_ * inv; fanVY_ = (scriptFan_.y1 - scriptFan_.y0) * gh_ * inv;
        fanOn_ = true;
        --scriptFan_.frames;
    }

    // obstacle drawing
    if (maskTool && in.hover && (in.pressed[0] || in.pressed[1]) && !dragging_) {
        dragging_ = true;
        dragErase_ = tool_ == kEraser || in.shift || in.pressed[1];
        dragLine_ = (tool_ == kBrush || tool_ == kEraser) && in.ctrl;
        PushUndo();
        base_ = mask_.m;
        dragX0_ = lastX_ = gx; dragY0_ = lastY_ = gy;
        if ((tool_ == kBrush || tool_ == kEraser) && !dragLine_) ApplyShape(tool_, gx, gy, gx, gy, dragErase_);
    }
    if (dragging_) {
        if (in.down[0] || in.down[1]) {
            if ((tool_ == kBrush || tool_ == kEraser) && !dragLine_) {
                ApplyShape(tool_, lastX_, lastY_, gx, gy, dragErase_);
            } else {
                mask_.m = base_;
                ApplyShape(dragLine_ ? kLine : tool_, dragX0_, dragY0_, gx, gy, dragErase_);
            }
            lastX_ = gx; lastY_ = gy;
        } else dragging_ = false;
    }
}

void WindTunnel::DrawOverlay(const Demos::FrameArgs& a)
{
    const Demos::Input& in = a.input;
    if (!in.hover || !mask_.W) return;
    ImDrawList* dl = ImGui::GetBackgroundDrawList();
    const ImVec2 ds = ImGui::GetIO().DisplaySize;
    const ImVec2 mp(in.u * ds.x, in.v * ds.y);
    const ImU32 col = IM_COL32(235, 245, 255, 190), shadow = IM_COL32(0, 0, 0, 120);
    auto poly = [&](const std::vector<float>& p) {
        std::vector<ImVec2> pts;
        for (size_t i = 0; i + 1 < p.size(); i += 2) pts.push_back(ImVec2(p[i] / gw_ * ds.x, p[i + 1] / gh_ * ds.y));
        dl->AddPolyline(pts.data(), (int)pts.size(), shadow, ImDrawFlags_Closed, 3.0f);
        dl->AddPolyline(pts.data(), (int)pts.size(), col, ImDrawFlags_Closed, 1.5f);
    };
    const float gx = in.u * gw_, gy = in.v * gh_;
    const bool ers = tool_ == kEraser || in.shift || in.down[1];
    switch (tool_) {
    case kBrush: case kEraser: case kLine: case kFan: case kSmoke: {
        float r = brush_ * ds.y;
        if (tool_ == kFan) r *= 2.2f; else if (tool_ == kSmoke) r *= 1.4f;
        dl->AddCircle(mp, r, shadow, 40, 3.0f);
        dl->AddCircle(mp, r, ers ? IM_COL32(255, 120, 120, 220) : col, 40, 1.5f);
        break;
    }
    case kCylinder: { const float r = size_ * ds.y * 0.5f; dl->AddCircle(mp, r, shadow, 48, 3.0f); dl->AddCircle(mp, r, ers ? IM_COL32(255, 120, 120, 220) : col, 48, 1.5f); break; }
    case kWing: if (!dragging_) poly(WingOutline(gx, gy, size_ * gh_ * 2.5f, aoa_, thick_, camber_)); break;
    case kCar: if (!dragging_) poly(CarOutline(gx, gy, size_ * gh_ * 2.8f, angle_)); break;
    case kRect: case kEllipse: if (!dragging_) { dl->AddCircleFilled(mp, 3.0f, col); } break;
    default: break;
    }
    if (probeOn_ && probeValid_ && !dragging_) {
        char b[96];
        std::snprintf(b, sizeof b, cpAverage_ ? "|v| %.2f U   Cp %+.2f (average)" : "|v| %.2f U   Cp %+.2f", probeSpeed_, cpAverage_ ? probeCpAvg_ : probeCp_);
        const ImVec2 p(mp.x + 16, mp.y + 18);
        dl->AddText(ImVec2(p.x + 1, p.y + 1), IM_COL32(0, 0, 0, 200), b);
        dl->AddText(p, IM_COL32(235, 245, 255, 230), b);
    }
}

// ------------------------------------------------------------------------------------------ frame
ID3D11ShaderResourceView* WindTunnel::Frame(const Demos::FrameArgs& a)
{
    if (!Ready()) return nullptr;
    Demos::Gpu12* want = Want12() && Ready12() ? c_.gpu12 : nullptr;
    if (want != xc_.G()) SwitchApi(want);

    if (!EnsureResources(a)) {
        if (!xc_.D3D12()) { fatal_ = true; return nullptr; }
        api_ = 0; SwitchApi(nullptr);
        if (!EnsureResources(a)) { fatal_ = true; return nullptr; }
    }
    ++frame_;
    if (presetPending_) { presetPending_ = false; SetPreset(preset_); }
    ProcessArgs();
    HandleInput(a);
    DrawOverlay(a);

    if (!xc_.Begin()) return out_.Srv();
    struct Submit { Demos::XCompute& x; ~Submit() { x.End(); } } submit{ xc_ };

    const float dtF = std::clamp(a.dt, 1.0f / 240.0f, 1.0f / 30.0f);
    dtFrame_ = dtF;
    frameDtEma_ = frameDtEma_ * 0.95 + dtF * 0.05;

    if (palDirty_ || (!xc_.D3D12() && !pal_.srv) || (xc_.D3D12() && !pal12_.w)) { MakePalette(); palDirty_ = false; }
    if (trailDirty_) { trailDirty_ = false; xc_.Clear(trail_.t[0]); xc_.Clear(trail_.t[1]); }
    if (maskDirty_) UploadMask();
    if (resetPending_) { resetPending_ = false; ResetFlow(); }

    xc_.TimerBegin(0, timer_);
    if (!a.paused) {
        const int subs = std::clamp(subs_, 1, 8);
        const float dtSub = dtF * std::max(0.05f, tscale_) / (float)subs;
        const int extra = std::min(warm_, 12);
        warm_ -= extra;
        for (int i = 0; i < subs + extra; ++i) Step(dtSub, a);
        cb_ = MakeTunnelCB(dtSub, dtF);
        Run(kRef, { nullptr, nullptr, nullptr, nullptr, maskTex_, prs_ }, { ref_ }, 1, 1, 1, 1);
        if (warm_ > 0) avgFrames_ = 0;
        else {
            ++avgFrames_;   // a true mean at first, then an exponential one over cpTau_ seconds
            cb_.avgAlpha = std::max(1.0f / (float)avgFrames_, dtSub * (float)subs / std::max(0.1f, cpTau_));
            Run(kAvgCp, { nullptr, ref_, nullptr, nullptr, maskTex_, prs_ }, { cpAvg_ }, gw_, gh_);
        }
        const float ips = (float)((solver_ == kMultigrid ? cycles_ : iters_) * subs) / dtF;
        itersPerSec_ = itersPerSec_ <= 0 ? ips : itersPerSec_ * 0.95f + ips * 0.05f;
        if (pcount_ > 0 && (view_ == kVParts || overlay_)) StepParticles(dtSub * (float)subs);
    }
    cb_ = MakeTunnelCB(lastDtSub_, dtF);
    Display(a);
    Readback();
    xc_.TimerEnd(0, timer_);
    logGpu_.Add(xc_.TimerMs(0, timer_));
    return out_.Srv();
}

} // namespace wt

using WindTunnelDemo = wt::WindTunnel;
REGISTER_DEMO(1, "windtunnel", WindTunnelDemo);
