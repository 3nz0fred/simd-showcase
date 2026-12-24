// Wind Tunnel demo: GPU resources, solver stepping, tools / input and display.
#include "windtunnel.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace wt {

namespace {
constexpr ID3D11ShaderResourceView* kNoSrv = nullptr;
const char* const kKernelNames[kKernelCount] = {
    "CSInitVel", "CSInitDye", "CSAdvVel", "CSMcVel", "CSCurl", "CSForce", "CSDiv", "CSPressR", "CSPressB", "CSProj",
    "CSCoef", "CSCoarsen", "CSResidual", "CSRestrict", "CSProlong", "CSRef", "CSRowStats", "CSSumStats", "CSAvgCp", "CSAdvDye", "CSMcDye", "CSPartInit", "CSPartStep", "CSTrail", "CSDisplay" };
}

const Demos::Info& WindTunnel::GetInfo() const
{
    static const Demos::Info i{ "windtunnel", "Wind Tunnel", "WT",
        "A 2D stable-fluids wind tunnel on GPU compute: draw wings, cars and cities into the flow and watch dye, smoke, vortices and pressure respond.",
        IM_COL32(62, 224, 255, 255) };
    return i;
}

const char* WindTunnel::Status() const
{
    static std::string s;
    if (fatal_) { s = "Wind Tunnel: " + (err_.empty() ? std::string("GPU resource creation failed") : err_); return s.c_str(); }
    if (shaders_.Failed()) { s = "Wind Tunnel: shader compile failed - " + shaders_.Error().substr(0, 220); return s.c_str(); }
    return "Compiling shaders...";
}

void WindTunnel::Init(const Demos::Context& c)
{
    c_ = c;
    if (!cbSim_.Create(c.dev) || !cbDisp_.Create(c.dev)) { fatal_ = true; err_ = "could not create constant buffers"; return; }
    timer_.Create(c.dev);
    D3D11_SAMPLER_DESC sd = {};
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sd.AddressU = D3D11_TEXTURE_ADDRESS_CLAMP; sd.AddressV = D3D11_TEXTURE_ADDRESS_WRAP; sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    sd.MaxLOD = D3D11_FLOAT32_MAX;
    c.dev->CreateSamplerState(&sd, &sY_);
    std::vector<Demos::AsyncShaders::Entry> e;
    for (int i = 0; i < kKernelCount; ++i) e.push_back({ kKernelNames[i], &cs_[i] });
    shaders_.Start(c.dev, HlslSource(), "windtunnel.hlsl", e);
}

void WindTunnel::Shutdown()
{
    shaders_.Join();
    for (auto*& s : cs_) Demos::SafeRelease(s);
    ReleaseGrid();
    ReleaseDisplay();
    pal_.Release(); parts_.Release();
    if (log_) { std::fclose(log_); log_ = nullptr; }
    cbSim_.Release(); cbDisp_.Release(); timer_.Release();
    Demos::SafeRelease(sY_);
}

void WindTunnel::ReleaseGrid()
{
    vel_.Release(); dye_.Release();
    velTmp_.Release(); dyeTmp_.Release(); prs_.Release(); div_.Release(); curl_.Release(); maskTex_.Release(); stat_.Release();
    ref_.Release(); cpAvg_.Release(); rows_.Release(); coef_.Release();
    for (Level& l : lv_) { l.p.Release(); l.rhs.Release(); l.coef.Release(); l.res.Release(); l.cb.Release(); l.omega = 0; }
    levels_ = 0;
    for (Readbk& r : rb_) { Demos::SafeRelease(r.s); r.pending = false; }
}

void WindTunnel::ReleaseDisplay()
{
    trail_.Release(); out_.Release(); accum_.Release();
    ow_ = oh_ = 0;
}

// ------------------------------------------------------------------------------------------ resources
bool WindTunnel::BuildDisplay(int w, int h)
{
    ReleaseDisplay();
    if (!out_.Create(c_.dev, w, h, DXGI_FORMAT_R8G8B8A8_UNORM) || !trail_.Create(c_.dev, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT) ||
        !accum_.Create(c_.dev, 4, (UINT)w * (UINT)h * 2)) {
        ReleaseDisplay();
        err_ = "could not create display targets (" + std::to_string(w) + "x" + std::to_string(h) + ")";
        return false;
    }
    trail_.t[0].Clear(c_.ctx); trail_.t[1].Clear(c_.ctx);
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
    bool ok = vel_.Create(c_.dev, w + 1, h + 1, DXGI_FORMAT_R32G32_FLOAT) && velTmp_.Create(c_.dev, w + 1, h + 1, DXGI_FORMAT_R32G32_FLOAT) &&
              coef_.Create(c_.dev, w, h, DXGI_FORMAT_R32G32B32A32_FLOAT) &&
              prs_.Create(c_.dev, w, h, DXGI_FORMAT_R32_FLOAT) && div_.Create(c_.dev, w, h, DXGI_FORMAT_R32_FLOAT) &&
              curl_.Create(c_.dev, w, h, DXGI_FORMAT_R32_FLOAT) && maskTex_.Create(c_.dev, w, h, DXGI_FORMAT_R8_UNORM) &&
              dye_.Create(c_.dev, dw_, dh_, DXGI_FORMAT_R16G16B16A16_FLOAT) && dyeTmp_.Create(c_.dev, dw_, dh_, DXGI_FORMAT_R16G16B16A16_FLOAT) &&
              ref_.Create(c_.dev, 1, 1, DXGI_FORMAT_R32_FLOAT) && cpAvg_.Create(c_.dev, w, h, DXGI_FORMAT_R32_FLOAT) &&
              stat_.Create(c_.dev, 4, 16) && rows_.Create(c_.dev, 16, (UINT)h * 3);
    // pressure levels, halving (rounding up) until the grid is a handful of cells
    for (int lw = w, lh = h; ok && levels_ < kMaxLevels; lw = (lw + 1) / 2, lh = (lh + 1) / 2) {
        Level& l = lv_[levels_];
        l.w = lw; l.h = lh;
        ok = l.cb.Create(c_.dev) && l.res.Create(c_.dev, lw, lh, DXGI_FORMAT_R32_FLOAT);
        if (ok && levels_ > 0)
            ok = l.p.Create(c_.dev, lw, lh, DXGI_FORMAT_R32_FLOAT) && l.rhs.Create(c_.dev, lw, lh, DXGI_FORMAT_R32_FLOAT) &&
                 l.coef.Create(c_.dev, lw, lh, DXGI_FORMAT_R32G32B32A32_FLOAT);
        ++levels_;
        if (std::min(lw, lh) <= 8) break;
    }
    if (ok && !parts_.buf) ok = parts_.Create(c_.dev, 16, kMaxParticles);
    if (ok) {
        for (Readbk& r : rb_) {
            D3D11_BUFFER_DESC bd = {}; bd.ByteWidth = 64; bd.Usage = D3D11_USAGE_STAGING; bd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            ok = ok && SUCCEEDED(c_.dev->CreateBuffer(&bd, nullptr, &r.s));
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
    if (fatal_) return false;
    const int ow = std::clamp(a.width, 64, 2560);
    const int oh = std::max(64, (int)((long long)a.height * ow / std::max(1, a.width)));
    if (ow != ow_ || oh != oh_) {
        if (!BuildDisplay(ow, oh)) { fatal_ = true; return false; }
    }
    const float aspect = (float)a.width / (float)std::max(1, a.height);
    const int W = kQualityWidth[std::clamp(quality_, 0, kQualityCount - 1)];
    const bool need = vel_.t[0].tex == nullptr || builtQuality_ != quality_ || std::fabs(aspect - gridAspect_) > 0.06f * gridAspect_;
    if (need) {
        const int H = std::max(64, (int)std::lround(W / aspect / 8.0f) * 8);
        if (!BuildGrid(W, H)) { fatal_ = true; return false; }
        builtQuality_ = quality_; gridAspect_ = aspect;
    }
    return true;
}

void WindTunnel::Run(Kernel k, const Bnd& b, int nx, int ny, int gx, int gy)
{
    Demos::Bind d;
    d.srv.assign(b.t, b.t + b.nt);
    d.uav.assign(b.u, b.u + b.nu);
    d.cb = { cbSim_.buf, cbDisp_.buf, lv_[curLevel_].cb.buf };
    d.samp = { Demos::LinearClamp(c_.dev), sY_ };
    Demos::Dispatch(c_.ctx, cs_[k], d, (UINT)nx, (UINT)ny, 1, (UINT)gx, (UINT)gy, 1);
}

void WindTunnel::UploadMask()
{
    maskDirty_ = false;
    avgFrames_ = 0;
    coefDirty_ = true;
    if (!maskTex_.tex || mask_.W != maskTex_.w || mask_.H != maskTex_.h) return;
    c_.ctx->UpdateSubresource(maskTex_.tex, 0, nullptr, mask_.m.data(), (UINT)mask_.W, 0);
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
SimCB WindTunnel::MakeSimCB(float dt) const
{
    SimCB c = {};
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
    return c;
}

DispCB WindTunnel::MakeDispCB(float dtFrame) const
{
    DispCB d = {};
    const float U = speed_ * (float)gw_;
    d.view = view_;
    d.partOverlay = overlay_ ? 1 : 0;
    d.partCount = pcount_;
    d.partColorMode = pcol_;
    d.expo = exps_[std::clamp(view_, 0, kViewCount - 1)];
    d.glow = glow_;
    d.trailDecay = std::exp(-dtFrame / (0.02f + ptrail_ * 1.8f));
    d.partGain = pgain_;
    d.bgR = bg_[0]; d.bgG = bg_[1]; d.bgB = bg_[2];
    d.rimGlow = rim_;
    d.cpRange = cpRange_;
    d.cpAvg = cpAverage_ ? 1 : 0;
    d.vortScale = 3.0f / std::max(1.0f, U);
    d.licLen = 22.0f;
    d.licWave = 5.0f;
    d.partLife = plife_;
    d.frameNo = (float)(frame_ & 0xFFFF);
    d.partSigma = 0.45f + 0.4f * psize_;
    d.partSeed = (float)(frame_ & 0xFFFF);
    return d;
}

// ------------------------------------------------------------------------------------------ pressure
// Make level l current: the constants of the pressure kernels describe it and the next coarser one.
void WindTunnel::SetLevel(int l, float smoothW)
{
    curLevel_ = l;
    Level& a = lv_[l];
    // wrapped with an odd row count, the first and last rows share a colour: over-relaxing them would blow up
    if (wrap_ && (a.h & 1)) smoothW = std::min(smoothW, 0.9f);
    if (a.omega == smoothW) return;   // the constants only change with the relaxation factor
    a.omega = smoothW;
    const auto outlet = [](int level) { const float h = (float)(1 << level); return h / (0.5f * h + 0.5f); };
    const Level& b = lv_[std::min(l + 1, levels_ - 1)];
    a.cb.Update(c_.ctx, MgCB{ a.w, a.h, b.w, b.h, smoothW, outlet(l), outlet(l + 1), 0.0f });
}

void WindTunnel::Smooth(int l, int sweeps)
{
    Level& a = lv_[l];
    ID3D11ShaderResourceView* rhs = l ? a.rhs.srv : div_.srv;
    ID3D11ShaderResourceView* coef = l ? a.coef.srv : coef_.srv;
    ID3D11UnorderedAccessView* p = l ? a.p.uav : prs_.uav;
    for (int i = 0; i < sweeps; ++i) {
        Run(kPressR, Bnd().T(6, rhs).T(12, coef).U(3, p), (a.w + 1) / 2, a.h);
        Run(kPressB, Bnd().T(6, rhs).T(12, coef).U(3, p), (a.w + 1) / 2, a.h);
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
            Run(kResidual, Bnd().T(5, l ? a.p.srv : prs_.srv).T(6, l ? a.rhs.srv : div_.srv).T(12, l ? a.coef.srv : coef_.srv).U(2, a.res.uav), a.w, a.h);
            Run(kRestrict, Bnd().T(6, a.res.srv).U(2, b.rhs.uav), b.w, b.h);
            b.p.Clear(c_.ctx);
        }
        SetLevel(last, kSmoothW);
        Smooth(last, wrap_ ? 80 : 30);   // the coarsest level: just solve it
        for (int l = last - 1; l >= 0; --l) {
            Level& a = lv_[l];
            Level& b = lv_[l + 1];
            SetLevel(l, kSmoothW);
            Run(kProlong, Bnd().T(5, b.p.srv).T(12, l ? a.coef.srv : coef_.srv).T(13, b.coef.srv).U(3, l ? a.p.uav : prs_.uav), a.w, a.h);
            Smooth(l, 2);
        }
    }
    SetLevel(0, kSmoothW);
}

// ------------------------------------------------------------------------------------------ simulation
void WindTunnel::ResetFlow()
{
    if (!vel_.t[0].tex || !cs_[kInitVel]) return;
    if (maskDirty_) UploadMask();
    cbSim_.Update(c_.ctx, MakeSimCB(lastDtSub_));
    cbDisp_.Update(c_.ctx, MakeDispCB(1.0f / 60.0f));
    for (int i = 0; i < 2; ++i) {
        Run(kInitVel, Bnd().T(4, maskTex_.srv).U(0, vel_.t[i].uav), gw_ + 1, gh_ + 1);
        Run(kInitDye, Bnd().T(4, maskTex_.srv).T(7, pal_.srv).U(1, dye_.t[i].uav), dw_, dh_);
        trail_.t[i].Clear(c_.ctx);
    }
    vel_.cur = dye_.cur = trail_.cur = 0;
    prs_.Clear(c_.ctx); div_.Clear(c_.ctx); curl_.Clear(c_.ctx);
    ref_.Clear(c_.ctx); cpAvg_.Clear(c_.ctx); avgFrames_ = 0;
    Run(kPartInit, Bnd().U(5, parts_.uav), pcount_, 1, 64, 1);
    warm_ = 360;
    simTime_ = 0;
}

void WindTunnel::Step(float dt, const Demos::FrameArgs&)
{
    cbSim_.Update(c_.ctx, MakeSimCB(dt));
    lastDtSub_ = dt;
    if (coefDirty_ || coefWrap_ != wrap_) {
        Run(kCoef, Bnd().T(4, maskTex_.srv).U(1, coef_.uav), gw_, gh_);
        for (int l = 0; l + 1 < levels_; ++l) {
            SetLevel(l, 1.0f);
            Run(kCoarsen, Bnd().T(12, l ? lv_[l].coef.srv : coef_.srv).U(1, lv_[l + 1].coef.uav), lv_[l + 1].w, lv_[l + 1].h);
        }
        curLevel_ = 0;
        coefDirty_ = false; coefWrap_ = wrap_;
    }
    // 1. advect velocity (semi-Lagrangian, optional MacCormack correction)
    if (sharpV_) {
        Run(kAdvVel, Bnd().T(0, vel_.Src().srv).T(4, maskTex_.srv).U(0, velTmp_.uav), gw_ + 1, gh_ + 1);
        Run(kMcVel, Bnd().T(0, vel_.Src().srv).T(1, velTmp_.srv).T(4, maskTex_.srv).U(0, vel_.Dst().uav), gw_ + 1, gh_ + 1);
    } else {
        Run(kAdvVel, Bnd().T(0, vel_.Src().srv).T(4, maskTex_.srv).U(0, vel_.Dst().uav), gw_ + 1, gh_ + 1);
    }
    vel_.Swap();
    // 2. vorticity confinement, viscosity, buoyancy, fan, inflow
    Run(kCurl, Bnd().T(0, vel_.Src().srv).T(4, maskTex_.srv).U(2, curl_.uav), gw_, gh_);
    Run(kForce, Bnd().T(0, vel_.Src().srv).T(2, dye_.Src().srv).T(4, maskTex_.srv).T(6, curl_.srv).U(0, vel_.Dst().uav), gw_ + 1, gh_ + 1);
    vel_.Swap();
    // 3. pressure projection (multigrid or red-black SOR, warm started from the previous step)
    Run(kDiv, Bnd().T(0, vel_.Src().srv).T(4, maskTex_.srv).U(2, div_.uav), gw_, gh_);
    SolvePressure();
    Run(kProj, Bnd().T(0, vel_.Src().srv).T(4, maskTex_.srv).T(5, prs_.srv).U(0, vel_.Dst().uav), gw_ + 1, gh_ + 1);
    vel_.Swap();
    // 4. advect dye / smoke
    if (sharp_) {
        Run(kAdvDye, Bnd().T(0, vel_.Src().srv).T(2, dye_.Src().srv).T(4, maskTex_.srv).T(7, pal_.srv).U(1, dyeTmp_.uav), dw_, dh_);
        Run(kMcDye, Bnd().T(0, vel_.Src().srv).T(2, dye_.Src().srv).T(3, dyeTmp_.srv).T(4, maskTex_.srv).T(7, pal_.srv).U(1, dye_.Dst().uav), dw_, dh_);
    } else {
        Run(kAdvDye, Bnd().T(0, vel_.Src().srv).T(2, dye_.Src().srv).T(4, maskTex_.srv).T(7, pal_.srv).U(1, dye_.Dst().uav), dw_, dh_);
    }
    dye_.Swap();
    simTime_ += dt;
}

void WindTunnel::StepParticles(float dtFrame)
{
    SimCB c = MakeSimCB(lastDtSub_);
    c.partDt = dtFrame;
    cbSim_.Update(c_.ctx, c);
    const UINT zero[4] = {};
    c_.ctx->ClearUnorderedAccessViewUint(accum_.uav, zero);
    Run(kPartStep, Bnd().T(0, vel_.Src().srv).T(4, maskTex_.srv).T(6, curl_.srv).U(5, parts_.uav).U(6, accum_.uav), pcount_, 1, 64, 1);
    Run(kTrail, Bnd().T(7, pal_.srv).T(8, trail_.Src().srv).T(9, accum_.srv).U(4, trail_.Dst().uav), ow_, oh_);
    trail_.Swap();
}

void WindTunnel::Display(const Demos::FrameArgs&)
{
    Run(kDisplay, Bnd().T(0, vel_.Src().srv).T(2, dye_.Src().srv).T(4, maskTex_.srv).T(5, prs_.srv).T(6, curl_.srv)
                      .T(7, pal_.srv).T(8, trail_.Src().srv).T(10, ref_.srv).T(11, cpAvg_.srv).U(4, out_.uav), ow_, oh_);
}

void WindTunnel::Readback()
{
    if (!stat_.uav) return;
    Run(kRowStats, Bnd().T(0, vel_.Src().srv).T(4, maskTex_.srv).T(5, prs_.srv).T(10, ref_.srv).U(7, rows_.uav), 1, gh_, 1, 1);
    Run(kSumStats, Bnd().T(0, vel_.Src().srv).T(4, maskTex_.srv).T(5, prs_.srv).T(10, ref_.srv).T(11, cpAvg_.srv).U(6, rows_.uav).U(7, stat_.uav), 1, 1, 1, 1);
    Readbk& r = rb_[rbIdx_];
    rbIdx_ = (rbIdx_ + 1) % 3;
    if (r.pending) {
        D3D11_MAPPED_SUBRESOURCE ms = {};
        if (c_.ctx->Map(r.s, 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &ms) == S_OK) {
            float f[16]; std::memcpy(f, ms.pData, sizeof f);
            c_.ctx->Unmap(r.s, 0);
            maxSpeedRel_ = f[0]; divRms_ = f[2]; divMax_ = f[3];
            cd_ = f[4]; cl_ = f[5]; noise_ = f[6]; backflow_ = f[7];
            probeSpeed_ = std::sqrt(f[8] * f[8] + f[9] * f[9]); probeCp_ = f[10]; probeCpAvg_ = f[11];
            // smoothed values for the readouts (the raw ones oscillate with every shed vortex)
            cdMean_ += (cd_ - cdMean_) * 0.01f; clMean_ += (cl_ - clMean_) * 0.01f;
            probeValid_ = true;
            r.pending = false;
            if (log_ && f[12] > 0)
                std::fprintf(log_, "%.4f,%.5f,%.5f,%.4e,%.4e,%.4e,%.5f,%.5f,%.3f\n", f[12], cd_, cl_, divRms_, divMax_, noise_, backflow_, f[13], timer_.Ms());
        }
    }
    if (!r.pending) {
        const D3D11_BOX sb = { 0, 0, 0, 64, 1, 1 };
        c_.ctx->CopySubresourceRegion(r.s, 0, 0, 0, 0, stat_.buf, 0, &sb);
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
    if (!EnsureResources(a)) return nullptr;
    ++frame_;
    if (palDirty_) { Demos::PaletteTexture(c_.dev, c_.ctx, pal_, palette_, reversed_); palDirty_ = false; }
    if (presetPending_) { presetPending_ = false; SetPreset(preset_); }
    ProcessArgs();
    HandleInput(a);
    DrawOverlay(a);
    if (maskDirty_) UploadMask();
    if (resetPending_) { resetPending_ = false; ResetFlow(); }

    timer_.Begin(c_.ctx);
    const float dtF = std::clamp(a.dt, 1.0f / 240.0f, 1.0f / 30.0f);
    frameDtEma_ = frameDtEma_ * 0.95 + dtF * 0.05;
    if (!a.paused) {
        const int subs = std::clamp(subs_, 1, 8);
        const float dtSub = dtF * std::max(0.05f, tscale_) / (float)subs;
        const int extra = std::min(warm_, 12);
        warm_ -= extra;
        for (int i = 0; i < subs + extra; ++i) Step(dtSub, a);
        Run(kRef, Bnd().T(4, maskTex_.srv).T(5, prs_.srv).U(2, ref_.uav), 1, 1, 1, 1);
        if (warm_ > 0) avgFrames_ = 0;
        else {
            SimCB cb = MakeSimCB(dtSub);
            ++avgFrames_;   // a true mean at first, then an exponential one over cpTau_ seconds
            cb.avgAlpha = std::max(1.0f / (float)avgFrames_, dtSub * (float)subs / std::max(0.1f, cpTau_));
            cbSim_.Update(c_.ctx, cb);
            Run(kAvgCp, Bnd().T(4, maskTex_.srv).T(5, prs_.srv).T(10, ref_.srv).U(2, cpAvg_.uav), gw_, gh_);
        }
        const float ips = (float)((solver_ == kMultigrid ? cycles_ : iters_) * subs) / dtF;
        itersPerSec_ = itersPerSec_ <= 0 ? ips : itersPerSec_ * 0.95f + ips * 0.05f;
        if (pcount_ > 0 && (view_ == kVParts || overlay_)) StepParticles(dtSub * (float)subs);
    }
    cbSim_.Update(c_.ctx, MakeSimCB(lastDtSub_));
    cbDisp_.Update(c_.ctx, MakeDispCB(dtF));
    Display(a);
    Readback();
    timer_.End(c_.ctx);
    return out_.srv;
}

} // namespace wt

using WindTunnelDemo = wt::WindTunnel;
REGISTER_DEMO(1, "windtunnel", WindTunnelDemo);
