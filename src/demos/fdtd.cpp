// EM Wave Lab (FDTD): 2D TMz Maxwell's Equations Yee-Grid Finite-Difference Time-Domain solver.
// Simulates Ez, Hx, Hy with spatially varying permittivity eps_r(x, y), PEC metal masks, and
// impedance-matched polynomial PML absorbing boundaries on D3D11 Compute and three multi-threaded
// CPU SIMD tiers (Scalar, AVX2 + FMA, AVX-512F).
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <windows.h>

#include "demo.h"
#include "demo_gpu.h"
#include "demo_ui.h"
#include "fdtd.h"
#include "../glass_ui.h"
#include "../thread_pool.h"

namespace {

double NowMs()
{
    static LARGE_INTEGER freq = [] { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f; }();
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1000.0 / (double)freq.QuadPart;
}

enum Engine { kGpu = 0, kAvx512 = 1, kAvx2 = 2, kScalar = 3 };
const char* kEngineShort[4] = { "GPU", "AVX-512", "AVX2", "Scalar" };
const char* kEngineLong[4]  = {
    "D3D11 Compute",
    "CPU AVX-512F + FMA (16 cells/ZMM)",
    "CPU AVX2 + FMA (8 cells/YMM)",
    "CPU Scalar (1 cell)"
};

enum ToolId { kToolSource = 0, kToolGlass = 1, kToolMetal = 2, kToolErase = 3 };
const char* kToolGlyphs[4] = { "Src", "Glas", "Metl", "Eras" };
const char* kToolTips[4] = {
    "Source: left-drag to inject an oscillating electromagnetic wave at the cursor.",
    "Glass: left-drag to paint dielectric glass (n = 2.0, eps_r = 4.0) that slows and refracts waves.",
    "Metal: left-drag to paint PEC metallic mirrors (Ez = 0) that reflect waves.",
    "Erase: left-drag to restore vacuum (n = 1.0)."
};

enum SourceMode { kSrcCW = 0, kSrcPulse = 1, kSrcPhased = 2 };
const char* kSrcModeLabels[3] = { "CW", "Pulse", "Phased" };

enum ViewMode { kViewField = 0, kViewEnergy = 1, kViewIndex = 2 };
const char* kViewLabels[3] = { "Ez Field", "|E|^2 Energy", "Index n" };

struct GridOption { int w, h; const char* label; };
constexpr int kGridCount = 3;
const GridOption kGrids[kGridCount] = {
    { 512,  288, "512x288" },
    { 768,  432, "768x432" },
    { 1024, 576, "1024x576" },
};

struct PresetDef {
    const char* name;
    const char* tip;
};

constexpr int kPresetCount = 5;
const PresetDef kPresets[kPresetCount] = {
    { "Convex Lens",
      "A collimated wave focuses sharply through a curved biconvex dielectric glass lens." },
    { "Double Slit",
      "Young's double-slit diffraction in a PEC metal barrier reveals constructive and destructive fringes." },
    { "Photonic Crystal",
      "A periodic lattice of high-index silicon rods (n = 3.4) guides light around a sharp 90-degree bend." },
    { "Parabolic Dish",
      "A metallic parabolic reflector concentrates an incoming RF beam tightly onto its focal point." },
    { "Waveguide Splitter",
      "A dielectric Y-branch optical waveguide confines and splits a guided mode into two parallel beams." },
};

struct Float4 { float x, y, z, w; };

struct SimCB {
    uint32_t gridW;
    uint32_t gridH;
    uint32_t outW;
    uint32_t outH;

    uint32_t preset;
    uint32_t srcMode;
    uint32_t viewMode;
    uint32_t updateEnergy;

    float simTime;
    float omega;
    float srcAmp;
    float beamSin;

    float srcX;
    float srcY;
    float srcHalfH;
    float srcRadius;

    uint32_t userSrcActive;
    float userSrcX;
    float userSrcY;
    float userSrcR;

    float userSrcVal;
    float exposure;
    float matOpacity;
    float showPml;

    float tankX0;
    float tankY0;
    float tankX1;
    float tankY1;

    float cursorGx;
    float cursorGy;
    float cursorRadiusG;
    float cursorActive;

    float cursorR;
    float cursorG;
    float cursorB;
    float pmlWidth;
};

// ---------------------------------------------------------------------------------------------------
// HLSL Compute Shaders (exact 2D TMz Yee-grid mirror of fdtd.h + HDR wavefront & intensity render)
// ---------------------------------------------------------------------------------------------------
const char* kHlsl = R"(
cbuffer P : register(b0) {
    uint gridW;
    uint gridH;
    uint outW;
    uint outH;

    uint preset;
    uint srcMode;
    uint viewMode;
    uint updateEnergy;

    float simTime;
    float omega;
    float srcAmp;
    float beamSin;

    float srcX;
    float srcY;
    float srcHalfH;
    float srcRadius;

    uint userSrcActive;
    float userSrcX;
    float userSrcY;
    float userSrcR;

    float userSrcVal;
    float exposure;
    float matOpacity;
    float showPml;

    float tankX0;
    float tankY0;
    float tankX1;
    float tankY1;

    float cursorGx;
    float cursorGy;
    float cursorRadiusG;
    float cursorActive;

    float cursorR;
    float cursorG;
    float cursorB;
    float pmlWidth;
};

StructuredBuffer<float>  srEz  : register(t0);
StructuredBuffer<float>  srHx  : register(t1);
StructuredBuffer<float>  srHy  : register(t2);
StructuredBuffer<float4> srMat : register(t3); // (Ca, Cb, Da, Db)
StructuredBuffer<float4> srVis : register(t4); // (eps_r, pec, pml, E2)

RWStructuredBuffer<float>  rwEz  : register(u0);
RWStructuredBuffer<float>  rwHx  : register(u1);
RWStructuredBuffer<float>  rwHy  : register(u2);
RWStructuredBuffer<float4> rwVis : register(u3);
RWTexture2D<float4>        rwOut : register(u4);

[numthreads(32, 8, 1)]
void CSUpdateH(uint3 id : SV_DispatchThreadID)
{
    uint x = id.x, y = id.y;
    if (x >= gridW - 1u || y >= gridH - 1u) return;
    uint idx = y * gridW + x;
    float ezC = srEz[idx];
    float ezR = srEz[idx + 1u];
    float ezD = srEz[idx + gridW];
    float2 dab = srMat[idx].zw;
    rwHx[idx] = dab.x * rwHx[idx] - dab.y * (ezD - ezC);
    rwHy[idx] = dab.x * rwHy[idx] + dab.y * (ezR - ezC);
}

float EvalPresetSource(uint x, uint y)
{
    float dx = (float)x - srcX;
    float dy = (float)y - srcY;
    bool localized = (preset == 2u || preset == 4u);

    if (localized) {
        float r = max(srcRadius, 1.5);
        float d2 = dx * dx + dy * dy;
        if (d2 > r * r * 6.25) return 0.0;
        float env = exp(-d2 / (r * r));
        return srcAmp * env;
    } else {
        if (abs(dx) > 2.5) return 0.0;
        float h = max(srcHalfH, 4.0);
        if (abs(dy) > h * 1.45) return 0.0;
        float u = dy / h;
        float envX = exp(-(dx * dx) / 1.5);
        float envY = exp(-(u * u * u * u));
        float phaseShift = (srcMode == 2u) ? (omega * dy * beamSin) : 0.0;
        if (phaseShift != 0.0) {
            // Shift sinusoidal carrier smoothly for phased-array beam steering
            float env = envX * envY;
            float baseT = simTime;
            float ramp = saturate(baseT / 14.0);
            return srcAmp * 0.22 * ramp * sin(omega * baseT - phaseShift) * env;
        }
        return srcAmp * 0.22 * envX * envY;
    }
}

[numthreads(32, 8, 1)]
void CSUpdateE(uint3 id : SV_DispatchThreadID)
{
    uint x = id.x, y = id.y;
    if (x == 0u || y == 0u || x >= gridW - 1u || y >= gridH - 1u) return;
    uint idx = y * gridW + x;
    float4 m = srMat[idx];
    float curlH = (srHy[idx] - srHy[idx - 1u]) - (srHx[idx] - srHx[idx - gridW]);
    float ez = m.x * rwEz[idx] + m.y * curlH;

    if (m.y > 0.0) {
        float src = 0.0;
        bool isPhasedLine = (srcMode == 2u && preset != 2u && preset != 4u);
        if (isPhasedLine) {
            src += EvalPresetSource(x, y);
        } else {
            float weight = EvalPresetSource(x, y);
            if (weight != 0.0) {
                float carrier = 0.0;
                if (srcMode == 1u) {
                    float period = 110.0;
                    float tp = fmod(simTime, period);
                    float t0 = 26.0;
                    float tau = 11.0;
                    float dt = (tp - t0) / tau;
                    carrier = exp(-0.5 * dt * dt) * sin(omega * tp);
                } else {
                    float ramp = saturate(simTime / 14.0);
                    carrier = ramp * sin(omega * simTime);
                }
                float gain = (preset == 2u) ? 0.22f : ((preset == 4u) ? 0.34f : 1.0f);
                src += weight * carrier * gain;
            }
        }

        if (userSrcActive != 0u) {
            float dx = (float)x - userSrcX;
            float dy = (float)y - userSrcY;
            float d2 = dx * dx + dy * dy;
            float r = max(userSrcR * 0.45, 2.0);
            if (d2 < r * r * 6.0) {
                src += userSrcVal * exp(-d2 / (r * r));
            }
        }
        ez += src;
    }

    rwEz[idx] = ez;
    if (updateEnergy != 0u) {
        float4 vis = rwVis[idx];
        vis.w = lerp(vis.w, ez * ez, 0.08);
        rwVis[idx] = vis;
    }
}

float SampleEz(float gx, float gy)
{
    float cx = clamp(gx, 0.0, (float)gridW - 1.001);
    float cy = clamp(gy, 0.0, (float)gridH - 1.001);
    int x0 = (int)floor(cx);
    int y0 = (int)floor(cy);
    int x1 = min(x0 + 1, (int)gridW - 1);
    int y1 = min(y0 + 1, (int)gridH - 1);
    float fx = cx - (float)x0;
    float fy = cy - (float)y0;
    float a = srEz[(uint)y0 * gridW + (uint)x0];
    float b = srEz[(uint)y0 * gridW + (uint)x1];
    float c = srEz[(uint)y1 * gridW + (uint)x0];
    float d = srEz[(uint)y1 * gridW + (uint)x1];
    return lerp(lerp(a, b, fx), lerp(c, d, fx), fy);
}

float4 SampleVis(float gx, float gy)
{
    float cx = clamp(gx, 0.0, (float)gridW - 1.001);
    float cy = clamp(gy, 0.0, (float)gridH - 1.001);
    int x0 = (int)floor(cx);
    int y0 = (int)floor(cy);
    int x1 = min(x0 + 1, (int)gridW - 1);
    int y1 = min(y0 + 1, (int)gridH - 1);
    float fx = cx - (float)x0;
    float fy = cy - (float)y0;
    float4 a = srVis[(uint)y0 * gridW + (uint)x0];
    float4 b = srVis[(uint)y0 * gridW + (uint)x1];
    float4 c = srVis[(uint)y1 * gridW + (uint)x0];
    float4 d = srVis[(uint)y1 * gridW + (uint)x1];
    return lerp(lerp(a, b, fx), lerp(c, d, fx), fy);
}

float3 EnergyColormap(float x)
{
    // Deep navy -> electric cyan -> warm gold -> bright white
    float t = saturate(x);
    float3 c0 = float3(0.015, 0.022, 0.048);
    float3 c1 = float3(0.030, 0.240, 0.620);
    float3 c2 = float3(0.050, 0.780, 0.940);
    float3 c3 = float3(1.000, 0.680, 0.140);
    float3 c4 = float3(1.000, 0.970, 0.880);
    if (t < 0.25) return lerp(c0, c1, t * 4.0);
    if (t < 0.52) return lerp(c1, c2, (t - 0.25) / 0.27);
    if (t < 0.80) return lerp(c2, c3, (t - 0.52) / 0.28);
    return lerp(c3, c4, (t - 0.80) / 0.20);
}

float3 ACES(float3 x)
{
    x = max(x, 0.0);
    return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}

[numthreads(8, 8, 1)]
void CSRender(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= outW || id.y >= outH) return;
    float2 fc = float2((float)id.x + 0.5, (float)id.y + 0.5);
    float2 uvWin = fc / float2((float)outW, (float)outH);
    float2 q = uvWin - 0.5;
    float3 col = float3(0.012, 0.016, 0.030) * (1.0 - 0.45 * dot(q, q));

    bool inTank = fc.x >= tankX0 && fc.x <= tankX1 && fc.y >= tankY0 && fc.y <= tankY1;
    if (inTank) {
        float2 gx = (fc - float2(tankX0, tankY0)) / float2(max(tankX1 - tankX0, 1.0), max(tankY1 - tankY0, 1.0))
                  * float2((float)gridW, (float)gridH);

        float ez  = SampleEz(gx.x, gx.y);
        float4 vis = SampleVis(gx.x, gx.y);
        float eps = vis.x;
        float pec = vis.y;
        float pml = vis.z;
        float e2  = vis.w;

        // Material gradients for crisp glass / metal outlines
        float4 vL = SampleVis(gx.x - 1.0, gx.y);
        float4 vR = SampleVis(gx.x + 1.0, gx.y);
        float4 vU = SampleVis(gx.x, gx.y - 1.0);
        float4 vD = SampleVis(gx.x, gx.y + 1.0);
        float glassEdge = saturate(length(float2(vR.x - vL.x, vD.x - vU.x)) * 0.45);
        float metalEdge = saturate(length(float2(vR.y - vL.y, vD.y - vU.y)) * 1.15);

        float nVal = sqrt(max(eps, 1.0));
        float glassAmt = saturate((nVal - 1.02) / 1.8) * matOpacity;

        if (viewMode == 1u) {
            // Time-averaged electromagnetic intensity |E|^2
            float intensity = sqrt(max(e2, 0.0)) * exposure * 1.35;
            float compressed = intensity / (1.0 + 0.42 * intensity);
            col = EnergyColormap(compressed);
            col = lerp(col, col + float3(0.06, 0.14, 0.24), glassAmt * 0.35);
            col += float3(0.32, 0.72, 0.96) * glassEdge * 0.55 * matOpacity;
        } else {
            // Signed Ez wave field (plus optional index overlay in viewMode == 2)
            float3 bg = float3(0.017, 0.023, 0.042);
            if (viewMode == 2u) {
                float3 idxCol = lerp(float3(0.02, 0.08, 0.14), float3(0.06, 0.34, 0.30), saturate((nVal - 1.0) * 0.55));
                if (nVal > 2.3) idxCol = lerp(idxCol, float3(0.35, 0.28, 0.06), saturate((nVal - 2.3) * 0.8));
                bg = lerp(bg, idxCol, saturate((nVal - 1.01) * 1.6) * matOpacity);
            } else {
                bg = lerp(bg, float3(0.045, 0.105, 0.195), glassAmt * 0.70);
            }

            float amp = ez * exposure * 1.45;
            float pos = max(amp, 0.0);
            float neg = max(-amp, 0.0);
            float pTone = pos / (1.0 + 0.38 * pos);
            float nTone = neg / (1.0 + 0.38 * neg);

            float3 cyanWave  = lerp(float3(0.03, 0.68, 1.00), float3(0.76, 0.97, 1.00), saturate(pTone * 0.85));
            float3 amberWave = lerp(float3(1.00, 0.48, 0.06), float3(1.00, 0.89, 0.56), saturate(nTone * 0.85));

            col = bg + cyanWave * (pTone * 1.15) + amberWave * (nTone * 1.15);
            if (viewMode == 2u) {
                float zeroLine = exp(-abs(amp) * 6.5) * saturate(abs(amp) * 2.5);
                col += float3(0.10, 0.18, 0.28) * zeroLine;
            }
            col += float3(0.36, 0.80, 1.00) * glassEdge * 0.60 * matOpacity;
        }

        // PEC metal body + crisp specular rim
        if (pec > 0.02) {
            float3 metalBody = float3(0.13, 0.16, 0.21);
            col = lerp(col, metalBody, saturate(pec) * 0.92);
        }
        col += float3(0.78, 0.86, 0.96) * metalEdge * 0.65 * matOpacity;

        // Subtle PML sponge border tint and inner boundary line
        if (showPml > 0.5) {
            col *= (1.0 - 0.32 * pml);
            float dxP = min(abs(gx.x - pmlWidth), abs(gx.x - ((float)gridW - pmlWidth)));
            float dyP = min(abs(gx.y - pmlWidth), abs(gx.y - ((float)gridH - pmlWidth)));
            bool inPmlBox = (gx.x >= pmlWidth - 1.0 && gx.x <= (float)gridW - pmlWidth + 1.0) &&
                            (gx.y >= pmlWidth - 1.0 && gx.y <= (float)gridH - pmlWidth + 1.0);
            if (inPmlBox) {
                float dPml = min(dxP, dyP) * ((tankX1 - tankX0) / (float)gridW);
                float pmlLine = 1.0 - smoothstep(0.4, 1.4, dPml);
                float dash = step(0.45, frac((gx.x + gx.y) * 0.09));
                col = lerp(col, float3(0.38, 0.34, 0.65), pmlLine * dash * 0.38);
            }
        }

        // Interactive cursor brush ring
        if (cursorActive > 0.5) {
            float distPx = abs(length(gx - float2(cursorGx, cursorGy)) - cursorRadiusG)
                         * ((tankX1 - tankX0) / (float)gridW);
            float ring = 1.0 - smoothstep(0.6, 1.8, distPx);
            col = lerp(col, float3(cursorR, cursorG, cursorB), ring * 0.82);
        }
    }

    // Crisp lab frame border
    float dL = abs(fc.x - tankX0), dR = abs(fc.x - tankX1);
    float dT = abs(fc.y - tankY0), dB = abs(fc.y - tankY1);
    float dxB = (fc.y >= tankY0 - 1.5 && fc.y <= tankY1 + 1.5) ? min(dL, dR) : 1e6;
    float dyB = (fc.x >= tankX0 - 1.5 && fc.x <= tankX1 + 1.5) ? min(dT, dB) : 1e6;
    float dBorder = min(dxB, dyB);
    float borderAlpha = 1.0 - smoothstep(0.7, 2.2, dBorder);
    col = lerp(col, float3(0.32, 0.62, 0.88), borderAlpha * 0.55);

    col = ACES(col);
    col = pow(col, 1.0 / 2.2);
    rwOut[id.xy] = float4(col, 1.0);
}
)";

// ---------------------------------------------------------------------------------------------------
// FdtdDemo Implementation
// ---------------------------------------------------------------------------------------------------
class FdtdDemo : public Demos::Demo {
public:
    const Demos::Info& GetInfo() const override
    {
        static const Demos::Info i{
            "fdtd", "EM Wave Lab (FDTD)", "EM",
            "2D TMz Maxwell's Equations Yee-grid FDTD: refraction, diffraction, photonic crystal waveguides, and parabolic RF focusing on D3D11 Compute and CPU SIMD.",
            Glass::kYellow
        };
        return i;
    }

    void Init(const Demos::Context& c) override
    {
        c_ = c;
        avail_[kGpu]    = true;
        avail_[kAvx512] = c.cpu && c.cpu->osAvx512 && c.cpu->avx512f;
        avail_[kAvx2]   = c.cpu && c.cpu->osAvx && c.cpu->avx2 && c.cpu->fma;
        avail_[kScalar] = true;

        if (!simCb_.Create(c.dev) || !timer_.Create(c.dev)) {
            gpuFailed_ = true;
            return;
        }
        if (!AllocateGridResources(kGrids[gridOpt_].w, kGrids[gridOpt_].h)) {
            gpuFailed_ = true;
            return;
        }
        shaders_.Start(c.dev, kHlsl, "fdtd.hlsl", {
            { "CSUpdateH", &csUpdateH_ },
            { "CSUpdateE", &csUpdateE_ },
            { "CSRender",  &csRender_  },
        });
        needSeed_ = true;
    }

    void Shutdown() override
    {
        shaders_.Join();
        Demos::SafeRelease(csUpdateH_);
        Demos::SafeRelease(csUpdateE_);
        Demos::SafeRelease(csRender_);

        ReleaseSimBuffers();
        out_.Release();
        simCb_.Release();
        timer_.Release();
    }

    bool Ready() const override { return !gpuFailed_ && shaders_.Ready(); }
    const char* Status() const override
    {
        if (gpuFailed_) return "EM Wave Lab: D3D11 resource creation failed";
        if (shaders_.Failed()) {
            static std::string err;
            err = "EM Wave Lab: shader compile failed - " + shaders_.Error().substr(0, 200);
            return err.c_str();
        }
        return "Compiling Maxwell FDTD shaders...";
    }

    ID3D11ShaderResourceView* Frame(const Demos::FrameArgs& a) override
    {
        if (!Ready()) return nullptr;

        const int rw = std::clamp(a.width, 64, 2560);
        const int rh = std::max(64, (int)((long long)a.height * rw / std::max(1, a.width)));
        if (rw != curW_ || rh != curH_) {
            out_.Release();
            if (!out_.Create(c_.dev, rw, rh, DXGI_FORMAT_R8G8B8A8_UNORM)) {
                gpuFailed_ = true;
                return nullptr;
            }
            curW_ = rw;
            curH_ = rh;
        }

        const GridOption& go = kGrids[gridOpt_];
        if (go.w != W_ || go.h != H_) {
            if (!AllocateGridResources(go.w, go.h)) {
                gpuFailed_ = true;
                return nullptr;
            }
            needSeed_ = true;
        }

        if (wantEngine_ != engine_) SwitchEngine(wantEngine_);
        if (needSeed_) {
            SeedPreset(preset_);
            needSeed_ = false;
        }

        ComputeTankRect(a, rw, rh);
        HandleInput(a, rw, rh);

        if (a.paused && !a.refresh && hasFrame_) {
            return out_.srv;
        }

        if (!a.paused) {
            subAcc_ += std::min(a.dt, 0.05f) * 60.0f * (float)substeps_;
            const int nSub = std::clamp((int)subAcc_, 1, 24);
            subAcc_ = std::max(0.0f, subAcc_ - (float)nSub);
            if (engine_ == kGpu) {
                StepGpu(nSub);
            } else {
                StepCpu(nSub);
            }
        }

        RenderFrame();
        hasFrame_ = true;
        return out_.srv;
    }

    void Ui(Demos::Pane pane) override
    {
        const float full = ImGui::GetContentRegionAvail().x;
        if (pane == Glass::kQuick) {
            ImGui::SetNextItemWidth(full * 0.68f);
            if (ImGui::BeginCombo("Preset", kPresets[preset_].name)) {
                for (int i = 0; i < kPresetCount; ++i) {
                    if (ImGui::Selectable(kPresets[i].name, preset_ == i)) {
                        preset_ = i;
                        needSeed_ = true;
                    }
                    Glass::Tip(kPresets[i].tip);
                }
                ImGui::EndCombo();
            }
            Glass::Tip("Select an optical or RF electromagnetic wave scenario.");

            Demos::ToolPalette("fdtdtool", &tool_, kToolGlyphs, kToolTips, 4, 4);
            Glass::SliderFloat("Brush radius", &brushRadius_, 3.0f, 32.0f, "%.1f cells");
            Glass::Tip("Radius of the Source, Glass, Metal, or Erase brush (also wheel-adjustable).");

            Glass::SliderFloat("Frequency", &freq_, 0.40f, 2.20f, "%.2fx");
            Glass::Tip("Relative source oscillation frequency (higher = shorter wavelength).");

            const char* qViews[2] = { "Ez Field", "|E|^2 Energy" };
            int qv = std::clamp(viewMode_, 0, 1);
            if (Glass::Segmented("qview", &qv, qViews, 2, full, "Switch between signed electric field Ez and time-averaged energy |E|^2.")) {
                viewMode_ = qv;
            }

            if (Glass::Button("Reset wave lab", false, full)) Reset();
            Glass::Tip("Clear all fields and restore the active preset geometry.");
        } else if (pane == Glass::kMain) {
            if (Glass::Section("PRESETS", true)) {
                const float gap = ImGui::GetStyle().ItemSpacing.x;
                const float bw = (full - gap) * 0.5f;
                for (int i = 0; i < kPresetCount; ++i) {
                    if (i % 2) ImGui::SameLine(0, gap);
                    ImGui::PushID(i);
                    const float w = (i == kPresetCount - 1 && (kPresetCount % 2)) ? full : bw;
                    if (Glass::Button(kPresets[i].name, preset_ == i, w)) {
                        preset_ = i;
                        needSeed_ = true;
                    }
                    Glass::Tip(kPresets[i].tip);
                    ImGui::PopID();
                }
            }
            if (Glass::Section("WAVE SOURCE", true)) {
                Glass::Segmented("srcmode", &srcMode_, kSrcModeLabels, 3, full,
                                 "CW: continuous sinusoidal wave. Pulse: Gaussian wavepacket. Phased: steerable phased-array beam.");
                Glass::SliderFloat("Frequency", &freq_, 0.40f, 2.20f, "%.2fx");
                Glass::Tip("Source carrier frequency multiplier.");
                Glass::SliderFloat("Amplitude", &srcAmp_, 0.30f, 3.00f, "%.2f");
                Glass::Tip("Electric field source drive strength.");
                if (srcMode_ == kSrcPhased) {
                    Glass::SliderFloat("Beam angle", &beamDeg_, -35.0f, 35.0f, "%.1f deg");
                    Glass::Tip("Phased-array steering angle for plane-wave presets.");
                }
            }
            if (Glass::Section("SIMULATION", true)) {
                Glass::SliderInt("Substeps / frame", &substeps_, 4, 24, "%d");
                Glass::Tip("Leapfrog Yee-grid UpdateH -> UpdateE steps per frame (dt = 0.5 cells/c).");
                if (Glass::SliderFloat("Glass index n", &glassN_, 1.25f, 3.20f, "%.2f")) {
                    if (preset_ == 0 || preset_ == 4) needSeed_ = true;
                }
                Glass::Tip("Refractive index n of dielectric glass in Convex Lens & Waveguide Splitter (eps_r = n^2).");
                if (Glass::More(2)) {
                    if (Glass::ToggleRow("PML absorbing edges", &pmlEnabled_, true,
                                         "Impedance-matched polynomial sponge along all 4 boundaries prevents reflections.")) {
                        RebuildMaterialCoeffs();
                    }
                    if (Glass::Button("Clear fields only", false, full)) {
                        ClearFields();
                    }
                    Glass::Tip("Zero Ez, Hx, Hy while keeping painted Glass and Metal structures.");
                }
            }
        } else if (pane == Glass::kLook) {
            if (Glass::Section("VISUALIZATION", true)) {
                Glass::Segmented("viewmode", &viewMode_, kViewLabels, 3, full,
                                 "Ez Field: cyan/amber signed amplitude. |E|^2 Energy: time-averaged intensity. Index n: dielectric map + contours.");
                Glass::SliderFloat("Exposure", &exposure_, 0.40f, 4.00f, "%.2fx");
                Glass::Tip("Wave amplitude / intensity gain before ACES tonemapping.");
                Glass::SliderFloat("Material overlay", &matOpacity_, 0.0f, 1.5f, "%.2fx");
                Glass::Tip("Opacity of dielectric glass tint and metallic outlines.");
                if (Glass::More(1)) {
                    Glass::ToggleRow("Show PML border", &showPml_, true,
                                     "Draw a subtle dashed boundary indicating the absorbing PML region.");
                }
            }
        } else if (pane == Glass::kEngine) {
            if (Glass::Section("COMPUTE ENGINE", true)) {
                DrawEngineSelector(full);
                const char* gLabels[3] = { kGrids[0].label, kGrids[1].label, kGrids[2].label };
                Glass::Segmented("fdtdgrid", &gridOpt_, gLabels, 3, full,
                                 "Yee-grid resolution (16:9). Larger grids showcase memory-bandwidth scaling.");

                Demos::Readout("Active", "%s", kEngineLong[engine_]);
                const int thr = ActiveThreads();
                Demos::Readout("Execution", "%s",
                               engine_ == kGpu ? "GPU Compute"
                                               : (std::to_string(thr) + (thr == 1 ? " CPU thread" : " CPU threads")).c_str());
                const double stepMs = lastSubMs_ * (double)substeps_;
                const double gcells = stepMs > 0.0001 ? ((double)W_ * (double)H_ * (double)substeps_) / (stepMs * 1e6) : 0.0;
                Demos::Readout("Batch", "%.3f ms  (%.2f Gcells/s)", stepMs, gcells);
                Glass::Tip("Measured compute time for one frame batch of Yee-grid substeps and effective bandwidth.");
                if (Glass::More(1)) {
                    Glass::ToggleRow("Single thread (CPU)", &singleThread_, true,
                                     "Run CPU Scalar / AVX2 / AVX-512 on one thread to isolate pure SIMD lane speedup.");
                }
            }
        }
    }

    void Settings(Demos::SettingsIO& io) override
    {
        io.Int("preset", preset_);
        io.Int("engine", wantEngine_);
        io.Int("grid", gridOpt_);
        io.Int("tool", tool_);
        io.Int("srcMode", srcMode_);
        io.Int("viewMode", viewMode_);
        io.Int("substeps", substeps_);
        io.Float("freq", freq_);
        io.Float("amp", srcAmp_);
        io.Float("beamDeg", beamDeg_);
        io.Float("glassN", glassN_);
        io.Float("brush", brushRadius_);
        io.Float("exposure", exposure_);
        io.Float("matOp", matOpacity_);
        io.Bool("pmlOn", pmlEnabled_);
        io.Bool("showPml", showPml_);
        io.Bool("single", singleThread_);
        if (io.Loading()) {
            preset_ = std::clamp(preset_, 0, kPresetCount - 1);
            wantEngine_ = std::clamp(wantEngine_, 0, 3);
            if (!avail_[wantEngine_]) wantEngine_ = kGpu;
            gridOpt_ = std::clamp(gridOpt_, 0, kGridCount - 1);
            tool_ = std::clamp(tool_, 0, 3);
            srcMode_ = std::clamp(srcMode_, 0, 2);
            viewMode_ = std::clamp(viewMode_, 0, 2);
            substeps_ = std::clamp(substeps_, 4, 24);
            freq_ = std::clamp(freq_, 0.40f, 2.20f);
            srcAmp_ = std::clamp(srcAmp_, 0.30f, 3.00f);
            beamDeg_ = std::clamp(beamDeg_, -35.0f, 35.0f);
            glassN_ = std::clamp(glassN_, 1.25f, 3.20f);
            brushRadius_ = std::clamp(brushRadius_, 3.0f, 32.0f);
            exposure_ = std::clamp(exposure_, 0.40f, 4.00f);
            matOpacity_ = std::clamp(matOpacity_, 0.0f, 1.50f);
        }
    }

    void GetStats(Demos::Stats& s) const override
    {
        const double stepMs = lastSubMs_ * (double)substeps_;
        const double gcells = stepMs > 0.0001 ? ((double)W_ * (double)H_ * (double)substeps_) / (stepMs * 1e6) : 0.0;

        char b0[48], b1[48], b2[48];
        std::snprintf(b0, sizeof b0, "%.2f", gcells);
        std::snprintf(b1, sizeof b1, "%.3f", stepMs);
        std::snprintf(b2, sizeof b2, "%dx%d", W_, H_);

        s.cards[0] = { "THROUGHPUT", b0, "Gcells/s", "Yee-grid cell updates per second (W * H * substeps / ms)." };
        s.cards[1] = { "STEP TIME",  b1, "ms",       "Compute time per frame batch of FDTD leapfrog substeps." };
        s.cards[2] = { "GRID",       b2, "",         "2D TMz Yee-grid cell dimensions." };
        s.cards[3] = { "ENGINE",     kEngineShort[engine_], "", "Active compute backend (D3D11 GPU, AVX-512, AVX2, or Scalar)." };
        s.history = (float)gcells;

        char cap[96];
        std::snprintf(cap, sizeof cap, "%s  \xC2\xB7  %d substeps  \xC2\xB7  f = %.2fx",
                      kPresets[preset_].name, substeps_, freq_);
        s.capsule = cap;

        if (engine_ == kGpu) {
            std::snprintf(cap, sizeof cap, "EM Wave Lab (FDTD)  \xC2\xB7  D3D11 compute  \xC2\xB7  %dx%d", W_, H_);
            s.subtitle = cap;
        } else {
            const int thr = ActiveThreads();
            s.subtitle = std::string("EM Wave Lab (FDTD)  \xC2\xB7  CPU ") + kEngineShort[engine_] +
                         " (" + std::to_string(thr) + (thr == 1 ? " thread)  \xC2\xB7  " : " threads)  \xC2\xB7  ") +
                         std::to_string(W_) + "x" + std::to_string(H_);
        }
    }

    void Reset() override { needSeed_ = true; }

    void Arg(const std::string& kv) override
    {
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) return;
        std::string k = kv.substr(0, eq);
        const std::string v = kv.substr(eq + 1);
        for (char& ch : k) ch = (char)std::tolower((unsigned char)ch);
        std::string lv = v;
        for (char& ch : lv) ch = (char)std::tolower((unsigned char)ch);

        if (k == "preset") {
            const int p = std::atoi(v.c_str());
            if (!v.empty() && std::isdigit((unsigned char)v[0]) && p >= 0 && p < kPresetCount) {
                preset_ = p;
                needSeed_ = true;
            } else {
                for (int i = 0; i < kPresetCount; ++i) {
                    std::string pn = kPresets[i].name;
                    for (char& ch : pn) ch = (char)std::tolower((unsigned char)ch);
                    if (pn.find(lv) != std::string::npos) { preset_ = i; needSeed_ = true; break; }
                }
            }
        } else if (k == "engine") {
            int e = -1;
            if (lv == "gpu") e = kGpu;
            else if (lv == "scalar") e = kScalar;
            else if (lv == "avx2") e = kAvx2;
            else if (lv == "avx512" || lv == "avx-512") e = kAvx512;
            if (e >= 0 && avail_[e]) wantEngine_ = e;
        } else if (k == "grid") {
            const int gw = std::atoi(v.c_str());
            if (gw == 512 || lv == "512x288") { gridOpt_ = 0; needSeed_ = true; }
            else if (gw == 768 || lv == "768x432") { gridOpt_ = 1; needSeed_ = true; }
            else if (gw == 1024 || lv == "1024x576") { gridOpt_ = 2; needSeed_ = true; }
        } else if (k == "view") {
            if (lv == "field" || lv == "ez" || lv == "0") viewMode_ = kViewField;
            else if (lv == "energy" || lv == "e2" || lv == "1") viewMode_ = kViewEnergy;
            else if (lv == "index" || lv == "n" || lv == "2") viewMode_ = kViewIndex;
        } else if (k == "freq") {
            freq_ = std::clamp((float)std::atof(v.c_str()), 0.40f, 2.20f);
        } else if (k == "substeps") {
            substeps_ = std::clamp(std::atoi(v.c_str()), 4, 24);
        } else if (k == "threads") {
            singleThread_ = (std::atoi(v.c_str()) == 1);
        }
    }

private:
    static constexpr int kMaxCpuThreads = 32;
    static constexpr float kDt = 0.5f;

    int ActiveThreads() const
    {
        if (singleThread_ || !c_.pool) return 1;
        return std::clamp(c_.pool->Threads(), 1, kMaxCpuThreads);
    }

    int PmlCells() const { return (W_ * 3) / 64; } // 24 at 512, 36 at 768, 48 at 1024

    void ReleaseSimBuffers()
    {
        bufEz_.Release();
        bufHx_.Release();
        bufHy_.Release();
        bufMat_.Release();
        bufVis_.Release();
        Demos::SafeRelease(stagingEz_);
        Demos::SafeRelease(stagingHx_);
        Demos::SafeRelease(stagingHy_);
        Demos::SafeRelease(stagingVis_);
    }

    bool AllocateGridResources(int w, int h)
    {
        W_ = w;
        H_ = h;
        const size_t n = (size_t)w * (size_t)h;
        const size_t pad = n + 64;

        ez_.assign(pad, 0.0f);
        hx_.assign(pad, 0.0f);
        hy_.assign(pad, 0.0f);
        ca_.assign(pad, 1.0f);
        cb_.assign(pad, kDt);
        da_.assign(pad, 1.0f);
        db_.assign(pad, kDt);
        e2_.assign(pad, 0.0f);
        eps_.assign(n, 1.0f);
        pec_.assign(n, 0);
        pmlMask_.assign(n, 0.0f);
        matGpu_.assign(n, { 1.0f, kDt, 1.0f, kDt });
        visGpu_.assign(n, { 1.0f, 0.0f, 0.0f, 0.0f });

        ReleaseSimBuffers();
        if (!bufEz_.Create(c_.dev, sizeof(float), (UINT)n)) return false;
        if (!bufHx_.Create(c_.dev, sizeof(float), (UINT)n)) return false;
        if (!bufHy_.Create(c_.dev, sizeof(float), (UINT)n)) return false;
        if (!bufMat_.Create(c_.dev, sizeof(Float4), (UINT)n)) return false;
        if (!bufVis_.Create(c_.dev, sizeof(Float4), (UINT)n)) return false;

        auto makeStaging = [&](UINT bytes, ID3D11Buffer** out) -> bool {
            D3D11_BUFFER_DESC sd = {};
            sd.ByteWidth = bytes;
            sd.Usage = D3D11_USAGE_STAGING;
            sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            return SUCCEEDED(c_.dev->CreateBuffer(&sd, nullptr, out));
        };
        if (!makeStaging((UINT)(n * sizeof(float)),  &stagingEz_))  return false;
        if (!makeStaging((UINT)(n * sizeof(float)),  &stagingHx_))  return false;
        if (!makeStaging((UINT)(n * sizeof(float)),  &stagingHy_))  return false;
        if (!makeStaging((UINT)(n * sizeof(Float4)), &stagingVis_)) return false;
        return true;
    }

    void ComputeTankRect(const Demos::FrameArgs& a, int rw, int rh)
    {
        const float sx0 = a.safe.x0 * (float)rw / (float)std::max(1, a.width);
        const float sy0 = a.safe.y0 * (float)rh / (float)std::max(1, a.height);
        const float sx1 = a.safe.x1 * (float)rw / (float)std::max(1, a.width);
        const float sy1 = a.safe.y1 * (float)rh / (float)std::max(1, a.height);

        const float sw = std::max(64.0f, sx1 - sx0);
        const float sh = std::max(64.0f, sy1 - sy0);
        const float pad = std::min(sw, sh) * 0.032f;
        const float aw = std::max(32.0f, sw - 2.0f * pad);
        const float ah = std::max(32.0f, sh - 2.0f * pad);

        const float gridAspect = (float)W_ / (float)std::max(1, H_);
        float tw = aw;
        float th = aw / gridAspect;
        if (th > ah) {
            th = ah;
            tw = ah * gridAspect;
        }
        const float cx = 0.5f * (sx0 + sx1);
        const float cy = 0.5f * (sy0 + sy1);
        tankX0_ = cx - 0.5f * tw;
        tankY0_ = cy - 0.5f * th;
        tankX1_ = cx + 0.5f * tw;
        tankY1_ = cy + 0.5f * th;
    }

    void HandleInput(const Demos::FrameArgs& a, int rw, int rh)
    {
        cursorActive_ = false;
        userSrcActive_ = false;
        if (!a.input.hover) return;

        if (a.input.wheel != 0.0f) {
            brushRadius_ = std::clamp(brushRadius_ + a.input.wheel * 1.5f, 3.0f, 32.0f);
        }

        const float px = a.input.u * (float)rw;
        const float py = a.input.v * (float)rh;
        const float tw = std::max(1.0f, tankX1_ - tankX0_);
        const float th = std::max(1.0f, tankY1_ - tankY0_);
        const float gx = (px - tankX0_) / tw * (float)W_;
        const float gy = (py - tankY0_) / th * (float)H_;

        if (gx >= 0.0f && gx < (float)W_ && gy >= 0.0f && gy < (float)H_) {
            cursorActive_ = true;
            cursorGx_ = gx;
            cursorGy_ = gy;
        }
        if (!cursorActive_) return;

        const bool leftDown = a.input.down[0];
        const bool rightDown = a.input.down[1];
        if (rightDown || (leftDown && tool_ == kToolSource)) {
            userSrcActive_ = true;
            userSrcX_ = gx;
            userSrcY_ = gy;
        } else if (leftDown) {
            PaintMaterial(gx, gy, brushRadius_, tool_);
        }
    }

    void PaintMaterial(float cx, float cy, float radius, int tool)
    {
        const int x0 = std::max(1, (int)std::floor(cx - radius - 1.5f));
        const int x1 = std::min(W_ - 2, (int)std::ceil(cx + radius + 1.5f));
        const int y0 = std::max(1, (int)std::floor(cy - radius - 1.5f));
        const int y1 = std::min(H_ - 2, (int)std::ceil(cy + radius + 1.5f));
        if (x0 > x1 || y0 > y1) return;

        const float glassEps = 4.0f; // n = 2.0
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                const float dx = (float)x - cx;
                const float dy = (float)y - cy;
                const float d = std::sqrt(dx * dx + dy * dy);
                if (d > radius + 1.0f) continue;

                const size_t idx = (size_t)y * (size_t)W_ + (size_t)x;
                if (tool == kToolMetal) {
                    if (d <= radius) {
                        pec_[idx] = 1;
                        eps_[idx] = 1.0f;
                        ez_[idx] = 0.0f;
                    }
                } else if (tool == kToolErase) {
                    if (d <= radius) {
                        pec_[idx] = 0;
                        eps_[idx] = 1.0f;
                    }
                } else if (tool == kToolGlass) {
                    const float w = std::clamp(radius + 0.5f - d, 0.0f, 1.0f);
                    if (w > 0.0f) {
                        pec_[idx] = 0;
                        eps_[idx] = std::max(eps_[idx], 1.0f + (glassEps - 1.0f) * w);
                    }
                }
            }
        }
        RebuildMaterialCoeffs(y0, y1);
        UploadMaterialRows(y0, y1);
        if (tool == kToolMetal && engine_ == kGpu) {
            // Ensure Ez = 0 where metal was just painted
            UploadFieldsToGpu();
        }
    }

    void ClearFields()
    {
        std::fill(ez_.begin(), ez_.end(), 0.0f);
        std::fill(hx_.begin(), hx_.end(), 0.0f);
        std::fill(hy_.begin(), hy_.end(), 0.0f);
        std::fill(e2_.begin(), e2_.end(), 0.0f);
        for (size_t i = 0; i < visGpu_.size(); ++i) visGpu_[i].w = 0.0f;
        simTime_ = 0.0f;
        subAcc_ = 0.0f;
        if (engine_ == kGpu) {
            UploadFieldsToGpu();
        }
    }

    void RebuildMaterialCoeffs(int yStart = 0, int yEnd = -1)
    {
        if (yEnd < 0 || yEnd >= H_) yEnd = H_ - 1;
        const int pml = PmlCells();
        const float sigmaMax = pmlEnabled_ ? (24.0f / (float)std::max(1, pml)) : 0.0f;

        for (int y = yStart; y <= yEnd; ++y) {
            const float uy = (y < pml) ? (float)(pml - y) / (float)pml
                           : (y >= H_ - pml) ? (float)(y - (H_ - 1 - pml)) / (float)pml : 0.0f;
            for (int x = 0; x < W_; ++x) {
                const float ux = (x < pml) ? (float)(pml - x) / (float)pml
                               : (x >= W_ - pml) ? (float)(x - (W_ - 1 - pml)) / (float)pml : 0.0f;

                const size_t idx = (size_t)y * (size_t)W_ + (size_t)x;
                const float uMax = std::max(ux, uy);
                const float sigma = sigmaMax * (ux * ux * ux + uy * uy * uy);
                const float alpha = 0.5f * sigma * kDt;

                const float da = (1.0f - alpha) / (1.0f + alpha);
                const float db = kDt / (1.0f + alpha);
                da_[idx] = da;
                db_[idx] = db;

                const bool outerWall = (x == 0 || y == 0 || x == W_ - 1 || y == H_ - 1);
                if (pec_[idx] != 0 || outerWall) {
                    ca_[idx] = 0.0f;
                    cb_[idx] = 0.0f;
                } else {
                    // Matched conductivity sigma_e = sigma * eps_r keeps wave impedance matched in PML
                    ca_[idx] = da;
                    cb_[idx] = db / std::max(1.0f, eps_[idx]);
                }

                pmlMask_[idx] = uMax;
                matGpu_[idx] = { ca_[idx], cb_[idx], da_[idx], db_[idx] };
                visGpu_[idx].x = eps_[idx];
                visGpu_[idx].y = (float)pec_[idx];
                visGpu_[idx].z = uMax;
            }
        }
    }

    void UploadMaterialRows(int y0, int y1)
    {
        if (y0 < 0) y0 = 0;
        if (y1 >= H_) y1 = H_ - 1;
        const UINT startIdx = (UINT)y0 * (UINT)W_;
        const UINT count = (UINT)(y1 - y0 + 1) * (UINT)W_;
        D3D11_BOX box = { startIdx * (UINT)sizeof(Float4), 0, 0, (startIdx + count) * (UINT)sizeof(Float4), 1, 1 };
        c_.ctx->UpdateSubresource(bufMat_.buf, 0, &box, matGpu_.data() + startIdx, 0, 0);
        c_.ctx->UpdateSubresource(bufVis_.buf, 0, &box, visGpu_.data() + startIdx, 0, 0);
    }

    void UploadFieldsToGpu()
    {
        const UINT nBytes = (UINT)(W_ * H_ * sizeof(float));
        D3D11_BOX box = { 0, 0, 0, nBytes, 1, 1 };
        c_.ctx->UpdateSubresource(bufEz_.buf, 0, &box, ez_.data(), 0, 0);
        c_.ctx->UpdateSubresource(bufHx_.buf, 0, &box, hx_.data(), 0, 0);
        c_.ctx->UpdateSubresource(bufHy_.buf, 0, &box, hy_.data(), 0, 0);
        for (size_t i = 0; i < visGpu_.size(); ++i) visGpu_[i].w = e2_[i];
        c_.ctx->UpdateSubresource(bufVis_.buf, 0, nullptr, visGpu_.data(), 0, 0);
    }

    void ReadbackGpuToCpu()
    {
        const size_t n = (size_t)W_ * (size_t)H_;
        auto copyBuf = [&](ID3D11Buffer* staging, ID3D11Buffer* gpu, void* dst, size_t bytes) {
            if (!staging || !gpu) return;
            c_.ctx->CopyResource(staging, gpu);
            D3D11_MAPPED_SUBRESOURCE m = {};
            if (SUCCEEDED(c_.ctx->Map(staging, 0, D3D11_MAP_READ, 0, &m))) {
                std::memcpy(dst, m.pData, bytes);
                c_.ctx->Unmap(staging, 0);
            }
        };
        copyBuf(stagingEz_, bufEz_.buf, ez_.data(), n * sizeof(float));
        copyBuf(stagingHx_, bufHx_.buf, hx_.data(), n * sizeof(float));
        copyBuf(stagingHy_, bufHy_.buf, hy_.data(), n * sizeof(float));
        copyBuf(stagingVis_, bufVis_.buf, visGpu_.data(), n * sizeof(Float4));
        for (size_t i = 0; i < n; ++i) e2_[i] = visGpu_[i].w;
    }

    void SwitchEngine(int target)
    {
        if (target == engine_) return;
        if (engine_ == kGpu && target != kGpu) {
            ReadbackGpuToCpu();
        } else if (engine_ != kGpu && target == kGpu) {
            UploadFieldsToGpu();
        }
        engine_ = target;
    }

    void SeedPreset(int pIdx)
    {
        preset_ = std::clamp(pIdx, 0, kPresetCount - 1);
        const size_t n = (size_t)W_ * (size_t)H_;
        std::fill(eps_.begin(), eps_.end(), 1.0f);
        std::fill(pec_.begin(), pec_.end(), 0);
        std::fill(ez_.begin(), ez_.end(), 0.0f);
        std::fill(hx_.begin(), hx_.end(), 0.0f);
        std::fill(hy_.begin(), hy_.end(), 0.0f);
        std::fill(e2_.begin(), e2_.end(), 0.0f);
        for (size_t i = 0; i < n; ++i) visGpu_[i].w = 0.0f;
        simTime_ = 0.0f;
        subAcc_ = 0.0f;

        const float wf = (float)W_;
        const float hf = (float)H_;
        auto smooth01 = [](float d) -> float {
            // d <= -0.6 -> 1.0, d >= +0.6 -> 0.0
            const float t = std::clamp((0.6f - d) / 1.2f, 0.0f, 1.0f);
            return t * t * (3.0f - 2.0f * t);
        };

        if (preset_ == 0) {
            // Convex Lens: biconvex dielectric glass lens (n = glassN_)
            const float lensX = 0.36f * wf;
            const float lensY = 0.50f * hf;
            const float apR   = 0.28f * hf;
            const float rCurv = 0.78f * hf;
            const float sag   = rCurv - std::sqrt(rCurv * rCurv - apR * apR);
            const float halfT = sag + 0.008f * hf;
            const float cLeft  = lensX - halfT + rCurv;
            const float cRight = lensX + halfT - rCurv;
            const float glassEps = glassN_ * glassN_;

            for (int y = 0; y < H_; ++y) {
                const float dy = (float)y - lensY;
                if (std::abs(dy) > apR + 2.0f) continue;
                for (int x = 0; x < W_; ++x) {
                    const float fx = (float)x;
                    const float dL = std::sqrt((fx - cLeft) * (fx - cLeft) + dy * dy) - rCurv;
                    const float dR = std::sqrt((fx - cRight) * (fx - cRight) + dy * dy) - rCurv;
                    const float dAp = std::abs(dy) - apR;
                    const float sdf = std::max(std::max(dL, dR), dAp);
                    const float w = smooth01(sdf);
                    if (w > 0.0f) {
                        eps_[(size_t)y * W_ + x] = 1.0f + (glassEps - 1.0f) * w;
                    }
                }
            }
        } else if (preset_ == 1) {
            // Double Slit: full-height PEC metal barrier with twin slits
            const float wallX = 0.33f * wf;
            const float halfThick = std::max(2.5f, 0.0055f * wf);
            const float slitY1 = 0.50f * hf - 0.111f * hf;
            const float slitY2 = 0.50f * hf + 0.111f * hf;
            const float slitHalfW = 0.024f * hf;

            const int x0 = std::max(0, (int)std::floor(wallX - halfThick));
            const int x1 = std::min(W_ - 1, (int)std::ceil(wallX + halfThick));
            for (int y = 0; y < H_; ++y) {
                const float fy = (float)y;
                if (std::abs(fy - slitY1) <= slitHalfW || std::abs(fy - slitY2) <= slitHalfW) continue;
                for (int x = x0; x <= x1; ++x) {
                    pec_[(size_t)y * W_ + x] = 1;
                }
            }
        } else if (preset_ == 2) {
            // Photonic Crystal: 2D square lattice of silicon rods (n = 3.4) with 90-degree bend waveguide
            // plus a dielectric input waveguide lead-in from the left PML
            const float a = 20.0f * (wf / 768.0f);
            const float rodR = 0.20f * a;
            const float rodEps = 3.4f * 3.4f;
            const float cx = 0.50f * wf;
            const float cy = 0.50f * hf;
            const int bendCol = 2;
            const int inRow   = 3;

            const float guideY = cy + (float)inRow * a;
            const float guideHalfW = 0.36f * a;
            const float guideEndX = cx - 10.6f * a;
            const float guideEps = 2.2f * 2.2f;
            for (int y = 1; y < H_ - 1; ++y) {
                const float d = std::abs((float)y - guideY) - guideHalfW;
                const float w = smooth01(d);
                if (w <= 0.0f) continue;
                for (int x = 0; x <= (int)std::ceil(guideEndX); ++x) {
                    const float endT = std::clamp((guideEndX - (float)x) / 2.0f + 0.5f, 0.0f, 1.0f);
                    eps_[(size_t)y * W_ + x] = 1.0f + (guideEps - 1.0f) * w * endT;
                }
            }

            for (int row = -7; row <= 7; ++row) {
                for (int col = -11; col <= 11; ++col) {
                    // Carve L-shaped 90-degree defect waveguide channel
                    if (row == inRow && col <= bendCol) continue;
                    if (col == bendCol && row <= inRow) continue;

                    const float rx = cx + (float)col * a;
                    const float ry = cy + (float)row * a;
                    const int ix0 = std::max(1, (int)std::floor(rx - rodR - 1.5f));
                    const int ix1 = std::min(W_ - 2, (int)std::ceil(rx + rodR + 1.5f));
                    const int iy0 = std::max(1, (int)std::floor(ry - rodR - 1.5f));
                    const int iy1 = std::min(H_ - 2, (int)std::ceil(ry + rodR + 1.5f));
                    for (int y = iy0; y <= iy1; ++y) {
                        const float dy = (float)y - ry;
                        for (int x = ix0; x <= ix1; ++x) {
                            const float dx = (float)x - rx;
                            const float sdf = std::sqrt(dx * dx + dy * dy) - rodR;
                            const float w = smooth01(sdf);
                            if (w > 0.0f) {
                                const size_t idx = (size_t)y * W_ + x;
                                eps_[idx] = std::max(eps_[idx], 1.0f + (rodEps - 1.0f) * w);
                            }
                        }
                    }
                }
            }
        } else if (preset_ == 3) {
            // Parabolic Dish: metallic PEC concave reflector focusing incoming RF beam at (0.58 W, 0.50 H)
            const float xVertex = 0.78f * wf;
            const float focalLen = 0.20f * wf;
            const float yc = 0.50f * hf;
            const float rimHalfH = 0.36f * hf;
            const float thick = std::max(3.5f, 0.007f * wf);

            for (int y = 0; y < H_; ++y) {
                const float dy = (float)y - yc;
                if (std::abs(dy) > rimHalfH) continue;
                const float xCurve = xVertex - (dy * dy) / (4.0f * focalLen);
                // Normal thickness correction along steep rim
                const float slope = dy / (2.0f * focalLen);
                const float dxHalf = 0.5f * thick * std::sqrt(1.0f + slope * slope);
                const int ix0 = std::max(1, (int)std::floor(xCurve - dxHalf));
                const int ix1 = std::min(W_ - 2, (int)std::ceil(xCurve + dxHalf));
                for (int x = ix0; x <= ix1; ++x) {
                    pec_[(size_t)y * W_ + x] = 1;
                }
            }
        } else {
            // Waveguide Splitter: dielectric Y-branch optical waveguide (n = glassN_)
            const float coreHalfW = 0.024f * hf;
            const float glassEps = glassN_ * glassN_;
            const float uSplit0 = 0.32f;
            const float uSplit1 = 0.70f;
            const float armOffset = 0.18f * hf;

            for (int x = 0; x < W_; ++x) {
                const float u = (float)x / wf;
                float off = 0.0f;
                if (u > uSplit0) {
                    const float t = std::clamp((u - uSplit0) / (uSplit1 - uSplit0), 0.0f, 1.0f);
                    off = armOffset * 0.5f * (1.0f - std::cos(3.14159265f * t));
                }
                const float yTop = 0.50f * hf - off;
                const float yBot = 0.50f * hf + off;
                for (int y = 0; y < H_; ++y) {
                    const float fy = (float)y;
                    const float d = std::min(std::abs(fy - yTop), std::abs(fy - yBot)) - coreHalfW;
                    const float w = smooth01(d);
                    if (w > 0.0f) {
                        eps_[(size_t)y * W_ + x] = 1.0f + (glassEps - 1.0f) * w;
                    }
                }
            }
        }

        RebuildMaterialCoeffs();
        UploadMaterialRows(0, H_ - 1);
        UploadFieldsToGpu();
    }

    void SourceParams(float& srcX, float& srcY, float& srcHalfH, float& srcRadius, float& omega) const
    {
        const float wf = (float)W_;
        const float hf = (float)H_;
        float baseLambda = 24.0f * (wf / 768.0f);
        if (preset_ == 2) {
            const float a = 20.0f * (wf / 768.0f);
            baseLambda = a / 0.355f; // Midgap frequency for square lattice of n=3.4, r=0.20a rods
            srcX = 0.09f * wf;
            srcY = 0.50f * hf + 3.0f * a;
            srcHalfH = 0.0f;
            srcRadius = 0.36f * a;
        } else if (preset_ == 4) {
            srcX = 0.10f * wf;
            srcY = 0.50f * hf;
            srcHalfH = 0.0f;
            srcRadius = 0.025f * hf;
        } else {
            srcX = 0.11f * wf;
            srcY = 0.50f * hf;
            srcHalfH = (preset_ == 0) ? (0.20f * hf) : (0.26f * hf);
            srcRadius = 1.6f;
        }
        omega = 6.283185307f / std::max(4.0f, baseLambda / freq_);
    }

    float CarrierValue(float t, float omega) const
    {
        if (srcMode_ == kSrcPulse) {
            const float period = 110.0f;
            const float tp = std::fmod(t, period);
            const float dt = (tp - 26.0f) / 11.0f;
            return std::exp(-0.5f * dt * dt) * std::sin(omega * tp);
        }
        const float ramp = std::min(1.0f, t / 14.0f);
        return ramp * std::sin(omega * t);
    }

    SimCB BuildSimCB(bool updateEnergy) const
    {
        SimCB cb = {};
        cb.gridW = (uint32_t)W_;
        cb.gridH = (uint32_t)H_;
        cb.outW = (uint32_t)curW_;
        cb.outH = (uint32_t)curH_;

        cb.preset = (uint32_t)preset_;
        cb.srcMode = (uint32_t)srcMode_;
        cb.viewMode = (uint32_t)viewMode_;
        cb.updateEnergy = updateEnergy ? 1u : 0u;

        float sx = 0, sy = 0, sh = 0, sr = 0, om = 0;
        SourceParams(sx, sy, sh, sr, om);

        cb.simTime = simTime_;
        cb.omega = om;
        cb.srcAmp = srcAmp_;
        cb.beamSin = std::sin(beamDeg_ * 0.0174532925f);

        cb.srcX = sx;
        cb.srcY = sy;
        cb.srcHalfH = sh;
        cb.srcRadius = sr;

        cb.userSrcActive = userSrcActive_ ? 1u : 0u;
        cb.userSrcX = userSrcX_;
        cb.userSrcY = userSrcY_;
        cb.userSrcR = brushRadius_;

        cb.userSrcVal = srcAmp_ * 0.65f * std::sin(om * simTime_);
        cb.exposure = exposure_;
        cb.matOpacity = matOpacity_;
        cb.showPml = showPml_ ? 1.0f : 0.0f;

        cb.tankX0 = tankX0_;
        cb.tankY0 = tankY0_;
        cb.tankX1 = tankX1_;
        cb.tankY1 = tankY1_;

        cb.cursorGx = cursorGx_;
        cb.cursorGy = cursorGy_;
        cb.cursorRadiusG = brushRadius_;
        cb.cursorActive = cursorActive_ ? 1.0f : 0.0f;

        if (tool_ == kToolSource) {
            cb.cursorR = 0.25f; cb.cursorG = 0.90f; cb.cursorB = 1.00f;
        } else if (tool_ == kToolGlass) {
            cb.cursorR = 0.45f; cb.cursorG = 0.78f; cb.cursorB = 1.00f;
        } else if (tool_ == kToolMetal) {
            cb.cursorR = 0.92f; cb.cursorG = 0.94f; cb.cursorB = 0.98f;
        } else {
            cb.cursorR = 1.00f; cb.cursorG = 0.48f; cb.cursorB = 0.42f;
        }
        cb.pmlWidth = (float)PmlCells();
        return cb;
    }

    void StepGpu(int nSub)
    {
        timer_.Begin(c_.ctx);
        for (int s = 0; s < nSub; ++s) {
            simTime_ += kDt;
            const bool updE2 = (viewMode_ == kViewEnergy) || (s >= nSub - 2);
            const SimCB cb = BuildSimCB(updE2);
            simCb_.Update(c_.ctx, cb);

            Demos::Dispatch(c_.ctx, csUpdateH_,
                            { { bufEz_.srv, nullptr, nullptr, bufMat_.srv },
                              { nullptr, bufHx_.uav, bufHy_.uav },
                              { simCb_.buf } },
                            (UINT)(W_ - 1), (UINT)(H_ - 1), 1, 32, 8, 1);

            Demos::Dispatch(c_.ctx, csUpdateE_,
                            { { nullptr, bufHx_.srv, bufHy_.srv, bufMat_.srv },
                              { bufEz_.uav, nullptr, nullptr, bufVis_.uav },
                              { simCb_.buf } },
                            (UINT)W_, (UINT)H_, 1, 32, 8, 1);
        }
        timer_.End(c_.ctx);
        const double ms = timer_.Ms();
        if (ms > 0.0 && nSub > 0) {
            const double sub = ms / (double)nSub;
            lastSubMs_ = lastSubMs_ > 0.0 ? (lastSubMs_ * 0.70 + sub * 0.30) : sub;
        }
    }

    void InjectSourcesCpuRange(float* ezDst, int gyBase, int yClamp0, int yClamp1,
                               float t, float sx, float sy, float sh, float sr, float om) const
    {
        const bool localized = (preset_ == 2 || preset_ == 4);
        const float beamSin = std::sin(beamDeg_ * 0.0174532925f);
        const float carrier = CarrierValue(t, om);

        if (localized) {
            const float r = std::max(sr, 1.5f);
            const float r2 = r * r;
            const float cut2 = r2 * 6.25f;
            const int x0 = std::max(1, (int)std::floor(sx - r * 2.5f));
            const int x1 = std::min(W_ - 2, (int)std::ceil(sx + r * 2.5f));
            const int y0 = std::max(yClamp0, (int)std::floor(sy - r * 2.5f));
            const int y1 = std::min(yClamp1 - 1, (int)std::ceil(sy + r * 2.5f));
            const float gain = (preset_ == 2) ? 0.22f : 0.34f;
            const float amp = srcAmp_ * gain * carrier;
            for (int y = y0; y <= y1; ++y) {
                const float dy = (float)y - sy;
                const size_t gRow = (size_t)y * W_;
                const size_t lRow = (size_t)(y - gyBase) * W_;
                for (int x = x0; x <= x1; ++x) {
                    const float dx = (float)x - sx;
                    const float d2 = dx * dx + dy * dy;
                    if (d2 > cut2) continue;
                    if (cb_[gRow + x] > 0.0f) ezDst[lRow + x] += amp * std::exp(-d2 / r2);
                }
            }
        } else {
            const int x0 = std::max(1, (int)std::floor(sx - 2.5f));
            const int x1 = std::min(W_ - 2, (int)std::ceil(sx + 2.5f));
            const float h = std::max(sh, 4.0f);
            const int y0 = std::max(yClamp0, (int)std::floor(sy - h * 1.45f));
            const int y1 = std::min(yClamp1 - 1, (int)std::ceil(sy + h * 1.45f));
            const float ramp = std::min(1.0f, t / 14.0f);
            const bool phased = (srcMode_ == kSrcPhased);

            for (int y = y0; y <= y1; ++y) {
                const float dy = (float)y - sy;
                const float u = dy / h;
                const float envY = std::exp(-(u * u * u * u));
                const float cVal = phased
                    ? (ramp * std::sin(om * t - om * dy * beamSin))
                    : carrier;
                const float rowAmp = srcAmp_ * 0.22f * cVal * envY;
                const size_t gRow = (size_t)y * W_;
                const size_t lRow = (size_t)(y - gyBase) * W_;
                for (int x = x0; x <= x1; ++x) {
                    const float dx = (float)x - sx;
                    if (cb_[gRow + x] > 0.0f) {
                        ezDst[lRow + x] += rowAmp * std::exp(-(dx * dx) / 1.5f);
                    }
                }
            }
        }

        if (userSrcActive_) {
            const float r = std::max(brushRadius_ * 0.45f, 2.0f);
            const float r2 = r * r;
            const float cut2 = r2 * 6.0f;
            const int x0 = std::max(1, (int)std::floor(userSrcX_ - r * 2.5f));
            const int x1 = std::min(W_ - 2, (int)std::ceil(userSrcX_ + r * 2.5f));
            const int y0 = std::max(yClamp0, (int)std::floor(userSrcY_ - r * 2.5f));
            const int y1 = std::min(yClamp1 - 1, (int)std::ceil(userSrcY_ + r * 2.5f));
            const float uVal = srcAmp_ * 0.65f * std::sin(om * t);
            for (int y = y0; y <= y1; ++y) {
                const float dy = (float)y - userSrcY_;
                const size_t gRow = (size_t)y * W_;
                const size_t lRow = (size_t)(y - gyBase) * W_;
                for (int x = x0; x <= x1; ++x) {
                    const float dx = (float)x - userSrcX_;
                    const float d2 = dx * dx + dy * dy;
                    if (d2 > cut2) continue;
                    if (cb_[gRow + x] > 0.0f) ezDst[lRow + x] += uVal * std::exp(-d2 / r2);
                }
            }
        }
    }

    void StepCpu(int nSub)
    {
        const FdtdK::StepRowsFn updateHFn =
            (engine_ == kAvx512 && avail_[kAvx512]) ? &FdtdK::UpdateHAvx512 :
            (engine_ == kAvx2   && avail_[kAvx2])   ? &FdtdK::UpdateHAvx2   :
                                                      &FdtdK::UpdateHScalar;
        const FdtdK::StepRowsFn updateEFn =
            (engine_ == kAvx512 && avail_[kAvx512]) ? &FdtdK::UpdateEAvx512 :
            (engine_ == kAvx2   && avail_[kAvx2])   ? &FdtdK::UpdateEAvx2   :
                                                      &FdtdK::UpdateEScalar;

        float sx = 0, sy = 0, sh = 0, sr = 0, om = 0;
        SourceParams(sx, sy, sh, sr, om);

        const int nThreads = ActiveThreads();
        const int nTiles = (nThreads > 1 && c_.pool) ? std::min(nThreads, std::max(1, H_ / 36)) : 1;

        const double t0 = NowMs();
        if (nTiles == 1) {
            FdtdK::GridView g = {};
            g.w = W_; g.h = H_;
            g.ez = ez_.data(); g.hx = hx_.data(); g.hy = hy_.data();
            g.ca = ca_.data(); g.cb = cb_.data(); g.da = da_.data(); g.db = db_.data();
            g.e2Alpha = 0.08f;
            for (int s = 0; s < nSub; ++s) {
                simTime_ += kDt;
                const bool updE2 = (viewMode_ == kViewEnergy) || (s >= nSub - 2);
                g.e2 = updE2 ? e2_.data() : nullptr;
                updateHFn(g, 0, H_ - 1);
                updateEFn(g, 1, H_ - 1);
                InjectSourcesCpuRange(ez_.data(), 0, 1, H_ - 1, simTime_, sx, sy, sh, sr, om);
            }
        } else {
            // Temporal halo-overlap strip blocking: executes K substeps per ThreadPool::Start()
            // barrier, eliminating per-substep OS synchronization and keeping strips cache-resident.
            if ((int)tileScratch_.size() < nTiles) tileScratch_.resize(nTiles);
            constexpr int kMaxChunk = 6;
            int doneSub = 0;
            while (doneSub < nSub) {
                const int kSub = std::min(kMaxChunk, nSub - doneSub);
                const float chunkBaseT = simTime_;
                const bool wantE2 = (viewMode_ == kViewEnergy) || (doneSub + kSub >= nSub - 1);

                c_.pool->Start(nTiles, [&](int tile, int) {
                    const int oy0 = (int)((long long)H_ * tile / nTiles);
                    const int oy1 = (int)((long long)H_ * (tile + 1) / nTiles);
                    const int gyBase = std::max(0, oy0 - kSub);
                    const int gyEnd  = std::min(H_, oy1 + kSub);
                    const int lh = gyEnd - gyBase;
                    const size_t need = (size_t)lh * (size_t)W_ + 64;

                    TileScratch& ts = tileScratch_[tile];
                    if (ts.ez.size() < need) {
                        ts.ez.resize(need);
                        ts.hx.resize(need);
                        ts.hy.resize(need);
                    }
                    const size_t copyBytes = (size_t)lh * (size_t)W_ * sizeof(float);
                    const size_t srcOff = (size_t)gyBase * (size_t)W_;
                    std::memcpy(ts.ez.data(), ez_.data() + srcOff, copyBytes);
                    std::memcpy(ts.hx.data(), hx_.data() + srcOff, copyBytes);
                    std::memcpy(ts.hy.data(), hy_.data() + srcOff, copyBytes);

                    FdtdK::GridView lg = {};
                    lg.w = W_;
                    lg.h = lh;
                    lg.ez = ts.ez.data();
                    lg.hx = ts.hx.data();
                    lg.hy = ts.hy.data();
                    lg.ca = ca_.data() + srcOff;
                    lg.cb = cb_.data() + srcOff;
                    lg.da = da_.data() + srcOff;
                    lg.db = db_.data() + srcOff;
                    lg.e2 = nullptr;

                    for (int s = 0; s < kSub; ++s) {
                        const float tSim = chunkBaseT + (float)(s + 1) * kDt;
                        const int rem = kSub - 1 - s;
                        const int hy0_g = std::max(0, oy0 - rem - 1);
                        const int hy1_g = std::min(H_ - 1, oy1 + rem);
                        const int ey0_g = std::max(1, oy0 - rem);
                        const int ey1_g = std::min(H_ - 1, oy1 + rem);

                        updateHFn(lg, hy0_g - gyBase, hy1_g - gyBase);
                        updateEFn(lg, ey0_g - gyBase, ey1_g - gyBase);
                        InjectSourcesCpuRange(ts.ez.data(), gyBase, ey0_g, ey1_g, tSim, sx, sy, sh, sr, om);

                        if (wantE2 && s == kSub - 1) {
                            const int outRows = oy1 - oy0;
                            const float* ezSrc = ts.ez.data() + (size_t)(oy0 - gyBase) * (size_t)W_;
                            float* e2Dst = e2_.data() + (size_t)oy0 * (size_t)W_;
                            const size_t nCells = (size_t)outRows * (size_t)W_;
                            for (size_t i = 0; i < nCells; ++i) {
                                const float v = ezSrc[i];
                                e2Dst[i] = 0.92f * e2Dst[i] + 0.08f * (v * v);
                            }
                        }
                    }
                });
                c_.pool->Wait();

                for (int tile = 0; tile < nTiles; ++tile) {
                    const int oy0 = (int)((long long)H_ * tile / nTiles);
                    const int oy1 = (int)((long long)H_ * (tile + 1) / nTiles);
                    const int gyBase = std::max(0, oy0 - kSub);
                    const TileScratch& ts = tileScratch_[tile];
                    const size_t dstOff = (size_t)oy0 * (size_t)W_;
                    const size_t lOff = (size_t)(oy0 - gyBase) * (size_t)W_;
                    const size_t copyBytes = (size_t)(oy1 - oy0) * (size_t)W_ * sizeof(float);
                    std::memcpy(ez_.data() + dstOff, ts.ez.data() + lOff, copyBytes);
                    std::memcpy(hx_.data() + dstOff, ts.hx.data() + lOff, copyBytes);
                    std::memcpy(hy_.data() + dstOff, ts.hy.data() + lOff, copyBytes);
                }

                simTime_ += (float)kSub * kDt;
                doneSub += kSub;
            }
        }
        const double t1 = NowMs();
        const double dtMs = t1 - t0;
        if (nSub > 0) {
            const double sub = dtMs / (double)nSub;
            lastSubMs_ = lastSubMs_ > 0.0 ? (lastSubMs_ * 0.65 + sub * 0.35) : sub;
        }
    }

    void RenderFrame()
    {
        if (engine_ != kGpu) {
            const UINT nBytes = (UINT)(W_ * H_ * sizeof(float));
            D3D11_BOX box = { 0, 0, 0, nBytes, 1, 1 };
            c_.ctx->UpdateSubresource(bufEz_.buf, 0, &box, ez_.data(), 0, 0);
            if (viewMode_ == kViewEnergy) {
                const size_t n = (size_t)W_ * (size_t)H_;
                for (size_t i = 0; i < n; ++i) visGpu_[i].w = e2_[i];
                c_.ctx->UpdateSubresource(bufVis_.buf, 0, nullptr, visGpu_.data(), 0, 0);
            }
        }

        const SimCB cb = BuildSimCB(false);
        simCb_.Update(c_.ctx, cb);
        Demos::Dispatch(c_.ctx, csRender_,
                        { { bufEz_.srv, nullptr, nullptr, bufMat_.srv, bufVis_.srv },
                          { nullptr, nullptr, nullptr, nullptr, out_.uav },
                          { simCb_.buf } },
                        (UINT)curW_, (UINT)curH_, 1, 8, 8, 1);
    }

    void DrawEngineSelector(float fullWidth)
    {
        const float gap = ImGui::GetStyle().ItemSpacing.x;
        const float bw = (fullWidth - gap * 3.0f) * 0.25f;
        const char* tips[4] = {
            "D3D11 Compute: GPU CSUpdateH / CSUpdateE Yee-grid FDTD kernels.",
            avail_[kAvx512] ? "CPU AVX-512F + FMA: 16 Yee cells per ZMM register across CPU cores."
                            : "CPU AVX-512F: unavailable on this CPU / OS.",
            avail_[kAvx2]   ? "CPU AVX2 + FMA: 8 Yee cells per YMM register across CPU cores."
                            : "CPU AVX2 + FMA: unavailable on this CPU / OS.",
            "CPU Scalar: 1 cell at a time, multi-threaded across CPU cores."
        };
        for (int i = 0; i < 4; ++i) {
            if (i > 0) ImGui::SameLine(0, gap);
            ImGui::PushID(300 + i);
            ImGui::BeginDisabled(!avail_[i]);
            if (Glass::Button(kEngineShort[i], wantEngine_ == i, bw)) {
                wantEngine_ = i;
            }
            ImGui::EndDisabled();
            Glass::Tip(tips[i]);
            ImGui::PopID();
        }
    }

    Demos::Context c_;
    Demos::AsyncShaders shaders_;
    ID3D11ComputeShader *csUpdateH_ = nullptr, *csUpdateE_ = nullptr, *csRender_ = nullptr;

    Demos::Buffer bufEz_, bufHx_, bufHy_, bufMat_, bufVis_;
    ID3D11Buffer *stagingEz_ = nullptr, *stagingHx_ = nullptr, *stagingHy_ = nullptr, *stagingVis_ = nullptr;
    Demos::Tex2D out_;
    Demos::ConstBuf<SimCB> simCb_;
    Demos::GpuTimer timer_;

    // CPU FDTD state & canonical material geometry
    std::vector<float> ez_, hx_, hy_, ca_, cb_, da_, db_, e2_;
    std::vector<float> eps_, pmlMask_;
    std::vector<uint8_t> pec_;
    std::vector<Float4> matGpu_, visGpu_;
    struct TileScratch { std::vector<float> ez, hx, hy; };
    std::vector<TileScratch> tileScratch_;

    bool avail_[4] = { true, false, false, true };
    bool gpuFailed_ = false;
    bool hasFrame_ = false;
    bool needSeed_ = true;

    int engine_ = kGpu;
    int wantEngine_ = kGpu;
    int gridOpt_ = 1; // 768x432 default
    int W_ = 0, H_ = 0;
    int preset_ = 0;
    int tool_ = kToolSource;
    int srcMode_ = kSrcCW;
    int viewMode_ = kViewField;
    int substeps_ = 12;

    float freq_ = 1.0f;
    float srcAmp_ = 1.15f;
    float beamDeg_ = 0.0f;
    float glassN_ = 1.85f;
    float brushRadius_ = 12.0f;
    float exposure_ = 1.25f;
    float matOpacity_ = 1.0f;
    bool pmlEnabled_ = true;
    bool showPml_ = true;
    bool singleThread_ = false;

    float simTime_ = 0.0f;
    float subAcc_ = 0.0f;

    float tankX0_ = 0, tankY0_ = 0, tankX1_ = 100, tankY1_ = 100;
    float cursorGx_ = 0, cursorGy_ = 0;
    bool cursorActive_ = false;
    bool userSrcActive_ = false;
    float userSrcX_ = 0, userSrcY_ = 0;

    int curW_ = 0, curH_ = 0;
    double lastSubMs_ = 0.0;
};

} // namespace

REGISTER_DEMO(13, "fdtd", FdtdDemo);
