// Neural Physics Surrogate: live split-screen 2D PDE ground truth vs online-trained
// quantized Neural Surrogate MLP (FP32 / FP16 / FP8 E4M3 / FP4 E2M1) with autoregressive
// rollout, 5x error heatmap, D3D11 Compute, and multithreaded CPU Scalar / AVX2 / AVX-512.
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
#include "surrogate.h"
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

const char* kPrecShort[4] = { "FP32", "FP16", "FP8", "FP4" };
const char* kPrecLong[4]  = { "FP32", "FP16", "FP8 E4M3", "FP4 E2M1" };

enum ViewMode { kViewSplit = 0, kViewError = 1, kViewNeural = 2, kViewPde = 3 };
const char* kViewLabels[4] = { "Split", "Error", "Neural", "PDE" };

struct GridOption { int w, h; const char* label; };
constexpr int kGridCount = 2;
const GridOption kGrids[kGridCount] = {
    { 192, 192, "192x192" },
    { 256, 256, "256x256" },
};

struct PresetDef {
    const char* name;
    const char* tip;
};

constexpr int kPresetCount = 5;
const PresetDef kPresets[kPresetCount] = {
    { "Wave Tank",
      "2D damped acoustic/shallow-water wave PDE with circular scattering barrier and oscillating pulse emitter." },
    { "Vortex Mixing",
      "2D advection-diffusion dye swirling continuously in an analytical divergence-free double-gyre vortex field." },
    { "Thermal Plume",
      "Rising buoyant heat plume with baroclinic vorticity curling, thermal diffusion, and radiative cooling." },
    { "Double Slit Wave",
      "Planar wave diffraction and Young's interference fringes through twin apertures in a solid barrier." },
    { "Precision Drift",
      "Multi-frequency nonlinear dispersive wavefield with triangular scatterers highlighting FP32 vs FP8 vs FP4 error." },
};

struct Float2 { float x, y; };

struct SimCB {
    uint32_t gridW;
    uint32_t gridH;
    uint32_t outW;
    uint32_t outH;

    uint32_t preset;
    uint32_t viewMode;
    uint32_t quantMode;
    uint32_t quantActs;

    uint32_t adamStep;
    uint32_t trainSeed;
    uint32_t groupCount;
    uint32_t pdeSubsteps;

    float simTime;
    float lr;
    float actScale;
    float splitPos;

    float exposure;
    float errorGain;
    float pulseAmp;
    float showRim;

    float tankX0;
    float tankY0;
    float tankX1;
    float tankY1;

    float cursorGx;
    float cursorGy;
    float cursorRadius;
    float cursorActive;

    float userPulseActive;
    float userPulseSign;
    float pad0;
    float pad1;
};

// ---------------------------------------------------------------------------------------------------
// HLSL Compute Shaders (exact mirror of CPU PDE, Adam online trainer, quantized MLP, and renderer)
// ---------------------------------------------------------------------------------------------------
const char* kHlsl = R"(
cbuffer P : register(b0) {
    uint gridW;
    uint gridH;
    uint outW;
    uint outH;

    uint preset;
    uint viewMode;
    uint quantMode;
    uint quantActs;

    uint adamStep;
    uint trainSeed;
    uint groupCount;
    uint pdeSubsteps;

    float simTime;
    float lr;
    float actScale;
    float splitPos;

    float exposure;
    float errorGain;
    float pulseAmp;
    float showRim;

    float tankX0;
    float tankY0;
    float tankX1;
    float tankY1;

    float cursorGx;
    float cursorGy;
    float cursorRadius;
    float cursorActive;

    float userPulseActive;
    float userPulseSign;
    float pad0;
    float pad1;
};

StructuredBuffer<float>  srUIn     : register(t0);
StructuredBuffer<float>  srVIn     : register(t1);
StructuredBuffer<float>  srMask    : register(t2);
StructuredBuffer<float>  srSrc     : register(t3);
StructuredBuffer<float>  srParamsQ : register(t4);
StructuredBuffer<float>  srUPde    : register(t5);
StructuredBuffer<float>  srVPde    : register(t6);
StructuredBuffer<float>  srSinX    : register(t7);
StructuredBuffer<float>  srCosX    : register(t8);
StructuredBuffer<float>  srSinY    : register(t9);
StructuredBuffer<float>  srCosY    : register(t10);
StructuredBuffer<float>  srGrad    : register(t11);
StructuredBuffer<float2> srGroupErr: register(t12);

RWStructuredBuffer<float>  rwU       : register(u0);
RWStructuredBuffer<float>  rwV       : register(u1);
RWStructuredBuffer<float>  rwGrad    : register(u2);
RWStructuredBuffer<float>  rwParams  : register(u3);
RWStructuredBuffer<float>  rwParamsQ : register(u4);
RWStructuredBuffer<float2> rwAdamMV  : register(u5);
RWStructuredBuffer<float2> rwGroupErr: register(u6);
RWTexture2D<float4>        rwOut     : register(u7);

static const uint kInDim  = 16u;
static const uint kHidden = 48u;
static const uint kTotalP = 914u;
static const uint kOffW1  = 0u;
static const uint kOffB1  = 768u;
static const uint kOffW2  = 816u;
static const uint kOffB2  = 912u;

float QuantBits(float x, float minN, float sub, float invSub, float maxV, uint bias, uint mask)
{
    uint u = asuint(x);
    uint sign = u & 0x80000000u;
    float ax = asfloat(u & 0x7FFFFFFFu);
    if (!(ax < 1e30)) return 0.0;
    ax = min(ax, maxV);
    float q;
    if (ax < minN) {
        q = round(ax * invSub) * sub;
    } else {
        uint nu = (asuint(ax) + bias) & mask;
        q = asfloat(nu);
    }
    return asfloat(asuint(q) | sign);
}

float QuantVal(float x, uint mode, float scale)
{
    if (mode == 1u) return QuantBits(x, 6.103515625e-5, 5.9604644775390625e-8, 16777216.0, 65504.0, 0x1000u, 0xFFFFE000u);
    if (mode == 2u) return QuantBits(x, 0.015625, 0.001953125, 512.0, 448.0, 0x80000u, 0xFFF00000u);
    if (mode == 3u) {
        float s = max(scale, 1e-6);
        return QuantBits(x / s, 1.0, 0.5, 2.0, 6.0, 0x200000u, 0xFFC00000u) * s;
    }
    return x;
}

float SiLU(float z)
{
    float nz = clamp(-z, -20.0, 20.0);
    return z / (1.0 + exp(nz));
}

float dSiLU(float z)
{
    float nz = clamp(-z, -20.0, 20.0);
    float sig = 1.0 / (1.0 + exp(nz));
    return sig * (1.0 + z * (1.0 - sig));
}

uint Hash32(uint x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

[numthreads(16, 16, 1)]
void CSGenSource(uint3 id : SV_DispatchThreadID)
{
    uint x = id.x, y = id.y;
    if (x >= gridW || y >= gridH) return;
    uint idx = y * gridW + x;
    float wf = (float)gridW;
    float hf = (float)gridH;
    float fx = (float)x;
    float fy = (float)y;
    float src = 0.0;

    if (preset == 0u) {
        // Wave Tank: oscillating pulse emitter on left
        float sx = 0.22 * wf;
        float sy = 0.50 * hf;
        float r = 0.032 * wf;
        float d2 = (fx - sx) * (fx - sx) + (fy - sy) * (fy - sy);
        src = 0.14 * exp(-d2 / (r * r)) * sin(simTime * 5.6);
    } else if (preset == 1u) {
        // Vortex Mixing: dual opposing dye emitters
        float r = 0.055 * wf;
        float d2A = (fx - 0.30 * wf) * (fx - 0.30 * wf) + (fy - 0.42 * hf) * (fy - 0.42 * hf);
        float d2B = (fx - 0.70 * wf) * (fx - 0.70 * wf) + (fy - 0.58 * hf) * (fy - 0.58 * hf);
        float mod = 0.65 + 0.35 * sin(simTime * 1.4);
        src = (0.045 * exp(-d2A / (r * r)) - 0.045 * exp(-d2B / (r * r))) * mod;
    } else if (preset == 2u) {
        // Thermal Plume: bottom heated nozzle with gentle lateral sway
        float sx = 0.50 * wf + 0.045 * wf * sin(simTime * 2.1);
        float sy = 0.87 * hf;
        float rx = 0.055 * wf;
        float ry = 0.025 * hf;
        float d2 = ((fx - sx) * (fx - sx)) / (rx * rx) + ((fy - sy) * (fy - sy)) / (ry * ry);
        src = 0.085 * exp(-d2);
    } else if (preset == 3u) {
        // Double Slit Wave: planar wave line source on left
        float dx = fx - 0.12 * wf;
        float dy = (fy - 0.50 * hf) / (0.36 * hf);
        float envX = exp(-(dx * dx) / (0.015 * wf * 0.015 * wf));
        float envY = exp(-(dy * dy * dy * dy));
        src = 0.13 * envX * envY * sin(simTime * 6.4);
    } else {
        // Precision Drift: twin high-frequency interfering sources
        float r = 0.028 * wf;
        float d2A = (fx - 0.24 * wf) * (fx - 0.24 * wf) + (fy - 0.36 * hf) * (fy - 0.36 * hf);
        float d2B = (fx - 0.24 * wf) * (fx - 0.24 * wf) + (fy - 0.64 * hf) * (fy - 0.64 * hf);
        src = 0.16 * exp(-d2A / (r * r)) * sin(simTime * 7.8)
            - 0.16 * exp(-d2B / (r * r)) * cos(simTime * 7.8);
    }

    if (userPulseActive > 0.5) {
        float dx = fx - cursorGx;
        float dy = fy - cursorGy;
        float r = max(cursorRadius * 0.6, 2.5);
        float d2 = dx * dx + dy * dy;
        if (d2 < r * r * 6.25) {
            src += userPulseSign * pulseAmp * 0.35 * exp(-d2 / (r * r));
        }
    }

    rwU[idx] = src * (1.0 - srMask[idx]);
}

[numthreads(16, 16, 1)]
void CSPdeStep(uint3 id : SV_DispatchThreadID)
{
    uint x = id.x, y = id.y;
    if (x >= gridW || y >= gridH) return;
    uint idx = y * gridW + x;
    if (x == 0u || y == 0u || x == gridW - 1u || y == gridH - 1u) {
        rwU[idx] = 0.0;
        rwV[idx] = 0.0;
        return;
    }

    float keep = 1.0 - srMask[idx];
    if (keep <= 0.01) {
        rwU[idx] = 0.0;
        rwV[idx] = 0.0;
        return;
    }

    float uNW = srUIn[idx - gridW - 1u];
    float uN  = srUIn[idx - gridW];
    float uNE = srUIn[idx - gridW + 1u];
    float uW  = srUIn[idx - 1u];
    float uC  = srUIn[idx];
    float uE  = srUIn[idx + 1u];
    float uSW = srUIn[idx + gridW - 1u];
    float uS  = srUIn[idx + gridW];
    float uSE = srUIn[idx + gridW + 1u];
    float vC  = srVIn[idx];
    float src = srSrc[idx];

    float lap9 = (4.0 * (uN + uS + uW + uE) + (uNW + uNE + uSW + uSE) - 20.0 * uC) * (1.0 / 6.0);

    // Soft sponge near outer 10 cells to avoid harsh box reflections
    float edgeD = min(min((float)x, (float)(gridW - 1u - x)), min((float)y, (float)(gridH - 1u - y)));
    float sponge = (edgeD < 10.0) ? (0.91 + 0.09 * (edgeD / 10.0)) : 1.0;

    float uNext = uC;
    float vNext = vC;

    if (preset == 0u || preset == 3u) {
        // Wave Tank & Double Slit Wave: 2nd-order isotropic wave PDE
        float c2 = 0.22;
        float damp = (preset == 0u ? 0.996 : 0.997) * sponge;
        vNext = damp * (vC + c2 * lap9) + src * 0.5;
        uNext = uC + vNext;
    } else if (preset == 1u) {
        // Vortex Mixing: analytical double-gyre advection + diffusion
        float nx = (float)x / (float)gridW;
        float ny = (float)y / (float)gridH;
        float pi = 3.14159265;
        float vx = -0.38 * sin(pi * nx) * cos(pi * ny) + 0.14 * sin(2.0 * pi * nx) * cos(2.0 * pi * ny);
        float vy =  0.38 * cos(pi * nx) * sin(pi * ny) - 0.14 * cos(2.0 * pi * nx) * sin(2.0 * pi * ny);
        float dux = (vx >= 0.0) ? (uC - uW) : (uE - uC);
        float duy = (vy >= 0.0) ? (uC - uN) : (uS - uC);
        uNext = (uC - 0.55 * (vx * dux + vy * duy) + 0.025 * lap9) * 0.997 * sponge + src * 0.5;
        vNext = uNext - uC;
    } else if (preset == 2u) {
        // Thermal Plume: buoyant upward advection + baroclinic vorticity coupling
        float buoy = clamp(uC + 0.12, 0.0, 1.3);
        float vyEff = -0.42 * buoy;
        float vxEff = 0.24 * vC;
        float dux = (vxEff >= 0.0) ? (uC - uW) : (uE - uC);
        float duy = (vyEff >= 0.0) ? (uC - uN) : (uS - uC);
        uNext = (uC - 0.65 * (vxEff * dux + vyEff * duy) + 0.032 * lap9) * 0.993 * sponge + src * 0.5;
        float vLap = (srVIn[idx - 1u] + srVIn[idx + 1u] + srVIn[idx - gridW] + srVIn[idx + gridW] - 4.0 * vC);
        vNext = (0.95 * vC + 0.09 * (uE - uW) + 0.04 * vLap) * sponge;
    } else {
        // Precision Drift: nonlinear dispersive multi-frequency wave
        float c2 = 0.23;
        float damp = 0.995 * sponge;
        float nonlin = -0.025 * uC * uC * uC;
        vNext = damp * (vC + c2 * lap9 + nonlin) + src * 0.5;
        uNext = uC + vNext;
    }

    rwU[idx] = clamp(uNext * keep, -2.5, 2.5);
    rwV[idx] = clamp(vNext * keep, -2.5, 2.5);
}

groupshared float sX[64][17];
groupshared float sZ[64][49];
groupshared float sDOut[64][2];

[numthreads(64, 1, 1)]
void CSTrainGrad(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint lane = tid.x;
    uint sampleId = gid.x * 64u + lane;
    uint h = Hash32(trainSeed * 747796405u + sampleId * 2891336453u + 17u);
    uint x = 1u + (h % (gridW - 2u));
    uint y = 1u + ((h >> 16) % (gridH - 2u));
    uint idx = y * gridW + x;

    // Avoid wasting samples deep inside solid barriers
    if (srMask[idx] > 0.5) {
        uint h2 = Hash32(h ^ 0x9e3779b9u);
        x = 1u + (h2 % (gridW - 2u));
        y = 1u + ((h2 >> 16) % (gridH - 2u));
        idx = y * gridW + x;
    }

    sX[lane][0]  = srUIn[idx - gridW - 1u];
    sX[lane][1]  = srUIn[idx - gridW];
    sX[lane][2]  = srUIn[idx - gridW + 1u];
    sX[lane][3]  = srUIn[idx - 1u];
    sX[lane][4]  = srUIn[idx];
    sX[lane][5]  = srUIn[idx + 1u];
    sX[lane][6]  = srUIn[idx + gridW - 1u];
    sX[lane][7]  = srUIn[idx + gridW];
    sX[lane][8]  = srUIn[idx + gridW + 1u];
    sX[lane][9]  = srVIn[idx];
    sX[lane][10] = srMask[idx];
    sX[lane][11] = srSinX[x];
    sX[lane][12] = srCosX[x];
    sX[lane][13] = srSinY[y];
    sX[lane][14] = srCosY[y];
    sX[lane][15] = srSrc[idx];

    float uCenterOrig = sX[lane][4];
    float vCenterOrig = sX[lane][9];
    float keep = 1.0 - sX[lane][10];
    if (quantMode != 0u && quantActs != 0u) {
        [unroll] for (uint qk = 0u; qk < kInDim; ++qk) {
            sX[lane][qk] = QuantVal(sX[lane][qk], quantMode, actScale);
        }
    }

    float out0 = srParamsQ[kOffB2];
    float out1 = srParamsQ[kOffB2 + 1u];
    for (uint j = 0u; j < kHidden; ++j) {
        uint wBase = kOffW1 + j * kInDim;
        float z = srParamsQ[kOffB1 + j];
        [unroll] for (uint k = 0u; k < kInDim; ++k) {
            z += srParamsQ[wBase + k] * sX[lane][k];
        }
        sZ[lane][j] = z;
        float a = SiLU(z);
        if (quantMode != 0u && quantActs != 0u) a = QuantVal(a, quantMode, actScale);
        out0 += srParamsQ[kOffW2 + j] * a;
        out1 += srParamsQ[kOffW2 + kHidden + j] * a;
    }

    float duTarget = (srUPde[idx] - uCenterOrig);
    float dvTarget = (srVPde[idx] - vCenterOrig);
    float invB = 1.0 / (float)(max(groupCount, 1u) * 64u);
    sDOut[lane][0] = clamp((out0 - duTarget) * keep, -1.5, 1.5) * invB;
    sDOut[lane][1] = clamp((out1 - dvTarget) * keep, -1.5, 1.5) * invB;

    GroupMemoryBarrierWithGroupSync();

    uint gradBase = gid.x * kTotalP;

    // Accumulate W1 (768) + b1 (48) = 816 parameters cooperatively
    for (uint p = lane; p < 816u; p += 64u) {
        uint j = p / 17u;
        uint k = p % 17u;
        float w20 = srParamsQ[kOffW2 + j];
        float w21 = srParamsQ[kOffW2 + kHidden + j];
        float gAcc = 0.0;
        for (uint s = 0u; s < 64u; ++s) {
            float dz = (sDOut[s][0] * w20 + sDOut[s][1] * w21) * dSiLU(sZ[s][j]);
            float xk = (k < kInDim) ? sX[s][k] : 1.0;
            gAcc += dz * xk;
        }
        uint dstIdx = (k < kInDim) ? (kOffW1 + j * kInDim + k) : (kOffB1 + j);
        rwGrad[gradBase + dstIdx] = gAcc;
    }

    // Accumulate W2 (96) + b2 (2) = 98 parameters cooperatively
    for (uint q = lane; q < 98u; q += 64u) {
        if (q < 96u) {
            uint o = q / kHidden;
            uint j = q % kHidden;
            float gAcc = 0.0;
            for (uint s = 0u; s < 64u; ++s) {
                float a = SiLU(sZ[s][j]);
                if (quantMode != 0u && quantActs != 0u) a = QuantVal(a, quantMode, actScale);
                gAcc += sDOut[s][o] * a;
            }
            rwGrad[gradBase + kOffW2 + q] = gAcc;
        } else {
            uint o = q - 96u;
            float gAcc = 0.0;
            for (uint s = 0u; s < 64u; ++s) gAcc += sDOut[s][o];
            rwGrad[gradBase + kOffB2 + o] = gAcc;
        }
    }
}

[numthreads(64, 1, 1)]
void CSAdamUpdate(uint3 id : SV_DispatchThreadID)
{
    uint idx = id.x;
    if (idx >= kTotalP) return;

    float g = 0.0;
    for (uint grp = 0u; grp < groupCount; ++grp) {
        g += srGrad[grp * kTotalP + idx];
    }
    g = clamp(g, -2.0, 2.0);

    float2 mv = rwAdamMV[idx];
    float m = 0.9 * mv.x + 0.1 * g;
    float v = 0.999 * mv.y + 0.001 * g * g;
    rwAdamMV[idx] = float2(m, v);

    float t = (float)max(adamStep, 1u);
    float b1 = 1.0 - pow(0.9, t);
    float b2 = 1.0 - pow(0.999, t);
    float mHat = m / max(b1, 1e-4);
    float vHat = v / max(b2, 1e-4);
    float p = rwParams[idx] - lr * mHat / (sqrt(vHat) + 1e-8);
    p = clamp(p, -4.0, 4.0);
    rwParams[idx] = p;
}

groupshared float sMax1[64];
groupshared float sMax2[64];

[numthreads(64, 1, 1)]
void CSQuantParams(uint3 tid : SV_GroupThreadID)
{
    uint lane = tid.x;
    float m1 = 0.0;
    for (uint i = lane; i < kOffW2; i += 64u) {
        m1 = max(m1, abs(rwParams[i]));
    }
    float m2 = 0.0;
    for (uint j = kOffW2 + lane; j < kTotalP; j += 64u) {
        m2 = max(m2, abs(rwParams[j]));
    }
    sMax1[lane] = m1;
    sMax2[lane] = m2;
    GroupMemoryBarrierWithGroupSync();

    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (lane < s) {
            sMax1[lane] = max(sMax1[lane], sMax1[lane + s]);
            sMax2[lane] = max(sMax2[lane], sMax2[lane + s]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    float scale1 = max(sMax1[0] / 6.0, 1e-4);
    float scale2 = max(sMax2[0] / 6.0, 1e-4);

    for (uint p = lane; p < kTotalP; p += 64u) {
        float val = rwParams[p];
        float sc = (p < kOffW2) ? scale1 : scale2;
        rwParamsQ[p] = (quantMode == 0u) ? val : QuantVal(val, quantMode, sc);
    }
}

groupshared float sGroupSse[256];
groupshared uint  sGroupCnt[256];

[numthreads(16, 16, 1)]
void CSSurrogateInfer(uint3 id : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint x = id.x, y = id.y;
    uint lane = tid.y * 16u + tid.x;
    float sse = 0.0;
    uint cnt = 0u;

    if (x < gridW && y < gridH) {
        uint idx = y * gridW + x;
        if (x == 0u || y == 0u || x == gridW - 1u || y == gridH - 1u) {
            rwU[idx] = 0.0;
            rwV[idx] = 0.0;
        } else {
            float xf[16];
            xf[0]  = srUIn[idx - gridW - 1u];
            xf[1]  = srUIn[idx - gridW];
            xf[2]  = srUIn[idx - gridW + 1u];
            xf[3]  = srUIn[idx - 1u];
            xf[4]  = srUIn[idx];
            xf[5]  = srUIn[idx + 1u];
            xf[6]  = srUIn[idx + gridW - 1u];
            xf[7]  = srUIn[idx + gridW];
            xf[8]  = srUIn[idx + gridW + 1u];
            xf[9]  = srVIn[idx];
            xf[10] = srMask[idx];
            xf[11] = srSinX[x];
            xf[12] = srCosX[x];
            xf[13] = srSinY[y];
            xf[14] = srCosY[y];
            xf[15] = srSrc[idx];

            float uCenterOrig = xf[4];
            float vCenterOrig = xf[9];
            float keep = 1.0 - xf[10];
            if (quantMode != 0u && quantActs != 0u) {
                [unroll] for (uint qk = 0u; qk < kInDim; ++qk) {
                    xf[qk] = QuantVal(xf[qk], quantMode, actScale);
                }
            }

            float out0 = srParamsQ[kOffB2];
            float out1 = srParamsQ[kOffB2 + 1u];
            for (uint j = 0u; j < kHidden; ++j) {
                uint wBase = kOffW1 + j * kInDim;
                float z = srParamsQ[kOffB1 + j];
                [unroll] for (uint k = 0u; k < kInDim; ++k) {
                    z += srParamsQ[wBase + k] * xf[k];
                }
                float a = SiLU(z);
                if (quantMode != 0u && quantActs != 0u) a = QuantVal(a, quantMode, actScale);
                out0 += srParamsQ[kOffW2 + j] * a;
                out1 += srParamsQ[kOffW2 + kHidden + j] * a;
            }

            float uP = clamp((uCenterOrig + out0) * keep, -2.5, 2.5);
            float vP = clamp((vCenterOrig + out1) * keep, -2.5, 2.5);
            if (quantMode == 3u && quantActs != 0u) {
                uP = QuantVal(uP, 3u, 0.20);
            }
            rwU[idx] = uP;
            rwV[idx] = vP;

            if (keep > 0.5) {
                float d = uP - srUPde[idx];
                sse = d * d;
                cnt = 1u;
            }
        }
    }

    sGroupSse[lane] = sse;
    sGroupCnt[lane] = cnt;
    GroupMemoryBarrierWithGroupSync();

    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lane < s) {
            sGroupSse[lane] += sGroupSse[lane + s];
            sGroupCnt[lane] += sGroupCnt[lane + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (lane == 0u) {
        uint nGx = (gridW + 15u) / 16u;
        rwGroupErr[gid.y * nGx + gid.x] = float2(sGroupSse[0], (float)sGroupCnt[0]);
    }
}

[numthreads(256, 1, 1)]
void CSReduceMse(uint3 tid : SV_GroupThreadID)
{
    uint lane = tid.x;
    uint nGx = (gridW + 15u) / 16u;
    uint nGy = (gridH + 15u) / 16u;
    uint total = nGx * nGy;
    float sse = 0.0;
    float cnt = 0.0;
    for (uint i = lane; i < total; i += 256u) {
        float2 v = srGroupErr[i];
        sse += v.x;
        cnt += v.y;
    }
    sGroupSse[lane] = sse;
    sGroupCnt[lane] = (uint)cnt;
    GroupMemoryBarrierWithGroupSync();

    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lane < s) {
            sGroupSse[lane] += sGroupSse[lane + s];
            sGroupCnt[lane] += sGroupCnt[lane + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (lane == 0u) {
        rwGroupErr[0] = float2(sGroupSse[0], (float)sGroupCnt[0]);
    }
}

float SampleField(StructuredBuffer<float> buf, float gx, float gy)
{
    float cx = clamp(gx, 0.0, (float)gridW - 1.001);
    float cy = clamp(gy, 0.0, (float)gridH - 1.001);
    int x0 = (int)floor(cx);
    int y0 = (int)floor(cy);
    int x1 = min(x0 + 1, (int)gridW - 1);
    int y1 = min(y0 + 1, (int)gridH - 1);
    float fx = cx - (float)x0;
    float fy = cy - (float)y0;
    float a = buf[(uint)y0 * gridW + (uint)x0];
    float b = buf[(uint)y0 * gridW + (uint)x1];
    float c = buf[(uint)y1 * gridW + (uint)x0];
    float d = buf[(uint)y1 * gridW + (uint)x1];
    return lerp(lerp(a, b, fx), lerp(c, d, fx), fy);
}

float3 FieldColor(float val)
{
    float3 bg = float3(0.016, 0.024, 0.048);
    float amp = val * exposure * 1.45;
    float pos = max(amp, 0.0);
    float neg = max(-amp, 0.0);
    float pTone = pos / (1.0 + 0.35 * pos);
    float nTone = neg / (1.0 + 0.35 * neg);

    float3 posCol, negCol;
    if (preset == 2u) {
        // Thermal Plume: deep indigo cool -> fiery amber-orange-white heat
        posCol = lerp(float3(1.00, 0.42, 0.06), float3(1.00, 0.92, 0.62), saturate(pTone * 0.9));
        negCol = lerp(float3(0.05, 0.45, 0.95), float3(0.45, 0.85, 1.00), saturate(nTone * 0.8));
    } else if (preset == 1u) {
        // Vortex Mixing: electric cyan vs vivid magenta-coral dye
        posCol = lerp(float3(0.04, 0.78, 1.00), float3(0.75, 0.98, 1.00), saturate(pTone * 0.85));
        negCol = lerp(float3(1.00, 0.24, 0.54), float3(1.00, 0.76, 0.88), saturate(nTone * 0.85));
    } else {
        // Wave presets: luminous cyan (+) vs warm amber (-)
        posCol = lerp(float3(0.04, 0.72, 1.00), float3(0.78, 0.98, 1.00), saturate(pTone * 0.85));
        negCol = lerp(float3(1.00, 0.48, 0.08), float3(1.00, 0.88, 0.56), saturate(nTone * 0.85));
    }
    return bg + posCol * (pTone * 1.18) + negCol * (nTone * 1.18);
}

float3 ErrorHeatmap(float err)
{
    float t = saturate(err * 5.0 * errorGain * 1.25);
    float3 c0 = float3(0.018, 0.020, 0.045);
    float3 c1 = float3(0.280, 0.045, 0.480);
    float3 c2 = float3(0.880, 0.140, 0.360);
    float3 c3 = float3(1.000, 0.560, 0.080);
    float3 c4 = float3(1.000, 0.980, 0.760);
    if (t < 0.25) return lerp(c0, c1, t * 4.0);
    if (t < 0.55) return lerp(c1, c2, (t - 0.25) / 0.30);
    if (t < 0.82) return lerp(c2, c3, (t - 0.55) / 0.27);
    return lerp(c3, c4, (t - 0.82) / 0.18);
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
    float3 col = float3(0.011, 0.015, 0.028) * (1.0 - 0.42 * dot(q, q));

    bool inTank = fc.x >= tankX0 && fc.x <= tankX1 && fc.y >= tankY0 && fc.y <= tankY1;
    if (inTank) {
        float tw = max(tankX1 - tankX0, 1.0);
        float th = max(tankY1 - tankY0, 1.0);
        float uTank = (fc.x - tankX0) / tw;
        float2 gx = float2(uTank * (float)gridW, ((fc.y - tankY0) / th) * (float)gridH);

        float uPde = SampleField(srUPde, gx.x, gx.y);
        float uHat = SampleField(srUIn, gx.x, gx.y); // srUIn bound to latest uHat during CSRender
        float mask = SampleField(srMask, gx.x, gx.y);

        if (viewMode == 1u) {
            col = ErrorHeatmap(abs(uPde - uHat));
        } else if (viewMode == 2u) {
            col = FieldColor(uHat);
        } else if (viewMode == 3u) {
            col = FieldColor(uPde);
        } else {
            col = (uTank < splitPos) ? FieldColor(uPde) : FieldColor(uHat);
        }

        // Solid barrier shading + specular rim
        if (mask > 0.04) {
            col = lerp(col, float3(0.11, 0.14, 0.19), saturate(mask) * 0.94);
        }
        if (showRim > 0.5) {
            float mL = SampleField(srMask, gx.x - 1.0, gx.y);
            float mR = SampleField(srMask, gx.x + 1.0, gx.y);
            float mU = SampleField(srMask, gx.x, gx.y - 1.0);
            float mD = SampleField(srMask, gx.x, gx.y + 1.0);
            float rim = saturate(length(float2(mR - mL, mD - mU)) * 0.95);
            col += float3(0.45, 0.80, 0.98) * rim * 0.55;
        }

        // Crisp glowing vertical divider in Split mode
        if (viewMode == 0u) {
            float splitPx = tankX0 + splitPos * tw;
            float distDiv = abs(fc.x - splitPx);
            float lineA = 1.0 - smoothstep(0.6, 1.8, distDiv);
            float glowA = exp(-distDiv * 0.22) * 0.28;
            col = lerp(col, float3(0.38, 0.86, 1.00), saturate(lineA * 0.92 + glowA));
        }

        // Interactive cursor brush ring
        if (cursorActive > 0.5) {
            float distPx = abs(length(gx - float2(cursorGx, cursorGy)) - cursorRadius) * (tw / (float)gridW);
            float ring = 1.0 - smoothstep(0.6, 1.8, distPx);
            col = lerp(col, float3(0.40, 0.92, 1.00), ring * 0.80);
        }
    }

    // Crisp outer lab frame border
    float dL = abs(fc.x - tankX0), dR = abs(fc.x - tankX1);
    float dT = abs(fc.y - tankY0), dB = abs(fc.y - tankY1);
    float dxB = (fc.y >= tankY0 - 1.5 && fc.y <= tankY1 + 1.5) ? min(dL, dR) : 1e6;
    float dyB = (fc.x >= tankX0 - 1.5 && fc.x <= tankX1 + 1.5) ? min(dT, dB) : 1e6;
    float dBorder = min(dxB, dyB);
    float borderAlpha = 1.0 - smoothstep(0.7, 2.2, dBorder);
    col = lerp(col, float3(0.34, 0.72, 0.94), borderAlpha * 0.58);

    col = ACES(col);
    col = pow(col, 1.0 / 2.2);
    rwOut[id.xy] = float4(col, 1.0);
}
)";

// ---------------------------------------------------------------------------------------------------
// SurrogateDemo Implementation
// ---------------------------------------------------------------------------------------------------
class SurrogateDemo : public Demos::Demo {
public:
    const Demos::Info& GetInfo() const override
    {
        static const Demos::Info i{
            "surrogate", "Neural Physics", "NP",
            "Split-screen 2D PDE ground truth vs online-trained quantized Neural Surrogate MLP (FP32 to FP4 E2M1) with autoregressive rollout on D3D11 Compute and CPU SIMD.",
            Glass::kTeal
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
        if (!AllocateNetworkResources()) {
            gpuFailed_ = true;
            return;
        }
        shaders_.Start(c.dev, kHlsl, "surrogate.hlsl", {
            { "CSGenSource",      &csGenSource_ },
            { "CSPdeStep",        &csPdeStep_ },
            { "CSTrainGrad",      &csTrainGrad_ },
            { "CSAdamUpdate",     &csAdamUpdate_ },
            { "CSQuantParams",    &csQuantParams_ },
            { "CSSurrogateInfer", &csInfer_ },
            { "CSReduceMse",      &csReduceMse_ },
            { "CSRender",         &csRender_ },
        });
        needSeed_ = true;
    }

    void Shutdown() override
    {
        shaders_.Join();
        Demos::SafeRelease(csGenSource_);
        Demos::SafeRelease(csPdeStep_);
        Demos::SafeRelease(csTrainGrad_);
        Demos::SafeRelease(csAdamUpdate_);
        Demos::SafeRelease(csQuantParams_);
        Demos::SafeRelease(csInfer_);
        Demos::SafeRelease(csReduceMse_);
        Demos::SafeRelease(csRender_);

        ReleaseGridBuffers();
        ReleaseNetworkBuffers();
        out_.Release();
        simCb_.Release();
        timer_.Release();
    }

    bool Ready() const override { return !gpuFailed_ && shaders_.Ready(); }
    const char* Status() const override
    {
        if (gpuFailed_) return "Neural Physics: D3D11 resource creation failed";
        if (shaders_.Failed()) {
            static std::string err;
            err = "Neural Physics: shader compile failed - " + shaders_.Error().substr(0, 200);
            return err.c_str();
        }
        return "Compiling Neural Physics Surrogate shaders...";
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
        if (needWeightsReset_) {
            InitWeights();
            needWeightsReset_ = false;
        }

        ComputeTankRect(a, rw, rh);
        HandleInput(a, rw, rh);

        if (a.paused && !a.refresh && hasFrame_) {
            return out_.srv;
        }

        const bool advanceSim = !a.paused;
        if (advanceSim) {
            if (engine_ == kGpu) {
                StepGpu(a);
            } else {
                StepCpu(a);
            }
        } else {
            // Even when paused (e.g. user changed precision FP32 -> FP4), re-run quantized inference once
            RecomputeQuantInferPaused();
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
            Glass::Tip("Select a 2D PDE physics scenario for the live neural surrogate to learn.");

            Glass::Segmented("qprec", &prec_, kPrecShort, 4, full,
                             "Quantize surrogate weights and hidden activations live (FP32 -> FP16 -> FP8 E4M3 -> FP4 E2M1).");
            Glass::Segmented("qview", &viewMode_, kViewLabels, 4, full,
                             "Split (PDE | Neural), 5x magnified Error Heatmap, Neural Only, or PDE Only.");
            Glass::ToggleRow("Autoregressive rollout", &rollout_, true,
                             "Freeze training and feed the neural surrogate's own predictions back into itself.");
            Glass::SliderFloat("Brush radius", &brushRadius_, 3.0f, 24.0f, "%.1f cells");
            Glass::Tip("Cursor Stir / Pulse radius (left-drag = positive pulse, right-drag = negative pulse).");
            if (Glass::Button("Reset lab", false, full)) Reset();
            Glass::Tip("Reset PDE field and re-initialize neural surrogate weights.");
        } else if (pane == Glass::kMain) {
            if (Glass::Section("PHYSICS PRESETS", true)) {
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
            if (Glass::Section("NEURAL SURROGATE", true)) {
                Glass::Segmented("mprec", &prec_, kPrecLong, 4, full,
                                 "Simulated inference precision applied to MLP weights and SiLU activations.");
                Glass::ToggleRow("Autoregressive rollout", &rollout_, true,
                                 "Freeze Adam training and step u_hat(t+1) = NN(u_hat(t)) autonomously to observe drift.");
                Glass::SliderInt("Train steps / frame", &trainSteps_, 1, 16, "%d");
                Glass::Tip("Number of online 256-sample Adam mini-batches trained against live PDE truth each frame.");
                Glass::SliderFloat("Learning rate", &lr_, 0.0005f, 0.015f, "%.4f", true);
                Glass::Tip("Adam optimizer step size for online surrogate adaptation.");
                if (Glass::More(2)) {
                    Glass::ToggleRow("Quantize activations", &quantActs_, true,
                                     "Apply precision rounding to hidden SiLU activations in addition to weights.");
                    if (Glass::Button("Reset surrogate weights", false, full)) {
                        needWeightsReset_ = true;
                    }
                    Glass::Tip("Re-randomize neural MLP weights while keeping the live PDE running.");
                }
            }
            if (Glass::Section("INTERACTION & PDE", true)) {
                Glass::SliderFloat("Brush radius", &brushRadius_, 3.0f, 24.0f, "%.1f cells");
                Glass::Tip("Radius of interactive Stir / Pulse injection (also mouse-wheel adjustable).");
                Glass::SliderFloat("Pulse strength", &pulseAmp_, 0.25f, 3.0f, "%.2f");
                Glass::Tip("Amplitude of cursor wave/dye/heat disturbance.");
                if (Glass::More(1)) {
                    Glass::SliderInt("PDE substeps / frame", &pdeSubsteps_, 1, 4, "%d");
                    Glass::Tip("Number of ground-truth PDE integration substeps per frame.");
                }
            }
        } else if (pane == Glass::kLook) {
            if (Glass::Section("VISUALIZATION", true)) {
                Glass::Segmented("lview", &viewMode_, kViewLabels, 4, full,
                                 "Split (PDE | Neural), 5x magnified |PDE - Neural| Error Heatmap, Neural Only, or PDE Only.");
                if (viewMode_ == kViewSplit) {
                    Glass::SliderFloat("Split divider", &splitPos_, 0.15f, 0.85f, "%.2f");
                    Glass::Tip("Horizontal split position between PDE Ground Truth (left) and Neural Surrogate (right).");
                }
                Glass::SliderFloat("Exposure", &exposure_, 0.40f, 3.50f, "%.2fx");
                Glass::Tip("Field display gain before ACES tonemapping.");
                Glass::SliderFloat("Error heatmap gain", &errorGain_, 0.50f, 6.00f, "%.2fx");
                Glass::Tip("Extra multiplier on top of the 5x |PDE - Neural| error magnification.");
                if (Glass::More(1)) {
                    Glass::ToggleRow("Show barrier rim", &showRim_, true,
                                     "Highlight obstacle and aperture edges with a subtle cyan rim.");
                }
            }
        } else if (pane == Glass::kEngine) {
            if (Glass::Section("COMPUTE ENGINE", true)) {
                DrawEngineSelector(full);
                const char* gLabels[kGridCount] = { kGrids[0].label, kGrids[1].label };
                Glass::Segmented("surgrid", &gridOpt_, gLabels, kGridCount, full,
                                 "Physics and surrogate inference grid resolution.");

                Demos::Readout("Active", "%s", kEngineLong[engine_]);
                const int thr = ActiveThreads();
                Demos::Readout("Execution", "%s",
                               engine_ == kGpu ? "GPU Compute"
                                               : (std::to_string(thr) + (thr == 1 ? " CPU thread" : " CPU threads")).c_str());
                Demos::Readout("Infer time", "%.3f ms", lastInferMs_);
                Glass::Tip("Measured neural surrogate full-grid forward inference latency.");
                Demos::Readout("PSNR", "%.2f dB", psnr_);
                Glass::Tip("Live Peak Signal-to-Noise Ratio of Neural Surrogate vs PDE Ground Truth.");
                if (Glass::More(1)) {
                    Glass::ToggleRow("Single thread (CPU)", &singleThread_, true,
                                     "Run CPU Scalar / AVX2 / AVX-512 on one thread to isolate pure SIMD lane speedup.");
                }
            }
        }
    }

    void Overlay(const Demos::Rect& safe) override
    {
        if (!hasFrame_) return;
        const float em = Glass::Em();
        ImDrawList* bg = ImGui::GetBackgroundDrawList();

        // Map tank normalized bounds into window pixels
        const float scaleX = (float)std::max(1, curW_) > 0 ? (float)ImGui::GetIO().DisplaySize.x / (float)curW_ : 1.0f;
        const float scaleY = (float)std::max(1, curH_) > 0 ? (float)ImGui::GetIO().DisplaySize.y / (float)curH_ : 1.0f;
        const float tx0 = std::max(safe.x0 + em * 0.4f, tankX0_ * scaleX);
        const float ty0 = std::max(safe.y0 + em * 0.4f, tankY0_ * scaleY);
        const float tx1 = std::min(safe.x1 - em * 0.4f, tankX1_ * scaleX);

        auto drawPill = [&](float cx, float y, const char* text, ImU32 col) {
            const ImVec2 ts = ImGui::CalcTextSize(text);
            const float px = std::clamp(cx - ts.x * 0.5f, tx0 + em * 0.4f, std::max(tx0 + em * 0.4f, tx1 - ts.x - em * 0.4f));
            bg->AddRectFilled(ImVec2(px - em * 0.65f, y - em * 0.22f),
                              ImVec2(px + ts.x + em * 0.65f, y + ts.y + em * 0.22f),
                              IM_COL32(10, 14, 28, 195), em * 0.6f);
            bg->AddRect(ImVec2(px - em * 0.65f, y - em * 0.22f),
                        ImVec2(px + ts.x + em * 0.65f, y + ts.y + em * 0.22f),
                        Glass::Alpha(col, 0.42f), em * 0.6f);
            bg->AddText(ImVec2(px, y), col, text);
        };

        const float pillY = ty0 + em * 0.65f;
        char neuralLbl[96];
        std::snprintf(neuralLbl, sizeof neuralLbl, "Neural Surrogate (%s%s)",
                      kPrecLong[prec_], rollout_ ? " · Rollout" : "");

        if (viewMode_ == kViewSplit) {
            const float splitPx = tx0 + splitPos_ * (tx1 - tx0);
            drawPill(0.5f * (tx0 + splitPx), pillY, "PDE Ground Truth", IM_COL32(120, 226, 255, 255));
            const ImU32 nCol = (prec_ == 3) ? IM_COL32(255, 168, 84, 255)
                             : (prec_ == 2) ? IM_COL32(255, 214, 96, 255)
                                            : IM_COL32(140, 255, 195, 255);
            drawPill(0.5f * (splitPx + tx1), pillY, neuralLbl, nCol);
        } else if (viewMode_ == kViewError) {
            char errLbl[96];
            std::snprintf(errLbl, sizeof errLbl, "Error Heatmap |PDE - Neural| (5x)  -  %.1f dB", psnr_);
            drawPill(0.5f * (tx0 + tx1), pillY, errLbl, IM_COL32(255, 128, 165, 255));
        } else if (viewMode_ == kViewNeural) {
            drawPill(0.5f * (tx0 + tx1), pillY, neuralLbl, IM_COL32(140, 255, 195, 255));
        } else {
            drawPill(0.5f * (tx0 + tx1), pillY, "PDE Ground Truth", IM_COL32(120, 226, 255, 255));
        }
    }

    void Settings(Demos::SettingsIO& io) override
    {
        io.Int("preset", preset_);
        io.Int("engine", wantEngine_);
        io.Int("grid", gridOpt_);
        io.Int("prec", prec_);
        io.Int("view", viewMode_);
        io.Bool("rollout", rollout_);
        io.Bool("quantActs", quantActs_);
        io.Int("trainSteps", trainSteps_);
        io.Int("pdeSub", pdeSubsteps_);
        io.Float("lr", lr_);
        io.Float("split", splitPos_);
        io.Float("exposure", exposure_);
        io.Float("errGain", errorGain_);
        io.Float("brush", brushRadius_);
        io.Float("pulse", pulseAmp_);
        io.Bool("rim", showRim_);
        io.Bool("single", singleThread_);
        if (io.Loading()) {
            preset_ = std::clamp(preset_, 0, kPresetCount - 1);
            wantEngine_ = std::clamp(wantEngine_, 0, 3);
            if (!avail_[wantEngine_]) wantEngine_ = kGpu;
            gridOpt_ = std::clamp(gridOpt_, 0, kGridCount - 1);
            prec_ = std::clamp(prec_, 0, 3);
            viewMode_ = std::clamp(viewMode_, 0, 3);
            trainSteps_ = std::clamp(trainSteps_, 1, 16);
            pdeSubsteps_ = std::clamp(pdeSubsteps_, 1, 4);
            lr_ = std::clamp(lr_, 0.0005f, 0.015f);
            splitPos_ = std::clamp(splitPos_, 0.15f, 0.85f);
            exposure_ = std::clamp(exposure_, 0.40f, 3.50f);
            errorGain_ = std::clamp(errorGain_, 0.50f, 6.00f);
            brushRadius_ = std::clamp(brushRadius_, 3.0f, 24.0f);
            pulseAmp_ = std::clamp(pulseAmp_, 0.25f, 3.00f);
        }
    }

    void GetStats(Demos::Stats& s) const override
    {
        char b0[48], b1[48];
        std::snprintf(b0, sizeof b0, "%.1f", psnr_);
        std::snprintf(b1, sizeof b1, "%.3f", lastInferMs_);

        s.cards[0] = { "PSNR",       b0, "dB", "Live Peak Signal-to-Noise Ratio of Neural Surrogate vs PDE Ground Truth." };
        s.cards[1] = { "INFER TIME", b1, "ms", "Full-grid neural surrogate MLP forward pass duration per frame." };
        s.cards[2] = { "PRECISION",  kPrecShort[prec_], rollout_ ? "ROLLOUT" : "ONLINE", "Simulated weight & activation numeric format." };
        s.cards[3] = { "ENGINE",     kEngineShort[engine_], "", "Active compute backend (D3D11 GPU, AVX-512, AVX2, or Scalar)." };
        s.history = psnr_;

        char cap[128];
        std::snprintf(cap, sizeof cap, "%s  \xC2\xB7  %s%s  \xC2\xB7  %.1f dB",
                      kPresets[preset_].name, kPrecLong[prec_], rollout_ ? " Rollout" : "", psnr_);
        s.capsule = cap;

        if (engine_ == kGpu) {
            std::snprintf(cap, sizeof cap, "Neural Physics  \xC2\xB7  D3D11 compute  \xC2\xB7  %dx%d", W_, H_);
            s.subtitle = cap;
        } else {
            const int thr = ActiveThreads();
            s.subtitle = std::string("Neural Physics  \xC2\xB7  CPU ") + kEngineShort[engine_] +
                         " (" + std::to_string(thr) + (thr == 1 ? " thread)  \xC2\xB7  " : " threads)  \xC2\xB7  ") +
                         std::to_string(W_) + "x" + std::to_string(H_);
        }
    }

    void Reset() override
    {
        rollout_ = false;
        needSeed_ = true;
    }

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
        } else if (k == "prec") {
            if (lv == "fp32" || lv == "0") prec_ = 0;
            else if (lv == "fp16" || lv == "1") prec_ = 1;
            else if (lv == "fp8" || lv == "2") prec_ = 2;
            else if (lv == "fp4" || lv == "3") prec_ = 3;
        } else if (k == "view") {
            if (lv == "split" || lv == "0") viewMode_ = kViewSplit;
            else if (lv == "error" || lv == "1") viewMode_ = kViewError;
            else if (lv == "neural" || lv == "2") viewMode_ = kViewNeural;
            else if (lv == "pde" || lv == "3") viewMode_ = kViewPde;
        } else if (k == "rollout") {
            rollout_ = (std::atoi(v.c_str()) != 0);
        } else if (k == "grid") {
            const int gw = std::atoi(v.c_str());
            if (gw == 192 || lv == "192x192") { gridOpt_ = 0; needSeed_ = true; }
            else if (gw == 256 || lv == "256x256") { gridOpt_ = 1; needSeed_ = true; }
        } else if (k == "threads") {
            singleThread_ = (std::atoi(v.c_str()) == 1);
        }
    }

private:
    static constexpr int kMaxCpuThreads = 32;
    static constexpr int kTrainGroups = 4;     // 4 * 64 = 256 samples per Adam step
    static constexpr float kActScaleFp4 = 0.25f;

    int ActiveThreads() const
    {
        if (singleThread_ || !c_.pool) return 1;
        return std::clamp(c_.pool->Threads(), 1, kMaxCpuThreads);
    }

    static uint32_t Hash32Cpu(uint32_t x)
    {
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        return x;
    }

    static float QuantBitsCpu(float x, float minN, float sub, float invSub, float maxV, uint32_t bias, uint32_t mask)
    {
        uint32_t u;
        std::memcpy(&u, &x, 4);
        const uint32_t sign = u & 0x80000000u;
        const uint32_t au = u & 0x7FFFFFFFu;
        float ax;
        std::memcpy(&ax, &au, 4);
        if (!(ax < 1e30f)) return 0.0f;
        if (ax > maxV) ax = maxV;
        float q;
        if (ax < minN) {
            q = std::nearbyintf(ax * invSub) * sub;
        } else {
            uint32_t nu;
            std::memcpy(&nu, &ax, 4);
            nu = (nu + bias) & mask;
            std::memcpy(&q, &nu, 4);
        }
        uint32_t qu;
        std::memcpy(&qu, &q, 4);
        qu |= sign;
        float out;
        std::memcpy(&out, &qu, 4);
        return out;
    }

    static float QuantValCpu(float x, int mode, float scale)
    {
        if (mode == SurrogateK::kQuantFp16) {
            return QuantBitsCpu(x, 6.103515625e-5f, 5.9604644775390625e-8f, 16777216.0f, 65504.0f, 0x1000u, 0xFFFFE000u);
        }
        if (mode == SurrogateK::kQuantFp8) {
            return QuantBitsCpu(x, 0.015625f, 0.001953125f, 512.0f, 448.0f, 0x80000u, 0xFFF00000u);
        }
        if (mode == SurrogateK::kQuantFp4) {
            const float s = std::max(scale, 1e-6f);
            return QuantBitsCpu(x / s, 1.0f, 0.5f, 2.0f, 6.0f, 0x200000u, 0xFFC00000u) * s;
        }
        return x;
    }

    void QuantizeParamsCpu()
    {
        if (prec_ == SurrogateK::kQuantFp32) {
            paramsQ_ = params_;
            return;
        }
        float m1 = 0.0f, m2 = 0.0f;
        for (int i = 0; i < SurrogateK::kOffW2; ++i) m1 = std::max(m1, std::fabs(params_[i]));
        for (int i = SurrogateK::kOffW2; i < SurrogateK::kTotalParams; ++i) m2 = std::max(m2, std::fabs(params_[i]));
        const float s1 = std::max(m1 / 6.0f, 1e-4f);
        const float s2 = std::max(m2 / 6.0f, 1e-4f);
        for (int i = 0; i < SurrogateK::kTotalParams; ++i) {
            paramsQ_[i] = QuantValCpu(params_[i], prec_, (i < SurrogateK::kOffW2) ? s1 : s2);
        }
    }

    void ReleaseGridBuffers()
    {
        bufUIn_.Release();
        bufVIn_.Release();
        bufUPde_[0].Release(); bufUPde_[1].Release();
        bufVPde_[0].Release(); bufVPde_[1].Release();
        bufUHat_[0].Release(); bufUHat_[1].Release();
        bufVHat_[0].Release(); bufVHat_[1].Release();
        bufMask_.Release();
        bufSrc_.Release();
        bufSinX_.Release(); bufCosX_.Release();
        bufSinY_.Release(); bufCosY_.Release();
        bufGroupErr_.Release();
        bufMseOut_.Release();
        for (int i = 0; i < 4; ++i) Demos::SafeRelease(stagingMse_[i]);
        Demos::SafeRelease(stagingUIn_);
        Demos::SafeRelease(stagingVIn_);
        Demos::SafeRelease(stagingUPde_);
        Demos::SafeRelease(stagingVPde_);
        Demos::SafeRelease(stagingUHat_);
        Demos::SafeRelease(stagingVHat_);
    }

    void ReleaseNetworkBuffers()
    {
        bufParams_.Release();
        bufParamsQ_.Release();
        bufAdamMV_.Release();
        bufGrad_.Release();
        Demos::SafeRelease(stagingParams_);
        Demos::SafeRelease(stagingAdamMV_);
    }

    bool MakeStaging(UINT bytes, ID3D11Buffer** out)
    {
        D3D11_BUFFER_DESC sd = {};
        sd.ByteWidth = bytes;
        sd.Usage = D3D11_USAGE_STAGING;
        sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        return SUCCEEDED(c_.dev->CreateBuffer(&sd, nullptr, out));
    }

    bool AllocateGridResources(int w, int h)
    {
        W_ = w;
        H_ = h;
        const size_t n = (size_t)w * (size_t)h;
        const size_t pad = n + 64;

        uIn_.assign(pad, 0.0f);
        vIn_.assign(pad, 0.0f);
        uPde_[0].assign(pad, 0.0f); uPde_[1].assign(pad, 0.0f);
        vPde_[0].assign(pad, 0.0f); vPde_[1].assign(pad, 0.0f);
        uHat_[0].assign(pad, 0.0f); uHat_[1].assign(pad, 0.0f);
        vHat_[0].assign(pad, 0.0f); vHat_[1].assign(pad, 0.0f);
        mask_.assign(pad, 0.0f);
        srcField_.assign(pad, 0.0f);

        sinX_.assign((size_t)w + 32, 0.0f);
        cosX_.assign((size_t)w + 32, 0.0f);
        sinY_.assign((size_t)h + 32, 0.0f);
        cosY_.assign((size_t)h + 32, 0.0f);
        const float kPi = 3.14159265359f;
        for (int x = 0; x < w; ++x) {
            const float a = kPi * (float)x / (float)w;
            sinX_[x] = std::sin(a);
            cosX_[x] = std::cos(a);
        }
        for (int y = 0; y < h; ++y) {
            const float a = kPi * (float)y / (float)h;
            sinY_[y] = std::sin(a);
            cosY_[y] = std::cos(a);
        }

        ReleaseGridBuffers();
        if (!bufUIn_.Create(c_.dev, sizeof(float), (UINT)n)) return false;
        if (!bufVIn_.Create(c_.dev, sizeof(float), (UINT)n)) return false;
        for (int i = 0; i < 2; ++i) {
            if (!bufUPde_[i].Create(c_.dev, sizeof(float), (UINT)n)) return false;
            if (!bufVPde_[i].Create(c_.dev, sizeof(float), (UINT)n)) return false;
            if (!bufUHat_[i].Create(c_.dev, sizeof(float), (UINT)n)) return false;
            if (!bufVHat_[i].Create(c_.dev, sizeof(float), (UINT)n)) return false;
        }
        if (!bufMask_.Create(c_.dev, sizeof(float), (UINT)n)) return false;
        if (!bufSrc_.Create(c_.dev, sizeof(float), (UINT)n)) return false;
        if (!bufSinX_.Create(c_.dev, sizeof(float), (UINT)w, sinX_.data())) return false;
        if (!bufCosX_.Create(c_.dev, sizeof(float), (UINT)w, cosX_.data())) return false;
        if (!bufSinY_.Create(c_.dev, sizeof(float), (UINT)h, sinY_.data())) return false;
        if (!bufCosY_.Create(c_.dev, sizeof(float), (UINT)h, cosY_.data())) return false;

        const UINT nGx = (UINT)((w + 15) / 16);
        const UINT nGy = (UINT)((h + 15) / 16);
        if (!bufGroupErr_.Create(c_.dev, sizeof(Float2), std::max(1u, nGx * nGy))) return false;
        if (!bufMseOut_.Create(c_.dev, sizeof(Float2), 1)) return false;
        for (int i = 0; i < 4; ++i) {
            if (!MakeStaging(sizeof(Float2), &stagingMse_[i])) return false;
            msePending_[i] = false;
        }
        mseIdx_ = 0;

        const UINT fieldBytes = (UINT)(n * sizeof(float));
        if (!MakeStaging(fieldBytes, &stagingUIn_)) return false;
        if (!MakeStaging(fieldBytes, &stagingVIn_)) return false;
        if (!MakeStaging(fieldBytes, &stagingUPde_)) return false;
        if (!MakeStaging(fieldBytes, &stagingVPde_)) return false;
        if (!MakeStaging(fieldBytes, &stagingUHat_)) return false;
        if (!MakeStaging(fieldBytes, &stagingVHat_)) return false;
        return true;
    }

    bool AllocateNetworkResources()
    {
        params_.assign(SurrogateK::kTotalParams, 0.0f);
        paramsQ_.assign(SurrogateK::kTotalParams, 0.0f);
        adamM_.assign(SurrogateK::kTotalParams, 0.0f);
        adamV_.assign(SurrogateK::kTotalParams, 0.0f);
        adamMVGpu_.assign(SurrogateK::kTotalParams, { 0.0f, 0.0f });

        ReleaseNetworkBuffers();
        if (!bufParams_.Create(c_.dev, sizeof(float), SurrogateK::kTotalParams)) return false;
        if (!bufParamsQ_.Create(c_.dev, sizeof(float), SurrogateK::kTotalParams)) return false;
        if (!bufAdamMV_.Create(c_.dev, sizeof(Float2), SurrogateK::kTotalParams)) return false;
        if (!bufGrad_.Create(c_.dev, sizeof(float), kTrainGroups * SurrogateK::kTotalParams)) return false;

        const UINT pBytes = SurrogateK::kTotalParams * sizeof(float);
        if (!MakeStaging(pBytes, &stagingParams_)) return false;
        if (!MakeStaging(SurrogateK::kTotalParams * sizeof(Float2), &stagingAdamMV_)) return false;
        return true;
    }

    void InitWeights()
    {
        std::fill(params_.begin(), params_.end(), 0.0f);
        std::fill(adamM_.begin(), adamM_.end(), 0.0f);
        std::fill(adamV_.begin(), adamV_.end(), 0.0f);
        adamStep_ = 0;

        // Deterministic Xavier-style init for 16 -> 48 -> 2 residual MLP
        auto rng = [&](uint32_t i) -> float {
            uint32_t h = Hash32Cpu(i + 0xA511E9B3u + (uint32_t)preset_ * 977u);
            return ((float)(h & 0xFFFFu) / 32767.5f) - 1.0f;
        };
        const float s1 = 0.25f;
        const float s2 = 0.035f;
        for (int i = 0; i < SurrogateK::kW1Size; ++i) params_[SurrogateK::kOffW1 + i] = rng((uint32_t)i) * s1;
        for (int i = 0; i < SurrogateK::kW2Size; ++i) params_[SurrogateK::kOffW2 + i] = rng((uint32_t)(10000 + i)) * s2;
        QuantizeParamsCpu();

        std::fill(adamMVGpu_.begin(), adamMVGpu_.end(), Float2{ 0.0f, 0.0f });
        c_.ctx->UpdateSubresource(bufParams_.buf, 0, nullptr, params_.data(), 0, 0);
        c_.ctx->UpdateSubresource(bufParamsQ_.buf, 0, nullptr, paramsQ_.data(), 0, 0);
        c_.ctx->UpdateSubresource(bufAdamMV_.buf, 0, nullptr, adamMVGpu_.data(), 0, 0);
    }

    void SeedPreset(int pIdx)
    {
        preset_ = std::clamp(pIdx, 0, kPresetCount - 1);
        const size_t n = (size_t)W_ * (size_t)H_;
        std::fill(uIn_.begin(), uIn_.end(), 0.0f);
        std::fill(vIn_.begin(), vIn_.end(), 0.0f);
        std::fill(uPde_[0].begin(), uPde_[0].end(), 0.0f);
        std::fill(uPde_[1].begin(), uPde_[1].end(), 0.0f);
        std::fill(vPde_[0].begin(), vPde_[0].end(), 0.0f);
        std::fill(vPde_[1].begin(), vPde_[1].end(), 0.0f);
        std::fill(uHat_[0].begin(), uHat_[0].end(), 0.0f);
        std::fill(uHat_[1].begin(), uHat_[1].end(), 0.0f);
        std::fill(vHat_[0].begin(), vHat_[0].end(), 0.0f);
        std::fill(vHat_[1].begin(), vHat_[1].end(), 0.0f);
        std::fill(mask_.begin(), mask_.end(), 0.0f);

        pdeCur_ = 0;
        hatCur_ = 0;
        simTime_ = 0.0f;
        psnr_ = 10.0f;
        trainSeed_ = 1u;
        for (int i = 0; i < 4; ++i) msePending_[i] = false;

        const float wf = (float)W_;
        const float hf = (float)H_;

        for (int y = 0; y < H_; ++y) {
            for (int x = 0; x < W_; ++x) {
                const size_t idx = (size_t)y * W_ + x;
                const float fx = (float)x;
                const float fy = (float)y;
                float m = (x == 0 || y == 0 || x == W_ - 1 || y == H_ - 1) ? 1.0f : 0.0f;

                if (preset_ == 0) {
                    // Wave Tank: smooth anti-aliased circular scattering barrier
                    const float dx = fx - 0.58f * wf;
                    const float dy = fy - 0.50f * hf;
                    const float r = 0.105f * hf;
                    const float d = std::sqrt(dx * dx + dy * dy) - r;
                    m = std::max(m, std::clamp(0.6f - d, 0.0f, 1.0f));
                } else if (preset_ == 3) {
                    // Double Slit Wave: barrier wall with twin apertures
                    const float wallX = 0.36f * wf;
                    if (std::fabs(fx - wallX) <= 0.015f * wf) {
                        const bool slit1 = std::fabs(fy - 0.36f * hf) <= 0.045f * hf;
                        const bool slit2 = std::fabs(fy - 0.64f * hf) <= 0.045f * hf;
                        if (!slit1 && !slit2) m = 1.0f;
                    }
                } else if (preset_ == 4) {
                    // Precision Drift: three triangular scatterers
                    const float r = 0.055f * hf;
                    const float cx[3] = { 0.52f * wf, 0.68f * wf, 0.68f * wf };
                    const float cy[3] = { 0.50f * hf, 0.34f * hf, 0.66f * hf };
                    for (int k = 0; k < 3; ++k) {
                        const float dx = fx - cx[k], dy = fy - cy[k];
                        const float d = std::sqrt(dx * dx + dy * dy) - r;
                        m = std::max(m, std::clamp(0.6f - d, 0.0f, 1.0f));
                    }
                }
                mask_[idx] = m;

                // Initial rich seed field so training & visualization are active immediately from frame 1
                if (m < 0.5f) {
                    float u0 = 0.0f;
                    if (preset_ == 1) {
                        // Vortex Mixing: initial contrasting dye blobs
                        const float r = 0.14f * wf;
                        const float dA = (fx - 0.32f * wf) * (fx - 0.32f * wf) + (fy - 0.45f * hf) * (fy - 0.45f * hf);
                        const float dB = (fx - 0.68f * wf) * (fx - 0.68f * wf) + (fy - 0.55f * hf) * (fy - 0.55f * hf);
                        u0 = 0.90f * std::exp(-dA / (r * r)) - 0.90f * std::exp(-dB / (r * r));
                    } else if (preset_ == 2) {
                        // Thermal Plume: initial warm plume rising from bottom
                        const float d2 = ((fx - 0.50f * wf) / (0.08f * wf)) * ((fx - 0.50f * wf) / (0.08f * wf))
                                       + ((fy - 0.78f * hf) / (0.10f * hf)) * ((fy - 0.78f * hf) / (0.10f * hf));
                        u0 = 0.85f * std::exp(-d2);
                    } else if (preset_ == 4) {
                        // Precision Drift: initial multi-mode standing interference pattern
                        const float nx = fx / wf, ny = fy / hf;
                        u0 = 0.28f * std::sin(18.0f * nx) * std::cos(14.0f * ny) * std::exp(-((nx - 0.4f) * (nx - 0.4f) + (ny - 0.5f) * (ny - 0.5f)) * 5.0f);
                    } else {
                        // Wave Tank / Double Slit: initial smooth wave pulse
                        const float sx = (preset_ == 0) ? 0.22f * wf : 0.16f * wf;
                        const float sy = 0.50f * hf;
                        const float r = 0.055f * wf;
                        const float d2 = (fx - sx) * (fx - sx) + (fy - sy) * (fy - sy);
                        u0 = 0.32f * std::exp(-d2 / (r * r));
                    }
                    uIn_[idx] = u0;
                    uPde_[0][idx] = u0;
                    uHat_[0][idx] = u0;
                }
            }
        }

        InitWeights();

        // Warm-start 24 quick PDE + Adam steps on CPU so the surrogate starts responsive and converges cleanly
        for (int w = 0; w < 24; ++w) {
            simTime_ += 0.05f;
            GenSourceCpu();
            std::memcpy(uIn_.data(), uPde_[pdeCur_].data(), n * sizeof(float));
            std::memcpy(vIn_.data(), vPde_[pdeCur_].data(), n * sizeof(float));
            for (int s = 0; s < pdeSubsteps_; ++s) PdeStepCpu();
            TrainAdamCpu(4);
        }
        std::memcpy(uHat_[hatCur_].data(), uPde_[pdeCur_].data(), n * sizeof(float));
        std::memcpy(vHat_[hatCur_].data(), vPde_[pdeCur_].data(), n * sizeof(float));

        UploadAllToGpu();
    }

    void UploadAllToGpu()
    {
        const UINT nBytes = (UINT)(W_ * H_ * sizeof(float));
        D3D11_BOX box = { 0, 0, 0, nBytes, 1, 1 };
        c_.ctx->UpdateSubresource(bufMask_.buf, 0, &box, mask_.data(), 0, 0);
        c_.ctx->UpdateSubresource(bufUIn_.buf, 0, &box, uIn_.data(), 0, 0);
        c_.ctx->UpdateSubresource(bufVIn_.buf, 0, &box, vIn_.data(), 0, 0);
        c_.ctx->UpdateSubresource(bufUPde_[pdeCur_].buf, 0, &box, uPde_[pdeCur_].data(), 0, 0);
        c_.ctx->UpdateSubresource(bufVPde_[pdeCur_].buf, 0, &box, vPde_[pdeCur_].data(), 0, 0);
        c_.ctx->UpdateSubresource(bufUHat_[hatCur_].buf, 0, &box, uHat_[hatCur_].data(), 0, 0);
        c_.ctx->UpdateSubresource(bufVHat_[hatCur_].buf, 0, &box, vHat_[hatCur_].data(), 0, 0);

        for (int i = 0; i < SurrogateK::kTotalParams; ++i) adamMVGpu_[i] = { adamM_[i], adamV_[i] };
        c_.ctx->UpdateSubresource(bufParams_.buf, 0, nullptr, params_.data(), 0, 0);
        c_.ctx->UpdateSubresource(bufParamsQ_.buf, 0, nullptr, paramsQ_.data(), 0, 0);
        c_.ctx->UpdateSubresource(bufAdamMV_.buf, 0, nullptr, adamMVGpu_.data(), 0, 0);
    }

    void ReadbackAllFromGpu()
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
        copyBuf(stagingUIn_,  bufUIn_.buf,  uIn_.data(),  n * sizeof(float));
        copyBuf(stagingVIn_,  bufVIn_.buf,  vIn_.data(),  n * sizeof(float));
        copyBuf(stagingUPde_, bufUPde_[pdeCur_].buf, uPde_[pdeCur_].data(), n * sizeof(float));
        copyBuf(stagingVPde_, bufVPde_[pdeCur_].buf, vPde_[pdeCur_].data(), n * sizeof(float));
        copyBuf(stagingUHat_, bufUHat_[hatCur_].buf, uHat_[hatCur_].data(), n * sizeof(float));
        copyBuf(stagingVHat_, bufVHat_[hatCur_].buf, vHat_[hatCur_].data(), n * sizeof(float));

        copyBuf(stagingParams_, bufParams_.buf, params_.data(), SurrogateK::kTotalParams * sizeof(float));
        copyBuf(stagingAdamMV_, bufAdamMV_.buf, adamMVGpu_.data(), SurrogateK::kTotalParams * sizeof(Float2));
        for (int i = 0; i < SurrogateK::kTotalParams; ++i) {
            adamM_[i] = adamMVGpu_[i].x;
            adamV_[i] = adamMVGpu_[i].y;
        }
        QuantizeParamsCpu();
    }

    void SwitchEngine(int target)
    {
        if (target == engine_) return;
        if (engine_ == kGpu && target != kGpu) {
            ReadbackAllFromGpu();
        } else if (engine_ != kGpu && target == kGpu) {
            UploadAllToGpu();
        }
        engine_ = target;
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
        userPulseActive_ = false;
        if (!a.input.hover) return;

        if (a.input.wheel != 0.0f) {
            brushRadius_ = std::clamp(brushRadius_ + a.input.wheel * 1.2f, 3.0f, 24.0f);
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
            if (a.input.down[0] || a.input.down[1]) {
                userPulseActive_ = true;
                userPulseSign_ = a.input.down[1] ? -1.0f : 1.0f;
            }
        }
    }

    SimCB BuildSimCB() const
    {
        SimCB cb = {};
        cb.gridW = (uint32_t)W_;
        cb.gridH = (uint32_t)H_;
        cb.outW = (uint32_t)curW_;
        cb.outH = (uint32_t)curH_;

        cb.preset = (uint32_t)preset_;
        cb.viewMode = (uint32_t)viewMode_;
        cb.quantMode = (uint32_t)prec_;
        cb.quantActs = quantActs_ ? 1u : 0u;

        cb.adamStep = adamStep_;
        cb.trainSeed = trainSeed_;
        cb.groupCount = kTrainGroups;
        cb.pdeSubsteps = (uint32_t)pdeSubsteps_;

        cb.simTime = simTime_;
        cb.lr = lr_;
        cb.actScale = kActScaleFp4;
        cb.splitPos = splitPos_;

        cb.exposure = exposure_;
        cb.errorGain = errorGain_;
        cb.pulseAmp = pulseAmp_;
        cb.showRim = showRim_ ? 1.0f : 0.0f;

        cb.tankX0 = tankX0_;
        cb.tankY0 = tankY0_;
        cb.tankX1 = tankX1_;
        cb.tankY1 = tankY1_;

        cb.cursorGx = cursorGx_;
        cb.cursorGy = cursorGy_;
        cb.cursorRadius = brushRadius_;
        cb.cursorActive = cursorActive_ ? 1.0f : 0.0f;

        cb.userPulseActive = userPulseActive_ ? 1.0f : 0.0f;
        cb.userPulseSign = userPulseSign_;
        return cb;
    }

    // -----------------------------------------------------------------------------------------------
    // GPU Compute Execution
    // -----------------------------------------------------------------------------------------------
    void StepGpu(const Demos::FrameArgs& a)
    {
        simTime_ += std::min(a.dt, 0.05f) * 3.0f;
        SimCB cb = BuildSimCB();
        simCb_.Update(c_.ctx, cb);

        // 1. Generate external source / cursor pulse field
        Demos::Dispatch(c_.ctx, csGenSource_,
                        { { nullptr, nullptr, bufMask_.srv }, { bufSrc_.uav }, { simCb_.buf } },
                        (UINT)W_, (UINT)H_, 1, 16, 16, 1);

        // 2. Snapshot PDE state before advancing so training pairs (state(t) -> state(t+1)) match
        c_.ctx->CopyResource(bufUIn_.buf, bufUPde_[pdeCur_].buf);
        c_.ctx->CopyResource(bufVIn_.buf, bufVPde_[pdeCur_].buf);

        // 3. Advance Ground-Truth PDE
        for (int s = 0; s < pdeSubsteps_; ++s) {
            const int nxt = pdeCur_ ^ 1;
            Demos::Dispatch(c_.ctx, csPdeStep_,
                            { { bufUPde_[pdeCur_].srv, bufVPde_[pdeCur_].srv, bufMask_.srv, bufSrc_.srv },
                              { bufUPde_[nxt].uav, bufVPde_[nxt].uav },
                              { simCb_.buf } },
                            (UINT)W_, (UINT)H_, 1, 16, 16, 1);
            pdeCur_ = nxt;
        }

        // 4. Online Adam Training (disabled during Autoregressive Rollout)
        if (!rollout_) {
            for (int step = 0; step < trainSteps_; ++step) {
                ++adamStep_;
                ++trainSeed_;
                cb.adamStep = adamStep_;
                cb.trainSeed = trainSeed_;
                simCb_.Update(c_.ctx, cb);

                Demos::Dispatch(c_.ctx, csQuantParams_,
                                { {},
                                  { nullptr, nullptr, nullptr, bufParams_.uav, bufParamsQ_.uav },
                                  { simCb_.buf } },
                                64, 1, 1, 64, 1, 1);

                Demos::Dispatch(c_.ctx, csTrainGrad_,
                                { { bufUIn_.srv, bufVIn_.srv, bufMask_.srv, bufSrc_.srv, bufParamsQ_.srv,
                                    bufUPde_[pdeCur_].srv, bufVPde_[pdeCur_].srv,
                                    bufSinX_.srv, bufCosX_.srv, bufSinY_.srv, bufCosY_.srv },
                                  { nullptr, nullptr, bufGrad_.uav },
                                  { simCb_.buf } },
                                kTrainGroups * 64u, 1, 1, 64, 1, 1);

                Demos::Dispatch(c_.ctx, csAdamUpdate_,
                                { { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                    nullptr, nullptr, nullptr, nullptr, bufGrad_.srv },
                                  { nullptr, nullptr, nullptr, bufParams_.uav, nullptr, bufAdamMV_.uav },
                                  { simCb_.buf } },
                                (UINT)SurrogateK::kTotalParams, 1, 1, 64, 1, 1);
            }
        }

        // Ensure latest quantized weights are materialized for selected precision
        Demos::Dispatch(c_.ctx, csQuantParams_,
                        { {},
                          { nullptr, nullptr, nullptr, bufParams_.uav, bufParamsQ_.uav },
                          { simCb_.buf } },
                        64, 1, 1, 64, 1, 1);

        // 5. Full-Grid Neural Surrogate Forward Inference (timed)
        const int hatIn  = hatCur_;
        const int hatOut = hatCur_ ^ 1;
        ID3D11ShaderResourceView* inferUIn = rollout_ ? bufUHat_[hatIn].srv : bufUIn_.srv;
        ID3D11ShaderResourceView* inferVIn = rollout_ ? bufVHat_[hatIn].srv : bufVIn_.srv;

        timer_.Begin(c_.ctx);
        Demos::Dispatch(c_.ctx, csInfer_,
                        { { inferUIn, inferVIn, bufMask_.srv, bufSrc_.srv, bufParamsQ_.srv,
                            bufUPde_[pdeCur_].srv, nullptr,
                            bufSinX_.srv, bufCosX_.srv, bufSinY_.srv, bufCosY_.srv },
                          { bufUHat_[hatOut].uav, bufVHat_[hatOut].uav, nullptr, nullptr,
                            nullptr, nullptr, bufGroupErr_.uav },
                          { simCb_.buf } },
                        (UINT)W_, (UINT)H_, 1, 16, 16, 1);
        timer_.End(c_.ctx);
        hatCur_ = hatOut;

        const double ms = timer_.Ms();
        if (ms > 0.0) {
            lastInferMs_ = lastInferMs_ > 0.0 ? (lastInferMs_ * 0.70 + ms * 0.30) : ms;
        }

        // 6. Reduce MSE & read back asynchronously via 4-slot staging ring (zero GPU stall)
        Demos::Dispatch(c_.ctx, csReduceMse_,
                        { { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                            nullptr, nullptr, nullptr, nullptr, nullptr, bufGroupErr_.srv },
                          { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, bufMseOut_.uav },
                          { simCb_.buf } },
                        256, 1, 1, 256, 1, 1);

        D3D11_BOX errBox = { 0, 0, 0, sizeof(Float2), 1, 1 };
        c_.ctx->CopySubresourceRegion(stagingMse_[mseIdx_], 0, 0, 0, 0, bufMseOut_.buf, 0, &errBox);
        msePending_[mseIdx_] = true;
        mseIdx_ = (mseIdx_ + 1) & 3;
        if (msePending_[mseIdx_]) {
            D3D11_MAPPED_SUBRESOURCE m = {};
            if (SUCCEEDED(c_.ctx->Map(stagingMse_[mseIdx_], 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &m))) {
                const Float2* res = static_cast<const Float2*>(m.pData);
                if (res->y > 0.5f) {
                    const float mse = res->x / res->y;
                    psnr_ = 10.0f * std::log10(1.0f / std::max(mse, 1e-10f));
                }
                c_.ctx->Unmap(stagingMse_[mseIdx_], 0);
                msePending_[mseIdx_] = false;
            }
        }
    }

    // -----------------------------------------------------------------------------------------------
    // CPU Simulation, Online Adam Training & Vectorized SIMD Inference
    // -----------------------------------------------------------------------------------------------
    void GenSourceCpu()
    {
        const float wf = (float)W_;
        const float hf = (float)H_;
        const float rPulse = std::max(brushRadius_ * 0.6f, 2.5f);
        const float cutPulse = rPulse * rPulse * 6.25f;

        for (int y = 0; y < H_; ++y) {
            const float fy = (float)y;
            const size_t row = (size_t)y * W_;
            for (int x = 0; x < W_; ++x) {
                const float fx = (float)x;
                float src = 0.0f;
                if (preset_ == 0) {
                    const float sx = 0.22f * wf, sy = 0.50f * hf, r = 0.032f * wf;
                    const float d2 = (fx - sx) * (fx - sx) + (fy - sy) * (fy - sy);
                    src = 0.14f * std::exp(-d2 / (r * r)) * std::sin(simTime_ * 5.6f);
                } else if (preset_ == 1) {
                    const float r = 0.055f * wf;
                    const float d2A = (fx - 0.30f * wf) * (fx - 0.30f * wf) + (fy - 0.42f * hf) * (fy - 0.42f * hf);
                    const float d2B = (fx - 0.70f * wf) * (fx - 0.70f * wf) + (fy - 0.58f * hf) * (fy - 0.58f * hf);
                    const float mod = 0.65f + 0.35f * std::sin(simTime_ * 1.4f);
                    src = (0.045f * std::exp(-d2A / (r * r)) - 0.045f * std::exp(-d2B / (r * r))) * mod;
                } else if (preset_ == 2) {
                    const float sx = 0.50f * wf + 0.045f * wf * std::sin(simTime_ * 2.1f);
                    const float sy = 0.87f * hf, rx = 0.055f * wf, ry = 0.025f * hf;
                    const float d2 = ((fx - sx) * (fx - sx)) / (rx * rx) + ((fy - sy) * (fy - sy)) / (ry * ry);
                    src = 0.085f * std::exp(-d2);
                } else if (preset_ == 3) {
                    const float dx = fx - 0.12f * wf;
                    const float dy = (fy - 0.50f * hf) / (0.36f * hf);
                    const float envX = std::exp(-(dx * dx) / (0.015f * wf * 0.015f * wf));
                    const float envY = std::exp(-(dy * dy * dy * dy));
                    src = 0.13f * envX * envY * std::sin(simTime_ * 6.4f);
                } else {
                    const float r = 0.028f * wf;
                    const float d2A = (fx - 0.24f * wf) * (fx - 0.24f * wf) + (fy - 0.36f * hf) * (fy - 0.36f * hf);
                    const float d2B = (fx - 0.24f * wf) * (fx - 0.24f * wf) + (fy - 0.64f * hf) * (fy - 0.64f * hf);
                    src = 0.16f * std::exp(-d2A / (r * r)) * std::sin(simTime_ * 7.8f)
                        - 0.16f * std::exp(-d2B / (r * r)) * std::cos(simTime_ * 7.8f);
                }
                if (userPulseActive_) {
                    const float dx = fx - cursorGx_;
                    const float dy = fy - cursorGy_;
                    const float d2 = dx * dx + dy * dy;
                    if (d2 < cutPulse) {
                        src += userPulseSign_ * pulseAmp_ * 0.35f * std::exp(-d2 / (rPulse * rPulse));
                    }
                }
                srcField_[row + x] = src * (1.0f - mask_[row + x]);
            }
        }
    }

    void PdeStepCpu()
    {
        const int srcIdx = pdeCur_;
        const int dstIdx = pdeCur_ ^ 1;
        const float* uS = uPde_[srcIdx].data();
        const float* vS = vPde_[srcIdx].data();
        float* uD = uPde_[dstIdx].data();
        float* vD = vPde_[dstIdx].data();
        const float kPi = 3.14159265f;

        for (int y = 0; y < H_; ++y) {
            const size_t row = (size_t)y * W_;
            for (int x = 0; x < W_; ++x) {
                const size_t idx = row + x;
                if (x == 0 || y == 0 || x == W_ - 1 || y == H_ - 1) {
                    uD[idx] = 0.0f;
                    vD[idx] = 0.0f;
                    continue;
                }
                const float keep = 1.0f - mask_[idx];
                if (keep <= 0.01f) {
                    uD[idx] = 0.0f;
                    vD[idx] = 0.0f;
                    continue;
                }

                const float uNW = uS[idx - W_ - 1], uN = uS[idx - W_], uNE = uS[idx - W_ + 1];
                const float uW  = uS[idx - 1],      uC = uS[idx],      uE  = uS[idx + 1];
                const float uSW = uS[idx + W_ - 1], uS_ = uS[idx + W_], uSE = uS[idx + W_ + 1];
                const float vC  = vS[idx];
                const float src = srcField_[idx];

                const float lap9 = (4.0f * (uN + uS_ + uW + uE) + (uNW + uNE + uSW + uSE) - 20.0f * uC) * (1.0f / 6.0f);
                const float edgeD = (float)std::min({ x, W_ - 1 - x, y, H_ - 1 - y });
                const float sponge = (edgeD < 10.0f) ? (0.91f + 0.09f * (edgeD / 10.0f)) : 1.0f;

                float uNext = uC;
                float vNext = vC;
                if (preset_ == 0 || preset_ == 3) {
                    const float damp = (preset_ == 0 ? 0.996f : 0.997f) * sponge;
                    vNext = damp * (vC + 0.22f * lap9) + src * 0.5f;
                    uNext = uC + vNext;
                } else if (preset_ == 1) {
                    const float nx = (float)x / (float)W_;
                    const float ny = (float)y / (float)H_;
                    const float vx = -0.38f * std::sin(kPi * nx) * std::cos(kPi * ny) + 0.14f * std::sin(2.0f * kPi * nx) * std::cos(2.0f * kPi * ny);
                    const float vy =  0.38f * std::cos(kPi * nx) * std::sin(kPi * ny) - 0.14f * std::cos(2.0f * kPi * nx) * std::sin(2.0f * kPi * ny);
                    const float dux = (vx >= 0.0f) ? (uC - uW) : (uE - uC);
                    const float duy = (vy >= 0.0f) ? (uC - uN) : (uS_ - uC);
                    uNext = (uC - 0.55f * (vx * dux + vy * duy) + 0.025f * lap9) * 0.997f * sponge + src * 0.5f;
                    vNext = uNext - uC;
                } else if (preset_ == 2) {
                    const float buoy = std::clamp(uC + 0.12f, 0.0f, 1.3f);
                    const float vyEff = -0.42f * buoy;
                    const float vxEff = 0.24f * vC;
                    const float dux = (vxEff >= 0.0f) ? (uC - uW) : (uE - uC);
                    const float duy = (vyEff >= 0.0f) ? (uC - uN) : (uS_ - uC);
                    uNext = (uC - 0.65f * (vxEff * dux + vyEff * duy) + 0.032f * lap9) * 0.993f * sponge + src * 0.5f;
                    const float vLap = vS[idx - 1] + vS[idx + 1] + vS[idx - W_] + vS[idx + W_] - 4.0f * vC;
                    vNext = (0.95f * vC + 0.09f * (uE - uW) + 0.04f * vLap) * sponge;
                } else {
                    const float damp = 0.995f * sponge;
                    const float nonlin = -0.025f * uC * uC * uC;
                    vNext = damp * (vC + 0.23f * lap9 + nonlin) + src * 0.5f;
                    uNext = uC + vNext;
                }
                uD[idx] = std::clamp(uNext * keep, -2.5f, 2.5f);
                vD[idx] = std::clamp(vNext * keep, -2.5f, 2.5f);
            }
        }
        pdeCur_ = dstIdx;
    }

    void TrainAdamCpu(int nSteps)
    {
        float grad[SurrogateK::kTotalParams];
        const int batchSize = kTrainGroups * 64;
        const float invB = 1.0f / (float)batchSize;
        const float* uP = uPde_[pdeCur_].data();
        const float* vP = vPde_[pdeCur_].data();
        const bool qActs = (prec_ != SurrogateK::kQuantFp32) && quantActs_;

        for (int step = 0; step < nSteps; ++step) {
            ++adamStep_;
            ++trainSeed_;
            QuantizeParamsCpu();
            std::memset(grad, 0, sizeof(grad));

            for (int s = 0; s < batchSize; ++s) {
                uint32_t h = Hash32Cpu(trainSeed_ * 747796405u + (uint32_t)s * 2891336453u + 17u);
                int x = 1 + (int)(h % (uint32_t)(W_ - 2));
                int y = 1 + (int)((h >> 16) % (uint32_t)(H_ - 2));
                size_t idx = (size_t)y * W_ + x;
                if (mask_[idx] > 0.5f) {
                    const uint32_t h2 = Hash32Cpu(h ^ 0x9e3779b9u);
                    x = 1 + (int)(h2 % (uint32_t)(W_ - 2));
                    y = 1 + (int)((h2 >> 16) % (uint32_t)(H_ - 2));
                    idx = (size_t)y * W_ + x;
                }

                float xf[16];
                xf[0]  = uIn_[idx - W_ - 1]; xf[1] = uIn_[idx - W_]; xf[2] = uIn_[idx - W_ + 1];
                xf[3]  = uIn_[idx - 1];      xf[4] = uIn_[idx];      xf[5] = uIn_[idx + 1];
                xf[6]  = uIn_[idx + W_ - 1]; xf[7] = uIn_[idx + W_]; xf[8] = uIn_[idx + W_ + 1];
                xf[9]  = vIn_[idx];
                xf[10] = mask_[idx];
                xf[11] = sinX_[x];
                xf[12] = cosX_[x];
                xf[13] = sinY_[y];
                xf[14] = cosY_[y];
                xf[15] = srcField_[idx];

                const float uCenterOrig = xf[4];
                const float vCenterOrig = xf[9];
                const float keep = 1.0f - xf[10];
                if (qActs) {
                    for (int k = 0; k < SurrogateK::kInDim; ++k) {
                        xf[k] = QuantValCpu(xf[k], prec_, kActScaleFp4);
                    }
                }

                float zBuf[SurrogateK::kHidden];
                float aBuf[SurrogateK::kHidden];
                float out0 = paramsQ_[SurrogateK::kOffB2];
                float out1 = paramsQ_[SurrogateK::kOffB2 + 1];

                for (int j = 0; j < SurrogateK::kHidden; ++j) {
                    const float* wj = paramsQ_.data() + SurrogateK::kOffW1 + j * SurrogateK::kInDim;
                    float z = paramsQ_[SurrogateK::kOffB1 + j];
                    for (int k = 0; k < SurrogateK::kInDim; ++k) z += wj[k] * xf[k];
                    zBuf[j] = z;
                    const float nz = std::clamp(-z, -20.0f, 20.0f);
                    float a = z / (1.0f + std::exp(nz));
                    if (qActs) a = QuantValCpu(a, prec_, kActScaleFp4);
                    aBuf[j] = a;
                    out0 += paramsQ_[SurrogateK::kOffW2 + j] * a;
                    out1 += paramsQ_[SurrogateK::kOffW2 + SurrogateK::kHidden + j] * a;
                }

                const float dOut0 = std::clamp((out0 - (uP[idx] - uCenterOrig)) * keep, -1.5f, 1.5f) * invB;
                const float dOut1 = std::clamp((out1 - (vP[idx] - vCenterOrig)) * keep, -1.5f, 1.5f) * invB;

                grad[SurrogateK::kOffB2]     += dOut0;
                grad[SurrogateK::kOffB2 + 1] += dOut1;
                for (int j = 0; j < SurrogateK::kHidden; ++j) {
                    grad[SurrogateK::kOffW2 + j]                        += dOut0 * aBuf[j];
                    grad[SurrogateK::kOffW2 + SurrogateK::kHidden + j]  += dOut1 * aBuf[j];

                    const float w20 = paramsQ_[SurrogateK::kOffW2 + j];
                    const float w21 = paramsQ_[SurrogateK::kOffW2 + SurrogateK::kHidden + j];
                    const float nz = std::clamp(-zBuf[j], -20.0f, 20.0f);
                    const float sig = 1.0f / (1.0f + std::exp(nz));
                    const float dAct = sig * (1.0f + zBuf[j] * (1.0f - sig));
                    const float dz = (dOut0 * w20 + dOut1 * w21) * dAct;

                    grad[SurrogateK::kOffB1 + j] += dz;
                    float* gwj = grad + SurrogateK::kOffW1 + j * SurrogateK::kInDim;
                    for (int k = 0; k < SurrogateK::kInDim; ++k) gwj[k] += dz * xf[k];
                }
            }

            const float t = (float)std::max(1u, adamStep_);
            const float b1Corr = std::max(1.0f - std::pow(0.9f, t), 1e-4f);
            const float b2Corr = std::max(1.0f - std::pow(0.999f, t), 1e-4f);
            for (int i = 0; i < SurrogateK::kTotalParams; ++i) {
                const float g = std::clamp(grad[i], -2.0f, 2.0f);
                adamM_[i] = 0.9f * adamM_[i] + 0.1f * g;
                adamV_[i] = 0.999f * adamV_[i] + 0.001f * g * g;
                const float mHat = adamM_[i] / b1Corr;
                const float vHat = adamV_[i] / b2Corr;
                params_[i] = std::clamp(params_[i] - lr_ * mHat / (std::sqrt(vHat) + 1e-8f), -4.0f, 4.0f);
            }
        }
        QuantizeParamsCpu();
    }

    void DispatchInferCpu()
    {
        const SurrogateK::InferRowsFn inferFn =
            (engine_ == kAvx512 && avail_[kAvx512]) ? &SurrogateK::InferRowsAvx512 :
            (engine_ == kAvx2   && avail_[kAvx2])   ? &SurrogateK::InferRowsAvx2   :
                                                      &SurrogateK::InferRowsScalar;

        const int hatIn  = hatCur_;
        const int hatOut = hatCur_ ^ 1;

        SurrogateK::InferView view = {};
        view.w = W_;
        view.h = H_;
        view.uIn = rollout_ ? uHat_[hatIn].data() : uIn_.data();
        view.vIn = rollout_ ? vHat_[hatIn].data() : vIn_.data();
        view.mask = mask_.data();
        view.srcField = srcField_.data();
        view.uRef = uPde_[pdeCur_].data();
        view.sinX = sinX_.data();
        view.cosX = cosX_.data();
        view.sinY = sinY_.data();
        view.cosY = cosY_.data();
        view.paramsQ = paramsQ_.data();
        view.uOut = uHat_[hatOut].data();
        view.vOut = vHat_[hatOut].data();
        view.quantMode = prec_;
        view.actScale = kActScaleFp4;
        view.quantActs = quantActs_;

        const int nThreads = ActiveThreads();
        const int nTiles = (nThreads > 1 && c_.pool) ? std::min(nThreads, std::max(1, (H_ - 2) / 8)) : 1;

        double totalSse = 0.0;
        int totalCnt = 0;

        const double t0 = NowMs();
        if (nTiles <= 1) {
            view.outSse = &totalSse;
            view.outCount = &totalCnt;
            inferFn(view, 1, H_ - 1);
        } else {
            double tileSse[kMaxCpuThreads] = {};
            int tileCnt[kMaxCpuThreads] = {};
            c_.pool->Start(nTiles, [&](int tile, int) {
                const int ry0 = 1 + (int)((long long)(H_ - 2) * tile / nTiles);
                const int ry1 = 1 + (int)((long long)(H_ - 2) * (tile + 1) / nTiles);
                SurrogateK::InferView lv = view;
                lv.outSse = &tileSse[tile];
                lv.outCount = &tileCnt[tile];
                inferFn(lv, ry0, ry1);
            });
            c_.pool->Wait();
            for (int t = 0; t < nTiles; ++t) {
                totalSse += tileSse[t];
                totalCnt += tileCnt[t];
            }
        }
        const double t1 = NowMs();
        const double dtMs = t1 - t0;
        lastInferMs_ = lastInferMs_ > 0.0 ? (lastInferMs_ * 0.65 + dtMs * 0.35) : dtMs;

        hatCur_ = hatOut;
        if (totalCnt > 0) {
            const float mse = (float)(totalSse / (double)totalCnt);
            psnr_ = 10.0f * std::log10(1.0f / std::max(mse, 1e-10f));
        }
    }

    void StepCpu(const Demos::FrameArgs& a)
    {
        const size_t n = (size_t)W_ * (size_t)H_;
        simTime_ += std::min(a.dt, 0.05f) * 3.0f;
        GenSourceCpu();

        std::memcpy(uIn_.data(), uPde_[pdeCur_].data(), n * sizeof(float));
        std::memcpy(vIn_.data(), vPde_[pdeCur_].data(), n * sizeof(float));
        for (int s = 0; s < pdeSubsteps_; ++s) PdeStepCpu();

        if (!rollout_) {
            TrainAdamCpu(trainSteps_);
        } else {
            QuantizeParamsCpu();
        }
        DispatchInferCpu();
    }

    void RecomputeQuantInferPaused()
    {
        const SimCB cb = BuildSimCB();
        simCb_.Update(c_.ctx, cb);
        if (engine_ == kGpu) {
            Demos::Dispatch(c_.ctx, csQuantParams_,
                            { {},
                              { nullptr, nullptr, nullptr, bufParams_.uav, bufParamsQ_.uav },
                              { simCb_.buf } },
                            64, 1, 1, 64, 1, 1);
            const int hatIn = hatCur_;
            const int hatOut = hatCur_ ^ 1;
            ID3D11ShaderResourceView* inferUIn = rollout_ ? bufUHat_[hatIn].srv : bufUIn_.srv;
            ID3D11ShaderResourceView* inferVIn = rollout_ ? bufVHat_[hatIn].srv : bufVIn_.srv;
            Demos::Dispatch(c_.ctx, csInfer_,
                            { { inferUIn, inferVIn, bufMask_.srv, bufSrc_.srv, bufParamsQ_.srv,
                                bufUPde_[pdeCur_].srv, nullptr,
                                bufSinX_.srv, bufCosX_.srv, bufSinY_.srv, bufCosY_.srv },
                              { bufUHat_[hatOut].uav, bufVHat_[hatOut].uav, nullptr, nullptr,
                                nullptr, nullptr, bufGroupErr_.uav },
                              { simCb_.buf } },
                            (UINT)W_, (UINT)H_, 1, 16, 16, 1);
            hatCur_ = hatOut;
            Demos::Dispatch(c_.ctx, csReduceMse_,
                            { { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                nullptr, nullptr, nullptr, nullptr, nullptr, bufGroupErr_.srv },
                              { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, bufMseOut_.uav },
                              { simCb_.buf } },
                            256, 1, 1, 256, 1, 1);
            D3D11_BOX errBox = { 0, 0, 0, sizeof(Float2), 1, 1 };
            c_.ctx->CopySubresourceRegion(stagingMse_[mseIdx_], 0, 0, 0, 0, bufMseOut_.buf, 0, &errBox);
            msePending_[mseIdx_] = true;
            mseIdx_ = (mseIdx_ + 1) & 3;
            if (msePending_[mseIdx_]) {
                D3D11_MAPPED_SUBRESOURCE m = {};
                if (SUCCEEDED(c_.ctx->Map(stagingMse_[mseIdx_], 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &m))) {
                    const Float2* res = static_cast<const Float2*>(m.pData);
                    if (res->y > 0.5f) {
                        const float mse = res->x / res->y;
                        psnr_ = 10.0f * std::log10(1.0f / std::max(mse, 1e-10f));
                    }
                    c_.ctx->Unmap(stagingMse_[mseIdx_], 0);
                    msePending_[mseIdx_] = false;
                }
            }
        } else {
            QuantizeParamsCpu();
            DispatchInferCpu();
        }
    }

    void RenderFrame()
    {
        if (engine_ != kGpu) {
            const UINT nBytes = (UINT)(W_ * H_ * sizeof(float));
            D3D11_BOX box = { 0, 0, 0, nBytes, 1, 1 };
            c_.ctx->UpdateSubresource(bufUPde_[pdeCur_].buf, 0, &box, uPde_[pdeCur_].data(), 0, 0);
            c_.ctx->UpdateSubresource(bufUHat_[hatCur_].buf, 0, &box, uHat_[hatCur_].data(), 0, 0);
        }

        const SimCB cb = BuildSimCB();
        simCb_.Update(c_.ctx, cb);
        Demos::Dispatch(c_.ctx, csRender_,
                        { { bufUHat_[hatCur_].srv, nullptr, bufMask_.srv, nullptr, nullptr, bufUPde_[pdeCur_].srv },
                          { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, out_.uav },
                          { simCb_.buf } },
                        (UINT)curW_, (UINT)curH_, 1, 8, 8, 1);
    }

    void DrawEngineSelector(float fullWidth)
    {
        const float gap = ImGui::GetStyle().ItemSpacing.x;
        const float bw = (fullWidth - gap * 3.0f) * 0.25f;
        const char* tips[4] = {
            "D3D11 Compute: GPU PDE, online Adam training, and quantized MLP inference.",
            avail_[kAvx512] ? "CPU AVX-512F + FMA: 16 grid cells in parallel per ZMM register across CPU cores."
                            : "CPU AVX-512F: unavailable on this CPU / OS.",
            avail_[kAvx2]   ? "CPU AVX2 + FMA: 8 grid cells in parallel per YMM register across CPU cores."
                            : "CPU AVX2 + FMA: unavailable on this CPU / OS.",
            "CPU Scalar: 1 cell at a time, multi-threaded across CPU cores."
        };
        for (int i = 0; i < 4; ++i) {
            if (i > 0) ImGui::SameLine(0, gap);
            ImGui::PushID(400 + i);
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
    ID3D11ComputeShader *csGenSource_ = nullptr, *csPdeStep_ = nullptr;
    ID3D11ComputeShader *csTrainGrad_ = nullptr, *csAdamUpdate_ = nullptr, *csQuantParams_ = nullptr;
    ID3D11ComputeShader *csInfer_ = nullptr, *csReduceMse_ = nullptr, *csRender_ = nullptr;

    Demos::Buffer bufUIn_, bufVIn_;
    Demos::Buffer bufUPde_[2], bufVPde_[2], bufUHat_[2], bufVHat_[2];
    Demos::Buffer bufMask_, bufSrc_, bufSinX_, bufCosX_, bufSinY_, bufCosY_;
    Demos::Buffer bufParams_, bufParamsQ_, bufAdamMV_, bufGrad_, bufGroupErr_, bufMseOut_;
    ID3D11Buffer* stagingMse_[4] = {};
    bool msePending_[4] = {};
    int mseIdx_ = 0;

    ID3D11Buffer *stagingUIn_ = nullptr, *stagingVIn_ = nullptr;
    ID3D11Buffer *stagingUPde_ = nullptr, *stagingVPde_ = nullptr;
    ID3D11Buffer *stagingUHat_ = nullptr, *stagingVHat_ = nullptr;
    ID3D11Buffer *stagingParams_ = nullptr, *stagingAdamMV_ = nullptr;

    Demos::Tex2D out_;
    Demos::ConstBuf<SimCB> simCb_;
    Demos::GpuTimer timer_;

    std::vector<float> uIn_, vIn_, uPde_[2], vPde_[2], uHat_[2], vHat_[2], mask_, srcField_;
    std::vector<float> sinX_, cosX_, sinY_, cosY_;
    std::vector<float> params_, paramsQ_, adamM_, adamV_;
    std::vector<Float2> adamMVGpu_;

    bool avail_[4] = { true, false, false, true };
    bool gpuFailed_ = false;
    bool hasFrame_ = false;
    bool needSeed_ = true;
    bool needWeightsReset_ = false;

    int engine_ = kGpu;
    int wantEngine_ = kGpu;
    int gridOpt_ = 0; // 192x192 default
    int W_ = 0, H_ = 0;
    int pdeCur_ = 0, hatCur_ = 0;

    int preset_ = 0;
    int prec_ = SurrogateK::kQuantFp32;
    int viewMode_ = kViewSplit;
    bool rollout_ = false;
    bool quantActs_ = true;
    bool showRim_ = true;
    bool singleThread_ = false;

    int trainSteps_ = 6;
    int pdeSubsteps_ = 2;
    float lr_ = 0.0045f;
    float splitPos_ = 0.50f;
    float exposure_ = 1.35f;
    float errorGain_ = 1.00f;
    float brushRadius_ = 10.0f;
    float pulseAmp_ = 1.25f;

    float simTime_ = 0.0f;
    uint32_t adamStep_ = 0;
    uint32_t trainSeed_ = 1;

    float tankX0_ = 0, tankY0_ = 0, tankX1_ = 100, tankY1_ = 100;
    float cursorGx_ = 0, cursorGy_ = 0;
    bool cursorActive_ = false;
    bool userPulseActive_ = false;
    float userPulseSign_ = 1.0f;

    int curW_ = 0, curH_ = 0;
    double lastInferMs_ = 0.0;
    float psnr_ = 10.0f;
};

} // namespace

REGISTER_DEMO(14, "surrogate", SurrogateDemo);
