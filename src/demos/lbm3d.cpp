// 3D Airflow & Smoke Lab: D3Q19 Lattice Boltzmann CFD + volumetric raymarcher on D3D11 compute.
// Clean-room MIT implementation of pull-scheme D3Q19 BGK-LES with half-way obstacle bounce-back,
// RK2 3D smoke advection, and smooth SDF raymarching of 5 aerodynamic presets.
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
#include "demo_ui.h"
#include "../glass_ui.h"

namespace {

constexpr float kPi = 3.14159265359f;

struct GridDef {
    int nx, ny, nz;
    const char* label;
    const char* memLabel;
};

constexpr GridDef kGrids[3] = {
    {  96, 48, 48, "96x48x48",   "~38 MB" },
    { 128, 64, 64, "128x64x64",  "~89 MB" },
    { 160, 80, 80, "160x80x80", "~178 MB" },
};

enum ViewMode { kViewSmoke = 0, kViewVorticity = 1, kViewSpeed = 2, kViewSlice = 3 };
const char* const kViewNames[4] = { "Smoke", "Vorticity", "Speed", "Slice" };

struct PresetDef {
    const char* name;
    const char* tip;
    float u0;
    float tau;
    float aoaDeg;
    float yawDeg;
    float pitchDeg;
    float dist;
    float density;
    float exposure;
    int palette;
    float charLenFrac; // characteristic length as fraction of Ny for Reynolds number
};

const PresetDef kPresets[5] = {
    { "Sphere Wake",
      "3D sphere in a wind tunnel shedding helical and hairpin vortices with twin smoke ribbons.",
      0.130f, 0.520f, 0.0f, -32.0f, 16.0f, 3.00f, 1.45f, 1.25f, 0, 0.29f },
    { "3D Wing",
      "Finite-span NACA cambered airfoil at angle of attack shedding counter-rotating 3D wingtip vortices.",
      0.130f, 0.520f, 16.0f, -36.0f, 22.0f, 2.95f, 1.45f, 1.25f, 0, 0.44f },
    { "Ahmed Body",
      "Classic automotive aerodynamics bluff body above a road plane with 25-deg slanted fastback wake.",
      0.130f, 0.521f, 0.0f, -34.0f, 16.0f, 3.00f, 1.45f, 1.25f, 0, 0.68f },
    { "Jet Plume",
      "High-speed axisymmetric smoke jet bursting from a nozzle into a quiescent chamber with Kelvin-Helmholtz rings.",
      0.125f, 0.521f, 0.0f, -30.0f, 14.0f, 2.95f, 1.55f, 1.30f, 2, 0.19f },
    { "Porous Lattice",
      "Staggered 3D array of vertical and horizontal cylinders braiding multi-scale vortex wakes.",
      0.125f, 0.522f, 0.0f, -32.0f, 18.0f, 3.00f, 1.45f, 1.25f, 1, 0.11f },
};
constexpr int kPresetCount = 5;

struct Tex3D {
    ID3D11Texture3D* tex = nullptr;
    ID3D11ShaderResourceView* srv = nullptr;
    ID3D11UnorderedAccessView* uav = nullptr;
    int w = 0, h = 0, d = 0;

    bool Create(ID3D11Device* dev, int w_, int h_, int d_, DXGI_FORMAT fmt)
    {
        Release();
        w = w_; h = h_; d = d_;
        D3D11_TEXTURE3D_DESC desc = {};
        desc.Width = (UINT)w;
        desc.Height = (UINT)h;
        desc.Depth = (UINT)d;
        desc.MipLevels = 1;
        desc.Format = fmt;
        desc.Usage = D3D11_USAGE_DEFAULT;
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
        if (FAILED(dev->CreateTexture3D(&desc, nullptr, &tex))) { Release(); return false; }
        if (FAILED(dev->CreateShaderResourceView(tex, nullptr, &srv)) ||
            FAILED(dev->CreateUnorderedAccessView(tex, nullptr, &uav))) {
            Release();
            return false;
        }
        return true;
    }

    void Release()
    {
        Demos::SafeRelease(uav);
        Demos::SafeRelease(srv);
        Demos::SafeRelease(tex);
        w = h = d = 0;
    }

    void Clear(ID3D11DeviceContext* ctx, float r = 0, float g = 0, float b = 0, float a = 0)
    {
        if (!uav) return;
        const float v[4] = { r, g, b, a };
        ctx->ClearUnorderedAccessViewFloat(uav, v);
    }
};

struct GpuParams {
    uint32_t nx, ny, nz, stride;
    uint32_t resW, resH;
    float safeCx, safeCy;

    float camPos[4];
    float camRight[4];
    float camUp[4];
    float camForward[4];

    float tanHalfFov;
    float aspect;
    float u0;
    float omega;

    float tau;
    float smagCs;
    uint32_t preset;
    uint32_t viewMode;

    float aoaRad;
    float density;
    float exposure;
    float sliceZ;

    uint32_t stepNum;
    uint32_t smokeInject;
    uint32_t showBox;
    float smokeDt;
};

// ---------------------------------------------------------------------------------------------------
// HLSL Compute Shaders (split into <12 KB chunks to stay well under MSVC string literal limits)
// ---------------------------------------------------------------------------------------------------
const char* kHlslCommon = R"(
cbuffer P : register(b0) {
    uint nx;
    uint ny;
    uint nz;
    uint stride;

    uint resW;
    uint resH;
    float safeCx;
    float safeCy;

    float4 camPos;
    float4 camRight;
    float4 camUp;
    float4 camForward;

    float tanHalfFov;
    float aspect;
    float u0;
    float omega;

    float tau;
    float smagCs;
    uint preset;
    uint viewMode;

    float aoaRad;
    float density;
    float exposure;
    float sliceZ;

    uint stepNum;
    uint smokeInject;
    uint showBox;
    float smokeDt;
};

static const int3 kC[19] = {
    int3( 0,  0,  0),
    int3( 1,  0,  0), int3(-1,  0,  0),
    int3( 0,  1,  0), int3( 0, -1,  0),
    int3( 0,  0,  1), int3( 0,  0, -1),
    int3( 1,  1,  0), int3(-1, -1,  0),
    int3( 1, -1,  0), int3(-1,  1,  0),
    int3( 1,  0,  1), int3(-1,  0, -1),
    int3( 1,  0, -1), int3(-1,  0,  1),
    int3( 0,  1,  1), int3( 0, -1, -1),
    int3( 0,  1, -1), int3( 0, -1,  1)
};

static const float kW[19] = {
    1.0 / 3.0,
    1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0
};

static const uint kOpp[19] = {
    0, 2, 1, 4, 3, 6, 5,
    8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17
};

static const uint kFlipY[19] = {
    0, 1, 2, 4, 3, 5, 6,
    9, 10, 7, 8, 11, 12, 13, 14, 18, 17, 16, 15
};

static const uint kFlipZ[19] = {
    0, 1, 2, 3, 4, 6, 5,
    7, 8, 9, 10, 13, 14, 11, 12, 17, 18, 15, 16
};

float3 VoxelToWorld(int3 pos)
{
    return float3(
        ((pos.x + 0.5) / (float)nx) * 2.0 - 1.0,
        ((pos.y + 0.5) / (float)ny) - 0.5,
        ((pos.z + 0.5) / (float)nz) - 0.5
    );
}

float SdRoundBox(float3 p, float3 b, float r)
{
    float3 q = abs(p) - (b - r);
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0) - r;
}

float SdCylY(float3 p, float2 xz, float r, float halfH)
{
    float d2 = length(p.xz - xz) - r;
    float dy = abs(p.y) - halfH;
    return length(max(float2(d2, dy), 0.0)) + min(max(d2, dy), 0.0) - 0.004;
}

float SdCylZ(float3 p, float2 xy, float r, float halfL)
{
    float d2 = length(p.xy - xy) - r;
    float dz = abs(p.z) - halfL;
    return length(max(float2(d2, dz), 0.0)) + min(max(d2, dz), 0.0) - 0.004;
}

float EvalObstacleSdf(float3 p)
{
    if (preset == 0u) {
        return length(p - float3(-0.42, 0.0, 0.0)) - 0.145;
    } else if (preset == 1u) {
        float3 q = p - float3(-0.36, -0.02, 0.0);
        float ca = cos(aoaRad), sa = sin(aoaRad);
        float lx = q.x * ca - q.y * sa;
        float ly = q.x * sa + q.y * ca;
        const float chord = 0.44;
        float tc = clamp(lx / chord + 0.5, 0.0, 1.0);
        float xc = (tc - 0.5) * chord;
        float halfThick = 5.0 * 0.16 * chord * (0.2969 * sqrt(max(tc, 1e-5)) - 0.1260 * tc
                         - 0.3516 * tc * tc + 0.2843 * tc * tc * tc - 0.1015 * tc * tc * tc * tc);
        float cam = 0.040 * chord * 4.0 * tc * (1.0 - tc);
        float dx = lx - xc;
        float dy = abs(ly - cam) - halfThick;
        float dAir = (abs(dx) < 1e-6 && dy < 0.0) ? dy
                   : (length(float2(dx, max(dy, 0.0))) + min(max(abs(dx), dy), 0.0));
        float dz = abs(q.z) - 0.31;
        return length(max(float2(dAir, dz), 0.0)) + min(max(dAir, dz), 0.0) - 0.008;
    } else if (preset == 2u) {
        float dFloor = p.y - (-0.45);
        float dBox = SdRoundBox(p - float3(-0.28, -0.29, 0.0), float3(0.34, 0.11, 0.14), 0.032);
        float2 slantN = float2(0.422618, 0.906308); // 25 deg fastback
        float dSlant = dot(p.xy - float2(-0.10, -0.18), slantN);
        float dBody = max(dBox, dSlant);
        return min(dBody, dFloor);
    } else if (preset == 3u) {
        float r = length(p.yz);
        float dr = abs(r - 0.1225) - 0.0275;
        float dx = abs(p.x - (-0.84)) - 0.18;
        return length(max(float2(dr, dx), 0.0)) + min(max(dr, dx), 0.0) - 0.005;
    } else {
        float d = 1e6;
        d = min(d, SdCylY(p, float2(-0.58, -0.18), 0.055, 0.36));
        d = min(d, SdCylY(p, float2(-0.58,  0.18), 0.055, 0.36));
        d = min(d, SdCylY(p, float2(-0.34,  0.00), 0.055, 0.36));
        d = min(d, SdCylY(p, float2(-0.10, -0.18), 0.055, 0.36));
        d = min(d, SdCylY(p, float2(-0.10,  0.18), 0.055, 0.36));
        d = min(d, SdCylZ(p, float2(-0.46, -0.16), 0.048, 0.36));
        d = min(d, SdCylZ(p, float2(-0.46,  0.16), 0.048, 0.36));
        d = min(d, SdCylZ(p, float2(-0.22, -0.16), 0.048, 0.36));
        d = min(d, SdCylZ(p, float2(-0.22,  0.16), 0.048, 0.36));
        return d;
    }
}

float Feq(uint q, float rho, float3 u, float u2)
{
    float cu = dot((float3)kC[q], u);
    return kW[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2);
}

float3 InletVelocity(float3 p)
{
    if (preset == 3u) {
        float r = length(p.yz);
        if (r < 0.095) {
            float ang = atan2(p.z, p.y);
            float ph = (float)stepNum * 0.11;
            float prof = smoothstep(0.095, 0.055, r);
            float sw = 0.014 * u0 * prof;
            return float3(u0 * 1.55 * (0.45 + 0.55 * prof),
                          sw * sin(ph + ang * 2.0),
                          sw * cos(ph + ang * 2.0));
        }
        return float3(0.012 * u0, 0.0, 0.0);
    }
    if (preset == 0u) {
        float pertY = 0.018 * u0 * sin((float)stepNum * 0.045 + p.z * 6.0);
        float pertZ = 0.014 * u0 * cos((float)stepNum * 0.037 + p.y * 6.0);
        return float3(u0, pertY, pertZ);
    }
    float pert = (stepNum < 240u) ? (0.015 * u0 * sin(p.y * 8.0 + (float)stepNum * 0.06)) : 0.0;
    return float3(u0, pert, pert * 0.5);
}
)";

const char* kHlslSolver = R"(
StructuredBuffer<float>   fSrc     : register(t0);
Texture3D<float2>         obsTex   : register(t1);
Texture3D<float4>         velRhoIn : register(t2);
Texture3D<float2>         smokeSrc : register(t3);
SamplerState              linClamp : register(s0);

RWStructuredBuffer<float> fDst       : register(u0);
RWTexture3D<float4>       velRhoOut  : register(u1);
RWTexture3D<float2>       smokeDst   : register(u2);
RWTexture3D<float>        vortOut    : register(u3);
RWTexture3D<float2>       obsOut     : register(u4);

[numthreads(8, 4, 4)]
void CSBuildObstacle(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= nx || id.y >= ny || id.z >= nz) return;
    float3 p = VoxelToWorld((int3)id);
    float sdf = EvalObstacleSdf(p);
    float solid = (sdf <= 0.0) ? 1.0 : 0.0;
    obsOut[id] = float2(solid, sdf);
}

[numthreads(8, 4, 4)]
void CSInit(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= nx || id.y >= ny || id.z >= nz) return;
    uint idx = id.x + nx * (id.y + ny * id.z);
    float2 obs = obsTex[id];
    float3 p = VoxelToWorld((int3)id);

    float3 u = float3(0.0, 0.0, 0.0);
    if (obs.x <= 0.5) {
        if (preset == 3u) {
            u = (p.x < -0.68 && length(p.yz) < 0.095) ? float3(u0 * 1.55, 0.0, 0.0) : float3(0.0, 0.0, 0.0);
        } else {
            // Seed slight asymmetric transverse ripple behind obstacle so 3D shedding initiates promptly
            float3 dc = p - float3(-0.32, 0.0, 0.0);
            float bump = exp(-dot(dc, dc) * 14.0) * sin(p.z * 9.0 + p.y * 7.0);
            u = float3(u0, 0.06 * u0 * bump, -0.05 * u0 * bump);
        }
    }

    float u2 = dot(u, u);
    [unroll] for (uint q = 0; q < 19u; ++q) {
        fDst[q * stride + idx] = Feq(q, 1.0, u, u2);
    }
    velRhoOut[id] = float4(u, 1.0);

    float2 sm = float2(0.0, 0.5);
    if (preset == 3u && obs.x <= 0.5 && p.x < -0.66 && length(p.yz) < 0.092) {
        sm = float2(1.0, saturate(1.0 - length(p.yz) / 0.095));
    }
    smokeDst[id] = sm;
    vortOut[id] = 0.0;
}

[numthreads(8, 4, 4)]
void CSStep(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= nx || id.y >= ny || id.z >= nz) return;
    int3 pos = (int3)id;
    uint idx = id.x + nx * (id.y + ny * id.z);
    float2 obs = obsTex[pos];

    if (obs.x > 0.5) {
        [unroll] for (uint q = 0; q < 19u; ++q) fDst[q * stride + idx] = kW[q];
        velRhoOut[pos] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    if (pos.x == 0) {
        float3 p = VoxelToWorld(pos);
        float3 uIn = InletVelocity(p);
        float u2 = dot(uIn, uIn);
        [unroll] for (uint q = 0; q < 19u; ++q) {
            fDst[q * stride + idx] = Feq(q, 1.0, uIn, u2);
        }
        velRhoOut[pos] = float4(uIn, 1.0);
        return;
    }

    if (pos.x == (int)nx - 1) {
        uint srcIdx = (id.x - 1u) + nx * (id.y + ny * id.z);
        float fOut[19];
        float rho = 0.0;
        float3 mom = float3(0.0, 0.0, 0.0);
        [unroll] for (uint q = 0; q < 19u; ++q) {
            float fq = fSrc[q * stride + srcIdx];
            fOut[q] = fq;
            rho += fq;
            mom += (float3)kC[q] * fq;
        }
        rho = clamp(rho, 0.5, 2.0);
        float3 u = mom / rho;
        float u2 = dot(u, u);
        if (u2 > 0.09) { u *= 0.30 * rsqrt(u2); u2 = 0.09; }
        float rhoBlend = lerp(rho, 1.0, 0.25);
        [unroll] for (uint q = 0; q < 19u; ++q) {
            fDst[q * stride + idx] = lerp(fOut[q], Feq(q, rhoBlend, u, u2), 0.35);
        }
        velRhoOut[pos] = float4(u, rhoBlend);
        return;
    }

    // Interior fluid cell: pull-stream with free-slip tunnel walls and half-way obstacle bounce-back
    float f[19];
    float rho = 0.0;
    float3 mom = float3(0.0, 0.0, 0.0);

    [unroll] for (uint q = 0; q < 19u; ++q) {
        int3 nb = pos - kC[q];
        uint qPull = q;
        if (nb.y < 0)             { nb.y = 0;           qPull = kFlipY[qPull]; }
        else if (nb.y >= (int)ny) { nb.y = (int)ny - 1; qPull = kFlipY[qPull]; }
        if (nb.z < 0)             { nb.z = 0;           qPull = kFlipZ[qPull]; }
        else if (nb.z >= (int)nz) { nb.z = (int)nz - 1; qPull = kFlipZ[qPull]; }

        float val;
        if (obsTex[nb].x > 0.5) {
            val = fSrc[kOpp[q] * stride + idx];
        } else {
            uint nbIdx = (uint)nb.x + nx * ((uint)nb.y + ny * (uint)nb.z);
            val = fSrc[qPull * stride + nbIdx];
        }
        f[q] = val;
        rho += val;
        mom += (float3)kC[q] * val;
    }

    if (!isfinite(rho) || rho < 0.25) rho = 1.0;
    rho = clamp(rho, 0.5, 2.0);
    float3 u = mom / rho;
    if (!all(isfinite(u))) u = float3(0.0, 0.0, 0.0);
    float u2 = dot(u, u);
    if (u2 > 0.09) { u *= 0.30 * rsqrt(u2); u2 = 0.09; }

    float feq[19];
    float piXX = 0.0, piYY = 0.0, piZZ = 0.0;
    float piXY = 0.0, piXZ = 0.0, piYZ = 0.0;
    [unroll] for (uint q = 0; q < 19u; ++q) {
        feq[q] = Feq(q, rho, u, u2);
        float fneq = f[q] - feq[q];
        float3 c = (float3)kC[q];
        piXX += fneq * c.x * c.x;
        piYY += fneq * c.y * c.y;
        piZZ += fneq * c.z * c.z;
        piXY += fneq * c.x * c.y;
        piXZ += fneq * c.x * c.z;
        piYZ += fneq * c.y * c.z;
    }

    float Q = piXX * piXX + piYY * piYY + piZZ * piZZ
            + 2.0 * (piXY * piXY + piXZ * piXZ + piYZ * piYZ);
    float tauBase = max(tau, 0.52);
    float tauEff = 0.5 * (tauBase + sqrt(tauBase * tauBase + 25.45584 * smagCs * smagCs * sqrt(max(Q, 0.0)) / rho));
    // Gentle exit sponge on last 3 slices to suppress acoustic reflections
    float sponge = (pos.x >= (int)nx - 3) ? 0.55 : 0.0;
    float om = max(1.0 / max(tauEff, 0.52), sponge);

    [unroll] for (uint q = 0; q < 19u; ++q) {
        float post = lerp(f[q], feq[q], om);
        fDst[q * stride + idx] = post;
    }
    velRhoOut[pos] = float4(u, rho);
}

[numthreads(8, 4, 4)]
void CSSmoke(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= nx || id.y >= ny || id.z >= nz) return;
    int3 pos = (int3)id;
    if (obsTex[pos].x > 0.5) {
        smokeDst[pos] = float2(0.0, 0.5);
        return;
    }

    float3 invDim = 1.0 / float3((float)nx, (float)ny, (float)nz);
    float3 u = velRhoIn[pos].xyz * smokeDt;
    float3 midCoord = (float3)pos + 0.5 - 0.5 * u;
    float3 uMid = velRhoIn.SampleLevel(linClamp, midCoord * invDim, 0).xyz * smokeDt;
    float3 backCoord = (float3)pos + 0.5 - uMid;
    float2 sm = smokeSrc.SampleLevel(linClamp, backCoord * invDim, 0).rg;

    sm.x *= 0.9996;
    if (pos.x >= (int)nx - 2) sm.x *= 0.65;

    if (smokeInject != 0u) {
        float3 p = VoxelToWorld(pos);
        float inj = 0.0;
        float tag = sm.y;

        if (preset == 0u) {
            if (p.x >= -0.97 && p.x <= -0.91) {
                float dA = length(p.yz - float2( 0.072,  0.030));
                float dB = length(p.yz - float2(-0.072, -0.030));
                float rA = smoothstep(0.038, 0.009, dA);
                float rB = smoothstep(0.038, 0.009, dB);
                float sheet = smoothstep(0.016, 0.0, abs(p.y)) * smoothstep(0.14, 0.06, abs(p.z)) * 0.40;
                inj = max(max(rA, rB), sheet);
                if (rA > 0.05 || rB > 0.05 || sheet > 0.05) {
                    tag = (rA + rB > 0.05) ? ((rA * 0.14 + rB * 0.88) / max(rA + rB, 1e-4)) : 0.50;
                }
            }
        } else if (preset == 1u) {
            if (p.x >= -0.97 && p.x <= -0.91) {
                float best = 0.0;
                float bestTag = 0.5;
                [unroll] for (int k = -2; k <= 2; ++k) {
                    float zk = (float)k * 0.145;
                    float d1 = length(p.yz - float2( 0.045, zk));
                    float d2 = length(p.yz - float2(-0.055, zk));
                    float w1 = smoothstep(0.036, 0.010, d1);
                    float w2 = smoothstep(0.036, 0.010, d2);
                    float w = max(w1, w2);
                    if (w > best) {
                        best = w;
                        bestTag = saturate(0.5 + (float)k * 0.18);
                    }
                }
                inj = best;
                if (inj > 0.05) tag = bestTag;
            }
        } else if (preset == 2u) {
            if (p.x >= -0.97 && p.x <= -0.91) {
                float d0 = length(p.yz - float2(-0.20,  0.00));
                float d1 = length(p.yz - float2(-0.28, -0.10));
                float d2 = length(p.yz - float2(-0.28,  0.10));
                float d3 = length(p.yz - float2(-0.39,  0.00));
                float w0 = smoothstep(0.045, 0.012, d0);
                float w1 = smoothstep(0.040, 0.010, d1);
                float w2 = smoothstep(0.040, 0.010, d2);
                float w3 = smoothstep(0.038, 0.010, d3) * 0.75;
                inj = max(max(w0, w1), max(w2, w3));
                if (inj > 0.05) tag = (w0 * 0.18 + w1 * 0.86 + w2 * 0.86 + w3 * 0.50) / max(w0 + w1 + w2 + w3, 1e-4);
            }
        } else if (preset == 3u) {
            float r = length(p.yz);
            if (p.x >= -0.98 && p.x <= -0.66 && r < 0.092) {
                inj = smoothstep(0.092, 0.070, r);
                tag = saturate(1.0 - r / 0.095);
            }
        } else {
            if (p.x >= -0.97 && p.x <= -0.91) {
                float best = 0.0;
                float bestTag = 0.5;
                [unroll] for (int j = -1; j <= 1; ++j) {
                    [unroll] for (int k = -1; k <= 1; ++k) {
                        float d = length(p.yz - float2((float)j * 0.16, (float)k * 0.16));
                        float w = smoothstep(0.040, 0.012, d);
                        if (w > best) {
                            best = w;
                            bestTag = ((j + k) & 1) ? 0.86 : 0.16;
                        }
                    }
                }
                inj = best;
                if (inj > 0.05) tag = bestTag;
            }
        }

        if (inj > 0.001) {
            float a = saturate(inj * 0.85);
            sm.x = max(sm.x, inj);
            sm.y = lerp(sm.y, tag, a);
        }
    }

    smokeDst[pos] = float2(saturate(sm.x), saturate(sm.y));
}

[numthreads(8, 4, 4)]
void CSVorticity(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= nx || id.y >= ny || id.z >= nz) return;
    int3 pos = (int3)id;
    if (pos.x == 0 || pos.x == (int)nx - 1 ||
        pos.y == 0 || pos.y == (int)ny - 1 ||
        pos.z == 0 || pos.z == (int)nz - 1 ||
        obsTex[pos].x > 0.5) {
        vortOut[pos] = 0.0;
        return;
    }

    float3 uxp = velRhoIn[pos + int3(1, 0, 0)].xyz;
    float3 uxm = velRhoIn[pos - int3(1, 0, 0)].xyz;
    float3 uyp = velRhoIn[pos + int3(0, 1, 0)].xyz;
    float3 uym = velRhoIn[pos - int3(0, 1, 0)].xyz;
    float3 uzp = velRhoIn[pos + int3(0, 0, 1)].xyz;
    float3 uzm = velRhoIn[pos - int3(0, 0, 1)].xyz;

    float3 dudx = 0.5 * (uxp - uxm);
    float3 dudy = 0.5 * (uyp - uym);
    float3 dudz = 0.5 * (uzp - uzm);

    float3 curl = float3(
        dudy.z - dudz.y,
        dudz.x - dudx.z,
        dudx.y - dudy.x
    );
    float wallFade = smoothstep(0.004, 0.040, obsTex[pos].y);
    vortOut[pos] = length(curl) * wallFade;
}
)";

const char* kHlslRender = R"(
Texture3D<float>  vortTex   : register(t4);
Texture2D<float4> palTex    : register(t5);

RWTexture2D<float4> outTex  : register(u5);

float3 WorldToUvw(float3 p)
{
    return float3(p.x * 0.5 + 0.5, p.y + 0.5, p.z + 0.5);
}

bool IntersectBox(float3 ro, float3 rd, float3 bmin, float3 bmax, out float t0, out float t1)
{
    float3 inv = 1.0 / (abs(rd) > 1e-6 ? rd : sign(rd) * 1e-6 + 1e-6);
    float3 tA = (bmin - ro) * inv;
    float3 tB = (bmax - ro) * inv;
    float3 tMin = min(tA, tB);
    float3 tMax = max(tA, tB);
    t0 = max(max(tMin.x, tMin.y), tMin.z);
    t1 = min(min(tMax.x, tMax.y), tMax.z);
    return t1 > max(t0, 0.0);
}

float BoxEdgeAlpha(float3 p)
{
    float3 d = min(abs(p - float3(-1.0, -0.5, -0.5)), abs(p - float3(1.0, 0.5, 0.5)));
    float e0 = max(d.x, d.y);
    float e1 = max(d.y, d.z);
    float e2 = max(d.x, d.z);
    float edge = min(e0, min(e1, e2));
    return smoothstep(0.012, 0.0025, edge);
}

float3 SampleNormal(float3 p)
{
    float h = 1.25 / (float)ny;
    float3 invScale = float3(0.5, 1.0, 1.0);
    float dx = obsTex.SampleLevel(linClamp, WorldToUvw(p + float3(h, 0, 0)), 0).y
             - obsTex.SampleLevel(linClamp, WorldToUvw(p - float3(h, 0, 0)), 0).y;
    float dy = obsTex.SampleLevel(linClamp, WorldToUvw(p + float3(0, h, 0)), 0).y
             - obsTex.SampleLevel(linClamp, WorldToUvw(p - float3(0, h, 0)), 0).y;
    float dz = obsTex.SampleLevel(linClamp, WorldToUvw(p + float3(0, 0, h)), 0).y
             - obsTex.SampleLevel(linClamp, WorldToUvw(p - float3(0, 0, h)), 0).y;
    float3 n = float3(dx, dy, dz);
    float len2 = dot(n, n);
    return len2 > 1e-12 ? n * rsqrt(len2) : float3(0.0, 1.0, 0.0);
}

float3 ShadeObstacle(float3 hitPos, float3 rd)
{
    float3 N = SampleNormal(hitPos);
    float3 V = -rd;
    float3 L = normalize(float3(0.45, 0.82, -0.35));
    float3 H = normalize(L + V);

    float ndotl = saturate(dot(N, L));
    float spec = pow(saturate(dot(N, H)), 48.0);
    float fresnel = pow(1.0 - saturate(dot(N, V)), 3.2);
    float skyFill = 0.5 + 0.5 * N.y;

    float shSmoke = smokeSrc.SampleLevel(linClamp, WorldToUvw(hitPos + L * 0.08), 0).x;
    float smokeOcc = exp(-shSmoke * density * 1.1);

    if (preset == 2u && hitPos.y < -0.435) {
        float gx = abs(frac(hitPos.x * 4.0) - 0.5);
        float gz = abs(frac(hitPos.z * 4.0) - 0.5);
        float grid = 1.0 - smoothstep(0.02, 0.05, min(gx, gz));
        float3 floorCol = float3(0.045, 0.058, 0.082) + float3(0.035, 0.055, 0.085) * grid;
        return floorCol * (0.45 + 0.55 * ndotl * smokeOcc);
    }

    float3 baseAlbedo = float3(0.26, 0.31, 0.38);
    float3 col = baseAlbedo * (0.18 + 0.22 * skyFill + 0.85 * ndotl * smokeOcc);
    col += float3(0.95, 0.97, 1.00) * spec * 0.55 * smokeOcc;
    col += float3(0.22, 0.62, 1.00) * fresnel * 0.42;
    return col;
}

float IGN(uint2 p)
{
    return frac(52.9829189 * frac(dot((float2)p, float2(0.06711056, 0.00583715))));
}

float3 ACES(float3 x)
{
    x = max(x, 0.0);
    return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}

[numthreads(8, 8, 1)]
void CSRaymarch(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= resW || id.y >= resH) return;

    float2 uv = (id.xy + 0.5) / float2((float)resW, (float)resH);
    float sx = (uv.x - safeCx) * (2.0 * aspect * tanHalfFov);
    float sy = (safeCy - uv.y) * (2.0 * tanHalfFov);

    float3 ro = camPos.xyz;
    float3 rd = normalize(camForward.xyz + camRight.xyz * sx + camUp.xyz * sy);

    float3 bgTop = float3(0.022, 0.030, 0.052);
    float3 bgBot = float3(0.040, 0.058, 0.095);
    float rad = length(float2((uv.x - safeCx) * aspect, uv.y - safeCy));
    float3 bg = lerp(bgBot, bgTop, smoothstep(0.0, 0.95, rad));

    float tNear, tFar;
    if (!IntersectBox(ro, rd, float3(-1.0, -0.5, -0.5), float3(1.0, 0.5, 0.5), tNear, tFar)) {
        float3 finalCol = pow(ACES(bg * exposure), 1.0 / 2.2);
        outTex[id.xy] = float4(finalCol, 1.0);
        return;
    }

    float tStart = max(tNear, 0.0);
    float boxBackAlpha = (showBox != 0u) ? BoxEdgeAlpha(ro + rd * tFar) : 0.0;
    float boxFrontAlpha = (showBox != 0u && tNear > 0.0) ? BoxEdgeAlpha(ro + rd * tNear) : 0.0;

    float3 accum = bg;
    if (boxBackAlpha > 0.0) {
        accum = lerp(accum, float3(0.18, 0.30, 0.48), boxBackAlpha * 0.35);
    }

    if (viewMode == 3u) {
        // Slice mode: crisp longitudinal XY plane at z = sliceZ + 3D shaded obstacle
        float tSlice = 1e9;
        if (abs(rd.z) > 1e-5) {
            float ts = (sliceZ - ro.z) / rd.z;
            if (ts >= tStart && ts <= tFar) {
                float3 ps = ro + rd * ts;
                if (abs(ps.x) <= 1.001 && abs(ps.y) <= 0.501) tSlice = ts;
            }
        }

        float tLimit = min(tFar, tSlice);
        const uint kObsSteps = 96u;
        float ds = (tLimit - tStart) / (float)kObsSteps;
        float tHit = -1.0;
        float prevSdf = 1.0;
        float prevT = tStart;

        for (uint i = 0; i <= kObsSteps; ++i) {
            float t = tStart + (float)i * ds;
            float3 p = ro + rd * t;
            float sdf = obsTex.SampleLevel(linClamp, WorldToUvw(p), 0).y;
            if (sdf <= 0.0) {
                float a = prevT, b = t;
                [unroll] for (int r = 0; r < 4; ++r) {
                    float m = 0.5 * (a + b);
                    if (obsTex.SampleLevel(linClamp, WorldToUvw(ro + rd * m), 0).y <= 0.0) b = m;
                    else a = m;
                }
                tHit = 0.5 * (a + b);
                break;
            }
            prevSdf = sdf;
            prevT = t;
        }

        if (tHit >= 0.0) {
            accum = ShadeObstacle(ro + rd * tHit, rd);
        } else if (tSlice <= tFar) {
            float3 ps = ro + rd * tSlice;
            float3 uvw = WorldToUvw(ps);
            float3 vel = velRhoIn.SampleLevel(linClamp, uvw, 0).xyz;
            float spd = length(vel);
            float vort = vortTex.SampleLevel(linClamp, uvw, 0);
            float sm = smokeSrc.SampleLevel(linClamp, uvw, 0).x;

            float normSpd = saturate(spd / max(u0 * 1.65, 0.05));
            float3 palCol = palTex.SampleLevel(linClamp, float2(normSpd, 0.5), 0).rgb;
            float contour = 1.0 - smoothstep(0.03, 0.07, abs(frac(normSpd * 10.0) - 0.5));
            float vortGlow = saturate(vort / max(u0 * 0.45, 0.01));
            float3 planeCol = palCol * (0.45 + 0.75 * normSpd) + float3(0.18, 0.28, 0.42) * contour * 0.22;
            planeCol += float3(1.0, 0.85, 0.65) * vortGlow * 0.25 + palCol * sm * 0.25;

            float edgeDist = min(1.0 - abs(ps.x), 0.5 - abs(ps.y));
            float border = smoothstep(0.015, 0.002, edgeDist);
            planeCol = lerp(planeCol, float3(0.55, 0.82, 1.0), border * 0.55);
            accum = planeCol;
        }
    } else {
        // Volumetric raymarch (Smoke / Vorticity / Speed) + exact SDF obstacle shading
        const uint kSteps = 112u;
        float ds = (tFar - tStart) / (float)kSteps;
        float jitter = IGN(id.xy) * ds;
        float3 L = normalize(float3(0.45, 0.82, -0.35));

        float3 volCol = float3(0.0, 0.0, 0.0);
        float transp = 1.0;
        float prevT = tStart;
        bool hitSolid = false;
        float tHit = tFar;

        for (uint i = 0; i < kSteps; ++i) {
            float t = tStart + jitter + (float)i * ds;
            if (t > tFar) break;
            float3 p = ro + rd * t;
            float3 uvw = WorldToUvw(p);

            float sdf = obsTex.SampleLevel(linClamp, uvw, 0).y;
            if (sdf <= 0.0) {
                float a = prevT, b = t;
                [unroll] for (int r = 0; r < 4; ++r) {
                    float m = 0.5 * (a + b);
                    if (obsTex.SampleLevel(linClamp, WorldToUvw(ro + rd * m), 0).y <= 0.0) b = m;
                    else a = m;
                }
                tHit = 0.5 * (a + b);
                hitSolid = true;
                break;
            }
            prevT = t;

            float sigma = 0.0;
            float3 sampleCol = float3(0.0, 0.0, 0.0);

            if (viewMode == 0u) {
                float2 sm = smokeSrc.SampleLevel(linClamp, uvw, 0).rg;
                if (sm.x > 0.003) {
                    sigma = sm.x * density * 7.8;
                    float sh = smokeSrc.SampleLevel(linClamp, WorldToUvw(p + L * 0.065), 0).x;
                    float lightTrans = exp(-sh * density * 2.2);
                    float3 albedo = palTex.SampleLevel(linClamp, float2(saturate(sm.y), 0.5), 0).rgb;
                    float wBoost = saturate(vortTex.SampleLevel(linClamp, uvw, 0) / max(u0 * 0.24, 0.008));
                    float fwd = pow(saturate(dot(rd, L)), 4.0) * 0.35;
                    sampleCol = albedo * (0.28 + 1.10 * lightTrans + fwd + 0.65 * wBoost);
                }
            } else if (viewMode == 1u) {
                float w = vortTex.SampleLevel(linClamp, uvw, 0);
                float wn = saturate(w / max(u0 * 0.22, 0.008));
                float dens = pow(smoothstep(0.20, 0.90, wn), 1.65);
                if (dens > 0.002) {
                    sigma = dens * density * 6.5;
                    float3 albedo = palTex.SampleLevel(linClamp, float2(saturate(wn * 0.95 + 0.05), 0.5), 0).rgb;
                    sampleCol = albedo * (0.45 + 1.15 * wn);
                }
            } else {
                float3 vel = velRhoIn.SampleLevel(linClamp, uvw, 0).xyz;
                float spd = length(vel);
                float sn = saturate(spd / max(u0 * 1.65, 0.05));
                float dev = (preset == 3u) ? smoothstep(0.12, 0.85, sn)
                                           : smoothstep(0.08, 0.58, abs(spd - u0) / max(u0, 0.02));
                if (dev > 0.003) {
                    sigma = dev * density * 3.4;
                    float3 albedo = palTex.SampleLevel(linClamp, float2(sn, 0.5), 0).rgb;
                    sampleCol = albedo * (0.45 + 1.10 * sn);
                }
            }

            if (sigma > 0.001) {
                float stepAlpha = 1.0 - exp(-sigma * ds);
                volCol += transp * stepAlpha * sampleCol;
                transp *= (1.0 - stepAlpha);
                if (transp < 0.012) break;
            }
        }

        if (hitSolid) {
            float3 solidCol = ShadeObstacle(ro + rd * tHit, rd);
            accum = volCol + transp * solidCol;
        } else {
            accum = volCol + transp * accum;
        }
    }

    if (boxFrontAlpha > 0.0) {
        accum = lerp(accum, float3(0.42, 0.68, 0.98), boxFrontAlpha * 0.28);
    }

    float3 outCol = pow(ACES(accum * exposure), 1.0 / 2.2);
    outTex[id.xy] = float4(outCol, 1.0);
}
)";

class Lbm3dDemo final : public Demos::Demo {
public:
    const Demos::Info& GetInfo() const override
    {
        static const Demos::Info i{
            "lbm3d", "3D Airflow (LBM)", "3D",
            "Real-time 3D D3Q19 Lattice Boltzmann fluid solver with obstacle bounce-back, RK2 smoke plumes, and volumetric raymarching.",
            Glass::kBlue
        };
        return i;
    }

    void Init(const Demos::Context& c) override
    {
        c_ = c;
        gpuFailed_ = !cb_.Create(c.dev) || !timer_.Create(c.dev);
        std::string src;
        src.reserve(18000);
        src += kHlslCommon;
        src += kHlslSolver;
        src += kHlslRender;

        shaders_.Start(c.dev, std::move(src), "lbm3d.hlsl", {
            { "CSBuildObstacle", &csBuildObs_ },
            { "CSInit",          &csInit_ },
            { "CSStep",          &csStep_ },
            { "CSSmoke",         &csSmoke_ },
            { "CSVorticity",     &csVort_ },
            { "CSRaymarch",      &csRay_ },
        });
        ApplyPreset(0, true);
    }

    void Shutdown() override
    {
        shaders_.Join();
        for (ID3D11ComputeShader** s : { &csBuildObs_, &csInit_, &csStep_, &csSmoke_, &csVort_, &csRay_ }) {
            Demos::SafeRelease(*s);
        }
        ReleaseGrid();
        out_.Release();
        pal_.Release();
        cb_.Release();
        timer_.Release();
    }

    bool Ready() const override { return shaders_.Ready() && !gpuFailed_; }
    const char* Status() const override
    {
        if (gpuFailed_) return "3D Airflow (LBM): GPU resource creation failed";
        if (shaders_.Failed()) {
            errStr_ = "3D Airflow (LBM): shader compile failed - " + shaders_.Error().substr(0, 220);
            return errStr_.c_str();
        }
        return "Compiling D3Q19 shaders...";
    }

    ID3D11ShaderResourceView* Frame(const Demos::FrameArgs& a) override
    {
        if (!Ready()) return nullptr;

        if (!pal_.srv || palDirty_) {
            if (!Demos::PaletteTexture(c_.dev, c_.ctx, pal_, palette_, reversed_)) {
                gpuFailed_ = true;
                return nullptr;
            }
            palDirty_ = false;
        }

        HandleInput(a);

        const int gi = std::clamp(gridIdx_, 0, 2);
        if (builtGridIdx_ != gi || !fBuf_[0].buf) {
            if (!BuildGrid(gi)) { gpuFailed_ = true; return nullptr; }
        }

        const int rw = std::clamp((int)(a.width * resScale_), 64, 2560);
        const int rh = std::clamp((int)(a.height * resScale_), 64, 1440);
        if (out_.w != rw || out_.h != rh) {
            if (!out_.Create(c_.dev, rw, rh, DXGI_FORMAT_R8G8B8A8_UNORM)) {
                gpuFailed_ = true;
                return nullptr;
            }
        }

        if (a.paused && !a.refresh && hasFrame_) return out_.srv;

        GpuParams gp = BuildParams(a, rw, rh);
        cb_.Update(c_.ctx, gp);

        if (obsDirty_) {
            obsDirty_ = false;
            const GridDef& g = kGrids[builtGridIdx_];
            Demos::Dispatch(c_.ctx, csBuildObs_,
                            { {}, { nullptr, nullptr, nullptr, nullptr, obs_.uav }, { cb_.buf }, {} },
                            (UINT)g.nx, (UINT)g.ny, (UINT)g.nz, 8, 4, 4);
        }

        if (resetPending_) {
            resetPending_ = false;
            const GridDef& g = kGrids[builtGridIdx_];
            stepNum_ = 0;
            fCur_ = 0;
            smokeCur_ = 0;
            gp.stepNum = 0;
            cb_.Update(c_.ctx, gp);
            Demos::Dispatch(c_.ctx, csInit_,
                            { { nullptr, obs_.srv },
                              { fBuf_[0].uav, velRho_.uav, smoke_[0].uav, vort_.uav },
                              { cb_.buf }, {} },
                            (UINT)g.nx, (UINT)g.ny, (UINT)g.nz, 8, 4, 4);
        }

        const GridDef& g = kGrids[builtGridIdx_];
        const int steps = (!a.paused) ? std::clamp(stepsPerFrame_, 1, 16) : 0;

        timer_.Begin(c_.ctx);
        for (int s = 0; s < steps; ++s) {
            ++stepNum_;
            gp.stepNum = stepNum_;
            gp.smokeDt = (steps >= 2) ? 2.0f : 1.0f;
            cb_.Update(c_.ctx, gp);

            Demos::Dispatch(c_.ctx, csStep_,
                            { { fBuf_[fCur_].srv, obs_.srv },
                              { fBuf_[fCur_ ^ 1].uav, velRho_.uav },
                              { cb_.buf }, {} },
                            (UINT)g.nx, (UINT)g.ny, (UINT)g.nz, 8, 4, 4);
            fCur_ ^= 1;

            if (steps < 2 || (stepNum_ & 1u) == 0u) {
                Demos::Dispatch(c_.ctx, csSmoke_,
                                { { nullptr, obs_.srv, velRho_.srv, smoke_[smokeCur_].srv },
                                  { nullptr, nullptr, smoke_[smokeCur_ ^ 1].uav },
                                  { cb_.buf }, { Demos::LinearClamp(c_.dev) } },
                                (UINT)g.nx, (UINT)g.ny, (UINT)g.nz, 8, 4, 4);
                smokeCur_ ^= 1;
            }
        }

        if (steps > 0 || !hasFrame_ || a.refresh) {
            Demos::Dispatch(c_.ctx, csVort_,
                            { { nullptr, obs_.srv, velRho_.srv },
                              { nullptr, nullptr, nullptr, vort_.uav },
                              { cb_.buf }, {} },
                            (UINT)g.nx, (UINT)g.ny, (UINT)g.nz, 8, 4, 4);
        }

        Demos::Dispatch(c_.ctx, csRay_,
                        { { nullptr, obs_.srv, velRho_.srv, smoke_[smokeCur_].srv, vort_.srv, pal_.srv },
                          { nullptr, nullptr, nullptr, nullptr, nullptr, out_.uav },
                          { cb_.buf }, { Demos::LinearClamp(c_.dev) } },
                        (UINT)rw, (UINT)rh, 1, 8, 8, 1);
        timer_.End(c_.ctx);

        const double ms = timer_.Ms();
        if (ms > 0.0) {
            lastMs_ = lastMs_ > 0.0 ? (lastMs_ * 0.65 + ms * 0.35) : ms;
        }
        if (steps > 0) lastSteps_ = steps;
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
                    if (ImGui::Selectable(kPresets[i].name, preset_ == i)) ApplyPreset(i, true);
                    Glass::Tip(kPresets[i].tip);
                }
                ImGui::EndCombo();
            }
            Glass::Tip("Choose a 3D aerodynamic test configuration.");

            Glass::Segmented("view_q", &viewMode_, kViewNames, 4, full,
                             "Visualization field: 3D smoke plumes, vortex cores (|curl u|), flow speed, or an orthogonal cut-plane.");

            Glass::SliderFloat("Flow speed", &u0_, 0.04f, 0.16f, "%.3f");
            Glass::Tip("Inlet freestream velocity in lattice units (Mach = u0 * sqrt(3)).");

            Glass::SliderFloat("Density", &density_, 0.2f, 3.0f, "%.2f");
            Glass::Tip("Volumetric absorption and scattering density.");

            Glass::SliderFloat("Exposure", &exposure_, 0.4f, 3.0f, "%.2f");
            Glass::Tip("Scene exposure before ACES filmic tonemapping.");

            const float gap = ImGui::GetStyle().ItemSpacing.x;
            const float bw = (full - gap) * 0.5f;
            if (Glass::Button("Reset flow", false, bw)) resetPending_ = true;
            Glass::Tip("Re-initialize the 3D velocity and smoke fields.");
            ImGui::SameLine(0, gap);
            if (Glass::Button("Reset view", false, bw)) ResetView();
            Glass::Tip("Restore the preset's default 3D camera orbit and distance.");
        } else if (pane == Glass::kMain) {
            if (Glass::Section("PRESETS", true)) {
                const float gap = ImGui::GetStyle().ItemSpacing.x;
                const float bw = (full - gap) * 0.5f;
                for (int i = 0; i < kPresetCount; ++i) {
                    if (i % 2) ImGui::SameLine(0, gap);
                    ImGui::PushID(i);
                    const float w = (i == kPresetCount - 1 && (kPresetCount % 2)) ? full : bw;
                    if (Glass::Button(kPresets[i].name, preset_ == i, w)) {
                        ApplyPreset(i, true);
                    }
                    Glass::Tip(kPresets[i].tip);
                    ImGui::PopID();
                }
            }

            if (Glass::Section("AERODYNAMICS & FLOW", true)) {
                Glass::SliderFloat("Flow speed", &u0_, 0.04f, 0.16f, "%.3f");
                Glass::Tip("Upstream freestream speed in lattice units (kept below 0.16 for incompressible low-Mach accuracy).");

                if (Glass::SliderFloat("Viscosity tau", &tau_, 0.520f, 0.650f, "%.3f")) {
                    tau_ = std::max(tau_, 0.520f);
                }
                Glass::Tip("BGK relaxation time tau >= 0.520. Kinematic viscosity nu = (tau - 0.5) / 3.");

                Demos::Readout("Reynolds Re", "%.0f", ComputeReynolds());
                Glass::Tip("Estimated Reynolds number Re = u0 * D / nu using the obstacle's characteristic chord or diameter.");

                if (Glass::SliderFloat("Wing AoA", &aoaDeg_, -20.0f, 25.0f, "%.1f deg", false, preset_ == 1)) {
                    obsDirty_ = true;
                }
                Glass::Tip("Angle of attack for the 3D NACA airfoil preset.");

                Glass::ToggleRow("Smoke injection", &smokeInject_, true,
                                 "Continuously emit colored smoke ribbons from the upstream rake or jet nozzle.");

                if (Glass::More(1)) {
                    Glass::SliderFloat("LES Smagorinsky", &smagCs_, 0.0f, 0.20f, "%.3f");
                    Glass::Tip("Subgrid-scale eddy-viscosity constant Cs for high-Reynolds shear stability.");
                }
            }
        } else if (pane == Glass::kLook) {
            if (Glass::Section("VOLUMETRIC DISPLAY", true)) {
                Glass::Segmented("view_l", &viewMode_, kViewNames, 4, full,
                                 "Switch between volumetric smoke, vorticity tubes, velocity magnitude, and an interactive 3D slice.");

                if (Demos::PalettePicker("pal", &palette_, &reversed_,
                                         "Select color gradient; click the active swatch again to reverse it.")) {
                    palDirty_ = true;
                }

                Glass::SliderFloat("Exposure", &exposure_, 0.4f, 3.0f, "%.2f");
                Glass::Tip("Scene exposure before ACES tonemapping.");

                Glass::SliderFloat("Volume density", &density_, 0.2f, 3.0f, "%.2f");
                Glass::Tip("Optical thickness of smoke plumes, vorticity cores, or velocity clouds.");

                Glass::SliderFloat("Slice Z", &sliceZ_, -0.45f, 0.45f, "%.2f", false, viewMode_ == kViewSlice);
                Glass::Tip("Spanwise Z position of the orthogonal cut-plane in Slice mode.");

                if (Glass::More(1)) {
                    Glass::ToggleRow("Tunnel wireframe", &showBox_, true,
                                     "Draw subtle bounding edges of the 3D wind-tunnel domain.");
                }
            }
        } else if (pane == Glass::kEngine) {
            if (Glass::Section("D3Q19 LATTICE & COMPUTE", true)) {
                static const char* const kGridLabels[3] = { "96x48x48", "128x64x64", "160x80x80" };
                Glass::Segmented("grid", &gridIdx_, kGridLabels, 3, full,
                                 "3D voxel resolution (2:1:1 tunnel aspect). Changing size rebuilds the SoA distribution buffers.");

                const GridDef& g = kGrids[std::clamp(gridIdx_, 0, 2)];
                const int cells = g.nx * g.ny * g.nz;
                Demos::Readout("Lattice cells", "%s (%dk)", g.label, cells / 1000);
                Glass::Tip("Active 3D lattice nodes (19 float distributions per node in SoA layout).");

                Demos::Readout("VRAM footprint", "%s", g.memLabel);
                Glass::Tip("Ping-pong D3Q19 distribution buffers plus 3D velocity, smoke, vorticity, and SDF textures.");

                Glass::SliderInt("Steps / frame", &stepsPerFrame_, 1, 12, "%d");
                Glass::Tip("Number of collide-and-stream LBM substeps per rendered frame.");

                Glass::SliderFloat("Render scale", &resScale_, 0.50f, 1.0f, "%.2fx");
                Glass::Tip("Raymarching output resolution relative to the window.");
            }
        }
    }

    void Settings(Demos::SettingsIO& io) override
    {
        io.Int("preset", preset_);
        io.Int("view", viewMode_);
        io.Int("grid", gridIdx_);
        io.Int("steps", stepsPerFrame_);
        io.Int("palette", palette_);
        io.Bool("reversed", reversed_);
        io.Bool("inject", smokeInject_);
        io.Bool("box", showBox_);
        io.Float("u0", u0_);
        io.Float("tau", tau_);
        io.Float("aoa", aoaDeg_);
        io.Float("smag", smagCs_);
        io.Float("density", density_);
        io.Float("exposure", exposure_);
        io.Float("sliceZ", sliceZ_);
        io.Float("res", resScale_);
        io.Float("yaw", yawDeg_);
        io.Float("pitch", pitchDeg_);
        io.Float("dist", dist_);
        if (io.Loading()) {
            preset_ = std::clamp(preset_, 0, kPresetCount - 1);
            viewMode_ = std::clamp(viewMode_, 0, 3);
            gridIdx_ = std::clamp(gridIdx_, 0, 2);
            stepsPerFrame_ = std::clamp(stepsPerFrame_, 1, 12);
            palette_ = std::clamp(palette_, 0, Demos::kPaletteCount - 1);
            u0_ = std::clamp(u0_, 0.04f, 0.16f);
            tau_ = std::clamp(tau_, 0.520f, 0.650f);
            aoaDeg_ = std::clamp(aoaDeg_, -20.0f, 25.0f);
            smagCs_ = std::clamp(smagCs_, 0.0f, 0.20f);
            density_ = std::clamp(density_, 0.2f, 3.0f);
            exposure_ = std::clamp(exposure_, 0.4f, 3.0f);
            sliceZ_ = std::clamp(sliceZ_, -0.45f, 0.45f);
            resScale_ = std::clamp(resScale_, 0.50f, 1.0f);
            pitchDeg_ = std::clamp(pitchDeg_, -82.0f, 82.0f);
            dist_ = std::clamp(dist_, 1.2f, 5.0f);
            palDirty_ = true;
            obsDirty_ = true;
            resetPending_ = true;
        }
    }

    void GetStats(Demos::Stats& s) const override
    {
        const GridDef& g = kGrids[std::clamp(builtGridIdx_ >= 0 ? builtGridIdx_ : gridIdx_, 0, 2)];
        const double cells = (double)g.nx * g.ny * g.nz;
        const double ms = lastMs_;
        const double mlups = (ms > 0.001) ? (cells * (double)std::max(1, lastSteps_) / (ms * 1000.0)) : 0.0;
        const float re = ComputeReynolds();

        char b0[48], b1[48], b2[48], b3[48];
        std::snprintf(b0, sizeof b0, "%.0f", mlups);
        std::snprintf(b1, sizeof b1, "%.2f", ms);
        std::snprintf(b2, sizeof b2, "%s", g.label);
        std::snprintf(b3, sizeof b3, "%.0f", re);

        s.cards[0] = { "MLUPS",    b0, "M/s", "Million Lattice Updates Per Second (Nx*Ny*Nz*steps / (gpuMs * 1000))." };
        s.cards[1] = { "GPU TIME", b1, "ms",  "D3D11 compute time for LBM substeps, advection, vorticity, and raymarching." };
        s.cards[2] = { "GRID",     b2, "",    "Active 3D D3Q19 lattice dimensions." };
        s.cards[3] = { "REYNOLDS", b3, "Re",  "Characteristic Reynolds number Re = u0 * D / nu." };
        s.history = (float)mlups;

        char cap[128];
        std::snprintf(cap, sizeof cap, "%s  \xC2\xB7  %s  \xC2\xB7  tau %.3f  \xC2\xB7  step %u",
                      kPresets[preset_].name, kViewNames[viewMode_], tau_, stepNum_);
        s.capsule = cap;
        s.subtitle = std::string("3D Airflow (LBM)  \xC2\xB7  D3Q19  \xC2\xB7  ") + g.label;
    }

    void Reset() override
    {
        ApplyPreset(preset_, true);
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
            if (p >= 0 && p < kPresetCount) ApplyPreset(p, true);
        } else if (k == "view") {
            if (lv == "smoke" || lv == "0") viewMode_ = kViewSmoke;
            else if (lv == "vorticity" || lv == "vort" || lv == "1") viewMode_ = kViewVorticity;
            else if (lv == "speed" || lv == "vel" || lv == "2") viewMode_ = kViewSpeed;
            else if (lv == "slice" || lv == "3") viewMode_ = kViewSlice;
        } else if (k == "grid") {
            const int n = std::atoi(v.c_str());
            if (n == 96 || n == 0) gridIdx_ = 0;
            else if (n == 128 || n == 1) gridIdx_ = 1;
            else if (n == 160 || n == 2) gridIdx_ = 2;
        } else if (k == "steps") {
            stepsPerFrame_ = std::clamp(std::atoi(v.c_str()), 1, 16);
        } else if (k == "yaw") {
            yawDeg_ = (float)std::atof(v.c_str());
        } else if (k == "pitch") {
            pitchDeg_ = std::clamp((float)std::atof(v.c_str()), -82.0f, 82.0f);
        } else if (k == "dist") {
            dist_ = std::clamp((float)std::atof(v.c_str()), 1.2f, 5.0f);
        } else if (k == "palette") {
            palette_ = std::clamp(std::atoi(v.c_str()), 0, Demos::kPaletteCount - 1);
            palDirty_ = true;
        } else if (k == "tau") {
            tau_ = std::clamp((float)std::atof(v.c_str()), 0.520f, 0.650f);
        } else if (k == "speed" || k == "u0") {
            u0_ = std::clamp((float)std::atof(v.c_str()), 0.04f, 0.16f);
        } else if (k == "exposure") {
            exposure_ = std::clamp((float)std::atof(v.c_str()), 0.4f, 3.0f);
        }
    }

private:
    float ComputeReynolds() const
    {
        const GridDef& g = kGrids[std::clamp(builtGridIdx_ >= 0 ? builtGridIdx_ : gridIdx_, 0, 2)];
        const float nu = std::max(0.002f, (std::max(tau_, 0.520f) - 0.5f) / 3.0f);
        const float dCells = kPresets[preset_].charLenFrac * (float)g.ny;
        return u0_ * dCells / nu;
    }

    void ResetView()
    {
        const PresetDef& p = kPresets[preset_];
        yawDeg_ = p.yawDeg;
        pitchDeg_ = p.pitchDeg;
        dist_ = p.dist;
    }

    void ApplyPreset(int idx, bool resetView)
    {
        preset_ = std::clamp(idx, 0, kPresetCount - 1);
        const PresetDef& p = kPresets[preset_];
        u0_ = p.u0;
        tau_ = p.tau;
        aoaDeg_ = p.aoaDeg;
        density_ = p.density;
        exposure_ = p.exposure;
        palette_ = p.palette;
        reversed_ = false;
        palDirty_ = true;
        obsDirty_ = true;
        resetPending_ = true;
        if (resetView) ResetView();
    }

    void HandleInput(const Demos::FrameArgs& a)
    {
        if (a.input.hover && a.input.down[0]) {
            yawDeg_ -= a.input.du * 220.0f;
            pitchDeg_ = std::clamp(pitchDeg_ + a.input.dv * 160.0f, -82.0f, 82.0f);
        }
        if (a.input.hover && a.input.wheel != 0.0f) {
            dist_ = std::clamp(dist_ * std::pow(0.90f, a.input.wheel), 1.2f, 5.0f);
        }
    }

    bool BuildGrid(int idx)
    {
        ReleaseGrid();
        const GridDef& g = kGrids[idx];
        const UINT stride = (UINT)g.nx * (UINT)g.ny * (UINT)g.nz;
        const bool ok =
            fBuf_[0].Create(c_.dev, sizeof(float), 19u * stride) &&
            fBuf_[1].Create(c_.dev, sizeof(float), 19u * stride) &&
            velRho_.Create(c_.dev, g.nx, g.ny, g.nz, DXGI_FORMAT_R16G16B16A16_FLOAT) &&
            smoke_[0].Create(c_.dev, g.nx, g.ny, g.nz, DXGI_FORMAT_R16G16_FLOAT) &&
            smoke_[1].Create(c_.dev, g.nx, g.ny, g.nz, DXGI_FORMAT_R16G16_FLOAT) &&
            obs_.Create(c_.dev, g.nx, g.ny, g.nz, DXGI_FORMAT_R16G16_FLOAT) &&
            vort_.Create(c_.dev, g.nx, g.ny, g.nz, DXGI_FORMAT_R16_FLOAT);
        if (!ok) {
            ReleaseGrid();
            return false;
        }
        builtGridIdx_ = idx;
        obsDirty_ = true;
        resetPending_ = true;
        return true;
    }

    void ReleaseGrid()
    {
        fBuf_[0].Release();
        fBuf_[1].Release();
        velRho_.Release();
        smoke_[0].Release();
        smoke_[1].Release();
        obs_.Release();
        vort_.Release();
        builtGridIdx_ = -1;
    }

    GpuParams BuildParams(const Demos::FrameArgs& a, int rw, int rh) const
    {
        const GridDef& g = kGrids[builtGridIdx_];
        GpuParams p = {};
        p.nx = (uint32_t)g.nx;
        p.ny = (uint32_t)g.ny;
        p.nz = (uint32_t)g.nz;
        p.stride = p.nx * p.ny * p.nz;
        p.resW = (uint32_t)rw;
        p.resH = (uint32_t)rh;

        p.safeCx = 0.5f;
        p.safeCy = 0.5f;
        if (a.width > 0 && a.height > 0 && a.safe.x1 > a.safe.x0 && a.safe.y1 > a.safe.y0) {
            p.safeCx = 0.5f * (a.safe.x0 + a.safe.x1) / (float)a.width;
            p.safeCy = 0.5f * (a.safe.y0 + a.safe.y1) / (float)a.height;
        }
        p.aspect = (float)a.width / std::max(1.0f, (float)a.height);
        p.tanHalfFov = std::tan(20.0f * (kPi / 180.0f)); // 40 deg vertical FOV

        const float yaw = yawDeg_ * (kPi / 180.0f);
        const float pitch = std::clamp(pitchDeg_, -82.0f, 82.0f) * (kPi / 180.0f);
        const float cp = std::cos(pitch), sp = std::sin(pitch);
        const float cy = std::cos(yaw), sy = std::sin(yaw);

        const float cx = dist_ * cp * sy;
        const float cyPos = dist_ * sp;
        const float cz = dist_ * cp * cy;
        p.camPos[0] = cx; p.camPos[1] = cyPos; p.camPos[2] = cz; p.camPos[3] = 1.0f;

        auto norm3 = [](float v[3]) {
            const float l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            if (l > 1e-6f) { v[0] /= l; v[1] /= l; v[2] /= l; }
        };
        float fwd[3] = { -cx, -cyPos, -cz };
        norm3(fwd);
        float right[3] = { -fwd[2], 0.0f, fwd[0] };
        if (right[0] * right[0] + right[2] * right[2] < 1e-6f) {
            right[0] = 1.0f; right[1] = 0.0f; right[2] = 0.0f;
        }
        norm3(right);
        float up[3] = {
            right[1] * fwd[2] - right[2] * fwd[1],
            right[2] * fwd[0] - right[0] * fwd[2],
            right[0] * fwd[1] - right[1] * fwd[0]
        };
        norm3(up);

        for (int i = 0; i < 3; ++i) {
            p.camRight[i] = right[i];
            p.camUp[i] = up[i];
            p.camForward[i] = fwd[i];
        }

        const float tauSafe = std::max(tau_, 0.520f);
        p.u0 = u0_;
        p.tau = tauSafe;
        p.omega = 1.0f / tauSafe;
        p.smagCs = smagCs_;
        p.preset = (uint32_t)preset_;
        p.viewMode = (uint32_t)viewMode_;
        p.aoaRad = aoaDeg_ * (kPi / 180.0f);
        p.density = density_;
        p.exposure = exposure_;
        p.sliceZ = sliceZ_;
        p.stepNum = stepNum_;
        p.smokeInject = smokeInject_ ? 1u : 0u;
        p.showBox = showBox_ ? 1u : 0u;
        p.smokeDt = 1.0f;
        return p;
    }

    Demos::Context c_;
    Demos::AsyncShaders shaders_;
    ID3D11ComputeShader *csBuildObs_ = nullptr, *csInit_ = nullptr, *csStep_ = nullptr;
    ID3D11ComputeShader *csSmoke_ = nullptr, *csVort_ = nullptr, *csRay_ = nullptr;

    Demos::Buffer fBuf_[2];
    Tex3D velRho_, smoke_[2], obs_, vort_;
    Demos::Tex2D out_, pal_;
    Demos::ConstBuf<GpuParams> cb_;
    Demos::GpuTimer timer_;

    int builtGridIdx_ = -1;
    int fCur_ = 0;
    int smokeCur_ = 0;
    uint32_t stepNum_ = 0;

    bool gpuFailed_ = false;
    bool hasFrame_ = false;
    bool palDirty_ = true;
    bool obsDirty_ = true;
    bool resetPending_ = true;
    mutable std::string errStr_;

    int preset_ = 0;
    int viewMode_ = kViewSmoke;
    int gridIdx_ = 1; // 128x64x64 default
    int stepsPerFrame_ = 6;
    int palette_ = 0;
    bool reversed_ = false;
    bool smokeInject_ = true;
    bool showBox_ = true;

    float u0_ = 0.130f;
    float tau_ = 0.520f;
    float aoaDeg_ = 16.0f;
    float smagCs_ = 0.03f;
    float density_ = 1.45f;
    float exposure_ = 1.25f;
    float sliceZ_ = 0.0f;
    float resScale_ = 1.0f;

    float yawDeg_ = -32.0f;
    float pitchDeg_ = 16.0f;
    float dist_ = 3.00f;

    double lastMs_ = 0.0;
    int lastSteps_ = 6;
};

} // namespace

REGISTER_DEMO(10, "lbm3d", Lbm3dDemo);
