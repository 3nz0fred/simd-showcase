// Material Lab (MLS-MPM): Moving Least Squares Material Point Method (Hu et al. 2018)
// simulating Water, Snow, Sand, and Jelly simultaneously on a shared Eulerian grid.
// Runs identical constitutive physics on D3D11 Compute AND three multi-threaded CPU SIMD tiers
// (Scalar, AVX2+FMA, AVX-512F) for live engine comparison and interactive material sculpting.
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
#include "mpm.h"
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
const char* kEngineLong[4]  = { "D3D11 Compute", "CPU AVX-512 (16 lanes/ZMM)", "CPU AVX2 + FMA (8 lanes/YMM)", "CPU Scalar (1 lane)" };

enum ToolId { kToolStir = 0, kToolWater = 1, kToolSnow = 2, kToolSand = 3, kToolJelly = 4 };
const char* kToolGlyphs[5] = { "Stir", "Watr", "Snow", "Sand", "Jely" };
const char* kToolTips[5] = {
    "Stir: drag to push and swirl particles in the tank.",
    "Water: left-drag to pour luminous weakly-compressible fluid.",
    "Snow: left-drag to spray elastoplastic snow that packs and fractures.",
    "Sand: left-drag to pour Drucker-Prager granular golden sand.",
    "Jelly: left-drag to drop bouncy corotated elastic jelly."
};

struct PresetDef {
    const char* name;
    const char* tip;
    bool ramp;
};

constexpr int kPresetCount = 5;
const PresetDef kPresets[kPresetCount] = {
    { "Snowball Smash",
      "Two dense snowballs collide mid-air above a water pool, golden sand banks, and a bouncy jelly core.", false },
    { "Dam Break",
      "A tall collapsing water column smashes into stacked elastic jelly blocks and a granular sand berm.", false },
    { "Sand & Water",
      "Overhead water cascades onto twin granular sand dunes, snow caps, and a sunken jelly cushion.", false },
    { "Jelly Drop",
      "Three elastic jelly blocks drop onto a thick snow mattress resting over water and sand.", false },
    { "Avalanche",
      "Layered snow, sand, and jelly boulders cascade down an angled chute into a water catch basin.", true },
};

struct GpuParticle {
    float x, y, vx, vy;
    float C00, C01, C10, C11;
    float F00, F01, F10, F11;
    float Jp, mass;
    uint32_t mat, seed;
};

struct VisParticle {
    float x, y, speed;
    uint32_t matSeed;
};

struct SimCB {
    uint32_t count;
    uint32_t gridW;
    uint32_t gridH;
    uint32_t gridNodes;

    float dt;
    float gravity;
    float waterK;
    float snowE;

    float snowNu;
    float snowHardening;
    float sandE;
    float sandNu;

    float sandFriction;
    float jellyE;
    float jellyNu;
    float damping;

    uint32_t boundarySticky;
    uint32_t rampEnabled;
    uint32_t spawnStart;
    uint32_t spawnCount;

    float mouseX;
    float mouseY;
    float mouseVX;
    float mouseVY;

    float mouseRadius;
    float mouseForce;
    uint32_t spawnMat;
    uint32_t spawnSeed;

    uint32_t outW;
    uint32_t outH;
    uint32_t useVisBuf;
    uint32_t showGrid;

    float tankX0;
    float tankY0;
    float tankX1;
    float tankY1;

    float particleRadius;
    float glowStrength;
    float speedTint;
    float bgShade;

    float cursorGx;
    float cursorGy;
    float cursorRadiusG;
    float cursorActive;
};

// ---------------------------------------------------------------------------------------------------
// HLSL Compute Shaders (exact mirror of mpm.h MLS-MPM physics + HDR splatting & ACES tonemapping)
// ---------------------------------------------------------------------------------------------------
const char* kHlsl = R"(
struct Particle {
    float2 x;
    float2 v;
    float4 C;
    float4 F;
    float Jp;
    float mass;
    uint mat;
    uint seed;
};

struct VisParticle {
    float x;
    float y;
    float speed;
    uint matSeed;
};

cbuffer P : register(b0) {
    uint count;
    uint gridW;
    uint gridH;
    uint gridNodes;

    float dt;
    float gravity;
    float waterK;
    float snowE;

    float snowNu;
    float snowHardening;
    float sandE;
    float sandNu;

    float sandFriction;
    float jellyE;
    float jellyNu;
    float damping;

    uint boundarySticky;
    uint rampEnabled;
    uint spawnStart;
    uint spawnCount;

    float mouseX;
    float mouseY;
    float mouseVX;
    float mouseVY;

    float mouseRadius;
    float mouseForce;
    uint spawnMat;
    uint spawnSeed;

    uint outW;
    uint outH;
    uint useVisBuf;
    uint showGrid;

    float tankX0;
    float tankY0;
    float tankX1;
    float tankY1;

    float particleRadius;
    float glowStrength;
    float speedTint;
    float bgShade;

    float cursorGx;
    float cursorGy;
    float cursorRadiusG;
    float cursorActive;
};

StructuredBuffer<Particle> srParticles : register(t0);
StructuredBuffer<int>      srGridFix   : register(t1);
StructuredBuffer<float4>   srGridVel   : register(t2);
StructuredBuffer<VisParticle> srVis    : register(t3);
StructuredBuffer<uint>     srAccum     : register(t4);
Texture2D<float4>          srHdr       : register(t5);

RWStructuredBuffer<Particle> rwParticles : register(u0);
RWStructuredBuffer<int>      rwGridFix   : register(u1);
RWStructuredBuffer<float4>   rwGridVel   : register(u2);
RWStructuredBuffer<uint>     rwAccum     : register(u3);
RWTexture2D<float4>          rwHdr       : register(u4);
RWTexture2D<float4>          rwOut       : register(u5);

static const float kFix = 32768.0;
static const float kSplatFix = 4096.0;

uint Hash32(uint x)
{
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
float Hash01(uint h) { return (float)(h & 0x00FFFFFFu) * (1.0 / 16777216.0); }

void Polar2x2(float4 F, out float rc, out float rs)
{
    float x = F.x + F.w;
    float y = F.z - F.y;
    float d2 = x * x + y * y;
    if (d2 > 1e-12) {
        float invD = rsqrt(d2);
        rc = x * invD;
        rs = y * invD;
    } else {
        rc = 1.0;
        rs = 0.0;
    }
}

void Svd2x2(float4 F, out float uc, out float us, out float sig0, out float sig1, out float vc, out float vs)
{
    float rc, rs;
    Polar2x2(F, rc, rs);
    float a = rc * F.x + rs * F.z;
    float b = rc * F.w - rs * F.y;
    float s01a = rc * F.y + rs * F.w;
    float s10a = rc * F.z - rs * F.x;
    float k = 0.5 * (s01a + s10a);

    float avg = 0.5 * (a + b);
    float p = 0.5 * (a - b);
    float q = sqrt(max(p * p + k * k, 0.0));
    sig0 = avg + q;
    sig1 = avg - q;

    float ux = (p >= 0.0) ? (q + p) : k;
    float uy = (p >= 0.0) ? k : (q - p);
    float u2 = ux * ux + uy * uy;
    if (u2 > 1e-14) {
        float invU = rsqrt(u2);
        vc = ux * invU;
        vs = uy * invU;
    } else {
        vc = 1.0;
        vs = 0.0;
    }
    uc = rc * vc - rs * vs;
    us = rs * vc + rc * vs;
}

float4 ReconstructSvd2x2(float uc, float us, float sig0, float sig1, float vc, float vs)
{
    float a00 = uc * sig0;
    float a01 = -us * sig1;
    float a10 = us * sig0;
    float a11 = uc * sig1;
    return float4(
        a00 * vc - a01 * vs,
        a00 * vs + a01 * vc,
        a10 * vc - a11 * vs,
        a10 * vs + a11 * vc
    );
}

[numthreads(256, 1, 1)]
void CSClearGrid(uint3 id : SV_DispatchThreadID)
{
    uint idx = id.x;
    if (idx >= gridNodes * 3u) return;
    rwGridFix[idx] = 0;
}

[numthreads(64, 1, 1)]
void CSP2G(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= count) return;
    Particle p = srParticles[i];

    int bx = clamp((int)floor(p.x.x - 0.5), 0, (int)gridW - 3);
    int by = clamp((int)floor(p.x.y - 0.5), 0, (int)gridH - 3);
    float fx = p.x.x - (float)bx;
    float fy = p.x.y - (float)by;

    float wx[3] = {
        0.5 * (1.5 - fx) * (1.5 - fx),
        0.75 - (fx - 1.0) * (fx - 1.0),
        0.5 * (fx - 0.5) * (fx - 0.5)
    };
    float wy[3] = {
        0.5 * (1.5 - fy) * (1.5 - fy),
        0.75 - (fy - 1.0) * (fy - 1.0),
        0.5 * (fy - 0.5) * (fy - 0.5)
    };

    float4 stress = float4(0, 0, 0, 0);
    if (p.mat == 0u) {
        float Jw = clamp(p.Jp, 0.65, 1.5);
        float pres = max(-0.04 * waterK, waterK * (1.0 - Jw));
        stress = float4(-pres, 0.0, 0.0, -pres);
    } else if (p.mat == 1u || p.mat == 3u) {
        float rc, rs;
        Polar2x2(p.F, rc, rs);
        float4 R = float4(rc, -rs, rs, rc);
        float mu, la;
        if (p.mat == 1u) {
            float hard = clamp(exp(clamp(snowHardening * (1.0 - p.Jp), -2.0, 2.2)), 0.15, 9.0);
            float mu0 = snowE / (2.0 * (1.0 + snowNu));
            float la0 = snowE * snowNu / ((1.0 + snowNu) * (1.0 - 2.0 * snowNu));
            mu = mu0 * hard;
            la = la0 * hard;
        } else {
            mu = jellyE / (2.0 * (1.0 + jellyNu));
            la = jellyE * jellyNu / ((1.0 + jellyNu) * (1.0 - 2.0 * jellyNu));
        }
        float J = clamp(p.F.x * p.F.w - p.F.y * p.F.z, 0.1, 6.0);
        float4 d = p.F - R;
        float twoMu = 2.0 * mu;
        float jTerm = la * (J - 1.0) * J;
        stress = float4(
            twoMu * (d.x * p.F.x + d.y * p.F.y) + jTerm,
            twoMu * (d.x * p.F.z + d.y * p.F.w),
            twoMu * (d.z * p.F.x + d.w * p.F.y),
            twoMu * (d.z * p.F.z + d.w * p.F.w) + jTerm
        );
    } else {
        float uc, us, sig0, sig1, vc, vs;
        Svd2x2(p.F, uc, us, sig0, sig1, vc, vs);
        sig0 = clamp(sig0, 0.05, 4.0);
        sig1 = clamp(sig1, 0.05, 4.0);
        float e0 = log(sig0);
        float e1 = log(sig1);
        float tr = e0 + e1;
        float sandMu = sandE / (2.0 * (1.0 + sandNu));
        float sandLa = sandE * sandNu / ((1.0 + sandNu) * (1.0 - 2.0 * sandNu));
        float tau0 = 2.0 * sandMu * e0 + sandLa * tr;
        float tau1 = 2.0 * sandMu * e1 + sandLa * tr;
        float uc2 = uc * uc, us2 = us * us, ucs = uc * us;
        stress = float4(
            uc2 * tau0 + us2 * tau1,
            ucs * (tau0 - tau1),
            ucs * (tau0 - tau1),
            us2 * tau0 + uc2 * tau1
        );
    }

    float stScale = -dt * (float)(gridH * gridH);
    float4 aff = p.mass * p.C + stScale * stress;
    float2 mv = p.mass * p.v;

    [unroll] for (int oy = 0; oy < 3; ++oy) {
        float dy = (float)oy - fy;
        float wyv = wy[oy];
        uint row = (uint)(by + oy) * gridW + (uint)bx;
        [unroll] for (int ox = 0; ox < 3; ++ox) {
            float w = wx[ox] * wyv;
            float dx = (float)ox - fx;
            uint n = row + (uint)ox;
            int im  = (int)round(clamp(w * p.mass, 0.0, 100.0) * kFix);
            int ivx = (int)round(clamp(w * (mv.x + aff.x * dx + aff.y * dy), -2000.0, 2000.0) * kFix);
            int ivy = (int)round(clamp(w * (mv.y + aff.z * dx + aff.w * dy), -2000.0, 2000.0) * kFix);
            if (im  != 0) InterlockedAdd(rwGridFix[n], im);
            if (ivx != 0) InterlockedAdd(rwGridFix[gridNodes + n], ivx);
            if (ivy != 0) InterlockedAdd(rwGridFix[gridNodes * 2u + n], ivy);
        }
    }
}

[numthreads(64, 1, 1)]
void CSGrid(uint3 id : SV_DispatchThreadID)
{
    uint n = id.x;
    if (n >= gridNodes) return;

    float m   = (float)srGridFix[n] / kFix;
    float mvx = (float)srGridFix[gridNodes + n] / kFix;
    float mvy = (float)srGridFix[gridNodes * 2u + n] / kFix;

    float vx = 0.0, vy = 0.0;
    if (m > 1e-7) {
        vx = mvx / m;
        vy = mvy / m + dt * gravity * (float)gridH;
        float dampKeep = clamp(1.0 - damping * dt, 0.5, 1.0);
        vx *= dampKeep;
        vy *= dampKeep;

        uint iy = n / gridW;
        uint ix = n - iy * gridW;
        float fpx = (float)ix;
        float fpy = (float)iy;

        if (mouseForce != 0.0) {
            float dx = fpx - mouseX;
            float dy = fpy - mouseY;
            float d2 = dx * dx + dy * dy;
            float r = max(mouseRadius, 0.5);
            if (d2 < r * r) {
                float falloff = 1.0 - sqrt(d2) / r;
                float k = mouseForce * dt * falloff;
                vx += mouseVX * k;
                vy += mouseVY * k;
            }
        }

        if (rampEnabled != 0u && fpx < 128.0) {
            float rampY = 26.0 + 0.46875 * fpx;
            if (fpy >= rampY) {
                float2 nrm = float2(0.4244, -0.9055);
                float vn = vx * nrm.x + vy * nrm.y;
                if (vn < 0.0) {
                    vx = (vx - vn * nrm.x) * 0.97;
                    vy = (vy - vn * nrm.y) * 0.97;
                }
            }
        }

        bool wL = ix < 3u, wR = ix >= gridW - 3u;
        bool wT = iy < 3u, wB = iy >= gridH - 3u;
        if (boundarySticky != 0u) {
            if (wL || wR || wT || wB) { vx = 0.0; vy = 0.0; }
        } else {
            if (wL && vx < 0.0) vx = 0.0;
            if (wR && vx > 0.0) vx = 0.0;
            if (wT && vy < 0.0) vy = 0.0;
            if (wB) {
                if (vy > 0.0) vy = 0.0;
                vx *= 0.94;
            }
        }

        float vMax = 0.45 / max(dt, 1e-6);
        vx = clamp(vx, -vMax, vMax);
        vy = clamp(vy, -vMax, vMax);
    }

    rwGridVel[n] = float4(vx, vy, m, 0.0);
}

[numthreads(64, 1, 1)]
void CSG2P(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= count) return;
    Particle p = rwParticles[i];

    int bx = clamp((int)floor(p.x.x - 0.5), 0, (int)gridW - 3);
    int by = clamp((int)floor(p.x.y - 0.5), 0, (int)gridH - 3);
    float fx = p.x.x - (float)bx;
    float fy = p.x.y - (float)by;

    float wx[3] = {
        0.5 * (1.5 - fx) * (1.5 - fx),
        0.75 - (fx - 1.0) * (fx - 1.0),
        0.5 * (fx - 0.5) * (fx - 0.5)
    };
    float wy[3] = {
        0.5 * (1.5 - fy) * (1.5 - fy),
        0.75 - (fy - 1.0) * (fy - 1.0),
        0.5 * (fy - 0.5) * (fy - 0.5)
    };

    float2 newV = float2(0.0, 0.0);
    float4 newC = float4(0.0, 0.0, 0.0, 0.0);
    [unroll] for (int oy = 0; oy < 3; ++oy) {
        float dy = (float)oy - fy;
        float wyv = wy[oy];
        uint row = (uint)(by + oy) * gridW + (uint)bx;
        [unroll] for (int ox = 0; ox < 3; ++ox) {
            float w = wx[ox] * wyv;
            float dx = (float)ox - fx;
            float2 gv = srGridVel[row + (uint)ox].xy;
            newV += w * gv;
            newC += 4.0 * w * float4(gv.x * dx, gv.x * dy, gv.y * dx, gv.y * dy);
        }
    }

    float vMax = 0.45 / max(dt, 1e-6);
    newV = clamp(newV, -vMax, vMax);
    float2 newX = p.x + dt * newV;
    newX.x = clamp(newX.x, 2.15, (float)gridW - 2.15);
    newX.y = clamp(newX.y, 2.15, (float)gridH - 2.15);
    if (rampEnabled != 0u && newX.x < 128.0) {
        float rampY = 26.0 + 0.46875 * newX.x;
        if (newX.y > rampY) newX.y = rampY;
    }

    float4 M = float4(1.0 + dt * newC.x, dt * newC.y, dt * newC.z, 1.0 + dt * newC.w);
    float4 nF = float4(
        M.x * p.F.x + M.y * p.F.z,
        M.x * p.F.y + M.y * p.F.w,
        M.z * p.F.x + M.w * p.F.z,
        M.z * p.F.y + M.w * p.F.w
    );

    if (p.mat == 0u) {
        p.Jp = clamp(p.Jp * (1.0 + dt * (newC.x + newC.w)), 0.65, 1.5);
        nF = float4(1.0, 0.0, 0.0, 1.0);
    } else {
        float uc, us, sig0, sig1, vc, vs;
        Svd2x2(nF, uc, us, sig0, sig1, vc, vs);
        if (p.mat == 1u) {
            float s0c = clamp(sig0, 1.0 - 2.5e-2, 1.0 + 7.5e-3);
            float s1c = clamp(sig1, 1.0 - 2.5e-2, 1.0 + 7.5e-3);
            float oldDet = sig0 * sig1;
            float newDet = max(s0c * s1c, 1e-4);
            p.Jp = clamp(p.Jp * (oldDet / newDet), 0.15, 5.0);
            sig0 = s0c;
            sig1 = s1c;
        } else if (p.mat == 2u) {
            sig0 = max(sig0, 0.05);
            sig1 = max(sig1, 0.05);
            float e0 = log(sig0), e1 = log(sig1);
            float tr = e0 + e1;
            if (tr >= 0.0) {
                sig0 = 1.0;
                sig1 = 1.0;
            } else {
                float dev0 = e0 - 0.5 * tr;
                float dev1 = e1 - 0.5 * tr;
                float devNorm = sqrt(max(dev0 * dev0 + dev1 * dev1, 0.0));
                float sandMu = sandE / (2.0 * (1.0 + sandNu));
                float sandLa = sandE * sandNu / ((1.0 + sandNu) * (1.0 - 2.0 * sandNu));
                float slope = ((sandLa + sandMu) / sandMu) * sandFriction;
                float dg = devNorm + tr * slope;
                if (dg > 0.0) {
                    float sc = dg / max(devNorm, 1e-8);
                    sig0 = exp(clamp(e0 - sc * dev0, -1.5, 1.5));
                    sig1 = exp(clamp(e1 - sc * dev1, -1.5, 1.5));
                }
            }
        } else {
            sig0 = clamp(sig0, 0.20, 3.5);
            sig1 = clamp(sig1, 0.20, 3.5);
        }
        nF = ReconstructSvd2x2(uc, us, sig0, sig1, vc, vs);
    }

    p.x = newX;
    p.v = newV;
    p.C = newC;
    p.F = nF;
    rwParticles[i] = p;
}

[numthreads(64, 1, 1)]
void CSSpawn(uint3 id : SV_DispatchThreadID)
{
    uint k = id.x;
    if (k >= spawnCount) return;
    uint maxCap = 120000u;
    uint idx = (spawnStart + k) % maxCap;

    uint h0 = Hash32(spawnSeed + k * 747796405u + 17u);
    uint h1 = Hash32(h0 + 2891336453u);
    float r = sqrt(Hash01(h0)) * max(mouseRadius * 0.55, 1.5);
    float ang = Hash01(h1) * 6.2831853;

    Particle p;
    p.x = float2(
        clamp(mouseX + cos(ang) * r, 3.2, (float)gridW - 3.2),
        clamp(mouseY + sin(ang) * r, 3.2, (float)gridH - 3.2)
    );
    p.v = float2(mouseVX * 0.45, mouseVY * 0.45);
    p.C = float4(0, 0, 0, 0);
    p.F = float4(1, 0, 0, 1);
    p.Jp = 1.0;
    float rho = (spawnMat == 0u) ? 1.0 : ((spawnMat == 1u) ? 1.15 : ((spawnMat == 2u) ? 1.55 : 1.05));
    p.mass = 0.25 * rho;
    p.mat = spawnMat;
    p.seed = h0;
    rwParticles[idx] = p;
}

[numthreads(256, 1, 1)]
void CSClearAccum(uint3 id : SV_DispatchThreadID)
{
    uint idx = id.x;
    if (idx >= outW * outH * 4u) return;
    rwAccum[idx] = 0u;
}

float3 MaterialColor(uint mat, uint seed, float speed)
{
    float grain = Hash01(Hash32(seed));
    float sp = saturate(speed * 0.0085 * speedTint);
    if (mat == 0u) {
        return lerp(float3(0.05, 0.48, 0.98), float3(0.55, 0.96, 1.00), sp);
    } else if (mat == 1u) {
        return lerp(float3(0.72, 0.86, 1.00), float3(0.98, 0.99, 1.00), saturate(0.35 + 0.4 * grain + 0.4 * sp));
    } else if (mat == 2u) {
        float3 base = lerp(float3(0.84, 0.54, 0.16), float3(1.00, 0.80, 0.34), grain);
        return lerp(base, float3(1.00, 0.90, 0.58), sp * 0.5);
    } else {
        return lerp(float3(0.96, 0.16, 0.48), float3(1.00, 0.56, 0.74), sp);
    }
}

[numthreads(64, 1, 1)]
void CSSplat(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= count) return;

    float2 pos;
    float spd;
    uint mat, seed;
    if (useVisBuf != 0u) {
        VisParticle vp = srVis[i];
        pos = float2(vp.x, vp.y);
        spd = vp.speed;
        mat = vp.matSeed & 3u;
        seed = vp.matSeed >> 2;
    } else {
        Particle p = srParticles[i];
        pos = p.x;
        spd = length(p.v);
        mat = p.mat;
        seed = p.seed;
    }

    float2 uv = pos / float2((float)gridW, (float)gridH);
    float px = lerp(tankX0, tankX1, uv.x);
    float py = lerp(tankY0, tankY1, uv.y);

    int cx = (int)round(px);
    int cy = (int)round(py);
    float ppg = (tankX1 - tankX0) / (float)gridW;
    float rad = clamp(ppg * 0.44 * particleRadius, 1.0, 3.2);
    float inv2s2 = 1.0 / max(2.0 * rad * rad, 0.25);

    float normGain = sqrt(40000.0 / (float)max(count, 1000u));
    float3 col = MaterialColor(mat, seed, spd);

    [unroll] for (int dy = -2; dy <= 2; ++dy) {
        int y = cy + dy;
        if (y < 0 || y >= (int)outH) continue;
        float fy = (float)y + 0.5 - py;
        [unroll] for (int dx = -2; dx <= 2; ++dx) {
            int x = cx + dx;
            if (x < 0 || x >= (int)outW) continue;
            float fx = (float)x + 0.5 - px;
            float w = exp(-(fx * fx + fy * fy) * inv2s2) * normGain;
            if (w < 0.01) continue;
            uint base = ((uint)y * outW + (uint)x) * 4u;
            uint iw = (uint)(w * kSplatFix);
            uint ir = (uint)(w * col.r * kSplatFix);
            uint ig = (uint)(w * col.g * kSplatFix);
            uint ib = (uint)(w * col.b * kSplatFix);
            if (iw != 0u) {
                InterlockedAdd(rwAccum[base + 0u], ir);
                InterlockedAdd(rwAccum[base + 1u], ig);
                InterlockedAdd(rwAccum[base + 2u], ib);
                InterlockedAdd(rwAccum[base + 3u], iw);
            }
        }
    }
}

float SampleAccumW(int x, int y)
{
    x = clamp(x, 0, (int)outW - 1);
    y = clamp(y, 0, (int)outH - 1);
    return (float)srAccum[((uint)y * outW + (uint)x) * 4u + 3u] / kSplatFix;
}

float3 SampleAccumRGB(int x, int y)
{
    x = clamp(x, 0, (int)outW - 1);
    y = clamp(y, 0, (int)outH - 1);
    uint base = ((uint)y * outW + (uint)x) * 4u;
    return float3(
        (float)srAccum[base + 0u],
        (float)srAccum[base + 1u],
        (float)srAccum[base + 2u]
    ) / kSplatFix;
}

[numthreads(8, 8, 1)]
void CSResolve(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= outW || id.y >= outH) return;
    int x = (int)id.x, y = (int)id.y;
    float w = SampleAccumW(x, y);
    float3 sumRgb = SampleAccumRGB(x, y);

    float wL = SampleAccumW(x - 1, y);
    float wR = SampleAccumW(x + 1, y);
    float wU = SampleAccumW(x, y - 1);
    float wD = SampleAccumW(x, y + 1);

    float3 nrm = normalize(float3((wL - wR) * 0.55, (wU - wD) * 0.55, 1.80));
    float3 L = normalize(float3(-0.45, -0.78, 0.58));
    float3 H = normalize(L + float3(0.0, 0.0, 1.0));

    float diff = saturate(dot(nrm, L)) * 0.60 + 0.50;
    float spec = pow(saturate(dot(nrm, H)), 24.0) * 0.36;
    float rim  = pow(1.0 - saturate(nrm.z), 2.0) * 0.25;

    float3 albedo = sumRgb / max(w, 1e-4);
    float cov = 1.0 - exp(-w * 0.68);
    float3 lit = (albedo * diff + spec + albedo * rim) * cov;

    float3 halo = float3(0, 0, 0);
    if (glowStrength > 0.001) {
        float3 gsum = SampleAccumRGB(x - 3, y) + SampleAccumRGB(x + 3, y)
                    + SampleAccumRGB(x, y - 3) + SampleAccumRGB(x, y + 3)
                    + SampleAccumRGB(x - 2, y - 2) + SampleAccumRGB(x + 2, y + 2);
        float gwSum = SampleAccumW(x - 3, y) + SampleAccumW(x + 3, y)
                    + SampleAccumW(x, y - 3) + SampleAccumW(x, y + 3)
                    + SampleAccumW(x - 2, y - 2) + SampleAccumW(x + 2, y + 2);
        halo = (gsum / max(gwSum, 1.0)) * saturate(gwSum * 0.05) * (0.28 * glowStrength);
    }

    rwHdr[id.xy] = float4(lit + halo, cov);
}

float3 ACES(float3 x)
{
    x = max(x, 0.0);
    return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}

[numthreads(8, 8, 1)]
void CSTone(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= outW || id.y >= outH) return;
    float2 fc = float2((float)id.x + 0.5, (float)id.y + 0.5);

    // Sleek dark slate/navy background
    float2 uvWin = fc / float2((float)outW, (float)outH);
    float2 q = uvWin - 0.5;
    float3 bgOut = float3(0.015, 0.020, 0.036) * bgShade * (1.0 - 0.45 * dot(q, q));
    float3 bgIn  = float3(0.024, 0.033, 0.058) * bgShade;

    bool inTank = fc.x >= tankX0 && fc.x <= tankX1 && fc.y >= tankY0 && fc.y <= tankY1;
    float3 col = inTank ? bgIn : bgOut;

    if (inTank) {
        float2 gx = (fc - float2(tankX0, tankY0)) / float2(max(tankX1 - tankX0, 1.0), max(tankY1 - tankY0, 1.0))
                  * float2((float)gridW, (float)gridH);

        if (showGrid != 0u) {
            float2 cell = abs(frac(gx / 12.0) - 0.5) * 12.0;
            float ppg = (tankX1 - tankX0) / (float)gridW;
            float dLine = min(cell.x, cell.y) * ppg;
            float gridMask = 1.0 - smoothstep(0.4, 1.2, dLine);
            col += float3(0.04, 0.08, 0.14) * (gridMask * 0.28);
        }

        if (rampEnabled != 0u && gx.x < 128.0) {
            float rampY = 26.0 + 0.46875 * gx.x;
            if (gx.y >= rampY) {
                float dEdge = (gx.y - rampY) * ((tankX1 - tankX0) / (float)gridW);
                float edge = exp(-dEdge * 0.45);
                col = float3(0.055, 0.072, 0.115) + float3(0.14, 0.28, 0.42) * (edge * 0.45);
            }
        }
    }

    float4 h = srHdr[id.xy];
    col = col * (1.0 - h.a * 0.85) + h.rgb;

    // Subtle glass tank border
    float dL = abs(fc.x - tankX0), dR = abs(fc.x - tankX1);
    float dT = abs(fc.y - tankY0), dB = abs(fc.y - tankY1);
    float dxB = (fc.y >= tankY0 - 1.5 && fc.y <= tankY1 + 1.5) ? min(dL, dR) : 1e6;
    float dyB = (fc.x >= tankX0 - 1.5 && fc.x <= tankX1 + 1.5) ? min(dT, dB) : 1e6;
    float dBorder = min(dxB, dyB);
    float borderAlpha = 1.0 - smoothstep(0.7, 2.2, dBorder);
    col = lerp(col, float3(0.24, 0.56, 0.82), borderAlpha * 0.55);

    // Interactive cursor ring
    if (cursorActive > 0.5 && inTank) {
        float2 gx = (fc - float2(tankX0, tankY0)) / float2(max(tankX1 - tankX0, 1.0), max(tankY1 - tankY0, 1.0))
                  * float2((float)gridW, (float)gridH);
        float distPx = abs(length(gx - float2(cursorGx, cursorGy)) - cursorRadiusG)
                     * ((tankX1 - tankX0) / (float)gridW);
        float ring = 1.0 - smoothstep(0.6, 1.8, distPx);
        col = lerp(col, float3(0.70, 0.92, 1.00), ring * 0.75);
    }

    col = ACES(col);
    col = pow(col, 1.0 / 2.2);
    rwOut[id.xy] = float4(col, 1.0);
}
)";

// ---------------------------------------------------------------------------------------------------
// MpmDemo Implementation
// ---------------------------------------------------------------------------------------------------
class MpmDemo : public Demos::Demo {
public:
    const Demos::Info& GetInfo() const override
    {
        static const Demos::Info i{
            "mpm", "Material Lab", "MP",
            "Moving Least Squares Material Point Method (MLS-MPM): Water, Snow, Sand, and Jelly interacting simultaneously on D3D11 Compute and CPU SIMD.",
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

        if (!cb_.Create(c.dev) || !timer_.Create(c.dev)) {
            gpuFailed_ = true;
            return;
        }
        AllocateCpuBuffers();
        if (!CreateSimBuffers()) {
            gpuFailed_ = true;
            return;
        }
        shaders_.Start(c.dev, kHlsl, "mpm.hlsl", {
            { "CSClearGrid",  &csClearGrid_  },
            { "CSP2G",        &csP2G_        },
            { "CSGrid",       &csGrid_       },
            { "CSG2P",        &csG2P_        },
            { "CSSpawn",      &csSpawn_      },
            { "CSClearAccum", &csClearAccum_ },
            { "CSSplat",      &csSplat_      },
            { "CSResolve",    &csResolve_    },
            { "CSTone",       &csTone_       },
        });
        needSeed_ = true;
    }

    void Shutdown() override
    {
        shaders_.Join();
        Demos::SafeRelease(csClearGrid_);
        Demos::SafeRelease(csP2G_);
        Demos::SafeRelease(csGrid_);
        Demos::SafeRelease(csG2P_);
        Demos::SafeRelease(csSpawn_);
        Demos::SafeRelease(csClearAccum_);
        Demos::SafeRelease(csSplat_);
        Demos::SafeRelease(csResolve_);
        Demos::SafeRelease(csTone_);

        particles_.Release();
        gridFix_.Release();
        gridVel_.Release();
        visBuf_.Release();
        accumBuf_.Release();
        hdr_.Release();
        out_.Release();
        Demos::SafeRelease(stagingParticles_);
        cb_.Release();
        timer_.Release();
    }

    bool Ready() const override { return !gpuFailed_ && shaders_.Ready(); }
    const char* Status() const override
    {
        if (gpuFailed_) return "Material Lab: D3D11 resource creation failed";
        if (shaders_.Failed()) {
            static std::string err;
            err = "Material Lab: shader compile failed - " + shaders_.Error().substr(0, 200);
            return err.c_str();
        }
        return "Compiling MLS-MPM shaders...";
    }

    ID3D11ShaderResourceView* Frame(const Demos::FrameArgs& a) override
    {
        if (!Ready()) return nullptr;

        const int rw = std::clamp(a.width, 64, 2560);
        const int rh = std::max(64, (int)((long long)a.height * rw / std::max(1, a.width)));
        if (rw != curW_ || rh != curH_) {
            if (!CreateRenderTargets(rw, rh)) { gpuFailed_ = true; return nullptr; }
            curW_ = rw; curH_ = rh;
        }

        if (wantEngine_ != engine_) SwitchEngine(wantEngine_);
        if (needSeed_) {
            SeedPreset(preset_);
            needSeed_ = false;
        }

        ComputeTankRect(a, rw, rh);
        HandleInput(a, rw, rh);

        if (a.paused && !a.refresh && hasFrame_ && !spawnPending_) {
            return out_.srv;
        }

        const bool stepSim = !a.paused;
        if (stepSim) {
            subAcc_ += std::min(a.dt, 0.05f) * 60.0f * (float)substeps_;
            const int nSub = std::clamp((int)subAcc_, 1, 20);
            subAcc_ = std::max(0.0f, subAcc_ - (float)nSub);
            if (engine_ == kGpu) {
                StepGpu(nSub);
            } else {
                StepCpu(nSub);
            }
        } else if (spawnPending_ && engine_ == kGpu) {
            DispatchSpawnGpu();
        }
        spawnPending_ = false;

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
            Glass::Tip("Select an initial multi-material scenario.");

            Demos::ToolPalette("mpmtool", &tool_, kToolGlyphs, kToolTips, 5, 5);
            Glass::SliderFloat("Brush radius", &brushRadius_, 4.0f, 24.0f, "%.1f cells");
            Glass::Tip("Radius of the Stir or material-spawn brush (also adjustable with mouse wheel).");

            Glass::SliderFloat("Gravity", &gravity_, -20.0f, 80.0f, "%.1f");
            Glass::Tip("Vertical acceleration pulling all materials downward.");

            if (Glass::SliderInt("Particles", &targetParticles_, 5000, MpmK::kMaxParticles, "%d")) {
                // Applied on Reset or user clicks Re-seed
            }
            Glass::Tip("Initial particle budget for presets (5,000 - 120,000). Press Reset to respawn at this count.");

            if (Glass::Button("Reset scenario", false, full)) Reset();
            Glass::Tip("Respawn the active preset at the configured particle count.");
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
            if (Glass::Section("SIMULATION", true)) {
                Glass::SliderInt("Target particles", &targetParticles_, 5000, MpmK::kMaxParticles, "%d");
                Glass::Tip("Particle count spawned on Reset / preset change.");
                Glass::SliderFloat("Gravity", &gravity_, -20.0f, 80.0f, "%.1f");
                Glass::Tip("Downward acceleration.");
                Glass::SliderInt("Substeps / frame", &substeps_, 4, 20, "%d");
                Glass::Tip("MLS-MPM P2G -> Grid -> G2P substeps per frame. Higher keeps stiff solids crisp under fast impacts.");
                if (Glass::More(2)) {
                    Glass::SliderFloat("Damping", &damping_, 0.0f, 2.0f, "%.2f");
                    Glass::Tip("Velocity damping on the Eulerian grid.");
                    Glass::ToggleRow("Sticky boundaries", &stickyWalls_, true, "Stick particles to tank walls instead of sliding.");
                }
            }
            if (Glass::Section("MATERIALS", true)) {
                Glass::SliderFloat("Water bulk K", &waterK_, 10.0f, 90.0f, "%.0f");
                Glass::Tip("Water equation-of-state stiffness (higher = less compressible).");
                Glass::SliderFloat("Snow hardening", &snowHardening_, 2.0f, 16.0f, "%.1f");
                Glass::Tip("Exponential plastic hardening coefficient exp(k*(1-Jp)) when snow compresses.");
                Glass::SliderFloat("Sand friction", &sandFriction_, 0.10f, 0.55f, "%.2f");
                Glass::Tip("Drucker-Prager internal friction slope (controls sand dune angle of repose).");
                Glass::SliderFloat("Jelly stiffness", &jellyE_, 15.0f, 120.0f, "%.0f");
                Glass::Tip("Young's modulus of the corotated elastic jelly.");
            }
        } else if (pane == Glass::kLook) {
            if (Glass::Section("APPEARANCE", true)) {
                Glass::SliderFloat("Particle size", &particleRadius_, 0.6f, 1.8f, "%.2fx");
                Glass::Tip("Splatting kernel radius in grid-cell units.");
                Glass::SliderFloat("Glow", &glowStrength_, 0.0f, 1.8f, "%.2f");
                Glass::Tip("Soft luminance halo around dense splashes and snow.");
                Glass::SliderFloat("Speed highlight", &speedTint_, 0.0f, 2.0f, "%.2fx");
                Glass::Tip("Brightens fast-moving droplets and impacts.");
                if (Glass::More(2)) {
                    Glass::SliderFloat("Background shade", &bgShade_, 0.3f, 1.8f, "%.2fx");
                    Glass::Tip("Brightness of the dark slate material lab tank.");
                    Glass::ToggleRow("Lab grid lines", &showGrid_, true, "Show subtle 12-cell measurement grid inside the tank.");
                }
            }
        } else if (pane == Glass::kEngine) {
            if (Glass::Section("COMPUTE ENGINE", true)) {
                DrawEngineSelector(full);
                Demos::Readout("Active", "%s", kEngineLong[engine_]);
                const int thr = ActiveThreads();
                Demos::Readout("Execution", "%s",
                               engine_ == kGpu ? "GPU Compute"
                                               : (std::to_string(thr) + (thr == 1 ? " CPU thread" : " CPU threads")).c_str());
                const double mps = lastSubMs_ > 0.0005 ? (double)activeCount_ / (lastSubMs_ * 1e3) : 0.0;
                Demos::Readout("Substep", "%.3f ms  (%.1f Mpts/s)", lastSubMs_, mps);
                Glass::Tip("Average compute time per MLS-MPM substep (P2G -> Grid -> G2P) and throughput.");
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
        io.Int("tool", tool_);
        io.Int("particles", targetParticles_);
        io.Int("substeps", substeps_);
        io.Float("gravity", gravity_);
        io.Float("brush", brushRadius_);
        io.Float("waterK", waterK_);
        io.Float("snowHard", snowHardening_);
        io.Float("sandFric", sandFriction_);
        io.Float("jellyE", jellyE_);
        io.Float("damping", damping_);
        io.Bool("sticky", stickyWalls_);
        io.Float("psize", particleRadius_);
        io.Float("glow", glowStrength_);
        io.Float("spdtint", speedTint_);
        io.Float("bgshade", bgShade_);
        io.Bool("grid", showGrid_);
        io.Bool("single", singleThread_);
        if (io.Loading()) {
            preset_ = std::clamp(preset_, 0, kPresetCount - 1);
            wantEngine_ = std::clamp(wantEngine_, 0, 3);
            if (!avail_[wantEngine_]) wantEngine_ = kGpu;
            tool_ = std::clamp(tool_, 0, 4);
            targetParticles_ = std::clamp(targetParticles_, 5000, MpmK::kMaxParticles);
            substeps_ = std::clamp(substeps_, 4, 20);
            gravity_ = std::clamp(gravity_, -20.0f, 80.0f);
            brushRadius_ = std::clamp(brushRadius_, 4.0f, 24.0f);
            waterK_ = std::clamp(waterK_, 10.0f, 90.0f);
            snowHardening_ = std::clamp(snowHardening_, 2.0f, 16.0f);
            sandFriction_ = std::clamp(sandFriction_, 0.10f, 0.55f);
            jellyE_ = std::clamp(jellyE_, 15.0f, 120.0f);
            damping_ = std::clamp(damping_, 0.0f, 2.0f);
            particleRadius_ = std::clamp(particleRadius_, 0.6f, 1.8f);
            glowStrength_ = std::clamp(glowStrength_, 0.0f, 1.8f);
            speedTint_ = std::clamp(speedTint_, 0.0f, 2.0f);
            bgShade_ = std::clamp(bgShade_, 0.3f, 1.8f);
        }
    }

    void GetStats(Demos::Stats& s) const override
    {
        const double subMs = lastSubMs_;
        const double mps = subMs > 0.0005 ? (double)activeCount_ / (subMs * 1e3) : 0.0;
        char b0[48], b1[48], b2[48], b3[48];
        std::snprintf(b0, sizeof b0, "%.3f", subMs);
        std::snprintf(b1, sizeof b1, "%.1f", mps);
        std::snprintf(b2, sizeof b2, "%d", activeCount_);
        std::snprintf(b3, sizeof b3, "%dx%d", MpmK::kGridW, MpmK::kGridH);

        s.cards[0] = { "SUBSTEP", b0, "ms", "MLS-MPM compute time per substep (P2G -> Grid -> G2P)." };
        s.cards[1] = { "THROUGHPUT", b1, "Mpts/s", "Million particle-substep updates per second." };
        s.cards[2] = { "PARTICLES", b2, "", "Active material points across Water, Snow, Sand, and Jelly." };
        s.cards[3] = { "EULER GRID", b3, "", "Shared background MLS-MPM grid resolution." };
        s.history = (float)mps;

        char cap[96];
        std::snprintf(cap, sizeof cap, "%s  \xC2\xB7  %d pts  \xC2\xB7  %d substeps",
                      kPresets[preset_].name, activeCount_, substeps_);
        s.capsule = cap;

        if (engine_ == kGpu) {
            s.subtitle = "Material Lab  \xC2\xB7  D3D11 compute";
        } else {
            const int thr = ActiveThreads();
            s.subtitle = std::string("Material Lab  \xC2\xB7  CPU ") + kEngineShort[engine_] +
                         " (" + std::to_string(thr) + (thr == 1 ? " thread)" : " threads)");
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
            if (p >= 0 && p < kPresetCount) {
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
        } else if (k == "particles") {
            targetParticles_ = std::clamp(std::atoi(v.c_str()), 1000, MpmK::kMaxParticles);
            needSeed_ = true;
        } else if (k == "gravity") {
            gravity_ = std::clamp((float)std::atof(v.c_str()), -20.0f, 80.0f);
        } else if (k == "substeps") {
            substeps_ = std::clamp(std::atoi(v.c_str()), 4, 20);
        } else if (k == "threads") {
            singleThread_ = (std::atoi(v.c_str()) == 1);
        }
    }

private:
    static constexpr int kMaxCpuThreads = 16;

    int ActiveThreads() const
    {
        if (singleThread_ || !c_.pool) return 1;
        return std::clamp(c_.pool->Threads(), 1, kMaxCpuThreads);
    }

    void AllocateCpuBuffers()
    {
        const int cap = MpmK::kMaxParticles + 32;
        x_.resize(cap, 0.0f);    y_.resize(cap, 0.0f);
        vx_.resize(cap, 0.0f);   vy_.resize(cap, 0.0f);
        C00_.resize(cap, 0.0f);  C01_.resize(cap, 0.0f);  C10_.resize(cap, 0.0f);  C11_.resize(cap, 0.0f);
        F00_.resize(cap, 1.0f);  F01_.resize(cap, 0.0f);  F10_.resize(cap, 0.0f);  F11_.resize(cap, 1.0f);
        Jp_.resize(cap, 1.0f);   mass_.resize(cap, 0.25f);
        mat_.resize(cap, 0u);    seed_.resize(cap, 0u);

        soa_.x = x_.data();     soa_.y = y_.data();
        soa_.vx = vx_.data();   soa_.vy = vy_.data();
        soa_.C00 = C00_.data(); soa_.C01 = C01_.data(); soa_.C10 = C10_.data(); soa_.C11 = C11_.data();
        soa_.F00 = F00_.data(); soa_.F01 = F01_.data(); soa_.F10 = F10_.data(); soa_.F11 = F11_.data();
        soa_.Jp = Jp_.data();   soa_.mass = mass_.data();
        soa_.mat = mat_.data(); soa_.seed = seed_.data();

        localGridMem_.resize(kMaxCpuThreads);
        localGridBufs_.resize(kMaxCpuThreads);
        for (int t = 0; t < kMaxCpuThreads; ++t) {
            localGridMem_[t].m.resize(MpmK::kGridNodes + 16, 0.0f);
            localGridMem_[t].vx.resize(MpmK::kGridNodes + 16, 0.0f);
            localGridMem_[t].vy.resize(MpmK::kGridNodes + 16, 0.0f);
            localGridBufs_[t].m  = localGridMem_[t].m.data();
            localGridBufs_[t].vx = localGridMem_[t].vx.data();
            localGridBufs_[t].vy = localGridMem_[t].vy.data();
        }
        mergedGridMem_.m.resize(MpmK::kGridNodes + 16, 0.0f);
        mergedGridMem_.vx.resize(MpmK::kGridNodes + 16, 0.0f);
        mergedGridMem_.vy.resize(MpmK::kGridNodes + 16, 0.0f);
        mergedGrid_.m  = mergedGridMem_.m.data();
        mergedGrid_.vx = mergedGridMem_.vx.data();
        mergedGrid_.vy = mergedGridMem_.vy.data();

        visCpu_.resize(MpmK::kMaxParticles);
        gpuScratch_.resize(MpmK::kMaxParticles);
    }

    bool CreateSimBuffers()
    {
        if (!particles_.Create(c_.dev, sizeof(GpuParticle), MpmK::kMaxParticles)) return false;
        if (!gridFix_.Create(c_.dev, sizeof(int32_t), MpmK::kGridNodes * 3)) return false;
        if (!gridVel_.Create(c_.dev, sizeof(float) * 4, MpmK::kGridNodes)) return false;
        if (!visBuf_.Create(c_.dev, sizeof(VisParticle), MpmK::kMaxParticles)) return false;

        D3D11_BUFFER_DESC sd = {};
        sd.ByteWidth = (UINT)(sizeof(GpuParticle) * MpmK::kMaxParticles);
        sd.Usage = D3D11_USAGE_STAGING;
        sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        return SUCCEEDED(c_.dev->CreateBuffer(&sd, nullptr, &stagingParticles_));
    }

    bool CreateRenderTargets(int w, int h)
    {
        accumBuf_.Release();
        hdr_.Release();
        out_.Release();
        return accumBuf_.Create(c_.dev, sizeof(uint32_t), (UINT)w * (UINT)h * 4u) &&
               hdr_.Create(c_.dev, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT) &&
               out_.Create(c_.dev, w, h, DXGI_FORMAT_R8G8B8A8_UNORM);
    }

    void ComputeTankRect(const Demos::FrameArgs& a, int rw, int rh)
    {
        const float sx0 = a.safe.x0 * (float)rw / (float)std::max(1, a.width);
        const float sy0 = a.safe.y0 * (float)rh / (float)std::max(1, a.height);
        const float sx1 = a.safe.x1 * (float)rw / (float)std::max(1, a.width);
        const float sy1 = a.safe.y1 * (float)rh / (float)std::max(1, a.height);

        const float sw = std::max(64.0f, sx1 - sx0);
        const float sh = std::max(64.0f, sy1 - sy0);
        const float pad = std::min(sw, sh) * 0.035f;
        const float aw = std::max(32.0f, sw - 2.0f * pad);
        const float ah = std::max(32.0f, sh - 2.0f * pad);

        const float tankAspect = (float)MpmK::kGridW / (float)MpmK::kGridH;
        float tw = aw;
        float th = aw / tankAspect;
        if (th > ah) {
            th = ah;
            tw = ah * tankAspect;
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
        mouseForce_ = 0.0f;
        cursorActive_ = false;
        spawnCount_ = 0;

        if (!a.input.hover) return;

        if (a.input.wheel != 0.0f) {
            brushRadius_ = std::clamp(brushRadius_ + a.input.wheel * 1.5f, 4.0f, 24.0f);
        }

        const float px = a.input.u * (float)rw;
        const float py = a.input.v * (float)rh;
        const float tw = std::max(1.0f, tankX1_ - tankX0_);
        const float th = std::max(1.0f, tankY1_ - tankY0_);
        const float gx = (px - tankX0_) / tw * (float)MpmK::kGridW;
        const float gy = (py - tankY0_) / th * (float)MpmK::kGridH;
        const float dvx = (a.input.du * (float)rw) / tw * (float)MpmK::kGridW;
        const float dvy = (a.input.dv * (float)rh) / th * (float)MpmK::kGridH;

        if (gx >= 0.0f && gx <= (float)MpmK::kGridW && gy >= 0.0f && gy <= (float)MpmK::kGridH) {
            cursorActive_ = true;
            cursorGx_ = gx;
            cursorGy_ = gy;
        }

        const bool stirring = (tool_ == kToolStir && a.input.down[0]) || a.input.down[1];
        const bool spawning = (tool_ != kToolStir && a.input.down[0]);

        if (stirring && cursorActive_) {
            const float invDt = 1.0f / std::max(a.dt, 0.008f);
            mouseX_ = gx;
            mouseY_ = gy;
            mouseVX_ = std::clamp(dvx * invDt * 1.35f, -320.0f, 320.0f);
            mouseVY_ = std::clamp(dvy * invDt * 1.35f, -320.0f, 320.0f);
            mouseForce_ = 16.0f;
        }

        if (spawning && cursorActive_) {
            const uint32_t spawnMat = (uint32_t)(tool_ - 1);
            const int batch = 48;
            spawnMat_ = spawnMat;
            spawnX_ = gx;
            spawnY_ = gy;
            const float invDt = 1.0f / std::max(a.dt, 0.008f);
            spawnVX_ = std::clamp(dvx * invDt * 0.5f, -180.0f, 180.0f);
            spawnVY_ = std::clamp(dvy * invDt * 0.5f, -180.0f, 180.0f);

            if (engine_ == kGpu) {
                spawnStart_ = (uint32_t)spawnCursor_;
                spawnCount_ = (uint32_t)batch;
                spawnCursor_ = (spawnCursor_ + batch) % MpmK::kMaxParticles;
                activeCount_ = std::min(MpmK::kMaxParticles, activeCount_ + batch);
                spawnPending_ = true;
            } else {
                SpawnCpu(batch, spawnMat);
            }
        }
    }

    void SpawnCpu(int batch, uint32_t mat)
    {
        const float rho = (mat == 0u) ? 1.0f : ((mat == 1u) ? 1.15f : ((mat == 2u) ? 1.55f : 1.05f));
        const float pm = 0.25f * rho;
        for (int k = 0; k < batch; ++k) {
            const int idx = (spawnCursor_ + k) % MpmK::kMaxParticles;
            rngState_ = rngState_ * 1664525u + 1013904223u;
            const uint32_t h0 = rngState_;
            rngState_ = rngState_ * 1664525u + 1013904223u;
            const uint32_t h1 = rngState_;
            const float r = std::sqrt((float)(h0 & 0xFFFFu) / 65536.0f) * std::max(brushRadius_ * 0.55f, 1.5f);
            const float ang = ((float)(h1 & 0xFFFFu) / 65536.0f) * 6.2831853f;
            x_[idx] = std::clamp(spawnX_ + std::cos(ang) * r, 3.2f, (float)MpmK::kGridW - 3.2f);
            y_[idx] = std::clamp(spawnY_ + std::sin(ang) * r, 3.2f, (float)MpmK::kGridH - 3.2f);
            vx_[idx] = spawnVX_ * 0.45f;
            vy_[idx] = spawnVY_ * 0.45f;
            C00_[idx] = C01_[idx] = C10_[idx] = C11_[idx] = 0.0f;
            F00_[idx] = 1.0f; F01_[idx] = 0.0f; F10_[idx] = 0.0f; F11_[idx] = 1.0f;
            Jp_[idx] = 1.0f;
            mass_[idx] = pm;
            mat_[idx] = mat;
            seed_[idx] = h0;
        }
        spawnCursor_ = (spawnCursor_ + batch) % MpmK::kMaxParticles;
        activeCount_ = std::min(MpmK::kMaxParticles, activeCount_ + batch);
    }

    void SwitchEngine(int target)
    {
        if (target == engine_) return;
        if (engine_ == kGpu && target != kGpu) {
            ReadbackGpuToCpu();
        } else if (engine_ != kGpu && target == kGpu) {
            UploadCpuToGpu();
        }
        engine_ = target;
    }

    void ReadbackGpuToCpu()
    {
        if (!stagingParticles_ || !particles_.buf || activeCount_ <= 0) return;
        c_.ctx->CopyResource(stagingParticles_, particles_.buf);
        D3D11_MAPPED_SUBRESOURCE m = {};
        if (SUCCEEDED(c_.ctx->Map(stagingParticles_, 0, D3D11_MAP_READ, 0, &m))) {
            const GpuParticle* src = (const GpuParticle*)m.pData;
            for (int i = 0; i < activeCount_; ++i) {
                const GpuParticle& gp = src[i];
                x_[i] = gp.x;     y_[i] = gp.y;
                vx_[i] = gp.vx;   vy_[i] = gp.vy;
                C00_[i] = gp.C00; C01_[i] = gp.C01; C10_[i] = gp.C10; C11_[i] = gp.C11;
                F00_[i] = gp.F00; F01_[i] = gp.F01; F10_[i] = gp.F10; F11_[i] = gp.F11;
                Jp_[i] = gp.Jp;   mass_[i] = gp.mass;
                mat_[i] = gp.mat; seed_[i] = gp.seed;
            }
            c_.ctx->Unmap(stagingParticles_, 0);
        }
    }

    void UploadCpuToGpu()
    {
        if (!particles_.buf || activeCount_ <= 0) return;
        for (int i = 0; i < activeCount_; ++i) {
            GpuParticle& gp = gpuScratch_[i];
            gp.x = x_[i];     gp.y = y_[i];
            gp.vx = vx_[i];   gp.vy = vy_[i];
            gp.C00 = C00_[i]; gp.C01 = C01_[i]; gp.C10 = C10_[i]; gp.C11 = C11_[i];
            gp.F00 = F00_[i]; gp.F01 = F01_[i]; gp.F10 = F10_[i]; gp.F11 = F11_[i];
            gp.Jp = Jp_[i];   gp.mass = mass_[i];
            gp.mat = mat_[i]; gp.seed = seed_[i];
        }
        D3D11_BOX box = { 0, 0, 0, (UINT)(activeCount_ * sizeof(GpuParticle)), 1, 1 };
        c_.ctx->UpdateSubresource(particles_.buf, 0, &box, gpuScratch_.data(), 0, 0);
    }

    void SeedPreset(int pIdx)
    {
        preset_ = std::clamp(pIdx, 0, kPresetCount - 1);

        struct Shape {
            bool isDisk;
            float x0, y0, x1, y1; // box [x0..x1]x[y0..y1], or disk center(x0,y0) radius x1
            float vx, vy;
            uint32_t mat;
            float weight;
        };
        std::vector<Shape> shapes;

        if (preset_ == 0) {
            // Snowball Smash: two snowballs colliding over water pool, sand banks, and jelly cushion
            shapes.push_back({ true,  40.0f, 42.0f, 14.5f, 0.0f,  88.0f, -18.0f, MpmK::kSnow,  1.25f });
            shapes.push_back({ true, 152.0f, 40.0f, 14.5f, 0.0f, -88.0f, -18.0f, MpmK::kSnow,  1.25f });
            shapes.push_back({ false, 50.0f, 76.0f, 142.0f, 103.5f,  0.0f, 0.0f, MpmK::kWater, 1.00f });
            shapes.push_back({ false,  6.0f, 84.0f,  49.5f, 103.5f,  0.0f, 0.0f, MpmK::kSand,  1.15f });
            shapes.push_back({ false,142.5f, 84.0f, 186.0f, 103.5f,  0.0f, 0.0f, MpmK::kSand,  1.15f });
            shapes.push_back({ false, 87.0f, 59.0f, 105.0f,  75.5f,  0.0f, 0.0f, MpmK::kJelly, 1.25f });
        } else if (preset_ == 1) {
            // Dam Break: collapsing water column hitting stacked jelly blocks & sand berm
            shapes.push_back({ false,  5.0f, 18.0f,  58.0f, 103.5f,  8.0f, 0.0f, MpmK::kWater, 1.00f });
            shapes.push_back({ false, 84.0f, 74.0f, 104.0f, 103.5f,  0.0f, 0.0f, MpmK::kJelly, 1.20f });
            shapes.push_back({ false, 86.0f, 51.0f, 102.0f,  72.0f,  0.0f, 0.0f, MpmK::kJelly, 1.20f });
            shapes.push_back({ false,122.0f, 78.0f, 185.0f, 103.5f,  0.0f, 0.0f, MpmK::kSand,  1.15f });
            shapes.push_back({ true, 152.0f, 66.0f,  10.0f,   0.0f,  0.0f, 0.0f, MpmK::kSnow,  1.20f });
        } else if (preset_ == 2) {
            // Sand & Water: twin sand dunes washed by overhead water & snow caps
            shapes.push_back({ false, 12.0f, 68.0f,  78.0f, 103.5f,  0.0f, 0.0f, MpmK::kSand,  1.15f });
            shapes.push_back({ false,114.0f, 74.0f, 180.0f, 103.5f,  0.0f, 0.0f, MpmK::kSand,  1.15f });
            shapes.push_back({ false, 44.0f, 14.0f, 148.0f,  42.0f,  0.0f, 8.0f, MpmK::kWater, 1.00f });
            shapes.push_back({ true,  45.0f, 56.0f,  10.0f,   0.0f,  0.0f, 0.0f, MpmK::kSnow,  1.20f });
            shapes.push_back({ true, 147.0f, 62.0f,  10.0f,   0.0f,  0.0f, 0.0f, MpmK::kSnow,  1.20f });
            shapes.push_back({ true,  96.0f, 88.0f,  11.0f,   0.0f,  0.0f, 0.0f, MpmK::kJelly, 1.20f });
        } else if (preset_ == 3) {
            // Jelly Drop: three bouncy jelly blocks dropping onto snow mattress + water/sand pool
            shapes.push_back({ false, 34.0f, 14.0f,  56.0f,  36.0f,  6.0f, 0.0f, MpmK::kJelly, 1.25f });
            shapes.push_back({ false, 85.0f, 10.0f, 107.0f,  32.0f,  0.0f, 0.0f, MpmK::kJelly, 1.25f });
            shapes.push_back({ false,136.0f, 18.0f, 158.0f,  40.0f, -6.0f, 0.0f, MpmK::kJelly, 1.25f });
            shapes.push_back({ false, 24.0f, 66.0f, 168.0f,  83.0f,  0.0f, 0.0f, MpmK::kSnow,  1.15f });
            shapes.push_back({ false,  8.0f, 86.0f, 184.0f, 103.5f,  0.0f, 0.0f, MpmK::kWater, 1.00f });
            shapes.push_back({ false, 64.0f, 92.0f, 128.0f, 103.5f,  0.0f, 0.0f, MpmK::kSand,  1.15f });
        } else {
            // Avalanche: snow & sand slab + jelly boulders sliding down ramp into water pool
            shapes.push_back({ false, 10.0f,  6.0f,  88.0f,  30.0f, 12.0f, 4.0f, MpmK::kSnow,  1.20f });
            shapes.push_back({ false, 16.0f, 31.0f,  74.0f,  42.0f, 10.0f, 2.0f, MpmK::kSand,  1.15f });
            shapes.push_back({ true,  44.0f, 14.0f,   7.5f,   0.0f, 14.0f, 0.0f, MpmK::kJelly, 1.25f });
            shapes.push_back({ true,  74.0f, 22.0f,   7.5f,   0.0f, 14.0f, 0.0f, MpmK::kJelly, 1.25f });
            shapes.push_back({ false,126.0f, 80.0f, 186.0f, 103.5f,  0.0f, 0.0f, MpmK::kWater, 1.00f });
        }

        double totalWeightedArea = 0.0;
        for (const Shape& sh : shapes) {
            const double area = sh.isDisk
                ? 3.14159265 * (double)sh.x1 * (double)sh.x1
                : (double)(sh.x1 - sh.x0) * (double)(sh.y1 - sh.y0);
            totalWeightedArea += area * (double)sh.weight;
        }
        const double ptsPerArea = (double)targetParticles_ / std::max(totalWeightedArea, 1.0);

        int idx = 0;
        uint32_t rng = 0x13579BDFu + (uint32_t)preset_ * 7919u;
        auto nextRand01 = [&]() -> float {
            rng = rng * 1664525u + 1013904223u;
            return (float)(rng >> 8) * (1.0f / 16777216.0f);
        };

        for (size_t s = 0; s < shapes.size() && idx < MpmK::kMaxParticles; ++s) {
            const Shape& sh = shapes[s];
            const double area = sh.isDisk
                ? 3.14159265 * (double)sh.x1 * (double)sh.x1
                : (double)(sh.x1 - sh.x0) * (double)(sh.y1 - sh.y0);
            const double spacing = std::sqrt(1.0 / std::max(ptsPerArea * sh.weight, 0.05));
            const float step = (float)std::max(0.18, spacing);
            const float rho = (sh.mat == 0u) ? 1.0f : ((sh.mat == 1u) ? 1.15f : ((sh.mat == 2u) ? 1.55f : 1.05f));
            const float pm = 0.25f * rho;

            const float minX = sh.isDisk ? (sh.x0 - sh.x1) : sh.x0;
            const float maxX = sh.isDisk ? (sh.x0 + sh.x1) : sh.x1;
            const float minY = sh.isDisk ? (sh.y0 - sh.x1) : sh.y0;
            const float maxY = sh.isDisk ? (sh.y0 + sh.x1) : sh.y1;

            for (float py = minY + 0.5f * step; py < maxY && idx < MpmK::kMaxParticles; py += step) {
                for (float px = minX + 0.5f * step; px < maxX && idx < MpmK::kMaxParticles; px += step) {
                    const float jx = px + (nextRand01() - 0.5f) * step * 0.65f;
                    const float jy = py + (nextRand01() - 0.5f) * step * 0.65f;
                    if (sh.isDisk) {
                        const float dx = jx - sh.x0, dy = jy - sh.y0;
                        if (dx * dx + dy * dy > sh.x1 * sh.x1) continue;
                    }
                    float cx = std::clamp(jx, 3.2f, (float)MpmK::kGridW - 3.2f);
                    float cy = std::clamp(jy, 3.2f, (float)MpmK::kGridH - 3.2f);
                    if (kPresets[preset_].ramp && cx < 128.0f) {
                        const float ry = 26.0f + 0.46875f * cx - 0.8f;
                        if (cy > ry) cy = std::max(3.2f, ry);
                    }
                    x_[idx] = cx;
                    y_[idx] = cy;
                    vx_[idx] = sh.vx;
                    vy_[idx] = sh.vy;
                    C00_[idx] = C01_[idx] = C10_[idx] = C11_[idx] = 0.0f;
                    F00_[idx] = 1.0f; F01_[idx] = 0.0f; F10_[idx] = 0.0f; F11_[idx] = 1.0f;
                    Jp_[idx] = 1.0f;
                    mass_[idx] = pm;
                    mat_[idx] = sh.mat;
                    seed_[idx] = rng ^ (uint32_t)idx;
                    ++idx;
                }
            }
        }

        activeCount_ = idx;
        spawnCursor_ = idx % MpmK::kMaxParticles;
        rngState_ = rng;
        subAcc_ = 0.0f;

        if (engine_ == kGpu) {
            UploadCpuToGpu();
        }
    }

    SimCB BuildSimCB() const
    {
        SimCB cb = {};
        cb.count = (uint32_t)activeCount_;
        cb.gridW = (uint32_t)MpmK::kGridW;
        cb.gridH = (uint32_t)MpmK::kGridH;
        cb.gridNodes = (uint32_t)MpmK::kGridNodes;

        cb.dt = subDt_;
        cb.gravity = gravity_;
        cb.waterK = waterK_;
        cb.snowE = snowE_;

        cb.snowNu = 0.20f;
        cb.snowHardening = snowHardening_;
        cb.sandE = sandE_;
        cb.sandNu = 0.25f;

        cb.sandFriction = sandFriction_;
        cb.jellyE = jellyE_;
        cb.jellyNu = 0.22f;
        cb.damping = damping_;

        cb.boundarySticky = stickyWalls_ ? 1u : 0u;
        cb.rampEnabled = kPresets[preset_].ramp ? 1u : 0u;
        cb.spawnStart = spawnStart_;
        cb.spawnCount = spawnCount_;

        cb.mouseX = (spawnCount_ > 0) ? spawnX_ : mouseX_;
        cb.mouseY = (spawnCount_ > 0) ? spawnY_ : mouseY_;
        cb.mouseVX = (spawnCount_ > 0) ? spawnVX_ : mouseVX_;
        cb.mouseVY = (spawnCount_ > 0) ? spawnVY_ : mouseVY_;

        cb.mouseRadius = brushRadius_;
        cb.mouseForce = mouseForce_;
        cb.spawnMat = spawnMat_;
        cb.spawnSeed = rngState_;

        cb.outW = (uint32_t)curW_;
        cb.outH = (uint32_t)curH_;
        cb.useVisBuf = (engine_ == kGpu) ? 0u : 1u;
        cb.showGrid = showGrid_ ? 1u : 0u;

        cb.tankX0 = tankX0_;
        cb.tankY0 = tankY0_;
        cb.tankX1 = tankX1_;
        cb.tankY1 = tankY1_;

        cb.particleRadius = particleRadius_;
        cb.glowStrength = glowStrength_;
        cb.speedTint = speedTint_;
        cb.bgShade = bgShade_;

        cb.cursorGx = cursorGx_;
        cb.cursorGy = cursorGy_;
        cb.cursorRadiusG = brushRadius_;
        cb.cursorActive = cursorActive_ ? 1.0f : 0.0f;
        return cb;
    }

    MpmK::Params BuildCpuParams() const
    {
        MpmK::Params p = {};
        p.count = activeCount_;
        p.gridW = MpmK::kGridW;
        p.gridH = MpmK::kGridH;
        p.dt = subDt_;
        p.gravity = gravity_;
        p.waterK = waterK_;
        p.snowE = snowE_;
        p.snowNu = 0.20f;
        p.snowHardening = snowHardening_;
        p.sandE = sandE_;
        p.sandNu = 0.25f;
        p.sandFriction = sandFriction_;
        p.jellyE = jellyE_;
        p.jellyNu = 0.22f;
        p.damping = damping_;
        p.boundarySticky = stickyWalls_ ? 1 : 0;
        p.rampEnabled = kPresets[preset_].ramp ? 1 : 0;
        p.mouseX = mouseX_;
        p.mouseY = mouseY_;
        p.mouseVX = mouseVX_;
        p.mouseVY = mouseVY_;
        p.mouseRadius = brushRadius_;
        p.mouseForce = mouseForce_;
        return p;
    }

    void DispatchSpawnGpu()
    {
        if (spawnCount_ == 0) return;
        rngState_ = rngState_ * 1664525u + 1013904223u;
        SimCB cb = BuildSimCB();
        cb_.Update(c_.ctx, cb);
        Demos::Dispatch(c_.ctx, csSpawn_, { {}, { particles_.uav }, { cb_.buf } }, spawnCount_, 1, 1, 64, 1, 1);
    }

    void StepGpu(int nSub)
    {
        if (spawnPending_) {
            DispatchSpawnGpu();
        }
        SimCB cb = BuildSimCB();
        cb_.Update(c_.ctx, cb);

        timer_.Begin(c_.ctx);
        for (int s = 0; s < nSub; ++s) {
            Demos::Dispatch(c_.ctx, csClearGrid_, { {}, { nullptr, gridFix_.uav }, { cb_.buf } },
                            (UINT)(MpmK::kGridNodes * 3), 1, 1, 256, 1, 1);
            Demos::Dispatch(c_.ctx, csP2G_, { { particles_.srv }, { nullptr, gridFix_.uav }, { cb_.buf } },
                            (UINT)activeCount_, 1, 1, 64, 1, 1);
            Demos::Dispatch(c_.ctx, csGrid_, { { nullptr, gridFix_.srv }, { nullptr, nullptr, gridVel_.uav }, { cb_.buf } },
                            (UINT)MpmK::kGridNodes, 1, 1, 64, 1, 1);
            Demos::Dispatch(c_.ctx, csG2P_, { { nullptr, nullptr, gridVel_.srv }, { particles_.uav }, { cb_.buf } },
                            (UINT)activeCount_, 1, 1, 64, 1, 1);
        }
        timer_.End(c_.ctx);
        const double ms = timer_.Ms();
        if (ms > 0.0 && nSub > 0) {
            const double sub = ms / (double)nSub;
            lastSubMs_ = lastSubMs_ > 0.0 ? (lastSubMs_ * 0.70 + sub * 0.30) : sub;
        }
    }

    void StepCpu(int nSub)
    {
        const MpmK::Params p = BuildCpuParams();
        const int nThreads = ActiveThreads();

        const MpmK::P2GChunkFn p2gFn =
            (engine_ == kAvx512 && avail_[kAvx512]) ? &MpmK::P2GChunkAvx512 :
            (engine_ == kAvx2   && avail_[kAvx2])   ? &MpmK::P2GChunkAvx2   :
                                                      &MpmK::P2GChunkScalar;
        const MpmK::GridStepFn gridFn =
            (engine_ == kAvx512 && avail_[kAvx512]) ? &MpmK::GridStepAvx512 :
            (engine_ == kAvx2   && avail_[kAvx2])   ? &MpmK::GridStepAvx2   :
                                                      &MpmK::GridStepScalar;
        const MpmK::G2PChunkFn g2pFn =
            (engine_ == kAvx512 && avail_[kAvx512]) ? &MpmK::G2PChunkAvx512 :
            (engine_ == kAvx2   && avail_[kAvx2])   ? &MpmK::G2PChunkAvx2   :
                                                      &MpmK::G2PChunkScalar;

        const double t0 = NowMs();
        for (int s = 0; s < nSub; ++s) {
            if (nThreads > 1 && c_.pool) {
                c_.pool->Start(nThreads, [&](int tile, int) {
                    MpmK::GridBuf& lg = localGridBufs_[tile];
                    std::memset(lg.m,  0, MpmK::kGridNodes * sizeof(float));
                    std::memset(lg.vx, 0, MpmK::kGridNodes * sizeof(float));
                    std::memset(lg.vy, 0, MpmK::kGridNodes * sizeof(float));
                    const int i0 = (int)((long long)activeCount_ * tile / nThreads) & ~15;
                    const int i1 = (tile + 1 == nThreads)
                        ? activeCount_
                        : ((int)((long long)activeCount_ * (tile + 1) / nThreads) & ~15);
                    if (i1 > i0) p2gFn(p, soa_, i0, i1, lg);
                });
                c_.pool->Wait();

                c_.pool->Start(nThreads, [&](int tile, int) {
                    const int n0 = (int)((long long)MpmK::kGridNodes * tile / nThreads) & ~15;
                    const int n1 = (tile + 1 == nThreads)
                        ? MpmK::kGridNodes
                        : ((int)((long long)MpmK::kGridNodes * (tile + 1) / nThreads) & ~15);
                    if (n1 > n0) gridFn(p, localGridBufs_.data(), nThreads, mergedGrid_, n0, n1);
                });
                c_.pool->Wait();

                c_.pool->Start(nThreads, [&](int tile, int) {
                    const int i0 = (int)((long long)activeCount_ * tile / nThreads) & ~15;
                    const int i1 = (tile + 1 == nThreads)
                        ? activeCount_
                        : ((int)((long long)activeCount_ * (tile + 1) / nThreads) & ~15);
                    if (i1 > i0) g2pFn(p, soa_, i0, i1, mergedGrid_);
                });
                c_.pool->Wait();
            } else {
                MpmK::GridBuf& lg = localGridBufs_[0];
                std::memset(lg.m,  0, MpmK::kGridNodes * sizeof(float));
                std::memset(lg.vx, 0, MpmK::kGridNodes * sizeof(float));
                std::memset(lg.vy, 0, MpmK::kGridNodes * sizeof(float));
                p2gFn(p, soa_, 0, activeCount_, lg);
                gridFn(p, &lg, 1, mergedGrid_, 0, MpmK::kGridNodes);
                g2pFn(p, soa_, 0, activeCount_, mergedGrid_);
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
        if (engine_ != kGpu && activeCount_ > 0) {
            for (int i = 0; i < activeCount_; ++i) {
                visCpu_[i].x = x_[i];
                visCpu_[i].y = y_[i];
                visCpu_[i].speed = std::sqrt(vx_[i] * vx_[i] + vy_[i] * vy_[i]);
                visCpu_[i].matSeed = (mat_[i] & 3u) | (seed_[i] << 2);
            }
            D3D11_BOX box = { 0, 0, 0, (UINT)(activeCount_ * sizeof(VisParticle)), 1, 1 };
            c_.ctx->UpdateSubresource(visBuf_.buf, 0, &box, visCpu_.data(), 0, 0);
        }

        SimCB cb = BuildSimCB();
        cb_.Update(c_.ctx, cb);

        Demos::Dispatch(c_.ctx, csClearAccum_, { {}, { nullptr, nullptr, nullptr, accumBuf_.uav }, { cb_.buf } },
                        (UINT)(curW_ * curH_ * 4), 1, 1, 256, 1, 1);
        if (activeCount_ > 0) {
            Demos::Dispatch(c_.ctx, csSplat_,
                            { { particles_.srv, nullptr, nullptr, visBuf_.srv },
                              { nullptr, nullptr, nullptr, accumBuf_.uav },
                              { cb_.buf } },
                            (UINT)activeCount_, 1, 1, 64, 1, 1);
        }
        Demos::Dispatch(c_.ctx, csResolve_,
                        { { nullptr, nullptr, nullptr, nullptr, accumBuf_.srv },
                          { nullptr, nullptr, nullptr, nullptr, hdr_.uav },
                          { cb_.buf } },
                        (UINT)curW_, (UINT)curH_, 1, 8, 8, 1);
        Demos::Dispatch(c_.ctx, csTone_,
                        { { nullptr, nullptr, nullptr, nullptr, nullptr, hdr_.srv },
                          { nullptr, nullptr, nullptr, nullptr, nullptr, out_.uav },
                          { cb_.buf } },
                        (UINT)curW_, (UINT)curH_, 1, 8, 8, 1);
    }

    void DrawEngineSelector(float fullWidth)
    {
        const float gap = ImGui::GetStyle().ItemSpacing.x;
        const float bw = (fullWidth - gap * 3.0f) * 0.25f;
        const char* tips[4] = {
            "D3D11 Compute: GPU fixed-point InterlockedAdd P2G + Grid + G2P.",
            avail_[kAvx512] ? "CPU AVX-512F: 16 particles/nodes per ZMM register with __mmask16 masking."
                            : "CPU AVX-512F: unavailable on this CPU / OS.",
            avail_[kAvx2]   ? "CPU AVX2 + FMA: 8 particles/nodes per YMM register with thread-local grid scatter."
                            : "CPU AVX2 + FMA: unavailable on this CPU / OS.",
            "CPU Scalar: 1 particle at a time, multi-threaded across CPU cores."
        };
        for (int i = 0; i < 4; ++i) {
            if (i > 0) ImGui::SameLine(0, gap);
            ImGui::PushID(200 + i);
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
    ID3D11ComputeShader *csClearGrid_ = nullptr, *csP2G_ = nullptr, *csGrid_ = nullptr, *csG2P_ = nullptr;
    ID3D11ComputeShader *csSpawn_ = nullptr, *csClearAccum_ = nullptr, *csSplat_ = nullptr, *csResolve_ = nullptr, *csTone_ = nullptr;

    Demos::Buffer particles_, gridFix_, gridVel_, visBuf_, accumBuf_;
    Demos::Tex2D hdr_, out_;
    ID3D11Buffer* stagingParticles_ = nullptr;
    Demos::ConstBuf<SimCB> cb_;
    Demos::GpuTimer timer_;

    // CPU SoA particle state
    std::vector<float> x_, y_, vx_, vy_;
    std::vector<float> C00_, C01_, C10_, C11_;
    std::vector<float> F00_, F01_, F10_, F11_;
    std::vector<float> Jp_, mass_;
    std::vector<uint32_t> mat_, seed_;
    MpmK::StateSoA soa_;

    struct CpuGridMem { std::vector<float> m, vx, vy; };
    std::vector<CpuGridMem> localGridMem_;
    std::vector<MpmK::GridBuf> localGridBufs_;
    CpuGridMem mergedGridMem_;
    MpmK::GridBuf mergedGrid_;

    std::vector<VisParticle> visCpu_;
    std::vector<GpuParticle> gpuScratch_;

    bool avail_[4] = { true, false, false, true };
    bool gpuFailed_ = false;
    bool hasFrame_ = false;
    bool needSeed_ = true;
    bool spawnPending_ = false;

    int engine_ = kGpu;
    int wantEngine_ = kGpu;
    int preset_ = 0;
    int tool_ = kToolStir;
    int targetParticles_ = 40000;
    int activeCount_ = 0;
    int spawnCursor_ = 0;
    int substeps_ = 12;
    uint32_t rngState_ = 0x9E3779B9u;

    float subDt_ = 0.00024f;
    float subAcc_ = 0.0f;
    float gravity_ = 42.0f;
    float waterK_ = 45.0f;
    float snowE_ = 40.0f;
    float snowHardening_ = 10.0f;
    float sandE_ = 85.0f;
    float sandFriction_ = 0.30f;
    float jellyE_ = 65.0f;
    float damping_ = 0.15f;
    bool stickyWalls_ = false;

    float brushRadius_ = 11.0f;
    float particleRadius_ = 1.25f;
    float glowStrength_ = 0.55f;
    float speedTint_ = 1.0f;
    float bgShade_ = 1.0f;
    bool showGrid_ = true;
    bool singleThread_ = false;

    float tankX0_ = 0, tankY0_ = 0, tankX1_ = 100, tankY1_ = 100;
    float mouseX_ = 0, mouseY_ = 0, mouseVX_ = 0, mouseVY_ = 0, mouseForce_ = 0;
    float spawnX_ = 0, spawnY_ = 0, spawnVX_ = 0, spawnVY_ = 0;
    uint32_t spawnStart_ = 0, spawnCount_ = 0, spawnMat_ = 0;
    float cursorGx_ = 0, cursorGy_ = 0;
    bool cursorActive_ = false;

    int curW_ = 0, curH_ = 0;
    double lastSubMs_ = 0.0;
};

} // namespace

REGISTER_DEMO(9, "mpm", MpmDemo);
