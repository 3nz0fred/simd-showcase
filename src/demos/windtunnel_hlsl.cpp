// Wind Tunnel: the HLSL compute shaders (one source, many entry points), split into chunks because a
// single MSVC string literal is limited to ~16 KB.
#include "windtunnel.h"

namespace wt {

static const char* const kChunk0 = R"HLSL(
// ---------------------------------------------------------------- constants
cbuffer S : register(b0)
{
    int gridW, gridH, dyeW, dyeH;
    int outW, outH, periodic, sharp;
    float dt, inflow, wobble, time;
    float vort, viscK, velKeep, dyeKeep;
    float buoy, vmax; int lanes; int colorMode;
    float laneDuty, omega, fanX, fanY;
    float fanVX, fanVY, fanR, fanK;
    float smokeX, smokeY, smokeR, smokeAmt;
    float dyeR, dyeG, dyeB, lanePhase;
    float smokeIn, partDt; int sharpV; float avgAlpha;
    int probeCellX, probeCellY; float cpScale, frontal;
    float spongeCells, spongeRate, pad5, pad6;
};
cbuffer D : register(b1)
{
    int view, partOverlay, partCount, partColorMode;
    float expo, glow, trailDecay, partGain;
    float bgR, bgG, bgB, rimGlow;
    float pressScale, vortScale, licLen, licWave;
    float cpRange; int cpAvg; float partLife, frameNo;
    float partSigma, partSeed, pad3, pad4;
};

Texture2D<float2> velT  : register(t0);
Texture2D<float2> velT2 : register(t1);
Texture2D<float4> dyeT  : register(t2);
Texture2D<float4> dyeT2 : register(t3);
Texture2D<float>  maskT : register(t4);
Texture2D<float>  presT : register(t5);
Texture2D<float>  auxT  : register(t6);      // curl, or divergence, depending on the pass
Texture2D<float4> palT  : register(t7);
Texture2D<float4> trailT: register(t8);
StructuredBuffer<uint> accumS : register(t9);
Texture2D<float>  refT  : register(t10);     // 1x1: inflow pressure, the Cp reference
Texture2D<float>  avgT  : register(t11);     // time-averaged Cp

SamplerState sC : register(s0);   // linear, clamp
SamplerState sY : register(s1);   // linear, clamp in x / wrap in y

RWTexture2D<float2> outVel  : register(u0);
RWTexture2D<float4> outDye  : register(u1);
RWTexture2D<float>  outF    : register(u2);
RWTexture2D<float>  presRW  : register(u3);
RWTexture2D<float4> outImg  : register(u4);
RWStructuredBuffer<float4> parts : register(u5);
RWStructuredBuffer<uint> accum   : register(u6);
RWStructuredBuffer<uint> stat    : register(u7);
RWStructuredBuffer<float4> rows  : register(u7);     // row pass writes here
RWStructuredBuffer<float4> rowsIn : register(u6);    // sum pass reads here

// ---------------------------------------------------------------- helpers
int WrapY(int y) { return (y % gridH + gridH) % gridH; }

// 1 where the cell is solid (obstacle, or a wall above/below when not periodic); x is clamped.
float M(int2 q)
{
    if (q.y < 0 || q.y >= gridH) { if (!periodic) return 1.0; q.y = WrapY(q.y); }
    q.x = clamp(q.x, 0, gridW - 1);
    return maskT[q];
}
float2 V(int2 q)
{
    if (false) {
        int2 c = int2(clamp(q.x, 0, gridW - 1), clamp(q.y, 0, gridH - 1));
        if (maskT[c] > 0.5) return float2(0, 0);
        float2 w = velT[c];
        return float2(w.x, -w.y);
    }
    if (M(q) > 0.5) return float2(0, 0);
    if (periodic) q.y = WrapY(q.y);
    q.x = clamp(q.x, 0, gridW - 1);
    return velT[q];
}
float Cv(int2 q)
{
    if (M(q) > 0.5) return 0;
    if (periodic) q.y = WrapY(q.y);
    q.x = clamp(q.x, 0, gridW - 1);
    return auxT[q];
}
float2 SV2(Texture2D<float2> t, float2 cell)
{
    float2 uv = cell / float2(gridW, gridH);
    return periodic ? t.SampleLevel(sY, uv, 0) : t.SampleLevel(sC, uv, 0);
}
float4 SD4(Texture2D<float4> t, float2 uv)
{
    return periodic ? t.SampleLevel(sY, uv, 0) : t.SampleLevel(sC, uv, 0);
}
float4 PalS(float t) { return palT.SampleLevel(sC, float2(saturate(t), 0.5), 0); }
float Tri(float x) { return 1.0 - abs(2.0 * frac(x * 0.5) - 1.0); }

uint Hash(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }
float Rnd(uint h) { return (h & 0xFFFFFFu) * (1.0 / 16777216.0); }

float2 InflowVec(int y)
{
    float yn = (y + 0.5) / gridH;
    float n = sin(time * 1.7 + yn * 9.0) * 0.5 + sin(time * 3.1 - yn * 23.0) * 0.3 + sin(time * 0.7 + yn * 41.0) * 0.2;
    float m = sin(time * 2.3 + yn * 17.0) * 0.6 + sin(time * 5.7 - yn * 5.0) * 0.4;
    float wall = periodic ? 1.0 : smoothstep(0.0, 0.07, min(yn, 1.0 - yn));
    return float2(inflow * (1.0 + 0.12 * wobble * n) * wall, inflow * 0.05 * wobble * m * wall);
}

// Dye injected at the inflow: rgb = colour, a = smoke density.  y01: 0 = top, 1 = bottom.
float4 InflowDye(float y01)
{
    float3 col; float band = 1.0;
    if (colorMode == 1) {
        col = PalS(Tri(y01 + lanePhase)).rgb;
    } else {
        float s = y01 * lanes; float f = frac(s);
        float hw = laneDuty * 0.5;
        band = 1.0 - smoothstep(hw * 0.55, hw, abs(f - 0.5));
        if (colorMode == 2) col = float3(dyeR, dyeG, dyeB);
        else col = PalS(Tri((floor(s) + 0.5) / lanes + lanePhase)).rgb;
    }
    return float4(col * band * 1.6, band * smokeIn);
}

// ---------------------------------------------------------------- initialisation
[numthreads(8, 8, 1)] void CSInitVel(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)gridW || id.y >= (uint)gridH) return;
    int2 q = id.xy;
    outVel[q] = (maskT[q] > 0.5) ? float2(0, 0) : float2(inflow, 0);
}
[numthreads(8, 8, 1)] void CSInitDye(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)dyeW || id.y >= (uint)dyeH) return;
    float2 uv = (id.xy + 0.5) / float2(dyeW, dyeH);
    float4 d = InflowDye(uv.y);
    if (maskT.SampleLevel(sC, uv, 0) > 0.5) d = float4(0, 0, 0, 0);
    outDye[id.xy] = d;
}

// ---------------------------------------------------------------- velocity advection
[numthreads(8, 8, 1)] void CSAdvVel(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)gridW || id.y >= (uint)gridH) return;
    int2 q = id.xy;
    if (maskT[q] > 0.5) { outVel[q] = float2(0, 0); return; }
    float2 v = velT[q];
    outVel[q] = SV2(velT, q + 0.5 - v * dt);
}
// MacCormack correction: velT = source, velT2 = forward-advected estimate.
[numthreads(8, 8, 1)] void CSMcVel(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)gridW || id.y >= (uint)gridH) return;
    int2 q = id.xy;
    if (maskT[q] > 0.5) { outVel[q] = float2(0, 0); return; }
    float2 v = velT[q];
    float2 fwd = velT2[q];
    float2 back = SV2(velT2, q + 0.5 + v * dt);
    float2 corr = fwd + 0.5 * (v - back);
    float2 g = q + 0.5 - v * dt - 0.5;
    int2 i0 = (int2)floor(g);
    float2 mn = 1e9, mx = -1e9;
    [unroll] for (int j = 0; j < 2; ++j) [unroll] for (int i = 0; i < 2; ++i) {
        int2 p = i0 + int2(i, j);
        if (periodic) p.y = WrapY(p.y); else p.y = clamp(p.y, 0, gridH - 1);
        p.x = clamp(p.x, 0, gridW - 1);
        float2 s = velT[p]; mn = min(mn, s); mx = max(mx, s);
    }
    outVel[q] = clamp(corr, mn, mx);
}

// ---------------------------------------------------------------- vorticity, forces
[numthreads(8, 8, 1)] void CSCurl(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)gridW || id.y >= (uint)gridH) return;
    int2 q = id.xy;
    if (maskT[q] > 0.5) { outF[q] = 0; return; }
    outF[q] = 0.5 * ((V(q + int2(1, 0)).y - V(q - int2(1, 0)).y) - (V(q + int2(0, 1)).x - V(q - int2(0, 1)).x));
}
[numthreads(8, 8, 1)] void CSForce(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)gridW || id.y >= (uint)gridH) return;
    int2 q = id.xy;
    if (maskT[q] > 0.5) { outVel[q] = float2(0, 0); return; }
    float2 v = velT[q];
    // vorticity confinement
    float c = auxT[q];
    float cL = abs(Cv(q - int2(1, 0))), cR = abs(Cv(q + int2(1, 0))), cB = abs(Cv(q - int2(0, 1))), cT = abs(Cv(q + int2(0, 1)));
    float2 eta = 0.5 * float2(cR - cL, cT - cB);
    eta /= (length(eta) + 1e-5);
    v += (dt * 60.0) * vort * c * float2(eta.y, -eta.x);
    // explicit viscosity
    float2 lap = V(q + int2(1, 0)) + V(q - int2(1, 0)) + V(q + int2(0, 1)) + V(q - int2(0, 1)) - 4.0 * v;
    v += viscK * lap;
    v *= velKeep;
    // buoyancy from smoke density (screen y points down, so "up" is -y)
    if (buoy != 0.0) {
        float a = dyeT.SampleLevel(sC, (q + 0.5) / float2(gridW, gridH), 0).a;
        v.y -= buoy * min(a, 2.0) * dt;
    }
    // fan tool: pull the local velocity towards the drag velocity
    if (fanR > 0.0) {
        float2 d = (q + 0.5) - float2(fanX, fanY);
        float w = exp(-dot(d, d) / (fanR * fanR));
        v = lerp(v, float2(fanVX, fanVY), saturate(w * fanK));
    }
    if (q.x < 3) v = InflowVec(q.y);
    // outflow sponge: ease the last strip back to the free stream so vortices die out instead of bouncing
    if (spongeRate > 0.0) {
        float s = saturate((q.x + 1.0 - (gridW - spongeCells)) / spongeCells);
        v = lerp(v, float2(inflow, 0), 1.0 - exp(-spongeRate * s * s * dt));
        if (q.x == gridW - 1) v.x = max(v.x, 0.0);   // nothing flows back in through the outlet
    }
    float l = length(v);
    if (l > vmax) v *= vmax / l;
    if (!periodic && (q.y == 0 || q.y == gridH - 1)) v.y = 0;
    outVel[q] = v;
}

// ---------------------------------------------------------------- pressure projection
[numthreads(8, 8, 1)] void CSDiv(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)gridW || id.y >= (uint)gridH) return;
    int2 q = id.xy;
    if (maskT[q] > 0.5) { outF[q] = 0; return; }
    outF[q] = 0.5 * (V(q + int2(1, 0)).x - V(q - int2(1, 0)).x + V(q + int2(0, 1)).y - V(q - int2(0, 1)).y);
}
float Pn(int2 q, float c)
{
    if (q.x >= gridW) return 0.0;        // outflow: p = 0
    if (q.x < 0) return c;               // inflow: zero gradient
    if (M(q) > 0.5) return c;            // solid / wall: zero gradient
    if (periodic) q.y = WrapY(q.y);
    return presRW[q];
}
// Red-black Gauss-Seidel with over-relaxation, in place. One thread per cell of one colour.
void PressPass(uint3 id, int color)
{
    int y = id.y;
    int x = id.x * 2 + ((y + color) & 1);
    if (x >= gridW || y >= gridH) return;
    int2 q = int2(x, y);
    if (maskT[q] > 0.5) { presRW[q] = 0; return; }
    float c = presRW[q];
    float s = Pn(q + int2(-1, 0), c) + Pn(q + int2(1, 0), c) + Pn(q + int2(0, -1), c) + Pn(q + int2(0, 1), c);
    float n = (s - auxT[q]) * 0.25;
    presRW[q] = c + omega * (n - c);
}
[numthreads(8, 8, 1)] void CSPressR(uint3 id : SV_DispatchThreadID) { PressPass(id, 0); }
[numthreads(8, 8, 1)] void CSPressB(uint3 id : SV_DispatchThreadID) { PressPass(id, 1); }

float PnS(int2 q, float c)
{
    if (q.x >= gridW) return 0.0;
    if (q.x < 0) return c;
    if (M(q) > 0.5) return c;
    if (periodic) q.y = WrapY(q.y);
    return presT[q];
}
[numthreads(8, 8, 1)] void CSProj(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)gridW || id.y >= (uint)gridH) return;
    int2 q = id.xy;
    if (maskT[q] > 0.5) { outVel[q] = float2(0, 0); return; }
    float c = presT[q];
    float2 g = 0.5 * float2(PnS(q + int2(1, 0), c) - PnS(q - int2(1, 0), c), PnS(q + int2(0, 1), c) - PnS(q - int2(0, 1), c));
    float2 nv = velT[q] - g;
    if (!periodic && (q.y == 0 || q.y == gridH - 1)) nv.y = 0;   // free-slip walls
    outVel[q] = nv;
}
// ---------------------------------------------------------------- reference pressure, statistics
// Mean pressure of the fluid in a column just behind the inflow: the free-stream value Cp is measured from.
[numthreads(1, 1, 1)] void CSRef(uint3 id : SV_DispatchThreadID)
{
    float s = 0, n = 0;
    [loop] for (int y = 0; y < gridH; ++y) {
        int2 c = int2(6, y);
        if (maskT[c] < 0.5) { s += presT[c]; n += 1; }
    }
    outF[int2(0, 0)] = n > 0 ? s / n : 0.0;
}
[numthreads(8, 8, 1)] void CSAvgCp(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)gridW || id.y >= (uint)gridH) return;
    int2 q = id.xy;
    float cp = maskT[q] > 0.5 ? 0.0 : (presT[q] - refT[int2(0, 0)]) * cpScale;
    outF[q] = lerp(outF[q], cp, avgAlpha);
}
// One thread per row: divergence, grid-scale noise, pressure force on the obstacles, outflow backflow.
[numthreads(1, 1, 1)] void CSRowStats(uint3 id : SV_DispatchThreadID)
{
    int y = id.y;
    if (y >= gridH) return;
    float ds = 0, dm = 0, n = 0, fx = 0, fy = 0, ns = 0, vm = 0, back = 0;
    [loop] for (int x = 0; x < gridW; ++x) {
        int2 q = int2(x, y);
        if (maskT[q] > 0.5) continue;
        float2 v = velT[q];
        vm = max(vm, length(v));
        float d = 0.5 * (V(q + int2(1, 0)).x - V(q - int2(1, 0)).x + V(q + int2(0, 1)).y - V(q - int2(0, 1)).y);
        if (x >= 3) {
            ds += d * d; dm = max(dm, abs(d)); n += 1;
            float2 lap = 0.25 * (V(q + int2(1, 0)) + V(q - int2(1, 0)) + V(q + int2(0, 1)) + V(q - int2(0, 1))) - v;
            if (x < gridW - 1) ns += dot(lap, lap);
        }
        // force on the solid: the pressure of every fluid cell that touches it, pointing into it
        float p = (presT[q] - refT[int2(0, 0)]) * cpScale;
        if (x + 1 < gridW && maskT[q + int2(1, 0)] > 0.5) fx += p;
        if (x > 0 && maskT[q - int2(1, 0)] > 0.5) fx -= p;
        if (y + 1 < gridH && maskT[q + int2(0, 1)] > 0.5) fy += p;
        if (y > 0 && maskT[q - int2(0, 1)] > 0.5) fy -= p;
        if (x == gridW - 1) back = max(back, -v.x);
    }
    rows[y * 3 + 0] = float4(ds, dm, n, vm);
    rows[y * 3 + 1] = float4(fx, fy, ns, back);
    rows[y * 3 + 2] = float4(0, 0, 0, 0);
}
[numthreads(1, 1, 1)] void CSSumStats(uint3 id : SV_DispatchThreadID)
{
    float ds = 0, dm = 0, n = 0, fx = 0, fy = 0, ns = 0, vm = 0, back = 0;
    [loop] for (int y = 0; y < gridH; ++y) {
        float4 a = rowsIn[y * 3 + 0], b = rowsIn[y * 3 + 1];
        ds += a.x; dm = max(dm, a.y); n += a.z; vm = max(vm, a.w);
        fx += b.x; fy += b.y; ns += b.z; back = max(back, b.w);
    }
    float U = max(inflow, 1e-3);
    n = max(n, 1.0);
    int2 pc = int2(probeCellX, probeCellY);
    float2 pv = V(pc);
    float pp = maskT[pc] > 0.5 ? 0.0 : (presT[pc] - refT[int2(0, 0)]) * cpScale;
    int2 wake = int2(gridW * 55 / 100, gridH * 45 / 100);
    float f[16] = { vm / U, refT[int2(0, 0)], sqrt(ds / n) / U, dm / U,
                    fx / frontal, -fy / frontal, sqrt(ns / n) / U, back / U,     // screen y points down: lift is -fy
                    pv.x / U, pv.y / U, pp, avgT[pc],
                    time, V(wake).y / U, 0, 0 };
    [unroll] for (int i = 0; i < 16; ++i) stat[i] = asuint(f[i]);
}
)HLSL";

static const char* const kChunk1 = R"HLSL(
// ---------------------------------------------------------------- dye advection
float4 PostDye(float2 uv, float4 d)
{
    d *= dyeKeep;
    if (maskT.SampleLevel(sC, uv, 0) > 0.5) return float4(0, 0, 0, 0);
    if (uv.x * gridW < 3.0) return InflowDye(uv.y);
    if (smokeR > 0.0) {
        float2 dd = uv * float2(gridW, gridH) - float2(smokeX, smokeY);
        float w = exp(-dot(dd, dd) / (smokeR * smokeR));
        float3 sc = (colorMode == 2) ? float3(dyeR, dyeG, dyeB) : PalS(Tri(time * 0.15)).rgb;
        d.rgb += sc * (w * smokeAmt * dt * 1.5);
        d.a += w * smokeAmt * dt;
    }
    return float4(max(d.rgb, 0), clamp(d.a, 0, 4));
}
[numthreads(8, 8, 1)] void CSAdvDye(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)dyeW || id.y >= (uint)dyeH) return;
    float2 uv = (id.xy + 0.5) / float2(dyeW, dyeH);
    float2 v = SV2(velT, uv * float2(gridW, gridH));
    float2 buv = uv - v * dt / float2(gridW, gridH);
    float4 d = SD4(dyeT, buv);
    if (!sharp) d = PostDye(uv, d);
    outDye[id.xy] = d;
}
// dyeT = source, dyeT2 = forward-advected estimate
[numthreads(8, 8, 1)] void CSMcDye(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)dyeW || id.y >= (uint)dyeH) return;
    int2 q = id.xy;
    float2 uv = (q + 0.5) / float2(dyeW, dyeH);
    float2 v = SV2(velT, uv * float2(gridW, gridH));
    float2 duv = v * dt / float2(gridW, gridH);
    float4 s0 = dyeT[q];
    float4 fwd = dyeT2[q];
    float4 back = SD4(dyeT2, uv + duv);
    float4 corr = fwd + 0.5 * (s0 - back);
    float2 g = (uv - duv) * float2(dyeW, dyeH) - 0.5;
    int2 i0 = (int2)floor(g);
    float4 mn = 1e9, mx = -1e9;
    [unroll] for (int j = 0; j < 2; ++j) [unroll] for (int i = 0; i < 2; ++i) {
        int2 p = i0 + int2(i, j);
        if (periodic) p.y = (p.y % dyeH + dyeH) % dyeH; else p.y = clamp(p.y, 0, dyeH - 1);
        p.x = clamp(p.x, 0, dyeW - 1);
        float4 s = dyeT[p]; mn = min(mn, s); mx = max(mx, s);
    }
    corr = clamp(corr, mn, mx);
    outDye[q] = PostDye(uv, corr);
}

// ---------------------------------------------------------------- particles
void Respawn(uint i, out float4 p, bool anywhere)
{
    uint h0 = Hash(i * 2654435761u + (uint)partSeed * 977u + 17u);
    uint h1 = Hash(h0 + 0x9e3779b9u);
    uint h2 = Hash(h1 + 0x85ebca6bu);
    float y = Rnd(h1) * gridH;
    float x = anywhere ? Rnd(h0) * gridW : Rnd(h0) * 3.0;
    p = float4(x, y, partLife * (0.35 + 0.9 * Rnd(h2)), y / gridH);
}
[numthreads(64, 1, 1)] void CSPartInit(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)partCount) return;
    float4 p; Respawn(id.x, p, true);
    parts[id.x] = p;
}
void Splat(int2 p, float w, float t)
{
    if (p.x < 0 || p.y < 0 || p.x >= outW || p.y >= outH) return;
    uint a = (uint)(w * partGain * 256.0);
    if (a == 0) return;
    uint idx = ((uint)p.y * (uint)outW + (uint)p.x) * 2;
    InterlockedAdd(accum[idx], a);
    InterlockedAdd(accum[idx + 1], (uint)(w * partGain * 256.0 * t));
}
[numthreads(64, 1, 1)] void CSPartStep(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)partCount) return;
    float4 p = parts[id.x];
    float2 pos = p.xy;
    float2 v = SV2(velT, pos);
    float2 vm = SV2(velT, pos + 0.5 * v * partDt);
    pos += vm * partDt;
    p.z -= partDt;
    if (periodic) pos.y = pos.y - floor(pos.y / gridH) * gridH;
    bool dead = p.z <= 0 || pos.x >= gridW || pos.x < 0 || pos.y < 0 || pos.y >= gridH;
    if (!dead && maskT.SampleLevel(sC, pos / float2(gridW, gridH), 0) > 0.5) dead = true;
    if (dead) { Respawn(id.x + (uint)(frameNo * 7919.0), p, false); pos = p.xy; }
    p.xy = pos;
    parts[id.x] = p;

    float t;
    if (partColorMode == 0) t = saturate((length(vm) / (inflow + 1e-3) - 0.3) * 0.9);
    else if (partColorMode == 1) t = p.w;
    else { float c = auxT.SampleLevel(sC, pos / float2(gridW, gridH), 0); t = 0.5 + 0.5 * tanh(c * vortScale * 0.7); }

    float2 sp = pos / float2(gridW, gridH) * float2(outW, outH) - 0.5;
    int2 i0 = (int2)floor(sp);
    float s2 = partSigma * partSigma;
    float norm = 1.0 / (6.2831853 * s2);
    int R = (int)ceil(partSigma * 2.0);
    for (int j = 1 - R; j <= R; ++j) for (int i = 1 - R; i <= R; ++i) {
        int2 c = i0 + int2(i, j);
        float2 d = (float2)c - sp;
        float w = exp(-dot(d, d) / (2.0 * s2)) * norm;
        Splat(c, w, t);
    }
}
[numthreads(8, 8, 1)] void CSTrail(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)outW || id.y >= (uint)outH) return;
    uint idx = (id.y * (uint)outW + id.x) * 2;
    float c = accumS[idx] / 256.0;
    float3 add = float3(0, 0, 0);
    if (c > 0.0) { float t = saturate((accumS[idx + 1] / 256.0) / c); add = PalS(t).rgb * c; }
    float3 prev = trailT[id.xy].rgb;
    outImg[id.xy] = float4(prev * trailDecay + add * ((1.0 - trailDecay) * 8.0), 1.0);
}
)HLSL";

static const char* const kChunk2 = R"HLSL(
// ---------------------------------------------------------------- display
float3 Tone(float3 d) { return d / (1.0 + 0.3 * d) * 1.05; }
float NoiseAt(float2 p, float seed)
{
    uint2 c = (uint2)(int2)floor(p);
    return Rnd(Hash(c.x * 73856093u ^ c.y * 19349663u ^ (uint)seed));
}

// Animated line integral convolution of white noise along the velocity field.
float LIC(float2 p0)
{
    const float h = 0.45;
    int L = (int)licLen;
    float acc = NoiseAt(p0 * 2.0, 7.0), wsum = 1.0;
    [loop] for (int dir = 0; dir < 2; ++dir) {
        float2 p = p0;
        float sg = dir == 0 ? 1.0 : -1.0;
        [loop] for (int i = 1; i <= L; ++i) {
            float2 v = SV2(velT, p);
            float l = length(v);
            if (l < 1e-2) break;
            p += sg * v / l * h;
            if (p.x < 0 || p.x >= gridW) break;
            if (!periodic && (p.y < 0 || p.y >= gridH)) break;
            if (maskT.SampleLevel(sC, p / float2(gridW, gridH), 0) > 0.5) break;
            float s = i * h;
            float hann = 0.5 + 0.5 * cos(3.14159265 * (float)i / (float)(L + 1));
            float w = hann * (0.55 + 0.45 * cos(6.2831853 * (sg * s / licWave - time * 0.9)));
            acc += w * NoiseAt(p * 2.0, 7.0); wsum += w;
        }
    }
    return acc / max(wsum, 1e-3);
}

float3 View(float2 uv, float2 cellp, float3 bg)
{
    float3 col = bg;
    if (view == 0) {
        float3 d = dyeT.SampleLevel(sC, uv, 0).rgb;
        float2 px = 1.0 / float2(outW, outH);
        float3 g = float3(0, 0, 0);
        if (glow > 0.0) {
            [unroll] for (int k = 0; k < 4; ++k) {
                float a = k * 1.5707963 + 0.7;
                float2 o = float2(cos(a), sin(a));
                g += dyeT.SampleLevel(sC, uv + o * px * 7.0, 0).rgb + dyeT.SampleLevel(sC, uv + o * px * 16.0, 0).rgb;
            }
            g *= 0.125;
        }
        col += Tone(d * expo) + glow * Tone(g * expo) * 0.55;
    } else if (view == 1) {
        float a = dyeT.SampleLevel(sC, uv, 0).a;
        float l = 1.0 - exp(-a * expo * 1.3);
        float3 tint = PalS(0.12 + 0.8 * l).rgb;
        col += lerp(float3(1, 1, 1) * 0.9, tint, 0.5) * l * 1.25;
        if (glow > 0.0) {
            float2 px = 1.0 / float2(outW, outH);
            float ga = 0;
            [unroll] for (int k = 0; k < 4; ++k) { float an = k * 1.5707963 + 0.7; ga += dyeT.SampleLevel(sC, uv + float2(cos(an), sin(an)) * px * 12.0, 0).a; }
            col += tint * (1.0 - exp(-ga * 0.25 * expo)) * glow * 0.3;
        }
    } else if (view == 2) {
        float2 v = SV2(velT, cellp);
        float s = length(v) / (inflow + 1e-3);
        float t = saturate(s * 0.5 * expo);
        col = lerp(col, PalS(t).rgb * (0.2 + 0.95 * t), smoothstep(0.0, 0.06, s));
    } else if (view == 3) {
        float w = auxT.SampleLevel(sC, uv, 0);
        float k = tanh(w * vortScale * expo);
        col += PalS(0.5 + 0.5 * k).rgb * pow(abs(k), 0.75) * 1.25;
    } else if (view == 4) {
        // Pressure coefficient against the inflow, on a symmetric blue / red scale: free stream is the background.
        float cp = 0;
        if (cpAvg != 0) cp = avgT.SampleLevel(sC, uv, 0);
        else {
            float2 px2 = 3.0 / float2(outW, outH);
            float p = presT.SampleLevel(sC, uv, 0) * 0.4 + 0.15 * (presT.SampleLevel(sC, uv + float2(px2.x, 0), 0) + presT.SampleLevel(sC, uv - float2(px2.x, 0), 0)
                    + presT.SampleLevel(sC, uv + float2(0, px2.y), 0) + presT.SampleLevel(sC, uv - float2(0, px2.y), 0));
            cp = (p - refT[int2(0, 0)]) * cpScale;
        }
        float k = clamp(cp * expo / max(cpRange, 0.05), -1.0, 1.0);
        float3 cs = float3(0.15, 0.5, 1.0), cp2 = float3(1.0, 0.28, 0.2);
        col += (k < 0 ? cs : cp2) * pow(abs(k), 0.8) * 1.3;
    } else if (view == 5) {
        float3 tr = trailT.SampleLevel(sC, uv, 0).rgb * expo;
        col += tr / (1.0 + 0.5 * tr) * 1.15;
    } else {
        float n = LIC(cellp);
        float2 v = SV2(velT, cellp);
        float s = length(v) / (inflow + 1e-3);
        float lum = saturate((n - 0.5) * 3.0 * expo + 0.5);
        float3 c = PalS(saturate(s * 0.5)).rgb;
        col += c * lum * lum * (0.15 + 0.95 * smoothstep(0.0, 0.1, s)) * 1.3;
    }
    if (partOverlay && view != 5) {
        float3 tr = trailT.SampleLevel(sC, uv, 0).rgb;
        col += tr / (1.0 + 0.5 * tr) * 1.05;
    }
    return col;
}

[numthreads(8, 8, 1)] void CSDisplay(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)outW || id.y >= (uint)outH) return;
    float2 uv = (id.xy + 0.5) / float2(outW, outH);
    float2 cellp = uv * float2(gridW, gridH);
    float3 bg0 = float3(bgR, bgG, bgB);
    float3 bg = lerp(bg0, bg0 * 1.45 + 0.004, uv.y);
    float3 col = View(uv, cellp, bg);

    // obstacles: dark body with a lit neon rim
    float m = maskT.SampleLevel(sC, uv, 0);
    float2 e = 1.5 / float2(gridW, gridH);
    float2 g = float2(maskT.SampleLevel(sC, uv + float2(e.x, 0), 0) - maskT.SampleLevel(sC, uv - float2(e.x, 0), 0),
                      maskT.SampleLevel(sC, uv + float2(0, e.y), 0) - maskT.SampleLevel(sC, uv - float2(0, e.y), 0));
    float rim = saturate(length(g) * 1.4);
    float3 body = lerp(float3(0.05, 0.06, 0.13), float3(0.10, 0.09, 0.22), uv.y) + 0.05 * float3(0.24, 0.88, 1.0) * (1.0 - uv.x);
    col = lerp(col, body, smoothstep(0.2, 0.7, m));
    float lit = 0.5 + 0.5 * dot(normalize(g + 1e-5), float2(0.6, 0.8));
    col += rim * lerp(float3(0.54, 0.49, 1.0), float3(0.24, 0.88, 1.0), lit) * 0.85 * rimGlow;

    float vg = uv.x * (1 - uv.x) * uv.y * (1 - uv.y) * 16.0;
    col *= 0.72 + 0.28 * pow(max(vg, 1e-4), 0.25);
    col = pow(max(col, 0), 0.95);
    float n = Rnd(Hash(id.x * 1973u + id.y * 9277u + (uint)frameNo * 26699u));
    col += (n - 0.5) / 255.0;
    outImg[id.xy] = float4(saturate(col), 1.0);
}
)HLSL";

std::string HlslSource()
{
    std::string s;
    s.reserve(40000);
    s += kChunk0; s += kChunk1; s += kChunk2;
    return s;
}

} // namespace wt
