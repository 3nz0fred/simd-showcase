#pragma once
// Neural Paint HLSL (cs_5_0). Every kernel group is compiled as kPre + its own source, so register names can
// be reused freely between groups. Param layout must match GParams / CompP in neural.cpp.
namespace NeuralHlsl {

inline const char* kPre = R"HLSL(
#define F_RELU 1u
#define F_QA 2u
#define F_QG 4u
#define F_QW 8u
#define F_MASTER 16u
#define F_MASK 32u
#define F_EVAL 64u
cbuffer C : register(b0)
{
    uint B, K, N, flags;
    uint pOff, splits, qmode, seed;
    uint res, chunk0, model, NF;
    uint L, log2T, F0, gridW;
    float lr, invB, lossScale, ghScale;
    uint NPmlp, NPtot, hashOff, slot;
    uint4 lvl[4];
    float4 vv;
};

uint Hash(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }

// Emulated low precision rounding: m = 1 FP16, 2 BF16, 3 FP8 E4M3 (round to nearest even, saturating).
float Qf(float x, uint m)
{
    if (m == 0u) return x;
    float a = abs(x);
    if (!(a < 3.0e38)) return 0.0;
    if (m == 2u) { uint u = asuint(x); u += 0x7FFFu + ((u >> 16) & 1u); u &= 0xFFFF0000u; return asfloat(u); }
    float minN, sub, mx; uint sh;
    if (m == 1u) { minN = 6.103515625e-5; sub = 5.9604644775390625e-8; mx = 65504.0; sh = 13u; }
    else { minN = 0.015625; sub = 0.001953125; mx = 448.0; sh = 20u; }
    if (a < minN) return round(x / sub) * sub;
    uint u = asuint(x);
    u += ((1u << (sh - 1u)) - 1u) + ((u >> sh) & 1u);
    u &= ~((1u << sh) - 1u);
    return clamp(asfloat(u), -mx, mx);
}

uint LevelRes(uint l) { return lvl[l >> 2][l & 3u]; }
uint CellIndex(uint cx, uint cy, uint r)
{
    uint T = 1u << log2T; uint s = r + 1u;
    if (s * s <= T) return cx + cy * s;
    return (cx ^ (cy * 2654435761u)) & (T - 1u);
}
)HLSL";

inline const char* kGen = R"HLSL(
StructuredBuffer<float> Wp : register(t1);
RWStructuredBuffer<float> X0 : register(u0);
RWStructuredBuffer<uint> IDX : register(u1);

[numthreads(64, 1, 1)]
void CSGen(uint3 id : SV_DispatchThreadID)
{
    uint b = id.x; if (b >= B) return;
    uint npx = res * res; uint pix;
    if (flags & F_EVAL) pix = min(chunk0 + b, npx - 1u);
    else pix = Hash(b * 0x85EBCA6Bu + seed) % npx;
    IDX[b] = pix;
    float2 p = (float2(pix % res, pix / res) + 0.5) / (float)res;
    uint o = b * F0;
    if (model == 0u) {
        float x = p.x * 2.0 - 1.0, y = p.y * 2.0 - 1.0;
        X0[o] = x; X0[o + 1u] = y;
        for (uint k = 0; k < NF; k++) {
            float f = 3.14159265358979 * (float)(1u << k);
            X0[o + 2u + 4u * k] = sin(f * x); X0[o + 3u + 4u * k] = cos(f * x);
            X0[o + 4u + 4u * k] = sin(f * y); X0[o + 5u + 4u * k] = cos(f * y);
        }
    } else {
        for (uint l = 0; l < L; l++) {
            uint r = LevelRes(l);
            float2 sp = p * (float)r;
            uint2 c = (uint2)floor(sp);
            float2 f = sp - (float2)c;
            float f0 = 0, f1 = 0;
            for (uint q = 0; q < 4u; q++) {
                uint dx = q & 1u, dy = q >> 1;
                float w = (dx ? f.x : 1.0 - f.x) * (dy ? f.y : 1.0 - f.y);
                uint i = CellIndex(c.x + dx, c.y + dy, r);
                uint bse = hashOff + ((l << log2T) + i) * 2u;
                f0 += w * Wp[bse]; f1 += w * Wp[bse + 1u];
            }
            X0[o + 2u * l] = f0; X0[o + 2u * l + 1u] = f1;
        }
    }
}
)HLSL";

// Z = act([A,1] W) with A: B x K, W: (K+1) x N at pOff (bias in the last row).
inline const char* kFwd = R"HLSL(
StructuredBuffer<float> Ain : register(t0);
StructuredBuffer<float> Wp : register(t1);
RWStructuredBuffer<float> Zout : register(u0);
groupshared float sA[64][17];
groupshared float sW[16][17];

[numthreads(16, 16, 1)]
void CSFwd(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint j = gid.y * 16u + tid.x;
    uint b0 = gid.x * 64u;
    uint tf = tid.y * 16u + tid.x;
    float acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    for (uint k0 = 0; k0 < K; k0 += 16u) {
        for (uint q = 0; q < 4u; q++) {
            uint e = tf + q * 256u; uint r = e >> 4, c = e & 15u;
            uint b = b0 + r, k = k0 + c;
            sA[r][c] = (b < B && k < K) ? Ain[b * K + k] : 0.0;
        }
        {
            uint k = k0 + tid.y, jj = gid.y * 16u + tid.x;
            sW[tid.y][tid.x] = (k < K && jj < N) ? Wp[pOff + k * N + jj] : 0.0;
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint kk = 0; kk < 16u; kk++) {
            float w = sW[kk][tid.x];
            acc0 += sA[tid.y][kk] * w; acc1 += sA[tid.y + 16u][kk] * w;
            acc2 += sA[tid.y + 32u][kk] * w; acc3 += sA[tid.y + 48u][kk] * w;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (j < N) {
        float bias = Wp[pOff + K * N + j];
        float a[4] = { acc0, acc1, acc2, acc3 };
        for (uint q = 0; q < 4u; q++) {
            uint b = b0 + tid.y + 16u * q;
            if (b < B) {
                float z = a[q] + bias;
                if (flags & F_RELU) z = max(z, 0.0);
                if (flags & F_QA) z = Qf(z, qmode);
                Zout[b * N + j] = z;
            }
        }
    }
}
)HLSL";

// dA = dZ W^T (B x K), optionally masked by the ReLU of the layer input.
inline const char* kBwdData = R"HLSL(
StructuredBuffer<float> dZ : register(t0);
StructuredBuffer<float> Wp : register(t1);
StructuredBuffer<float> Aprev : register(t2);
RWStructuredBuffer<float> dOut : register(u0);
groupshared float sA[64][17];
groupshared float sW[16][17];

[numthreads(16, 16, 1)]
void CSBwdData(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint i = gid.y * 16u + tid.x;
    uint b0 = gid.x * 64u;
    uint tf = tid.y * 16u + tid.x;
    float acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    for (uint j0 = 0; j0 < N; j0 += 16u) {
        for (uint q = 0; q < 4u; q++) {
            uint e = tf + q * 256u; uint r = e >> 4, c = e & 15u;
            uint b = b0 + r, j = j0 + c;
            sA[r][c] = (b < B && j < N) ? dZ[b * N + j] : 0.0;
        }
        {
            uint jj = j0 + tid.y, ii = gid.y * 16u + tid.x;
            sW[tid.y][tid.x] = (jj < N && ii < K) ? Wp[pOff + ii * N + jj] : 0.0;
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint kk = 0; kk < 16u; kk++) {
            float w = sW[kk][tid.x];
            acc0 += sA[tid.y][kk] * w; acc1 += sA[tid.y + 16u][kk] * w;
            acc2 += sA[tid.y + 32u][kk] * w; acc3 += sA[tid.y + 48u][kk] * w;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (i < K) {
        float a[4] = { acc0, acc1, acc2, acc3 };
        for (uint q = 0; q < 4u; q++) {
            uint b = b0 + tid.y + 16u * q;
            if (b < B) {
                float v = a[q];
                if (flags & F_MASK) v = Aprev[b * K + i] > 0.0 ? v : 0.0;
                if (flags & F_QG) v = Qf(v, qmode);
                dOut[b * K + i] = v;
            }
        }
    }
}
)HLSL";

// dW[i][j] = sum_b A[b][i] dZ[b][j] (row K = bias: A = 1), split over the batch (z = split index).
inline const char* kWGrad = R"HLSL(
StructuredBuffer<float> Ain : register(t0);
StructuredBuffer<float> dZ : register(t1);
RWStructuredBuffer<float> Gp : register(u0);
groupshared float sA[16][17];
groupshared float sD[16][17];

[numthreads(16, 16, 1)]
void CSWGrad(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint j = gid.x * 16u + tid.x;
    uint i = gid.y * 16u + tid.y;
    uint chunk = (((B + splits - 1u) / splits) + 15u) & ~15u;
    uint bs = gid.z * chunk, be = min(B, bs + chunk);
    float acc = 0;
    for (uint b0 = bs; b0 < be; b0 += 16u) {
        {
            uint b = b0 + tid.y, k = gid.y * 16u + tid.x;
            float v = 0;
            if (b < be) { if (k < K) v = Ain[b * K + k]; else if (k == K) v = 1.0; }
            sA[tid.y][tid.x] = v;
            uint jj = gid.x * 16u + tid.x;
            sD[tid.y][tid.x] = (b < be && jj < N) ? dZ[b * N + jj] : 0.0;
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint bb = 0; bb < 16u; bb++) acc += sA[bb][tid.y] * sD[bb][tid.x];
        GroupMemoryBarrierWithGroupSync();
    }
    if (i <= K && j < N) Gp[gid.z * NPmlp + pOff + i * N + j] = acc;
}
)HLSL";

inline const char* kLoss = R"HLSL(
StructuredBuffer<float> O : register(t0);
StructuredBuffer<uint> IDX : register(t1);
Texture2D<float4> Tgt : register(t2);
RWStructuredBuffer<float> DZ : register(u0);
RWStructuredBuffer<float> E : register(u1);

[numthreads(64, 1, 1)]
void CSLoss(uint3 id : SV_DispatchThreadID)
{
    uint b = id.x; if (b >= B) return;
    uint pix = IDX[b];
    float3 t = Tgt.Load(int3(pix % res, pix / res, 0)).rgb;
    float3 o = float3(O[b * 3u], O[b * 3u + 1u], O[b * 3u + 2u]);
    float3 e = o - t;
    E[b] = dot(e, e) * (1.0 / 3.0);
    float3 d = e * (2.0 / 3.0) * lossScale;
    if (flags & F_QG) d = float3(Qf(d.x, qmode), Qf(d.y, qmode), Qf(d.z, qmode));
    DZ[b * 3u] = d.x; DZ[b * 3u + 1u] = d.y; DZ[b * 3u + 2u] = d.z;
}
)HLSL";

inline const char* kEval = R"HLSL(
StructuredBuffer<float> O : register(t0);
StructuredBuffer<uint> IDX : register(t1);
Texture2D<float4> Tgt : register(t2);
RWTexture2D<float4> recon : register(u0);
RWStructuredBuffer<float> E : register(u1);

[numthreads(64, 1, 1)]
void CSEval(uint3 id : SV_DispatchThreadID)
{
    uint b = id.x; if (b >= B) return;
    uint pix = IDX[b];
    if (chunk0 + b >= res * res) return;
    uint2 xy = uint2(pix % res, pix / res);
    float3 o = saturate(float3(O[b * 3u], O[b * 3u + 1u], O[b * 3u + 2u]));
    float3 e = o - Tgt.Load(int3(xy, 0)).rgb;
    recon[xy] = float4(o, 1);
    E[pix] = dot(e, e) * (1.0 / 3.0);
}
)HLSL";

inline const char* kReduce = R"HLSL(
StructuredBuffer<float> E : register(t0);
RWStructuredBuffer<float> St : register(u0);
groupshared float red[1024];

[numthreads(1024, 1, 1)]
void CSReduce(uint3 tid : SV_GroupThreadID)
{
    float s = 0;
    for (uint i = tid.x; i < B; i += 1024u) s += E[i];
    red[tid.x] = s;
    GroupMemoryBarrierWithGroupSync();
    for (uint st = 512u; st > 0u; st >>= 1) {
        if (tid.x < st) red[tid.x] += red[tid.x + st];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid.x == 0u) St[slot] = red[0] / (float)max(B, 1u);
}
)HLSL";

inline const char* kHashBwd = R"HLSL(
StructuredBuffer<float> DX : register(t0);
StructuredBuffer<uint> IDX : register(t1);
RWStructuredBuffer<int> GH : register(u0);

[numthreads(64, 1, 1)]
void CSHashBwd(uint3 id : SV_DispatchThreadID)
{
    uint t = id.x; if (t >= B * L) return;
    uint b = t / L, l = t % L;
    uint pix = IDX[b];
    float2 p = (float2(pix % res, pix / res) + 0.5) / (float)res;
    uint r = LevelRes(l);
    float2 sp = p * (float)r;
    uint2 c = (uint2)floor(sp);
    float2 f = sp - (float2)c;
    float2 d = float2(DX[b * F0 + 2u * l], DX[b * F0 + 2u * l + 1u]);
    for (uint q = 0; q < 4u; q++) {
        uint dx = q & 1u, dy = q >> 1;
        float w = (dx ? f.x : 1.0 - f.x) * (dy ? f.y : 1.0 - f.y);
        uint i = CellIndex(c.x + dx, c.y + dy, r);
        uint bse = ((l << log2T) + i) * 2u;
        InterlockedAdd(GH[bse], (int)round(clamp(w * d.x * ghScale, -1.0e9, 1.0e9)));
        InterlockedAdd(GH[bse + 1u], (int)round(clamp(w * d.y * ghScale, -1.0e9, 1.0e9)));
    }
}
)HLSL";

inline const char* kAdam = R"HLSL(
StructuredBuffer<float> Gp : register(t0);
RWStructuredBuffer<float> P : register(u0);
RWStructuredBuffer<float> Pq : register(u1);
RWStructuredBuffer<float> M : register(u2);
RWStructuredBuffer<float> V : register(u3);
RWStructuredBuffer<int> GH : register(u4);

[numthreads(256, 1, 1)]
void CSAdam(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint idx = (gid.y * gridW + gid.x) * 256u + tid.x;
    if (idx >= NPtot) return;
    float g;
    if (idx < NPmlp) { g = 0; for (uint s = 0; s < splits; s++) g += Gp[s * NPmlp + idx]; }
    else { int q = GH[idx - NPmlp]; GH[idx - NPmlp] = 0; g = (float)q / ghScale; }
    g = g * invB / lossScale;
    if (flags & F_QG) g = Qf(g, qmode);
    float m = 0.9 * M[idx] + 0.1 * g;
    float v = 0.999 * V[idx] + 0.001 * g * g;
    M[idx] = m; V[idx] = v;
    float p = P[idx] - lr * m / (sqrt(v) + 1e-8);
    if ((flags & F_QW) && !(flags & F_MASTER)) p = Qf(p, qmode);
    P[idx] = p;
    Pq[idx] = (flags & F_QW) ? Qf(p, qmode) : p;
}
)HLSL";

inline const char* kWVis = R"HLSL(
StructuredBuffer<float> Wp : register(t0);
RWTexture2D<float4> tex : register(u0);

[numthreads(8, 8, 1)]
void CSWVis(uint3 id : SV_DispatchThreadID)
{
    uint j = id.x, i = id.y;
    float3 col = float3(0.02, 0.025, 0.05);
    if (j < N && i < K) {
        float w = tanh(Wp[pOff + i * N + j] * vv.x);
        col = lerp(col, w > 0 ? float3(0.24, 0.88, 1.0) : float3(1.0, 0.24, 0.62), abs(w));
    }
    tex[id.xy] = float4(col, 1);
}
)HLSL";

// Target images: 0 Mandelbrot crop, 1 SIMD poster, 2 abstract scene, 3 user image (RGBA8 in t0).
inline const char* kTarget = R"HLSL(
Texture2D<float4> userTex : register(t0);
RWTexture2D<float4> tgtOut : register(u0);

float3 Lane(float t)
{
    t = saturate(t) * 3.0;
    int i = min(2, (int)t); float f = t - i;
    float3 a, b;
    if (i == 0) { a = float3(62, 224, 255); b = float3(70, 120, 255); }
    else if (i == 1) { a = float3(70, 120, 255); b = float3(138, 125, 255); }
    else { a = float3(138, 125, 255); b = float3(255, 62, 157); }
    return lerp(a, b, f) / 255.0;
}
float sdBox(float2 p, float2 c, float2 h) { float2 d = abs(p - c) - h; return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0); }
float sdSeg(float2 p, float2 a, float2 b) { float2 pa = p - a, ba = b - a; float h = saturate(dot(pa, ba) / dot(ba, ba)); return length(pa - ba * h); }

float3 Mandel(float2 uv)
{
    const float cx = -0.74303, cy = 0.126433, w = 0.014; const int MAXI = 240;
    float c0 = cx + (uv.x - 0.5) * w, c1 = cy + (uv.y - 0.5) * w;
    float zr = 0, zi = 0, r2 = 0; int n = 0;
    for (; n < MAXI; n++) {
        float t = zr * zr - zi * zi + c0; zi = 2.0 * zr * zi + c1; zr = t; r2 = zr * zr + zi * zi;
        if (r2 > 65536.0) break;
    }
    if (n >= MAXI) return float3(8, 6, 26) / 255.0;
    float mu = n + 1 - log2(log(r2) * 0.5);
    float t = mu * 0.035, l = min(1.0, 0.25 + mu / 40.0);
    return l * float3(0.5 + 0.5 * cos(6.2832 * (t + 0.92)), 0.5 + 0.5 * cos(6.2832 * (t + 0.62)), 0.55 + 0.45 * cos(6.2832 * (t + 0.30)));
}

float PolyD(float2 q, int which)
{
    float d = 1e9;
    if (which == 0) {            // S
        float2 s[8] = { float2(54, 28), float2(54, 10), float2(10, 10), float2(10, 50), float2(50, 50), float2(50, 90), float2(6, 90), float2(6, 72) };
        for (int i = 0; i < 7; i++) d = min(d, sdSeg(q, s[i], s[i + 1]));
    } else if (which == 1) {     // I
        d = sdSeg(q, float2(12, 10), float2(12, 90));
    } else if (which == 2) {     // M
        float2 s[5] = { float2(8, 90), float2(8, 10), float2(42, 62), float2(76, 10), float2(76, 90) };
        for (int i = 0; i < 4; i++) d = min(d, sdSeg(q, s[i], s[i + 1]));
    } else {                     // D
        float2 s[7] = { float2(8, 10), float2(36, 10), float2(62, 30), float2(62, 70), float2(36, 90), float2(8, 90), float2(8, 10) };
        for (int i = 0; i < 6; i++) d = min(d, sdSeg(q, s[i], s[i + 1]));
    }
    return d;
}

float3 Poster(float2 uv)
{
    const float S = 384.0;
    float2 p = uv * S;
    float3 col = lerp(float3(10, 12, 28), float3(28, 16, 70), uv.y) / 255.0;
    float gy = frac(uv.y * 12.0);
    col += float3(138, 125, 255) / 255.0 * 0.18 * (1.0 - smoothstep(0.4, 1.2, min(gy, 1.0 - gy) * S / 12.0));
    float3 add = 0;
    {
        const int n = 16; float bw = 14.0, gp = (S - 40.0 - n * bw) / (n - 1);
        for (int i = 0; i < n; i++) {
            float h = 22.0 + 70.0 * (0.5 + 0.5 * sin(i * 0.9 + 0.6)) * (0.6 + 0.4 * cos(i * 0.37));
            float x = 20.0 + i * (bw + gp);
            float d = sdBox(p, float2(x + bw * 0.5, 118.0 - h * 0.5), float2(bw * 0.5, h * 0.5));
            add += Lane(i / (float)(n - 1)) * (saturate(0.5 - d) + 0.5 * exp(-max(d, 0.0) / 6.0));
        }
    }
    {
        float dd = 1e9;
        dd = min(dd, PolyD(p - float2(51, 138), 0));
        dd = min(dd, PolyD(p - float2(129, 138), 1));
        dd = min(dd, PolyD(p - float2(171, 138), 2));
        dd = min(dd, PolyD(p - float2(273, 138), 3));
        dd -= 8.0;
        float3 tc = Lane((p.x - 40.0) / 304.0);
        add += tc * saturate(0.5 - dd) + float3(138, 125, 255) / 255.0 * 0.4 * exp(-max(dd, 0.0) / 9.0) + tc * 0.25 * exp(-max(dd, 0.0) / 3.0);
    }
    for (int s = 0; s < 12; s++) {
        float d = sdBox(p, float2(60.0 + s * 22.0 + 6.0, 264.0), float2(6.0 + (s % 3) * 2.0, 1.5));
        add += Lane(s / 11.0) * 0.8 * (saturate(0.5 - d) + 0.4 * exp(-max(d, 0.0) / 4.0));
    }
    for (int r = 0; r < 5; r++) {
        for (int k = 0; k < 8; k++) {
            float x0 = 20.0 + k * 44.0 + ((r * 13 + k * 7) % 11), w = 26.0 + ((r * 5 + k * 3) % 12);
            float d = sdBox(p, float2(x0 + w * 0.5, 302.0 + r * 14.0), float2(w * 0.5, 2.0));
            add += Lane((k + r * 0.3) / 8.0) * (saturate(0.5 - d) + 0.5 * exp(-max(d, 0.0) / 5.0));
        }
    }
    return saturate(col + add);
}

float3 Blob(float2 p, float2 c, float r, float3 rgb, float a) { return rgb / 255.0 * a * saturate(1.0 - length(p - c) / r); }

float3 Scene(float2 uv)
{
    const float S = 384.0;
    float2 p = uv * S; float y = uv.y;
    float3 c0 = float3(21, 15, 61) / 255.0, c1 = float3(91, 42, 143) / 255.0, c2 = float3(255, 95, 154) / 255.0, c3 = float3(255, 184, 107) / 255.0;
    float3 col = y < 0.5 ? lerp(c0, c1, y / 0.5) : (y < 0.78 ? lerp(c1, c2, (y - 0.5) / 0.28) : lerp(c2, c3, (y - 0.78) / 0.22));
    col += Blob(p, float2(100, 110), 150, float3(62, 224, 255), 0.55);
    col += Blob(p, float2(300, 90), 130, float3(138, 125, 255), 0.55);
    col += Blob(p, float2(250, 250), 170, float3(255, 62, 157), 0.45);
    col += Blob(p, float2(70, 300), 120, float3(255, 200, 90), 0.35);
    {
        float d = length(p - float2(215, 225)) / 70.0;
        if (d < 1.0) {
            float3 rgb; float a;
            if (d < 0.35) { float f = d / 0.35; rgb = lerp(float3(255, 248, 220), float3(255, 200, 120), f); a = lerp(1.0, 0.95, f); }
            else { float f = (d - 0.35) / 0.65; rgb = lerp(float3(255, 200, 120), float3(255, 120, 80), f); a = lerp(0.95, 0.0, f); }
            col += rgb / 255.0 * a;
        }
    }
    col = saturate(col);
    {
        float edge = 292.0 + 16.0 * sin(p.x / S * 5.0 + 0.5) + 6.4 * sin(p.x / S * 11.0 + 1.0);
        float t = saturate((p.y - 276.0) / (S - 276.0));
        float3 hc = lerp(float3(60, 24, 110), float3(20, 10, 60), t) / 255.0; float ha = lerp(0.92, 0.98, t);
        col = lerp(col, hc, ha * saturate(p.y - edge + 0.5));
    }
    {
        float edge = 330.0 + 12.0 * sin(p.x / S * 5.0 + 2.1) + 4.8 * sin(p.x / S * 11.0 + 4.2);
        float t = saturate((p.y - 318.0) / (S - 318.0));
        float3 hc = lerp(float3(24, 12, 70), float3(8, 6, 30), t) / 255.0; float ha = lerp(0.96, 1.0, t);
        col = lerp(col, hc, ha * saturate(p.y - edge + 0.5));
    }
    return col;
}

[numthreads(8, 8, 1)]
void CSTarget(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= res || id.y >= res) return;
    if (model == 3u) { tgtOut[id.xy] = float4(userTex.Load(int3(id.xy, 0)).rgb, 1); return; }
    float3 acc = 0;
    for (int sy = 0; sy < 2; sy++) for (int sx = 0; sx < 2; sx++) {
        float2 uv = ((float2)id.xy + (float2(sx, sy) + 0.5) * 0.5) / (float)res;
        acc += model == 0u ? Mandel(uv) : (model == 1u ? Poster(uv) : Scene(uv));
    }
    tgtOut[id.xy] = float4(saturate(acc * 0.25), 1);
}
)HLSL";

// Composes the window image: dark glass backdrop, up to four rounded panels with glow, error heat-map and wipe.
inline const char* kCompose = R"HLSL(
cbuffer CC : register(b1)
{
    float2 win; float exposure; float errScale;
    uint npanel; uint pointF; float splitX; float time;
    float4 rect[4];
    uint4 src;
    float4 glowp;
};
Texture2D<float4> reconA : register(t0);
Texture2D<float4> reconB : register(t1);
Texture2D<float4> tgt : register(t2);
Texture2D<float4> palTex : register(t3);
SamplerState sLin : register(s0);
SamplerState sPt : register(s1);
RWTexture2D<float4> outTex : register(u0);

float sdRound(float2 p, float2 c, float2 h, float r) { float2 d = abs(p - c) - h + r; return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0) - r; }

float3 Fetch(Texture2D<float4> t, float2 uv) { return pointF ? t.SampleLevel(sPt, uv, 0).rgb : t.SampleLevel(sLin, uv, 0).rgb; }
float3 Heat(float3 a, float3 b)
{
    float e = max(abs(a.r - b.r), max(abs(a.g - b.g), abs(a.b - b.b))) * errScale;
    float t = saturate(e);
    return palTex.SampleLevel(sLin, float2(t, 0.5), 0).rgb * (0.12 + 0.88 * sqrt(t));
}

[numthreads(8, 8, 1)]
void CSCompose(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)win.x || id.y >= (uint)win.y) return;
    float2 p = (float2)id.xy + 0.5;
    float2 q = (p - win * 0.5) / win.y;
    float3 col = lerp(float3(0.085, 0.095, 0.2), float3(0.035, 0.04, 0.085), saturate(length(q * float2(0.9, 1.1)) * 1.1));
    col += float3(0.5, 0.6, 1.0) * 0.012 * (0.5 + 0.5 * sin(p.x * 0.07) * sin(p.y * 0.07));   // faint dot grid
    float3 glow = 0;
    for (uint i = 0; i < npanel; i++) {
        float4 r = rect[i];
        float2 c = (r.xy + r.zw) * 0.5, h = (r.zw - r.xy) * 0.5;
        float s = src[i];
        float d = sdRound(p, c, h, 10.0);
        float3 ac = (s == 0 || s == 3 || s == 5) ? float3(0.24, 0.88, 1.0) : ((s == 1 || s == 4) ? float3(1.0, 0.24, 0.62) : float3(0.54, 0.49, 1.0));
        glow += ac * exp(-max(d, 0.0) / (0.035 * win.y)) * glowp.x;
    }
    col += glow;
    for (uint i = 0; i < npanel; i++) {
        float4 r = rect[i];
        float2 c = (r.xy + r.zw) * 0.5, h = (r.zw - r.xy) * 0.5;
        float d = sdRound(p, c, h, 10.0);
        if (d > 1.0) continue;
        float2 uv = (p - r.xy) / (r.zw - r.xy);
        uint s = src[i];
        float3 v;
        if (s == 0) v = Fetch(reconA, uv);
        else if (s == 1) v = Fetch(reconB, uv);
        else if (s == 2) v = Fetch(tgt, uv);
        else if (s == 3) v = Heat(Fetch(reconA, uv), Fetch(tgt, uv));
        else if (s == 4) v = Heat(Fetch(reconB, uv), Fetch(tgt, uv));
        else {
            v = uv.x < splitX ? Fetch(tgt, uv) : Fetch(reconA, uv);
            float lw = abs(uv.x - splitX) * (r.z - r.x);
            v = lerp(v, float3(1, 1, 1), saturate(1.5 - lw) * 0.9);
        }
        if (s < 3 || s == 5) v *= exp2(exposure);
        float3 ac = (s == 0 || s == 3 || s == 5) ? float3(0.24, 0.88, 1.0) : ((s == 1 || s == 4) ? float3(1.0, 0.24, 0.62) : float3(0.54, 0.49, 1.0));
        v = lerp(v, ac, 0.55 * saturate(1.2 - abs(d + 0.5)));   // 1px rim
        col = lerp(col, v, saturate(0.5 - d));
    }
    outTex[id.xy] = float4(col, 1);
}
)HLSL";

} // namespace NeuralHlsl
