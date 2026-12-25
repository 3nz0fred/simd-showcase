// Bit-packed Life: Conway-style cellular automata on a bit-per-cell torus, up to 16384 x 8192 cells.
// The integer-SIMD showpiece: the same adder-tree rule runs on CPU in three tiers (scalar uint64, AVX2,
// AVX-512 with VPTERNLOGQ) multi-threaded over rows, and on the GPU as a D3D11 compute shader on uint32
// words, so switching engines shows the speedup. Rendering is GPU: glow + fading heat trails, palette,
// smooth zoom from the whole field down to single cells, minimap and an "under the hood" word inset.
#include <algorithm>
#include <array>
#include <immintrin.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include <windows.h>

#include "demo.h"
#include "demo_gpu.h"
#include "demo_ui.h"
#include "life_kernels.h"
#include "../glass_ui.h"
#include "../thread_pool.h"

namespace {

// ---------------------------------------------------------------------------------------------------
// HLSL. One shared constant buffer layout for every kernel (mirrored by struct P below).
// ---------------------------------------------------------------------------------------------------
const char* kHlslCommon = R"(
cbuffer P : register(b0) {
    float2 res;  float2 win;
    float2 center; float s; float time;
    float2 grid; uint wpr; uint heatW;
    float4 hi;
    float4 hv;
    float3 aliveCol; float glow;
    float intensity; float trailGain; float gridOn; float mapOn;
    float4 mapRect;
    float redScale; uint H; uint birth; uint survive;
    uint life; uint heatDec; uint redN; uint editN;
    uint2 redDim; uint2 pad2;
};
cbuffer E : register(b1) { uint4 cells[64]; };
StructuredBuffer<uint> tA : register(t0);      // bit grid (read)
StructuredBuffer<uint> tB : register(t1);      // heat bytes
Texture2D<float> redTex : register(t2);        // reduced heat / density
Texture2D<float4> palTex : register(t3);
SamplerState lin : register(s0);
RWStructuredBuffer<uint> uBuf : register(u0);
RWTexture2D<float> uRed : register(u1);
RWTexture2D<float4> uOut : register(u2);
)";

// One generation, thread per uint32 word. Identical algebra to the CPU kernels.
const char* kHlslStep = R"(
void RowSums(uint row, uint k, out uint rs, out uint rc, out uint hs, out uint hc)
{
    uint o = row * wpr;
    uint m = tA[o + k], p = tA[o + ((k + wpr - 1) & (wpr - 1))], q = tA[o + ((k + 1) & (wpr - 1))];
    uint w = (m << 1) | (p >> 31), e = (m >> 1) | (q << 31);
    uint x = w ^ m;
    rs = x ^ e;  rc = (w & m) | (e & x);
    hs = w ^ e;  hc = w & e;
}
[numthreads(64, 1, 1)]
void CSStep(uint3 id : SV_DispatchThreadID)
{
    uint k = id.x, y = id.y;
    if (k >= wpr || y >= H) return;
    uint yu = y == 0 ? H - 1 : y - 1, yd = y + 1 == H ? 0 : y + 1;
    uint as, ac, cs, cc, bs, bc, d0, d1, d2, d3;
    RowSums(yu, k, as, ac, d0, d1);
    RowSums(yd, k, cs, cc, d2, d3);
    RowSums(y, k, d0, d1, bs, bc);
    uint alive = tA[y * wpr + k];
    uint s0 = as ^ cs ^ bs, k1 = (as & cs) | (bs & (as ^ cs));
    uint u0 = ac ^ cc ^ bc, u1 = (ac & cc) | (bc & (ac ^ cc));
    uint res1;
    if (life != 0) {
        res1 = ((u0 ^ k1) & ~u1) & (s0 | alive);
    } else {
        uint s1 = u0 ^ k1, cr = u0 & k1, s2 = u1 ^ cr, s3 = u1 & cr;
        uint L[4] = { ~(s0 | s1), s0 & ~s1, s1 & ~s0, s0 & s1 };
        uint Hh[3] = { ~(s2 | s3), s2 & ~s3, s3 & ~s2 };
        uint born = 0, stay = 0;
        [unroll] for (uint n = 0; n <= 8; n++) {
            uint eq = Hh[n >> 2] & L[n & 3];
            if ((birth >> n) & 1) born |= eq;
            if ((survive >> n) & 1) stay |= eq;
        }
        res1 = (~alive & born) | (alive & stay);
    }
    uBuf[y * wpr + k] = res1;
}

[numthreads(64, 1, 1)]
void CSEdit(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= editN) return;
    uint4 c = cells[id.x];
    uint idx = c.y * wpr + (c.x >> 5), b = 1u << (c.x & 31);
    if (c.z != 0) { uint o; InterlockedOr(uBuf[idx], b, o); }
    else          { uint o; InterlockedAnd(uBuf[idx], ~b, o); }
}
)";

// Heat bytes (4 cells per uint): alive -> 255, dead -> decay. Then the reduced density texture.
const char* kHlslHeat = R"(
[numthreads(64, 1, 1)]
void CSHeat(uint3 id : SV_DispatchThreadID)
{
    uint hpr = heatW >> 2;
    if (id.x >= hpr || id.y >= H) return;
    uint x0 = id.x * 4;
    uint word = tA[id.y * wpr + (x0 >> 5)];
    uint nib = (word >> (x0 & 31)) & 15;
    uint old = uBuf[id.y * hpr + id.x];
    uint outv = 0;
    [unroll] for (uint i = 0; i < 4; i++) {
        uint o = (old >> (8 * i)) & 255;
        uint n = ((nib >> i) & 1) ? 255 : (o > heatDec ? o - heatDec : 0);
        outv |= n << (8 * i);
    }
    uBuf[id.y * hpr + id.x] = outv;
}

[numthreads(8, 8, 1)]
void CSReduce(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= redDim.x || id.y >= redDim.y) return;
    float acc = 0;
    for (uint r = 0; r < redN; r++) {
        uint y = id.y * redN + r;
        for (uint c = 0; c < redN; c++) {
            uint x = id.x * redN + c;
            uint v = tB[(y * heatW + x) >> 2];
            acc += (float)((v >> (8 * (x & 3))) & 255);
        }
    }
    uRed[id.xy] = acc / (255.0 * redN * redN);
}
)";

const char* kHlslView = R"(
float hash21(float2 p) { return frac(sin(dot(p, float2(12.9898, 78.233))) * 43758.5453); }
float3 Pal(float u) { return palTex.SampleLevel(lin, float2(saturate(u), 0.5), 0).rgb; }
float3 Trail(float t) { return Pal(0.55 + 0.45 * t) * smoothstep(0.0, 0.28, t) * (0.3 + 0.7 * t) * trailGain; }
float Red(float2 uv) { return redTex.SampleLevel(lin, uv, 0); }
float3 DensityCol(float a) { return lerp(Pal(0.55 + 0.45 * saturate(a * 3.0)), aliveCol, smoothstep(0.1, 0.55, a)) * min(a * 3.2, 1.6); }
float Outline(float2 p, float4 r, float w)
{
    if (r.z <= r.x) return 0;
    float2 d = float2(min(abs(p.x - r.x), abs(p.x - r.z)), min(abs(p.y - r.y), abs(p.y - r.w))) * s;
    float a = 0;
    if (p.y >= r.y - 1.0 / s && p.y <= r.w + 1.0 / s) a = max(a, 1.0 - smoothstep(w * 0.5, w * 0.5 + 1.0, d.x));
    if (p.x >= r.x - 1.0 / s && p.x <= r.z + 1.0 / s) a = max(a, 1.0 - smoothstep(w * 0.5, w * 0.5 + 1.0, d.y));
    return a;
}

[numthreads(8, 8, 1)]
void CSDisplay(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float2 fc = (id.xy + 0.5) / res * win;
    float2 p = center + (fc - 0.5 * win) / s;
    float2 uv = p / grid;
    bool inside = p.x >= 0 && p.y >= 0 && p.x < grid.x && p.y < grid.y;

    float fp = 1.0 / (s * redScale);
    float2 o = 0.5 * max(fp, 1.0) / float2(redDim);
    float avg = fp > 1.25 ? 0.25 * (Red(uv + float2(-o.x, -o.y)) + Red(uv + float2(o.x, -o.y)) + Red(uv + float2(-o.x, o.y)) + Red(uv + float2(o.x, o.y))) : Red(uv);
    float gl = 0;
    if (glow > 0.001 && inside) {
        [unroll] for (int i = 0; i < 8; i++) {
            float a = i * 0.785398 + 0.3;
            float2 d = float2(cos(a), sin(a));
            gl += 0.5 * Red(uv + d * (6.0 / s) / grid) + 0.5 * Red(uv + d * (16.0 / s) / grid);
        }
        gl *= 0.125;
    }

    float2 f = frac(p);
    float ed = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y)) * s;
    float zin = smoothstep(3.0, 9.0, s);
    float m = smoothstep(0.8, 1.8, s);
    float3 emit = DensityCol(avg);
    if (inside && s > 0.7) {
        int2 cc = clamp(int2(floor(p)), int2(0, 0), int2(grid) - 1);
        uint wd = tA[cc.y * wpr + (cc.x >> 5)];
        float alive = (float)((wd >> (cc.x & 31)) & 1);
        uint hw = tB[((uint)cc.y * heatW + (uint)cc.x) >> 2];
        float hh = (float)((hw >> (8 * (cc.x & 3))) & 255) / 255.0;
        float inset = lerp(1.0, smoothstep(0.25, 0.25 + clamp(0.07 * s, 0.5, 2.2), ed), zin);
        float3 crisp = (alive > 0.5 ? aliveCol * 1.25 + 0.15 : Trail(hh)) * inset;
        float3 glowc = lerp(Pal(0.75), aliveCol, smoothstep(0.05, 0.5, gl)) * gl * 1.1 * glow;
        emit = lerp(emit, crisp + glowc, m);
    } else if (inside) {
        emit += lerp(Pal(0.75), aliveCol, smoothstep(0.05, 0.5, gl)) * gl * 0.9 * glow;
    }
    emit *= intensity;

    float3 bg = inside ? float3(0.050, 0.058, 0.118) : float3(0.024, 0.028, 0.058);
    if (inside) bg += float3(0.5, 0.55, 1.0) * (1.0 - smoothstep(0.0, 1.1, ed)) * 0.07 * zin * gridOn;
    float sd = min(min(p.x, grid.x - p.x), min(p.y, grid.y - p.y));
    float ep = abs(sd) * s;
    bg += float3(0.54, 0.49, 1.0) * (exp(-ep * 0.9) * 0.45 + (inside ? 0.0 : exp(-ep * 0.03) * 0.05));
    float2 q = fc / win - 0.5;
    float3 col = bg * (1.0 - 0.7 * dot(q, q)) + (inside ? (1.0 - exp(-emit * 1.6)) : float3(0, 0, 0));

    // "under the hood" word highlight and the draw-mode brush outline
    if (hi.z > hi.x) {
        bool hin = p.x >= hi.x && p.x < hi.z && p.y >= hi.y && p.y < hi.w;
        if (hin) col += float3(0.07, 0.04, 0.12);
        col += float3(1.0, 0.24, 0.62) * 0.8 * Outline(p, hi, 2.0) * smoothstep(1.5, 5.0, s);
        float r = length((p - 0.5 * (hi.xy + hi.zw)) * s);
        col += float3(1.0, 0.24, 0.62) * (1.0 - smoothstep(0.0, 1.6, abs(r - 16.0))) * (1.0 - smoothstep(3.0, 6.0, s)) * 0.9;
    }
    col += float3(0.9, 0.95, 1.0) * 0.85 * Outline(p, hv, 1.6);

    if (mapOn > 0.5 && all(fc >= mapRect.xy) && all(fc < mapRect.zw)) {
        float2 ms = mapRect.zw - mapRect.xy;
        float2 mq = (fc - mapRect.xy) / ms;
        float2 fo = 0.33 * float2(redDim) / ms / float2(redDim);
        float a = 0;
        [unroll] for (int j = -1; j <= 1; j++) [unroll] for (int k = -1; k <= 1; k++) a += Red(mq + float2(j, k) * fo * 1.5);
        a /= 9.0;
        float3 mc = float3(0.03, 0.035, 0.08) + DensityCol(a) * 0.9;
        float2 v0 = (center - 0.5 * win / s) / grid, v1 = (center + 0.5 * win / s) / grid;
        float2 dd = float2(min(abs(mq.x - v0.x), abs(mq.x - v1.x)) * ms.x, min(abs(mq.y - v0.y), abs(mq.y - v1.y)) * ms.y);
        float ol = 0;
        if (mq.y >= v0.y - 0.004 && mq.y <= v1.y + 0.004) ol = max(ol, 1.0 - smoothstep(0.7, 1.7, dd.x));
        if (mq.x >= v0.x - 0.004 && mq.x <= v1.x + 0.004) ol = max(ol, 1.0 - smoothstep(0.7, 1.7, dd.y));
        mc = lerp(mc, float3(1, 1, 1), ol * 0.9);
        float2 be = min(fc - mapRect.xy, mapRect.zw - fc);
        mc = lerp(mc, float3(0.6, 0.65, 1.0), (1.0 - smoothstep(0.5, 1.5, min(be.x, be.y))) * 0.5);
        col = lerp(col, mc, 0.92);
    }
    col += (hash21(fc) - 0.5) / 255.0;
    uOut[id.xy] = float4(col, 1);
}
)";

// Mirror of cbuffer P (all 4-byte members, 11 x 16 bytes).
struct P {
    float res[2], win[2];
    float center[2], s, time;
    float grid[2]; uint32_t wpr, heatW;
    float hi[4];
    float hv[4];
    float aliveCol[3], glow;
    float intensity, trailGain, gridOn, mapOn;
    float mapRect[4];
    float redScale; uint32_t H, birth, survive;
    uint32_t life, heatDec, redN, editN;
    uint32_t redDim[2], pad2[2];
};
static_assert(sizeof(P) == 176, "P layout");
struct EditCB { uint32_t cells[64][4]; };

// ---------------------------------------------------------------------------------------------------
// Rules, seeds, patterns
// ---------------------------------------------------------------------------------------------------
struct RuleDef { const char* name; const char* bs; const char* tip; };
const RuleDef kRules[] = {
    { "Life",        "B3/S23",         "Conway's Game of Life: the classic. Gliders, guns, oscillators." },
    { "HighLife",    "B36/S23",        "Like Life plus a replicator: a tiny pattern that copies itself." },
    { "Day & Night", "B3678/S34678",   "Symmetric under swapping alive and dead: blobs and holes behave the same." },
    { "Seeds",       "B2/S",           "Every cell dies each generation; explosive chaotic growth, no still lifes." },
    { "Diamoeba",    "B35678/S5678",   "Amoeba-like blobs that grow, shrink and crawl." },
    { "Replicator",  "B1357/S1357",    "Every pattern replicates into four copies (parity rule)." },
    { "2x2",         "B36/S125",       "Produces 2x2 blocks that glide and bounce around." },
    { "Maze",        "B3/S12345",      "Grows labyrinth-like walls and corridors." },
    { "Coral",       "B3/S45678",      "Slow growth of coral-like structures." },
    { "Anneal",      "B4678/S35678",   "Smooths noise into large, slowly shrinking domains." },
    { "34 Life",     "B34/S34",        "Lively relative of Life with a different stable zoo." },
    { "Custom",      "",               "A rule typed through --demoarg=rule=B36/S23." },
};
constexpr int kRuleCount = (int)(sizeof(kRules) / sizeof(kRules[0]));
constexpr int kCustomRule = kRuleCount - 1;

bool ParseRule(const std::string& s, uint32_t& birth, uint32_t& survive)
{
    birth = survive = 0;
    int mode = 0; bool any = false;
    for (char ch : s) {
        if (ch == 'B' || ch == 'b') { mode = 1; any = true; }
        else if (ch == 'S' || ch == 's') { mode = 2; any = true; }
        else if (ch >= '0' && ch <= '8') { (mode == 1 ? birth : survive) |= 1u << (ch - '0'); }
        else if (ch == '/') {}
        else return false;
    }
    return any;
}

const char* kRle[] = {
    /*0 gun    */ "24bo$22bobo$12b2o6b2o12b2o$11bo3bo4b2o12b2o$2o8bo5bo3b2o$2o8bo3bob2o4bobo$10bo5bo7bo$11bo3bo$12b2o!",
    /*1 acorn  */ "bo$3bo$2o2b3o!",
    /*2 rpent  */ "b2o$2ob$bo!",
    /*3 glider */ "bo$2bo$3o!",
    /*4 lwss   */ "bo2bo$o$o3bo$4o!",
    /*5 mwss   */ "3bo$bo3bo$o$o4bo$5o!",
    /*6 hwss   */ "3b2o$bo4bo$o$o5bo$6o!",
    /*7 diehard*/ "6bo$2o$bo3b3o!",
    /*8 pi     */ "3o$obo$obo!",
    /*9 line   */ "8ob5o3b3o6b7ob5o!",
};
enum { kGun, kAcorn, kRpent, kGlider, kLwss, kMwss, kHwss, kDiehard, kPi, kLine, kPatCount };

struct Pat { std::vector<std::pair<int, int>> c; int w = 0, h = 0; };

Pat ParseRle(const char* s)
{
    Pat p; int x = 0, y = 0, n = 0;
    for (; *s; ++s) {
        const char ch = *s;
        if (ch >= '0' && ch <= '9') { n = n * 10 + (ch - '0'); continue; }
        const int r = n ? n : 1; n = 0;
        if (ch == 'b') x += r;
        else if (ch == 'o') { for (int i = 0; i < r; i++) p.c.push_back({ x + i, y }); x += r; p.w = std::max(p.w, x); p.h = std::max(p.h, y + 1); }
        else if (ch == '$') { y += r; x = 0; }
        else if (ch == '!') break;
    }
    return p;
}
Pat Rotate90(const Pat& p)
{
    Pat q; q.w = p.h; q.h = p.w;
    for (auto& c : p.c) q.c.push_back({ p.h - 1 - c.second, c.first });
    return q;
}
Pat Transform(const Pat& p, int rot, bool flip)
{
    Pat q = p;
    if (flip) for (auto& c : q.c) c.first = q.w - 1 - c.first;
    for (int i = 0; i < (rot & 3); i++) q = Rotate90(q);
    return q;
}

struct SeedDef { const char* name; const char* tip; };
const SeedDef kSeeds[] = {
    { "Random soup", "Random cells at the chosen density: the classic primordial soup." },
    { "Gun farm",    "A lattice of Gosper glider guns, firing gliders in all directions that collide into chaos." },
    { "Acorn",       "An acorn and four R-pentominoes: tiny seeds that explode into thousands of cells." },
    { "Fleet",       "A convoy of light/medium/heavy spaceships with glider escorts." },
    { "Diehard + pi","A diehard (vanishes after 130 generations) and a pi-heptomino." },
    { "Inf. line",   "A 39-cell line that grows without bound: a pattern of infinite growth." },
    { "Glider storm","Hundreds of gliders heading in every direction across the torus." },
};
constexpr int kSeedCount = (int)(sizeof(kSeeds) / sizeof(kSeeds[0]));
enum { kSoup, kGuns, kAcornSeed, kFleet, kDiehard2, kInfLine, kStorm };

const int kSizes[4] = { 2048, 4096, 8192, 16384 };
const char* kSizeLabels[4] = { "2k", "4k", "8k", "16k" };
const char* kEngineNames[4] = { "Scalar", "AVX2", "AVX-512", "GPU" };
const char* kEngineLong[4] = { "Scalar (64-bit words)", "AVX2 (256-bit)", "AVX-512 (512-bit, VPTERNLOGQ)", "GPU compute (D3D11, 32-bit words)" };
const ImU32 kEngineCol[4] = { IM_COL32(150, 160, 190, 255), IM_COL32(62, 224, 255, 255), IM_COL32(138, 125, 255, 255), IM_COL32(255, 62, 157, 255) };

double NowMs() { static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }(); LARGE_INTEGER t; QueryPerformanceCounter(&t); return (double)t.QuadPart * 1000.0 / (double)f.QuadPart; }

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed = 0x9E3779B97F4A7C15ull) : s(seed ? seed : 1) {}
    uint64_t Next() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 0x2545F4914F6CDD1Dull; }
    float F() { return (float)(Next() >> 40) * (1.0f / 16777216.0f); }
};

// Words with each bit independently set with probability dq/256.
void FillSoup(uint64_t* w, size_t n, int dq, uint64_t seed)
{
    Rng r(seed);
    dq = std::clamp(dq, 1, 255);
    for (size_t i = 0; i < n; i++) {
        uint64_t v = 0;
        for (int b = 0; b < 8; b++) v = ((dq >> b) & 1) ? (v | r.Next()) : (v & r.Next());
        w[i] = v;
    }
}

// Slow reference: cell by cell, any outer-totalistic rule.
void NaiveStep(const std::vector<uint64_t>& cur, std::vector<uint64_t>& nxt, int wpr, int h, uint32_t birth, uint32_t survive)
{
    const int W = wpr * 64;
    auto bit = [&](int x, int y) { x = (x + W) % W; y = (y + h) % h; return (int)((cur[(size_t)y * wpr + (x >> 6)] >> (x & 63)) & 1); };
    nxt.assign(cur.size(), 0);
    for (int y = 0; y < h; y++) for (int x = 0; x < W; x++) {
        int n = 0;
        for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) if (dx || dy) n += bit(x + dx, y + dy);
        const bool a = bit(x, y) != 0;
        const bool r = a ? ((survive >> n) & 1) : ((birth >> n) & 1);
        if (r) nxt[(size_t)y * wpr + (x >> 6)] |= 1ull << (x & 63);
    }
}

// ---------------------------------------------------------------------------------------------------
class LifeDemo : public Demos::Demo {
public:
    const Demos::Info& GetInfo() const override
    {
        static const Demos::Info i{ "life", "Bit-packed Life", "BL",
            "Game of Life at one bit per cell: bit-sliced adder trees on scalar, AVX2, AVX-512 and the GPU, up to 134 million cells.",
            Glass::kGreen };
        return i;
    }

    // ------------------------------------------------------------------ lifecycle
    void Init(const Demos::Context& c) override
    {
        c_ = c;
        cb_.Create(c.dev); eb_.Create(c.dev); timer_.Create(c.dev);
        const CpuFeatures* f = c.cpu;
        avail_[kScalar] = true;
        avail_[kAvx2] = f && f->avx2 && f->osAvx;
        avail_[kAvx512] = f && f->avx512f && f->osAvx512;
        avail_[kGpu] = true;   // refined once the shaders have compiled
        // Verify every CPU tier against a naive reference before offering it.
        checkText_ = CpuSelfCheck();
        std::string src = std::string(kHlslCommon) + kHlslStep + kHlslHeat + kHlslView;
        shaders_.Start(c.dev, src, "life.hlsl", { { "CSStep", &csStep_ }, { "CSEdit", &csEdit_ }, { "CSHeat", &csHeat_ }, { "CSReduce", &csReduce_ }, { "CSDisplay", &csDisplay_ } });
        engine_ = BestCpu();
        wantEngine_ = engine_;
    }
    void Shutdown() override
    {
        shaders_.Join();
        Demos::SafeRelease(csStep_); Demos::SafeRelease(csEdit_); Demos::SafeRelease(csHeat_);
        Demos::SafeRelease(csReduce_); Demos::SafeRelease(csDisplay_);
        FreeGrid();
        pal_.Release(); out_.Release(); cb_.Release(); eb_.Release(); timer_.Release();
        for (auto*& s : stage_) Demos::SafeRelease(s);
    }
    bool Ready() const override { return shaders_.Ready() && !gpuFailed_; }
    const char* Status() const override { return gpuFailed_ ? "GPU resource creation failed" : (shaders_.Failed() ? "Shader compile failed" : "Compiling shaders..."); }

    // ------------------------------------------------------------------ frame
    ID3D11ShaderResourceView* Frame(const Demos::FrameArgs& a) override
    {
        safe_ = a.safe;   // the minimap stays clear of the HUD and any sheet
        if (!Ready()) return nullptr;
        winW_ = (float)a.width; winH_ = (float)a.height;
        if (!pal_.srv) palDirty_ = true;
        if (palDirty_) { Demos::PaletteTexture(c_.dev, c_.ctx, pal_, palette_, reversed_); palDirty_ = false; }
        if (!gpuChecked_) { gpuChecked_ = true; GpuSelfCheck(); }
        if (targetW() != allocW_ || !bits_[0].buf) {
            if (!AllocGrid(targetW())) { gpuFailed_ = true; return nullptr; }
            needSeed_ = true;
        }
        const int ow = std::max(64, (int)(a.width * renderScale_)), oh = std::max(64, (int)(a.height * renderScale_));
        if (out_.w != ow || out_.h != oh) { out_.Release(); if (!out_.Create(c_.dev, ow, oh, DXGI_FORMAT_R16G16B16A16_FLOAT)) { gpuFailed_ = true; return nullptr; } }
        EnsureScratch();
        if (wantEngine_ != engine_) SwitchEngine(wantEngine_);
        if (needSeed_) { DoSeed(); needSeed_ = false; }
        ApplyViewRequest();
        HandleInput(a);
        UpdateZoom(a.dt);
        FlushEdits();

        // ---- simulate
        int gens = 0;
        double simMs = 0;
        const bool step = !a.paused || stepReq_;
        if (bench_.active) RunBench();
        else if (preRun_ > 0) { gens = RunGens(preRun_, 1e9, simMs); preRun_ = 0; }
        else if (step) {
            double want = stepReq_ ? 1.0 : (acc_ += speed_);
            if (stepReq_) acc_ = 0;
            want = std::min(want, 256.0);
            const int n = (int)want;
            if (n > 0) {
                gens = RunGens(n, 10.0, simMs);
                if (!stepReq_) acc_ = std::min(acc_ - n, 2.0);
            }
            stepReq_ = false;
        }
        if (gens > 0) {
            gen_ += gens; gensSecAcc_ += gens;
            if (engine_ != kGpu) uploadDirty_ = true;
        }
        gensWin_ += gens; winT_ += a.dt;
        if (winT_ >= 0.5f) { gensPerSec_ = (float)(gensWin_ / winT_); gensWin_ = 0; winT_ = 0; }
        if (gens > 0 && simMs > 0 && engine_ != kGpu) {
            const double r = (double)gens * W_ * H_ / (simMs * 1e6);   // G cell-updates/s
            live_[engine_] = live_[engine_] > 0 ? live_[engine_] * 0.8 + r * 0.2 : r;
        }

        // ---- upload (CPU engines) + heat + reduce + display
        if (uploadDirty_ && engine_ != kGpu) {
            c_.ctx->UpdateSubresource(bits_[gcur_].buf, 0, nullptr, cpu_[cur_].data(), 0, 0);
            uploadDirty_ = false;
        }
        if (gens > 0 || heatDirty_) {
            const float n = (float)std::max(gens, 1);
            float dec = std::max(3.5f / 255.0f, std::min(1.0f, std::sqrt(n) / 14.0f)) / trail_;
            P p = BasePs();
            p.heatDec = (uint32_t)std::clamp((int)std::lround(dec * 255.0f), 1, 255);
            cb_.Update(c_.ctx, p);
            Demos::Dispatch(c_.ctx, csHeat_, { { bits_[gcur_].srv }, { heat_.uav }, { cb_.buf, eb_.buf } }, (UINT)(W_ / 4), (UINT)H_, 1, 64, 1, 1);
            heatDirty_ = false;
        }
        // reduced density texture: every frame (heat is cheap, and the minimap / far zoom use it)
        {
            P p = BasePs();
            cb_.Update(c_.ctx, p);
            Demos::Dispatch(c_.ctx, csReduce_, { { nullptr, heat_.srv }, { nullptr, red_.uav }, { cb_.buf, eb_.buf } }, red_.w, red_.h);
        }
        UpdateHood();
        {
            P p = BasePs();
            cb_.Update(c_.ctx, p);
            if (engine_ == kGpu) timer_.Begin(c_.ctx);   // keeps the timer ring turning; GPU gens are timed separately
            Demos::Dispatch(c_.ctx, csDisplay_, { { bits_[gcur_].srv, heat_.srv, red_.srv, pal_.srv }, { nullptr, nullptr, out_.uav }, { cb_.buf, eb_.buf }, { Demos::LinearClamp(c_.dev) } }, (UINT)out_.w, (UINT)out_.h);
            if (engine_ == kGpu) timer_.End(c_.ctx);
        }
        return out_.srv;
    }

    // ------------------------------------------------------------------ UI
    void Ui(Demos::Pane pane) override
    {
        const float em = Glass::Em();
        const float full = ImGui::GetContentRegionAvail().x;
        if (pane == Glass::kQuick) {
            ImGui::SetNextItemWidth(full * 0.68f);
            if (ImGui::BeginCombo("Rule", kRules[rule_].name)) {
                const int n = rule_ == kCustomRule ? kRuleCount : kRuleCount - 1;
                for (int i = 0; i < n; i++) {
                    if (ImGui::Selectable(kRules[i].name, rule_ == i)) { rule_ = i; ApplyRule(); }
                    Glass::Tip(kRules[i].tip);
                }
                ImGui::EndCombo();
            }
            ImGui::SetNextItemWidth(full * 0.68f);
            if (ImGui::BeginCombo("Seed", kSeeds[seed_].name)) {
                for (int i = 0; i < kSeedCount; i++) {
                    if (ImGui::Selectable(kSeeds[i].name, seed_ == i)) { seed_ = i; needSeed_ = true; }
                    Glass::Tip(kSeeds[i].tip);
                }
                ImGui::EndCombo();
            }
            Glass::SliderFloat("Speed", &speed_, 0.1f, 64.0f, "%.1f gen/frame", true);
            Glass::Tip("Generations simulated per displayed frame. The engine stops early if a frame would take more than about 10 ms, so the UI stays smooth on any size.");
            if (Glass::Button("Step one generation", false, full)) stepReq_ = true;
            Glass::Tip("Advance exactly one generation (works while paused).");
            Glass::ToggleRow("Draw mode", &draw_, true, "Left drag paints cells, right drag (or Shift) erases. Pan with the middle mouse button while drawing.");
            {
                const float gap = ImGui::GetStyle().ItemSpacing.x, w = (full - gap * 2) / 3;
                if (Glass::Button("Fit", false, w)) FitView();
                Glass::Tip("Show the whole field.");
                ImGui::SameLine();
                if (Glass::Button("1:1", false, w)) ZoomTo(1.0f / dpiScale());
                Glass::Tip("One cell per screen pixel.");
                ImGui::SameLine();
                if (Glass::Button("Cells", false, w)) ZoomTo(14.0f);
                Glass::Tip("Zoom in until single cells are visible (14 pixels each).");
            }
        } else if (pane == Glass::kMain) {
            if (Glass::Section("FIELD", true)) {
                int sz = sizeIdx_;
                if (Glass::Segmented("size", &sz, kSizeLabels, 4, 0, "Grid width in cells (the height is half): 2048x1024 up to 16384x8192 = 134 million cells = 16 MB of bits. Changing it restarts the field.") && sz != sizeIdx_) { sizeIdx_ = sz; customW_ = 0; }
                RuleGrid();
                Demos::Readout("Rule", "%s", RuleText().c_str());
            }
            if (Glass::Section("SEED", true)) {
                SeedGrid();
                if (seed_ == kSoup) {
                    if (Glass::SliderFloat("Density", &density_, 0.05f, 0.6f, "%.2f")) {}
                    Glass::Tip("Fraction of cells alive in the random soup. Life likes about 0.25 to 0.40; press Reset to apply.");
                }
            }
            if (Glass::Section("DRAW", true)) {
                static const char* glyphs[] = { "Pen", "Glid", "LWSS", "Gun", "R-pe", "Acorn" };
                static const char* tips[] = { "Pen: paint single cells (or a square brush).", "Stamp a glider.", "Stamp a lightweight spaceship.", "Stamp a Gosper glider gun.", "Stamp an R-pentomino.", "Stamp an acorn." };
                Demos::ToolPalette("tool", &tool_, glyphs, tips, 6, 3);
                Glass::SliderInt("Brush", &brush_, 1, 9, "%d cells");
                Glass::Tip("Pen size in cells (square brush).");
                if (tool_ > 0) {
                    if (Glass::Button("Rotate stamp", false, full)) stampRot_ = (stampRot_ + 1) & 3;
                    Glass::Tip("Turn the stamp by 90 degrees before placing it.");
                }
                if (Glass::Button("Clear field", false, full)) ClearField();
                Glass::Tip("Kill every cell (the heat trails fade out).");
            }
        } else if (pane == Glass::kLook) {
            if (Glass::Section("LOOK", true)) {
                if (Demos::PalettePicker("pal", &palette_, &reversed_, "Colour ramp for the fading trails; click the selected one again to reverse it.")) palDirty_ = true;
                Demos::ColorRow("Live cells", aliveCol_, "Colour of cells that are alive right now.");
                Glass::SliderFloat("Brightness", &intensity_, 0.4f, 2.0f, "%.2fx");
                Glass::Tip("Overall exposure of cells and trails.");
                Glass::SliderFloat("Trail length", &trail_, 0.25f, 4.0f, "%.2fx", true);
                Glass::Tip("How long dead cells keep fading: the heat map that shows where activity has been.");
                if (Glass::More(4)) {
                    Glass::SliderFloat("Glow", &glow_, 0.0f, 2.0f, "%.2f");
                    Glass::Tip("Soft halo around active regions. 0 turns the blur taps off (a little faster on weak GPUs).");
                    Glass::ToggleRow("Cell grid lines", &gridLines_, true, "Thin lines between cells when zoomed in far enough.");
                    Glass::ToggleRow("Minimap", &minimap_, true, "Small whole-field map with a rectangle for the current view (shown when zoomed in).");
                    Glass::ToggleRow("Under the hood", &hood_, true, "A glass inset showing one 32-cell word of the grid at the view centre, and every stage of the carry-save adder tree that computes its next generation.");
                }
            }
            if (Glass::Section("VIEW", true)) {
                Demos::Readout("Zoom", "%.2f px/cell", viewS_);
                Glass::Secondary("Wheel = zoom, drag = pan (middle drag in draw mode).");
            }
        } else if (pane == Glass::kEngine) {
            if (Glass::Section("ENGINE", true)) {
                EngineButtons();
                Demos::Readout("Engine", "%s", kEngineLong[engine_]);
                Demos::Readout("Threads", "%s", engine_ == kGpu ? "GPU (1 thread per word)" : std::to_string(EffectiveThreads()).c_str());
                Demos::Readout("Rate", "%.1f G cell-updates/s", live_[engine_]);
                Glass::Tip("Billions of cell updates per second, measured while this engine steps the field. Switch engines to compare.");
                EngineBars(em);
                ImGui::BeginDisabled(bench_.active);
                if (Glass::Button(bench_.active ? "Benchmarking..." : "Bench all engines", false, full)) StartBench();
                ImGui::EndDisabled();
                Glass::Tip("Runs 40 generations of the current rule on a random soup at the current size on every available engine, one after another, and charts the speed-up.");
                Glass::Secondary("%s", checkText_.c_str());
                if (Glass::More(1)) {
                    Glass::ToggleRow("Single thread", &singleThread_, true, "Run the CPU engines on one thread only. Multi-threading is limited by waking every core each generation; one thread isolates the pure SIMD speedup (scalar vs AVX2 vs AVX-512).");
                }
            }
            if (Glass::Section("QUALITY", true)) {
                Glass::SliderFloat("Render scale", &renderScale_, 0.4f, 1.0f, "%.2fx");
                Glass::Tip("Resolution of the rendered image relative to the window. Lower is faster on modest GPUs.");
            }
        }
    }

// The "under the hood" inset sits at the top right of the part of the window the UI leaves open.
void Overlay(const Demos::Rect& safe) override
{
    if (safe.x0 > 0) DrawHood(safe);   // x0 is 0 only while the UI is hidden
}

    void Settings(Demos::SettingsIO& io) override
    {
        io.Int("engine", wantEngine_); io.Int("size", sizeIdx_); io.Int("rule", rule_); io.Int("seed", seed_);
        io.Float("density", density_); io.Float("speed", speed_);
        io.Int("palette", palette_); io.Bool("reversed", reversed_); io.Color("alive", aliveCol_);
        io.Float("glow", glow_); io.Float("bright", intensity_); io.Float("trail", trail_); io.Float("rscale", renderScale_);
        io.Bool("gridlines", gridLines_); io.Bool("minimap", minimap_); io.Bool("hood", hood_); io.Bool("single", singleThread_);
        io.Int("brush", brush_); io.Int("tool", tool_);
        if (io.Loading()) {
            palette_ = std::clamp(palette_, 0, Demos::kPaletteCount - 1); palDirty_ = true;
            sizeIdx_ = std::clamp(sizeIdx_, 0, 3); customW_ = 0; rule_ = std::clamp(rule_, 0, kRuleCount - 2); seed_ = std::clamp(seed_, 0, kSeedCount - 1);
            wantEngine_ = std::clamp(wantEngine_, 0, 3);
            if (!avail_[wantEngine_]) wantEngine_ = BestCpu();
            brush_ = std::clamp(brush_, 1, 9); tool_ = std::clamp(tool_, 0, 5);
            speed_ = std::clamp(speed_, 0.1f, 64.0f); density_ = std::clamp(density_, 0.05f, 0.6f);
            trail_ = std::clamp(trail_, 0.25f, 4.0f); renderScale_ = std::clamp(renderScale_, 0.4f, 1.0f);
            ApplyRule();
        }
    }

    void GetStats(Demos::Stats& s) const override
    {
        char b[48];
        std::snprintf(b, sizeof b, "%.1f", live_[engine_]);
        s.cards[0] = { "CELL UPDATES", b, "G/s", "Billions of cell updates per second on the active engine." };
        std::snprintf(b, sizeof b, "%.0f", gensPerSec_);
        s.cards[1] = { "GENERATIONS", b, "/s", "Generations simulated per second." };
        s.cards[2] = { "ENGINE", kEngineNames[engine_], "", "Active engine. Scalar, AVX2 and AVX-512 run on CPU threads; GPU is a D3D11 compute shader." };
        unitBuf_ = engine_ == kGpu ? std::string("GPU") : std::to_string(EffectiveThreads()) + (EffectiveThreads() == 1 ? " thread" : " threads");
        s.cards[2].unit = unitBuf_.c_str();
        s.cards[3] = { "GRID", std::to_string(W_) + "x" + std::to_string(H_), "", "Torus size in cells; one bit each." };
        s.history = (float)live_[engine_];
        char g[48]; std::snprintf(g, sizeof g, "%llu", (unsigned long long)gen_);
        s.capsule = std::string(kRules[rule_].name) + " " + RuleText() + "  -  gen " + g;
        s.subtitle = std::string("Bit-packed Life  \xC2\xB7  ") + kEngineNames[engine_] + "  \xC2\xB7  " + std::to_string(W_) + " x " + std::to_string(H_);
    }

    void Reset() override { needSeed_ = true; }

    void Arg(const std::string& kv) override
    {
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) return;
        const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
        auto lower = [](std::string s) { for (char& c : s) c = (char)std::tolower((unsigned char)c); return s; };
        const std::string lv = lower(v);
        if (k == "engine") {
            int e = lv == "scalar" ? kScalar : lv == "avx2" ? kAvx2 : (lv == "avx512" || lv == "avx-512") ? kAvx512 : lv == "gpu" ? kGpu : -1;
            if (e >= 0 && avail_[e]) wantEngine_ = e;
        } else if (k == "seed") {
            static const char* n[] = { "soup", "guns", "acorn", "fleet", "diehard", "line", "storm" };
            for (int i = 0; i < kSeedCount; i++) if (lv == n[i]) { seed_ = i; needSeed_ = true; }
        } else if (k == "size") {
            const int w = std::atoi(v.c_str());
            bool matched = false;
            for (int i = 0; i < 4; i++) if (w == kSizes[i] || w == kSizes[i] / 1024) { sizeIdx_ = i; customW_ = 0; matched = true; }
            if (!matched && w >= 512 && w <= 16384) { customW_ = std::clamp((w + 256) & ~511, 512, 16384); sizeIdx_ = -1; }
        } else if (k == "rule") {
            for (int i = 0; i < kRuleCount - 1; i++) if (lv == lower(kRules[i].name) || lv == lower(kRules[i].bs)) { rule_ = i; ApplyRule(); }
            uint32_t b, s;
            if (rule_ != kCustomRule && ParseRule(v, b, s)) { customB_ = b; customS_ = s; rule_ = kCustomRule; ApplyRule(); }
        } else if (k == "zoom") { reqZoom_ = (float)std::atof(v.c_str()); haveReqZoom_ = true; }
        else if (k == "center") { float x = 0, y = 0; if (std::sscanf(v.c_str(), "%f,%f", &x, &y) == 2) { reqCx_ = x; reqCy_ = y; haveReqCenter_ = true; } }
        else if (k == "threads") singleThread_ = std::atoi(v.c_str()) == 1;
        else if (k == "hood") hood_ = std::atoi(v.c_str()) != 0;
        else if (k == "gens") preRun_ = std::clamp(std::atoi(v.c_str()), 0, 100000);
        else if (k == "palette") { palette_ = std::clamp(std::atoi(v.c_str()), 0, Demos::kPaletteCount - 1); palDirty_ = true; }
        else if (k == "speed") speed_ = std::clamp((float)std::atof(v.c_str()), 0.1f, 64.0f);
        else if (k == "bench") { if (std::atoi(v.c_str())) benchRequested_ = true; }
        else if (k == "map") minimap_ = std::atoi(v.c_str()) != 0;
        else if (k == "grid") gridLines_ = std::atoi(v.c_str()) != 0;
        else if (k == "glow") glow_ = std::clamp((float)std::atof(v.c_str()), 0.0f, 2.0f);
        else if (k == "density") density_ = std::clamp((float)std::atof(v.c_str()), 0.05f, 0.6f);
        else if (k == "pen") {   // pen=x0,y0,x1,y1 (cells): a scripted stroke, replayed on the first frames
            int q[4] = {}; if (std::sscanf(v.c_str(), "%d,%d,%d,%d", &q[0], &q[1], &q[2], &q[3]) == 4) penLines_.push_back({ q[0], q[1], q[2], q[3] });
        } else if (k == "stamp") {   // stamp=name,x,y,rot
            char nm[16] = {}; int x = 0, y = 0, r = 0;
            if (std::sscanf(v.c_str(), "%15[^,],%d,%d,%d", nm, &x, &y, &r) >= 3) stamps_.push_back({ lower(nm), x, y, r });
        }
    }

private:
    enum { kScalar, kAvx2, kAvx512, kGpu };

    // ------------------------------------------------------------------ helpers
    int BestCpu() const { return avail_[kAvx512] ? kAvx512 : (avail_[kAvx2] ? kAvx2 : kScalar); }
    int Threads() const { return singleThread_ ? 1 : (c_.pool ? std::max(1, c_.pool->Threads()) : 1); }
    float dpiScale() const { return 1.0f; }
    std::string RuleText() const
    {
        std::string t = "B";
        for (int i = 0; i < 9; i++) if ((birth_ >> i) & 1) t += (char)('0' + i);
        t += "/S";
        for (int i = 0; i < 9; i++) if ((survive_ >> i) & 1) t += (char)('0' + i);
        return t;
    }
    void ApplyRule()
    {
        if (rule_ == kCustomRule) { birth_ = customB_; survive_ = customS_; }
        else ParseRule(kRules[rule_].bs, birth_, survive_);
        life_ = birth_ == 8u && survive_ == 12u;   // B3/S23
    }
    static LifeK::StepFn StepFnFor(int e) { return e == kAvx512 ? LifeK::StepAvx512 : (e == kAvx2 ? LifeK::StepAvx2 : LifeK::StepScalar); }

    // ------------------------------------------------------------------ grid allocation
    int targetW() const { return (sizeIdx_ >= 0 && sizeIdx_ < 4) ? kSizes[sizeIdx_] : std::clamp(customW_, 512, 16384); }
    int EffectiveThreads() const
    {
        const int t = Threads();
        if (singleThread_ || !c_.pool || c_.pool->Threads() == 0) return 1;
        const size_t totalWords = (size_t)wpr64_ * H_;
        const size_t minPoolWords = std::max<size_t>(2048, (size_t)t * 1024);
        if (totalWords <= minPoolWords) return 1;
        const int maxTilesByWork = std::max(1, (int)(totalWords / 1536));
        const int maxTilesByRows = std::max(1, H_ / 16);
        const int wantTiles = totalWords >= 524288 ? t * 4 : t * 2;
        const int tiles = std::clamp(std::min(wantTiles, maxTilesByWork), 1, maxTilesByRows);
        return tiles <= 1 ? 1 : std::min(t, tiles);
    }
    void FreeGrid()
    {
        for (auto& b : bits_) b.Release();
        heat_.Release(); red_.Release();
        for (auto& v : cpu_) { v.clear(); v.shrink_to_fit(); }
        allocW_ = 0;
    }
    bool AllocGrid(int w)
    {
        FreeGrid();
        W_ = w; H_ = W_ / 2; wpr64_ = W_ / 64; wpr32_ = W_ / 32;
        try { for (auto& v : cpu_) v.assign((size_t)wpr64_ * H_, 0); } catch (...) { return false; }
        const UINT n = (UINT)wpr32_ * (UINT)H_;
        if (!bits_[0].Create(c_.dev, 4, n) || !bits_[1].Create(c_.dev, 4, n)) return false;
        if (!heat_.Create(c_.dev, 4, (UINT)((size_t)W_ * H_ / 4))) return false;
        const int N = std::max(1, W_ / 4096);
        redN_ = N;
        if (!red_.Create(c_.dev, W_ / N, H_ / N, DXGI_FORMAT_R32_FLOAT)) return false;
        const UINT z[4] = {};
        c_.ctx->ClearUnorderedAccessViewUint(heat_.uav, z);
        allocW_ = w; cur_ = 0; gcur_ = 0; onGpu_ = false; uploadDirty_ = true; heatDirty_ = true;
        gen_ = 0; viewValid_ = false;
        live_[0] = live_[1] = live_[2] = live_[3] = 0;
        return true;
    }
    void EnsureScratch()
    {
        const int t = Threads();
        const size_t need = LifeK::ScratchWords(wpr64_);
        if ((int)scratch_.size() < t) scratch_.resize(t);
        for (auto& s : scratch_) if (s.size() < need) s.assign(need, 0);
    }

    // ------------------------------------------------------------------ state moves between CPU and GPU
    bool Readback(ID3D11Buffer* b, UINT bytes, void* dst)
    {
        D3D11_BUFFER_DESC d = {}; d.ByteWidth = bytes; d.Usage = D3D11_USAGE_STAGING; d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        ID3D11Buffer* st = nullptr;
        if (FAILED(c_.dev->CreateBuffer(&d, nullptr, &st))) return false;
        c_.ctx->CopyResource(st, b);
        D3D11_MAPPED_SUBRESOURCE m;
        bool ok = SUCCEEDED(c_.ctx->Map(st, 0, D3D11_MAP_READ, 0, &m));
        if (ok) { std::memcpy(dst, m.pData, bytes); c_.ctx->Unmap(st, 0); }
        st->Release();
        return ok;
    }
    void SwitchEngine(int e)
    {
        if (!avail_[e]) { wantEngine_ = engine_; return; }
        if (e == kGpu && !onGpu_) {
            c_.ctx->UpdateSubresource(bits_[gcur_].buf, 0, nullptr, cpu_[cur_].data(), 0, 0);
            onGpu_ = true; uploadDirty_ = false;
        } else if (e != kGpu && onGpu_) {
            if (!Readback(bits_[gcur_].buf, (UINT)(cpu_[cur_].size() * 8), cpu_[cur_].data())) { wantEngine_ = engine_; return; }
            onGpu_ = false; uploadDirty_ = false;
        }
        engine_ = e;
        acc_ = 0;
    }

    // ------------------------------------------------------------------ seeding
    void SetBit(int x, int y)
    {
        x = ((x % W_) + W_) % W_; y = ((y % H_) + H_) % H_;
        cpu_[cur_][(size_t)y * wpr64_ + (x >> 6)] |= 1ull << (x & 63);
    }
    void Place(const Pat& p, int ox, int oy) { for (auto& c : p.c) SetBit(ox + c.first, oy + c.second); }
    void PlaceRle(int id, int ox, int oy, int rot = 0, bool flip = false) { static std::vector<Pat> cache; if (cache.empty()) for (int i = 0; i < kPatCount; i++) cache.push_back(ParseRle(kRle[i])); Place(Transform(cache[id], rot, flip), ox, oy); }
    const Pat& PatOf(int id) { static std::vector<Pat> cache; if (cache.empty()) for (int i = 0; i < kPatCount; i++) cache.push_back(ParseRle(kRle[i])); return cache[id]; }

    void RequestView(float cx, float cy, float rw, float rh) { vr_ = { true, cx, cy, rw, rh }; }

    void DoSeed()
    {
        onGpu_ = false;   // the CPU copy becomes authoritative; re-uploaded below for the GPU engine
        auto& g = cpu_[cur_];
        std::fill(g.begin(), g.end(), 0ull);
        seedCount_++;
        Rng rng(0xC0FFEE1234ull + seedCount_ * 7919);
        const int cx = W_ / 2, cy = H_ / 2;
        switch (seed_) {
        case kSoup:
            FillSoup(g.data(), g.size(), (int)std::lround(density_ * 256.0f), 0x1234567ull + seedCount_);
            RequestView((float)cx, (float)cy, (float)W_, (float)H_);
            break;
        case kGuns: {
            const int k = std::max(1, W_ / 4096);
            const int cols = std::max(2, 4 * k), rows = std::max(2, 3 * k);
            for (int i = 0; i < cols; i++) for (int j = 0; j < rows; j++) {
                const int ox = (int)std::lround(cx + (i - (cols - 1) * 0.5) * 300 - 18), oy = (int)std::lround(cy + (j - (rows - 1) * 0.5) * 190 - 5);
                const bool fx = i < cols / 2, fy = j == 0 ? false : (j == rows - 1 ? true : (i & 1));
                PlaceRle(kGun, ox, oy, 0, fx);
                if (fy) { /* vertical flip = rotate twice then flip */ }
            }
            RequestView((float)cx, (float)cy, cols * 300.0f + 400, rows * 190.0f + 300);
            break; }
        case kAcornSeed:
            PlaceRle(kAcorn, cx - 3, cy - 2);
            { const int sp[4][4] = { { -130, -70, 0, 0 }, { 140, -60, 1, 0 }, { -120, 75, 0, 1 }, { 150, 80, 1, 1 } };
              for (auto& q : sp) PlaceRle(kRpent, cx + q[0], cy + q[1], q[3] ? 2 : 0, q[2] != 0); }
            RequestView((float)cx, (float)cy, 420, 240);
            break;
        case kFleet: {
            const int types[3] = { kLwss, kMwss, kHwss };
            for (int j = 0; j < 8; j++) {
                const int y = (int)std::lround(cy + (j - 3.5) * 18 - 3);
                for (int i = 0; i < 5; i++) PlaceRle(types[(i + j) % 3], cx - 148 + i * 95 + (int)std::lround((rng.F() - 0.5f) * 28), y, 0, (j & 1) != 0);
            }
            for (int k = 0; k < 6; k++) PlaceRle(kGlider, cx - 228 + k * 14, cy - 96 + k * 34);
            RequestView((float)cx + 62, (float)cy, 560, 220);
            break; }
        case kDiehard2:
            PlaceRle(kDiehard, cx - 200, cy - 30); PlaceRle(kPi, cx + 150, cy + 20);
            RequestView((float)cx, (float)cy, 560, 240);
            break;
        case kInfLine:
            PlaceRle(kLine, cx - 20, cy);
            RequestView((float)cx, (float)cy, 160, 90);
            break;
        case kStorm: {
            const int n = (int)((size_t)W_ * H_ / 14000);
            for (int i = 0; i < n; i++) PlaceRle(kGlider, (int)(rng.F() * W_), (int)(rng.F() * H_), (int)(rng.Next() & 3), (rng.Next() & 1) != 0);
            RequestView((float)cx, (float)cy, (float)W_, (float)H_);
            break; }
        }
        gen_ = 0;
        if (engine_ == kGpu) { c_.ctx->UpdateSubresource(bits_[gcur_].buf, 0, nullptr, cpu_[cur_].data(), 0, 0); onGpu_ = true; uploadDirty_ = false; }
        else uploadDirty_ = true;
        const UINT z[4] = {};
        c_.ctx->ClearUnorderedAccessViewUint(heat_.uav, z);
        heatDirty_ = true;
        acc_ = 0;
    }
    void ClearField()
    {
        onGpu_ = false;
        std::fill(cpu_[cur_].begin(), cpu_[cur_].end(), 0ull);
        if (engine_ == kGpu) { c_.ctx->UpdateSubresource(bits_[gcur_].buf, 0, nullptr, cpu_[cur_].data(), 0, 0); onGpu_ = true; }
        else uploadDirty_ = true;
    }

    // ------------------------------------------------------------------ view
    float FitScale() const { return std::min(winW_ / (float)W_, winH_ / (float)H_); }
    void ClampView()
    {
        const float lo = FitScale() * 0.98f;
        viewS_ = std::clamp(viewS_, lo, 64.0f); tgtS_ = std::clamp(tgtS_, lo, 64.0f);
        cx_ = std::clamp(cx_, 0.0, (double)W_); cy_ = std::clamp(cy_, 0.0, (double)H_);
    }
    void FitView() { cx_ = W_ * 0.5; cy_ = H_ * 0.5; viewS_ = tgtS_ = FitScale(); ClampView(); }
    void ZoomTo(float s) { tgtS_ = s; ancPx_[0] = winW_ * 0.5f; ancPx_[1] = winH_ * 0.5f; anc_[0] = cx_; anc_[1] = cy_; }
    void ApplyViewRequest()
    {
        if (!viewValid_ || vr_.valid) {
            if (vr_.valid) {
                cx_ = vr_.cx; cy_ = vr_.cy;
                viewS_ = tgtS_ = std::min(winW_ / vr_.rw, winH_ / vr_.rh);
                vr_.valid = false;
            } else { cx_ = W_ * 0.5; cy_ = H_ * 0.5; viewS_ = tgtS_ = FitScale(); }
            viewValid_ = true;
            if (haveReqZoom_) { viewS_ = tgtS_ = reqZoom_; }
            if (haveReqCenter_) { cx_ = reqCx_; cy_ = reqCy_; }
            haveReqZoom_ = haveReqCenter_ = false;
            ClampView();
        } else if (haveReqZoom_ || haveReqCenter_) {
            if (haveReqZoom_) viewS_ = tgtS_ = reqZoom_;
            if (haveReqCenter_) { cx_ = reqCx_; cy_ = reqCy_; }
            haveReqZoom_ = haveReqCenter_ = false;
            ClampView();
        }
    }
    void UpdateZoom(float dt)
    {
        if (std::fabs(std::log(tgtS_ / viewS_)) > 1e-4f) {
            const float k = 1.0f - std::exp(-std::max(dt, 0.001f) * 12.0f);
            viewS_ *= std::pow(tgtS_ / viewS_, k);
            cx_ = anc_[0] - (ancPx_[0] - winW_ * 0.5f) / viewS_;
            cy_ = anc_[1] - (ancPx_[1] - winH_ * 0.5f) / viewS_;
        }
        ClampView();
    }
    void CellAt(float px, float py, int& x, int& y) const
    {
        x = (int)std::floor(cx_ + (px - winW_ * 0.5f) / viewS_);
        y = (int)std::floor(cy_ + (py - winH_ * 0.5f) / viewS_);
    }

    // ------------------------------------------------------------------ edits
    void Edit(int x, int y, bool on)
    {
        if (x < 0 || y < 0 || x >= W_ || y >= H_) return;
        if (engine_ == kGpu) { gpuEdits_.push_back({ (uint32_t)x, (uint32_t)y, on ? 1u : 0u, 0u }); return; }
        uint64_t& w = cpu_[cur_][(size_t)y * wpr64_ + (x >> 6)];
        if (on) w |= 1ull << (x & 63); else w &= ~(1ull << (x & 63));
        uploadDirty_ = true;
    }
    void Brush(int x, int y, bool on)
    {
        const int r = brush_ - 1, lo = -(r / 2), hi = r - r / 2;
        for (int dy = lo; dy <= hi; dy++) for (int dx = lo; dx <= hi; dx++) Edit(x + dx, y + dy, on);
    }
    void Line(int x0, int y0, int x1, int y1, bool on)
    {
        const int dx = std::abs(x1 - x0), dy = -std::abs(y1 - y0), sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
        int err = dx + dy, guard = 20000;
        for (;;) {
            Brush(x0, y0, on);
            if ((x0 == x1 && y0 == y1) || --guard < 0) break;
            const int e2 = 2 * err;
            if (e2 >= dy) { err += dy; x0 += sx; }
            if (e2 <= dx) { err += dx; y0 += sy; }
        }
    }
    int StampId() const { static const int ids[6] = { -1, kGlider, kLwss, kGun, kRpent, kAcorn }; return ids[tool_]; }
    Pat StampPat(int id, int rot) { return Transform(PatOf(id), rot, false); }
    void PlaceStamp(int id, int rot, int x, int y, bool on)
    {
        const Pat p = StampPat(id, rot);
        for (auto& c : p.c) Edit(x - p.w / 2 + c.first, y - p.h / 2 + c.second, on);
    }
    void FlushEdits()
    {
        if (engine_ != kGpu || gpuEdits_.empty()) { gpuEdits_.clear(); return; }
        for (size_t i = 0; i < gpuEdits_.size(); i += 64) {
            const size_t n = std::min<size_t>(64, gpuEdits_.size() - i);
            EditCB e = {};
            for (size_t k = 0; k < n; k++) std::memcpy(e.cells[k], gpuEdits_[i + k].data(), 16);
            eb_.UpdateRaw(c_.ctx, &e);
            P p = BasePs(); p.editN = (uint32_t)n; cb_.Update(c_.ctx, p);
            Demos::Dispatch(c_.ctx, csEdit_, { {}, { bits_[gcur_].uav }, { cb_.buf, eb_.buf } }, 64, 1, 1, 64, 1, 1);
        }
        gpuEdits_.clear();
        heatDirty_ = true;
    }
    void HandleInput(const Demos::FrameArgs& a)
    {
        const Demos::Input& in = a.input;
        // scripted strokes / stamps from --demoarg
        if (!penLines_.empty()) { for (auto& l : penLines_) Line(l[0], l[1], l[2], l[3], tool_ == 0 ? true : true); penLines_.clear(); }
        if (!stamps_.empty()) {
            for (auto& s : stamps_) {
                static const char* nm[] = { "glider", "lwss", "gun", "rpent", "acorn" };
                static const int id[] = { kGlider, kLwss, kGun, kRpent, kAcorn };
                for (int i = 0; i < 5; i++) if (s.name == nm[i]) PlaceStamp(id[i], s.rot, s.x, s.y, true);
            }
            stamps_.clear();
        }
        hv_[0] = hv_[1] = hv_[2] = hv_[3] = 0;
        const float px = in.u * winW_, py = in.v * winH_;
        if (in.hover && in.wheel != 0.0f) {
            ancPx_[0] = px; ancPx_[1] = py;
            anc_[0] = cx_ + (px - winW_ * 0.5f) / viewS_; anc_[1] = cy_ + (py - winH_ * 0.5f) / viewS_;
            tgtS_ = tgtS_ * std::pow(1.3f, in.wheel);
            ClampView();
        }
        int cx, cy; CellAt(px, py, cx, cy);
        const bool pan = in.down[2] || (in.down[0] && !draw_);
        if (pan && in.hover) {
            cx_ -= in.du * winW_ / viewS_; cy_ -= in.dv * winH_ / viewS_;
            ClampView();
            anc_[0] = cx_ + (ancPx_[0] - winW_ * 0.5f) / viewS_; anc_[1] = cy_ + (ancPx_[1] - winH_ * 0.5f) / viewS_;
            if (std::fabs(std::log(tgtS_ / viewS_)) > 1e-4f) { /* keep zooming around the old anchor */ }
        }
        if (draw_ && in.hover) {
            const bool erase = in.down[1] || in.shift;
            const int st = StampId();
            if (st < 0) {
                const int r = brush_ - 1, lo = -(r / 2), hi = r - r / 2;
                hv_[0] = (float)(cx + lo); hv_[1] = (float)(cy + lo); hv_[2] = (float)(cx + hi + 1); hv_[3] = (float)(cy + hi + 1);
                if (in.down[0] || in.down[1]) {
                    if (in.pressed[0] || in.pressed[1] || !penDown_) Brush(cx, cy, !erase);
                    else Line(penX_, penY_, cx, cy, !erase);
                    penDown_ = true; penX_ = cx; penY_ = cy;
                } else penDown_ = false;
            } else {
                const Pat p = StampPat(st, stampRot_);
                hv_[0] = (float)(cx - p.w / 2); hv_[1] = (float)(cy - p.h / 2); hv_[2] = hv_[0] + p.w; hv_[3] = hv_[1] + p.h;
                if (in.pressed[0]) PlaceStamp(st, stampRot_, cx, cy, true);
                if (in.pressed[1]) PlaceStamp(st, stampRot_, cx, cy, false);
                penDown_ = false;
            }
        } else if (!in.down[0] && !in.down[1]) penDown_ = false;
        if (benchRequested_) { benchRequested_ = false; StartBench(); }
    }

    // ------------------------------------------------------------------ stepping
    void RunCpuGen(LifeK::StepFn fn, const uint64_t* cur, uint64_t* nxt)
    {
        LifeK::Job j; j.cur = cur; j.next = nxt; j.wpr = wpr64_; j.h = H_; j.birth = birth_; j.survive = survive_; j.life = life_;
        const int t = Threads();
        const size_t totalWords = (size_t)wpr64_ * H_;
        // Waking all ThreadPool workers costs ~10-150 us; run small/L2 grids inline to avoid wake overhead
        // dominating compute, and cap tiles on medium grids so each tile has >= ~1536 words and >= 16 rows.
        const size_t minPoolWords = std::max<size_t>(2048, (size_t)t * 1024);
        if (singleThread_ || !c_.pool || c_.pool->Threads() == 0 || totalWords <= minPoolWords) {
            fn(j, 0, H_, scratch_[0].data());
            return;
        }
        const int maxTilesByWork = std::max(1, (int)(totalWords / 1536));
        const int maxTilesByRows = std::max(1, H_ / 16);
        const int wantTiles = totalWords >= 524288 ? t * 4 : t * 2;
        const int tiles = std::clamp(std::min(wantTiles, maxTilesByWork), 1, maxTilesByRows);
        if (tiles <= 1) { fn(j, 0, H_, scratch_[0].data()); return; }
        const int band = (H_ + tiles - 1) / tiles;
        c_.pool->Start(tiles, [&, fn](int tile, int wk) {
            const int y0 = tile * band, y1 = std::min(H_, y0 + band);
            if (y0 < y1) fn(j, y0, y1, scratch_[std::min<size_t>(wk, scratch_.size() - 1)].data());
        });
        c_.pool->Wait();
    }
    void GpuGen(int src, int dst)
    {
        Demos::Dispatch(c_.ctx, csStep_, { { bits_[src].srv }, { bits_[dst].uav }, { cb_.buf, eb_.buf } }, (UINT)wpr32_, (UINT)H_, 1, 64, 1, 1);
    }
    // Runs up to n generations of the live field within a time budget; returns how many ran.
    int RunGens(int n, double budgetMs, double& simMs)
    {
        simMs = 0;
        if (n <= 0) return 0;
        if (engine_ == kGpu) {
            // GPU work is asynchronous: budget by the measured time per generation.
            if (gpuMsPerGen_ > 0) n = std::min(n, std::max(1, (int)(budgetMs / gpuMsPerGen_)));
            P p = BasePs(); cb_.Update(c_.ctx, p);
            timer_.Begin(c_.ctx);
            for (int i = 0; i < n; i++) { GpuGen(gcur_, gcur_ ^ 1); gcur_ ^= 1; }
            timer_.End(c_.ctx);
            gpuGensInTimer_ = n;
            const double ms = timer_.Ms();
            if (ms > 0 && lastGpuGens_ > 0) {
                const double per = ms / lastGpuGens_;
                gpuMsPerGen_ = gpuMsPerGen_ > 0 ? gpuMsPerGen_ * 0.7 + per * 0.3 : per;
                const double r = (double)W_ * H_ / (gpuMsPerGen_ * 1e6);
                live_[kGpu] = live_[kGpu] > 0 ? live_[kGpu] * 0.8 + r * 0.2 : r;
            }
            lastGpuGens_ = n;
            return n;
        }
        const LifeK::StepFn fn = StepFnFor(engine_);
        int done = 0;
        const double t0 = NowMs();
        while (done < n) {
            RunCpuGen(fn, cpu_[cur_].data(), cpu_[cur_ ^ 1].data());
            cur_ ^= 1; done++;
            if (NowMs() - t0 > budgetMs) break;
        }
        simMs = NowMs() - t0;
        return done;
    }

    // ------------------------------------------------------------------ per-frame constant buffer
    P BasePs() const
    {
        P p = {};
        p.res[0] = (float)out_.w; p.res[1] = (float)out_.h;
        p.win[0] = winW_; p.win[1] = winH_;
        p.center[0] = (float)cx_; p.center[1] = (float)cy_; p.s = viewS_; p.time = 0;
        p.grid[0] = (float)W_; p.grid[1] = (float)H_; p.wpr = (uint32_t)wpr32_; p.heatW = (uint32_t)W_;
        if (hood_ && hoodValid_) { p.hi[0] = (float)(hoodK_ * 32); p.hi[1] = (float)(hoodY_ - 1); p.hi[2] = (float)(hoodK_ * 32 + 32); p.hi[3] = (float)(hoodY_ + 2); }
        std::memcpy(p.hv, hv_, sizeof hv_);
        std::memcpy(p.aliveCol, aliveCol_, sizeof aliveCol_); p.glow = glow_;
        p.intensity = intensity_; p.trailGain = 1.0f; p.gridOn = gridLines_ ? 1.0f : 0.0f;
        const bool map = minimap_ && viewS_ > FitScale() * 1.3f;
        p.mapOn = map ? 1.0f : 0.0f;
        const float mw = std::min(winW_ * 0.2f, 360.0f), mh = mw * (float)H_ / (float)W_;
        const float right = safe_.x1 > 0 ? std::min<float>(safe_.x1, (float)winW_) : (float)winW_, bottom = safe_.y1 > 0 ? std::min<float>(safe_.y1, (float)winH_) : (float)winH_;
        p.mapRect[0] = right - mw - 18; p.mapRect[1] = bottom - mh - 18; p.mapRect[2] = right - 18; p.mapRect[3] = bottom - 18;
        p.redScale = (float)red_.w / (float)W_;
        p.H = (uint32_t)H_; p.birth = birth_; p.survive = survive_; p.life = life_ ? 1u : 0u; p.heatDec = 8; p.redN = (uint32_t)redN_; p.editN = 0;
        p.redDim[0] = (uint32_t)red_.w; p.redDim[1] = (uint32_t)red_.h;
        return p;
    }

    // ------------------------------------------------------------------ hood
    void UpdateHood()
    {
        if (!hood_) { hoodValid_ = false; return; }
        const int k = std::clamp((int)std::floor(cx_ / 32.0), 1, wpr32_ - 2), y = std::clamp((int)std::floor(cy_), 1, H_ - 2);
        if (engine_ != kGpu) {
            const uint32_t* g = reinterpret_cast<const uint32_t*>(cpu_[cur_].data());
            for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) hoodW_[r][c] = g[(size_t)(y - 1 + r) * wpr32_ + (k - 1 + c)];
            hoodK_ = k; hoodY_ = y; hoodValid_ = true;
            return;
        }
        // GPU: non-blocking readback of the 3x3 words around the view centre, one frame late.
        if (!stage_[0]) for (auto*& s : stage_) { D3D11_BUFFER_DESC d = {}; d.ByteWidth = 48; d.Usage = D3D11_USAGE_STAGING; d.CPUAccessFlags = D3D11_CPU_ACCESS_READ; c_.dev->CreateBuffer(&d, nullptr, &s); }
        if (!stage_[0] || !stage_[1]) return;
        const int prev = stageIdx_ ^ 1;
        if (stageValid_[prev]) {
            D3D11_MAPPED_SUBRESOURCE m;
            if (c_.ctx->Map(stage_[prev], 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &m) == S_OK) {
                const uint32_t* q = (const uint32_t*)m.pData;
                for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) hoodW_[r][c] = q[r * 4 + c];
                c_.ctx->Unmap(stage_[prev], 0);
                hoodK_ = stageK_[prev]; hoodY_ = stageY_[prev]; hoodValid_ = true; stageValid_[prev] = false;
            }
        }
        if (!stageValid_[stageIdx_]) {
            for (int r = 0; r < 3; r++) {
                D3D11_BOX b = {}; b.left = (UINT)(((size_t)(y - 1 + r) * wpr32_ + (k - 1)) * 4); b.right = b.left + 12; b.top = 0; b.bottom = 1; b.front = 0; b.back = 1;
                c_.ctx->CopySubresourceRegion(stage_[stageIdx_], 0, (UINT)(r * 16), 0, 0, bits_[gcur_].buf, 0, &b);
            }
            stageK_[stageIdx_] = k; stageY_[stageIdx_] = y; stageValid_[stageIdx_] = true;
            stageIdx_ ^= 1;
        }
    }
    void DrawHood(const Demos::Rect& safe)
    {
        if (!hood_ || !hoodValid_) return;
        const float em = Glass::Em();
        ImDrawList* dl = ImGui::GetBackgroundDrawList();
        const float st = em * 0.62f, rh = em * 0.9f, labW = em * 3.4f;
        const float pw = labW + 32 * st + em * 1.0f, ph = rh * 16.5f;
        const ImVec2 p0(safe.x1 - pw - em * 1.2f, em * 1.0f);
        const ImVec2 p1(p0.x + pw, p0.y + ph);
        dl->AddRectFilled(p0, p1, IM_COL32(11, 13, 26, 205), em * 0.8f);
        dl->AddRect(p0, p1, IM_COL32(255, 255, 255, 40), em * 0.8f);
        const uint32_t a[3] = { hoodW_[0][0], hoodW_[0][1], hoodW_[0][2] }, b[3] = { hoodW_[1][0], hoodW_[1][1], hoodW_[1][2] }, c[3] = { hoodW_[2][0], hoodW_[2][1], hoodW_[2][2] };
        auto tri = [](const uint32_t* t, uint32_t& w, uint32_t& m, uint32_t& e) { m = t[1]; w = (t[1] << 1) | (t[0] >> 31); e = (t[1] >> 1) | (t[2] << 31); };
        uint32_t aw, am, ae, bw, bm, be, cw, cm, ce;
        tri(a, aw, am, ae); tri(b, bw, bm, be); tri(c, cw, cm, ce);
        const uint32_t as = aw ^ am ^ ae, ac = (aw & am) | (ae & (aw ^ am));
        const uint32_t cs = cw ^ cm ^ ce, cc = (cw & cm) | (ce & (cw ^ cm));
        const uint32_t bs = bw ^ be, bc = bw & be;
        const uint32_t ax = as ^ cs, s0 = ax ^ bs, k1 = (as & cs) | (bs & ax);
        const uint32_t bx = ac ^ cc, u0 = bx ^ bc, u1 = (ac & cc) | (bc & bx);
        const uint32_t s1 = u0 ^ k1, cr = u0 & k1, s2 = u1 ^ cr, s3 = u1 & cr;
        uint32_t nxt = 0;
        for (int i = 0; i < 32; i++) {
            const int n = ((s0 >> i) & 1) + 2 * ((s1 >> i) & 1) + 4 * ((s2 >> i) & 1) + 8 * ((s3 >> i) & 1);
            const bool al = (bm >> i) & 1;
            if ((al ? (survive_ >> n) : (birth_ >> n)) & 1) nxt |= 1u << i;
        }
        float y = p0.y + em * 0.5f;
        const float x0 = p0.x + labW;
        auto text = [&](float x, float yy, ImU32 col, const char* s) { dl->AddText(ImVec2(x, yy - ImGui::GetFontSize() * 0.5f), col, s); };
        char buf[96];
        std::snprintf(buf, sizeof buf, "one word = 32 cells");
        text(p0.x + em * 0.5f, y, IM_COL32(233, 236, 255, 255), buf);
        std::snprintf(buf, sizeof buf, "x %d..%d  row %d", hoodK_ * 32, hoodK_ * 32 + 31, hoodY_);
        text(p1.x - ImGui::CalcTextSize(buf).x - em * 0.5f, y, IM_COL32(154, 163, 199, 255), buf);
        y += rh * 1.25f;
        auto row = [&](const char* label, uint32_t w, ImU32 col, bool dim) {
            text(p0.x + em * 0.5f, y, dim ? IM_COL32(111, 120, 160, 255) : IM_COL32(154, 163, 199, 255), label);
            for (int i = 0; i < 32; i++) {
                const bool on = (w >> i) & 1;
                dl->AddRectFilled(ImVec2(x0 + i * st, y - rh * 0.4f), ImVec2(x0 + (i + 1) * st - 1.5f, y + rh * 0.4f), on ? col : IM_COL32(255, 255, 255, 18), 1.5f);
            }
            y += rh;
        };
        const ImU32 cy = IM_COL32(62, 224, 255, 255), vi = IM_COL32(138, 125, 255, 255), pk = IM_COL32(255, 62, 157, 255);
        row("row-1", a[1], cy, true); row("row", b[1], cy, false); row("row+1", c[1], cy, true);
        y += rh * 0.2f;
        row("s0", s0, vi, false); row("s1", s1, vi, false); row("s2", s2, vi, false); row("s3", s3, vi, false);
        text(p0.x + em * 0.5f, y, IM_COL32(154, 163, 199, 255), "count");
        for (int i = 0; i < 32; i++) {
            const int n = ((s0 >> i) & 1) + 2 * ((s1 >> i) & 1) + 4 * ((s2 >> i) & 1) + 8 * ((s3 >> i) & 1);
            char d[4]; std::snprintf(d, sizeof d, "%d", n);
            const bool b3 = (birth_ >> n) & 1, s2k = (survive_ >> n) & 1;
            const ImU32 col = (b3 && s2k) ? pk : (b3 ? cy : (s2k ? pk : IM_COL32(111, 120, 160, 255)));
            const ImVec2 ts = ImGui::CalcTextSize(d);
            dl->AddText(ImVec2(x0 + i * st + (st - 1.5f - ts.x) * 0.5f, y - ts.y * 0.5f), col, d);
        }
        y += rh;
        row("next", nxt, pk, false);
        y += rh * 0.15f;
        text(p0.x + em * 0.5f, y, IM_COL32(154, 163, 199, 255), "count = s0 + 2*s1 + 4*s2 + 8*s3");
        y += rh * 0.95f;
        std::snprintf(buf, sizeof buf, "%s: %d words (%d cells) per instruction", engine_ == kAvx512 ? "AVX-512" : engine_ == kAvx2 ? "AVX2" : engine_ == kGpu ? "GPU" : "Scalar",
                      engine_ == kAvx512 ? 8 : engine_ == kAvx2 ? 4 : engine_ == kGpu ? 1 : 1, engine_ == kAvx512 ? 512 : engine_ == kAvx2 ? 256 : engine_ == kGpu ? 32 : 64);
        text(p0.x + em * 0.5f, y, IM_COL32(233, 236, 255, 255), engine_ == kAvx512 ? "AVX-512: 8 words = 512 cells per instruction" : engine_ == kAvx2 ? "AVX2: 4 words = 256 cells per instruction" : engine_ == kGpu ? "GPU: one thread per 32-cell word" : "Scalar: one 64-cell word at a time");
    }

    // ------------------------------------------------------------------ UI pieces
    void EngineButtons()
    {
        const float gap = ImGui::GetStyle().ItemSpacing.x * 0.6f;
        const float w = (ImGui::GetContentRegionAvail().x - gap * 3) / 4;
        for (int i = 0; i < 4; i++) {
            if (i) ImGui::SameLine(0, gap);
            ImGui::PushID(i);
            const bool ok = avail_[i];
            ImGui::BeginDisabled(!ok);
            if (Glass::Button(kEngineNames[i], wantEngine_ == i && ok, w, kEngineCol[i] == 0 ? Glass::kBlue : Glass::kBlue)) wantEngine_ = i;
            ImGui::EndDisabled();
            if (!ok) {
                Glass::Tip(i == kAvx512 ? "Not available: this CPU (or OS) does not report AVX-512. This tier uses 512-bit vectors and VPTERNLOGQ."
                                       : "Not available on this machine.");
            } else {
                static const char* t[4] = {
                    "Scalar: one 64-bit word (64 cells) per operation, on every core. The baseline.",
                    "AVX2: 256-bit vectors, 4 words = 256 cells per VPAND/VPXOR/VPOR, on every core.",
                    "AVX-512: 512-bit vectors, 8 words = 512 cells per instruction; VPTERNLOGQ folds a full-adder into one instruction.",
                    "GPU: the same bit-sliced rule as a D3D11 compute shader, one thread per 32-cell word.",
                };
                Glass::Tip(t[i]);
            }
            ImGui::PopID();
        }
    }
    void EngineBars(float em)
    {
        const float w = ImGui::GetContentRegionAvail().x, rowH = em * 1.35f;
        double mx = 1;
        for (int i = 0; i < 4; i++) mx = std::max(mx, std::max(bench_.rate[i], live_[i]));
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const bool haveBench = bench_.done;
        const float lab = em * 4.0f, barW = w - lab - em * 4.2f;
        int shown = 0;
        double base = bench_.rate[kScalar] > 0 ? bench_.rate[kScalar] : live_[kScalar];
        for (int i = 0; i < 4; i++) {
            const double v = haveBench ? bench_.rate[i] : live_[i];
            if (!avail_[i]) continue;
            const float y = p.y + shown * rowH;
            dl->AddText(ImVec2(p.x, y + rowH * 0.12f), i == engine_ ? IM_COL32_WHITE : IM_COL32(170, 178, 205, 255), kEngineNames[i]);
            dl->AddRectFilled(ImVec2(p.x + lab, y + rowH * 0.2f), ImVec2(p.x + lab + barW, y + rowH * 0.8f), IM_COL32(255, 255, 255, 18), rowH * 0.3f);
            if (v > 0) {
                const float bw = std::max(rowH * 0.6f, (float)(v / mx) * barW);
                dl->AddRectFilled(ImVec2(p.x + lab, y + rowH * 0.2f), ImVec2(p.x + lab + bw, y + rowH * 0.8f), kEngineCol[i], rowH * 0.3f);
            }
            char t[32];
            if (v > 0 && base > 0 && i != kScalar) std::snprintf(t, sizeof t, "%.0f (%.1fx)", v, v / base); else if (v > 0) std::snprintf(t, sizeof t, "%.1f", v); else std::snprintf(t, sizeof t, "-");
            const ImVec2 ts = ImGui::CalcTextSize(t);
            dl->AddText(ImVec2(p.x + w - ts.x, y + rowH * 0.12f), IM_COL32(220, 224, 240, 255), t);
            shown++;
        }
        ImGui::Dummy(ImVec2(w, rowH * shown + em * 0.2f));
        Glass::Tip(haveBench ? "Benchmark result in G cell-updates/s with the speed-up over scalar. Press Bench to re-measure." : "Live G cell-updates/s per engine (whatever each one last measured while running). Press Bench to measure all of them back to back.");
    }
    void RuleGrid()
    {
        const int per = 3;
        const float gap = ImGui::GetStyle().ItemSpacing.x, w = (ImGui::GetContentRegionAvail().x - gap * (per - 1)) / per;
        const int n = rule_ == kCustomRule ? kRuleCount : kRuleCount - 1;
        for (int i = 0; i < n; i++) {
            if (i % per) ImGui::SameLine();
            ImGui::PushID(i);
            if (Glass::Button(kRules[i].name, rule_ == i, w)) { rule_ = i; ApplyRule(); }
            ImGui::PopID();
            std::string t = std::string(kRules[i].bs) + "  " + kRules[i].tip + "\nThe adder tree yields the neighbour count as 4 bit-planes; any outer-totalistic rule is a boolean function of those.";
            Glass::Tip(t.c_str());
        }
    }
    void SeedGrid()
    {
        const int per = 3;
        const float gap = ImGui::GetStyle().ItemSpacing.x, w = (ImGui::GetContentRegionAvail().x - gap * (per - 1)) / per;
        for (int i = 0; i < kSeedCount; i++) {
            if (i % per) ImGui::SameLine();
            ImGui::PushID(100 + i);
            if (Glass::Button(kSeeds[i].name, seed_ == i, w)) { seed_ = i; needSeed_ = true; }
            ImGui::PopID();
            Glass::Tip(kSeeds[i].tip);
        }
    }

    // ------------------------------------------------------------------ self checks
    std::string CpuSelfCheck()
    {
        const int wpr = 8, h = 48;
        struct T { uint32_t b, s; bool life; };
        const T rules[3] = { { 8, 12, true }, { (1u << 3) | (1u << 6), 12, false }, { (1u << 3) | (1u << 6) | (1u << 7) | (1u << 8), (1u << 3) | (1u << 4) | (1u << 6) | (1u << 7) | (1u << 8), false } };
        std::string res = "Verified vs reference: scalar";
        std::vector<uint64_t> base((size_t)wpr * h);
        std::vector<uint64_t> scr(LifeK::ScratchWords(wpr));
        for (int e = 0; e < 3; e++) {
            if (!avail_[e]) continue;
            bool ok = true;
            for (const T& r : rules) {
                FillSoup(base.data(), base.size(), 96, 777 + e);
                std::vector<uint64_t> a = base, b(base.size()), ref = base, rn;
                for (int g = 0; g < 6 && ok; g++) {
                    LifeK::Job j; j.cur = a.data(); j.next = b.data(); j.wpr = wpr; j.h = h; j.birth = r.b; j.survive = r.s; j.life = r.life;
                    StepFnFor(e)(j, 0, h / 3, scr.data()); StepFnFor(e)(j, h / 3, h, scr.data());
                    a.swap(b);
                    NaiveStep(ref, rn, wpr, h, r.b, r.s); ref.swap(rn);
                    ok = a == ref;
                }
                if (!ok) break;
            }
            if (!ok) { avail_[e] = false; res += std::string(" (") + kEngineNames[e] + " FAILED, disabled)"; }
            else if (e) res += std::string(", ") + kEngineNames[e];
        }
        return res;
    }
    void GpuSelfCheck()
    {
        const int wpr64 = 8, h = 64, wpr32 = 16;
        std::vector<uint64_t> base((size_t)wpr64 * h);
        FillSoup(base.data(), base.size(), 96, 4242);
        Demos::Buffer A, B;
        bool ok = A.Create(c_.dev, 4, wpr32 * h, base.data()) && B.Create(c_.dev, 4, wpr32 * h);
        if (ok) {
            struct R { uint32_t b, s, life; } rules[2] = { { 8, 12, 1 }, { (1u << 3) | (1u << 6), 12, 0 } };
            std::vector<uint64_t> scr(LifeK::ScratchWords(wpr64));
            for (auto& r : rules) {
                A.Release(); A.Create(c_.dev, 4, wpr32 * h, base.data());
                std::vector<uint64_t> ref = base, nx(base.size());
                P p = {}; p.wpr = wpr32; p.H = h; p.birth = r.b; p.survive = r.s; p.life = r.life;
                cb_.Update(c_.ctx, p);
                Demos::Buffer* src = &A; Demos::Buffer* dst = &B;
                for (int g = 0; g < 7; g++) {
                    Demos::Dispatch(c_.ctx, csStep_, { { src->srv }, { dst->uav }, { cb_.buf, eb_.buf } }, wpr32, h, 1, 64, 1, 1);
                    std::swap(src, dst);
                    LifeK::Job j; j.cur = ref.data(); j.next = nx.data(); j.wpr = wpr64; j.h = h; j.birth = r.b; j.survive = r.s; j.life = r.life != 0;
                    LifeK::StepScalar(j, 0, h, scr.data()); ref.swap(nx);
                }
                std::vector<uint64_t> got(base.size());
                if (!Readback(src->buf, (UINT)(got.size() * 8), got.data()) || got != ref) { ok = false; break; }
            }
        }
        A.Release(); B.Release();
        if (ok) checkText_ += ", GPU";
        else { checkText_ += " (GPU shader MISMATCH, disabled)"; avail_[kGpu] = false; if (wantEngine_ == kGpu) wantEngine_ = BestCpu(); }
    }

    // ------------------------------------------------------------------ benchmark
    struct Bench {
        bool active = false, done = false;
        int stage = 0, gensDone = 0, warm = 0;
        std::vector<int> order;
        std::vector<uint64_t> a, b;
        double ms = 0;
        double rate[4] = {};
    };
    static constexpr int kBenchGens = 40;
    void StartBench()
    {
        if (bench_.active) return;
        bench_ = Bench(); bench_.active = true;
        for (int e = 0; e < 4; e++) if (avail_[e]) bench_.order.push_back(e);
        bench_.stage = 0; bench_.gensDone = -1;
    }
    void RunBench()
    {
        Bench& b = bench_;
        if (b.stage >= (int)b.order.size()) {
            b.active = false; b.done = true;
            char path[MAX_PATH] = {};
            if (GetEnvironmentVariableA("SIMD_GPU_LOG", path, MAX_PATH)) {
                FILE* f = nullptr;
                if (!fopen_s(&f, path, "a") && f) {
                    std::fprintf(f, "life,bench,grid=%dx%d,threads=%d,eff_threads=%d,scalar=%.2f,avx2=%.2f,avx512=%.2f,gpu=%.2f\n",
                                 W_, H_, Threads(), EffectiveThreads(), b.rate[0], b.rate[1], b.rate[2], b.rate[3]);
                    std::fclose(f);
                }
            }
            return;
        }
        const int e = b.order[b.stage];
        const size_t words = (size_t)wpr64_ * H_;
        if (b.gensDone < 0) {   // set up this engine's run
            b.a.assign(words, 0); b.b.assign(words, 0);
            FillSoup(b.a.data(), words, (int)std::lround(density_ * 256.0f), 99);
            b.gensDone = 0; b.warm = 2; b.ms = 0;
        }
        if (e == kGpu) {
            Demos::Buffer A, B;
            if (!A.Create(c_.dev, 4, (UINT)((size_t)wpr32_ * H_), b.a.data()) || !B.Create(c_.dev, 4, (UINT)((size_t)wpr32_ * H_))) { A.Release(); B.Release(); b.stage++; b.gensDone = -1; return; }
            P p = BasePs(); cb_.Update(c_.ctx, p);
            Demos::Buffer* s = &A; Demos::Buffer* d = &B;
            for (int i = 0; i < 2; i++) { Demos::Dispatch(c_.ctx, csStep_, { { s->srv }, { d->uav }, { cb_.buf, eb_.buf } }, (UINT)wpr32_, (UINT)H_, 1, 64, 1, 1); std::swap(s, d); }
            WaitGpu();
            const double t0 = NowMs();
            for (int i = 0; i < kBenchGens; i++) { Demos::Dispatch(c_.ctx, csStep_, { { s->srv }, { d->uav }, { cb_.buf, eb_.buf } }, (UINT)wpr32_, (UINT)H_, 1, 64, 1, 1); std::swap(s, d); }
            WaitGpu();
            const double ms = NowMs() - t0;
            b.rate[kGpu] = (double)kBenchGens * W_ * H_ / (ms * 1e6);
            live_[kGpu] = b.rate[kGpu];
            A.Release(); B.Release();
            b.stage++; b.gensDone = -1;
            return;
        }
        const LifeK::StepFn fn = StepFnFor(e);
        const double frameStart = NowMs();
        while (b.warm > 0 && NowMs() - frameStart < 8) { RunCpuGen(fn, b.a.data(), b.b.data()); b.a.swap(b.b); b.warm--; }
        if (b.warm == 0 && b.gensDone < kBenchGens) {
            const double t0 = NowMs();
            while (b.gensDone < kBenchGens && NowMs() - frameStart < 8) {
                RunCpuGen(fn, b.a.data(), b.b.data());
                b.a.swap(b.b); b.gensDone++;
            }
            b.ms += NowMs() - t0;
        }
        if (b.gensDone >= kBenchGens || b.ms > 2500) {
            b.rate[e] = b.ms > 0 ? (double)std::max(b.gensDone, 1) * W_ * H_ / (b.ms * 1e6) : 0;
            live_[e] = b.rate[e];
            b.stage++; b.gensDone = -1;
        }
    }
    void WaitGpu()
    {
        D3D11_QUERY_DESC d = { D3D11_QUERY_EVENT, 0 };
        ID3D11Query* q = nullptr;
        if (FAILED(c_.dev->CreateQuery(&d, &q))) return;
        c_.ctx->End(q); c_.ctx->Flush();
        const double t0 = NowMs();
        while (c_.ctx->GetData(q, nullptr, 0, 0) == S_FALSE && NowMs() - t0 < 3000) _mm_pause();
        q->Release();
    }

    // ------------------------------------------------------------------ data
    struct ViewReq { bool valid = false; float cx = 0, cy = 0, rw = 1, rh = 1; };
    struct StampReq { std::string name; int x, y, rot; };

    Demos::Context c_;
    Demos::AsyncShaders shaders_;
    ID3D11ComputeShader *csStep_ = nullptr, *csEdit_ = nullptr, *csHeat_ = nullptr, *csReduce_ = nullptr, *csDisplay_ = nullptr;
    Demos::ConstBuf<P> cb_;
    struct EditBuf {
        ID3D11Buffer* buf = nullptr;
        bool Create(ID3D11Device* dev) { D3D11_BUFFER_DESC d = {}; d.ByteWidth = sizeof(EditCB); d.Usage = D3D11_USAGE_DYNAMIC; d.BindFlags = D3D11_BIND_CONSTANT_BUFFER; d.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE; return SUCCEEDED(dev->CreateBuffer(&d, nullptr, &buf)); }
        void UpdateRaw(ID3D11DeviceContext* ctx, const EditCB* v) { D3D11_MAPPED_SUBRESOURCE m; if (SUCCEEDED(ctx->Map(buf, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) { std::memcpy(m.pData, v, sizeof(EditCB)); ctx->Unmap(buf, 0); } }
        void Release() { Demos::SafeRelease(buf); }
    } eb_;
    Demos::GpuTimer timer_;
    Demos::Buffer bits_[2], heat_;
    Demos::Tex2D red_, out_, pal_;
    ID3D11Buffer* stage_[2] = {};
    bool stageValid_[2] = {}; int stageK_[2] = {}, stageY_[2] = {}, stageIdx_ = 0;
    std::vector<uint64_t> cpu_[2];
    std::vector<std::vector<uint64_t>> scratch_;
    int cur_ = 0, gcur_ = 0;
    bool onGpu_ = false, uploadDirty_ = true, heatDirty_ = true, gpuFailed_ = false, gpuChecked_ = false;
    bool avail_[4] = {};
    int engine_ = kAvx2, wantEngine_ = kAvx2;
    int sizeIdx_ = 1, customW_ = 0, allocW_ = 0, W_ = 4096, H_ = 2048, wpr64_ = 64, wpr32_ = 128, redN_ = 1;
    int rule_ = 0; uint32_t birth_ = 8, survive_ = 12, customB_ = 8, customS_ = 12; bool life_ = true;
    int seed_ = kGuns, seedCount_ = 0; float density_ = 0.32f;
    bool needSeed_ = true;
    uint64_t gen_ = 0;
    // motion
    float speed_ = 2.0f; double acc_ = 0; bool stepReq_ = false; int preRun_ = 0;
    float gensPerSec_ = 0; int gensWin_ = 0; float winT_ = 0; int gensSecAcc_ = 0;
    double live_[4] = {};
    double gpuMsPerGen_ = 0; int gpuGensInTimer_ = 0, lastGpuGens_ = 0;
    // look
    int palette_ = 0; bool reversed_ = false, palDirty_ = true;
    float aliveCol_[3] = { 0.30f, 0.86f, 1.0f };
    float glow_ = 1.0f, intensity_ = 1.0f, trail_ = 1.0f, renderScale_ = 1.0f;
    bool singleThread_ = false;
    bool gridLines_ = true, minimap_ = true, hood_ = false;
    Demos::Rect safe_{};
    // view
    float winW_ = 1920, winH_ = 1080;
    double cx_ = 2048, cy_ = 1024; float viewS_ = 0.5f, tgtS_ = 0.5f;
    double anc_[2] = {}; float ancPx_[2] = {};
    bool viewValid_ = false; ViewReq vr_;
    float reqZoom_ = 1, reqCx_ = 0, reqCy_ = 0; bool haveReqZoom_ = false, haveReqCenter_ = false;
    // drawing
    bool draw_ = false; int tool_ = 0, brush_ = 1, stampRot_ = 0;
    bool penDown_ = false; int penX_ = 0, penY_ = 0;
    float hv_[4] = {};
    std::vector<std::array<uint32_t, 4>> gpuEdits_;
    std::vector<std::array<int, 4>> penLines_;
    std::vector<StampReq> stamps_;
    // hood
    uint32_t hoodW_[3][3] = {}; int hoodK_ = 1, hoodY_ = 1; bool hoodValid_ = false;
    // misc
    Bench bench_; bool benchRequested_ = false;
    std::string checkText_;
    mutable std::string unitBuf_;
};

} // namespace

REGISTER_DEMO(5, "life", LifeDemo);
