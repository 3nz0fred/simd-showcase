// Living Patterns: GPU slime-mould agents (Physarum), multi-species slime, and Gray-Scott reaction-diffusion.
//  - Slime / Multi: millions of agents in a structured buffer sense a trail grid, steer, move and deposit
//    into it with InterlockedAdd (fixed point); a second pass diffuses + decays the trail and applies the brush.
//  - Reaction: Gray-Scott on a two-channel float grid, bump-lit like glossy wet paint.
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

// ------------------------------------------------------------------------------------------ HLSL
const char* kHlslA = R"HLSL(
cbuffer P : register(b0)
{
    float2 res; uint nAgents; uint frame;
    float sa; float sd; float turn; float speed;
    float swirl; float dep; float decay; float diff;
    uint nSpec; uint heading; uint initMode; uint mode;
    float jitter; float depBoost; float foodAmt; float time;
    float4 w0; float4 w1; float4 w2;
    float4 brushA; float4 brushB; float4 brushC;
    float exposure; float glow; float kick; float treble;
    float3 bg; float invert;
    float3 invMean; float bump;
    float spec; float lightAng; float rdF; float rdK;
    float rdDu; float rdDv; float rdDt; float grad;
    float4 specT;
    float aspect; uint seed; float p0; float p1;
};

struct Agent { float2 p; float a; uint s; };

RWStructuredBuffer<Agent> agents : register(u0);
RWStructuredBuffer<uint> depb : register(u1);
Texture2D<float4> trail : register(t0);
Texture2D<float4> palTex : register(t1);
SamplerState sClamp : register(s0);
SamplerState sWrap : register(s1);

uint hsh(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }
float rnd(inout uint s) { s = hsh(s); return (s & 0xffffffu) / 16777216.0; }
float hash21(float2 p) { return frac(sin(dot(p, float2(12.9898, 78.233))) * 43758.5453); }
float3 pal(float t) { return palTex.SampleLevel(sClamp, float2(saturate(t), 0.5), 0).rgb; }

[numthreads(256, 1, 1)]
void CSAgentInit(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= nAgents) return;
    uint s = hsh(id.x * 747796405u + seed * 2891336453u + 17u);
    float x = rnd(s), y = rnd(s), a = rnd(s) * 6.2831853;
    float2 p = float2(x, y) * res;
    if (initMode == 1) {            // galaxy disc, orbiting
        float th = rnd(s) * 6.2831853, rr = 0.05 + 0.34 * sqrt(rnd(s));
        p = float2(0.5 + rr * cos(th) / aspect, 0.5 + rr * sin(th)) * res;
        a = th + 1.5707963 + (rnd(s) - 0.5) * 0.6;
    } else if (initMode == 2) {     // ring facing inwards
        float th = rnd(s) * 6.2831853, rr = 0.30 + 0.03 * rnd(s);
        p = float2(0.5 + rr * cos(th) / aspect, 0.5 + rr * sin(th)) * res;
        a = th + 3.1415927 + (rnd(s) - 0.5) * 0.5;
    } else if (initMode == 3) {     // central blob
        float th = rnd(s) * 6.2831853, rr = 0.12 * sqrt(rnd(s));
        p = float2(0.5 + rr * cos(th) / aspect, 0.5 + rr * sin(th)) * res;
    }
    Agent g; g.p = p; g.a = a; g.s = (nSpec > 1) ? (id.x % nSpec) : 0;
    agents[id.x] = g;
}

float sense(float2 p, float a, float4 wv)
{
    float4 t = trail.SampleLevel(sWrap, (p + float2(cos(a), sin(a)) * sd) / res, 0);
    return dot(t.rgb, wv.xyz) - t.a * 40.0;
}

[numthreads(256, 1, 1)]
void CSAgent(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= nAgents) return;
    Agent g = agents[id.x];
    float2 p = g.p; float ang = g.a;
    uint h = hsh(id.x * 1973u + frame * 26699u + 1u);
    float r = (h & 0xffffu) / 65535.0;
    float r2 = (hsh(h) & 0xffffu) / 65535.0;
    float4 wv = (g.s == 0) ? w0 : ((g.s == 1) ? w1 : w2);
    float f = sense(p, ang, wv), fl = sense(p, ang + sa, wv), fr = sense(p, ang - sa, wv);
    if (f > fl && f > fr) { }
    else if (f < fl && f < fr) ang += ((r < 0.5) ? -1.0 : 1.0) * turn * (0.5 + 0.5 * r2);
    else if (fl > fr) ang += turn * (0.6 + 0.4 * r2);
    else if (fr > fl) ang -= turn * (0.6 + 0.4 * r2);
    ang += jitter * (r2 - 0.5) * 2.0;
    if (swirl > 0.0) {
        float2 c = (p / res - 0.5) * float2(aspect, 1.0);
        float tg = atan2(c.y, c.x) + 1.5707963;
        ang += swirl * sin(tg - ang);
    }
    float2 np = p + float2(cos(ang), sin(ang)) * speed;
    np -= floor(np / res) * res;
    if (trail.SampleLevel(sWrap, np / res, 0).a > 0.35) { np = p; ang = r * 6.2831853; }
    ang = ang - floor(ang / 6.2831853) * 6.2831853;
    g.p = np; g.a = ang;
    agents[id.x] = g;

    int2 ip = clamp(int2(np), int2(0, 0), int2(res) - 1);
    uint b = (uint(ip.y) * uint(res.x) + uint(ip.x)) * 4u;
    uint amt = (uint)(dep * depBoost * 256.0);
    if (mode == 1) {
        InterlockedAdd(depb[b + g.s], amt);
    } else {
        InterlockedAdd(depb[b], amt);
        if (heading != 0) {
            InterlockedAdd(depb[b + 1], (uint)(amt * (0.5 + 0.5 * cos(ang))));
            InterlockedAdd(depb[b + 2], (uint)(amt * (0.5 + 0.5 * sin(ang))));
        }
    }
}

RWTexture2D<float4> trailOut : register(u2);

[numthreads(8, 8, 1)]
void CSDiffuse(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    int2 sz = int2(res), ip = int2(id.xy);
    float4 c = trail.Load(int3(ip, 0));
    float3 s = 0;
    [unroll] for (int dy = -1; dy <= 1; dy++)
        [unroll] for (int dx = -1; dx <= 1; dx++)
            s += trail.Load(int3((ip + int2(dx, dy) + sz) % sz, 0)).rgb;
    s /= 9.0;
    uint b = (uint(ip.y) * uint(sz.x) + uint(ip.x)) * 4u;
    float3 d = float3(depb[b], depb[b + 1], depb[b + 2]) * (1.0 / 256.0);
    depb[b] = 0; depb[b + 1] = 0; depb[b + 2] = 0;
    float3 v = lerp(c.rgb, s, diff) * (1.0 - decay) + d;
    float a = c.a;
    if (brushB.w > 0.5) {
        float2 pc = float2(ip) + 0.5, A = brushA.xy, ab = brushA.zw - brushA.xy;
        float t = saturate(dot(pc - A, ab) / max(dot(ab, ab), 1e-4));
        float w = 1.0 - smoothstep(0.55, 1.0, length(pc - (A + ab * t)) / brushB.x);
        int tool = (int)brushB.y;
        if (tool == 0) v += brushC.xyz * foodAmt * w;
        else if (tool == 1) { if (w > 0.3) { a = 1.0; v = 0; } }
        else { v *= 1.0 - w; if (w > 0.3) a = 0.0; }
    }
    v *= (1.0 - a);
    trailOut[ip] = float4(max(v, 0.0), a);
}
)HLSL";

const char* kHlslB = R"HLSL(
RWTexture2D<float4> outImg : register(u3);

[numthreads(8, 8, 1)]
void CSSlimeDisp(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float2 uv = (float2(id.xy) + 0.5) / res, px = 1.0 / res;
    float4 t = trail.SampleLevel(sWrap, uv, 0);
    float3 bl = 0;
    [unroll] for (int i = 0; i < 8; i++) {
        float an = float(i) * 0.785398;
        float2 d = float2(cos(an), sin(an)) * px;
        bl += trail.SampleLevel(sWrap, uv + d * 4.0, 0).rgb + trail.SampleLevel(sWrap, uv + d * 11.0, 0).rgb * 0.8;
    }
    bl *= 1.0 / 14.4;
    float K = exposure * (1.0 + 0.35 * kick);
    float3 col = 0, bcol = 0;
    float xmax = 0;
    if (mode == 1) {
        for (uint s = 0; s < nSpec; s++) {
            float3 cs = pal(specT[s]);
            float x = 1.0 - exp(-t[s] * invMean[s] * K);
            float xb = 1.0 - exp(-bl[s] * invMean[s] * K * 0.9);
            col += cs * (x * 1.25) + float3(1.0, 0.97, 0.95) * pow(x, 4.0) * 0.30;
            bcol += cs * xb * xb * 0.9;
            xmax = max(xmax, x);
        }
    } else {
        float x = 1.0 - exp(-t.r * invMean.x * K);
        float xb = 1.0 - exp(-bl.r * invMean.x * K * 0.9);
        float3 base;
        if (heading != 0) {
            float r1 = max(t.r, 1e-4);
            float2 hv = float2(2.0 * t.g / r1 - 1.0, 2.0 * t.b / r1 - 1.0);
            base = pal(0.12 + 0.88 * (atan2(hv.y, hv.x) / 6.2831853 + 0.5));
            col = base * (pow(x, 0.85) * 1.5) + float3(1.0, 0.97, 0.95) * smoothstep(0.8, 1.0, x) * 0.3;
            bcol = base * xb * xb * 0.9;
        } else {
            base = pal(x);
            col = base * (pow(x, 0.7) * 1.35) + float3(1.0, 0.97, 0.95) * smoothstep(0.82, 1.0, x) * 0.35;
            bcol = pal(xb * 0.9) * xb * xb * 0.9;
        }
        xmax = x;
    }
    col += bcol * glow;
    col *= 1.0 + treble * 0.45 * (hash21(float2(id.xy) + frame * 0.37) - 0.35) * saturate(xmax * 2.0);
    float3 wallCol = pal(0.35) * 0.18 + 0.045;
    float edge = saturate(t.a - trail.SampleLevel(sWrap, uv + px * float2(2.0, 2.0), 0).a) * 1.5;
    col = lerp(col, wallCol + pal(0.8) * edge * 0.5, t.a);
    float2 q = uv - 0.5; col *= 1.0 - 0.55 * dot(q, q);
    col *= 1.0 + 0.3 * kick;
    col = col / (1.0 + 0.15 * col);
    col += bg;
    if (invert > 0.5) col = 1.0 - saturate(col);
    col += (hash21(float2(id.xy)) - 0.5) / 255.0;
    outImg[id.xy] = float4(max(col, 0.0), 1);
}
)HLSL";

const char* kHlslC = R"HLSL(
Texture2D<float2> rdSrc : register(t2);
RWTexture2D<float2> rdOut : register(u4);

[numthreads(8, 8, 1)]
void CSRdInit(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float u = 1, v = 0;
    uint2 cell = id.xy / 24u;
    uint s = hsh(cell.x * 92837111u ^ (cell.y * 689287499u) ^ (seed * 2654435761u));
    if (rnd(s) < 0.6) {
        float2 c = (float2(cell) + 0.2 + 0.6 * float2(rnd(s), rnd(s))) * 24.0;
        float r = 3.0 + rnd(s) * 5.0;
        if (length(float2(id.xy) + 0.5 - c) < r) { u = 0.5 + 0.05 * rnd(s); v = 1; }
    }
    rdOut[id.xy] = float2(u, v);
}

[numthreads(8, 8, 1)]
void CSRdStep(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    int2 sz = int2(res), ip = int2(id.xy);
#define T(dx, dy) rdSrc.Load(int3((ip + int2(dx, dy) + sz) % sz, 0))
    float2 c = T(0, 0);
    float2 lap = (T(1, 0) + T(-1, 0) + T(0, 1) + T(0, -1)) * 0.2 + (T(1, 1) + T(-1, 1) + T(1, -1) + T(-1, -1)) * 0.05 - c;
    float2 uv = (float2(ip) + 0.5) / res;
    float F = rdF + grad * (uv.x - 0.5) * 0.03, Kk = rdK + grad * (uv.y - 0.5) * 0.012;
    float r = c.x * c.y * c.y;
    float du = rdDu * lap.x - r + F * (1.0 - c.x);
    float dv = rdDv * lap.y + r - (F + Kk) * c.y;
    float2 n = clamp(c + rdDt * float2(du, dv), 0.0, 1.0);
    if (brushB.w > 0.5) {
        float2 pc = float2(ip) + 0.5, A = brushA.xy, ab = brushA.zw - brushA.xy;
        float t = saturate(dot(pc - A, ab) / max(dot(ab, ab), 1e-4));
        float w = 1.0 - smoothstep(0.55, 1.0, length(pc - (A + ab * t)) / brushB.x);
        float2 tgt = (brushB.y > 0.5) ? float2(1.0, 0.0) : float2(0.5, 1.0);
        n = lerp(n, tgt, w);
    }
    rdOut[id.xy] = n;
}

static int2 SZ;
float vAt(int2 i) { return rdSrc.Load(int3(((i % SZ) + SZ) % SZ, 0)).y; }
float hgt(float2 p)
{
    float2 q = p - 0.5; int2 i = (int2)floor(q); float2 f = frac(q);
    float a = vAt(i), b = vAt(i + int2(1, 0)), c = vAt(i + int2(0, 1)), d = vAt(i + int2(1, 1));
    return smoothstep(0.0, 0.4, lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y));
}

[numthreads(8, 8, 1)]
void CSRdDisp(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    SZ = int2(res);
    float2 p = float2(id.xy) + 0.5, uv = p / res;
    float h = hgt(p);
    float2 g = float2(hgt(p + float2(1, 0)) - hgt(p - float2(1, 0)), hgt(p + float2(0, 1)) - hgt(p - float2(0, 1))) * 0.5;
    float3 n = normalize(float3(-g * bump * (1.0 + 0.7 * kick), 1.0));
    float3 L = normalize(float3(cos(lightAng) * 0.62, -sin(lightAng) * 0.62, 0.7));
    float3 V = float3(0, 0, 1), Hv = normalize(L + V);
    float diffz = max(dot(n, L), 0.0);
    float sp = pow(max(dot(n, Hv), 0.0), 70.0), sp2 = pow(max(dot(n, Hv), 0.0), 12.0);
    float3 dark = bg * 0.6 + 0.012;
    float3 base = lerp(dark, pal(0.12 + 0.88 * h), smoothstep(0.0, 0.45, h));
    float edge = smoothstep(0.0, 0.22, length(g) * bump * 0.5);
    float3 rr = reflect(-V, n);
    float3 env = lerp(pal(0.12) * 0.5, pal(0.95), smoothstep(-0.5, 0.8, rr.y)) + pal(0.4) * pow(max(rr.x, 0.0), 2.0);
    float fres = pow(1.0 - max(n.z, 0.0), 1.5);
    float3 col = base * (0.28 + diffz);
    col += pal(0.3) * edge * 0.45;
    col += env * fres * 0.9;
    float shim = 1.0 + treble * 0.8 * hash21(float2(id.xy) * 0.37 + frame * 0.11);
    col += float3(1.0, 0.97, 1.0) * sp * 1.3 * spec * shim + pal(0.7) * sp2 * 0.12 * h * spec;
    float halo = 0;
    [unroll] for (int i = 0; i < 8; i++) {
        float an = float(i) * 0.785398;
        halo += hgt(p + float2(cos(an), sin(an)) * 7.0) + hgt(p + float2(cos(an), sin(an)) * 16.0) * 0.6;
    }
    col += pal(0.6) * (halo / 12.8) * glow * 0.35;
    col *= exposure;
    float2 q = uv - 0.5; col *= 1.0 - 0.5 * dot(q, q);
    col *= 1.0 + 0.3 * kick;
    col = col / (1.0 + 0.12 * col);
    if (invert > 0.5) col = 1.0 - saturate(col);
    col += (hash21(float2(id.xy)) - 0.5) / 255.0;
    outImg[id.xy] = float4(max(col, 0.0), 1);
}
)HLSL";

// ------------------------------------------------------------------------------------------ data
struct CB {
    float res[2]; uint32_t nAgents, frame;
    float sa, sd, turn, speed;
    float swirl, dep, decay, diff;
    uint32_t nSpec, heading, initMode, mode;
    float jitter, depBoost, foodAmt, time;
    float w[3][4];
    float brushA[4], brushB[4], brushC[4];
    float exposure, glow, kick, treble;
    float bg[3], invert;
    float invMean[3], bump;
    float spec, lightAng, rdF, rdK;
    float rdDu, rdDv, rdDt, grad;
    float specT[4];
    float aspect; uint32_t seed; float p0, p1;
};

struct SP {   // slime parameters
    const char* name;
    float sa, sd, turn, speed, dep, decay, diff, swirl;   // sa/turn in degrees
    int init;                                              // 0 random, 1 galaxy, 2 ring, 3 blob
    float K, glow;
    float inter, chase;                                    // multi-species: other-trail response, cyclic chase
};
const SP kSlimePresets[] = {
    { "Veins",    24, 13, 30, 1.0f, 1, .045f, .55f, 0,   0, .42f, 1.0f, 0, 0 },
    { "Networks", 40, 30, 28, 1.3f, 1, .060f, .50f, 0,   0, .40f, 1.0f, 0, 0 },
    { "Cells",   105, 12, 58, 1.0f, 1, .060f, .60f, 0,   0, .34f, 1.1f, 0, 0 },
    { "Galaxy",   22, 24, 26, 1.1f, 1, .040f, .50f, 0, 1, .36f, 1.3f, 0, 0 },
    { "Fibres",   12, 40,  9, 1.3f, 1, .030f, .45f, 0, 0, .34f, 1.1f, 0, 0 },
    { "Spores",   70,  9, 45, 0.9f, 1, .070f, .60f, 0,   0, .34f, 1.1f, 0, 0 },
};
const SP kMultiPresets[] = {
    { "Rivals",      30, 18, 30, 1.1f, 1, .050f, .50f, 0, 0, .28f, 1.0f, -0.8f, 0 },
    { "Chase",       28, 22, 28, 1.2f, 1, .055f, .50f, 0, 0, .28f, 1.0f, -0.2f, 0.9f },
    { "Symbiosis",   26, 16, 30, 1.0f, 1, .045f, .55f, 0, 0, .28f, 1.0f,  0.35f, 0 },
    { "Territories", 40, 25, 32, 1.1f, 1, .050f, .55f, 0, 0, .28f, 1.0f, -1.0f, 0 },
};
struct RP { const char* name; float f, k; };
const RP kRdPresets[] = {
    { "Coral", .0545f, .0620f }, { "Mitosis", .0367f, .0649f }, { "Fingerprints", .0290f, .0570f },
    { "Worms", .0780f, .0610f }, { "Solitons", .0300f, .0620f }, { "Holes", .0390f, .0580f },
    { "U-Skate", .0620f, .0609f }, { "Waves", .0140f, .0450f },
};
constexpr int kNSlime = (int)(sizeof kSlimePresets / sizeof *kSlimePresets);
constexpr int kNMulti = (int)(sizeof kMultiPresets / sizeof *kMultiPresets);
constexpr int kNRd = (int)(sizeof kRdPresets / sizeof *kRdPresets);

enum Mode { kSlime = 0, kReaction = 1, kMulti = 2 };

bool IEq(const std::string& a, const char* b)
{
    size_t n = std::strlen(b);
    if (a.size() != n) return false;
    for (size_t i = 0; i < n; i++) if (std::tolower((unsigned char)a[i]) != std::tolower((unsigned char)b[i])) return false;
    return true;
}

class LivingDemo : public Demos::Demo {
public:
    const Demos::Info& GetInfo() const override
    {
        static const Demos::Info i{ "living", "Living Patterns", "LP",
            "Millions of slime-mould agents carve glowing networks; or watch reaction-diffusion grow coral, fingerprints and cells. Paint to steer them.",
            Glass::kGreen };
        return i;
    }

    void Init(const Demos::Context& c) override
    {
        c_ = c;
        cb_.Create(c.dev);
        timer_.Create(c.dev);
        ApplySlimePreset(0, false);
        ApplyMultiPreset(0, false);
        ApplyRd(0);
        shaders_.Start(c.dev, std::string(kHlslA) + kHlslB + kHlslC, "living.hlsl",
            { { "CSAgentInit", &csInit_ }, { "CSAgent", &csAgent_ }, { "CSDiffuse", &csDiff_ }, { "CSSlimeDisp", &csSlimeDisp_ },
              { "CSRdInit", &csRdInit_ }, { "CSRdStep", &csRdStep_ }, { "CSRdDisp", &csRdDisp_ } });
    }
    void Shutdown() override
    {
        shaders_.Join();
        Demos::SafeRelease(csInit_); Demos::SafeRelease(csAgent_); Demos::SafeRelease(csDiff_); Demos::SafeRelease(csSlimeDisp_);
        Demos::SafeRelease(csRdInit_); Demos::SafeRelease(csRdStep_); Demos::SafeRelease(csRdDisp_);
        trail_.Release(); dep_.Release(); agents_.Release(); out_.Release(); rd_.Release(); pal_.Release();
        cb_.Release(); timer_.Release();
    }
    bool Ready() const override { return shaders_.Ready(); }
    const char* Status() const override
    {
        if (shaders_.Failed()) return "Shader compile failed";
        if (gpuFailed_) return "GPU resource creation failed";
        return "Compiling shaders...";
    }

    // ------------------------------------------------------------------------------ frame
    ID3D11ShaderResourceView* Frame(const Demos::FrameArgs& a) override
    {
        if (!Ready() || gpuFailed_) return nullptr;
        if (palDirty_) { Demos::PaletteTexture(c_.dev, c_.ctx, pal_, palette_, reversed_); palDirty_ = false; }

        // audio / synthetic beat
        float bass = 0, kickV = 0, treb = 0, slow = 0;
        if (audioOn_) {
            if (a.audio.live) { bass = a.audio.bass; kickV = a.audio.beat; treb = a.audio.treble; slow = a.audio.mid * 2 - 1; }
            else if (synth_) {
                const float p = (float)(a.time / 0.625), f = p - std::floor(p), q = p + 0.5f - std::floor(p + 0.5f);
                kickV = std::max(std::exp(-7 * f), 0.45f * std::exp(-10 * q));
                slow = std::sin((float)a.time * 0.9f);
                bass = 0.5f * kickV + 0.2f * (slow * 0.5f + 0.5f);
                treb = 0.5f + 0.5f * std::sin((float)a.time * 7.3f) * kickV;
            }
        }
        const float amt = audioOn_ ? audioAmt_ : 0.0f;
        kick_ = kickV * amt; bass_ = bass * amt; treb_ = treb * amt; slow_ = slow * amt;
        live_ = audioOn_ && a.audio.live;

        // painting
        Stroke stroke = ReadStroke(a);

        ID3D11ShaderResourceView* out = nullptr;
        timer_.Begin(c_.ctx);
        if (mode_ == kReaction) out = FrameRd(a, stroke);
        else out = FrameSlime(a, stroke);
        timer_.End(c_.ctx);
        return out;
    }

    // ------------------------------------------------------------------------------ UI
    void Ui(Demos::Pane pane) override
    {
        const bool rd = mode_ == kReaction;
        if (pane == Glass::kQuick) {
            static const char* kModes[] = { "Slime", "Reaction", "Multi" };
            int m = mode_;
            if (Glass::Segmented("mode", &m, kModes, 3, 0, "Slime: millions of Physarum agents. Reaction: Gray-Scott chemistry. Multi: 2-3 slime species that attract or repel each other's trails.")) SetMode(m);
            PresetGrid();
            static const char* gl3[] = { "Food", "Walls", "Erase" };
            static const char* tp3[] = { "Paint attractive trail: agents flock to it.", "Paint solid walls that agents bounce off.", "Erase trails and walls." };
            static const char* gl2[] = { "Seed", "Erase" };
            static const char* tp2[] = { "Drop reagent: patterns grow outward from your stroke.", "Wipe the reagent clean." };
            if (rd) { int t = std::min(tool_, 1); if (Demos::ToolPalette("tool", &t, gl2, tp2, 2, 2)) tool_ = t; if (tool_ > 1) tool_ = 0; }
            else { Demos::ToolPalette("tool", &tool_, gl3, tp3, 3, 3); }
            Glass::SliderFloat("Brush size", &brush_, 0.5f, 15.0f, "%.1f%%");
            Glass::Tip("Brush radius as a percentage of the screen height. Left-drag paints; hold Shift or use the right button to erase.");
            if (rd) {
                Glass::SliderInt("Speed", &rdSteps_, 60, 6000, "%d steps/s", true);
                Glass::Tip("Simulation steps per second (capped at 64 per frame). More steps grow the pattern faster and cost more GPU time.");
            } else {
                Glass::SliderInt("Speed", &steps_, 20, 900, "%d steps/s", true);
                Glass::Tip("Agent steps per second (capped at 16 per frame): faster evolution at the cost of GPU time.");
            }
            if (Demos::PalettePicker("pal", &palette_, &reversed_, "Colour ramp used for trails, species and the glossy surface.")) palDirty_ = true;
        } else if (pane == Glass::kMain) {
            if (mode_ == kMulti && Glass::Section("PAINT", true)) {
                {
                    static const char* sp[] = { "A", "B", "C" };
                    Glass::Segmented("paintsp", &paintSpecies_, sp, nSpec_, 0, "Which species the Food brush feeds.");
                    paintSpecies_ = std::min(paintSpecies_, nSpec_ - 1);
                }
            }
            if (!rd) {
                if (Glass::Section(mode_ == kMulti ? "MULTI-SPECIES" : "AGENTS", true)) {
                    SP& s = sp_[mode_ == kMulti ? 1 : 0];
                    if (mode_ == kMulti) {
                        if (Glass::SliderInt("Species", &nSpec_, 2, 3, "%d")) needReset_ = true;
                        Glass::Tip("How many competing species. Each has its own colour and trail.");
                        Glass::SliderFloat("Interaction", &s.inter, -1.0f, 1.0f, "%+.2f");
                        Glass::Tip("How a species reacts to the others' trails: negative repels (territories), positive attracts (symbiosis).");
                        Glass::SliderFloat("Chase", &s.chase, -1.0f, 1.0f, "%+.2f");
                        Glass::Tip("Cyclic predator/prey pull: A chases B chases C chases A. Negative reverses the cycle.");
                    }
                    Glass::SliderFloat("Sensor angle", &s.sa, 2.0f, 130.0f, "%.0f deg");
                    Glass::Tip("How far apart the left/right sensors look. Small angles give long veins, large angles give cells and foam.");
                    Glass::SliderFloat("Sensor distance", &s.sd, 2.0f, 60.0f, "%.0f px");
                    Glass::Tip("How far ahead agents sense the trail. Sets the scale of the pattern.");
                    Glass::SliderFloat("Turn speed", &s.turn, 2.0f, 90.0f, "%.0f deg");
                    Glass::Tip("How sharply agents steer toward stronger trail.");
                    Glass::SliderFloat("Move speed", &s.speed, 0.2f, 4.0f, "%.2f px");
                    Glass::Tip("Distance each agent moves per step.");
                    Glass::SliderInt("Agents", &agentsK_, 50, 6000, "%d k", true);
                    Glass::Tip("Number of agents, in thousands (up to 6 million). More agents fill the grid more densely; applied when you release the slider.");
                    if (Glass::More(4)) {
                        Glass::SliderFloat("Deposit", &s.dep, 0.1f, 4.0f, "%.2f");
                        Glass::Tip("How much trail each agent leaves per step. Stronger trails make tighter networks.");
                        Glass::SliderFloat("Decay", &s.decay, 0.005f, 0.2f, "%.3f");
                        Glass::Tip("Fraction of trail that evaporates each step: low = long memory, high = short-lived lines.");
                        Glass::SliderFloat("Diffusion", &s.diff, 0.0f, 1.0f, "%.2f");
                        Glass::Tip("How much trail spreads to neighbours each step: blurs and widens the lanes.");
                        Glass::SliderFloat("Swirl", &s.swirl, 0.0f, 0.2f, "%.3f");
                        Glass::Tip("Steers agents around the screen centre, as in the Galaxy preset.");
                    }
                }
            } else if (Glass::Section("CHEMISTRY", true)) {
                Glass::SliderFloat("Feed", &rf_, 0.01f, 0.1f, "%.4f");
                Glass::Tip("Rate at which fresh reagent U is added. Together with Kill it selects the pattern family.");
                Glass::SliderFloat("Kill", &rk_, 0.04f, 0.075f, "%.4f");
                Glass::Tip("Rate at which reagent V is removed.");
                if (Glass::More(4)) {
                    Glass::SliderFloat("Diffusion U", &rdu_, 0.2f, 1.0f, "%.2f");
                    Glass::Tip("How fast the feed chemical spreads. The ratio of U to V diffusion creates the patterns.");
                    Glass::SliderFloat("Diffusion V", &rdv_, 0.05f, 0.9f, "%.2f");
                    Glass::Tip("How fast the activator spreads. Keep it below U diffusion.");
                    Glass::SliderFloat("Time step", &rdt_, 0.2f, 1.0f, "%.2f");
                    Glass::Tip("Simulation step size. Lower is smoother but slower to evolve; above ~1 becomes unstable.");
                    Glass::SliderFloat("Gradient", &grad_, 0.0f, 1.0f, "%.2f");
                    Glass::Tip("Varies feed across the screen horizontally and kill vertically, so different pattern types blend into each other.");
                }
            }
            if (Glass::Section("AUDIO", true)) {
                Glass::ToggleRow("Audio reactive", &audioOn_, true, "Bass boosts deposit/feed, beats kick the parameters, treble adds shimmer.");
                Glass::SliderFloat("Amount", &audioAmt_, 0.0f, 2.0f, "%.2f", false, audioOn_);
                Glass::Tip("How strongly sound drives the simulation.");
                Glass::ToggleRow("Synthetic beat", &synth_, audioOn_, "Used when no audio is playing: a steady 96 bpm pulse.");
                if (audioOn_) Glass::Secondary(live_ ? "Listening to live audio" : (synth_ ? "No audio - synthetic beat" : "No audio"));
            }
        } else if (pane == Glass::kLook) {
            if (Glass::Section("LOOK", true)) {
                if (rd) {
                    Glass::SliderFloat("Intensity", &rdExp_, 0.3f, 2.5f, "%.2f");
                } else {
                    Glass::SliderFloat("Intensity", &K_, 0.08f, 1.5f, "%.2f");
                }
                Glass::Tip("Exposure: how quickly trails (or the lit surface) saturate toward white.");
                Glass::SliderFloat("Glow", &glow_, 0.0f, 3.0f, "%.2f");
                Glass::Tip("Bloom amount: soft light around bright trails.");
                Demos::ColorRow("Background", bg_, "Colour of empty space.");
                Glass::ToggleRow("Invert", &invert_, true, "Flip to a light-on-white print look.");
                if (mode_ == kSlime) { Glass::ToggleRow("Colour by heading", &heading_, true, "Tint trails by the direction agents travel."); }
                if (rd && Glass::More(3)) {
                    Glass::SliderFloat("Bump", &bump_, 0.2f, 6.0f, "%.2f");
                    Glass::Tip("How strongly the surface is embossed.");
                    Glass::SliderFloat("Specular", &spec_, 0.0f, 2.5f, "%.2f");
                    Glass::Tip("Strength of the glossy highlights.");
                    Glass::SliderFloat("Light angle", &lightAng_, 0.0f, 6.283f, "%.2f rad");
                    Glass::Tip("Direction the light comes from.");
                }
            }
        } else if (pane == Glass::kEngine) {
            if (Glass::Section("QUALITY", true)) {
                if (rd) {
                    Glass::SliderFloat("Resolution", &rdRes_, 0.2f, 1.0f, "%.2fx");
                    Glass::Tip("Grid size relative to the window. Higher shows finer detail but changes the pattern scale. Applied when released.");
                } else {
                    Glass::SliderFloat("Grid resolution", &gridRes_, 0.25f, 1.0f, "%.2fx");
                    Glass::Tip("Trail grid size relative to the window. Applied when released; changes the pattern scale.");
                }
            }
        }
    }

    void Settings(Demos::SettingsIO& io) override
    {
        io.Int("mode", mode_); io.Int("preset_s", preset_[0]); io.Int("preset_r", preset_[1]); io.Int("preset_m", preset_[2]);
        io.Int("agentsk", agentsK_); io.Float("gridres", gridRes_); io.Int("steps", steps_); io.Int("species", nSpec_);
        io.Bool("heading", heading_);
        SaveSP(io, "s_", sp_[0]); SaveSP(io, "m_", sp_[1]);
        io.Float("rf", rf_); io.Float("rk", rk_); io.Float("rdu", rdu_); io.Float("rdv", rdv_); io.Float("rdt", rdt_);
        io.Float("grad", grad_); io.Int("rdsteps", rdSteps_); io.Float("rdres", rdRes_);
        io.Int("palette", palette_); io.Bool("reversed", reversed_);
        io.Float("k", K_); io.Float("rdexp", rdExp_); io.Float("glow", glow_); io.Color("bg", bg_); io.Bool("invert", invert_);
        io.Float("bump", bump_); io.Float("spec", spec_); io.Float("light", lightAng_);
        io.Int("tool", tool_); io.Float("brush", brush_);
        io.Bool("audio", audioOn_); io.Float("audioamt", audioAmt_); io.Bool("synth", synth_);
        if (io.Loading()) {
            mode_ = std::clamp(mode_, 0, 2);
            preset_[0] = std::clamp(preset_[0], 0, kNSlime - 1); preset_[1] = std::clamp(preset_[1], 0, kNRd - 1); preset_[2] = std::clamp(preset_[2], 0, kNMulti - 1);
            agentsK_ = std::clamp(agentsK_, 50, 6000); steps_ = std::clamp(steps_, 20, 900); nSpec_ = std::clamp(nSpec_, 2, 3);
            gridRes_ = std::clamp(gridRes_, 0.25f, 1.0f); rdRes_ = std::clamp(rdRes_, 0.2f, 1.0f); rdSteps_ = std::clamp(rdSteps_, 60, 6000);
            palette_ = std::clamp(palette_, 0, Demos::kPaletteCount - 1); tool_ = std::clamp(tool_, 0, 2);
            palDirty_ = true; needReset_ = true;
        }
    }

    void GetStats(Demos::Stats& s) const override
    {
        const double ms = timer_.Ms();
        char b[48];
        std::snprintf(b, sizeof b, "%.2f", ms); s.cards[0] = { "GPU TIME", b, "ms", "GPU time for the whole frame." };
        if (mode_ == kReaction) {
            std::snprintf(b, sizeof b, "%.2f", (double)rd_.W() * rd_.H() / 1e6);
            s.cards[1] = { "CELLS", b, "M", "Reaction-diffusion grid cells." };
        } else {
            std::snprintf(b, sizeof b, "%.2f", (double)agents_.count / 1e6);
            s.cards[1] = { "AGENTS", b, "M", "Slime agents simulated on the GPU." };
        }
        std::snprintf(b, sizeof b, "%.0f", stepsPerSec_); s.cards[2] = { "STEPS/S", b, "", "Simulation steps per second." };
        const int gw = mode_ == kReaction ? rd_.W() : trail_.W(), gh = mode_ == kReaction ? rd_.H() : trail_.H();
        s.cards[3] = { "GRID", std::to_string(gw) + "x" + std::to_string(gh), "", "Simulation grid size." };
        s.history = (float)ms;
        static const char* nm[] = { "Slime", "Reaction", "Multi-species slime" };
        s.capsule = std::string(nm[mode_]) + "  -  " + (mode_ == kReaction ? kRdPresets[preset_[1]].name : mode_ == kMulti ? kMultiPresets[preset_[2]].name : kSlimePresets[preset_[0]].name);
        s.subtitle = std::string("Living Patterns  \xC2\xB7  D3D11 compute");
    }

    void Reset() override { needReset_ = true; }

    void Arg(const std::string& kv) override
    {
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) return;
        const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
        auto eqv = [&](const char* s) { return IEq(k, s); };
        if (eqv("mode")) {
            if (IEq(v, "slime")) SetMode(kSlime); else if (IEq(v, "reaction") || IEq(v, "rd")) SetMode(kReaction); else if (IEq(v, "multi")) SetMode(kMulti);
        } else if (eqv("preset")) {
            const int n = Mode2Count();
            for (int i = 0; i < n; i++) if (IEq(v, PresetName(i))) { SelectPreset(i); break; }
        } else if (eqv("agents")) {
            double x = std::atof(v.c_str());
            if (x > 100000) x /= 1000.0;   // accept a raw count or thousands
            agentsK_ = std::clamp((int)x, 50, 6000);
        } else if (eqv("pulse")) {
            audioOn_ = std::atoi(v.c_str()) != 0; synth_ = true;
        } else if (eqv("palette")) { palette_ = std::clamp(std::atoi(v.c_str()), 0, Demos::kPaletteCount - 1); palDirty_ = true; }
        else if (eqv("species")) { nSpec_ = std::clamp(std::atoi(v.c_str()), 2, 3); needReset_ = true; }
        else if (eqv("heading")) heading_ = std::atoi(v.c_str()) != 0;
        else if (eqv("invert")) invert_ = std::atoi(v.c_str()) != 0;
        else if (eqv("tool")) {
            if (IEq(v, "food") || IEq(v, "seed")) tool_ = 0; else if (IEq(v, "wall") || IEq(v, "walls")) tool_ = 1; else if (IEq(v, "erase")) tool_ = (mode_ == kReaction ? 1 : 2);
        } else if (eqv("steps")) { rdSteps_ = std::clamp(std::atoi(v.c_str()), 60, 6000); steps_ = std::clamp(std::atoi(v.c_str()), 20, 900); }
        else if (eqv("paint")) {
            float q[4] = {}; const char* p = v.c_str(); int n = 0;
            for (; n < 4 && *p; n++) { char* e = nullptr; q[n] = std::strtof(p, &e); if (e == p) break; p = (*e == ',') ? e + 1 : e; }
            // strokes can be queued: several paint= args are replayed one after another
            if (n == 4) strokes_.push_back({ { q[0], q[1], q[2], q[3] }, tool_, 40 });
        } else if (eqv("brush")) brush_ = std::clamp((float)std::atof(v.c_str()), 0.5f, 15.0f);
    }

private:
    struct Stroke { bool active = false; float a[4] = {}; int tool = 0; };
    struct ArgStroke { float a[4]; int tool; int frames; };

    // ------------------------------------------------------------------ state helpers
    int Mode2Count() const { return mode_ == kReaction ? kNRd : mode_ == kMulti ? kNMulti : kNSlime; }
    const char* PresetName(int i) const { return mode_ == kReaction ? kRdPresets[i].name : mode_ == kMulti ? kMultiPresets[i].name : kSlimePresets[i].name; }
    int PresetSlot() const { return mode_ == kSlime ? 0 : mode_ == kReaction ? 1 : 2; }

    void SetMode(int m)
    {
        if (m == mode_) return;
        mode_ = m;
        if (mode_ == kReaction && tool_ > 1) tool_ = 0;
        if (mode_ != kReaction && sp_[mode_ == kMulti ? 1 : 0].dep <= 0) ApplyPresetIdx();
        needReset_ = true; lastW_ = -1;
    }
    void SelectPreset(int i)
    {
        preset_[PresetSlot()] = i;
        ApplyPresetIdx();
        needReset_ = true;
    }
    void ApplyPresetIdx()
    {
        if (mode_ == kReaction) ApplyRd(preset_[1]);
        else if (mode_ == kMulti) ApplyMultiPreset(preset_[2], true);
        else ApplySlimePreset(preset_[0], true);
    }
    void ApplySlimePreset(int i, bool globals)
    {
        const SP& p = kSlimePresets[i]; sp_[0] = p;
        if (globals) { K_ = p.K; glow_ = p.glow; }
    }
    void ApplyMultiPreset(int i, bool globals)
    {
        const SP& p = kMultiPresets[i]; sp_[1] = p;
        if (globals) { K_ = p.K; glow_ = p.glow; }
    }
    void ApplyRd(int i) { rf_ = kRdPresets[i].f; rk_ = kRdPresets[i].k; rdu_ = 1.0f; rdv_ = 0.5f; rdt_ = 1.0f; grad_ = 0.0f; }

    static void SaveSP(Demos::SettingsIO& io, const char* pre, SP& s)
    {
        auto key = [&](const char* n) { static char buf[4][32]; static int i = 0; char* b = buf[i++ & 3]; std::snprintf(b, 32, "%s%s", pre, n); return (const char*)b; };
        io.Float(key("sa"), s.sa); io.Float(key("sd"), s.sd); io.Float(key("turn"), s.turn); io.Float(key("speed"), s.speed);
        io.Float(key("dep"), s.dep); io.Float(key("decay"), s.decay); io.Float(key("diff"), s.diff); io.Float(key("swirl"), s.swirl);
        io.Int(key("init"), s.init); io.Float(key("inter"), s.inter); io.Float(key("chase"), s.chase);
    }

    void PresetGrid()
    {
        const int n = Mode2Count(), per = 3;
        const float gap = ImGui::GetStyle().ItemSpacing.x;
        const float w = (ImGui::GetContentRegionAvail().x - gap * (per - 1)) / per;
        for (int i = 0; i < n; i++) {
            if (i % per) ImGui::SameLine();
            ImGui::PushID(i);
            if (Glass::Button(PresetName(i), preset_[PresetSlot()] == i, w)) SelectPreset(i);
            ImGui::PopID();
            Glass::Tip(mode_ == kReaction ? "Feed/kill preset for a distinct Gray-Scott pattern family. Tweak Feed and Kill afterwards."
                                           : "Parameter preset (sensor, turning, decay) with a matching start layout. Everything stays tweakable below.");
        }
    }

    Stroke ReadStroke(const Demos::FrameArgs& a)
    {
        Stroke s;
        const Demos::Input& in = a.input;
        if (in.hover && (in.down[0] || in.down[1])) {
            const float u = in.u, v = in.v;
            const float pu = penDown_ ? lastU_ : u, pv = penDown_ ? lastV_ : v;
            s.active = true; s.a[0] = pu; s.a[1] = pv; s.a[2] = u; s.a[3] = v;
            s.tool = (in.shift || in.down[1]) ? EraseTool() : tool_;
            lastU_ = u; lastV_ = v; penDown_ = true;
        } else penDown_ = false;
        if (!s.active && !strokes_.empty() && Ready()) {
            ArgStroke& as = strokes_.front();
            s.active = true; std::memcpy(s.a, as.a, sizeof s.a); s.tool = as.tool;
            if (!a.paused && --as.frames <= 0) strokes_.erase(strokes_.begin());
        }
        return s;
    }
    void Merge(const Stroke& s)
    {
        if (!s.active) return;
        if (!pend_.active) pend_ = s; else { pend_.a[2] = s.a[2]; pend_.a[3] = s.a[3]; pend_.tool = s.tool; }
    }
    int EraseTool() const { return mode_ == kReaction ? 1 : 2; }

    void FillCommon(CB& cb, int W, int H) const
    {
        std::memset(&cb, 0, sizeof cb);
        cb.res[0] = (float)W; cb.res[1] = (float)H; cb.aspect = (float)W / (float)H; cb.seed = seed_;
        cb.kick = kick_; cb.treble = treb_; cb.glow = glow_; cb.time = t_;
        std::memcpy(cb.bg, bg_, sizeof cb.bg); cb.invert = invert_ ? 1.0f : 0.0f;
        cb.frame = frame_;
    }
    void SetBrush(CB& cb, const Stroke& st, int W, int H, float tool, float foodMask[3]) const
    {
        if (!st.active) return;
        cb.brushA[0] = st.a[0] * W; cb.brushA[1] = st.a[1] * H; cb.brushA[2] = st.a[2] * W; cb.brushA[3] = st.a[3] * H;
        cb.brushB[0] = std::max(2.0f, brush_ * 0.01f * H); cb.brushB[1] = tool; cb.brushB[3] = 1.0f;
        if (foodMask) std::memcpy(cb.brushC, foodMask, 3 * sizeof(float));
    }

    // ------------------------------------------------------------------ slime
    bool AllocSlime(int W, int H, int nAgents)
    {
        agents_.Release(); dep_.Release(); trail_.Release(); out_.Release();
        const bool ok = trail_.Create(c_.dev, W, H, DXGI_FORMAT_R16G16B16A16_FLOAT)
            && dep_.Create(c_.dev, 4, (UINT)W * H * 4)
            && agents_.Create(c_.dev, 16, (UINT)nAgents)
            && out_.Create(c_.dev, W, H, DXGI_FORMAT_R16G16B16A16_FLOAT);
        if (!ok) { trail_.Release(); dep_.Release(); agents_.Release(); out_.Release(); gpuFailed_ = true; return false; }
        const UINT z[4] = {};
        c_.ctx->ClearUnorderedAccessViewUint(dep_.uav, z);
        return true;
    }

    void SlimeCB(CB& cb, int W, int H, float stepsPerFrame) const
    {
        FillCommon(cb, W, H);
        const SP& s = sp_[mode_ == kMulti ? 1 : 0];
        const float sc = std::clamp(H / 700.0f, 0.6f, 1.6f);
        cb.nAgents = agents_.count; cb.mode = mode_ == kMulti ? 1u : 0u;
        cb.nSpec = mode_ == kMulti ? (uint32_t)nSpec_ : 1u; cb.heading = (mode_ == kSlime && heading_) ? 1u : 0u;
        const float deg = 3.14159265f / 180.0f;
        cb.sa = s.sa * deg;
        cb.sd = s.sd * sc * (1.0f + 0.22f * slow_ + 0.25f * kick_);
        cb.turn = s.turn * deg * (1.0f + 0.3f * kick_);
        cb.speed = s.speed * sc; cb.swirl = s.swirl; cb.dep = s.dep; cb.decay = s.decay; cb.diff = s.diff;
        cb.depBoost = 1.0f + 1.2f * kick_ + 0.8f * bass_;
        cb.jitter = 0.25f * treb_;
        cb.initMode = (uint32_t)s.init;
        // interaction matrix rows: response of species i to the trail of species j
        float w[3][3] = {};
        const int n = nSpec_;
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) w[i][j] = (i == j) ? 1.0f : (mode_ == kMulti ? s.inter : 0.0f);
        if (mode_ == kMulti) for (int i = 0; i < n; i++) { w[i][(i + 1) % n] += s.chase; w[(i + 1) % n][i] -= s.chase; }
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) cb.w[i][j] = (j < n || mode_ != kMulti) ? w[i][j] : 0.0f;
        const float perSpecies = mode_ == kMulti ? (float)agents_.count / n : (float)agents_.count;
        const float mean = perSpecies * s.dep / ((float)W * H * s.decay);
        for (int i = 0; i < 3; i++) cb.invMean[i] = 1.0f / std::max(mean, 1e-6f);
        cb.exposure = K_;
        cb.foodAmt = 2.5f * mean / std::max(1.0f, stepsPerFrame);
        const float t[3][4] = { { .30f, .95f, 0, 0 }, { .28f, .62f, .95f, 0 }, { 0, 0, 0, 0 } };
        std::memcpy(cb.specT, t[n == 2 ? 0 : 1], sizeof cb.specT);
    }

    void InitAgents(int W, int H)
    {
        CB cb; SlimeCB(cb, W, H, 1);
        cb.seed = ++seed_;
        cb_.Update(c_.ctx, cb);
        Demos::Dispatch(c_.ctx, csInit_, { {}, { agents_.uav }, { cb_.buf }, {} }, agents_.count, 1, 1, 256, 1, 1);
    }

    void SlimeStep(int W, int H, const Stroke& st, float stepsPerFrame, bool allowBrush)
    {
        CB cb; SlimeCB(cb, W, H, stepsPerFrame);
        cb.frame = frame_++;
        if (allowBrush) {
            float mask[3] = { 1, 0.5f, 0.5f };
            if (mode_ == kMulti) { mask[0] = mask[1] = mask[2] = 0; mask[std::min(paintSpecies_, 2)] = 1; }
            SetBrush(cb, st, W, H, (float)st.tool, mask);
        }
        cb_.Update(c_.ctx, cb);
        ID3D11SamplerState* sc = Demos::LinearClamp(c_.dev); ID3D11SamplerState* sw = Demos::LinearWrap(c_.dev);
        // agents: UAV0 agents, UAV1 deposit
        Demos::Dispatch(c_.ctx, csAgent_, { { trail_.Src().srv }, { agents_.uav, dep_.uav }, { cb_.buf }, { sc, sw } }, agents_.count, 1, 1, 256, 1, 1);
        // diffuse: reads trail src, writes dst (UAV slot 2), clears deposit (UAV1)
        {
            ID3D11UnorderedAccessView* uavs[3] = { nullptr, dep_.uav, trail_.Dst().uav };
            ID3D11ShaderResourceView* srvs[1] = { trail_.Src().srv };
            c_.ctx->CSSetShader(csDiff_, nullptr, 0);
            c_.ctx->CSSetConstantBuffers(0, 1, &cb_.buf);
            c_.ctx->CSSetShaderResources(0, 1, srvs);
            c_.ctx->CSSetUnorderedAccessViews(0, 3, uavs, nullptr);
            c_.ctx->Dispatch((UINT)(W + 7) / 8, (UINT)(H + 7) / 8, 1);
            ID3D11UnorderedAccessView* nu[3] = {}; ID3D11ShaderResourceView* ns[1] = {};
            c_.ctx->CSSetUnorderedAccessViews(0, 3, nu, nullptr);
            c_.ctx->CSSetShaderResources(0, 1, ns);
        }
        trail_.Swap();
    }

    ID3D11ShaderResourceView* FrameSlime(const Demos::FrameArgs& a, const Stroke& stroke)
    {
        const int W = std::clamp((int)(a.width * gridRes_), 128, 3840), H = std::clamp((int)(a.height * gridRes_), 96, 2160);
        const int N = agentsK_ * 1000;
        const bool held = ImGui::IsMouseDown(0);
        const bool wantAlloc = !agents_.buf || W != trail_.W() || H != trail_.H() || (N != (int)agents_.count && !held);
        if (wantAlloc) {
            if (!AllocSlime(W, H, N)) return nullptr;
            needReset_ = true;
        }
        if (needReset_) {
            const UINT z[4] = {};
            c_.ctx->ClearUnorderedAccessViewUint(dep_.uav, z);
            trail_.Src().Clear(c_.ctx); trail_.Dst().Clear(c_.ctx);
            InitAgents(W, H);
            for (int i = 0; i < 50; i++) SlimeStep(W, H, Stroke(), 1, false);
            needReset_ = false;
        }
        int steps = 0;
        if (!a.paused) {
            t_ += a.dt;
            accS_ = std::min(accS_ + a.dt * steps_, 16.0f); const int ns = (int)accS_; accS_ -= ns; Merge(stroke);
            for (int i = 0; i < ns; i++) { SlimeStep(W, H, pend_, 1, true); pend_.active = false; steps++; }
            if (a.dt > 0) { const float sps = steps / a.dt; stepsPerSec_ += (sps - stepsPerSec_) * 0.1f; }
        } else if (stroke.active) { SlimeStep(W, H, stroke, 1, true); }
        // display
        CB cb; SlimeCB(cb, W, H, 1);
        cb.frame = frame_;
        cb_.Update(c_.ctx, cb);
        Demos::Dispatch(c_.ctx, csSlimeDisp_, { { trail_.Src().srv, pal_.srv }, { nullptr, nullptr, nullptr, out_.uav }, { cb_.buf }, { Demos::LinearClamp(c_.dev), Demos::LinearWrap(c_.dev) } }, W, H);
        return out_.srv;
    }

    // ------------------------------------------------------------------ reaction-diffusion
    void RdStep(int W, int H, const Stroke& st, bool allowBrush)
    {
        CB cb; FillCommon(cb, W, H);
        cb.frame = frame_++;
        cb.rdF = rf_ + 0.0016f * kick_ + 0.0012f * bass_ + 0.0005f * slow_;
        cb.rdK = rk_; cb.rdDu = rdu_; cb.rdDv = rdv_; cb.rdDt = rdt_; cb.grad = grad_;
        if (allowBrush) SetBrush(cb, st, W, H, (float)st.tool, nullptr);
        cb_.Update(c_.ctx, cb);
        ID3D11ShaderResourceView* srvs[3] = { nullptr, nullptr, rd_.Src().srv };
        ID3D11UnorderedAccessView* uavs[5] = { nullptr, nullptr, nullptr, nullptr, rd_.Dst().uav };
        c_.ctx->CSSetShader(csRdStep_, nullptr, 0);
        c_.ctx->CSSetConstantBuffers(0, 1, &cb_.buf);
        c_.ctx->CSSetShaderResources(0, 3, srvs);
        c_.ctx->CSSetUnorderedAccessViews(0, 5, uavs, nullptr);
        c_.ctx->Dispatch((UINT)(W + 7) / 8, (UINT)(H + 7) / 8, 1);
        ID3D11UnorderedAccessView* nu[5] = {}; ID3D11ShaderResourceView* ns[3] = {};
        c_.ctx->CSSetUnorderedAccessViews(0, 5, nu, nullptr);
        c_.ctx->CSSetShaderResources(0, 3, ns);
        rd_.Swap();
    }

    ID3D11ShaderResourceView* FrameRd(const Demos::FrameArgs& a, const Stroke& stroke)
    {
        const int W = std::clamp((int)(a.width * rdRes_), 128, 2560), H = std::clamp((int)(a.height * rdRes_), 96, 1440);
        const bool held = ImGui::IsMouseDown(0);
        bool alloc = !rd_.t[0].tex || (!held && (W != rd_.W() || H != rd_.H()));
        if (alloc) {
            rd_.Release(); out_.Release(); trail_.Release();
            if (!rd_.Create(c_.dev, W, H, DXGI_FORMAT_R32G32_FLOAT) || !out_.Create(c_.dev, W, H, DXGI_FORMAT_R16G16B16A16_FLOAT)) { gpuFailed_ = true; rd_.Release(); out_.Release(); return nullptr; }
            needReset_ = true;
        }
        const int gw = rd_.W(), gh = rd_.H();
        if (needReset_) {
            CB cb; FillCommon(cb, gw, gh); cb.seed = ++seed_; cb_.Update(c_.ctx, cb);
            ID3D11UnorderedAccessView* uavs[5] = { nullptr, nullptr, nullptr, nullptr, rd_.Src().uav };
            c_.ctx->CSSetShader(csRdInit_, nullptr, 0);
            c_.ctx->CSSetConstantBuffers(0, 1, &cb_.buf);
            c_.ctx->CSSetUnorderedAccessViews(0, 5, uavs, nullptr);
            c_.ctx->Dispatch((UINT)(gw + 7) / 8, (UINT)(gh + 7) / 8, 1);
            ID3D11UnorderedAccessView* nu[5] = {}; c_.ctx->CSSetUnorderedAccessViews(0, 5, nu, nullptr);
            for (int i = 0; i < 250; i++) RdStep(gw, gh, Stroke(), false);
            needReset_ = false;
        }
        int steps = 0;
        if (!a.paused) {
            t_ += a.dt;
            accR_ = std::min(accR_ + a.dt * rdSteps_, 64.0f); const int nr = (int)accR_; accR_ -= nr; Merge(stroke);
            for (int i = 0; i < nr; i++) { RdStep(gw, gh, pend_, true); pend_.active = false; steps++; }
            if (a.dt > 0) { const float sps = steps / a.dt; stepsPerSec_ += (sps - stepsPerSec_) * 0.1f; }
        } else if (stroke.active) { RdStep(gw, gh, stroke, true); }
        CB cb; FillCommon(cb, gw, gh);
        cb.exposure = rdExp_; cb.bump = bump_; cb.spec = spec_ * (1.0f + 0.0f); cb.lightAng = lightAng_;
        cb.glow = glow_;
        cb_.Update(c_.ctx, cb);
        ID3D11SamplerState* sc = Demos::LinearClamp(c_.dev);
        ID3D11ShaderResourceView* srvs[3] = { nullptr, pal_.srv, rd_.Src().srv };
        ID3D11UnorderedAccessView* uavs[5] = { nullptr, nullptr, nullptr, out_.uav, nullptr };
        c_.ctx->CSSetShader(csRdDisp_, nullptr, 0);
        c_.ctx->CSSetConstantBuffers(0, 1, &cb_.buf);
        c_.ctx->CSSetSamplers(0, 1, &sc);
        c_.ctx->CSSetShaderResources(0, 3, srvs);
        c_.ctx->CSSetUnorderedAccessViews(0, 5, uavs, nullptr);
        c_.ctx->Dispatch((UINT)(gw + 7) / 8, (UINT)(gh + 7) / 8, 1);
        ID3D11UnorderedAccessView* nu[5] = {}; ID3D11ShaderResourceView* ns[3] = {};
        c_.ctx->CSSetUnorderedAccessViews(0, 5, nu, nullptr);
        c_.ctx->CSSetShaderResources(0, 3, ns);
        return out_.srv;
    }

    // ------------------------------------------------------------------ members
    Demos::Context c_;
    Demos::AsyncShaders shaders_;
    ID3D11ComputeShader *csInit_ = nullptr, *csAgent_ = nullptr, *csDiff_ = nullptr, *csSlimeDisp_ = nullptr;
    ID3D11ComputeShader *csRdInit_ = nullptr, *csRdStep_ = nullptr, *csRdDisp_ = nullptr;
    Demos::PingPong trail_, rd_;
    Demos::Buffer agents_, dep_;
    Demos::Tex2D out_, pal_;
    Demos::ConstBuf<CB> cb_;
    Demos::GpuTimer timer_;

    int mode_ = kSlime;
    int preset_[3] = { 0, 0, 0 };
    SP sp_[2] = {};
    int agentsK_ = 1000, steps_ = 180, nSpec_ = 3;
    float gridRes_ = 0.8f;
    bool heading_ = false;
    float rf_ = .0545f, rk_ = .062f, rdu_ = 1.0f, rdv_ = 0.5f, rdt_ = 1.0f, grad_ = 0;
    int rdSteps_ = 900; float rdRes_ = 0.5f; float accS_ = 0, accR_ = 0;
    int palette_ = 0; bool reversed_ = false, palDirty_ = true;
    float K_ = 0.42f, rdExp_ = 1.0f, glow_ = 1.0f;
    float bg_[3] = { 0.02f, 0.025f, 0.06f };
    bool invert_ = false;
    float bump_ = 2.6f, spec_ = 1.0f, lightAng_ = 2.3f;
    int tool_ = 0, paintSpecies_ = 0; float brush_ = 4.0f;
    bool audioOn_ = false, synth_ = true; float audioAmt_ = 1.0f;

    bool needReset_ = true, gpuFailed_ = false, live_ = false;
    int lastW_ = -1;
    uint32_t frame_ = 0, seed_ = 1;
    float t_ = 0, stepsPerSec_ = 0;
    float kick_ = 0, bass_ = 0, treb_ = 0, slow_ = 0;
    bool penDown_ = false; float lastU_ = 0, lastV_ = 0;
    std::vector<ArgStroke> strokes_;
    Stroke pend_;
};

} // namespace

REGISTER_DEMO(3, "living", LivingDemo);
