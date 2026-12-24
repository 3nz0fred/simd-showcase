// Galaxy Collider: GPU all-pairs gravity (tiled through groupshared memory, GPU Gems 3 style) with a
// leapfrog (kick-drift-kick) integrator, a compute-shader star splatter into a fixed-point accumulation
// buffer, HDR glow, tone mapping, trails, and an FP32 vs FP16 storage comparison.
//
// "Massive" bodies (the first M) attract everything; the millions of "tracer" stars are massless test
// particles that only feel the massive ones, so the cost is N x M interactions per step, not N x N.
// Units: G = 1, 1 length = 5 kpc, 1 time = 30 Myr.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

#include "demo.h"
#include "demo_gpu.h"
#include "demo_ui.h"
#include "galaxy_ic.h"
#include "../glass_ui.h"

namespace {

constexpr float kFrameK = 1.9f;
constexpr float kKpc = 5.0f, kMyr = 30.0f, kBaseDt = 0.010f;

// ------------------------------------------------------------------ HLSL
const char* kSimHlsl = R"(
cbuffer SimCB : register(b0) {
    uint N; uint M; float dt; float eps2;
    uint quant; uint nCores; uint p0; uint p1;
    uint4 cores; float4 haloV2; float4 haloRc2;
};
RWStructuredBuffer<float4> pos : register(u0);
RWStructuredBuffer<float4> vel : register(u1);
RWStructuredBuffer<float4> acc : register(u2);

float3 q16(float3 x) { return f16tof32(f32tof16(x)); }   // emulate binary16 storage

[numthreads(256, 1, 1)]
void CSKick(uint3 id : SV_DispatchThreadID)             // half kick + full drift
{
    uint i = id.x; if (i >= N) return;
    float4 v = vel[i]; float4 p = pos[i]; float3 a = acc[i].xyz;
    v.xyz += 0.5 * dt * a;
    if (quant) v.xyz = q16(v.xyz);
    p.xyz += dt * v.xyz;
    if (quant) p.xyz = q16(p.xyz);
    vel[i] = v; pos[i] = p;
}

groupshared float4 sh[256];
void Pull(float4 q, float3 pi, inout float3 a)
{
    float3 d = q.xyz - pi;
    float r2 = dot(d, d) + eps2;
    float ri = rsqrt(r2);
    a += d * (q.w * ri * ri * ri);
}

[numthreads(256, 1, 1)]
void CSAcc(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)   // a(x) from all massive bodies, then the closing half kick
{
    uint i = gid.x * 256 + gi;
    bool live = i < N;
    float3 pi = live ? pos[i].xyz : float3(0, 0, 0);
    float3 a = float3(0, 0, 0);
    [loop] for (uint t = 0; t < M; t += 256) {
        sh[gi] = pos[t + gi];
        GroupMemoryBarrierWithGroupSync();
        [loop] for (uint j = 0; j < 256; j += 8) {
            Pull(sh[j], pi, a); Pull(sh[j + 1], pi, a); Pull(sh[j + 2], pi, a); Pull(sh[j + 3], pi, a);
            Pull(sh[j + 4], pi, a); Pull(sh[j + 5], pi, a); Pull(sh[j + 6], pi, a); Pull(sh[j + 7], pi, a);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    // Logarithmic dark-matter halo centred on each galaxy's core body: a = -v0^2 d / (d^2 + rc^2)
    [loop] for (uint g = 0; g < nCores; ++g) {
        float3 d = pos[cores[g]].xyz - pi;
        a += d * (haloV2[g] / (dot(d, d) + haloRc2[g]));
    }
    if (live) {
        float4 v = vel[i];
        v.xyz += 0.5 * dt * a;
        if (quant) v.xyz = q16(v.xyz);
        vel[i] = v; acc[i] = float4(a, 0);
    }
}
)";

// Centre of mass (massive bodies) and universe A-vs-B squared position difference, reduced per group.
const char* kStatHlsl = R"(
cbuffer StatCB : register(b0) { uint M; uint N; uint S; uint stride; };
StructuredBuffer<float4> A : register(t0);
StructuredBuffer<float4> B : register(t1);
RWStructuredBuffer<float4> outp : register(u0);
groupshared float4 shA[256];
groupshared float shD[256];
groupshared float shR[256];
[numthreads(256, 1, 1)]
void CSStat(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint i = gid.x * 256 + gi;
    float4 c = 0; float d = 0; float rr = 0;
    if (i < M) { float4 p = A[i]; c = float4(p.xyz * p.w, p.w); rr = dot(p.xyz, p.xyz); }
    if (i < M + S) {
        uint j = i < M ? i : M + (i - M) * stride;
        float3 dd = A[j].xyz - B[j].xyz; d = dot(dd, dd);
    }
    shA[gi] = c; shD[gi] = d; shR[gi] = rr;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint s = 128; s > 0; s >>= 1) {
        if (gi < s) { shA[gi] += shA[gi + s]; shD[gi] += shD[gi + s]; shR[gi] += shR[gi + s]; }
        GroupMemoryBarrierWithGroupSync();
    }
    if (gi == 0) { outp[gid.x * 2] = shA[0]; outp[gid.x * 2 + 1] = float4(shD[0], shR[0], 0, 0); }
}
)";

const char* kRenderHlsl = R"(
#define FIX 4096.0
cbuffer SplatCB : register(b0) {
    float4 r0; float4 r1; float4 r2; float4 r3;
    uint N; uint accW; uint x0; uint vw;
    uint vh; uint mode; float sigma; float bright;
    float speedScale; float massRef; uint nGal; float shiftX;
    float4 galT;
};
StructuredBuffer<float4> pos : register(t0);
StructuredBuffer<float4> vel : register(t1);
Texture2D<float4> pal : register(t2);
RWByteAddressBuffer acc : register(u0);

float3 PalS(float t) { return pal.Load(int3((int)(saturate(t) * 255.0 + 0.5), 0, 0)).rgb; }

[numthreads(256, 1, 1)]
void CSSplat(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x; if (i >= N) return;
    uint cl = mode & 4u; uint md = mode & 3u;
    float4 p = pos[i]; float4 v = vel[i];
    int tag = (int)floor(v.w); int typ = tag & 7; uint gal = min(3u, (uint)(tag >> 3)); float rn = frac(v.w);
    if (typ == 4) return;
    float4 P = float4(p.xyz, 1);
    float cw = dot(r3, P); if (cw < 0.05) return;
    float2 ndc = float2(dot(r0, P), dot(r1, P)) / cw;
    float2 px = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * float2(vw, vh);
    px.x += shiftX;
    if (px.x < -4 || px.y < -4 || px.x > (float)vw + 4 || px.y > (float)vh + 4) return;
    float sp = length(v.xyz);
    float3 col; float b = bright; float sz = sigma;
    if (typ == 3) { col = float3(1.0, 0.88, 0.65); b *= 500.0; sz *= 1.8; }
    else if (typ == 5) { col = PalS(0.2 + 0.7 * rn) * 1.6 + 0.2; b *= 160.0; sz *= 1.5; }
    else {
        float mr = p.w * massRef;
        if (md == 0) col = typ == 0 ? float3(1.0, 0.78 + 0.1 * rn, 0.52 + 0.15 * rn) : PalS(galT[gal] + (rn - 0.5) * 0.14);
        else if (md == 1) col = PalS(0.1 + 0.9 * pow(saturate(sp / speedScale), 0.8));
        else col = float3(1, 1, 1);
        if (cl != 0 && p.w > 0) col = lerp(float3(1.0, 0.88, 0.66), float3(0.72, 0.86, 1.0), saturate(log2(max(mr, 1.0)) / 4.0));
        if (typ == 0) b *= 0.4;
        b *= (0.55 + 0.9 * rn) * (0.75 + 0.5 * smoothstep(0.0, 2.0, sp));
        if (p.w > 0) b *= clamp(cl != 0 ? pow(mr, 0.9) : sqrt(mr), 0.7, cl != 0 ? 14.0 : 3.0);
    }
    int R = sz < 0.9 ? 1 : (sz < 1.6 ? 2 : 3);
    int2 base = int2(floor(px));
    float inv2s = 0.5 / (sz * sz);
    float norm = 1.0 / (6.2831853 * sz * sz);
    [loop] for (int dy = -R; dy <= R; ++dy) {
        [loop] for (int dx = -R; dx <= R; ++dx) {
            int2 q = base + int2(dx, dy);
            if (q.x < 0 || q.y < 0 || q.x >= (int)vw || q.y >= (int)vh) continue;
            float2 d = (float2(q) + 0.5) - px;
            float w = exp(-dot(d, d) * inv2s) * norm * b * FIX;
            uint3 u = (uint3)(col * w);
            uint wq = (uint)w;
            if (wq == 0) continue;
            uint addr = (((uint)q.y) * accW + (uint)q.x + x0) * 16;
            acc.InterlockedAdd(addr, u.x);
            acc.InterlockedAdd(addr + 4, u.y);
            acc.InterlockedAdd(addr + 8, u.z);
            acc.InterlockedAdd(addr + 12, wq);
        }
    }
}

cbuffer ResCB : register(b0) { uint W; uint H; uint rmode; float decay; float fixv; float densK; float q0; float q1; };
Texture2D<float4> prevT : register(t0);
Texture2D<float4> palR : register(t1);
RWTexture2D<float4> hdrOut : register(u0);
RWByteAddressBuffer accR : register(u1);

[numthreads(8, 8, 1)]
void CSResolve(uint3 id : SV_DispatchThreadID)     // accumulation buffer -> HDR image (with persistence), then clear
{
    if (id.x >= W || id.y >= H) return;
    uint a = (id.y * W + id.x) * 16;
    uint4 q = accR.Load4(a);
    accR.Store4(a, uint4(0, 0, 0, 0));
    float3 c = float3(q.xyz) / fixv;
    if (rmode == 2) {
        float w = (float)q.w / fixv;
        float t = saturate(log2(1.0 + w * densK) / 9.0);
        c = palR.Load(int3((int)(t * 255.0), 0, 0)).rgb * (0.15 + 2.2 * t * t) * saturate(w * 40.0 + 0.0);
    }
    float3 prev = prevT[id.xy].rgb;
    if (decay > 0) c = max(c, prev * decay);
    hdrOut[id.xy] = float4(c, 1);
}
)";

const char* kPostHlsl = R"(
cbuffer BlurCB : register(b0) { uint dw; uint dh; float dirx; float diry; float tx; float ty; float u0; float u1; };
Texture2D<float4> srcT : register(t0);
RWTexture2D<float4> dstT : register(u0);
SamplerState lin : register(s0);

[numthreads(8, 8, 1)]
void CSDown(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= dw || id.y >= dh) return;
    float2 uv = (id.xy + 0.5) / float2(dw, dh);
    float2 o = float2(tx, ty);
    float3 s = srcT.SampleLevel(lin, uv + o * float2(-1, -1), 0).rgb + srcT.SampleLevel(lin, uv + o * float2(1, -1), 0).rgb
             + srcT.SampleLevel(lin, uv + o * float2(-1, 1), 0).rgb + srcT.SampleLevel(lin, uv + o * float2(1, 1), 0).rgb;
    dstT[id.xy] = float4(s * 0.25, 1);
}

[numthreads(8, 8, 1)]
void CSBlur(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= dw || id.y >= dh) return;
    float2 uv = (id.xy + 0.5) / float2(dw, dh);
    float2 st = float2(dirx / dw, diry / dh);
    float3 s = 0; float ws = 0;
    [unroll] for (int k = -5; k <= 5; ++k) {
        float w = exp(-k * k / (2.0 * 2.6 * 2.6));
        s += srcT.SampleLevel(lin, uv + st * k, 0).rgb * w; ws += w;
    }
    dstT[id.xy] = float4(s / ws, 1);
}

cbuffer ToneCB : register(b0) {
    uint W; uint H; uint bg; uint split;
    float exposure; float glowAmt; float yaw; float gmix;
    float4 neb1; float4 neb2;
};
Texture2D<float4> hdrT : register(t0);
Texture2D<float4> g1T : register(t1);
Texture2D<float4> g2T : register(t2);
RWTexture2D<float4> outT : register(u0);

float h21(float2 p) { p = frac(p * float2(123.34, 456.21)); p += dot(p, p + 45.32); return frac(p.x * p.y); }
float vn(float2 p)
{
    float2 i = floor(p), f = frac(p); f = f * f * (3 - 2 * f);
    return lerp(lerp(h21(i), h21(i + float2(1, 0)), f.x), lerp(h21(i + float2(0, 1)), h21(i + float2(1, 1)), f.x), f.y);
}
float fbm(float2 p) { float s = 0, a = 0.5; [unroll] for (int i = 0; i < 5; ++i) { s += a * vn(p); p = p * 2.03 + 17.1; a *= 0.5; } return s; }

[numthreads(8, 8, 1)]
void CSTone(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= W || id.y >= H) return;
    float2 uv = (id.xy + 0.5) / float2(W, H);
    float3 m = hdrT[id.xy].rgb;
    float3 g = (g1T.SampleLevel(lin, uv, 0).rgb * 0.8 + g2T.SampleLevel(lin, uv, 0).rgb * 1.3) * glowAmt;
    float gl = dot(g, float3(0.333, 0.333, 0.333));
    g = lerp(g, float3(1.0, 0.45, 0.8) * gl, gmix);          // glow drifts toward pink like the app's neon
    float3 c = (m + g) * exposure;
    c *= 1.0 / (1.0 + 0.5 * dot(c, float3(0.2126, 0.7152, 0.0722)));   // compress cores so discs and tails survive
    float lum = dot(c, float3(0.2126, 0.7152, 0.0722));
    float3 t = 1.0 - exp(-c);
    t = lerp(t, (1.0 - exp(-lum)).xxx, smoothstep(0.8, 3.0, lum) * 0.3);

    float2 buv = uv; if (split) buv.x = frac(uv.x * 2.0);
    float rr = length(buv - 0.5);
    float3 b = 0;
    if (bg >= 1) {
        b = float3(0.043, 0.051, 0.102) * (0.8 + 0.55 * (1.0 - smoothstep(0.0, 0.8, rr)));
        float hh = h21(floor((float2)id.xy));
        b += float3(0.7, 0.8, 1.0) * pow(smoothstep(0.9975, 1.0, hh), 2.0) * 0.5;
    }
    if (bg == 2) {
        float2 o = float2(yaw * 0.25, yaw * 0.1);
        float n1 = fbm(buv * float2(3.2, 2.0) + o), n2 = fbm(buv * float2(5.5, 3.4) - o + 9.0);
        b += neb1.rgb * smoothstep(0.38, 0.85, n1) * 0.55 + neb2.rgb * smoothstep(0.45, 0.9, n2) * 0.4;
    }
    float3 col = 1.0 - (1.0 - b) * (1.0 - t);
    col *= 1.0 - 0.35 * smoothstep(0.45, 0.85, rr);
    col = pow(max(col, 0), 0.85);
    if (split && abs((float)id.x + 0.5 - 0.5 * W) < 1.0) col = lerp(col, float3(0.55, 0.65, 1.0), 0.6);
    col += (h21(float2(id.xy) * 1.37 + 0.5) - 0.5) / 255.0;   // dither
    outT[id.xy] = float4(saturate(col), 1);
}
)";

struct SimCB { uint32_t N, M; float dt, eps2; uint32_t quant, nCores, p0, p1; uint32_t cores[4]; float haloV2[4]; float haloRc2[4]; };
struct StatCB { uint32_t M, N, S, stride; };
struct SplatCB {
    float vp[16]; uint32_t N, accW, x0, vw; uint32_t vh, mode; float sigma, bright; float speedScale, massRef; uint32_t nGal; float shiftX; float galT[4];
};
struct ResCB { uint32_t W, H, mode; float decay; float fix, densK, q0, q1; };
struct BlurCB { uint32_t dw, dh; float dx, dy; float tx, ty, u0, u1; };
struct ToneCB { uint32_t W, H, bg, split; float exposure, glow, yaw, gmix; float neb1[4]; float neb2[4]; };

constexpr int kMassiveChoices[5] = { 1024, 2048, 4096, 8192, 16384 };

const char* kColorNames[3] = { "Population", "Speed", "Density" };
const char* kBgNames[3] = { "Black", "Deep ink", "Nebula" };
const char* kPrecNames[2] = { "FP32", "FP16" };
const char* kFollowNames[4] = { "Off", "Centre", "Core A", "Core B" };

class GalaxyDemo : public Demos::Demo {
public:
    const Demos::Info& GetInfo() const override
    {
        static const Demos::Info i{ "galaxy", "Galaxy Collider", "GC",
            "Millions of stars falling through all-pairs GPU gravity: galaxy collisions, mergers, spirals and star clusters - with an FP32 vs FP16 precision comparison.",
            Glass::kPurple };
        return i;
    }

    void Init(const Demos::Context& c) override
    {
        c_ = c;
        bool ok = cbSim_.Create(c.dev) && cbStat_.Create(c.dev) && cbSplat_.Create(c.dev) && cbRes_.Create(c.dev) && cbBlur_.Create(c.dev) && cbTone_.Create(c.dev);
        ok = ok && timer_.Create(c.dev) && partial_.Create(c.dev, 16, 256);
        D3D11_BUFFER_DESC d = {};
        d.ByteWidth = 128 * 32 + 4 * 16; d.Usage = D3D11_USAGE_STAGING; d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        d.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED; d.StructureByteStride = 16;
        regenPending_ = true;
        ok = ok && SUCCEEDED(c.dev->CreateBuffer(&d, nullptr, &staging_));
        if (!ok) failed_ = true;
        D3D11_FEATURE_DATA_DOUBLES fd = {};
        hasDoubles_ = SUCCEEDED(c.dev->CheckFeatureSupport(D3D11_FEATURE_DOUBLES, &fd, sizeof fd)) && fd.DoublePrecisionFloatShaderOps;
        shSim_.Start(c.dev, kSimHlsl, "galaxy_sim.hlsl", { { "CSKick", &csKick_ }, { "CSAcc", &csAcc_ } });
        shStat_.Start(c.dev, kStatHlsl, "galaxy_stat.hlsl", { { "CSStat", &csStat_ } });
        shRender_.Start(c.dev, kRenderHlsl, "galaxy_render.hlsl", { { "CSSplat", &csSplat_ }, { "CSResolve", &csResolve_ } });
        shPost_.Start(c.dev, kPostHlsl, "galaxy_post.hlsl", { { "CSDown", &csDown_ }, { "CSBlur", &csBlur_ }, { "CSTone", &csTone_ } });
        regenAt_ = 0;
    }

    void Shutdown() override
    {
        if (gen_.joinable()) gen_.join();
        shSim_.Join(); shStat_.Join(); shRender_.Join(); shPost_.Join();
        for (ID3D11ComputeShader** s : { &csKick_, &csAcc_, &csStat_, &csSplat_, &csResolve_, &csDown_, &csBlur_, &csTone_ }) Demos::SafeRelease(*s);
        ReleaseUnis();
        ReleaseTargets();
        pal_.Release(); partial_.Release();
        cbSim_.Release(); cbStat_.Release(); cbSplat_.Release(); cbRes_.Release(); cbBlur_.Release(); cbTone_.Release();
        timer_.Release();
        Demos::SafeRelease(staging_);
    }

    bool Ready() const override { return !failed_ && shSim_.Ready() && shStat_.Ready() && shRender_.Ready() && shPost_.Ready(); }
    const char* Status() const override
    {
        if (failed_) return "GPU resource creation failed";
        if (shSim_.Failed() || shStat_.Failed() || shRender_.Failed() || shPost_.Failed()) return "Shader compile failed";
        return "Compiling shaders...";
    }

    // ------------------------------------------------------------------ frame
    ID3D11ShaderResourceView* Frame(const Demos::FrameArgs& a) override
    {
        if (!Ready()) return nullptr;
        clock_ += a.dt;
        const int W = std::max(64, (int)(a.width * res_)), H = std::max(64, (int)(a.height * res_));
        if (!EnsureTargets(W, H)) return out_.srv;
        if (palDirty_) { Demos::PaletteTexture(c_.dev, c_.ctx, pal_, palette_, reversed_); palDirty_ = false; }

        PollGeneration(a);
        if (reupload_ && !Upload()) return out_.srv;
        if (!uni_[0].pos.buf) return out_.srv;     // first generation still running

        UpdateCamera(a);
        const bool cmp = cmpActive_;
        const int nUni = cmp ? 2 : 1;

        timer_.Begin(c_.ctx);
        // ---- simulate
        int steps = 0;
        if (!a.paused) {
            steps = preRun_ > 0 ? std::clamp((int)(4.0e9 / ((double)ic_.N * ic_.M * nUni)), 1, std::min(preRun_, 48)) : (freeze_ ? 0 : subs_);
            preRun_ = std::max(0, preRun_ - steps);
            const float dt = kBaseDt * speed_;
            for (int s = 0; s < steps; ++s) { StepSim(dt); t_ += dt; }
            const double work = (double)steps * ic_.N * ic_.M * nUni;
            const double inst = a.dt > 0 ? work / a.dt : 0;
            rate_ = rate_ <= 0 ? inst : rate_ + (inst - rate_) * 0.1;
        }
        // ---- render
        Render(a, cmp, W, H);
        timer_.End(c_.ctx);

        Readback(cmp);
        return out_.srv;
    }

    // ------------------------------------------------------------------ UI
    void Ui(Demos::Pane pane) override
    {
        if (pane == Glass::kQuick) {
            const float gap = ImGui::GetStyle().ItemSpacing.x, bw = (ImGui::GetContentRegionAvail().x - gap) * 0.5f;
            for (int i = 0; i < GalaxyIC::kScenarioCount; ++i) {
                if (i % 2) ImGui::SameLine(0, gap);
                const GalaxyIC::Preset& p = GalaxyIC::GetPreset(i);
                if (Glass::Button(p.name, scenario_ == i, bw, Glass::kPurple)) SelectScenario(i, true);
                Glass::Tip(p.blurb);
            }
            if (Glass::Button("Restart with new geometry", false, ImGui::GetContentRegionAvail().x)) { seed_ = (seed_ * 1664525u + 1013904223u) ^ (uint32_t)(ImGui::GetTime() * 1000); RequestRegen(0); }
            Glass::Tip("Throws a fresh random draw of the same scenario: different tilts, spins and impact parameters, so every collision plays out differently.");
            if (Glass::SliderInt("Tracer stars", &tracers_, 1000, 4000000, "%d", true)) RequestRegen(clock_ + 0.45f);
            Glass::Tip("Massless test-particle stars that only feel the massive bodies. They cost the same per star as massive bodies' force pass but add the beauty: millions of them trace the tidal tails.");
            Glass::SliderFloat("Time step", &speed_, 0.1f, 3.0f, "%.2fx");
            Glass::Tip("Leapfrog step size multiplier. Faster simulation but the integration error grows; below 1x is the accurate regime.");
            Glass::SliderFloat("Exposure", &exposure_, 0.3f, 4.0f, "%.2f", true); Glass::Tip("Overall exposure before the tone-mapping curve.");
            ImGui::TextUnformatted("Follow"); Glass::Tip("Keep the view centred on the system's centre of mass or on one galaxy's core.");
            Glass::Segmented("follow", &follow_, kFollowNames, 4, 0, "Centre of mass, or the core of the first/second galaxy.");
        } else if (pane == Glass::kMain) {
            if (Glass::Section("BODIES", true)) {
                static const char* mLabels[5] = { "1k", "2k", "4k", "8k", "16k" };
                ImGui::TextUnformatted("Massive bodies"); Glass::Tip("Bodies that attract everything (stars of the galaxies plus their dark cores). The force loop costs tracers x massive per step, so this is the main cost knob.");
                if (Glass::Segmented("massive", &massIdx_, mLabels, 5, 0, "Number of gravitating bodies. More massive bodies give a smoother, more realistic potential but cost proportionally more.")) RequestRegen(0);
                Demos::Readout("Total", "%d", MassiveCount() + tracers_);
                if (genBusy_.load()) Glass::Secondary("Generating initial conditions...");
            }
            if (Glass::Section("PHYSICS", true)) {
                if (Glass::SliderFloat("Dark halo", &halo_, 0.0f, 1.5f, "%.2f")) RequestRegen(clock_ + 0.45f);
                Glass::Tip("Strength of an invisible dark-matter halo around each galaxy (a logarithmic potential). It flattens the rotation curve and keeps discs stable; the galaxies are re-seeded to match.");
                if (Glass::More(2)) {
                    Glass::SliderFloat("Softening", &eps_, 0.005f, 0.3f, "%.3f", true);
                    Glass::Tip("Plummer softening length (5 kpc units). Smaller = sharper close encounters but needs a smaller time step; larger = smoother, collisionless galaxies.");
                    Glass::SliderInt("Steps per frame", &subs_, 1, 8, "%d");
                    Glass::Tip("How many integration steps run each frame. Raises the simulated speed and the GPU load linearly.");
                }
            }
        } else if (pane == Glass::kLook) {
            if (Glass::Section("LOOK", true)) {
                if (Demos::PalettePicker("pal", &palette_, &reversed_, "Colours used by the 'Speed' and 'Density' modes and for the galaxies in 'Population' mode.")) palDirty_ = true;
                ImGui::TextUnformatted("Colour by"); Glass::Tip("Population: warm bulge, palette-coloured discs per galaxy. Speed: stars coloured by their current speed. Density: coloured by how crowded the pixel is.");
                Glass::Segmented("colorby", &colorMode_, kColorNames, 3, 0, "How stars are coloured.");
                ImGui::TextUnformatted("Background");
                Glass::Segmented("bg", &bg_, kBgNames, 3, 0, "Black, a deep-ink gradient with faint distant stars, or a soft procedural nebula tinted by the palette.");
                Glass::SliderFloat("Brightness", &bright_, 0.2f, 4.0f, "%.2f", true); Glass::Tip("Brightness of each star sprite before tone mapping.");
                Glass::SliderFloat("Glow", &glow_, 0.0f, 3.0f, "%.2f"); Glass::Tip("Amount of HDR bloom added from the blurred, downsampled image.");
                Glass::SliderFloat("Trails", &trail_, 0.0f, 0.97f, "%.2f"); Glass::Tip("Persistence of previous frames (motion-blur feedback). Long trails draw each star's path.");
                if (Glass::More(1)) {
                    Glass::SliderFloat("Star size", &size_, 0.5f, 3.0f, "%.2f px"); Glass::Tip("Radius of the Gaussian star sprite in pixels.");
                }
            }
            if (Glass::Section("CAMERA", true)) {
                Glass::ToggleRow("Auto-frame", &autoFrame_, true, "Fit view to system");
                Glass::Tip("Keeps the whole system filling the view as it spreads out (uses the RMS radius of the massive bodies). The wheel then adjusts the zoom relative to that.");
                Glass::SliderFloat("Auto-orbit", &autoOrbit_, 0.0f, 1.0f, "%.2f"); Glass::Tip("Slow automatic rotation around the system. Pauses while you drag, resumes after a moment.");
                {
                    const float gap = ImGui::GetStyle().ItemSpacing.x, bw = (ImGui::GetContentRegionAvail().x - gap * 2) / 3.0f;
                    if (Glass::Button("Top", false, bw)) { pitchT_ = 1.55f; }
                    Glass::Tip("Snap to a top-down view of the XY plane.");
                    ImGui::SameLine(0, gap);
                    if (Glass::Button("Edge-on", false, bw)) { pitchT_ = 0.02f; }
                    Glass::Tip("Snap to a side-on view along the XY plane.");
                    ImGui::SameLine(0, gap);
                    if (Glass::Button("3/4", false, bw)) { pitchT_ = 0.75f; }
                    Glass::Tip("Snap to the default three-quarter view.");
                }
                Glass::Secondary("Drag: orbit   Right-drag: pan   Wheel: zoom");
            }
        } else if (pane == Glass::kEngine) {
            if (Glass::Section("PRECISION", true)) {
                ImGui::TextUnformatted("Precision"); Glass::Tip("How positions and velocities are stored between steps.");
                int p = precision_;
                if (Glass::Segmented("prec", &p, kPrecNames, 2, 0, "FP32 is full float. FP16 rounds every stored position and velocity to binary16 each step (about 3 decimal digits): small kicks are lost and the orbits visibly drift.")) { precision_ = p; reupload_ = true; }
                if (Glass::ToggleRow("Compare FP32 | FP16", &compare_, true, "Split screen")) reupload_ = true;
                Glass::Tip("Runs both precisions side by side from identical initial conditions and shows the RMS position drift between them. Doubles the GPU work.");
                if (hasDoubles_) Glass::Secondary("FP64 shader ops are available on this GPU.");
            }
            if (Glass::Section("QUALITY", true)) {
                Glass::SliderFloat("Resolution", &res_, 0.4f, 1.0f, "%.2fx"); Glass::Tip("Internal render resolution as a fraction of the window. Lower it on modest GPUs.");
            }
            if (Glass::Section("LIVE", true)) {
                Demos::Readout("Simulated", "%.0f Myr", t_ * kMyr);
                if (cmpActive_) Demos::Readout("FP16 drift", "%.3f kpc rms", drift_ * kKpc);
            }
        }
    }

    // Labels over the two halves in compare mode, centred in the part of each half the UI leaves open.
    void Overlay(const Demos::Rect& safe) override
    {
        const float em = Glass::Em();
        if (compare_ || cmpActive_) {   // labels over the two halves
            ImDrawList* dl = ImGui::GetBackgroundDrawList();
            const ImVec2 ds = ImGui::GetIO().DisplaySize;
            const char* l[2] = { "FP32 reference", "FP16 half precision" };
            const ImU32 col[2] = { IM_COL32(62, 224, 255, 255), IM_COL32(255, 62, 157, 255) };
            for (int k = 0; k < 2; ++k) {
                const ImVec2 ts = ImGui::CalcTextSize(l[k]);
                const float cx = k == 0 ? (safe.x0 + ds.x * 0.5f) * 0.5f : ds.x * 0.75f, y = std::min(safe.y1, ds.y) - em * 2.0f;
                dl->AddRectFilled(ImVec2(cx - ts.x * 0.5f - em * 0.8f, y - em * 0.2f), ImVec2(cx + ts.x * 0.5f + em * 0.8f, y + ts.y + em * 0.2f), IM_COL32(11, 13, 26, 180), em);
                dl->AddText(ImVec2(cx - ts.x * 0.5f, y), col[k], l[k]);
            }
        }
    }

    void Settings(Demos::SettingsIO& io) override
    {
        io.Int("scenario", scenario_); io.Int("massive", massIdx_); io.Int("tracers", tracers_);
        io.Float("halo", halo_); io.Float("eps", eps_); io.Float("speed", speed_); io.Int("subs", subs_);
        io.Int("precision", precision_); io.Bool("compare", compare_);
        io.Int("palette", palette_); io.Bool("reversed", reversed_); io.Int("colorby", colorMode_); io.Int("bg", bg_);
        io.Float("bright", bright_); io.Float("size", size_); io.Float("glow", glow_); io.Float("exposure", exposure_); io.Float("trails", trail_);
        io.Bool("autoframe", autoFrame_); io.Float("autoorbit", autoOrbit_); io.Int("follow", follow_); io.Float("res", res_);
        if (io.Loading()) {
            scenario_ = std::clamp(scenario_, 0, GalaxyIC::kScenarioCount - 1); massIdx_ = std::clamp(massIdx_, 0, 4);
            tracers_ = std::clamp(tracers_, 1000, 4000000); palette_ = std::clamp(palette_, 0, Demos::kPaletteCount - 1);
            colorMode_ = std::clamp(colorMode_, 0, 2); bg_ = std::clamp(bg_, 0, 2); follow_ = std::clamp(follow_, 0, 3);
            precision_ = std::clamp(precision_, 0, 1); subs_ = std::clamp(subs_, 1, 8);
            res_ = std::clamp(res_, 0.4f, 1.0f); palDirty_ = true;
            const GalaxyIC::Preset& p = GalaxyIC::GetPreset(scenario_);
            camDist_ = p.camDist; pitch_ = p.camPitch;
            regenAt_ = 0;
        }
    }

    void GetStats(Demos::Stats& s) const override
    {
        char b[48];
        const double ms = timer_.Ms();
        std::snprintf(b, sizeof b, "%.2f", ms); s.cards[0] = { "GPU TIME", b, "ms", "GPU time for one frame: gravity steps, star splatting, glow and tone mapping." };
        std::snprintf(b, sizeof b, "%.1f", rate_ * 1e-9); s.cards[1] = { "INTERACTIONS", b, "G/s", "Pairwise gravitational interactions evaluated per second (tracers x massive bodies x steps, both universes in compare mode)." };
        std::snprintf(b, sizeof b, "%.0f", t_ * kMyr); s.cards[2] = { "SIM TIME", b, "Myr", "Simulated time since the scenario started (1 time unit = 30 Myr)." };
        if (cmpActive_) { std::snprintf(b, sizeof b, "%.3f", drift_ * kKpc); s.cards[3] = { "FP16 DRIFT", b, "kpc rms", "RMS position difference between the FP32 and FP16 universes over a sample of bodies." }; }
        else {
            const int n = ic_.N ? ic_.N : MassiveCount() + tracers_;
            if (n >= 1000000) std::snprintf(b, sizeof b, "%.2fM", n / 1e6); else std::snprintf(b, sizeof b, "%.1fk", n / 1e3);
            s.cards[3] = { "BODIES", b, "", "Total bodies: massive plus tracer stars." };
        }
        s.history = (float)(rate_ * 1e-9);
        char cap[160];
        std::snprintf(cap, sizeof cap, "%s  -  %s  -  %d massive", GalaxyIC::GetPreset(scenario_).name, cmpActive_ ? "FP32 vs FP16" : (precision_ ? "FP16" : "FP32"), ic_.M ? ic_.M : MassiveCount());
        s.capsule = genBusy_.load() ? "Generating initial conditions..." : cap;
        s.subtitle = "Galaxy Collider  \xC2\xB7  D3D11 compute  \xC2\xB7  tiled all-pairs gravity";
    }

    void Reset() override { reupload_ = true; }

    void Arg(const std::string& kv) override
    {
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) return;
        const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
        const float f = (float)std::atof(v.c_str());
        if (k == "scenario") { int i = GalaxyIC::FindPreset(v.c_str()); if (i < 0 && !v.empty() && std::isdigit((unsigned char)v[0])) i = std::clamp(std::atoi(v.c_str()), 0, GalaxyIC::kScenarioCount - 1); if (i >= 0) SelectScenario(i, false); }
        else if (k == "bodies") {
            const int n = std::max(2048, std::atoi(v.c_str()));
            int mi = 0; while (mi < 4 && kMassiveChoices[mi + 1] <= n / 16) ++mi;
            massIdx_ = mi; tracers_ = std::max(1000, n - kMassiveChoices[mi]); RequestRegen(0);
        }
        else if (k == "massive") { for (int i = 0; i < 5; ++i) if (kMassiveChoices[i] == std::atoi(v.c_str())) massIdx_ = i; RequestRegen(0); }
        else if (k == "tracers") { tracers_ = std::clamp(std::atoi(v.c_str()), 1000, 4000000); RequestRegen(0); }
        else if (k == "compare") { compare_ = f != 0; reupload_ = true; }
        else if (k == "precision") { precision_ = (v == "fp16" || v == "16" || v == "1") ? 1 : 0; reupload_ = true; }
        else if (k == "cam") {
            float q[3] = { 0, 0, 0 }; int n = 0; const char* s = v.c_str();
            while (n < 3 && *s) { char* e = nullptr; q[n++] = (float)std::strtod(s, &e); if (e == s) break; s = (*e == ',') ? e + 1 : e; }
            const float y = q[0], p = q[1], d = q[2];
            if (n >= 2) { yaw_ = y * 0.0174533f; pitch_ = std::clamp(p * 0.0174533f, -1.55f, 1.55f); if (d > 0) { camDist_ = d; autoFrame_ = false; } autoOrbit_ = 0; pitchT_ = NAN; }
        }
        else if (k == "time") { argSteps_ = std::max(0, std::atoi(v.c_str())); reupload_ = true; }
        else if (k == "seed") { seed_ = (uint32_t)std::atoi(v.c_str()); RequestRegen(0); }
        else if (k == "palette") { palette_ = std::clamp(std::atoi(v.c_str()), 0, Demos::kPaletteCount - 1); palDirty_ = true; }
        else if (k == "colorby") { colorMode_ = std::clamp(std::atoi(v.c_str()), 0, 2); }
        else if (k == "bg") { bg_ = std::clamp(std::atoi(v.c_str()), 0, 2); }
        else if (k == "halo") { halo_ = f; RequestRegen(0); }
        else if (k == "trails") { trail_ = f; }
        else if (k == "autoorbit") { autoOrbit_ = f; }
        else if (k == "follow") { follow_ = std::clamp(std::atoi(v.c_str()), 0, 3); }
        else if (k == "glow") { glow_ = f; }
        else if (k == "bright") { bright_ = f; }
        else if (k == "exposure") { exposure_ = f; }
        else if (k == "size") { size_ = f; }
        else if (k == "subs") { subs_ = std::clamp(std::atoi(v.c_str()), 1, 8); }
        else if (k == "speed") { speed_ = f; }
        else if (k == "eps") { eps_ = f; }
        else if (k == "autoframe") { autoFrame_ = f != 0; }
        else if (k == "freeze") { freeze_ = f != 0; }
    }

private:
    // ------------------------------------------------------------------ state helpers
    struct Uni { Demos::Buffer pos, vel, acc; };

    int MassiveCount() const { return kMassiveChoices[std::clamp(massIdx_, 0, 4)]; }

    void SelectScenario(int i, bool fromUi)
    {
        (void)fromUi;
        scenario_ = i;
        const GalaxyIC::Preset& p = GalaxyIC::GetPreset(i);
        eps_ = p.eps; speed_ = p.speed; subs_ = p.subs; camDist_ = p.camDist; pitch_ = p.camPitch;
        pitchT_ = NAN; zoomMul_ = 1.0f; if (i == GalaxyIC::Cluster) tracers_ = std::min(tracers_, 60000);
        seed_ = seed_ * 747796405u + 2891336453u;
        RequestRegen(0);
    }
    void RequestRegen(double at) { regenAt_ = at; regenPending_ = true; }

    void ReleaseUnis() { for (Uni& u : uni_) { u.pos.Release(); u.vel.Release(); u.acc.Release(); } }
    void ReleaseTargets()
    {
        hdr_.Release(); g1_.Release(); g2_.Release(); s1_.Release(); s2_.Release(); out_.Release(); accum_.Release(); tW_ = tH_ = 0;
    }

    bool EnsureTargets(int W, int H)
    {
        if (W == tW_ && H == tH_ && out_.tex) return true;
        ReleaseTargets();
        const int w1 = std::max(8, W / 4), h1 = std::max(8, H / 4), w2 = std::max(4, W / 16), h2 = std::max(4, H / 16);
        const bool ok = hdr_.Create(c_.dev, W, H, DXGI_FORMAT_R16G16B16A16_FLOAT) && g1_.Create(c_.dev, w1, h1, DXGI_FORMAT_R16G16B16A16_FLOAT)
                     && g2_.Create(c_.dev, w2, h2, DXGI_FORMAT_R16G16B16A16_FLOAT) && out_.Create(c_.dev, W, H, DXGI_FORMAT_R8G8B8A8_UNORM)
                     && accum_.Create(c_.dev, 16, (UINT)W * (UINT)H, nullptr, true);
        // The blur chain ping-pongs g1/g2 through their own pair: allocate the partners lazily below.
        if (!ok) { failed_ = true; ReleaseTargets(); return false; }
        hdr_.Src().Clear(c_.ctx); hdr_.Dst().Clear(c_.ctx);
        tW_ = W; tH_ = H;
        return true;
    }

    // ------------------------------------------------------------------ generation / upload
    void PollGeneration(const Demos::FrameArgs&)
    {
        if (genDone_.load(std::memory_order_acquire)) {
            if (gen_.joinable()) gen_.join();
            genDone_ = false; genBusy_ = false;
            ic_ = std::move(genRes_);
            icScenario_ = genScenario_;
            reupload_ = true;
            haveIc_ = true;
        }
        if (regenPending_ && !genBusy_.load() && clock_ >= regenAt_) {
            regenPending_ = false;
            GalaxyIC::Params p;
            p.scenario = scenario_; p.massive = MassiveCount(); p.total = p.massive + tracers_;
            p.halo = GalaxyIC::GetPreset(scenario_).halo ? halo_ : 0.0f; p.seed = seed_; p.eps = eps_;
            genScenario_ = scenario_;
            genBusy_ = true; genDone_ = false;
            if (gen_.joinable()) gen_.join();
            gen_ = std::thread([this, p] { GalaxyIC::Generate(p, genRes_); genDone_.store(true, std::memory_order_release); });
        }
    }

    bool Upload()
    {
        reupload_ = false;
        if (!haveIc_ || ic_.N <= 0) return true;
        ReleaseUnis();
        cmpActive_ = compare_;
        const int nUni = cmpActive_ ? 2 : 1;
        for (int u = 0; u < nUni; ++u) {
            if (!uni_[u].pos.Create(c_.dev, 16, (UINT)ic_.N, ic_.pos.data()) || !uni_[u].vel.Create(c_.dev, 16, (UINT)ic_.N, ic_.vel.data())
                || !uni_[u].acc.Create(c_.dev, 16, (UINT)ic_.N)) { failed_ = true; ReleaseUnis(); return false; }
        }
        t_ = 0; drift_ = 0; rate_ = 0;
        simEps_ = eps_;
        // a(x0) for the first kick: run CSAcc with dt = 0.
        for (int u = 0; u < nUni; ++u) RunSim(u, 0.0f, false);
        preRun_ = argSteps_; argSteps_ = 0;
        hdr_.Src().Clear(c_.ctx); hdr_.Dst().Clear(c_.ctx);
        drift_ = 0; haveCom_ = false; readPending_ = false;
        if (follow_ == 0 || true) { comTarget_[0] = comTarget_[1] = comTarget_[2] = 0; }
        return true;
    }

    // ------------------------------------------------------------------ simulation
    void FillSim(SimCB& cb, int u, float dt, bool kickOnly) const
    {
        (void)kickOnly;
        cb = {};
        cb.N = (uint32_t)ic_.N; cb.M = (uint32_t)ic_.M; cb.dt = dt; cb.eps2 = simEps_ * simEps_;
        cb.quant = (cmpActive_ ? u == 1 : precision_ == 1) ? 1u : 0u;
        cb.nCores = (uint32_t)ic_.nCores;
        for (int g = 0; g < 4; ++g) { cb.cores[g] = ic_.cores[g]; cb.haloV2[g] = ic_.haloV2[g]; cb.haloRc2[g] = ic_.haloRc2[g]; }
    }
    void RunSim(int u, float dt, bool withKick)
    {
        SimCB cb; FillSim(cb, u, dt, withKick);
        cbSim_.Update(c_.ctx, cb);
        Uni& s = uni_[u];
        const Demos::Bind b{ {}, { s.pos.uav, s.vel.uav, s.acc.uav }, { cbSim_.buf }, {} };
        if (withKick) Demos::Dispatch(c_.ctx, csKick_, b, (UINT)ic_.N, 1, 1, 256, 1, 1);
        Demos::Dispatch(c_.ctx, csAcc_, b, (UINT)ic_.N, 1, 1, 256, 1, 1);
    }
    void StepSim(float dt)
    {
        simEps_ = eps_;
        const int nUni = cmpActive_ ? 2 : 1;
        for (int u = 0; u < nUni; ++u) RunSim(u, dt, true);
    }

    // ------------------------------------------------------------------ camera
    void UpdateCamera(const Demos::FrameArgs& a)
    {
        const Demos::Input& in = a.input;
        bool touched = false;
        if (in.hover && in.down[0]) { yaw_ -= in.du * 6.0f; pitch_ = std::clamp(pitch_ + in.dv * 3.5f, -1.55f, 1.55f); pitchT_ = NAN; touched = true; }
        if (in.hover && (in.down[1] || in.down[2])) {
            const float sc = 0.966f * camDist_;
            float r[3], u[3], f[3]; CamBasis(r, u, f);
            for (int k = 0; k < 3; ++k) tgt_[k] += -r[k] * in.du * in.aspect * sc + u[k] * in.dv * sc;
            follow_ = 0; touched = true;
        }
        if (in.hover && in.wheel != 0) {
            if (autoFrame_) zoomMul_ = std::clamp(zoomMul_ * std::exp(-in.wheel * 0.12f), 0.15f, 6.0f);
            else camDist_ = std::clamp(camDist_ * std::exp(-in.wheel * 0.12f), 0.4f, 80.0f);
        }
        if (autoFrame_ && haveCom_ && rmsR_ > 0) {
            const float want = std::clamp((scenario_ == GalaxyIC::Cluster ? 2.8f : kFrameK * rmsR_) * zoomMul_ * (cmpActive_ ? 1.8f : 1.0f), 0.8f, 60.0f);
            camDist_ += (want - camDist_) * (1.0f - std::exp(-a.dt * 2.5f));
        }
        if (touched) lastTouch_ = clock_;
        if (!std::isnan(pitchT_)) {
            pitch_ += (pitchT_ - pitch_) * (1.0f - std::exp(-a.dt * 6.0f));
            if (std::fabs(pitchT_ - pitch_) < 0.003f) pitchT_ = NAN;
        }
        if (autoOrbit_ > 0 && !a.paused && clock_ - lastTouch_ > 2.0) yaw_ += a.dt * 0.12f * autoOrbit_ * 2.0f;
        if (follow_ != 0 && haveCom_) {
            const float k = 1.0f - std::exp(-a.dt * 4.0f);
            const float* want = follow_ == 1 ? com_ : (follow_ == 2 || ic_.nCores < 2 ? core_[0] : core_[1]);
            for (int i = 0; i < 3; ++i) tgt_[i] += (want[i] - tgt_[i]) * k;
        }
        yaw_ = std::fmod(yaw_, 6.2831853f);
    }
    void CamBasis(float* r, float* u, float* f) const
    {
        const float cp = std::cos(pitch_), sp = std::sin(pitch_), cy = std::cos(yaw_), sy = std::sin(yaw_);
        const float e[3] = { camDist_ * cp * cy, camDist_ * cp * sy, camDist_ * sp };
        float fw[3] = { -e[0], -e[1], -e[2] };
        const float fl = std::sqrt(fw[0] * fw[0] + fw[1] * fw[1] + fw[2] * fw[2]);
        for (float& x : fw) x /= fl;
        // right = normalize(cross(fwd, worldUp(0,0,1)))
        float rr[3] = { fw[1], -fw[0], 0 };
        float rl = std::sqrt(rr[0] * rr[0] + rr[1] * rr[1]); if (rl < 1e-5f) { rr[0] = 1; rr[1] = 0; rl = 1; }
        for (float& x : rr) x /= rl;
        const float uu[3] = { rr[1] * fw[2] - rr[2] * fw[1], rr[2] * fw[0] - rr[0] * fw[2], rr[0] * fw[1] - rr[1] * fw[0] };
        // up = cross(right, fwd) -> already computed above as right x fwd
        for (int i = 0; i < 3; ++i) { r[i] = rr[i]; u[i] = uu[i]; f[i] = fw[i]; }
    }
    void ViewRows(float aspect, float* rows) const
    {
        float r[3], u[3], f[3]; CamBasis(r, u, f);
        const float cp = std::cos(pitch_), sp = std::sin(pitch_), cy = std::cos(yaw_), sy = std::sin(yaw_);
        const float e[3] = { tgt_[0] + camDist_ * cp * cy, tgt_[1] + camDist_ * cp * sy, tgt_[2] + camDist_ * sp };
        const float fy = 1.0f / std::tan(0.45f), fx = fy / aspect;
        auto dot3 = [](const float* a, const float* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
        for (int i = 0; i < 3; ++i) { rows[i] = r[i] * fx; rows[4 + i] = u[i] * fy; rows[8 + i] = 0; rows[12 + i] = f[i]; }
        rows[3] = -dot3(r, e) * fx; rows[7] = -dot3(u, e) * fy; rows[11] = 0; rows[15] = -dot3(f, e);
    }

    // ------------------------------------------------------------------ rendering
    // In compare mode the left panel hides part of the left half: slide that universe into the visible part.
    static float PanelWidth(const Demos::FrameArgs& a) { return std::min(std::max(0.0f, a.safe.x0), a.width * 0.45f); }
    float CompareShift(const Demos::FrameArgs& a, int W) const
    {
        const float k = (float)W / std::max(1, a.width), panel = PanelWidth(a) * k;
        return (panel + W * 0.5f) * 0.5f - W * 0.25f;
    }
    void Render(const Demos::FrameArgs& a, bool cmp, int W, int H)
    {
        ID3D11DeviceContext* ctx = c_.ctx;
        const int nUni = cmp ? 2 : 1;
        const float nvis = (float)std::max(1, ic_.N);
        const float bright = bright_ * ic_.brightMul * 2.2f * std::min(3.0f, std::pow(32768.0f / nvis, 0.6f));
        const float sigma = std::max(0.5f, size_ * res_ * (scenario_ == GalaxyIC::Cluster ? 0.55f : 1.0f));
        for (int u = 0; u < nUni; ++u) {
            const int vw = cmp ? W / 2 : W, x0 = cmp ? u * (W / 2) : 0;
            SplatCB cb = {};
            ViewRows((float)vw / H, cb.vp);
            cb.N = (uint32_t)ic_.N; cb.accW = (uint32_t)W; cb.x0 = (uint32_t)x0; cb.vw = (uint32_t)vw; cb.vh = (uint32_t)H;
            cb.mode = (uint32_t)colorMode_ | (scenario_ == GalaxyIC::Cluster ? 4u : 0u); cb.sigma = sigma; cb.bright = bright;
            cb.speedScale = 1.6f; cb.massRef = ic_.massRef; cb.nGal = (uint32_t)ic_.nGal;
            if (cmp && u == 0) cb.shiftX = CompareShift(a, W);
            for (int g = 0; g < 4; ++g) cb.galT[g] = ic_.galT[g];
            cbSplat_.Update(ctx, cb);
            Demos::Dispatch(ctx, csSplat_, { { uni_[u].pos.srv, uni_[u].vel.srv, pal_.srv }, { accum_.uav }, { cbSplat_.buf }, {} }, (UINT)ic_.N, 1, 1, 256, 1, 1);
        }
        // accumulation -> HDR with persistence
        const ResCB rc = { (uint32_t)W, (uint32_t)H, (uint32_t)colorMode_, trail_ > 0 ? std::pow(trail_, std::max(0.2f, a.dt * 60.0f)) : 0.0f, 4096.0f, 60.0f, 0, 0 };
        cbRes_.Update(ctx, rc);
        Demos::Dispatch(ctx, csResolve_, { { hdr_.Src().srv, pal_.srv }, { hdr_.Dst().uav, accum_.uav }, { cbRes_.buf }, {} }, (UINT)W, (UINT)H);
        hdr_.Swap();
        // glow: 1/4 and 1/16 resolution chains
        auto pass = [&](ID3D11ComputeShader* cs, ID3D11ShaderResourceView* src, Demos::Tex2D& dst, float dx, float dy, float tx, float ty) {
            BlurCB b = { (uint32_t)dst.w, (uint32_t)dst.h, dx, dy, tx, ty, 0, 0 };
            cbBlur_.Update(ctx, b);
            Demos::Dispatch(ctx, cs, { { src }, { dst.uav }, { cbBlur_.buf }, { Demos::LinearClamp(c_.dev) } }, (UINT)dst.w, (UINT)dst.h);
        };
        // temp textures for the separable blur: reuse out_ is wrong size, so keep two scratch images
        if (!EnsureScratch()) return;
        pass(csDown_, hdr_.Src().srv, g1_, 0, 0, 1.0f / W, 1.0f / H);
        pass(csBlur_, g1_.srv, s1_, 1.0f, 0, 0, 0);
        pass(csBlur_, s1_.srv, g1_, 0, 1.0f, 0, 0);
        pass(csDown_, g1_.srv, g2_, 0, 0, 1.0f / g1_.w, 1.0f / g1_.h);
        pass(csBlur_, g2_.srv, s2_, 1.0f, 0, 0, 0);
        pass(csBlur_, s2_.srv, g2_, 0, 1.0f, 0, 0);
        // tone map
        ToneCB tc = {};
        tc.W = (uint32_t)W; tc.H = (uint32_t)H; tc.bg = (uint32_t)bg_; tc.split = cmp ? 1u : 0u;
        tc.exposure = exposure_; tc.glow = glow_ * 0.7f; tc.yaw = yaw_; tc.gmix = 0.2f;
        float c1[3], c2[3]; Demos::PaletteColor(palette_, reversed_ ? 0.75f : 0.25f, c1); Demos::PaletteColor(palette_, reversed_ ? 0.25f : 0.8f, c2);
        for (int i = 0; i < 3; ++i) { tc.neb1[i] = c1[i] * 0.22f; tc.neb2[i] = c2[i] * 0.22f; }
        cbTone_.Update(ctx, tc);
        Demos::Dispatch(ctx, csTone_, { { hdr_.Src().srv, g1_.srv, g2_.srv }, { out_.uav }, { cbTone_.buf }, { Demos::LinearClamp(c_.dev) } }, (UINT)W, (UINT)H);
    }

    bool EnsureScratch()
    {
        if (s1_.tex && s1_.w == g1_.w && s1_.h == g1_.h && s2_.w == g2_.w && s2_.h == g2_.h) return true;
        s1_.Release(); s2_.Release();
        if (!s1_.Create(c_.dev, g1_.w, g1_.h, DXGI_FORMAT_R16G16B16A16_FLOAT) || !s2_.Create(c_.dev, g2_.w, g2_.h, DXGI_FORMAT_R16G16B16A16_FLOAT)) { failed_ = true; return false; }
        return true;
    }

    // ------------------------------------------------------------------ readback (drift, centre of mass, cores)
    void Readback(bool cmp)
    {
        ID3D11DeviceContext* ctx = c_.ctx;
        if (readPending_) {
            D3D11_MAPPED_SUBRESOURCE m;
            const HRESULT hr = ctx->Map(staging_, 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &m);
            if (SUCCEEDED(hr)) {
                const float* f = (const float*)m.pData;
                double cm[4] = {}, d2 = 0, r2 = 0;
                for (int g = 0; g < readGroups_; ++g) {
                    for (int k = 0; k < 4; ++k) cm[k] += f[g * 8 + k];
                    d2 += f[g * 8 + 4]; r2 += f[g * 8 + 5];
                }
                if (cm[3] > 0) { com_[0] = (float)(cm[0] / cm[3]); com_[1] = (float)(cm[1] / cm[3]); com_[2] = (float)(cm[2] / cm[3]); }
                const float* cr = (const float*)((const char*)m.pData + 128 * 32);
                for (int g = 0; g < 2; ++g) for (int k = 0; k < 3; ++k) core_[g][k] = cr[g * 4 + k];
                const int denom = std::max(1, readN_);
                drift_ = (float)std::sqrt(d2 / denom);
                rmsR_ = (float)std::sqrt(r2 / std::max(1, ic_.M)); haveCom_ = true;
                ctx->Unmap(staging_, 0);
                readPending_ = false;
            }
        }
        if (readPending_ || ++readTick_ < 6) return;
        if (!cmp && follow_ == 0 && !autoFrame_) return;
        readTick_ = 0;
        const int M = ic_.M, S = std::min(8192, ic_.N - M), stride = S > 0 ? std::max(1, (ic_.N - M) / S) : 1;
        const int T = M + S, groups = (T + 255) / 256;
        if (groups > 128) return;
        StatCB sc = { (uint32_t)M, (uint32_t)ic_.N, (uint32_t)S, (uint32_t)stride };
        cbStat_.Update(ctx, sc);
        Uni& B = uni_[cmp ? 1 : 0];
        Demos::Dispatch(ctx, csStat_, { { uni_[0].pos.srv, B.pos.srv }, { partial_.uav }, { cbStat_.buf }, {} }, (UINT)T, 1, 1, 256, 1, 1);
        D3D11_BOX box = { 0, 0, 0, (UINT)groups * 32, 1, 1 };
        ctx->CopySubresourceRegion(staging_, 0, 0, 0, 0, partial_.buf, 0, &box);
        for (int g = 0; g < 2; ++g) {
            const uint32_t ci = ic_.cores[std::min(g, std::max(0, ic_.nGal - 1))];
            D3D11_BOX cb = { ci * 16u, 0, 0, ci * 16u + 16u, 1, 1 };
            ctx->CopySubresourceRegion(staging_, 0, 128 * 32 + g * 16, 0, 0, uni_[0].pos.buf, 0, &cb);
        }
        readGroups_ = groups; readN_ = T; readPending_ = true;
    }

    // ------------------------------------------------------------------ members
    Demos::Context c_;
    Demos::AsyncShaders shSim_, shStat_, shRender_, shPost_;
    ID3D11ComputeShader *csKick_ = nullptr, *csAcc_ = nullptr, *csStat_ = nullptr, *csSplat_ = nullptr, *csResolve_ = nullptr, *csDown_ = nullptr, *csBlur_ = nullptr, *csTone_ = nullptr;
    Demos::ConstBuf<SimCB> cbSim_;
    Demos::ConstBuf<StatCB> cbStat_;
    Demos::ConstBuf<SplatCB> cbSplat_;
    Demos::ConstBuf<ResCB> cbRes_;
    Demos::ConstBuf<BlurCB> cbBlur_;
    Demos::ConstBuf<ToneCB> cbTone_;
    Demos::GpuTimer timer_;
    Uni uni_[2];
    Demos::PingPong hdr_;
    Demos::Tex2D g1_, g2_, s1_, s2_, out_, pal_;
    Demos::Buffer accum_, partial_;
    ID3D11Buffer* staging_ = nullptr;
    int tW_ = 0, tH_ = 0;
    bool failed_ = false, hasDoubles_ = false;

    // generation
    GalaxyIC::Result ic_, genRes_;
    std::thread gen_;
    std::atomic<bool> genDone_{ false }, genBusy_{ false };
    bool haveIc_ = false, regenPending_ = false, reupload_ = false, cmpActive_ = false;
    int genScenario_ = 0, icScenario_ = 0;
    double regenAt_ = 0, clock_ = 0;
    uint32_t seed_ = 7;
    int argSteps_ = 0, preRun_ = 0;

    // sim state
    float t_ = 0, simEps_ = 0.06f;
    double rate_ = 0;
    float drift_ = 0;
    float com_[3] = {}, core_[2][3] = {};
    bool haveCom_ = false, readPending_ = false;
    float rmsR_ = 0, zoomMul_ = 1.0f;
    int readTick_ = 0, readGroups_ = 0, readN_ = 1;

    // camera
    float yaw_ = 0.6f, pitch_ = 0.75f, camDist_ = 8.5f, tgt_[3] = {}, comTarget_[3] = {}, pitchT_ = NAN;
    double lastTouch_ = -10;
    bool panned_ = false;

    // settings
    int scenario_ = 0, massIdx_ = 2, tracers_ = 500000, subs_ = 2, precision_ = 0, palette_ = 0, colorMode_ = 0, bg_ = 1, follow_ = 0;
    float halo_ = 0.8f, eps_ = 0.06f, speed_ = 1.0f, bright_ = 1.0f, size_ = 1.0f, glow_ = 0.3f, exposure_ = 1.1f, trail_ = 0.0f, autoOrbit_ = 0.5f, res_ = 1.0f;
    bool autoFrame_ = true, compare_ = false, reversed_ = false, palDirty_ = true, freeze_ = false;
};

} // namespace

REGISTER_DEMO(4, "galaxy", GalaxyDemo);
