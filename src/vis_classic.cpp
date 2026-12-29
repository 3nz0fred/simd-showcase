#include "vis_pack.h"
#include "shader_cache.h"

#include <d3dcompiler.h>
#include <windows.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <future>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace {

const VisPackSceneDesc kClassicDescs[ClassicVisPack::kCount] = {
    { "Phosphor XY Lissajous", "CRT stereo XY oscilloscope with phosphor persistence.", "samples", "XY", 0xFF88FF66, VisCategory::Classic },
    { "MilkDrop Warp Deck",    "Per-pixel feedback warp field with neon waveform ribbons.", "pixels",  "MD", 0xFFFF88DD, VisCategory::Classic },
    { "Geiss Liquid Fire",     "Spreading plasma fire radiating from a central waveform.", "pixels",  "GF", 0xFF44AAFF, VisCategory::Classic },
    { "G-Force FlowField",     "Mathematical vector-field advection with morphing wavescapes.", "pixels", "FL", 0xFFFFCC44, VisCategory::Classic },
    { "Alchemy Ribbon Prism",  "Kaleidoscopic silk ribbons pulsing in mirrored radial bursts.", "pixels", "AL", 0xFFFF77AA, VisCategory::Classic },
    { "Magnetosphere",         "Magnetic dust swarming along 3D dipole field lines.", "particles", "MG", 0xFFFFBB66, VisCategory::Classic },
    { "Rack 64-Band LED",      "Studio 64-band segmented LED analyzer with peak-hold caps.", "bands", "EQ", 0xFF66EE88, VisCategory::Classic },
    { "Amiga Copper & Sine",   "Classic demoscene copper bars, plasma grids and starfield.", "pixels", "AM", 0xFF66DDFF, VisCategory::Classic },
    { "Spectrogram Waterfall", "Scrolling 3D isometric sonogram ridge terrain.", "rays", "WF", 0xFFDDAAFF, VisCategory::Classic },
    { "Psykedelia Mandala",    "Concentric kaleidoscopic oil-film rings expanding on beat.", "pixels", "PM", 0xFF88CCFF, VisCategory::Classic },
};

constexpr float kTau = 6.2831853071795864769f;

struct alignas(16) ClassicCb {
    float    res[2];
    float    time;
    float    dt;

    float    bass;
    float    mid;
    float    treble;
    float    level;

    float    beat;
    float    flux;
    float    centroid;
    float    quality;

    float    intensity;
    uint32_t frame;
    uint32_t hasPrev;
    uint32_t waterfallRow;

    float    phase[4];
    float    beatAcc;
    float    flashEnv;
    float    morph;
    float    sceneTime;

    float    spectrum[64];
    float    peakHold[64];
    float    waveL[256];
    float    waveR[256];
};
static_assert(sizeof(ClassicCb) == 2656, "ClassicCb size mismatch");
static_assert(sizeof(ClassicCb) % 16 == 0, "ClassicCb must be 16-byte aligned");

const char* const kCommonHlsl = R"(
cbuffer ClassicCb : register(b0) {
    float2 res; float time; float dt;
    float bass; float mid; float treble; float level;
    float beat; float flux; float specCentroid; float quality;
    float intensity; uint frame; uint hasPrev; uint waterfallRow;
    float4 phase;
    float beatAcc; float flashEnv; float morph; float sceneTime;
    float4 spec[16];
    float4 peak[16];
    float4 wL[64];
    float4 wR[64];
};

RWTexture2D<unorm float4> outTex : register(u0);
Texture2D<float4> prevTex : register(t0);
Texture2D<float> specHistory : register(t1);
SamplerState linClamp : register(s0);
SamplerState linMirror : register(s1);
SamplerState specSamp : register(s2);

static const float PI  = 3.14159265;
static const float TAU = 6.28318530;

float Spec(int i) { i = clamp(i, 0, 63); return spec[i >> 2][i & 3]; }
float Peak(int i) { i = clamp(i, 0, 63); return peak[i >> 2][i & 3]; }
float WaveL(int i) { i = clamp(i, 0, 255); return wL[i >> 2][i & 3]; }
float WaveR(int i) { i = clamp(i, 0, 255); return wR[i >> 2][i & 3]; }

float SpecSample(float u) {
    float x = saturate(u) * 63.0;
    int i = (int)x;
    return lerp(Spec(i), Spec(min(i + 1, 63)), frac(x));
}

float PeakSample(float u) {
    float x = saturate(u) * 63.0;
    int i = (int)x;
    return lerp(Peak(i), Peak(min(i + 1, 63)), frac(x));
}

float WaveLSample(float u) {
    float x = saturate(u) * 255.0;
    int i = (int)x;
    return lerp(WaveL(i), WaveL(min(i + 1, 255)), frac(x));
}

float WaveRSample(float u) {
    float x = saturate(u) * 255.0;
    int i = (int)x;
    return lerp(WaveR(i), WaveR(min(i + 1, 255)), frac(x));
}

float3 Pal(float t, float3 d) {
    return 0.5 + 0.5 * cos(TAU * (t + d));
}

float3 Hsv2Rgb(float3 c) {
    float4 K = float4(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
    float3 p = abs(frac(c.xxx + K.xyz) * 6.0 - K.www);
    return c.z * lerp(K.xxx, saturate(p - K.xxx), c.y);
}

float3 HueRotate(float3 c, float h) {
    const float3 k = 0.57735027;
    float ch = cos(h * TAU), sh = sin(h * TAU);
    return c * ch + cross(k, c) * sh + k * dot(k, c) * (1.0 - ch);
}

float2 Rot2(float2 p, float a) {
    float c = cos(a), s = sin(a);
    return float2(p.x * c - p.y * s, p.x * s + p.y * c);
}

float SafeAtan2(float y, float x) {
    return (abs(x) + abs(y) > 1e-12) ? atan2(y, x) : 0.0;
}

uint HashU(uint x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

float Hash12(float2 p) {
    uint h = HashU((uint)(p.x * 131.0 + 4096.0) * 73856093u ^ (uint)(p.y * 197.0 + 4096.0) * 19349663u);
    return (h & 0xffffu) / 65535.0;
}

float Noise2(float2 p) {
    float2 i = floor(p), f = frac(p);
    float2 u = f * f * (3.0 - 2.0 * f);
    float a = Hash12(i);
    float b = Hash12(i + float2(1.0, 0.0));
    float c = Hash12(i + float2(0.0, 1.0));
    float d = Hash12(i + float2(1.0, 1.0));
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

float Fbm(float2 p) {
    float s = 0.0, a = 0.5;
    [unroll] for (int i = 0; i < 4; ++i) {
        s += a * Noise2(p);
        p = Rot2(p * 2.03, 0.6) + float2(13.1, 7.7);
        a *= 0.5;
    }
    return s;
}

float SdSeg2(float2 p, float2 a, float2 b, out float segLen) {
    float2 pa = p - a, ba = b - a;
    float l2 = dot(ba, ba);
    segLen = sqrt(l2);
    float h = saturate(dot(pa, ba) / max(l2, 1e-7));
    float2 d = pa - ba * h;
    return dot(d, d);
}

void WriteOut(uint2 pix, float3 col) {
    if (any(isnan(col)) || any(isinf(col))) col = 0.0;
    uint h = HashU(pix.x * 374761393u + pix.y * 668265263u + frame * 1442695041u);
    float dither = ((h & 255u) / 255.0 - 0.5) * (1.0 / 255.0);
    outTex[pix] = float4(saturate(col + dither), 1.0);
}
)";

// 0: Phosphor XY Lissajous
const char* const kShaderLissajous = R"(
[numthreads(8, 8, 1)]
void CSLissajous(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float2 uv = (float2(id.xy) + 0.5) / res;
    float aspect = res.x / res.y;

    // Subtle CRT barrel curvature
    float2 c = uv * 2.0 - 1.0;
    float r2 = dot(c, c);
    float2 crtUv = c * (1.0 + 0.055 * r2) * 0.5 + 0.5;
    float2 p = (crtUv - 0.5) * float2(aspect, 1.0);

    // CRT glass mask
    float2 edge = abs(crtUv - 0.5) * 2.0;
    float bezel = smoothstep(1.0, 0.96, max(edge.x, edge.y));

    // Phosphor persistence from previous frame (dual-stage decay: fast cyan-white, slower emerald)
    float3 prev = 0.0;
    if (hasPrev != 0) {
        float2 px = 1.25 / res;
        float3 pC = prevTex.SampleLevel(linClamp, crtUv, 0).rgb;
        float3 pB = (prevTex.SampleLevel(linClamp, crtUv + float2(px.x, 0.0), 0).rgb
                   + prevTex.SampleLevel(linClamp, crtUv - float2(px.x, 0.0), 0).rgb
                   + prevTex.SampleLevel(linClamp, crtUv + float2(0.0, px.y), 0).rgb
                   + prevTex.SampleLevel(linClamp, crtUv - float2(0.0, px.y), 0).rgb) * 0.25;
        prev = lerp(pC, pB, 0.28);
        float decay = lerp(0.84, 0.915, saturate(quality));
        prev *= float3(decay * 0.88, decay * 0.995, decay * 0.94);
        prev = max(prev - 0.0028, 0.0);
    }

    // Engraved Tektronix graticule & dark P31 background
    float3 bg = float3(0.006, 0.020, 0.014) * (1.0 - 0.35 * r2);
    float2 gridPos = p * 5.0;
    float2 gLine = abs(frac(gridPos + 0.5) - 0.5) * (res.y / 5.0);
    float grid = exp(-min(gLine.x, gLine.y) * 1.4);
    float axis = exp(-min(abs(p.x), abs(p.y)) * res.y * 0.85);
    float ticksX = (abs(p.y) < 0.012) ? exp(-abs(frac(p.x * 25.0 + 0.5) - 0.5) * res.y * 0.05) : 0.0;
    float ticksY = (abs(p.x) < 0.012) ? exp(-abs(frac(p.y * 25.0 + 0.5) - 0.5) * res.y * 0.05) : 0.0;
    bg += float3(0.025, 0.095, 0.065) * (grid * 0.28 + axis * 0.55 + (ticksX + ticksY) * 0.45);

    // Stereo XY trace with electron-beam dwell brightness
    float amp = 0.42 + 0.12 * intensity + 0.08 * level * intensity + 0.05 * flashEnv * intensity;
    int stepN = (quality > 0.55) ? 255 : 127;
    int stride = (quality > 0.55) ? 1 : 2;

    float minD2 = 1e9;
    float bestWeight = 0.0;
    float traceAccum = 0.0;
    float haloAccum = 0.0;

    float2 aPt = float2(WaveL(0), WaveR(0)) * amp;
    // Slight 45-degree stereo M/S rotation option blended slowly with time for living Lissajous feel
    float rotA = 0.12 * sin(phase.x * 0.35);
    aPt = Rot2(aPt, rotA);

    [loop] for (int i = 1; i <= stepN; ++i) {
        int idx = min(i * stride, 255);
        float2 bPt = Rot2(float2(WaveL(idx), WaveR(idx)) * amp, rotA);
        float segLen;
        float d2 = SdSeg2(p, aPt, bPt, segLen);
        float dwell = 1.0 / (0.012 + segLen * 32.0);
        if (d2 < minD2) {
            minD2 = d2;
            bestWeight = dwell;
        }
        // Soft additive glow near trace segments
        if (d2 < 0.0025) {
            traceAccum += exp(-d2 * 16000.0) * saturate(dwell * 0.055);
            haloAccum += exp(-d2 * 1500.0) * saturate(dwell * 0.035);
        }
        aPt = bPt;
    }

    float beamBoost = 0.85 + 0.65 * intensity + 0.55 * flashEnv * intensity + 0.4 * flux;
    float core = exp(-minD2 * 38000.0) * saturate(bestWeight * 0.05) + traceAccum * 0.45;
    float bloom = exp(-minD2 * 1800.0) * 0.55 + haloAccum * 0.35 + exp(-minD2 * 180.0) * 0.14;

    float3 phosCol = lerp(float3(0.08, 1.00, 0.52), float3(0.15, 0.95, 1.00), saturate(specCentroid * 0.85 + 0.25 * treble));
    float3 hotCore = float3(0.85, 1.00, 0.94);
    float3 traceCol = phosCol * bloom * beamBoost + hotCore * core * beamBoost;

    // Combine background, phosphor persistence, and live electron beam
    float3 col = bg + max(prev, 0.0) * 0.92 + traceCol;

    // Subtle CRT scanlines & curved glass vignette
    float scan = 0.93 + 0.07 * sin(crtUv.y * res.y * PI);
    float vig = saturate(1.0 - 0.38 * r2);
    col = col * scan * vig * bezel;

    // Tone map softly to preserve crisp white core without hard clipping
    col = col / (1.0 + col * 0.20);
    WriteOut(id.xy, col);
}
)";

// 1: MilkDrop Warp Deck
const char* const kShaderMilkDrop = R"(
[numthreads(8, 8, 1)]
void CSMilkDrop(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float aspect = res.x / res.y;
    float2 uv = (float2(id.xy) + 0.5) / res;
    float2 p = (uv - 0.5) * float2(aspect, 1.0);
    float r = length(p);
    float a = SafeAtan2(p.y, p.x);

    // Morph smoothly between polar vortex, radial ripple, and kaleidoscopic mirror warp
    float m0 = 0.5 + 0.5 * sin(morph * 0.7);
    float m1 = 0.5 + 0.5 * cos(morph * 0.53);
    float zoom = 0.972 - 0.024 * bass * intensity - 0.015 * flashEnv * intensity;
    float swirl = 0.016 * sin(phase.x + r * 4.5) + 0.012 * (mid - 0.3) * intensity;
    float ripple = 0.005 * sin(r * 22.0 - time * 3.5) * (0.3 + treble * intensity);

    float2 wp = float2(cos(a + swirl), sin(a + swirl)) * (r * zoom + ripple);
    wp += 0.003 * m0 * float2(sin(p.y * 12.0 + time * 1.9), cos(p.x * 12.0 - time * 1.6));

    // Subtle kaleidoscope fold in feedback UV
    float ka = SafeAtan2(wp.y, wp.x);
    float foldN = 6.0;
    float sector = TAU / foldN;
    float fka = abs(frac(ka / sector) - 0.5) * sector;
    float2 kwp = float2(cos(fka + phase.y * 0.25), sin(fka + phase.y * 0.25)) * length(wp);
    float2 warpP = lerp(wp, kwp, 0.14 * m1);

    float2 prevUv = warpP / float2(aspect, 1.0) + 0.5;
    float2 caDir = normalize(p + 1e-5) * (0.0025 + 0.006 * flashEnv * intensity);
    float3 prev = 0.0;
    if (hasPrev != 0) {
        prev.r = prevTex.SampleLevel(linMirror, prevUv + caDir, 0).r;
        prev.g = prevTex.SampleLevel(linMirror, prevUv, 0).g;
        prev.b = prevTex.SampleLevel(linMirror, prevUv - caDir, 0).b;
        prev = max(HueRotate(prev, 0.004 + 0.016 * mid + 0.025 * beat), 0.0);
        prev = max(prev * 0.945 - 0.002, 0.0);
    }

    // Multi-harmonic polar waveform ring
    float uAng = frac(a / TAU + time * 0.03);
    float w1 = WaveLSample(uAng);
    float w2 = WaveRSample(frac(uAng * 2.0 + 0.25));
    float sp = SpecSample(abs(frac(uAng * 2.0) * 2.0 - 1.0));
    float ringR = 0.22 + (0.09 * w1 + 0.04 * w2) * (0.5 + intensity) + 0.08 * sp * intensity + 0.04 * bass;
    float dRing = abs(r - ringR);
    float ringGlow = exp(-dRing * 120.0) * (0.8 + 0.9 * sp) + exp(-dRing * 22.0) * 0.25;
    float3 ringCol = Pal(uAng + phase.z * 0.3 + specCentroid * 0.4, float3(0.0, 0.33, 0.67));

    // Secondary Lissajous harmonic ribbon across deck
    float xU = saturate(p.x / aspect + 0.5);
    float ribY = 0.22 * WaveLSample(xU) * (0.6 + intensity) + 0.07 * sin(p.x * 7.0 + phase.y * 2.0) * mid;
    float dRib = abs(p.y - ribY);
    float ribGlow = exp(-dRib * 140.0) * (0.45 + 0.85 * level) + exp(-dRib * 24.0) * 0.16;
    float3 ribCol = Pal(xU * 0.8 - phase.z * 0.4 + 0.2, float3(0.55, 0.15, 0.85));

    // Beat starburst rays
    float rays = pow(max(0.5 + 0.5 * cos(a * 8.0 + phase.y), 0.0), 6.0) * exp(-r * 3.8);
    float3 burstCol = Pal(specCentroid + time * 0.1, float3(0.1, 0.4, 0.7)) * rays * (0.15 + 0.85 * flashEnv * intensity);

    float3 col = prev + ringCol * ringGlow * 0.55 + ribCol * ribGlow * 0.55 + burstCol;
    col = col / (1.0 + col * 0.22);
    WriteOut(id.xy, col);
}
)";

// 2: Geiss Liquid Fire
const char* const kShaderGeissFire = R"(
[numthreads(8, 8, 1)]
void CSGeissFire(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float aspect = res.x / res.y;
    float2 uv = (float2(id.xy) + 0.5) / res;
    float2 p = (uv - 0.5) * float2(aspect, 1.0);
    float r = length(p);

    // Outward radial push + upward buoyancy + curl-like flame flicker
    float2 outDir = (r > 1e-4) ? (p / r) : float2(0.0, 0.0);
    float2 turb = float2(
        sin(p.y * 15.0 + time * 4.2) * cos(p.x * 9.0 - time * 2.1),
        cos(p.x * 13.0 - time * 3.7) * sin(p.y * 11.0 + time * 2.6)
    );
    float2 vel = outDir * (0.0055 + 0.007 * bass * intensity)
               + float2(0.0, -0.0040 - 0.003 * level) // uv.y=0 is top, so -y rises upward on screen!
               + turb * (0.0030 + 0.004 * treble * intensity);

    float2 sampleUv = uv - vel;
    float3 firePrev = 0.0;
    if (hasPrev != 0) {
        float2 px = 1.6 / res;
        float3 c0 = prevTex.SampleLevel(linClamp, sampleUv, 0).rgb;
        float3 c1 = prevTex.SampleLevel(linClamp, sampleUv + float2( px.x,  0.0), 0).rgb;
        float3 c2 = prevTex.SampleLevel(linClamp, sampleUv + float2(-px.x,  0.0), 0).rgb;
        float3 c3 = prevTex.SampleLevel(linClamp, sampleUv + float2( 0.0,  px.y), 0).rgb;
        float3 c4 = prevTex.SampleLevel(linClamp, sampleUv + float2( 0.0, -px.y), 0).rgb;
        firePrev = c0 * 0.44 + (c1 + c2 + c3 + c4) * 0.14;
        // Spectral cooling: blue cools fastest, then green, then crimson red
        firePrev *= float3(0.968, 0.942, 0.895);
        firePrev = max(firePrev - 0.0032, 0.0);
    }

    // Central horizontal + arched stereo waveform plasma igniter
    float uX = saturate(uv.x);
    float wLVal = WaveLSample(uX);
    float wRVal = WaveRSample(uX);
    float spVal = SpecSample(abs(uX * 2.0 - 1.0));
    float yWave = (wLVal * 0.65 + wRVal * 0.35) * (0.18 + 0.24 * intensity) + 0.03 * sin(p.x * 8.0 + time * 5.0) * bass;
    float dWave = abs(p.y - yWave);
    float dCore2 = abs(p.y + yWave * 0.55);

    float spark = Noise2(p * 28.0 - float2(0.0, -time * 9.0));
    float heat = exp(-dWave * 95.0) * (0.85 + 0.8 * intensity + 0.6 * flashEnv)
               + exp(-dWave * 22.0) * (0.28 + 0.45 * spVal)
               + exp(-dCore2 * 130.0) * (0.35 + 0.5 * treble * intensity)
               + smoothstep(0.72, 0.98, spark) * exp(-r * 3.5) * (0.15 + 0.7 * flux * intensity);

    // Classic Geiss hot fire palette: black -> crimson -> amber -> white-gold
    float3 igniteCol = lerp(float3(0.85, 0.10, 0.02), float3(1.00, 0.55, 0.08), saturate(heat * 1.4));
    igniteCol = lerp(igniteCol, float3(1.00, 0.96, 0.80), saturate((heat - 0.55) * 2.0));

    float3 col = firePrev + igniteCol * saturate(heat) * 0.75;
    // Subtle deep ember ambient
    col += float3(0.025, 0.003, 0.002) * exp(-r * 2.2) * (0.5 + bass);
    col = col / (1.0 + col * 0.18);
    WriteOut(id.xy, col);
}
)";

// 3: G-Force FlowField
const char* const kShaderGForce = R"(
float2 FlowFieldVec(float2 p, float m, float ph) {
    float r = length(p) + 1e-4;
    float a = SafeAtan2(p.y, p.x);
    float2 v0 = float2(-p.y, p.x) * 0.65 + p * (0.35 * sin(r * 4.0 - ph));
    float2 v1 = float2(p.x * p.x - p.y * p.y, 2.0 * p.x * p.y) * 1.1;
    float2 v2 = float2(sin(p.y * 5.2 + ph), cos(p.x * 5.2 - ph * 0.8)) * 0.6;
    float2 v3 = float2(cos(a * 3.0 + r * 5.0), sin(a * 3.0 - r * 5.0)) * 0.55;
    float w0 = saturate(1.0 - abs(frac(m * 0.25) * 4.0 - 0.5) * 1.5);
    float w1 = saturate(1.0 - abs(frac(m * 0.25) * 4.0 - 1.5) * 1.5);
    float w2 = saturate(1.0 - abs(frac(m * 0.25) * 4.0 - 2.5) * 1.5);
    float w3 = saturate(1.0 - abs(frac(m * 0.25) * 4.0 - 3.5) * 1.5);
    float ws = max(w0 + w1 + w2 + w3, 1e-4);
    return (v0 * w0 + v1 * w1 + v2 * w2 + v3 * w3) / ws;
}

[numthreads(8, 8, 1)]
void CSGForce(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float aspect = res.x / res.y;
    float2 uv = (float2(id.xy) + 0.5) / res;
    float2 p = (uv - 0.5) * float2(aspect, 1.0);

    // 2-step Runge-Kutta (midpoint) vector field advection
    float stepScale = (0.0065 + 0.005 * level * intensity) * (0.7 + 0.6 * quality);
    float2 v1 = FlowFieldVec(p, morph, phase.x);
    float2 pMid = p - v1 * stepScale * 0.5;
    float2 v2 = FlowFieldVec(pMid, morph, phase.x);
    float2 advP = p - v2 * stepScale;
    float2 advUv = advP / float2(aspect, 1.0) + 0.5;

    float3 prev = 0.0;
    if (hasPrev != 0) {
        float2 px = 1.0 / res;
        prev = prevTex.SampleLevel(linMirror, advUv, 0).rgb * 0.7
             + prevTex.SampleLevel(linMirror, advUv + v2 * px * 2.0, 0).rgb * 0.3;
        prev = max(HueRotate(prev, 0.002 + 0.006 * specCentroid) * 0.962 - 0.002, 0.0);
    }

    // Silky multi-band wavescapes
    float uX = saturate(uv.x);
    float wL = WaveLSample(uX);
    float wR = WaveRSample(uX);
    float sp = SpecSample(abs(uX * 2.0 - 1.0));

    float yBass = 0.14 * sin(p.x * 3.5 + phase.x) * (0.4 + bass * intensity) + 0.10 * wL;
    float yMid  = 0.18 * wR * (0.5 + intensity) + 0.06 * cos(p.x * 7.0 - phase.y) * mid;
    float yTreb = 0.09 * (wL - wR) * (0.6 + treble * intensity) + 0.12 * (sp - 0.3) * sin(p.x * 16.0 + time * 4.0);

    float d0 = abs(p.y - yBass);
    float d1 = abs(p.y - yMid);
    float d2 = abs(p.y - yTreb);

    float3 c0 = Pal(uX * 0.5 + phase.z * 0.2, float3(0.05, 0.25, 0.65)) * (exp(-d0 * 140.0) + 0.22 * exp(-d0 * 24.0));
    float3 c1 = Pal(uX * 0.5 + phase.z * 0.2 + 0.33, float3(0.15, 0.45, 0.85)) * (exp(-d1 * 160.0) + 0.20 * exp(-d1 * 28.0));
    float3 c2 = Pal(uX * 0.5 + phase.z * 0.2 + 0.66, float3(0.30, 0.60, 0.95)) * (exp(-d2 * 190.0) * (0.4 + flux));

    float3 waves = (c0 + c1 + c2) * (0.55 + 0.65 * intensity + 0.35 * flashEnv);
    float3 col = prev + waves * 0.62;
    col = col / (1.0 + col * 0.20);
    WriteOut(id.xy, col);
}
)";

// 4: Alchemy Ribbon Prism
const char* const kShaderAlchemy = R"(
[numthreads(8, 8, 1)]
void CSAlchemy(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float aspect = res.x / res.y;
    float2 uv = (float2(id.xy) + 0.5) / res;
    float2 p = (uv - 0.5) * float2(aspect, 1.0);
    float r = length(p);
    float a = SafeAtan2(p.y, p.x);

    // Subtle expanding feedback echo in the deep void
    float3 prev = 0.0;
    if (hasPrev != 0) {
        float2 eP = Rot2(p * (0.985 - 0.012 * bass), 0.008 * sin(phase.y * 0.5));
        prev = prevTex.SampleLevel(linClamp, eP / float2(aspect, 1.0) + 0.5, 0).rgb;
        prev = max(prev * 0.86 - 0.003, 0.0);
    }

    // 6-way / 8-way kaleidoscopic mirror fold
    float sym = (sin(morph * 0.4) > 0.0) ? 8.0 : 6.0;
    float sector = TAU / sym;
    float ka = abs(frac((a + phase.y * 0.18) / sector) - 0.5) * sector;
    float2 kp = float2(cos(ka), sin(ka)) * r;

    // Sweeping translucent silk ribbons in folded space
    float3 ribbonSum = 0.0;
    int numRibbons = (quality > 0.5) ? 6 : 4;
    [loop] for (int i = 0; i < numRibbons; ++i) {
        float fi = (float)i;
        float tOff = phase.x * (0.6 + 0.15 * fi) + fi * 1.15;
        float sp = SpecSample(fi / 6.0);
        float wSample = WaveLSample(saturate(kp.x * 1.3 + 0.1 * fi));
        float curve = (0.10 + 0.075 * fi) * sin(kp.x * (5.5 + fi * 1.3) + tOff)
                    + 0.06 * cos(r * 7.0 - phase.z * 2.0 + fi) * (0.4 + mid * intensity)
                    + 0.08 * wSample * (0.4 + intensity);
        float d = abs(kp.y - curve);
        float width = 0.006 + 0.012 * sp * intensity + 0.008 * flashEnv;
        float silk = exp(-d / max(width, 0.002)) * (0.65 + 0.85 * sp)
                   + exp(-d * 180.0) * 0.45;
        float3 tint = Pal(fi * 0.16 + kp.x * 0.5 + phase.z * 0.25 + specCentroid * 0.3, float3(0.0, 0.28, 0.62));
        ribbonSum += tint * silk * 0.42;
    }

    // Prismatic beat & flux flare
    float flare = exp(-r * (4.5 - 1.5 * flashEnv)) * (0.15 + 0.9 * flashEnv * intensity + 0.6 * flux);
    float3 flareCol = Pal(ka / sector + time * 0.15, float3(0.2, 0.5, 0.8)) * flare;

    float3 col = float3(0.008, 0.006, 0.018) * exp(-r * 1.5) + prev + ribbonSum + flareCol;
    col = col / (1.0 + col * 0.28);
    WriteOut(id.xy, col);
}
)";

// 5: Magnetosphere
const char* const kShaderMagnetosphere = R"(
[numthreads(8, 8, 1)]
void CSMagnetosphere(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float aspect = res.x / res.y;
    float2 uv = (float2(id.xy) + 0.5) / res;
    float2 p = (uv - 0.5) * float2(aspect, 1.0);
    float rScreen = length(p);

    // Soft rotational trail persistence
    float3 prev = 0.0;
    if (hasPrev != 0) {
        float2 drift = Rot2(p * 0.992, 0.005 * (0.4 + level));
        prev = prevTex.SampleLevel(linClamp, drift / float2(aspect, 1.0) + 0.5, 0).rgb;
        prev = max(prev * 0.86 - 0.003, 0.0);
    }

    // 3D dipole frame orientation
    float yaw = phase.x * 0.45;
    float pitch = 0.38 * sin(phase.y * 0.35);
    float cy = cos(yaw), sy = sin(yaw);
    float cp = cos(pitch), sp = sin(pitch);

    // Transform screen ray into dipole space (orthographic + mild perspective feel)
    float3 q = float3(p.x, p.y, 0.0);
    // Rotate p around dipole tilt to sample field lines analytically
    float3 col = float3(0.004, 0.006, 0.016) * exp(-rScreen * 1.4);

    // Core star + pulsing corona
    float coreR = 0.055 + 0.025 * bass * intensity + 0.02 * flashEnv;
    float coreGlow = exp(-rScreen / max(coreR, 0.02)) * (1.2 + 0.8 * flashEnv)
                   + exp(-rScreen * rScreen * 420.0) * 1.6;
    float3 windTint = lerp(float3(1.0, 0.45, 0.15), float3(0.25, 0.78, 1.0), specCentroid);
    float3 coreCol = lerp(windTint, float3(1.0, 0.95, 0.88), exp(-rScreen * 14.0));
    col += coreCol * coreGlow * 0.55;

    // 3D dipole field lines: r = L * sin^2(theta) across azimuthal planes
    int nPlanes = (quality > 0.5) ? 6 : 4;
    int nShells = 2;
    float lineAccum = 0.0;
    float3 lineColAcc = 0.0;

    [loop] for (int pl = 0; pl < nPlanes; ++pl) {
        float phi = (float)pl * (PI / nPlanes) + yaw;
        float3 nPlane = float3(cos(phi), 0.0, sin(phi));
        // Apply pitch around X
        nPlane = float3(nPlane.x, nPlane.y * cp - nPlane.z * sp, nPlane.y * sp + nPlane.z * cp);
        // Project screen point onto this 3D plane along Z
        float denom = (abs(nPlane.z) > 0.15) ? nPlane.z : (nPlane.z >= 0.0 ? 0.15 : -0.15);
        float zHit = -(p.x * nPlane.x + p.y * nPlane.y) / denom;
        float3 p3 = float3(p.x, p.y, zHit);
        // Un-pitch to local dipole coordinates
        float3 d3 = float3(p3.x, p3.y * cp + p3.z * sp, -p3.y * sp + p3.z * cp);
        float rr = length(d3);
        float sinTh = length(d3.xz) / max(rr, 1e-4);
        float depthFade = exp(-abs(zHit) * 0.65);

        [unroll] for (int sh = 0; sh < nShells; ++sh) {
            float L = (sh == 0 ? 0.36 : 0.60) * (1.0 + 0.10 * bass * intensity);
            float rIdeal = L * sinTh * sinTh;
            float dist = abs(rr - rIdeal) * (1.0 + 0.5 * abs(zHit));
            float thAng = SafeAtan2(length(d3.xz), d3.y);
            float bandVal = SpecSample(frac(thAng / PI));
            float arc = exp(-dist * 110.0) * (0.28 + 0.9 * bandVal * intensity) * depthFade;
            float3 aCol = lerp(windTint, Pal(sh * 0.35 + phi * 0.15 + specCentroid * 0.5, float3(0.0, 0.3, 0.6)), 0.55);
            lineColAcc += aCol * arc * 0.55;
        }
    }
    col += lineColAcc;

    // Luminous magnetic dust & glowing orbs swarming along 3D dipole field lines
    int nOrbs = (quality > 0.6) ? 44 : 24;
    [loop] for (int k = 0; k < nOrbs; ++k) {
        float fk = (float)k;
        float phi = fk * 2.39996 + yaw; // golden angle azimuth
        float speed = (0.45 + 0.35 * Hash12(float2(fk, 1.0))) * (0.6 + 0.9 * level + 0.6 * flux);
        float th = frac(Hash12(float2(fk, 2.0)) + time * speed * 0.28) * (PI - 0.3) + 0.15;
        float L = 0.28 + 0.42 * Hash12(float2(fk, 3.0)) + 0.08 * Spec(k % 64) * intensity;
        float sinT = sin(th);
        float rOrb = L * sinT * sinT;
        float3 o3 = float3(rOrb * sinT * cos(phi), rOrb * cos(th), rOrb * sinT * sin(phi));
        // Pitch dipole
        o3 = float3(o3.x, o3.y * cp - o3.z * sp, o3.y * sp + o3.z * cp);
        float persp = 1.0 / (1.0 + o3.z * 0.45);
        float2 o2 = o3.xy * persp;
        float d2 = dot(p - o2, p - o2);
        float size = (0.000018 + 0.000035 * Spec(k % 64) * intensity) * persp * persp;
        float orbGlow = exp(-d2 / size) * 0.9 + exp(-d2 / (size * 8.0)) * 0.25;
        float3 oCol = lerp(windTint, Pal(fk * 0.07 + specCentroid, float3(0.1, 0.4, 0.75)), 0.5);
        col += oCol * orbGlow * saturate(persp * 0.85);
    }

    col = max(col, 0.0) * 0.75 + prev * 0.82;
    col = col / (1.0 + col * 0.24);
    WriteOut(id.xy, col);
}
)";

// 6: Rack 64-Band LED
const char* const kShaderRackLED = R"(
float3 LedBandColor(float hNorm) {
    float3 green = float3(0.08, 0.98, 0.38);
    float3 amber = float3(1.00, 0.76, 0.08);
    float3 red   = float3(1.00, 0.14, 0.20);
    float3 c = lerp(green, amber, smoothstep(0.50, 0.72, hNorm));
    return lerp(c, red, smoothstep(0.76, 0.92, hNorm));
}

float3 EvalRackPanel(float2 bUv, float2 panelPx) {
    // 64 columns, 24 LED cells per column
    float colF = bUv.x * 64.0;
    int band = clamp((int)floor(colF), 0, 63);
    float cellX = frac(colF);

    float rowF = bUv.y * 24.0;
    int row = clamp((int)floor(rowF), 0, 23);
    float cellY = frac(rowF);

    // Crisp LED capsule geometry inside each cell
    float2 dBox = abs(float2(cellX, cellY) - 0.5) - float2(0.34, 0.34);
    float sdf = length(max(dBox, 0.0)) + min(max(dBox.x, dBox.y), 0.0);
    float mask = smoothstep(0.07, -0.02, sdf);

    float val = saturate(Spec(band) * (0.75 + 0.55 * intensity));
    float pk  = saturate(Peak(band) * (0.75 + 0.55 * intensity));

    float rowNorm = ((float)row + 0.5) / 24.0;
    float lit = step(rowNorm, val + 0.01);
    int peakRow = clamp((int)floor(pk * 23.99), 0, 23);
    float isPeak = (row == peakRow && pk > 0.02) ? 1.0 : 0.0;

    float3 ledCol = LedBandColor(rowNorm);
    float innerHot = exp(-dot(float2(cellX, cellY) - 0.5, float2(cellX, cellY) - 0.5) * 8.0);
    float3 activeRgb = ledCol * (0.75 + 0.55 * innerHot) * (1.0 + 0.25 * flashEnv);
    float3 peakRgb = lerp(ledCol, float3(0.95, 0.98, 1.0), 0.65) * 1.35;

    // Unlit smoked-glass LED cell + subtle neighbor bleed
    float3 unlitRgb = ledCol * 0.045 + float3(0.015, 0.018, 0.022);
    float bleed = exp(-abs(rowNorm - val) * 12.0) * val * 0.16;

    float3 cellRgb = unlitRgb + ledCol * bleed;
    if (lit > 0.5) cellRgb = activeRgb;
    if (isPeak > 0.5) cellRgb = max(cellRgb, peakRgb);

    // Subtle dB horizontal guide lines behind cells
    float dbGrid = exp(-abs(frac(bUv.y * 4.0) - 0.5) * panelPx.y * 0.25) * 0.04;
    return cellRgb * mask + float3(0.015, 0.020, 0.026) * (1.0 - mask) + float3(0.04, 0.06, 0.08) * dbGrid;
}

[numthreads(8, 8, 1)]
void CSRackLED(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float2 uv = (float2(id.xy) + 0.5) / res;

    // Rack unit occupies y in [0.18, 0.72] (top-down UV: 0=top, 1=bottom), desk reflection in [0.72, 1.0]
    float2 panelMin = float2(0.08, 0.22);
    float2 panelMax = float2(0.92, 0.68);
    float2 rackMin  = float2(0.04, 0.17);
    float2 rackMax  = float2(0.96, 0.73);

    // Brushed aluminum chassis texture
    float brush = Noise2(float2(uv.x * 40.0, uv.y * 380.0)) * 0.022;
    float3 metal = float3(0.055, 0.060, 0.070) + brush;

    float3 col = float3(0.012, 0.014, 0.018);

    if (uv.x >= rackMin.x && uv.x <= rackMax.x && uv.y >= rackMin.y && uv.y <= rackMax.y) {
        // Beveled rack chassis
        float topBevel = smoothstep(0.012, 0.0, uv.y - rackMin.y) * 0.06;
        float botBevel = smoothstep(0.012, 0.0, rackMax.y - uv.y) * -0.03;
        col = metal + topBevel + botBevel;

        // Rack mount hex screws
        float2 screwOff[4] = {
            float2(0.058, 0.21), float2(0.942, 0.21),
            float2(0.058, 0.69), float2(0.942, 0.69)
        };
        [unroll] for (int s = 0; s < 4; ++s) {
            float2 sd = (uv - screwOff[s]) * float2(res.x / res.y, 1.0);
            float sr = length(sd);
            if (sr < 0.018) {
                col = lerp(float3(0.22, 0.24, 0.28), float3(0.04, 0.04, 0.05), smoothstep(0.006, 0.017, sr));
            }
        }

        // Recessed smoked glass LED panel
        if (uv.x >= panelMin.x && uv.x <= panelMax.x && uv.y >= panelMin.y && uv.y <= panelMax.y) {
            float2 pUv = float2((uv.x - panelMin.x) / (panelMax.x - panelMin.x),
                                1.0 - (uv.y - panelMin.y) / (panelMax.y - panelMin.y));
            col = EvalRackPanel(pUv, res * (panelMax - panelMin));
            // Subtle glass sheen across panel
            float sheen = smoothstep(0.55, 0.0, pUv.y + pUv.x * 0.35) * 0.035;
            col += float3(0.7, 0.85, 1.0) * sheen;
        } else {
            // Inner bezel shadow
            float2 dIn = max(panelMin - uv, uv - panelMax);
            float rim = exp(-max(dIn.x, dIn.y) * 140.0);
            col *= (1.0 - 0.55 * rim);
        }
    } else if (uv.y > rackMax.y) {
        // Glossy studio desk reflection underneath
        float distY = (uv.y - rackMax.y) / (1.0 - rackMax.y);
        float reflUvY = rackMax.y - (uv.y - rackMax.y) * 0.85;
        float3 refl = 0.015;
        if (uv.x >= panelMin.x && uv.x <= panelMax.x && reflUvY >= panelMin.y && reflUvY <= panelMax.y) {
            float2 rUv = float2((uv.x - panelMin.x) / (panelMax.x - panelMin.x),
                                1.0 - (reflUvY - panelMin.y) / (panelMax.y - panelMin.y));
            // Multi-tap soft glossy reflection
            float3 r0 = EvalRackPanel(rUv, res * (panelMax - panelMin));
            float3 r1 = EvalRackPanel(rUv + float2( 0.004, 0.008), res * (panelMax - panelMin));
            float3 r2 = EvalRackPanel(rUv + float2(-0.004, 0.008), res * (panelMax - panelMin));
            refl = (r0 + r1 + r2) * 0.333 * 0.42;
        }
        float fresnel = exp(-distY * 3.8);
        col = float3(0.010, 0.012, 0.016) + refl * fresnel;
    } else {
        // Subtle studio wall backdrop gradient above rack
        col = lerp(float3(0.016, 0.020, 0.028), float3(0.008, 0.010, 0.014), uv.y / rackMin.y);
    }

    col = col / (1.0 + col * 0.15);
    WriteOut(id.xy, col);
}
)";

// 7: Amiga Copper & Sine
const char* const kShaderAmigaCopper = R"(
[numthreads(8, 8, 1)]
void CSAmigaCopper(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float aspect = res.x / res.y;
    float2 uv = (float2(id.xy) + 0.5) / res;
    float2 p = (uv - 0.5) * float2(aspect, 1.0);

    // 1. Amiga plasma interference backdrop (quantized in classic OCS/AGA bands)
    float2 pp = p * 5.0;
    float plasma = sin(pp.x + phase.x * 1.1)
                 + sin(pp.y * 1.3 - phase.y * 0.9)
                 + sin((pp.x + pp.y) * 0.9 + time * 1.4)
                 + sin(length(pp) * 1.6 - phase.z * 2.0);
    float qPlasma = floor((plasma * 0.25 + 0.5) * 14.0) / 14.0;
    float3 col = Pal(qPlasma * 0.45 + time * 0.04, float3(0.55, 0.65, 0.85)) * (0.12 + 0.10 * level);

    // 2. Beat-synced multi-layer starfield
    [unroll] for (int layer = 0; layer < 2; ++layer) {
        float fl = (float)layer;
        float spd = (0.35 + 0.35 * fl) * (1.0 + 1.5 * flashEnv);
        float2 suv = p * (14.0 + 12.0 * fl) + float2(time * spd * 3.0, 0.0);
        float2 cell = floor(suv);
        float2 f = frac(suv) - 0.5;
        float h = Hash12(cell + fl * 97.0);
        if (h > 0.955) {
            float tw = 0.6 + 0.4 * sin(time * 7.0 + h * 100.0);
            col += exp(-dot(f, f) * 48.0) * tw * float3(0.8, 0.9, 1.0);
        }
    }

    // 3. Multi-layer horizontal raster copper bars
    float rasterY = floor(uv.y * 240.0) / 240.0 - 0.5;
    [loop] for (int b = 0; b < 7; ++b) {
        float fb = (float)b;
        float yBar = 0.28 * sin(time * (1.35 + 0.18 * fb) + fb * 0.92 + phase.x * 0.4)
                   + 0.07 * cos(time * 2.8 - fb * 1.4) * (0.4 + bass * intensity);
        float barH = 0.030 + 0.010 * Spec(b * 8);
        float dBar = abs(rasterY - yBar);
        if (dBar < barH) {
            float u = dBar / barH; // 0 at center, 1 at edge
            float cyl = sqrt(max(1.0 - u * u, 0.0));
            float specHi = pow(cyl, 10.0);
            float3 baseBar = Pal(fb * 0.14 + time * 0.05, float3(0.0, 0.33, 0.67));
            float3 copper = baseBar * (0.25 + 0.85 * cyl) + float3(1.0, 0.98, 0.92) * specHi * 0.85;
            col = copper;
        }
    }

    // 4. Classic sine-wave audio ribbon
    float wVal = WaveLSample(saturate(uv.x)) * (0.12 + 0.10 * intensity);
    float dRib = abs(p.y - (-0.34 + wVal));
    col += float3(0.35, 0.95, 1.0) * exp(-dRib * 180.0) * (0.6 + 0.7 * level);

    // 5. 3D orbiting glossy vector-balls (bobs) sorted by Z
    float bestZ = 1e9;
    int nBalls = (quality > 0.5) ? 18 : 12;
    [loop] for (int i = 0; i < nBalls; ++i) {
        float fi = (float)i;
        float ang = fi * (TAU / nBalls) + phase.y * 0.9;
        float3 b3 = float3(
            0.34 * cos(ang) + 0.10 * cos(ang * 3.0 + time * 1.5),
            0.20 * sin(ang * 2.0 + phase.x * 0.7),
            0.34 * sin(ang) + 0.10 * sin(ang * 3.0 - time * 1.3)
        );
        // Rotate around X slightly
        float rx = 0.45 * sin(time * 0.6);
        b3 = float3(b3.x, b3.y * cos(rx) - b3.z * sin(rx), b3.y * sin(rx) + b3.z * cos(rx));
        float zCam = b3.z + 1.45;
        float persp = 1.15 / zCam;
        float2 b2 = b3.xy * persp;
        float rad = (0.042 + 0.022 * Spec((i * 3) % 64) * intensity + 0.010 * flashEnv) * persp;
        float2 dp = p - b2;
        float r2 = dot(dp, dp);
        if (r2 < rad * rad && zCam < bestZ) {
            bestZ = zCam;
            float nz = sqrt(max(rad * rad - r2, 0.0)) / rad;
            float3 n = normalize(float3(dp.x / rad, dp.y / rad, nz));
            float3 L = normalize(float3(-0.5, -0.6, 0.7));
            float diff = saturate(dot(n, L));
            float spc = pow(max(saturate(dot(reflect(-L, n), float3(0, 0, 1))), 0.0), 24.0);
            float3 ballC = Pal(fi / nBalls + specCentroid * 0.4, float3(0.05, 0.35, 0.70));
            col = ballC * (0.18 + 0.85 * diff) + float3(1.0, 0.98, 0.95) * spc * 0.9;
        }
    }

    col = col / (1.0 + col * 0.16);
    WriteOut(id.xy, col);
}
)";

// 8: Spectrogram Waterfall
const char* const kShaderWaterfall = R"(
float SampleHeight(float uFreq, float vAge) {
    // Map age [0..1] into the 256-row ring buffer (newest at waterfallRow - 1)
    float newest = ((float)waterfallRow - 0.5) / 256.0;
    float v = frac(newest - vAge * (250.0 / 256.0));
    return specHistory.SampleLevel(specSamp, float2(saturate(uFreq), v), 0);
}

[numthreads(8, 8, 1)]
void CSWaterfall(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float aspect = res.x / res.y;
    float2 uv = (float2(id.xy) + 0.5) / res;
    float2 scr = (uv - 0.5) * float2(aspect, 1.0);

    // 3D isometric / low-FOV perspective camera overlooking the sonogram terrain
    float3 ro = float3(-0.18 + 0.08 * sin(time * 0.35), 0.72, -1.08);
    float3 tgt = float3(0.04, 0.06, 0.45);
    float3 fw = normalize(tgt - ro);
    float3 rt = normalize(cross(float3(0.0, 1.0, 0.0), fw));
    float3 up = cross(fw, rt);
    float3 rd = normalize(fw * 1.45 + rt * scr.x - up * scr.y);

    // Sky / horizon backdrop
    float skyG = saturate(-scr.y + 0.45);
    float3 col = lerp(float3(0.012, 0.008, 0.032), float3(0.055, 0.025, 0.115), pow(skyG, 2.0));
    col += float3(0.18, 0.06, 0.28) * exp(-abs(scr.y + 0.18) * 14.0) * (0.4 + 0.6 * bass * intensity);

    // Raymarch heightfield box: x in [-0.75, 0.75], z in [0.0, 1.80]
    float t = 0.2;
    float tmax = 3.6;
    int steps = (quality > 0.5) ? 96 : 60;
    float dtStep = (tmax - t) / (float)steps;

    bool hit = false;
    float hitT = 0.0;
    float hitH = 0.0;
    float2 hitXZ = 0.0;

    [loop] for (int i = 0; i < steps; ++i) {
        float3 wp = ro + rd * t;
        if (wp.x >= -0.78 && wp.x <= 0.78 && wp.z >= 0.0 && wp.z <= 1.80) {
            float uFreq = (wp.x + 0.78) / 1.56;
            float vAge  = wp.z / 1.80;
            float h = SampleHeight(uFreq, vAge) * (0.42 + 0.34 * intensity);
            if (wp.y <= h) {
                // Binary refine surface crossing
                float t0 = t - dtStep, t1 = t;
                [unroll] for (int r = 0; r < 4; ++r) {
                    float tm = 0.5 * (t0 + t1);
                    float3 mp = ro + rd * tm;
                    float mh = SampleHeight((mp.x + 0.78) / 1.56, mp.z / 1.80) * (0.42 + 0.34 * intensity);
                    if (mp.y <= mh) t1 = tm; else t0 = tm;
                }
                float3 hp = ro + rd * t1;
                hit = true;
                hitT = t1;
                hitXZ = hp.xz;
                hitH = SampleHeight((hp.x + 0.78) / 1.56, hp.z / 1.80);
                break;
            }
        }
        t += dtStep;
    }

    if (hit) {
        float uFreq = (hitXZ.x + 0.78) / 1.56;
        float vAge  = hitXZ.y / 1.80;

        // Finite-difference normal for 3D ridge shading
        float eps = 0.014;
        float hx = SampleHeight(uFreq + eps, vAge) - SampleHeight(uFreq - eps, vAge);
        float hz = SampleHeight(uFreq, vAge + eps) - SampleHeight(uFreq, vAge - eps);
        float3 n = normalize(float3(-hx * 1.4, 2.0 * eps * 2.5, -hz * 1.4));
        float lit = 0.35 + 0.65 * saturate(dot(n, normalize(float3(-0.4, 0.85, -0.35))));

        // Sonogram palette: deep indigo -> cyan -> magenta -> hot gold-white
        float e = saturate(hitH * (0.9 + 0.5 * intensity));
        float3 cLow  = float3(0.04, 0.05, 0.22);
        float3 cMid  = float3(0.08, 0.82, 0.96);
        float3 cHigh = float3(1.00, 0.28, 0.76);
        float3 cPeak = float3(1.00, 0.94, 0.68);
        float3 surf = lerp(cLow, cMid, smoothstep(0.02, 0.35, e));
        surf = lerp(surf, cHigh, smoothstep(0.35, 0.72, e));
        surf = lerp(surf, cPeak, smoothstep(0.72, 1.00, e));

        // Isometric ridge grid + glowing elevation contour lines
        float freqLine = 1.0 - smoothstep(0.0, 0.14, abs(frac(uFreq * 64.0) - 0.5));
        float timeLine = 1.0 - smoothstep(0.0, 0.14, abs(frac(vAge * 48.0) - 0.5));
        float contour  = 1.0 - smoothstep(0.0, 0.10, abs(frac(e * 10.0) - 0.5));

        float3 ridgeCol = surf * lit + surf * (freqLine * 0.45 + timeLine * 0.35 + contour * 0.65);
        // Highlight newest front ridge
        float frontGlow = exp(-vAge * 26.0) * (0.5 + 0.8 * flashEnv);
        ridgeCol += float3(0.85, 0.95, 1.0) * frontGlow * 0.45;

        // Horizon atmospheric fade
        float fog = 1.0 - exp(-vAge * 2.4);
        col = lerp(ridgeCol, float3(0.045, 0.020, 0.095), fog);
    }

    col = col / (1.0 + col * 0.18);
    WriteOut(id.xy, col);
}
)";

// 9: Psykedelia Mandala
const char* const kShaderPsykedelia = R"(
[numthreads(8, 8, 1)]
void CSPsykedelia(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float aspect = res.x / res.y;
    float2 uv = (float2(id.xy) + 0.5) / res;
    float2 p = (uv - 0.5) * float2(aspect, 1.0);
    float r = length(p);
    float a = SafeAtan2(p.y, p.x);

    // Subtle dreamy feedback echo
    float3 prev = 0.0;
    if (hasPrev != 0) {
        float2 pPrev = Rot2(p * 0.985, 0.012);
        prev = prevTex.SampleLevel(linMirror, pPrev / float2(aspect, 1.0) + 0.5, 0).rgb;
        prev = max(prev * 0.45 - 0.002, 0.0);
    }

    // Radial beat shockwave rings expanding outward
    float shockWave = 0.0;
    float shockDisp = 0.0;
    [unroll] for (int w = 0; w < 3; ++w) {
        float phaseR = frac(beatAcc * 0.55 + (float)w * 0.333);
        float ringR = phaseR * 0.85;
        float dRing = abs(r - ringR);
        float env = (1.0 - phaseR) * (0.35 + 0.85 * flashEnv * intensity);
        shockWave += exp(-dRing * 55.0) * env;
        shockDisp += exp(-dRing * 28.0) * env * 0.04;
    }

    // Oil-on-water thin-film iridescence
    float2 oilP = p * (3.2 - shockDisp * 6.0) + float2(cos(phase.x * 0.4), sin(phase.y * 0.4)) * 0.4;
    float film = Fbm(oilP + Fbm(oilP * 1.4 + time * 0.25)) * 4.5 + r * 3.0 - time * 0.6 + shockDisp * 12.0;
    float3 oilCol = 0.5 + 0.5 * cos(film * float3(1.0, 1.32, 1.68) + float3(0.0, 2.1, 4.2) + specCentroid * TAU);
    float3 col = oilCol * (0.20 + 0.22 * level) * exp(-r * 0.9);

    // Concentric kaleidoscopic star polygons
    float3 mandala = 0.0;
    [unroll] for (int k = 0; k < 5; ++k) {
        float fk = (float)k;
        float nPts = 6.0 + 2.0 * (float)(k % 3);
        float dir = ((k & 1) == 0) ? 1.0 : -1.0;
        float rot = phase.y * 0.35 * dir + fk * 0.5;
        float sp = SpecSample(fk * 0.18 + 0.05);
        float baseR = 0.08 + fk * 0.085 + 0.03 * bass * intensity + shockDisp;
        float star = baseR * (1.0 + (0.22 + 0.24 * sp * intensity) * cos(nPts * (a + rot)));
        float dStar = abs(r - star);
        float glow = exp(-dStar * 130.0) * (0.7 + 0.9 * sp) + exp(-dStar * 22.0) * 0.22;
        float3 sCol = Pal(fk * 0.19 + a * (2.0 / TAU) + phase.z * 0.25, float3(0.05, 0.35, 0.70));
        mandala += sCol * glow;
    }

    // Center lotus jewel
    float jewel = exp(-r * 16.0) * (0.5 + 0.9 * flashEnv * intensity);
    float3 shockCol = Pal(r * 1.2 - time * 0.3, float3(0.1, 0.4, 0.75)) * shockWave;

    col = col + mandala * 0.68 + shockCol * 0.85 + float3(1.0, 0.92, 0.85) * jewel + prev;
    col = col / (1.0 + col * 0.26);
    WriteOut(id.xy, col);
}
)";

constexpr const char* kSceneEntries[ClassicVisPack::kCount] = {
    "CSLissajous",
    "CSMilkDrop",
    "CSGeissFire",
    "CSGForce",
    "CSAlchemy",
    "CSMagnetosphere",
    "CSRackLED",
    "CSAmigaCopper",
    "CSWaterfall",
    "CSPsykedelia",
};

const char* const kSceneSources[ClassicVisPack::kCount] = {
    kShaderLissajous,
    kShaderMilkDrop,
    kShaderGeissFire,
    kShaderGForce,
    kShaderAlchemy,
    kShaderMagnetosphere,
    kShaderRackLED,
    kShaderAmigaCopper,
    kShaderWaterfall,
    kShaderPsykedelia,
};

} // namespace

struct ClassicVisPack::Impl {
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    std::array<ComPtr<ID3D11ComputeShader>, ClassicVisPack::kCount> shaders;
    ComPtr<ID3D11Buffer> cb;
    ComPtr<ID3D11SamplerState> sampClamp;
    ComPtr<ID3D11SamplerState> sampMirror;
    ComPtr<ID3D11SamplerState> sampSpec;
    ComPtr<ID3D11Texture2D> waterfallTex;
    ComPtr<ID3D11ShaderResourceView> waterfallSrv;

    uint32_t waterfallRow = 0;
    uint32_t frameCounter = 0;
    int prevScene = -1;
    float phase[4] = {};
    float beatAcc = 0.0f;
    float flashEnv = 0.0f;
    float morph = 0.0f;
    float sceneTime = 0.0f;

    bool ok = false;
    std::string error;

    void ClearWaterfall() {
        if (!ctx || !waterfallTex) return;
        const std::vector<float> zeros(64 * 256, 0.0f);
        ctx->UpdateSubresource(waterfallTex.Get(), 0, nullptr, zeros.data(), 64 * sizeof(float), 0);
        waterfallRow = 0;
    }

    static std::string FormatHr(const char* what, HRESULT hr) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "%s (HRESULT 0x%08X)", what, static_cast<unsigned>(hr));
        return buf;
    }
};

const VisPackSceneDesc& ClassicVisPack::Desc(int idx) {
    return kClassicDescs[idx < 0 ? 0 : (idx >= kCount ? kCount - 1 : idx)];
}

ClassicVisPack::ClassicVisPack() : impl_(std::make_unique<Impl>()) {}
ClassicVisPack::~ClassicVisPack() = default;

bool ClassicVisPack::Init(ID3D11Device* dev, ID3D11DeviceContext* ctx) {
    Shutdown();
    if (!dev || !ctx) {
        impl_->error = "ClassicVisPack::Init: null D3D11 device or context";
        return false;
    }
    impl_->dev = dev;
    impl_->ctx = ctx;

    // Constant buffer (D3D11_USAGE_DYNAMIC for zero-stall per-frame audio/params upload)
    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = sizeof(ClassicCb);
    bd.Usage = D3D11_USAGE_DYNAMIC;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    HRESULT hr = dev->CreateBuffer(&bd, nullptr, &impl_->cb);
    if (FAILED(hr)) {
        impl_->error = Impl::FormatHr("CreateBuffer(ClassicCb) failed", hr);
        return false;
    }

    auto makeSampler = [&](D3D11_TEXTURE_ADDRESS_MODE addrU, D3D11_TEXTURE_ADDRESS_MODE addrV, ComPtr<ID3D11SamplerState>& out) -> bool {
        D3D11_SAMPLER_DESC sd = {};
        sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        sd.AddressU = addrU;
        sd.AddressV = addrV;
        sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        sd.MaxLOD = D3D11_FLOAT32_MAX;
        const HRESULT shr = dev->CreateSamplerState(&sd, &out);
        if (FAILED(shr)) {
            impl_->error = Impl::FormatHr("CreateSamplerState failed", shr);
            return false;
        }
        return true;
    };
    if (!makeSampler(D3D11_TEXTURE_ADDRESS_CLAMP, D3D11_TEXTURE_ADDRESS_CLAMP, impl_->sampClamp)) return false;
    if (!makeSampler(D3D11_TEXTURE_ADDRESS_MIRROR, D3D11_TEXTURE_ADDRESS_MIRROR, impl_->sampMirror)) return false;
    if (!makeSampler(D3D11_TEXTURE_ADDRESS_CLAMP, D3D11_TEXTURE_ADDRESS_WRAP, impl_->sampSpec)) return false;

    // 64 x 256 persistent ring-buffer heightmap for Scene 8 (Spectrogram Waterfall)
    D3D11_TEXTURE2D_DESC td = {};
    td.Width = 64;
    td.Height = 256;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R32_FLOAT;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    hr = dev->CreateTexture2D(&td, nullptr, &impl_->waterfallTex);
    if (FAILED(hr)) {
        impl_->error = Impl::FormatHr("CreateTexture2D(Waterfall) failed", hr);
        return false;
    }
    hr = dev->CreateShaderResourceView(impl_->waterfallTex.Get(), nullptr, &impl_->waterfallSrv);
    if (FAILED(hr)) {
        impl_->error = Impl::FormatHr("CreateShaderResourceView(Waterfall) failed", hr);
        return false;
    }
    impl_->ClearWaterfall();

    // Parallel compilation of all 10 cs_5_0 shaders via ShaderCache::CompileHlsl
    struct CompileResult {
        ComPtr<ID3DBlob> blob;
        HRESULT hr = S_OK;
        std::string errMsg;
    };
    std::array<std::future<CompileResult>, kCount> futures;
    std::atomic<int> cacheHits{ 0 }, cacheMisses{ 0 };

    for (int i = 0; i < kCount; ++i) {
        futures[i] = std::async(std::launch::async, [i, &cacheHits, &cacheMisses]() -> CompileResult {
            ShaderCache::ThreadCounters() = {};
            const std::string src = std::string(kCommonHlsl) + kSceneSources[i];
            ComPtr<ID3DBlob> blob, err;
            const HRESULT chr = ShaderCache::CompileHlsl(
                src.data(), src.size(), "vis_classic.hlsl", kSceneEntries[i],
                "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, &blob, &err);
            cacheHits.fetch_add(ShaderCache::ThreadCounters().hits, std::memory_order_relaxed);
            cacheMisses.fetch_add(ShaderCache::ThreadCounters().misses, std::memory_order_relaxed);

            CompileResult r;
            r.hr = chr;
            r.blob = blob;
            if (FAILED(chr)) {
                if (err && err->GetBufferPointer()) {
                    r.errMsg.assign(static_cast<const char*>(err->GetBufferPointer()), err->GetBufferSize());
                } else {
                    r.errMsg = Impl::FormatHr(kSceneEntries[i], chr);
                }
            }
            return r;
        });
    }

    for (int i = 0; i < kCount; ++i) {
        CompileResult r = futures[i].get();
        if (FAILED(r.hr) || !r.blob) {
            if (impl_->error.empty()) {
                impl_->error = std::string("Classic shader ") + kSceneEntries[i] + " compile failed: " + r.errMsg;
            }
            continue;
        }
        const HRESULT chr = dev->CreateComputeShader(
            r.blob->GetBufferPointer(), r.blob->GetBufferSize(), nullptr, &impl_->shaders[i]);
        if (FAILED(chr) && impl_->error.empty()) {
            impl_->error = Impl::FormatHr(kSceneEntries[i], chr);
        }
    }

    ShaderCache::ThreadCounters().hits += cacheHits.load(std::memory_order_relaxed);
    ShaderCache::ThreadCounters().misses += cacheMisses.load(std::memory_order_relaxed);

    bool allReady = impl_->error.empty();
    for (int i = 0; i < kCount; ++i) {
        if (!impl_->shaders[i]) allReady = false;
    }
    impl_->ok = allReady;
    return impl_->ok;
}

void ClassicVisPack::Shutdown() {
    if (!impl_) return;
    for (auto& s : impl_->shaders) s.Reset();
    impl_->waterfallSrv.Reset();
    impl_->waterfallTex.Reset();
    impl_->sampSpec.Reset();
    impl_->sampMirror.Reset();
    impl_->sampClamp.Reset();
    impl_->cb.Reset();
    impl_->ctx.Reset();
    impl_->dev.Reset();
    impl_->waterfallRow = 0;
    impl_->frameCounter = 0;
    impl_->prevScene = -1;
    for (float& p : impl_->phase) p = 0.0f;
    impl_->beatAcc = 0.0f;
    impl_->flashEnv = 0.0f;
    impl_->morph = 0.0f;
    impl_->sceneTime = 0.0f;
    impl_->ok = false;
    impl_->error.clear();
}

double ClassicVisPack::Render(int idx, const VisPackFrame& f, int width, int height,
                              ID3D11UnorderedAccessView* dstUav, ID3D11ShaderResourceView* prevSrv) {
    if (!impl_ || !impl_->ok || !impl_->ctx || !dstUav || width < 1 || height < 1) return 0.0;
    const int sceneIdx = std::clamp(idx, 0, kCount - 1);
    ID3D11ComputeShader* cs = impl_->shaders[sceneIdx].Get();
    if (!cs) return 0.0;

    const bool sceneChanged = (sceneIdx != impl_->prevScene);
    if (sceneChanged) {
        impl_->prevScene = sceneIdx;
        impl_->sceneTime = 0.0f;
        if (sceneIdx == 8) impl_->ClearWaterfall();
    }

    const float dt = std::clamp(f.dt, 0.0f, 0.1f);
    const float inten = std::clamp(f.intensity, 0.0f, 2.0f);
    const float qual = std::clamp(f.quality, 0.0f, 2.0f);

    impl_->sceneTime += dt;
    impl_->phase[0] = std::fmod(impl_->phase[0] + dt * (0.35f + 0.85f * f.bass * inten), kTau);
    impl_->phase[1] = std::fmod(impl_->phase[1] + dt * (0.30f + 0.80f * f.mid * inten), kTau);
    impl_->phase[2] = std::fmod(impl_->phase[2] + dt * (0.20f + 0.65f * f.treble * inten), kTau);
    impl_->phase[3] = std::fmod(impl_->phase[3] + dt * (0.25f + 0.70f * f.level * inten), kTau);
    impl_->beatAcc += dt * (0.30f + 1.40f * f.beat * inten);
    impl_->flashEnv = std::max(impl_->flashEnv * std::exp(-dt * 7.5f), std::clamp(f.beat, 0.0f, 1.5f));
    impl_->morph += dt * (0.14f + 0.35f * f.flux + 0.20f * f.mid);
    ++impl_->frameCounter;

    // Upload 1 row per frame to the 64x256 Spectrogram Waterfall ring buffer
    if (sceneIdx == 8 && (dt > 0.0f || sceneChanged)) {
        D3D11_BOX box = {};
        box.left = 0;
        box.right = 64;
        box.top = impl_->waterfallRow;
        box.bottom = impl_->waterfallRow + 1;
        box.front = 0;
        box.back = 1;
        impl_->ctx->UpdateSubresource(impl_->waterfallTex.Get(), 0, &box, f.spectrum, 64 * sizeof(float), 0);
        impl_->waterfallRow = (impl_->waterfallRow + 1) & 255u;
    }

    ClassicCb cb = {};
    cb.res[0] = static_cast<float>(width);
    cb.res[1] = static_cast<float>(height);
    cb.time = f.time;
    cb.dt = dt;
    cb.bass = f.bass;
    cb.mid = f.mid;
    cb.treble = f.treble;
    cb.level = f.level;
    cb.beat = f.beat;
    cb.flux = f.flux;
    cb.centroid = f.centroid;
    cb.quality = qual;
    cb.intensity = inten;
    cb.frame = impl_->frameCounter;
    cb.hasPrev = (prevSrv && !sceneChanged) ? 1u : 0u;
    cb.waterfallRow = impl_->waterfallRow;
    std::memcpy(cb.phase, impl_->phase, sizeof(cb.phase));
    cb.beatAcc = impl_->beatAcc;
    cb.flashEnv = impl_->flashEnv;
    cb.morph = impl_->morph;
    cb.sceneTime = impl_->sceneTime;
    std::memcpy(cb.spectrum, f.spectrum, sizeof(cb.spectrum));
    std::memcpy(cb.peakHold, f.peakHold, sizeof(cb.peakHold));
    std::memcpy(cb.waveL, f.waveL, sizeof(cb.waveL));
    std::memcpy(cb.waveR, f.waveR, sizeof(cb.waveR));

    D3D11_MAPPED_SUBRESOURCE mapped = {};
    if (SUCCEEDED(impl_->ctx->Map(impl_->cb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
        std::memcpy(mapped.pData, &cb, sizeof(cb));
        impl_->ctx->Unmap(impl_->cb.Get(), 0);
    }

    ID3D11Buffer* cbs[] = { impl_->cb.Get() };
    ID3D11UnorderedAccessView* uavs[] = { dstUav };
    ID3D11ShaderResourceView* srvs[] = {
        cb.hasPrev ? prevSrv : nullptr,
        (sceneIdx == 8) ? impl_->waterfallSrv.Get() : nullptr,
    };
    ID3D11SamplerState* samps[] = {
        impl_->sampClamp.Get(),
        impl_->sampMirror.Get(),
        impl_->sampSpec.Get(),
    };

    impl_->ctx->CSSetShader(cs, nullptr, 0);
    impl_->ctx->CSSetConstantBuffers(0, 1, cbs);
    impl_->ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
    impl_->ctx->CSSetShaderResources(0, 2, srvs);
    impl_->ctx->CSSetSamplers(0, 3, samps);

    const UINT gx = static_cast<UINT>((width + 7) / 8);
    const UINT gy = static_cast<UINT>((height + 7) / 8);
    impl_->ctx->Dispatch(gx, gy, 1);

    // Unbind UAV/SRVs cleanly to avoid D3D11 ping-pong hazard warnings
    ID3D11UnorderedAccessView* nullUav[] = { nullptr };
    ID3D11ShaderResourceView* nullSrvs[] = { nullptr, nullptr };
    impl_->ctx->CSSetUnorderedAccessViews(0, 1, nullUav, nullptr);
    impl_->ctx->CSSetShaderResources(0, 2, nullSrvs);

    const double px = static_cast<double>(width) * static_cast<double>(height);
    static constexpr double kOpsPerPx[ClassicVisPack::kCount] = {
        256.0, // Lissajous stereo segments
        16.0,  // MilkDrop warp + ribbons
        12.0,  // Geiss 5-tap fire diffusion
        18.0,  // G-Force RK2 flow + 3 wavescapes
        24.0,  // Alchemy 6-ribbon prism
        48.0,  // Magnetosphere dipole planes + orbs
        64.0,  // Rack 64-band LED
        32.0,  // Amiga copper + plasma + vector balls
        96.0,  // Spectrogram waterfall raymarch
        28.0,  // Psykedelia mandala
    };
    return px * kOpsPerPx[sceneIdx];
}

bool ClassicVisPack::Ok() const {
    return impl_ && impl_->ok;
}

const char* ClassicVisPack::Error() const {
    return (impl_ && !impl_->error.empty()) ? impl_->error.c_str() : "";
}
