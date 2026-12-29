#include "vis_pack.h"
#include "shader_cache.h"

#include <d3dcompiler.h>
#include <wrl/client.h>
#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <future>
#include <map>
#include <string>
#include <vector>

namespace {

using Microsoft::WRL::ComPtr;

constexpr int kFluidW = 512;
constexpr int kFluidH = 288;
constexpr int kRdW = 512;
constexpr int kRdH = 288;
constexpr int kGalaxyParticles = 131072;
constexpr float kTau = 6.28318530718f;

const VisPackSceneDesc kModernDescs[ModernVisPack::kCount] = {
    { "Audio Ferrofluid Core",    "Metallic magnetic liquid sphere erupting in PBR spikes.", "rays",      "FF", 0xFFCCCCDD, VisCategory::Modern },
    { "Chladni Cymatics Plate",   "Resonant nodal sand geometry driven by dominant FFT modes.", "particles", "CH", 0xFF66DDFF, VisCategory::Modern },
    { "Navier-Stokes Neon Ink",   "Real-time 2D incompressible fluid with iridescent dye jets.", "cells",    "NS", 0xFFFF88CC, VisCategory::Modern },
    { "Curl-Noise Galaxy Swarm",  "3D divergence-free curl-noise particle filaments.", "particles", "CN", 0xFFFFAA66, VisCategory::Modern },
    { "Volumetric Aurora",        "Raymarched northern lights curtains & bass god rays.", "rays",      "AU", 0xFF88FFAA, VisCategory::Modern },
    { "Synthwave Cyber Horizon",  "Infinite neon wireframe canyon extruded by live spectrum.", "rays", "SW", 0xFFFF66CC, VisCategory::Modern },
    { "Reaction-Diffusion Coral", "Live Gray-Scott Turing morphogenesis embossed in 3D.", "cells",    "RD", 0xFF88EEFF, VisCategory::Modern },
    { "Liquid-Glass Metaballs",   "Refractive chromatic-dispersion 3D SDF glass droplets.", "rays",   "LG", 0xFFEECCFF, VisCategory::Modern },
    { "Bioluminescent Jellyfish", "Glowing abyssal jellyfish pulsing with silk tentacles.", "rays",   "BJ", 0xFFFFBB88, VisCategory::Modern },
    { "Crystal Audio Cathedral",  "Mirrored glass prisms & neon ribs dancing to spectrum.", "rays",   "CC", 0xFFAAEEFF, VisCategory::Modern },
};

struct alignas(16) CbModern {
    float res[2];
    float time;
    float dt;

    float bass;
    float mid;
    float treble;
    float level;

    float beat;
    float flux;
    float centroid;
    float quality;

    float intensity;
    uint32_t frame;
    uint32_t sceneIdx;
    uint32_t flags;

    float phase[4];
    float p0[4];
    float p1[4];
    float p2[4];
    float p3[4];

    float spec[64];
    float peak[64];
    float waveL[256];
    float waveR[256];
};
static_assert(sizeof(CbModern) % 16 == 0, "CbModern must be 16-byte aligned");
static_assert(sizeof(CbModern) == 2704, "CbModern layout check");

struct alignas(16) GalaxyParticle {
    float pos[3];
    float mass;
    float vel[3];
    float energy;
    float col[4];
};
static_assert(sizeof(GalaxyParticle) == 48, "GalaxyParticle stride check");

const char* kCommonHlsl = R"(
cbuffer Cb : register(b0) {
    float2 res; float time; float dt;
    float bass; float mid; float treble; float level;
    float beat; float flux; float specCentroid; float quality;
    float intensity; uint frame; uint sceneIdx; uint flags;
    float4 phase;
    float4 p0; float4 p1; float4 p2; float4 p3;
    float4 spec[16];
    float4 peak[16];
    float4 waveL[64];
    float4 waveR[64];
};

RWTexture2D<float4> outTex : register(u0);
Texture2D<float4> prevTex : register(t0);
SamplerState sampClamp : register(s0);
SamplerState sampWrap : register(s1);

static const float PI = 3.14159265;
static const float TAU = 6.28318530;

float Spec(int i) { i = clamp(i, 0, 63); return spec[i >> 2][i & 3]; }
float Peak(int i) { i = clamp(i, 0, 63); return peak[i >> 2][i & 3]; }
float WaveL(int i) { i = clamp(i, 0, 255); return waveL[i >> 2][i & 3]; }
float WaveR(int i) { i = clamp(i, 0, 255); return waveR[i >> 2][i & 3]; }

float SpecSmooth(float t) {
    float x = saturate(t) * 63.0;
    int i0 = (int)floor(x);
    int i1 = min(i0 + 1, 63);
    return lerp(Spec(i0), Spec(i1), frac(x));
}

float3 SafeNorm(float3 v) { return v * rsqrt(max(dot(v, v), 1e-12)); }
float2 SafeNorm2(float2 v) { return v * rsqrt(max(dot(v, v), 1e-12)); }
float SafeAtan2(float y, float x) { return (abs(x) + abs(y) > 1e-6) ? atan2(y, x) : 0.0; }

float3 Pal(float t, float3 a, float3 b, float3 c, float3 d) {
    return a + b * cos(TAU * (c * t + d));
}

float3 ACES(float3 x) {
    x = max(x, 0.0);
    return (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
}

float Smin(float a, float b, float k) {
    float h = saturate(0.5 + 0.5 * (b - a) / max(k, 1e-5));
    return lerp(b, a, h) - k * h * (1.0 - h);
}

uint HashU(uint x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16; return x;
}

float Hash11(float p) {
    p = frac(p * 0.1031);
    p *= p + 33.33;
    p *= p + p;
    return frac(p);
}

float Hash21(float2 p) {
    float3 p3 = frac(float3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return frac((p3.x + p3.y) * p3.z);
}

float Hash31(float3 p3) {
    p3 = frac(p3 * 0.1031);
    p3 += dot(p3, p3.zyx + 31.32);
    return frac((p3.x + p3.y) * p3.z);
}

float3 Hash33(float3 p3) {
    p3 = frac(p3 * float3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yxz + 33.33);
    return frac((p3.xxy + p3.yxx) * p3.zyx);
}

float Noise2(float2 p) {
    float2 i = floor(p);
    float2 f = frac(p);
    float2 u = f * f * (3.0 - 2.0 * f);
    float a = Hash21(i);
    float b = Hash21(i + float2(1, 0));
    float c = Hash21(i + float2(0, 1));
    float d = Hash21(i + float2(1, 1));
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

float Noise3(float3 p) {
    float3 i = floor(p);
    float3 f = frac(p);
    float3 u = f * f * (3.0 - 2.0 * f);
    float n000 = Hash31(i + float3(0,0,0));
    float n100 = Hash31(i + float3(1,0,0));
    float n010 = Hash31(i + float3(0,1,0));
    float n110 = Hash31(i + float3(1,1,0));
    float n001 = Hash31(i + float3(0,0,1));
    float n101 = Hash31(i + float3(1,0,1));
    float n011 = Hash31(i + float3(0,1,1));
    float n111 = Hash31(i + float3(1,1,1));
    float nx00 = lerp(n000, n100, u.x);
    float nx10 = lerp(n010, n110, u.x);
    float nx01 = lerp(n001, n101, u.x);
    float nx11 = lerp(n011, n111, u.x);
    return lerp(lerp(nx00, nx10, u.y), lerp(nx01, nx11, u.y), u.z);
}

float Fbm2(float2 p) {
    float s = 0.0, a = 0.5;
    [unroll] for (int i = 0; i < 4; ++i) {
        s += a * Noise2(p);
        p = float2(p.x * 1.62 - p.y * 1.18, p.x * 1.18 + p.y * 1.62);
        a *= 0.5;
    }
    return s;
}

float Fbm3(float3 p) {
    float s = 0.0, a = 0.5;
    [unroll] for (int i = 0; i < 3; ++i) {
        s += a * Noise3(p);
        p = p * 2.03 + float3(17.1, 31.7, 11.3);
        a *= 0.5;
    }
    return s;
}

void WriteOut(uint2 pix, float3 col) {
    if (any(isnan(col)) || any(isinf(col))) col = 0.0;
    float2 vq = (float2(pix) + 0.5) / res - 0.5;
    col *= 1.0 - 0.38 * dot(vq, vq);
    outTex[pix] = float4(saturate(pow(max(ACES(col), 0.0), 1.0 / 2.2)), 1.0);
}
)";

// -----------------------------------------------------------------------------
// Scene 0: Audio Ferrofluid Core
// -----------------------------------------------------------------------------
const char* kScene0Hlsl = R"(
static const float3 kCoreCenter = float3(0.0, 0.32, 0.0);

float FerroDE(float3 p, out float spikeAmt) {
    float3 q = p - kCoreCenter;
    float r = length(q);
    float3 d = q / max(r, 1e-6);

    // Rotate magnetic lattice smoothly with audio phase
    float ca = cos(phase.x * 0.45), sa = sin(phase.x * 0.45);
    float cb = cos(phase.y * 0.30), sb = sin(phase.y * 0.30);
    float3 dr = float3(d.x * ca - d.z * sa, d.y, d.x * sa + d.z * ca);
    dr = float3(dr.x, dr.y * cb - dr.z * sb, dr.y * sb + dr.z * cb);

    float spike = 0.0;
    const float golden = 2.39996323;
    const int kPoles = 20;
    float sharp = 14.0 + 18.0 * treble * intensity;
    float energyScale = smoothstep(0.03, 0.75, bass * 0.6 + mid * 0.7 + level * 0.5 + 0.12);

    [unroll] for (int i = 0; i < kPoles; ++i) {
        float y = 1.0 - (2.0 * i + 1.0) / (float)kPoles;
        float rad = sqrt(max(1.0 - y * y, 0.0));
        float th = golden * (float)i + phase.z * 0.35;
        float3 dir = float3(cos(th) * rad, y, sin(th) * rad);
        float w = max(dot(dr, dir), 0.0);
        float band = Spec((i * 3) & 63);
        float amp = (0.06 + 0.34 * band + 0.16 * mid + 0.18 * flux) * intensity * energyScale;
        spike += amp * pow(max(w, 1e-5), sharp);
    }

    // High-frequency spherical-harmonic ripples
    float sh = sin(dr.x * 11.0 + phase.z) * sin(dr.y * 11.0 - phase.w) * sin(dr.z * 11.0);
    spike += 0.032 * treble * intensity * sh;

    float baseR = 0.68 + 0.15 * bass * intensity + 0.05 * beat * intensity;
    spikeAmt = spike;
    return (r - (baseR + spike)) * 0.42;
}

float3 StudioEnv(float3 r, float3 accentA, float3 accentB) {
    float3 env = lerp(float3(0.015, 0.018, 0.028), float3(0.05, 0.06, 0.09), saturate(r.y * 0.5 + 0.5));
    // Overhead white/cyan studio softbox
    float topBox = smoothstep(0.72, 0.88, r.y) * smoothstep(0.62, 0.35, abs(r.x)) * smoothstep(0.62, 0.35, abs(r.z));
    env += float3(1.9, 2.0, 2.2) * topBox;
    // Left cool rim softbox
    float leftBox = smoothstep(0.55, 0.78, -r.x) * smoothstep(0.55, 0.15, abs(r.y - 0.25));
    env += accentA * 2.4 * leftBox;
    // Right warm magenta/amber softbox
    float rightBox = smoothstep(0.55, 0.78, r.x) * smoothstep(0.55, 0.15, abs(r.y - 0.2));
    env += accentB * 2.4 * rightBox;
    // Subtle horizon rim strip
    float strip = exp(-abs(r.y - 0.06) * 28.0) * (0.4 + 0.8 * beat * intensity);
    env += lerp(accentA, accentB, 0.5 + 0.5 * r.x) * strip;
    return env;
}

float D_GGX(float NoH, float a) {
    float a2 = a * a;
    float d = (NoH * a2 - NoH) * NoH + 1.0;
    return a2 / max(PI * d * d, 1e-6);
}

[numthreads(8, 8, 1)]
void CSFerrofluid(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;

    float camAng = phase.x * 0.25 + 0.4;
    float camDist = 2.85 - 0.22 * beat * intensity;
    float3 ro = float3(cos(camAng) * camDist, 0.65 + 0.18 * sin(phase.y * 0.4), sin(camAng) * camDist);
    float3 fw = SafeNorm(kCoreCenter - ro);
    float3 rt = SafeNorm(cross(float3(0, 1, 0), fw));
    float3 up = cross(fw, rt);

    float3 accentA = lerp(float3(0.18, 0.78, 1.0), float3(0.35, 1.0, 0.75), specCentroid);
    float3 accentB = lerp(float3(1.0, 0.35, 0.68), float3(1.0, 0.65, 0.22), specCentroid);

    int ss = (quality > 1.35) ? 2 : 1;
    int maxSteps = 60 + (int)(44.0 * quality);
    float3 acc = 0.0;

    [loop] for (int sy = 0; sy < ss; ++sy)
    [loop] for (int sx = 0; sx < ss; ++sx) {
        float2 pix = float2(id.xy) + (float2(sx, sy) + 0.5) / (float)ss;
        float2 uv = (pix - res * 0.5) / res.y;
        float3 rd = SafeNorm(fw * 1.45 + rt * uv.x - up * uv.y);

        float3 col = StudioEnv(rd, accentA, accentB) * 0.28;

        // Studio floor at y = -0.82
        float tFloor = (rd.y < -1e-4) ? (-0.82 - ro.y) / rd.y : 1e9;
        if (tFloor > 0.0 && tFloor < 24.0) {
            float3 pf = ro + rd * tFloor;
            float r2 = dot(pf.xz, pf.xz);
            float shadow = smoothstep(0.3, 1.35, length(pf.xz));
            float ring = exp(-abs(length(pf.xz) - (1.05 + 0.12 * bass * intensity)) * 22.0);
            float3 floorCol = float3(0.014, 0.016, 0.022) * (0.35 + 0.65 * shadow);
            floorCol += lerp(accentA, accentB, 0.5 + 0.5 * sin(SafeAtan2(pf.z, pf.x) * 3.0 + time))
                      * ring * (0.55 + 1.1 * beat * intensity);
            floorCol += StudioEnv(reflect(rd, float3(0, 1, 0)), accentA, accentB) * 0.08 * shadow;
            col = lerp(floorCol, col, 1.0 - exp(-r2 * 0.025));
        }

        // Bounding sphere around ferrofluid core
        float3 oc = ro - kCoreCenter;
        float b = dot(oc, rd);
        float disc = b * b - (dot(oc, oc) - 1.55 * 1.55);
        if (disc > 0.0) {
            float s = sqrt(disc);
            float t = max(0.01, -b - s);
            float tmax = min(tFloor, -b + s);
            bool hit = false;
            float spike = 0.0;
            [loop] for (int i = 0; i < maxSteps; ++i) {
                float d = FerroDE(ro + rd * t, spike);
                if (d < 0.0008 * t) { hit = true; break; }
                t += d;
                if (t > tmax) break;
            }
            if (hit) {
                float3 p = ro + rd * t;
                float e = 0.0014 * t, tmp;
                float2 k = float2(1, -1);
                float3 n = SafeNorm(
                    k.xyy * FerroDE(p + k.xyy * e, tmp) +
                    k.yyx * FerroDE(p + k.yyx * e, tmp) +
                    k.yxy * FerroDE(p + k.yxy * e, tmp) +
                    k.xxx * FerroDE(p + k.xxx * e, tmp));

                float ao = 0.0;
                [unroll] for (int kAo = 1; kAo <= 4; ++kAo) {
                    float h = 0.03 * (float)kAo;
                    ao += (h - FerroDE(p + n * h, tmp)) / h;
                }
                ao = saturate(1.0 - ao * 0.22);

                float3 V = -rd;
                float3 R = reflect(-V, n);
                float NoV = max(dot(n, V), 1e-4);
                float rough = lerp(0.16, 0.045, saturate(spike * 4.5));
                float3 F0 = lerp(float3(0.86, 0.89, 0.94), lerp(accentA, accentB, 0.5), saturate(spike * 2.5) * 0.35);
                float3 F = F0 + (1.0 - F0) * pow(max(1.0 - NoV, 1e-5), 5.0);

                float3 specEnv = StudioEnv(R, accentA, accentB);
                float3 baseObsidian = float3(0.012, 0.013, 0.018) * (1.0 - 0.85 * saturate(spike * 3.0));

                // Direct softbox highlights (GGX)
                float3 lights[3] = { normalize(float3(0.3, 1.0, 0.2)), normalize(float3(-1.0, 0.4, -0.3)), normalize(float3(1.0, 0.3, -0.4)) };
                float3 lcols[3] = { float3(1.4, 1.45, 1.6), accentA * 1.5, accentB * 1.5 };
                float3 direct = 0.0;
                [unroll] for (int li = 0; li < 3; ++li) {
                    float3 H = SafeNorm(lights[li] + V);
                    float NoH = max(dot(n, H), 0.0);
                    float NoL = max(dot(n, lights[li]), 0.0);
                    direct += lcols[li] * D_GGX(NoH, rough * rough) * NoL * 0.22;
                }

                col = baseObsidian * ao + (specEnv * F + direct * F) * ao;
                col += lerp(accentA, accentB, 0.5) * pow(max(1.0 - NoV, 1e-5), 4.0) * (0.15 + 0.5 * beat * intensity);
            }
        }
        acc += col;
    }
    WriteOut(id.xy, acc / (float)(ss * ss));
}
)";

// -----------------------------------------------------------------------------
// Scene 1: Chladni Cymatics Plate
// -----------------------------------------------------------------------------
const char* kScene1Hlsl = R"(
float ChladniEval(float2 u, float m, float n, float s) {
    return cos(n * PI * u.x) * cos(m * PI * u.y) + s * cos(m * PI * u.x) * cos(n * PI * u.y);
}

float2 ChladniGrad(float2 u, float m, float n, float s) {
    float gx = -n * PI * sin(n * PI * u.x) * cos(m * PI * u.y) - s * m * PI * sin(m * PI * u.x) * cos(n * PI * u.y);
    float gy = -m * PI * cos(n * PI * u.x) * sin(m * PI * u.y) - s * n * PI * cos(m * PI * u.x) * sin(n * PI * u.y);
    return float2(gx, gy);
}

[numthreads(8, 8, 1)]
void CSChladni(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;

    float2 uv = (float2(id.xy) + 0.5 - res * 0.5) / res.y;
    float rot = p1.z;
    float cr = cos(rot), sr = sin(rot);

    // Elevated perspective camera looking down at the Chladni plate on y = 0
    float3 ro = float3(0.0, 2.15 - 0.12 * bass * intensity, -1.65);
    float3 fw = SafeNorm(float3(0.0, -0.05, 0.0) - ro);
    float3 rt = SafeNorm(cross(float3(0, 1, 0), fw));
    float3 up = cross(fw, rt);
    float3 rd = SafeNorm(fw * 1.35 + rt * uv.x - up * uv.y);

    float3 col = lerp(float3(0.008, 0.010, 0.020), float3(0.025, 0.032, 0.055), saturate(rd.y + 0.4));

    if (rd.y < -1e-4) {
        float t = -ro.y / rd.y;
        float3 p = ro + rd * t;
        float2 q = float2(p.x * cr - p.z * sr, p.x * sr + p.z * cr);

        float plateHalf = 1.05;
        float edge = max(abs(q.x), abs(q.y)) - plateHalf;
        if (edge < 0.0) {
            float2 c = q / plateHalf; // [-1, 1]^2
            float m1 = p0.x, n1 = p0.y, m2 = p0.z, n2 = p0.w;
            float s = p1.x, ag = p1.y, blend = p1.w;

            float f1 = ChladniEval(c, m1, n1, s);
            float f2 = ChladniEval(c, m2, n2, -s);
            float2 g1 = ChladniGrad(c, m1, n1, s);
            float2 g2 = ChladniGrad(c, m2, n2, -s);
            float f = lerp(f1, f2, blend);
            float2 g = lerp(g1, g2, blend);
            float dNode = abs(f) / max(length(g), 0.25);

            // Anodized dark brushed metal plate
            float brush = Noise2(float2(length(c) * 140.0, SafeAtan2(c.y, c.x) * 6.0));
            float3 L = SafeNorm(float3(0.45, 0.85, -0.35));
            float3 V = -rd;
            float3 H = SafeNorm(L + V);
            float specMetal = pow(max(dot(float3(0, 1, 0), H), 0.0), 48.0);
            float3 plateCol = float3(0.022, 0.026, 0.036) * (0.85 + 0.3 * brush) + float3(0.12, 0.14, 0.18) * specMetal;

            // Etched waveform ring on outer plate margin
            float ang = SafeAtan2(c.y, c.x);
            int wi = (int)(((ang + PI) / TAU) * 255.0) & 255;
            float wv = 0.5 * (WaveL(wi) + WaveR(wi));
            float ringDist = abs(length(c) - (0.88 + 0.05 * wv * intensity));
            plateCol += float3(0.15, 0.72, 1.0) * exp(-ringDist * 85.0) * (0.35 + 0.65 * level);

            // Beat-agitated granular sand snapping into nodal lines
            float2 cell = floor((c + 1.0) * 260.0);
            float grainRnd = Hash21(cell);
            float scatter = ag * (0.015 + 0.08 * grainRnd);
            float nodalBand = exp(-max(dNode - scatter * 0.4, 0.0) * (34.0 - 16.0 * ag));
            float fineSand = smoothstep(0.32, 0.92, grainRnd + nodalBand * 0.65);

            float3 gold = float3(1.0, 0.80, 0.32);
            float3 cyan = float3(0.25, 0.94, 1.0);
            float3 sandCol = lerp(gold, cyan, saturate(0.5 + 0.5 * sin(length(c) * 6.0 - time * 0.8 + specCentroid * 3.0)));
            float sparkle = pow(max(Hash21(cell + floor(time * 24.0)), 1e-5), 14.0) * (0.4 + 2.2 * ag + 1.5 * treble * intensity);

            float sandMask = saturate(nodalBand * (0.45 + 0.75 * fineSand));
            col = plateCol + sandCol * sandMask * (1.25 + 0.8 * mid * intensity + 0.9 * beat * intensity);
            col += float3(1.0, 0.96, 0.85) * sparkle * saturate(nodalBand * 1.4);

            // Center acoustic transducer brass post
            float centerPin = smoothstep(0.032, 0.022, length(c));
            col = lerp(col, float3(0.85, 0.68, 0.32) * (0.6 + 0.6 * specMetal), centerPin);

            // Crisp metallic bevel highlight at plate boundary
            float rimGlow = exp(-abs(edge) * 90.0);
            col += float3(0.35, 0.75, 1.0) * rimGlow * (0.5 + 0.7 * beat * intensity);
        } else {
            // Table reflection beneath the plate
            float tableGlow = exp(-max(edge, 0.0) * 6.5);
            col += lerp(float3(0.05, 0.14, 0.22), float3(0.16, 0.10, 0.04), specCentroid) * tableGlow * (0.35 + 0.5 * beat * intensity);
        }
    }
    WriteOut(id.xy, col);
}
)";

// -----------------------------------------------------------------------------
// Scene 2: Navier-Stokes Neon Ink (Multi-Pass 2D Incompressible Fluid)
// -----------------------------------------------------------------------------
const char* kScene2Hlsl = R"(
Texture2D<float2> velIn : register(t1);
Texture2D<float4> dyeIn : register(t2);
Texture2D<float> divIn : register(t3);
Texture2D<float> pressIn : register(t4);

RWTexture2D<float2> velOut : register(u1);
RWTexture2D<float4> dyeOut : register(u2);
RWTexture2D<float> divOut : register(u3);
RWTexture2D<float> pressOut : register(u4);

[numthreads(8, 8, 1)]
void CSFluidInit(uint3 id : SV_DispatchThreadID) {
    uint2 sim = uint2((uint)p0.x, (uint)p0.y);
    if (id.x >= sim.x || id.y >= sim.y) return;
    velOut[id.xy] = float2(0, 0);
    dyeOut[id.xy] = float4(0, 0, 0, 0);
    pressOut[id.xy] = 0.0;
}

float CurlAt(int2 p, int2 sim) {
    float2 r = velIn[clamp(p + int2(1, 0), int2(0, 0), sim - 1)];
    float2 l = velIn[clamp(p - int2(1, 0), int2(0, 0), sim - 1)];
    float2 t = velIn[clamp(p + int2(0, 1), int2(0, 0), sim - 1)];
    float2 b = velIn[clamp(p - int2(0, 1), int2(0, 0), sim - 1)];
    return (r.y - l.y) - (t.x - b.x);
}

[numthreads(8, 8, 1)]
void CSFluidAdvect(uint3 id : SV_DispatchThreadID) {
    int2 sim = int2((int)p0.x, (int)p0.y);
    if ((int)id.x >= sim.x || (int)id.y >= sim.y) return;
    float2 simRes = float2(sim);
    float2 uv = (float2(id.xy) + 0.5) / simRes;

    // Semi-Lagrangian velocity advection
    float2 v0 = velIn.SampleLevel(sampClamp, uv, 0);
    float dtSim = min(dt, 0.033) * 1.15;
    float2 uvBack = uv - dtSim * v0 / float2(simRes.x / simRes.y, 1.0);
    float2 v = velIn.SampleLevel(sampClamp, uvBack, 0);

    // Vorticity confinement keeps swirling filaments alive
    int2 ip = int2(id.xy);
    float wC = CurlAt(ip, sim);
    float wR = abs(CurlAt(ip + int2(1, 0), sim));
    float wL = abs(CurlAt(ip - int2(1, 0), sim));
    float wT = abs(CurlAt(ip + int2(0, 1), sim));
    float wB = abs(CurlAt(ip - int2(0, 1), sim));
    float2 gradW = SafeNorm2(float2(wR - wL, wT - wB));
    v += float2(gradW.y, -gradW.x) * wC * (0.28 + 0.35 * mid * intensity);

    // 6 orbiting audio dye-jet emitters
    float2 asp = float2(simRes.x / simRes.y, 1.0);
    float2 q = (uv - 0.5) * asp;
    [unroll] for (int k = 0; k < 6; ++k) {
        float ang = phase.x * (0.65 + 0.1 * (k & 1)) + (float)k * (TAU / 6.0);
        float rad = 0.24 + 0.11 * sin(phase.y * 0.7 + k * 1.3) + 0.06 * bass * intensity;
        float2 ep = float2(cos(ang), sin(ang)) * rad;
        float2 tang = SafeNorm2(float2(-ep.y, ep.x) + ep * 0.35);
        float d2 = dot(q - ep, q - ep);
        float sp = Spec((k * 10 + 2) & 63);
        float jet = exp(-d2 * 420.0) * (0.35 + 1.85 * sp * intensity + 0.9 * beat * intensity);
        v += tang * jet * 0.75;
    }

    // Center bass swirl pulse
    float rC = length(q);
    if (rC > 0.01 && beat > 0.05) {
        v += SafeNorm2(q) * exp(-rC * 7.0) * beat * intensity * 0.45;
    }

    v *= 0.992;
    float spd = length(v);
    if (spd > 3.5) v *= 3.5 / spd;
    // Zero velocity on boundary pixels
    if (ip.x <= 1 || ip.y <= 1 || ip.x >= sim.x - 2 || ip.y >= sim.y - 2) v = 0.0;
    velOut[id.xy] = v;
}

[numthreads(8, 8, 1)]
void CSFluidDiv(uint3 id : SV_DispatchThreadID) {
    int2 sim = int2((int)p0.x, (int)p0.y);
    if ((int)id.x >= sim.x || (int)id.y >= sim.y) return;
    int2 ip = int2(id.xy);
    float2 r = velIn[clamp(ip + int2(1, 0), int2(0, 0), sim - 1)];
    float2 l = velIn[clamp(ip - int2(1, 0), int2(0, 0), sim - 1)];
    float2 t = velIn[clamp(ip + int2(0, 1), int2(0, 0), sim - 1)];
    float2 b = velIn[clamp(ip - int2(0, 1), int2(0, 0), sim - 1)];
    divOut[id.xy] = 0.5 * ((r.x - l.x) + (t.y - b.y));
}

[numthreads(8, 8, 1)]
void CSFluidJacobi(uint3 id : SV_DispatchThreadID) {
    int2 sim = int2((int)p0.x, (int)p0.y);
    if ((int)id.x >= sim.x || (int)id.y >= sim.y) return;
    int2 ip = int2(id.xy);
    float pR = pressIn[clamp(ip + int2(1, 0), int2(0, 0), sim - 1)];
    float pL = pressIn[clamp(ip - int2(1, 0), int2(0, 0), sim - 1)];
    float pT = pressIn[clamp(ip + int2(0, 1), int2(0, 0), sim - 1)];
    float pB = pressIn[clamp(ip - int2(0, 1), int2(0, 0), sim - 1)];
    float d = divIn[ip];
    pressOut[id.xy] = (pL + pR + pT + pB - d) * 0.25;
}

[numthreads(8, 8, 1)]
void CSFluidProj(uint3 id : SV_DispatchThreadID) {
    int2 sim = int2((int)p0.x, (int)p0.y);
    if ((int)id.x >= sim.x || (int)id.y >= sim.y) return;
    int2 ip = int2(id.xy);
    float2 simRes = float2(sim);
    float2 uv = (float2(id.xy) + 0.5) / simRes;

    float pR = pressIn[clamp(ip + int2(1, 0), int2(0, 0), sim - 1)];
    float pL = pressIn[clamp(ip - int2(1, 0), int2(0, 0), sim - 1)];
    float pT = pressIn[clamp(ip + int2(0, 1), int2(0, 0), sim - 1)];
    float pB = pressIn[clamp(ip - int2(0, 1), int2(0, 0), sim - 1)];
    float2 v = velIn[ip] - 0.5 * float2(pR - pL, pT - pB);
    if (ip.x <= 1 || ip.y <= 1 || ip.x >= sim.x - 2 || ip.y >= sim.y - 2) v = 0.0;
    velOut[id.xy] = v;

    // Advect dye along divergence-free velocity
    float dtSim = min(dt, 0.033) * 1.15;
    float2 asp = float2(simRes.x / simRes.y, 1.0);
    float2 uvBack = uv - dtSim * v / asp;
    float4 dye = dyeIn.SampleLevel(sampClamp, uvBack, 0);
    dye *= (0.985 - 0.004 * (1.0 - saturate(intensity)));

    // Inject iridescent neon dye from the 6 orbiting emitters
    float2 q = (uv - 0.5) * asp;
    [unroll] for (int k = 0; k < 6; ++k) {
        float ang = phase.x * (0.65 + 0.1 * (k & 1)) + (float)k * (TAU / 6.0);
        float rad = 0.24 + 0.11 * sin(phase.y * 0.7 + k * 1.3) + 0.06 * bass * intensity;
        float2 ep = float2(cos(ang), sin(ang)) * rad;
        float d2 = dot(q - ep, q - ep);
        float sp = Spec((k * 10 + 2) & 63);
        float w = exp(-d2 * 640.0) * (0.08 + 0.48 * sp * intensity + 0.18 * beat * intensity);
        float3 colK = Pal((float)k / 6.0 + phase.z * 0.12 + specCentroid * 0.25,
                          float3(0.5, 0.5, 0.5), float3(0.5, 0.5, 0.5),
                          float3(1.0, 1.0, 1.0), float3(0.0, 0.33, 0.67));
        dye.rgb += colK * w;
        dye.a += w;
    }
    dye = min(dye, float4(6.0, 6.0, 6.0, 6.0));
    dyeOut[id.xy] = dye;
}

[numthreads(8, 8, 1)]
void CSFluidRender(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float2 uv = (float2(id.xy) + 0.5) / res;
    float2 texel = 1.0 / p0.xy;

    float4 c = dyeIn.SampleLevel(sampClamp, uv, 0);
    float hR = dot(dyeIn.SampleLevel(sampClamp, uv + float2(texel.x, 0), 0).rgb, float3(0.3, 0.5, 0.2));
    float hL = dot(dyeIn.SampleLevel(sampClamp, uv - float2(texel.x, 0), 0).rgb, float3(0.3, 0.5, 0.2));
    float hT = dot(dyeIn.SampleLevel(sampClamp, uv + float2(0, texel.y), 0).rgb, float3(0.3, 0.5, 0.2));
    float hB = dot(dyeIn.SampleLevel(sampClamp, uv - float2(0, texel.y), 0).rgb, float3(0.3, 0.5, 0.2));

    float3 n = SafeNorm(float3((hL - hR) * 2.2, (hB - hT) * 2.2, 0.25));
    float3 L = SafeNorm(float3(0.5 * cos(time * 0.4), 0.5 * sin(time * 0.4), 0.85));
    float3 V = float3(0, 0, 1);
    float3 H = SafeNorm(L + V);
    float specHi = pow(max(dot(n, H), 0.0), 42.0) * saturate(dot(c.rgb, 0.4));
    float rim = pow(max(1.0 - max(n.z, 0.0), 1e-5), 2.5);

    float3 col = float3(0.010, 0.012, 0.024) + c.rgb * (0.78 + 0.45 * max(dot(n, L), 0.0));
    col += float3(0.85, 0.95, 1.0) * specHi * (0.55 + 0.65 * treble * intensity);
    col += c.rgb * rim * (0.35 + 0.5 * beat * intensity);
    WriteOut(id.xy, col);
}
)";

// -----------------------------------------------------------------------------
// Scene 3: Curl-Noise Galaxy Swarm (Persistent GPU Particles + Atomic Splat)
// -----------------------------------------------------------------------------
const char* kScene3Hlsl = R"(
struct Particle {
    float3 pos;
    float mass;
    float3 vel;
    float energy;
    float4 col;
};

RWByteAddressBuffer accum : register(u1);
RWStructuredBuffer<Particle> particles : register(u2);

float3 Potential(float3 p) {
    return float3(
        Fbm3(p + float3(0.0, 0.0, 0.0)) - 0.5,
        Fbm3(p + float3(31.4, 17.2, 5.9)) - 0.5,
        Fbm3(p + float3(11.7, 43.1, 29.3)) - 0.5);
}

float3 CurlNoise(float3 p) {
    const float e = 0.06;
    float3 px1 = Potential(p + float3(e, 0, 0)), px0 = Potential(p - float3(e, 0, 0));
    float3 py1 = Potential(p + float3(0, e, 0)), py0 = Potential(p - float3(0, e, 0));
    float3 pz1 = Potential(p + float3(0, 0, e)), pz0 = Potential(p - float3(0, 0, e));
    float dPz_dy = (py1.z - py0.z) / (2.0 * e);
    float dPy_dz = (pz1.y - pz0.y) / (2.0 * e);
    float dPx_dz = (pz1.x - pz0.x) / (2.0 * e);
    float dPz_dx = (px1.z - px0.z) / (2.0 * e);
    float dPy_dx = (px1.y - px0.y) / (2.0 * e);
    float dPx_dy = (py1.x - py0.x) / (2.0 * e);
    return float3(dPz_dy - dPy_dz, dPx_dz - dPz_dx, dPy_dx - dPx_dy);
}

[numthreads(64, 1, 1)]
void CSGalaxyInit(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)p0.x) return;
    uint s = HashU(id.x * 747796405u + 2891336453u);
    float u0 = (float)(s & 0xFFFFu) / 65535.0;
    s = HashU(s);
    float u1 = (float)(s & 0xFFFFu) / 65535.0;
    s = HashU(s);
    float u2 = (float)(s & 0xFFFFu) / 65535.0;

    float r = 0.25 + pow(max(u0, 1e-4), 0.7) * 2.4;
    float arm = ((id.x & 1u) != 0u) ? PI : 0.0;
    float ang = arm + r * 2.1 + (u1 - 0.5) * 0.9;
    float y = (u2 - 0.5) * 0.35 * exp(-r * 0.45);
    float3 pos = float3(cos(ang) * r, y, sin(ang) * r);
    float3 vel = float3(-sin(ang), 0.0, cos(ang)) * (0.8 / sqrt(max(r, 0.2)));

    Particle pt;
    pt.pos = pos;
    pt.mass = 0.6 + 0.8 * u1;
    pt.vel = vel;
    pt.energy = 0.4;
    pt.col = float4(0.4, 0.7, 1.0, 1.0);
    particles[id.x] = pt;
}

[numthreads(8, 8, 1)]
void CSGalaxyClear(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    uint addr = (id.y * (uint)res.x + id.x) * 16u;
    accum.Store4(addr, uint4(0u, 0u, 0u, 0u));
}

[numthreads(64, 1, 1)]
void CSGalaxySim(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)p0.x) return;
    Particle pt = particles[id.x];
    float dtStep = min(dt, 0.04) * (0.75 + 0.85 * level * intensity);

    float3 pos = pt.pos;
    float r = length(pos);
    float3 nPos = pos / max(r, 1e-4);

    // Divergence-free curl-noise flow + central swirl attraction
    float3 curl = CurlNoise(pos * 0.72 + float3(phase.x * 0.12, phase.y * 0.09, phase.z * 0.15));
    float condense = lerp(1.65, 0.38, saturate(level * 1.45));
    float3 swirl = float3(-pos.z, 0.0, pos.x) * (0.65 / (0.35 + r));
    float3 grav = -nPos * (condense * r * 0.65);

    // Beat-triggered outward radial shockwave shell
    float shockR = frac(time * 0.75) * 3.1;
    float shockShell = exp(-abs(r - shockR) * 5.0) * beat * intensity;
    float3 shockForce = nPos * shockShell * 5.5;

    float3 acc = curl * (1.25 + 1.4 * mid * intensity) + swirl + grav + shockForce;
    pt.vel = pt.vel * exp(-dtStep * 1.8) + acc * dtStep;
    float spd = length(pt.vel);
    if (spd > 5.0) pt.vel *= 5.0 / spd;
    pt.pos += pt.vel * dtStep;

    if (length(pt.pos) > 4.8 || any(isnan(pt.pos)) || any(isinf(pt.pos))) {
        uint h = HashU(id.x + frame * 1664525u);
        float a = ((float)(h & 0xFFFFu) / 65535.0) * TAU;
        float rr = 0.25 + ((float)((h >> 16) & 0xFFFFu) / 65535.0) * 1.4;
        pt.pos = float3(cos(a) * rr, 0.05 * sin(a * 3.0), sin(a) * rr);
        pt.vel = float3(-sin(a), 0.0, cos(a)) * 0.7;
    }

    float band = Spec((int)(id.x & 63u));
    pt.energy = lerp(pt.energy, saturate(0.25 + band * 0.9 + shockShell * 0.8), saturate(dtStep * 8.0));
    float3 c = Pal(r * 0.24 + pt.energy * 0.35 + specCentroid * 0.4 + phase.z * 0.06,
                   float3(0.55, 0.52, 0.58), float3(0.45, 0.45, 0.42),
                   float3(1.0, 1.0, 1.0), float3(0.02, 0.22, 0.55));
    pt.col = float4(c * (0.65 + 1.4 * pt.energy), 1.0);
    particles[id.x] = pt;
}

[numthreads(64, 1, 1)]
void CSGalaxySplat(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)p0.x) return;
    Particle pt = particles[id.x];

    float camAng = phase.x * 0.16;
    float camElev = 0.42 + 0.18 * sin(phase.y * 0.35);
    float3 ro = float3(cos(camAng) * 4.4, sin(camElev) * 3.2, sin(camAng) * 4.4);
    float3 fw = SafeNorm(-ro);
    float3 rt = SafeNorm(cross(float3(0, 1, 0), fw));
    float3 up = cross(fw, rt);

    float3 d = pt.pos - ro;
    float z = dot(d, fw);
    if (z <= 0.2) return;
    float x = dot(d, rt) / z;
    float y = -dot(d, up) / z;

    float2 pixf = float2(x, y) * (res.y * 1.15) + res * 0.5;
    int2 pix = int2(pixf);
    if (pix.x < 0 || pix.y < 0 || pix.x >= (int)res.x || pix.y >= (int)res.y) return;

    uint addr = ((uint)pix.y * (uint)res.x + (uint)pix.x) * 16u;
    uint3 qcol = (uint3)clamp(pt.col.rgb * 220.0, 0.0, 4095.0);
    accum.InterlockedAdd(addr + 0u, qcol.r);
    accum.InterlockedAdd(addr + 4u, qcol.g);
    accum.InterlockedAdd(addr + 8u, qcol.b);
    accum.InterlockedAdd(addr + 12u, 1u);
}

[numthreads(8, 8, 1)]
void CSGalaxyResolve(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    int w = (int)res.x, h = (int)res.y;
    int2 ip = int2(id.xy);

    uint4 c0 = accum.Load4((ip.y * w + ip.x) * 16);
    uint4 cR = accum.Load4((ip.y * w + min(ip.x + 1, w - 1)) * 16);
    uint4 cL = accum.Load4((ip.y * w + max(ip.x - 1, 0)) * 16);
    uint4 cT = accum.Load4((min(ip.y + 1, h - 1) * w + ip.x) * 16);
    uint4 cB = accum.Load4((max(ip.y - 1, 0) * w + ip.x) * 16);

    float3 rgb0 = float3(c0.xyz) / 255.0;
    float3 rgbHalo = float3(cR.xyz + cL.xyz + cT.xyz + cB.xyz) / (255.0 * 4.0);
    float3 raw = rgb0 * 0.65 + rgbHalo * 0.45;
    float3 col = 1.0 - exp(-raw * (0.28 + 0.16 * beat * intensity));

    if ((flags & 1u) != 0u) {
        float2 uv = (float2(id.xy) + 0.5) / res;
        float2 center = uv - 0.5;
        float2 uvPrev = 0.5 + center * (0.992 - 0.008 * beat * intensity);
        float3 prev = prevTex.SampleLevel(sampClamp, uvPrev, 0).rgb;
        col = max(col, prev * 0.80);
    }
    if (any(isnan(col)) || any(isinf(col))) col = 0.0;
    outTex[id.xy] = float4(saturate(col), 1.0);
}
)";

// -----------------------------------------------------------------------------
// Scene 4: Volumetric Aurora
// -----------------------------------------------------------------------------
const char* kScene4Hlsl = R"(
float MountainH(float x) {
    float h = 0.07 + 0.12 * Fbm2(float2(x * 1.35 + 3.1, 1.7));
    h += 0.045 * abs(sin(x * 2.1 + 0.6));
    return h;
}

float3 SkyStars(float3 rd) {
    float3 col = lerp(float3(0.010, 0.020, 0.045), float3(0.003, 0.006, 0.018), saturate(rd.y * 1.6));
    float3 cell = floor(rd * 260.0);
    float h = Hash31(cell);
    if (h > 0.991) {
        float3 off = frac(rd * 260.0) - 0.5;
        float star = exp(-dot(off, off) * 32.0) * (h - 0.991) * 140.0;
        float tw = 0.65 + 0.35 * sin(time * (2.5 + 8.0 * h) + h * 100.0 + treble * 4.0);
        col += lerp(float3(0.75, 0.88, 1.0), float3(1.0, 0.88, 0.72), frac(h * 73.1)) * star * tw;
    }
    return col;
}

float3 TraceAurora(float3 rd) {
    float3 col = SkyStars(rd);
    float hor = 0.32;
    bool water = rd.y < 0.0;
    float3 r = water ? float3(rd.x, -rd.y, rd.z) : rd;

    // Subtle water ripple distortion
    if (water) {
        float dist = 1.0 / max(r.y, 0.04);
        float rip = sin(r.x * 90.0 + dist * 16.0 - time * 2.4) * 0.004
                  + cos(r.x * 45.0 - dist * 9.0 + time * 1.7) * 0.003;
        r = SafeNorm(r + float3(rip, rip * 0.6, 0.0));
    }

    float mH = MountainH(r.x * 3.0);
    if (r.y < mH) {
        float3 mCol = float3(0.006, 0.010, 0.018);
        // Rim light from aurora glow behind mountain crest
        float crest = exp(-(mH - r.y) * 90.0);
        mCol += float3(0.05, 0.25, 0.18) * crest * (0.4 + 0.8 * bass * intensity);
        return water ? mCol * 0.55 : mCol;
    }

    // Raymarch volumetric aurora curtains
    int steps = 26 + (int)(26.0 * quality);
    float3 aurAcc = 0.0;
    float3 godAcc = 0.0;
    float tMin = 0.45 / max(r.y, 0.08);
    float tMax = 2.6 / max(r.y, 0.08);
    float dtRay = (tMax - tMin) / (float)steps;

    [loop] for (int i = 0; i < steps; ++i) {
        float t = tMin + ((float)i + 0.5) * dtRay;
        float3 p = r * t;
        float az = saturate(p.x * 0.28 + 0.5);
        float specBand = SpecSmooth(az);

        // Two undulating curtain ribbons
        float wave1 = sin(p.x * 1.7 + phase.x * 0.55) * 0.55 + Fbm2(float2(p.x * 0.75, phase.y * 0.25)) * 1.1;
        float wave2 = cos(p.x * 2.3 - phase.x * 0.42 + 1.4) * 0.45 + Fbm2(float2(p.x * 1.1 + 5.2, phase.z * 0.3)) * 0.9;
        float d1 = abs(p.z - 1.35 - wave1);
        float d2 = abs(p.z - 1.95 - wave2);

        float sheet1 = exp(-d1 * 5.2);
        float sheet2 = exp(-d2 * 4.5);
        float striation = 0.45 + 0.55 * Noise2(float2(p.x * 12.0 + time * 0.4, p.z * 5.0));

        float hNorm = saturate((p.y - 0.32) / 0.85);
        float vertProf = smoothstep(0.0, 0.14, hNorm) * exp(-hNorm * 2.3);
        float dens = (sheet1 + 0.75 * sheet2) * striation * vertProf * (0.45 + 1.55 * specBand * intensity + 0.5 * mid * intensity);

        // O2 emerald green at lower altitude -> N2 violet/crimson higher up
        float3 o2 = float3(0.10, 1.00, 0.52);
        float3 n2 = lerp(float3(0.18, 0.55, 1.00), float3(0.75, 0.16, 0.96), saturate(hNorm * 1.4));
        float3 emitCol = lerp(o2, n2, smoothstep(0.18, 0.82, hNorm));
        aurAcc += emitCol * dens * dtRay * 0.95;

        // Volumetric bass god rays
        float rayBeam = pow(max(0.5 + 0.5 * sin(p.x * 6.5 + phase.x * 0.8), 1e-4), 6.0);
        godAcc += float3(0.12, 0.88, 0.65) * rayBeam * exp(-d1 * 1.8) * bass * intensity * dtRay * 0.25;
    }

    col += aurAcc + godAcc * (0.4 + 0.8 * beat * intensity);
    // Atmospheric horizon glow
    col += float3(0.04, 0.18, 0.15) * exp(-abs(r.y - hor * 0.3) * 8.0) * (0.3 + 0.6 * bass * intensity);

    if (water) {
        float fres = 0.22 + 0.65 * pow(max(1.0 - r.y, 1e-5), 3.0);
        col = lerp(float3(0.005, 0.012, 0.025), col, fres);
    }
    return col;
}

[numthreads(8, 8, 1)]
void CSAurora(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float2 uv = (float2(id.xy) + 0.5 - res * 0.5) / res.y;
    float3 rd = SafeNorm(float3(uv.x, -uv.y + 0.08, 1.15));
    WriteOut(id.xy, TraceAurora(rd));
}
)";

// -----------------------------------------------------------------------------
// Scene 5: Synthwave Cyber Horizon
// -----------------------------------------------------------------------------
const char* kScene5Hlsl = R"(
float CanyonH(float2 xz) {
    float ax = abs(xz.x);
    if (ax < 3.0) return 0.0;
    float side = saturate((ax - 3.0) / 14.0);
    float band = SpecSmooth(saturate((ax - 3.0) / 16.0));
    float ridge = abs(sin(xz.y * 0.19 + sin(xz.x * 0.28) * 1.4)) * 0.65 + Fbm2(xz * 0.14) * 1.1;
    float wall = smoothstep(3.0, 5.5, ax);
    return wall * (0.8 + 4.8 * side * ridge) * (0.55 + 1.35 * band * intensity + 0.35 * bass * intensity);
}

float3 SynthSky(float3 rd) {
    float3 sky = lerp(float3(0.28, 0.03, 0.24), float3(0.02, 0.01, 0.07), saturate(rd.y * 2.2));
    sky += float3(0.55, 0.08, 0.36) * exp(-abs(rd.y) * 12.0);

    // Stars in upper sky
    if (rd.y > 0.08) {
        float3 cell = floor(rd * 220.0);
        float h = Hash31(cell);
        if (h > 0.992) sky += float3(0.8, 0.9, 1.0) * (h - 0.992) * 120.0 * saturate(rd.y * 3.0);
    }

    // Giant sliced retro-sunset sun
    float2 sp = rd.xy - float2(0.0, 0.13);
    float sunR = 0.23 + 0.022 * bass * intensity + 0.018 * beat * intensity;
    float dSun = length(sp);
    if (rd.z > 0.0) {
        float glow = exp(-max(dSun - sunR, 0.0) * 14.0) * (0.65 + 0.7 * beat * intensity);
        sky += float3(1.0, 0.22, 0.55) * glow * 0.75;

        if (dSun < sunR) {
            float yNorm = saturate((sp.y + sunR) / (2.0 * sunR));
            float3 sunCol = lerp(float3(1.0, 0.12, 0.55), float3(1.0, 0.92, 0.25), yNorm);
            // Horizontal scanline slices in lower half of sun
            float sliceFreq = 18.0;
            float stripe = frac((sp.y - time * 0.03) * sliceFreq);
            float cutThickness = lerp(0.48, 0.0, smoothstep(0.15, 0.72, yNorm));
            float mask = smoothstep(cutThickness, cutThickness + 0.06, stripe);
            sky = lerp(sky, sunCol * (1.35 + 0.5 * beat * intensity), mask);
        }
    }
    return sky;
}

[numthreads(8, 8, 1)]
void CSSynthwave(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float2 uv = (float2(id.xy) + 0.5 - res * 0.5) / res.y;

    float travel = time * 14.0;
    float3 ro = float3(0.35 * sin(time * 0.55), 2.15 + 0.22 * bass * intensity, travel);
    float3 rd = SafeNorm(float3(uv.x, -uv.y - 0.05, 1.15));

    float3 col = SynthSky(float3(rd.x, max(rd.y, -0.05), abs(rd.z)));
    float3 fogCol = float3(0.42, 0.06, 0.34);

    // Intersect highway floor y = 0
    float tFloor = (rd.y < -1e-4) ? (-ro.y / rd.y) : 1e9;
    float tMax = min(tFloor, 130.0);

    // Raymarch flanking spectrum canyon mountains
    int steps = 44 + (int)(36.0 * quality);
    float t = 1.0;
    bool hitWall = false;
    [loop] for (int i = 0; i < steps; ++i) {
        float3 p = ro + rd * t;
        float h = CanyonH(p.xz);
        float d = p.y - h;
        if (d < 0.03 + 0.004 * t) { hitWall = true; break; }
        t += max(d * 0.45, 0.35 + 0.02 * t);
        if (t > tMax) break;
    }

    if (hitWall) {
        float3 p = ro + rd * t;
        float2 g = abs(frac(p.xz * 0.55 + 0.5) - 0.5) / 0.55;
        float wire = 1.0 - smoothstep(0.02, 0.07 + 0.004 * t, min(g.x, g.y));
        float3 neonEdge = lerp(float3(0.10, 0.92, 1.0), float3(1.0, 0.16, 0.72), saturate(abs(p.x) * 0.07));
        float heightGlow = saturate(p.y * 0.22);
        col = float3(0.02, 0.01, 0.05) + neonEdge * (wire * (1.1 + 0.8 * treble * intensity) + heightGlow * 0.32);
        col = lerp(col, fogCol, 1.0 - exp(-t * 0.018));
    } else if (rd.y < -1e-4 && tFloor < 150.0) {
        float3 p = ro + rd * tFloor;
        float w = tFloor * (2.0 / res.y) / max(-rd.y, 0.04);
        float ax = abs(p.x);
        if (ax < 3.0) {
            // Wet reflective cyber highway
            float3 reflRay = float3(rd.x, -rd.y, rd.z);
            float3 refl = SynthSky(reflRay) * 0.48;
            float2 grid = abs(frac(p.xz * 0.5 + 0.5) - 0.5) * 2.0;
            float gLine = 1.0 - smoothstep(0.0, 0.06 + w * 0.8, min(grid.x, grid.y));
            float centerDash = smoothstep(0.11, 0.06, ax) * step(0.45, frac(p.z * 0.25));
            float sideRail = exp(-abs(ax - 2.85) * 10.0);
            col = float3(0.015, 0.008, 0.03) + refl;
            col += float3(1.0, 0.18, 0.72) * (centerDash * 1.4 + gLine * 0.25 * (0.4 + 0.6 * bass * intensity));
            col += float3(0.12, 0.95, 1.0) * sideRail * (1.1 + 0.8 * beat * intensity);
        } else {
            float2 grid = abs(frac(p.xz * 0.5 + 0.5) - 0.5) * 2.0;
            float gLine = 1.0 - smoothstep(0.0, 0.07 + w * 0.9, min(grid.x, grid.y));
            col = float3(0.012, 0.006, 0.03) + float3(0.85, 0.15, 0.95) * gLine * (0.65 + 0.6 * bass * intensity);
        }
        col = lerp(col, fogCol, 1.0 - exp(-tFloor * 0.016));
    }

    WriteOut(id.xy, col);
}
)";

// -----------------------------------------------------------------------------
// Scene 6: Reaction-Diffusion Coral (Gray-Scott PDE)
// -----------------------------------------------------------------------------
const char* kScene6Hlsl = R"(
Texture2D<float2> rdIn : register(t1);
RWTexture2D<float2> rdOut : register(u1);

[numthreads(8, 8, 1)]
void CSRdInit(uint3 id : SV_DispatchThreadID) {
    uint2 sim = uint2((uint)p0.x, (uint)p0.y);
    if (id.x >= sim.x || id.y >= sim.y) return;
    float2 uv = (float2(id.xy) + 0.5) / float2(sim);
    float2 asp = float2((float)sim.x / (float)sim.y, 1.0);
    float2 q = (uv - 0.5) * asp;

    float v = 0.0;
    [unroll] for (int i = 0; i < 14; ++i) {
        float a = (float)i * 2.39996323;
        float r = 0.08 + 0.34 * sqrt(((float)i + 0.5) / 14.0);
        float2 c = float2(cos(a), sin(a)) * r;
        float d = length(q - c);
        if (d < 0.038 + 0.012 * Hash11((float)i * 19.3)) v = 0.28;
    }
    float u = 1.0 - v * 1.4;
    rdOut[id.xy] = float2(saturate(u), saturate(v));
}

[numthreads(8, 8, 1)]
void CSRdStep(uint3 id : SV_DispatchThreadID) {
    int2 sim = int2((int)p0.x, (int)p0.y);
    if ((int)id.x >= sim.x || (int)id.y >= sim.y) return;
    int2 ip = int2(id.xy);

    int2 xm = int2((ip.x - 1 + sim.x) % sim.x, ip.y);
    int2 xp = int2((ip.x + 1) % sim.x, ip.y);
    int2 ym = int2(ip.x, (ip.y - 1 + sim.y) % sim.y);
    int2 yp = int2(ip.x, (ip.y + 1) % sim.y);

    float2 c  = rdIn[ip];
    float2 n  = rdIn[yp];
    float2 s  = rdIn[ym];
    float2 e  = rdIn[xp];
    float2 w  = rdIn[xm];
    float2 ne = rdIn[int2(xp.x, yp.y)];
    float2 nw = rdIn[int2(xm.x, yp.y)];
    float2 se = rdIn[int2(xp.x, ym.y)];
    float2 sw = rdIn[int2(xm.x, ym.y)];

    float2 lap = 0.2 * (n + s + e + w) + 0.05 * (ne + nw + se + sw) - c;
    float u = c.x, v = c.y;

    // Bass modulates feed rate F; treble modulates kill rate k
    float F = clamp(0.036 + 0.011 * (bass - 0.30) * intensity + 0.004 * sin(time * 0.25), 0.025, 0.054);
    float k = clamp(0.0605 + 0.004 * (treble - 0.38) * intensity - 0.0025 * beat * intensity, 0.055, 0.065);

    float uvv = u * v * v;
    float du = 0.2097 * lap.x - uvv + F * (1.0 - u);
    float dv = 0.1050 * lap.y + uvv - (F + k) * v;
    float2 next = saturate(float2(u + du, v + dv));

    // Subtle orbiting audio seed on strong beats keeps morphogenesis vibrant
    if (p1.x > 0.5 && beat > 0.55) {
        float2 uv = (float2(ip) + 0.5) / float2(sim);
        float2 seedPos = 0.5 + 0.32 * float2(cos(time * 1.3), sin(time * 0.9));
        float sd = length((uv - seedPos) * float2((float)sim.x / (float)sim.y, 1.0));
        if (sd < 0.022) next.y = max(next.y, 0.26);
    }

    rdOut[id.xy] = next;
}

[numthreads(8, 8, 1)]
void CSRdRender(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float2 uv = (float2(id.xy) + 0.5) / res;
    float2 texel = 1.0 / p0.xy;

    float2 c  = rdIn.SampleLevel(sampWrap, uv, 0);
    float vR  = rdIn.SampleLevel(sampWrap, uv + float2(texel.x, 0), 0).y;
    float vL  = rdIn.SampleLevel(sampWrap, uv - float2(texel.x, 0), 0).y;
    float vT  = rdIn.SampleLevel(sampWrap, uv + float2(0, texel.y), 0).y;
    float vB  = rdIn.SampleLevel(sampWrap, uv - float2(0, texel.y), 0).y;

    float3 n = SafeNorm(float3((vL - vR) * 3.8, (vB - vT) * 3.8, 0.18));
    float3 L = SafeNorm(float3(0.55 * cos(phase.x * 0.25), 0.55 * sin(phase.x * 0.25), 0.80));
    float3 V = float3(0, 0, 1);
    float3 H = SafeNorm(L + V);

    float diff = 0.25 + 0.75 * max(dot(n, L), 0.0);
    float specHi = pow(max(dot(n, H), 0.0), 40.0);
    float rim = pow(max(1.0 - max(n.z, 0.0), 1e-5), 2.4);

    float sp = SpecSmooth(saturate(c.y * 2.2));
    float3 baseCol = lerp(float3(0.015, 0.035, 0.065),
                          Pal(c.y * 1.8 + specCentroid * 0.35 + phase.z * 0.05,
                              float3(0.45, 0.45, 0.50), float3(0.45, 0.42, 0.42),
                              float3(1.0, 1.0, 1.0), float3(0.00, 0.25, 0.48)),
                          smoothstep(0.06, 0.42, c.y));

    float3 col = baseCol * diff * (0.85 + 0.75 * sp * intensity);
    col += float3(0.95, 0.98, 1.0) * specHi * (0.45 + 0.6 * treble * intensity) * smoothstep(0.04, 0.25, c.y);
    col += float3(0.25, 0.88, 1.0) * rim * (0.45 + 0.7 * beat * intensity);
    WriteOut(id.xy, col);
}
)";

// -----------------------------------------------------------------------------
// Scene 7: Liquid-Glass Metaballs (Chromatic Dispersion + Thin-Film Fresnel)
// -----------------------------------------------------------------------------
const char* kScene7Hlsl = R"(
float MetaDE(float3 p) {
    float d = 1e6;
    [unroll] for (int i = 0; i < 8; ++i) {
        float fi = (float)i;
        float split = 0.65 + 0.52 * beat * intensity + 0.25 * bass * intensity;
        float3 c = float3(
            sin(phase.x * (0.7 + 0.11 * fi) + fi * 1.7) * split,
            cos(phase.y * (0.8 + 0.09 * fi) + fi * 2.3) * (0.55 + 0.3 * mid * intensity),
            sin(phase.z * (0.6 + 0.13 * fi) + fi * 0.9) * split * 0.85);
        float r = 0.30 + 0.16 * Spec((i * 7 + 3) & 63) * intensity + 0.06 * bass * intensity;
        d = Smin(d, length(p - c) - r, 0.42);
    }
    return d;
}

float3 MetaBackdrop(float3 d) {
    float ang = SafeAtan2(d.y, d.x);
    float band = SpecSmooth(saturate(abs(d.x) * 0.7 + 0.15));
    float3 grad = Pal(d.y * 0.45 + d.x * 0.25 + phase.z * 0.08 + specCentroid * 0.3,
                      float3(0.18, 0.16, 0.24), float3(0.28, 0.26, 0.32),
                      float3(1.0, 1.0, 1.0), float3(0.05, 0.22, 0.55));
    float ribbon = exp(-abs(sin(ang * 4.0 + d.z * 3.0 + phase.x * 0.6)) * 10.0);
    float3 col = grad * (0.35 + 0.8 * band * intensity);
    col += Pal(ang / TAU + phase.z * 0.1, float3(0.5, 0.5, 0.5), float3(0.5, 0.5, 0.5),
               float3(1.0, 1.0, 1.0), float3(0.0, 0.33, 0.67)) * ribbon * (0.6 + 0.9 * level);
    // Bright studio softbox accents for crisp glass caustics
    col += float3(1.6, 1.7, 2.0) * smoothstep(0.84, 0.96, d.y);
    col += float3(1.4, 0.4, 1.1) * smoothstep(0.82, 0.95, d.x) * (0.5 + 0.8 * beat * intensity);
    col += float3(0.3, 1.3, 1.8) * smoothstep(0.82, 0.95, -d.x) * (0.5 + 0.8 * treble * intensity);
    return col;
}

[numthreads(8, 8, 1)]
void CSMetaballs(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float2 uv = (float2(id.xy) + 0.5 - res * 0.5) / res.y;

    float camA = phase.x * 0.2;
    float3 ro = float3(cos(camA) * 3.6, 0.35 * sin(phase.y * 0.3), sin(camA) * 3.6);
    float3 fw = SafeNorm(-ro);
    float3 rt = SafeNorm(cross(float3(0, 1, 0), fw));
    float3 up = cross(fw, rt);
    float3 rd = SafeNorm(fw * 1.45 + rt * uv.x - up * uv.y);

    float3 col = MetaBackdrop(rd) * 0.35;

    int steps = 54 + (int)(36.0 * quality);
    float t = 0.2;
    bool hit = false;
    [loop] for (int i = 0; i < steps; ++i) {
        float d = MetaDE(ro + rd * t);
        if (d < 0.0012 * t) { hit = true; break; }
        t += d * 0.85;
        if (t > 7.5) break;
    }

    if (hit) {
        float3 p = ro + rd * t;
        float e = 0.0018 * t;
        float2 k = float2(1, -1);
        float3 n = SafeNorm(
            k.xyy * MetaDE(p + k.xyy * e) +
            k.yyx * MetaDE(p + k.yyx * e) +
            k.yxy * MetaDE(p + k.yxy * e) +
            k.xxx * MetaDE(p + k.xxx * e));

        float3 V = -rd;
        float NoV = saturate(dot(n, V));
        float3 refl = MetaBackdrop(reflect(-V, n));

        // Chromatic dispersion: 3 distinct R/G/B refractive rays
        float3 rR = refract(rd, n, 1.0 / 1.38);
        float3 rG = refract(rd, n, 1.0 / 1.47);
        float3 rB = refract(rd, n, 1.0 / 1.58);
        float3 refrCol = float3(
            MetaBackdrop(length(rR) > 0.01 ? rR : reflect(-V, n)).r,
            MetaBackdrop(length(rG) > 0.01 ? rG : reflect(-V, n)).g,
            MetaBackdrop(length(rB) > 0.01 ? rB : reflect(-V, n)).b);

        // Thin-film soap-bubble Fresnel iridescence
        float filmPhase = 2.4 * NoV + 0.35 * time + 0.5 * treble * intensity;
        float3 thinFilm = 0.5 + 0.5 * cos(TAU * filmPhase + float3(0.0, 2.09, 4.18));
        float fres = 0.05 + 0.95 * pow(max(1.0 - NoV, 1e-5), 4.2);

        col = lerp(refrCol * 1.15, refl * lerp(float3(1,1,1), thinFilm * 1.6, 0.72), fres);

        // Crisp specular glints
        float3 L1 = SafeNorm(float3(0.5, 0.9, -0.4));
        float3 L2 = SafeNorm(float3(-0.7, 0.4, 0.5));
        col += float3(1.8, 1.9, 2.1) * pow(max(dot(n, SafeNorm(L1 + V)), 0.0), 96.0);
        col += float3(1.2, 0.7, 1.8) * pow(max(dot(n, SafeNorm(L2 + V)), 0.0), 64.0);
    }

    WriteOut(id.xy, col);
}
)";

// -----------------------------------------------------------------------------
// Scene 8: Bioluminescent Jellyfish
// -----------------------------------------------------------------------------
const char* kScene8Hlsl = R"(
float JellyDE(float3 p, float pulse, out float partMask) {
    // Gentle swim drift & tilt
    float3 q = p - float3(0.18 * sin(phase.x * 0.4), 0.16 * sin(phase.x * 0.85) + 0.18 * beat * intensity, 0.0);
    float tilt = 0.12 * cos(phase.x * 0.4);
    float ct = cos(tilt), st = sin(tilt);
    q.xy = float2(q.x * ct - q.y * st, q.x * st + q.y * ct);

    // Bell dome with beat-synced contraction & scalloped rim
    float bellR = 0.76 - 0.14 * pulse;
    float ang = SafeAtan2(q.z, q.x);
    float scallop = 0.04 * cos(10.0 * ang) * smoothstep(0.15, 0.7, length(q.xz));
    float3 qb = q - float3(0.0, 0.12 + 0.08 * pulse, 0.0);
    qb.y *= 1.18 + 0.25 * pulse;
    float dOuter = length(qb) - bellR - scallop;
    float dInner = (bellR - 0.09) - length(qb - float3(0.0, -0.05, 0.0));
    float dCut = -qb.y - 0.08;
    float dBell = max(max(dOuter, dInner), dCut);

    // 8 silk-like audio-rippled tentacles
    float dTent = 1e6;
    [unroll] for (int i = 0; i < 8; ++i) {
        float a = (float)i * (TAU / 8.0) + phase.y * 0.18;
        float rad = (i < 4) ? 0.22 : 0.48;
        float ty = clamp(-q.y, 0.0, 2.2);
        float wIdx = WaveL((i * 29 + (int)(ty * 40.0)) & 255);
        float waveAmp = (0.06 + 0.14 * ty) * (0.6 + 0.8 * mid * intensity);
        float3 tp = float3(
            cos(a) * rad + sin(ty * 3.4 - phase.y * 1.4 + (float)i) * waveAmp + 0.06 * wIdx * intensity,
            -ty,
            sin(a) * rad + cos(ty * 3.0 - phase.y * 1.2 + (float)i * 1.3) * waveAmp);
        float thick = lerp(0.036, 0.006, ty / 2.2);
        dTent = min(dTent, length(q - tp) - thick);
    }

    partMask = (dBell < dTent) ? 0.0 : 1.0;
    return Smin(dBell, dTent, 0.06);
}

[numthreads(8, 8, 1)]
void CSJellyfish(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float2 uv = (float2(id.xy) + 0.5 - res * 0.5) / res.y;

    float camA = phase.x * 0.14 + 0.3;
    float3 ro = float3(cos(camA) * 3.1, -0.32 + 0.15 * sin(phase.y * 0.3), sin(camA) * 3.1);
    float3 fw = SafeNorm(float3(0.0, -0.25, 0.0) - ro);
    float3 rt = SafeNorm(cross(float3(0, 1, 0), fw));
    float3 up = cross(fw, rt);
    float3 rd = SafeNorm(fw * 1.35 + rt * uv.x - up * uv.y);

    // Abyssal ocean backdrop + volumetric surface light shafts
    float3 col = lerp(float3(0.004, 0.012, 0.035), float3(0.015, 0.055, 0.11), saturate(rd.y * 0.6 + 0.4));
    float shaft = pow(max(0.5 + 0.5 * sin(uv.x * 9.0 + uv.y * 3.5 + time * 0.35), 1e-4), 5.0);
    col += float3(0.06, 0.24, 0.38) * shaft * saturate(uv.y + 0.6) * (0.45 + 0.9 * bass * intensity);

    // Drifting bokeh plankton
    [unroll] for (int p = 0; p < 12; ++p) {
        float fp = (float)p;
        float2 pp = float2(sin(fp * 2.7 + time * (0.12 + 0.03 * fp)) * 0.85,
                           frac(fp * 0.17 + time * (0.04 + 0.01 * fp)) * 1.3 - 0.65);
        float d = length(uv - pp);
        float bokeh = smoothstep(0.025, 0.006, d) * (0.35 + 0.65 * Spec((p * 5) & 63));
        col += lerp(float3(0.2, 0.9, 1.0), float3(0.9, 0.4, 1.0), frac(fp * 0.37)) * bokeh * 0.22;
    }

    float pulse = 0.5 + 0.5 * sin(phase.x * 1.8) + 0.45 * beat * intensity;
    int steps = 50 + (int)(36.0 * quality);
    float t = 0.5, mask = 0.0;
    float3 glow = 0.0;

    [loop] for (int i = 0; i < steps; ++i) {
        float3 p = ro + rd * t;
        float d = JellyDE(p, pulse, mask);

        // Translucent volumetric bioluminescence along ray
        float ang = SafeAtan2(p.z, p.x);
        float rib = 0.5 + 0.5 * cos(12.0 * ang + phase.z * 0.5);
        float sp = SpecSmooth(saturate(abs(ang) / PI));
        float3 bellCol = lerp(float3(0.10, 0.88, 1.0), float3(1.0, 0.22, 0.82), saturate(rib * 0.7 + specCentroid * 0.4));
        float3 tentCol = lerp(float3(0.25, 0.65, 1.0), float3(1.0, 0.55, 0.25), saturate(-p.y * 0.5));
        float3 emit = lerp(bellCol, tentCol, mask) * (0.55 + 1.15 * sp * intensity + 0.55 * beat * intensity);

        float dens = exp(-max(d, 0.0) * 14.0);
        float st = clamp(d * 0.55, 0.025, 0.14);
        glow += emit * dens * st * 0.85;
        t += st;
        if (t > 5.8) break;
    }

    col += glow;
    WriteOut(id.xy, col);
}
)";

// -----------------------------------------------------------------------------
// Scene 9: Crystal Audio Cathedral
// -----------------------------------------------------------------------------
const char* kScene9Hlsl = R"(
float CathedralDE(float3 p, out int matId, out float specVal) {
    float cellZ = 5.0;
    float iz = floor(p.z / cellZ);
    float lz = p.z - (iz + 0.5) * cellZ;

    int bi = (int)(abs(iz) * 7.0) & 63;
    specVal = Spec(bi);

    // Left & right crystal pillars (hexagonal prism approximation)
    float px = abs(p.x) - 3.35;
    float pillarH = 3.2 + 2.4 * specVal * intensity + 0.6 * bass * intensity;
    float hex = max(abs(px) * 0.866025 + abs(lz) * 0.5, abs(lz)) - 0.52;
    float dPillar = max(hex, p.y - pillarH);

    // Overhead pointed Gothic crystal arch
    float3 qa = float3(abs(p.x), p.y - 4.8, lz);
    float dArch = max(length(float2(qa.x * 0.55 + qa.y * 0.83, qa.z)) - 0.42, -p.y + 3.0);
    dArch = max(dArch, abs(p.x) - 3.6);

    // Suspended rotating floating octahedron prism down the nave center
    float3 qp = float3(p.x, p.y - (2.4 + 0.35 * sin(phase.x * 0.8 + iz)), lz);
    float ca = cos(phase.y * 0.6 + iz), sa = sin(phase.y * 0.6 + iz);
    qp.xz = float2(qp.x * ca - qp.z * sa, qp.x * sa + qp.z * ca);
    float prismR = 0.48 + 0.25 * mid * intensity + 0.16 * beat * intensity;
    float dPrism = (abs(qp.x) + abs(qp.y) + abs(qp.z)) * 0.57735 - prismR;

    float d = dPillar; matId = 0;
    if (dArch < d) { d = dArch; matId = 1; }
    if (dPrism < d) { d = dPrism; matId = 2; }
    return d;
}

float3 CathedralShade(float3 ro, float3 rd, float3 p, int matId, float specVal, float t) {
    float e = 0.002 * (1.0 + t * 0.15);
    int mTmp; float sTmp;
    float2 k = float2(1, -1);
    float3 n = SafeNorm(
        k.xyy * CathedralDE(p + k.xyy * e, mTmp, sTmp) +
        k.yyx * CathedralDE(p + k.yyx * e, mTmp, sTmp) +
        k.yxy * CathedralDE(p + k.yxy * e, mTmp, sTmp) +
        k.xxx * CathedralDE(p + k.xxx * e, mTmp, sTmp));

    float3 V = -rd;
    float fres = 0.08 + 0.92 * pow(max(1.0 - saturate(dot(n, V)), 1e-5), 3.6);
    float3 L = SafeNorm(float3(0.35, 0.9, -0.25));
    float diff = 0.25 + 0.75 * max(dot(n, L), 0.0);

    float3 neonCyan = float3(0.15, 0.92, 1.0);
    float3 neonMag = float3(1.0, 0.22, 0.85);
    float3 neonGold = float3(1.0, 0.78, 0.30);
    float3 ribCol = lerp(neonCyan, neonMag, saturate(specCentroid + 0.25 * sin(p.z * 0.2 + phase.z * 0.2)));

    float3 col = float3(0.02, 0.03, 0.07) * diff;
    if (matId == 0) {
        float rib = exp(-abs(frac(p.y * 1.2) - 0.5) * 14.0);
        col += ribCol * (rib * (0.65 + 1.5 * specVal * intensity) + fres * 0.9);
    } else if (matId == 1) {
        col += lerp(neonCyan, neonGold, 0.4) * (fres * 0.85 + 0.35 * beat * intensity);
    } else {
        // Refractive glowing central crystal prism
        float3 prismCol = Pal(dot(n, V) * 0.5 + phase.z * 0.1 + p.z * 0.05,
                              float3(0.5, 0.5, 0.6), float3(0.5, 0.45, 0.4),
                              float3(1.0, 1.0, 1.0), float3(0.0, 0.33, 0.67));
        col += prismCol * (0.8 + 1.2 * beat * intensity) + fres * 1.2;
    }
    return col * exp(-t * 0.035);
}

[numthreads(8, 8, 1)]
void CSCathedral(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float2 uv = (float2(id.xy) + 0.5 - res * 0.5) / res.y;

    float3 ro = float3(0.32 * sin(time * 0.45), 1.65 + 0.12 * sin(time * 0.9), time * 3.2);
    float3 rd = SafeNorm(float3(uv.x, -uv.y + 0.04, 1.2));

    float3 col = float3(0.012, 0.018, 0.042);
    // Volumetric diagonal stained-glass god rays
    float shaft = pow(max(0.5 + 0.5 * sin(uv.x * 7.0 - uv.y * 5.0 + time * 0.3), 1e-4), 6.0);
    col += lerp(float3(0.1, 0.5, 0.9), float3(0.8, 0.2, 0.7), specCentroid) * shaft * (0.28 + 0.5 * bass * intensity);

    int steps = 54 + (int)(36.0 * quality);
    float tFloor = (rd.y < -1e-4) ? (-ro.y / rd.y) : 1e9;
    float tMax = min(tFloor, 42.0);

    float t = 0.2, specVal = 0.0;
    int matId = 0;
    bool hit = false;
    float3 glow = 0.0;

    [loop] for (int i = 0; i < steps; ++i) {
        float3 p = ro + rd * t;
        float d = CathedralDE(p, matId, specVal);
        glow += float3(0.15, 0.75, 1.0) * exp(-max(d, 0.0) * 6.0) * 0.015 * (0.5 + specVal * intensity);
        if (d < 0.002 * t) { hit = true; break; }
        t += max(d * 0.85, 0.02);
        if (t > tMax) break;
    }

    if (hit) {
        col = CathedralShade(ro, rd, ro + rd * t, matId, specVal, t);
    } else if (rd.y < -1e-4 && tFloor < 45.0) {
        // Mirrored obsidian cathedral floor with analytical reflection trace
        float3 pf = ro + rd * tFloor;
        float2 tile = abs(frac(pf.xz * 0.5 + 0.5) - 0.5);
        float grout = smoothstep(0.01, 0.04, min(tile.x, tile.y));
        float3 rDir = float3(rd.x, -rd.y, rd.z);
        float tr = 0.15, sR = 0.0; int mR = 0; bool hitR = false;
        [loop] for (int j = 0; j < 28; ++j) {
            float d = CathedralDE(pf + rDir * tr, mR, sR);
            if (d < 0.01 * tr) { hitR = true; break; }
            tr += max(d * 0.9, 0.04);
            if (tr > 28.0) break;
        }
        float3 refl = hitR ? CathedralShade(pf, rDir, pf + rDir * tr, mR, sR, tr) : float3(0.02, 0.03, 0.06);
        float centerGlow = exp(-abs(pf.x) * 1.4) * (0.25 + 0.5 * beat * intensity);
        col = (float3(0.012, 0.015, 0.03) + refl * 0.72) * (0.4 + 0.6 * grout);
        col += float3(0.15, 0.85, 1.0) * centerGlow * exp(-tFloor * 0.04);
    }

    col += glow * (0.7 + 0.7 * beat * intensity);
    WriteOut(id.xy, col);
}
)";

bool CreateTex2D(ID3D11Device* dev, int w, int h, DXGI_FORMAT fmt,
                 ComPtr<ID3D11Texture2D>& tex,
                 ComPtr<ID3D11ShaderResourceView>& srv,
                 ComPtr<ID3D11UnorderedAccessView>& uav) {
    D3D11_TEXTURE2D_DESC td = {};
    td.Width = static_cast<UINT>(w);
    td.Height = static_cast<UINT>(h);
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = fmt;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    if (FAILED(dev->CreateTexture2D(&td, nullptr, &tex))) return false;
    if (FAILED(dev->CreateShaderResourceView(tex.Get(), nullptr, &srv))) return false;
    if (FAILED(dev->CreateUnorderedAccessView(tex.Get(), nullptr, &uav))) return false;
    return true;
}

struct Tex2D {
    ComPtr<ID3D11Texture2D> t;
    ComPtr<ID3D11ShaderResourceView> srv;
    ComPtr<ID3D11UnorderedAccessView> uav;
    void Reset() { srv.Reset(); uav.Reset(); t.Reset(); }
};

} // namespace

struct ModernVisPack::Impl {
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    ComPtr<ID3D11Buffer> cb;
    ComPtr<ID3D11SamplerState> sampClamp;
    ComPtr<ID3D11SamplerState> sampWrap;

    // Scene shaders
    ComPtr<ID3D11ComputeShader> csFerro;
    ComPtr<ID3D11ComputeShader> csChladni;
    ComPtr<ID3D11ComputeShader> csFluidInit;
    ComPtr<ID3D11ComputeShader> csFluidAdvect;
    ComPtr<ID3D11ComputeShader> csFluidDiv;
    ComPtr<ID3D11ComputeShader> csFluidJacobi;
    ComPtr<ID3D11ComputeShader> csFluidProj;
    ComPtr<ID3D11ComputeShader> csFluidRender;
    ComPtr<ID3D11ComputeShader> csGalaxyInit;
    ComPtr<ID3D11ComputeShader> csGalaxyClear;
    ComPtr<ID3D11ComputeShader> csGalaxySim;
    ComPtr<ID3D11ComputeShader> csGalaxySplat;
    ComPtr<ID3D11ComputeShader> csGalaxyResolve;
    ComPtr<ID3D11ComputeShader> csAurora;
    ComPtr<ID3D11ComputeShader> csSynthwave;
    ComPtr<ID3D11ComputeShader> csRdInit;
    ComPtr<ID3D11ComputeShader> csRdStep;
    ComPtr<ID3D11ComputeShader> csRdRender;
    ComPtr<ID3D11ComputeShader> csMetaballs;
    ComPtr<ID3D11ComputeShader> csJellyfish;
    ComPtr<ID3D11ComputeShader> csCathedral;

    // Private simulation targets (Scene 2: Fluid, Scene 6: Gray-Scott RD)
    Tex2D fluidVel[2];
    Tex2D fluidDye[2];
    Tex2D fluidDiv;
    Tex2D fluidPress[2];
    int fluidVelCur = 0;
    int fluidDyeCur = 0;
    int fluidPressCur = 0;
    bool fluidReady = false;

    Tex2D rd[2];
    int rdCur = 0;
    bool rdReady = false;

    // Scene 3: Galaxy Swarm persistent particle buffer & dynamic atomic splat buffer
    ComPtr<ID3D11Buffer> galaxyBuf;
    ComPtr<ID3D11UnorderedAccessView> galaxyUav;
    bool galaxyReady = false;

    ComPtr<ID3D11Buffer> accumBuf;
    ComPtr<ID3D11UnorderedAccessView> accumUav;
    int accumW = 0;
    int accumH = 0;

    int lastScene = -1;
    float phase[4] = {};
    float chladniM1 = 3.0f, chladniN1 = 5.0f, chladniM2 = 4.0f, chladniN2 = 7.0f;
    float chladniBlend = 0.0f;
    bool ok = false;
    std::string error;

    void ClearBindings() {
        if (!ctx) return;
        ID3D11UnorderedAccessView* noUavs[5] = {};
        ctx->CSSetUnorderedAccessViews(0, 5, noUavs, nullptr);
        ID3D11ShaderResourceView* noSrvs[5] = {};
        ctx->CSSetShaderResources(0, 5, noSrvs);
    }

    void UploadCb(const CbModern& c) {
        D3D11_MAPPED_SUBRESOURCE m = {};
        if (SUCCEEDED(ctx->Map(cb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
            std::memcpy(m.pData, &c, sizeof(c));
            ctx->Unmap(cb.Get(), 0);
        }
        ID3D11Buffer* cbs[1] = { cb.Get() };
        ctx->CSSetConstantBuffers(0, 1, cbs);
        ID3D11SamplerState* samps[2] = { sampClamp.Get(), sampWrap.Get() };
        ctx->CSSetSamplers(0, 2, samps);
    }

    bool EnsureAccum(int w, int h) {
        if (accumW == w && accumH == h && accumBuf && accumUav) return true;
        accumUav.Reset();
        accumBuf.Reset();
        accumW = accumH = 0;

        D3D11_BUFFER_DESC bd = {};
        bd.ByteWidth = static_cast<UINT>(w) * static_cast<UINT>(h) * 16u;
        bd.Usage = D3D11_USAGE_DEFAULT;
        bd.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
        bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
        if (FAILED(dev->CreateBuffer(&bd, nullptr, &accumBuf))) return false;

        D3D11_UNORDERED_ACCESS_VIEW_DESC ud = {};
        ud.Format = DXGI_FORMAT_R32_TYPELESS;
        ud.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
        ud.Buffer.NumElements = static_cast<UINT>(w) * static_cast<UINT>(h) * 4u;
        ud.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
        if (FAILED(dev->CreateUnorderedAccessView(accumBuf.Get(), &ud, &accumUav))) {
            accumBuf.Reset();
            return false;
        }
        accumW = w;
        accumH = h;
        return true;
    }

    bool EnsureFluid() {
        if (fluidReady) return true;
        for (auto& t : fluidVel) {
            if (!CreateTex2D(dev.Get(), kFluidW, kFluidH, DXGI_FORMAT_R16G16_FLOAT, t.t, t.srv, t.uav)) return false;
        }
        for (auto& t : fluidDye) {
            if (!CreateTex2D(dev.Get(), kFluidW, kFluidH, DXGI_FORMAT_R16G16B16A16_FLOAT, t.t, t.srv, t.uav)) return false;
        }
        if (!CreateTex2D(dev.Get(), kFluidW, kFluidH, DXGI_FORMAT_R16_FLOAT, fluidDiv.t, fluidDiv.srv, fluidDiv.uav)) return false;
        for (auto& t : fluidPress) {
            if (!CreateTex2D(dev.Get(), kFluidW, kFluidH, DXGI_FORMAT_R16_FLOAT, t.t, t.srv, t.uav)) return false;
        }
        fluidReady = true;
        return true;
    }

    bool EnsureRd() {
        if (rdReady) return true;
        for (auto& t : rd) {
            if (!CreateTex2D(dev.Get(), kRdW, kRdH, DXGI_FORMAT_R16G16_FLOAT, t.t, t.srv, t.uav)) return false;
        }
        rdReady = true;
        return true;
    }

    bool EnsureGalaxy() {
        if (galaxyReady) return true;
        D3D11_BUFFER_DESC bd = {};
        bd.ByteWidth = static_cast<UINT>(kGalaxyParticles) * sizeof(GalaxyParticle);
        bd.Usage = D3D11_USAGE_DEFAULT;
        bd.BindFlags = D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE;
        bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        bd.StructureByteStride = sizeof(GalaxyParticle);
        if (FAILED(dev->CreateBuffer(&bd, nullptr, &galaxyBuf))) return false;

        D3D11_UNORDERED_ACCESS_VIEW_DESC ud = {};
        ud.Format = DXGI_FORMAT_UNKNOWN;
        ud.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
        ud.Buffer.NumElements = kGalaxyParticles;
        if (FAILED(dev->CreateUnorderedAccessView(galaxyBuf.Get(), &ud, &galaxyUav))) {
            galaxyBuf.Reset();
            return false;
        }
        galaxyReady = true;
        return true;
    }

    void ResetAll() {
        ClearBindings();
        for (auto& t : fluidVel) t.Reset();
        for (auto& t : fluidDye) t.Reset();
        fluidDiv.Reset();
        for (auto& t : fluidPress) t.Reset();
        fluidReady = false;
        for (auto& t : rd) t.Reset();
        rdReady = false;
        galaxyUav.Reset();
        galaxyBuf.Reset();
        galaxyReady = false;
        accumUav.Reset();
        accumBuf.Reset();
        accumW = accumH = 0;

        csFerro.Reset();
        csChladni.Reset();
        csFluidInit.Reset();
        csFluidAdvect.Reset();
        csFluidDiv.Reset();
        csFluidJacobi.Reset();
        csFluidProj.Reset();
        csFluidRender.Reset();
        csGalaxyInit.Reset();
        csGalaxyClear.Reset();
        csGalaxySim.Reset();
        csGalaxySplat.Reset();
        csGalaxyResolve.Reset();
        csAurora.Reset();
        csSynthwave.Reset();
        csRdInit.Reset();
        csRdStep.Reset();
        csRdRender.Reset();
        csMetaballs.Reset();
        csJellyfish.Reset();
        csCathedral.Reset();

        sampWrap.Reset();
        sampClamp.Reset();
        cb.Reset();
        ctx.Reset();
        dev.Reset();
        lastScene = -1;
        ok = false;
    }
};

const VisPackSceneDesc& ModernVisPack::Desc(int idx) {
    return kModernDescs[idx < 0 ? 0 : (idx >= kCount ? kCount - 1 : idx)];
}

ModernVisPack::ModernVisPack() : impl_(std::make_unique<Impl>()) {}
ModernVisPack::~ModernVisPack() { Shutdown(); }

bool ModernVisPack::Init(ID3D11Device* dev, ID3D11DeviceContext* ctx) {
    Shutdown();
    if (!dev || !ctx) {
        impl_->error = "ModernVisPack::Init received null device or context";
        return false;
    }
    impl_->dev = dev;
    impl_->ctx = ctx;

    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = sizeof(CbModern);
    bd.Usage = D3D11_USAGE_DYNAMIC;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(dev->CreateBuffer(&bd, nullptr, &impl_->cb))) {
        impl_->error = "Failed to create ModernVisPack constant buffer";
        Shutdown();
        return false;
    }

    D3D11_SAMPLER_DESC sd = {};
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    sd.MaxLOD = D3D11_FLOAT32_MAX;
    if (FAILED(dev->CreateSamplerState(&sd, &impl_->sampClamp))) {
        impl_->error = "Failed to create clamp sampler";
        Shutdown();
        return false;
    }
    sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_WRAP;
    if (FAILED(dev->CreateSamplerState(&sd, &impl_->sampWrap))) {
        impl_->error = "Failed to create wrap sampler";
        Shutdown();
        return false;
    }

    struct ShaderJob {
        const char* srcName;
        const char* sceneHlsl;
        const char* entry;
        ComPtr<ID3D11ComputeShader>* dst;
    };
    const ShaderJob jobs[] = {
        { "vis_modern_0.hlsl", kScene0Hlsl, "CSFerrofluid",    &impl_->csFerro },
        { "vis_modern_1.hlsl", kScene1Hlsl, "CSChladni",       &impl_->csChladni },
        { "vis_modern_2.hlsl", kScene2Hlsl, "CSFluidInit",     &impl_->csFluidInit },
        { "vis_modern_2.hlsl", kScene2Hlsl, "CSFluidAdvect",   &impl_->csFluidAdvect },
        { "vis_modern_2.hlsl", kScene2Hlsl, "CSFluidDiv",      &impl_->csFluidDiv },
        { "vis_modern_2.hlsl", kScene2Hlsl, "CSFluidJacobi",   &impl_->csFluidJacobi },
        { "vis_modern_2.hlsl", kScene2Hlsl, "CSFluidProj",     &impl_->csFluidProj },
        { "vis_modern_2.hlsl", kScene2Hlsl, "CSFluidRender",   &impl_->csFluidRender },
        { "vis_modern_3.hlsl", kScene3Hlsl, "CSGalaxyInit",    &impl_->csGalaxyInit },
        { "vis_modern_3.hlsl", kScene3Hlsl, "CSGalaxyClear",   &impl_->csGalaxyClear },
        { "vis_modern_3.hlsl", kScene3Hlsl, "CSGalaxySim",     &impl_->csGalaxySim },
        { "vis_modern_3.hlsl", kScene3Hlsl, "CSGalaxySplat",   &impl_->csGalaxySplat },
        { "vis_modern_3.hlsl", kScene3Hlsl, "CSGalaxyResolve", &impl_->csGalaxyResolve },
        { "vis_modern_4.hlsl", kScene4Hlsl, "CSAurora",        &impl_->csAurora },
        { "vis_modern_5.hlsl", kScene5Hlsl, "CSSynthwave",     &impl_->csSynthwave },
        { "vis_modern_6.hlsl", kScene6Hlsl, "CSRdInit",        &impl_->csRdInit },
        { "vis_modern_6.hlsl", kScene6Hlsl, "CSRdStep",        &impl_->csRdStep },
        { "vis_modern_6.hlsl", kScene6Hlsl, "CSRdRender",      &impl_->csRdRender },
        { "vis_modern_7.hlsl", kScene7Hlsl, "CSMetaballs",     &impl_->csMetaballs },
        { "vis_modern_8.hlsl", kScene8Hlsl, "CSJellyfish",     &impl_->csJellyfish },
        { "vis_modern_9.hlsl", kScene9Hlsl, "CSCathedral",     &impl_->csCathedral },
    };

    std::map<std::string, std::string> sources;
    for (const auto& j : jobs) {
        if (sources.find(j.srcName) == sources.end()) {
            sources[j.srcName] = std::string(kCommonHlsl) + j.sceneHlsl;
        }
    }

    struct CompileResult {
        ComPtr<ID3DBlob> blob;
        std::string errMsg;
    };
    std::vector<std::future<CompileResult>> futures;
    futures.reserve(std::size(jobs));
    std::atomic<int> hits{ 0 }, misses{ 0 };

    for (const auto& j : jobs) {
        const std::string& src = sources[j.srcName];
        futures.push_back(std::async(std::launch::async, [&src, &hits, &misses, name = j.srcName, entry = j.entry]() -> CompileResult {
            ShaderCache::ThreadCounters() = {};
            ComPtr<ID3DBlob> blob, err;
            const HRESULT hr = ShaderCache::CompileHlsl(src.data(), src.size(), name, entry, "cs_5_0",
                                                        D3DCOMPILE_OPTIMIZATION_LEVEL3, &blob, &err);
            hits += ShaderCache::ThreadCounters().hits;
            misses += ShaderCache::ThreadCounters().misses;
            CompileResult res;
            if (FAILED(hr)) {
                res.errMsg = std::string(entry) + ": ";
                if (err) res.errMsg += static_cast<const char*>(err->GetBufferPointer());
                else res.errMsg += "D3DCompile failed";
                return res;
            }
            res.blob = blob;
            return res;
        }));
    }

    std::string firstErr;
    for (size_t i = 0; i < std::size(jobs); ++i) {
        CompileResult r = futures[i].get();
        if (!r.blob) {
            if (firstErr.empty()) firstErr = r.errMsg;
            continue;
        }
        if (FAILED(dev->CreateComputeShader(r.blob->GetBufferPointer(), r.blob->GetBufferSize(), nullptr, jobs[i].dst->GetAddressOf()))) {
            if (firstErr.empty()) firstErr = std::string(jobs[i].entry) + ": CreateComputeShader failed";
        }
    }
    ShaderCache::ThreadCounters().hits += hits.load();
    ShaderCache::ThreadCounters().misses += misses.load();

    if (!firstErr.empty()) {
        impl_->error = firstErr;
        OutputDebugStringA(firstErr.c_str());
        Shutdown();
        return false;
    }

    impl_->ok = true;
    impl_->error.clear();
    return true;
}

void ModernVisPack::Shutdown() {
    if (impl_) impl_->ResetAll();
}

bool ModernVisPack::Ok() const {
    return impl_ && impl_->ok;
}

const char* ModernVisPack::Error() const {
    return impl_ ? impl_->error.c_str() : "";
}

double ModernVisPack::Render(int idx, const VisPackFrame& f, int width, int height,
                             ID3D11UnorderedAccessView* dstUav, ID3D11ShaderResourceView* prevSrv) {
    if (!impl_ || !impl_->ok || !dstUav || width < 8 || height < 8) return 0.0;
    idx = std::clamp(idx, 0, kCount - 1);

    const float dt = std::clamp(f.dt, 0.0001f, 0.1f);
    const float quality = std::clamp(f.quality, 0.0f, 2.0f);
    const float intensity = std::clamp(f.intensity, 0.0f, 2.0f);

    impl_->phase[0] = std::fmod(impl_->phase[0] + dt * (0.18f + 0.85f * f.bass * intensity), kTau);
    impl_->phase[1] = std::fmod(impl_->phase[1] + dt * (0.22f + 0.75f * f.mid * intensity), kTau);
    impl_->phase[2] = std::fmod(impl_->phase[2] + dt * (0.12f + 0.65f * f.treble * intensity), kTau);
    impl_->phase[3] = std::fmod(impl_->phase[3] + dt * (0.15f + 0.55f * f.level * intensity), kTau);

    CbModern c = {};
    c.res[0] = static_cast<float>(width);
    c.res[1] = static_cast<float>(height);
    c.time = f.time;
    c.dt = dt;
    c.bass = f.bass;
    c.mid = f.mid;
    c.treble = f.treble;
    c.level = f.level;
    c.beat = f.beat;
    c.flux = f.flux;
    c.centroid = f.centroid;
    c.quality = quality;
    c.intensity = intensity;
    c.frame = static_cast<uint32_t>(std::max(0, f.frame));
    c.sceneIdx = static_cast<uint32_t>(idx);
    c.flags = (prevSrv ? 1u : 0u);
    std::memcpy(c.phase, impl_->phase, sizeof(c.phase));
    std::memcpy(c.spec, f.spectrum, sizeof(c.spec));
    std::memcpy(c.peak, f.peakHold, sizeof(c.peak));
    std::memcpy(c.waveL, f.waveL, sizeof(c.waveL));
    std::memcpy(c.waveR, f.waveR, sizeof(c.waveR));

    const int gx = (width + 7) / 8;
    const int gy = (height + 7) / 8;
    const double px = static_cast<double>(width) * static_cast<double>(height);
    double work = 0.0;
    const bool sceneChanged = (impl_->lastScene != idx);
    impl_->lastScene = idx;

    switch (idx) {
    case 0: { // Audio Ferrofluid Core
        impl_->UploadCb(c);
        impl_->ctx->CSSetShader(impl_->csFerro.Get(), nullptr, 0);
        ID3D11UnorderedAccessView* uavs[1] = { dstUav };
        impl_->ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
        impl_->ctx->Dispatch(gx, gy, 1);
        impl_->ClearBindings();
        const int ss = (quality > 1.35f) ? 2 : 1;
        work = px * ss * ss * (60.0 + 44.0 * quality);
    } break;

    case 1: { // Chladni Cymatics Plate
        // Pick top two dominant FFT pitch bins (bins 2..48) to drive nodal mode numbers (m, n)
        int b1 = 4, b2 = 12;
        float v1 = -1.0f, v2 = -1.0f;
        for (int b = 2; b < 48; ++b) {
            const float v = f.spectrum[b];
            if (v > v1) {
                v2 = v1; b2 = b1;
                v1 = v;  b1 = b;
            } else if (v > v2) {
                v2 = v;  b2 = b;
            }
        }
        const float tm1 = static_cast<float>(2 + (b1 % 6));
        float tn1 = static_cast<float>(3 + ((b1 / 3 + 2) % 6));
        if (std::abs(tm1 - tn1) < 0.5f) tn1 += 1.0f;
        const float tm2 = static_cast<float>(2 + (b2 % 7));
        float tn2 = static_cast<float>(3 + ((b2 / 2 + 1) % 7));
        if (std::abs(tm2 - tn2) < 0.5f) tn2 += 1.0f;

        const float lerpRate = 1.0f - std::exp(-dt * 2.5f);
        impl_->chladniM1 += (tm1 - impl_->chladniM1) * lerpRate;
        impl_->chladniN1 += (tn1 - impl_->chladniN1) * lerpRate;
        impl_->chladniM2 += (tm2 - impl_->chladniM2) * lerpRate;
        impl_->chladniN2 += (tn2 - impl_->chladniN2) * lerpRate;
        impl_->chladniBlend = 0.5f + 0.5f * std::sin(impl_->phase[1] * 0.45f);

        c.p0[0] = impl_->chladniM1;
        c.p0[1] = impl_->chladniN1;
        c.p0[2] = impl_->chladniM2;
        c.p0[3] = impl_->chladniN2;
        c.p1[0] = (f.centroid > 0.45f) ? 1.0f : -1.0f;
        c.p1[1] = std::clamp(0.15f * f.flux + 0.65f * f.beat * intensity, 0.0f, 1.0f);
        c.p1[2] = 0.22f * std::sin(impl_->phase[3] * 0.25f);
        c.p1[3] = impl_->chladniBlend;

        impl_->UploadCb(c);
        impl_->ctx->CSSetShader(impl_->csChladni.Get(), nullptr, 0);
        ID3D11UnorderedAccessView* uavs[1] = { dstUav };
        impl_->ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
        impl_->ctx->Dispatch(gx, gy, 1);
        impl_->ClearBindings();
        work = px * 16.0;
    } break;

    case 2: { // Navier-Stokes Neon Ink
        const bool wasReady = impl_->fluidReady;
        if (!impl_->EnsureFluid()) return 0.0;
        c.p0[0] = static_cast<float>(kFluidW);
        c.p0[1] = static_cast<float>(kFluidH);
        impl_->UploadCb(c);

        const int fgx = (kFluidW + 7) / 8;
        const int fgy = (kFluidH + 7) / 8;

        if (!wasReady || sceneChanged) {
            impl_->ctx->CSSetShader(impl_->csFluidInit.Get(), nullptr, 0);
            ID3D11UnorderedAccessView* initUavs[4] = {
                nullptr, impl_->fluidVel[0].uav.Get(), impl_->fluidDye[0].uav.Get(), impl_->fluidPress[0].uav.Get()
            };
            impl_->ctx->CSSetUnorderedAccessViews(0, 4, initUavs, nullptr);
            impl_->ctx->Dispatch(fgx, fgy, 1);
            impl_->ClearBindings();
            impl_->fluidVelCur = 0;
            impl_->fluidDyeCur = 0;
            impl_->fluidPressCur = 0;
        }

        // 1. Advect velocity + vorticity confinement + audio jet impulses
        const int velNext = 1 - impl_->fluidVelCur;
        {
            impl_->ctx->CSSetShader(impl_->csFluidAdvect.Get(), nullptr, 0);
            ID3D11ShaderResourceView* srvs[2] = { nullptr, impl_->fluidVel[impl_->fluidVelCur].srv.Get() };
            impl_->ctx->CSSetShaderResources(0, 2, srvs);
            ID3D11UnorderedAccessView* uavs[2] = { nullptr, impl_->fluidVel[velNext].uav.Get() };
            impl_->ctx->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
            impl_->ctx->Dispatch(fgx, fgy, 1);
            impl_->ClearBindings();
        }

        // 2. Divergence
        {
            impl_->ctx->CSSetShader(impl_->csFluidDiv.Get(), nullptr, 0);
            ID3D11ShaderResourceView* srvs[2] = { nullptr, impl_->fluidVel[velNext].srv.Get() };
            impl_->ctx->CSSetShaderResources(0, 2, srvs);
            ID3D11UnorderedAccessView* uavs[4] = { nullptr, nullptr, nullptr, impl_->fluidDiv.uav.Get() };
            impl_->ctx->CSSetUnorderedAccessViews(0, 4, uavs, nullptr);
            impl_->ctx->Dispatch(fgx, fgy, 1);
            impl_->ClearBindings();
        }

        // 3. Pressure Jacobi iterations
        const int jacobiIters = 14 + static_cast<int>(10.0f * quality);
        impl_->ctx->CSSetShader(impl_->csFluidJacobi.Get(), nullptr, 0);
        for (int it = 0; it < jacobiIters; ++it) {
            const int pNext = 1 - impl_->fluidPressCur;
            ID3D11ShaderResourceView* srvs[5] = {
                nullptr, nullptr, nullptr, impl_->fluidDiv.srv.Get(), impl_->fluidPress[impl_->fluidPressCur].srv.Get()
            };
            impl_->ctx->CSSetShaderResources(0, 5, srvs);
            ID3D11UnorderedAccessView* uavs[5] = {
                nullptr, nullptr, nullptr, nullptr, impl_->fluidPress[pNext].uav.Get()
            };
            impl_->ctx->CSSetUnorderedAccessViews(0, 5, uavs, nullptr);
            impl_->ctx->Dispatch(fgx, fgy, 1);
            impl_->ClearBindings();
            impl_->fluidPressCur = pNext;
        }

        // 4. Project velocity + advect/inject dye
        const int dyeNext = 1 - impl_->fluidDyeCur;
        {
            impl_->ctx->CSSetShader(impl_->csFluidProj.Get(), nullptr, 0);
            ID3D11ShaderResourceView* srvs[5] = {
                nullptr,
                impl_->fluidVel[velNext].srv.Get(),
                impl_->fluidDye[impl_->fluidDyeCur].srv.Get(),
                nullptr,
                impl_->fluidPress[impl_->fluidPressCur].srv.Get()
            };
            impl_->ctx->CSSetShaderResources(0, 5, srvs);
            ID3D11UnorderedAccessView* uavs[3] = {
                nullptr, impl_->fluidVel[impl_->fluidVelCur].uav.Get(), impl_->fluidDye[dyeNext].uav.Get()
            };
            impl_->ctx->CSSetUnorderedAccessViews(0, 3, uavs, nullptr);
            impl_->ctx->Dispatch(fgx, fgy, 1);
            impl_->ClearBindings();
            impl_->fluidDyeCur = dyeNext;
        }

        // 5. Render upsampled dye with specular height-shading
        {
            impl_->ctx->CSSetShader(impl_->csFluidRender.Get(), nullptr, 0);
            ID3D11ShaderResourceView* srvs[3] = { nullptr, nullptr, impl_->fluidDye[impl_->fluidDyeCur].srv.Get() };
            impl_->ctx->CSSetShaderResources(0, 3, srvs);
            ID3D11UnorderedAccessView* uavs[1] = { dstUav };
            impl_->ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
            impl_->ctx->Dispatch(gx, gy, 1);
            impl_->ClearBindings();
        }
        work = static_cast<double>(kFluidW) * kFluidH * (jacobiIters + 4) + px;
    } break;

    case 3: { // Curl-Noise Galaxy Swarm
        const bool wasReady = impl_->galaxyReady;
        if (!impl_->EnsureGalaxy() || !impl_->EnsureAccum(width, height)) return 0.0;
        const int activeParticles = std::clamp(32768 + static_cast<int>(quality * 49152.0f), 32768, kGalaxyParticles);
        c.p0[0] = static_cast<float>(activeParticles);
        impl_->UploadCb(c);

        if (!wasReady || sceneChanged) {
            c.p0[0] = static_cast<float>(kGalaxyParticles);
            impl_->UploadCb(c);
            impl_->ctx->CSSetShader(impl_->csGalaxyInit.Get(), nullptr, 0);
            ID3D11UnorderedAccessView* uavs[3] = { nullptr, nullptr, impl_->galaxyUav.Get() };
            impl_->ctx->CSSetUnorderedAccessViews(0, 3, uavs, nullptr);
            impl_->ctx->Dispatch(kGalaxyParticles / 64, 1, 1);
            impl_->ClearBindings();
            c.p0[0] = static_cast<float>(activeParticles);
            impl_->UploadCb(c);
        }

        // 1. Clear atomic splat buffer
        {
            impl_->ctx->CSSetShader(impl_->csGalaxyClear.Get(), nullptr, 0);
            ID3D11UnorderedAccessView* uavs[2] = { nullptr, impl_->accumUav.Get() };
            impl_->ctx->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
            impl_->ctx->Dispatch(gx, gy, 1);
            impl_->ClearBindings();
        }
        // 2. Simulate curl-noise particle filaments
        {
            impl_->ctx->CSSetShader(impl_->csGalaxySim.Get(), nullptr, 0);
            ID3D11UnorderedAccessView* uavs[3] = { nullptr, nullptr, impl_->galaxyUav.Get() };
            impl_->ctx->CSSetUnorderedAccessViews(0, 3, uavs, nullptr);
            impl_->ctx->Dispatch((activeParticles + 63) / 64, 1, 1);
            impl_->ClearBindings();
        }
        // 3. Atomic 3D splat
        {
            impl_->ctx->CSSetShader(impl_->csGalaxySplat.Get(), nullptr, 0);
            ID3D11UnorderedAccessView* uavs[3] = { nullptr, impl_->accumUav.Get(), impl_->galaxyUav.Get() };
            impl_->ctx->CSSetUnorderedAccessViews(0, 3, uavs, nullptr);
            impl_->ctx->Dispatch((activeParticles + 63) / 64, 1, 1);
            impl_->ClearBindings();
        }
        // 4. Resolve with prevSrv motion trails
        {
            impl_->ctx->CSSetShader(impl_->csGalaxyResolve.Get(), nullptr, 0);
            ID3D11ShaderResourceView* srvs[1] = { prevSrv };
            impl_->ctx->CSSetShaderResources(0, 1, srvs);
            ID3D11UnorderedAccessView* uavs[2] = { dstUav, impl_->accumUav.Get() };
            impl_->ctx->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
            impl_->ctx->Dispatch(gx, gy, 1);
            impl_->ClearBindings();
        }
        work = static_cast<double>(activeParticles) * 2.0 + px;
    } break;

    case 4: { // Volumetric Aurora
        impl_->UploadCb(c);
        impl_->ctx->CSSetShader(impl_->csAurora.Get(), nullptr, 0);
        ID3D11UnorderedAccessView* uavs[1] = { dstUav };
        impl_->ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
        impl_->ctx->Dispatch(gx, gy, 1);
        impl_->ClearBindings();
        work = px * (26.0 + 26.0 * quality);
    } break;

    case 5: { // Synthwave Cyber Horizon
        impl_->UploadCb(c);
        impl_->ctx->CSSetShader(impl_->csSynthwave.Get(), nullptr, 0);
        ID3D11UnorderedAccessView* uavs[1] = { dstUav };
        impl_->ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
        impl_->ctx->Dispatch(gx, gy, 1);
        impl_->ClearBindings();
        work = px * (44.0 + 36.0 * quality);
    } break;

    case 6: { // Reaction-Diffusion Coral
        const bool wasReady = impl_->rdReady;
        if (!impl_->EnsureRd()) return 0.0;
        c.p0[0] = static_cast<float>(kRdW);
        c.p0[1] = static_cast<float>(kRdH);
        const int rgx = (kRdW + 7) / 8;
        const int rgy = (kRdH + 7) / 8;

        int substeps = 8 + static_cast<int>(6.0f * quality);
        if (!wasReady || sceneChanged) {
            c.p1[0] = 0.0f;
            impl_->UploadCb(c);
            impl_->ctx->CSSetShader(impl_->csRdInit.Get(), nullptr, 0);
            ID3D11UnorderedAccessView* uavs[2] = { nullptr, impl_->rd[0].uav.Get() };
            impl_->ctx->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
            impl_->ctx->Dispatch(rgx, rgy, 1);
            impl_->ClearBindings();
            impl_->rdCur = 0;
            substeps = 48; // Warmup Turing patterns on scene entry
        }

        impl_->ctx->CSSetShader(impl_->csRdStep.Get(), nullptr, 0);
        for (int s = 0; s < substeps; ++s) {
            c.p1[0] = (s == 0) ? 1.0f : 0.0f;
            impl_->UploadCb(c);
            const int next = 1 - impl_->rdCur;
            ID3D11ShaderResourceView* srvs[2] = { nullptr, impl_->rd[impl_->rdCur].srv.Get() };
            impl_->ctx->CSSetShaderResources(0, 2, srvs);
            ID3D11UnorderedAccessView* uavs[2] = { nullptr, impl_->rd[next].uav.Get() };
            impl_->ctx->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
            impl_->ctx->Dispatch(rgx, rgy, 1);
            impl_->ClearBindings();
            impl_->rdCur = next;
        }

        impl_->ctx->CSSetShader(impl_->csRdRender.Get(), nullptr, 0);
        ID3D11ShaderResourceView* srvs[2] = { nullptr, impl_->rd[impl_->rdCur].srv.Get() };
        impl_->ctx->CSSetShaderResources(0, 2, srvs);
        ID3D11UnorderedAccessView* uavs[1] = { dstUav };
        impl_->ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
        impl_->ctx->Dispatch(gx, gy, 1);
        impl_->ClearBindings();
        work = static_cast<double>(kRdW) * kRdH * substeps + px;
    } break;

    case 7: { // Liquid-Glass Metaballs
        impl_->UploadCb(c);
        impl_->ctx->CSSetShader(impl_->csMetaballs.Get(), nullptr, 0);
        ID3D11UnorderedAccessView* uavs[1] = { dstUav };
        impl_->ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
        impl_->ctx->Dispatch(gx, gy, 1);
        impl_->ClearBindings();
        work = px * (54.0 + 36.0 * quality);
    } break;

    case 8: { // Bioluminescent Jellyfish
        impl_->UploadCb(c);
        impl_->ctx->CSSetShader(impl_->csJellyfish.Get(), nullptr, 0);
        ID3D11UnorderedAccessView* uavs[1] = { dstUav };
        impl_->ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
        impl_->ctx->Dispatch(gx, gy, 1);
        impl_->ClearBindings();
        work = px * (50.0 + 36.0 * quality);
    } break;

    case 9: { // Crystal Audio Cathedral
        impl_->UploadCb(c);
        impl_->ctx->CSSetShader(impl_->csCathedral.Get(), nullptr, 0);
        ID3D11UnorderedAccessView* uavs[1] = { dstUav };
        impl_->ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
        impl_->ctx->Dispatch(gx, gy, 1);
        impl_->ClearBindings();
        work = px * (54.0 + 36.0 * quality + 28.0);
    } break;

    default:
        break;
    }

    return work;
}
