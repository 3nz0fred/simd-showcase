#include "visualizer.h"
#include "shader_cache.h"
#include "startup.h"

#include <d3dcompiler.h>
#include <windows.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <future>
#include <map>
#include <string>

namespace {

const VisSceneInfo kOriginalScenes[6] = {
    { "Julia Dance",   "Supersampled Julia set whose constant c rides the Mandelbrot cardioid; bass pushes it, mids bend the orbit-trap glow.", "iterations", "J", 0xFFFFD264u, VisCategory::Original },
    { "Mandelbulb",    "Raymarched power-n Mandelbulb with soft AO, rim light and glow. The power breathes with the bass; mids fly the camera.", "DE iterations", "MB", 0xFFF25ABFu, VisCategory::Original },
    { "Nebulabrot",    "Buddhabrot nebula: millions of escaping orbits per frame splatted with atomics, rotating through 4D (z, c) space.", "orbit steps", "NB", 0xFF5F37FFu, VisCategory::Original },
    { "Fractal Flame", "Electric-Sheep style iterated function system: four morphing transforms with eight non-linear variations, log-density tone mapped.", "chaos-game points", "FF", 0xFF0A9FFFu, VisCategory::Original },
    { "Liquid Tunnel", "MilkDrop-style feedback: the last frame warped, swirled and hue-shifted, with a live spectrum ring and Julia petals.", "iterations", "LT", 0xFF58D130u, VisCategory::Original },
    { "Rollercoaster", "Ride a neon coaster through a synthwave night: beats fire the arches and surge the speed, bass pulses the grid, the skyline is the spectrum.", "march steps", "RC", 0xFF0AD6FFu, VisCategory::Original },
};

const char* kShader = R"(
cbuffer V : register(b0) {
    float2 res; float time; float dt;
    float bass; float mid; float treble; float level;
    float beat; uint frame; float quality; float intensity;
    float4 p0; float4 p1; float4 p2; float4 p3;
    float4 spec[16];
    float4 xf[16];
    float4 trk[80];
    float4 arc[16];
};
RWTexture2D<float4> outTex : register(u0);
RWByteAddressBuffer accum : register(u1);
Texture2D<float4> prevTex : register(t0);
SamplerState linSamp : register(s0);

static const float TAU = 6.2831853;

float3 Pal(float t, float3 d) { return 0.5 + 0.5 * cos(TAU * (t + d)); }
float Spec(int i) { i = clamp(i, 0, 63); return spec[i >> 2][i & 3]; }
uint Hash(uint x) { x ^= x >> 16; x *= 0x7feb352d; x ^= x >> 15; x *= 0x846ca68b; x ^= x >> 16; return x; }
float Rnd(inout uint s) {
    s = s * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    w = (w >> 22u) ^ w;
    return w * (1.0 / 4294967296.0);
}
float3 HueRotate(float3 c, float h) {
    const float3 k = 0.57735;
    float ch = cos(h * TAU), sh = sin(h * TAU);
    return c * ch + cross(k, c) * sh + k * dot(k, c) * (1 - ch);
}
float2 Cmul(float2 a, float2 b) { return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
float3 SafeNorm(float3 v) { return v * rsqrt(max(dot(v, v), 1e-12)); }

// ---------------------------------------------------------------- Julia Dance
[numthreads(8, 8, 1)]
void CSJulia(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float t = p0.x;
    float2 e1 = float2(cos(t), sin(t)), e2 = float2(cos(2 * t), sin(2 * t));
    float2 c = (e1 * 0.5 - e2 * 0.25) * (0.985 - 0.025 * bass * intensity);
    int ss = (int)p0.y, maxIt = (int)p0.z;
    float zoom = p0.w, rot = p1.x;
    float cr = cos(rot), sr = sin(rot);
    float3 acc = 0;
    [loop] for (int sy = 0; sy < ss; ++sy)
    [loop] for (int sx = 0; sx < ss; ++sx) {
        float2 pix = float2(id.xy) + (float2(sx, sy) + 0.5) / ss;
        float2 u = (pix - res * 0.5) / res.y * zoom;
        float2 z = float2(u.x * cr - u.y * sr, u.x * sr + u.y * cr);
        float trap = 1e9, m2 = 0; int n = 0;
        [loop] for (; n < maxIt; ++n) {
            z = float2(z.x * z.x - z.y * z.y, 2 * z.x * z.y) + c;
            m2 = dot(z, z);
            trap = min(trap, abs(sqrt(m2) - 0.55 - 0.35 * mid));
            if (m2 > 1024) break;
        }
        float3 col;
        if (n >= maxIt) {
            col = float3(0.01, 0.015, 0.04) + Pal(trap * 2.5 + p1.y, float3(0.55, 0.65, 0.85)) * (0.08 + 0.25 * exp(-trap * 6));
        } else {
            float sn = n - log2(log2(m2)) + 4.0;
            col = Pal(sn * 0.018 + p1.y, float3(0.0, 0.10 + 0.15 * treble, 0.25)) * (0.3 + 0.7 * saturate(sn / 50.0));
            col += float3(1.0, 0.55, 0.25) * exp(-trap * 25.0) * (0.2 + 0.9 * bass * intensity);
        }
        acc += col;
    }
    acc /= (float)(ss * ss);
    acc *= 1.0 + 0.6 * beat * intensity;
    outTex[id.xy] = float4(acc, 1);
}

// ---------------------------------------------------------------- Mandelbulb
float BulbDE(float3 p, float power, out float trap) {
    float3 z = p; float dr = 1.0, r = 0.0; trap = 1e9;
    [loop] for (int i = 0; i < 12; ++i) {
        r = length(z);
        if (r > 2.0) break;
        float th = acos(clamp(z.z / max(r, 1e-6), -1.0, 1.0));
        float ph = (abs(z.x) + abs(z.y) > 1e-12) ? atan2(z.y, z.x) : 0.0;
        dr = pow(max(r, 1e-6), power - 1.0) * power * dr + 1.0;
        float zr = pow(max(r, 1e-6), power);
        th *= power; ph *= power;
        z = zr * float3(sin(th) * cos(ph), sin(ph) * sin(th), cos(th)) + p;
        trap = min(trap, dot(z, z));
    }
    return 0.5 * log(max(r, 1e-6)) * r / max(dr, 1e-6);
}

float3 Background(float3 rd) {
    float g = saturate(rd.y * 0.5 + 0.5);
    return lerp(float3(0.01, 0.0, 0.03), float3(0.04, 0.06, 0.14), g) + Pal(p2.x + rd.x * 0.2, float3(0.6, 0.7, 0.9)) * 0.03;
}

[numthreads(8, 8, 1)]
void CSBulb(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float power = clamp(p0.x, 2.0, 12.0); int ss = (int)p0.y, steps = (int)p0.z;
    float3 ro = p1.z * float3(cos(p1.x) * cos(p1.y), sin(p1.y), sin(p1.x) * cos(p1.y));
    float3 fw = SafeNorm(-ro), rt = SafeNorm(cross(float3(0, 1, 0), fw)), up = cross(fw, rt);
    const float3 L = normalize(float3(0.6, 0.8, -0.4));
    float3 acc = 0;
    [loop] for (int sy = 0; sy < ss; ++sy)
    [loop] for (int sx = 0; sx < ss; ++sx) {
        float2 pix = float2(id.xy) + (float2(sx, sy) + 0.5) / ss;
        float2 uv = (pix - res * 0.5) / res.y;
        float3 rd = SafeNorm(fw * 1.05 + rt * uv.x - up * uv.y);
        float3 col = Background(rd);
        float b = dot(ro, rd), disc = b * b - (dot(ro, ro) - 1.8);
        if (disc > 0) {
            float t = max(0.0, -b - sqrt(disc)), tmax = -b + sqrt(disc);
            float trap = 0, glow = 0; bool hit = false;
            [loop] for (int i = 0; i < steps; ++i) {
                float3 p = ro + rd * t;
                float d = BulbDE(p, power, trap);
                glow += exp(-d * 60.0);
                if (d < 0.0005 * t) { hit = true; break; }
                t += d * 0.9;
                if (t > tmax) break;
            }
            if (hit) {
                float3 p = ro + rd * t;
                float e = 0.0006 * t, tr;
                float3 grad = float3(
                    BulbDE(p + float3(e, 0, 0), power, tr) - BulbDE(p - float3(e, 0, 0), power, tr),
                    BulbDE(p + float3(0, e, 0), power, tr) - BulbDE(p - float3(0, e, 0), power, tr),
                    BulbDE(p + float3(0, 0, e), power, tr) - BulbDE(p - float3(0, 0, e), power, tr));
                float3 n = SafeNorm(grad);
                float ao = 0;
                [unroll] for (int k = 1; k <= 5; ++k) { float h = 0.015 * k; ao += (h - BulbDE(p + n * h, power, tr)) / h; }
                ao = saturate(1.0 - ao * 0.18);
                float diff = saturate(dot(n, L));
                float rim = pow(max(1.0 - saturate(dot(n, -rd)), 1e-6), 3.0);
                float spc = pow(max(saturate(dot(reflect(-L, n), -rd)), 1e-6), 40.0);
                float3 base = Pal(sqrt(trap) * 0.55 + p2.x, float3(0.05, 0.22 + 0.2 * treble, 0.45));
                col = base * (0.12 + 0.88 * diff) * ao + rim * float3(0.5, 0.75, 1.0) * (0.35 + 0.8 * treble * intensity) + spc * 0.6;
            }
            col += glow * 0.006 * Pal(p2.x + 0.3, float3(0.6, 0.7, 0.9)) * (0.6 + 1.5 * bass * intensity);
        }
        acc += col;
    }
    acc /= (float)(ss * ss);
    acc *= 1.0 + 0.35 * beat * intensity;
    outTex[id.xy] = float4(pow(max(saturate(acc), 1e-6), 0.85), 1);
}

// ---------------------------------------------------------------- splat accumulation (shared)
[numthreads(8, 8, 1)]
void CSDecay(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    uint addr = (id.y * (uint)res.x + id.x) * 16;
    uint4 v = accum.Load4(addr);
    accum.Store4(addr, (uint4)(float4(v) * p3.x));
}

// ---------------------------------------------------------------- Nebulabrot (4D Buddhabrot)
[numthreads(64, 1, 1)]
void CSBuddha(uint3 id : SV_DispatchThreadID) {
    uint s = Hash(id.x * 9781u + frame * 6271u + 1u);
    int maxIt = (int)p0.x, perThread = (int)p0.y;
    float ca = cos(p1.x), sa = sin(p1.x), cb = cos(p1.y), sb = sin(p1.y);
    float k = res.y / 2.9 * p1.z;
    [loop] for (int smp = 0; smp < perThread; ++smp) {
        float2 c = float2(Rnd(s) * 3.0 - 2.1, Rnd(s) * 3.0 - 1.5);
        float q = (c.x - 0.25) * (c.x - 0.25) + c.y * c.y;
        if (q * (q + (c.x - 0.25)) < 0.25 * c.y * c.y) continue;        // main cardioid: never escapes
        if ((c.x + 1) * (c.x + 1) + c.y * c.y < 0.0625) continue;        // period-2 bulb
        float2 z = 0; int n = 0;
        [loop] for (; n < maxIt; ++n) { z = float2(z.x * z.x - z.y * z.y, 2 * z.x * z.y) + c; if (dot(z, z) > 4) break; }
        if (n >= maxIt || n < 10) continue;
        uint wR = n > 250 ? 1 : 0, wG = n > 45 ? 1 : 0;
        z = 0;
        [loop] for (int i = 0; i < n; ++i) {
            z = float2(z.x * z.x - z.y * z.y, 2 * z.x * z.y) + c;
            float x = z.x * ca - c.x * sa;            // rotate (zr, cr) and (zi, ci) planes
            float y = z.y * cb - c.y * sb;
            int2 pix = int2(y * k + res.x * 0.5, (x + 0.35) * k + res.y * 0.5);
            if (pix.x < 0 || pix.y < 0 || pix.x >= (int)res.x || pix.y >= (int)res.y) continue;
            uint addr = ((uint)pix.y * (uint)res.x + (uint)pix.x) * 16;
            if (wR) accum.InterlockedAdd(addr + 0, 1);
            if (wG) accum.InterlockedAdd(addr + 4, 1);
            accum.InterlockedAdd(addr + 8, 1);
        }
    }
}

[numthreads(8, 8, 1)]
void CSBuddhaResolve(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    uint4 v = accum.Load4((id.y * (uint)res.x + id.x) * 16);
    float3 e = float3(v.xyz) * p2.x * float3(7.0, 2.2, 1.0);
    float3 t = 1.0 - exp(-e);
    float3 col = t.x * float3(1.0, 0.45, 0.15) + t.y * float3(0.25, 0.95, 0.65) + t.z * float3(0.35, 0.45, 1.0);
    col = max(HueRotate(col, p2.y), 0.0);
    col *= 0.9 + 0.5 * beat * intensity;
    col = max(col / (1.0 + 0.25 * col), 0.0);
    if (any(isnan(col)) || any(isinf(col))) col = 0;
    outTex[id.xy] = float4(col, 1);
}

// ---------------------------------------------------------------- Fractal Flame
float2 Variations(float2 p, int j) {
    float4 w0 = xf[j * 4 + 2], w1 = xf[j * 4 + 3];
    float r2 = dot(p, p) + 1e-6, r = sqrt(r2), th = atan2(p.x, p.y);
    float2 v = w0.x * p;                                                    // linear
    v += w0.y * float2(sin(p.x), sin(p.y));                                 // sinusoidal
    v += w0.z * p / r2;                                                     // spherical
    float s2 = sin(r2), c2 = cos(r2);
    v += w0.w * float2(p.x * s2 - p.y * c2, p.x * c2 + p.y * s2);           // swirl
    v += w1.x * float2((p.x - p.y) * (p.x + p.y), 2 * p.x * p.y) / r;       // horseshoe
    v += w1.y * float2(th / 3.14159265, r - 1);                             // polar
    v += w1.z * r * float2(sin(th * r), -cos(th * r));                      // heart
    v += w1.w * (th / 3.14159265) * float2(sin(3.14159265 * r), cos(3.14159265 * r));   // disc
    return v;
}

[numthreads(64, 1, 1)]
void CSFlame(uint3 id : SV_DispatchThreadID) {
    uint s = Hash(id.x * 7919u + frame * 104729u + 7u);
    float2 p = float2(Rnd(s) * 2 - 1, Rnd(s) * 2 - 1);
    float colIdx = Rnd(s);
    float w0 = xf[1].w, w1 = xf[5].w, w2 = xf[9].w, w3 = xf[13].w;
    float wsum = w0 + w1 + w2 + w3;
    int iters = (int)p0.x, sym = max(1, (int)p1.z);
    float k = res.y * 0.5 * p1.x;
    [loop] for (int it = 0; it < iters; ++it) {
        float r = Rnd(s) * wsum; int j = 0;
        if (r > w0) { r -= w0; j = 1; if (r > w1) { r -= w1; j = 2; if (r > w2) j = 3; } }
        float4 A = xf[j * 4], B = xf[j * 4 + 1];
        float2 q = float2(A.x * p.x + A.y * p.y + A.z, A.w * p.x + B.x * p.y + B.y);
        p = Variations(q, j);
        colIdx = (colIdx + B.z) * 0.5;
        if (any(isnan(p)) || dot(p, p) > 1e8) { p = float2(Rnd(s) * 2 - 1, Rnd(s) * 2 - 1); continue; }
        if (it < 20) continue;                                 // let the point settle onto the attractor
        float ang = p1.y + TAU * floor(Rnd(s) * sym) / sym;    // rotational symmetry
        float2 f = float2(p.x * cos(ang) - p.y * sin(ang), p.x * sin(ang) + p.y * cos(ang));
        int2 pix = int2(f * k + res * 0.5);
        if (pix.x < 0 || pix.y < 0 || pix.x >= (int)res.x || pix.y >= (int)res.y) continue;
        float3 c = Pal(colIdx * 0.9 + p2.x, p2.yzw);
        uint addr = ((uint)pix.y * (uint)res.x + (uint)pix.x) * 16;
        accum.InterlockedAdd(addr + 0, (uint)(c.r * 255));
        accum.InterlockedAdd(addr + 4, (uint)(c.g * 255));
        accum.InterlockedAdd(addr + 8, (uint)(c.b * 255));
        accum.InterlockedAdd(addr + 12, 1);
    }
}

[numthreads(8, 8, 1)]
void CSFlameResolve(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    uint4 v = accum.Load4((id.y * (uint)res.x + id.x) * 16);
    float d = (float)v.w;
    float3 col = float3(0.004, 0.003, 0.012);
    if (d > 0) {
        float a = saturate(log(1.0 + d) / log(1.0 + p3.y));
        a = pow(a, 1.0 / 2.2);
        float3 rgb = float3(v.xyz) / (255.0 * d);
        col += rgb * a * (1.0 + 0.45 * beat * intensity);
    }
    outTex[id.xy] = float4(col, 1);
}

// ---------------------------------------------------------------- Liquid Tunnel (feedback)
[numthreads(8, 8, 1)]
void CSTunnel(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float aspect = res.x / res.y;
    float2 uv = (float2(id.xy) + 0.5) / res;
    float2 q = (uv - 0.5) * float2(aspect, 1);
    float r = length(q), a = (abs(q.x) + abs(q.y) > 1e-12) ? atan2(q.y, q.x) : 0.0;

    // Warp the previous frame: zoom, rotate, swirl and ripple.
    float rot = p0.y + p0.z * (0.6 - r);
    float2 w = float2(q.x * cos(rot) - q.y * sin(rot), q.x * sin(rot) + q.y * cos(rot)) * p0.x;
    w += 0.0035 * float2(sin(q.y * 17 + time * 2.1), cos(q.x * 19 + time * 1.7)) * (0.4 + 2.0 * treble * intensity);
    float3 prev = prevTex.SampleLevel(linSamp, w / float2(aspect, 1) + 0.5, 0).rgb;
    prev = max(HueRotate(prev, 0.006 + 0.02 * mid), 0.0) * p0.w;

    // Live spectrum ring.
    float band = abs(frac(a / TAU + 0.25) * 2 - 1) * 63;
    float sv = lerp(Spec((int)band), Spec((int)band + 1), frac(band));
    float ringR = 0.10 + 0.24 * sv * intensity + 0.03 * bass;
    float ring = exp(-abs(r - ringR) * 110) * (0.4 + 1.2 * sv);
    float3 ringCol = Pal(a / TAU + time * 0.04, float3(0.0, 0.33, 0.67));

    // Julia petals (the heavy bit), supersampled.
    int maxIt = (int)p1.z, ss = (int)p1.w;
    float3 jc = 0;
    [loop] for (int sy = 0; sy < ss; ++sy)
    [loop] for (int sx = 0; sx < ss; ++sx) {
        float2 o = (float2(sx, sy) + 0.5) / ss - 0.5;
        float2 z = (q + o / res.y) * (2.4 - 0.6 * level);
        float m2 = 0; int n = 0;
        [loop] for (; n < maxIt; ++n) { z = Cmul(z, z) + p1.xy; m2 = dot(z, z); if (m2 > 64) break; }
        if (n < maxIt) {
            float sn = n - log2(log2(m2)) + 4.0;
            jc += Pal(sn * 0.05 + time * 0.07, float3(0.15, 0.4, 0.65)) * smoothstep(3.0, 14.0, sn) * (1.0 - smoothstep(maxIt * 0.4, (float)maxIt, sn));
        }
    }
    jc /= (float)(ss * ss);

    float3 nw = ringCol * ring + jc * 0.10 + float3(1.0, 0.85, 0.7) * exp(-r * 9.0) * beat * 0.5 * intensity;
    float3 col = prev + nw;
    col = max(col / (1.0 + col * 0.12), 0.0);
    if (any(isnan(col)) || any(isinf(col))) col = 0;
    outTex[id.xy] = float4(col, 1);
}
)";

const char* kShaderCoaster = R"(
// ---------------------------------------------------------------- Rollercoaster
// trk[2i] = track centre sample i, trk[2i+1] = half-gauge rail offset (banked right vector * 0.9).
// arc[2k] = arch ring centre (w = hue), arc[2k+1] = track tangent. All built on the CPU from the closed curve P(s).
static const int NT = 40;
static const int NA = 8;

float SegD(float3 p, float3 a, float3 b) {
    float3 pa = p - a, ba = b - a;
    float h = saturate(dot(pa, ba) / max(dot(ba, ba), 1e-6));
    return length(pa - ba * h);
}

float3 ArchCol(float hue) { return Pal(hue * 0.6 + p2.w, float3(0.55, 0.78, 0.93)); }

// dd = (rails, ties, pillars, arches) surface distances; returns the nearest of all.
float CMap(float3 p, out float4 dd, out float3 acol) {
    int bi = 0; float bq = 1e9;
    [loop] for (int i = 0; i < NT; ++i) {
        float2 d = p.xz - trk[2 * i].xz;
        float q = dot(d, d);
        if (q < bq) { bq = q; bi = i; }
    }
    float dr = 1e9, dt = 1e9, dp = 1e9;
    int j0 = clamp(bi - 1, 0, NT - 3);
    [unroll] for (int k = 0; k < 2; ++k) {
        int j = j0 + k;
        float3 c0 = trk[2 * j].xyz, r0 = trk[2 * j + 1].xyz, c1 = trk[2 * j + 2].xyz, r1 = trk[2 * j + 3].xyz;
        dr = min(dr, min(SegD(p, c0 - r0, c1 - r1), SegD(p, c0 + r0, c1 + r1)));
    }
    // Cross-ties are fixed in world space by track parameter s (every 2*pi/864 rad, ~0.6 m), so they scroll past as s advances.
    float dsT = (bi < 10 ? 1.0 : 6.0) * (TAU / 864.0);
    [unroll] for (int m = 0; m < 2; ++m) {
        int j = clamp(bi - 1 + m, 0, NT - 2);
        float4 c0 = trk[2 * j], c1 = trk[2 * j + 2];
        float3 e = c1.xyz - c0.xyz;
        float u = saturate(dot(p - c0.xyz, e) / max(dot(e, e), 1e-6));
        float k0 = floor(lerp(c0.w, c1.w, u) / dsT + 0.5);
        [unroll] for (int q = -1; q <= 1; ++q) {
            float uk = saturate(((k0 + q) * dsT - c0.w) / max(c1.w - c0.w, 1e-6));
            float3 c = lerp(c0.xyz, c1.xyz, uk), r = lerp(trk[2 * j + 1].xyz, trk[2 * j + 3].xyz, uk);
            dt = min(dt, SegD(p, c - r * 1.08, c + r * 1.08));
        }
    }
    int e0 = bi & ~1;
    [unroll] for (int n = 0; n < 2; ++n) {
        int e = min(e0 + 2 * n, NT - 1);
        float4 c = trk[2 * e];
        float top = max(c.y - 0.45, 0.1);
        float rr = length(p.xz - c.xz);
        dp = min(dp, length(float2(rr, p.y - clamp(p.y, 0.0, top))) - 0.2);
    }
    float da = 1e9; acol = 0;
    [unroll] for (int a = 0; a < NA; ++a) {
        float4 c = arc[2 * a]; float3 T = arc[2 * a + 1].xyz;
        float3 q = p - c.xyz;
        float ax = dot(q, T);
        float d = length(float2(length(q - T * ax) - 4.3, ax)) - 0.14;
        if (d < da) { da = d; acol = ArchCol(c.w); }
    }
    dd = float4(dr - 0.13, dt - 0.045, dp, da);
    return min(min(dd.x, dd.y), min(dd.z, dd.w));
}

float3 SunDir() { return normalize(float3(0.35, 0.17, 0.92)); }

float Ridge(float3 rd) {
    float az = (abs(rd.x) + abs(rd.z) > 1e-12) ? atan2(rd.z, rd.x) : 0.0;
    float h = 0.035 + 0.075 * abs(sin(az * 2.0 + 1.0)) + 0.04 * abs(sin(az * 4.7 + 2.0)) + 0.02 * abs(sin(az * 9.3 + 0.5));
    float b = frac(az / TAU) * 60.0;
    float sv = lerp(Spec((int)b), Spec((int)b + 1), frac(b));
    return h + 0.06 * sv * intensity;
}

float3 SkyCol(float3 rd, float3 cA, float3 cB) {
    float up = saturate(rd.y);
    float3 hor = float3(0.85, 0.16, 0.50), top = float3(0.03, 0.0, 0.11);
    float3 col = lerp(hor * 0.55, top, pow(max(saturate(up * 1.7), 1e-6), 0.55));
    col += hor * exp(-abs(rd.y) * 14.0) * (0.45 + 0.5 * bass * intensity);
    float3 sd = SunDir();
    float ds = length(rd - sd), sr = 0.17;
    if (ds < sr) {
        float s = (sd.y - rd.y) / sr;           // < 0 above the centre, > 0 below
        float cut = (s > 0.0 && frac(s * 5.0) < 0.32 * s) ? 0.0 : 1.0;
        float3 sc = lerp(float3(1.0, 0.85, 0.25), float3(1.0, 0.18, 0.55), saturate(0.5 + s * 0.6));
        col = lerp(col, sc * (1.2 + 0.6 * beat * intensity), cut * (1.0 - smoothstep(sr * 0.93, sr, ds)));
    }
    col += float3(1.0, 0.3, 0.6) * exp(-ds * 7.0) * (0.25 + 0.5 * bass * intensity);
    if (rd.y > 0.08) {
        float azs = (abs(rd.x) + abs(rd.z) > 1e-12) ? atan2(rd.z, rd.x) : 0.0;
        float2 uv = float2(azs * 140.0, rd.y * 220.0);
        float2 cell = floor(uv);
        uint hh = Hash((uint)(cell.x + 8000.0) * 73856093u ^ (uint)(cell.y + 8000.0) * 19349663u);
        float r = (hh & 0xffffu) / 65535.0;
        float2 f = frac(uv) - 0.5;
        float tw = 0.6 + 0.4 * sin(time * 3.0 + r * 80.0);
        col += (r > 0.985 ? 1.0 : 0.0) * exp(-dot(f, f) * 26.0) * tw * saturate(rd.y * 3.0) * float3(0.8, 0.85, 1.0);
    }
    float rh = Ridge(rd);
    if (rd.y < rh) {
        float depth = (rh - rd.y) / max(rh, 1e-3);
        float3 m = lerp(float3(0.05, 0.0, 0.10), float3(0.015, 0.0, 0.04), saturate(depth));
        m += hor * 0.25 * exp(-depth * 3.0);
        float edge = exp(-(rh - rd.y) * 140.0);
        col = m + cB * edge * (0.7 + 1.4 * bass * intensity);
        float cl = abs(frac((rh - rd.y) * 26.0) - 0.5);       // faint contour lines
        col += cA * 0.18 * (1.0 - smoothstep(0.0, 0.06, cl)) * (1.0 - depth);
    }
    return col;
}

[numthreads(8, 8, 1)]
void CSCoaster(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float3 ro = p0.xyz, fw = SafeNorm(p1.xyz), upv = p2.xyz;
    float3 rt = SafeNorm(cross(upv, fw));
    float3 upc = cross(fw, rt);
    int ss = (int)p0.w, steps = (int)p1.w;
    float focal = p3.x, energy = p3.y, archE = p3.z;
    float hue = p2.w;
    float3 cRail = HueRotate(float3(0.15, 0.85, 1.0), hue);
    float3 cTie = HueRotate(float3(1.0, 0.18, 0.70), hue);
    float3 cPil = HueRotate(float3(0.45, 0.20, 0.95), hue);
    float pulse = 1.0 + 0.8 * bass * intensity + 0.5 * beat * intensity;
    float3 fogC = float3(0.55, 0.10, 0.36) * 0.55;
    float3 acc = 0;
    [loop] for (int sy = 0; sy < ss; ++sy)
    [loop] for (int sx = 0; sx < ss; ++sx) {
        float2 pix = float2(id.xy) + (float2(sx, sy) + 0.5) / ss;
        float2 uv = (pix - res * 0.5) / res.y;
        float3 rd = SafeNorm(fw * focal + rt * uv.x - upc * uv.y);
        float tf = rd.y < -1e-4 ? -ro.y / rd.y : 1e9;
        float tmax = min(tf, 320.0);
        float t = 0.05; float3 glow = 0; bool hit = false;
        float4 dd = 1e9; float3 ac = 0; float3 p = ro;
        [loop] for (int i = 0; i < steps; ++i) {
            p = ro + rd * t;
            float d = CMap(p, dd, ac);
            if (d < 0.004 + 0.0012 * t) { hit = true; break; }
            float st = max(d * 0.9, 0.012 + 0.0015 * t);
            float3 g = cRail * exp(-max(dd.x, 0.0) * 16.0) * 0.9
                     + cTie * exp(-max(dd.y, 0.0) * 12.0) * 0.4
                     + cPil * exp(-max(dd.z, 0.0) * 4.0) * 0.10
                     + ac * exp(-max(dd.w, 0.0) * 3.0) * archE * 0.3;
            glow += g * min(st, 3.0) * exp(-t * 0.006);
            t += st;
            if (t > tmax) break;
        }
        float3 col;
        if (hit) {
            float h = 0.012 * (1.0 + t * 0.02);
            float4 d4; float3 a3;
            float2 k = float2(1, -1);
            float3 grad = k.xyy * CMap(p + k.xyy * h, d4, a3) + k.yyx * CMap(p + k.yyx * h, d4, a3)
                        + k.yxy * CMap(p + k.yxy * h, d4, a3) + k.xxx * CMap(p + k.xxx * h, d4, a3);
            float3 n = SafeNorm(grad);
            float fres = pow(max(1.0 - saturate(dot(n, -rd)), 1e-6), 3.0);
            float lit = 0.3 + 0.7 * saturate(dot(n, normalize(float3(-0.3, 0.7, -0.5))));
            float m = min(min(dd.x, dd.y), min(dd.z, dd.w));
            if (m == dd.x)      col = cRail * (0.75 + 0.7 * beat * intensity) * (0.6 + 0.4 * lit) + fres * 0.25;
            else if (m == dd.y) col = cTie * (0.55 + 0.5 * beat * intensity) * lit + fres * cTie * 0.5;
            else if (m == dd.z) col = float3(0.07, 0.04, 0.16) * lit + cPil * fres * 0.9 + cPil * 0.10 * pulse * saturate(1.0 - p.y * 0.05);
            else                col = ac * archE * 0.9 + fres * 0.3;
            col = lerp(col, fogC, 1.0 - exp(-t * 0.0045));
        } else if (rd.y < -1e-4) {
            float3 pf = ro + rd * tf;
            float w = tf * (2.0 / res.y) / max(-rd.y, 0.03);          // pixel footprint on the floor (m)
            float2 gq = abs(frac(pf.xz / 6.0 + 0.5) - 0.5) * 6.0;
            float ld = min(gq.x, gq.y);
            float lw = 0.07 + w * 0.7;
            float cov = 1.0 - smoothstep(0.0, lw, ld);
            cov = lerp(cov, 0.12, saturate(w * 0.22));
            float2 g5 = abs(frac(pf.xz / 30.0 + 0.5) - 0.5) * 30.0;
            float major = 1.0 - smoothstep(0.0, lw * 1.6, min(g5.x, g5.y));
            float wave = 0.5 + 0.5 * sin(tf * 0.09 - time * 2.5);
            float3 gc = lerp(cTie, cRail, saturate(0.5 + 0.5 * sin(pf.x * 0.02 + pf.z * 0.013 + time * 0.2)));
            col = float3(0.02, 0.0, 0.05) + gc * (cov * 0.55 + major * 0.7) * (0.35 + 0.75 * bass * intensity * wave + 0.5 * beat * intensity);
            float hd = 1e9;
            [loop] for (int q = 0; q < NT; ++q) { float2 dq = pf.xz - trk[2 * q].xz; hd = min(hd, dot(dq, dq)); }
            hd = sqrt(hd);
            col += cRail * 0.30 * exp(-hd * 0.10) * pulse + cTie * 0.10 * exp(-hd * 0.03);
            col = lerp(col, fogC, 1.0 - exp(-tf * 0.0042));
        } else {
            col = SkyCol(rd, cRail, cTie);
        }
        acc += col + glow * 0.30;
    }
    acc /= (float)(ss * ss);
    acc *= 1.0 + 0.30 * beat * intensity;
    float2 vq = (float2(id.xy) + 0.5) / res - 0.5;
    acc *= 1.0 - 0.9 * dot(vq, vq);
    acc = 1.0 - exp(-acc * 1.25);
    outTex[id.xy] = float4(pow(max(saturate(acc), 1e-6), 0.9), 1);
}
)";

const char* kShaderTone = R"(
// ---------------------------------------------------------------- Post-pass Tone Grading (AgX Filmic / HDR Vivid)
cbuffer ToneCB : register(b1) {
    uint toneW;
    uint toneH;
    int toneMode;
    float toneHdrHeadroom;
};

float3 VisSrgbToLinear(float3 c) {
    c = saturate(c);
    float3 lo = c / 12.92;
    float3 hi = pow(max((c + 0.055) / 1.055, 0.0), 2.4);
    return lerp(lo, hi, step(0.04045, c));
}

float3 VisLinearToSrgb(float3 c) {
    c = max(c, 0.0);
    float3 lo = c * 12.92;
    float3 hi = 1.055 * pow(max(c, 1e-6), 1.0 / 2.4) - 0.055;
    return lerp(lo, hi, step(0.0031308, c));
}

float3 AgxDefaultContrastApprox(float3 x) {
    float3 x2 = x * x;
    float3 x4 = x2 * x2;
    return + 15.5     * x4 * x2
           - 40.14    * x4 * x
           + 31.96    * x4
           -  6.868   * x2 * x
           +  0.4298  * x2
           +  0.1191  * x
           -  0.00232;
}

float3 ApplyAgX(float3 lin, float headroom) {
    // Rec.709 -> AgX working space (row vectors for mul(v, M))
    static const float3x3 agxInset = float3x3(
        0.842479062253094,  0.0423282422610123, 0.0423756549057051,
        0.0784335999999992, 0.878468636469772,  0.0784336,
        0.0792237451477643, 0.0791661274605434, 0.879142973793104
    );
    static const float3x3 agxOutset = float3x3(
         1.19687900512017,  -0.0528968517574562, -0.0529716355144438,
        -0.0980208811401368, 1.15190312990417,   -0.0980434501171241,
        -0.0990297440797205,-0.0989611768448433,  1.15107367264116
    );

    float punch = clamp(headroom, 0.6, 2.0);
    lin *= 0.72 + 0.78 * punch;
    float3 val = mul(max(lin, 0.0), agxInset);

    const float minEv = -9.5;
    const float maxEv = 1.5;
    val = log2(max(val, 1e-6));
    val = saturate((val - minEv) / (maxEv - minEv));
    val = saturate(AgxDefaultContrastApprox(val));
    val = pow(max(val, 0.0), 2.2);

    val = mul(val, agxOutset);
    val = max(val, 0.0);

    // Filmic look: subtle contrast + chroma preservation
    float luma = dot(val, float3(0.2126, 0.7152, 0.0722));
    val = max(luma + (val - luma) * 1.12, 0.0);
    val = pow(max(val, 1e-6), 1.04);
    return saturate(VisLinearToSrgb(val));
}

float3 ApplyHdrVivid(float3 lin, float headroom) {
    float punch = clamp(headroom, 0.6, 2.0);
    float luma = dot(lin, float3(0.2126, 0.7152, 0.0722));

    // Boost deep shadow contrast without crushing midtones
    float shadowMix = smoothstep(0.0, 0.30, luma);
    float3 shadowDeep = pow(max(lin, 1e-6), 1.32);
    lin = lerp(shadowDeep, lin, shadowMix);

    // Preserve and enrich vivid neon saturation
    luma = dot(lin, float3(0.2126, 0.7152, 0.0722));
    float vivid = 1.18 + 0.10 * saturate(punch - 0.6);
    lin = max(luma + (lin - luma) * vivid, 0.0);

    // Expand bright neon/emissive highlights into the scRGB HDR compositor knee (>0.78 linear)
    float peak = max(lin.r, max(lin.g, lin.b));
    float hiT = smoothstep(0.28, 0.92, max(luma, peak));
    float gain = 1.0 + (0.65 * punch - 0.15) * hiT;
    lin *= max(gain, 0.5);

    // Hue-preserving soft shoulder near 1.0 for clean SDR & feedback stability
    peak = max(lin.r, max(lin.g, lin.b));
    if (peak > 0.85) {
        float d = (peak - 0.85) / 0.35;
        float targetPeak = 0.85 + 0.15 * (d / (1.0 + d));
        lin *= targetPeak / peak;
    }
    return saturate(VisLinearToSrgb(lin));
}

[numthreads(8, 8, 1)]
void CSVisTone(uint3 id : SV_DispatchThreadID) {
    if (id.x >= toneW || id.y >= toneH) return;
    float4 src = outTex[id.xy];
    if (toneMode == 0) return;
    float3 lin = VisSrgbToLinear(src.rgb);
    float3 graded = (toneMode == 1) ? ApplyAgX(lin, toneHdrHeadroom) : ApplyHdrVivid(lin, toneHdrHeadroom);
    outTex[id.xy] = float4(graded, src.a);
}
)";

// ---- rollercoaster track: one closed 3D curve, shared by the ride camera and the track samples
struct V3 { double x = 0, y = 0, z = 0; };
V3 operator+(V3 a, V3 b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
V3 operator-(V3 a, V3 b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
V3 operator*(V3 a, double k) { return { a.x * k, a.y * k, a.z * k }; }
double Dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 Cross(V3 a, V3 b) { return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x }; }
V3 Norm(V3 a) { const double l = std::sqrt(Dot(a, a)); return l > 1e-12 ? a * (1.0 / l) : V3{ 0, 1, 0 }; }

V3 TrackP(double s)
{
    return { 70.0 * std::cos(s) + 14.0 * std::cos(3.0 * s),
             20.0 + 12.0 * std::sin(2.0 * s) + 4.0 * std::sin(3.0 * s + 1.0) + 2.0 * std::sin(5.0 * s),
             70.0 * std::sin(s) + 14.0 * std::sin(2.0 * s) };
}
struct TFrame { V3 p, t, r, u; };
TFrame TrackFrame(double s)
{
    const double e = 0.02;
    const V3 pm = TrackP(s - e), pc = TrackP(s), pp = TrackP(s + e);
    TFrame f; f.p = pc; f.t = Norm(pp - pm);
    const V3 a = pc - pm, b = pp - pc;
    const double cy = (a.z * b.x - a.x * b.z) / std::max(1e-9, std::sqrt(Dot(a, a) * Dot(b, b)));   // horizontal turn rate
    const double phi = 0.75 * std::tanh(cy * 16.0);                                                   // bank into the turn
    const V3 r0 = Norm(Cross({ 0, 1, 0 }, f.t)), u0 = Cross(f.t, r0);
    f.u = u0 * std::cos(phi) + r0 * std::sin(phi);
    f.r = r0 * std::cos(phi) - u0 * std::sin(phi);
    return f;
}

struct Cb {
    float res[2]; float time; float dt;
    float bass, mid, treble, level;
    float beat; uint32_t frame; float quality; float intensity;
    float p0[4], p1[4], p2[4], p3[4];
    float spec[64];
    float xf[64];
    float trk[320];
    float arc[64];
};
static_assert(sizeof(Cb) == 2160, "visualizer cbuffer layout");

struct ToneCb {
    uint32_t w;
    uint32_t h;
    int32_t mode;
    float headroom;
};
static_assert(sizeof(ToneCb) == 16, "tone cbuffer layout");

using Microsoft::WRL::ComPtr;

std::map<const Visualizer*, float> g_qualityScale;
float& GetQualityScale(const Visualizer* v)
{
    auto it = g_qualityScale.find(v);
    if (it == g_qualityScale.end()) it = g_qualityScale.emplace(v, 2.0f).first;
    return it->second;
}

} // namespace

const VisSceneInfo& GetVisScene(VisScene s)
{
    static const std::array<VisSceneInfo, kVisSceneCount> kAllScenes = [] {
        std::array<VisSceneInfo, kVisSceneCount> arr{};
        for (int i = 0; i < 6; ++i) arr[i] = kOriginalScenes[i];
        auto fromDesc = [](const VisPackSceneDesc& d) {
            return VisSceneInfo{ d.name, d.blurb, d.metric, d.glyph, d.color, d.category };
        };
        for (int i = 0; i < ClassicVisPack::kCount; ++i) arr[6 + i] = fromDesc(ClassicVisPack::Desc(i));
        for (int i = 0; i < ModernVisPack::kCount; ++i) arr[16 + i] = fromDesc(ModernVisPack::Desc(i));
        return arr;
    }();
    const int idx = std::clamp((int)s, 0, kVisSceneCount - 1);
    return kAllScenes[(size_t)idx];
}

bool Visualizer::Init(ID3D11Device* dev, ID3D11DeviceContext* ctx)
{
    dev_ = dev; ctx_ = ctx;
    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = sizeof(Cb); bd.Usage = D3D11_USAGE_DYNAMIC;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER; bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    dev_->CreateBuffer(&bd, nullptr, &cb_);
    bd.ByteWidth = sizeof(ToneCb);
    dev_->CreateBuffer(&bd, nullptr, &toneCb_);
    D3D11_SAMPLER_DESC sd = {};
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_MIRROR;
    sd.MaxLOD = D3D11_FLOAT32_MAX;
    dev_->CreateSamplerState(&sd, &samp_);
    for (auto& t : timers_) {
        D3D11_QUERY_DESC qd = { D3D11_QUERY_TIMESTAMP_DISJOINT, 0 };
        dev_->CreateQuery(&qd, &t.disjoint);
        qd.Query = D3D11_QUERY_TIMESTAMP;
        dev_->CreateQuery(&qd, &t.t0);
        dev_->CreateQuery(&qd, &t.t1);
    }
    // The shaders compile (and are created from the blobs; device creation calls are free-threaded) on a worker.
    Startup::Async("Visualizer", [this] {
        CompileShaders();
        return ok_.load(std::memory_order_acquire);
    });
    return true;
}

void Visualizer::CompileShaders()
{
    static const std::string src = std::string(kShader) + kShaderCoaster + kShaderTone;
    // The ten entry points compile in parallel (FXC is the slow part); cs() below picks up each finished blob.
    std::map<std::string, std::future<ComPtr<ID3DBlob>>> pending;
    static std::atomic<int> cacheHits, cacheMisses;   // lookups happen on the async threads; fold them into this thread's counters
    cacheHits = cacheMisses = 0;
    for (const char* e : { "CSJulia", "CSBulb", "CSDecay", "CSBuddha", "CSBuddhaResolve", "CSFlame", "CSFlameResolve", "CSTunnel", "CSCoaster", "CSVisTone" })
        pending[e] = std::async(std::launch::async, [e]() -> ComPtr<ID3DBlob> {
            ShaderCache::ThreadCounters() = {};
            ComPtr<ID3DBlob> blob, err;
            const HRESULT hr = ShaderCache::CompileHlsl(src.data(), src.size(), "visualizer.hlsl", e, "cs_5_0",
                                  D3DCOMPILE_OPTIMIZATION_LEVEL3, &blob, &err);
            cacheHits += ShaderCache::ThreadCounters().hits; cacheMisses += ShaderCache::ThreadCounters().misses;
            if (FAILED(hr)) {
                if (err) OutputDebugStringA((const char*)err->GetBufferPointer());
                return nullptr;
            }
            return blob;
        });
    auto cs = [&](const char* entry) -> ComPtr<ID3D11ComputeShader> {
        ComPtr<ID3DBlob> blob = pending[entry].get();
        if (!blob) return nullptr;
        ComPtr<ID3D11ComputeShader> s;
        if (FAILED(dev_->CreateComputeShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, &s))) return nullptr;
        return s;
    };
    csJulia_ = cs("CSJulia");
    csBulb_ = cs("CSBulb");
    csDecay_ = cs("CSDecay");
    csBuddha_ = cs("CSBuddha");
    csBuddhaResolve_ = cs("CSBuddhaResolve");
    csFlame_ = cs("CSFlame");
    csFlameResolve_ = cs("CSFlameResolve");
    csTunnel_ = cs("CSTunnel");
    csCoaster_ = cs("CSCoaster");
    csTone_ = cs("CSVisTone");
    ShaderCache::ThreadCounters().hits += cacheHits; ShaderCache::ThreadCounters().misses += cacheMisses;

    const bool origOk = csJulia_ && csBulb_ && csDecay_ && csBuddha_ && csBuddhaResolve_ &&
                        csFlame_ && csFlameResolve_ && csTunnel_ && csCoaster_ && csTone_;
    const bool classicOk = classic_.Init(dev_.Get(), ctx_.Get());
    const bool modernOk = modern_.Init(dev_.Get(), ctx_.Get());

    if (!origOk)
        error_ = "visualizer shader compile failed";
    else if (!classicOk || !classic_.Ok())
        error_ = (classic_.Error() && *classic_.Error()) ? classic_.Error() : "classic visualizer pack init failed";
    else if (!modernOk || !modern_.Ok())
        error_ = (modern_.Error() && *modern_.Error()) ? modern_.Error() : "modern visualizer pack init failed";
    else
        ok_.store(cb_ && toneCb_ && samp_, std::memory_order_release);
    finished_.store(true, std::memory_order_release);
}

void Visualizer::ReleaseTargets()
{
    for (auto& t : tex_) { t.srv.Reset(); t.uav.Reset(); t.t.Reset(); }
    accumUav_.Reset(); accum_.Reset();
}

void Visualizer::Shutdown()
{
    classic_.Shutdown();
    modern_.Shutdown();
    ReleaseTargets();
    csJulia_.Reset(); csBulb_.Reset(); csDecay_.Reset(); csBuddha_.Reset(); csBuddhaResolve_.Reset();
    csFlame_.Reset(); csFlameResolve_.Reset(); csTunnel_.Reset(); csCoaster_.Reset(); csTone_.Reset();
    cb_.Reset(); toneCb_.Reset(); samp_.Reset();
    for (auto& t : timers_) { t.disjoint.Reset(); t.t0.Reset(); t.t1.Reset(); t.pending = false; }
    ctx_.Reset();
    dev_.Reset();
    w_ = h_ = 0;
    cur_ = 0;
    timerIdx_ = 0;
    gpuMs_ = 0;
    work_ = 0;
    toneMode_ = 0;
    hdrHeadroom_ = 1.0f;
    lastScene_ = VisScene::Count;
    g_qualityScale.erase(this);
    error_ = "";
    ok_ = false;
    finished_ = false;
}

void Visualizer::SetToneGrading(int mode, float hdrHeadroom)
{
    toneMode_ = std::clamp(mode, 0, 2);
    hdrHeadroom_ = std::clamp(hdrHeadroom, 0.6f, 2.0f);
}

bool Visualizer::Resize(int w, int h)
{
    if (w == w_ && h == h_ && tex_[0].t && tex_[0].srv && tex_[0].uav &&
        tex_[1].t && tex_[1].srv && tex_[1].uav && accum_ && accumUav_)
        return true;
    ReleaseTargets();
    w_ = w; h_ = h;
    auto fail = [&]() { ReleaseTargets(); w_ = h_ = 0; return false; };
    for (auto& t : tex_) {
        D3D11_TEXTURE2D_DESC td = {};
        td.Width = w; td.Height = h; td.MipLevels = 1; td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT; td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
        if (FAILED(dev_->CreateTexture2D(&td, nullptr, &t.t))) return fail();
        if (FAILED(dev_->CreateShaderResourceView(t.t.Get(), nullptr, &t.srv))) return fail();
        if (FAILED(dev_->CreateUnorderedAccessView(t.t.Get(), nullptr, &t.uav))) return fail();
        const float black[4] = { 0, 0, 0, 1 };
        ctx_->ClearUnorderedAccessViewFloat(t.uav.Get(), black);
    }
    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = (UINT)w * h * 16;
    bd.Usage = D3D11_USAGE_DEFAULT;
    bd.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
    bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
    if (FAILED(dev_->CreateBuffer(&bd, nullptr, &accum_))) return fail();
    D3D11_UNORDERED_ACCESS_VIEW_DESC ud = {};
    ud.Format = DXGI_FORMAT_R32_TYPELESS;
    ud.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
    ud.Buffer.NumElements = (UINT)w * h * 4;
    ud.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
    if (FAILED(dev_->CreateUnorderedAccessView(accum_.Get(), &ud, &accumUav_))) return fail();
    const UINT zero[4] = {};
    ctx_->ClearUnorderedAccessViewUint(accumUav_.Get(), zero);
    return true;
}

void Visualizer::Dispatch(ID3D11ComputeShader* cs, int gx, int gy, bool usePrev)
{
    ctx_->CSSetShader(cs, nullptr, 0);
    ID3D11Buffer* cbs[] = { cb_.Get() };
    ctx_->CSSetConstantBuffers(0, 1, cbs);
    ID3D11UnorderedAccessView* uavs[2] = { tex_[cur_].uav.Get(), accumUav_.Get() };
    ctx_->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
    ID3D11ShaderResourceView* srv = usePrev ? tex_[1 - cur_].srv.Get() : nullptr;
    ctx_->CSSetShaderResources(0, 1, &srv);
    ID3D11SamplerState* samps[] = { samp_.Get() };
    ctx_->CSSetSamplers(0, 1, samps);
    ctx_->Dispatch(std::max(1, gx), std::max(1, gy), 1);
    ID3D11UnorderedAccessView* none[2] = {};
    ctx_->CSSetUnorderedAccessViews(0, 2, none, nullptr);
    ID3D11ShaderResourceView* nsrv = nullptr;
    ctx_->CSSetShaderResources(0, 1, &nsrv);
}

void Visualizer::ApplyTonePass(int w, int h, int toneMode, float hdrHeadroom)
{
    if (toneMode == 0 || !csTone_ || !toneCb_) return;
    D3D11_MAPPED_SUBRESOURCE m;
    if (SUCCEEDED(ctx_->Map(toneCb_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
        const ToneCb tc = {
            static_cast<uint32_t>(w),
            static_cast<uint32_t>(h),
            std::clamp(toneMode, 0, 2),
            std::clamp(hdrHeadroom, 0.6f, 2.0f)
        };
        std::memcpy(m.pData, &tc, sizeof(tc));
        ctx_->Unmap(toneCb_.Get(), 0);
    }
    ctx_->CSSetShader(csTone_.Get(), nullptr, 0);
    ID3D11Buffer* cbs[] = { toneCb_.Get() };
    ctx_->CSSetConstantBuffers(1, 1, cbs);
    ID3D11UnorderedAccessView* uav = tex_[cur_].uav.Get();
    ctx_->CSSetUnorderedAccessViews(0, 1, &uav, nullptr);
    ctx_->Dispatch(std::max(1, (w + 7) / 8), std::max(1, (h + 7) / 8), 1);
    ID3D11UnorderedAccessView* none = nullptr;
    ctx_->CSSetUnorderedAccessViews(0, 1, &none, nullptr);
    ID3D11Buffer* ncb = nullptr;
    ctx_->CSSetConstantBuffers(1, 1, &ncb);
}

void Visualizer::PollTimers()
{
    for (auto& t : timers_) {
        if (!t.pending) continue;
        if (!t.disjoint || !t.t0 || !t.t1) { t.pending = false; continue; }
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj;
        if (ctx_->GetData(t.disjoint.Get(), &dj, sizeof(dj), D3D11_ASYNC_GETDATA_DONOTFLUSH) != S_OK) continue;
        UINT64 a = 0, b = 0;
        if (ctx_->GetData(t.t0.Get(), &a, sizeof(a), D3D11_ASYNC_GETDATA_DONOTFLUSH) != S_OK) continue;
        if (ctx_->GetData(t.t1.Get(), &b, sizeof(b), D3D11_ASYNC_GETDATA_DONOTFLUSH) != S_OK) continue;
        t.pending = false;
        if (!dj.Disjoint && dj.Frequency) gpuMs_ = double(b - a) * 1000.0 / double(dj.Frequency);
    }
}

ID3D11ShaderResourceView* Visualizer::Render(VisScene scene, const VisInputs& in, int w, int h, float dt, float quality, float intensity)
{
    if (!ok_ || w < 8 || h < 8) return nullptr;
    if (!Resize(w, h)) return nullptr;
    PollTimers();
    const UINT zero[4] = {};
    const bool sceneChanged = (scene != lastScene_);
    if (sceneChanged) {                              // fresh canvas for the new scene
        ctx_->ClearUnorderedAccessViewUint(accumUav_.Get(), zero);
        const float black[4] = { 0, 0, 0, 1 };
        for (auto& t : tex_) ctx_->ClearUnorderedAccessViewFloat(t.uav.Get(), black);
        lastScene_ = scene;
    }
    cur_ = 1 - cur_;
    ++frame_;
    time_ += dt;
    quality = std::clamp(quality, 0.0f, 2.0f);   // above 1 is the 'extreme' range
    // Adaptive TDR guard: softly scale down extreme quality if a frame exceeds 250 ms, recovering below 120 ms.
    float& qScale = GetQualityScale(this);
    const float dtq = std::clamp(dt, 0.0f, 0.1f);
    if (gpuMs_ > 250.0)
        qScale += (std::min(1.0f, quality) - qScale) * (1.0f - std::exp(-dtq * 3.0f));
    else if (gpuMs_ < 120.0)
        qScale += (2.0f - qScale) * (1.0f - std::exp(-dtq * 0.5f));
    const float effectiveQuality = std::clamp(std::min(quality, qScale), 0.0f, 2.0f);
    const int toneMode = (in.toneMode != 0) ? std::clamp(in.toneMode, 0, 2) : toneMode_;
    const float hdrHeadroom = (in.toneMode != 0) ? std::clamp(in.hdrHeadroom, 0.6f, 2.0f) : hdrHeadroom_;

    const int sceneIdx = (int)scene;
    if (sceneIdx >= 6 && sceneIdx < kVisSceneCount) {
        VisPackFrame pf{};
        pf.bass = in.bass;
        pf.mid = in.mid;
        pf.treble = in.treble;
        pf.level = in.level;
        pf.beat = in.beat;
        pf.flux = in.flux;
        pf.centroid = in.centroid;
        pf.time = time_;
        pf.dt = dt;
        pf.quality = effectiveQuality;
        pf.intensity = intensity;
        pf.frame = (int)frame_;
        pf.synthetic = in.synthetic;
        std::memcpy(pf.spectrum, in.spectrum, sizeof(pf.spectrum));
        std::memcpy(pf.peakHold, in.peakHold, sizeof(pf.peakHold));
        std::memcpy(pf.waveL, in.waveL, sizeof(pf.waveL));
        std::memcpy(pf.waveR, in.waveR, sizeof(pf.waveR));

        ID3D11ShaderResourceView* prevSrv = sceneChanged ? nullptr : tex_[1 - cur_].srv.Get();
        auto& tm = timers_[timerIdx_ = (timerIdx_ + 1) % 4];
        const bool timeIt = !tm.pending && tm.disjoint && tm.t0 && tm.t1;
        if (timeIt) { ctx_->Begin(tm.disjoint.Get()); ctx_->End(tm.t0.Get()); }
        if (sceneIdx < 16)
            work_ = classic_.Render(sceneIdx - 6, pf, w, h, tex_[cur_].uav.Get(), prevSrv);
        else
            work_ = modern_.Render(sceneIdx - 16, pf, w, h, tex_[cur_].uav.Get(), prevSrv);
        if (toneMode != 0) ApplyTonePass(w, h, toneMode, hdrHeadroom);
        if (timeIt) { ctx_->End(tm.t1.Get()); ctx_->End(tm.disjoint.Get()); tm.pending = true; }
        return tex_[cur_].srv.Get();
    }

    // Phases advance faster when the music is louder: smooth and never jumps backwards.
    phase_[0] += dt * (0.10f + 0.55f * in.bass * intensity);
    phase_[1] += dt * (0.12f + 0.50f * in.mid * intensity);
    phase_[2] += dt * (0.03f + 0.25f * in.treble * intensity);
    phase_[3] += dt * (0.08f + 0.35f * in.level * intensity);
    constexpr float kTau = 6.2831853f;
    for (float& p : phase_) p = std::fmod(p, kTau);

    Cb c = {};
    c.res[0] = (float)w; c.res[1] = (float)h; c.time = time_; c.dt = dt;
    c.bass = in.bass; c.mid = in.mid; c.treble = in.treble; c.level = in.level; c.beat = in.beat;
    c.frame = frame_; c.quality = effectiveQuality; c.intensity = intensity;
    std::memcpy(c.spec, in.spectrum, sizeof(c.spec));
    const double px = (double)w * h;

    switch (scene) {
    case VisScene::Julia: {
        const int ss = 1 + (int)std::lround(effectiveQuality * 2.5f);   // up to 6x6 = 36 samples per pixel
        const int it = 150 + (int)(650 * effectiveQuality);
        float p0[4] = { phase_[0], (float)ss, (float)it, 2.7f - 0.3f * in.beat * intensity };
        float p1[4] = { time_ * 0.04f, phase_[2], 0, 0 };
        std::memcpy(c.p0, p0, 16); std::memcpy(c.p1, p1, 16);
        work_ = px * ss * ss * it;
    } break;
    case VisScene::Mandelbulb: {
        const int ss = effectiveQuality > 1.4f ? 3 : (effectiveQuality > 0.7f ? 2 : 1);
        const int steps = 80 + (int)(170 * effectiveQuality);
        const float power = std::min(12.0f, 8.0f + 1.5f * std::sin(phase_[3]) + 2.5f * in.bass * intensity);
        float p0[4] = { power, (float)ss, (float)steps, 0 };
        float p1[4] = { phase_[1], 0.45f * std::sin(phase_[1] * 0.7f), 3.4f - 0.3f * in.beat * intensity, 0 };
        float p2[4] = { phase_[2], 0, 0, 0 };
        std::memcpy(c.p0, p0, 16); std::memcpy(c.p1, p1, 16); std::memcpy(c.p2, p2, 16);
        work_ = px * ss * ss * steps * 12;
    } break;
    case VisScene::Nebulabrot: {
        const int threads = 65536 + (int)(effectiveQuality * 458752);       // up to 512K threads
        const int per = 6, maxIt = 400 + (int)(1600 * effectiveQuality);
        const float decay = 0.90f;
        // Exposure: aim the steady-state per-pixel density at ~1 for the blue channel.
        const double hits = (double)threads * per * 0.22 * 28.0 / (px * 0.25) / (1.0 - decay);
        float p0[4] = { (float)maxIt, (float)per, 0, 0 };
        float p1[4] = { phase_[1] * 0.5f, phase_[3] * 0.4f, 1.0f + 0.08f * in.beat * intensity, 0 };
        float p2[4] = { (float)(0.30 / std::max(1.0, hits)), phase_[2] * 0.3f, 0, 0 };
        float p3[4] = { decay, 0, 0, 0 };
        std::memcpy(c.p0, p0, 16); std::memcpy(c.p1, p1, 16); std::memcpy(c.p2, p2, 16); std::memcpy(c.p3, p3, 16);
        work_ = (double)threads * per * maxIt * 0.25;
        D3D11_MAPPED_SUBRESOURCE m;
        if (SUCCEEDED(ctx_->Map(cb_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) { std::memcpy(m.pData, &c, sizeof(c)); ctx_->Unmap(cb_.Get(), 0); }
        auto& tm = timers_[timerIdx_ = (timerIdx_ + 1) % 4];
        const bool time = !tm.pending && tm.disjoint && tm.t0 && tm.t1;
        if (time) { ctx_->Begin(tm.disjoint.Get()); ctx_->End(tm.t0.Get()); }
        Dispatch(csDecay_.Get(), (w + 7) / 8, (h + 7) / 8, false);
        Dispatch(csBuddha_.Get(), threads / 64, 1, false);
        Dispatch(csBuddhaResolve_.Get(), (w + 7) / 8, (h + 7) / 8, false);
        if (toneMode != 0) ApplyTonePass(w, h, toneMode, hdrHeadroom);
        if (time) { ctx_->End(tm.t1.Get()); ctx_->End(tm.disjoint.Get()); tm.pending = true; }
        return tex_[cur_].srv.Get();
    }
    case VisScene::Flame: {
        const int threads = 65536 + (int)(effectiveQuality * 327680);
        const int iters = 96;
        const float decay = 0.86f;
        // Four transforms whose affine parts and variation blends drift with the music.
        for (int j = 0; j < 4; ++j) {
            const float t = phase_[3] * (0.35f + 0.12f * j) + j * 1.9f;
            const float sc = 0.62f + 0.14f * std::sin(phase_[1] * 0.6f + j) + 0.06f * in.bass * intensity;
            const float ang = t;
            float* A = c.xf + j * 16;
            A[0] = sc * std::cos(ang); A[1] = -sc * std::sin(ang);
            A[2] = 0.55f * std::cos(j * 1.7f + phase_[0] * 0.3f);
            A[3] = sc * std::sin(ang);
            float* B = A + 4;
            B[0] = sc * std::cos(ang + 0.3f * std::sin(phase_[2] + j));
            B[1] = 0.55f * std::sin(j * 2.3f + phase_[0] * 0.25f);
            B[2] = j / 3.0f;                                   // colour index
            B[3] = 1.0f + 0.5f * std::sin(phase_[1] + j * 1.3f); // selection weight
            float* V0 = B + 4;   // linear, sinusoidal, spherical, swirl
            float* V1 = V0 + 4;  // horseshoe, polar, heart, disc
            auto blend = [&](float k) { return 0.5f + 0.5f * std::sin(phase_[3] * 0.5f + k); };
            V0[0] = 0.4f * blend((float)j);    V0[1] = 0.6f * blend(j + 1.1f);
            V0[2] = 0.35f * blend(j + 2.3f);   V0[3] = 0.25f * blend(j + 3.7f) * (0.6f + in.mid);
            V1[0] = 0.2f * blend(j + 4.1f);    V1[1] = 0.15f * blend(j + 5.3f);
            V1[2] = 0.15f * blend(j + 0.7f);   V1[3] = 0.2f * blend(j + 2.9f);
        }
        const double pts = (double)threads * (iters - 20);
        const double avg = pts / (px * 0.3) / (1.0 - decay);
        float p0[4] = { (float)iters, 0, 0, 0 };
        float p1[4] = { 0.55f + 0.04f * in.beat * intensity, phase_[1] * 0.15f, (float)(2 + ((int)(time_ / 25.0f) % 4)), 0 };
        float p2[4] = { phase_[2], 0.0f, 0.25f + 0.15f * std::sin(phase_[3] * 0.2f), 0.55f };
        float p3[4] = { decay, (float)(avg * 8.0), 0, 0 };
        std::memcpy(c.p0, p0, 16); std::memcpy(c.p1, p1, 16); std::memcpy(c.p2, p2, 16); std::memcpy(c.p3, p3, 16);
        work_ = (double)threads * iters;
        D3D11_MAPPED_SUBRESOURCE m;
        if (SUCCEEDED(ctx_->Map(cb_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) { std::memcpy(m.pData, &c, sizeof(c)); ctx_->Unmap(cb_.Get(), 0); }
        auto& tm = timers_[timerIdx_ = (timerIdx_ + 1) % 4];
        const bool time = !tm.pending && tm.disjoint && tm.t0 && tm.t1;
        if (time) { ctx_->Begin(tm.disjoint.Get()); ctx_->End(tm.t0.Get()); }
        Dispatch(csDecay_.Get(), (w + 7) / 8, (h + 7) / 8, false);
        Dispatch(csFlame_.Get(), threads / 64, 1, false);
        Dispatch(csFlameResolve_.Get(), (w + 7) / 8, (h + 7) / 8, false);
        if (toneMode != 0) ApplyTonePass(w, h, toneMode, hdrHeadroom);
        if (time) { ctx_->End(tm.t1.Get()); ctx_->End(tm.disjoint.Get()); tm.pending = true; }
        return tex_[cur_].srv.Get();
    }
    case VisScene::Tunnel: {
        const float t = phase_[0];
        const float jx = 0.5f * std::cos(t) - 0.25f * std::cos(2 * t), jy = 0.5f * std::sin(t) - 0.25f * std::sin(2 * t);
        const int it = 48 + (int)(112 * effectiveQuality);
        const int ss = effectiveQuality > 1.4f ? 3 : (effectiveQuality > 0.6f ? 2 : 1);
        float p0[4] = { 0.968f - 0.025f * in.bass * intensity, 0.004f + 0.012f * std::sin(phase_[1]), 0.04f * std::sin(phase_[3]), 0.955f };
        float p1[4] = { jx * 0.99f, jy * 0.99f, (float)it, (float)ss };
        std::memcpy(c.p0, p0, 16); std::memcpy(c.p1, p1, 16);
        work_ = px * ss * ss * it;
    } break;
    case VisScene::Coaster: {
        const float dtc = std::min(dt, 0.1f);
        const float eRaw = std::clamp(0.7f * in.bass + 0.6f * in.level + 0.2f * in.mid, 0.0f, 1.3f);
        coasterE_ += (eRaw - coasterE_) * std::min(1.0f, dtc * 3.0f);
        const double speed = 0.13 + 0.20 * coasterE_ * intensity + 0.10 * in.beat * intensity;   // radians of track per second
        coasterS_ = std::fmod(coasterS_ + dtc * speed, 6.283185307179586);
        const double s0 = coasterS_;
        const float shake = 0.012f + 0.09f * in.beat * intensity + 0.025f * coasterE_ * intensity;

        const TFrame f0 = TrackFrame(s0), f1 = TrackFrame(s0 + 0.10);
        V3 cam = f0.p + f0.u * 0.7;
        V3 tgt = f1.p + f1.u * 0.1;
        V3 fw = Norm(tgt - cam);
        V3 up = Norm(V3{ 0, 1, 0 } * 0.2 + f0.u * 0.8);
        up = Norm(up - fw * Dot(up, fw));
        const V3 rt = Norm(Cross(up, fw));
        const double ts = time_;
        cam = cam + rt * (shake * 0.5 * (std::sin(ts * 43.0) + 0.5 * std::sin(ts * 71.3)))
                  + up * (shake * 0.5 * (std::sin(ts * 51.0) + 0.5 * std::sin(ts * 89.0)));
        fw = Norm(fw + up * (shake * 0.04 * std::sin(ts * 61.0)) + rt * (shake * 0.04 * std::sin(ts * 47.0)));
        up = Norm(up - fw * Dot(up, fw));

        const int ss = effectiveQuality > 1.6f ? 3 : (effectiveQuality > 0.9f ? 2 : 1);
        const int steps = 56 + (int)(80 * effectiveQuality);
        const float hue = 0.10f * std::sin(phase_[2] * 0.7f) + 0.16f * in.treble * intensity;
        float p0[4] = { (float)cam.x, (float)cam.y, (float)cam.z, (float)ss };
        float p1[4] = { (float)fw.x, (float)fw.y, (float)fw.z, (float)steps };
        float p2[4] = { (float)up.x, (float)up.y, (float)up.z, hue };
        float p3[4] = { 1.05f - 0.18f * std::min(1.0f, coasterE_), coasterE_, 0.35f + 1.6f * in.beat * intensity + 0.5f * in.bass * intensity, 0 };
        std::memcpy(c.p0, p0, 16); std::memcpy(c.p1, p1, 16); std::memcpy(c.p2, p2, 16); std::memcpy(c.p3, p3, 16);
        for (int i = 0; i < 40; ++i) {
            const double s = s0 - 0.10 + 0.03 * i + 0.0012 * i * i;
            const TFrame f = TrackFrame(s);
            c.trk[8 * i + 0] = (float)f.p.x; c.trk[8 * i + 1] = (float)f.p.y; c.trk[8 * i + 2] = (float)f.p.z; c.trk[8 * i + 3] = (float)s;
            c.trk[8 * i + 4] = (float)(f.r.x * 0.9); c.trk[8 * i + 5] = (float)(f.r.y * 0.9); c.trk[8 * i + 6] = (float)(f.r.z * 0.9);
        }
        const double dA = 6.283185307179586 / 24.0;
        const long k0 = (long)std::ceil((s0 - 0.05) / dA);
        for (int a = 0; a < 8; ++a) {
            const long k = k0 + a;
            const TFrame f = TrackFrame(k * dA);
            const V3 ctr = f.p + f.u * 2.8;
            float* o = c.arc + a * 8;
            o[0] = (float)ctr.x; o[1] = (float)ctr.y; o[2] = (float)ctr.z; o[3] = (float)(((k % 24) + 24) % 24) / 24.0f;
            o[4] = (float)f.t.x; o[5] = (float)f.t.y; o[6] = (float)f.t.z;
        }
        work_ = px * ss * ss * steps;
    } break;
    default: break;
    }

    D3D11_MAPPED_SUBRESOURCE m;
    if (SUCCEEDED(ctx_->Map(cb_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) { std::memcpy(m.pData, &c, sizeof(c)); ctx_->Unmap(cb_.Get(), 0); }
    auto& tm = timers_[timerIdx_ = (timerIdx_ + 1) % 4];
    const bool timeIt = !tm.pending && tm.disjoint && tm.t0 && tm.t1;
    if (timeIt) { ctx_->Begin(tm.disjoint.Get()); ctx_->End(tm.t0.Get()); }
    ID3D11ComputeShader* cs = scene == VisScene::Julia ? csJulia_.Get() : scene == VisScene::Mandelbulb ? csBulb_.Get() : scene == VisScene::Coaster ? csCoaster_.Get() : csTunnel_.Get();
    Dispatch(cs, (w + 7) / 8, (h + 7) / 8, scene == VisScene::Tunnel);
    if (toneMode != 0) ApplyTonePass(w, h, toneMode, hdrHeadroom);
    if (timeIt) { ctx_->End(tm.t1.Get()); ctx_->End(tm.disjoint.Get()); tm.pending = true; }
    return tex_[cur_].srv.Get();
}
