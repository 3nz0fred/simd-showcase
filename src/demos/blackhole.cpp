// Black Hole: relativistic Schwarzschild / Kerr geodesic ray tracer + Novikov-Thorne accretion disc.
// Runs the exact same curved-spacetime Velocity Verlet integrator and disc/sky physics on D3D11 Compute
// AND three multi-threaded CPU SIMD tiers (Scalar, AVX2+FMA, AVX-512), so switching engines live
// demonstrates lane divergence, active-ray masking, and GPU vs CPU throughput (Mrays/s).
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <windows.h>

#include "blackhole.h"
#include "demo.h"
#include "demo_gpu.h"
#include "demo_ui.h"
#include "../glass_ui.h"
#include "../thread_pool.h"

namespace {

constexpr float kPi = 3.14159265359f;

double NowMs()
{
    static LARGE_INTEGER freq = [] { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f; }();
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1000.0 / (double)freq.QuadPart;
}

// Kerr horizon and ISCO radii in geometric units G = c = M = 1 (Bardeen, Press & Teukolsky 1972).
float KerrHorizon(float a)
{
    a = std::clamp(a, -0.99f, 0.99f);
    return 1.0f + std::sqrt(std::max(0.0f, 1.0f - a * a));
}

float KerrIsco(float a)
{
    a = std::clamp(a, -0.99f, 0.99f);
    const float a2 = a * a;
    const float z1 = 1.0f + std::cbrt(std::max(0.0f, 1.0f - a2)) * (std::cbrt(1.0f + a) + std::cbrt(1.0f - a));
    const float z2 = std::sqrt(3.0f * a2 + z1 * z1);
    const float sgn = a >= 0.0f ? 1.0f : -1.0f;
    return 3.0f + z2 - sgn * std::sqrt(std::max(0.0f, (3.0f - z1) * (3.0f + z1 + 2.0f * z2)));
}

// ---------------------------------------------------------------------------------------------------
// HLSL Compute Shaders (mirrors blackhole_kernel.inl physics identically)
// ---------------------------------------------------------------------------------------------------
const char* kHlsl = R"(
cbuffer P : register(b0) {
    float2 res;
    float2 safeCenter;
    float4 camPos;
    float4 camRight;
    float4 camUp;
    float4 camForward;

    float tanHalfFov;
    float aspect;
    float spin;
    float rHorizon;

    float rCapture;
    float rIsco;
    float rOut;
    float rEscape;

    uint maxSteps;
    float time;
    float orbitSpeed;
    float discDensity;

    float turbStrength;
    float dopplerStrength;
    float glowStrength;
    float starStrength;

    float exposure;
    float bloomStrength;
    uint useBlackbody;
    uint tonemap;

    float shoulder;
    float pad1;
    float pad2;
    float pad3;
};

Texture2D<float4> palTex : register(t0);
Texture2D<float4> hdrTex : register(t1);
Texture2D<float4> bloomTex : register(t2);
SamplerState linClamp : register(s0);
RWTexture2D<float4> rwHdr : register(u0);
RWTexture2D<float4> rwBloom : register(u1);
RWTexture2D<float4> rwOut : register(u2);

uint Hash32(uint x)
{
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
float Hash01(uint h) { return (float)(h & 0x00FFFFFFu) * (1.0 / 16777216.0); }

float3 BlackbodyRGB(float tempK)
{
    float t = clamp(tempK * 0.01, 10.0, 300.0);
    float r = (t <= 66.0) ? 1.0 : saturate(1.292936 * pow(max(t - 60.0, 1.0), -0.1332047));
    float g = (t <= 66.0) ? saturate(0.3900816 * log(max(t, 1.0)) - 0.6318414)
                          : saturate(1.129891 * pow(max(t - 60.0, 1.0), -0.0755148));
    float b = (t >= 66.0) ? 1.0 : ((t <= 19.0) ? 0.0 : saturate(0.5432068 * log(max(t - 10.0, 1.0)) - 1.1962541));
    return float3(r * r, g * g, b * b);
}

float ValueNoise3(float3 p)
{
    float3 fp = floor(p);
    float3 u = p - fp;
    u = u * u * (3.0 - 2.0 * u);
    int3 ip = (int3)fp;
    float c[8];
    [unroll] for (int dz = 0; dz <= 1; ++dz)
    [unroll] for (int dy = 0; dy <= 1; ++dy)
    [unroll] for (int dx = 0; dx <= 1; ++dx) {
        int3 q = ip + int3(dx, dy, dz);
        uint h = (uint)(q.x * 73856093) ^ (uint)(q.y * 19349663) ^ (uint)(q.z * 83492791);
        c[dz * 4 + dy * 2 + dx] = Hash01(Hash32(h));
    }
    float x00 = lerp(c[0], c[1], u.x), x10 = lerp(c[2], c[3], u.x);
    float x01 = lerp(c[4], c[5], u.x), x11 = lerp(c[6], c[7], u.x);
    return lerp(lerp(x00, x10, u.y), lerp(x01, x11, u.y), u.z);
}

float3 StarLayer(float3 d, float scale, uint seed, float thresh)
{
    float3 ad = abs(d);
    bool mx = ad.x >= ad.y && ad.x >= ad.z;
    bool my = !mx && (ad.y >= ad.z);
    float dom = mx ? ad.x : (my ? ad.y : ad.z);
    float invD = 1.0 / max(dom, 1e-5);
    float u = (mx ? d.z : d.x) * invD;
    float v = (mx ? d.y : (my ? d.z : d.y)) * invD;
    uint face = mx ? (d.x > 0.0 ? 0u : 1u) : (my ? (d.y > 0.0 ? 2u : 3u) : (d.z > 0.0 ? 4u : 5u));

    float2 suv = (float2(u, v) + 1.0) * (0.5 * scale);
    float2 fuv = floor(suv);
    float2 luv = suv - fuv;
    int2 iuv = (int2)fuv;

    uint h = Hash32(((uint)iuv.x * 374761393u) ^ ((uint)iuv.y * 668265263u) ^ (face * 214748364u + seed));
    float rnd0 = Hash01(h);
    if (rnd0 <= thresh) return 0.0;
    float rnd1 = Hash01(Hash32(h + 17u));
    float rnd2 = Hash01(Hash32(h + 53u));
    float rnd3 = Hash01(Hash32(h + 97u));

    float2 cxy = float2(rnd1, rnd2) * 0.54 + 0.23;
    float2 diff = luv - cxy;
    float d2 = dot(diff, diff);
    float bright = exp(-76.0 * d2) * (rnd3 * rnd3);
    float temp = rnd3 * 7500.0 + 3200.0;
    return BlackbodyRGB(temp) * bright;
}

float3 EvalSky(float3 d, float starsOn)
{
    d = normalize(d);
    float3 galN = normalize(float3(0.28, 0.88, -0.38));
    float gy = dot(d, galN);
    float band = exp(-20.0 * gy * gy);
    float n1 = ValueNoise3(d * 4.2);
    float n2 = ValueNoise3(d * 9.5);
    float dust = saturate(n1 * 0.65 + n2 * 0.35);
    float lane = smoothstep(0.38, 0.85, dust);

    float coreDot = max(-d.z, 0.0);
    float core = pow(coreDot, 12.0);
    float3 mwCol = float3(
        core * 0.065 + band * lane * 0.055,
        core * 0.042 + band * lane * 0.045,
        core * 0.055 + band * lane * 0.085
    ) + float3(0.002, 0.003, 0.008);

    float3 s0 = StarLayer(d, 72.0, 101u, 0.955);
    float3 s1 = StarLayer(d, 150.0, 202u, 0.920);
    float3 s2 = StarLayer(d, 280.0, 303u, 0.895);
    float3 stars = s0 * 2.8 + s1 * 1.5 + s2 * 0.75;
    return (mwCol + stars) * starsOn;
}

float3 GeodesicAccel(float3 pos, float3 vel)
{
    float r2 = max(dot(pos, pos), 0.04);
    float r = sqrt(r2);
    float r5 = max(r2 * r2 * r, 1e-4);
    float3 L = cross(pos, vel);
    float L2 = dot(L, L);
    float coeff = (-3.0 * L2 - 2.0 * spin * L.y) / r5;
    return pos * coeff;
}

void EvalDisc(float3 hitPos, float3 hitVel, out float3 outEmit, out float outAlpha)
{
    float r2 = hitPos.x * hitPos.x + hitPos.z * hitPos.z;
    float r = sqrt(max(r2, 1e-5));
    float inFade = smoothstep(rIsco * 0.94, rIsco * 1.18, r);
    float outFade = smoothstep(rOut, rOut * 0.50, r);
    float env = inFade * outFade;

    float u = saturate(rIsco / max(r, rIsco));
    float flux = u * u * u * max(0.0, 1.0 - sqrt(u));
    float tNorm = pow(max(flux * 17.64, 1e-8), 0.25);

    float phi = atan2(hitPos.z, hitPos.x);
    float omega = 1.0 / max(r * sqrt(r) + spin, 0.35);
    float rotPhi = phi + time * orbitSpeed * (omega * 4.5 + 0.25);
    float logR = log(max(r, 0.5));

    float w1 = sin(2.0 * rotPhi - 6.5 * logR);
    float w2 = sin(5.0 * rotPhi - 14.0 * logR);
    float w3 = sin(9.0 * rotPhi - 22.0 * logR + 1.2 * w1);
    float ring = sin(2.6 * r + 1.4 * w1 + 0.7 * w2);

    float rawTurb = w1 * 0.36 + w2 * 0.30 + w3 * 0.22 + ring * 0.20;
    float turb = clamp(rawTurb * 0.48 + 0.52, 0.06, 1.0);
    turb = lerp(0.78, turb, clamp(turbStrength, 0.0, 1.5));

    float3 vDir = float3(hitPos.z, 0.0, -hitPos.x) / r;
    float3 kPhot = -normalize(hitVel);
    float cosTh = dot(kPhot, vDir);

    float vOrb = clamp(1.0 / max(sqrt(r) + spin, 0.5), 0.0, 0.88);
    float gamma = rsqrt(max(1.0 - vOrb * vOrb, 0.05));
    float lapse = sqrt(max(1.0 - (2.0 * r) / (r2 + spin * spin), 0.05));
    float dopp = 1.0 / (gamma * max(1.0 - vOrb * cosTh, 0.12));
    float g = lerp(1.0, lapse * dopp, dopplerStrength);

    float beam = pow(clamp(g, 0.18, 2.6), 3.2);
    float tApp = tNorm * clamp(g, 0.35, 2.1);

    float3 col = (useBlackbody != 0)
        ? BlackbodyRGB(tApp * 4200.0 + 1150.0)
        : palTex.SampleLevel(linClamp, float2(saturate(tApp * 0.85), 0.5), 0).rgb;

    float intensity = env * turb * beam * (2.6 * tNorm + 0.35);
    outEmit = col * intensity;
    outAlpha = clamp(env * turb * discDensity * 0.92, 0.0, 0.96);
}

[numthreads(8, 8, 1)]
void CSTrace(uint3 id : SV_DispatchThreadID)
{
    uint W = (uint)res.x, H = (uint)res.y;
    if (id.x >= W || id.y >= H) return;

    float2 uv = (id.xy + 0.5) / res;
    float sx = (uv.x - safeCenter.x) * (2.0 * aspect * tanHalfFov);
    float sy = (safeCenter.y - uv.y) * (2.0 * tanHalfFov);

    float3 pos = camPos.xyz;
    float3 vel = normalize(camForward.xyz + camRight.xyz * sx + camUp.xyz * sy);
    float3 acc = GeodesicAccel(pos, vel);

    float3 accum = 0.0;
    float transp = 1.0;
    float minR = 1e6;
    float3 escDir = vel;
    bool hitSky = false;
    float spin2 = spin * spin;

    for (uint step = 0; step < maxSteps; ++step) {
        float r2 = dot(pos, pos);
        float r = sqrt(max(r2, 1e-4));
        minR = min(minR, r);

        float dt = clamp(0.055 * (r - 0.60 * rHorizon), 0.016, 0.85);
        float3 pos1 = pos + vel * dt + acc * (0.5 * dt * dt);
        float3 acc1 = GeodesicAccel(pos1, vel + acc * dt);
        float3 vel1 = vel + (acc + acc1) * (0.5 * dt);

        if (spin != 0.0) {
            float dphi = (-2.0 * spin * dt) / max(r2 * r + spin2 * r + 2.0 * spin2, 0.4);
            float cd = cos(dphi), sd = sin(dphi);
            pos1.xz = float2(pos1.x * cd + pos1.z * sd, pos1.z * cd - pos1.x * sd);
            vel1.xz = float2(vel1.x * cd + vel1.z * sd, vel1.z * cd - vel1.x * sd);
        }

        if ((pos.y < 0.0 && pos1.y >= 0.0) || (pos.y > 0.0 && pos1.y <= 0.0)) {
            float dy = pos.y - pos1.y;
            float frac = clamp(pos.y / (abs(dy) > 1e-6 ? dy : 1e-6), 0.0, 1.0);
            float3 hitPos = float3(lerp(pos.x, pos1.x, frac), 0.0, lerp(pos.z, pos1.z, frac));
            float3 hitVel = lerp(vel, vel1, frac);
            float rDisc2 = hitPos.x * hitPos.x + hitPos.z * hitPos.z;
            if (rDisc2 >= rIsco * rIsco * 0.84 && rDisc2 <= rOut * rOut) {
                float3 emit; float alpha;
                EvalDisc(hitPos, hitVel, emit, alpha);
                accum += emit * (transp * alpha);
                transp *= (1.0 - alpha);
            }
        }

        float r1_2 = dot(pos1, pos1);
        if (r1_2 < rCapture * rCapture) {
            pos = pos1; vel = vel1;
            break;
        }
        if (r1_2 > rEscape * rEscape) {
            hitSky = true;
            escDir = vel1;
            pos = pos1; vel = vel1;
            break;
        }
        if (transp < 0.004) {
            pos = pos1; vel = vel1;
            break;
        }
        pos = pos1; vel = vel1; acc = acc1;
        if (step + 1 == maxSteps && dot(pos, pos) > rCapture * rCapture * 1.4) {
            hitSky = true;
            escDir = vel;
        }
    }

    if (hitSky) {
        accum += EvalSky(escDir, starStrength) * transp;
    }

    if (glowStrength > 0.0) {
        float rPh = 1.5 * rHorizon;
        float dPh = minR - rPh;
        float dPh2 = dPh * dPh;
        float ringGlow = (exp(-26.0 * dPh2) * 0.32 + exp(-2.8 * dPh2) * 0.11) * glowStrength;
        if (!hitSky) ringGlow *= 0.18;
        float3 glowCol = (useBlackbody != 0)
            ? float3(1.0, 0.70, 0.38)
            : palTex.SampleLevel(linClamp, float2(0.84, 0.5), 0).rgb;
        accum += glowCol * ringGlow;
    }

    rwHdr[id.xy] = float4(accum * exposure, 1.0);
}

[numthreads(8, 8, 1)]
void CSBloomDown(uint3 id : SV_DispatchThreadID)
{
    uint bw, bh;
    rwBloom.GetDimensions(bw, bh);
    if (id.x >= bw || id.y >= bh) return;
    float2 uv = (id.xy + 0.5) / float2(bw, bh);
    float2 texel = 1.0 / res;
    float3 c = 0.25 * (
        hdrTex.SampleLevel(linClamp, uv + float2(-texel.x, -texel.y), 0).rgb +
        hdrTex.SampleLevel(linClamp, uv + float2( texel.x, -texel.y), 0).rgb +
        hdrTex.SampleLevel(linClamp, uv + float2(-texel.x,  texel.y), 0).rgb +
        hdrTex.SampleLevel(linClamp, uv + float2( texel.x,  texel.y), 0).rgb
    );
    float lum = dot(c, float3(0.2126, 0.7152, 0.0722));
    float soft = max(lum - 0.85, 0.0) / max(lum, 1e-4);
    rwBloom[id.xy] = float4(c * soft, 1.0);
}

static const float kBlurW[5] = { 0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216 };

[numthreads(8, 8, 1)]
void CSBlurH(uint3 id : SV_DispatchThreadID)
{
    uint bw, bh;
    rwBloom.GetDimensions(bw, bh);
    if (id.x >= bw || id.y >= bh) return;
    float2 uv = (id.xy + 0.5) / float2(bw, bh);
    float dx = 1.5 / (float)bw;
    float3 sum = hdrTex.SampleLevel(linClamp, uv, 0).rgb * kBlurW[0];
    [unroll] for (int i = 1; i < 5; ++i) {
        sum += hdrTex.SampleLevel(linClamp, uv + float2(dx * i, 0.0), 0).rgb * kBlurW[i];
        sum += hdrTex.SampleLevel(linClamp, uv - float2(dx * i, 0.0), 0).rgb * kBlurW[i];
    }
    rwBloom[id.xy] = float4(sum, 1.0);
}

[numthreads(8, 8, 1)]
void CSBlurV(uint3 id : SV_DispatchThreadID)
{
    uint bw, bh;
    rwBloom.GetDimensions(bw, bh);
    if (id.x >= bw || id.y >= bh) return;
    float2 uv = (id.xy + 0.5) / float2(bw, bh);
    float dy = 1.5 / (float)bh;
    float3 sum = hdrTex.SampleLevel(linClamp, uv, 0).rgb * kBlurW[0];
    [unroll] for (int i = 1; i < 5; ++i) {
        sum += hdrTex.SampleLevel(linClamp, uv + float2(0.0, dy * i), 0).rgb * kBlurW[i];
        sum += hdrTex.SampleLevel(linClamp, uv - float2(0.0, dy * i), 0).rgb * kBlurW[i];
    }
    rwBloom[id.xy] = float4(sum, 1.0);
}

float3 AcesTonemap(float3 x, float s)
{
    x = max(x, 0.0);
    float3 hi = max(x - 0.5, 0.0);
    float3 xAdj = min(x, 0.5) + hi / max(s, 0.25);
    return saturate((xAdj * (2.51 * xAdj + 0.03)) / (xAdj * (2.43 * xAdj + 0.59) + 0.14));
}

float3 AgxContrast(float3 x)
{
    float3 x2 = x * x;
    float3 x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

float3 AgxTonemap(float3 v, float s)
{
    const float3x3 agxMat = float3x3(
        0.842479062253094, 0.0784335999999992, 0.0792237451477643,
        0.0423282422610123, 0.878468636469772,  0.0791661274605434,
        0.0423756549057051, 0.0784336,          0.879142973793104);
    const float3x3 agxMatInv = float3x3(
        1.19687900512017,  -0.0980208811401368, -0.0990297440797205,
       -0.0528968517574562, 1.15190312990417,   -0.0989611768448433,
       -0.0529716355144438,-0.0980434501171241,  1.15107367264116);

    const float minEv = -12.47393;
    const float midEv = -2.47393;
    const float tMid  = 10.0 / 16.5;
    const float hiSpan = 6.5 * max(s, 0.25);

    v = mul(agxMat, max(v, 0.0));
    float3 ev = log2(max(v, 1e-10));
    float3 tLo = (ev - minEv) / 16.5;
    float3 tHi = tMid + (1.0 - tMid) * (ev - midEv) / hiSpan;
    float3 t = saturate(lerp(tLo, tHi, step(midEv, ev)));
    t = AgxContrast(t);
    v = saturate(mul(agxMatInv, t));
    return pow(v, 2.2);
}

float3 HdrShoulderTonemap(float3 x, float s)
{
    x = max(x, 0.0);
    float knee = 0.35;
    float w = max(3.5 * s, 1.25);
    float l = dot(x, float3(0.2126, 0.7152, 0.0722));
    if (l <= 1e-6) return 0.0;
    float lOut;
    if (l <= knee) {
        lOut = l;
    } else {
        float over = (l - knee) / max(1.0 - knee, 1e-4);
        float wOver = max((w - knee) / max(1.0 - knee, 1e-4), 1.05);
        float comp = (over * (1.0 + over / (wOver * wOver))) / (1.0 + over);
        lOut = knee + (1.0 - knee) * comp;
    }
    float3 scaled = x * (lOut / l);
    float maxC = max(scaled.r, max(scaled.g, scaled.b));
    if (maxC > 1.0) {
        float sat = saturate((maxC - 1.0) / (maxC + 0.5));
        scaled = lerp(scaled / maxC, float3(1.0, 1.0, 1.0), sat * 0.35);
    }
    return saturate(scaled);
}

[numthreads(8, 8, 1)]
void CSPost(uint3 id : SV_DispatchThreadID)
{
    uint W = (uint)res.x, H = (uint)res.y;
    if (id.x >= W || id.y >= H) return;
    float2 uv = (id.xy + 0.5) / res;
    float3 hdr = hdrTex[id.xy].rgb;
    float3 bloom = bloomTex.SampleLevel(linClamp, uv, 0).rgb;
    float3 c = hdr + bloom * bloomStrength;
    float s = max(shoulder, 0.25);
    float3 col;
    if (tonemap == 1u)      col = AgxTonemap(c, s);
    else if (tonemap == 2u) col = HdrShoulderTonemap(c, s);
    else                    col = AcesTonemap(c, s);
    col = pow(max(col, 0.0), 1.0 / 2.2);
    rwOut[id.xy] = float4(col, 1.0);
}
)";

// Constant buffer struct matching cbuffer P byte-for-byte (16-byte aligned)
struct GpuParams {
    float res[2];
    float safeCenter[2];
    float camPos[4];
    float camRight[4];
    float camUp[4];
    float camForward[4];

    float tanHalfFov;
    float aspect;
    float spin;
    float rHorizon;

    float rCapture;
    float rIsco;
    float rOut;
    float rEscape;

    uint32_t maxSteps;
    float time;
    float orbitSpeed;
    float discDensity;

    float turbStrength;
    float dopplerStrength;
    float glowStrength;
    float starStrength;

    float exposure;
    float bloomStrength;
    uint32_t useBlackbody;
    uint32_t tonemap;

    float shoulder;
    float pad1;
    float pad2;
    float pad3;
};

enum Engine { kGpu = 0, kAvx512 = 1, kAvx2 = 2, kScalar = 3 };
const char* kEngineShort[4] = { "GPU", "AVX-512", "AVX2", "Scalar" };
const char* kEngineLong[4]  = { "D3D11 Compute", "CPU AVX-512 (16 rays/ZMM)", "CPU AVX2 (8 rays/YMM)", "CPU Scalar (1 ray)" };

struct PresetDef {
    const char* name;
    const char* tip;
    float spin;
    float pitchDeg;
    float yawDeg;
    float dist;
    float rOut;
    float discDensity;
    float turb;
    float doppler;
    float glow;
    float stars;
    float exposure;
    float bloom;
    bool blackbody;
};

const PresetDef kPresets[] = {
    { "Gargantua",
      "Kerr spin a = +0.96 near edge-on: crisp asymmetric D-shadow, relativistic Doppler beaming, and glowing photon ring.",
      0.96f, 9.0f, 14.0f, 23.0f, 14.5f, 1.25f, 1.10f, 1.05f, 1.05f, 1.00f, 1.20f, 0.22f, true },
    { "EHT M87* Ring",
      "Tilted supermassive core: thick amber-orange torus dominated by the Doppler-beamed crescent and photon ring.",
      0.70f, 32.0f, 0.0f, 21.0f, 9.2f, 0.72f, 0.55f, 1.35f, 1.60f, 0.25f, 1.08f, 0.34f, true },
    { "Schwarzschild",
      "Zero-spin (a = 0) symmetric spacetime: classic ISCO at 6M and circular 5.2M shadow silhouette.",
      0.00f, 15.0f, 0.0f, 23.5f, 14.5f, 1.15f, 1.05f, 0.85f, 0.95f, 1.00f, 1.15f, 0.18f, true },
    { "Einstein Ring",
      "Minimal accretion disc against a rich starfield and galactic core, highlighting gravitational lensing arcs.",
      0.00f, 6.0f, 0.0f, 18.0f, 10.0f, 0.04f, 0.50f, 0.50f, 1.00f, 2.20f, 1.25f, 0.20f, true },
    { "Retrograde Spin",
      "Negative spin (a = -0.90): counter-rotating spacetime pushes the ISCO out to ~8.7M, leaving a wide dark gap.",
      -0.90f, 16.0f, 10.0f, 27.5f, 19.5f, 1.15f, 1.10f, 1.00f, 0.95f, 1.00f, 1.20f, 0.18f, true },
};
constexpr int kPresetCount = (int)(sizeof(kPresets) / sizeof(kPresets[0]));

class BlackHoleDemo : public Demos::Demo {
public:
    const Demos::Info& GetInfo() const override
    {
        static const Demos::Info i{
            "blackhole", "Black Hole", "BH",
            "Relativistic Kerr geodesic ray tracer and Novikov-Thorne accretion disc on D3D11 compute and CPU SIMD (Scalar, AVX2, AVX-512).",
            Glass::kOrange
        };
        return i;
    }

    void Init(const Demos::Context& c) override
    {
        c_ = c;
        gpuFailed_ = !cb_.Create(c.dev) || !timer_.Create(c.dev);
        const CpuFeatures* f = c.cpu;
        avail_[kGpu]    = true;
        avail_[kAvx512] = f && f->avx512f && f->osAvx512;
        avail_[kAvx2]   = f && f->avx2 && f->fma && f->osAvx;
        avail_[kScalar] = true;
        shaders_.Start(c.dev, kHlsl, "blackhole.hlsl", {
            { "CSTrace",     &csTrace_ },
            { "CSBloomDown", &csDown_ },
            { "CSBlurH",     &csBlurH_ },
            { "CSBlurV",     &csBlurV_ },
            { "CSPost",      &csPost_ },
        });
        ApplyPreset(0, true);
    }

    void Shutdown() override
    {
        shaders_.Join();
        for (ID3D11ComputeShader** s : { &csTrace_, &csDown_, &csBlurH_, &csBlurV_, &csPost_ }) Demos::SafeRelease(*s);
        hdr_.Release();
        bloom_[0].Release();
        bloom_[1].Release();
        out_.Release();
        cpuTex_.Release();
        pal_.Release();
        cb_.Release();
        timer_.Release();
    }

    bool Ready() const override { return shaders_.Ready() && !gpuFailed_; }
    const char* Status() const override
    {
        return gpuFailed_ ? "GPU resource creation failed"
                          : (shaders_.Failed() ? "Shader compile failed" : "Compiling shaders...");
    }

    ID3D11ShaderResourceView* Frame(const Demos::FrameArgs& a) override
    {
        if (!Ready()) return nullptr;
        if (!pal_.srv || palDirty_) {
            if (!Demos::PaletteTexture(c_.dev, c_.ctx, pal_, palette_, reversed_)) { gpuFailed_ = true; return nullptr; }
            for (int i = 0; i < 256; ++i) {
                float rgb[3];
                Demos::PaletteColor(palette_, (reversed_ ? 255 - i : i) / 255.0f, rgb);
                palR_[i] = rgb[0]; palG_[i] = rgb[1]; palB_[i] = rgb[2];
            }
            palDirty_ = false;
        }

        HandleInput(a);

        const float rs = ActiveRes();
        const int w = std::clamp((int)(a.width * rs), 64, 4096);
        const int h = std::clamp((int)(a.height * rs), 64, 4096);

        if (engine_ == kGpu) {
            if (out_.w != w || out_.h != h) {
                if (!CreateGpuTargets(w, h)) { gpuFailed_ = true; return nullptr; }
            }
        } else {
            if (cpuTex_.w != w || cpuTex_.h != h) {
                if (!cpuTex_.Create(c_.dev, w, h, DXGI_FORMAT_R8G8B8A8_UNORM)) { gpuFailed_ = true; return nullptr; }
                cpuRgba_.assign((size_t)w * h, 0xFF000000u);
            }
        }

        ID3D11ShaderResourceView* activeSrv = (engine_ == kGpu) ? out_.srv : cpuTex_.srv;
        if (a.paused && !a.refresh && hasFrame_) return activeSrv;
        if (!a.paused) t_ += a.dt;

        // Safe-area center so the black hole stays centered in the unobscured canvas
        float safeCx = 0.5f, safeCy = 0.5f;
        if (a.width > 0 && a.height > 0 && a.safe.x1 > a.safe.x0 && a.safe.y1 > a.safe.y0) {
            safeCx = 0.5f * (a.safe.x0 + a.safe.x1) / (float)a.width;
            safeCy = 0.5f * (a.safe.y0 + a.safe.y1) / (float)a.height;
        }
        const float aspect = (float)a.width / std::max(1.0f, (float)a.height);

        // Camera basis
        const float yaw = yawDeg_ * (kPi / 180.0f);
        const float pitch = std::clamp(pitchDeg_, -84.0f, 84.0f) * (kPi / 180.0f);
        const float cp = std::cos(pitch), sp = std::sin(pitch);
        const float cy = std::cos(yaw), sy = std::sin(yaw);

        const float camPos[3] = { dist_ * cp * sy, dist_ * sp, dist_ * cp * cy };
        float fwd[3] = { -camPos[0], -camPos[1], -camPos[2] };
        Normalize3(fwd);
        float right[3] = { fwd[1] * 0.0f - fwd[2] * 1.0f, fwd[2] * 0.0f - fwd[0] * 0.0f, fwd[0] * 1.0f - fwd[1] * 0.0f };
        // Cross(fwd, (0,1,0)) = (-fwd.z, 0, fwd.x)
        right[0] = -fwd[2]; right[1] = 0.0f; right[2] = fwd[0];
        if (right[0] * right[0] + right[2] * right[2] < 1e-6f) { right[0] = 1.0f; right[1] = 0.0f; right[2] = 0.0f; }
        Normalize3(right);
        float up[3] = {
            right[1] * fwd[2] - right[2] * fwd[1],
            right[2] * fwd[0] - right[0] * fwd[2],
            right[0] * fwd[1] - right[1] * fwd[0]
        };
        Normalize3(up);

        const float rH = KerrHorizon(spin_);
        const float rCap = rH + 0.03f;
        const float rIsco = KerrIsco(spin_);
        const float rEsc = std::max(50.0f, dist_ * 2.4f);
        const float tanHalf = std::tan(fovDeg_ * 0.5f * (kPi / 180.0f));

        curW_ = w; curH_ = h;
        lastRays_ = (double)w * h;

        if (engine_ == kGpu) {
            GpuParams p{};
            p.res[0] = (float)w; p.res[1] = (float)h;
            p.safeCenter[0] = safeCx; p.safeCenter[1] = safeCy;
            std::memcpy(p.camPos, camPos, 12);
            std::memcpy(p.camRight, right, 12);
            std::memcpy(p.camUp, up, 12);
            std::memcpy(p.camForward, fwd, 12);
            p.tanHalfFov = tanHalf;
            p.aspect = aspect;
            p.spin = spin_;
            p.rHorizon = rH;
            p.rCapture = rCap;
            p.rIsco = rIsco;
            p.rOut = rOut_;
            p.rEscape = rEsc;
            p.maxSteps = (uint32_t)std::clamp(maxSteps_, 48, 192);
            p.time = t_;
            p.orbitSpeed = orbitSpeed_;
            p.discDensity = discDensity_;
            p.turbStrength = turbStrength_;
            p.dopplerStrength = dopplerOn_ ? dopplerStrength_ : 0.0f;
            p.glowStrength = glowStrength_;
            p.starStrength = starStrength_;
            p.exposure = exposure_;
            p.bloomStrength = bloomStrength_;
            p.useBlackbody = blackbody_ ? 1u : 0u;
            p.tonemap = (uint32_t)std::clamp(tonemap_, 0, 2);
            p.shoulder = shoulder_;
            cb_.Update(c_.ctx, p);

            ID3D11SamplerState* lin = Demos::LinearClamp(c_.dev);
            timer_.Begin(c_.ctx);
            Demos::Dispatch(c_.ctx, csTrace_, { { pal_.srv }, { hdr_.uav }, { cb_.buf }, { lin } }, (UINT)w, (UINT)h);
            if (bloomStrength_ > 0.001f) {
                Demos::Dispatch(c_.ctx, csDown_, { { nullptr, hdr_.srv }, { nullptr, bloom_[0].uav }, { cb_.buf }, { lin } }, (UINT)bloom_[0].w, (UINT)bloom_[0].h);
                Demos::Dispatch(c_.ctx, csBlurH_, { { nullptr, bloom_[0].srv }, { nullptr, bloom_[1].uav }, { cb_.buf }, { lin } }, (UINT)bloom_[1].w, (UINT)bloom_[1].h);
                Demos::Dispatch(c_.ctx, csBlurV_, { { nullptr, bloom_[1].srv }, { nullptr, bloom_[0].uav }, { cb_.buf }, { lin } }, (UINT)bloom_[0].w, (UINT)bloom_[0].h);
            } else {
                bloom_[0].Clear(c_.ctx);
            }
            Demos::Dispatch(c_.ctx, csPost_, { { nullptr, hdr_.srv, bloom_[0].srv }, { nullptr, nullptr, out_.uav }, { cb_.buf }, { lin } }, (UINT)w, (UINT)h);
            timer_.End(c_.ctx);
            lastMs_ = timer_.Ms();
            hasFrame_ = true;
            return out_.srv;
        }

        // CPU SIMD / Scalar path
        BlackHoleK::Job job;
        job.outRgba = cpuRgba_.data();
        job.w = w; job.h = h;
        job.tileSize = 16;
        job.tilesX = (w + job.tileSize - 1) / job.tileSize;
        job.tilesY = (h + job.tileSize - 1) / job.tileSize;
        std::memcpy(job.camPos, camPos, 12);
        std::memcpy(job.camRight, right, 12);
        std::memcpy(job.camUp, up, 12);
        std::memcpy(job.camForward, fwd, 12);
        job.safeCx = safeCx; job.safeCy = safeCy;
        job.tanHalfFov = tanHalf;
        job.aspect = aspect;
        job.spin = spin_;
        job.rHorizon = rH;
        job.rCapture = rCap;
        job.rIsco = rIsco;
        job.rOut = rOut_;
        job.rEscape = rEsc;
        job.maxSteps = std::clamp(maxSteps_, 48, 192);
        job.time = t_;
        job.orbitSpeed = orbitSpeed_;
        job.discDensity = discDensity_;
        job.turbStrength = turbStrength_;
        job.dopplerStrength = dopplerOn_ ? dopplerStrength_ : 0.0f;
        job.glowStrength = glowStrength_;
        job.starStrength = starStrength_;
        job.exposure = exposure_;
        job.useBlackbody = blackbody_ ? 1 : 0;
        std::memcpy(job.palR, palR_, sizeof(palR_));
        std::memcpy(job.palG, palG_, sizeof(palG_));
        std::memcpy(job.palB, palB_, sizeof(palB_));

        BlackHoleK::TraceTileFn fn =
            (engine_ == kAvx512 && avail_[kAvx512]) ? &BlackHoleK::TraceTileAvx512 :
            (engine_ == kAvx2   && avail_[kAvx2])   ? &BlackHoleK::TraceTileAvx2   :
                                                      &BlackHoleK::TraceTileScalar;

        const double t0 = NowMs();
        const int totalTiles = job.tilesX * job.tilesY;
        if (c_.pool && !singleThread_ && c_.pool->Threads() > 1) {
            c_.pool->Start(totalTiles, [&](int tile, int) {
                const int ty = tile / job.tilesX;
                const int tx = tile - ty * job.tilesX;
                fn(job, tx, ty);
            });
            c_.pool->Wait();
        } else {
            for (int ty = 0; ty < job.tilesY; ++ty) {
                for (int tx = 0; tx < job.tilesX; ++tx) {
                    fn(job, tx, ty);
                }
            }
        }
        const double t1 = NowMs();
        lastMs_ = lastMs_ > 0.0 ? (lastMs_ * 0.55 + (t1 - t0) * 0.45) : (t1 - t0);

        c_.ctx->UpdateSubresource(cpuTex_.tex, 0, nullptr, cpuRgba_.data(), (UINT)(w * 4), 0);
        hasFrame_ = true;
        return cpuTex_.srv;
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
            Glass::Tip("Choose a relativistic black-hole configuration (Gargantua, M87*, Schwarzschild, Einstein Ring, or Retrograde Spin).");

            Glass::SliderFloat("Spin a/M", &spin_, -0.99f, 0.99f, "%+.2f");
            Glass::Tip("Dimensionless Kerr spin parameter a/M. Positive prograde spin drags spacetime forward and shrinks the ISCO; negative retrograde spin pushes the ISCO outward.");

            Glass::ToggleRow("Doppler beaming", &dopplerOn_, true, "Relativistic frequency & intensity shift: approaching plasma turns brighter and bluer while receding gas dims and redshifts.");

            Glass::SliderFloat("Inclination", &pitchDeg_, -80.0f, 80.0f, "%.0f deg");
            Glass::Tip("Camera elevation angle above the equatorial accretion disc. Low angles reveal dramatic upper and lower Einstein lensing arcs.");

            Glass::SliderFloat("Exposure", &exposure_, 0.3f, 3.0f, "%.2f");
            Glass::Tip("Scene exposure before filmic tonemapping.");

            if (Glass::Button("Reset view", false, full)) Reset();
            Glass::Tip("Restore the current preset's camera orbit, distance, and simulation phase.");
        } else if (pane == Glass::kMain) {
            if (Glass::Section("PRESETS", true)) {
                const float gap = ImGui::GetStyle().ItemSpacing.x;
                const float bw = (full - gap) * 0.5f;
                for (int i = 0; i < kPresetCount; ++i) {
                    if (i % 2) ImGui::SameLine(0, gap);
                    ImGui::PushID(i);
                    if (Glass::Button(kPresets[i].name, preset_ == i, i == kPresetCount - 1 && (kPresetCount % 2) ? full : bw)) {
                        ApplyPreset(i, true);
                    }
                    Glass::Tip(kPresets[i].tip);
                    ImGui::PopID();
                }
            }
            if (Glass::Section("RELATIVITY & DISC", true)) {
                Glass::SliderFloat("Spin a/M", &spin_, -0.99f, 0.99f, "%+.2f");
                Glass::Tip("Kerr spin a/M in [-0.99, +0.99]. Controls frame dragging, asymmetric D-shaped shadow, and the equatorial ISCO radius.");
                Demos::Readout("Horizon / ISCO", "%.2fM / %.2fM", KerrHorizon(spin_), KerrIsco(spin_));
                Glass::Tip("Event horizon radius r_h = M + sqrt(M^2 - a^2) and innermost stable circular orbit r_isco(a).");

                Glass::SliderFloat("Doppler beaming", &dopplerStrength_, 0.0f, 1.5f, "%.2fx", false, dopplerOn_);
                Glass::Tip("Strength of relativistic Doppler beaming (g^3.2) and Kerr gravitational redshift.");

                Glass::SliderFloat("Outer radius", &rOut_, 7.0f, 24.0f, "%.1f M");
                Glass::Tip("Outer edge of the Novikov-Thorne accretion disc in gravitational radii M.");

                Glass::SliderFloat("Disc density", &discDensity_, 0.0f, 1.8f, "%.2f");
                Glass::Tip("Optical thickness of the swirling accretion plasma. Set low for a pure Einstein-ring lensing view.");

                Glass::SliderFloat("MRI filaments", &turbStrength_, 0.0f, 1.5f, "%.2f");
                Glass::Tip("Amplitude of logarithmic spiral magneto-rotational instability (MRI) density waves.");

                Glass::SliderFloat("Orbit speed", &orbitSpeed_, 0.0f, 3.0f, "%.2fx");
                Glass::Tip("Keplerian orbital animation speed of the plasma spirals.");

                if (Glass::More(1)) {
                    Glass::SliderFloat("Camera distance", &dist_, 5.0f, 40.0f, "%.1f M");
                    Glass::Tip("Radial distance of the observer from the singularity in gravitational radii M.");
                }
            }
        } else if (pane == Glass::kLook) {
            if (Glass::Section("COLOUR & TONE", true)) {
                int cm = blackbody_ ? 0 : 1;
                static const char* modes[2] = { "Blackbody", "Palette" };
                if (Glass::Segmented("colmode", &cm, modes, 2, 0, "Physical Planckian blackbody emission (red -> gold -> white -> blue-white) or an artistic colour palette.")) {
                    blackbody_ = (cm == 0);
                }
                if (!blackbody_) {
                    if (Demos::PalettePicker("pal", &palette_, &reversed_, "Select a colour ramp for the accretion disc temperature; click the active swatch again to reverse.")) {
                        palDirty_ = true;
                    }
                }
                static const char* const kToneNames[3] = { "ACES", "AgX", "HDR" };
                Glass::Segmented("tonemap", &tonemap_, kToneNames, 3, 0,
                    "ACES: classic filmic curve. AgX: preserves orange/blue-white Doppler plasma chroma without chalky clipping. HDR: extended highlight shoulder (GPU compute).");
                Glass::SliderFloat("Exposure", &exposure_, 0.3f, 3.0f, "%.2f");
                Glass::Tip("Scene exposure before filmic tonemapping.");
                Glass::SliderFloat("Highlight shoulder", &shoulder_, 0.5f, 2.5f, "%.2fx", false, engine_ == kGpu);
                Glass::Tip("Highlight compression knee / headroom for the photon ring and Doppler-beamed accretion crescent (GPU compute).");

                Glass::SliderFloat("Photon-ring glow", &glowStrength_, 0.0f, 2.0f, "%.2f");
                Glass::Tip("Corona radiance from rays grazing the unstable photon sphere.");

                Glass::SliderFloat("Starfield & nebula", &starStrength_, 0.0f, 3.0f, "%.2f");
                Glass::Tip("Brightness of the gravitationally lensed Milky Way dust band and background stars.");

                if (Glass::More(1)) {
                    Glass::SliderFloat("GPU bloom", &bloomStrength_, 0.0f, 0.7f, "%.2f", false, engine_ == kGpu);
                    Glass::Tip("Soft 1/4-resolution Gaussian bloom around HDR highlights (D3D11 compute path).");
                }
            }
        } else if (pane == Glass::kEngine) {
            if (Glass::Section("COMPUTE ENGINE", true)) {
                DrawEngineSelector(full);
                Demos::Readout("Active", "%s", kEngineLong[engine_]);
                Glass::Tip("Currently executing ray-tracing backend. All four engines integrate the exact same geodesic equations.");
                const int thr = (engine_ == kGpu) ? 0 : ActiveThreads();
                Demos::Readout("CPU threads", "%s", engine_ == kGpu ? "GPU compute" : std::to_string(thr).c_str());
                Glass::Tip("Worker threads executing 16x16 ray tiles in parallel on the CPU.");

                float res = ActiveRes();
                if (Glass::SliderFloat("Resolution scale", &res, 0.25f, 1.0f, "%.2fx")) {
                    hasResOverride_ = false;
                    if (engine_ == kGpu) resGpu_ = res;
                    else resCpu_ = res;
                }
                Glass::Tip("Internal render resolution relative to the window. GPU defaults to 1.00x; CPU engines default to 0.50x for interactive rates.");

                Glass::SliderInt("Max steps", &maxSteps_, 48, 192, "%d");
                Glass::Tip("Maximum adaptive Velocity Verlet geodesic steps per ray. Higher values resolve tighter photon-sphere orbits.");

                if (Glass::More(1)) {
                    Glass::ToggleRow("Single thread (CPU)", &singleThread_, true, "Run CPU Scalar / AVX2 / AVX-512 on one thread to isolate pure SIMD lane speedup without thread-pool overhead.");
                }
            }
        }
    }

    void Settings(Demos::SettingsIO& io) override
    {
        io.Int("preset", preset_);
        io.Int("engine", engine_);
        io.Float("spin", spin_);
        io.Float("pitch", pitchDeg_);
        io.Float("yaw", yawDeg_);
        io.Float("dist", dist_);
        io.Float("rOut", rOut_);
        io.Float("density", discDensity_);
        io.Float("turb", turbStrength_);
        io.Bool("dopplerOn", dopplerOn_);
        io.Float("doppler", dopplerStrength_);
        io.Float("orbit", orbitSpeed_);
        io.Bool("blackbody", blackbody_);
        io.Int("palette", palette_);
        io.Bool("reversed", reversed_);
        io.Float("exposure", exposure_);
        io.Int("tonemap", tonemap_);
        io.Float("shoulder", shoulder_);
        io.Float("glow", glowStrength_);
        io.Float("stars", starStrength_);
        io.Float("bloom", bloomStrength_);
        io.Float("resGpu", resGpu_);
        io.Float("resCpu", resCpu_);
        io.Int("steps", maxSteps_);
        io.Bool("single", singleThread_);
        if (io.Loading()) {
            preset_ = std::clamp(preset_, 0, kPresetCount - 1);
            engine_ = std::clamp(engine_, 0, 3);
            if (!avail_[engine_]) engine_ = kGpu;
            spin_ = std::clamp(spin_, -0.99f, 0.99f);
            pitchDeg_ = std::clamp(pitchDeg_, -84.0f, 84.0f);
            dist_ = std::clamp(dist_, 5.0f, 40.0f);
            rOut_ = std::clamp(rOut_, 7.0f, 24.0f);
            palette_ = std::clamp(palette_, 0, Demos::kPaletteCount - 1);
            tonemap_ = std::clamp(tonemap_, 0, 2);
            shoulder_ = std::clamp(shoulder_, 0.5f, 2.5f);
            resGpu_ = std::clamp(resGpu_, 0.25f, 1.0f);
            resCpu_ = std::clamp(resCpu_, 0.25f, 1.0f);
            maxSteps_ = std::clamp(maxSteps_, 48, 192);
            palDirty_ = true;
        }
    }

    void GetStats(Demos::Stats& s) const override
    {
        const double ms = lastMs_;
        const double mrays = ms > 0.001 ? lastRays_ / (ms * 1e3) : 0.0;
        char b0[48], b1[48], b2[48], b3[48];
        std::snprintf(b0, sizeof b0, "%.2f", ms);
        std::snprintf(b1, sizeof b1, "%.1f", mrays);
        std::snprintf(b2, sizeof b2, "%.2fM / %.2fM", KerrHorizon(spin_), KerrIsco(spin_));
        std::snprintf(b3, sizeof b3, "%dx%d", curW_, curH_);

        s.cards[0] = { "COMPUTE", b0, "ms", "Ray-tracing compute time for the last frame." };
        s.cards[1] = { "RAYS", b1, "Mrays/s", "Curved-spacetime geodesic rays traced per second." };
        s.cards[2] = { "HORIZON / ISCO", b2, "", "Kerr event horizon radius r_h and equatorial ISCO radius r_isco." };
        s.cards[3] = { "RESOLUTION", b3, "", "Current internal render target dimensions." };
        s.history = (float)mrays;

        char cap[96];
        std::snprintf(cap, sizeof cap, "%s  \xC2\xB7  a = %+.2f  \xC2\xB7  %d steps", kPresets[preset_].name, spin_, maxSteps_);
        s.capsule = cap;

        if (engine_ == kGpu) {
            s.subtitle = "Black Hole  \xC2\xB7  D3D11 compute";
        } else {
            const int thr = ActiveThreads();
            s.subtitle = std::string("Black Hole  \xC2\xB7  CPU ") + kEngineShort[engine_] +
                         " (" + std::to_string(thr) + (thr == 1 ? " thread)" : " threads)");
        }
    }

    void Reset() override
    {
        ApplyPreset(preset_, true);
        t_ = 0.0f;
    }

    void Arg(const std::string& kv) override
    {
        size_t start = 0;
        while (start < kv.size()) {
            size_t split = kv.find(',', start);
            while (split != std::string::npos) {
                const size_t nextComma = kv.find(',', split + 1);
                const size_t eq = kv.find('=', split + 1);
                if (eq != std::string::npos && (nextComma == std::string::npos || eq < nextComma)) break;
                split = nextComma;
            }
            ArgOne(split == std::string::npos ? kv.substr(start) : kv.substr(start, split - start));
            if (split == std::string::npos) break;
            start = split + 1;
        }
    }

    void ArgOne(const std::string& kv)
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
        } else if (k == "engine") {
            int e = -1;
            if (lv == "gpu") e = kGpu;
            else if (lv == "scalar") e = kScalar;
            else if (lv == "avx2") e = kAvx2;
            else if (lv == "avx512" || lv == "avx-512") e = kAvx512;
            if (e >= 0 && avail_[e]) engine_ = e;
        } else if (k == "spin") {
            spin_ = std::clamp((float)std::atof(v.c_str()), -0.99f, 0.99f);
        } else if (k == "pitch") {
            pitchDeg_ = std::clamp((float)std::atof(v.c_str()), -84.0f, 84.0f);
        } else if (k == "yaw") {
            yawDeg_ = (float)std::atof(v.c_str());
        } else if (k == "dist") {
            dist_ = std::clamp((float)std::atof(v.c_str()), 5.0f, 40.0f);
        } else if (k == "palette") {
            palette_ = std::clamp(std::atoi(v.c_str()), 0, Demos::kPaletteCount - 1);
            palDirty_ = true;
        } else if (k == "blackbody") {
            blackbody_ = (std::atoi(v.c_str()) != 0);
        } else if (k == "res") {
            resOverride_ = std::clamp((float)std::atof(v.c_str()), 0.25f, 1.0f);
            hasResOverride_ = true;
        } else if (k == "steps") {
            maxSteps_ = std::clamp(std::atoi(v.c_str()), 48, 192);
        } else if (k == "doppler") {
            const float d = (float)std::atof(v.c_str());
            dopplerOn_ = d > 0.0f;
            if (d > 0.0f) dopplerStrength_ = std::clamp(d, 0.0f, 1.5f);
        } else if (k == "exposure") {
            exposure_ = std::clamp((float)std::atof(v.c_str()), 0.3f, 3.0f);
        } else if (k == "tonemap") {
            if (lv == "aces") tonemap_ = 0;
            else if (lv == "agx") tonemap_ = 1;
            else if (lv == "hdr") tonemap_ = 2;
            else tonemap_ = std::clamp(std::atoi(v.c_str()), 0, 2);
        } else if (k == "shoulder") {
            shoulder_ = std::clamp((float)std::atof(v.c_str()), 0.5f, 2.5f);
        }
    }

private:
    static void Normalize3(float v[3])
    {
        const float len = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        if (len > 1e-6f) { v[0] /= len; v[1] /= len; v[2] /= len; }
    }

    float ActiveRes() const
    {
        if (hasResOverride_) return resOverride_;
        return (engine_ == kGpu) ? resGpu_ : resCpu_;
    }

    int ActiveThreads() const
    {
        if (singleThread_ || !c_.pool) return 1;
        return std::max(1, c_.pool->Threads());
    }

    void ApplyPreset(int idx, bool resetView)
    {
        preset_ = std::clamp(idx, 0, kPresetCount - 1);
        const PresetDef& p = kPresets[preset_];
        spin_ = p.spin;
        rOut_ = p.rOut;
        discDensity_ = p.discDensity;
        turbStrength_ = p.turb;
        dopplerOn_ = true;
        dopplerStrength_ = p.doppler;
        glowStrength_ = p.glow;
        starStrength_ = p.stars;
        exposure_ = p.exposure;
        bloomStrength_ = p.bloom;
        blackbody_ = p.blackbody;
        if (resetView) {
            pitchDeg_ = p.pitchDeg;
            yawDeg_ = p.yawDeg;
            dist_ = p.dist;
        }
    }

    void HandleInput(const Demos::FrameArgs& a)
    {
        if (a.input.hover && a.input.down[0]) {
            yawDeg_ -= a.input.du * 220.0f;
            pitchDeg_ = std::clamp(pitchDeg_ + a.input.dv * 160.0f, -84.0f, 84.0f);
        }
        if (a.input.hover && a.input.wheel != 0.0f) {
            dist_ = std::clamp(dist_ * std::pow(0.90f, a.input.wheel), 5.0f, 40.0f);
        }
    }

    bool CreateGpuTargets(int w, int h)
    {
        const int bw = std::max(32, w / 4);
        const int bh = std::max(32, h / 4);
        return hdr_.Create(c_.dev, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT) &&
               bloom_[0].Create(c_.dev, bw, bh, DXGI_FORMAT_R16G16B16A16_FLOAT) &&
               bloom_[1].Create(c_.dev, bw, bh, DXGI_FORMAT_R16G16B16A16_FLOAT) &&
               out_.Create(c_.dev, w, h, DXGI_FORMAT_R8G8B8A8_UNORM);
    }

    void DrawEngineSelector(float fullWidth)
    {
        const float gap = ImGui::GetStyle().ItemSpacing.x;
        const float bw = (fullWidth - gap * 3.0f) * 0.25f;
        const char* tips[4] = {
            "D3D11 Compute Shader (CSTrace + bloom + ACES post): runs at 60+ fps.",
            avail_[kAvx512] ? "CPU AVX-512: 16 rays per ZMM register with __mmask16 active-lane masking and early exit."
                            : "CPU AVX-512: unavailable on this CPU / OS.",
            avail_[kAvx2]   ? "CPU AVX2 + FMA: 8 rays per YMM register with _mm256_blendv_ps and _mm256_movemask_ps early exit."
                            : "CPU AVX2 + FMA: unavailable on this CPU / OS.",
            "CPU Scalar: 1 ray at a time, multi-threaded across 16x16 tiles."
        };
        for (int i = 0; i < 4; ++i) {
            if (i > 0) ImGui::SameLine(0, gap);
            ImGui::PushID(100 + i);
            ImGui::BeginDisabled(!avail_[i]);
            if (Glass::Button(kEngineShort[i], engine_ == i, bw)) {
                engine_ = i;
            }
            ImGui::EndDisabled();
            Glass::Tip(tips[i]);
            ImGui::PopID();
        }
    }

    Demos::Context c_;
    Demos::AsyncShaders shaders_;
    ID3D11ComputeShader *csTrace_ = nullptr, *csDown_ = nullptr, *csBlurH_ = nullptr, *csBlurV_ = nullptr, *csPost_ = nullptr;
    Demos::Tex2D hdr_, bloom_[2], out_, cpuTex_, pal_;
    Demos::ConstBuf<GpuParams> cb_;
    Demos::GpuTimer timer_;

    std::vector<uint32_t> cpuRgba_;
    float palR_[256] = {}, palG_[256] = {}, palB_[256] = {};

    bool avail_[4] = { true, false, false, true };
    bool gpuFailed_ = false;
    bool hasFrame_ = false;
    bool palDirty_ = true;

    int preset_ = 0;
    int engine_ = kGpu;
    int palette_ = 0;
    bool reversed_ = false;
    bool blackbody_ = true;
    bool dopplerOn_ = true;
    bool singleThread_ = false;
    bool hasResOverride_ = false;

    float spin_ = 0.96f;
    float pitchDeg_ = 7.0f;
    float yawDeg_ = 14.0f;
    float dist_ = 16.5f;
    float fovDeg_ = 52.0f;
    float rOut_ = 16.5f;
    float discDensity_ = 1.05f;
    float turbStrength_ = 1.05f;
    float dopplerStrength_ = 1.0f;
    float orbitSpeed_ = 1.0f;
    float glowStrength_ = 0.95f;
    float starStrength_ = 1.0f;
    float exposure_ = 1.15f;
    int tonemap_ = 0;
    float shoulder_ = 1.0f;
    float bloomStrength_ = 0.18f;
    float resGpu_ = 1.0f;
    float resCpu_ = 0.50f;
    float resOverride_ = 1.0f;
    int maxSteps_ = 128;
    float t_ = 0.0f;

    int curW_ = 0, curH_ = 0;
    double lastMs_ = 0.0;
    double lastRays_ = 0.0;
};

} // namespace

REGISTER_DEMO(8, "blackhole", BlackHoleDemo);
