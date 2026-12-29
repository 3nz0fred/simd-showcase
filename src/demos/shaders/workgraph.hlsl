// D3D12.2 Work Graphs (SM 6.8 lib_6_8) GPU-Driven Procedural Fracture & Cascade Lab
// Plus identical Compute Fallback (cs_5_0 / cs_6_6) entry points.

#define PI 3.14159265359
#define FIX 1024.0
#define MAX_CORES 4096u
#define MAX_FRAC_QUEUE 32768u
#define MAX_SPARK_QUEUE 262144u
#define EMIT_MAX_PER_THREAD 6u
#define SPARK_MAX_PER_FRAC 8u

struct CoreState
{
    float4 posStress;   // xyz = 3D pos, w = stress/charge (fractures >= 1.0)
    float4 velPhase;    // xyz = 3D vel, w = random seed/phase
    float4 meta;        // x = cooldown, y = radius/energy, z = clusterId, w = flags
};

// 32 bytes (2 x uint4/float4) — fits Work Graphs Tier 1.0 broadcasting payload budget (<= 192 * 32B)
struct FractureRecord
{
    float4 p0Packed;    // xyz = start 3D pos, w = asfloat(seedAndBurst)
    uint4  dirLenCol;   // x: dir.xy (fp16), y: dir.z|len (fp16), z: col.rg (fp16), w: col.b|energy (fp16)
};

// 16 bytes (uint4) — fits Work Graphs Tier 1.0 thread-node output payload budget
struct SparkRecord
{
    uint4 packed;       // x: pos.xy (fp16), y: pos.z|vel.x (fp16), z: vel.yz (fp16), w: RGB8 + energy/size8
};

struct EmitRecord
{
    uint3 dispatchGrid : SV_DispatchGrid;
    uint  coreCount;
};

cbuffer WgCB : register(b0)
{
    float4 camR0;       // viewProj row 0
    float4 camR1;       // viewProj row 1
    float4 camR2;       // viewProj row 2
    float4 camR3;       // viewProj row 3
    float4 camPos;      // xyz = camera world pos, w = animTime
    float4 impulse;     // xyz = 3D impulse pos, w = impulse strength
    float4 simParams;   // x = dt, y = chaos/drive, z = ampScale, w = exposure
    float4 viewParams;  // x = w, y = h, z = safeShiftX, w = safeShiftY
    uint4  counts;      // x = coreCount, y = preset (0..3), z = frameIdx, w = flags
    float4 audioParams; // x = trailDecay, y = glowStrength, z = audioBoost, w = shardScale
    float4 postParams;  // x = tonemap (0=ACES, 1=AgX, 2=HDR), y = highlightShoulder
};

UAV(RWStructuredBuffer<CoreState>, gCores, 0);
UAV(RWByteAddressBuffer, gHdrAcc, 1);
UAV(RWByteAddressBuffer, gCounters, 2);

#ifndef WORK_GRAPH
SRV(Texture2D<float4>, gPrevTrail, 0);
UAV(RWStructuredBuffer<FractureRecord>, gFracQueue, 3);
UAV(RWStructuredBuffer<SparkRecord>, gSparkQueue, 4);
UAV(RWTexture2D<float4>, gOutTex, 5);
UAV(RWTexture2D<float4>, gNextTrail, 6);
#endif

// ---- Deterministic Hash & Packing Helpers ----

uint pcg(uint v)
{
    uint s = v * 747796405u + 2891336197u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

float rnd(inout uint state)
{
    state = pcg(state);
    return (float)(state >> 8u) * (1.0 / 16777216.0);
}

float3 rndDir(inout uint state)
{
    float z = rnd(state) * 2.0 - 1.0;
    float a = rnd(state) * 6.2831853;
    float r = sqrt(max(0.0, 1.0 - z * z));
    return float3(r * cos(a), z, r * sin(a));
}

float3 rotY(float3 p, float a)
{
    float c = cos(a), s = sin(a);
    return float3(p.x * c + p.z * s, p.y, -p.x * s + p.z * c);
}

uint PackHalf2(float a, float b)
{
    return (f32tof16(a) & 0xFFFFu) | ((f32tof16(b) & 0xFFFFu) << 16u);
}

float2 UnpackHalf2(uint v)
{
    return float2(f16tof32(v & 0xFFFFu), f16tof32((v >> 16u) & 0xFFFFu));
}

// ---- 3D Projection & HDR Atomic Splatting ----

bool ProjectPoint(float3 p, out float2 px, out float depth)
{
    float4 P = float4(p, 1.0);
    float cw = dot(camR3, P);
    depth = cw;
    if (cw < 0.08) { px = float2(-1000.0, -1000.0); return false; }
    float2 ndc = float2(dot(camR0, P), dot(camR1, P)) / cw;
    px = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * viewParams.xy + viewParams.zw;
    return (px.x >= -24.0 && px.y >= -24.0 && px.x <= viewParams.x + 24.0 && px.y <= viewParams.y + 24.0);
}

void SplatPixel(int2 q, float3 col, float weight)
{
    uint w = (uint)viewParams.x;
    uint h = (uint)viewParams.y;
    if (q.x < 0 || q.y < 0 || q.x >= (int)w || q.y >= (int)h) return;
    float3 scaled = clamp(col * (weight * FIX), 0.0, 24576.0);
    uint3 u = (uint3)scaled;
    uint wq = (uint)clamp(weight * FIX, 0.0, 24576.0);
    if (u.x + u.y + u.z + wq == 0u) return;
    uint addr = ((uint)q.y * w + (uint)q.x) * 16u;
    if (u.x > 0u) gHdrAcc.InterlockedAdd(addr + 0u, u.x);
    if (u.y > 0u) gHdrAcc.InterlockedAdd(addr + 4u, u.y);
    if (u.z > 0u) gHdrAcc.InterlockedAdd(addr + 8u, u.z);
    if (wq  > 0u) gHdrAcc.InterlockedAdd(addr + 12u, wq);
}

void SplatBilinear(float2 px, float3 col, float intensity)
{
    float2 p = px - 0.5;
    int2 b = int2(floor(p));
    float2 f = frac(p);
    float w00 = (1.0 - f.x) * (1.0 - f.y);
    float w10 = f.x * (1.0 - f.y);
    float w01 = (1.0 - f.x) * f.y;
    float w11 = f.x * f.y;
    SplatPixel(b,              col, intensity * w00);
    SplatPixel(b + int2(1, 0), col, intensity * w10);
    SplatPixel(b + int2(0, 1), col, intensity * w01);
    SplatPixel(b + int2(1, 1), col, intensity * w11);
}

void SplatGaussian3x3(float2 px, float3 col, float sigma, float intensity)
{
    int2 base = int2(floor(px));
    float inv2s = 0.5 / max(0.18, sigma * sigma);
    [unroll] for (int dy = -1; dy <= 1; ++dy) {
        [unroll] for (int dx = -1; dx <= 1; ++dx) {
            int2 q = base + int2(dx, dy);
            float2 d = (float2(q) + 0.5) - px;
            float w = exp(-dot(d, d) * inv2s) * intensity;
            SplatPixel(q, col, w);
        }
    }
}

void DrawSegment3D(float3 a, float3 b, float3 colA, float3 colB, float intensity)
{
    float2 pA, pB;
    float dA, dB;
    bool vA = ProjectPoint(a, pA, dA);
    bool vB = ProjectPoint(b, pB, dB);
    if (!vA && !vB) return;
    if (dA < 0.08 || dB < 0.08) return;
    float lenPx = length(pB - pA);
    int steps = clamp((int)ceil(lenPx * 1.1), 1, 72);
    float invSteps = 1.0 / (float)steps;
    float bright = intensity * 0.42 * (1.0 / (1.0 + 0.05 * min(dA, dB)));
    [loop] for (int s = 0; s <= steps; ++s) {
        float t = (float)s * invSteps;
        float2 p = lerp(pA, pB, t);
        float3 c = lerp(colA, colB, t);
        SplatBilinear(p, c, bright);
    }
}

// ---- Preset Palette & Core Setup ----

float3 PresetColor(uint preset, float t, float energy)
{
    t = saturate(t);
    if (preset == 0u) {
        float3 a = float3(0.10, 0.78, 1.00);
        float3 b = float3(0.28, 0.42, 1.00);
        float3 c = float3(0.86, 0.98, 1.00);
        return lerp(lerp(a, b, t), c, saturate(energy * 0.35));
    } else if (preset == 1u) {
        float3 a = float3(1.00, 0.28, 0.06);
        float3 b = float3(1.00, 0.78, 0.16);
        float3 c = float3(1.00, 0.38, 0.88);
        return lerp(lerp(a, b, t), c, saturate(energy * 0.32));
    } else if (preset == 2u) {
        float3 a = float3(1.00, 0.84, 0.36);
        float3 b = float3(1.00, 0.22, 0.48);
        float3 c = float3(0.38, 0.30, 1.00);
        return lerp(lerp(a, b, t), c, t * t);
    } else {
        float3 a = float3(0.56, 0.20, 1.00);
        float3 b = float3(0.16, 0.84, 1.00);
        float3 c = float3(0.94, 0.98, 1.00);
        return lerp(lerp(a, b, t), c, saturate(energy * 0.42));
    }
}

CoreState MakeInitialCore(uint idx, uint total, uint preset)
{
    uint rng = pcg(idx * 1973u + preset * 7919u + 911u);
    // Low-discrepancy stratified u so any prefix [0..coreCount) uniformly covers the entire 3D volume
    float u = frac((float)idx * 0.61803398875 + 0.5 / (float)max(1u, total));
    float goldenAngle = 2.39996323 * (float)idx;
    CoreState cs;

    if (preset == 0u) {
        uint shell = idx % 3u;
        float rad = (shell == 0u) ? 0.90 : ((shell == 1u) ? 1.55 : 2.15);
        float y = 1.0 - 2.0 * u;
        float r = sqrt(max(0.0, 1.0 - y * y));
        float3 p = float3(cos(goldenAngle) * r, y, sin(goldenAngle) * r);
        p = normalize(p + 0.22 * sign(p) * abs(p * p)) * rad;
        cs.posStress = float4(p, rnd(rng) * 0.95);
        cs.velPhase  = float4(0, 0, 0, asfloat(rng));
        cs.meta      = float4(0.0, rad, (float)shell, 1.0);
    } else if (preset == 1u) {
        float phi = goldenAngle;
        float theta = rnd(rng) * 6.2831853;
        float majorR = 1.45 + 0.42 * sin(u * 12.566);
        float minorR = 0.62 * sqrt(rnd(rng));
        float3 p = float3(
            (majorR + minorR * cos(theta)) * cos(phi),
            minorR * sin(theta) * 1.25 + (rnd(rng) - 0.5) * 0.35,
            (majorR + minorR * cos(theta)) * sin(phi));
        cs.posStress = float4(p, rnd(rng) * 0.95);
        cs.velPhase  = float4(rndDir(rng) * 0.08, asfloat(rng));
        cs.meta      = float4(0.0, 1.0, (float)(idx & 7u), 1.0);
    } else if (preset == 2u) {
        bool isJet = (idx % 7u) == 0u;
        float3 p;
        if (isJet) {
            float sgn = (idx & 1u) ? 1.0 : -1.0;
            float h = 0.32 + pow(rnd(rng), 1.1) * 2.35;
            float jr = 0.12 + h * 0.10;
            float a = rnd(rng) * 6.2831853;
            p = float3(cos(a) * jr, sgn * h, sin(a) * jr);
        } else {
            float rad = 0.35 + pow(u, 0.72) * 2.40;
            float arm = goldenAngle * 0.35 + rad * 1.6 + (float)(idx % 3u) * 2.0944;
            float thick = (rnd(rng) - 0.5) * (0.32 / (0.4 + rad * 0.4));
            p = float3(cos(arm) * rad, thick, sin(arm) * rad);
        }
        cs.posStress = float4(p, rnd(rng) * 0.98);
        cs.velPhase  = float4(normalize(cross(float3(0, 1, 0), p + float3(0.001, 0, 0))) * 0.6, asfloat(rng));
        cs.meta      = float4(0.0, isJet ? 2.0 : 1.0, (float)(idx % 5u), 1.0);
    } else {
        float tier = rnd(rng);
        float3 p;
        if (tier < 0.35) {
            float a = goldenAngle;
            float rad = 1.6 + rnd(rng) * 1.0;
            p = float3(cos(a) * rad, 1.40 + (rnd(rng) - 0.5) * 0.50, sin(a) * rad);
        } else if (tier < 0.70) {
            float a = goldenAngle;
            float rad = 0.35 + rnd(rng) * 1.75;
            p = float3(cos(a) * rad, -0.25 + (rnd(rng) - 0.5) * 1.15, sin(a) * rad);
        } else {
            float a = goldenAngle;
            float rad = 0.22 + rnd(rng) * 0.65;
            p = float3(cos(a) * rad, -1.50 + rnd(rng) * 0.45, sin(a) * rad);
        }
        cs.posStress = float4(p, rnd(rng) * 0.98);
        cs.velPhase  = float4(0, 0, 0, asfloat(rng));
        cs.meta      = float4(0.0, tier, (float)(idx & 3u), 1.0);
    }
    return cs;
}

// ---- Shared Node Simulation Logic ----

void EvalCoreEmit(uint i, uint coreCount, out uint emitCount, out FractureRecord outRecs[EMIT_MAX_PER_THREAD])
{
    emitCount = 0u;
    [unroll] for (uint z = 0u; z < EMIT_MAX_PER_THREAD; ++z) {
        outRecs[z].p0Packed  = float4(0, 0, 0, 0);
        outRecs[z].dirLenCol = uint4(0, 0, 0, 0);
    }
    if (i >= coreCount) return;

    uint preset  = counts.y;
    uint frame   = counts.z;
    float t      = camPos.w;
    float dt     = simParams.x;
    float drive  = simParams.y;
    float amp    = simParams.z;
    float shardS = audioParams.w;

    CoreState cs = gCores[i];
    uint rng = pcg(asuint(cs.velPhase.w) ^ (frame * 1664525u + i * 1013904223u));
    float3 p = cs.posStress.xyz;
    float stress = cs.posStress.w;
    float cooldown = cs.meta.x;

    if (dt > 0.0) {
        if (preset == 0u) {
            p = rotY(p, dt * 0.24);
            float pulse = 1.0 + 0.015 * sin(t * 2.4 + cs.meta.y * 2.0) * dt;
            p *= pulse;
        } else if (preset == 1u) {
            p = rotY(p, dt * 0.18);
            p += cs.velPhase.xyz * dt;
            float r = length(p);
            if (r > 2.6) p *= (2.6 / r);
        } else if (preset == 2u) {
            float r = max(0.25, length(p.xz));
            float omega = dt * (0.85 / (0.35 + r * 0.6));
            p = rotY(p, omega);
        } else {
            p = rotY(p, dt * 0.14);
        }

        cooldown = max(0.0, cooldown - dt);

        float wave = 0.0;
        if (preset == 0u) {
            float plane = sin(p.x * 1.4 + p.y * 1.1 - t * 2.4);
            wave = smoothstep(0.50, 1.0, plane) * 2.4;
        } else if (preset == 1u) {
            float ang = atan2(p.z, p.x) - t * 2.8;
            wave = pow(0.5 + 0.5 * cos(ang * 2.0), 4.0) * 2.8;
        } else if (preset == 2u) {
            float r = length(p);
            wave = 0.9 + 1.8 * smoothstep(0.3, 1.0, sin(r * 3.2 - t * 4.0));
        } else {
            wave = pow(0.5 + 0.5 * sin(t * 4.8 + p.x * 1.7 + p.z * 1.3), 3.0) * 3.0;
        }

        float impBoost = 0.0;
        if (impulse.w > 0.01) {
            float d = length(p - impulse.xyz);
            impBoost = impulse.w * exp(-d * d * 0.65);
        }

        stress += dt * (0.65 + drive * (1.05 + wave) + audioParams.z * 1.8) + impBoost;

        cs.posStress = float4(p, stress);
        cs.meta.x = cooldown;
    }

    bool triggered = (stress >= 1.0) && (cooldown <= 0.001);
    float energy = triggered ? (1.35 + min(stress - 1.0, 2.0) * 0.9) : (0.35 + 0.50 * saturate(stress));

    if (triggered) {
        float baseN = (preset == 2u) ? 4.8 : ((preset == 1u) ? 4.4 : 4.2);
        uint n = (uint)clamp((int)round((baseN + rnd(rng) * 2.0) * amp), 1, (int)EMIT_MAX_PER_THREAD);
        emitCount = n;
        if (dt > 0.0) {
            cs.posStress.w = rnd(rng) * 0.35;
            cs.meta.x = (preset == 2u) ? 0.04 : 0.09;
        }
    } else {
        float prob = saturate(((preset == 2u || preset == 3u) ? 0.62 : 0.52) * amp);
        if (rnd(rng) < prob) {
            emitCount = (stress > 0.65 && amp > 0.95) ? 2u : 1u;
        }
    }

    if (dt > 0.0) {
        cs.velPhase.w = asfloat(rng);
        gCores[i] = cs;
    }

    float2 px; float depth;
    if (ProjectPoint(p, px, depth)) {
        float3 col = PresetColor(preset, frac(cs.meta.z * 0.27 + stress * 0.35), energy);
        float coreBright = (triggered ? 2.6 : 0.65) * (1.0 / (1.0 + 0.06 * depth));
        SplatGaussian3x3(px, col, triggered ? 1.15 : 0.78, coreBright);
    }

    [loop] for (uint k = 0u; k < emitCount; ++k) {
        FractureRecord fr;
        float3 dir;
        float len;
        if (preset == 0u) {
            float3 tang = normalize(cross(p + float3(0.01, 0.02, 0.0), rndDir(rng)) + float3(0.001, 0.001, 0.001));
            dir = normalize(lerp(tang, normalize(p + 1e-4), 0.25 + 0.35 * rnd(rng)));
            len = (0.30 + 0.45 * rnd(rng)) * shardS * (triggered ? 1.35 : 0.85);
        } else if (preset == 1u) {
            float3 tang = rndDir(rng);
            dir = normalize(lerp(tang, -normalize(p + 1e-4), 0.22));
            len = (0.38 + 0.58 * rnd(rng)) * shardS * (triggered ? 1.35 : 0.80);
        } else if (preset == 2u) {
            float3 rad = normalize(p + float3(0.001, 0.0, 0.001));
            float3 swirl = normalize(cross(float3(0, 1, 0), rad) + float3(0.001, 0, 0));
            dir = normalize(rad * 0.68 + swirl * 0.55 + rndDir(rng) * 0.25);
            len = (0.42 + 0.68 * rnd(rng)) * shardS * (triggered ? 1.40 : 0.90);
        } else {
            float3 target = float3(0.0, -0.45, 0.0) + rndDir(rng) * 0.85;
            dir = normalize(lerp(normalize(target - p), rndDir(rng), 0.42));
            len = (0.50 + 0.78 * rnd(rng)) * shardS * (triggered ? 1.45 : 0.90);
        }
        uint seed = pcg(rng ^ (k * 2654435761u + i));
        uint packed = (seed & 0xFFFFFF00u) | (triggered ? 1u : 0u);
        float3 col = PresetColor(preset, rnd(rng), energy);
        fr.p0Packed = float4(p, asfloat(packed));
        fr.dirLenCol = uint4(
            PackHalf2(dir.x, dir.y),
            PackHalf2(dir.z, len),
            PackHalf2(col.r, col.g),
            PackHalf2(col.b, energy)
        );
        outRecs[k] = fr;
    }

    gCounters.InterlockedAdd(0u, 1u);
}

void EvalFracture(FractureRecord rec, out uint sparkCount, out SparkRecord outSparks[SPARK_MAX_PER_FRAC])
{
    uint packed = asuint(rec.p0Packed.w);
    uint rng = pcg(packed ^ counts.z * 747796405u);
    bool isBurst = (packed & 1u) != 0u;
    uint preset = counts.y;
    float amp = simParams.z;

    float3 p0 = rec.p0Packed.xyz;
    float2 dxy = UnpackHalf2(rec.dirLenCol.x);
    float2 dzl = UnpackHalf2(rec.dirLenCol.y);
    float2 crg = UnpackHalf2(rec.dirLenCol.z);
    float2 cbe = UnpackHalf2(rec.dirLenCol.w);
    float3 dir = normalize(float3(dxy.x, dxy.y, dzl.x) + float3(1e-5, 0, 0));
    float  len = dzl.y;
    float3 col = float3(crg.x, crg.y, cbe.x);
    float  energy = cbe.y;

    float3 perp1 = normalize(cross(dir, abs(dir.y) < 0.9 ? float3(0, 1, 0) : float3(1, 0, 0)));
    float3 perp2 = cross(dir, perp1);
    float3 tipPos = p0 + dir * len;

    if (preset == 0u) {
        float w = len * (0.28 + 0.14 * rnd(rng));
        float a0 = rnd(rng) * 6.2831853;
        float3 v1 = p0 + dir * (len * 0.38) + (perp1 * cos(a0) + perp2 * sin(a0)) * w;
        float3 v2 = p0 + dir * (len * 0.52) + (perp1 * cos(a0 + 2.1) + perp2 * sin(a0 + 2.1)) * w;
        float3 cEdge = col * 1.15;
        float3 cCore = lerp(col, float3(1.0, 1.0, 1.0), 0.55);
        DrawSegment3D(p0, tipPos, cCore, cEdge, energy * 0.65);
        DrawSegment3D(p0, v1, col, cEdge, energy * 0.45);
        DrawSegment3D(v1, tipPos, cEdge, col * 0.8, energy * 0.45);
        DrawSegment3D(v1, v2, col * 0.9, cCore, energy * 0.40);
    } else if (preset == 3u) {
        float3 m1 = p0 + dir * (len * 0.34) + (perp1 * (rnd(rng) - 0.5) + perp2 * (rnd(rng) - 0.5)) * (len * 0.30);
        float3 m2 = p0 + dir * (len * 0.68) + (perp1 * (rnd(rng) - 0.5) + perp2 * (rnd(rng) - 0.5)) * (len * 0.34);
        float3 fork = m1 + normalize(dir + perp1 * (rnd(rng) - 0.5) * 1.6) * (len * 0.55);
        float3 cHot = lerp(col, float3(0.95, 0.98, 1.0), 0.65);
        DrawSegment3D(p0, m1, cHot, col, energy * 0.68);
        DrawSegment3D(m1, m2, col, cHot, energy * 0.64);
        DrawSegment3D(m2, tipPos, cHot, col * 0.7, energy * 0.56);
        DrawSegment3D(m1, fork, col, col * 0.45, energy * 0.40);
    } else {
        float3 mid = p0 + dir * (len * 0.5) + (perp1 * (rnd(rng) - 0.5) + perp2 * (rnd(rng) - 0.5)) * (len * 0.28);
        float3 branch = mid + normalize(dir * 0.6 + perp2 * (rnd(rng) - 0.5) * 1.4) * (len * 0.48);
        float3 cHot = lerp(col, float3(1.0, 0.96, 0.85), 0.45);
        DrawSegment3D(p0, mid, cHot, col, energy * 0.60);
        DrawSegment3D(mid, tipPos, col, col * 0.6, energy * 0.52);
        DrawSegment3D(mid, branch, col * 0.9, col * 0.35, energy * 0.36);
    }

    float baseSparks = isBurst ? 5.6 : 2.6;
    sparkCount = (uint)clamp((int)round((baseSparks + rnd(rng) * 2.4) * amp), 1, (int)SPARK_MAX_PER_FRAC);

    [unroll] for (uint s = 0u; s < SPARK_MAX_PER_FRAC; ++s) {
        outSparks[s].packed = uint4(0u, 0u, 0u, 0u);
    }

    [loop] for (uint k = 0u; k < sparkCount; ++k) {
        float tPos = rnd(rng);
        float3 spPos = lerp(p0, tipPos, tPos) + rndDir(rng) * (len * 0.14);
        float3 spVel = normalize(dir + rndDir(rng) * 0.95) * (0.25 + 0.65 * rnd(rng));
        float3 spCol = saturate(lerp(col, PresetColor(preset, rnd(rng), energy), 0.5));
        float  spEn  = clamp(energy * (isBurst ? 0.85 : 0.45), 0.05, 3.1);
        uint   spSzQ = isBurst ? (uint)clamp((int)(rnd(rng) * 3.99), 1, 3) : 0u;
        uint   enQ   = (uint)clamp((int)(spEn * 20.0), 1, 63);
        uint3  c8    = (uint3)clamp(spCol * 255.0, 0.0, 255.0);
        uint   metaW = (c8.r & 0xFFu) | ((c8.g & 0xFFu) << 8u) | ((c8.b & 0xFFu) << 16u) | (((enQ | (spSzQ << 6u)) & 0xFFu) << 24u);

        SparkRecord sr;
        sr.packed = uint4(
            PackHalf2(spPos.x, spPos.y),
            PackHalf2(spPos.z, spVel.x),
            PackHalf2(spVel.y, spVel.z),
            metaW
        );
        outSparks[k] = sr;
    }

    gCounters.InterlockedAdd(4u, 1u);
}

void EvalSpark(SparkRecord sr)
{
    uint4 pk = sr.packed;
    uint rng = pcg(pk.x ^ pk.y ^ pk.z ^ pk.w);
    float2 pxy = UnpackHalf2(pk.x);
    float2 pzv = UnpackHalf2(pk.y);
    float2 vyz = UnpackHalf2(pk.z);
    float3 p0 = float3(pxy.x, pxy.y, pzv.x);
    float3 v  = float3(pzv.y, vyz.x, vyz.y);

    uint mw = pk.w;
    float3 col = float3((float)(mw & 0xFFu), (float)((mw >> 8u) & 0xFFu), (float)((mw >> 16u) & 0xFFu)) * (1.0 / 255.0);
    uint es = (mw >> 24u) & 0xFFu;
    float en = (float)(es & 63u) * 0.05;
    float sz = 0.55 + (float)((es >> 6u) & 3u) * 0.28;

    float3 p1 = p0 + v * (0.06 + 0.08 * rnd(rng));
    float2 px0, px1;
    float d0, d1;
    if (ProjectPoint(p0, px0, d0)) {
        float atten = 1.0 / (1.0 + 0.05 * d0);
        SplatGaussian3x3(px0, col, sz, en * atten * 0.48);
        if (ProjectPoint(p1, px1, d1)) {
            SplatBilinear(lerp(px0, px1, 0.5), col, en * atten * 0.40);
        }
    }
    gCounters.InterlockedAdd(8u, 1u);
}

// ================================================================================================
// Work Graphs (SM 6.8 lib_6_8) Nodes
// ================================================================================================
#ifdef WORK_GRAPH

[Shader("node")]
[NodeIsProgramEntry]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(256, 1, 1)]
[numthreads(32, 1, 1)]
void NodeEmit(
    DispatchNodeInputRecord<EmitRecord> inputData,
    uint3 dtid : SV_DispatchThreadID,
    [MaxRecords(192)] [NodeID("NodeFracture")] NodeOutput<FractureRecord> outFracture)
{
    uint coreCount = min(inputData.Get().coreCount, MAX_CORES);
    uint emitCount = 0u;
    FractureRecord recs[EMIT_MAX_PER_THREAD];
    EvalCoreEmit(dtid.x, coreCount, emitCount, recs);

    ThreadNodeOutputRecords<FractureRecord> outRecs = outFracture.GetThreadNodeOutputRecords(emitCount);
    [loop] for (uint k = 0u; k < emitCount; ++k) {
        outRecs[k] = recs[k];
    }
    outRecs.OutputComplete();
}

[Shader("node")]
[NodeLaunch("thread")]
void NodeFracture(
    ThreadNodeInputRecord<FractureRecord> inputData,
    [MaxRecords(8)] [NodeID("NodeSpark")] NodeOutput<SparkRecord> outSpark)
{
    uint sparkCount = 0u;
    SparkRecord sparks[SPARK_MAX_PER_FRAC];
    EvalFracture(inputData.Get(), sparkCount, sparks);

    ThreadNodeOutputRecords<SparkRecord> outRecs = outSpark.GetThreadNodeOutputRecords(sparkCount);
    [loop] for (uint k = 0u; k < sparkCount; ++k) {
        outRecs[k] = sparks[k];
    }
    outRecs.OutputComplete();
}

[Shader("node")]
[NodeLaunch("thread")]
void NodeSpark(ThreadNodeInputRecord<SparkRecord> inputData)
{
    EvalSpark(inputData.Get());
}

#else
// ================================================================================================
// Standard Compute Entry Points (cs_5_0 D3D11 Fallback & cs_6_6 D3D12 Fallback + CSInitCores / CSResolve)
// ================================================================================================

[numthreads(64, 1, 1)]
void CSInitCores(uint3 id : SV_DispatchThreadID)
{
    uint coreCount = min(counts.x, MAX_CORES);
    if (id.x >= coreCount) return;
    gCores[id.x] = MakeInitialCore(id.x, coreCount, counts.y);
}

[numthreads(32, 1, 1)]
void CSEmitFallback(uint3 id : SV_DispatchThreadID)
{
    uint coreCount = min(counts.x, MAX_CORES);
    if (id.x >= coreCount) return;
    uint emitCount = 0u;
    FractureRecord recs[EMIT_MAX_PER_THREAD];
    EvalCoreEmit(id.x, coreCount, emitCount, recs);
    if (emitCount > 0u) {
        uint baseSlot = 0u;
        gCounters.InterlockedAdd(16u, emitCount, baseSlot);
        [loop] for (uint k = 0u; k < emitCount; ++k) {
            uint dst = baseSlot + k;
            if (dst < MAX_FRAC_QUEUE) gFracQueue[dst] = recs[k];
        }
    }
}

[numthreads(64, 1, 1)]
void CSFractureFallback(uint3 id : SV_DispatchThreadID)
{
    uint fracCount = min(gCounters.Load(16u), MAX_FRAC_QUEUE);
    if (id.x >= fracCount) return;
    uint sparkCount = 0u;
    SparkRecord sparks[SPARK_MAX_PER_FRAC];
    EvalFracture(gFracQueue[id.x], sparkCount, sparks);
    if (sparkCount > 0u) {
        uint baseSlot = 0u;
        gCounters.InterlockedAdd(20u, sparkCount, baseSlot);
        [loop] for (uint k = 0u; k < sparkCount; ++k) {
            uint dst = baseSlot + k;
            if (dst < MAX_SPARK_QUEUE) gSparkQueue[dst] = sparks[k];
        }
    }
}

[numthreads(64, 1, 1)]
void CSSparkFallback(uint3 id : SV_DispatchThreadID)
{
    uint sparkCount = min(gCounters.Load(20u), MAX_SPARK_QUEUE);
    if (id.x >= sparkCount) return;
    EvalSpark(gSparkQueue[id.x]);
}

float3 AcesTonemap(float3 x, float shoulder)
{
    x = max(x, 0.0);
    float3 hi = max(x - 0.5, 0.0);
    float3 xAdj = min(x, 0.5) + hi / max(shoulder, 0.25);
    return saturate((xAdj * (2.51 * xAdj + 0.03)) / (xAdj * (2.43 * xAdj + 0.59) + 0.14));
}

float3 AgxContrast(float3 x)
{
    float3 x2 = x * x;
    float3 x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

float3 AgxTonemap(float3 v, float shoulder)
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
    const float hiSpan = 6.5 * max(shoulder, 0.25);

    v = mul(agxMat, max(v, 0.0));
    float3 ev = log2(max(v, 1e-10));
    float3 tLo = (ev - minEv) / 16.5;
    float3 tHi = tMid + (1.0 - tMid) * (ev - midEv) / hiSpan;
    float3 t = saturate(lerp(tLo, tHi, step(midEv, ev)));
    t = AgxContrast(t);
    v = saturate(mul(agxMatInv, t));
    return pow(v, 2.2);
}

float3 HdrShoulderTonemap(float3 x, float shoulder)
{
    x = max(x, 0.0);
    float knee = 0.35;
    float w = max(3.5 * shoulder, 1.25);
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
void CSResolve(uint3 id : SV_DispatchThreadID)
{
    uint w = (uint)viewParams.x;
    uint h = (uint)viewParams.y;
    if (id.x >= w || id.y >= h) return;

    uint addr = (id.y * w + id.x) * 16u;
    uint4 q = gHdrAcc.Load4(addr);
    gHdrAcc.Store4(addr, uint4(0u, 0u, 0u, 0u));

    float3 hdr = float3(q.xyz) / FIX;

    int2 xy = int2(id.xy);
    int2 mx = int2((int)w - 1, (int)h - 1);
    float3 pC = gPrevTrail.Load(int3(xy, 0)).rgb;
    float3 pL = gPrevTrail.Load(int3(clamp(xy + int2(-2, 0), int2(0, 0), mx), 0)).rgb;
    float3 pR = gPrevTrail.Load(int3(clamp(xy + int2( 2, 0), int2(0, 0), mx), 0)).rgb;
    float3 pU = gPrevTrail.Load(int3(clamp(xy + int2(0, -2), int2(0, 0), mx), 0)).rgb;
    float3 pD = gPrevTrail.Load(int3(clamp(xy + int2(0,  2), int2(0, 0), mx), 0)).rgb;
    float3 trailBlur = pC * 0.44 + (pL + pR + pU + pD) * 0.14;

    float decay = audioParams.x;
    float3 accum = hdr + trailBlur * decay;
    gNextTrail[id.xy] = float4(min(accum, float3(24.0, 24.0, 24.0)), 1.0);

    float3 glow = trailBlur * audioParams.y;
    float3 totalHdr = (hdr * 0.75 + accum * 0.45 + glow * 0.55) * exp2(simParams.w);
    int tm = (int)(postParams.x + 0.5);
    float shoulder = max(postParams.y, 0.25);
    // Preserve hue saturation in high-density overlapping regions
    float lum = dot(totalHdr, float3(0.2126, 0.7152, 0.0722));
    totalHdr /= (1.0 + (tm == 0 ? 0.35 : 0.28) * lum);

    float2 centerPx = viewParams.xy * 0.5 + viewParams.zw;
    float2 d = (float2(id.xy) + 0.5 - centerPx) / max(1.0, min(viewParams.x, viewParams.y));
    float rr = length(d);
    float3 bgTop, bgBot, bgGlow;
    uint preset = counts.y;
    if (preset == 0u) {
        bgTop = float3(0.012, 0.022, 0.048); bgBot = float3(0.005, 0.010, 0.022); bgGlow = float3(0.02, 0.08, 0.16);
    } else if (preset == 1u) {
        bgTop = float3(0.032, 0.012, 0.018); bgBot = float3(0.010, 0.006, 0.010); bgGlow = float3(0.14, 0.04, 0.02);
    } else if (preset == 2u) {
        bgTop = float3(0.020, 0.012, 0.045); bgBot = float3(0.006, 0.005, 0.016); bgGlow = float3(0.10, 0.04, 0.15);
    } else {
        bgTop = float3(0.014, 0.014, 0.038); bgBot = float3(0.004, 0.006, 0.016); bgGlow = float3(0.06, 0.05, 0.16);
    }
    float vGrad = (float)id.y / max(1.0, viewParams.y);
    float3 bg = lerp(bgTop, bgBot, vGrad) + bgGlow * exp(-rr * rr * 2.8) * 0.45;

    float3 hdrIn = bg + totalHdr;
    float3 col;
    if (tm == 1)      col = AgxTonemap(hdrIn, shoulder);
    else if (tm == 2) col = HdrShoulderTonemap(hdrIn, shoulder);
    else              col = AcesTonemap(hdrIn, shoulder);
    col = pow(max(col, 0.0), 1.0 / 2.2);
    float vig = lerp(1.0, 1.0 - 0.32 * smoothstep(0.35, 1.15, rr), 0.75);
    col *= vig;
    float dither = frac(sin(dot(float2(id.xy), float2(12.9898, 78.233))) * 43758.5453);
    col += (dither - 0.5) / 255.0;
    gOutTex[id.xy] = float4(saturate(col), 1.0);
}
#endif
