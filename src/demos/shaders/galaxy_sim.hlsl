cbuffer SimCB : register(b0) {
    uint N; uint M; float dt; float eps2;
    uint quant; uint nCores; uint p0; uint p1;
    uint4 cores; float4 haloV2; float4 haloRc2; float4 haloRt2;
};
UAV(RWStructuredBuffer<float4>, pos, 0);
UAV(RWStructuredBuffer<float4>, vel, 1);
UAV(RWStructuredBuffer<float4>, acc, 2);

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

#ifndef WAVE
groupshared float4 sh[256];
#endif
void Pull(float4 q, float3 pi, inout float3 a)
{
#ifdef REAL16
    // Pair maths in 16-bit: the offset is formed in FP32 (positions need it), then distance and direction are
    // FP16. mass / r^2 stays FP32: it underflows binary16 for distant light bodies.
    float16_t3 d = float16_t3(q.xyz - pi);
    float16_t ri = rsqrt(dot(d, d) + (float16_t)eps2);
    float r = ri;
    a += float3(d * ri) * (q.w * r * r);
#else
    float3 d = q.xyz - pi;
    float r2 = dot(d, d) + eps2;
    float ri = rsqrt(r2);
    a += d * (q.w * ri * ri * ri);
#endif
}

[numthreads(256, 1, 1)]
void CSAcc(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)   // a(x) from all massive bodies, then the closing half kick
{
    uint i = gid.x * 256 + gi;
    bool live = i < N;
    float3 pi = live ? pos[i].xyz : float3(0, 0, 0);
    float3 a = float3(0, 0, 0);
#ifdef WAVE
    // No groupshared tile and no barriers: each lane loads one body and the whole wave reads it.
    const uint lanes = WaveGetLaneCount(), lane = WaveGetLaneIndex();
    [loop] for (uint t = 0; t < M; t += lanes) {
        const float4 mine = pos[t + lane];
        [loop] for (uint j = 0; j < lanes; j += 4) {
            Pull(WaveReadLaneAt(mine, j), pi, a); Pull(WaveReadLaneAt(mine, j + 1), pi, a);
            Pull(WaveReadLaneAt(mine, j + 2), pi, a); Pull(WaveReadLaneAt(mine, j + 3), pi, a);
        }
    }
#else
    [loop] for (uint t = 0; t < M; t += 256) {
        sh[gi] = pos[t + gi];
        GroupMemoryBarrierWithGroupSync();
        [loop] for (uint j = 0; j < 256; j += 8) {
            Pull(sh[j], pi, a); Pull(sh[j + 1], pi, a); Pull(sh[j + 2], pi, a); Pull(sh[j + 3], pi, a);
            Pull(sh[j + 4], pi, a); Pull(sh[j + 5], pi, a); Pull(sh[j + 6], pi, a); Pull(sh[j + 7], pi, a);
        }
        GroupMemoryBarrierWithGroupSync();
    }
#endif
    // Logarithmic dark-matter halo centred on each galaxy's core body: a = -v0^2 d / (d^2 + rc^2) out to the
    // truncation radius rt, and beyond it the pull of the mass inside rt (falls off as 1 / d^2).
    [loop] for (uint g = 0; g < nCores; ++g) {
        float3 d = pos[cores[g]].xyz - pi;
        float r2 = dot(d, d), k = min(1.0, haloRt2[g] / max(r2, 1e-12));
        a += d * (haloV2[g] / (min(r2, haloRt2[g]) + haloRc2[g]) * k * sqrt(k));
    }
    if (live) {
        float4 v = vel[i];
        v.xyz += 0.5 * dt * a;
        if (quant) v.xyz = q16(v.xyz);
        vel[i] = v; acc[i] = float4(a, 0);
    }
}
