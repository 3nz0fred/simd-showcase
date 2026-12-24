#define FIX 4096.0
cbuffer SplatCB : register(b0) {
    float4 r0; float4 r1; float4 r2; float4 r3;
    uint N; uint accW; uint x0; uint vw;
    uint vh; uint mode; float sigma; float bright;
    float speedScale; float massRef; uint nGal; float shiftX;
    float shiftY; float3 pad0;
    float4 galT;
};
SRV(StructuredBuffer<float4>, pos, 0);
SRV(StructuredBuffer<float4>, vel, 1);
SRV(Texture2D<float4>, pal, 2);
UAV(RWByteAddressBuffer, acc, 0);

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
    px += float2(shiftX, shiftY);   // centre of the view in the part of the window the UI leaves open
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
SRV(Texture2D<float4>, prevT, 0);
SRV(Texture2D<float4>, palR, 1);
UAV(RWTexture2D<float4>, hdrOut, 0);
UAV(RWByteAddressBuffer, accR, 1);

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
