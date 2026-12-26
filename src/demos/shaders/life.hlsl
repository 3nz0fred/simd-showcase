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
cbuffer E : register(b1) { uint4 editInfo; uint4 cells[63]; };

SRV(StructuredBuffer<uint>, tA, 0);      // bit grid (read)
SRV(StructuredBuffer<uint>, tB, 1);      // heat bytes
SRV(Texture2D<float>, redTex, 2);        // reduced heat / density
SRV(Texture2D<float4>, palTex, 3);
SamplerState lin : register(s0);
UAV(RWStructuredBuffer<uint>, uBuf, 0);
UAV(RWTexture2D<float>, uRed, 1);
UAV(RWTexture2D<float4>, uOut, 2);

// One generation, thread per uint32 word. Identical algebra to the CPU kernels.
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
    if (id.x >= editInfo.x) return;
    uint4 c = cells[id.x];
    uint idx = c.y * editInfo.y + (c.x >> 5), b = 1u << (c.x & 31);
    if (c.z != 0) { uint o; InterlockedOr(uBuf[idx], b, o); }
    else          { uint o; InterlockedAnd(uBuf[idx], ~b, o); }
}

// Heat bytes (4 cells per uint): alive -> 255, dead -> decay. Then the reduced density texture.
[numthreads(64, 1, 1)]
void CSHeat(uint3 id : SV_DispatchThreadID)
{
    uint hpr = heatW >> 2;
    if (id.x >= hpr || id.y >= H) return;
    uint x0 = id.x * 4;
    uint word = tA[id.y * wpr + (x0 >> 5)];
    uint nib = (word >> (x0 & 31)) & 15;
    uint old = (pad2.x != 0) ? 0u : uBuf[id.y * hpr + id.x];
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
