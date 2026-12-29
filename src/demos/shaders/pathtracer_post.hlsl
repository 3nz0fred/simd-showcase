SRV(Texture2D<float4>, srcT, 0);
SRV(Texture2D<float4>, aov0, 1);
SRV(Texture2D<float4>, aov1, 2);
SRV(Texture2D<float4>, bloomT, 3);
SamplerState lin : register(s0);
UAV(RWTexture2D<float4>, dstT, 0);

cbuffer PC : register(b0)
{
    float2 res; float expo; float sat;
    float bloomK; float vig; int tone; int sel;
    float stepSz; float phi; int denoiseOn; int cnt;
    float bloomRad; float thr; float2 invSrc;
    float shoulder; float pad0; float pad1; float pad2;
};

float lum(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

[numthreads(8, 8, 1)]
void CSBloomDown(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float2 uv = (float2(id.xy) + 0.5) / res;
    float2 o = invSrc;
    float3 c = srcT.SampleLevel(lin, uv + float2(-o.x, -o.y), 0).rgb + srcT.SampleLevel(lin, uv + float2(o.x, -o.y), 0).rgb
             + srcT.SampleLevel(lin, uv + float2(-o.x, o.y), 0).rgb + srcT.SampleLevel(lin, uv + float2(o.x, o.y), 0).rgb;
    c *= 0.25 * exp2(expo);
    float l = lum(c);
    c *= saturate((l - thr) / (thr + 0.6));
    dstT[id.xy] = float4(min(c, 64.0), 1);
}

static const float kW[5] = { 0.2270270, 0.1945946, 0.1216216, 0.0540541, 0.0162162 };
float4 blur(uint2 p, float2 dir)
{
    float2 uv = (float2(p) + 0.5) / res;
    float3 c = srcT.SampleLevel(lin, uv, 0).rgb * kW[0];
    [unroll] for (int i = 1; i < 5; i++)
    {
        float2 o = dir * (float)i * bloomRad / res;
        c += (srcT.SampleLevel(lin, uv + o, 0).rgb + srcT.SampleLevel(lin, uv - o, 0).rgb) * kW[i];
    }
    return float4(c, 1);
}
[numthreads(8, 8, 1)] void CSBlurH(uint3 id : SV_DispatchThreadID) { if (id.x >= (uint)res.x || id.y >= (uint)res.y) return; dstT[id.xy] = blur(id.xy, float2(1, 0)); }
[numthreads(8, 8, 1)] void CSBlurV(uint3 id : SV_DispatchThreadID) { if (id.x >= (uint)res.x || id.y >= (uint)res.y) return; dstT[id.xy] = blur(id.xy, float2(0, 1)); }

// Edge-aware a-trous wavelet filter guided by the first-hit normal / depth / albedo / object id.
[numthreads(8, 8, 1)]
void CSAtrous(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    int2 p = int2(id.xy);
    float4 c0 = srcT[p];
    float4 a1 = aov1[p];
    if (a1.w <= 0.0) { dstT[p] = c0; return; }
    float4 g0 = aov0[p];
    float l0 = lum(c0.rgb);
    const float kk[3] = { 0.375, 0.25, 0.0625 };
    float3 sum = float3(0, 0, 0); float ws = 0.0;
    int2 lim = int2(res) - 1;
    [loop] for (int y = -2; y <= 2; y++)
    [loop] for (int x = -2; x <= 2; x++)
    {
        int2 q = clamp(p + int2(x, y) * (int)stepSz, int2(0, 0), lim);
        float4 a = aov1[q];
        if (abs(a.w) != abs(a1.w) || a.w <= 0.0) continue;
        float4 g = aov0[q];
        float3 cq = srcT[q].rgb;
        float wn = pow(saturate(dot(g0.xyz, g.xyz)), 24.0);
        float wd = exp(-abs(g0.w - g.w) / (0.02 * g0.w + 1e-3));
        float3 da = a1.rgb - a.rgb;
        float wa = exp(-dot(da, da) / 0.05);
        float lq = lum(cq);
        float wc = exp(-abs(lq - l0) / (phi * (l0 + lq + 0.08)));
        float w = kk[abs(x)] * kk[abs(y)] * wn * wd * wa * wc;
        sum += cq * w; ws += w;
    }
    dstT[p] = float4(ws > 1e-6 ? sum / ws : c0.rgb, 1);
}

float3 AcesTonemap(float3 x, float sh)
{
    x = max(x, 0.0);
    float3 hi = max(x - 0.5, 0.0);
    float3 xAdj = min(x, 0.5) + hi / max(sh, 0.25);
    return saturate((xAdj * (2.51 * xAdj + 0.03)) / (xAdj * (2.43 * xAdj + 0.59) + 0.14));
}

float3 AgxContrast(float3 x)
{
    float3 x2 = x * x;
    float3 x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

float3 AgxTonemap(float3 v, float sh)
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
    const float hiSpan = 6.5 * max(sh, 0.25);

    v = mul(agxMat, max(v, 0.0));
    float3 ev = log2(max(v, 1e-10));
    float3 tLo = (ev - minEv) / 16.5;
    float3 tHi = tMid + (1.0 - tMid) * (ev - midEv) / hiSpan;
    float3 t = saturate(lerp(tLo, tHi, step(midEv, ev)));
    t = AgxContrast(t);
    v = saturate(mul(agxMatInv, t));
    return pow(v, 2.2);
}

float3 HdrShoulderTonemap(float3 x, float sh)
{
    x = max(x, 0.0);
    float knee = 0.35;
    float w = max(3.5 * sh, 1.25);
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
        float satC = saturate((maxC - 1.0) / (maxC + 0.5));
        scaled = lerp(scaled / maxC, float3(1.0, 1.0, 1.0), satC * 0.35);
    }
    return saturate(scaled);
}

float3 toSrgb(float3 c)
{
    c = saturate(c);
    return lerp(c * 12.92, 1.055 * pow(c, 1.0 / 2.4) - 0.055, step(0.0031308, c));
}

[numthreads(8, 8, 1)]
void CSPost(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    int2 p = int2(id.xy);
    float2 uv = (float2(id.xy) + 0.5) / res;
    float3 c = srcT[p].rgb * exp2(expo);
    c += bloomT.SampleLevel(lin, uv, 0).rgb * bloomK;
    float l = lum(c);
    c = max(lerp(float3(l, l, l), c, sat), 0.0);
    float sh = max(shoulder, 0.25);
    if (tone == 1)      c = AgxTonemap(c, sh);
    else if (tone == 2) c = HdrShoulderTonemap(c, sh);
    else                c = AcesTonemap(c * 0.85, sh);
    c = toSrgb(c);
    float2 q = uv;
    c *= lerp(1.0, pow(max(16.0 * q.x * q.y * (1.0 - q.x) * (1.0 - q.y), 1e-4), 0.22), vig);
    float nz = frac(sin(dot(float2(id.xy), float2(12.9898, 78.233))) * 43758.5453);
    c += (nz - 0.5) / 255.0;
    if (sel >= 0)
    {
        int idC = (int)abs(aov1[p].w);
        bool selC = idC == sel + 1;
        bool edge = false;
        int2 lim = int2(res) - 1;
        [unroll] for (int k = 0; k < 8; k++)
        {
            float a = k * 0.785398;
            int2 o = int2(round(cos(a) * 2.0), round(sin(a) * 2.0));
            int idN = (int)abs(aov1[clamp(p + o, int2(0, 0), lim)].w);
            if ((idN == sel + 1) != selC) edge = true;
        }
        float3 hi = float3(0.24, 0.88, 1.0);
        if (edge && selC) c = lerp(c, hi, 0.95);
        else if (edge) c = lerp(c, hi, 0.35);
        else if (selC) c = lerp(c, hi, 0.05);
    }
    dstT[id.xy] = float4(saturate(c), 1.0);
}
