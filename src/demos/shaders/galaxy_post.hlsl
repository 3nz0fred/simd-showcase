cbuffer BlurCB : register(b0) { uint dw; uint dh; float dirx; float diry; float tx; float ty; float u0; float u1; };
SRV(Texture2D<float4>, srcT, 0);
UAV(RWTexture2D<float4>, dstT, 0);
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
    float2 centre; float tonemap; float shoulder;
};
SRV(Texture2D<float4>, hdrT, 0);
SRV(Texture2D<float4>, g1T, 1);
SRV(Texture2D<float4>, g2T, 2);
UAV(RWTexture2D<float4>, outT, 0);

float h21(float2 p) { p = frac(p * float2(123.34, 456.21)); p += dot(p, p + 45.32); return frac(p.x * p.y); }
float vn(float2 p)
{
    float2 i = floor(p), f = frac(p); f = f * f * (3 - 2 * f);
    return lerp(lerp(h21(i), h21(i + float2(1, 0)), f.x), lerp(h21(i + float2(0, 1)), h21(i + float2(1, 1)), f.x), f.y);
}
float fbm(float2 p) { float s = 0, a = 0.5; [unroll] for (int i = 0; i < 5; ++i) { s += a * vn(p); p = p * 2.03 + 17.1; a *= 0.5; } return s; }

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
        float sat = saturate((maxC - 1.0) / (maxC + 0.5));
        scaled = lerp(scaled / maxC, float3(1.0, 1.0, 1.0), sat * 0.35);
    }
    return saturate(scaled);
}

[numthreads(8, 8, 1)]
void CSTone(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= W || id.y >= H) return;
    float2 uv = (id.xy + 0.5) / float2(W, H);
    float3 m = hdrT[id.xy].rgb;
    float3 g = (g1T.SampleLevel(lin, uv, 0).rgb * 0.8 + g2T.SampleLevel(lin, uv, 0).rgb * 1.3) * glowAmt;
    float gl = dot(g, float3(0.333, 0.333, 0.333));
    g = lerp(g, float3(1.0, 0.45, 0.8) * gl, gmix);          // glow drifts toward pink like the app's neon
    int tm = (int)(tonemap + 0.5);
    float sh = max(shoulder, 0.25);
    float3 c = (m + g) * exposure;
    c *= 1.0 / (1.0 + (tm == 0 ? 0.35 : 0.20) * dot(c, float3(0.2126, 0.7152, 0.0722)));   // compress cores so discs and tails survive
    float lum = dot(c, float3(0.2126, 0.7152, 0.0722));
    // Lift the faint end (tails, stream stars): x^-0.25 below the knee, nothing above it, so cores are unchanged.
    c *= pow(clamp(lum / 0.5, 0.02, 1.0), -0.25);
    float3 t;
    if (tm == 1)      t = AgxTonemap(c, sh);
    else if (tm == 2) t = HdrShoulderTonemap(c, sh);
    else              t = AcesTonemap(c, sh);

    float2 buv = uv; if (split) buv.x = frac(uv.x * 2.0);
    float rr = length(buv - (split ? float2(0.5, 0.5) : centre));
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
    col *= 1.0 - 0.25 * smoothstep(0.45, 0.85, rr);
    col = pow(max(col, 0), 0.85);
    if (split && abs((float)id.x + 0.5 - 0.5 * W) < 1.0) col = lerp(col, float3(0.55, 0.65, 1.0), 0.6);
    col += (h21(float2(id.xy) * 1.37 + 0.5) - 0.5) / 255.0;   // dither
    outT[id.xy] = float4(saturate(col), 1);
}
