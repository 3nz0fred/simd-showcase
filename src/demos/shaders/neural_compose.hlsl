cbuffer CC : register(b1)
{
    float2 win; float exposure; float errScale;
    uint npanel; uint pointF; float splitX; float time;
    float4 rect[4];
    uint4 src;
    float4 glowp;
};
SRV(Texture2D<float4>, reconA, 0);
SRV(Texture2D<float4>, reconB, 1);
SRV(Texture2D<float4>, tgt, 2);
SRV(Texture2D<float4>, palTex, 3);
SamplerState sLin : register(s0);
SamplerState sPt : register(s1);
UAV(RWTexture2D<float4>, outTex, 0);

float sdRound(float2 p, float2 c, float2 h, float r) { float2 d = abs(p - c) - h + r; return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0) - r; }

float3 Fetch(Texture2D<float4> t, float2 uv) { return pointF ? t.SampleLevel(sPt, uv, 0).rgb : t.SampleLevel(sLin, uv, 0).rgb; }
float3 Heat(float3 a, float3 b)
{
    float e = max(abs(a.r - b.r), max(abs(a.g - b.g), abs(a.b - b.b))) * errScale;
    float t = saturate(e);
    return palTex.SampleLevel(sLin, float2(t, 0.5), 0).rgb * (0.12 + 0.88 * sqrt(t));
}

[numthreads(8, 8, 1)]
void CSCompose(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)win.x || id.y >= (uint)win.y) return;
    float2 p = (float2)id.xy + 0.5;
    float2 q = (p - win * 0.5) / win.y;
    float3 col = lerp(float3(0.085, 0.095, 0.2), float3(0.035, 0.04, 0.085), saturate(length(q * float2(0.9, 1.1)) * 1.1));
    col += float3(0.5, 0.6, 1.0) * 0.012 * (0.5 + 0.5 * sin(p.x * 0.07) * sin(p.y * 0.07));   // faint dot grid
    float3 glow = 0;
    {   // (its own scope: the loop below declares i again)
    for (uint i = 0; i < npanel; i++) {
        float4 r = rect[i];
        float2 c = (r.xy + r.zw) * 0.5, h = (r.zw - r.xy) * 0.5;
        float s = src[i];
        float d = sdRound(p, c, h, 10.0);
        float3 ac = (s == 0 || s == 3 || s == 5) ? float3(0.24, 0.88, 1.0) : ((s == 1 || s == 4) ? float3(1.0, 0.24, 0.62) : float3(0.54, 0.49, 1.0));
        glow += ac * exp(-max(d, 0.0) / (0.035 * win.y)) * glowp.x;
    }
    }
    col += glow;
    for (uint i = 0; i < npanel; i++) {
        float4 r = rect[i];
        float2 c = (r.xy + r.zw) * 0.5, h = (r.zw - r.xy) * 0.5;
        float d = sdRound(p, c, h, 10.0);
        if (d > 1.0) continue;
        float2 uv = (p - r.xy) / (r.zw - r.xy);
        uint s = src[i];
        float3 v;
        if (s == 0) v = Fetch(reconA, uv);
        else if (s == 1) v = Fetch(reconB, uv);
        else if (s == 2) v = Fetch(tgt, uv);
        else if (s == 3) v = Heat(Fetch(reconA, uv), Fetch(tgt, uv));
        else if (s == 4) v = Heat(Fetch(reconB, uv), Fetch(tgt, uv));
        else {
            v = uv.x < splitX ? Fetch(tgt, uv) : Fetch(reconA, uv);
            float lw = abs(uv.x - splitX) * (r.z - r.x);
            v = lerp(v, float3(1, 1, 1), saturate(1.5 - lw) * 0.9);
        }
        if (s < 3 || s == 5) v *= exp2(exposure);
        float3 ac = (s == 0 || s == 3 || s == 5) ? float3(0.24, 0.88, 1.0) : ((s == 1 || s == 4) ? float3(1.0, 0.24, 0.62) : float3(0.54, 0.49, 1.0));
        v = lerp(v, ac, 0.55 * saturate(1.2 - abs(d + 0.5)));   // 1px rim
        col = lerp(col, v, saturate(0.5 - d));
    }
    outTex[id.xy] = float4(col, 1);
}
