SRV(Texture2D<float4>, userTex, 0);
UAV(RWTexture2D<float4>, tgtOut, 0);

float3 Lane(float t)
{
    t = saturate(t) * 3.0;
    int i = min(2, (int)t); float f = t - i;
    float3 a, b;
    if (i == 0) { a = float3(62, 224, 255); b = float3(70, 120, 255); }
    else if (i == 1) { a = float3(70, 120, 255); b = float3(138, 125, 255); }
    else { a = float3(138, 125, 255); b = float3(255, 62, 157); }
    return lerp(a, b, f) / 255.0;
}
float sdBox(float2 p, float2 c, float2 h) { float2 d = abs(p - c) - h; return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0); }
float sdSeg(float2 p, float2 a, float2 b) { float2 pa = p - a, ba = b - a; float h = saturate(dot(pa, ba) / dot(ba, ba)); return length(pa - ba * h); }

float3 Mandel(float2 uv)
{
    const float cx = -0.74303, cy = 0.126433, w = 0.014; const int MAXI = 240;
    float c0 = cx + (uv.x - 0.5) * w, c1 = cy + (uv.y - 0.5) * w;
    float zr = 0, zi = 0, r2 = 0; int n = 0;
    for (; n < MAXI; n++) {
        float t = zr * zr - zi * zi + c0; zi = 2.0 * zr * zi + c1; zr = t; r2 = zr * zr + zi * zi;
        if (r2 > 65536.0) break;
    }
    if (n >= MAXI) return float3(8, 6, 26) / 255.0;
    float mu = n + 1 - log2(log(r2) * 0.5);
    float t = mu * 0.035, l = min(1.0, 0.25 + mu / 40.0);
    return l * float3(0.5 + 0.5 * cos(6.2832 * (t + 0.92)), 0.5 + 0.5 * cos(6.2832 * (t + 0.62)), 0.55 + 0.45 * cos(6.2832 * (t + 0.30)));
}

float PolyD(float2 q, int which)
{
    float d = 1e9;
    if (which == 0) {            // S
        float2 s[8] = { float2(54, 28), float2(54, 10), float2(10, 10), float2(10, 50), float2(50, 50), float2(50, 90), float2(6, 90), float2(6, 72) };
        for (int i = 0; i < 7; i++) d = min(d, sdSeg(q, s[i], s[i + 1]));
    } else if (which == 1) {     // I
        d = sdSeg(q, float2(12, 10), float2(12, 90));
    } else if (which == 2) {     // M
        float2 s[5] = { float2(8, 90), float2(8, 10), float2(42, 62), float2(76, 10), float2(76, 90) };
        for (int i = 0; i < 4; i++) d = min(d, sdSeg(q, s[i], s[i + 1]));
    } else {                     // D
        float2 s[7] = { float2(8, 10), float2(36, 10), float2(62, 30), float2(62, 70), float2(36, 90), float2(8, 90), float2(8, 10) };
        for (int i = 0; i < 6; i++) d = min(d, sdSeg(q, s[i], s[i + 1]));
    }
    return d;
}

float3 Poster(float2 uv)
{
    const float S = 384.0;
    float2 p = uv * S;
    float3 col = lerp(float3(10, 12, 28), float3(28, 16, 70), uv.y) / 255.0;
    float gy = frac(uv.y * 12.0);
    col += float3(138, 125, 255) / 255.0 * 0.18 * (1.0 - smoothstep(0.4, 1.2, min(gy, 1.0 - gy) * S / 12.0));
    float3 add = 0;
    {
        const int n = 16; float bw = 14.0, gp = (S - 40.0 - n * bw) / (n - 1);
        for (int i = 0; i < n; i++) {
            float h = 22.0 + 70.0 * (0.5 + 0.5 * sin(i * 0.9 + 0.6)) * (0.6 + 0.4 * cos(i * 0.37));
            float x = 20.0 + i * (bw + gp);
            float d = sdBox(p, float2(x + bw * 0.5, 118.0 - h * 0.5), float2(bw * 0.5, h * 0.5));
            add += Lane(i / (float)(n - 1)) * (saturate(0.5 - d) + 0.5 * exp(-max(d, 0.0) / 6.0));
        }
    }
    {
        float dd = 1e9;
        dd = min(dd, PolyD(p - float2(51, 138), 0));
        dd = min(dd, PolyD(p - float2(129, 138), 1));
        dd = min(dd, PolyD(p - float2(171, 138), 2));
        dd = min(dd, PolyD(p - float2(273, 138), 3));
        dd -= 8.0;
        float3 tc = Lane((p.x - 40.0) / 304.0);
        add += tc * saturate(0.5 - dd) + float3(138, 125, 255) / 255.0 * 0.4 * exp(-max(dd, 0.0) / 9.0) + tc * 0.25 * exp(-max(dd, 0.0) / 3.0);
    }
    for (int s = 0; s < 12; s++) {
        float d = sdBox(p, float2(60.0 + s * 22.0 + 6.0, 264.0), float2(6.0 + (s % 3) * 2.0, 1.5));
        add += Lane(s / 11.0) * 0.8 * (saturate(0.5 - d) + 0.4 * exp(-max(d, 0.0) / 4.0));
    }
    for (int r = 0; r < 5; r++) {
        for (int k = 0; k < 8; k++) {
            float x0 = 20.0 + k * 44.0 + ((r * 13 + k * 7) % 11), w = 26.0 + ((r * 5 + k * 3) % 12);
            float d = sdBox(p, float2(x0 + w * 0.5, 302.0 + r * 14.0), float2(w * 0.5, 2.0));
            add += Lane((k + r * 0.3) / 8.0) * (saturate(0.5 - d) + 0.5 * exp(-max(d, 0.0) / 5.0));
        }
    }
    return saturate(col + add);
}

float3 Blob(float2 p, float2 c, float r, float3 rgb, float a) { return rgb / 255.0 * a * saturate(1.0 - length(p - c) / r); }

float3 Scene(float2 uv)
{
    const float S = 384.0;
    float2 p = uv * S; float y = uv.y;
    float3 c0 = float3(21, 15, 61) / 255.0, c1 = float3(91, 42, 143) / 255.0, c2 = float3(255, 95, 154) / 255.0, c3 = float3(255, 184, 107) / 255.0;
    float3 col = y < 0.5 ? lerp(c0, c1, y / 0.5) : (y < 0.78 ? lerp(c1, c2, (y - 0.5) / 0.28) : lerp(c2, c3, (y - 0.78) / 0.22));
    col += Blob(p, float2(100, 110), 150, float3(62, 224, 255), 0.55);
    col += Blob(p, float2(300, 90), 130, float3(138, 125, 255), 0.55);
    col += Blob(p, float2(250, 250), 170, float3(255, 62, 157), 0.45);
    col += Blob(p, float2(70, 300), 120, float3(255, 200, 90), 0.35);
    {
        float d = length(p - float2(215, 225)) / 70.0;
        if (d < 1.0) {
            float3 rgb; float a;
            if (d < 0.35) { float f = d / 0.35; rgb = lerp(float3(255, 248, 220), float3(255, 200, 120), f); a = lerp(1.0, 0.95, f); }
            else { float f = (d - 0.35) / 0.65; rgb = lerp(float3(255, 200, 120), float3(255, 120, 80), f); a = lerp(0.95, 0.0, f); }
            col += rgb / 255.0 * a;
        }
    }
    col = saturate(col);
    {
        float edge = 292.0 + 16.0 * sin(p.x / S * 5.0 + 0.5) + 6.4 * sin(p.x / S * 11.0 + 1.0);
        float t = saturate((p.y - 276.0) / (S - 276.0));
        float3 hc = lerp(float3(60, 24, 110), float3(20, 10, 60), t) / 255.0; float ha = lerp(0.92, 0.98, t);
        col = lerp(col, hc, ha * saturate(p.y - edge + 0.5));
    }
    {
        float edge = 330.0 + 12.0 * sin(p.x / S * 5.0 + 2.1) + 4.8 * sin(p.x / S * 11.0 + 4.2);
        float t = saturate((p.y - 318.0) / (S - 318.0));
        float3 hc = lerp(float3(24, 12, 70), float3(8, 6, 30), t) / 255.0; float ha = lerp(0.96, 1.0, t);
        col = lerp(col, hc, ha * saturate(p.y - edge + 0.5));
    }
    return col;
}

[numthreads(8, 8, 1)]
void CSTarget(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= res || id.y >= res) return;
    if (model == 3u) { tgtOut[id.xy] = float4(userTex.Load(int3(id.xy, 0)).rgb, 1); return; }
    float3 acc = 0;
    for (int sy = 0; sy < 2; sy++) for (int sx = 0; sx < 2; sx++) {
        float2 uv = ((float2)id.xy + (float2(sx, sy) + 0.5) * 0.5) / (float)res;
        acc += model == 0u ? Mandel(uv) : (model == 1u ? Poster(uv) : Scene(uv));
    }
    tgtOut[id.xy] = float4(saturate(acc * 0.25), 1);
}
