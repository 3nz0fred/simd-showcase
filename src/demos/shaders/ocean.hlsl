#define PI 3.14159265359
#define GRAV 9.81
cbuffer P : register(b0)
{
    uint N; float L; float kLo; float kHi;
    float wind; float windDir; float alpha; float wp;
    float gam; float spreadS; float swellAmp; float swellDir;
    float swellWp; float swellS; float ampScale; float time;
    float lambda; float dt; float foamGain; float foamDecay;
    uint seed; uint cascade; float foamThr; float windNorm;
    float swellNorm; float hsRef; float maxDist; float lodBias;
    float3 camPos; float tanH;
    float3 camR; float aspect;
    float3 camU; float nearZ;
    float3 camF; float farZ;
    float3 sunDir; float sunI;
    float3 sunCol; float exposure;
    float3 moonDir; float moonI;
    float3 zenCol; float horFall;
    float3 horCol; float fogDen;
    float3 glowCol; float starVis;
    float3 waterCol; float sssAmt;
    float3 scatCol; float foamAmt;
    float4 tileL;
    float4 gridInfo;   // cells x, cells y, ndc top, ndc bottom
    float4 cloud;      // coverage, drift x, drift z, height
    float4 misc;       // glint, rough bias, bloom, vignette
    float4 res;        // w, h, 1/w, 1/h
    float4 dirv;       // dst w, dst h, blur dx, blur dy
    float4 sky2;       // clouds on, overcast, time, saturation
    float4 gridExt;    // x margin factor
    float4 postParams; // x = tonemap (0=ACES, 1=AgX, 2=HDR), y = highlightShoulder
};
SamplerState sLin : register(s0);

float2 cmul(float2 a, float2 b) { return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
float2 mulI(float2 a) { return float2(-a.y, a.x); }

// ------------------------------------------------------------------ spectrum
uint pcg(uint v) { uint s = v * 747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
float2 gauss(uint idx)
{
    uint a = pcg(idx * 2u + seed * 977u + cascade * 1315423911u + 17u);
    uint b = pcg(a ^ 0x9e3779b9u ^ (idx * 31u));
    float u1 = (float)(a >> 8) * (1.0 / 16777216.0) + (0.5 / 16777216.0);
    float u2 = (float)(b >> 8) * (1.0 / 16777216.0);
    float r = sqrt(-2.0 * log(u1)); float t = 2.0 * PI * u2;
    return r * float2(cos(t), sin(t));
}
float jonswap(float w, float wpk, float al, float g)
{
    float sg = w <= wpk ? 0.07 : 0.09;
    float r = exp(-(w - wpk) * (w - wpk) / (2.0 * sg * sg * wpk * wpk));
    float w2 = w * w;
    return al * GRAV * GRAV / (w2 * w2 * w) * exp(-1.25 * pow(wpk / w, 4.0)) * pow(g, r);
}
float dirSpread(float th, float s) { float c = cos(0.5 * th); return pow(max(c, 0.0), 2.0 * s); }
int2 Wrap(int2 n) { int hn = (int)(N >> 1); return int2(n.x < hn ? n.x : n.x - (int)N, n.y < hn ? n.y : n.y - (int)N); }

float2 H0(int2 n)
{
    float2 kv = (float2)Wrap(n) * (2.0 * PI / L);
    float k = length(kv);
    if (k < 1e-5 || k < kLo || k >= kHi) return 0;
    float w = sqrt(GRAV * k);
    float w0 = 2.0 * PI / 300.0;                 // quantised so the sea loops every 300 s
    w = max(floor(w / w0 + 0.5), 1.0) * w0;
    float th = atan2(kv.y, kv.x);
    float S = jonswap(w, wp, alpha, gam) * dirSpread(th - windDir, spreadS) * windNorm;
    S += swellAmp * jonswap(w, swellWp, alpha, 5.0) * dirSpread(th - (windDir + swellDir), swellS) * swellNorm;
    float dk = 2.0 * PI / L;
    float sig = sqrt(max(S, 0.0) * (GRAV / (2.0 * w)) / k) * dk;
    float2 xi = gauss((uint)n.y * N + (uint)n.x);
    return xi * 0.5 * sig * ampScale;
}

UAV(RWTexture2D<float2>, fftOut, 0);

[numthreads(8, 8, 1)]
void CSSpectrum(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= N || id.y >= N) return;
    int2 n = int2(id.xy);
    int2 m = int2(((int)N - n.x) % (int)N, ((int)N - n.y) % (int)N);
    float2 kv = (float2)Wrap(n) * (2.0 * PI / L);
    float k = length(kv);
    float2 a = H0(n), b = H0(m);
    float w0 = 2.0 * PI / 300.0;
    float w = max(floor(sqrt(GRAV * k) / w0 + 0.5), 1.0) * w0;
    float ph = w * time;
    float2 e = float2(cos(ph), -sin(ph));
    float2 ae = cmul(a, e), be = cmul(b, e);
    float2 hk = ae + float2(be.x, -be.y);
    float2 kn = 0;
    if (k < 1e-5) hk = 0; else kn = kv / k;
    float2 ih = mulI(hk);
    float2 Dx = ih * kn.x, Dz = ih * kn.y;
    float2 Sx = ih * kv.x, Sz = ih * kv.y;
    float2 Dxx = -hk * kn.x * kv.x, Dzz = -hk * kn.y * kv.y, Dxz = -hk * kn.x * kv.y;
    fftOut[int2(id.x, id.y)]             = hk + mulI(Dx);
    fftOut[int2(id.x, id.y + N)]         = Dz + mulI(Sx);
    fftOut[int2(id.x, id.y + 2u * N)]    = Sz + mulI(Dxx);
    fftOut[int2(id.x, id.y + 3u * N)]    = Dzz + mulI(Dxz);
}

// ------------------------------------------------------------------ FFT (radix-2 Stockham in groupshared)
SRV(Texture2D<float2>, fftIn, 0);
groupshared float2 shA[512];
groupshared float2 shB[512];

bool RunFFT(uint tid)
{
    uint hn = N >> 1; bool flip = false;
    for (uint Ns = 1; Ns < N; Ns <<= 1)
    {
        if (tid < hn)
        {
            uint k = tid & (Ns - 1);
            float s, c; sincos(PI * (float)k / (float)Ns, s, c);
            float2 tw = float2(c, s);
            float2 v0, v1;
            if (!flip) { v0 = shA[tid]; v1 = cmul(shA[tid + hn], tw); }
            else       { v0 = shB[tid]; v1 = cmul(shB[tid + hn], tw); }
            uint o = (tid / Ns) * Ns * 2u + k;
            if (!flip) { shB[o] = v0 + v1; shB[o + Ns] = v0 - v1; }
            else       { shA[o] = v0 + v1; shA[o + Ns] = v0 - v1; }
        }
        GroupMemoryBarrierWithGroupSync();
        flip = !flip;
    }
    return flip;
}

[numthreads(256, 1, 1)]
void CSFFTH(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID)
{
    uint tid = gt.x, hn = N >> 1, row = gid.y;
    if (tid < hn) { shA[tid] = fftIn[int2(tid, row)]; shA[tid + hn] = fftIn[int2(tid + hn, row)]; }
    GroupMemoryBarrierWithGroupSync();
    bool inB = RunFFT(tid);
    if (tid < hn)
    {
        fftOut[int2(tid, row)] = inB ? shB[tid] : shA[tid];
        fftOut[int2(tid + hn, row)] = inB ? shB[tid + hn] : shA[tid + hn];
    }
}

[numthreads(256, 1, 1)]
void CSFFTV(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID)
{
    uint tid = gt.x, hn = N >> 1, col = gid.x, base = gid.y * N;
    if (tid < hn) { shA[tid] = fftIn[int2(col, base + tid)]; shA[tid + hn] = fftIn[int2(col, base + tid + hn)]; }
    GroupMemoryBarrierWithGroupSync();
    bool inB = RunFFT(tid);
    if (tid < hn)
    {
        fftOut[int2(col, base + tid)] = inB ? shB[tid] : shA[tid];
        fftOut[int2(col, base + tid + hn)] = inB ? shB[tid + hn] : shA[tid + hn];
    }
}

// ------------------------------------------------------------------ displacement / slope / foam
SRV(Texture2D<float4>, prevB, 1);
UAV(RWTexture2D<float4>, dispOut, 0);
UAV(RWTexture2D<float4>, slopeOut, 1);

[numthreads(8, 8, 1)]
void CSFinalize(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= N || id.y >= N) return;
    float2 p0 = fftIn[int2(id.x, id.y)];
    float2 p1 = fftIn[int2(id.x, id.y + N)];
    float2 p2 = fftIn[int2(id.x, id.y + 2u * N)];
    float2 p3 = fftIn[int2(id.x, id.y + 3u * N)];
    float h = p0.x, Dx = p0.y, Dz = p1.x, Sx = p1.y, Sz = p2.x, Dxx = p2.y, Dzz = p3.x, Dxz = p3.y;
    float lam = lambda;
    float J = (1.0 + lam * Dxx) * (1.0 + lam * Dzz) - lam * lam * Dxz * Dxz;
    float lf = lam * 0.8 + 0.45;
    float Jf = (1.0 + lf * Dxx) * (1.0 + lf * Dzz) - lf * lf * Dxz * Dxz;
    float2 slope = float2(Sx / max(1.0 + lam * Dxx, 0.3), Sz / max(1.0 + lam * Dzz, 0.3));
    float inj = saturate((foamThr - Jf) * 3.0) * foamGain;
    float prev = prevB.Load(int3(id.x, id.y, 0)).z;
    float foam = max(prev * exp(-dt * foamDecay), inj);
    dispOut[id.xy] = float4(lam * Dx, h, lam * Dz, J);
    slopeOut[id.xy] = float4(slope, foam, 0);
}

// ------------------------------------------------------------------ noise + sky
float hash21(float2 p) { float3 p3 = frac(float3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return frac((p3.x + p3.y) * p3.z); }
float hash31(float3 p3) { p3 = frac(p3 * 0.1031); p3 += dot(p3, p3.zyx + 31.32); return frac((p3.x + p3.y) * p3.z); }
float vnoise(float2 p)
{
    float2 i = floor(p), f = frac(p); f = f * f * (3.0 - 2.0 * f);
    return lerp(lerp(hash21(i), hash21(i + float2(1, 0)), f.x), lerp(hash21(i + float2(0, 1)), hash21(i + float2(1, 1)), f.x), f.y);
}
float fbm(float2 p, int oct)
{
    float a = 0.5, s = 0, n = 0;
    for (int i = 0; i < oct; i++) { s += a * vnoise(p); n += a; p = float2(1.6 * p.x + 1.2 * p.y, -1.2 * p.x + 1.6 * p.y) + 7.3; a *= 0.5; }
    return s / n;
}
static const float3 kMoonCol = float3(0.72, 0.82, 1.0);

float3 Stars(float3 d)
{
    float3 p = d * 150.0; float3 ip = floor(p); float3 fp = frac(p) - 0.5;
    float h = hash31(ip);
    float3 off = (float3(hash31(ip + 7.1), hash31(ip + 3.3), hash31(ip + 9.7)) - 0.5) * 0.6;
    float dd = length(fp - off);
    float b = step(0.982, h) * smoothstep(0.2, 0.0, dd) * (0.3 + 1.6 * pow(hash31(ip + 1.7), 3.0));
    float tw = 0.85 + 0.15 * sin(sky2.z * 3.0 + h * 60.0);
    float3 tint = lerp(float3(1.0, 0.82, 0.65), float3(0.7, 0.8, 1.0), hash31(ip + 5.2));
    float3 gn = normalize(float3(0.35, 0.85, 0.4));
    float band = exp(-pow(dot(d, gn) * 3.0, 2.0));
    float mw = band * (0.2 + 0.8 * fbm(float2(atan2(d.z, d.x) * 4.0, d.y * 9.0), 4));
    return b * tw * tint * 1.6 + float3(0.55, 0.62, 0.9) * mw * 0.02;
}

float3 SkyBase(float3 d)
{
    float h = max(d.y, 0.0);
    float3 c = zenCol + (horCol - zenCol) * exp(-h * horFall);
    float mu = saturate(dot(d, sunDir));
    c += glowCol * (0.9 * pow(mu, 2.0) * exp(-h * 7.0) + 0.55 * pow(mu, 6.0) + 1.5 * pow(mu, 30.0) + 7.0 * pow(mu, 400.0)) * exp(-h * 1.2);
    float mm = saturate(dot(d, moonDir));
    c += kMoonCol * moonI * (0.045 * pow(mm, 60.0) + 0.5 * pow(mm, 1200.0)) * smoothstep(-0.05, 0.1, moonDir.y);
    return c;
}

float3 Clouds(float3 d, float3 below, int oct, out float alpha)
{
    alpha = 0;
    float cover = cloud.x;
    if (d.y < 0.01 || cover < 0.01) return 0;
    float t = cloud.w / d.y;
    float2 p = d.xz * t * 0.00055 + cloud.yz;
    float n = fbm(p, oct);
    float thr = 0.80 - cover * 0.62;
    float dens = saturate((n - thr) * 4.2);
    float fade = smoothstep(0.01, 0.22, d.y);
    alpha = min(dens, 0.97) * fade;
    float n2 = fbm(p + sunDir.xz * 0.09 / max(sunDir.y + 0.25, 0.25), max(oct - 1, 2));
    float shadow = saturate((n2 - thr) * 4.2);
    float lit = exp(-shadow * 2.4) * (0.35 + 0.65 * (1.0 - dens * 0.55));
    float3 amb = lerp(horCol, zenCol, 0.4) * 0.85 + float3(0.01, 0.012, 0.02);
    float3 col = amb * (0.5 + 0.5 * saturate(1.0 - dens)) + sunCol * sunI * 0.11 * lit * (0.4 + 0.6 * saturate(sunDir.y * 3.0 + 0.3));
    col += glowCol * 0.5 * pow(saturate(dot(d, sunDir)), 8.0) * lit;
    col += kMoonCol * moonI * 0.05 * (1.0 - shadow * 0.7);
    return col;
}

float3 SkyFull(float3 d, bool disc, int oct)
{
    float3 c = SkyBase(d);
    if (d.y > -0.02)
    {
        if (starVis > 0.001) c += Stars(d) * starVis * smoothstep(0.0, 0.12, d.y);
        // moon
        float md = dot(d, moonDir);
        if (disc && md > 0.9 && moonDir.y > -0.05)
        {
            float3 mr = normalize(cross(float3(0, 1, 0), moonDir)); float3 mu = cross(moonDir, mr);
            float3 q = d - moonDir * md;
            float2 uv = float2(dot(q, mr), dot(q, mu)) / 0.022;
            float r2 = dot(uv, uv);
            if (r2 < 1.15)
            {
                float3 nn = float3(uv, sqrt(max(1.0 - r2, 0.0)));
                float3 ld = normalize(float3(0.62, 0.30, 0.72));
                float lit = saturate(dot(nn, ld) * 1.6 + 0.05);
                float tex = 0.62 + 0.38 * fbm(uv * 2.8 + 3.1, 5);
                tex *= 0.8 + 0.2 * smoothstep(0.55, 0.2, fbm(uv * 7.0, 3));
                c = lerp(c, kMoonCol * (2.6 * lit * tex + 0.015), smoothstep(1.03, 0.97, sqrt(r2)) * smoothstep(0.0, 0.25, moonI));
            }
        }
        if (disc)
        {
            float ang = acos(clamp(dot(d, sunDir), -1.0, 1.0));
            c += sunCol * sunI * 9.0 * smoothstep(0.0235, 0.0195, ang) * step(-0.01, sunDir.y + 0.02);
        }
        if (sky2.x > 0.5)
        {
            float a; float3 cc = Clouds(d, c, oct, a);
            c = lerp(c, cc, a);
        }
    }
    return c;
}

// ------------------------------------------------------------------ graphics
SRV(Texture2D<float4>, tA0, 0);
SRV(Texture2D<float4>, tA1, 1);
SRV(Texture2D<float4>, tA2, 2);
SRV(Texture2D<float4>, tB0, 3);
SRV(Texture2D<float4>, tB1, 4);
SRV(Texture2D<float4>, tB2, 5);

struct VSOut { float4 pos : SV_Position; float3 wpos : TEXCOORD0; float2 xz0 : TEXCOORD1; float dist : TEXCOORD2; };

float4 ToClip(float3 wp)
{
    float3 p = wp - camPos;
    float cx = dot(p, camR), cy = dot(p, camU), cz = dot(p, camF);
    return float4(cx / (tanH * aspect), cy / tanH, farZ * (cz - nearZ) / (farZ - nearZ), cz);
}

VSOut VSWater(uint vid : SV_VertexID)
{
    static const uint2 co[6] = { uint2(0, 0), uint2(1, 0), uint2(0, 1), uint2(1, 0), uint2(1, 1), uint2(0, 1) };
    uint cell = vid / 6u, c = vid % 6u;
    uint gx = (uint)gridInfo.x;
    float2 g = float2((float)((cell % gx) + co[c].x), (float)((cell / gx) + co[c].y)) / gridInfo.xy;
    float ndcx = (g.x * 2.0 - 1.0) * gridExt.x, ndcy = lerp(gridInfo.z, gridInfo.w, g.y);
    float3 d = normalize(camF + camR * (ndcx * tanH * aspect) + camU * (ndcy * tanH));
    d.y = min(d.y, -0.0015);
    float hl = length(d.xz);
    float horiz = min(camPos.y / (-d.y) * hl, maxDist);
    float2 xz0 = camPos.xz + d.xz / hl * horiz;
    float3 dp = float3(camPos.x - xz0.x, camPos.y, camPos.z - xz0.y);
    float dist = length(dp);
    float dang = 2.0 * tanH / gridInfo.y;
    float spacing = dist * dang * max(1.0, dist / max(camPos.y, 1.0));
    float3 P = float3(xz0.x, 0, xz0.y);
    float4 tl = tileL;
    float lod0 = log2(max(spacing * (float)N / tl.x, 1e-3)) + lodBias;
    float4 s0 = tA0.SampleLevel(sLin, xz0 / tl.x, max(lod0, 0));
    P += s0.xyz * (1.0 - smoothstep(4.0, 7.0, lod0));
    if (tl.y > 0)
    {
        float lod1 = log2(max(spacing * (float)N / tl.y, 1e-3)) + lodBias;
        float4 s1 = tA1.SampleLevel(sLin, xz0 / tl.y + 0.37, max(lod1, 0));
        P += s1.xyz * (1.0 - smoothstep(4.0, 7.0, lod1));
    }
    if (tl.z > 0)
    {
        float lod2 = log2(max(spacing * (float)N / tl.z, 1e-3)) + lodBias;
        float4 s2 = tA2.SampleLevel(sLin, xz0 / tl.z + 0.71, max(lod2, 0));
        P += s2.xyz * (1.0 - smoothstep(4.0, 7.0, lod2));
    }
    VSOut o;
    o.pos = ToClip(P); o.wpos = P; o.xz0 = xz0; o.dist = dist;
    return o;
}

float D_GGX(float a, float nh) { float a2 = a * a; float d = nh * nh * (a2 - 1.0) + 1.0; return a2 / (PI * d * d); }

float3 WaterShade(VSOut i, float3 Vv, float3 N, float foam, float wy)
{
    float dist = i.dist;
    float3 V = Vv / max(length(Vv), 1e-4);
    float ndv0 = dot(N, V);
    if (ndv0 < 0.0) N = normalize(N + V * (0.03 - ndv0));
    float ndv = max(dot(N, V), 0.02);
    float F = 0.02 + 0.98 * pow(1.0 - ndv, 5.0);
    float3 R = reflect(-V, N);
    R.y = abs(R.y) + 0.002;
    R = normalize(R);
    float3 refl = SkyFull(R, false, 3);
    float3 amb = lerp(horCol, zenCol, 0.45) + kMoonCol * moonI * 0.05;
    float3 body = waterCol * (amb * 0.95 + sunCol * sunI * 0.10 * saturate(sunDir.y));
    // sun / moon glints
    float rough = clamp(0.032 + misc.y + dist * 0.00013 + wind * 0.0009, 0.03, 0.45);
    float3 sunH = normalize(sunDir + V);
    float3 spec = 0;
    float vh = saturate(dot(V, sunH));
    float Fs = 0.02 + 0.98 * pow(1.0 - vh, 5.0);
    float sunUp = saturate(sunDir.y * 6.0 + 0.2) * saturate(sunDir.y * 20.0 + 1.0);
    spec += sunCol * sunI * min(D_GGX(rough, saturate(dot(N, sunH))) * Fs * 0.25 / ndv, 60.0) * sunUp * 0.5;
    float3 moonH = normalize(moonDir + V);
    float Fm = 0.02 + 0.98 * pow(1.0 - saturate(dot(V, moonH)), 5.0);
    spec += kMoonCol * moonI * min(D_GGX(rough, saturate(dot(N, moonH))) * Fm * 0.25 / ndv, 40.0) * saturate(moonDir.y * 8.0) * 0.6;
    spec *= misc.x * smoothstep(0.0, 0.14, ndv);
    // subsurface: light through thin crests toward the viewer
    float back = pow(saturate(dot(V, -normalize(sunDir + N * 0.4))), 3.0);
    float crest = saturate(wy / max(hsRef, 0.3) * 0.45 + 0.35);
    float3 sss = scatCol * sunCol * sunI * saturate(sunDir.y * 3.0) * (back * crest * sssAmt * 0.7 + 0.05 * sssAmt);
    sss += scatCol * amb * sssAmt * 0.12 * crest;
    float3 col = (body + sss) * (1.0 - F) + refl * F + spec;
    // foam
    float nz = vnoise(i.wpos.xz * 1.3) * 0.5 + vnoise(i.wpos.xz * 4.1 + 11.0) * 0.3 + vnoise(i.wpos.xz * 13.0 - 5.0) * 0.2;
    float f = saturate(foam * foamAmt * 1.3) * (0.45 + 0.7 * nz);
    f = smoothstep(0.2, 0.95, f);
    float3 foamLit = (amb * 1.1 + sunCol * sunI * 0.28 * saturate(dot(N, sunDir)) + kMoonCol * moonI * 0.4 * saturate(dot(N, moonDir))) * float3(0.93, 0.96, 1.0);
    col = lerp(col, foamLit, f * 0.92);
    // aerial fog toward the horizon colour
    float fogF = 1.0 - exp(-dist * fogDen);
    float3 hd = normalize(float3(-V.x, 0.0, -V.z));
    float3 fogC = SkyFull(float3(hd.x, 0.012, hd.z), false, 2);
    col = lerp(col, fogC, fogF);
    return col;
}

float4 PSWater(VSOut i) : SV_Target
{
    float3 Vv = camPos - i.wpos;
    float2 s = 0; float foam = 0;
    float4 b0 = tB0.Sample(sLin, i.xz0 / tileL.x);
    s += b0.xy; foam = b0.z;
    if (tileL.y > 0) { float4 b1 = tB1.Sample(sLin, i.xz0 / tileL.y + 0.37); s += b1.xy; foam = max(foam, b1.z * 0.85); }
    if (tileL.z > 0) { float4 b2 = tB2.Sample(sLin, i.xz0 / tileL.z + 0.71); s += b2.xy; foam = max(foam, b2.z * 0.5); }
    float3 N = normalize(float3(-s.x, 1.0, -s.y));
    return float4(WaterShade(i, Vv, N, foam, i.wpos.y), 1);
}

struct SkyOut { float4 pos : SV_Position; float2 ndc : TEXCOORD0; };
SkyOut VSSky(uint vid : SV_VertexID)
{
    float2 p = float2((float)((vid << 1) & 2), (float)(vid & 2));
    SkyOut o; o.ndc = p * 2.0 - 1.0; o.pos = float4(o.ndc, 1, 1); return o;
}
float4 PSSky(SkyOut i) : SV_Target
{
    float3 d = normalize(camF + camR * (i.ndc.x * tanH * aspect) + camU * (i.ndc.y * tanH));
    if (d.y < 0.0) d = normalize(float3(d.x, 0.004, d.z));
    return float4(SkyFull(d, true, 5), 1);
}

// ------------------------------------------------------------------ bloom + tonemap
SRV(Texture2D<float4>, srcTex, 0);
SRV(Texture2D<float4>, bloomQ, 1);
SRV(Texture2D<float4>, bloomS, 2);
UAV(RWTexture2D<float4>, dstTex, 0);

[numthreads(8, 8, 1)]
void CSDown(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)dirv.x || id.y >= (uint)dirv.y) return;
    float2 uv = (float2(id.xy) + 0.5) / dirv.xy;
    float2 sz; srcTex.GetDimensions(sz.x, sz.y);
    float2 tx = 1.0 / sz;
    float4 c0 = srcTex.SampleLevel(sLin, uv + tx * float2(-1, -1), 0);
    float4 c1 = srcTex.SampleLevel(sLin, uv + tx * float2(1, -1), 0);
    float4 c2 = srcTex.SampleLevel(sLin, uv + tx * float2(-1, 1), 0);
    float4 c3 = srcTex.SampleLevel(sLin, uv + tx * float2(1, 1), 0);
    float4 outc;
    if (dirv.z > 0.5)
    {
        // first level: soft threshold + Karis average so single hot pixels don't flicker
        float4 cs[4] = { c0, c1, c2, c3 };
        float3 acc = 0; float wsum = 0;
        for (int k = 0; k < 4; k++)
        {
            float3 c = min(cs[k].rgb, 64.0);
            float lum = dot(c, float3(0.299, 0.587, 0.114));
            float w = 1.0 / (1.0 + lum);
            acc += c * smoothstep(0.7, 3.5, lum) * w; wsum += w;
        }
        outc = float4(acc / wsum, 1);
    }
    else outc = (c0 + c1 + c2 + c3) * 0.25;
    dstTex[id.xy] = outc;
}

[numthreads(8, 8, 1)]
void CSBlur(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)dirv.x || id.y >= (uint)dirv.y) return;
    float2 uv = (float2(id.xy) + 0.5) / dirv.xy;
    float2 stp = float2(dirv.z, dirv.w) / dirv.xy;
    float3 acc = 0; float ws = 0;
    for (int i = -7; i <= 7; i++)
    {
        float w = exp(-(float)(i * i) / 18.0);
        acc += srcTex.SampleLevel(sLin, uv + stp * (float)i, 0).rgb * w; ws += w;
    }
    dstTex[id.xy] = float4(acc / ws, 1);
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
void CSPost(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float2 uv = (float2(id.xy) + 0.5) * res.zw;
    float3 c = srcTex[id.xy].rgb;
    float3 bl = bloomQ.SampleLevel(sLin, uv, 0).rgb * 0.5 + bloomS.SampleLevel(sLin, uv, 0).rgb * 0.9;
    c += bl * misc.z;
    c *= exposure;
    int tm = (int)(postParams.x + 0.5);
    float shoulder = max(postParams.y, 0.25);
    if (tm == 1)      c = AgxTonemap(c, shoulder);
    else if (tm == 2) c = HdrShoulderTonemap(c, shoulder);
    else              c = AcesTonemap(c * 0.9, shoulder);
    float lum = dot(c, float3(0.2126, 0.7152, 0.0722));
    c = lerp(lum.xxx, c, sky2.w);
    c = pow(max(c, 0.0), 1.0 / 2.2);
    float2 q = uv - 0.5;
    c *= 1.0 - misc.w * dot(q, q) * 1.6;
    float n = frac(sin(dot(float2(id.xy), float2(12.9898, 78.233))) * 43758.5453);
    c += (n - 0.5) / 255.0;
    dstTex[id.xy] = float4(saturate(c), 1);
}
