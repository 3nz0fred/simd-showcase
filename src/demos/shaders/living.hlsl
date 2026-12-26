cbuffer P : register(b0)
{
    float2 res; uint nAgents; uint frame;
    float sa; float sd; float turn; float speed;
    float swirl; float dep; float decay; float diff;
    uint nSpec; uint heading; uint initMode; uint mode;
    float jitter; float depBoost; float foodAmt; float time;
    float4 w0; float4 w1; float4 w2;
    float4 brushA; float4 brushB; float4 brushC;
    float exposure; float glow; float kick; float treble;
    float3 bg; float invert;
    float3 invMean; float bump;
    float spec; float lightAng; float rdF; float rdK;
    float rdDu; float rdDv; float rdDt; float grad;
    float4 specT;
    float aspect; uint seed; float p0; float p1;
};

struct Agent { float2 p; float a; uint s; };

UAV(RWStructuredBuffer<Agent>, agents, 0);
UAV(RWStructuredBuffer<uint>, depb, 1);
UAV(RWTexture2D<float4>, trailOut, 2);
UAV(RWTexture2D<float4>, outImg, 3);
UAV(RWTexture2D<float2>, rdOut, 4);
SRV(Texture2D<float4>, trail, 0);
SRV(Texture2D<float4>, palTex, 1);
SRV(Texture2D<float2>, rdSrc, 2);
SamplerState sClamp : register(s0);
SamplerState sWrap : register(s2);

uint hsh(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }
float rnd(inout uint s) { s = hsh(s); return (s & 0xffffffu) / 16777216.0; }
float hash21(float2 p) { return frac(sin(dot(p, float2(12.9898, 78.233))) * 43758.5453); }
float3 pal(float t) { return palTex.SampleLevel(sClamp, float2(saturate(t), 0.5), 0).rgb; }

[numthreads(256, 1, 1)]
void CSClearDep(uint3 id : SV_DispatchThreadID)
{
    uint n = (uint)res.x * (uint)res.y * 4u;
    if (id.x < n) depb[id.x] = 0;
}

[numthreads(256, 1, 1)]
void CSAgentInit(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= nAgents) return;
    uint s = hsh(id.x * 747796405u + seed * 2891336453u + 17u);
    float x = rnd(s), y = rnd(s), a = rnd(s) * 6.2831853;
    float2 p = float2(x, y) * res;
    if (initMode == 1) {            // galaxy disc, orbiting
        float th = rnd(s) * 6.2831853, rr = 0.05 + 0.34 * sqrt(rnd(s));
        p = float2(0.5 + rr * cos(th) / aspect, 0.5 + rr * sin(th)) * res;
        a = th + 1.5707963 + (rnd(s) - 0.5) * 0.6;
    } else if (initMode == 2) {     // ring facing inwards
        float th = rnd(s) * 6.2831853, rr = 0.30 + 0.03 * rnd(s);
        p = float2(0.5 + rr * cos(th) / aspect, 0.5 + rr * sin(th)) * res;
        a = th + 3.1415927 + (rnd(s) - 0.5) * 0.5;
    } else if (initMode == 3) {     // central blob
        float th = rnd(s) * 6.2831853, rr = 0.12 * sqrt(rnd(s));
        p = float2(0.5 + rr * cos(th) / aspect, 0.5 + rr * sin(th)) * res;
    }
    Agent g; g.p = p; g.a = a; g.s = (nSpec > 1) ? (id.x % nSpec) : 0;
    agents[id.x] = g;
}

float sense(float2 p, float a, float4 wv)
{
    float4 t = trail.SampleLevel(sWrap, (p + float2(cos(a), sin(a)) * sd) / res, 0);
    return dot(t.rgb, wv.xyz) - t.a * 40.0;
}

[numthreads(256, 1, 1)]
void CSAgent(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= nAgents) return;
    Agent g = agents[id.x];
    float2 p = g.p; float ang = g.a;
    uint h = hsh(id.x * 1973u + frame * 26699u + 1u);
    float r = (h & 0xffffu) / 65535.0;
    float r2 = (hsh(h) & 0xffffu) / 65535.0;
    float4 wv = (g.s == 0) ? w0 : ((g.s == 1) ? w1 : w2);
    float f = sense(p, ang, wv), fl = sense(p, ang + sa, wv), fr = sense(p, ang - sa, wv);
    if (f > fl && f > fr) { }
    else if (f < fl && f < fr) ang += ((r < 0.5) ? -1.0 : 1.0) * turn * (0.5 + 0.5 * r2);
    else if (fl > fr) ang += turn * (0.6 + 0.4 * r2);
    else if (fr > fl) ang -= turn * (0.6 + 0.4 * r2);
    ang += jitter * (r2 - 0.5) * 2.0;
    if (swirl > 0.0) {
        float2 c = (p / res - 0.5) * float2(aspect, 1.0);
        float tg = atan2(c.y, c.x) + 1.5707963;
        ang += swirl * sin(tg - ang);
    }
    float2 np = p + float2(cos(ang), sin(ang)) * speed;
    np -= floor(np / res) * res;
    if (trail.SampleLevel(sWrap, np / res, 0).a > 0.35) { np = p; ang = r * 6.2831853; }
    ang = ang - floor(ang / 6.2831853) * 6.2831853;
    g.p = np; g.a = ang;
    agents[id.x] = g;

    int2 ip = clamp(int2(np), int2(0, 0), int2(res) - 1);
    uint b = (uint(ip.y) * uint(res.x) + uint(ip.x)) * 4u;
    uint amt = (uint)(dep * depBoost * 256.0);
    if (mode == 1) {
        InterlockedAdd(depb[b + g.s], amt);
    } else {
        InterlockedAdd(depb[b], amt);
        if (heading != 0) {
            InterlockedAdd(depb[b + 1], (uint)(amt * (0.5 + 0.5 * cos(ang))));
            InterlockedAdd(depb[b + 2], (uint)(amt * (0.5 + 0.5 * sin(ang))));
        }
    }
}

[numthreads(8, 8, 1)]
void CSDiffuse(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    int2 sz = int2(res), ip = int2(id.xy);
    float4 c = trail.Load(int3(ip, 0));
    float3 s = 0;
    [unroll] for (int dy = -1; dy <= 1; dy++)
        [unroll] for (int dx = -1; dx <= 1; dx++)
            s += trail.Load(int3((ip + int2(dx, dy) + sz) % sz, 0)).rgb;
    s /= 9.0;
    uint b = (uint(ip.y) * uint(sz.x) + uint(ip.x)) * 4u;
    float3 d = float3(depb[b], depb[b + 1], depb[b + 2]) * (1.0 / 256.0);
    depb[b] = 0; depb[b + 1] = 0; depb[b + 2] = 0;
    float3 v = lerp(c.rgb, s, diff) * (1.0 - decay) + d;
    float a = c.a;
    if (brushB.w > 0.5) {
        float2 pc = float2(ip) + 0.5, A = brushA.xy, ab = brushA.zw - brushA.xy;
        float t = saturate(dot(pc - A, ab) / max(dot(ab, ab), 1e-4));
        float w = 1.0 - smoothstep(0.55, 1.0, length(pc - (A + ab * t)) / brushB.x);
        int tool = (int)brushB.y;
        if (tool == 0) v += brushC.xyz * foodAmt * w;
        else if (tool == 1) { if (w > 0.3) { a = 1.0; v = 0; } }
        else { v *= 1.0 - w; if (w > 0.3) a = 0.0; }
    }
    v *= (1.0 - a);
    trailOut[ip] = float4(max(v, 0.0), a);
}

[numthreads(8, 8, 1)]
void CSSlimeDisp(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float2 uv = (float2(id.xy) + 0.5) / res, px = 1.0 / res;
    float4 t = trail.SampleLevel(sWrap, uv, 0);
    float3 bl = 0;
    [unroll] for (int i = 0; i < 8; i++) {
        float an = float(i) * 0.785398;
        float2 d = float2(cos(an), sin(an)) * px;
        bl += trail.SampleLevel(sWrap, uv + d * 4.0, 0).rgb + trail.SampleLevel(sWrap, uv + d * 11.0, 0).rgb * 0.8;
    }
    bl *= 1.0 / 14.4;
    float K = exposure * (1.0 + 0.35 * kick);
    float3 col = 0, bcol = 0;
    float xmax = 0;
    if (mode == 1) {
        for (uint s = 0; s < nSpec; s++) {
            float3 cs = pal(specT[s]);
            float x = 1.0 - exp(-t[s] * invMean[s] * K);
            float xb = 1.0 - exp(-bl[s] * invMean[s] * K * 0.9);
            col += cs * (x * 1.25) + float3(1.0, 0.97, 0.95) * pow(x, 4.0) * 0.30;
            bcol += cs * xb * xb * 0.9;
            xmax = max(xmax, x);
        }
    } else {
        float x = 1.0 - exp(-t.r * invMean.x * K);
        float xb = 1.0 - exp(-bl.r * invMean.x * K * 0.9);
        float3 base;
        if (heading != 0) {
            float r1 = max(t.r, 1e-4);
            float2 hv = float2(2.0 * t.g / r1 - 1.0, 2.0 * t.b / r1 - 1.0);
            base = pal(0.12 + 0.88 * (atan2(hv.y, hv.x) / 6.2831853 + 0.5));
            col = base * (pow(x, 0.85) * 1.5) + float3(1.0, 0.97, 0.95) * smoothstep(0.8, 1.0, x) * 0.3;
            bcol = base * xb * xb * 0.9;
        } else {
            base = pal(x);
            col = base * (pow(x, 0.7) * 1.35) + float3(1.0, 0.97, 0.95) * smoothstep(0.82, 1.0, x) * 0.35;
            bcol = pal(xb * 0.9) * xb * xb * 0.9;
        }
        xmax = x;
    }
    col += bcol * glow;
    col *= 1.0 + treble * 0.45 * (hash21(float2(id.xy) + frame * 0.37) - 0.35) * saturate(xmax * 2.0);
    float3 wallCol = pal(0.35) * 0.18 + 0.045;
    float edge = saturate(t.a - trail.SampleLevel(sWrap, uv + px * float2(2.0, 2.0), 0).a) * 1.5;
    col = lerp(col, wallCol + pal(0.8) * edge * 0.5, t.a);
    float2 q = uv - 0.5; col *= 1.0 - 0.55 * dot(q, q);
    col *= 1.0 + 0.3 * kick;
    col = col / (1.0 + 0.15 * col);
    col += bg;
    if (invert > 0.5) col = 1.0 - saturate(col);
    col += (hash21(float2(id.xy)) - 0.5) / 255.0;
    outImg[id.xy] = float4(max(col, 0.0), 1);
}

[numthreads(8, 8, 1)]
void CSRdInit(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float u = 1, v = 0;
    uint2 cell = id.xy / 24u;
    uint s = hsh(cell.x * 92837111u ^ (cell.y * 689287499u) ^ (seed * 2654435761u));
    if (rnd(s) < 0.6) {
        float2 c = (float2(cell) + 0.2 + 0.6 * float2(rnd(s), rnd(s))) * 24.0;
        float r = 3.0 + rnd(s) * 5.0;
        if (length(float2(id.xy) + 0.5 - c) < r) { u = 0.5 + 0.05 * rnd(s); v = 1; }
    }
    rdOut[id.xy] = float2(u, v);
}

[numthreads(8, 8, 1)]
void CSRdStep(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    int2 sz = int2(res), ip = int2(id.xy);
#define T(dx, dy) rdSrc.Load(int3((ip + int2(dx, dy) + sz) % sz, 0))
    float2 c = T(0, 0);
    float2 lap = (T(1, 0) + T(-1, 0) + T(0, 1) + T(0, -1)) * 0.2 + (T(1, 1) + T(-1, 1) + T(1, -1) + T(-1, -1)) * 0.05 - c;
    float2 uv = (float2(ip) + 0.5) / res;
    float F = rdF + grad * (uv.x - 0.5) * 0.03, Kk = rdK + grad * (uv.y - 0.5) * 0.012;
    float r = c.x * c.y * c.y;
    float du = rdDu * lap.x - r + F * (1.0 - c.x);
    float dv = rdDv * lap.y + r - (F + Kk) * c.y;
    float2 n = clamp(c + rdDt * float2(du, dv), 0.0, 1.0);
    if (brushB.w > 0.5) {
        float2 pc = float2(ip) + 0.5, A = brushA.xy, ab = brushA.zw - brushA.xy;
        float t = saturate(dot(pc - A, ab) / max(dot(ab, ab), 1e-4));
        float w = 1.0 - smoothstep(0.55, 1.0, length(pc - (A + ab * t)) / brushB.x);
        float2 tgt = (brushB.y > 0.5) ? float2(1.0, 0.0) : float2(0.5, 1.0);
        n = lerp(n, tgt, w);
    }
    rdOut[id.xy] = n;
}

static int2 SZ;
float vAt(int2 i) { return rdSrc.Load(int3(((i % SZ) + SZ) % SZ, 0)).y; }
float hgt(float2 p)
{
    float2 q = p - 0.5; int2 i = (int2)floor(q); float2 f = frac(q);
    float a = vAt(i), b = vAt(i + int2(1, 0)), c = vAt(i + int2(0, 1)), d = vAt(i + int2(1, 1));
    return smoothstep(0.0, 0.4, lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y));
}

[numthreads(8, 8, 1)]
void CSRdDisp(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    SZ = int2(res);
    float2 p = float2(id.xy) + 0.5, uv = p / res;
    float h = hgt(p);
    float2 g = float2(hgt(p + float2(1, 0)) - hgt(p - float2(1, 0)), hgt(p + float2(0, 1)) - hgt(p - float2(0, 1))) * 0.5;
    float3 n = normalize(float3(-g * bump * (1.0 + 0.7 * kick), 1.0));
    float3 L = normalize(float3(cos(lightAng) * 0.62, -sin(lightAng) * 0.62, 0.7));
    float3 V = float3(0, 0, 1), Hv = normalize(L + V);
    float diffz = max(dot(n, L), 0.0);
    float sp = pow(max(dot(n, Hv), 0.0), 70.0), sp2 = pow(max(dot(n, Hv), 0.0), 12.0);
    float3 dark = bg * 0.6 + 0.012;
    float3 base = lerp(dark, pal(0.12 + 0.88 * h), smoothstep(0.0, 0.45, h));
    float edge = smoothstep(0.0, 0.22, length(g) * bump * 0.5);
    float3 rr = reflect(-V, n);
    float3 env = lerp(pal(0.12) * 0.5, pal(0.95), smoothstep(-0.5, 0.8, rr.y)) + pal(0.4) * pow(max(rr.x, 0.0), 2.0);
    float fres = pow(1.0 - max(n.z, 0.0), 1.5);
    float3 col = base * (0.28 + diffz);
    col += pal(0.3) * edge * 0.45;
    col += env * fres * 0.9;
    float shim = 1.0 + treble * 0.8 * hash21(float2(id.xy) * 0.37 + frame * 0.11);
    col += float3(1.0, 0.97, 1.0) * sp * 1.3 * spec * shim + pal(0.7) * sp2 * 0.12 * h * spec;
    float halo = 0;
    [unroll] for (int i = 0; i < 8; i++) {
        float an = float(i) * 0.785398;
        halo += hgt(p + float2(cos(an), sin(an)) * 7.0) + hgt(p + float2(cos(an), sin(an)) * 16.0) * 0.6;
    }
    col += pal(0.6) * (halo / 12.8) * glow * 0.35;
    col *= exposure;
    float2 q = uv - 0.5; col *= 1.0 - 0.5 * dot(q, q);
    col *= 1.0 + 0.3 * kick;
    col = col / (1.0 + 0.12 * col);
    if (invert > 0.5) col = 1.0 - saturate(col);
    col += (hash21(float2(id.xy)) - 0.5) / 255.0;
    outImg[id.xy] = float4(max(col, 0.0), 1);
}
