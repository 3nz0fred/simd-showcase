// Wind Tunnel: Cp reference, statistics, tracer particles, and final view composite.
SRV(Texture2D<float>,  refT,   1);     // 1x1: inflow pressure, the Cp reference
SRV(Texture2D<float4>, dyeT,   2);
SRV(Texture2D<float4>, trailT, 3);

UAV(RWTexture2D<float>,        outF,   0);
UAV(RWTexture2D<float4>,       outImg, 1);
UAV(RWStructuredBuffer<float4>, parts, 2);
UAV(RWStructuredBuffer<uint>,   accum, 3);
UAV(RWStructuredBuffer<float4>, rows,  4);
UAV(RWStructuredBuffer<uint>,   stat,  5);

// ---------------------------------------------------------------- reference pressure, statistics
// Mean pressure of the fluid in a column just behind the inflow: the free-stream value Cp is measured from.
[numthreads(1, 1, 1)] void CSRef(uint3 id : SV_DispatchThreadID)
{
    float s = 0, n = 0;
    [loop] for (int y = 0; y < gridH; ++y) {
        int2 c = int2(6, y);
        if (maskT[c] < 0.5) { s += presT[c]; n += 1; }
    }
    outF[int2(0, 0)] = n > 0 ? s / n : 0.0;
}

[numthreads(8, 8, 1)] void CSAvgCp(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)gridW || id.y >= (uint)gridH) return;
    int2 q = id.xy;
    float cp = maskT[q] > 0.5 ? 0.0 : (presT[q] - refT[int2(0, 0)]) * cpScale;
    outF[q] = lerp(outF[q], cp, avgAlpha);
}

// One thread per row: divergence, grid-scale noise, pressure force on the obstacles, outflow backflow.
[numthreads(1, 1, 1)] void CSRowStats(uint3 id : SV_DispatchThreadID)
{
    int y = id.y;
    if (y >= gridH) return;
    float ds = 0, dm = 0, n = 0, fx = 0, fy = 0, ns = 0, vm = 0, back = 0;
    [loop] for (int x = 0; x < gridW; ++x) {
        int2 q = int2(x, y);
        if (maskT[q] > 0.5) continue;
        vm = max(vm, length(V(q)));
        float d = Uf(x + 1, y) - Uf(x, y) + Vf(x, y + 1) - Vf(x, y);
        if (x >= 3) {
            ds += d * d; dm = max(dm, abs(d)); n += 1;
            // grid-scale wiggle of the stored velocity
            float2 lap = 0.25 * float2(Uf(x + 1, y) + Uf(x - 1, y) + Uf(x, y + 1) + Uf(x, y - 1),
                                       Vf(x + 1, y) + Vf(x - 1, y) + Vf(x, y + 1) + Vf(x, y - 1)) - float2(Uf(x, y), Vf(x, y));
            if (x < gridW - 1) ns += dot(lap, lap);
        }
        // force on the solid: the pressure of every fluid cell that touches it, pointing into it
        float p = (presT[q] - refT[int2(0, 0)]) * cpScale;
        if (x + 1 < gridW && maskT[q + int2(1, 0)] > 0.5) fx += p;
        if (x > 0 && maskT[q - int2(1, 0)] > 0.5) fx -= p;
        if (y + 1 < gridH && maskT[q + int2(0, 1)] > 0.5) fy += p;
        if (y > 0 && maskT[q - int2(0, 1)] > 0.5) fy -= p;
        if (x == gridW - 1) back = max(back, -Uf(gridW, y));
    }
    rows[y * 3 + 0] = float4(ds, dm, n, vm);
    rows[y * 3 + 1] = float4(fx, fy, ns, back);
    rows[y * 3 + 2] = float4(0, 0, 0, 0);
}

[numthreads(1, 1, 1)] void CSSumStats(uint3 id : SV_DispatchThreadID)
{
    float ds = 0, dm = 0, n = 0, fx = 0, fy = 0, ns = 0, vm = 0, back = 0;
    [loop] for (int y = 0; y < gridH; ++y) {
        float4 a = rows[y * 3 + 0], b = rows[y * 3 + 1];
        ds += a.x; dm = max(dm, a.y); n += a.z; vm = max(vm, a.w);
        fx += b.x; fy += b.y; ns += b.z; back = max(back, b.w);
    }
    float U = max(inflow, 1e-3);
    n = max(n, 1.0);
    int2 pc = int2(probeCellX, probeCellY);
    float2 pv = V(pc);
    float pp = maskT[pc] > 0.5 ? 0.0 : (presT[pc] - refT[int2(0, 0)]) * cpScale;
    int2 wake = int2(gridW * 55 / 100, gridH * 45 / 100);
    float f[16] = { vm / U, refT[int2(0, 0)], sqrt(ds / n) / U, dm / U,
                    fx / frontal, -fy / frontal, sqrt(ns / n) / U, back / U,     // screen y points down: lift is -fy
                    pv.x / U, pv.y / U, pp, auxT[pc],
                    time, V(wake).y / U, 0, 0 };
    [unroll] for (int i = 0; i < 16; ++i) stat[i] = asuint(f[i]);
}

// ---------------------------------------------------------------- particles
void Respawn(uint i, out float4 p, bool anywhere)
{
    uint h0 = Hash(i * 2654435761u + (uint)partSeed * 977u + 17u);
    uint h1 = Hash(h0 + 0x9e3779b9u);
    uint h2 = Hash(h1 + 0x85ebca6bu);
    float y = Rnd(h1) * gridH;
    float x = anywhere ? Rnd(h0) * gridW : Rnd(h0) * 3.0;
    p = float4(x, y, partLife * (0.35 + 0.9 * Rnd(h2)), y / gridH);
}

[numthreads(64, 1, 1)] void CSPartInit(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)partCount) return;
    float4 p; Respawn(id.x, p, true);
    parts[id.x] = p;
}

[numthreads(256, 1, 1)] void CSClearAccum(uint3 id : SV_DispatchThreadID)
{
    uint total = (uint)outW * (uint)outH * 2u;
    if (id.x < total) accum[id.x] = 0;
}

void Splat(int2 p, float w, float t)
{
    if (p.x < 0 || p.y < 0 || p.x >= outW || p.y >= outH) return;
    uint a = (uint)(w * partGain * 256.0);
    if (a == 0) return;
    uint idx = ((uint)p.y * (uint)outW + (uint)p.x) * 2;
    InterlockedAdd(accum[idx], a);
    InterlockedAdd(accum[idx + 1], (uint)(w * partGain * 256.0 * t));
}

[numthreads(64, 1, 1)] void CSPartStep(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)partCount) return;
    float4 p = parts[id.x];
    float2 pos = p.xy;
    float2 v = Vel(velT, pos);
    float2 vm = Vel(velT, pos + 0.5 * v * partDt);
    pos += vm * partDt;
    p.z -= partDt;
    if (periodic) pos.y = pos.y - floor(pos.y / gridH) * gridH;
    bool dead = p.z <= 0 || pos.x >= gridW || pos.x < 0 || pos.y < 0 || pos.y >= gridH;
    if (!dead && maskT.SampleLevel(sC, pos / float2(gridW, gridH), 0) > 0.5) dead = true;
    if (dead) { Respawn(id.x + (uint)(frameNo * 7919.0), p, false); pos = p.xy; }
    p.xy = pos;
    parts[id.x] = p;

    float t;
    if (partColorMode == 0) t = saturate((length(vm) / (inflow + 1e-3) - 0.3) * 0.9);
    else if (partColorMode == 1) t = p.w;
    else { float c = auxT.SampleLevel(sC, pos / float2(gridW, gridH), 0); t = 0.5 + 0.5 * tanh(c * vortScale * 0.7); }

    float2 sp = pos / float2(gridW, gridH) * float2(outW, outH) - 0.5;
    int2 i0 = (int2)floor(sp);
    float s2 = partSigma * partSigma;
    float norm = 1.0 / (6.2831853 * s2);
    int R = (int)ceil(partSigma * 2.0);
    for (int j = 1 - R; j <= R; ++j) for (int i = 1 - R; i <= R; ++i) {
        int2 c = i0 + int2(i, j);
        float2 d = (float2)c - sp;
        float w = exp(-dot(d, d) / (2.0 * s2)) * norm;
        Splat(c, w, t);
    }
}

[numthreads(8, 8, 1)] void CSTrail(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)outW || id.y >= (uint)outH) return;
    uint idx = (id.y * (uint)outW + id.x) * 2;
    float c = accum[idx] / 256.0;
    float3 add = float3(0, 0, 0);
    if (c > 0.0) { float t = saturate((accum[idx + 1] / 256.0) / c); add = PalS(t).rgb * c; }
    accum[idx] = 0;
    accum[idx + 1] = 0;
    float3 prev = trailT[id.xy].rgb;
    outImg[id.xy] = float4(prev * trailDecay + add * ((1.0 - trailDecay) * 8.0), 1.0);
}

// ---------------------------------------------------------------- display
float3 Tone(float3 d) { return d / (1.0 + 0.3 * d) * 1.05; }
float NoiseAt(float2 p, float seed)
{
    uint2 c = (uint2)(int2)floor(p);
    return Rnd(Hash(c.x * 73856093u ^ c.y * 19349663u ^ (uint)seed));
}

// Animated line integral convolution of white noise along the velocity field.
float LIC(float2 p0)
{
    const float h = 0.45;
    int L = (int)licLen;
    float acc = NoiseAt(p0 * 2.0, 7.0), wsum = 1.0;
    [loop] for (int dir = 0; dir < 2; ++dir) {
        float2 p = p0;
        float sg = dir == 0 ? 1.0 : -1.0;
        [loop] for (int i = 1; i <= L; ++i) {
            float2 v = Vel(velT, p);
            float l = length(v);
            if (l < 1e-2) break;
            p += sg * v / l * h;
            if (p.x < 0 || p.x >= gridW) break;
            if (!periodic && (p.y < 0 || p.y >= gridH)) break;
            if (maskT.SampleLevel(sC, p / float2(gridW, gridH), 0) > 0.5) break;
            float s = i * h;
            float hann = 0.5 + 0.5 * cos(3.14159265 * (float)i / (float)(L + 1));
            float w = hann * (0.55 + 0.45 * cos(6.2831853 * (sg * s / licWave - time * 0.9)));
            acc += w * NoiseAt(p * 2.0, 7.0); wsum += w;
        }
    }
    return acc / max(wsum, 1e-3);
}

float3 View(float2 uv, float2 cellp, float3 bg)
{
    float3 col = bg;
    if (view == 0) {
        float3 d = dyeT.SampleLevel(sC, uv, 0).rgb;
        float2 px = 1.0 / float2(outW, outH);
        float3 g = float3(0, 0, 0);
        if (glow > 0.0) {
            [unroll] for (int k = 0; k < 4; ++k) {
                float a = k * 1.5707963 + 0.7;
                float2 o = float2(cos(a), sin(a));
                g += dyeT.SampleLevel(sC, uv + o * px * 7.0, 0).rgb + dyeT.SampleLevel(sC, uv + o * px * 16.0, 0).rgb;
            }
            g *= 0.125;
        }
        col += Tone(d * expo) + glow * Tone(g * expo) * 0.55;
    } else if (view == 1) {
        float a = dyeT.SampleLevel(sC, uv, 0).a;
        float l = 1.0 - exp(-a * expo * 1.3);
        float3 tint = PalS(0.12 + 0.8 * l).rgb;
        col += lerp(float3(1, 1, 1) * 0.9, tint, 0.5) * l * 1.25;
        if (glow > 0.0) {
            float2 px = 1.0 / float2(outW, outH);
            float ga = 0;
            [unroll] for (int k = 0; k < 4; ++k) { float an = k * 1.5707963 + 0.7; ga += dyeT.SampleLevel(sC, uv + float2(cos(an), sin(an)) * px * 12.0, 0).a; }
            col += tint * (1.0 - exp(-ga * 0.25 * expo)) * glow * 0.3;
        }
    } else if (view == 2) {
        float2 v = Vel(velT, cellp);
        float s = length(v) / (inflow + 1e-3);
        float t = saturate(s * 0.5 * expo);
        col = lerp(col, PalS(t).rgb * (0.2 + 0.95 * t), smoothstep(0.0, 0.06, s));
    } else if (view == 3) {
        float w = auxT.SampleLevel(sC, uv, 0);
        float k = tanh(w * vortScale * expo);
        col += PalS(0.5 + 0.5 * k).rgb * pow(abs(k), 0.75) * 1.25;
    } else if (view == 4) {
        // Pressure coefficient against the inflow, on a symmetric blue / red scale: free stream is the background.
        // Slot 5 (presT) carries cpAvg when cpAvg != 0, and instantaneous pressure otherwise.
        float cp = 0;
        if (cpAvg != 0) cp = presT.SampleLevel(sC, uv, 0);
        else cp = (presT.SampleLevel(sC, uv, 0) - refT[int2(0, 0)]) * cpScale;
        float k = clamp(cp * expo / max(cpRange, 0.05), -1.0, 1.0);
        float3 cs = float3(0.15, 0.5, 1.0), cp2 = float3(1.0, 0.28, 0.2);
        col += (k < 0 ? cs : cp2) * pow(abs(k), 0.8) * 1.3;
    } else if (view == 5) {
        float3 tr = trailT.SampleLevel(sC, uv, 0).rgb * expo;
        col += tr / (1.0 + 0.5 * tr) * 1.15;
    } else {
        float n = LIC(cellp);
        float2 v = Vel(velT, cellp);
        float s = length(v) / (inflow + 1e-3);
        float lum = saturate((n - 0.5) * 3.0 * expo + 0.5);
        float3 c = PalS(saturate(s * 0.5)).rgb;
        col += c * lum * lum * (0.15 + 0.95 * smoothstep(0.0, 0.1, s)) * 1.3;
    }
    if (partOverlay && view != 5) {
        float3 tr = trailT.SampleLevel(sC, uv, 0).rgb;
        col += tr / (1.0 + 0.5 * tr) * 1.05;
    }
    return col;
}

[numthreads(8, 8, 1)] void CSDisplay(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)outW || id.y >= (uint)outH) return;
    float2 uv = (id.xy + 0.5) / float2(outW, outH);
    float2 cellp = uv * float2(gridW, gridH);
    float3 bg0 = float3(bgR, bgG, bgB);
    float3 bg = lerp(bg0, bg0 * 1.45 + 0.004, uv.y);
    float3 col = View(uv, cellp, bg);

    // obstacles: dark body with a lit neon rim
    float m = maskT.SampleLevel(sC, uv, 0);
    float2 e = 1.5 / float2(gridW, gridH);
    float2 g = float2(maskT.SampleLevel(sC, uv + float2(e.x, 0), 0) - maskT.SampleLevel(sC, uv - float2(e.x, 0), 0),
                      maskT.SampleLevel(sC, uv + float2(0, e.y), 0) - maskT.SampleLevel(sC, uv - float2(0, e.y), 0));
    float rim = saturate(length(g) * 1.4);
    float3 body = lerp(float3(0.05, 0.06, 0.13), float3(0.10, 0.09, 0.22), uv.y) + 0.05 * float3(0.24, 0.88, 1.0) * (1.0 - uv.x);
    col = lerp(col, body, smoothstep(0.2, 0.7, m));
    float lit = 0.5 + 0.5 * dot(normalize(g + 1e-5), float2(0.6, 0.8));
    col += rim * lerp(float3(0.54, 0.49, 1.0), float3(0.24, 0.88, 1.0), lit) * 0.85 * rimGlow;

    float vg = uv.x * (1 - uv.x) * uv.y * (1 - uv.y) * 16.0;
    col *= 0.72 + 0.28 * pow(max(vg, 1e-4), 0.25);
    col = pow(max(col, 0), 0.95);
    float n = Rnd(Hash(id.x * 1973u + id.y * 9277u + (uint)frameNo * 26699u));
    col += (n - 0.5) / 255.0;
    outImg[id.xy] = float4(saturate(col), 1.0);
}
