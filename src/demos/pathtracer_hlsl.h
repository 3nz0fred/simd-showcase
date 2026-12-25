#pragma once
// HLSL for the path tracer demo, as raw strings (each piece kept under the MSVC literal limit and joined at runtime).
namespace PathTracerHlsl {

inline constexpr const char* kCommon = R"HLSL(
#define PI 3.14159265359
#define TMIN 1e-4
#define OFFS 2e-3

struct Obj { float4 p0; float4 p1; float4 p2; float4 m0; float4 m1; float4 m2; float4 m3; };
StructuredBuffer<Obj> objs : register(t0);
Texture2D<float4> prevAcc : register(t1);
RWTexture2D<float4> outAcc : register(u0);
RWTexture2D<float4> aovN : register(u1);
RWTexture2D<float4> aovA : register(u2);

cbuffer P : register(b0)
{
    float4 camPos;      // xyz, aperture radius
    float4 camF;        // forward, focus distance
    float4 camR;        // right * tanHalf * aspect
    float4 camU;        // up * tanHalf
    float4 resv;        // w, h, 1/w, 1/h
    float4 sunDirCos;   // xyz toward sun, cos(angular radius)
    float4 sunRad;      // sun radiance rgb
    float4 envA;        // zenith colour, intensity
    float4 envB;        // horizon colour, env mode
    float4 spec;        // spectral normalisation rgb, dispersion strength
    int4 i0;            // frame seed, spp this frame, max bounces, object count
    int4 i1;            // samples already accumulated, russian roulette, light count, sun on
    float4 prm;         // firefly clamp, sun select pmf, sun solid angle, view shift
    int4 lt0;           // light object indices 0..3
    int4 lt1;           // 4..7
};

static uint rs;
uint pcg(uint v) { uint s = v * 747796405u + 2891336197u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
float rnd() { rs = pcg(rs); return (float)(rs >> 8) * (1.0 / 16777216.0); }
float2 diskSample() { float r = sqrt(rnd()); float a = rnd() * 2.0 * PI; return float2(r * cos(a), r * sin(a)); }
float3 randUnit() { float z = rnd() * 2.0 - 1.0; float a = rnd() * 2.0 * PI; float r = sqrt(max(0.0, 1.0 - z * z)); return float3(r * cos(a), r * sin(a), z); }
float lum(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

void onb(float3 n, out float3 t, out float3 b)
{
    float s = n.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float bb = n.x * n.y * a;
    t = float3(1.0 + s * n.x * n.x * a, s * bb, -s * n.x);
    b = float3(bb, s + n.y * n.y * a, -n.y);
}

float3 sampleVNDF(float3 Ve, float a, float u1, float u2)
{
    float3 Vh = normalize(float3(a * Ve.x, a * Ve.y, Ve.z));
    float lensq = Vh.x * Vh.x + Vh.y * Vh.y;
    float3 T1 = lensq > 1e-8 ? float3(-Vh.y, Vh.x, 0.0) * rsqrt(lensq) : float3(1, 0, 0);
    float3 T2 = cross(Vh, T1);
    float r = sqrt(u1), phi = 2.0 * PI * u2;
    float t1 = r * cos(phi), t2 = r * sin(phi);
    float s = 0.5 * (1.0 + Vh.z);
    t2 = (1.0 - s) * sqrt(max(0.0, 1.0 - t1 * t1)) + s * t2;
    float3 Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * Vh;
    return normalize(float3(a * Nh.x, a * Nh.y, max(0.0, Nh.z)));
}

float gg(float x, float mu, float s1, float s2) { float t = (x - mu) / (x < mu ? s1 : s2); return exp(-0.5 * t * t); }
float3 specRGB(float l)
{
    float x = 1.056 * gg(l, 599.8, 37.9, 31.0) + 0.362 * gg(l, 442.0, 16.0, 26.7) - 0.065 * gg(l, 501.1, 20.4, 26.2);
    float y = 0.821 * gg(l, 568.8, 46.9, 40.5) + 0.286 * gg(l, 530.9, 16.3, 31.1);
    float z = 1.217 * gg(l, 437.0, 11.8, 36.0) + 0.681 * gg(l, 459.0, 26.0, 13.8);
    return max(float3(3.2406 * x - 1.5372 * y - 0.4986 * z, -0.9689 * x + 1.8758 * y + 0.0415 * z, 0.0557 * x - 0.2040 * y + 1.0570 * z), 0.0);
}

// ---- signed distance fields (unit-sized, centred at the origin) ----
float sdMandel(float3 p0)
{
    float3 p = p0.xzy;
    float3 z = p; float dr = 1.0, r2 = 0.0;
    [loop] for (int i = 0; i < 7; i++)
    {
        r2 = dot(z, z);
        if (r2 > 4.0) break;
        float rho2 = z.x * z.x + z.y * z.y;
        float invR = rsqrt(max(r2, 1e-24));
        float r4 = r2 * r2, r8 = r4 * r4;
        dr = (r8 * invR) * 8.0 * dr + 1.0;
        if (rho2 < 1e-12) { z = float3(0.0, 0.0, r8) + p; continue; }
        float invRho = rsqrt(rho2);
        float ct = z.z * invR, st = rho2 * invRho * invR;
        float ct2 = ct * ct - st * st, st2 = 2.0 * ct * st;
        float ct4 = ct2 * ct2 - st2 * st2, st4 = 2.0 * ct2 * st2;
        float ct8 = ct4 * ct4 - st4 * st4, st8 = 2.0 * ct4 * st4;
        float cp = z.x * invRho, sp = z.y * invRho;
        float cp2 = cp * cp - sp * sp, sp2 = 2.0 * cp * sp;
        float cp4 = cp2 * cp2 - sp2 * sp2, sp4 = 2.0 * cp2 * sp2;
        float cp8 = cp4 * cp4 - sp4 * sp4, sp8 = 2.0 * cp4 * sp4;
        z = r8 * float3(st8 * cp8, st8 * sp8, ct8) + p;
    }
    float r = sqrt(r2);
    return 0.5 * log(r) * r / dr;
}
float sdBox3(float3 p, float3 b) { float3 d = abs(p) - b; return min(max(d.x, max(d.y, d.z)), 0.0) + length(max(d, 0.0)); }
float sdMenger(float3 p)
{
    float d = sdBox3(p, float3(1, 1, 1));
    float s = 1.0;
    [unroll] for (int m = 0; m < 4; m++)
    {
        float3 q = p * s;
        float3 a = q - 2.0 * floor(q * 0.5) - 1.0;
        s *= 3.0;
        float3 r = abs(1.0 - 3.0 * abs(a));
        float da = max(r.x, r.y), db = max(r.y, r.z), dc = max(r.z, r.x);
        d = max(d, (min(da, min(db, dc)) - 1.0) / s);
    }
    return d;
}
float sdfEval(int kind, float3 p) { return kind == 0 ? sdMandel(p) : sdMenger(p); }

// ---- primitives. type: 0 sphere, 1 plane, 2 box, 3 quad, 4 disc, 5 sdf ----
bool hitObj(Obj o, float3 ro, float3 rd, float tmax, bool needNormal, out float t, out float3 n)
{
    t = 1e30; n = float3(0, 0, 0);
    int ty = (int)o.p0.w;
    float3 c = o.p0.xyz;
    if (ty == 0)
    {
        float r = o.p1.w;
        float3 oc = ro - c;
        float b = dot(oc, rd), cc = dot(oc, oc) - r * r, d = b * b - cc;
        if (d < 0.0) return false;
        float sq = sqrt(d), t0 = -b - sq, t1 = -b + sq;
        float tt = t0 > TMIN ? t0 : t1;
        if (tt <= TMIN || tt >= tmax) return false;
        t = tt; n = (ro + rd * tt - c) / r;
        return true;
    }
    if (ty == 1)
    {
        float3 nr = o.p1.xyz;
        float dn = dot(rd, nr);
        if (abs(dn) < 1e-6) return false;
        float tt = dot(c - ro, nr) / dn;
        if (tt <= TMIN || tt >= tmax) return false;
        t = tt; n = dn < 0.0 ? nr : -nr;
        return true;
    }
    if (ty == 2)
    {
        float a = o.p1.w, ca = cos(a), sa = sin(a);
        float3 h = o.p1.xyz;
        float3 q = ro - c;
        float3 rol = float3(ca * q.x - sa * q.z, q.y, sa * q.x + ca * q.z);
        float3 rdl = float3(ca * rd.x - sa * rd.z, rd.y, sa * rd.x + ca * rd.z);
        float3 inv = 1.0 / rdl;
        float3 t1 = (-h - rol) * inv, t2 = (h - rol) * inv;
        float3 tmn = min(t1, t2), tmx = max(t1, t2);
        float tn = max(max(tmn.x, tmn.y), tmn.z), tf = min(min(tmx.x, tmx.y), tmx.z);
        if (tn > tf || tf < TMIN) return false;
        float tt = tn > TMIN ? tn : tf;
        if (tt >= tmax) return false;
        float3 nl;
        if (tn > TMIN) nl = -sign(rdl) * step(tmn.yzx, tmn.xyz) * step(tmn.zxy, tmn.xyz);
        else nl = sign(rdl) * step(tmx.xyz, tmx.yzx) * step(tmx.xyz, tmx.zxy);
        t = tt; n = float3(ca * nl.x + sa * nl.z, nl.y, -sa * nl.x + ca * nl.z);
        return true;
    }
    if (ty == 3)
    {
        float3 ex = o.p1.xyz, ey = o.p2.xyz;
        float3 nn = normalize(cross(ex, ey));
        float dn = dot(rd, nn);
        if (abs(dn) < 1e-6) return false;
        float tt = dot(c - ro, nn) / dn;
        if (tt <= TMIN || tt >= tmax) return false;
        float3 p = ro + rd * tt - c;
        float u = dot(p, ex) / dot(ex, ex), v = dot(p, ey) / dot(ey, ey);
        if (u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0) return false;
        t = tt; n = nn;
        return true;
    }
    if (ty == 4)
    {
        float3 nn = o.p1.xyz;
        float dn = dot(rd, nn);
        if (abs(dn) < 1e-6) return false;
        float tt = dot(c - ro, nn) / dn;
        if (tt <= TMIN || tt >= tmax) return false;
        float3 p = ro + rd * tt - c;
        if (dot(p, p) > o.p2.w * o.p2.w) return false;
        t = tt; n = nn;
        return true;
    }
    // sdf
    {
        float s = o.p1.w; int kind = (int)o.p2.w;
        float R = s * (kind == 0 ? 1.20 : 1.75);
        float3 oc = ro - c;
        float b = dot(oc, rd), cc = dot(oc, oc) - R * R, d = b * b - cc;
        if (d < 0.0) return false;
        float sq = sqrt(d), tin = max(-b - sq, TMIN), tout = min(-b + sq, tmax);
        if (tin >= tout) return false;
        float invS = 1.0 / s;
        float3 roS = oc * invS;
        float ttS = tin * invS, toutS = tout * invS;
        int maxSteps = needNormal ? 128 : 64;
        float epsBase = needNormal ? 3e-4 : 9e-4;
        float epsSlope = needNormal ? 1.5e-4 : 3.5e-4;
        float stepFast = needNormal ? 0.90 : 0.95;
        float stepNear = needNormal ? 0.72 : 0.80;
        bool hit = false;
        [loop] for (int i = 0; i < maxSteps; i++)
        {
            float dd = sdfEval(kind, roS + rd * ttS);
            if (dd < epsBase + epsSlope * ttS) { hit = true; break; }
            float stepK = kind == 0 ? (dd > 0.08 ? stepFast : stepNear) : 0.95;
            ttS += dd * stepK;
            if (ttS > toutS) break;
        }
        if (!hit) return false;
        t = ttS * s;
        if (!needNormal) { n = float3(0, 1, 0); return true; }
        float3 p = roS + rd * ttS;
        const float e = 1.5e-3;
        float3 g = float3(1, -1, -1) * sdfEval(kind, p + float3(e, -e, -e)) + float3(-1, -1, 1) * sdfEval(kind, p + float3(-e, -e, e))
                 + float3(-1, 1, -1) * sdfEval(kind, p + float3(-e, e, -e)) + float3(1, 1, 1) * sdfEval(kind, p + float3(e, e, e));
        n = normalize(g);
        return true;
    }
}

int nearest(float3 ro, float3 rd, float tmax, bool anyHit, out float tt, out float3 nn)
{
    tt = tmax; nn = float3(0, 0, 0);
    int id = -1;
    int cnt = i0.w;
    [loop] for (int i = 0; i < cnt; i++)
    {
        float t; float3 n;
        if (hitObj(objs[i], ro, rd, tt, !anyHit, t, n)) { tt = t; nn = n; id = i; if (anyHit) break; }
    }
    return id;
}

float3 shadowRay(float3 ro, float3 rd, float dist)
{
    float3 vis = float3(1, 1, 1);
    [loop] for (int k = 0; k < 4; k++)
    {
        float t; float3 n;
        int id = nearest(ro, rd, dist, true, t, n);
        if (id < 0) return vis;
        Obj o = objs[id];
        if (o.m2.z > 0.5 && o.m1.w <= 0.0)
        {
            vis *= lerp(float3(1, 1, 1), o.m0.rgb, 0.6) * 0.93;
            ro += rd * (t + OFFS); dist -= t + OFFS;
            if (dist <= 0.0) return vis;
        }
        else return float3(0, 0, 0);
    }
    return float3(0, 0, 0);
}

float3 envColor(float3 d)
{
    int mode = (int)envB.w;
    if (mode == 0) return float3(0, 0, 0);
    if (mode == 1) return lerp(envB.rgb, envA.rgb, saturate(d.y * 0.5 + 0.5)) * envA.w;
    float3 c;
    if (d.y >= 0.0) c = lerp(envB.rgb, envA.rgb, pow(saturate(d.y), 0.45));
    else c = lerp(envB.rgb * 0.5, envB.rgb * 0.18, saturate(-d.y * 4.0));
    return c * envA.w;
}
)HLSL";

inline constexpr const char* kTrace = R"HLSL(
float G1(float nx, float a2) { return 2.0 * nx / (nx + sqrt(a2 + (1.0 - a2) * nx * nx)); }
float Dggx(float nh, float a2) { float d = nh * nh * (a2 - 1.0) + 1.0; return a2 / (PI * d * d); }

// BSDF value times cosine, and the mixture pdf (diffuse + GGX specular lobe selected with probability pS).
void evalBSDF(float3 n, float3 V, float3 L, float3 alb, float rough, float metal, float3 f0v, float pS, bool delta, out float3 fcos, out float pdf)
{
    float nl = saturate(dot(n, L)), nv = max(dot(n, V), 1e-4);
    float3 fd = (1.0 - metal) * alb * (nl / PI);
    pdf = (1.0 - pS) * nl / PI;
    float3 fs = float3(0, 0, 0);
    if (!delta)
    {
        float3 H = normalize(V + L);
        float nh = saturate(dot(n, H)), vh = saturate(dot(V, H));
        float a = rough * rough, a2 = a * a;
        float D = Dggx(nh, a2), g1v = G1(nv, a2);
        float3 F = f0v + (1.0 - f0v) * pow(1.0 - vh, 5.0);
        fs = D * g1v * G1(max(nl, 1e-4), a2) * F / (4.0 * nv);
        pdf += pS * g1v * D / (4.0 * nv);
    }
    fcos = fd + fs;
}

float3 radiance(float3 ro, float3 rd, bool first, uint2 px)
{
    float3 L = float3(0, 0, 0), T = float3(1, 1, 1);
    bool lastSpec = true; float lastPdf = 1.0;
    bool haveLam = false; float lamShift = 0.0;
    int maxB = i0.z;
    float sunPmf = prm.y;

    [loop] for (int b = 0; b <= maxB; b++)
    {
        float t; float3 ng;
        int id = nearest(ro, rd, 1e30, false, t, ng);
        if (id < 0)
        {
            L += T * envColor(rd);
            if (i1.w != 0 && dot(rd, sunDirCos.xyz) > sunDirCos.w)
            {
                float w = 1.0;
                if (!lastSpec) { float ps = sunPmf / prm.z; w = lastPdf * lastPdf / (lastPdf * lastPdf + ps * ps); }
                L += T * sunRad.rgb * w;
            }
            if (first && b == 0) { aovN[px] = float4(0, 0, 0, 1e5); aovA[px] = float4(0, 0, 0, 0); }
            break;
        }
        Obj o = objs[id];
        int ty = (int)o.p0.w;
        float3 p = ro + rd * t;
        float3 alb = o.m0.rgb; float rough = o.m0.w;
        float metal = o.m2.x, ior = o.m2.y, trans = o.m2.z, coat = o.m2.w;
        if (ty == 1 && o.m3.y > 0.0)
        {
            float2 cc = floor(p.xz * o.m3.y);
            float ch = fmod(abs(cc.x + cc.y), 2.0);
            alb *= lerp(1.0, 0.22, ch);
        }
        bool front = dot(rd, ng) < 0.0;
        if (o.m1.w > 0.0 && front)
        {
            float w = 1.0;
            if (!lastSpec && o.m3.w > 0.0)
            {
                float cosL = max(-dot(rd, ng), 1e-4);
                float pdfL = (1.0 - sunPmf) * o.m3.w * t * t / (cosL * o.m3.z);
                w = lastPdf * lastPdf / (lastPdf * lastPdf + pdfL * pdfL);
            }
            L += T * o.m1.rgb * o.m1.w * w;
        }
        if (first && b == 0)
        {
            bool nd = o.m1.w > 0.0 || trans > 0.5 || (rough < 0.12 && (metal > 0.5 || coat > 0.5));
            aovN[px] = float4(front ? ng : -ng, t);
            aovA[px] = float4(alb, nd ? -(float)(id + 1) : (float)(id + 1));
        }

        float3 V = -rd;
        float3 wi = rd; float3 offN = ng;
        bool scattered = false;
        bool glass = trans > 0.0 && rnd() < trans;

        if (glass)
        {
            if (b >= maxB) break;
            if (!haveLam && spec.w > 0.0)
            {
                haveLam = true;
                float lam = lerp(380.0, 700.0, rnd());
                T *= specRGB(lam) * spec.rgb;
                float lu = lam * 0.001;
                lamShift = spec.w * 0.05 * ((0.56 * 0.56) / (lu * lu) - 1.0);
            }
            float iorL = max(1.0, ior + lamShift);
            bool inside = !front;
            float3 nn = front ? ng : -ng;
            if (inside) T *= exp(log(clamp(alb, 0.02, 1.0)) * o.m3.x * t);
            float3 H = nn;
            if (rough > 0.02)
            {
                float3 tb, bb; onb(nn, tb, bb);
                float3 Vl = float3(dot(V, tb), dot(V, bb), dot(V, nn));
                float3 Hl = sampleVNDF(Vl, max(rough * rough, 1e-3), rnd(), rnd());
                H = tb * Hl.x + bb * Hl.y + nn * Hl.z;
            }
            float eta = inside ? iorL : 1.0 / iorL;
            float cosi = saturate(dot(V, H));
            float k = 1.0 - eta * eta * (1.0 - cosi * cosi);
            float F = 1.0;
            float cost = 0.0;
            if (k >= 0.0)
            {
                cost = sqrt(k);
                float rs_ = (eta * cosi - cost) / (eta * cosi + cost);
                float rp_ = (eta * cost - cosi) / (eta * cost + cosi);
                F = 0.5 * (rs_ * rs_ + rp_ * rp_);
            }
            bool refl = rnd() < F;
            if (refl) wi = reflect(rd, H); else wi = eta * rd + (eta * cosi - cost) * H;
            wi = normalize(wi);
            float side = dot(wi, nn);
            if (refl ? (side <= 0.0) : (side >= 0.0)) break;
            offN = side > 0.0 ? nn : -nn;
            lastSpec = true; scattered = true;
        }
        else
        {
            float3 n = front ? ng : -ng;
            float nv = max(dot(n, V), 1e-4);
            bool coatHit = false;
            if (coat > 0.0)
            {
                float Fc = 0.04 + 0.96 * pow(1.0 - nv, 5.0);
                if (rnd() < coat * Fc)
                {
                    if (b >= maxB) break;
                    wi = reflect(rd, n); offN = n; lastSpec = true; scattered = true; coatHit = true;
                }
            }
            if (!coatHit)
            {
                float3 f0v = lerp(float3(0.04, 0.04, 0.04), alb, metal);
                bool delta = rough < 0.03;
                float pS = lerp(0.25, 1.0, metal);
                float diffW = 1.0 - metal;

                // next-event estimation: one sample from the sun or an area light, MIS-weighted against BSDF sampling
                if ((!delta || diffW > 0.01) && (i1.z > 0 || i1.w != 0))
                {
                    float3 wl = float3(0, 0, 0), Le = float3(0, 0, 0);
                    float dist = 1e5, pdfL = 0.0;
                    if (rnd() < sunPmf)
                    {
                        float3 sd = sunDirCos.xyz, tb, bb; onb(sd, tb, bb);
                        float cz = 1.0 - rnd() * (1.0 - sunDirCos.w);
                        float sz = sqrt(max(0.0, 1.0 - cz * cz)), ph = 2.0 * PI * rnd();
                        wl = normalize(tb * (sz * cos(ph)) + bb * (sz * sin(ph)) + sd * cz);
                        Le = sunRad.rgb; pdfL = sunPmf / prm.z;
                    }
                    else
                    {
                        float r2 = rnd(), acc = 0.0; int li = lt0.x;
                        int ltA[8] = { lt0.x, lt0.y, lt0.z, lt0.w, lt1.x, lt1.y, lt1.z, lt1.w };
                        [loop] for (int k = 0; k < i1.z; k++)
                        {
                            int idx = ltA[k];
                            li = idx; acc += objs[idx].m3.w;
                            if (r2 < acc) break;
                        }
                        Obj lo = objs[li];
                        int lty = (int)lo.p0.w;
                        float3 pl, nl_;
                        if (lty == 3) { pl = lo.p0.xyz + lo.p1.xyz * rnd() + lo.p2.xyz * rnd(); nl_ = normalize(cross(lo.p1.xyz, lo.p2.xyz)); }
                        else if (lty == 4) { float3 tb, bb; onb(lo.p1.xyz, tb, bb); float2 dk = diskSample() * lo.p2.w; pl = lo.p0.xyz + tb * dk.x + bb * dk.y; nl_ = lo.p1.xyz; }
                        else { float3 s = randUnit(); if (dot(s, p - lo.p0.xyz) < 0.0) s = -s; pl = lo.p0.xyz + s * lo.p1.w; nl_ = s; }
                        float3 dv = pl - p; dist = length(dv); wl = dv / dist;
                        float cosL = dot(-wl, nl_);
                        if (cosL > 1e-4)
                        {
                            Le = lo.m1.rgb * lo.m1.w;
                            pdfL = (1.0 - sunPmf) * lo.m3.w * dist * dist / (cosL * lo.m3.z);
                            dist -= 2.0 * OFFS;
                        }
                    }
                    if (pdfL > 0.0 && dot(n, wl) > 1e-4)
                    {
                        float3 fc; float pdfB;
                        evalBSDF(n, V, wl, alb, rough, metal, f0v, pS, delta, fc, pdfB);
                        float3 vis = shadowRay(p + n * OFFS, wl, dist);
                        float w = pdfL * pdfL / (pdfL * pdfL + pdfB * pdfB);
                        L += T * fc * Le * vis * (w / pdfL);
                    }
                }
                if (b >= maxB) break;

                // BSDF sampling
                bool specSel = rnd() < pS;
                offN = n; scattered = true;
                if (specSel && delta)
                {
                    wi = reflect(rd, n);
                    T *= (f0v + (1.0 - f0v) * pow(1.0 - nv, 5.0)) / pS;
                    lastSpec = true;
                }
                else
                {
                    float3 tb, bb; onb(n, tb, bb);
                    if (specSel)
                    {
                        float3 Vl = float3(dot(V, tb), dot(V, bb), dot(V, n));
                        float3 Hl = sampleVNDF(Vl, max(rough * rough, 1e-3), rnd(), rnd());
                        wi = reflect(-V, tb * Hl.x + bb * Hl.y + n * Hl.z);
                    }
                    else
                    {
                        float2 dk = diskSample();
                        wi = tb * dk.x + bb * dk.y + n * sqrt(max(0.0, 1.0 - dot(dk, dk)));
                    }
                    if (dot(n, wi) <= 1e-5) break;
                    float3 fc; float pdf;
                    evalBSDF(n, V, wi, alb, rough, metal, f0v, pS, delta, fc, pdf);
                    if (pdf <= 1e-8) break;
                    T *= fc / pdf;
                    lastPdf = pdf; lastSpec = false;
                }
            }
        }
        if (!scattered) break;
        if (i1.y != 0 && b >= 2)
        {
            float q = clamp(max(T.r, max(T.g, T.b)), 0.05, 0.95);
            if (rnd() > q) break;
            T /= q;
        }
        ro = p + offN * OFFS; rd = wi;
    }
    return L;
}

[numthreads(8, 8, 1)]
void CSTrace(uint3 id : SV_DispatchThreadID)
{
    uint W = (uint)resv.x, H = (uint)resv.y;
    if (id.x >= W || id.y >= H) return;
    rs = pcg(pcg(id.x * 1973u + id.y * 9277u + 1u) ^ ((uint)i0.x * 747796405u));
    float3 sum = float3(0, 0, 0);
    int n = i0.y;
    float3 rN = normalize(camR.xyz), uN = normalize(camU.xyz);
    [loop] for (int s = 0; s < n; s++)
    {
        bool first = i1.x == 0 && s == 0;
        float2 j = first ? float2(0.5, 0.5) : float2(rnd(), rnd());
        float2 ndc = (float2(id.xy) + j) * resv.zw * 2.0 - 1.0;
        ndc.y = -ndc.y; ndc.x -= prm.w;
        float3 rd = normalize(camF.xyz + camR.xyz * ndc.x + camU.xyz * ndc.y);
        float3 ro = camPos.xyz;
        if (camPos.w > 0.0 && !first)
        {
            float2 lens = diskSample() * camPos.w;
            float3 fp = ro + rd * (camF.w / dot(rd, camF.xyz));
            ro += rN * lens.x + uN * lens.y;
            rd = normalize(fp - ro);
        }
        float3 Ls = radiance(ro, rd, first, id.xy);
        if (any((asuint(Ls) & 0x7fffffffu) >= 0x7f800000u)) Ls = float3(0, 0, 0);
        float m = max(Ls.r, max(Ls.g, Ls.b));
        if (m > prm.x) Ls *= prm.x / m;
        sum += Ls;
    }
    float c = (float)i1.x;
    float3 r = c > 0.0 ? (prevAcc[id.xy].rgb * c + sum) / (c + (float)n) : sum / (float)n;
    outAcc[id.xy] = float4(r, 1.0);
}
)HLSL";

inline constexpr const char* kPost = R"HLSL(
Texture2D<float4> srcT : register(t0);
Texture2D<float4> aov0 : register(t1);
Texture2D<float4> aov1 : register(t2);
Texture2D<float4> bloomT : register(t3);
SamplerState lin : register(s0);
RWTexture2D<float4> dstT : register(u0);

cbuffer PC : register(b0)
{
    float2 res; float expo; float sat;
    float bloomK; float vig; int tone; int sel;
    float stepSz; float phi; int denoiseOn; int cnt;
    float bloomRad; float thr; float2 invSrc;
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

float3 aces(float3 x) { return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)); }
float3 agxContrast(float3 x)
{
    float3 x2 = x * x, x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}
float3 agx(float3 v)
{
    const float3x3 m = float3x3(0.842479062253094, 0.0784335999999992, 0.0792237451477643,
                                0.0423282422610123, 0.878468636469772, 0.0791661274605434,
                                0.0423756549057051, 0.0784336, 0.879142973793104);
    const float3x3 mi = float3x3(1.19687900512017, -0.0980208811401368, -0.0990297440797205,
                                 -0.0528968517574562, 1.15190312990417, -0.0989611768448433,
                                 -0.0529716355144438, -0.0980434501171241, 1.15107367264116);
    v = mul(m, max(v, 0.0));
    v = clamp(log2(max(v, 1e-10)), -12.47393, 4.026069);
    v = (v + 12.47393) / (4.026069 + 12.47393);
    v = agxContrast(v);
    v = mul(mi, v);
    return pow(max(v, 0.0), 2.2);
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
    if (tone == 0) c = aces(c * 0.85);
    else if (tone == 1) c = agx(c);
    else if (tone == 2) c = c * (1.0 + c / 16.0) / (1.0 + c);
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
)HLSL";

} // namespace PathTracerHlsl
