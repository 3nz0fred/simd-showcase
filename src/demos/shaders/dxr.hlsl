// DXR 1.1 Inline RayQuery path tracer (D3D12.2 SM 6.6) and software BVH fallback (D3D11 cs_5_0).

#define PI 3.14159265359

struct GpuTri
{
    float4 p0;   // v0.xyz, asfloat(matId)
    float4 e1;   // (v1 - v0).xyz, 0
    float4 e2;   // (v2 - v0).xyz, 0
    float4 n0;   // n0.xyz, 0
    float4 n1;   // n1.xyz, 0
    float4 n2;   // n2.xyz, 0
};

struct GpuMat
{
    float4 albedoRough;       // rgb, roughness
    float4 metalIorTransEmit; // metallic, ior, transmission, emissiveStrength
    float4 emitColFlags;      // emitRgb, asfloat(flags) (bit 0 = checkerboard)
};

struct GpuBvhNode
{
    float4 bminLeft;  // min.xyz, asfloat(leftOrFirst)
    float4 bmaxCount; // max.xyz, asfloat(triCount)  (0 => interior node; >0 => leaf)
};

struct GpuReservoir
{
    float4 visPosNorm; // xyz = visible point pos, w = asfloat(packOct(visNormal))
    float4 smpPosNorm; // xyz = sample point pos (or sky dir), w = asfloat(packOct(smpNormal))
    float4 radW;       // rgb = outgoing radiance L_o, w = reservoir weight W
    float4 meta;       // x = M, y = asfloat(flags), z = camDist, w = pHat
};

struct GpuSurface
{
    float4 directRough; // rgb = direct lighting + specular emit, w = rough
    float4 albedoMetal; // rgb = albedo, w = metallic
    float4 visTpView;   // rgb = specular throughput to vis point, w = asfloat(packOct(viewDir))
};

#define RESTIR_VALID_VIS    1u
#define RESTIR_HAS_SAMPLE   2u
#define RESTIR_IS_SKY       4u
#define RESTIR_DIFFUSE_ONLY 8u

#if defined(BINDLESS) || defined(D3D12)
SRV(RaytracingAccelerationStructure, gScene, 0);
#endif
SRV(StructuredBuffer<GpuTri>, gTris, 1);
SRV(StructuredBuffer<GpuMat>, gMats, 2);
SRV(StructuredBuffer<uint>, gLightTris, 3);
SRV(Texture2D<float4>, gPrevAcc, 4);
SRV(StructuredBuffer<GpuBvhNode>, gBvh, 5);
#if defined(BINDLESS) || defined(D3D12)
SRV(StructuredBuffer<GpuReservoir>, gInReservoir, 6);
SRV(StructuredBuffer<GpuSurface>, gInSurface, 7);
#endif

UAV(RWTexture2D<float4>, gOutAcc, 0);
UAV(RWByteAddressBuffer, gRayCounter, 1);
#if defined(BINDLESS) || defined(D3D12)
UAV(RWStructuredBuffer<GpuReservoir>, gOutReservoir, 2);
UAV(RWStructuredBuffer<GpuSurface>, gOutSurface, 3);
#endif

cbuffer TraceCB : register(b0)
{
    float4 camPos;     // xyz, animTime
    float4 camF;       // forward.xyz, safeCx
    float4 camR;       // right * tanHalf * aspect, safeCy
    float4 camU;       // up * tanHalf, animLightOn
    float4 prevCamPos; // prevPos.xyz, prevSafeCx
    float4 prevCamF;   // prevForward.xyz, prevSafeCy
    float4 prevCamR;   // prevRight * tanHalf * aspect, spatialRadius
    float4 prevCamU;   // prevUp * tanHalf, splitX
    float4 resv;       // w, h, 1/w, 1/h
    float4 skyZen;     // zenith rgb, envIntensity
    float4 skyHor;     // horizon rgb, exposurePost
    int4 i0;           // frameSeed, spp, maxBounces, triCount
    int4 i1;           // accumCount, lightTriCount, presetIdx, bvhNodeCount
    int4 i2;           // restirPass (0=PT,1=P1,2=P2), restirFlags, spatialTaps, maxHistoryM
    float4 postParams; // x = tonemap (0=ACES, 1=AgX, 2=HDR), y = highlightShoulder
};

groupshared uint gsRayCount;

uint pcg(uint v)
{
    uint s = v * 747796405u + 2891336197u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

float rnd(inout uint state)
{
    state = pcg(state);
    return (float)(state >> 8) * (1.0 / 16777216.0);
}

void onb(float3 n, out float3 t, out float3 b)
{
    float s = n.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float bb = n.x * n.y * a;
    t = float3(1.0 + s * n.x * n.x * a, s * bb, -s * n.x);
    b = float3(bb, s + n.y * n.y * a, -n.y);
}

float3 cosineSample(float3 n, float u1, float u2)
{
    float r = sqrt(u1);
    float phi = 2.0 * PI * u2;
    float x = r * cos(phi);
    float y = r * sin(phi);
    float z = sqrt(max(0.0, 1.0 - u1));
    float3 t, b;
    onb(n, t, b);
    return normalize(t * x + b * y + n * z);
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

float D_GGX(float ndh, float a2)
{
    float d = (ndh * ndh) * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-7);
}

float G1_Schlick(float ndv, float a)
{
    float k = 0.5 * a;
    return ndv / max(ndv * (1.0 - k) + k, 1e-5);
}

float3 fresnelSchlick(float cosTheta, float3 F0)
{
    return F0 + (1.0 - F0) * pow(saturate(1.0 - cosTheta), 5.0);
}

float3 evalSky(float3 rd)
{
    float t = pow(saturate(rd.y * 0.5 + 0.5), 1.4);
    float3 base = lerp(skyHor.rgb, skyZen.rgb, t) * skyZen.w;
    float sunDot = saturate(dot(rd, normalize(float3(0.45, 0.68, 0.58))));
    base += float3(1.0, 0.92, 0.78) * pow(sunDot, 96.0) * 1.4 * skyZen.w;
    return base;
}

static const float kAnimLightRadius = 0.34;
static const float3 kAnimLightEmit = float3(1.0, 0.62, 0.22) * 22.0;

float3 GetAnimLightCenter()
{
    float t = camPos.w;
    int preset = i1.z;
    float orbitR = (preset == 2) ? 1.85 : 2.15;
    float baseY  = (preset == 2) ? 3.55 : (preset == 3 ? 2.95 : 3.15);
    float zOff   = (preset == 3) ? -2.2 : 0.0;
    return float3(cos(t * 0.85) * orbitR, baseY + 0.28 * sin(t * 1.35), zOff + sin(t * 0.85) * orbitR);
}

bool HitAnimLight(float3 ro, float3 rd, float tmin, float tmax, out float outT, out float3 outN)
{
    outT = tmax;
    outN = float3(0, 1, 0);
    if (camU.w < 0.5) return false;
    float3 c = GetAnimLightCenter();
    float3 oc = ro - c;
    float b = dot(oc, rd);
    float cc = dot(oc, oc) - kAnimLightRadius * kAnimLightRadius;
    float disc = b * b - cc;
    if (disc < 0.0) return false;
    float sq = sqrt(disc);
    float t = -b - sq;
    if (t <= tmin || t >= tmax)
    {
        t = -b + sq;
        if (t <= tmin || t >= tmax) return false;
    }
    outT = t;
    outN = normalize((ro + rd * t) - c);
    return true;
}

void SampleAnimLightNEE(float3 hitPos, float3 ffn, float3 fgn, float3 V, float3 albedo, float rough, float metallic, inout uint rng,
                        out bool valid, out float3 neeRo, out float3 neeRd, out float neeTMax, out float3 neeContrib)
{
    valid = false;
    neeRo = float3(0, 0, 0);
    neeRd = float3(0, 0, 1);
    neeTMax = 0.0;
    neeContrib = float3(0, 0, 0);
    if (camU.w < 0.5) return;

    float3 c = GetAnimLightCenter();
    float3 toC = c - hitPos;
    float distC2 = dot(toC, toC);
    float distC = sqrt(max(distC2, 1e-6));
    float3 dirC = toC / distC;
    if (distC <= kAnimLightRadius + 1e-3) return;

    float sinThetaMax2 = saturate((kAnimLightRadius * kAnimLightRadius) / distC2);
    float cosThetaMax = sqrt(max(0.0, 1.0 - sinThetaMax2));
    float cosTheta = lerp(cosThetaMax, 1.0, rnd(rng));
    float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    float phi = 2.0 * PI * rnd(rng);
    float3 t, b;
    onb(dirC, t, b);
    float3 L = normalize(t * (cos(phi) * sinTheta) + b * (sin(phi) * sinTheta) + dirC * cosTheta);

    float ndl = dot(ffn, L);
    if (ndl <= 1e-4) return;

    float bTerm = dot(hitPos - c, L);
    float cTerm = distC2 - kAnimLightRadius * kAnimLightRadius;
    float disc = max(0.0, bTerm * bTerm - cTerm);
    float dist = max(1e-3, -bTerm - sqrt(disc));

    float solidAngle = 2.0 * PI * (1.0 - cosThetaMax);
    float ndv = max(dot(ffn, V), 1e-4);
    float alpha = rough * rough;
    float a2 = alpha * alpha;
    float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    float3 H = normalize(V + L);
    float ndh = max(dot(ffn, H), 0.0);
    float vdh = max(dot(V, H), 0.0);
    float3 F = fresnelSchlick(vdh, F0);
    float D = D_GGX(ndh, a2);
    float G = G1_Schlick(ndv, alpha) * G1_Schlick(ndl, alpha);
    float3 spec = (D * G * F) / max(4.0 * ndv * ndl, 1e-5);
    float3 diff = (1.0 - F) * (1.0 - metallic) * albedo / PI;

    valid = true;
    neeRo = hitPos + fgn * 1.5e-3;
    neeRd = L;
    neeTMax = dist - 2.5e-3;
    neeContrib = (diff + spec) * kAnimLightEmit * ndl * solidAngle * 0.85;
}

struct ShadeResult
{
    bool terminated;
    float3 emit;
    bool hasNee;
    float3 neeRo;
    float3 neeRd;
    float neeTMax;
    float3 neeContrib;
    float3 nextRo;
    float3 nextRd;
    float3 nextWeight;
    bool nextSpecular;
};

ShadeResult ShadeHit(float3 ro, float3 rd, float hitT, uint triIdx, float2 bary, bool prevSpecular, inout uint rng)
{
    ShadeResult sr = (ShadeResult)0;
    sr.neeRd = float3(0, 0, 1);
    sr.nextRd = float3(0, 0, 1);
    sr.nextWeight = float3(1, 1, 1);

    GpuTri tri = gTris[triIdx];
    uint matId = asuint(tri.p0.w);
    GpuMat mat = gMats[matId];

    float3 hitPos = ro + rd * hitT;
    float w = 1.0 - bary.x - bary.y;
    float3 gn = normalize(cross(tri.e1.xyz, tri.e2.xyz));
    float3 sn = normalize(tri.n0.xyz * w + tri.n1.xyz * bary.x + tri.n2.xyz * bary.y);
    bool frontFace = dot(rd, gn) < 0.0;
    float3 fgn = frontFace ? gn : -gn;
    float3 ffn = frontFace ? sn : -sn;
    if (dot(ffn, fgn) < 0.05) ffn = fgn;

    float3 albedo = mat.albedoRough.rgb;
    float rough = clamp(mat.albedoRough.w, 0.015, 1.0);
    float metallic = saturate(mat.metalIorTransEmit.x);
    float ior = max(mat.metalIorTransEmit.y, 1.01);
    float trans = saturate(mat.metalIorTransEmit.z);
    float emitStr = mat.metalIorTransEmit.w;
    uint flags = asuint(mat.emitColFlags.w);

    if ((flags & 1u) != 0u)
    {
        float2 cell = floor(hitPos.xz * 0.85 + 1e-4);
        float chk = fmod(abs(cell.x + cell.y), 2.0) < 0.5 ? 1.0 : 0.32;
        albedo *= chk;
    }

    if (emitStr > 0.0)
    {
        sr.terminated = true;
        sr.emit = mat.emitColFlags.rgb * emitStr * ((prevSpecular || i1.y <= 0) ? 1.0 : 0.35);
        return sr;
    }

    // Dielectric glass / crystal
    if (trans > 0.5)
    {
        float3 beer = float3(1, 1, 1);
        if (!frontFace)
        {
            float3 sigma = -log(max(albedo, 0.02)) * 0.55;
            beer = exp(-sigma * hitT);
        }
        float3 n = ffn;
        if (rough > 0.03)
        {
            float3 t, b;
            onb(ffn, t, b);
            float3 Ve = float3(dot(-rd, t), dot(-rd, b), max(dot(-rd, ffn), 1e-4));
            float3 hLoc = sampleVNDF(Ve, rough * rough, rnd(rng), rnd(rng));
            n = normalize(t * hLoc.x + b * hLoc.y + ffn * hLoc.z);
        }
        float eta = frontFace ? (1.0 / ior) : ior;
        float cosI = clamp(dot(-rd, n), 0.0, 1.0);
        float r0 = (1.0 - eta) / (1.0 + eta);
        r0 = r0 * r0;
        float F = r0 + (1.0 - r0) * pow(1.0 - cosI, 5.0);
        float3 refr = refract(rd, n, eta);
        bool tir = dot(refr, refr) < 1e-6;
        if (tir || rnd(rng) < F)
        {
            sr.nextRd = normalize(reflect(rd, n));
            sr.nextRo = hitPos + fgn * 1.5e-3;
        }
        else
        {
            sr.nextRd = normalize(refr);
            sr.nextRo = hitPos - fgn * 1.5e-3;
            beer *= lerp(float3(1, 1, 1), albedo, 0.12);
        }
        sr.nextWeight = beer;
        sr.nextSpecular = (rough < 0.08);
        return sr;
    }

    float3 V = -rd;
    float ndv = max(dot(ffn, V), 1e-4);
    float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    float alpha = rough * rough;
    float a2 = alpha * alpha;

    // Next-Event Estimation: sample an emissive triangle directly on rough/diffuse surfaces
    if (rough > 0.05 && i1.y > 0)
    {
        uint li = gLightTris[min((uint)(rnd(rng) * (float)i1.y), (uint)(i1.y - 1))];
        GpuTri lt = gTris[li];
        GpuMat lm = gMats[asuint(lt.p0.w)];
        float r1 = sqrt(rnd(rng));
        float r2 = rnd(rng);
        float3 lp = lt.p0.xyz + lt.e1.xyz * (1.0 - r1) + lt.e2.xyz * (r1 * r2);
        float3 lCross = cross(lt.e1.xyz, lt.e2.xyz);
        float area = 0.5 * length(lCross);
        float3 ln = normalize(lCross);

        float3 toL = lp - hitPos;
        float dist2 = max(dot(toL, toL), 1e-6);
        float dist = sqrt(dist2);
        float3 L = toL / dist;
        float ndl = dot(ffn, L);
        float lnd = abs(dot(ln, L));
        if (ndl > 1e-4 && lnd > 1e-4 && area > 1e-6)
        {
            float3 H = normalize(V + L);
            float ndh = max(dot(ffn, H), 0.0);
            float vdh = max(dot(V, H), 0.0);
            float3 F = fresnelSchlick(vdh, F0);
            float D = D_GGX(ndh, a2);
            float G = G1_Schlick(ndv, alpha) * G1_Schlick(ndl, alpha);
            float3 spec = (D * G * F) / max(4.0 * ndv * ndl, 1e-5);
            float3 diff = (1.0 - F) * (1.0 - metallic) * albedo / PI;
            float3 emit = lm.emitColFlags.rgb * lm.metalIorTransEmit.w;
            float geom = (ndl * lnd * area * (float)i1.y) / dist2;

            sr.hasNee = true;
            sr.neeRo = hitPos + fgn * 1.5e-3;
            sr.neeRd = L;
            sr.neeTMax = dist - 2.5e-3;
            sr.neeContrib = (diff + spec) * emit * geom * 0.85;
        }
    }

    // Importance sample next bounce (GGX specular vs cosine diffuse)
    float specProb = clamp(lerp(0.22, 1.0, metallic) + (1.0 - rough) * 0.45, 0.08, 0.96);
    if (rnd(rng) < specProb)
    {
        float3 t, b;
        onb(ffn, t, b);
        float3 Ve = float3(dot(V, t), dot(V, b), ndv);
        float3 hLoc = sampleVNDF(Ve, alpha, rnd(rng), rnd(rng));
        float3 H = normalize(t * hLoc.x + b * hLoc.y + ffn * hLoc.z);
        float3 L = reflect(-V, H);
        float ndl = dot(ffn, L);
        if (ndl <= 1e-4)
        {
            sr.terminated = true;
            return sr;
        }
        float vdh = max(dot(V, H), 1e-4);
        float3 F = fresnelSchlick(vdh, F0);
        float G2 = G1_Schlick(ndl, alpha);
        sr.nextRo = hitPos + fgn * 1.5e-3;
        sr.nextRd = normalize(L);
        sr.nextWeight = (F * G2) / specProb;
        sr.nextSpecular = (rough < 0.08);
    }
    else
    {
        float3 L = cosineSample(ffn, rnd(rng), rnd(rng));
        float3 F = fresnelSchlick(ndv, F0);
        sr.nextRo = hitPos + fgn * 1.5e-3;
        sr.nextRd = L;
        sr.nextWeight = (1.0 - F) * (1.0 - metallic) * albedo / max(1.0 - specProb, 1e-4);
        sr.nextSpecular = false;
    }
    return sr;
}

#if defined(BINDLESS) || defined(D3D12)
uint packOct(float3 n)
{
    float l1 = abs(n.x) + abs(n.y) + abs(n.z);
    float2 p = l1 > 1e-8 ? n.xy / l1 : float2(0.0, 0.0);
    if (n.z < 0.0)
    {
        float2 s = float2(p.x >= 0.0 ? 1.0 : -1.0, p.y >= 0.0 ? 1.0 : -1.0);
        p = (1.0 - abs(p.yx)) * s;
    }
    uint ux = (uint)clamp(round((p.x * 0.5 + 0.5) * 65535.0), 0.0, 65535.0);
    uint uy = (uint)clamp(round((p.y * 0.5 + 0.5) * 65535.0), 0.0, 65535.0);
    return ux | (uy << 16);
}

float3 unpackOct(uint u)
{
    float2 p = float2((float)(u & 0xFFFFu), (float)(u >> 16)) * (2.0 / 65535.0) - 1.0;
    float3 n = float3(p.x, p.y, 1.0 - abs(p.x) - abs(p.y));
    if (n.z < 0.0)
    {
        float2 s = float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
        n.xy = (1.0 - abs(n.yx)) * s;
    }
    return normalize(n);
}

float Luminance(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

float3 SafeSanitize(float3 c)
{
    return (any(isnan(c)) || any(isinf(c))) ? float3(0, 0, 0) : max(c, float3(0, 0, 0));
}

float3 EvalBRDF(float3 V, float3 N, float3 L, float3 albedo, float rough, float metallic, bool diffuseOnly)
{
    float ndv = max(dot(N, V), 1e-4);
    float ndl = max(dot(N, L), 1e-4);
    float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    if (diffuseOnly)
    {
        float3 F = fresnelSchlick(ndv, F0);
        return (1.0 - F) * (1.0 - metallic) * albedo / PI;
    }
    float3 H = normalize(V + L);
    float ndh = max(dot(N, H), 0.0);
    float vdh = max(dot(V, H), 0.0);
    float alpha = rough * rough;
    float a2 = alpha * alpha;
    float3 F = fresnelSchlick(vdh, F0);
    float D = D_GGX(ndh, a2);
    float G = G1_Schlick(ndv, alpha) * G1_Schlick(ndl, alpha);
    float3 spec = (D * G * F) / max(4.0 * ndv * ndl, 1e-5);
    float3 diff = (1.0 - fresnelSchlick(ndv, F0)) * (1.0 - metallic) * albedo / PI;
    return diff + spec;
}

float EvalTargetPdf(float3 V, float3 N, float3 L, float3 albedo, float rough, float metallic, bool diffuseOnly, float3 rad)
{
    float ndl = dot(N, L);
    if (ndl <= 1e-4) return 0.0;
    float3 f = EvalBRDF(V, N, L, albedo, rough, metallic, diffuseOnly) * rad * ndl;
    float lum = Luminance(f);
    return (!isnan(lum) && !isinf(lum) && lum > 0.0) ? lum : 0.0;
}

void SampleBsdf(float3 V, float3 N, float rough, float metallic, bool diffuseOnly, inout uint rng, out float3 L, out float pdf)
{
    float ndv = max(dot(N, V), 1e-4);
    if (diffuseOnly)
    {
        L = cosineSample(N, rnd(rng), rnd(rng));
        pdf = max(dot(N, L), 1e-4) / PI;
        return;
    }
    float alpha = rough * rough;
    float a2 = alpha * alpha;
    float specProb = clamp(lerp(0.22, 1.0, metallic) + (1.0 - rough) * 0.45, 0.08, 0.96);
    if (rnd(rng) < specProb)
    {
        float3 t, b;
        onb(N, t, b);
        float3 Ve = float3(dot(V, t), dot(V, b), ndv);
        float3 hLoc = sampleVNDF(Ve, alpha, rnd(rng), rnd(rng));
        float3 H = normalize(t * hLoc.x + b * hLoc.y + N * hLoc.z);
        L = normalize(reflect(-V, H));
    }
    else
    {
        L = cosineSample(N, rnd(rng), rnd(rng));
    }
    float ndl = dot(N, L);
    if (ndl <= 1e-4)
    {
        pdf = 0.0;
        return;
    }
    float3 H = normalize(V + L);
    float ndh = max(dot(N, H), 0.0);
    float pSpec = D_GGX(ndh, a2) * G1_Schlick(ndv, alpha) / max(4.0 * ndv, 1e-5);
    float pDiff = ndl / PI;
    pdf = specProb * pSpec + (1.0 - specProb) * pDiff;
}

float ComputeJacobian(float3 toPos, float3 fromPos, float3 smpPos, float3 smpNormal, bool isSky, out float3 dirFromTo)
{
    if (isSky)
    {
        dirFromTo = normalize(smpPos);
        return 1.0;
    }
    float3 vTo = smpPos - toPos;
    float3 vFrom = smpPos - fromPos;
    float dTo2 = dot(vTo, vTo);
    float dFrom2 = dot(vFrom, vFrom);
    if (dTo2 < 2.5e-3 || dFrom2 < 2.5e-3)
    {
        dirFromTo = float3(0, 1, 0);
        return 0.0;
    }
    float dTo = sqrt(dTo2);
    float dFrom = sqrt(dFrom2);
    dirFromTo = vTo / dTo;
    float3 dirFromFrom = vFrom / dFrom;
    float cosTo = abs(dot(smpNormal, dirFromTo));
    float cosFrom = abs(dot(smpNormal, dirFromFrom));
    if (cosTo < 0.02 || cosFrom < 0.05) return 0.0;
    float J = (cosTo / cosFrom) * (dFrom2 / dTo2);
    if (isnan(J) || isinf(J) || J > 8.0 || J < 0.05) return 0.0;
    return clamp(J, 0.0, 4.0);
}

bool ReprojectPrevPixel(float3 worldPos, uint w, uint h, out int2 prevPx)
{
    float3 d = worldPos - prevCamPos.xyz;
    float z = dot(d, prevCamF.xyz);
    if (z <= 0.01) { prevPx = int2(-1, -1); return false; }
    float rLen2 = max(dot(prevCamR.xyz, prevCamR.xyz), 1e-8);
    float uLen2 = max(dot(prevCamU.xyz, prevCamU.xyz), 1e-8);
    float ndcx = dot(d, prevCamR.xyz) / (z * rLen2);
    float ndcy = dot(d, prevCamU.xyz) / (z * uLen2);
    float2 uv = float2(ndcx * 0.5 + prevCamPos.w, -ndcy * 0.5 + prevCamF.w);
    prevPx = int2(floor(uv * float2((float)w, (float)h)));
    return prevPx.x >= 0 && prevPx.y >= 0 && prevPx.x < (int)w && prevPx.y < (int)h;
}

bool TraceClosestDXR(float3 ro, float3 rd, float tmin, float tmax, out float hitT, out uint triIdx, out float2 bary)
{
    RayDesc ray;
    ray.Origin = ro;
    ray.Direction = rd;
    ray.TMin = tmin;
    ray.TMax = tmax;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(gScene, RAY_FLAG_NONE, 0xFF, ray);
    while (q.Proceed()) {}
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        hitT = q.CommittedRayT();
        triIdx = q.CommittedPrimitiveIndex();
        bary = q.CommittedTriangleBarycentrics();
        return true;
    }
    hitT = tmax;
    triIdx = 0;
    bary = float2(0, 0);
    return false;
}

bool TraceOccludedDXR(float3 ro, float3 rd, float tmin, float tmax)
{
    RayDesc ray;
    ray.Origin = ro;
    ray.Direction = rd;
    ray.TMin = tmin;
    ray.TMax = tmax;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(gScene, RAY_FLAG_NONE, 0xFF, ray);
    while (q.Proceed()) {}
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

// Trace 1-spp standard path starting from (ro, rd) with initial tp, prevSpec, startBounce
float3 TracePathTailDXR(float3 ro, float3 rd, float3 tp, bool prevSpec, int startBounce, int maxB, inout uint rng, inout uint localRays)
{
    float3 rad = float3(0, 0, 0);
    [loop] for (int b = startBounce; b < maxB; ++b)
    {
        localRays++;
        float hitT; uint triIdx; float2 bary;
        bool hitGeo = TraceClosestDXR(ro, rd, 1e-4, 1e4, hitT, triIdx, bary);
        float animT; float3 animN;
        if (HitAnimLight(ro, rd, 1e-4, hitT, animT, animN))
        {
            rad += tp * kAnimLightEmit * (prevSpec ? 1.0 : 0.35);
            break;
        }
        if (!hitGeo)
        {
            rad += tp * evalSky(rd);
            break;
        }
        ShadeResult sr = ShadeHit(ro, rd, hitT, triIdx, bary, prevSpec, rng);
        if (sr.terminated)
        {
            rad += tp * sr.emit;
            break;
        }
        if (sr.hasNee && sr.neeTMax > 1e-4)
        {
            localRays++;
            if (!TraceOccludedDXR(sr.neeRo, sr.neeRd, 1e-4, sr.neeTMax))
                rad += tp * sr.neeContrib;
        }
        if (camU.w > 0.5)
        {
            GpuTri tri = gTris[triIdx];
            GpuMat mat = gMats[asuint(tri.p0.w)];
            float rough = clamp(mat.albedoRough.w, 0.015, 1.0);
            if (rough > 0.05)
            {
                float3 hitPos = ro + rd * hitT;
                float wB = 1.0 - bary.x - bary.y;
                float3 gn = normalize(cross(tri.e1.xyz, tri.e2.xyz));
                float3 sn = normalize(tri.n0.xyz * wB + tri.n1.xyz * bary.x + tri.n2.xyz * bary.y);
                bool ff = dot(rd, gn) < 0.0;
                float3 fgn = ff ? gn : -gn;
                float3 ffn = ff ? sn : -sn;
                if (dot(ffn, fgn) < 0.05) ffn = fgn;
                float3 albedo = mat.albedoRough.rgb;
                if ((asuint(mat.emitColFlags.w) & 1u) != 0u)
                {
                    float2 cell = floor(hitPos.xz * 0.85 + 1e-4);
                    albedo *= (fmod(abs(cell.x + cell.y), 2.0) < 0.5 ? 1.0 : 0.32);
                }
                bool aValid; float3 aRo, aRd, aContrib; float aTMax;
                SampleAnimLightNEE(hitPos, ffn, fgn, -rd, albedo, rough, saturate(mat.metalIorTransEmit.x), rng,
                                   aValid, aRo, aRd, aTMax, aContrib);
                if (aValid && aTMax > 1e-4)
                {
                    localRays++;
                    if (!TraceOccludedDXR(aRo, aRd, 1e-4, aTMax))
                        rad += tp * aContrib;
                }
            }
        }
        ro = sr.nextRo;
        rd = sr.nextRd;
        tp *= sr.nextWeight;
        prevSpec = sr.nextSpecular;

        if (b >= 2)
        {
            float p = clamp(max(tp.r, max(tp.g, tp.b)), 0.05, 0.95);
            if (rnd(rng) > p) break;
            tp /= p;
        }
    }
    return SafeSanitize(rad);
}

void RunRestirPass1(uint2 id, uint w, uint h, inout uint rng, inout uint localRays)
{
    uint px = id.y * w + id.x;
    bool splitOn = (i2.y & 8) != 0;
    if (splitOn && (float)id.x < prevCamU.w)
    {
        // Split-screen left half: standard 1-spp Path Tracing
        float2 uv = float2((float)id.x + rnd(rng), (float)id.y + rnd(rng)) * resv.zw;
        float2 ndc = float2((uv.x - camF.w) * 2.0, -(uv.y - camR.w) * 2.0);
        float3 ro = camPos.xyz;
        float3 rd = normalize(camF.xyz + camR.xyz * ndc.x + camU.xyz * ndc.y);
        float3 rad = TracePathTailDXR(ro, rd, float3(1, 1, 1), true, 0, max(1, i0.z), rng, localRays);
        rad = min(rad, float3(24.0, 24.0, 24.0));

        GpuSurface surf = (GpuSurface)0;
        surf.directRough = float4(rad, 0.0);
        GpuReservoir res = (GpuReservoir)0;
        gOutSurface[px] = surf;
        gOutReservoir[px] = res;
        return;
    }

    float2 uv = float2((float)id.x + rnd(rng), (float)id.y + rnd(rng)) * resv.zw;
    float2 ndc = float2((uv.x - camF.w) * 2.0, -(uv.y - camR.w) * 2.0);
    float3 ro = camPos.xyz;
    float3 rd = normalize(camF.xyz + camR.xyz * ndc.x + camU.xyz * ndc.y);

    int maxB = max(1, i0.z);
    float3 tp = float3(1, 1, 1);
    float3 directCol = float3(0, 0, 0);
    bool prevSpec = true;

    bool hasVis = false;
    float3 visPos = float3(0, 0, 0);
    float3 visOffsetPos = float3(0, 0, 0);
    float3 visNormal = float3(0, 1, 0);
    float3 visView = float3(0, 0, 1);
    float3 visAlbedo = float3(0, 0, 0);
    float visRough = 1.0;
    float visMetal = 0.0;
    float visCamDist = 1.0;
    float3 primaryPos = float3(0, 0, 0);
    bool diffuseOnly = false;
    int visBounce = 0;

    [loop] for (int b = 0; b < maxB; ++b)
    {
        localRays++;
        float hitT; uint triIdx; float2 bary;
        bool hitGeo = TraceClosestDXR(ro, rd, 1e-4, 1e4, hitT, triIdx, bary);
        float animT; float3 animN;
        if (HitAnimLight(ro, rd, 1e-4, hitT, animT, animN))
        {
            directCol += tp * kAnimLightEmit * (prevSpec ? 1.0 : 0.35);
            break;
        }
        if (!hitGeo)
        {
            directCol += tp * evalSky(rd);
            break;
        }
        if (b == 0)
        {
            primaryPos = ro + rd * hitT;
            visCamDist = max(hitT, 0.05);
        }

        GpuTri tri = gTris[triIdx];
        GpuMat mat = gMats[asuint(tri.p0.w)];
        float3 hitPos = ro + rd * hitT;
        float wB = 1.0 - bary.x - bary.y;
        float3 gn = normalize(cross(tri.e1.xyz, tri.e2.xyz));
        float3 sn = normalize(tri.n0.xyz * wB + tri.n1.xyz * bary.x + tri.n2.xyz * bary.y);
        bool frontFace = dot(rd, gn) < 0.0;
        float3 fgn = frontFace ? gn : -gn;
        float3 ffn = frontFace ? sn : -sn;
        if (dot(ffn, fgn) < 0.05) ffn = fgn;

        float3 albedo = mat.albedoRough.rgb;
        float rough = clamp(mat.albedoRough.w, 0.015, 1.0);
        float metallic = saturate(mat.metalIorTransEmit.x);
        float ior = max(mat.metalIorTransEmit.y, 1.01);
        float trans = saturate(mat.metalIorTransEmit.z);
        float emitStr = mat.metalIorTransEmit.w;
        if ((asuint(mat.emitColFlags.w) & 1u) != 0u)
        {
            float2 cell = floor(hitPos.xz * 0.85 + 1e-4);
            albedo *= (fmod(abs(cell.x + cell.y), 2.0) < 0.5 ? 1.0 : 0.32);
        }

        if (emitStr > 0.0)
        {
            directCol += tp * mat.emitColFlags.rgb * emitStr * ((prevSpec || i1.y <= 0) ? 1.0 : 0.35);
            break;
        }

        // Specular / dielectric glass chain before visible point
        if (trans > 0.5 || (metallic >= 0.5 && rough < 0.08) || (metallic < 0.5 && rough < 0.04))
        {
            if (trans > 0.5)
            {
                float3 beer = float3(1, 1, 1);
                if (!frontFace)
                {
                    float3 sigma = -log(max(albedo, 0.02)) * 0.55;
                    beer = exp(-sigma * hitT);
                }
                float3 n = ffn;
                if (rough > 0.03)
                {
                    float3 t, bb;
                    onb(ffn, t, bb);
                    float3 Ve = float3(dot(-rd, t), dot(-rd, bb), max(dot(-rd, ffn), 1e-4));
                    float3 hLoc = sampleVNDF(Ve, rough * rough, rnd(rng), rnd(rng));
                    n = normalize(t * hLoc.x + bb * hLoc.y + ffn * hLoc.z);
                }
                float eta = frontFace ? (1.0 / ior) : ior;
                float cosI = clamp(dot(-rd, n), 0.0, 1.0);
                float r0 = (1.0 - eta) / (1.0 + eta);
                r0 = r0 * r0;
                float F = r0 + (1.0 - r0) * pow(1.0 - cosI, 5.0);
                float3 refr = refract(rd, n, eta);
                bool tir = dot(refr, refr) < 1e-6;
                if (tir || rnd(rng) < F)
                {
                    rd = normalize(reflect(rd, n));
                    ro = hitPos + fgn * 1.5e-3;
                }
                else
                {
                    rd = normalize(refr);
                    ro = hitPos - fgn * 1.5e-3;
                    beer *= lerp(float3(1, 1, 1), albedo, 0.12);
                }
                tp *= beer;
                prevSpec = true;
            }
            else
            {
                float3 V = -rd;
                float ndv = max(dot(ffn, V), 1e-4);
                float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
                float alpha = rough * rough;
                float3 t, bb;
                onb(ffn, t, bb);
                float3 Ve = float3(dot(V, t), dot(V, bb), ndv);
                float3 hLoc = sampleVNDF(Ve, alpha, rnd(rng), rnd(rng));
                float3 H = normalize(t * hLoc.x + bb * hLoc.y + ffn * hLoc.z);
                float3 L = reflect(-V, H);
                float ndl = dot(ffn, L);
                if (ndl <= 1e-4) break;
                float vdh = max(dot(V, H), 1e-4);
                float3 F = fresnelSchlick(vdh, F0);
                float G2 = G1_Schlick(ndl, alpha);
                ro = hitPos + fgn * 1.5e-3;
                rd = normalize(L);
                tp *= (F * G2);
                prevSpec = true;
            }
            continue;
        }

        // First non-specular visible point x_v!
        hasVis = true;
        visPos = hitPos;
        visOffsetPos = hitPos + fgn * 1.5e-3;
        visNormal = ffn;
        visView = -rd;
        visAlbedo = albedo;
        visRough = rough;
        visMetal = metallic;
        visBounce = b;
        diffuseOnly = (rough < 0.12 && metallic < 0.5);

        // Direct lighting (NEE) at x_v: 2 area light samples + optional animated light sample
        float ndv = max(dot(ffn, visView), 1e-4);
        float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
        float alpha = rough * rough;
        float a2 = alpha * alpha;

        if (i1.y > 0)
        {
            [unroll] for (int ns = 0; ns < 2; ++ns)
            {
                uint li = gLightTris[min((uint)(rnd(rng) * (float)i1.y), (uint)(i1.y - 1))];
                GpuTri lt = gTris[li];
                GpuMat lm = gMats[asuint(lt.p0.w)];
                float r1 = sqrt(rnd(rng));
                float r2 = rnd(rng);
                float3 lp = lt.p0.xyz + lt.e1.xyz * (1.0 - r1) + lt.e2.xyz * (r1 * r2);
                float3 lCross = cross(lt.e1.xyz, lt.e2.xyz);
                float area = 0.5 * length(lCross);
                float3 ln = normalize(lCross);
                float3 toL = lp - hitPos;
                float dist2 = max(dot(toL, toL), 1e-6);
                float dist = sqrt(dist2);
                float3 L = toL / dist;
                float ndl = dot(ffn, L);
                float lnd = abs(dot(ln, L));
                if (ndl > 1e-4 && lnd > 1e-4 && area > 1e-6 && dist > 3.5e-3)
                {
                    localRays++;
                    if (!TraceOccludedDXR(visOffsetPos, L, 1e-4, dist - 2.5e-3))
                    {
                        float3 H = normalize(visView + L);
                        float ndh = max(dot(ffn, H), 0.0);
                        float vdh = max(dot(visView, H), 0.0);
                        float3 F = fresnelSchlick(vdh, F0);
                        float D = D_GGX(ndh, a2);
                        float G = G1_Schlick(ndv, alpha) * G1_Schlick(ndl, alpha);
                        float3 spec = (D * G * F) / max(4.0 * ndv * ndl, 1e-5);
                        float3 diff = (1.0 - F) * (1.0 - metallic) * albedo / PI;
                        float3 emit = lm.emitColFlags.rgb * lm.metalIorTransEmit.w;
                        float geom = (ndl * lnd * area * (float)i1.y) / dist2;
                        directCol += tp * (diff + spec) * emit * geom * 0.425;
                    }
                }
            }
        }
        if (camU.w > 0.5)
        {
            bool aValid; float3 aRo, aRd, aContrib; float aTMax;
            SampleAnimLightNEE(hitPos, ffn, fgn, visView, albedo, rough, metallic, rng,
                               aValid, aRo, aRd, aTMax, aContrib);
            if (aValid && aTMax > 1e-4)
            {
                localRays++;
                if (!TraceOccludedDXR(aRo, aRd, 1e-4, aTMax))
                    directCol += tp * aContrib;
            }
        }

        // For glossy dielectrics (e.g. floor rough=0.09), trace the sharp specular lobe directly
        // so floor reflections stay crisp while ReSTIR GI handles the smooth diffuse GI lobe.
        if (diffuseOnly && b + 1 < maxB)
        {
            float3 t, bb;
            onb(ffn, t, bb);
            float3 Ve = float3(dot(visView, t), dot(visView, bb), ndv);
            float3 hLoc = sampleVNDF(Ve, alpha, rnd(rng), rnd(rng));
            float3 H = normalize(t * hLoc.x + bb * hLoc.y + ffn * hLoc.z);
            float3 Lspec = normalize(reflect(-visView, H));
            float ndlSpec = dot(ffn, Lspec);
            if (ndlSpec > 1e-4)
            {
                float vdh = max(dot(visView, H), 1e-4);
                float3 Fspec = fresnelSchlick(vdh, F0);
                float G2 = G1_Schlick(ndlSpec, alpha);
                directCol += TracePathTailDXR(visOffsetPos, Lspec, tp * Fspec * G2, true, b + 1, maxB, rng, localRays);
            }
        }
        break;
    }

    GpuSurface surf = (GpuSurface)0;
    surf.directRough = float4(min(SafeSanitize(directCol), float3(24.0, 24.0, 24.0)), visRough);
    surf.albedoMetal = float4(visAlbedo, visMetal);
    surf.visTpView = float4(tp, asfloat(packOct(visView)));
    gOutSurface[px] = surf;

    GpuReservoir res = (GpuReservoir)0;
    if (!hasVis || visBounce + 1 >= maxB)
    {
        gOutReservoir[px] = res;
        return;
    }

    // Generate 1-spp indirect candidate sample (x_s, n_s, L_o)
    float3 L_gi;
    float pdf_gi;
    SampleBsdf(visView, visNormal, visRough, visMetal, diffuseOnly, rng, L_gi, pdf_gi);

    bool hasSample = false;
    bool smpIsSky = false;
    float3 smpPos = float3(0, 0, 0);
    float3 smpNormal = float3(0, 1, 0);
    float3 smpRad = float3(0, 0, 0);

    if (pdf_gi > 1e-6 && dot(visNormal, L_gi) > 1e-4)
    {
        localRays++;
        float hitT; uint triIdx; float2 bary;
        bool hitGeo = TraceClosestDXR(visOffsetPos, L_gi, 1e-4, 1e4, hitT, triIdx, bary);
        float animT; float3 animN;
        if (HitAnimLight(visOffsetPos, L_gi, 1e-4, hitT, animT, animN))
        {
            hasSample = true;
            smpIsSky = false;
            smpPos = visOffsetPos + L_gi * animT;
            smpNormal = animN;
            smpRad = kAnimLightEmit * 0.35;
        }
        else if (!hitGeo)
        {
            hasSample = true;
            smpIsSky = true;
            smpPos = L_gi;
            smpNormal = float3(0, 0, 0);
            smpRad = evalSky(L_gi);
        }
        else
        {
            hasSample = true;
            smpIsSky = false;
            GpuTri tri = gTris[triIdx];
            GpuMat mat = gMats[asuint(tri.p0.w)];
            float3 hitPos = visOffsetPos + L_gi * hitT;
            float wB = 1.0 - bary.x - bary.y;
            float3 gn = normalize(cross(tri.e1.xyz, tri.e2.xyz));
            float3 sn = normalize(tri.n0.xyz * wB + tri.n1.xyz * bary.x + tri.n2.xyz * bary.y);
            bool ff = dot(L_gi, gn) < 0.0;
            float3 fgn = ff ? gn : -gn;
            float3 ffn = ff ? sn : -sn;
            if (dot(ffn, fgn) < 0.05) ffn = fgn;

            smpPos = hitPos;
            smpNormal = ffn;

            if (mat.metalIorTransEmit.w > 0.0)
            {
                smpRad = mat.emitColFlags.rgb * mat.metalIorTransEmit.w * (i1.y <= 0 ? 1.0 : 0.35);
            }
            else
            {
                ShadeResult sr = ShadeHit(visOffsetPos, L_gi, hitT, triIdx, bary, false, rng);
                float3 radTail = float3(0, 0, 0);
                if (sr.terminated)
                {
                    radTail = sr.emit;
                }
                else
                {
                    if (sr.hasNee && sr.neeTMax > 1e-4)
                    {
                        localRays++;
                        if (!TraceOccludedDXR(sr.neeRo, sr.neeRd, 1e-4, sr.neeTMax))
                            radTail += sr.neeContrib;
                    }
                    if (camU.w > 0.5 && clamp(mat.albedoRough.w, 0.015, 1.0) > 0.05)
                    {
                        float3 albedoS = mat.albedoRough.rgb;
                        if ((asuint(mat.emitColFlags.w) & 1u) != 0u)
                        {
                            float2 cell = floor(hitPos.xz * 0.85 + 1e-4);
                            albedoS *= (fmod(abs(cell.x + cell.y), 2.0) < 0.5 ? 1.0 : 0.32);
                        }
                        bool aValid; float3 aRo, aRd, aContrib; float aTMax;
                        SampleAnimLightNEE(hitPos, ffn, fgn, -L_gi, albedoS, clamp(mat.albedoRough.w, 0.015, 1.0),
                                           saturate(mat.metalIorTransEmit.x), rng, aValid, aRo, aRd, aTMax, aContrib);
                        if (aValid && aTMax > 1e-4)
                        {
                            localRays++;
                            if (!TraceOccludedDXR(aRo, aRd, 1e-4, aTMax))
                                radTail += aContrib;
                        }
                    }
                    if (visBounce + 2 < maxB)
                    {
                        radTail += TracePathTailDXR(sr.nextRo, sr.nextRd, sr.nextWeight, sr.nextSpecular,
                                                    visBounce + 2, maxB, rng, localRays);
                    }
                }
                smpRad = min(SafeSanitize(radTail), float3(24.0, 24.0, 24.0));
            }
        }
    }

    float pHatInit = hasSample ? EvalTargetPdf(visView, visNormal, L_gi, visAlbedo, visRough, visMetal, diffuseOnly, smpRad) : 0.0;
    float wInit = (pHatInit > 1e-7 && pdf_gi > 1e-6) ? min(1.0 / pdf_gi, 32.0) : 0.0;

    uint resFlags = RESTIR_VALID_VIS
                  | (hasSample && pHatInit > 1e-7 ? RESTIR_HAS_SAMPLE : 0u)
                  | (smpIsSky ? RESTIR_IS_SKY : 0u)
                  | (diffuseOnly ? RESTIR_DIFFUSE_ONLY : 0u);

    res.visPosNorm = float4(visPos, asfloat(packOct(visNormal)));
    res.smpPosNorm = float4(smpPos, asfloat(packOct(smpNormal)));
    res.radW = float4(smpRad, wInit);
    res.meta = float4(1.0, asfloat(resFlags), visCamDist, pHatInit);

    // Temporal reuse with reprojected previous-frame reservoir
    bool doTemporal = ((i2.y & 1) != 0) && ((i2.y & 4) != 0);
    if (doTemporal)
    {
        int2 prevPx;
        if (ReprojectPrevPixel(primaryPos, w, h, prevPx))
        {
            if (!splitOn || (float)prevPx.x >= prevCamU.w)
            {
                GpuReservoir prevR = gInReservoir[prevPx.y * (int)w + prevPx.x];
                uint prevFlags = asuint(prevR.meta.y);
                if ((prevFlags & RESTIR_VALID_VIS) != 0u && prevR.meta.x > 0.0)
                {
                    float3 prevVisPos = prevR.visPosNorm.xyz;
                    float3 prevVisNorm = unpackOct(asuint(prevR.visPosNorm.w));
                    bool prevDiffOnly = (prevFlags & RESTIR_DIFFUSE_ONLY) != 0u;
                    float posTol = max(0.10 * visCamDist, 0.06);
                    if (dot(prevVisNorm, visNormal) > 0.90 && length(prevVisPos - visPos) <= posTol && prevDiffOnly == diffuseOnly)
                    {
                        float maxM = (float)max(1, i2.w);
                        if (camU.w > 0.5) maxM = min(maxM, 14.0);
                        float prevM = min(prevR.meta.x, maxM);

                        float pHatPrev = 0.0;
                        float3 dirPrev = float3(0, 1, 0);
                        if ((prevFlags & RESTIR_HAS_SAMPLE) != 0u && prevR.radW.w > 0.0)
                        {
                            bool prevSky = (prevFlags & RESTIR_IS_SKY) != 0u;
                            float3 prevSmpNorm = unpackOct(asuint(prevR.smpPosNorm.w));
                            float J = ComputeJacobian(visPos, prevVisPos, prevR.smpPosNorm.xyz, prevSmpNorm, prevSky, dirPrev);
                            if (J > 0.0)
                                pHatPrev = EvalTargetPdf(visView, visNormal, dirPrev, visAlbedo, visRough, visMetal, diffuseOnly, prevR.radW.rgb) * J;
                        }

                        float w0 = pHatInit * wInit;
                        float w1 = pHatPrev * prevR.radW.w * prevM;
                        float wSum = w0 + w1;
                        float denomM = 1.0 + prevM;
                        float mOut = min(denomM, maxM);

                        bool pickPrev = (wSum > 0.0) && (rnd(rng) * wSum >= w0);
                        if (pickPrev)
                        {
                            float pHatSelNoJ = EvalTargetPdf(visView, visNormal, dirPrev, visAlbedo, visRough, visMetal, diffuseOnly, prevR.radW.rgb);
                            float wOut = (pHatSelNoJ > 1e-7) ? min(wSum / (pHatSelNoJ * denomM), 32.0) : 0.0;
                            uint outFlags = RESTIR_VALID_VIS
                                          | (wOut > 0.0 ? RESTIR_HAS_SAMPLE : 0u)
                                          | (prevFlags & RESTIR_IS_SKY)
                                          | (diffuseOnly ? RESTIR_DIFFUSE_ONLY : 0u);
                            res.smpPosNorm = prevR.smpPosNorm;
                            res.radW = float4(prevR.radW.rgb, wOut);
                            res.meta = float4(mOut, asfloat(outFlags), visCamDist, pHatSelNoJ);
                        }
                        else
                        {
                            float wOut = (pHatInit > 1e-7) ? min(wSum / (pHatInit * denomM), 32.0) : 0.0;
                            uint outFlags = RESTIR_VALID_VIS
                                          | (wOut > 0.0 ? RESTIR_HAS_SAMPLE : 0u)
                                          | (smpIsSky ? RESTIR_IS_SKY : 0u)
                                          | (diffuseOnly ? RESTIR_DIFFUSE_ONLY : 0u);
                            res.radW.w = wOut;
                            res.meta = float4(mOut, asfloat(outFlags), visCamDist, pHatInit);
                        }
                    }
                }
            }
        }
    }
    gOutReservoir[px] = res;
}

void RunRestirPass2(uint2 id, uint w, uint h, inout uint rng, inout uint localRays)
{
    uint px = id.y * w + id.x;
    GpuReservoir r0 = gInReservoir[px];
    GpuSurface surf = gInSurface[px];
    uint flags0 = asuint(r0.meta.y);

    if ((flags0 & RESTIR_VALID_VIS) == 0u)
    {
        gOutAcc[id.xy] = float4(surf.directRough.rgb, 1.0);
        gOutReservoir[px] = (GpuReservoir)0;
        return;
    }

    float3 visPos = r0.visPosNorm.xyz;
    float3 visNormal = unpackOct(asuint(r0.visPosNorm.w));
    float3 visView = unpackOct(asuint(surf.visTpView.w));
    float3 visAlbedo = surf.albedoMetal.rgb;
    float visRough = surf.directRough.w;
    float visMetal = surf.albedoMetal.w;
    float visCamDist = r0.meta.z;
    bool diffuseOnly = (flags0 & RESTIR_DIFFUSE_ONLY) != 0u;
    bool splitOn = (i2.y & 8) != 0;

    GpuReservoir sel = r0;
    float wFinal = r0.radW.w;
    float mOut = r0.meta.x;
    float pHatSel = r0.meta.w;
    bool selFromNeighbor = false;

    if ((i2.y & 2) != 0 && i2.z > 0)
    {
        int taps = clamp(i2.z, 1, 8);
        float invK = 1.0 / (float)taps;
        float baseRad = max(prevCamR.w, 4.0);
        float radPx = (diffuseOnly || visRough >= 0.25) ? baseRad : lerp(8.0, baseRad, saturate((visRough - 0.08) / 0.17));
        float rot = rnd(rng) * 2.0 * PI;

        float M0 = max(r0.meta.x, 1.0);
        float c0 = M0 * invK;
        float pHat_q_r0 = r0.meta.w;
        bool r0Has = (flags0 & RESTIR_HAS_SAMPLE) != 0u && r0.radW.w > 0.0;
        float3 r0SmpNorm = unpackOct(asuint(r0.smpPosNorm.w));
        bool r0Sky = (flags0 & RESTIR_IS_SKY) != 0u;

        float m0Accum = 0.0;
        float wSum = 0.0;
        float mSum = M0;
        bool pickedNeighbor = false;

        [loop] for (int k = 0; k < taps; ++k)
        {
            float ang = rot + ((float)k + rnd(rng)) * (2.0 * PI * invK);
            float dist = sqrt(((float)k + 0.25 + 0.75 * rnd(rng)) * invK) * radPx;
            int2 np = int2(id.xy) + int2(round(cos(ang) * dist), round(sin(ang) * dist));
            if (np.x < 0 || np.y < 0 || np.x >= (int)w || np.y >= (int)h || (np.x == (int)id.x && np.y == (int)id.y))
            {
                m0Accum += invK;
                continue;
            }
            if (splitOn && (float)np.x < prevCamU.w)
            {
                m0Accum += invK;
                continue;
            }

            uint npx = (uint)np.y * w + (uint)np.x;
            GpuReservoir rk = gInReservoir[npx];
            uint flagsK = asuint(rk.meta.y);
            if ((flagsK & RESTIR_VALID_VIS) == 0u || rk.meta.x <= 0.0 || ((flagsK & RESTIR_DIFFUSE_ONLY) != 0u) != diffuseOnly)
            {
                m0Accum += invK;
                continue;
            }

            float3 visPosK = rk.visPosNorm.xyz;
            float3 visNormalK = unpackOct(asuint(rk.visPosNorm.w));
            GpuSurface surfK = gInSurface[npx];
            if (dot(visNormal, visNormalK) < 0.85 ||
                abs(dot(visPosK - visPos, visNormal)) > 0.08 * visCamDist ||
                length(visPosK - visPos) > 0.25 * visCamDist ||
                abs(visRough - surfK.directRough.w) > 0.18)
            {
                m0Accum += invK;
                continue;
            }

            float Mk = rk.meta.x;
            mSum += Mk;

            // Neighbor k's sample evaluated at q
            float pHat_q_rk = 0.0;
            if ((flagsK & RESTIR_HAS_SAMPLE) != 0u && rk.radW.w > 0.0)
            {
                bool kSky = (flagsK & RESTIR_IS_SKY) != 0u;
                float3 kSmpNorm = unpackOct(asuint(rk.smpPosNorm.w));
                float3 dirK;
                float Jkq = ComputeJacobian(visPos, visPosK, rk.smpPosNorm.xyz, kSmpNorm, kSky, dirK);
                if (Jkq > 0.0)
                    pHat_q_rk = EvalTargetPdf(visView, visNormal, dirK, visAlbedo, visRough, visMetal, diffuseOnly, rk.radW.rgb) * Jkq;
            }

            float pHat_k_rk = rk.meta.w;
            float denomK = Mk * pHat_k_rk + c0 * pHat_q_rk;
            float mk = (denomK > 1e-8) ? (invK * (Mk * pHat_k_rk) / denomK) : 0.0;
            float wk = mk * pHat_q_rk * rk.radW.w;
            if (wk > 0.0)
            {
                wSum += wk;
                if (rnd(rng) * wSum <= wk)
                {
                    sel = rk;
                    pickedNeighbor = true;
                }
            }

            // Canonical sample r0 evaluated at neighbor k (for pairwise MIS denominator)
            float pHat_k_r0 = 0.0;
            if (r0Has)
            {
                float3 dir0k;
                float Jqk = ComputeJacobian(visPosK, visPos, r0.smpPosNorm.xyz, r0SmpNorm, r0Sky, dir0k);
                if (Jqk > 0.0)
                {
                    float3 viewK = unpackOct(asuint(surfK.visTpView.w));
                    pHat_k_r0 = EvalTargetPdf(viewK, visNormalK, dir0k, surfK.albedoMetal.rgb, surfK.directRough.w,
                                              surfK.albedoMetal.w, diffuseOnly, r0.radW.rgb) * Jqk;
                }
            }
            float denom0 = c0 * pHat_q_r0 + Mk * pHat_k_r0;
            m0Accum += (denom0 > 1e-8) ? (invK * (c0 * pHat_q_r0) / denom0) : invK;
        }

        float w0 = m0Accum * pHat_q_r0 * r0.radW.w;
        if (w0 > 0.0)
        {
            wSum += w0;
            if (!pickedNeighbor || rnd(rng) * wSum <= w0)
            {
                sel = r0;
                pickedNeighbor = false;
            }
        }
        selFromNeighbor = pickedNeighbor;

        float maxM = (float)max(1, i2.w);
        if (camU.w > 0.5) maxM = min(maxM, 14.0);
        mOut = min(mSum, maxM);

        uint selFlags = asuint(sel.meta.y);
        if (wSum > 0.0 && (selFlags & RESTIR_HAS_SAMPLE) != 0u)
        {
            bool selSky = (selFlags & RESTIR_IS_SKY) != 0u;
            float3 dirSel = selSky ? normalize(sel.smpPosNorm.xyz) : normalize(sel.smpPosNorm.xyz - visPos);
            pHatSel = EvalTargetPdf(visView, visNormal, dirSel, visAlbedo, visRough, visMetal, diffuseOnly, sel.radW.rgb);
            wFinal = (pHatSel > 1e-7) ? min(wSum / pHatSel, 32.0) : 0.0;
        }
        else
        {
            pHatSel = 0.0;
            wFinal = 0.0;
        }
    }

    // DXR 1.1 visibility RayQuery validation on reused sample before accepting
    uint selFlags = asuint(sel.meta.y);
    float3 dirFinal = float3(0, 1, 0);
    if (wFinal > 0.0 && (selFlags & RESTIR_HAS_SAMPLE) != 0u)
    {
        bool selSky = (selFlags & RESTIR_IS_SKY) != 0u;
        float3 offsetRo = visPos + visNormal * 2.5e-3;
        bool camMoved = length(prevCamPos.xyz - camPos.xyz) > 1e-4 || length(prevCamF.xyz - camF.xyz) > 1e-4;
        if (selSky)
        {
            dirFinal = normalize(sel.smpPosNorm.xyz);
            if (selFromNeighbor || camMoved)
            {
                localRays++;
                if (TraceOccludedDXR(offsetRo, dirFinal, 1e-4, 1e4))
                    wFinal = 0.0;
            }
        }
        else
        {
            float3 toS = sel.smpPosNorm.xyz - visPos;
            float distS = length(toS);
            if (distS > 5.0e-3)
            {
                dirFinal = toS / distS;
                if (selFromNeighbor || camMoved)
                {
                    float3 smpN = unpackOct(asuint(sel.smpPosNorm.w));
                    float3 faceSmpN = dot(smpN, -dirFinal) >= 0.0 ? smpN : -smpN;
                    float3 endPt = sel.smpPosNorm.xyz + faceSmpN * 2.5e-3;
                    float3 toSOff = endPt - offsetRo;
                    float distOff = length(toSOff);
                    if (distOff > 5.0e-3)
                    {
                        localRays++;
                        if (TraceOccludedDXR(offsetRo, toSOff / distOff, 1e-4, max(distOff - 1.0e-3, 1e-4)))
                            wFinal = 0.0;
                    }
                }
            }
            else
            {
                wFinal = 0.0;
            }
        }
    }

    // Store pixel q's own visible point + final selected indirect sample in currReservoir
    uint outFlags = RESTIR_VALID_VIS
                  | (wFinal > 0.0 ? RESTIR_HAS_SAMPLE : 0u)
                  | (selFlags & RESTIR_IS_SKY)
                  | (diffuseOnly ? RESTIR_DIFFUSE_ONLY : 0u);
    GpuReservoir outR;
    outR.visPosNorm = r0.visPosNorm;
    outR.smpPosNorm = sel.smpPosNorm;
    outR.radW = float4(sel.radW.rgb, wFinal);
    outR.meta = float4(mOut, asfloat(outFlags), visCamDist, wFinal > 0.0 ? pHatSel : 0.0);
    gOutReservoir[px] = outR;

    float3 gi = float3(0, 0, 0);
    if (wFinal > 0.0)
    {
        float ndl = max(dot(visNormal, dirFinal), 0.0);
        gi = EvalBRDF(visView, visNormal, dirFinal, visAlbedo, visRough, visMetal, diffuseOnly) * sel.radW.rgb * ndl * wFinal;
    }
    float3 totalCol = surf.directRough.rgb + surf.visTpView.rgb * min(SafeSanitize(gi), float3(24.0, 24.0, 24.0));
    gOutAcc[id.xy] = float4(min(SafeSanitize(totalCol), float3(24.0, 24.0, 24.0)), 1.0);
}

[numthreads(8, 8, 1)]
void CSTraceDXR(uint3 id : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID)
{
    if (gtid.x == 0 && gtid.y == 0) gsRayCount = 0;
    GroupMemoryBarrierWithGroupSync();

    uint localRays = 0;
    uint w = (uint)resv.x;
    uint h = (uint)resv.y;
    if (id.x < w && id.y < h)
    {
        uint rng = pcg(id.x * 1973u + id.y * 9277u + (uint)i0.x * 26699u + (uint)i2.x * 4999u + 13u);
        if (i2.x == 1)
        {
            RunRestirPass1(id.xy, w, h, rng, localRays);
        }
        else if (i2.x == 2)
        {
            RunRestirPass2(id.xy, w, h, rng, localRays);
        }
        else
        {
            float3 sum = float3(0, 0, 0);
            int spp = max(1, i0.y);
            int maxB = max(1, i0.z);

            [loop] for (int s = 0; s < spp; ++s)
            {
                float2 uv = float2((float)id.x + rnd(rng), (float)id.y + rnd(rng)) * resv.zw;
                float2 ndc = float2((uv.x - camF.w) * 2.0, -(uv.y - camR.w) * 2.0);
                float3 ro = camPos.xyz;
                float3 rd = normalize(camF.xyz + camR.xyz * ndc.x + camU.xyz * ndc.y);
                sum += min(TracePathTailDXR(ro, rd, float3(1, 1, 1), true, 0, maxB, rng, localRays), float3(24.0, 24.0, 24.0));
            }
            float cnt = (float)i1.x;
            float3 prev = cnt > 0.0 ? gPrevAcc[id.xy].rgb : float3(0, 0, 0);
            float3 accum = (prev * cnt + sum) / (cnt + (float)spp);
            gOutAcc[id.xy] = float4(accum, 1.0);
        }
    }

    if (localRays > 0u) InterlockedAdd(gsRayCount, localRays);
    GroupMemoryBarrierWithGroupSync();
    if (gtid.x == 0 && gtid.y == 0 && gsRayCount > 0u)
        gRayCounter.InterlockedAdd(0, gsRayCount);
}
#endif

// ---- D3D11 software BVH traversal (exact same scene & shading) ----

float3 SafeInvDir(float3 rd)
{
    return float3(
        abs(rd.x) > 1e-8 ? 1.0 / rd.x : (rd.x >= 0.0 ? 1e8 : -1e8),
        abs(rd.y) > 1e-8 ? 1.0 / rd.y : (rd.y >= 0.0 ? 1e8 : -1e8),
        abs(rd.z) > 1e-8 ? 1.0 / rd.z : (rd.z >= 0.0 ? 1e8 : -1e8)
    );
}

bool HitAABB(float3 bmin, float3 bmax, float3 ro, float3 invD, float tmax, out float tEnter)
{
    float3 t0 = (bmin - ro) * invD;
    float3 t1 = (bmax - ro) * invD;
    float3 tminV = min(t0, t1);
    float3 tmaxV = max(t0, t1);
    tEnter = max(max(tminV.x, tminV.y), max(tminV.z, 0.0));
    float tExit = min(min(tmaxV.x, tmaxV.y), min(tmaxV.z, tmax));
    return tEnter <= tExit;
}

bool HitTri(GpuTri tri, float3 ro, float3 rd, float tmin, float tmax, out float t, out float2 bary)
{
    float3 pvec = cross(rd, tri.e2.xyz);
    float det = dot(tri.e1.xyz, pvec);
    if (abs(det) < 1e-8) { t = tmax; bary = float2(0, 0); return false; }
    float invDet = 1.0 / det;
    float3 tvec = ro - tri.p0.xyz;
    float u = dot(tvec, pvec) * invDet;
    if (u < 0.0 || u > 1.0) { t = tmax; bary = float2(0, 0); return false; }
    float3 qvec = cross(tvec, tri.e1.xyz);
    float v = dot(rd, qvec) * invDet;
    if (v < 0.0 || u + v > 1.0) { t = tmax; bary = float2(0, 0); return false; }
    t = dot(tri.e2.xyz, qvec) * invDet;
    if (t <= tmin || t >= tmax) { bary = float2(0, 0); return false; }
    bary = float2(u, v);
    return true;
}

bool TraceClosestBVH(float3 ro, float3 rd, float tmin, float tmax, out float hitT, out uint triIdx, out float2 bary)
{
    hitT = tmax;
    triIdx = 0;
    bary = float2(0, 0);
    if (i1.w <= 0) return false;

    float3 invD = SafeInvDir(rd);
    uint stack[40];
    int sp = 0;
    float rootT;
    GpuBvhNode root = gBvh[0];
    if (!HitAABB(root.bminLeft.xyz, root.bmaxCount.xyz, ro, invD, hitT, rootT)) return false;
    stack[sp++] = 0u;

    bool hit = false;
    [loop] while (sp > 0)
    {
        uint ni = stack[--sp];
        GpuBvhNode node = gBvh[ni];
        uint leftOrFirst = asuint(node.bminLeft.w);
        uint count = asuint(node.bmaxCount.w);
        if (count > 0u)
        {
            [loop] for (uint k = 0u; k < count; ++k)
            {
                float t; float2 b;
                if (HitTri(gTris[leftOrFirst + k], ro, rd, tmin, hitT, t, b))
                {
                    hitT = t;
                    triIdx = leftOrFirst + k;
                    bary = b;
                    hit = true;
                }
            }
        }
        else
        {
            uint lc = leftOrFirst;
            uint rc = leftOrFirst + 1u;
            GpuBvhNode ln = gBvh[lc];
            GpuBvhNode rn = gBvh[rc];
            float tl, tr;
            bool hl = HitAABB(ln.bminLeft.xyz, ln.bmaxCount.xyz, ro, invD, hitT, tl);
            bool hr = HitAABB(rn.bminLeft.xyz, rn.bmaxCount.xyz, ro, invD, hitT, tr);
            if (hl && hr)
            {
                if (tl < tr)
                {
                    if (sp < 39) stack[sp++] = rc;
                    if (sp < 39) stack[sp++] = lc;
                }
                else
                {
                    if (sp < 39) stack[sp++] = lc;
                    if (sp < 39) stack[sp++] = rc;
                }
            }
            else if (hl) { if (sp < 39) stack[sp++] = lc; }
            else if (hr) { if (sp < 39) stack[sp++] = rc; }
        }
    }
    return hit;
}

bool TraceOccludedBVH(float3 ro, float3 rd, float tmin, float tmax)
{
    if (i1.w <= 0) return false;
    float3 invD = SafeInvDir(rd);
    uint stack[40];
    int sp = 0;
    float rootT;
    GpuBvhNode root = gBvh[0];
    if (!HitAABB(root.bminLeft.xyz, root.bmaxCount.xyz, ro, invD, tmax, rootT)) return false;
    stack[sp++] = 0u;

    [loop] while (sp > 0)
    {
        uint ni = stack[--sp];
        GpuBvhNode node = gBvh[ni];
        uint leftOrFirst = asuint(node.bminLeft.w);
        uint count = asuint(node.bmaxCount.w);
        if (count > 0u)
        {
            [loop] for (uint k = 0u; k < count; ++k)
            {
                float t; float2 b;
                if (HitTri(gTris[leftOrFirst + k], ro, rd, tmin, tmax, t, b))
                    return true;
            }
        }
        else
        {
            uint lc = leftOrFirst;
            uint rc = leftOrFirst + 1u;
            float tTmp;
            GpuBvhNode ln = gBvh[lc];
            GpuBvhNode rn = gBvh[rc];
            if (HitAABB(ln.bminLeft.xyz, ln.bmaxCount.xyz, ro, invD, tmax, tTmp) && sp < 39) stack[sp++] = lc;
            if (HitAABB(rn.bminLeft.xyz, rn.bmaxCount.xyz, ro, invD, tmax, tTmp) && sp < 39) stack[sp++] = rc;
        }
    }
    return false;
}

[numthreads(8, 8, 1)]
void CSTraceD3D11(uint3 id : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID)
{
    if (gtid.x == 0 && gtid.y == 0) gsRayCount = 0;
    GroupMemoryBarrierWithGroupSync();

    uint localRays = 0;
    uint w = (uint)resv.x;
    uint h = (uint)resv.y;
    if (id.x < w && id.y < h)
    {
        uint rng = pcg(id.x * 1973u + id.y * 9277u + (uint)i0.x * 26699u + 13u);
        float3 sum = float3(0, 0, 0);
        int spp = max(1, i0.y);
        int maxB = max(1, i0.z);

        [loop] for (int s = 0; s < spp; ++s)
        {
            float2 uv = float2((float)id.x + rnd(rng), (float)id.y + rnd(rng)) * resv.zw;
            float2 ndc = float2((uv.x - camF.w) * 2.0, -(uv.y - camR.w) * 2.0);
            float3 ro = camPos.xyz;
            float3 rd = normalize(camF.xyz + camR.xyz * ndc.x + camU.xyz * ndc.y);

            float3 tp = float3(1, 1, 1);
            float3 rad = float3(0, 0, 0);
            bool prevSpec = true;

            [loop] for (int b = 0; b < maxB; ++b)
            {
                localRays++;
                float hitT; uint triIdx; float2 bary;
                bool hitGeo = TraceClosestBVH(ro, rd, 1e-4, 1e4, hitT, triIdx, bary);
                float animT; float3 animN;
                if (HitAnimLight(ro, rd, 1e-4, hitT, animT, animN))
                {
                    rad += tp * kAnimLightEmit * (prevSpec ? 1.0 : 0.35);
                    break;
                }
                if (!hitGeo)
                {
                    rad += tp * evalSky(rd);
                    break;
                }
                ShadeResult sr = ShadeHit(ro, rd, hitT, triIdx, bary, prevSpec, rng);
                if (sr.terminated)
                {
                    rad += tp * sr.emit;
                    break;
                }
                if (sr.hasNee && sr.neeTMax > 1e-4)
                {
                    localRays++;
                    if (!TraceOccludedBVH(sr.neeRo, sr.neeRd, 1e-4, sr.neeTMax))
                        rad += tp * sr.neeContrib;
                }
                if (camU.w > 0.5)
                {
                    GpuTri tri = gTris[triIdx];
                    GpuMat mat = gMats[asuint(tri.p0.w)];
                    float rough = clamp(mat.albedoRough.w, 0.015, 1.0);
                    if (rough > 0.05)
                    {
                        float3 hitPos = ro + rd * hitT;
                        float wB = 1.0 - bary.x - bary.y;
                        float3 gn = normalize(cross(tri.e1.xyz, tri.e2.xyz));
                        float3 sn = normalize(tri.n0.xyz * wB + tri.n1.xyz * bary.x + tri.n2.xyz * bary.y);
                        bool ff = dot(rd, gn) < 0.0;
                        float3 fgn = ff ? gn : -gn;
                        float3 ffn = ff ? sn : -sn;
                        if (dot(ffn, fgn) < 0.05) ffn = fgn;
                        float3 albedo = mat.albedoRough.rgb;
                        if ((asuint(mat.emitColFlags.w) & 1u) != 0u)
                        {
                            float2 cell = floor(hitPos.xz * 0.85 + 1e-4);
                            albedo *= (fmod(abs(cell.x + cell.y), 2.0) < 0.5 ? 1.0 : 0.32);
                        }
                        bool aValid; float3 aRo, aRd, aContrib; float aTMax;
                        SampleAnimLightNEE(hitPos, ffn, fgn, -rd, albedo, rough, saturate(mat.metalIorTransEmit.x), rng,
                                           aValid, aRo, aRd, aTMax, aContrib);
                        if (aValid && aTMax > 1e-4)
                        {
                            localRays++;
                            if (!TraceOccludedBVH(aRo, aRd, 1e-4, aTMax))
                                rad += tp * aContrib;
                        }
                    }
                }
                ro = sr.nextRo;
                rd = sr.nextRd;
                tp *= sr.nextWeight;
                prevSpec = sr.nextSpecular;

                if (b >= 2)
                {
                    float p = clamp(max(tp.r, max(tp.g, tp.b)), 0.05, 0.95);
                    if (rnd(rng) > p) break;
                    tp /= p;
                }
            }
            sum += min(rad, float3(24.0, 24.0, 24.0));
        }
        float cnt = (float)i1.x;
        float3 prev = cnt > 0.0 ? gPrevAcc[id.xy].rgb : float3(0, 0, 0);
        float3 accum = (prev * cnt + sum) / (cnt + (float)spp);
        gOutAcc[id.xy] = float4(accum, 1.0);
    }

    if (localRays > 0u) InterlockedAdd(gsRayCount, localRays);
    GroupMemoryBarrierWithGroupSync();
    if (gtid.x == 0 && gtid.y == 0 && gsRayCount > 0u)
        gRayCounter.InterlockedAdd(0, gsRayCount);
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

float3 toSrgb(float3 c)
{
    c = saturate(c);
    return lerp(c * 12.92, 1.055 * pow(c, 1.0 / 2.4) - 0.055, step(0.0031308, c));
}

[numthreads(8, 8, 1)]
void CSPost(uint3 id : SV_DispatchThreadID)
{
    uint w = (uint)resv.x;
    uint h = (uint)resv.y;
    if (id.x >= w || id.y >= h) return;

    float2 uv = (float2(id.xy) + 0.5) * resv.zw;
    float3 c = gPrevAcc[id.xy].rgb * exp2(skyHor.w);
    int tm = (int)(postParams.x + 0.5);
    float shoulder = max(postParams.y, 0.25);
    if (tm == 1)      c = AgxTonemap(c, shoulder);
    else if (tm == 2) c = HdrShoulderTonemap(c, shoulder);
    else              c = AcesTonemap(c * 0.9, shoulder);
    c = toSrgb(c);
    float vig = lerp(1.0, pow(max(16.0 * uv.x * uv.y * (1.0 - uv.x) * (1.0 - uv.y), 1e-4), 0.18), 0.28);
    c *= vig;
    float nz = frac(sin(dot(float2(id.xy), float2(12.9898, 78.233))) * 43758.5453);
    c += (nz - 0.5) / 255.0;
    if ((i2.y & 8) != 0 && abs((float)id.x - prevCamU.w) < 1.25)
        c = float3(0.38, 0.92, 0.72);
    gOutAcc[id.xy] = float4(saturate(c), 1.0);
}
