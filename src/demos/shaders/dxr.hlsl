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

#if defined(BINDLESS) || defined(D3D12)
SRV(RaytracingAccelerationStructure, gScene, 0);
#endif
SRV(StructuredBuffer<GpuTri>, gTris, 1);
SRV(StructuredBuffer<GpuMat>, gMats, 2);
SRV(StructuredBuffer<uint>, gLightTris, 3);
SRV(Texture2D<float4>, gPrevAcc, 4);
SRV(StructuredBuffer<GpuBvhNode>, gBvh, 5);

UAV(RWTexture2D<float4>, gOutAcc, 0);
UAV(RWByteAddressBuffer, gRayCounter, 1);

cbuffer TraceCB : register(b0)
{
    float4 camPos;  // xyz, pad
    float4 camF;    // forward.xyz, safeCx
    float4 camR;    // right * tanHalf * aspect, safeCy
    float4 camU;    // up * tanHalf, exposure
    float4 resv;    // w, h, 1/w, 1/h
    float4 skyZen;  // zenith rgb, envIntensity
    float4 skyHor;  // horizon rgb, exposurePost
    int4 i0;        // frameSeed, spp, maxBounces, triCount
    int4 i1;        // accumCount, lightTriCount, presetIdx, bvhNodeCount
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
                if (!TraceClosestDXR(ro, rd, 1e-4, 1e4, hitT, triIdx, bary))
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
        float3 avg = sum / (float)spp;
        float cnt = (float)i1.x;
        float3 prev = cnt > 0.0 ? gPrevAcc[id.xy].rgb : float3(0, 0, 0);
        float3 accum = (prev * cnt + avg) / (cnt + (float)spp);
        gOutAcc[id.xy] = float4(accum, 1.0);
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
                if (!TraceClosestBVH(ro, rd, 1e-4, 1e4, hitT, triIdx, bary))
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
        float3 avg = sum / (float)spp;
        float cnt = (float)i1.x;
        float3 prev = cnt > 0.0 ? gPrevAcc[id.xy].rgb : float3(0, 0, 0);
        float3 accum = (prev * cnt + avg) / (cnt + (float)spp);
        gOutAcc[id.xy] = float4(accum, 1.0);
    }

    if (localRays > 0u) InterlockedAdd(gsRayCount, localRays);
    GroupMemoryBarrierWithGroupSync();
    if (gtid.x == 0 && gtid.y == 0 && gsRayCount > 0u)
        gRayCounter.InterlockedAdd(0, gsRayCount);
}

float3 aces(float3 x)
{
    return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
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
    c = aces(c * 0.9);
    c = toSrgb(c);
    float vig = lerp(1.0, pow(max(16.0 * uv.x * uv.y * (1.0 - uv.x) * (1.0 - uv.y), 1e-4), 0.18), 0.28);
    c *= vig;
    float nz = frac(sin(dot(float2(id.xy), float2(12.9898, 78.233))) * 43758.5453);
    c += (nz - 0.5) / 255.0;
    gOutAcc[id.xy] = float4(saturate(c), 1.0);
}
