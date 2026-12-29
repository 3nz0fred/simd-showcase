// DXR RayQuery Lab: Hardware-accelerated inline ray tracing (DXR 1.1 RayQuery on RT Cores via D3D12.2 SM 6.6)
// with an identical software BVH compute path on D3D11 cs_5_0 (and automatic lost-device fallback).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "demo.h"
#include "demo_gpu.h"
#include "demo_gpu12.h"
#include "demo_shaders.h"
#include "demo_ui.h"
#include "../glass_ui.h"

namespace {

constexpr float kPi = 3.14159265359f;

struct V3 {
    float x = 0, y = 0, z = 0;
    V3() = default;
    V3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    V3 operator+(V3 o) const { return { x + o.x, y + o.y, z + o.z }; }
    V3 operator-(V3 o) const { return { x - o.x, y - o.y, z - o.z }; }
    V3 operator*(float s) const { return { x * s, y * s, z * s }; }
};
float Dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 Cross(V3 a, V3 b) { return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x }; }
float Len(V3 a) { return std::sqrt(Dot(a, a)); }
V3 Norm(V3 a) { const float l = Len(a); return l > 1e-8f ? a * (1.0f / l) : V3(0, 1, 0); }
V3 Min3(V3 a, V3 b) { return { std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z) }; }
V3 Max3(V3 a, V3 b) { return { std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z) }; }

// GPU-aligned structs (match dxr.hlsl exactly)
struct GpuTri {
    float p0[4]; // v0.xyz, asfloat(matId)
    float e1[4]; // (v1 - v0).xyz, 0
    float e2[4]; // (v2 - v0).xyz, 0
    float n0[4];
    float n1[4];
    float n2[4];
};
struct GpuMat {
    float albedoRough[4];
    float metalIorTransEmit[4];
    float emitColFlags[4];
};
struct GpuBvhNode {
    float bminLeft[4];
    float bmaxCount[4];
};
struct TraceCB {
    float camPos[4];
    float camF[4];
    float camR[4];
    float camU[4];
    float prevCamPos[4];
    float prevCamF[4];
    float prevCamR[4];
    float prevCamU[4];
    float resv[4];
    float skyZen[4];
    float skyHor[4];
    int i0[4];
    int i1[4];
    int i2[4];
    float postParams[4];
};
struct GpuReservoir {
    float visPosNorm[4];
    float smpPosNorm[4];
    float radW[4];
    float meta[4];
};
struct GpuSurface {
    float directRough[4];
    float albedoMetal[4];
    float visTpView[4];
};
static_assert(sizeof(GpuTri) == 96, "GpuTri size");
static_assert(sizeof(GpuMat) == 48, "GpuMat size");
static_assert(sizeof(GpuBvhNode) == 32, "GpuBvhNode size");
static_assert(sizeof(TraceCB) == 240, "TraceCB size");
static_assert(sizeof(GpuReservoir) == 64, "GpuReservoir size");
static_assert(sizeof(GpuSurface) == 48, "GpuSurface size");

struct Tri {
    V3 v0, v1, v2;
    V3 n0, n1, n2;
    uint32_t matId = 0;
    V3 bmin, bmax, centroid;
};

struct MeshBuilder {
    std::vector<Tri> tris;
    std::vector<GpuMat> mats;

    uint32_t AddMat(float r, float g, float b, float rough, float metal = 0.0f, float ior = 1.5f,
                    float trans = 0.0f, float emitStr = 0.0f, float er = 1.0f, float eg = 1.0f, float eb = 1.0f,
                    uint32_t flags = 0)
    {
        GpuMat m = {};
        m.albedoRough[0] = r; m.albedoRough[1] = g; m.albedoRough[2] = b; m.albedoRough[3] = rough;
        m.metalIorTransEmit[0] = metal; m.metalIorTransEmit[1] = ior; m.metalIorTransEmit[2] = trans; m.metalIorTransEmit[3] = emitStr;
        m.emitColFlags[0] = er; m.emitColFlags[1] = eg; m.emitColFlags[2] = eb;
        std::memcpy(&m.emitColFlags[3], &flags, sizeof(uint32_t));
        mats.push_back(m);
        return (uint32_t)(mats.size() - 1);
    }

    void PushTri(V3 v0, V3 v1, V3 v2, V3 n0, V3 n1, V3 n2, uint32_t matId)
    {
        Tri t;
        t.v0 = v0; t.v1 = v1; t.v2 = v2;
        t.n0 = Norm(n0); t.n1 = Norm(n1); t.n2 = Norm(n2);
        t.matId = matId;
        t.bmin = Min3(v0, Min3(v1, v2));
        t.bmax = Max3(v0, Max3(v1, v2));
        t.centroid = (v0 + v1 + v2) * (1.0f / 3.0f);
        tris.push_back(t);
    }

    void PushFlatTri(V3 v0, V3 v1, V3 v2, uint32_t matId)
    {
        const V3 n = Norm(Cross(v1 - v0, v2 - v0));
        PushTri(v0, v1, v2, n, n, n, matId);
    }

    void AddQuad(V3 p, V3 ex, V3 ey, uint32_t matId)
    {
        const V3 n = Norm(Cross(ex, ey));
        const V3 p1 = p + ex, p2 = p + ex + ey, p3 = p + ey;
        PushTri(p, p1, p2, n, n, n, matId);
        PushTri(p, p2, p3, n, n, n, matId);
    }

    void AddBox(V3 c, float hx, float hy, float hz, float yaw, uint32_t matId)
    {
        const float cs = std::cos(yaw), sn = std::sin(yaw);
        const auto rot = [&](V3 p) { return c + V3(p.x * cs + p.z * sn, p.y, -p.x * sn + p.z * cs); };
        const auto xform = [&](V3 p) { return rot(p); };
        // +Z, -Z, +X, -X, +Y, -Y (outward normals)
        AddQuad(xform({ -hx, -hy,  hz }), rot({ 2 * hx, 0, 0 }) - c, rot({ 0, 2 * hy, 0 }) - c, matId);
        AddQuad(xform({  hx, -hy, -hz }), rot({ -2 * hx, 0, 0 }) - c, rot({ 0, 2 * hy, 0 }) - c, matId);
        AddQuad(xform({  hx, -hy,  hz }), rot({ 0, 0, -2 * hz }) - c, rot({ 0, 2 * hy, 0 }) - c, matId);
        AddQuad(xform({ -hx, -hy, -hz }), rot({ 0, 0, 2 * hz }) - c, rot({ 0, 2 * hy, 0 }) - c, matId);
        AddQuad(xform({ -hx,  hy,  hz }), rot({ 2 * hx, 0, 0 }) - c, rot({ 0, 0, -2 * hz }) - c, matId);
        AddQuad(xform({ -hx, -hy, -hz }), rot({ 2 * hx, 0, 0 }) - c, rot({ 0, 0, 2 * hz }) - c, matId);
    }

    void AddGeodesicSphere(V3 c, float radius, int subdiv, uint32_t matId, bool smooth = true)
    {
        const float t = (1.0f + std::sqrt(5.0f)) * 0.5f;
        std::vector<V3> v = {
            Norm({ -1,  t,  0 }), Norm({  1,  t,  0 }), Norm({ -1, -t,  0 }), Norm({  1, -t,  0 }),
            Norm({  0, -1,  t }), Norm({  0,  1,  t }), Norm({  0, -1, -t }), Norm({  0,  1, -t }),
            Norm({  t,  0, -1 }), Norm({  t,  0,  1 }), Norm({ -t,  0, -1 }), Norm({ -t,  0,  1 }),
        };
        struct F { int a, b, d; };
        std::vector<F> faces = {
            {0,11,5},{0,5,1},{0,1,7},{0,7,10},{0,10,11},
            {1,5,9},{5,11,4},{11,10,2},{10,7,6},{7,1,8},
            {3,9,4},{3,4,2},{3,2,6},{3,6,8},{3,8,9},
            {4,9,5},{2,4,11},{6,2,10},{8,6,7},{9,8,1}
        };
        for (F& f : faces) {
            if (Dot(Cross(v[f.b] - v[f.a], v[f.d] - v[f.a]), v[f.a] + v[f.b] + v[f.d]) < 0.0f)
                std::swap(f.b, f.d);
        }
        auto mid = [&](int i, int j) {
            v.push_back(Norm((v[i] + v[j]) * 0.5f));
            return (int)v.size() - 1;
        };
        for (int s = 0; s < subdiv; ++s) {
            std::vector<F> next;
            next.reserve(faces.size() * 4);
            for (const F& f : faces) {
                const int m01 = mid(f.a, f.b);
                const int m12 = mid(f.b, f.d);
                const int m20 = mid(f.d, f.a);
                next.push_back({ f.a, m01, m20 });
                next.push_back({ m01, f.b, m12 });
                next.push_back({ m20, m12, f.d });
                next.push_back({ m01, m12, m20 });
            }
            faces.swap(next);
        }
        for (const F& f : faces) {
            const V3 p0 = c + v[f.a] * radius;
            const V3 p1 = c + v[f.b] * radius;
            const V3 p2 = c + v[f.d] * radius;
            if (smooth) PushTri(p0, p1, p2, v[f.a], v[f.b], v[f.d], matId);
            else PushFlatTri(p0, p1, p2, matId);
        }
    }

    void AddTorusKnot(V3 c, float scale, int p, int q, int segU, int segV, float tubeR, uint32_t matId)
    {
        auto curve = [&](float u) {
            const float r = (2.0f + std::cos(q * u)) * 0.36f;
            return V3(r * std::cos(p * u), std::sin(q * u) * 0.36f, r * std::sin(p * u)) * scale;
        };
        std::vector<V3> ringPos(segU * segV), ringNrm(segU * segV);
        for (int i = 0; i < segU; ++i) {
            const float u = (float)i / (float)segU * 2.0f * kPi;
            const float du = 0.002f;
            const V3 pos = c + curve(u);
            const V3 T = Norm(curve(u + du) - curve(u - du));
            const V3 up = std::fabs(T.y) < 0.92f ? V3(0, 1, 0) : V3(1, 0, 0);
            const V3 B = Norm(Cross(T, up));
            const V3 N = Norm(Cross(B, T));
            for (int j = 0; j < segV; ++j) {
                const float v = (float)j / (float)segV * 2.0f * kPi;
                const V3 nrm = Norm(N * std::cos(v) + B * std::sin(v));
                ringPos[i * segV + j] = pos + nrm * tubeR;
                ringNrm[i * segV + j] = nrm;
            }
        }
        for (int i = 0; i < segU; ++i) {
            const int i1 = (i + 1) % segU;
            for (int j = 0; j < segV; ++j) {
                const int j1 = (j + 1) % segV;
                const int a = i * segV + j, b = i1 * segV + j, d = i1 * segV + j1, e = i * segV + j1;
                if (Dot(Cross(ringPos[b] - ringPos[a], ringPos[d] - ringPos[a]), ringNrm[a]) >= 0.0f) {
                    PushTri(ringPos[a], ringPos[b], ringPos[d], ringNrm[a], ringNrm[b], ringNrm[d], matId);
                    PushTri(ringPos[a], ringPos[d], ringPos[e], ringNrm[a], ringNrm[d], ringNrm[e], matId);
                } else {
                    PushTri(ringPos[a], ringPos[d], ringPos[b], ringNrm[a], ringNrm[d], ringNrm[b], matId);
                    PushTri(ringPos[a], ringPos[e], ringPos[d], ringNrm[a], ringNrm[e], ringNrm[d], matId);
                }
            }
        }
    }

    void AddPrism(V3 c, float radius, float crownH, float pavH, int sides, float yaw, uint32_t matId)
    {
        std::vector<V3> topRing(sides), midRing(sides);
        for (int i = 0; i < sides; ++i) {
            const float a = yaw + (float)i / (float)sides * 2.0f * kPi;
            midRing[i] = c + V3(std::cos(a) * radius, 0.0f, std::sin(a) * radius);
            topRing[i] = c + V3(std::cos(a) * radius * 0.58f, crownH, std::sin(a) * radius * 0.58f);
        }
        const V3 topC = c + V3(0, crownH, 0);
        const V3 botTip = c + V3(0, -pavH, 0);
        auto emitOut = [&](V3 p0, V3 p1, V3 p2) {
            const V3 fc = (p0 + p1 + p2) * (1.0f / 3.0f);
            if (Dot(Cross(p1 - p0, p2 - p0), fc - c) < 0.0f) std::swap(p1, p2);
            PushFlatTri(p0, p1, p2, matId);
        };
        for (int i = 0; i < sides; ++i) {
            const int j = (i + 1) % sides;
            emitOut(topC, topRing[j], topRing[i]);
            emitOut(topRing[i], topRing[j], midRing[j]);
            emitOut(topRing[i], midRing[j], midRing[i]);
            emitOut(midRing[i], midRing[j], botTip);
        }
    }

    void AddCrystalPillar(V3 base, float radius, float height, int sides, float yaw, uint32_t matId)
    {
        std::vector<V3> bot(sides), shoulder(sides);
        for (int i = 0; i < sides; ++i) {
            const float a = yaw + (float)i / (float)sides * 2.0f * kPi;
            bot[i] = base + V3(std::cos(a) * radius, 0.0f, std::sin(a) * radius);
            shoulder[i] = base + V3(std::cos(a) * radius * 0.88f, height * 0.78f, std::sin(a) * radius * 0.88f);
        }
        const V3 botC = base;
        const V3 tip = base + V3(0, height, 0);
        const V3 midC = base + V3(0, height * 0.45f, 0);
        auto emitOut = [&](V3 p0, V3 p1, V3 p2) {
            const V3 fc = (p0 + p1 + p2) * (1.0f / 3.0f);
            if (Dot(Cross(p1 - p0, p2 - p0), fc - midC) < 0.0f) std::swap(p1, p2);
            PushFlatTri(p0, p1, p2, matId);
        };
        for (int i = 0; i < sides; ++i) {
            const int j = (i + 1) % sides;
            emitOut(botC, bot[i], bot[j]);
            emitOut(bot[i], shoulder[i], shoulder[j]);
            emitOut(bot[i], shoulder[j], bot[j]);
            emitOut(shoulder[i], tip, shoulder[j]);
        }
    }

    void AddSierpinski(V3 c, float radius, int depth, uint32_t matId)
    {
        const float h = std::sqrt(2.0f / 3.0f);
        const float r = std::sqrt(8.0f / 9.0f);
        const V3 a = c + V3(0.0f, radius * 1.15f, 0.0f);
        const V3 b = c + V3(0.0f, -radius * (h - 0.15f), radius * r);
        const V3 d = c + V3(-radius * r * 0.866025f, -radius * (h - 0.15f), -radius * r * 0.5f);
        const V3 e = c + V3( radius * r * 0.866025f, -radius * (h - 0.15f), -radius * r * 0.5f);
        auto emitTet = [&](V3 p0, V3 p1, V3 p2, V3 p3) {
            const V3 tc = (p0 + p1 + p2 + p3) * 0.25f;
            auto face = [&](V3 x, V3 y, V3 z) {
                const V3 fc = (x + y + z) * (1.0f / 3.0f);
                if (Dot(Cross(y - x, z - x), fc - tc) < 0.0f) std::swap(y, z);
                PushFlatTri(x, y, z, matId);
            };
            face(p0, p1, p2); face(p0, p2, p3); face(p0, p3, p1); face(p1, p3, p2);
        };
        auto rec = [&](auto& self, V3 p0, V3 p1, V3 p2, V3 p3, int dep) -> void {
            if (dep <= 0) { emitTet(p0, p1, p2, p3); return; }
            const V3 m01 = (p0 + p1) * 0.5f, m02 = (p0 + p2) * 0.5f, m03 = (p0 + p3) * 0.5f;
            const V3 m12 = (p1 + p2) * 0.5f, m13 = (p1 + p3) * 0.5f, m23 = (p2 + p3) * 0.5f;
            self(self, p0, m01, m02, m03, dep - 1);
            self(self, m01, p1, m12, m13, dep - 1);
            self(self, m02, m12, p2, m23, dep - 1);
            self(self, m03, m13, m23, p3, dep - 1);
        };
        rec(rec, a, b, d, e, depth);
    }

    void AddArch(V3 baseCenter, float halfSpan, float pillarH, float thick, float depth, int segs, uint32_t matId)
    {
        AddBox(baseCenter + V3(-halfSpan, pillarH * 0.5f, 0), thick * 0.5f, pillarH * 0.5f, depth * 0.5f, 0, matId);
        AddBox(baseCenter + V3( halfSpan, pillarH * 0.5f, 0), thick * 0.5f, pillarH * 0.5f, depth * 0.5f, 0, matId);
        const float rIn = std::max(0.2f, halfSpan - thick * 0.5f);
        const float rOut = halfSpan + thick * 0.5f;
        const float hz = depth * 0.5f;
        const V3 center = baseCenter + V3(0, pillarH, 0);
        for (int i = 0; i < segs; ++i) {
            const float a0 = (float)i / (float)segs * kPi;
            const float a1 = (float)(i + 1) / (float)segs * kPi;
            const V3 i0f = center + V3(-std::cos(a0) * rIn,  std::sin(a0) * rIn,   hz);
            const V3 i1f = center + V3(-std::cos(a1) * rIn,  std::sin(a1) * rIn,   hz);
            const V3 o0f = center + V3(-std::cos(a0) * rOut, std::sin(a0) * rOut,  hz);
            const V3 o1f = center + V3(-std::cos(a1) * rOut, std::sin(a1) * rOut,  hz);
            const V3 i0b = center + V3(-std::cos(a0) * rIn,  std::sin(a0) * rIn,  -hz);
            const V3 i1b = center + V3(-std::cos(a1) * rIn,  std::sin(a1) * rIn,  -hz);
            const V3 o0b = center + V3(-std::cos(a0) * rOut, std::sin(a0) * rOut, -hz);
            const V3 o1b = center + V3(-std::cos(a1) * rOut, std::sin(a1) * rOut, -hz);
            // Front & back faces
            PushFlatTri(i0f, o0f, o1f, matId); PushFlatTri(i0f, o1f, i1f, matId);
            PushFlatTri(i0b, o1b, o0b, matId); PushFlatTri(i0b, i1b, o1b, matId);
            // Outer & inner rims
            PushFlatTri(o0f, o0b, o1b, matId); PushFlatTri(o0f, o1b, o1f, matId);
            PushFlatTri(i0f, i1b, i0b, matId); PushFlatTri(i0f, i1f, i1b, matId);
        }
    }
};

struct PresetDef {
    const char* key;
    const char* name;
    const char* desc;
    float yaw, pitch, dist, target[3], fov;
    float skyZen[3], skyHor[3], envInt, exposure;
    int bounces;
};

const PresetDef kPresets[] = {
    { "glass", "Glass & Mirrors",
      "Geodesic crystal glass sphere, gold torus knot & chrome spheres in a Cornell-inspired mirror gallery.",
      0.24f, 0.20f, 7.6f, { 0.0f, 1.35f, 0.0f }, 40.0f,
      { 0.04f, 0.06f, 0.12f }, { 0.01f, 0.015f, 0.03f }, 0.45f, 0.05f, 6 },
    { "prism", "Faceted Prism",
      "Brilliant-cut diamond & faceted quartz crystal pillars casting crisp shadows and multi-bounce reflections.",
      0.48f, 0.28f, 8.2f, { 0.0f, 1.15f, 0.0f }, 38.0f,
      { 0.06f, 0.10f, 0.20f }, { 0.02f, 0.025f, 0.045f }, 0.65f, 0.10f, 6 },
    { "sierpinski", "Sierpinski Pyramid",
      "16,384-triangle recursive 3D Sierpinski tetrahedron flanked by mirrors, showcasing hardware BVH speed.",
      0.32f, 0.26f, 6.8f, { 0.0f, 1.15f, 0.0f }, 38.0f,
      { 0.05f, 0.08f, 0.18f }, { 0.015f, 0.02f, 0.04f }, 0.60f, 0.10f, 5 },
    { "mirror", "Mirror Hall",
      "Infinite-reflection corridor of metallic arches, mirrored walls, neon strips and floating glass & gold.",
      0.08f, 0.08f, 6.4f, { 0.0f, 1.65f, -1.5f }, 52.0f,
      { 0.02f, 0.03f, 0.07f }, { 0.008f, 0.01f, 0.02f }, 0.30f, 0.10f, 6 },
};
constexpr int kPresetCount = (int)(sizeof(kPresets) / sizeof(kPresets[0]));

void BuildPresetScene(int preset, MeshBuilder& mb)
{
    mb.tris.clear();
    mb.mats.clear();
    if (preset == 0) {
        // Preset 0: Glass & Mirrors
        const uint32_t mFloor = mb.AddMat(0.76f, 0.78f, 0.82f, 0.09f, 0.0f, 1.5f, 0.0f, 0.0f, 1, 1, 1, 1u);
        const uint32_t mWallW = mb.AddMat(0.78f, 0.78f, 0.80f, 0.88f);
        const uint32_t mWallR = mb.AddMat(0.74f, 0.10f, 0.12f, 0.88f);
        const uint32_t mWallG = mb.AddMat(0.10f, 0.66f, 0.30f, 0.88f);
        const uint32_t mMirror = mb.AddMat(0.95f, 0.96f, 0.98f, 0.02f, 1.0f);
        const uint32_t mGlass = mb.AddMat(0.82f, 0.97f, 1.00f, 0.015f, 0.0f, 1.52f, 1.0f);
        const uint32_t mRuby = mb.AddMat(0.32f, 0.62f, 1.00f, 0.02f, 0.0f, 1.62f, 1.0f);
        const uint32_t mGold = mb.AddMat(1.00f, 0.78f, 0.32f, 0.07f, 1.0f);
        const uint32_t mChrome = mb.AddMat(0.92f, 0.94f, 0.98f, 0.025f, 1.0f);
        const uint32_t mSlate = mb.AddMat(0.12f, 0.13f, 0.16f, 0.35f, 0.2f);
        const uint32_t mLight = mb.AddMat(0.1f, 0.1f, 0.1f, 1.0f, 0, 1.5f, 0, 16.0f, 1.0f, 0.95f, 0.88f);
        const uint32_t mNeonC = mb.AddMat(0.1f, 0.1f, 0.1f, 1.0f, 0, 1.5f, 0, 9.0f, 0.22f, 0.88f, 1.0f);
        const uint32_t mNeonM = mb.AddMat(0.1f, 0.1f, 0.1f, 1.0f, 0, 1.5f, 0, 9.0f, 1.0f, 0.24f, 0.66f);

        const float s = 4.2f, h = 5.2f;
        mb.AddQuad({ -s, 0,  s }, { 2 * s, 0, 0 }, { 0, 0, -2 * s }, mFloor);
        mb.AddQuad({ -s, h, -s }, { 2 * s, 0, 0 }, { 0, 0,  2 * s }, mWallW);
        mb.AddQuad({ -s, 0, -s }, { 2 * s, 0, 0 }, { 0, h, 0 }, mWallW);
        mb.AddQuad({ -s, 0,  s }, { 0, 0, -2 * s }, { 0, h, 0 }, mWallR);
        mb.AddQuad({  s, 0, -s }, { 0, 0,  2 * s }, { 0, h, 0 }, mWallG);

        // Mirror panels on left, right, and back walls
        mb.AddQuad({ -s + 0.03f, 0.45f,  2.7f }, { 0, 0, -5.4f }, { 0, 3.7f, 0 }, mMirror);
        mb.AddQuad({  s - 0.03f, 0.45f, -2.7f }, { 0, 0,  5.4f }, { 0, 3.7f, 0 }, mMirror);
        mb.AddQuad({ -2.7f, 0.45f, -s + 0.03f }, { 5.4f, 0, 0 }, { 0, 3.7f, 0 }, mMirror);

        // Ceiling softbox & corner neon strips
        mb.AddQuad({ -1.35f, h - 0.03f, -1.35f }, { 2.7f, 0, 0 }, { 0, 0, 2.7f }, mLight);
        mb.AddQuad({ -3.95f, 0.4f, -3.9f }, { 0.25f, 0, 0.25f }, { 0, 4.2f, 0 }, mNeonC);
        mb.AddQuad({  3.70f, 0.4f, -3.65f }, { 0.25f, 0, -0.25f }, { 0, 4.2f, 0 }, mNeonM);

        // Pedestal + hero geodesic crystal glass sphere + gold trefoil torus knot + chrome/sapphire spheres
        mb.AddBox({ 0.0f, 0.16f, 0.0f }, 1.15f, 0.16f, 1.15f, 0.25f, mSlate);
        mb.AddGeodesicSphere({ 0.0f, 1.48f, 0.0f }, 1.16f, 4, mGlass, true);     // 5,120 tris
        mb.AddTorusKnot({ -2.18f, 1.05f, 0.92f }, 0.80f, 2, 3, 120, 24, 0.20f, mGold); // 5,760 tris
        mb.AddGeodesicSphere({ 1.88f, 0.85f, 0.72f }, 0.85f, 3, mChrome, true); // 1,280 tris
        mb.AddGeodesicSphere({ 1.35f, 0.56f, -1.45f }, 0.56f, 3, mRuby, true);  // 1,280 tris
    } else if (preset == 1) {
        // Preset 1: Faceted Prism
        const uint32_t mFloor = mb.AddMat(0.14f, 0.16f, 0.20f, 0.12f, 0.1f, 1.5f, 0.0f, 0.0f, 1, 1, 1, 1u);
        const uint32_t mMirror = mb.AddMat(0.92f, 0.94f, 0.98f, 0.02f, 1.0f);
        const uint32_t mDiamond = mb.AddMat(0.96f, 0.99f, 1.00f, 0.015f, 0.0f, 2.42f, 1.0f);
        const uint32_t mAqua = mb.AddMat(0.35f, 0.95f, 0.90f, 0.02f, 0.0f, 1.58f, 1.0f);
        const uint32_t mAmber = mb.AddMat(1.00f, 0.65f, 0.25f, 0.025f, 0.0f, 1.60f, 1.0f);
        const uint32_t mChrome = mb.AddMat(0.94f, 0.95f, 0.98f, 0.03f, 1.0f);
        const uint32_t mCopper = mb.AddMat(0.95f, 0.58f, 0.42f, 0.14f, 1.0f);
        const uint32_t mLight = mb.AddMat(0.1f, 0.1f, 0.1f, 1.0f, 0, 1.5f, 0, 22.0f, 1.0f, 0.96f, 0.90f);
        const uint32_t mCyanL = mb.AddMat(0.1f, 0.1f, 0.1f, 1.0f, 0, 1.5f, 0, 12.0f, 0.20f, 0.85f, 1.0f);
        const uint32_t mWarmL = mb.AddMat(0.1f, 0.1f, 0.1f, 1.0f, 0, 1.5f, 0, 12.0f, 1.00f, 0.50f, 0.18f);

        mb.AddQuad({ -9.0f, 0,  9.0f }, { 18.0f, 0, 0 }, { 0, 0, -18.0f }, mFloor);
        // Angled mirror backdrop
        mb.AddQuad({ -4.8f, 0, -3.5f }, { 9.6f, 0, 0 }, { 0, 4.8f, 0 }, mMirror);
        // Overhead & side area lights
        mb.AddQuad({ -1.8f, 5.6f, -1.8f }, { 3.6f, 0, 0 }, { 0, 0, 3.6f }, mLight);
        mb.AddQuad({ -4.6f, 0.5f, -2.5f }, { 0, 0, 4.0f }, { 0, 3.2f, 0 }, mCyanL);
        mb.AddQuad({  4.6f, 0.5f,  1.5f }, { 0, 0, -4.0f }, { 0, 3.2f, 0 }, mWarmL);

        // Central brilliant-cut diamond & plinth
        mb.AddBox({ 0, 0.18f, 0 }, 0.95f, 0.18f, 0.95f, 0.35f, mChrome);
        mb.AddPrism({ 0, 1.65f, 0 }, 1.25f, 0.55f, 1.05f, 12, 0.2f, mDiamond);
        // Ring of faceted crystal pillars & flat-shaded icosahedra
        for (int k = 0; k < 6; ++k) {
            const float a = (float)k / 6.0f * 2.0f * kPi + 0.3f;
            const float rad = 2.55f;
            const float px = std::cos(a) * rad, pz = std::sin(a) * rad;
            const uint32_t pm = (k % 3 == 0) ? mAqua : (k % 3 == 1) ? mAmber : mChrome;
            mb.AddCrystalPillar({ px, 0.0f, pz }, 0.42f, 1.55f + 0.35f * (k % 2), 6, a, pm);
        }
        mb.AddGeodesicSphere({ -1.6f, 0.72f, 1.45f }, 0.72f, 3, mChrome, false);  // 1,280 flat facets
        mb.AddGeodesicSphere({  1.65f, 0.65f, 1.35f }, 0.65f, 3, mCopper, false); // 1,280 flat facets
        mb.AddGeodesicSphere({  0.0f, 0.58f, 2.25f }, 0.58f, 2, mDiamond, false); // 320 flat facets
    } else if (preset == 2) {
        // Preset 2: Sierpinski Pyramid (16,384-triangle fractal + mirror wings + spheres)
        const uint32_t mFloor = mb.AddMat(0.70f, 0.72f, 0.76f, 0.08f, 0.0f, 1.5f, 0.0f, 0.0f, 1, 1, 1, 1u);
        const uint32_t mFrac = mb.AddMat(0.98f, 0.78f, 0.38f, 0.14f, 0.88f);
        const uint32_t mMirror = mb.AddMat(0.95f, 0.96f, 0.98f, 0.018f, 1.0f);
        const uint32_t mGlass = mb.AddMat(0.75f, 0.96f, 1.00f, 0.015f, 0.0f, 1.52f, 1.0f);
        const uint32_t mChrome = mb.AddMat(0.92f, 0.94f, 0.98f, 0.025f, 1.0f);
        const uint32_t mLight = mb.AddMat(0.1f, 0.1f, 0.1f, 1.0f, 0, 1.5f, 0, 20.0f, 1.0f, 0.95f, 0.88f);
        const uint32_t mRimC = mb.AddMat(0.1f, 0.1f, 0.1f, 1.0f, 0, 1.5f, 0, 10.0f, 0.22f, 0.88f, 1.0f);
        const uint32_t mRimP = mb.AddMat(0.1f, 0.1f, 0.1f, 1.0f, 0, 1.5f, 0, 10.0f, 1.00f, 0.28f, 0.68f);

        mb.AddQuad({ -10.0f, 0,  10.0f }, { 20.0f, 0, 0 }, { 0, 0, -20.0f }, mFloor);
        // V-shaped mirror wings behind the fractal
        mb.AddQuad({ -4.2f, 0,  1.2f }, { 4.2f, 0, -4.6f }, { 0, 4.6f, 0 }, mMirror);
        mb.AddQuad({  0.0f, 0, -3.4f }, { 4.2f, 0,  4.6f }, { 0, 4.6f, 0 }, mMirror);
        // Area lights
        mb.AddQuad({ -1.6f, 5.4f, -1.2f }, { 3.2f, 0, 0 }, { 0, 0, 3.2f }, mLight);
        mb.AddQuad({ -4.4f, 0.6f,  1.6f }, { 0, 0, 2.8f }, { 0, 2.8f, 0 }, mRimC);
        mb.AddQuad({  4.4f, 0.6f,  4.4f }, { 0, 0, -2.8f }, { 0, 2.8f, 0 }, mRimP);

        // Depth-6 Sierpinski Tetrahedron = 4^6 * 4 = 16,384 triangles!
        mb.AddSierpinski({ 0.0f, 1.25f, 0.0f }, 1.85f, 6, mFrac);
        mb.AddGeodesicSphere({ -1.95f, 0.62f, 1.45f }, 0.62f, 3, mGlass, true);  // 1,280 tris
        mb.AddGeodesicSphere({  1.95f, 0.62f, 1.45f }, 0.62f, 3, mChrome, true); // 1,280 tris
    } else {
        // Preset 3: Mirror Hall
        const uint32_t mFloor = mb.AddMat(0.20f, 0.22f, 0.26f, 0.07f, 0.1f, 1.5f, 0.0f, 0.0f, 1, 1, 1, 1u);
        const uint32_t mCeil = mb.AddMat(0.18f, 0.20f, 0.24f, 0.55f);
        const uint32_t mMirror = mb.AddMat(0.96f, 0.96f, 0.98f, 0.015f, 1.0f);
        const uint32_t mGold = mb.AddMat(1.00f, 0.78f, 0.34f, 0.06f, 1.0f);
        const uint32_t mChrome = mb.AddMat(0.92f, 0.94f, 0.98f, 0.025f, 1.0f);
        const uint32_t mGlass = mb.AddMat(0.84f, 0.97f, 1.00f, 0.015f, 0.0f, 1.52f, 1.0f);
        const uint32_t mLight = mb.AddMat(0.1f, 0.1f, 0.1f, 1.0f, 0, 1.5f, 0, 18.0f, 1.0f, 0.95f, 0.90f);
        const uint32_t mNeonC = mb.AddMat(0.1f, 0.1f, 0.1f, 1.0f, 0, 1.5f, 0, 10.0f, 0.20f, 0.88f, 1.0f);
        const uint32_t mNeonP = mb.AddMat(0.1f, 0.1f, 0.1f, 1.0f, 0, 1.5f, 0, 10.0f, 1.00f, 0.24f, 0.62f);

        const float hw = 3.3f, h = 4.6f, z0 = -10.0f, z1 = 7.0f;
        mb.AddQuad({ -hw, 0, z1 }, { 2 * hw, 0, 0 }, { 0, 0, z0 - z1 }, mFloor);
        mb.AddQuad({ -hw, h, z0 }, { 2 * hw, 0, 0 }, { 0, 0, z1 - z0 }, mCeil);
        mb.AddQuad({ -hw, 0, z1 }, { 0, 0, z0 - z1 }, { 0, h, 0 }, mMirror);
        mb.AddQuad({  hw, 0, z0 }, { 0, 0, z1 - z0 }, { 0, h, 0 }, mMirror);
        mb.AddQuad({ -hw, 0, z0 }, { 2 * hw, 0, 0 }, { 0, h, 0 }, mMirror);
        mb.AddQuad({  hw, 0, z1 }, { -2 * hw, 0, 0 }, { 0, h, 0 }, mMirror);

        // Glowing ceiling strip & side neon bars
        mb.AddQuad({ -0.55f, h - 0.04f, -8.5f }, { 1.1f, 0, 0 }, { 0, 0, 13.0f }, mLight);
        mb.AddQuad({ -hw + 0.05f, 0.35f, -8.5f }, { 0, 0, 13.0f }, { 0, 0.18f, 0 }, mNeonC);
        mb.AddQuad({  hw - 0.05f, 0.35f,  4.5f }, { 0, 0, -13.0f }, { 0, 0.18f, 0 }, mNeonP);

        for (int k = 0; k < 6; ++k) {
            const float z = -8.2f + k * 2.3f;
            mb.AddArch({ 0, 0, z }, 2.65f, 2.0f, 0.24f, 0.24f, 16, (k & 1) ? mGold : mChrome);
        }
        mb.AddTorusKnot({ 0.0f, 1.55f, -2.0f }, 0.95f, 2, 3, 96, 20, 0.20f, mGold);
        mb.AddGeodesicSphere({ -1.25f, 0.78f, -0.3f }, 0.78f, 3, mGlass, true);
        mb.AddGeodesicSphere({  1.25f, 0.78f, -3.7f }, 0.78f, 3, mChrome, true);
        mb.AddGeodesicSphere({  0.0f, 0.65f, -6.2f }, 0.65f, 3, mGlass, true);
    }
}

// Builds a binned-SAH BVH in-place, reordering tris so leaves are contiguous.
void BuildBVH(std::vector<Tri>& tris, std::vector<GpuBvhNode>& nodes)
{
    nodes.clear();
    if (tris.empty()) return;
    nodes.reserve(tris.size() * 2);

    struct Range { uint32_t nodeIdx, begin, end; int depth; };
    auto setBounds = [](GpuBvhNode& n, V3 bmin, V3 bmax, uint32_t leftOrFirst, uint32_t count) {
        n.bminLeft[0] = bmin.x; n.bminLeft[1] = bmin.y; n.bminLeft[2] = bmin.z;
        std::memcpy(&n.bminLeft[3], &leftOrFirst, 4);
        n.bmaxCount[0] = bmax.x; n.bmaxCount[1] = bmax.y; n.bmaxCount[2] = bmax.z;
        std::memcpy(&n.bmaxCount[3], &count, 4);
    };

    nodes.emplace_back();
    std::vector<Range> stack = { { 0u, 0u, (uint32_t)tris.size(), 0 } };
    while (!stack.empty()) {
        const Range r = stack.back();
        stack.pop_back();

        V3 bmin(1e30f, 1e30f, 1e30f), bmax(-1e30f, -1e30f, -1e30f);
        V3 cmin(1e30f, 1e30f, 1e30f), cmax(-1e30f, -1e30f, -1e30f);
        for (uint32_t i = r.begin; i < r.end; ++i) {
            bmin = Min3(bmin, tris[i].bmin);
            bmax = Max3(bmax, tris[i].bmax);
            cmin = Min3(cmin, tris[i].centroid);
            cmax = Max3(cmax, tris[i].centroid);
        }
        const uint32_t count = r.end - r.begin;
        const V3 ext = cmax - cmin;
        const float maxExt = std::max(ext.x, std::max(ext.y, ext.z));
        if (count <= 4 || r.depth >= 30 || maxExt < 1e-6f) {
            setBounds(nodes[r.nodeIdx], bmin, bmax, r.begin, count);
            continue;
        }

        // 8-bin SAH across the three axes
        int bestAxis = 0;
        float bestPos = 0.0f;
        float bestCost = 1e30f;
        const auto axisVal = [](V3 v, int ax) { return ax == 0 ? v.x : ax == 1 ? v.y : v.z; };
        constexpr int kBins = 8;
        for (int ax = 0; ax < 3; ++ax) {
            const float lo = axisVal(cmin, ax), hi = axisVal(cmax, ax);
            if (hi - lo < 1e-6f) continue;
            struct Bin { V3 mn{ 1e30f, 1e30f, 1e30f }, mx{ -1e30f, -1e30f, -1e30f }; uint32_t n = 0; } bins[kBins];
            const float scale = (float)kBins / (hi - lo);
            for (uint32_t i = r.begin; i < r.end; ++i) {
                const int b = std::clamp((int)((axisVal(tris[i].centroid, ax) - lo) * scale), 0, kBins - 1);
                bins[b].mn = Min3(bins[b].mn, tris[i].bmin);
                bins[b].mx = Max3(bins[b].mx, tris[i].bmax);
                bins[b].n++;
            }
            float leftArea[kBins - 1], rightArea[kBins - 1];
            uint32_t leftCnt[kBins - 1], rightCnt[kBins - 1];
            V3 lmn(1e30f, 1e30f, 1e30f), lmx(-1e30f, -1e30f, -1e30f);
            V3 rmn(1e30f, 1e30f, 1e30f), rmx(-1e30f, -1e30f, -1e30f);
            uint32_t lc = 0, rc = 0;
            const auto area = [](V3 mn, V3 mx) {
                const V3 d = mx - mn;
                return d.x >= 0.0f ? (d.x * d.y + d.y * d.z + d.z * d.x) : 0.0f;
            };
            for (int b = 0; b < kBins - 1; ++b) {
                if (bins[b].n) { lmn = Min3(lmn, bins[b].mn); lmx = Max3(lmx, bins[b].mx); lc += bins[b].n; }
                leftArea[b] = area(lmn, lmx); leftCnt[b] = lc;
                const int rb = kBins - 1 - b;
                if (bins[rb].n) { rmn = Min3(rmn, bins[rb].mn); rmx = Max3(rmx, bins[rb].mx); rc += bins[rb].n; }
                rightArea[kBins - 2 - b] = area(rmn, rmx); rightCnt[kBins - 2 - b] = rc;
            }
            for (int b = 0; b < kBins - 1; ++b) {
                if (!leftCnt[b] || !rightCnt[b]) continue;
                const float cost = leftCnt[b] * leftArea[b] + rightCnt[b] * rightArea[b];
                if (cost < bestCost) {
                    bestCost = cost;
                    bestAxis = ax;
                    bestPos = lo + (float)(b + 1) * (hi - lo) / (float)kBins;
                }
            }
        }

        auto midIt = std::partition(tris.begin() + r.begin, tris.begin() + r.end,
            [&](const Tri& t) { return axisVal(t.centroid, bestAxis) < bestPos; });
        uint32_t mid = (uint32_t)(midIt - tris.begin());
        if (mid == r.begin || mid == r.end) {
            mid = r.begin + count / 2;
            std::nth_element(tris.begin() + r.begin, tris.begin() + mid, tris.begin() + r.end,
                [&](const Tri& a, const Tri& b) { return axisVal(a.centroid, bestAxis) < axisVal(b.centroid, bestAxis); });
        }

        const uint32_t leftChild = (uint32_t)nodes.size();
        nodes.emplace_back();
        nodes.emplace_back();
        setBounds(nodes[r.nodeIdx], bmin, bmax, leftChild, 0u);
        stack.push_back({ leftChild + 1u, mid, r.end, r.depth + 1 });
        stack.push_back({ leftChild, r.begin, mid, r.depth + 1 });
    }
}

struct XPingPong {
    Demos::XTex t[2];
    int cur = 0;
    bool Create(Demos::XCompute& xc, int w, int h, DXGI_FORMAT fmt)
    {
        cur = 0;
        return xc.Create(t[0], w, h, fmt) && xc.Create(t[1], w, h, fmt);
    }
    void Release(Demos::XCompute& xc) { xc.Release(t[0]); xc.Release(t[1]); }
    Demos::XTex& Src() { return t[cur]; }
    Demos::XTex& Dst() { return t[cur ^ 1]; }
    void Swap() { cur ^= 1; }
    int W() const { return t[0].w; }
    int H() const { return t[0].h; }
};

class DxrDemo : public Demos::Demo {
public:
    DxrDemo()
    {
        if (const char* cl = GetCommandLineA()) {
            if (std::strstr(cl, "--restir") != nullptr) {
                cliRestir_ = true;
                restirEnabled_ = true;
            }
        }
        SelectPreset(0, true);
    }

    const Demos::Info& GetInfo() const override
    {
        static const Demos::Info i{ "dxr", "DXR RayQuery Lab", "RT",
            "Hardware-accelerated inline ray tracing (DXR 1.1 RayQuery on RT Cores) with multi-bounce glass, mirrors, soft area lights and live D3D11 BVH comparison.",
            Glass::kGreen };
        return i;
    }

    bool WantsGpu12() const override { return true; }

    void Init(const Demos::Context& c) override
    {
        c_ = c;
        xc_.Init(c);
        timer_.Create(c.dev);
        std::vector<Demos::XShaders::Entry> entries = {
            { "CSTraceD3D11", &kTrace11_ },
            { "CSPost", &kPost_ },
        };
        if (c.gpu12 && c.gpu12->Caps().raytracingTier >= 11) {
            entries.push_back({ "CSTraceDXR", &kTraceDXR_, "dxr" });
        }
        shaders_.Start(c.dev, c.gpu12, "dxr", std::move(entries));
    }

    void Shutdown() override
    {
        shaders_.Join();
        for (Demos::XKernel* k : { &kTraceDXR_, &kTrace11_, &kPost_ }) Demos::XShaders::Release(*k);
        ReleaseGpuScene();
        ReleaseTargets();
        ReleaseStaging11();
        xc_.Shutdown();
        timer_.Release();
    }

    bool Ready() const override
    {
        if (!ok_) return false;
        if (Want12()) {
            if (!shaders_.Done12()) return false;
            if (shaders_.Ready12()) return true;
        }
        return shaders_.Ready11();
    }

    const char* Status() const override
    {
        if (!ok_) return "DXR resource creation failed";
        if (shaders_.Failed11()) return "Shader compile failed";
        return "Compiling DXR RayQuery shaders...";
    }

    ID3D11ShaderResourceView* Frame(const Demos::FrameArgs& a) override
    {
        if (!Ready()) return nullptr;
        Demos::Gpu12* want = Want12() && shaders_.Ready12() ? c_.gpu12 : nullptr;
        if (want != xc_.G()) SwitchApi(want);

        const float rs = std::clamp(resScale_, 0.25f, 1.0f);
        const int w = std::clamp((int)(a.width * rs), 64, 4096);
        const int h = std::clamp((int)(a.height * rs), 64, 4096);

        if (a.width > 0 && a.height > 0 && a.safe.x1 > a.safe.x0 && a.safe.y1 > a.safe.y0) {
            safeCx_ = 0.5f * (a.safe.x0 + a.safe.x1) / (float)a.width;
            safeCy_ = 0.5f * (a.safe.y0 + a.safe.y1) / (float)a.height;
        } else {
            safeCx_ = 0.5f;
            safeCy_ = 0.5f;
        }

        const bool needRestir = restirEnabled_ && UsingDXR();
        const UINT pxCount = (UINT)w * (UINT)h;
        const bool restirMismatch = needRestir ? (resBuf_[0].count != pxCount) : (resBuf_[0].count != 0);
        if (acc_.W() != w || acc_.H() != h || !out_.w || sceneDirty_ || restirMismatch) {
            if (!EnsureResources(w, h)) {
                if (!xc_.D3D12()) { ok_ = false; return nullptr; }
                api_ = 0; SwitchApi(nullptr);
                if (!EnsureResources(w, h)) { ok_ = false; return nullptr; }
            }
        }

        HandleInput(a);
        const bool restirActive = restirEnabled_ && UsingDXR();
        const bool atTarget = !restirActive && !animateLight_ && stopAtTarget_ && count_ >= targetSpp_;
        const bool paused = a.paused && !a.refresh;
        if (!targetsClear_ && !postDirty_ && (paused || atTarget)) return out_.Srv();

        if (!xc_.Begin()) return out_.Srv();
        struct Submit { Demos::XCompute& x; ~Submit() { x.End(); } } submit{ xc_ };

        if (targetsClear_) {
            xc_.Clear(acc_.Src());
            xc_.Clear(acc_.Dst());
            targetsClear_ = false;
        }
        if (paused) {
            if (postDirty_) RunPost(w, h);
            return out_.Srv();
        }
        if (animateLight_) {
            animTime_ += a.dt;
            if (!restirActive) count_ = 0;
        }

        bool traced = false;
        if (!atTarget && triCount_ > 0) {
            PollRayCounter();

            const UINT zero[4] = {};
            if (xc_.D3D12()) xc_.G()->ClearUint(rayCountBuf_.b, zero);
            else c_.ctx->ClearUnorderedAccessViewUint(rayCountBuf_.a.uav, zero);

            const UINT gx = (UINT)(w + 7) / 8, gy = (UINT)(h + 7) / 8;
            int spp = 1;

            if (restirActive) {
                TraceCB cb1 = MakeTraceCB(w, h, 1, 1);
                TraceCB cb2 = MakeTraceCB(w, h, 1, 2);
                xc_.TimerBegin(0, timer_);
                xc_.Run(kTraceDXR_, { accel_, triBuf_, matBuf_, lightBuf_, nullptr, nullptr, resBuf_[resCur_] },
                        { nullptr, rayCountBuf_, resMid_, surfBuf_ }, &cb1, sizeof cb1, gx, gy, 1);
                xc_.Run(kTraceDXR_, { accel_, triBuf_, matBuf_, lightBuf_, nullptr, nullptr, resMid_, surfBuf_ },
                        { acc_.Dst(), rayCountBuf_, resBuf_[resCur_ ^ 1] }, &cb2, sizeof cb2, gx, gy, 1);
                xc_.TimerEnd(0, timer_);
                resCur_ ^= 1;
                restirValid_ = true;
                restirFrames_++;
                count_ = 1;
            } else {
                spp = animateLight_ ? 1 : AutoSpp();
                if (stopAtTarget_ && !animateLight_) spp = std::min(spp, std::max(1, targetSpp_ - count_));

                const TraceCB cb = MakeTraceCB(w, h, spp, 0);
                xc_.TimerBegin(0, timer_);
                if (UsingDXR()) {
                    xc_.Run(kTraceDXR_, { accel_, triBuf_, matBuf_, lightBuf_, acc_.Src() }, { acc_.Dst(), rayCountBuf_ }, &cb, sizeof cb, gx, gy, 1);
                } else {
                    xc_.Run(kTrace11_, { nullptr, triBuf_, matBuf_, lightBuf_, acc_.Src(), bvhBuf_ }, { acc_.Dst(), rayCountBuf_ }, &cb, sizeof cb, gx, gy, 1);
                }
                xc_.TimerEnd(0, timer_);
                count_ = animateLight_ ? 1 : (count_ + spp);
            }

            if (xc_.D3D12()) {
                xc_.G()->Copy(rayRb_, rayCountBuf_.b, 0, 0, 4);
                xc_.G()->Issue(rayRb_);
            } else if (rayStg11_[0]) {
                c_.ctx->CopyResource(rayStg11_[rayWr_], rayCountBuf_.a.buf);
                rayWr_ = (rayWr_ + 1) % 3;
                rayPending_ = std::min(rayPending_ + 1, 3);
            }

            prevCam_ = MakeCam();
            prevAspect_ = (float)w / (float)h;
            prevSafeCx_ = safeCx_;
            prevSafeCy_ = safeCy_;
            prevCamValid_ = true;

            acc_.Swap();
            frameSeed_++;
            lastSppFrame_ = spp;
            if (lastGpuRays_ == 0) {
                lastTracedRays_ = (uint64_t)w * (uint64_t)h * (uint64_t)spp * (uint64_t)std::max(1, bounces_);
            } else {
                lastTracedRays_ = lastGpuRays_;
            }
            traced = true;
        }
        if (traced || postDirty_) RunPost(w, h);
        return out_.Srv();
    }

    void Overlay(const Demos::Rect& safe) override
    {
        if (!(restirEnabled_ && splitScreen_ && UsingDXR())) return;
        if (safe.x1 - safe.x0 < 220.0f || safe.y1 - safe.y0 < 80.0f) return;

        ImDrawList* dl = ImGui::GetBackgroundDrawList();
        ImFont* font = Glass::GetFonts().semibold ? Glass::GetFonts().semibold : ImGui::GetFont();
        const float fs = ImGui::GetFontSize() * 0.92f;
        const float sx = 0.5f * (safe.x0 + safe.x1);
        const float y = safe.y0 + 14.0f;
        const float padX = 10.0f, padY = 5.0f;

        auto drawPill = [&](const char* text, float anchorX, bool alignRight, ImU32 accent) {
            const ImVec2 ts = font->CalcTextSizeA(fs, 1000.0f, 0.0f, text);
            const float bw = ts.x + padX * 2.0f;
            const float bh = ts.y + padY * 2.0f;
            const float x0 = alignRight ? (anchorX - bw - 12.0f) : (anchorX + 12.0f);
            dl->AddRectFilled(ImVec2(x0, y), ImVec2(x0 + bw, y + bh), IM_COL32(14, 18, 26, 200), bh * 0.5f);
            dl->AddRect(ImVec2(x0, y), ImVec2(x0 + bw, y + bh), Glass::Alpha(accent, 0.75f), bh * 0.5f, 0, 1.2f);
            dl->AddText(font, fs, ImVec2(x0 + padX, y + padY), IM_COL32(238, 244, 252, 245), text);
        };
        drawPill("1-SPP PATH TRACING", sx, true, Glass::kOrange);
        drawPill("ReSTIR GI (TEMPORAL + SPATIAL)", sx, false, Glass::kGreen);
    }

    void Ui(Demos::Pane pane) override
    {
        bool ch = false, pd = false, rr = false;
        const bool dxrOk = UsingDXR();
        if (pane == Glass::kQuick) {
            const float gap = ImGui::GetStyle().ItemSpacing.x;
            const float bw = (ImGui::GetContentRegionAvail().x - gap) * 0.5f;
            for (int i = 0; i < kPresetCount; ++i) {
                if (i % 2) ImGui::SameLine(0, gap);
                ImGui::PushID(i);
                if (Glass::Button(kPresets[i].name, preset_ == i, bw)) SelectPreset(i, true);
                Glass::Tip(kPresets[i].desc);
                ImGui::PopID();
            }
            ImGui::PushTextWrapPos(0);
            Glass::Secondary("%s", kPresets[preset_].desc);
            ImGui::PopTextWrapPos();
            if (Glass::ToggleRow("ReSTIR GI (Temporal + Spatial)", &restirEnabled_, dxrOk,
                                 dxrOk ? "Real-time spatiotemporal reservoir resampling for 1-spp GI" : "Requires DXR 1.1 (D3D12)")) {
                rr = true; ch = true;
            }
            if (Glass::ToggleRow("Split-Screen (PT | ReSTIR GI)", &splitScreen_, restirEnabled_ && dxrOk,
                                 "Compare standard 1-spp Path Tracing (left) vs ReSTIR GI (right)")) {
                rr = true; ch = true;
            }
            if (Glass::ToggleRow("Animate Light", &animateLight_, true,
                                 "Slowly orbiting warm emissive area light for dynamic GI testing")) {
                ch = true;
            }
            pd |= Glass::SliderFloat("Exposure", &exposure_, -3.0f, 3.0f, "%+.2f EV");
            Glass::Tip("Brightness in photographic stops.");
            ch |= Glass::SliderInt("Max bounces", &bounces_, 1, 12, "%d");
            Glass::Tip("Maximum ray depth for reflections and glass refractions.");
            if (restirEnabled_ && dxrOk) Demos::Readout("Integrator", "ReSTIR GI (1 spp)");
            else Demos::Readout("Samples", "%d spp", count_);
            Demos::Readout("Triangles", "%u", triCount_);
        } else if (pane == Glass::kMain) {
            if (Glass::Section("CAMERA", true)) {
                ch |= Glass::SliderFloat("Field of view", &fov_, 20.0f, 95.0f, "%.0f deg");
                if (Glass::Button("Reset camera", false, ImGui::GetContentRegionAvail().x)) { ResetCamera(); ResetRestir(); ch = true; }
                Glass::Tip("Drag = orbit, right-drag = pan, scroll wheel = zoom.");
            }
            if (Glass::Section("RESTIR GI", true)) {
                if (Glass::ToggleRow("ReSTIR GI (Temporal + Spatial)", &restirEnabled_, dxrOk,
                                     dxrOk ? "Spatiotemporal indirect radiance resampling with DXR visibility" : "Requires DXR 1.1 (D3D12)")) {
                    rr = true; ch = true;
                }
                if (Glass::ToggleRow("Split-Screen Compare (PT | ReSTIR GI)", &splitScreen_, restirEnabled_ && dxrOk,
                                     "Left: standard 1-spp Path Tracing. Right: ReSTIR GI.")) {
                    rr = true; ch = true;
                }
                if (Glass::ToggleRow("Animate Light", &animateLight_, true,
                                     "Orbiting warm sphere light showcasing dynamic temporal & spatial reuse")) {
                    ch = true;
                }
                if (Glass::More(5)) {
                    if (Glass::ToggleRow("Temporal reuse", &restirTemporal_, restirEnabled_ && dxrOk,
                                         "Reproject and merge previous frame's reservoir")) {
                        rr = true;
                    }
                    Glass::ToggleRow("Spatial reuse", &restirSpatial_, restirEnabled_ && dxrOk,
                                     "Gather screen-space neighbor reservoirs with Pairwise MIS & visibility ray");
                    Glass::SliderInt("Spatial neighbors", &spatialTaps_, 1, 8, "%d", false, restirEnabled_ && dxrOk && restirSpatial_);
                    Glass::SliderFloat("Spatial radius", &spatialRadius_, 8.0f, 48.0f, "%.0f px", false, restirEnabled_ && dxrOk && restirSpatial_);
                    Glass::SliderInt("Max history M", &maxHistoryM_, 4, 32, "%d", false, restirEnabled_ && dxrOk);
                }
            }
        } else if (pane == Glass::kLook) {
            if (Glass::Section("TONEMAPPING & EXPOSURE", true)) {
                static const char* const kToneNames[3] = { "ACES", "AgX", "HDR" };
                pd |= Glass::Segmented("tonemap", &tonemap_, kToneNames, 3, 0,
                    "ACES: punchy filmic curve. AgX: preserves saturated hues in glass caustics & neon emitters. HDR: extended highlight shoulder for wider specular headroom.");
                pd |= Glass::SliderFloat("Exposure", &exposure_, -3.0f, 3.0f, "%+.2f EV");
                Glass::Tip("Brightness in photographic stops.");
                pd |= Glass::SliderFloat("Highlight shoulder", &shoulder_, 0.5f, 2.5f, "%.2fx");
                Glass::Tip("Highlight compression knee / headroom. Higher values retain more detail and colour in bright caustics and emitters.");
            }
        } else if (pane == Glass::kEngine) {
            if (Glass::Section("RAY TRACING ENGINE", true)) {
                Demos::ApiSelector(c_.gpu12, xc_.G(), &api_);
                if (c_.gpu12) {
                    ImGui::PushTextWrapPos(0);
                    if (dxrOk) Glass::Capsule("DXR 1.1 Inline RayQuery (RT Cores)", Glass::kGreen);
                    else Glass::Capsule("Software BVH Compute (D3D11)", Glass::kTeal);
                    if (restirEnabled_ && dxrOk) Glass::Capsule("ReSTIR GI: Temporal + Spatial Reservoir Resampling", Glass::kTeal);
                    ImGui::PopTextWrapPos();
                }
                ch |= Glass::SliderInt("Max bounces", &bounces_, 1, 12, "%d");
                Glass::SliderFloat("Resolution", &resScale_, 0.25f, 1.0f, "%.2fx");
                const bool ptMode = !(restirEnabled_ && dxrOk);
                Glass::ToggleRow("Stop at target", &stopAtTarget_, ptMode && !animateLight_, "Idle the GPU once converged (Standard PT)");
                if (stopAtTarget_ && ptMode && !animateLight_) {
                    Glass::SliderInt("Target samples", &targetSpp_, 16, 8192, "%d spp", true);
                }
                if (Glass::More(2)) {
                    Glass::ToggleRow("Auto samples/frame", &autoSpp_, ptMode && !animateLight_, "Adapts spp/frame to stay responsive");
                    if (!autoSpp_) Glass::SliderInt("Samples/frame", &sppSetting_, 1, 16, "%d", false, ptMode && !animateLight_);
                }
            }
        }
        if (rr) ResetRestir();
        if (ch) Dirty();
        if (pd) postDirty_ = true;
    }

    void Settings(Demos::SettingsIO& io) override
    {
        int preset = preset_;
        io.Int("api", api_);
        io.Int("preset", preset);
        io.Float("yaw", yaw_); io.Float("pitch", pitch_); io.Float("dist", dist_);
        io.Float("tx", target_[0]); io.Float("ty", target_[1]); io.Float("tz", target_[2]);
        io.Float("fov", fov_); io.Float("expo", exposure_);
        io.Int("tonemap", tonemap_); io.Float("shoulder", shoulder_);
        io.Int("bounces", bounces_);
        io.Float("res", resScale_);
        io.Bool("stop", stopAtTarget_); io.Int("target", targetSpp_);
        io.Bool("autospp", autoSpp_); io.Int("spp", sppSetting_);
        io.Bool("restir", restirEnabled_);
        io.Bool("split", splitScreen_);
        io.Bool("animlight", animateLight_);
        io.Bool("rtemp", restirTemporal_);
        io.Bool("rspat", restirSpatial_);
        io.Int("rtaps", spatialTaps_);
        io.Float("rrad", spatialRadius_);
        io.Int("rmaxm", maxHistoryM_);
        if (io.Loading()) {
            api_ = std::clamp(api_, 0, 1);
            preset = std::clamp(preset, 0, kPresetCount - 1);
            tonemap_ = std::clamp(tonemap_, 0, 2);
            shoulder_ = std::clamp(shoulder_, 0.5f, 2.5f);
            bounces_ = std::clamp(bounces_, 1, 12);
            sppSetting_ = std::clamp(sppSetting_, 1, 16);
            targetSpp_ = std::clamp(targetSpp_, 16, 8192);
            resScale_ = std::clamp(resScale_, 0.25f, 1.0f);
            pitch_ = std::clamp(pitch_, 0.02f, 1.5f);
            dist_ = std::clamp(dist_, 1.0f, 35.0f);
            spatialTaps_ = std::clamp(spatialTaps_, 1, 8);
            spatialRadius_ = std::clamp(spatialRadius_, 8.0f, 48.0f);
            maxHistoryM_ = std::clamp(maxHistoryM_, 4, 32);
            if (cliRestir_) restirEnabled_ = true;
            if (preset != preset_) {
                preset_ = preset;
                sceneDirty_ = true;
            }
            ResetRestir();
            Dirty();
        }
    }

    void GetStats(Demos::Stats& s) const override
    {
        const double ms = xc_.TimerMs(0, timer_);
        const bool restirActive = restirEnabled_ && UsingDXR();
        const bool done = !restirActive && !animateLight_ && stopAtTarget_ && count_ >= targetSpp_;
        const double mrays = (lastTracedRays_ > 0 && ms > 0.001) ? (double)lastTracedRays_ / (ms * 1000.0) : 0.0;
        char b[64];
        std::snprintf(b, sizeof b, "%.2f", ms);
        s.cards[0] = { "GPU TIME", b, "ms",
                       restirActive ? "Total GPU time for ReSTIR GI Pass 1 (initial + temporal) and Pass 2 (spatial + visibility)."
                                    : "GPU execution time for the ray tracing dispatch." };
        if (mrays >= 1000.0) {
            std::snprintf(b, sizeof b, "%.2f", mrays * 0.001);
            s.cards[1] = { "RAYS", b, "Grays/s", "Measured primary + bounce + NEE + ReSTIR visibility rays traced per second." };
        } else {
            std::snprintf(b, sizeof b, "%.1f", mrays);
            s.cards[1] = { "RAYS", b, "Mrays/s", "Measured primary + bounce + NEE + ReSTIR visibility rays traced per second." };
        }
        std::snprintf(b, sizeof b, "%u", triCount_);
        s.cards[2] = { "TRIANGLES", b, "", "Total triangle primitives in the BLAS / BVH." };
        if (restirActive) {
            const char* modeUnit = (restirTemporal_ && restirSpatial_) ? "T+S" : (restirTemporal_ ? "Temporal" : (restirSpatial_ ? "Spatial" : "1 spp"));
            std::snprintf(b, sizeof b, "M<=%d", maxHistoryM_);
            s.cards[3] = { "RESTIR GI", b, modeUnit, "Active ReSTIR GI reservoir resampling mode and temporal history cap." };
        } else {
            std::snprintf(b, sizeof b, "%d", count_);
            s.cards[3] = { "SAMPLES", b, "spp", "Progressive samples per pixel accumulated so far." };
        }
        s.history = (float)(done ? 0.0 : mrays);
        if (restirActive) {
            std::snprintf(b, sizeof b, "ReSTIR GI%s  -  %d bounces  -  M<=%d",
                          splitScreen_ ? " (Split PT|GI)" : "", bounces_, maxHistoryM_);
        } else {
            std::snprintf(b, sizeof b, "%s  -  %d bounces  -  %d spp/frame",
                          UsingDXR() ? "DXR 1.1 RayQuery" : "Software BVH", bounces_, lastSppFrame_);
        }
        s.capsule = std::string(kPresets[preset_].name) + (done ? "  -  converged" : (restirActive ? "  -  live" : "  -  tracing")) + "  -  " + b;
        s.subtitle = std::string("DXR RayQuery Lab  \xC2\xB7  ") +
                     (UsingDXR() ? "DXR 1.1 RT Cores (SM 6.6)" : (xc_.D3D12() ? "D3D12.2 SM 6.6 BVH" : "D3D11 compute BVH")) +
                     (restirActive ? "  \xC2\xB7  ReSTIR GI" : "") +
                     "  \xC2\xB7  " + kPresets[preset_].name;
    }

    void Reset() override { ResetCamera(); ResetRestir(); Dirty(); }

    void Arg(const std::string& kv) override
    {
        size_t start = 0;
        while (start < kv.size()) {
            size_t split = kv.find(',', start);
            while (split != std::string::npos) {
                const size_t nextComma = kv.find(',', split + 1);
                const size_t eq = kv.find('=', split + 1);
                if (eq != std::string::npos && (nextComma == std::string::npos || eq < nextComma)) break;
                split = nextComma;
            }
            ArgOne(split == std::string::npos ? kv.substr(start) : kv.substr(start, split - start));
            if (split == std::string::npos) break;
            start = split + 1;
        }
    }

    void ArgOne(const std::string& kv)
    {
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) return;
        std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
        for (char& c : k) c = (char)std::tolower((unsigned char)c);
        std::string lv = v;
        for (char& c : lv) c = (char)std::tolower((unsigned char)c);
        const auto asBool = [&]() { return lv == "1" || lv == "true" || lv == "on" || lv == "yes"; };
        if (k == "api") {
            api_ = (lv == "12" || lv == "d3d12") ? 1 : 0;
        } else if (k == "preset") {
            int p = -1;
            for (int i = 0; i < kPresetCount; ++i) if (lv == kPresets[i].key) p = i;
            if (p < 0 && !lv.empty() && std::isdigit((unsigned char)lv[0])) p = std::atoi(lv.c_str());
            if (p >= 0 && p < kPresetCount) SelectPreset(p, true);
        } else if (k == "bounces") {
            bounces_ = std::clamp(std::atoi(v.c_str()), 1, 12); Dirty();
        } else if (k == "spp") {
            targetSpp_ = std::clamp(std::atoi(v.c_str()), 1, 65536); stopAtTarget_ = true; Dirty();
        } else if (k == "res") {
            resScale_ = std::clamp((float)std::atof(v.c_str()), 0.25f, 1.0f);
        } else if (k == "expo") {
            exposure_ = std::clamp((float)std::atof(v.c_str()), -4.0f, 4.0f); postDirty_ = true;
        } else if (k == "tonemap") {
            if (lv == "aces") tonemap_ = 0;
            else if (lv == "agx") tonemap_ = 1;
            else if (lv == "hdr") tonemap_ = 2;
            else tonemap_ = std::clamp(std::atoi(v.c_str()), 0, 2);
            postDirty_ = true;
        } else if (k == "shoulder") {
            shoulder_ = std::clamp((float)std::atof(v.c_str()), 0.5f, 2.5f); postDirty_ = true;
        } else if (k == "restir") {
            restirEnabled_ = asBool(); ResetRestir(); Dirty();
        } else if (k == "split") {
            splitScreen_ = asBool(); ResetRestir(); Dirty();
        } else if (k == "anim" || k == "animlight") {
            animateLight_ = asBool(); Dirty();
        } else if (k == "temporal") {
            restirTemporal_ = asBool(); ResetRestir(); Dirty();
        } else if (k == "spatial") {
            restirSpatial_ = asBool(); Dirty();
        } else if (k == "neighbors") {
            spatialTaps_ = std::clamp(std::atoi(v.c_str()), 1, 8);
        } else if (k == "radius") {
            spatialRadius_ = std::clamp((float)std::atof(v.c_str()), 8.0f, 48.0f);
        } else if (k == "maxm") {
            maxHistoryM_ = std::clamp(std::atoi(v.c_str()), 4, 32);
        } else if (k == "cam") {
            float y = 0, p = 0, d = 0;
            if (sscanf_s(v.c_str(), "%f,%f,%f", &y, &p, &d) == 3) {
                yaw_ = y * kPi / 180.0f;
                pitch_ = std::clamp(p * kPi / 180.0f, 0.02f, 1.5f);
                dist_ = std::clamp(d, 1.0f, 35.0f);
                Dirty();
            }
        }
    }

private:
    bool Want12() const { return api_ == 1 && c_.gpu12 && !c_.gpu12->Lost(); }
    bool UsingDXR() const
    {
        return xc_.D3D12() && c_.gpu12 && c_.gpu12->Caps().raytracingTier >= 11 && kTraceDXR_.pso && (bool)accel_;
    }

    void Dirty() { count_ = 0; postDirty_ = true; }
    void ResetRestir() { restirValid_ = false; prevCamValid_ = false; resCur_ = 0; restirFrames_ = 0; }

    void ResetCamera()
    {
        const PresetDef& d = kPresets[preset_];
        yaw_ = d.yaw; pitch_ = d.pitch; dist_ = d.dist;
        target_[0] = d.target[0]; target_[1] = d.target[1]; target_[2] = d.target[2];
        fov_ = d.fov;
    }

    void SelectPreset(int p, bool applyDefaults)
    {
        preset_ = std::clamp(p, 0, kPresetCount - 1);
        if (applyDefaults) {
            ResetCamera();
            bounces_ = kPresets[preset_].bounces;
            exposure_ = kPresets[preset_].exposure;
        }
        sceneDirty_ = true;
        sppF_ = 1.0f;
        ResetRestir();
        Dirty();
    }

    void SwitchApi(Demos::Gpu12* g)
    {
        ReleaseGpuScene();
        ReleaseTargets();
        ReleaseStaging11();
        xc_.Use(g);
        sceneDirty_ = true;
        count_ = 0;
        lastGpuRays_ = 0;
        lastTracedRays_ = 0;
        sppF_ = 1.0f;
        ResetRestir();
        postDirty_ = true;
    }

    void ReleaseRestirTargets()
    {
        xc_.Release(resBuf_[0]);
        xc_.Release(resBuf_[1]);
        xc_.Release(resMid_);
        xc_.Release(surfBuf_);
        ResetRestir();
    }

    void ReleaseTargets()
    {
        acc_.Release(xc_);
        xc_.Release(out_);
        ReleaseRestirTargets();
    }

    void ReleaseStaging11()
    {
        for (auto*& b : rayStg11_) Demos::SafeRelease(b);
        rayWr_ = 0;
        rayPending_ = 0;
    }

    void ReleaseGpuScene()
    {
        if (c_.gpu12) {
            c_.gpu12->Release(accel_);
            c_.gpu12->Release(rayRb_);
        }
        xc_.Release(triBuf_);
        xc_.Release(matBuf_);
        xc_.Release(lightBuf_);
        xc_.Release(bvhBuf_);
        xc_.Release(rayCountBuf_);
    }

    bool EnsureResources(int w, int h)
    {
        if (acc_.W() != w || acc_.H() != h || !out_.w) {
            ReleaseTargets();
            if (!acc_.Create(xc_, w, h, DXGI_FORMAT_R32G32B32A32_FLOAT) ||
                !xc_.Create(out_, w, h, DXGI_FORMAT_R8G8B8A8_UNORM)) {
                ReleaseTargets();
                return false;
            }
            count_ = 0;
            postDirty_ = true;
            targetsClear_ = true;
        }
        if (sceneDirty_ || !triBuf_.count) {
            if (!RebuildScene()) return false;
            sceneDirty_ = false;
            count_ = 0;
            postDirty_ = true;
        }
        const bool needRestir = restirEnabled_ && UsingDXR();
        const UINT pxCount = (UINT)w * (UINT)h;
        if (needRestir && resBuf_[0].count != pxCount) {
            ReleaseRestirTargets();
            if (!xc_.Create(resBuf_[0], sizeof(GpuReservoir), pxCount) ||
                !xc_.Create(resBuf_[1], sizeof(GpuReservoir), pxCount) ||
                !xc_.Create(resMid_, sizeof(GpuReservoir), pxCount) ||
                !xc_.Create(surfBuf_, sizeof(GpuSurface), pxCount)) {
                ReleaseRestirTargets();
                restirEnabled_ = false;
            }
        } else if (!needRestir && resBuf_[0].count != 0) {
            ReleaseRestirTargets();
        }
        return true;
    }

    bool RebuildScene()
    {
        ReleaseGpuScene();
        ReleaseStaging11();

        MeshBuilder mb;
        BuildPresetScene(preset_, mb);
        if (mb.tris.empty()) return false;

        std::vector<GpuBvhNode> bvh;
        BuildBVH(mb.tris, bvh);

        triCount_ = (uint32_t)mb.tris.size();
        bvhCount_ = (uint32_t)bvh.size();

        std::vector<GpuTri> gpuTris(triCount_);
        std::vector<float> blasVerts(triCount_ * 9);
        std::vector<uint32_t> blasIdx(triCount_ * 3);
        std::vector<uint32_t> lightTris;
        for (uint32_t i = 0; i < triCount_; ++i) {
            const Tri& t = mb.tris[i];
            GpuTri& g = gpuTris[i];
            g.p0[0] = t.v0.x; g.p0[1] = t.v0.y; g.p0[2] = t.v0.z;
            std::memcpy(&g.p0[3], &t.matId, 4);
            const V3 e1 = t.v1 - t.v0, e2 = t.v2 - t.v0;
            g.e1[0] = e1.x; g.e1[1] = e1.y; g.e1[2] = e1.z; g.e1[3] = 0.0f;
            g.e2[0] = e2.x; g.e2[1] = e2.y; g.e2[2] = e2.z; g.e2[3] = 0.0f;
            g.n0[0] = t.n0.x; g.n0[1] = t.n0.y; g.n0[2] = t.n0.z; g.n0[3] = 0.0f;
            g.n1[0] = t.n1.x; g.n1[1] = t.n1.y; g.n1[2] = t.n1.z; g.n1[3] = 0.0f;
            g.n2[0] = t.n2.x; g.n2[1] = t.n2.y; g.n2[2] = t.n2.z; g.n2[3] = 0.0f;

            blasVerts[i * 9 + 0] = t.v0.x; blasVerts[i * 9 + 1] = t.v0.y; blasVerts[i * 9 + 2] = t.v0.z;
            blasVerts[i * 9 + 3] = t.v1.x; blasVerts[i * 9 + 4] = t.v1.y; blasVerts[i * 9 + 5] = t.v1.z;
            blasVerts[i * 9 + 6] = t.v2.x; blasVerts[i * 9 + 7] = t.v2.y; blasVerts[i * 9 + 8] = t.v2.z;
            blasIdx[i * 3 + 0] = i * 3 + 0;
            blasIdx[i * 3 + 1] = i * 3 + 1;
            blasIdx[i * 3 + 2] = i * 3 + 2;

            if (mb.mats[t.matId].metalIorTransEmit[3] > 0.0f) lightTris.push_back(i);
        }
        lightTriCount_ = (uint32_t)lightTris.size();
        if (lightTris.empty()) lightTris.push_back(0u);

        if (!xc_.Create(triBuf_, sizeof(GpuTri), triCount_, gpuTris.data()) ||
            !xc_.Create(matBuf_, sizeof(GpuMat), (UINT)mb.mats.size(), mb.mats.data()) ||
            !xc_.Create(lightBuf_, sizeof(uint32_t), (UINT)lightTris.size(), lightTris.data()) ||
            !xc_.Create(bvhBuf_, sizeof(GpuBvhNode), bvhCount_, bvh.data()) ||
            !xc_.Create(rayCountBuf_, 4, 1, nullptr, true)) {
            ReleaseGpuScene();
            return false;
        }

        if (xc_.D3D12()) {
            if (!xc_.G()->CreateReadback(rayRb_, 4)) { ReleaseGpuScene(); return false; }
            if (xc_.G()->Caps().raytracingTier >= 11) {
                if (!xc_.G()->BuildTriangleAccel(accel_, blasVerts.data(), triCount_ * 3u, blasIdx.data(), triCount_ * 3u)) {
                    xc_.G()->Release(accel_);
                }
            }
        } else {
            D3D11_BUFFER_DESC sd = {};
            sd.ByteWidth = 4; sd.Usage = D3D11_USAGE_STAGING; sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            for (auto*& b : rayStg11_) {
                if (FAILED(c_.dev->CreateBuffer(&sd, nullptr, &b))) { ReleaseStaging11(); break; }
            }
        }
        lastGpuRays_ = 0;
        lastTracedRays_ = 0;
        return true;
    }

    void PollRayCounter()
    {
        uint32_t val = 0;
        if (xc_.D3D12()) {
            if (xc_.G()->Poll(rayRb_, &val) && val > 0) lastGpuRays_ = val;
            return;
        }
        while (rayPending_ > 0) {
            const int i = (rayWr_ + 3 - rayPending_) % 3;
            D3D11_MAPPED_SUBRESOURCE m = {};
            const HRESULT hr = c_.ctx->Map(rayStg11_[i], 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &m);
            if (FAILED(hr)) break;
            std::memcpy(&val, m.pData, 4);
            c_.ctx->Unmap(rayStg11_[i], 0);
            if (val > 0) lastGpuRays_ = val;
            --rayPending_;
        }
    }

    struct Cam { V3 pos, f, r, u; float tanHalf; };
    Cam MakeCam() const
    {
        Cam c;
        const V3 tg(target_[0], target_[1], target_[2]);
        c.pos = tg + V3(std::sin(yaw_) * std::cos(pitch_), std::sin(pitch_), std::cos(yaw_) * std::cos(pitch_)) * dist_;
        c.f = Norm(tg - c.pos);
        c.r = Norm(Cross(c.f, V3(0, 1, 0)));
        c.u = Cross(c.r, c.f);
        c.tanHalf = std::tan(fov_ * kPi / 360.0f);
        return c;
    }

    void HandleInput(const Demos::FrameArgs& a)
    {
        const Demos::Input& in = a.input;
        bool moved = false;
        if (in.down[0] && (in.du != 0 || in.dv != 0)) {
            yaw_ -= in.du * in.aspect * 2.6f;
            pitch_ = std::clamp(pitch_ + in.dv * 2.6f, 0.02f, 1.5f);
            moved = true;
        }
        if ((in.down[1] || in.down[2]) && (in.du != 0 || in.dv != 0)) {
            const Cam c = MakeCam();
            const float wy = 2.0f * c.tanHalf * dist_, wx = wy * in.aspect;
            const V3 d = c.r * (-in.du * wx) + c.u * (in.dv * wy);
            target_[0] += d.x; target_[1] += d.y; target_[2] += d.z;
            moved = true;
        }
        if (in.wheel != 0.0f) {
            dist_ = std::clamp(dist_ * std::pow(0.9f, in.wheel), 1.0f, 35.0f);
            moved = true;
        }
        if (moved) Dirty();
    }

    int AutoSpp()
    {
        if (!autoSpp_) { sppF_ = (float)sppSetting_; return sppSetting_; }
        const double ms = xc_.TimerMs(0, timer_);
        const float budget = UsingDXR() ? 8.0f : 10.0f;
        const float maxSpp = UsingDXR() ? 16.0f : 4.0f;
        if (ms > 0.05) {
            const float f = std::clamp((float)(budget / ms), 0.5f, 1.4f);
            sppF_ = std::clamp(sppF_ * (1.0f + (f - 1.0f) * 0.25f), 1.0f, maxSpp);
        }
        return std::max(1, (int)(sppF_ + 0.5f));
    }

    TraceCB MakeTraceCB(int w, int h, int spp, int restirPass = 0) const
    {
        TraceCB cb = {};
        const Cam c = MakeCam();
        const float aspect = (float)w / (float)h;
        const V3 r = c.r * (c.tanHalf * aspect), u = c.u * c.tanHalf;
        cb.camPos[0] = c.pos.x; cb.camPos[1] = c.pos.y; cb.camPos[2] = c.pos.z; cb.camPos[3] = (float)animTime_;
        cb.camF[0] = c.f.x; cb.camF[1] = c.f.y; cb.camF[2] = c.f.z; cb.camF[3] = safeCx_;
        cb.camR[0] = r.x; cb.camR[1] = r.y; cb.camR[2] = r.z; cb.camR[3] = safeCy_;
        cb.camU[0] = u.x; cb.camU[1] = u.y; cb.camU[2] = u.z; cb.camU[3] = animateLight_ ? 1.0f : 0.0f;

        const Cam& pc = prevCamValid_ ? prevCam_ : c;
        const float pAspect = prevCamValid_ ? prevAspect_ : aspect;
        const V3 pr = pc.r * (pc.tanHalf * pAspect), pu = pc.u * pc.tanHalf;
        cb.prevCamPos[0] = pc.pos.x; cb.prevCamPos[1] = pc.pos.y; cb.prevCamPos[2] = pc.pos.z;
        cb.prevCamPos[3] = prevCamValid_ ? prevSafeCx_ : safeCx_;
        cb.prevCamF[0] = pc.f.x; cb.prevCamF[1] = pc.f.y; cb.prevCamF[2] = pc.f.z;
        cb.prevCamF[3] = prevCamValid_ ? prevSafeCy_ : safeCy_;
        cb.prevCamR[0] = pr.x; cb.prevCamR[1] = pr.y; cb.prevCamR[2] = pr.z; cb.prevCamR[3] = spatialRadius_;
        cb.prevCamU[0] = pu.x; cb.prevCamU[1] = pu.y; cb.prevCamU[2] = pu.z;
        cb.prevCamU[3] = (restirEnabled_ && splitScreen_ && UsingDXR()) ? (safeCx_ * (float)w) : -1.0f;

        cb.resv[0] = (float)w; cb.resv[1] = (float)h; cb.resv[2] = 1.0f / w; cb.resv[3] = 1.0f / h;
        const PresetDef& pd = kPresets[preset_];
        cb.skyZen[0] = pd.skyZen[0]; cb.skyZen[1] = pd.skyZen[1]; cb.skyZen[2] = pd.skyZen[2]; cb.skyZen[3] = pd.envInt;
        cb.skyHor[0] = pd.skyHor[0]; cb.skyHor[1] = pd.skyHor[1]; cb.skyHor[2] = pd.skyHor[2]; cb.skyHor[3] = exposure_;
        cb.i0[0] = (int)frameSeed_; cb.i0[1] = spp; cb.i0[2] = bounces_; cb.i0[3] = (int)triCount_;
        cb.i1[0] = count_; cb.i1[1] = (int)lightTriCount_; cb.i1[2] = preset_; cb.i1[3] = (int)bvhCount_;
        const int rFlags = (restirTemporal_ ? 1 : 0)
                         | (restirSpatial_ ? 2 : 0)
                         | ((restirValid_ && prevCamValid_) ? 4 : 0)
                         | ((restirEnabled_ && splitScreen_ && UsingDXR()) ? 8 : 0);
        cb.i2[0] = restirPass;
        cb.i2[1] = rFlags;
        cb.i2[2] = spatialTaps_;
        cb.i2[3] = maxHistoryM_;
        cb.postParams[0] = (float)tonemap_;
        cb.postParams[1] = shoulder_;
        cb.postParams[2] = 0.0f;
        cb.postParams[3] = 0.0f;
        return cb;
    }

    void RunPost(int w, int h)
    {
        postDirty_ = false;
        const TraceCB cb = MakeTraceCB(w, h, 1, 0);
        const UINT gx = (UINT)(w + 7) / 8, gy = (UINT)(h + 7) / 8;
        xc_.Run(kPost_, { nullptr, nullptr, nullptr, nullptr, acc_.Src() }, { out_ }, &cb, sizeof cb, gx, gy, 1);
    }

    Demos::Context c_;
    Demos::XCompute xc_;
    Demos::XShaders shaders_;
    Demos::XKernel kTraceDXR_, kTrace11_, kPost_;
    Demos::Accel12 accel_;
    Demos::XBuf triBuf_, matBuf_, lightBuf_, bvhBuf_, rayCountBuf_;
    Demos::XBuf resBuf_[2], resMid_, surfBuf_;
    Demos::Readback12 rayRb_;
    ID3D11Buffer* rayStg11_[3] = {};
    int rayWr_ = 0, rayPending_ = 0;
    XPingPong acc_;
    Demos::XOut out_;
    Demos::GpuTimer timer_;

    int api_ = 1;
    int preset_ = 0;
    int bounces_ = 6;
    float resScale_ = 1.0f;
    bool stopAtTarget_ = true;
    int targetSpp_ = 1024;
    bool autoSpp_ = true;
    int sppSetting_ = 2;
    float sppF_ = 1.0f;

    bool cliRestir_ = false;
    bool restirEnabled_ = false;
    bool splitScreen_ = false;
    bool animateLight_ = false;
    bool restirTemporal_ = true;
    bool restirSpatial_ = true;
    int spatialTaps_ = 5;
    float spatialRadius_ = 28.0f;
    int maxHistoryM_ = 20;
    int resCur_ = 0;
    int restirFrames_ = 0;
    bool restirValid_ = false;
    double animTime_ = 0.0;

    Cam prevCam_{};
    float prevAspect_ = 1.0f, prevSafeCx_ = 0.5f, prevSafeCy_ = 0.5f;
    bool prevCamValid_ = false;

    float yaw_ = 0.24f, pitch_ = 0.20f, dist_ = 7.6f, target_[3] = { 0.0f, 1.35f, 0.0f }, fov_ = 40.0f;
    float exposure_ = 0.05f;
    int tonemap_ = 0;
    float shoulder_ = 1.0f;
    float safeCx_ = 0.5f, safeCy_ = 0.5f;

    uint32_t triCount_ = 0, bvhCount_ = 0, lightTriCount_ = 0;
    uint64_t lastGpuRays_ = 0, lastTracedRays_ = 0;
    int count_ = 0, lastSppFrame_ = 1;
    unsigned frameSeed_ = 1;
    bool ok_ = true, sceneDirty_ = true, targetsClear_ = true, postDirty_ = true;
};

} // namespace

REGISTER_DEMO(16, "dxr", DxrDemo);
