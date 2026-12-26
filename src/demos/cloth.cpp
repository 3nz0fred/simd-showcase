// Cloth & Soft-Body Lab (XPBD): Real-time 3D Extended Position Based Dynamics cloth
// & soft-body simulator with graph-colored Gauss-Seidel constraint passes, aerodynamic
// drag + lift, 3D sphere/ground collision with friction, two-way ball bounce, and live
// interactive tearing. Runs on D3D11 Compute AND three multi-threaded CPU SIMD tiers
// (Scalar, AVX2+FMA, AVX-512F) with live GPU<->CPU state synchronization.
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <d3dcompiler.h>
#include <windows.h>

#include "demo.h"
#include "demo_gpu.h"
#include "demo_ui.h"
#include "cloth.h"
#include "../glass_ui.h"
#include "../shader_cache.h"
#include "../thread_pool.h"

namespace {

constexpr float kPi = 3.14159265359f;
constexpr int kResChoices[3] = { 64, 128, 192 };
const char* const kResLabels[3] = { "64x64", "128x128", "192x192" };

double NowMs()
{
    static LARGE_INTEGER freq = [] { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f; }();
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1000.0 / (double)freq.QuadPart;
}

enum Engine { kGpu = 0, kAvx512 = 1, kAvx2 = 2, kScalar = 3 };
const char* const kEngineShort[4] = { "GPU", "AVX-512", "AVX2", "Scalar" };
const char* const kEngineLong[4]  = {
    "D3D11 Compute",
    "CPU AVX-512 (16 lanes/ZMM)",
    "CPU AVX2 + FMA (8 lanes/YMM)",
    "CPU Scalar (1 lane)"
};

enum ToolId { kToolPull = 0, kToolCut = 1, kToolWind = 2, kToolBall = 3 };
const char* const kToolGlyphs[4] = { "Pull", "Cut", "Wind", "Ball" };
const char* const kToolTips[4] = {
    "Pull: left-drag to grab and stretch cloth vertices in 3D.",
    "Cut: left-drag across the fabric to slice and tear constraints cleanly.",
    "Wind: left-drag to blast a localized aerodynamic gust across the cloth.",
    "Move Ball: left-drag to reposition the 3D collider sphere in view space."
};

enum LookMode { kLookSilk = 0, kLookLinen = 1, kLookStrain = 2, kLookRibbon = 3 };
const char* const kLookNames[4] = { "Silk", "Linen", "Strain", "Ribbon" };

enum BallMode { kBallStatic = 0, kBallPendulum = 1, kBallDynamic = 2, kBallNone = 3 };

struct PresetDef {
    const char* name;
    const char* tip;
    float clothW, clothH;
    float windX, windY, windZ, windTurb;
    float stretchComp, bendComp;
    float friction;
    float groundY;
    bool tearing;
    float tearRatio;
    BallMode ballMode;
    float ballX, ballY, ballZ, ballR, ballMass;
    float yawDeg, pitchDeg, dist;
    float targetX, targetY, targetZ;
    int defaultLook;
    float colorA[3];
    float colorB[3];
};

constexpr int kPresetCount = 5;
const PresetDef kPresets[kPresetCount] = {
    { "Drape on Sphere",
      "High-resolution silky cloth draping and folding over a glossy 3D sphere in a gentle breeze.",
      1.85f, 1.85f,
      1.25f, 0.08f, 0.65f, 0.90f,
      0.00004f, 0.011f, 0.44f, -0.70f,
      false, 1.75f,
      kBallStatic, 0.0f, 0.22f, 0.0f, 0.44f, 0.0f,
      -38.0f, 19.0f, 3.55f, 0.05f, 0.02f, 0.0f,
      kLookSilk, { 0.62f, 0.28f, 0.88f }, { 0.24f, 0.56f, 0.94f } },

    { "Wind Flag",
      "Left-edge pinned banner billowing and snapping in turbulent aerodynamic wind gusts.",
      2.20f, 1.30f,
      11.20f, 2.45f, 1.60f, 3.60f,
      0.00002f, 0.008f, 0.35f, -0.78f,
      false, 1.80f,
      kBallNone, 0.0f, -0.30f, 0.0f, 0.0f, 0.0f,
      20.0f, 9.0f, 3.90f, 0.35f, 0.18f, 0.0f,
      kLookRibbon, { 0.18f, 0.72f, 0.96f }, { 0.76f, 0.28f, 0.92f } },

    { "Tearing Curtain",
      "Suspended curtain ripped and shredded mid-air by a heavy swinging pendulum sphere.",
      2.20f, 1.55f,
      0.65f, 0.0f, 0.25f, 0.65f,
      0.00005f, 0.010f, 0.16f, -0.82f,
      true, 2.05f,
      kBallPendulum, 0.0f, 0.15f, -0.62f, 0.24f, 0.0f,
      -30.0f, 14.0f, 3.45f, 0.0f, 0.16f, 0.0f,
      kLookLinen, { 0.90f, 0.32f, 0.46f }, { 0.34f, 0.24f, 0.64f } },

    { "Trampoline",
      "Perimeter-pinned elastic membrane catching a heavy bouncing sphere with two-way momentum transfer.",
      2.00f, 2.00f,
      0.20f, 0.0f, 0.10f, 0.25f,
      0.00018f, 0.008f, 0.35f, -0.82f,
      false, 2.20f,
      kBallDynamic, 0.0f, 0.95f, 0.0f, 0.30f, 28.0f,
      34.0f, 24.0f, 3.35f, 0.0f, 0.12f, 0.0f,
      kLookStrain, { 0.18f, 0.80f, 0.88f }, { 0.72f, 0.30f, 0.95f } },

    { "Silk Ribbon",
      "Long flowing multi-stripe iridescent silk ribbon curling in swirling winds.",
      2.65f, 0.82f,
      9.20f, 2.30f, 2.20f, 3.10f,
      0.00002f, 0.004f, 0.35f, -0.78f,
      false, 1.85f,
      kBallNone, 0.0f, -0.30f, 0.0f, 0.0f, 0.0f,
      24.0f, 14.0f, 3.75f, 0.10f, 0.18f, 0.0f,
      kLookRibbon, { 0.94f, 0.42f, 0.62f }, { 0.98f, 0.78f, 0.32f } },
};

struct GpuVert {
    float px, py, pz, invMass;
    float ox, oy, oz, strain;
    float vx, vy, vz, pad0;
    float nx, ny, nz;
    uint32_t flags;
};

struct VisVert {
    float px, py, pz, strain;
    float nx, ny, nz;
    uint32_t flags;
};

struct GpuBall {
    float x, y, z, r;
    float vx, vy, vz, invMass;
};

struct GpuGrab {
    int32_t idx;
    float depth;
    float hitX, hitY;
};

struct alignas(16) PassCB {
    uint32_t passId;
    uint32_t pad[3];
};

struct alignas(16) SimCB {
    uint32_t res;
    uint32_t count;
    float dt;
    float time;

    float restDx;
    float restDy;
    float restDiag;
    float gravity;

    float damping;
    float windX;
    float windY;
    float windZ;

    float windTurb;
    float dragCoeff;
    float liftCoeff;
    float stretchAlpha;

    float shearAlpha;
    float bendAlpha;
    float tearRatio;
    uint32_t tearingEnabled;

    float friction;
    float groundY;
    float groundFriction;
    float clothThickness;

    float vertMassScale;
    float maxSpeed;
    uint32_t useVisBuf;
    uint32_t lookMode;

    float colorA[4];
    float colorB[4];

    float sheenStrength;
    float aoStrength;
    float translucency;
    float showGrid;

    uint32_t preset;
    uint32_t resW;
    uint32_t resH;
    float safeCx;

    float safeCy;
    float tanHalfFov;
    float aspect;
    float padCam;

    float camPos[4];
    float camRight[4];
    float camUp[4];
    float camForward[4];

    float rayOrigin[4];
    float rayDir[4];
    float prevRayDir[4];

    uint32_t toolMode;
    uint32_t toolActive;
    float brushRadius;
    float pullStrength;

    float gustX, gustY, gustZ, gustActive;
    float gustOX, gustOY, gustOZ, gustRadius;
};

// Lightweight spin-barrier for multi-threaded XPBD substep passes without CV wakeup latency.
struct SpinBarrier {
    std::atomic<int> arrived{ 0 };
    std::atomic<int> generation{ 0 };

    void Reset()
    {
        arrived.store(0, std::memory_order_relaxed);
        generation.store(0, std::memory_order_relaxed);
    }

    void Wait(int total)
    {
        if (total <= 1) return;
        const int gen = generation.load(std::memory_order_acquire);
        if (arrived.fetch_add(1, std::memory_order_acq_rel) == total - 1) {
            arrived.store(0, std::memory_order_relaxed);
            generation.fetch_add(1, std::memory_order_release);
        } else {
            int spins = 0;
            while (generation.load(std::memory_order_acquire) == gen) {
                _mm_pause();
                if (++spins >= 4096) {
                    spins = 0;
                    SwitchToThread();
                }
            }
        }
    }
};

// Async compiler for D3D11 vertex and pixel shaders via ShaderCache.
class AsyncGfx {
public:
    struct Entry { const char* entry; bool vertex; void** out; };
    ~AsyncGfx() { Join(); }
    void Start(ID3D11Device* dev, std::string src, std::string name, std::vector<Entry> entries)
    {
        Join();
        done_ = false;
        ok_ = false;
        th_ = std::thread([this, dev, src = std::move(src), name = std::move(name), entries = std::move(entries)] {
            bool ok = true;
            std::string err;
            for (const Entry& e : entries) {
                ID3DBlob* blob = nullptr;
                ID3DBlob* log = nullptr;
                const HRESULT hr = ShaderCache::CompileHlsl(src.data(), src.size(), name.c_str(), e.entry,
                                                            e.vertex ? "vs_5_0" : "ps_5_0",
                                                            D3DCOMPILE_OPTIMIZATION_LEVEL3, &blob, &log);
                if (FAILED(hr) || !blob) {
                    ok = false;
                    err += std::string(e.entry) + ": ";
                    err += log ? std::string((const char*)log->GetBufferPointer(), log->GetBufferSize()) : "compile failed";
                    err += "\n";
                } else if (e.vertex) {
                    if (FAILED(dev->CreateVertexShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr,
                                                       (ID3D11VertexShader**)e.out))) {
                        ok = false;
                        err += std::string(e.entry) + ": CreateVertexShader failed\n";
                    }
                } else {
                    if (FAILED(dev->CreatePixelShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr,
                                                      (ID3D11PixelShader**)e.out))) {
                        ok = false;
                        err += std::string(e.entry) + ": CreatePixelShader failed\n";
                    }
                }
                Demos::SafeRelease(log);
                Demos::SafeRelease(blob);
            }
            { std::lock_guard<std::mutex> l(mu_); error_ = err; }
            ok_ = ok;
            done_.store(true, std::memory_order_release);
        });
    }
    bool Ready() const { return done_.load(std::memory_order_acquire) && ok_; }
    bool Failed() const { return done_.load(std::memory_order_acquire) && !ok_; }
    std::string Error() const { std::lock_guard<std::mutex> l(mu_); return error_; }
    void Join() { if (th_.joinable()) th_.join(); }
private:
    std::thread th_;
    std::atomic<bool> done_{ false };
    bool ok_ = false;
    mutable std::mutex mu_;
    std::string error_;
};

// ---------------------------------------------------------------------------------------------------
// HLSL Shaders (split into <12 KB literals for MSVC string literal limit)
// ---------------------------------------------------------------------------------------------------
const char* kHlslCommon = R"(
cbuffer P : register(b0) {
    uint res;
    uint count;
    float dt;
    float time;

    float restDx;
    float restDy;
    float restDiag;
    float gravity;

    float damping;
    float windX;
    float windY;
    float windZ;

    float windTurb;
    float dragCoeff;
    float liftCoeff;
    float stretchAlpha;

    float shearAlpha;
    float bendAlpha;
    float tearRatio;
    uint tearingEnabled;

    float friction;
    float groundY;
    float groundFriction;
    float clothThickness;

    float vertMassScale;
    float maxSpeed;
    uint useVisBuf;
    uint lookMode;

    float4 colorA;
    float4 colorB;

    float sheenStrength;
    float aoStrength;
    float translucency;
    float showGrid;

    uint preset;
    uint resW;
    uint resH;
    float safeCx;

    float safeCy;
    float tanHalfFov;
    float aspect;
    float padCam;

    float4 camPos;
    float4 camRight;
    float4 camUp;
    float4 camForward;

    float4 rayOrigin;
    float4 rayDir;
    float4 prevRayDir;

    uint toolMode;
    uint toolActive;
    float brushRadius;
    float pullStrength;

    float4 gustVec;
    float4 gustOrigin;
};

cbuffer PassCB : register(b1) {
    uint passId;
    uint3 passPad;
};

struct GpuVert {
    float px, py, pz, invMass;
    float ox, oy, oz, strain;
    float vx, vy, vz, pad0;
    float nx, ny, nz;
    uint flags;
};

struct VisVert {
    float px, py, pz, strain;
    float nx, ny, nz;
    uint flags;
};

struct BallState {
    float x, y, z, r;
    float vx, vy, vz, invMass;
};

struct GrabState {
    int idx;
    float depth;
    float hitX;
    float hitY;
};

static const uint kFlagH   = 1u;
static const uint kFlagV   = 2u;
static const uint kFlagD   = 4u;
static const uint kFlagA   = 8u;
static const uint kFlagBH  = 16u;
static const uint kFlagBV  = 32u;
static const uint kFlagPin    = 256u;
static const uint kFlagNoTear = 512u;
)";

const char* kHlslSim = R"(
RWStructuredBuffer<GpuVert>   rwVerts   : register(u0);
RWStructuredBuffer<BallState> rwBall    : register(u1);
RWStructuredBuffer<int4>      rwBallImp : register(u2);
RWStructuredBuffer<GrabState> rwGrab    : register(u3);

[numthreads(8, 8, 1)]
void CSIntegrate(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= res || id.y >= res) return;
    uint idx = id.y * res + id.x;
    GpuVert v = rwVerts[idx];

    v.ox = v.px;
    v.oy = v.py;
    v.oz = v.pz;
    v.strain *= 0.88;

    if (v.invMass > 0.0) {
        float3 p = float3(v.px, v.py, v.pz);
        float3 vel = float3(v.vx, v.vy, v.vz);
        float3 n = float3(v.nx, v.ny, v.nz);

        float3 wind;
        wind.x = windX + windTurb * sin(p.z * 3.1 + time * 4.2) * cos(p.y * 2.7 - time * 3.1);
        wind.y = windY + windTurb * 0.45 * sin(p.x * 2.9 - time * 3.7);
        wind.z = windZ + windTurb * cos(p.x * 3.3 + time * 4.5) * sin(p.y * 2.5 + time * 2.9);

        if (gustVec.w > 0.5) {
            float3 gd = p - gustOrigin.xyz;
            float r2 = gustOrigin.w * gustOrigin.w + 1e-6;
            float gw = max(0.0, 1.0 - dot(gd, gd) / r2);
            wind += gustVec.xyz * (gw * gw);
        }

        float3 vrel = wind - vel;
        float vn = dot(vrel, n);
        float spd = sqrt(dot(vrel, vrel) + 1e-6);
        float3 vt = vrel - vn * n;

        float3 acc = (liftCoeff * spd * vn) * n + dragCoeff * vt;
        acc.y -= gravity;

        if (toolMode == 0u && toolActive != 0u) {
            GrabState g = rwGrab[0];
            if (g.idx >= 0) {
                float3 target = rayOrigin.xyz + rayDir.xyz * g.depth;
                float3 d = target - p;
                float d2 = dot(d, d);
                float pr2 = brushRadius * brushRadius;
                if (d2 < pr2) {
                    float w = 1.0 - d2 / (pr2 + 1e-6);
                    acc += d * (w * pullStrength);
                }
            }
        }

        float damp = max(0.0, 1.0 - damping * dt);
        vel = vel * damp + acc * dt;
        p += vel * dt;

        v.px = p.x; v.py = p.y; v.pz = p.z;
        v.vx = vel.x; v.vy = vel.y; v.vz = vel.z;
    } else {
        v.vx = 0.0; v.vy = 0.0; v.vz = 0.0;
    }

    rwVerts[idx] = v;
}

void SolvePair(uint ia, uint ib, uint flagIdx, uint bitMask, float restLen, float alpha, bool updateStrain)
{
    GpuVert a = rwVerts[ia];
    GpuVert b = rwVerts[ib];
    uint flags = (flagIdx == ia) ? a.flags : rwVerts[flagIdx].flags;
    if ((flags & bitMask) == 0u) return;

    float3 pa = float3(a.px, a.py, a.pz);
    float3 pb = float3(b.px, b.py, b.pz);
    float3 dvec = pb - pa;
    float d = sqrt(max(dot(dvec, dvec), 1e-12));

    if (tearingEnabled != 0u && a.invMass > 0.0 && b.invMass > 0.0 && (flags & kFlagNoTear) == 0u && d > restLen * tearRatio) {
        if (flagIdx == ia) {
            a.flags &= ~bitMask;
            rwVerts[ia].flags = a.flags;
        } else {
            rwVerts[flagIdx].flags &= ~bitMask;
        }
        return;
    }

    float wsum = a.invMass + b.invMass + alpha;
    if (wsum > 1e-12 && d > 1e-6) {
        float c = d - restLen;
        float s = c / (d * wsum);
        pa += (a.invMass * s) * dvec;
        pb -= (b.invMass * s) * dvec;
        a.px = pa.x; a.py = pa.y; a.pz = pa.z;
        b.px = pb.x; b.py = pb.y; b.pz = pb.z;
        if (updateStrain) {
            a.strain = max(a.strain, abs(c) / max(restLen, 1e-5));
        }
        rwVerts[ia] = a;
        rwVerts[ib] = b;
    }
}

[numthreads(8, 8, 1)]
void CSSolvePass(uint3 id : SV_DispatchThreadID)
{
    uint kind = passId >> 1;
    uint color = passId & 1u;

    if (kind == 0u) {
        // Horizontal structural
        uint ix = id.x * 2u + color;
        uint iy = id.y;
        if (ix + 1u >= res || iy >= res) return;
        uint ia = iy * res + ix;
        SolvePair(ia, ia + 1u, ia, kFlagH, restDx, stretchAlpha, true);
    } else if (kind == 1u) {
        // Vertical structural
        uint ix = id.x;
        uint iy = id.y * 2u + color;
        if (ix >= res || iy + 1u >= res) return;
        uint ia = iy * res + ix;
        SolvePair(ia, ia + res, ia, kFlagV, restDy, stretchAlpha, true);
    } else if (kind == 2u) {
        // Shear Diag A: (ix,iy)-(ix+1,iy+1)
        uint ix = id.x;
        uint iy = id.y * 2u + color;
        if (ix + 1u >= res || iy + 1u >= res) return;
        uint ia = iy * res + ix;
        uint ib = (iy + 1u) * res + (ix + 1u);
        SolvePair(ia, ib, ia, kFlagD, restDiag, shearAlpha, false);
    } else if (kind == 3u) {
        // Shear Diag B: (ix+1,iy)-(ix,iy+1)
        uint ix = id.x;
        uint iy = id.y * 2u + color;
        if (ix + 1u >= res || iy + 1u >= res) return;
        uint iflag = iy * res + ix;
        uint ia = iflag + 1u;
        uint ib = (iy + 1u) * res + ix;
        SolvePair(ia, ib, iflag, kFlagA, restDiag, shearAlpha, false);
    } else if (kind == 4u) {
        // Bending Horizontal
        uint ix = (id.x >> 1) * 4u + (color * 2u) + (id.x & 1u);
        uint iy = id.y;
        if (ix + 2u >= res || iy >= res) return;
        uint ia = iy * res + ix;
        if ((rwVerts[ia].flags & kFlagH) == 0u || (rwVerts[ia + 1u].flags & kFlagH) == 0u) return;
        SolvePair(ia, ia + 2u, ia, kFlagBH, 2.0 * restDx, bendAlpha, false);
    } else {
        // Bending Vertical
        uint ix = id.x;
        uint iy = (id.y >> 1) * 4u + (color * 2u) + (id.y & 1u);
        if (ix >= res || iy + 2u >= res) return;
        uint ia = iy * res + ix;
        if ((rwVerts[ia].flags & kFlagV) == 0u || (rwVerts[ia + res].flags & kFlagV) == 0u) return;
        SolvePair(ia, ia + 2u * res, ia, kFlagBV, 2.0 * restDy, bendAlpha, false);
    }
}

[numthreads(1, 1, 1)]
void CSClearBallImp(uint3 id : SV_DispatchThreadID)
{
    rwBallImp[0] = int4(0, 0, 0, 0);
}

[numthreads(8, 8, 1)]
void CSSolveColliders(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= res || id.y >= res) return;
    uint idx = id.y * res + id.x;
    GpuVert v = rwVerts[idx];

    if (v.invMass <= 0.0) {
        v.px = v.ox; v.py = v.oy; v.pz = v.oz;
        v.vx = 0.0; v.vy = 0.0; v.vz = 0.0;
        rwVerts[idx] = v;
        return;
    }

    float3 p = float3(v.px, v.py, v.pz);
    float3 o = float3(v.ox, v.oy, v.oz);
    BallState ball = rwBall[0];

    if (ball.r > 0.001) {
        float3 bpos = float3(ball.x, ball.y, ball.z);
        float3 bvel = float3(ball.vx, ball.vy, ball.vz);
        float effR = ball.r + clothThickness;
        float3 d = p - bpos;
        float d2 = dot(d, d);
        if (d2 < effR * effR) {
            float dist = sqrt(max(d2, 1e-10));
            float3 n = d / dist;
            float3 push = bpos + n * effR;
            float3 relD = (push - o) - bvel * dt;
            float3 tang = relD - dot(relD, n) * n;
            float3 fp = push - tang * friction;

            if (ball.invMass > 0.0) {
                float3 imp = (p - fp) * (vertMassScale / max(dt, 1e-6));
                int3 q = (int3)(imp * 4096.0);
                InterlockedAdd(rwBallImp[0].x, q.x);
                InterlockedAdd(rwBallImp[0].y, q.y);
                InterlockedAdd(rwBallImp[0].z, q.z);
                InterlockedAdd(rwBallImp[0].w, 1);
            }
            p = fp;
        }
    }

    float gY = groundY + 0.008;
    if (p.y < gY) {
        p.y = gY;
        p.x = o.x + (p.x - o.x) * (1.0 - groundFriction);
        p.z = o.z + (p.z - o.z) * (1.0 - groundFriction);
    }

    float invDt = 1.0 / max(dt, 1e-6);
    float3 vel = (p - o) * invDt;
    float sp2 = dot(vel, vel);
    if (sp2 > maxSpeed * maxSpeed) {
        vel *= maxSpeed / sqrt(sp2);
    }

    v.px = p.x; v.py = p.y; v.pz = p.z;
    v.vx = vel.x; v.vy = vel.y; v.vz = vel.z;
    rwVerts[idx] = v;
}

[numthreads(1, 1, 1)]
void CSUpdateBall(uint3 id : SV_DispatchThreadID)
{
    BallState b = rwBall[0];
    if (preset == 2u && b.r > 0.001) {
        // Swinging pendulum wrecking ball for Tearing Curtain
        float ang = 0.56 * cos(time * 1.95);
        float targetZ = -0.62 * cos(time * 1.95);
        float targetY = 0.15 + 0.18 * (1.0 - cos(ang));
        float newVx = 0.0;
        float newVy = (targetY - b.y) / max(dt, 1e-5);
        float newVz = (targetZ - b.z) / max(dt, 1e-5);
        b.y = targetY;
        b.z = targetZ;
        b.vx = newVx; b.vy = newVy; b.vz = newVz;
        rwBall[0] = b;
        return;
    }

    if (b.invMass <= 0.0 || b.r <= 0.001) return;

    int4 impQ = rwBallImp[0];
    float3 imp = float3(impQ.x, impQ.y, impQ.z) / 4096.0;
    float3 bvel = float3(b.vx, b.vy, b.vz);
    bvel.y -= gravity * dt;
    bvel += imp * (b.invMass * 0.85);
    bvel *= max(0.0, 1.0 - 0.08 * dt);

    float3 bpos = float3(b.x, b.y, b.z) + bvel * dt;
    float minY = groundY + b.r;
    if (bpos.y < minY) {
        bpos.y = minY;
        if (bvel.y < 0.0) bvel.y = -bvel.y * 0.65;
    }
    b.x = bpos.x; b.y = bpos.y; b.z = bpos.z;
    b.vx = bvel.x; b.vy = bvel.y; b.vz = bvel.z;
    rwBall[0] = b;
}

[numthreads(8, 8, 1)]
void CSComputeNormals(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= res || id.y >= res) return;
    uint ix = id.x;
    uint iy = id.y;
    uint xL = (ix > 0u) ? (ix - 1u) : 0u;
    uint xR = (ix + 1u < res) ? (ix + 1u) : (res - 1u);
    uint yU = (iy > 0u) ? (iy - 1u) : 0u;
    uint yD = (iy + 1u < res) ? (iy + 1u) : (res - 1u);

    GpuVert vL = rwVerts[iy * res + xL];
    GpuVert vR = rwVerts[iy * res + xR];
    GpuVert vU = rwVerts[yU * res + ix];
    GpuVert vD = rwVerts[yD * res + ix];

    float3 T = float3(vR.px - vL.px, vR.py - vL.py, vR.pz - vL.pz);
    float3 B = float3(vD.px - vU.px, vD.py - vU.py, vD.pz - vU.pz);
    float3 N = cross(B, T);
    float l2 = dot(N, N);
    N = (l2 > 1e-10) ? (N * rsqrt(l2)) : float3(0.0, 1.0, 0.0);

    uint idx = iy * res + ix;
    rwVerts[idx].nx = N.x;
    rwVerts[idx].ny = N.y;
    rwVerts[idx].nz = N.z;
}

groupshared float gsDist[256];
groupshared int   gsIdx[256];

[numthreads(256, 1, 1)]
void CSPick(uint3 tid : SV_GroupThreadID)
{
    float bestD = 1e9;
    int bestI = -1;
    float bestT = 2.5;

    for (uint i = tid.x; i < count; i += 256u) {
        GpuVert v = rwVerts[i];
        float3 p = float3(v.px, v.py, v.pz);
        float3 op = p - rayOrigin.xyz;
        float t = dot(op, rayDir.xyz);
        if (t > 0.1) {
            float3 closest = rayOrigin.xyz + rayDir.xyz * t;
            float3 diff = p - closest;
            float d = length(diff);
            if (d < bestD) {
                bestD = d;
                bestI = (int)i;
                bestT = t;
            }
        }
    }
    gsDist[tid.x] = bestD;
    gsIdx[tid.x] = bestI;
    GroupMemoryBarrierWithGroupSync();

    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid.x < s && gsDist[tid.x + s] < gsDist[tid.x]) {
            gsDist[tid.x] = gsDist[tid.x + s];
            gsIdx[tid.x] = gsIdx[tid.x + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (tid.x == 0u) {
        GrabState g;
        g.idx = (gsDist[0] < 0.35) ? gsIdx[0] : -1;
        g.depth = 2.5;
        g.hitX = 0.0;
        g.hitY = 0.0;
        if (g.idx >= 0) {
            GpuVert v = rwVerts[g.idx];
            g.depth = max(0.3, dot(float3(v.px, v.py, v.pz) - rayOrigin.xyz, rayDir.xyz));
        }
        rwGrab[0] = g;
    }
}

float DistPointRay(float3 p, float3 ro, float3 rd)
{
    float t = max(0.05, dot(p - ro, rd));
    return length(p - (ro + rd * t));
}

[numthreads(8, 8, 1)]
void CSCut(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= res || id.y >= res) return;
    uint idx = id.y * res + id.x;
    GpuVert v = rwVerts[idx];
    float3 p = float3(v.px, v.py, v.pz);
    float cutR = brushRadius * 0.28;

    float d0 = DistPointRay(p, rayOrigin.xyz, rayDir.xyz);
    float d1 = DistPointRay(p, rayOrigin.xyz, prevRayDir.xyz);
    float dMid = DistPointRay(p, rayOrigin.xyz, normalize(rayDir.xyz + prevRayDir.xyz));

    if (min(d0, min(d1, dMid)) < cutR) {
        v.flags &= ~63u; // break H, V, D, A, BH, BV anchored at this vertex
        rwVerts[idx].flags = v.flags;
    }
}
)";

const char* kHlslGfx = R"(
StructuredBuffer<GpuVert>   srGpuVerts : register(t0);
StructuredBuffer<VisVert>   srVisVerts : register(t1);
StructuredBuffer<BallState> srBall     : register(t2);

struct VSOut {
    float4 pos   : SV_Position;
    float3 wpos  : TEXCOORD0;
    float3 norm  : TEXCOORD1;
    float2 uv    : TEXCOORD2;
    float  strain: TEXCOORD3;
    nointerpolation uint kind : TEXCOORD4; // 0=cloth, 1=ball, 2=prop
};

float4 ProjectWorld(float3 wp)
{
    float3 rel = wp - camPos.xyz;
    float x = dot(rel, camRight.xyz);
    float y = dot(rel, camUp.xyz);
    float z = dot(rel, camForward.xyz);
    float nearZ = 0.05;
    float farZ = 40.0;
    float invH = 1.0 / max(tanHalfFov, 1e-4);
    float invW = invH / max(aspect, 1e-4);
    float cx = x * invW;
    float cy = y * invH;
    float ndcShiftX = safeCx * 2.0 - 1.0;
    float ndcShiftY = 1.0 - safeCy * 2.0;
    float cz = (z - nearZ) * farZ / (farZ - nearZ);
    return float4(cx + ndcShiftX * z, cy + ndcShiftY * z, cz, z);
}

// ---- Pass 1: Studio Backdrop & Ground Plane with Soft Shadows ----
struct BgVSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

BgVSOut VSBackdrop(uint vid : SV_VertexID)
{
    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
    BgVSOut o;
    o.pos = float4(p, 0.9999, 1.0);
    o.uv = float2((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
    return o;
}

float4 PSBackdrop(BgVSOut i) : SV_Target
{
    float ndcX = (i.uv.x - safeCx) * 2.0;
    float ndcY = (safeCy - i.uv.y) * 2.0;
    float3 rd = normalize(camForward.xyz + camRight.xyz * (ndcX * tanHalfFov * aspect) + camUp.xyz * (ndcY * tanHalfFov));

    // Studio cyclorama background
    float skyT = saturate(rd.y * 0.85 + 0.35);
    float3 bgLow  = float3(0.032, 0.036, 0.056);
    float3 bgHigh = float3(0.014, 0.016, 0.028);
    float3 col = lerp(bgLow, bgHigh, skyT);
    // Subtle purple studio rim glow centered behind the subject
    float halo = pow(max(0.0, dot(rd, normalize(float3(0.0, 0.15, 0.0) - camPos.xyz))), 5.0);
    col += float3(0.055, 0.030, 0.085) * halo;

    if (rd.y < -0.002) {
        float t = (groundY - camPos.y) / rd.y;
        if (t > 0.0 && t < 45.0) {
            float3 gp = camPos.xyz + rd * t;
            float distFade = exp(-dot(gp.xz, gp.xz) * 0.038);
            float3 floorCol = lerp(col, float3(0.052, 0.056, 0.080), distFade);

            if (showGrid > 0.5) {
                float2 cell = abs(frac(gp.xz * 2.0 - 0.5) - 0.5) / max(fwidth(gp.xz * 2.0), 1e-4);
                float lineM = 1.0 - min(min(cell.x, cell.y), 1.0);
                float2 major = abs(frac(gp.xz * 0.5 - 0.5) - 0.5) / max(fwidth(gp.xz * 0.5), 1e-4);
                float majorM = 1.0 - min(min(major.x, major.y), 1.0);
                floorCol += (float3(0.10, 0.11, 0.17) * lineM * 0.35 + float3(0.18, 0.14, 0.28) * majorM * 0.55) * distFade;
            }

            // Analytical soft shadow from collider sphere + cloth footprint
            BallState ball = srBall[0];
            float3 lightDir = normalize(float3(0.55, 1.0, 0.45));
            float shadow = 1.0;
            if (ball.r > 0.001) {
                float tb = (ball.y - groundY) / lightDir.y;
                float2 bShad = float2(ball.x, ball.z) - lightDir.xz * tb;
                float dShad = length(gp.xz - bShad);
                float softR = ball.r * (1.05 + 0.35 * max(0.0, ball.y - groundY));
                shadow *= smoothstep(softR * 0.45, softR * 1.45, dShad) * 0.55 + 0.45;
            }
            // Cloth soft ambient shadow disk
            float cDist = length(gp.xz - float2(0.0, 0.0));
            shadow *= smoothstep(0.35, 1.65, cDist) * 0.38 + 0.62;

            col = lerp(col, floorCol * shadow, distFade);
        }
    }
    return float4(col, 1.0);
}

// ---- Pass 2: Collider Sphere + Studio Props ----
void FetchSphereTri(uint tri, uint corner, out float3 pos, out float3 nrm)
{
    const uint slices = 32u;
    const uint stacks = 20u;
    uint quad = tri >> 1;
    uint halfT = tri & 1u;
    uint ix = quad % slices;
    uint iy = quad / slices;
    uint dx = (halfT == 0u) ? ((corner == 1u) ? 1u : 0u) : ((corner == 2u) ? 0u : 1u);
    uint dy = (halfT == 0u) ? ((corner == 2u) ? 1u : 0u) : ((corner == 0u) ? 0u : 1u);
    float u = (float)(ix + dx) / (float)slices;
    float v = (float)(iy + dy) / (float)stacks;
    float phi = u * 6.2831853;
    float theta = v * 3.14159265;
    nrm = float3(sin(theta) * cos(phi), cos(theta), sin(theta) * sin(phi));
    pos = nrm;
}

void FetchCylTri(uint tri, uint corner, float3 p0, float3 p1, float r, out float3 pos, out float3 nrm)
{
    const uint slices = 16u;
    uint quad = tri >> 1;
    uint halfT = tri & 1u;
    uint ix = quad % slices;
    uint dx = (halfT == 0u) ? ((corner == 1u) ? 1u : 0u) : ((corner == 2u) ? 0u : 1u);
    uint dy = (halfT == 0u) ? ((corner == 2u) ? 1u : 0u) : ((corner == 0u) ? 0u : 1u);
    float phi = (float)(ix + dx) / (float)slices * 6.2831853;
    float3 axis = p1 - p0;
    float len = max(length(axis), 1e-4);
    float3 up = axis / len;
    float3 side = normalize(abs(up.y) < 0.9 ? cross(up, float3(0, 1, 0)) : cross(up, float3(1, 0, 0)));
    float3 bit = cross(up, side);
    nrm = side * cos(phi) + bit * sin(phi);
    pos = lerp(p0, p1, (float)dy) + nrm * r;
}

VSOut VSSphere(uint vid : SV_VertexID)
{
    VSOut o;
    o.uv = float2(0.0, 0.0);
    o.strain = 0.0;
    uint tri = vid / 3u;
    uint corner = vid % 3u;
    const uint kSphereTris = 32u * 20u * 2u; // 1280 tris

    if (tri < kSphereTris) {
        BallState ball = srBall[0];
        if (ball.r <= 0.001) {
            o.pos = float4(0.0, 0.0, -2.0, 1.0);
            o.wpos = float3(0.0, 0.0, 0.0); o.norm = float3(0, 1, 0); o.kind = 1u;
            return o;
        }
        float3 lp, ln;
        FetchSphereTri(tri, corner, lp, ln);
        float3 wp = float3(ball.x, ball.y, ball.z) + lp * ball.r;
        o.pos = ProjectWorld(wp);
        o.wpos = wp;
        o.norm = ln;
        o.kind = 1u;
        return o;
    }

    // Studio prop geometry (flagpole / curtain rod / trampoline frame)
    uint pt = tri - kSphereTris;
    float3 wp = 0, wn = float3(0, 1, 0);
    bool valid = false;
    if (preset == 1u || preset == 4u) {
        float xPole = (preset == 1u) ? -1.14 : -1.395;
        float topY  = (preset == 1u) ? 1.08 : 0.82;
        if (pt < 32u) {
            FetchCylTri(pt, corner, float3(xPole, groundY, 0.0), float3(xPole, topY, 0.0), 0.022, wp, wn);
            valid = true;
        }
    } else if (preset == 2u) {
        if (pt < 32u) {
            FetchCylTri(pt, corner, float3(-1.22, 1.02, 0.0), float3(1.22, 1.02, 0.0), 0.022, wp, wn);
            valid = true;
        }
    } else if (preset == 3u) {
        uint bar = pt / 32u;
        uint btri = pt % 32u;
        float y = -0.05;
        if (bar == 0u)      { FetchCylTri(btri, corner, float3(-1.02, y, -1.02), float3( 1.02, y, -1.02), 0.020, wp, wn); valid = true; }
        else if (bar == 1u) { FetchCylTri(btri, corner, float3(-1.02, y,  1.02), float3( 1.02, y,  1.02), 0.020, wp, wn); valid = true; }
        else if (bar == 2u) { FetchCylTri(btri, corner, float3(-1.02, y, -1.02), float3(-1.02, y,  1.02), 0.020, wp, wn); valid = true; }
        else if (bar == 3u) { FetchCylTri(btri, corner, float3( 1.02, y, -1.02), float3( 1.02, y,  1.02), 0.020, wp, wn); valid = true; }
    }

    if (!valid) {
        o.pos = float4(0.0, 0.0, -2.0, 1.0);
        o.wpos = float3(0.0, 0.0, 0.0); o.norm = float3(0, 1, 0); o.kind = 2u;
        return o;
    }
    o.pos = ProjectWorld(wp);
    o.wpos = wp;
    o.norm = wn;
    o.kind = 2u;
    return o;
}

float4 PSSphere(VSOut i) : SV_Target
{
    float3 N = normalize(i.norm);
    float3 V = normalize(camPos.xyz - i.wpos);
    float3 L1 = normalize(float3(0.55, 0.90, 0.45));
    float3 L2 = normalize(float3(-0.75, 0.35, -0.55));
    float3 H1 = normalize(L1 + V);
    float3 H2 = normalize(L2 + V);

    float ndl1 = max(0.0, dot(N, L1));
    float ndl2 = max(0.0, dot(N, L2));
    float ndv  = max(0.0, dot(N, V));
    float fres = pow(1.0 - ndv, 4.0);

    if (i.kind == 2u) {
        // Brushed titanium studio rod / frame
        float spec = pow(max(0.0, dot(N, H1)), 64.0) * 1.4;
        float3 col = float3(0.22, 0.24, 0.30) * (0.35 + 0.75 * ndl1 + 0.30 * ndl2)
                   + float3(0.85, 0.88, 0.98) * spec
                   + float3(0.32, 0.26, 0.50) * fres * 0.65;
        return float4(col, 1.0);
    }

    // Glossy obsidian/anodized-graphite sphere with crisp studio softbox reflections
    float3 base = (preset == 2u) ? float3(0.14, 0.12, 0.16) : float3(0.08, 0.10, 0.15);
    float spec1 = pow(max(0.0, dot(N, H1)), 96.0) * 2.2;
    float spec2 = pow(max(0.0, dot(N, H2)), 42.0) * 0.65;
    float3 R = reflect(-V, N);
    float envUp = smoothstep(-0.2, 0.85, R.y);
    float3 envCol = lerp(float3(0.04, 0.04, 0.07), float3(0.32, 0.30, 0.48), envUp);

    float3 col = base * (0.28 + 0.85 * ndl1 + 0.35 * ndl2)
               + envCol * (0.22 + 0.80 * fres)
               + float3(1.00, 0.96, 0.92) * spec1
               + float3(0.55, 0.72, 1.00) * spec2;
    return float4(col, 1.0);
}

// ---- Pass 3: Double-Sided 3D Cloth Mesh ----
void LoadRenderVert(uint idx, out float3 pos, out float3 norm, out float strain, out uint flags)
{
    if (useVisBuf != 0u) {
        VisVert v = srVisVerts[idx];
        pos = float3(v.px, v.py, v.pz);
        norm = float3(v.nx, v.ny, v.nz);
        strain = v.strain;
        flags = v.flags;
    } else {
        GpuVert v = srGpuVerts[idx];
        pos = float3(v.px, v.py, v.pz);
        norm = float3(v.nx, v.ny, v.nz);
        strain = v.strain;
        flags = v.flags;
    }
}

VSOut VSCloth(uint vid : SV_VertexID)
{
    VSOut o;
    o.kind = 0u;
    uint tri = vid / 3u;
    uint corner = vid % 3u;
    uint quad = tri >> 1;
    uint halfT = tri & 1u;
    uint qx = quad % (res - 1u);
    uint qy = quad / (res - 1u);

    uint i00 = qy * res + qx;
    uint i10 = i00 + 1u;
    uint i01 = i00 + res;
    uint i11 = i01 + 1u;

    float3 p00, n00, p10, n10, p01, n01, p11, n11;
    float s00, s10, s01, s11;
    uint f00, f10, f01, f11;
    LoadRenderVert(i00, p00, n00, s00, f00);
    LoadRenderVert(i10, p10, n10, s10, f10);
    LoadRenderVert(i01, p01, n01, s01, f01);
    LoadRenderVert(i11, p11, n11, s11, f11);

    bool intact = (halfT == 0u)
        ? (((f00 & kFlagH) != 0u) && ((f00 & kFlagV) != 0u) && ((f00 & kFlagA) != 0u))
        : (((f10 & kFlagV) != 0u) && ((f01 & kFlagH) != 0u) && ((f00 & kFlagA) != 0u));

    if (!intact) {
        o.pos = float4(0.0, 0.0, -2.0, 1.0);
        o.wpos = float3(0.0, 0.0, 0.0); o.norm = float3(0, 1, 0); o.uv = float2(0.0, 0.0); o.strain = 0;
        return o;
    }

    uint dx = (halfT == 0u) ? ((corner == 1u) ? 1u : 0u) : ((corner == 2u) ? 0u : 1u);
    uint dy = (halfT == 0u) ? ((corner == 2u) ? 1u : 0u) : ((corner == 0u) ? 0u : 1u);
    float3 wp = (halfT == 0u)
        ? ((corner == 0u) ? p00 : ((corner == 1u) ? p10 : p01))
        : ((corner == 0u) ? p10 : ((corner == 1u) ? p11 : p01));
    float3 wn = (halfT == 0u)
        ? ((corner == 0u) ? n00 : ((corner == 1u) ? n10 : n01))
        : ((corner == 0u) ? n10 : ((corner == 1u) ? n11 : n01));
    float st = (halfT == 0u)
        ? ((corner == 0u) ? s00 : ((corner == 1u) ? s10 : s01))
        : ((corner == 0u) ? s10 : ((corner == 1u) ? s11 : s01));

    o.pos = ProjectWorld(wp);
    o.wpos = wp;
    o.norm = wn;
    o.uv = float2((float)(qx + dx) / (float)(res - 1u), (float)(qy + dy) / (float)(res - 1u));
    o.strain = st;
    return o;
}

float4 PSCloth(VSOut i) : SV_Target
{
    float3 Norig = normalize(i.norm);
    float3 V = normalize(camPos.xyz - i.wpos);
    bool outerSide = dot(Norig, V) >= 0.0;
    float3 N = outerSide ? Norig : -Norig;

    // Fabric surface micro-weave & pattern
    float grad = saturate(0.5 * i.uv.x + 0.5 * i.uv.y);
    float3 albedo = lerp(colorA.rgb, colorB.rgb, grad);
    float weaveX = sin(i.uv.x * 360.0);
    float weaveY = sin(i.uv.y * 360.0);
    float weave = 0.5 + 0.5 * weaveX * weaveY;

    if (lookMode == 1u) {
        // Linen weave: crisp tactile warp/weft modulation & subtle geometric border
        albedo *= 0.84 + 0.24 * weave;
        float border = smoothstep(0.02, 0.035, min(min(i.uv.x, 1.0 - i.uv.x), min(i.uv.y, 1.0 - i.uv.y)));
        albedo = lerp(albedo * 1.25 + 0.08, albedo, border);
    } else if (lookMode == 2u) {
        // Strain Map: cool slate at rest -> cyan -> gold -> hot magenta under tension
        float s = saturate(i.strain * 4.5);
        float3 c0 = lerp(colorA.rgb * 0.55, float3(0.14, 0.72, 0.96), smoothstep(0.0, 0.30, s));
        float3 c1 = lerp(c0, float3(0.98, 0.78, 0.20), smoothstep(0.30, 0.65, s));
        albedo = lerp(c1, float3(1.00, 0.20, 0.55), smoothstep(0.65, 1.0, s));
    } else if (lookMode == 3u) {
        // Silk Ribbon / Flag stripes with metallic thread accent
        float stripe = sin(i.uv.y * 3.14159265 * 7.0);
        float band = smoothstep(-0.15, 0.15, stripe);
        albedo = lerp(colorA.rgb, colorB.rgb, band);
        float goldEdge = 1.0 - smoothstep(0.012, 0.032, min(i.uv.y, 1.0 - i.uv.y));
        albedo = lerp(albedo, float3(0.98, 0.82, 0.42), goldEdge * 0.85);
    } else {
        // Silk: iridescent two-tone shift with viewing angle
        float irid = pow(1.0 - max(0.0, dot(N, V)), 1.5);
        albedo = lerp(albedo, lerp(colorB.rgb, colorA.rgb, 0.35), irid * 0.45);
        albedo *= 0.94 + 0.08 * weave;
    }

    if (!outerSide) {
        albedo *= 0.82;
    }

    // Studio 3-point + hemisphere lighting
    float3 L1 = normalize(float3(0.55, 0.92, 0.45));
    float3 L2 = normalize(float3(-0.75, 0.35, -0.55));
    float3 H1 = normalize(L1 + V);

    float ndl1 = max(0.0, dot(N, L1));
    float ndl2 = max(0.0, dot(N, L2));
    float wrap1 = saturate((dot(N, L1) + 0.45) / 1.45);
    float ndv = max(0.0, dot(N, V));

    // Subsurface backlighting translucency through thin cloth
    float backLit = pow(max(0.0, dot(-N, L1)), 1.5) * 0.65 + pow(max(0.0, dot(-V, L1)), 3.0) * 0.45;
    float3 sss = albedo * backLit * translucency;

    // Fresnel silk/velvet sheen
    float fres = pow(1.0 - ndv, 3.2);
    float spec = pow(max(0.0, dot(N, H1)), (lookMode == 1u) ? 18.0 : 44.0) * ((lookMode == 1u) ? 0.25 : 0.72);
    float3 sheenCol = lerp(albedo, float3(1.0, 0.96, 1.0), 0.55) * fres * sheenStrength;

    // Ambient occlusion from ground proximity & collider sphere contact
    float ao = 1.0;
    float hAbove = max(0.0, i.wpos.y - groundY);
    ao *= lerp(0.58, 1.0, smoothstep(0.0, 0.35, hAbove));
    BallState ball = srBall[0];
    if (ball.r > 0.001) {
        float db = length(i.wpos - float3(ball.x, ball.y, ball.z)) - ball.r;
        float underside = saturate(-N.y * 0.5 + 0.5);
        ao *= lerp(1.0 - 0.38 * underside, 1.0, smoothstep(0.01, 0.22, db));
    }
    ao = lerp(1.0, ao, aoStrength);

    float3 skyFill = lerp(float3(0.06, 0.06, 0.10), float3(0.24, 0.26, 0.38), N.y * 0.5 + 0.5);
    float3 lit = albedo * (skyFill * 0.95 + float3(1.00, 0.97, 0.92) * (wrap1 * 0.95) + float3(0.45, 0.62, 0.96) * (ndl2 * 0.42))
               + sheenCol
               + float3(1.0, 0.98, 0.95) * spec * (0.4 + 0.6 * ndl1)
               + sss;

    return float4(lit * ao, 1.0);
}
)";

const char* kHlslTone = R"(
Texture2D<float4>   srHdr : register(t0);
RWTexture2D<float4> rwOut : register(u0);

// ---- Pass 4: ACES Filmic Tonemapping + Subtle Spatial Dither ----
float3 AcesTone(float3 x)
{
    float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

[numthreads(8, 8, 1)]
void CSTone(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= resW || id.y >= resH) return;
    float3 hdr = srHdr.Load(int3(id.xy, 0)).rgb * 1.15;
    float3 ldr = pow(AcesTone(hdr), 1.0 / 2.2);
    uint h = (id.x * 1973u + id.y * 9277u) & 255u;
    ldr = saturate(ldr + ((float)h / 255.0 - 0.5) / 255.0);
    rwOut[id.xy] = float4(ldr, 1.0);
}
)";

// ---------------------------------------------------------------------------------------------------
// ClothDemo implementation
// ---------------------------------------------------------------------------------------------------
class ClothDemo : public Demos::Demo {
public:
    const Demos::Info& GetInfo() const override
    {
        static const Demos::Info info{
            "cloth",
            "Cloth & Soft Body",
            "CL",
            "Real-time 3D XPBD cloth and soft-body physics with aerodynamic wind, sphere collision, interactive tearing, and GPU / AVX-512 / AVX2 / Scalar execution.",
            Glass::kPurple
        };
        return info;
    }

    void Init(const Demos::Context& c) override
    {
        c_ = c;
        avail_[kGpu]    = true;
        avail_[kAvx512] = c.cpu && c.cpu->osAvx512 && c.cpu->avx512f;
        avail_[kAvx2]   = c.cpu && c.cpu->osAvx && c.cpu->avx2 && c.cpu->fma;
        avail_[kScalar] = true;

        if (!simCB_.Create(c.dev) || !timer_.Create(c.dev)) {
            gpuFailed_ = true;
            return;
        }
        for (int p = 0; p < 12; ++p) {
            PassCB pcb = { (uint32_t)p, { 0, 0, 0 } };
            D3D11_BUFFER_DESC d = {};
            d.ByteWidth = sizeof(PassCB);
            d.Usage = D3D11_USAGE_IMMUTABLE;
            d.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
            D3D11_SUBRESOURCE_DATA sd = { &pcb, 0, 0 };
            if (FAILED(c.dev->CreateBuffer(&d, &sd, &passCB_[p]))) {
                gpuFailed_ = true;
                return;
            }
        }

        AllocateCpuBuffers();
        if (!CreateSimBuffers()) {
            gpuFailed_ = true;
            return;
        }

        D3D11_RASTERIZER_DESC rsNone = {};
        rsNone.FillMode = D3D11_FILL_SOLID;
        rsNone.CullMode = D3D11_CULL_NONE;
        rsNone.DepthClipEnable = TRUE;
        D3D11_RASTERIZER_DESC rsBack = rsNone;
        rsBack.CullMode = D3D11_CULL_BACK;
        rsBack.FrontCounterClockwise = FALSE;
        if (FAILED(c.dev->CreateRasterizerState(&rsNone, &rsNoCull_)) ||
            FAILED(c.dev->CreateRasterizerState(&rsBack, &rsBackCull_))) {
            gpuFailed_ = true;
            return;
        }

        D3D11_DEPTH_STENCIL_DESC dsOff = {};
        dsOff.DepthEnable = FALSE;
        dsOff.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
        D3D11_DEPTH_STENCIL_DESC dsOn = {};
        dsOn.DepthEnable = TRUE;
        dsOn.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
        dsOn.DepthFunc = D3D11_COMPARISON_LESS_EQUAL;
        if (FAILED(c.dev->CreateDepthStencilState(&dsOff, &dsOff_)) ||
            FAILED(c.dev->CreateDepthStencilState(&dsOn, &dsOn_))) {
            gpuFailed_ = true;
            return;
        }

        const std::string csSrc = std::string(kHlslCommon) + "\n" + kHlslSim;
        const std::string gxSrc = std::string(kHlslCommon) + "\n" + kHlslGfx;
        const std::string tnSrc = std::string(kHlslCommon) + "\n" + kHlslTone;

        csShaders_.Start(c.dev, csSrc, "cloth_sim.hlsl", {
            { "CSIntegrate",      &csIntegrate_      },
            { "CSSolvePass",      &csSolvePass_      },
            { "CSClearBallImp",   &csClearBallImp_   },
            { "CSSolveColliders", &csSolveColliders_ },
            { "CSUpdateBall",     &csUpdateBall_     },
            { "CSComputeNormals", &csComputeNormals_ },
            { "CSPick",           &csPick_           },
            { "CSCut",            &csCut_            },
        });
        toneShader_.Start(c.dev, tnSrc, "cloth_tone.hlsl", {
            { "CSTone", &csTone_ },
        });
        gfxShaders_.Start(c.dev, gxSrc, "cloth_gfx.hlsl", {
            { "VSBackdrop", true,  (void**)&vsBackdrop_ },
            { "PSBackdrop", false, (void**)&psBackdrop_ },
            { "VSSphere",   true,  (void**)&vsSphere_   },
            { "PSSphere",   false, (void**)&psSphere_   },
            { "VSCloth",    true,  (void**)&vsCloth_    },
            { "PSCloth",    false, (void**)&psCloth_    },
        });

        ApplyPreset(0, true);
    }

    void Shutdown() override
    {
        csShaders_.Join();
        toneShader_.Join();
        gfxShaders_.Join();

        Demos::SafeRelease(csIntegrate_);
        Demos::SafeRelease(csSolvePass_);
        Demos::SafeRelease(csClearBallImp_);
        Demos::SafeRelease(csSolveColliders_);
        Demos::SafeRelease(csUpdateBall_);
        Demos::SafeRelease(csComputeNormals_);
        Demos::SafeRelease(csPick_);
        Demos::SafeRelease(csCut_);
        Demos::SafeRelease(csTone_);

        Demos::SafeRelease(vsBackdrop_);
        Demos::SafeRelease(psBackdrop_);
        Demos::SafeRelease(vsSphere_);
        Demos::SafeRelease(psSphere_);
        Demos::SafeRelease(vsCloth_);
        Demos::SafeRelease(psCloth_);

        Demos::SafeRelease(rsNoCull_);
        Demos::SafeRelease(rsBackCull_);
        Demos::SafeRelease(dsOff_);
        Demos::SafeRelease(dsOn_);

        for (int p = 0; p < 12; ++p) Demos::SafeRelease(passCB_[p]);
        simCB_.Release();
        timer_.Release();

        verts_.Release();
        visVerts_.Release();
        ballBuf_.Release();
        ballImpBuf_.Release();
        grabBuf_.Release();
        Demos::SafeRelease(stagingVerts_);
        Demos::SafeRelease(stagingBall_);

        ReleaseRenderTargets();
    }

    bool Ready() const override
    {
        return !gpuFailed_ && csShaders_.Ready() && toneShader_.Ready() && gfxShaders_.Ready();
    }

    const char* Status() const override
    {
        if (gpuFailed_) return "Cloth & Soft Body: D3D11 resource creation failed";
        if (csShaders_.Failed() || toneShader_.Failed() || gfxShaders_.Failed()) {
            errStr_ = "Cloth & Soft Body: shader compile failed - "
                    + csShaders_.Error() + toneShader_.Error() + gfxShaders_.Error();
            if (errStr_.size() > 260) errStr_.resize(260);
            return errStr_.c_str();
        }
        return "Compiling XPBD cloth shaders...";
    }

    ID3D11ShaderResourceView* Frame(const Demos::FrameArgs& a) override
    {
        if (!Ready()) return nullptr;

        const int rw = std::clamp(a.width, 64, 2560);
        const int rh = std::max(64, (int)((long long)a.height * rw / std::max(1, a.width)));
        if (rw != curW_ || rh != curH_) {
            if (!CreateRenderTargets(rw, rh)) { gpuFailed_ = true; return nullptr; }
            curW_ = rw; curH_ = rh;
        }

        if (wantEngine_ != engine_) SwitchEngine(wantEngine_);
        if (needSeed_) {
            SeedPreset(preset_);
            needSeed_ = false;
        }

        UpdateCameraVectors(a);
        HandleInput(a);

        if (a.paused && !a.refresh && hasFrame_) {
            return out_.srv;
        }

        if (!a.paused) {
            const float frameDt = std::min(a.dt, 0.033f);
            subDt_ = (1.0f / 60.0f) / (float)substeps_;
            subAcc_ += frameDt * 60.0f * (float)substeps_;
            const int nSub = std::clamp((int)subAcc_, 0, 24);
            subAcc_ = std::max(0.0f, subAcc_ - (float)nSub);
            simTime_ += (float)nSub * subDt_;
            if (nSub > 0) {
                if (engine_ == kGpu) {
                    StepGpu(nSub);
                } else {
                    StepCpu(nSub);
                }
            }
        }

        RenderFrame(a);
        hasFrame_ = true;
        return out_.srv;
    }

    void Ui(Demos::Pane pane) override
    {
        const float full = ImGui::GetContentRegionAvail().x;
        if (pane == Glass::kQuick) {
            ImGui::SetNextItemWidth(full * 0.68f);
            if (ImGui::BeginCombo("Preset", kPresets[preset_].name)) {
                for (int i = 0; i < kPresetCount; ++i) {
                    if (ImGui::Selectable(kPresets[i].name, preset_ == i)) {
                        ApplyPreset(i, true);
                    }
                    Glass::Tip(kPresets[i].tip);
                }
                ImGui::EndCombo();
            }
            Glass::Tip("Select a cloth or soft-body scenario.");

            Demos::ToolPalette("clothtool", &tool_, kToolGlyphs, kToolTips, 4, 4);
            Glass::SliderFloat("Wind", &windMag_, 0.0f, 14.0f, "%.1f m/s");
            Glass::Tip("Freestream wind speed driving aerodynamic drag and lift.");

            Glass::ToggleRow("Interactive tearing", &tearingEnabled_, true,
                             "Allow constraints stretched past the tear ratio to snap cleanly.");

            const float gap = ImGui::GetStyle().ItemSpacing.x;
            const float bw = (full - gap) * 0.5f;
            if (Glass::Button("Reset cloth", false, bw)) Reset();
            Glass::Tip("Re-seed the active preset mesh and reset tears.");
            ImGui::SameLine(0, gap);
            if (Glass::Button("Reset view", false, bw)) ResetView();
            Glass::Tip("Restore the preset's default 3D camera angle.");
        } else if (pane == Glass::kMain) {
            if (Glass::Section("PRESETS", true)) {
                const float gap = ImGui::GetStyle().ItemSpacing.x;
                const float bw = (full - gap) * 0.5f;
                for (int i = 0; i < kPresetCount; ++i) {
                    if (i % 2) ImGui::SameLine(0, gap);
                    ImGui::PushID(i);
                    const float w = (i == kPresetCount - 1 && (kPresetCount % 2)) ? full : bw;
                    if (Glass::Button(kPresets[i].name, preset_ == i, w)) {
                        ApplyPreset(i, true);
                    }
                    Glass::Tip(kPresets[i].tip);
                    ImGui::PopID();
                }
            }

            if (Glass::Section("AERODYNAMICS & SOLVER", true)) {
                Glass::SliderFloat("Wind speed", &windMag_, 0.0f, 14.0f, "%.1f m/s");
                Glass::Tip("Horizontal wind velocity magnitude.");
                Glass::SliderFloat("Wind direction", &windYawDeg_, -180.0f, 180.0f, "%.0f deg");
                Glass::Tip("Azimuth angle of the incoming wind.");
                Glass::SliderFloat("Turbulence", &windTurb_, 0.0f, 5.0f, "%.2f");
                Glass::Tip("Spatial-temporal gust curl amplitude creating natural cloth ripples.");
                Glass::SliderFloat("Gravity", &gravity_, 0.0f, 22.0f, "%.1f m/s^2");
                Glass::Tip("Downward gravitational acceleration.");
                if (Glass::More(2)) {
                    Glass::SliderInt("Substeps / frame", &substeps_, 4, 24, "%d");
                    Glass::Tip("XPBD substeps per frame. Higher keeps stretch stiffer without increasing compliance.");
                    Glass::SliderFloat("Damping", &damping_, 0.0f, 2.0f, "%.2f");
                    Glass::Tip("Velocity damping coefficient.");
                }
            }

            if (Glass::Section("FABRIC & TEARING", true)) {
                Glass::SliderFloat("Bend softness", &bendCompliance_, 0.0005f, 0.08f, "%.4f", true);
                Glass::Tip("XPBD bending compliance (lower = crisp stiff canvas, higher = supple silk).");
                Glass::SliderFloat("Stretch softness", &stretchCompliance_, 0.0f, 0.003f, "%.5f");
                Glass::Tip("XPBD structural compliance (0 = inextensible cloth, higher = elastic trampoline).");
                Glass::SliderFloat("Sphere friction", &friction_, 0.0f, 0.9f, "%.2f");
                Glass::Tip("Tangential friction between the cloth and the 3D collider sphere.");
                Glass::ToggleRow("Enable tearing", &tearingEnabled_, true,
                                 "Break structural & shear constraints when stretched beyond the tear threshold.");
                if (tearingEnabled_) {
                    Glass::SliderFloat("Tear stretch", &tearRatio_, 1.25f, 2.80f, "%.2fx");
                    Glass::Tip("Multiplier of rest length at which fabric fibers snap.");
                }
            }
        } else if (pane == Glass::kLook) {
            if (Glass::Section("FABRIC APPEARANCE", true)) {
                Glass::Segmented("look_m", &lookMode_, kLookNames, 4, full,
                                 "Switch between iridescent Silk, woven Linen, stress Strain Map, and striped Ribbon.");
                Demos::ColorRow("Primary color", colorA_, "Base warp fabric color.");
                Demos::ColorRow("Accent color", colorB_, "Gradient / stripe / sheen accent color.");
                Glass::SliderFloat("Fresnel sheen", &sheenStrength_, 0.0f, 2.0f, "%.2f");
                Glass::Tip("Grazing-angle velvet/silk rim reflectance along cloth folds.");
                if (Glass::More(3)) {
                    Glass::SliderFloat("Translucency", &translucency_, 0.0f, 1.5f, "%.2f");
                    Glass::Tip("Subsurface backlighting glow through thin fabric.");
                    Glass::SliderFloat("Fold AO", &aoStrength_, 0.0f, 1.5f, "%.2f");
                    Glass::Tip("Ambient occlusion near the ground and sphere contact.");
                    Glass::ToggleRow("Studio floor grid", &showGrid_, true,
                                     "Show subtle architectural grid lines on the studio floor.");
                }
            }
        } else if (pane == Glass::kEngine) {
            if (Glass::Section("COMPUTE ENGINE", true)) {
                DrawEngineSelector(full);
                Demos::Readout("Active", "%s", kEngineLong[engine_]);
                const int thr = ActiveThreads();
                Demos::Readout("Execution", "%s",
                               engine_ == kGpu ? "GPU Compute"
                                               : (std::to_string(thr) + (thr == 1 ? " CPU thread" : " CPU threads")).c_str());

                int prevRes = resIdx_;
                if (Glass::Segmented("mesh_res", &resIdx_, kResLabels, 3, full,
                                     "Cloth grid resolution: 64x64 (4k), 128x128 (16k), or 192x192 (37k vertices).")) {
                    if (resIdx_ != prevRes) needSeed_ = true;
                }

                const int res = ActiveRes();
                const double subMs = lastSubMs_;
                const double mcs = subMs > 0.0005 ? (double)TotalConstraints(res) / (subMs * 1e3) : 0.0;
                Demos::Readout("Substep", "%.3f ms  (%.1f M/s)", subMs, mcs);
                Glass::Tip("Average XPBD substep time and constraint evaluations solved per second.");

                if (Glass::More(1)) {
                    Glass::ToggleRow("Single thread (CPU)", &singleThread_, true,
                                     "Run CPU Scalar / AVX2 / AVX-512 on 1 thread to isolate pure SIMD lane speedup.");
                }
            }
        }
    }

    void Settings(Demos::SettingsIO& io) override
    {
        io.Int("preset", preset_);
        io.Int("engine", wantEngine_);
        io.Int("resIdx", resIdx_);
        io.Int("tool", tool_);
        io.Int("look", lookMode_);
        io.Int("substeps", substeps_);
        io.Float("windMag", windMag_);
        io.Float("windYaw", windYawDeg_);
        io.Float("windTurb", windTurb_);
        io.Float("gravity", gravity_);
        io.Float("damping", damping_);
        io.Float("stretch", stretchCompliance_);
        io.Float("bend", bendCompliance_);
        io.Float("friction", friction_);
        io.Bool("tearing", tearingEnabled_);
        io.Float("tearRatio", tearRatio_);
        io.Float("sheen", sheenStrength_);
        io.Float("ao", aoStrength_);
        io.Float("trans", translucency_);
        io.Bool("grid", showGrid_);
        io.Bool("single", singleThread_);
        io.Color("colA", colorA_);
        io.Color("colB", colorB_);
        if (io.Loading()) {
            preset_ = std::clamp(preset_, 0, kPresetCount - 1);
            wantEngine_ = std::clamp(wantEngine_, 0, 3);
            if (!avail_[wantEngine_]) wantEngine_ = kGpu;
            resIdx_ = std::clamp(resIdx_, 0, 2);
            tool_ = std::clamp(tool_, 0, 3);
            lookMode_ = std::clamp(lookMode_, 0, 3);
            substeps_ = std::clamp(substeps_, 4, 24);
            windMag_ = std::clamp(windMag_, 0.0f, 14.0f);
            windTurb_ = std::clamp(windTurb_, 0.0f, 5.0f);
            gravity_ = std::clamp(gravity_, 0.0f, 22.0f);
            damping_ = std::clamp(damping_, 0.0f, 2.0f);
            stretchCompliance_ = std::clamp(stretchCompliance_, 0.0f, 0.005f);
            bendCompliance_ = std::clamp(bendCompliance_, 0.0005f, 0.1f);
            friction_ = std::clamp(friction_, 0.0f, 0.9f);
            tearRatio_ = std::clamp(tearRatio_, 1.25f, 2.80f);
            sheenStrength_ = std::clamp(sheenStrength_, 0.0f, 2.0f);
            aoStrength_ = std::clamp(aoStrength_, 0.0f, 1.5f);
            translucency_ = std::clamp(translucency_, 0.0f, 1.5f);
            needSeed_ = true;
        }
    }

    void GetStats(Demos::Stats& s) const override
    {
        const int res = ActiveRes();
        const int verts = res * res;
        const int cons = TotalConstraints(res);
        const double subMs = lastSubMs_;
        const double mcs = subMs > 0.0005 ? (double)cons / (subMs * 1e3) : 0.0;

        char b0[48], b1[48], b2[48];
        std::snprintf(b0, sizeof b0, "%.3f", subMs);
        std::snprintf(b1, sizeof b1, "%.1f", mcs);
        std::snprintf(b2, sizeof b2, "%d", verts);

        s.cards[0] = { "SUBSTEP",     b0, "ms",  "Average XPBD compute time per substep (Integration + 12 Colored Passes + Colliders + Normals)." };
        s.cards[1] = { "CONSTRAINTS", b1, "M/s", "Million XPBD distance/shear/bending constraint solves per second." };
        s.cards[2] = { "VERTICES",    b2, "",    "Active cloth mesh vertices (64x64 / 128x128 / 192x192)." };
        s.cards[3] = { "ENGINE",      kEngineShort[engine_], "", "Active XPBD simulation backend." };
        s.history = (float)mcs;

        char cap[128];
        std::snprintf(cap, sizeof cap, "%s  \xC2\xB7  %dx%d  \xC2\xB7  %dk constraints  \xC2\xB7  %d substeps",
                      kPresets[preset_].name, res, res, cons / 1000, substeps_);
        s.capsule = cap;

        if (engine_ == kGpu) {
            s.subtitle = "Cloth & Soft Body  \xC2\xB7  D3D11 compute";
        } else {
            const int thr = ActiveThreads();
            s.subtitle = std::string("Cloth & Soft Body  \xC2\xB7  CPU ") + kEngineShort[engine_]
                       + " (" + std::to_string(thr) + (thr == 1 ? " thread)" : " threads)");
        }
    }

    void Reset() override { needSeed_ = true; }

    void Arg(const std::string& kv) override
    {
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) return;
        std::string k = kv.substr(0, eq);
        const std::string v = kv.substr(eq + 1);
        for (char& ch : k) ch = (char)std::tolower((unsigned char)ch);
        std::string lv = v;
        for (char& ch : lv) ch = (char)std::tolower((unsigned char)ch);

        if (k == "preset") {
            const int p = std::atoi(v.c_str());
            if (p >= 0 && p < kPresetCount) {
                ApplyPreset(p, true);
            } else {
                for (int i = 0; i < kPresetCount; ++i) {
                    std::string pn = kPresets[i].name;
                    for (char& ch : pn) ch = (char)std::tolower((unsigned char)ch);
                    if (pn.find(lv) != std::string::npos) { ApplyPreset(i, true); break; }
                }
            }
        } else if (k == "engine") {
            int e = -1;
            if (lv == "gpu") e = kGpu;
            else if (lv == "scalar") e = kScalar;
            else if (lv == "avx2") e = kAvx2;
            else if (lv == "avx512" || lv == "avx-512") e = kAvx512;
            if (e >= 0 && avail_[e]) wantEngine_ = e;
        } else if (k == "res") {
            const int r = std::atoi(v.c_str());
            if (r == 64 || r == 0) { resIdx_ = 0; needSeed_ = true; }
            else if (r == 128 || r == 1) { resIdx_ = 1; needSeed_ = true; }
            else if (r == 192 || r == 2) { resIdx_ = 2; needSeed_ = true; }
        } else if (k == "wind") {
            windMag_ = std::clamp((float)std::atof(v.c_str()), 0.0f, 14.0f);
        } else if (k == "threads") {
            singleThread_ = (std::atoi(v.c_str()) == 1);
        } else if (k == "tearing") {
            tearingEnabled_ = (std::atoi(v.c_str()) != 0);
        } else if (k == "look") {
            lookMode_ = std::clamp(std::atoi(v.c_str()), 0, 3);
        }
    }

private:
    static constexpr int kMaxCpuThreads = 16;

    int ActiveRes() const { return kResChoices[std::clamp(resIdx_, 0, 2)]; }
    int ActiveThreads() const
    {
        if (singleThread_ || !c_.pool) return 1;
        return std::clamp(c_.pool->Threads(), 1, kMaxCpuThreads);
    }

    static int TotalConstraints(int r)
    {
        return 2 * r * (r - 1) + 2 * (r - 1) * (r - 1) + 2 * r * (r - 2);
    }

    void AllocateCpuBuffers()
    {
        const int cap = ClothK::kMaxVerts + 64;
        px_.resize(cap, 0.0f); py_.resize(cap, 0.0f); pz_.resize(cap, 0.0f);
        ox_.resize(cap, 0.0f); oy_.resize(cap, 0.0f); oz_.resize(cap, 0.0f);
        vx_.resize(cap, 0.0f); vy_.resize(cap, 0.0f); vz_.resize(cap, 0.0f);
        nx_.resize(cap, 0.0f); ny_.resize(cap, 1.0f); nz_.resize(cap, 0.0f);
        invMass_.resize(cap, 1.0f);
        strain_.resize(cap, 0.0f);
        flags_.resize(cap, ClothK::kFlagAllConstraints);

        soa_.px = px_.data(); soa_.py = py_.data(); soa_.pz = pz_.data();
        soa_.ox = ox_.data(); soa_.oy = oy_.data(); soa_.oz = oz_.data();
        soa_.vx = vx_.data(); soa_.vy = vy_.data(); soa_.vz = vz_.data();
        soa_.nx = nx_.data(); soa_.ny = ny_.data(); soa_.nz = nz_.data();
        soa_.invMass = invMass_.data();
        soa_.strain = strain_.data();
        soa_.flags = flags_.data();

        gpuVertsScratch_.resize(ClothK::kMaxVerts);
        visVertsScratch_.resize(ClothK::kMaxVerts);
        localImp_.resize(kMaxCpuThreads);
    }

    bool CreateSimBuffers()
    {
        const GpuBall initBall = { 0, 0, 0, 0, 0, 0, 0, 0 };
        const GpuGrab initGrab = { -1, 2.5f, 0.0f, 0.0f };
        const int32_t initImp[4] = { 0, 0, 0, 0 };

        if (!verts_.Create(c_.dev, sizeof(GpuVert), ClothK::kMaxVerts)) return false;
        if (!visVerts_.Create(c_.dev, sizeof(VisVert), ClothK::kMaxVerts)) return false;
        if (!ballBuf_.Create(c_.dev, sizeof(GpuBall), 1, &initBall)) return false;
        if (!ballImpBuf_.Create(c_.dev, sizeof(int32_t) * 4, 1, initImp)) return false;
        if (!grabBuf_.Create(c_.dev, sizeof(GpuGrab), 1, &initGrab)) return false;

        D3D11_BUFFER_DESC sd = {};
        sd.ByteWidth = (UINT)(sizeof(GpuVert) * ClothK::kMaxVerts);
        sd.Usage = D3D11_USAGE_STAGING;
        sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        if (FAILED(c_.dev->CreateBuffer(&sd, nullptr, &stagingVerts_))) return false;

        sd.ByteWidth = sizeof(GpuBall);
        if (FAILED(c_.dev->CreateBuffer(&sd, nullptr, &stagingBall_))) return false;

        return true;
    }

    void ReleaseRenderTargets()
    {
        hdr_.Release();
        out_.Release();
        Demos::SafeRelease(depthDsv_);
        Demos::SafeRelease(depthTex_);
        curW_ = curH_ = 0;
    }

    bool CreateRenderTargets(int w, int h)
    {
        ReleaseRenderTargets();
        if (!hdr_.Create(c_.dev, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, true)) return false;
        if (!out_.Create(c_.dev, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, false)) return false;

        D3D11_TEXTURE2D_DESC dd = {};
        dd.Width = (UINT)w;
        dd.Height = (UINT)h;
        dd.MipLevels = 1;
        dd.ArraySize = 1;
        dd.Format = DXGI_FORMAT_D32_FLOAT;
        dd.SampleDesc.Count = 1;
        dd.Usage = D3D11_USAGE_DEFAULT;
        dd.BindFlags = D3D11_BIND_DEPTH_STENCIL;
        if (FAILED(c_.dev->CreateTexture2D(&dd, nullptr, &depthTex_)) ||
            FAILED(c_.dev->CreateDepthStencilView(depthTex_, nullptr, &depthDsv_))) {
            ReleaseRenderTargets();
            return false;
        }
        return true;
    }

    void ApplyPreset(int idx, bool resetView)
    {
        preset_ = std::clamp(idx, 0, kPresetCount - 1);
        const PresetDef& pr = kPresets[preset_];
        windMag_ = std::sqrt(pr.windX * pr.windX + pr.windZ * pr.windZ);
        windYawDeg_ = std::atan2(pr.windZ, pr.windX) * (180.0f / kPi);
        windY_ = pr.windY;
        windTurb_ = pr.windTurb;
        stretchCompliance_ = pr.stretchComp;
        bendCompliance_ = pr.bendComp;
        friction_ = pr.friction;
        groundY_ = pr.groundY;
        tearingEnabled_ = pr.tearing;
        tearRatio_ = pr.tearRatio;
        lookMode_ = pr.defaultLook;
        for (int k = 0; k < 3; ++k) {
            colorA_[k] = pr.colorA[k];
            colorB_[k] = pr.colorB[k];
        }
        if (resetView) ResetView();
        needSeed_ = true;
    }

    void ResetView()
    {
        const PresetDef& pr = kPresets[preset_];
        yawDeg_ = pr.yawDeg;
        pitchDeg_ = pr.pitchDeg;
        dist_ = pr.dist;
        target_[0] = pr.targetX;
        target_[1] = pr.targetY;
        target_[2] = pr.targetZ;
    }

    void SeedPreset(int idx)
    {
        preset_ = std::clamp(idx, 0, kPresetCount - 1);
        const PresetDef& pr = kPresets[preset_];
        const int res = ActiveRes();
        builtRes_ = res;
        simTime_ = 0.0f;

        restDx_ = pr.clothW / (float)(res - 1);
        restDy_ = pr.clothH / (float)(res - 1);
        restDiag_ = std::sqrt(restDx_ * restDx_ + restDy_ * restDy_);

        ball_ = { pr.ballX, pr.ballY, pr.ballZ, pr.ballR,
                  0.0f, 0.0f, 0.0f,
                  (pr.ballMass > 0.0f) ? (1.0f / pr.ballMass) : 0.0f };

        for (int iy = 0; iy < res; ++iy) {
            const float v = (float)iy / (float)(res - 1);
            for (int ix = 0; ix < res; ++ix) {
                const float u = (float)ix / (float)(res - 1);
                const int i = iy * res + ix;
                float x = 0, y = 0, z = 0;
                bool pin = false;

                if (preset_ == 0) {
                    // Drape on Sphere: offset slightly so the glossy 3D sphere peeks gracefully beneath silky pleats
                    x = (u - 0.5f) * pr.clothW + 0.22f;
                    z = (v - 0.5f) * pr.clothH - 0.18f;
                    y = 0.74f + 0.014f * std::sin(x * 5.0f + z * 3.0f);
                } else if (preset_ == 1 || preset_ == 4) {
                    // Wind Flag / Silk Ribbon: vertical left-edge pinned banner
                    const float x0 = (preset_ == 1) ? -1.12f : -1.38f;
                    const float yTop = (preset_ == 1) ? 1.00f : 0.76f;
                    x = x0 + u * pr.clothW;
                    y = yTop - v * pr.clothH;
                    z = 0.025f * std::sin(u * 4.5f + v * 2.0f);
                    pin = (ix == 0);
                } else if (preset_ == 2) {
                    // Tearing Curtain: top hem firmly mounted to the curtain rod
                    x = (u - 0.5f) * pr.clothW;
                    y = 1.00f - v * pr.clothH;
                    z = 0.01f * std::sin(u * 5.0f);
                    pin = (iy <= 1) || (iy <= 3 && (ix < 8 || ix >= res - 8));
                } else {
                    // Trampoline: 4 edges pinned taut at y = -0.05
                    x = (u - 0.5f) * pr.clothW;
                    z = (v - 0.5f) * pr.clothH;
                    y = -0.05f;
                    pin = (ix == 0 || ix == res - 1 || iy == 0 || iy == res - 1);
                }

                px_[i] = ox_[i] = x;
                py_[i] = oy_[i] = y;
                pz_[i] = oz_[i] = z;
                vx_[i] = vy_[i] = vz_[i] = 0.0f;
                nx_[i] = 0.0f;
                ny_[i] = (preset_ == 0 || preset_ == 3) ? 1.0f : 0.0f;
                nz_[i] = (preset_ == 0 || preset_ == 3) ? 0.0f : 1.0f;
                invMass_[i] = pin ? 0.0f : 1.0f;
                strain_[i] = 0.0f;
                const bool noTear = (preset_ == 2 && (iy < 12 || iy >= res - 3 || ix < 4 || ix >= res - 4));
                flags_[i] = ClothK::kFlagAllConstraints
                          | (pin ? ClothK::kFlagPin : 0u)
                          | (noTear ? ClothK::kFlagNoTear : 0u);
            }
        }
        subAcc_ = 0.0f;

        const ClothK::Params p = BuildCpuParams();
        ClothK::NormalsScalar(p, soa_, 0, res);

        if (engine_ == kGpu) {
            UploadCpuToGpu();
        }
    }

    void SwitchEngine(int target)
    {
        if (target == engine_) return;
        if (engine_ == kGpu && target != kGpu) {
            ReadbackGpuToCpu();
        } else if (engine_ != kGpu && target == kGpu) {
            UploadCpuToGpu();
        }
        engine_ = target;
    }

    void ReadbackGpuToCpu()
    {
        const int res = builtRes_;
        const int count = res * res;
        if (stagingVerts_ && verts_.buf && count > 0) {
            c_.ctx->CopyResource(stagingVerts_, verts_.buf);
            D3D11_MAPPED_SUBRESOURCE m = {};
            if (SUCCEEDED(c_.ctx->Map(stagingVerts_, 0, D3D11_MAP_READ, 0, &m))) {
                const GpuVert* src = (const GpuVert*)m.pData;
                for (int i = 0; i < count; ++i) {
                    const GpuVert& g = src[i];
                    px_[i] = g.px; py_[i] = g.py; pz_[i] = g.pz; invMass_[i] = g.invMass;
                    ox_[i] = g.ox; oy_[i] = g.oy; oz_[i] = g.oz; strain_[i]  = g.strain;
                    vx_[i] = g.vx; vy_[i] = g.vy; vz_[i] = g.vz;
                    nx_[i] = g.nx; ny_[i] = g.ny; nz_[i] = g.nz;
                    flags_[i] = g.flags;
                }
                c_.ctx->Unmap(stagingVerts_, 0);
            }
        }
        if (stagingBall_ && ballBuf_.buf) {
            c_.ctx->CopyResource(stagingBall_, ballBuf_.buf);
            D3D11_MAPPED_SUBRESOURCE m = {};
            if (SUCCEEDED(c_.ctx->Map(stagingBall_, 0, D3D11_MAP_READ, 0, &m))) {
                ball_ = *(const GpuBall*)m.pData;
                c_.ctx->Unmap(stagingBall_, 0);
            }
        }
    }

    void UploadCpuToGpu()
    {
        const int count = builtRes_ * builtRes_;
        if (verts_.buf && count > 0) {
            for (int i = 0; i < count; ++i) {
                GpuVert& g = gpuVertsScratch_[i];
                g.px = px_[i]; g.py = py_[i]; g.pz = pz_[i]; g.invMass = invMass_[i];
                g.ox = ox_[i]; g.oy = oy_[i]; g.oz = oz_[i]; g.strain  = strain_[i];
                g.vx = vx_[i]; g.vy = vy_[i]; g.vz = vz_[i]; g.pad0 = 0.0f;
                g.nx = nx_[i]; g.ny = ny_[i]; g.nz = nz_[i];
                g.flags = flags_[i];
            }
            D3D11_BOX box = { 0, 0, 0, (UINT)(count * sizeof(GpuVert)), 1, 1 };
            c_.ctx->UpdateSubresource(verts_.buf, 0, &box, gpuVertsScratch_.data(), 0, 0);
        }
        if (ballBuf_.buf) {
            c_.ctx->UpdateSubresource(ballBuf_.buf, 0, nullptr, &ball_, 0, 0);
        }
    }

    void UpdateCameraVectors(const Demos::FrameArgs& a)
    {
        safeCx_ = 0.5f;
        safeCy_ = 0.5f;
        if (a.width > 0 && a.height > 0 && a.safe.x1 > a.safe.x0 && a.safe.y1 > a.safe.y0) {
            safeCx_ = 0.5f * (a.safe.x0 + a.safe.x1) / (float)a.width;
            safeCy_ = 0.5f * (a.safe.y0 + a.safe.y1) / (float)a.height;
        }
        aspect_ = (float)a.width / std::max(1.0f, (float)a.height);
        tanHalfFov_ = std::tan(22.0f * (kPi / 180.0f));

        const float yaw = yawDeg_ * (kPi / 180.0f);
        const float pitch = std::clamp(pitchDeg_, -78.0f, 78.0f) * (kPi / 180.0f);
        const float cp = std::cos(pitch), sp = std::sin(pitch);
        const float cy = std::cos(yaw), sy = std::sin(yaw);

        camPos_[0] = target_[0] + dist_ * cp * sy;
        camPos_[1] = target_[1] + dist_ * sp;
        camPos_[2] = target_[2] + dist_ * cp * cy;

        auto norm3 = [](float v[3]) {
            const float l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            if (l > 1e-6f) { v[0] /= l; v[1] /= l; v[2] /= l; }
        };
        camForward_[0] = target_[0] - camPos_[0];
        camForward_[1] = target_[1] - camPos_[1];
        camForward_[2] = target_[2] - camPos_[2];
        norm3(camForward_);

        camRight_[0] = -camForward_[2];
        camRight_[1] = 0.0f;
        camRight_[2] = camForward_[0];
        if (camRight_[0] * camRight_[0] + camRight_[2] * camRight_[2] < 1e-6f) {
            camRight_[0] = 1.0f; camRight_[1] = 0.0f; camRight_[2] = 0.0f;
        }
        norm3(camRight_);

        camUp_[0] = camRight_[1] * camForward_[2] - camRight_[2] * camForward_[1];
        camUp_[1] = camRight_[2] * camForward_[0] - camRight_[0] * camForward_[2];
        camUp_[2] = camRight_[0] * camForward_[1] - camRight_[1] * camForward_[0];
        norm3(camUp_);
    }

    void ComputeRay(float u, float v, float outDir[3]) const
    {
        const float ndcX = (u - safeCx_) * 2.0f;
        const float ndcY = (safeCy_ - v) * 2.0f;
        outDir[0] = camForward_[0] + camRight_[0] * (ndcX * tanHalfFov_ * aspect_) + camUp_[0] * (ndcY * tanHalfFov_);
        outDir[1] = camForward_[1] + camRight_[1] * (ndcX * tanHalfFov_ * aspect_) + camUp_[1] * (ndcY * tanHalfFov_);
        outDir[2] = camForward_[2] + camRight_[2] * (ndcX * tanHalfFov_ * aspect_) + camUp_[2] * (ndcY * tanHalfFov_);
        const float l = std::sqrt(outDir[0] * outDir[0] + outDir[1] * outDir[1] + outDir[2] * outDir[2]);
        if (l > 1e-6f) { outDir[0] /= l; outDir[1] /= l; outDir[2] /= l; }
    }

    void HandleInput(const Demos::FrameArgs& a)
    {
        toolActive_ = false;
        gustActive_ = false;

        if (!a.input.hover) return;

        if (a.input.wheel != 0.0f) {
            dist_ = std::clamp(dist_ * std::pow(0.90f, a.input.wheel), 1.4f, 6.5f);
        }

        // Right-drag or Alt+Left-drag orbits the 3D camera
        if (a.input.down[1] || a.input.down[2] || (a.input.down[0] && a.input.alt)) {
            yawDeg_   -= a.input.du * 240.0f;
            pitchDeg_  = std::clamp(pitchDeg_ + a.input.dv * 170.0f, -78.0f, 78.0f);
            return;
        }

        ComputeRay(a.input.u, a.input.v, rayDir_);
        ComputeRay(a.input.u - a.input.du, a.input.v - a.input.dv, prevRayDir_);

        if (!a.input.down[0]) {
            cpuGrabIdx_ = -1;
            return;
        }

        if (tool_ == kToolPull) {
            toolActive_ = true;
            if (a.input.pressed[0]) {
                if (engine_ == kGpu) {
                    const SimCB cb = BuildSimCB();
                    cbUpdate(cb);
                    Demos::Dispatch(c_.ctx, csPick_,
                                    { {}, { verts_.uav, nullptr, nullptr, grabBuf_.uav }, { simCB_.buf } },
                                    1, 1, 1, 1, 1, 1);
                } else {
                    PickCpu();
                }
            }
        } else if (tool_ == kToolCut) {
            toolActive_ = true;
            if (engine_ == kGpu) {
                const SimCB cb = BuildSimCB();
                cbUpdate(cb);
                Demos::Dispatch(c_.ctx, csCut_,
                                { {}, { verts_.uav }, { simCB_.buf } },
                                (UINT)builtRes_, (UINT)builtRes_, 1, 8, 8, 1);
            } else {
                CutCpu();
            }
        } else if (tool_ == kToolWind) {
            gustActive_ = true;
            const float invDt = 1.0f / std::max(a.dt, 0.008f);
            const float vx = std::clamp(a.input.du * invDt * 22.0f, -18.0f, 18.0f);
            const float vy = std::clamp(-a.input.dv * invDt * 22.0f, -18.0f, 18.0f);
            gustVec_[0] = camRight_[0] * vx + camUp_[0] * vy + camForward_[0] * 10.0f;
            gustVec_[1] = camRight_[1] * vx + camUp_[1] * vy + camForward_[1] * 10.0f;
            gustVec_[2] = camRight_[2] * vx + camUp_[2] * vy + camForward_[2] * 10.0f;
            const float t = dist_;
            gustOrigin_[0] = camPos_[0] + rayDir_[0] * t;
            gustOrigin_[1] = camPos_[1] + rayDir_[1] * t;
            gustOrigin_[2] = camPos_[2] + rayDir_[2] * t;
        } else if (tool_ == kToolBall) {
            if (engine_ == kGpu && a.input.pressed[0] && stagingBall_ && ballBuf_.buf) {
                c_.ctx->CopyResource(stagingBall_, ballBuf_.buf);
                D3D11_MAPPED_SUBRESOURCE m = {};
                if (SUCCEEDED(c_.ctx->Map(stagingBall_, 0, D3D11_MAP_READ, 0, &m))) {
                    ball_ = *(const GpuBall*)m.pData;
                    c_.ctx->Unmap(stagingBall_, 0);
                }
            }
            if (ball_.r <= 0.001f) {
                ball_.r = 0.35f;
                ball_.x = target_[0]; ball_.y = 0.25f; ball_.z = target_[2];
                ball_.vx = ball_.vy = ball_.vz = 0.0f;
            }
            const float rel[3] = { ball_.x - camPos_[0], ball_.y - camPos_[1], ball_.z - camPos_[2] };
            const float depth = std::max(0.5f, rel[0] * camForward_[0] + rel[1] * camForward_[1] + rel[2] * camForward_[2]);
            const float scale = 2.0f * depth * tanHalfFov_;
            const float dx = a.input.du * scale * aspect_;
            const float dy = -a.input.dv * scale;
            ball_.x += camRight_[0] * dx + camUp_[0] * dy;
            ball_.y = std::max(groundY_ + ball_.r, ball_.y + camRight_[1] * dx + camUp_[1] * dy);
            ball_.z += camRight_[2] * dx + camUp_[2] * dy;
            const float invDt = 1.0f / std::max(a.dt, 0.008f);
            ball_.vx = (camRight_[0] * dx + camUp_[0] * dy) * invDt * 0.4f;
            ball_.vy = (camRight_[1] * dx + camUp_[1] * dy) * invDt * 0.4f;
            ball_.vz = (camRight_[2] * dx + camUp_[2] * dy) * invDt * 0.4f;
            if (engine_ == kGpu && ballBuf_.buf) {
                c_.ctx->UpdateSubresource(ballBuf_.buf, 0, nullptr, &ball_, 0, 0);
            }
        }
    }

    void PickCpu()
    {
        const int count = builtRes_ * builtRes_;
        float bestD = 0.35f;
        int bestI = -1;
        float bestDepth = 2.5f;
        for (int i = 0; i < count; ++i) {
            const float ox = px_[i] - camPos_[0];
            const float oy = py_[i] - camPos_[1];
            const float oz = pz_[i] - camPos_[2];
            const float t = ox * rayDir_[0] + oy * rayDir_[1] + oz * rayDir_[2];
            if (t > 0.1f) {
                const float dx = px_[i] - (camPos_[0] + rayDir_[0] * t);
                const float dy = py_[i] - (camPos_[1] + rayDir_[1] * t);
                const float dz = pz_[i] - (camPos_[2] + rayDir_[2] * t);
                const float d = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (d < bestD) {
                    bestD = d;
                    bestI = i;
                    bestDepth = std::max(0.3f, t);
                }
            }
        }
        cpuGrabIdx_ = bestI;
        cpuGrabDepth_ = bestDepth;
    }

    void CutCpu()
    {
        const int count = builtRes_ * builtRes_;
        const float cutR = brushRadius_ * 0.28f;
        float midDir[3] = {
            rayDir_[0] + prevRayDir_[0],
            rayDir_[1] + prevRayDir_[1],
            rayDir_[2] + prevRayDir_[2]
        };
        const float ml = std::sqrt(midDir[0] * midDir[0] + midDir[1] * midDir[1] + midDir[2] * midDir[2]);
        if (ml > 1e-6f) { midDir[0] /= ml; midDir[1] /= ml; midDir[2] /= ml; }

        auto distRay = [&](float x, float y, float z, const float rd[3]) -> float {
            const float opX = x - camPos_[0], opY = y - camPos_[1], opZ = z - camPos_[2];
            const float t = std::max(0.05f, opX * rd[0] + opY * rd[1] + opZ * rd[2]);
            const float dx = x - (camPos_[0] + rd[0] * t);
            const float dy = y - (camPos_[1] + rd[1] * t);
            const float dz = z - (camPos_[2] + rd[2] * t);
            return std::sqrt(dx * dx + dy * dy + dz * dz);
        };

        for (int i = 0; i < count; ++i) {
            const float d0 = distRay(px_[i], py_[i], pz_[i], rayDir_);
            const float d1 = distRay(px_[i], py_[i], pz_[i], prevRayDir_);
            const float dm = distRay(px_[i], py_[i], pz_[i], midDir);
            if (std::min(d0, std::min(d1, dm)) < cutR) {
                flags_[i] &= ~63u;
            }
        }
    }

    SimCB BuildSimCB() const
    {
        SimCB cb = {};
        const float yawR = windYawDeg_ * (kPi / 180.0f);
        const float dt2 = std::max(subDt_ * subDt_, 1e-8f);
        const float resScale = 128.0f / (float)builtRes_;

        cb.res = (uint32_t)builtRes_;
        cb.count = (uint32_t)(builtRes_ * builtRes_);
        cb.dt = subDt_;
        cb.time = simTime_;

        cb.restDx = restDx_;
        cb.restDy = restDy_;
        cb.restDiag = restDiag_;
        cb.gravity = gravity_;

        cb.damping = damping_;
        cb.windX = windMag_ * std::cos(yawR);
        cb.windY = windY_;
        cb.windZ = windMag_ * std::sin(yawR);

        cb.windTurb = windTurb_;
        cb.dragCoeff = 0.55f;
        cb.liftCoeff = 1.45f;
        cb.stretchAlpha = stretchCompliance_ / dt2;

        cb.shearAlpha = (stretchCompliance_ * 1.25f) / dt2;
        cb.bendAlpha = (bendCompliance_ * resScale) / dt2;
        cb.tearRatio = tearRatio_;
        cb.tearingEnabled = (tearingEnabled_ && (preset_ != 2 || simTime_ > 0.35f)) ? 1u : 0u;

        cb.friction = friction_;
        cb.groundY = groundY_;
        cb.groundFriction = 0.45f;
        cb.clothThickness = 0.022f;

        cb.vertMassScale = resScale * resScale;
        cb.maxSpeed = 24.0f;
        cb.useVisBuf = (engine_ == kGpu) ? 0u : 1u;
        cb.lookMode = (uint32_t)lookMode_;

        cb.colorA[0] = colorA_[0]; cb.colorA[1] = colorA_[1]; cb.colorA[2] = colorA_[2]; cb.colorA[3] = 1.0f;
        cb.colorB[0] = colorB_[0]; cb.colorB[1] = colorB_[1]; cb.colorB[2] = colorB_[2]; cb.colorB[3] = 1.0f;

        cb.sheenStrength = sheenStrength_;
        cb.aoStrength = aoStrength_;
        cb.translucency = translucency_;
        cb.showGrid = showGrid_ ? 1.0f : 0.0f;

        cb.preset = (uint32_t)preset_;
        cb.resW = (uint32_t)curW_;
        cb.resH = (uint32_t)curH_;
        cb.safeCx = safeCx_;

        cb.safeCy = safeCy_;
        cb.tanHalfFov = tanHalfFov_;
        cb.aspect = aspect_;

        for (int i = 0; i < 3; ++i) {
            cb.camPos[i]     = camPos_[i];
            cb.camRight[i]   = camRight_[i];
            cb.camUp[i]      = camUp_[i];
            cb.camForward[i] = camForward_[i];
            cb.rayOrigin[i]  = camPos_[i];
            cb.rayDir[i]     = rayDir_[i];
            cb.prevRayDir[i] = prevRayDir_[i];
        }

        cb.toolMode = (uint32_t)tool_;
        cb.toolActive = toolActive_ ? 1u : 0u;
        cb.brushRadius = brushRadius_;
        cb.pullStrength = 52.0f;

        cb.gustX = gustVec_[0]; cb.gustY = gustVec_[1]; cb.gustZ = gustVec_[2];
        cb.gustActive = gustActive_ ? 1.0f : 0.0f;
        cb.gustOX = gustOrigin_[0]; cb.gustOY = gustOrigin_[1]; cb.gustOZ = gustOrigin_[2];
        cb.gustRadius = 0.55f;
        return cb;
    }

    void cbUpdate(const SimCB& cb) { simCB_.Update(c_.ctx, cb); }

    ClothK::Params BuildCpuParams() const
    {
        const float yawR = windYawDeg_ * (kPi / 180.0f);
        const float dt2 = std::max(subDt_ * subDt_, 1e-8f);
        const float resScale = 128.0f / (float)builtRes_;

        ClothK::Params p = {};
        p.res = builtRes_;
        p.count = builtRes_ * builtRes_;
        p.dt = subDt_;
        p.time = simTime_;

        p.restDx = restDx_;
        p.restDy = restDy_;
        p.restDiag = restDiag_;
        p.gravity = gravity_;

        p.damping = damping_;
        p.windX = windMag_ * std::cos(yawR);
        p.windY = windY_;
        p.windZ = windMag_ * std::sin(yawR);

        p.windTurb = windTurb_;
        p.dragCoeff = 0.55f;
        p.liftCoeff = 1.45f;
        p.stretchAlpha = stretchCompliance_ / dt2;

        p.shearAlpha = (stretchCompliance_ * 1.25f) / dt2;
        p.bendAlpha = (bendCompliance_ * resScale) / dt2;
        p.tearRatio = tearRatio_;
        p.tearingEnabled = (tearingEnabled_ && (preset_ != 2 || simTime_ > 0.35f)) ? 1 : 0;

        p.friction = friction_;
        p.groundY = groundY_;
        p.groundFriction = 0.45f;
        p.clothThickness = 0.022f;

        p.ballX = ball_.x; p.ballY = ball_.y; p.ballZ = ball_.z; p.ballR = ball_.r;
        p.ballVx = ball_.vx; p.ballVy = ball_.vy; p.ballVz = ball_.vz; p.ballInvMass = ball_.invMass;

        if (tool_ == kToolPull && toolActive_ && cpuGrabIdx_ >= 0) {
            p.pullActive = 1;
            p.pullX = camPos_[0] + rayDir_[0] * cpuGrabDepth_;
            p.pullY = camPos_[1] + rayDir_[1] * cpuGrabDepth_;
            p.pullZ = camPos_[2] + rayDir_[2] * cpuGrabDepth_;
        }
        p.pullRadius = brushRadius_;
        p.pullStrength = 52.0f;

        p.gustActive = gustActive_ ? 1.0f : 0.0f;
        p.gustX = gustVec_[0]; p.gustY = gustVec_[1]; p.gustZ = gustVec_[2];
        p.gustOriginX = gustOrigin_[0]; p.gustOriginY = gustOrigin_[1]; p.gustOriginZ = gustOrigin_[2];
        p.gustRadius = 0.55f;
        p.vertMassScale = resScale * resScale;
        p.maxSpeed = 24.0f;
        return p;
    }

    void StepGpu(int nSub)
    {
        const UINT r = (UINT)builtRes_;
        const SimCB cb = BuildSimCB();
        cbUpdate(cb);

        timer_.Begin(c_.ctx);
        for (int s = 0; s < nSub; ++s) {
            Demos::Dispatch(c_.ctx, csIntegrate_, { {}, { verts_.uav, nullptr, nullptr, grabBuf_.uav }, { simCB_.buf } },
                            r, r, 1, 8, 8, 1);

            for (int p = 0; p < 12; ++p) {
                const int kind = p >> 1;
                const UINT nx = (kind == 0 || kind == 4) ? (r / 2u) : r;
                const UINT ny = (kind == 1 || kind == 2 || kind == 3 || kind == 5) ? (r / 2u) : r;
                Demos::Dispatch(c_.ctx, csSolvePass_, { {}, { verts_.uav }, { simCB_.buf, passCB_[p] } },
                                nx, ny, 1, 8, 8, 1);
            }

            if (ball_.invMass > 0.0f && ball_.r > 0.001f) {
                Demos::Dispatch(c_.ctx, csClearBallImp_, { {}, { nullptr, nullptr, ballImpBuf_.uav }, { simCB_.buf } },
                                1, 1, 1, 1, 1, 1);
            }
            Demos::Dispatch(c_.ctx, csSolveColliders_,
                            { {}, { verts_.uav, ballBuf_.uav, ballImpBuf_.uav }, { simCB_.buf } },
                            r, r, 1, 8, 8, 1);
            if ((preset_ == 2 || ball_.invMass > 0.0f) && ball_.r > 0.001f) {
                Demos::Dispatch(c_.ctx, csUpdateBall_,
                                { {}, { nullptr, ballBuf_.uav, ballImpBuf_.uav }, { simCB_.buf } },
                                1, 1, 1, 1, 1, 1);
            }
            Demos::Dispatch(c_.ctx, csComputeNormals_, { {}, { verts_.uav }, { simCB_.buf } },
                            r, r, 1, 8, 8, 1);
        }
        timer_.End(c_.ctx);

        const double ms = timer_.Ms();
        if (ms > 0.0 && nSub > 0) {
            const double sub = ms / (double)nSub;
            lastSubMs_ = lastSubMs_ > 0.0 ? (lastSubMs_ * 0.70 + sub * 0.30) : sub;
        }
    }

    void UpdateBallCpu(ClothK::Params& p, const ClothK::BallImpulse& totalImp)
    {
        if (preset_ == 2 && ball_.r > 0.001f) {
            const float ang = 0.56f * std::cos(simTime_ * 1.95f);
            const float targetZ = -0.62f * std::cos(simTime_ * 1.95f);
            const float targetY = 0.15f + 0.18f * (1.0f - std::cos(ang));
            ball_.vx = 0.0f;
            ball_.vy = (targetY - ball_.y) / std::max(subDt_, 1e-5f);
            ball_.vz = (targetZ - ball_.z) / std::max(subDt_, 1e-5f);
            ball_.y = targetY;
            ball_.z = targetZ;
        } else if (ball_.invMass > 0.0f && ball_.r > 0.001f) {
            ball_.vy -= gravity_ * subDt_;
            ball_.vx += totalImp.ix * (ball_.invMass * 0.85f);
            ball_.vy += totalImp.iy * (ball_.invMass * 0.85f);
            ball_.vz += totalImp.iz * (ball_.invMass * 0.85f);
            const float damp = std::max(0.0f, 1.0f - 0.08f * subDt_);
            ball_.vx *= damp; ball_.vy *= damp; ball_.vz *= damp;
            ball_.x += ball_.vx * subDt_;
            ball_.y += ball_.vy * subDt_;
            ball_.z += ball_.vz * subDt_;
            const float minY = groundY_ + ball_.r;
            if (ball_.y < minY) {
                ball_.y = minY;
                if (ball_.vy < 0.0f) ball_.vy = -ball_.vy * 0.65f;
            }
        }
        p.ballX = ball_.x; p.ballY = ball_.y; p.ballZ = ball_.z;
        p.ballVx = ball_.vx; p.ballVy = ball_.vy; p.ballVz = ball_.vz;
    }

    void StepCpu(int nSub)
    {
        ClothK::Params p = BuildCpuParams();
        const int res = builtRes_;
        const int nThreads = ActiveThreads();

        const bool use512 = (engine_ == kAvx512 && avail_[kAvx512]);
        const bool use2   = (engine_ == kAvx2 && avail_[kAvx2]);

        const ClothK::IntegrateFn fnInteg = use512 ? &ClothK::IntegrateAvx512 : (use2 ? &ClothK::IntegrateAvx2 : &ClothK::IntegrateScalar);
        const ClothK::SolveRowFn  fnH     = use512 ? &ClothK::SolveHAvx512    : (use2 ? &ClothK::SolveHAvx2    : &ClothK::SolveHScalar);
        const ClothK::SolveRowFn  fnBH    = use512 ? &ClothK::SolveBHAvx512   : (use2 ? &ClothK::SolveBHAvx2   : &ClothK::SolveBHScalar);
        const ClothK::SolvePairFn fnV     = use512 ? &ClothK::SolveVAvx512    : (use2 ? &ClothK::SolveVAvx2    : &ClothK::SolveVScalar);
        const ClothK::SolvePairFn fnD     = use512 ? &ClothK::SolveDAvx512    : (use2 ? &ClothK::SolveDAvx2    : &ClothK::SolveDScalar);
        const ClothK::SolvePairFn fnA     = use512 ? &ClothK::SolveAAvx512    : (use2 ? &ClothK::SolveAAvx2    : &ClothK::SolveAScalar);
        const ClothK::SolvePairFn fnBV    = use512 ? &ClothK::SolveBVAvx512   : (use2 ? &ClothK::SolveBVAvx2   : &ClothK::SolveBVScalar);
        const ClothK::CollideFn   fnCol   = use512 ? &ClothK::CollideAvx512   : (use2 ? &ClothK::CollideAvx2   : &ClothK::CollideScalar);
        const ClothK::NormalsFn   fnNrm   = use512 ? &ClothK::NormalsAvx512   : (use2 ? &ClothK::NormalsAvx2   : &ClothK::NormalsScalar);

        auto runSubstepWorker = [&](int tile, int tot) {
            const int iy0 = (res * tile) / tot;
            const int iy1 = (res * (tile + 1)) / tot;
            const int k0E = ((res / 2) * tile) / tot;
            const int k1E = ((res / 2) * (tile + 1)) / tot;
            const int k0O = (((res - 2) / 2) * tile) / tot;
            const int k1O = (((res - 2) / 2) * (tile + 1)) / tot;
            const int g0E = ((res / 4) * tile) / tot;
            const int g1E = ((res / 4) * (tile + 1)) / tot;
            const int g0O = (((res / 4) - 1) * tile) / tot;
            const int g1O = (((res / 4) - 1) * (tile + 1)) / tot;

            for (int s = 0; s < nSub; ++s) {
                fnInteg(p, soa_, iy0, iy1);
                barrier_.Wait(tot);

                fnH(p, soa_, 0, iy0, iy1);
                barrier_.Wait(tot);
                fnH(p, soa_, 1, iy0, iy1);
                barrier_.Wait(tot);

                fnV(p, soa_, 0, k0E, k1E);
                barrier_.Wait(tot);
                fnV(p, soa_, 1, k0O, k1O);
                barrier_.Wait(tot);

                fnD(p, soa_, 0, k0E, k1E);
                barrier_.Wait(tot);
                fnD(p, soa_, 1, k0O, k1O);
                barrier_.Wait(tot);

                fnA(p, soa_, 0, k0E, k1E);
                barrier_.Wait(tot);
                fnA(p, soa_, 1, k0O, k1O);
                barrier_.Wait(tot);

                fnBH(p, soa_, 0, iy0, iy1);
                barrier_.Wait(tot);
                fnBH(p, soa_, 1, iy0, iy1);
                barrier_.Wait(tot);

                fnBV(p, soa_, 0, g0E, g1E);
                barrier_.Wait(tot);
                fnBV(p, soa_, 1, g0O, g1O);
                barrier_.Wait(tot);

                fnCol(p, soa_, iy0, iy1, localImp_[tile].imp);
                barrier_.Wait(tot);

                if (tile == 0) {
                    ClothK::BallImpulse totalImp = {};
                    for (int t = 0; t < tot; ++t) {
                        totalImp.ix += localImp_[t].imp.ix;
                        totalImp.iy += localImp_[t].imp.iy;
                        totalImp.iz += localImp_[t].imp.iz;
                    }
                    UpdateBallCpu(p, totalImp);
                }
                barrier_.Wait(tot);

                fnNrm(p, soa_, iy0, iy1);
                barrier_.Wait(tot);
            }
        };

        const double t0 = NowMs();
        if (nThreads > 1 && c_.pool) {
            barrier_.Reset();
            c_.pool->Start(nThreads, [&](int tile, int) { runSubstepWorker(tile, nThreads); });
            c_.pool->Wait();
        } else {
            runSubstepWorker(0, 1);
        }
        const double dtMs = NowMs() - t0;
        if (nSub > 0) {
            const double sub = dtMs / (double)nSub;
            lastSubMs_ = lastSubMs_ > 0.0 ? (lastSubMs_ * 0.65 + sub * 0.35) : sub;
        }
    }

    void RenderFrame(const Demos::FrameArgs&)
    {
        const int res = builtRes_;
        const int count = res * res;

        if (engine_ != kGpu && count > 0) {
            for (int i = 0; i < count; ++i) {
                VisVert& v = visVertsScratch_[i];
                v.px = px_[i]; v.py = py_[i]; v.pz = pz_[i]; v.strain = strain_[i];
                v.nx = nx_[i]; v.ny = ny_[i]; v.nz = nz_[i]; v.flags = flags_[i];
            }
            D3D11_BOX box = { 0, 0, 0, (UINT)(count * sizeof(VisVert)), 1, 1 };
            c_.ctx->UpdateSubresource(visVerts_.buf, 0, &box, visVertsScratch_.data(), 0, 0);
            c_.ctx->UpdateSubresource(ballBuf_.buf, 0, nullptr, &ball_, 0, 0);
        }

        const SimCB cb = BuildSimCB();
        cbUpdate(cb);

        ID3D11DeviceContext* ctx = c_.ctx;
        ID3D11RenderTargetView* oldRtv = nullptr;
        ID3D11DepthStencilView* oldDsv = nullptr;
        ctx->OMGetRenderTargets(1, &oldRtv, &oldDsv);
        UINT nvp = 1;
        D3D11_VIEWPORT oldVp = {};
        ctx->RSGetViewports(&nvp, &oldVp);
        ID3D11RasterizerState* oldRs = nullptr;
        ctx->RSGetState(&oldRs);
        ID3D11DepthStencilState* oldDs = nullptr;
        UINT oldRef = 0;
        ctx->OMGetDepthStencilState(&oldDs, &oldRef);
        ID3D11BlendState* oldBs = nullptr;
        float oldBf[4] = {};
        UINT oldSm = 0;
        ctx->OMGetBlendState(&oldBs, oldBf, &oldSm);
        ID3D11InputLayout* oldIl = nullptr;
        ctx->IAGetInputLayout(&oldIl);
        D3D11_PRIMITIVE_TOPOLOGY oldTopo = D3D11_PRIMITIVE_TOPOLOGY_UNDEFINED;
        ctx->IAGetPrimitiveTopology(&oldTopo);
        ID3D11VertexShader* oldVs = nullptr;
        ID3D11PixelShader* oldPs = nullptr;
        ctx->VSGetShader(&oldVs, nullptr, nullptr);
        ctx->PSGetShader(&oldPs, nullptr, nullptr);

        const float clearCol[4] = { 0.015f, 0.017f, 0.030f, 1.0f };
        ctx->ClearRenderTargetView(hdr_.rtv, clearCol);
        ctx->ClearDepthStencilView(depthDsv_, D3D11_CLEAR_DEPTH, 1.0f, 0);

        D3D11_VIEWPORT vp = { 0.0f, 0.0f, (float)curW_, (float)curH_, 0.0f, 1.0f };
        ctx->RSSetViewports(1, &vp);
        ctx->OMSetRenderTargets(1, &hdr_.rtv, depthDsv_);
        ctx->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
        ctx->IASetInputLayout(nullptr);
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

        ID3D11ShaderResourceView* srvs[3] = { verts_.srv, visVerts_.srv, ballBuf_.srv };
        ctx->VSSetConstantBuffers(0, 1, &simCB_.buf);
        ctx->PSSetConstantBuffers(0, 1, &simCB_.buf);
        ctx->VSSetShaderResources(0, 3, srvs);
        ctx->PSSetShaderResources(0, 3, srvs);

        // Pass 1: Studio Backdrop & Ground Plane
        ctx->RSSetState(rsNoCull_);
        ctx->OMSetDepthStencilState(dsOff_, 0);
        ctx->VSSetShader(vsBackdrop_, nullptr, 0);
        ctx->PSSetShader(psBackdrop_, nullptr, 0);
        ctx->Draw(3, 0);

        // Pass 2: 3D Collider Sphere + Studio Props
        ctx->RSSetState(rsBackCull_);
        ctx->OMSetDepthStencilState(dsOn_, 0);
        ctx->VSSetShader(vsSphere_, nullptr, 0);
        ctx->PSSetShader(psSphere_, nullptr, 0);
        ctx->Draw((1280u + 128u) * 3u, 0);

        // Pass 3: Double-Sided 3D Cloth Mesh
        ctx->RSSetState(rsNoCull_);
        ctx->OMSetDepthStencilState(dsOn_, 0);
        ctx->VSSetShader(vsCloth_, nullptr, 0);
        ctx->PSSetShader(psCloth_, nullptr, 0);
        const UINT numTris = (UINT)(res - 1) * (UINT)(res - 1) * 2u;
        ctx->Draw(numTris * 3u, 0);

        // Unbind SRVs and restore pipeline state before compute tonemapping
        ID3D11ShaderResourceView* nullSrvs[3] = {};
        ctx->VSSetShaderResources(0, 3, nullSrvs);
        ctx->PSSetShaderResources(0, 3, nullSrvs);
        ctx->OMSetRenderTargets(1, &oldRtv, oldDsv);
        ctx->RSSetViewports(1, &oldVp);
        ctx->RSSetState(oldRs);
        ctx->OMSetDepthStencilState(oldDs, oldRef);
        ctx->OMSetBlendState(oldBs, oldBf, oldSm);
        ctx->IASetInputLayout(oldIl);
        ctx->IASetPrimitiveTopology(oldTopo);
        ctx->VSSetShader(oldVs, nullptr, 0);
        ctx->PSSetShader(oldPs, nullptr, 0);

        Demos::SafeRelease(oldRtv);
        Demos::SafeRelease(oldDsv);
        Demos::SafeRelease(oldRs);
        Demos::SafeRelease(oldDs);
        Demos::SafeRelease(oldBs);
        Demos::SafeRelease(oldIl);
        Demos::SafeRelease(oldVs);
        Demos::SafeRelease(oldPs);

        // Pass 4: ACES Tonemapping -> out_
        Demos::Dispatch(ctx, csTone_, { { hdr_.srv }, { out_.uav }, { simCB_.buf } },
                        (UINT)curW_, (UINT)curH_, 1, 8, 8, 1);
    }

    void DrawEngineSelector(float fullWidth)
    {
        const float gap = ImGui::GetStyle().ItemSpacing.x;
        const float bw = (fullWidth - gap * 3.0f) * 0.25f;
        const char* tips[4] = {
            "D3D11 Compute: GPU graph-colored Gauss-Seidel XPBD + 3D fabric rasterization.",
            avail_[kAvx512] ? "CPU AVX-512F: 16 vertices/constraints per ZMM register with __mmask16 masking."
                            : "CPU AVX-512F: unavailable on this CPU / OS.",
            avail_[kAvx2]   ? "CPU AVX2 + FMA: 8 vertices/constraints per YMM register with zero-gather deinterleaving."
                            : "CPU AVX2 + FMA: unavailable on this CPU / OS.",
            "CPU Scalar: 1 vertex/constraint at a time, multi-threaded across CPU cores."
        };
        for (int i = 0; i < 4; ++i) {
            if (i > 0) ImGui::SameLine(0, gap);
            ImGui::PushID(300 + i);
            ImGui::BeginDisabled(!avail_[i]);
            if (Glass::Button(kEngineShort[i], wantEngine_ == i, bw)) {
                wantEngine_ = i;
            }
            ImGui::EndDisabled();
            Glass::Tip(tips[i]);
            ImGui::PopID();
        }
    }

    Demos::Context c_;
    Demos::AsyncShaders csShaders_, toneShader_;
    AsyncGfx gfxShaders_;

    ID3D11ComputeShader *csIntegrate_ = nullptr, *csSolvePass_ = nullptr;
    ID3D11ComputeShader *csClearBallImp_ = nullptr, *csSolveColliders_ = nullptr;
    ID3D11ComputeShader *csUpdateBall_ = nullptr, *csComputeNormals_ = nullptr;
    ID3D11ComputeShader *csPick_ = nullptr, *csCut_ = nullptr, *csTone_ = nullptr;

    ID3D11VertexShader *vsBackdrop_ = nullptr, *vsSphere_ = nullptr, *vsCloth_ = nullptr;
    ID3D11PixelShader  *psBackdrop_ = nullptr, *psSphere_ = nullptr, *psCloth_ = nullptr;
    ID3D11RasterizerState *rsNoCull_ = nullptr, *rsBackCull_ = nullptr;
    ID3D11DepthStencilState *dsOff_ = nullptr, *dsOn_ = nullptr;

    Demos::Buffer verts_, visVerts_, ballBuf_, ballImpBuf_, grabBuf_;
    ID3D11Buffer *stagingVerts_ = nullptr, *stagingBall_ = nullptr;
    ID3D11Buffer *passCB_[12] = {};
    Demos::ConstBuf<SimCB> simCB_;
    Demos::Tex2D hdr_, out_;
    ID3D11Texture2D* depthTex_ = nullptr;
    ID3D11DepthStencilView* depthDsv_ = nullptr;
    Demos::GpuTimer timer_;

    // CPU SoA buffers
    std::vector<float> px_, py_, pz_, ox_, oy_, oz_, vx_, vy_, vz_, nx_, ny_, nz_, invMass_, strain_;
    std::vector<uint32_t> flags_;
    ClothK::StateSoA soa_;
    std::vector<GpuVert> gpuVertsScratch_;
    std::vector<VisVert> visVertsScratch_;
    struct alignas(64) AlignedImp { ClothK::BallImpulse imp; };
    std::vector<AlignedImp> localImp_;
    SpinBarrier barrier_;

    bool avail_[4] = { true, false, false, true };
    bool gpuFailed_ = false;
    bool hasFrame_ = false;
    bool needSeed_ = true;
    mutable std::string errStr_;

    int engine_ = kGpu;
    int wantEngine_ = kGpu;
    int preset_ = 0;
    int resIdx_ = 1; // 128x128 default
    int builtRes_ = 128;
    int tool_ = kToolPull;
    int lookMode_ = kLookSilk;
    int substeps_ = 12;
    bool singleThread_ = false;

    float simTime_ = 0.0f;
    float subDt_ = 0.0014f;
    float subAcc_ = 0.0f;
    float restDx_ = 0.017f, restDy_ = 0.017f, restDiag_ = 0.024f;
    float gravity_ = 9.8f;
    float damping_ = 0.35f;
    float windMag_ = 1.25f;
    float windYawDeg_ = 25.0f;
    float windY_ = 0.05f;
    float windTurb_ = 0.85f;
    float stretchCompliance_ = 0.00004f;
    float bendCompliance_ = 0.012f;
    float friction_ = 0.48f;
    float groundY_ = -0.70f;
    bool tearingEnabled_ = false;
    float tearRatio_ = 1.75f;

    float colorA_[3] = { 0.62f, 0.28f, 0.88f };
    float colorB_[3] = { 0.24f, 0.56f, 0.94f };
    float sheenStrength_ = 1.15f;
    float aoStrength_ = 1.0f;
    float translucency_ = 0.45f;
    bool showGrid_ = true;

    GpuBall ball_ = { 0, 0.22f, 0, 0.42f, 0, 0, 0, 0 };
    float yawDeg_ = 32.0f, pitchDeg_ = 21.0f, dist_ = 3.20f;
    float target_[3] = { 0.0f, 0.08f, 0.0f };
    float safeCx_ = 0.5f, safeCy_ = 0.5f, tanHalfFov_ = 0.4f, aspect_ = 1.77f;
    float camPos_[3] = {}, camRight_[3] = {}, camUp_[3] = {}, camForward_[3] = {};
    float rayDir_[3] = { 0, 0, -1 }, prevRayDir_[3] = { 0, 0, -1 };
    float brushRadius_ = 0.26f;
    bool toolActive_ = false;
    bool gustActive_ = false;
    float gustVec_[3] = {}, gustOrigin_[3] = {};
    int cpuGrabIdx_ = -1;
    float cpuGrabDepth_ = 2.5f;

    int curW_ = 0, curH_ = 0;
    double lastSubMs_ = 0.0;
};

} // namespace

REGISTER_DEMO(12, "cloth", ClothDemo);
