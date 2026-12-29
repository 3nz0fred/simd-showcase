// Rigid-Body & Destruction Lab: high-count XPBD rigid-body & breakable-mortar sandbox
// simulating 1,000 - 16,000 spheres and oriented boxes (OBBs) with uniform spatial-hash
// broadphase, SAT + 2-point contact clipping, Coulomb friction, and fracture bonds.
// Runs on D3D11 Compute AND three multi-threaded CPU SIMD tiers (Scalar, AVX2, AVX-512),
// plus a cleanly probed optional PhysX 5 backend slot.
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <windows.h>

#include "demo.h"
#include "demo_gpu.h"
#include "demo_ui.h"
#include "rigidbody.h"
#include "../glass_ui.h"
#include "../thread_pool.h"

namespace {

double NowMs()
{
    static LARGE_INTEGER freq = [] { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f; }();
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1000.0 / (double)freq.QuadPart;
}

const char* kEngineShort[RigidK::kEngineCount] = { "GPU", "AVX-512", "AVX2", "Scalar", "PhysX" };
const char* kEngineLong[RigidK::kEngineCount] = {
    "D3D11 Compute",
    "CPU AVX-512F (16 lanes/ZMM)",
    "CPU AVX2 + FMA (8 lanes/YMM)",
    "CPU Scalar (1 lane)",
    "NVIDIA PhysX 5 (PhysXGpu_64.dll)"
};

struct PhysXModuleInfo {
    const char* name = nullptr;
    const wchar_t* wideName = nullptr;
    HMODULE mod = nullptr;
    bool found = false;
    bool fromExeDir = false;
    std::string resolvedPath;
    std::string version;
};

struct PhysXProbeState {
    PhysXModuleInfo modules[4];
    bool hasPxCreateFoundation = false;
    bool hasPxCreateCudaContextManager = false;
    int foundCount = 0;
    std::string shortStatus;
    std::string status;
};

std::string WideToUtf8(const wchar_t* w, int len = -1)
{
    if (!w || !*w) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, len, nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string out((size_t)n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, len, out.data(), n, nullptr, nullptr);
    if (!out.empty() && out.back() == '\0') out.pop_back();
    return out;
}

std::wstring ExeDirectoryWide()
{
    std::wstring buf(MAX_PATH * 2, L'\0');
    const DWORD n = GetModuleFileNameW(nullptr, buf.data(), (DWORD)buf.size());
    if (n == 0 || n >= buf.size()) return {};
    buf.resize(n);
    const size_t slash = buf.find_last_of(L"\\/");
    return slash == std::wstring::npos ? std::wstring{} : buf.substr(0, slash);
}

std::string QueryFileVersionUtf8(const wchar_t* path)
{
    if (!path || !*path) return "no version info";
    HMODULE verMod = LoadLibraryW(L"version.dll");
    if (!verMod) return "no version info";
    using GetSizeFn = DWORD(WINAPI*)(LPCWSTR, LPDWORD);
    using GetInfoFn = BOOL(WINAPI*)(LPCWSTR, DWORD, DWORD, LPVOID);
    using VerQueryFn = BOOL(WINAPI*)(LPCVOID, LPCWSTR, LPVOID*, PUINT);
    const auto pGetSize = reinterpret_cast<GetSizeFn>(GetProcAddress(verMod, "GetFileVersionInfoSizeW"));
    const auto pGetInfo = reinterpret_cast<GetInfoFn>(GetProcAddress(verMod, "GetFileVersionInfoW"));
    const auto pQuery   = reinterpret_cast<VerQueryFn>(GetProcAddress(verMod, "VerQueryValueW"));
    std::string result = "no version info";
    if (pGetSize && pGetInfo && pQuery) {
        DWORD dummy = 0;
        const DWORD sz = pGetSize(path, &dummy);
        if (sz > 0) {
            std::vector<uint8_t> buf(sz);
            if (pGetInfo(path, 0, sz, buf.data())) {
                VS_FIXEDFILEINFO* ffi = nullptr;
                UINT ffiLen = 0;
                if (pQuery(buf.data(), L"\\", reinterpret_cast<LPVOID*>(&ffi), &ffiLen) &&
                    ffi && ffiLen >= sizeof(VS_FIXEDFILEINFO)) {
                    char ver[64];
                    std::snprintf(ver, sizeof(ver), "%u.%u.%u.%u",
                                  (unsigned)HIWORD(ffi->dwFileVersionMS),
                                  (unsigned)LOWORD(ffi->dwFileVersionMS),
                                  (unsigned)HIWORD(ffi->dwFileVersionLS),
                                  (unsigned)LOWORD(ffi->dwFileVersionLS));
                    result = ver;
                }
            }
        }
    }
    FreeLibrary(verMod);
    return result;
}

void ReleasePhysXRuntime(PhysXProbeState& state)
{
    for (int i = 3; i >= 0; --i) {
        if (state.modules[i].mod) {
            FreeLibrary(state.modules[i].mod);
            state.modules[i].mod = nullptr;
        }
    }
}

void ProbePhysXRuntime(PhysXProbeState& out)
{
    out = PhysXProbeState{};
    // Load order follows PhysX dependency hierarchy: Foundation -> Common -> Core -> GPU.
    out.modules[0].name = "PhysXFoundation_64.dll"; out.modules[0].wideName = L"PhysXFoundation_64.dll";
    out.modules[1].name = "PhysXCommon_64.dll";     out.modules[1].wideName = L"PhysXCommon_64.dll";
    out.modules[2].name = "PhysX_64.dll";           out.modules[2].wideName = L"PhysX_64.dll";
    out.modules[3].name = "PhysXGpu_64.dll";        out.modules[3].wideName = L"PhysXGpu_64.dll";

    const std::wstring exeDir = ExeDirectoryWide();
    DWORD oldErrMode = 0;
    const BOOL changedMode = SetThreadErrorMode(SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX, &oldErrMode);

    for (auto& m : out.modules) {
        if (!exeDir.empty()) {
            const std::wstring candidate = exeDir + L"\\" + m.wideName;
            const DWORD attrs = GetFileAttributesW(candidate.c_str());
            if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) == 0) {
                m.mod = LoadLibraryExW(candidate.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
                m.fromExeDir = (m.mod != nullptr);
            }
        }
        if (!m.mod) {
            m.mod = LoadLibraryExW(m.wideName, nullptr, 0);
        }
        if (m.mod) {
            m.found = true;
            ++out.foundCount;
            std::wstring modPath(MAX_PATH * 2, L'\0');
            const DWORD len = GetModuleFileNameW(m.mod, modPath.data(), (DWORD)modPath.size());
            if (len > 0 && len < modPath.size()) {
                modPath.resize(len);
                m.resolvedPath = WideToUtf8(modPath.c_str(), (int)modPath.size());
            } else {
                m.resolvedPath = m.name;
            }
        }
    }

    if (changedMode) SetThreadErrorMode(oldErrMode, nullptr);

    if (out.foundCount == 0) {
        out.shortStatus = "PhysX 5: not installed (built-in GPU/SIMD solver active)";
        out.status =
            "Optional PhysX 5 DLLs not found (probed exe directory and standard DLL search for "
            "PhysX_64.dll, PhysXCommon_64.dll, PhysXFoundation_64.dll, PhysXGpu_64.dll) — "
            "built-in zero-dependency GPU/SIMD solver active.";
        return;
    }

    for (auto& m : out.modules) {
        if (!m.found) continue;
        std::wstring modPath(MAX_PATH * 2, L'\0');
        const DWORD len = GetModuleFileNameW(m.mod, modPath.data(), (DWORD)modPath.size());
        if (len > 0 && len < modPath.size()) {
            modPath.resize(len);
            m.version = QueryFileVersionUtf8(modPath.c_str());
        } else {
            m.version = "no version info";
        }
    }

    out.hasPxCreateFoundation =
        (out.modules[0].mod && GetProcAddress(out.modules[0].mod, "PxCreateFoundation") != nullptr) ||
        (out.modules[2].mod && GetProcAddress(out.modules[2].mod, "PxCreateFoundation") != nullptr);
    out.hasPxCreateCudaContextManager =
        (out.modules[3].mod && GetProcAddress(out.modules[3].mod, "PxCreateCudaContextManager") != nullptr) ||
        (out.modules[2].mod && GetProcAddress(out.modules[2].mod, "PxCreateCudaContextManager") != nullptr);

    const std::string& primaryVer = out.modules[3].found ? out.modules[3].version
                                  : (out.modules[2].found ? out.modules[2].version : out.modules[0].version);
    const bool allLoaded = (out.foundCount == 4);
    const bool symbolsOk = out.hasPxCreateFoundation && out.hasPxCreateCudaContextManager;

    if (allLoaded && symbolsOk) {
        out.shortStatus = "PhysX 5: detected v" + primaryVer + " (no C-ABI adapter wired)";
        out.status = "PhysX 5 GPU runtime detected (v" + primaryVer + "), symbols verified, "
                     "but no external C-ABI simulation adapter is wired — built-in zero-dependency GPU/SIMD solver active.\n";
    } else {
        out.shortStatus = "PhysX 5: incomplete (" + std::to_string(out.foundCount) + "/4 DLLs, " +
                          (symbolsOk ? "symbols OK" : "missing exports") + ")";
        out.status = "Partial PhysX 5 runtime detected — built-in zero-dependency GPU/SIMD solver active.\n";
    }

    // Present modules in user-facing order: PhysX_64, PhysXCommon_64, PhysXFoundation_64, PhysXGpu_64.
    for (int idx : { 2, 1, 0, 3 }) {
        const auto& m = out.modules[idx];
        out.status += "  ";
        out.status += m.name;
        if (m.found) {
            out.status += ": v" + m.version + " [" + (m.fromExeDir ? "exe dir" : "DLL search") + "] " + m.resolvedPath + "\n";
        } else {
            out.status += ": missing\n";
        }
    }
    out.status += "  Exports: PxCreateFoundation=";
    out.status += (out.hasPxCreateFoundation ? "OK" : "missing");
    out.status += ", PxCreateCudaContextManager=";
    out.status += (out.hasPxCreateCudaContextManager ? "OK" : "missing");
}

enum ToolId { kToolCannon = 0, kToolBomb = 1, kToolSpawn = 2, kToolGrab = 3 };
const char* kToolGlyphs[4] = { "Cann", "Bomb", "Spwn", "Grab" };
const char* kToolTips[4] = {
    "Cannon: click or drag to fire high-speed iron wrecking spheres.",
    "Bomb: click to detonate a radial shockwave impulse and shatter mortar bonds.",
    "Spawn: left-drag to paint new rigid bricks and boulders.",
    "Grab: left-drag to pull and fling bodies with a spring tether."
};

struct PresetDef {
    const char* name;
    const char* tip;
    float defaultGravity;
};

constexpr int kPresetCount = 5;
const PresetDef kPresets[kPresetCount] = {
    { "Wrecking Ball",
      "A massive iron wrecking ball on a crane cable smashes through a bonded masonry citadel.", 38.0f },
    { "Tower Collapse",
      "A tall multi-story skyscraper buckles under base shear and collapses in a cascading demolition.", 38.0f },
    { "Rock Avalanche",
      "Thousands of colliding granite boulders and slabs pour down staggered zig-zag chutes.", 40.0f },
    { "Domino Cascade",
      "Multi-tier brass dominoes trigger a rolling iron sphere into a sweeping floor cascade and brick arch.", 38.0f },
    { "Zero-G Shatter",
      "Two bonded crystalline planetoids collide at high speed in zero gravity and shatter into spinning shards.", 0.0f },
};

struct GpuBody {
    float x, y, theta, omega;
    float vx, vy, prevX, prevY;
    float prevTheta, cosA, sinA, stress;
    float hx, hy, boundR, invMass;
    float invInertia, bounceVx, bounceVy, bounceCnt;
    uint32_t shape, mat, seed, isLarge;
};
static_assert(sizeof(GpuBody) == 96, "GpuBody size mismatch");

struct GpuBond {
    int32_t target;
    float ax, ay, bx, by, restTh;
    uint32_t pad0, pad1;
};
static_assert(sizeof(GpuBond) == 32, "GpuBond size mismatch");

struct SimCB {
    uint32_t count;
    uint32_t gridW;
    uint32_t gridH;
    uint32_t gridCells;

    float cellSize;
    float invCellSize;
    float dt;
    float invDt;

    float gravity;
    float damping;
    float angDamping;
    float restitution;

    float friction;
    float bondCompliance;
    float bondBreakDist;
    float bondBreakAng;

    uint32_t phase;
    uint32_t iterIndex;
    uint32_t hasCable;
    uint32_t cableBody;

    float cablePivotX;
    float cablePivotY;
    float cableLen;
    uint32_t grabActive;

    float grabX;
    float grabY;
    float grabRadius;
    float grabStrength;

    uint32_t bombActive;
    float bombX;
    float bombY;
    float bombRadius;

    float bombImpulse;
    uint32_t outW;
    uint32_t outH;
    uint32_t colorMode;

    float tankX0;
    float tankY0;
    float tankX1;
    float tankY1;

    float aoStrength;
    float floorReflect;
    uint32_t showBonds;
    uint32_t showGrid;

    float cursorWx;
    float cursorWy;
    float cursorRadiusW;
    float cursorActive;

    uint32_t aimActive;
    float aimX0;
    float aimY0;
    float aimX1;

    float aimY1;
    float bombFlash;
    float bombFlashX;
    float bombFlashY;
};

// ---------------------------------------------------------------------------------------------------
// HLSL Compute Shaders (CSClearGrid, CSInsertGrid, CSSolveBonds, CSSolveContacts, CSIntegrate, CSRender)
// ---------------------------------------------------------------------------------------------------
const char* kHlsl = R"(
struct Body {
    float x, y, theta, omega;
    float vx, vy, prevX, prevY;
    float prevTheta, cosA, sinA, stress;
    float hx, hy, boundR, invMass;
    float invInertia, bounceVx, bounceVy, bounceCnt;
    uint shape, mat, seed, isLarge;
};

struct Bond {
    int target;
    float ax, ay, bx, by, restTh;
    uint pad0, pad1;
};

cbuffer P : register(b0) {
    uint count;
    uint gridW;
    uint gridH;
    uint gridCells;

    float cellSize;
    float invCellSize;
    float dt;
    float invDt;

    float gravity;
    float damping;
    float angDamping;
    float restitution;

    float friction;
    float bondCompliance;
    float bondBreakDist;
    float bondBreakAng;

    uint phase;
    uint iterIndex;
    uint hasCable;
    uint cableBody;

    float cablePivotX;
    float cablePivotY;
    float cableLen;
    uint grabActive;

    float grabX;
    float grabY;
    float grabRadius;
    float grabStrength;

    uint bombActive;
    float bombX;
    float bombY;
    float bombRadius;

    float bombImpulse;
    uint outW;
    uint outH;
    uint colorMode;

    float tankX0;
    float tankY0;
    float tankX1;
    float tankY1;

    float aoStrength;
    float floorReflect;
    uint showBonds;
    uint showGrid;

    float cursorWx;
    float cursorWy;
    float cursorRadiusW;
    float cursorActive;

    uint aimActive;
    float aimX0;
    float aimY0;
    float aimX1;

    float aimY1;
    float bombFlash;
    float bombFlashX;
    float bombFlashY;
};

StructuredBuffer<Body> srBodies   : register(t0);
StructuredBuffer<Bond> srBonds    : register(t1);
StructuredBuffer<uint> srCellHead : register(t2);
StructuredBuffer<uint> srBodyNext : register(t3);
StructuredBuffer<uint> srLargeIds : register(t4);
StructuredBuffer<uint> srMeta     : register(t5);

RWStructuredBuffer<Body> rwBodies   : register(u0);
RWStructuredBuffer<Bond> rwBonds    : register(u1);
RWStructuredBuffer<uint> rwCellHead : register(u2);
RWStructuredBuffer<uint> rwBodyNext : register(u3);
RWStructuredBuffer<uint> rwLargeIds : register(u4);
RWStructuredBuffer<uint> rwMeta     : register(u5);
RWTexture2D<float4>      rwOut      : register(u6);

static const float kWorldW     = 160.0;
static const float kWorldH     = 90.0;
static const float kFloorY     = 2.0;
static const float kWallMargin = 2.0;
static const float kPi         = 3.14159265359;
static const float kTwoPi      = 6.28318530718;

float WrapAngle(float a)
{
    return a - kTwoPi * floor(a / kTwoPi + 0.5);
}

uint Hash32(uint x)
{
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
float Hash01(uint h) { return (float)(h & 0x00FFFFFFu) * (1.0 / 16777216.0); }

[numthreads(256, 1, 1)]
void CSClearGrid(uint3 id : SV_DispatchThreadID)
{
    if (id.x < gridCells) {
        rwCellHead[id.x] = 0xFFFFFFFFu;
    }
    if (id.x == 0u) {
        rwMeta[0] = 0u; // largeCount
        if (phase != 0u) {
            rwMeta[1] = 0u; // checks
            rwMeta[2] = 0u; // activeContacts
            rwMeta[3] = 0u; // activeBonds
        }
    }
}

[numthreads(64, 1, 1)]
void CSInsertGrid(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= count) return;
    Body b = srBodies[i];
    if (b.isLarge != 0u) {
        uint slot = 0u;
        InterlockedAdd(rwMeta[0], 1u, slot);
        if (slot < 64u) rwLargeIds[slot] = i;
    } else {
        int cx = clamp((int)floor(b.x * invCellSize), 0, (int)gridW - 1);
        int cy = clamp((int)floor(b.y * invCellSize), 0, (int)gridH - 1);
        uint cell = (uint)(cy * (int)gridW + cx);
        uint prev = 0xFFFFFFFFu;
        InterlockedExchange(rwCellHead[cell], i, prev);
        rwBodyNext[i] = prev;
    }
}

[numthreads(64, 1, 1)]
void CSIntegrate(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= count) return;
    Body b = rwBodies[i];

    if (phase == 0u) {
        // Predict step
        b.prevX = b.x;
        b.prevY = b.y;
        b.prevTheta = b.theta;
        b.bounceVx = 0.0;
        b.bounceVy = 0.0;
        b.bounceCnt = 0.0;
        b.stress *= 0.965;

        if (b.invMass > 0.0) {
            float linKeep = max(0.5, 1.0 - damping * dt);
            float angKeep = max(0.5, 1.0 - angDamping * dt);
            b.vy = (b.vy - gravity * dt) * linKeep;
            b.vx = b.vx * linKeep;
            b.omega = b.omega * angKeep;

            if (bombActive != 0u) {
                float dx = b.x - bombX;
                float dy = b.y - bombY;
                float d2 = dx * dx + dy * dy;
                if (d2 < bombRadius * bombRadius) {
                    float d = sqrt(max(d2, 1e-4));
                    float fall = 1.0 - d / max(bombRadius, 0.5);
                    float imp = bombImpulse * fall * fall;
                    b.vx += (dx / d) * imp;
                    b.vy += (dy / d) * imp + imp * 0.25;
                    b.omega += (Hash01(Hash32(i ^ 0x9E3779B9u)) - 0.5) * imp * 0.65;
                    b.stress = max(b.stress, fall);
                }
            }

            b.vx = clamp(b.vx, -145.0, 145.0);
            b.vy = clamp(b.vy, -145.0, 145.0);
            b.omega = clamp(b.omega, -42.0, 42.0);

            b.x = clamp(b.x + b.vx * dt, kWallMargin * 0.5, kWorldW - kWallMargin * 0.5);
            b.y = clamp(b.y + b.vy * dt, kFloorY * 0.5, kWorldH - kWallMargin * 0.5);
            b.theta = WrapAngle(b.theta + b.omega * dt);
            b.cosA = cos(b.theta);
            b.sinA = sin(b.theta);
        }
        rwBodies[i] = b;
    } else if (phase == 1u) {
        // Finalize velocity step (XPBD)
        if (b.invMass > 0.0) {
            b.vx = clamp((b.x - b.prevX) * invDt + b.bounceVx, -145.0, 145.0);
            b.vy = clamp((b.y - b.prevY) * invDt + b.bounceVy, -145.0, 145.0);
            b.omega = clamp(WrapAngle(b.theta - b.prevTheta) * invDt, -42.0, 42.0);
        } else {
            b.vx = 0.0; b.vy = 0.0; b.omega = 0.0;
        }
        rwBodies[i] = b;
    }
}

[numthreads(64, 1, 1)]
void CSSolveBonds(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= count) return;
    Body b = srBodies[i];
    if (b.invMass <= 0.0) {
        rwBodies[i] = b;
        return;
    }

    float px = b.x, py = b.y, th = b.theta;
    float cA = b.cosA, sA = b.sinA;
    float alpha = bondCompliance * invDt * invDt;
    float alphaAng = alpha * 0.35;
    float breakD2 = bondBreakDist * bondBreakDist;
    float maxStrain = 0.0;
    uint intact = 0u;

    [unroll]
    for (uint slot = 0u; slot < 4u; ++slot) {
        uint bi = i * 4u + slot;
        Bond bd = rwBonds[bi];
        int j = bd.target;
        if (j < 0 || (uint)j >= count) continue;

        Body nb = srBodies[j];
        float rAx = cA * bd.ax - sA * bd.ay;
        float rAy = sA * bd.ax + cA * bd.ay;
        float rBx = nb.cosA * bd.bx - nb.sinA * bd.by;
        float rBy = nb.sinA * bd.bx + nb.cosA * bd.by;

        float ex = (nb.x + rBx) - (px + rAx);
        float ey = (nb.y + rBy) - (py + rAy);
        float d2 = ex * ex + ey * ey;
        float dTh = WrapAngle(nb.theta - th - bd.restTh);

        if (d2 > breakD2 || abs(dTh) > bondBreakAng) {
            bd.target = -1;
            rwBonds[bi] = bd;
            maxStrain = 1.0;
            continue;
        }

        intact++;
        float d = sqrt(d2 + 1e-12);
        maxStrain = max(maxStrain, d / max(bondBreakDist, 1e-4));
        if (d > 1e-5) {
            float nx = ex / d, ny = ey / d;
            float rnA = rAx * ny - rAy * nx;
            float rnB = rBx * ny - rBy * nx;
            float wSum = b.invMass + b.invInertia * rnA * rnA + nb.invMass + nb.invInertia * rnB * rnB + alpha;
            float lam = d / max(wSum, 1e-7);
            px += lam * b.invMass * nx;
            py += lam * b.invMass * ny;
            th += lam * b.invInertia * rnA;
        }
        float wAng = b.invInertia + nb.invInertia + alphaAng;
        th += (dTh * b.invInertia) / max(wAng, 1e-7);
        cA = cos(th);
        sA = sin(th);
    }

    if (hasCable != 0u && i == cableBody) {
        float dx = px - cablePivotX;
        float dy = py - cablePivotY;
        float dist = sqrt(dx * dx + dy * dy + 1e-10);
        if (dist > cableLen) {
            float corr = dist - cableLen;
            px -= (dx / dist) * corr;
            py -= (dy / dist) * corr;
        }
    }

    if (grabActive != 0u) {
        float gx = grabX - px;
        float gy = grabY - py;
        float gd2 = gx * gx + gy * gy;
        if (gd2 < grabRadius * grabRadius) {
            float fall = 1.0 - sqrt(gd2) / max(grabRadius, 0.5);
            float k = clamp(grabStrength * dt * fall, 0.0, 0.65);
            px += gx * k;
            py += gy * k;
        }
    }

    b.x = px;
    b.y = py;
    b.theta = WrapAngle(th);
    b.cosA = cos(b.theta);
    b.sinA = sin(b.theta);
    b.stress = max(b.stress, maxStrain);
    rwBodies[i] = b;

    if (iterIndex == 1u && intact > 0u) {
        InterlockedAdd(rwMeta[3], intact);
    }
}

void AccumContactPt(
    Body a, Body b, float2 cp, float2 n, float pen, float ptWeight, float restVal,
    inout float2 accD, inout float accDth, inout float2 accBv, inout float accBcnt)
{
    float2 rA = cp - float2(a.x, a.y);
    float2 rB = cp - float2(b.x, b.y);
    float rnA = rA.x * n.y - rA.y * n.x;
    float rnB = rB.x * n.y - rB.y * n.x;
    float wSum = max(a.invMass + a.invInertia * rnA * rnA + b.invMass + b.invInertia * rnB * rnB, 1e-6);

    float lamN = pen / wSum;
    float corrN = lamN * ptWeight;

    float2 vAp = float2(a.vx - a.omega * rA.y, a.vy + a.omega * rA.x);
    float2 vBp = float2(b.vx - b.omega * rB.y, b.vy + b.omega * rB.x);
    float2 rvel = vAp - vBp;

    float2 t = float2(-n.y, n.x);
    float vt = dot(rvel, t);
    float rtA = rA.x * t.y - rA.y * t.x;
    float rtB = rB.x * t.y - rB.y * t.x;
    float wT = max(a.invMass + a.invInertia * rtA * rtA + b.invMass + b.invInertia * rtB * rtB, 1e-6);
    float maxT = friction * lamN;
    float lamT = clamp(-(vt * dt) / wT, -maxT, maxT) * ptWeight;

    accD += corrN * a.invMass * n + lamT * a.invMass * t;
    accDth += corrN * a.invInertia * rnA + lamT * a.invInertia * rtA;

    if (iterIndex == 0u) {
        float vn = dot(rvel, n);
        if (vn < -2.6) {
            float dv = min(-restVal * vn * (a.invMass / wSum), 55.0);
            accBv += dv * n;
            accBcnt += 1.0;
        }
    }
}

void EvalPair(
    Body a, Body b, float restVal,
    inout float2 accD, inout float accDth, inout float2 accBv, inout float accBcnt,
    inout uint contacts, inout float maxPen)
{
    float2 d = float2(a.x - b.x, a.y - b.y);
    float rSum = a.boundR + b.boundR;
    float d2 = dot(d, d);
    if (d2 >= rSum * rSum) return;

    if (a.shape == 0u && b.shape == 0u) {
        float dist = sqrt(max(d2, 1e-10));
        float2 n = (dist > 1e-5) ? (d / dist) : float2(0.0, 1.0);
        float pen = rSum - dist;
        if (pen > 0.0) {
            float2 cp = float2(a.x, a.y) - n * (a.hx - 0.5 * pen);
            AccumContactPt(a, b, cp, n, pen, 1.0, restVal, accD, accDth, accBv, accBcnt);
            contacts++;
            maxPen = max(maxPen, pen);
        }
    } else if (a.shape == 0u && b.shape == 1u) {
        float2 rel = float2(a.x - b.x, a.y - b.y);
        float2 ux = float2(b.cosA, b.sinA), uy = float2(-b.sinA, b.cosA);
        float2 loc = float2(dot(rel, ux), dot(rel, uy));
        float2 clp = clamp(loc, -float2(b.hx, b.hy), float2(b.hx, b.hy));
        float2 ldiff = loc - clp;
        float ld2 = dot(ldiff, ldiff);
        float2 ln; float pen;
        if (ld2 > 1e-10) {
            float dist = sqrt(ld2);
            ln = ldiff / dist;
            pen = a.hx - dist;
        } else {
            float px = b.hx - abs(loc.x), py = b.hy - abs(loc.y);
            if (px < py) { float sx = loc.x >= 0.0 ? 1.0 : -1.0; ln = float2(sx, 0.0); clp.x = sx * b.hx; pen = a.hx + px; }
            else         { float sy = loc.y >= 0.0 ? 1.0 : -1.0; ln = float2(0.0, sy); clp.y = sy * b.hy; pen = a.hx + py; }
        }
        if (pen > 0.0) {
            float2 n = ln.x * ux + ln.y * uy;
            float2 cp = float2(b.x, b.y) + clp.x * ux + clp.y * uy;
            AccumContactPt(a, b, cp, n, pen, 1.0, restVal, accD, accDth, accBv, accBcnt);
            contacts++;
            maxPen = max(maxPen, pen);
        }
    } else if (a.shape == 1u && b.shape == 0u) {
        float2 rel = float2(b.x - a.x, b.y - a.y);
        float2 ux = float2(a.cosA, a.sinA), uy = float2(-a.sinA, a.cosA);
        float2 loc = float2(dot(rel, ux), dot(rel, uy));
        float2 clp = clamp(loc, -float2(a.hx, a.hy), float2(a.hx, a.hy));
        float2 ldiff = loc - clp;
        float ld2 = dot(ldiff, ldiff);
        float2 ln; float pen;
        if (ld2 > 1e-10) {
            float dist = sqrt(ld2);
            ln = -ldiff / dist;
            pen = b.hx - dist;
        } else {
            float px = a.hx - abs(loc.x), py = a.hy - abs(loc.y);
            if (px < py) { float sx = loc.x >= 0.0 ? 1.0 : -1.0; ln = float2(-sx, 0.0); clp.x = sx * a.hx; pen = b.hx + px; }
            else         { float sy = loc.y >= 0.0 ? 1.0 : -1.0; ln = float2(0.0, -sy); clp.y = sy * a.hy; pen = b.hx + py; }
        }
        if (pen > 0.0) {
            float2 n = ln.x * ux + ln.y * uy;
            float2 cp = float2(a.x, a.y) + clp.x * ux + clp.y * uy;
            AccumContactPt(a, b, cp, n, pen, 1.0, restVal, accD, accDth, accBv, accBcnt);
            contacts++;
            maxPen = max(maxPen, pen);
        }
    } else {
        // OBB vs OBB: 4-axis SAT + 2-point incident edge clip
        float2 uA0 = float2(a.cosA, a.sinA), uA1 = float2(-a.sinA, a.cosA);
        float2 uB0 = float2(b.cosA, b.sinA), uB1 = float2(-b.sinA, b.cosA);
        float2 dAB = float2(b.x - a.x, b.y - a.y);

        float c00 = dot(uA0, uB0), c01 = dot(uA0, uB1);
        float c10 = dot(uA1, uB0), c11 = dot(uA1, uB1);
        float a00 = abs(c00), a01 = abs(c01), a10 = abs(c10), a11 = abs(c11);

        float d0 = dot(dAB, uA0), p0 = a.hx + (b.hx * a00 + b.hy * a01) - abs(d0);
        float d1 = dot(dAB, uA1), p1 = a.hy + (b.hx * a10 + b.hy * a11) - abs(d1);
        float d2v = dot(dAB, uB0), p2 = (a.hx * a00 + a.hy * a10) + b.hx - abs(d2v);
        float d3 = dot(dAB, uB1), p3 = (a.hx * a01 + a.hy * a11) + b.hy - abs(d3);

        if (min(min(p0, p1), min(p2, p3)) <= 0.0) return;

        float bPen = p0, bDist = d0; float2 bAx = uA0; uint bId = 0u;
        if (p1 < bPen * 0.998) { bPen = p1; bDist = d1; bAx = uA1; bId = 1u; }
        if (p2 < bPen * 0.998) { bPen = p2; bDist = d2v; bAx = uB0; bId = 2u; }
        if (p3 < bPen * 0.998) { bPen = p3; bDist = d3; bAx = uB1; bId = 3u; }

        float2 nAB = (bDist >= 0.0) ? bAx : -bAx;
        float2 n = -nAB; // points B -> A

        bool refIsA = (bId < 2u);
        float2 refN = refIsA ? nAB : n;
        float2 refT = float2(-refN.y, refN.x);
        float refExtN = refIsA ? (bId == 0u ? a.hx : a.hy) : (bId == 2u ? b.hx : b.hy);
        float refExtT = refIsA ? (bId == 0u ? a.hy : a.hx) : (bId == 2u ? b.hy : b.hx);
        float2 refCenter = (refIsA ? float2(a.x, a.y) : float2(b.x, b.y)) + refN * refExtN;

        float2 incPos = refIsA ? float2(b.x, b.y) : float2(a.x, a.y);
        float2 incU0 = refIsA ? uB0 : uA0, incU1 = refIsA ? uB1 : uA1;
        float incHx = refIsA ? b.hx : a.hx, incHy = refIsA ? b.hy : a.hy;

        float dot0 = dot(incU0, refN), dot1 = dot(incU1, refN);
        bool use0 = abs(dot0) >= abs(dot1);
        float2 incAx = use0 ? incU0 : incU1;
        float2 incT  = use0 ? incU1 : incU0;
        float incDist = use0 ? incHx : incHy;
        float incSide = use0 ? incHy : incHx;
        float incSgn  = ((use0 ? dot0 : dot1) < 0.0) ? 1.0 : -1.0;

        float2 incC = incPos + incAx * (incSgn * incDist);
        float2 v0 = incC - incT * incSide;
        float2 v1 = incC + incT * incSide;

        float t0 = dot(v0 - refCenter, refT);
        float t1 = dot(v1 - refCenter, refT);
        float dtSeg = t1 - t0;
        float f0 = 0.0, f1 = 1.0;
        if (abs(dtSeg) > 1e-5) {
            float fA = (-refExtT - t0) / dtSeg;
            float fB = ( refExtT - t0) / dtSeg;
            f0 = clamp(min(fA, fB), 0.0, 1.0);
            f1 = clamp(max(fA, fB), 0.0, 1.0);
        }
        float2 cp0 = lerp(v0, v1, f0);
        float2 cp1 = lerp(v0, v1, f1);
        float pen0 = dot(refCenter - cp0, refN);
        float pen1 = dot(refCenter - cp1, refN);
        bool ok0 = pen0 > 0.0;
        bool ok1 = pen1 > 0.0;
        float wt = (ok0 && ok1) ? 0.5 : 1.0;
        if (ok0) { AccumContactPt(a, b, cp0, n, pen0, wt, restVal, accD, accDth, accBv, accBcnt); maxPen = max(maxPen, pen0); }
        if (ok1) { AccumContactPt(a, b, cp1, n, pen1, wt, restVal, accD, accDth, accBv, accBcnt); maxPen = max(maxPen, pen1); }
        if (ok0 || ok1) contacts++;
    }
}

void AddWallContact(
    Body a, float2 cp, float2 n, float pen, float wt, float restVal,
    inout float2 accD, inout float accDth, inout float2 accBv, inout float accBcnt, inout float maxPen)
{
    if (pen <= 0.0) return;
    float2 rA = cp - float2(a.x, a.y);
    float rnA = rA.x * n.y - rA.y * n.x;
    float wSum = a.invMass + a.invInertia * rnA * rnA;
    if (wSum <= 1e-7) return;
    float lamN = pen / wSum;
    float corrN = lamN * wt;

    float2 vAp = float2(a.vx - a.omega * rA.y, a.vy + a.omega * rA.x);
    float2 t = float2(-n.y, n.x);
    float vt = dot(vAp, t);
    float rtA = rA.x * t.y - rA.y * t.x;
    float wT = max(a.invMass + a.invInertia * rtA * rtA, 1e-7);
    float maxT = friction * lamN;
    float lamT = clamp(-(vt * dt) / wT, -maxT, maxT) * wt;

    accD += corrN * a.invMass * n + lamT * a.invMass * t;
    accDth += corrN * a.invInertia * rnA + lamT * a.invInertia * rtA;

    if (iterIndex == 0u) {
        float vn = dot(vAp, n);
        if (vn < -2.6) {
            float dv = min(-restVal * vn * (a.invMass / wSum), 55.0);
            accBv += dv * n;
            accBcnt += 1.0;
        }
    }
    maxPen = max(maxPen, pen);
}

[numthreads(64, 1, 1)]
void CSSolveContacts(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= count) return;
    Body a = srBodies[i];
    if (a.invMass <= 0.0) {
        rwBodies[i] = a;
        return;
    }

    float restVal = (iterIndex == 0u) ? restitution : 0.0;
    float2 accD = float2(0.0, 0.0);
    float accDth = 0.0;
    float2 accBv = float2(0.0, 0.0);
    float accBcnt = 0.0;
    uint contacts = 0u;
    uint checks = 0u;
    float maxPen = 0.0;

    int cx = clamp((int)floor(a.x * invCellSize), 0, (int)gridW - 1);
    int cy = clamp((int)floor(a.y * invCellSize), 0, (int)gridH - 1);

    for (int dy = -1; dy <= 1; ++dy) {
        int cy2 = cy + dy;
        if (cy2 < 0 || cy2 >= (int)gridH) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            int cx2 = cx + dx;
            if (cx2 < 0 || cx2 >= (int)gridW) continue;
            uint j = srCellHead[(uint)(cy2 * (int)gridW + cx2)];
            uint steps = 0u;
            while (j != 0xFFFFFFFFu && steps < 28u) {
                if (j != i) {
                    checks++;
                    EvalPair(a, srBodies[j], restVal, accD, accDth, accBv, accBcnt, contacts, maxPen);
                }
                j = srBodyNext[j];
                steps++;
            }
        }
    }

    uint nLarge = min(srMeta[0], 64u);
    for (uint li = 0u; li < nLarge; ++li) {
        uint j = srLargeIds[li];
        if (j != i && j < count) {
            checks++;
            EvalPair(a, srBodies[j], restVal, accD, accDth, accBv, accBcnt, contacts, maxPen);
        }
    }

    float minX = kWallMargin, maxX = kWorldW - kWallMargin;
    float minY = kFloorY,     maxY = kWorldH - kWallMargin;

    if (a.shape == 0u) {
        if (a.y - a.hx < minY) { AddWallContact(a, float2(a.x, minY), float2(0.0,  1.0), minY - (a.y - a.hx), 1.0, restVal, accD, accDth, accBv, accBcnt, maxPen); contacts++; }
        if (a.y + a.hx > maxY) { AddWallContact(a, float2(a.x, maxY), float2(0.0, -1.0), (a.y + a.hx) - maxY, 1.0, restVal, accD, accDth, accBv, accBcnt, maxPen); contacts++; }
        if (a.x - a.hx < minX) { AddWallContact(a, float2(minX, a.y), float2( 1.0, 0.0), minX - (a.x - a.hx), 1.0, restVal, accD, accDth, accBv, accBcnt, maxPen); contacts++; }
        if (a.x + a.hx > maxX) { AddWallContact(a, float2(maxX, a.y), float2(-1.0, 0.0), (a.x + a.hx) - maxX, 1.0, restVal, accD, accDth, accBv, accBcnt, maxPen); contacts++; }
    } else {
        float2 offs[4] = {
            float2(-a.hx, -a.hy), float2(a.hx, -a.hy),
            float2( a.hx,  a.hy), float2(-a.hx, a.hy)
        };
        float2 wp[4];
        uint fCnt = 0u, tCnt = 0u, lCnt = 0u, rCnt = 0u;
        [unroll]
        for (uint c = 0u; c < 4u; ++c) {
            wp[c] = float2(a.x + a.cosA * offs[c].x - a.sinA * offs[c].y,
                           a.y + a.sinA * offs[c].x + a.cosA * offs[c].y);
            if (wp[c].y < minY) fCnt++;
            if (wp[c].y > maxY) tCnt++;
            if (wp[c].x < minX) lCnt++;
            if (wp[c].x > maxX) rCnt++;
        }
        if (fCnt > 0u) { float w = 1.0 / (float)fCnt; [unroll] for (uint c = 0u; c < 4u; ++c) if (wp[c].y < minY) AddWallContact(a, float2(wp[c].x, minY), float2(0.0,  1.0), minY - wp[c].y, w, restVal, accD, accDth, accBv, accBcnt, maxPen); contacts++; }
        if (tCnt > 0u) { float w = 1.0 / (float)tCnt; [unroll] for (uint c = 0u; c < 4u; ++c) if (wp[c].y > maxY) AddWallContact(a, float2(wp[c].x, maxY), float2(0.0, -1.0), wp[c].y - maxY, w, restVal, accD, accDth, accBv, accBcnt, maxPen); contacts++; }
        if (lCnt > 0u) { float w = 1.0 / (float)lCnt; [unroll] for (uint c = 0u; c < 4u; ++c) if (wp[c].x < minX) AddWallContact(a, float2(minX, wp[c].y), float2( 1.0, 0.0), minX - wp[c].x, w, restVal, accD, accDth, accBv, accBcnt, maxPen); contacts++; }
        if (rCnt > 0u) { float w = 1.0 / (float)rCnt; [unroll] for (uint c = 0u; c < 4u; ++c) if (wp[c].x > maxX) AddWallContact(a, float2(maxX, wp[c].y), float2(-1.0, 0.0), wp[c].x - maxX, w, restVal, accD, accDth, accBv, accBcnt, maxPen); contacts++; }
    }

    if (contacts > 0u) {
        float relax = 1.0 / max(1.0, 0.65 * (float)contacts);
        a.x = clamp(a.x + accD.x * relax, minX * 0.5, kWorldW - minX * 0.5);
        a.y = clamp(a.y + accD.y * relax, minY * 0.5, kWorldH - minX * 0.5);
        a.theta = WrapAngle(a.theta + accDth * relax);
        a.cosA = cos(a.theta);
        a.sinA = sin(a.theta);
        a.stress = max(a.stress, clamp(maxPen * 3.5, 0.0, 1.0));
    }
    if (accBcnt > 0.5) {
        float invB = 1.0 / accBcnt;
        a.bounceVx += accBv.x * invB;
        a.bounceVy += accBv.y * invB;
        a.bounceCnt += 1.0;
    }

    rwBodies[i] = a;

    if (iterIndex == 0u) {
        if (checks > 0u) InterlockedAdd(rwMeta[1], checks);
        if (contacts > 0u) InterlockedAdd(rwMeta[2], contacts);
    }
}

float3 ACES(float3 x)
{
    x = max(x, 0.0);
    return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}

float DistSegment(float2 p, float2 a, float2 b)
{
    float2 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h);
}

float3 ThermalPalette(float t)
{
    t = clamp(t, 0.0, 1.0);
    float3 c0 = float3(0.08, 0.14, 0.36);
    float3 c1 = float3(0.08, 0.56, 0.78);
    float3 c2 = float3(0.95, 0.55, 0.12);
    float3 c3 = float3(1.00, 0.92, 0.55);
    if (t < 0.33) return lerp(c0, c1, t / 0.33);
    if (t < 0.72) return lerp(c1, c2, (t - 0.33) / 0.39);
    return lerp(c2, c3, (t - 0.72) / 0.28);
}

float3 MaterialColor(Body b, float2 locUv)
{
    float h = Hash01(Hash32(b.seed));
    float h2 = Hash01(Hash32(b.seed ^ 0xA5A55A5Au));
    float grain = 0.94 + 0.12 * sin(locUv.x * 9.0 + h * 6.28) * cos(locUv.y * 7.0 + h2 * 6.28);

    if (colorMode == 1u) {
        float spd = length(float2(b.vx, b.vy));
        float metric = saturate(spd / 48.0 * 0.65 + b.stress * 0.70);
        return ThermalPalette(metric) * grain;
    } else if (colorMode == 2u) {
        if (b.invMass <= 0.0) return float3(0.24, 0.30, 0.38);
        if (b.mat == 2u)      return float3(0.86, 0.34, 0.18);
        if (b.shape == 0u)    return float3(0.22, 0.72, 0.88) * (0.85 + 0.25 * h);
        return float3(0.90, 0.68, 0.22) * (0.88 + 0.20 * h);
    }

    // Mode 0: Warm Architectural Masonry + Metallic Iron
    float3 base = float3(0.65, 0.32, 0.20);
    if (b.mat == 0u) {
        // Terracotta / Brick
        base = lerp(float3(0.62, 0.22, 0.14), float3(0.78, 0.36, 0.20), h);
    } else if (b.mat == 1u) {
        // Limestone / Sandstone
        base = lerp(float3(0.68, 0.60, 0.48), float3(0.82, 0.74, 0.60), h);
    } else if (b.mat == 2u) {
        // Heavy Iron (Wrecking ball / Cannonball)
        base = float3(0.14, 0.16, 0.20);
    } else if (b.mat == 3u) {
        // Granite / Basalt Boulder
        base = lerp(float3(0.32, 0.34, 0.37), float3(0.50, 0.44, 0.38), h);
    } else if (b.mat == 4u) {
        // Brass / Gold Domino
        base = lerp(float3(0.82, 0.56, 0.14), float3(0.95, 0.72, 0.24), h);
    } else if (b.mat == 5u) {
        // Zero-G Crystal
        base = lerp(float3(0.22, 0.68, 0.88), float3(0.94, 0.56, 0.22), step(0.5, h2));
    } else {
        // Structural Steel Beam
        base = float3(0.18, 0.22, 0.28);
    }

    base *= grain;
    if (b.invMass > 0.0 && b.mat != 2u) {
        base = lerp(base, float3(1.0, 0.58, 0.18), saturate(b.stress * 0.42));
    }
    return base;
}

float BodySDF(Body b, float2 wp, out float2 locP, out float bevel)
{
    float2 dp = wp - float2(b.x, b.y);
    if (b.shape == 0u) {
        locP = dp / max(b.hx, 1e-4);
        bevel = b.hx;
        return length(dp) - b.hx;
    } else {
        float lx =  dp.x * b.cosA + dp.y * b.sinA;
        float ly = -dp.x * b.sinA + dp.y * b.cosA;
        locP = float2(lx / max(b.hx, 1e-4), ly / max(b.hy, 1e-4));
        bevel = min(b.hx, b.hy) * 0.18;
        float2 q = abs(float2(lx, ly)) - (float2(b.hx, b.hy) - bevel);
        return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - bevel;
    }
}

void QueryScene(
    float2 wp, float pxScale, out float bestSd, out int bestIdx, out float2 bestLoc,
    out float bestBevel, out float aoFactor, out float shadowFactor)
{
    bestSd = 1e6;
    bestIdx = -1;
    bestLoc = float2(0.0, 0.0);
    bestBevel = 0.1;
    aoFactor = 1.0;
    shadowFactor = 1.0;

    int cx = clamp((int)floor(wp.x * invCellSize), 0, (int)gridW - 1);
    int cy = clamp((int)floor(wp.y * invCellSize), 0, (int)gridH - 1);
    float aoRange = max(0.32, cellSize * 0.25);

    for (int dy = -1; dy <= 1; ++dy) {
        int cy2 = cy + dy;
        if (cy2 < 0 || cy2 >= (int)gridH) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            int cx2 = cx + dx;
            if (cx2 < 0 || cx2 >= (int)gridW) continue;
            uint j = srCellHead[(uint)(cy2 * (int)gridW + cx2)];
            uint steps = 0u;
            while (j != 0xFFFFFFFFu && steps < 28u) {
                Body b = srBodies[j];
                float2 dp = wp - float2(b.x, b.y);
                float maxR = b.boundR + 1.1;
                if (dot(dp, dp) < maxR * maxR) {
                    float2 lp; float bev;
                    float sd = BodySDF(b, wp, lp, bev);
                    if (sd < bestSd) {
                        if (bestIdx >= 0 && bestSd < aoRange) {
                            aoFactor *= (0.45 + 0.55 * smoothstep(-0.02, aoRange, bestSd));
                        }
                        bestSd = sd;
                        bestIdx = (int)j;
                        bestLoc = lp;
                        bestBevel = bev;
                    } else if (sd < aoRange) {
                        aoFactor *= (0.45 + 0.55 * smoothstep(-0.02, aoRange, sd));
                    }
                    // Directional drop shadow offset toward key sun (-0.45, +0.65)
                    float2 sdp = wp + float2(-0.45, 0.65);
                    float2 dummyLp; float dummyBev;
                    float ssd = BodySDF(b, sdp, dummyLp, dummyBev);
                    if (ssd < 0.30) {
                        shadowFactor = min(shadowFactor, 0.48 + 0.52 * smoothstep(-0.12, 0.30, ssd));
                    }
                }
                j = srBodyNext[j];
                steps++;
            }
        }
    }

    uint nLarge = min(srMeta[0], 64u);
    for (uint li = 0u; li < nLarge; ++li) {
        uint j = srLargeIds[li];
        if (j < count) {
            Body b = srBodies[j];
            float2 dp = wp - float2(b.x, b.y);
            float maxR = b.boundR + 1.4;
            if (dot(dp, dp) < maxR * maxR) {
                float2 lp; float bev;
                float sd = BodySDF(b, wp, lp, bev);
                if (sd < bestSd) {
                    if (bestIdx >= 0 && bestSd < aoRange) {
                        aoFactor *= (0.45 + 0.55 * smoothstep(-0.02, aoRange, bestSd));
                    }
                    bestSd = sd;
                    bestIdx = (int)j;
                    bestLoc = lp;
                    bestBevel = bev;
                } else if (sd < aoRange) {
                    aoFactor *= (0.45 + 0.55 * smoothstep(-0.02, aoRange, sd));
                }
                float2 sdp = wp + float2(-0.55, 0.75);
                float2 dummyLp; float dummyBev;
                float ssd = BodySDF(b, sdp, dummyLp, dummyBev);
                if (ssd < 0.45) {
                    shadowFactor = min(shadowFactor, 0.42 + 0.58 * smoothstep(-0.15, 0.45, ssd));
                }
            }
        }
    }
    aoFactor = lerp(1.0, aoFactor, clamp(aoStrength, 0.0, 1.8));
}

float3 ShadeBody(Body b, float2 wp, float sd, float2 locP, float bevel, float aoFactor)
{
    float3 N;
    if (b.shape == 0u) {
        float2 r = clamp(locP, -1.0, 1.0);
        float nz = sqrt(max(0.06, 1.0 - dot(r, r)));
        N = normalize(float3(r.x, r.y, nz));
    } else {
        float2 lp = float2(locP.x * b.hx, locP.y * b.hy);
        float2 q = abs(lp) - (float2(b.hx, b.hy) - bevel);
        float2 sgn = float2(lp.x >= 0.0 ? 1.0 : -1.0, lp.y >= 0.0 ? 1.0 : -1.0);
        float2 gLoc;
        if (q.x > 0.0 || q.y > 0.0) {
            gLoc = normalize(max(q, 0.0) + 1e-5) * sgn;
        } else {
            gLoc = (q.x > q.y) ? float2(sgn.x, 0.0) : float2(0.0, sgn.y);
        }
        float2 gW = float2(gLoc.x * b.cosA - gLoc.y * b.sinA, gLoc.x * b.sinA + gLoc.y * b.cosA);
        float bf = smoothstep(-bevel * 1.45, 0.0, sd);
        N = normalize(float3(gW.x * bf * 0.85, gW.y * bf * 0.85, 1.0 - 0.35 * bf));
    }

    float3 albedo = MaterialColor(b, locP);
    float3 L1 = normalize(float3(-0.48, 0.65, 0.59));
    float3 L2 = normalize(float3(0.55, 0.35, 0.75));
    float3 V  = float3(0.0, 0.0, 1.0);

    float ndl1 = max(dot(N, L1), 0.0);
    float ndl2 = max(dot(N, L2), 0.0);
    float3 H1 = normalize(L1 + V);
    float isMetal = (b.mat == 2u || b.mat == 6u) ? 1.0 : ((b.mat == 4u || b.mat == 5u) ? 0.55 : 0.15);
    float shin = lerp(18.0, 64.0, isMetal);
    float spec = pow(max(dot(N, H1), 0.0), shin) * lerp(0.14, 0.95, isMetal);
    float rim = pow(1.0 - max(N.z, 0.0), 2.5) * lerp(0.12, 0.45, isMetal);

    float3 lit = albedo * (0.24 + 0.95 * ndl1 * float3(1.04, 0.98, 0.90) + 0.30 * ndl2 * float3(0.65, 0.78, 1.0))
               + float3(1.0, 0.96, 0.90) * spec
               + float3(0.65, 0.80, 1.0) * rim;
    return lit * aoFactor;
}

[numthreads(8, 8, 1)]
void CSRender(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= outW || id.y >= outH) return;
    float2 fc = float2((float)id.x + 0.5, (float)id.y + 0.5);
    float2 uvWin = fc / float2((float)outW, (float)outH);
    float2 qWin = uvWin - 0.5;
    float3 bgOut = float3(0.014, 0.018, 0.028) * (1.0 - 0.45 * dot(qWin, qWin));

    bool inTank = fc.x >= tankX0 && fc.x <= tankX1 && fc.y >= tankY0 && fc.y <= tankY1;
    if (!inTank) {
        float dL = abs(fc.x - tankX0), dR = abs(fc.x - tankX1);
        float dT = abs(fc.y - tankY0), dB = abs(fc.y - tankY1);
        float dxB = (fc.y >= tankY0 - 1.5 && fc.y <= tankY1 + 1.5) ? min(dL, dR) : 1e6;
        float dyB = (fc.x >= tankX0 - 1.5 && fc.x <= tankX1 + 1.5) ? min(dT, dB) : 1e6;
        float borderAlpha = 1.0 - smoothstep(0.6, 2.0, min(dxB, dyB));
        float3 col = lerp(bgOut, float3(0.85, 0.54, 0.20), borderAlpha * 0.55);
        rwOut[id.xy] = float4(pow(ACES(col), 1.0 / 2.2), 1.0);
        return;
    }

    float tw = max(tankX1 - tankX0, 1.0);
    float th = max(tankY1 - tankY0, 1.0);
    float2 nUv = (fc - float2(tankX0, tankY0)) / float2(tw, th);
    float2 wp = float2(nUv.x * kWorldW, (1.0 - nUv.y) * kWorldH);
    float pxWorld = kWorldW / tw;
    float aa = pxWorld * 1.15;

    // Chamber sky gradient
    float grad = saturate((wp.y - kFloorY) / (kWorldH - kFloorY));
    float3 bg = lerp(float3(0.052, 0.064, 0.090), float3(0.022, 0.028, 0.046), grad);

    if (showGrid != 0u && wp.y >= kFloorY) {
        float2 cell = abs(frac(wp / 10.0) - 0.5) * 10.0;
        float dLine = min(cell.x, cell.y) / pxWorld;
        float gMask = 1.0 - smoothstep(0.4, 1.3, dLine);
        bg += float3(0.05, 0.08, 0.13) * (gMask * 0.35);
    }

    // Crane pivot and braided cable (for Wrecking Ball preset)
    if (hasCable != 0u && cableBody < count && wp.y >= kFloorY) {
        Body cbBody = srBodies[cableBody];
        float dCable = DistSegment(wp, float2(cablePivotX, cablePivotY), float2(cbBody.x, cbBody.y));
        float cMask = 1.0 - smoothstep(0.16, 0.16 + aa, dCable);
        float braid = 0.65 + 0.35 * sin(wp.y * 12.0 + wp.x * 12.0);
        bg = lerp(bg, float3(0.42, 0.46, 0.52) * braid, cMask);

        float dPivot = length(wp - float2(cablePivotX, cablePivotY)) - 1.1;
        float pMask = 1.0 - smoothstep(-aa, aa, dPivot);
        bg = lerp(bg, float3(0.75, 0.52, 0.18), pMask);
    }

    float3 col = bg;

    if (wp.y >= kFloorY) {
        float bestSd, bestBev, aoF, shF;
        int bestIdx;
        float2 bestLoc;
        QueryScene(wp, pxWorld, bestSd, bestIdx, bestLoc, bestBev, aoF, shF);
        col *= shF;

        if (bestIdx >= 0 && bestSd < aa) {
            Body b = srBodies[bestIdx];
            float3 bodyCol = ShadeBody(b, wp, bestSd, bestLoc, bestBev, aoF);
            float cov = smoothstep(aa, -aa, bestSd);
            col = lerp(col, bodyCol, cov);

            // Optional mortar bond indicator on intact bricks
            if (showBonds != 0u && b.invMass > 0.0 && b.shape == 1u) {
                uint biBase = (uint)bestIdx * 4u;
                float minBd = 1e6;
                for (uint s = 0u; s < 4u; ++s) {
                    Bond bd = srBonds[biBase + s];
                    if (bd.target >= 0 && (uint)bd.target < count) {
                        float2 aPt = float2(b.x, b.y) + float2(b.cosA * bd.ax - b.sinA * bd.ay, b.sinA * bd.ax + b.cosA * bd.ay);
                        minBd = min(minBd, length(wp - aPt));
                    }
                }
                float mortarMask = 1.0 - smoothstep(0.03, 0.03 + aa, minBd);
                col = lerp(col, float3(0.95, 0.72, 0.36), mortarMask * 0.28 * cov);
            }
        }
    } else {
        // Architectural floor slab + lightweight cell-row mirror reflection
        float depth = (kFloorY - wp.y) / kFloorY;
        float3 floorBase = lerp(float3(0.11, 0.13, 0.17), float3(0.04, 0.05, 0.07), depth);
        float tile = abs(frac(wp.x / 8.0) - 0.5) * 8.0;
        float tMask = 1.0 - smoothstep(0.4, 1.4, tile / pxWorld);
        floorBase += float3(0.04, 0.05, 0.07) * tMask;

        if (floorReflect > 0.01) {
            float2 rWp = float2(wp.x, kFloorY + (kFloorY - wp.y) * 1.15);
            int rcx = clamp((int)floor(rWp.x * invCellSize), 0, (int)gridW - 1);
            int rcy = clamp((int)floor(rWp.y * invCellSize), 0, (int)gridH - 1);
            float rBestSd = 1e6; int rBestIdx = -1; float2 rBestLoc = float2(0.0, 0.0);
            for (int dx = -1; dx <= 1; ++dx) {
                int cx2 = rcx + dx;
                if (cx2 < 0 || cx2 >= (int)gridW) continue;
                uint j = srCellHead[(uint)(rcy * (int)gridW + cx2)];
                uint steps = 0u;
                while (j != 0xFFFFFFFFu && steps < 14u) {
                    Body b = srBodies[j];
                    float2 dp = rWp - float2(b.x, b.y);
                    if (dot(dp, dp) < (b.boundR + 0.2) * (b.boundR + 0.2)) {
                        float2 lp; float bev;
                        float sd = BodySDF(b, rWp, lp, bev);
                        if (sd < rBestSd) { rBestSd = sd; rBestIdx = (int)j; rBestLoc = lp; }
                    }
                    j = srBodyNext[j];
                    steps++;
                }
            }
            if (rBestIdx >= 0 && rBestSd < aa * 1.5) {
                float3 rCol = MaterialColor(srBodies[rBestIdx], rBestLoc) * 0.72;
                float rCov = smoothstep(aa * 1.5, -aa, rBestSd) * (1.0 - depth) * 0.45 * floorReflect;
                floorBase = lerp(floorBase, rCol, rCov);
            }
        }
        // Crisp floor lip highlight
        float lip = 1.0 - smoothstep(0.0, pxWorld * 2.2, kFloorY - wp.y);
        floorBase += float3(0.22, 0.26, 0.34) * lip;
        col = floorBase;
    }

    // Tank border highlight
    float dL = abs(fc.x - tankX0), dR = abs(fc.x - tankX1);
    float dT = abs(fc.y - tankY0), dB = abs(fc.y - tankY1);
    float dBorder = min(min(dL, dR), min(dT, dB));
    float borderAlpha = 1.0 - smoothstep(0.6, 2.0, dBorder);
    col = lerp(col, float3(0.85, 0.54, 0.20), borderAlpha * 0.55);

    // Interactive cursor ring / cannon aim / bomb flash
    if (cursorActive > 0.5) {
        float distRing = abs(length(wp - float2(cursorWx, cursorWy)) - cursorRadiusW) / pxWorld;
        float ring = 1.0 - smoothstep(0.6, 1.8, distRing);
        col = lerp(col, float3(1.0, 0.72, 0.28), ring * 0.72);
    }
    if (aimActive != 0u) {
        float dAim = DistSegment(wp, float2(aimX0, aimY0), float2(aimX1, aimY1)) / pxWorld;
        float aMask = 1.0 - smoothstep(0.8, 2.2, dAim);
        col = lerp(col, float3(1.0, 0.65, 0.20), aMask * 0.85);
    }
    if (bombFlash > 0.01) {
        float rShock = (1.0 - bombFlash) * bombRadius * 1.15;
        float dShock = abs(length(wp - float2(bombFlashX, bombFlashY)) - rShock) / pxWorld;
        float sMask = (1.0 - smoothstep(1.0, 4.5, dShock)) * bombFlash;
        col += float3(1.35, 0.68, 0.18) * sMask;
    }

    col = ACES(col);
    col = pow(col, 1.0 / 2.2);
    rwOut[id.xy] = float4(col, 1.0);
}
)";

// ---------------------------------------------------------------------------------------------------
// RigidBodyDemo Implementation
// ---------------------------------------------------------------------------------------------------
class RigidBodyDemo : public Demos::Demo {
public:
    const Demos::Info& GetInfo() const override
    {
        static const Demos::Info i{
            "rigidbody", "Rigid-Body Lab", "RB",
            "XPBD Rigid-Body & Destruction Sandbox: thousands of colliding blocks, spheres, and breakable mortar joints on D3D11 Compute and CPU SIMD.",
            Glass::kOrange
        };
        return i;
    }

    void Init(const Demos::Context& c) override
    {
        c_ = c;
        avail_[RigidK::kEngineGpu]    = true;
        avail_[RigidK::kEngineAvx512] = c.cpu && c.cpu->osAvx512 && c.cpu->avx512f;
        avail_[RigidK::kEngineAvx2]   = c.cpu && c.cpu->osAvx && c.cpu->avx2 && c.cpu->fma;
        avail_[RigidK::kEngineScalar] = true;

        // Cleanly probe optional PhysX 5 GPU DLLs once without bundling any PhysX SDK.
        ProbePhysXRuntime(physxProbe_);
        avail_[RigidK::kEnginePhysX] = false; // requires optional external PhysX 5 C-ABI adapter

        if (!cb_.Create(c.dev) || !timer_.Create(c.dev)) {
            gpuFailed_ = true;
            return;
        }
        AllocateCpuBuffers();
        if (!CreateSimBuffers()) {
            gpuFailed_ = true;
            return;
        }
        SetupBackends();

        shaders_.Start(c.dev, kHlsl, "rigidbody.hlsl", {
            { "CSClearGrid",     &csClearGrid_     },
            { "CSInsertGrid",    &csInsertGrid_    },
            { "CSIntegrate",     &csIntegrate_     },
            { "CSSolveBonds",    &csSolveBonds_    },
            { "CSSolveContacts", &csSolveContacts_ },
            { "CSRender",        &csRender_        },
        });
        needSeed_ = true;
    }

    void Shutdown() override
    {
        shaders_.Join();
        Demos::SafeRelease(csClearGrid_);
        Demos::SafeRelease(csInsertGrid_);
        Demos::SafeRelease(csIntegrate_);
        Demos::SafeRelease(csSolveBonds_);
        Demos::SafeRelease(csSolveContacts_);
        Demos::SafeRelease(csRender_);

        bodies_[0].Release();
        bodies_[1].Release();
        bonds_.Release();
        cellHead_.Release();
        bodyNext_.Release();
        largeIds_.Release();
        metaBuf_.Release();
        out_.Release();
        Demos::SafeRelease(stagingBodies_);
        Demos::SafeRelease(stagingBonds_);
        for (int i = 0; i < 4; ++i) Demos::SafeRelease(stagingMeta_[i]);
        cb_.Release();
        timer_.Release();

        ReleasePhysXRuntime(physxProbe_);
    }

    bool Ready() const override { return !gpuFailed_ && shaders_.Ready(); }
    const char* Status() const override
    {
        if (gpuFailed_) return "Rigid-Body Lab: D3D11 resource creation failed";
        if (shaders_.Failed()) {
            static std::string err;
            err = "Rigid-Body Lab: shader compile failed - " + shaders_.Error().substr(0, 200);
            return err.c_str();
        }
        return "Compiling Rigid-Body & Destruction shaders...";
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

        if (wantEngine_ != engine_ && avail_[wantEngine_]) SwitchEngine(wantEngine_);
        if (needSeed_) {
            SeedPreset(preset_);
            needSeed_ = false;
        }

        ComputeTankRect(a, rw, rh);
        HandleInput(a, rw, rh);

        if (bombFlash_ > 0.0f) {
            bombFlash_ = std::max(0.0f, bombFlash_ - a.dt * 2.8f);
        }

        if (a.paused && !a.refresh && hasFrame_ && !gpuDirty_) {
            return out_.srv;
        }

        bool stepped = false;
        if (!a.paused) {
            const float stepDt = std::min(a.dt, 0.033f);
            subAcc_ += stepDt * 60.0f * (float)substeps_;
            const int nSub = std::min((int)subAcc_, 14);
            subAcc_ -= (float)nSub;
            const float simSubDt = (1.0f / 60.0f) / (float)std::max(1, substeps_);

            if (nSub > 0) {
                RigidK::Params p = BuildParams(simSubDt);
                RigidK::StepStats st = {};
                if (backends_[engine_]) {
                    backends_[engine_]->Step(p, soa_, nSub, st);
                }
                if (st.substepMs > 0.0) {
                    lastSubMs_ = lastSubMs_ > 0.0 ? (lastSubMs_ * 0.70 + st.substepMs * 0.30) : st.substepMs;
                }
                if (engine_ != RigidK::kEngineGpu) {
                    lastChecksPerSub_ = st.contactChecks;
                    lastContacts_ = st.activeContacts;
                    lastBonds_ = st.activeBonds;
                }
                bombPending_ = false;
                stepped = true;
            }
        }
        const bool needRender = stepped || !hasFrame_ || a.refresh || gpuDirty_ || cursorActive_ || aimActive_ || (bombFlash_ > 0.0f);
        gpuDirty_ = false;

        if (needRender) {
            RenderFrame();
            hasFrame_ = true;
        }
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
                        preset_ = i;
                        hasGravityOverride_ = false;
                        needSeed_ = true;
                    }
                    Glass::Tip(kPresets[i].tip);
                }
                ImGui::EndCombo();
            }
            Glass::Tip("Select a rigid-body destruction or stacking preset.");

            Demos::ToolPalette("rbtool", &tool_, kToolGlyphs, kToolTips, 4, 4);
            Glass::SliderFloat("Tool radius", &toolRadius_, 4.0f, 28.0f, "%.1f m");
            Glass::Tip("Blast / Grab / Spawn brush radius (also adjustable with mouse wheel).");

            if (Glass::SliderFloat("Gravity", &gravity_, -10.0f, 80.0f, "%.1f m/s2")) {
                hasGravityOverride_ = true;
            }
            Glass::Tip("Vertical downward acceleration.");

            Glass::SliderInt("Bodies", &targetBodies_, 1000, RigidK::kMaxBodies, "%d");
            Glass::Tip("Target rigid-body count (1,000 - 16,384). Press Reset to rebuild at this count.");

            if (Glass::Button("Reset scenario", false, full)) Reset();
            Glass::Tip("Rebuild the active preset at the configured body count.");
        } else if (pane == Glass::kMain) {
            if (Glass::Section("PRESETS", true)) {
                const float gap = ImGui::GetStyle().ItemSpacing.x;
                const float bw = (full - gap) * 0.5f;
                for (int i = 0; i < kPresetCount; ++i) {
                    if (i % 2) ImGui::SameLine(0, gap);
                    ImGui::PushID(i);
                    const float w = (i == kPresetCount - 1 && (kPresetCount % 2)) ? full : bw;
                    if (Glass::Button(kPresets[i].name, preset_ == i, w)) {
                        preset_ = i;
                        hasGravityOverride_ = false;
                        needSeed_ = true;
                    }
                    Glass::Tip(kPresets[i].tip);
                    ImGui::PopID();
                }
            }
            if (Glass::Section("SIMULATION", true)) {
                Glass::SliderInt("Target bodies", &targetBodies_, 1000, RigidK::kMaxBodies, "%d");
                Glass::Tip("Rigid-body count spawned on Reset / preset change.");
                if (Glass::SliderFloat("Gravity", &gravity_, -10.0f, 80.0f, "%.1f")) {
                    hasGravityOverride_ = true;
                }
                Glass::Tip("Downward acceleration.");
                Glass::SliderInt("Substeps / frame", &substeps_, 2, 12, "%d");
                Glass::Tip("XPBD substeps per frame. Higher substeps keep tall towers rock-solid under heavy impacts.");
                if (Glass::More(2)) {
                    Glass::SliderInt("Solver iterations", &solverIters_, 1, 4, "%d");
                    Glass::Tip("Contact resolution passes per substep.");
                    Glass::SliderFloat("Damping", &damping_, 0.0f, 1.5f, "%.2f");
                    Glass::Tip("Linear air damping.");
                }
            }
            if (Glass::Section("MATERIALS & DESTRUCTION", true)) {
                Glass::SliderFloat("Mortar strength", &mortarStrength_, 0.2f, 2.5f, "%.2fx");
                Glass::Tip("Scales breakable mortar joint strain threshold before bricks fracture apart.");
                Glass::SliderFloat("Friction", &friction_, 0.05f, 1.0f, "%.2f");
                Glass::Tip("Static & dynamic Coulomb contact friction.");
                Glass::SliderFloat("Restitution", &restitution_, 0.0f, 0.90f, "%.2f");
                Glass::Tip("Elastic bounce coefficient on high-speed impacts.");
            }
        } else if (pane == Glass::kLook) {
            if (Glass::Section("APPEARANCE", true)) {
                static const char* kColorModes[3] = { "Masonry", "Stress", "Material" };
                Glass::Segmented("Color mode", &colorMode_, kColorModes, 3, full,
                                 "Masonry: realistic brick/limestone/iron palette; Stress: impact speed & strain heat; Material: body types.");
                Glass::SliderFloat("Bevel / AO", &aoStrength_, 0.0f, 1.8f, "%.2fx");
                Glass::Tip("Contact crevice ambient occlusion intensity.");
                Glass::SliderFloat("Floor reflection", &floorReflect_, 0.0f, 1.0f, "%.2f");
                Glass::Tip("Subtle architectural floor reflection strength.");
                if (Glass::More(2)) {
                    Glass::ToggleRow("Show mortar bonds", &showBonds_, true, "Highlight intact mortar anchors on bonded masonry.");
                    Glass::ToggleRow("Lab grid", &showGrid_, true, "Show subtle 10 m background measurement grid.");
                }
            }
        } else if (pane == Glass::kEngine) {
            if (Glass::Section("COMPUTE ENGINE", true)) {
                DrawEngineSelector(full);
                Demos::Readout("Active", "%s", kEngineLong[engine_]);
                const int thr = ActiveThreads();
                Demos::Readout("Execution", "%s",
                               engine_ == RigidK::kEngineGpu ? "GPU Compute"
                               : (std::to_string(thr) + (thr == 1 ? " CPU thread" : " CPU threads")).c_str());
                const double mchk = lastSubMs_ > 0.0005 ? (double)lastChecksPerSub_ / (lastSubMs_ * 1e3) : 0.0;
                Demos::Readout("Substep", "%.3f ms  (%.1f Mchecks/s)", lastSubMs_, mchk);
                Glass::Tip("Average compute time per XPBD substep and broadphase/narrowphase pair test throughput.");
                Demos::Readout("Active bonds", "%u", lastBonds_);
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
        io.Int("tool", tool_);
        io.Int("bodies", targetBodies_);
        io.Int("substeps", substeps_);
        io.Int("iters", solverIters_);
        io.Float("gravity", gravity_);
        io.Float("toolrad", toolRadius_);
        io.Float("damping", damping_);
        io.Float("mortar", mortarStrength_);
        io.Float("friction", friction_);
        io.Float("restitution", restitution_);
        io.Int("colormode", colorMode_);
        io.Float("ao", aoStrength_);
        io.Float("reflect", floorReflect_);
        io.Bool("bonds", showBonds_);
        io.Bool("grid", showGrid_);
        io.Bool("single", singleThread_);
        if (io.Loading()) {
            preset_ = std::clamp(preset_, 0, kPresetCount - 1);
            wantEngine_ = std::clamp(wantEngine_, 0, RigidK::kEngineCount - 1);
            if (!avail_[wantEngine_]) wantEngine_ = RigidK::kEngineGpu;
            tool_ = std::clamp(tool_, 0, 3);
            targetBodies_ = std::clamp(targetBodies_, 1000, RigidK::kMaxBodies);
            substeps_ = std::clamp(substeps_, 2, 12);
            solverIters_ = std::clamp(solverIters_, 1, 4);
            gravity_ = std::clamp(gravity_, -10.0f, 80.0f);
            toolRadius_ = std::clamp(toolRadius_, 4.0f, 28.0f);
            damping_ = std::clamp(damping_, 0.0f, 1.5f);
            mortarStrength_ = std::clamp(mortarStrength_, 0.2f, 2.5f);
            friction_ = std::clamp(friction_, 0.05f, 1.0f);
            restitution_ = std::clamp(restitution_, 0.0f, 0.90f);
            colorMode_ = std::clamp(colorMode_, 0, 2);
            aoStrength_ = std::clamp(aoStrength_, 0.0f, 1.8f);
            floorReflect_ = std::clamp(floorReflect_, 0.0f, 1.0f);
        }
    }

    void GetStats(Demos::Stats& s) const override
    {
        const double subMs = lastSubMs_;
        const double mchk = subMs > 0.0005 ? (double)lastChecksPerSub_ / (subMs * 1e3) : 0.0;
        char b0[48], b1[48], b2[48], b3[48];
        std::snprintf(b0, sizeof b0, "%.3f", subMs);
        std::snprintf(b1, sizeof b1, "%d", activeCount_);
        std::snprintf(b2, sizeof b2, "%.1f", mchk);
        if (engine_ == RigidK::kEngineGpu) {
            std::snprintf(b3, sizeof b3, "%s", kEngineShort[engine_]);
        } else {
            std::snprintf(b3, sizeof b3, "%s %dT", kEngineShort[engine_], ActiveThreads());
        }

        s.cards[0] = { "SUBSTEP", b0, "ms", "XPBD rigid-body compute time per substep." };
        s.cards[1] = { "BODIES", b1, "", "Active rigid bodies (spheres + OBB blocks)." };
        s.cards[2] = { "CONTACTS", b2, "Mchecks/s", "Broadphase + narrowphase contact pair checks per second." };
        s.cards[3] = { "ENGINE", b3, engine_ == RigidK::kEngineGpu ? "D3D11" : "CPU", "Active rigid-body physics backend." };
        s.history = (float)mchk;

        char cap[96];
        std::snprintf(cap, sizeof cap, "%s  \xC2\xB7  %u contacts  \xC2\xB7  %u bonds",
                      kPresets[preset_].name, lastContacts_, lastBonds_);
        s.capsule = cap;

        if (engine_ == RigidK::kEngineGpu) {
            s.subtitle = "Rigid-Body Lab  \xC2\xB7  D3D11 compute";
        } else {
            const int thr = ActiveThreads();
            s.subtitle = std::string("Rigid-Body Lab  \xC2\xB7  CPU ") + kEngineShort[engine_] +
                         " (" + std::to_string(thr) + (thr == 1 ? " thread)" : " threads)");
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
            bool isNum = !v.empty();
            for (char ch : v) if (!std::isdigit((unsigned char)ch)) { isNum = false; break; }
            if (isNum) {
                const int p = std::atoi(v.c_str());
                if (p >= 0 && p < kPresetCount) { preset_ = p; needSeed_ = true; }
            } else {
                for (int i = 0; i < kPresetCount; ++i) {
                    std::string pn = kPresets[i].name;
                    for (char& ch : pn) ch = (char)std::tolower((unsigned char)ch);
                    if (pn.find(lv) != std::string::npos) { preset_ = i; needSeed_ = true; break; }
                }
            }
        } else if (k == "engine") {
            int e = -1;
            if (lv == "gpu") e = RigidK::kEngineGpu;
            else if (lv == "scalar") e = RigidK::kEngineScalar;
            else if (lv == "avx2") e = RigidK::kEngineAvx2;
            else if (lv == "avx512" || lv == "avx-512") e = RigidK::kEngineAvx512;
            else if (lv == "physx") e = RigidK::kEnginePhysX;
            if (e >= 0 && avail_[e]) wantEngine_ = e;
        } else if (k == "bodies") {
            targetBodies_ = std::clamp(std::atoi(v.c_str()), 1000, RigidK::kMaxBodies);
            needSeed_ = true;
        } else if (k == "gravity") {
            gravity_ = std::clamp((float)std::atof(v.c_str()), -10.0f, 80.0f);
            hasGravityOverride_ = true;
        } else if (k == "substeps") {
            substeps_ = std::clamp(std::atoi(v.c_str()), 2, 12);
        } else if (k == "threads") {
            singleThread_ = (std::atoi(v.c_str()) == 1);
        }
    }

private:
    static constexpr int kMaxCpuThreads = 16;

    // -----------------------------------------------------------------------------------------------
    // Pluggable Backend Adapters (GPU, CPU SIMD Tiers, Optional PhysX Probe)
    // -----------------------------------------------------------------------------------------------
    class GpuComputeBackend final : public RigidK::RigidBackend {
    public:
        explicit GpuComputeBackend(RigidBodyDemo* owner) : o_(owner) {}
        RigidK::EngineId Id() const override { return RigidK::kEngineGpu; }
        const char* ShortName() const override { return "GPU"; }
        const char* FullName() const override { return kEngineLong[RigidK::kEngineGpu]; }
        bool Available() const override { return o_->avail_[RigidK::kEngineGpu]; }
        const char* UnavailableReason() const override { return "D3D11 compute unavailable"; }
        bool Step(const RigidK::Params& p, RigidK::StateSoA&, int nSub, RigidK::StepStats& out) override
        {
            o_->StepGpuInternal(p, nSub, out);
            return true;
        }
    private:
        RigidBodyDemo* o_;
    };

    class CpuSimdBackend final : public RigidK::RigidBackend {
    public:
        CpuSimdBackend(RigidBodyDemo* owner, RigidK::EngineId id) : o_(owner), id_(id) {}
        RigidK::EngineId Id() const override { return id_; }
        const char* ShortName() const override { return kEngineShort[id_]; }
        const char* FullName() const override { return kEngineLong[id_]; }
        bool Available() const override { return o_->avail_[id_]; }
        const char* UnavailableReason() const override {
            return id_ == RigidK::kEngineAvx512 ? "CPU AVX-512F unavailable on this machine."
                                                : "CPU AVX2 + FMA unavailable on this machine.";
        }
        bool Step(const RigidK::Params& p, RigidK::StateSoA& soa, int nSub, RigidK::StepStats& out) override
        {
            o_->StepCpuInternal(id_, p, soa, nSub, out);
            return true;
        }
    private:
        RigidBodyDemo* o_;
        RigidK::EngineId id_;
    };

    class PhysXProbeBackend final : public RigidK::RigidBackend {
    public:
        explicit PhysXProbeBackend(RigidBodyDemo* owner) : o_(owner) {}
        RigidK::EngineId Id() const override { return RigidK::kEnginePhysX; }
        const char* ShortName() const override { return "PhysX"; }
        const char* FullName() const override { return kEngineLong[RigidK::kEnginePhysX]; }
        bool Available() const override { return o_->avail_[RigidK::kEnginePhysX]; }
        const char* UnavailableReason() const override {
            return o_->physxProbe_.status.empty()
                ? "Optional PhysX 5 DLLs not found — built-in zero-dependency GPU/SIMD solver active"
                : o_->physxProbe_.status.c_str();
        }
        bool Step(const RigidK::Params&, RigidK::StateSoA&, int, RigidK::StepStats&) override { return false; }
    private:
        RigidBodyDemo* o_;
    };

    void SetupBackends()
    {
        backends_[RigidK::kEngineGpu]    = std::make_unique<GpuComputeBackend>(this);
        backends_[RigidK::kEngineAvx512] = std::make_unique<CpuSimdBackend>(this, RigidK::kEngineAvx512);
        backends_[RigidK::kEngineAvx2]   = std::make_unique<CpuSimdBackend>(this, RigidK::kEngineAvx2);
        backends_[RigidK::kEngineScalar] = std::make_unique<CpuSimdBackend>(this, RigidK::kEngineScalar);
        backends_[RigidK::kEnginePhysX]  = std::make_unique<PhysXProbeBackend>(this);
    }

    int ActiveThreads() const
    {
        if (singleThread_ || !c_.pool) return 1;
        return std::clamp(c_.pool->Threads(), 1, kMaxCpuThreads);
    }

    void AllocateCpuBuffers()
    {
        const int cap = RigidK::kMaxBodies + 32;
        x_.resize(cap, 0.0f);         y_.resize(cap, 0.0f);         theta_.resize(cap, 0.0f);
        prevX_.resize(cap, 0.0f);     prevY_.resize(cap, 0.0f);     prevTheta_.resize(cap, 0.0f);
        vx_.resize(cap, 0.0f);        vy_.resize(cap, 0.0f);        omega_.resize(cap, 0.0f);
        cosA_.resize(cap, 1.0f);      sinA_.resize(cap, 0.0f);
        hx_.resize(cap, 0.5f);        hy_.resize(cap, 0.5f);        boundR_.resize(cap, 0.7f);
        invMass_.resize(cap, 1.0f);   invInertia_.resize(cap, 1.0f);
        stress_.resize(cap, 0.0f);
        bounceVx_.resize(cap, 0.0f);  bounceVy_.resize(cap, 0.0f);  bounceCnt_.resize(cap, 0.0f);
        shape_.resize(cap, 0u);       mat_.resize(cap, 0u);         seed_.resize(cap, 0u);
        isLarge_.resize(cap, 0u);     cell_.resize(cap, 0);

        const int bCap = cap * RigidK::kBondsPerBody;
        bondTarget_.resize(bCap, -1);
        bondAx_.resize(bCap, 0.0f);   bondAy_.resize(bCap, 0.0f);
        bondBx_.resize(bCap, 0.0f);   bondBy_.resize(bCap, 0.0f);
        bondRestTh_.resize(bCap, 0.0f);

        soa_.x = x_.data();           soa_.y = y_.data();           soa_.theta = theta_.data();
        soa_.prevX = prevX_.data();   soa_.prevY = prevY_.data();   soa_.prevTheta = prevTheta_.data();
        soa_.vx = vx_.data();         soa_.vy = vy_.data();         soa_.omega = omega_.data();
        soa_.cosA = cosA_.data();     soa_.sinA = sinA_.data();
        soa_.hx = hx_.data();         soa_.hy = hy_.data();         soa_.boundR = boundR_.data();
        soa_.invMass = invMass_.data(); soa_.invInertia = invInertia_.data();
        soa_.stress = stress_.data();
        soa_.bounceVx = bounceVx_.data(); soa_.bounceVy = bounceVy_.data(); soa_.bounceCnt = bounceCnt_.data();
        soa_.shape = shape_.data();   soa_.mat = mat_.data();       soa_.seed = seed_.data();
        soa_.isLarge = isLarge_.data(); soa_.cell = cell_.data();
        soa_.bondTarget = bondTarget_.data();
        soa_.bondAx = bondAx_.data(); soa_.bondAy = bondAy_.data();
        soa_.bondBx = bondBx_.data(); soa_.bondBy = bondBy_.data();
        soa_.bondRestTh = bondRestTh_.data();

        auto allocSorted = [&](SortedMem& m, SortedK& k, int nCap) {
            m.x.resize(nCap); m.y.resize(nCap); m.cosA.resize(nCap); m.sinA.resize(nCap);
            m.hx.resize(nCap); m.hy.resize(nCap); m.boundR.resize(nCap);
            m.vx.resize(nCap); m.vy.resize(nCap); m.omega.resize(nCap);
            m.invMass.resize(nCap); m.invInertia.resize(nCap);
            m.shape.resize(nCap); m.origIdx.resize(nCap);
            k.x = m.x.data(); k.y = m.y.data(); k.cosA = m.cosA.data(); k.sinA = m.sinA.data();
            k.hx = m.hx.data(); k.hy = m.hy.data(); k.boundR = m.boundR.data();
            k.vx = m.vx.data(); k.vy = m.vy.data(); k.omega = m.omega.data();
            k.invMass = m.invMass.data(); k.invInertia = m.invInertia.data();
            k.shape = m.shape.data(); k.origIdx = m.origIdx.data();
        };
        allocSorted(sortedMem_, sorted_, cap);
        allocSorted(largeMem_, large_, RigidK::kMaxLarge + 32);

        cellCount_.resize(RigidK::kMaxCells + 16, 0);
        cellStart_.resize(RigidK::kMaxCells + 16, 0);
        cellEnd_.resize(RigidK::kMaxCells + 16, 0);
        sorted_.cellStart = cellStart_.data();
        sorted_.cellEnd   = cellEnd_.data();
        sortedOfOrig_.resize(cap, 0);

        gpuBodyScratch_.resize(RigidK::kMaxBodies);
        gpuBondScratch_.resize(RigidK::kMaxBodies * RigidK::kBondsPerBody);
    }

    bool CreateSimBuffers()
    {
        if (!bodies_[0].Create(c_.dev, sizeof(GpuBody), RigidK::kMaxBodies)) return false;
        if (!bodies_[1].Create(c_.dev, sizeof(GpuBody), RigidK::kMaxBodies)) return false;
        if (!bonds_.Create(c_.dev, sizeof(GpuBond), RigidK::kMaxBodies * RigidK::kBondsPerBody)) return false;
        if (!cellHead_.Create(c_.dev, sizeof(uint32_t), RigidK::kMaxCells)) return false;
        if (!bodyNext_.Create(c_.dev, sizeof(uint32_t), RigidK::kMaxBodies)) return false;
        if (!largeIds_.Create(c_.dev, sizeof(uint32_t), RigidK::kMaxLarge)) return false;
        if (!metaBuf_.Create(c_.dev, sizeof(uint32_t), 4)) return false;

        D3D11_BUFFER_DESC sd = {};
        sd.ByteWidth = (UINT)(sizeof(GpuBody) * RigidK::kMaxBodies);
        sd.Usage = D3D11_USAGE_STAGING;
        sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        if (FAILED(c_.dev->CreateBuffer(&sd, nullptr, &stagingBodies_))) return false;

        sd.ByteWidth = (UINT)(sizeof(GpuBond) * RigidK::kMaxBodies * RigidK::kBondsPerBody);
        if (FAILED(c_.dev->CreateBuffer(&sd, nullptr, &stagingBonds_))) return false;

        D3D11_BUFFER_DESC md = {};
        md.ByteWidth = 16;
        md.Usage = D3D11_USAGE_STAGING;
        md.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        for (int i = 0; i < 4; ++i) {
            if (FAILED(c_.dev->CreateBuffer(&md, nullptr, &stagingMeta_[i]))) return false;
        }
        return true;
    }

    bool CreateRenderTargets(int w, int h)
    {
        out_.Release();
        return out_.Create(c_.dev, w, h, DXGI_FORMAT_R8G8B8A8_UNORM);
    }

    void ComputeTankRect(const Demos::FrameArgs& a, int rw, int rh)
    {
        const float sx0 = a.safe.x0 * (float)rw / (float)std::max(1, a.width);
        const float sy0 = a.safe.y0 * (float)rh / (float)std::max(1, a.height);
        const float sx1 = a.safe.x1 * (float)rw / (float)std::max(1, a.width);
        const float sy1 = a.safe.y1 * (float)rh / (float)std::max(1, a.height);

        const float sw = std::max(64.0f, sx1 - sx0);
        const float sh = std::max(64.0f, sy1 - sy0);
        const float pad = std::min(sw, sh) * 0.03f;
        const float aw = std::max(32.0f, sw - 2.0f * pad);
        const float ah = std::max(32.0f, sh - 2.0f * pad);

        const float tankAspect = RigidK::kWorldW / RigidK::kWorldH;
        float tw = aw;
        float th = aw / tankAspect;
        if (th > ah) {
            th = ah;
            tw = ah * tankAspect;
        }
        const float cx = 0.5f * (sx0 + sx1);
        const float cy = 0.5f * (sy0 + sy1);
        tankX0_ = cx - 0.5f * tw;
        tankY0_ = cy - 0.5f * th;
        tankX1_ = cx + 0.5f * tw;
        tankY1_ = cy + 0.5f * th;
    }

    void HandleInput(const Demos::FrameArgs& a, int rw, int rh)
    {
        cursorActive_ = false;
        grabActive_ = false;
        aimActive_ = false;

        if (!a.input.hover) {
            aimDragging_ = false;
            return;
        }

        if (a.input.wheel != 0.0f) {
            toolRadius_ = std::clamp(toolRadius_ + a.input.wheel * 1.5f, 4.0f, 28.0f);
        }

        const float px = a.input.u * (float)rw;
        const float py = a.input.v * (float)rh;
        const float tw = std::max(1.0f, tankX1_ - tankX0_);
        const float th = std::max(1.0f, tankY1_ - tankY0_);
        const float wx = (px - tankX0_) / tw * RigidK::kWorldW;
        const float wy = (1.0f - (py - tankY0_) / th) * RigidK::kWorldH;

        if (wx >= 0.0f && wx <= RigidK::kWorldW && wy >= 0.0f && wy <= RigidK::kWorldH) {
            cursorActive_ = true;
            cursorWx_ = wx;
            cursorWy_ = wy;
        }

        if (tool_ == kToolCannon) {
            if (a.input.pressed[0] && cursorActive_) {
                aimDragging_ = true;
                aimStartX_ = wx;
                aimStartY_ = wy;
            }
            if (aimDragging_ && a.input.down[0]) {
                aimActive_ = true;
                aimX0_ = aimStartX_;
                aimY0_ = aimStartY_;
                aimX1_ = wx;
                aimY1_ = wy;
            }
            if (aimDragging_ && a.input.released[0]) {
                aimDragging_ = false;
                float dx = wx - aimStartX_, dy = wy - aimStartY_;
                float len = std::sqrt(dx * dx + dy * dy);
                float dirX = 1.0f, dirY = 0.0f, speed = 78.0f;
                if (len > 1.5f) {
                    dirX = dx / len;
                    dirY = dy / len;
                    speed = std::clamp(len * 4.0f, 35.0f, 115.0f);
                } else {
                    // Single click: fire from left edge toward cursor!
                    const float sx = RigidK::kWallMargin + 6.0f;
                    const float sy = std::clamp(aimStartY_, 12.0f, RigidK::kWorldH - 12.0f);
                    dx = aimStartX_ - sx;
                    dy = aimStartY_ - sy;
                    len = std::sqrt(dx * dx + dy * dy + 1e-4f);
                    dirX = dx / len; dirY = dy / len;
                    aimStartX_ = sx; aimStartY_ = sy;
                }
                FireCannonball(aimStartX_, aimStartY_, dirX * speed, dirY * speed);
                gpuDirty_ = true;
            }
        } else if (tool_ == kToolBomb) {
            if (a.input.pressed[0] && cursorActive_) {
                TriggerBomb(wx, wy);
                gpuDirty_ = true;
            }
        } else if (tool_ == kToolSpawn) {
            if (a.input.down[0] && cursorActive_) {
                SpawnBrush(wx, wy);
                gpuDirty_ = true;
            }
        } else if (tool_ == kToolGrab) {
            if (a.input.down[0] && cursorActive_) {
                grabActive_ = true;
                grabX_ = wx;
                grabY_ = wy;
            }
        }
    }

    int AddBody(float x, float y, float theta, float vx, float vy, float omega,
                float hx, float hy, uint32_t shape, uint32_t mat, float density, bool isStatic = false)
    {
        const int idx = activeCount_ < RigidK::kMaxBodies ? activeCount_++ : (spawnCursor_++ % RigidK::kMaxBodies);
        const float r = (shape == RigidK::kShapeSphere) ? hx : std::sqrt(hx * hx + hy * hy);
        const float area = (shape == RigidK::kShapeSphere) ? (3.14159265f * hx * hx) : (4.0f * hx * hy);
        const float mass = isStatic ? 0.0f : std::max(0.15f, area * density);
        const float invM = isStatic ? 0.0f : (1.0f / mass);
        const float inertia = isStatic ? 0.0f
            : (shape == RigidK::kShapeSphere ? (0.5f * mass * hx * hx) : (mass * (4.0f * hx * hx + 4.0f * hy * hy) / 12.0f));
        const float invI = isStatic ? 0.0f : (1.0f / std::max(0.01f, inertia));

        rngState_ = rngState_ * 1664525u + 1013904223u;
        x_[idx] = x; y_[idx] = y; theta_[idx] = theta;
        prevX_[idx] = x; prevY_[idx] = y; prevTheta_[idx] = theta;
        vx_[idx] = vx; vy_[idx] = vy; omega_[idx] = omega;
        cosA_[idx] = std::cos(theta); sinA_[idx] = std::sin(theta);
        hx_[idx] = hx; hy_[idx] = hy; boundR_[idx] = r;
        invMass_[idx] = invM; invInertia_[idx] = invI;
        stress_[idx] = 0.0f;
        bounceVx_[idx] = 0.0f; bounceVy_[idx] = 0.0f; bounceCnt_[idx] = 0.0f;
        shape_[idx] = shape; mat_[idx] = mat; seed_[idx] = rngState_ ^ (uint32_t)idx;
        isLarge_[idx] = (isStatic || r > 0.48f * cellSize_) ? 1u : 0u;
        for (int s = 0; s < RigidK::kBondsPerBody; ++s) {
            bondTarget_[idx * RigidK::kBondsPerBody + s] = -1;
        }
        return idx;
    }

    void LinkBond(int a, int b, float lax, float lay, float lbx, float lby)
    {
        if (a < 0 || b < 0 || a == b) return;
        auto addDir = [&](int from, int to, float ax, float ay, float bx, float by) {
            for (int s = 0; s < RigidK::kBondsPerBody; ++s) {
                const int bi = from * RigidK::kBondsPerBody + s;
                if (bondTarget_[bi] < 0) {
                    bondTarget_[bi] = to;
                    bondAx_[bi] = ax; bondAy_[bi] = ay;
                    bondBx_[bi] = bx; bondBy_[bi] = by;
                    bondRestTh_[bi] = theta_[to] - theta_[from];
                    break;
                }
            }
        };
        addDir(a, b, lax, lay, lbx, lby);
        addDir(b, a, lbx, lby, lax, lay);
    }

    void FireCannonball(float wx, float wy, float vx, float vy)
    {
        const float r = 2.6f;
        int slot = -1;
        if (activeCount_ < RigidK::kMaxBodies) {
            slot = activeCount_;
        } else {
            // Recycle a non-static non-cable body
            for (int k = 0; k < activeCount_; ++k) {
                int cand = (spawnCursor_ + k) % activeCount_;
                if (invMass_[cand] > 0.0f && (!hasCable_ || cand != cableBody_)) {
                    slot = cand;
                    spawnCursor_ = (cand + 1) % activeCount_;
                    break;
                }
            }
        }
        if (slot < 0) return;
        if (slot == activeCount_) activeCount_++;

        const float mass = 3.14159265f * r * r * 14.0f;
        const float invM = 1.0f / mass;
        const float invI = 1.0f / (0.5f * mass * r * r);
        rngState_ = rngState_ * 1664525u + 1013904223u;

        x_[slot] = std::clamp(wx, 5.0f, RigidK::kWorldW - 5.0f);
        y_[slot] = std::clamp(wy, 5.0f, RigidK::kWorldH - 5.0f);
        theta_[slot] = 0.0f;
        prevX_[slot] = x_[slot]; prevY_[slot] = y_[slot]; prevTheta_[slot] = 0.0f;
        vx_[slot] = vx; vy_[slot] = vy; omega_[slot] = 4.5f;
        cosA_[slot] = 1.0f; sinA_[slot] = 0.0f;
        hx_[slot] = r; hy_[slot] = r; boundR_[slot] = r;
        invMass_[slot] = invM; invInertia_[slot] = invI;
        stress_[slot] = 0.8f;
        shape_[slot] = RigidK::kShapeSphere; mat_[slot] = RigidK::kMatIron;
        seed_[slot] = rngState_; isLarge_[slot] = 1u;
        for (int s = 0; s < RigidK::kBondsPerBody; ++s) bondTarget_[slot * 4 + s] = -1;

        if (engine_ == RigidK::kEngineGpu) {
            UploadSingleBodyToGpu(slot);
        }
    }

    void TriggerBomb(float wx, float wy)
    {
        bombFlash_ = 1.0f;
        bombFlashX_ = wx;
        bombFlashY_ = wy;
        if (engine_ == RigidK::kEngineGpu) {
            bombPending_ = true;
            bombX_ = wx; bombY_ = wy;
        } else {
            const float rad = toolRadius_ * 1.4f;
            const float rad2 = rad * rad;
            const float imp = 75.0f;
            for (int i = 0; i < activeCount_; ++i) {
                if (invMass_[i] <= 0.0f) continue;
                const float dx = x_[i] - wx, dy = y_[i] - wy;
                const float d2 = dx * dx + dy * dy;
                if (d2 < rad2) {
                    const float d = std::sqrt(std::max(d2, 1e-4f));
                    const float fall = 1.0f - d / std::max(rad, 0.5f);
                    const float vImp = imp * fall * fall;
                    vx_[i] += (dx / d) * vImp;
                    vy_[i] += (dy / d) * vImp + vImp * 0.25f;
                    omega_[i] += ((float)(seed_[i] & 255u) / 255.0f - 0.5f) * vImp * 0.6f;
                    stress_[i] = std::max(stress_[i], fall);
                }
            }
        }
    }

    void SpawnBrush(float wx, float wy)
    {
        const int batch = 8;
        const float brickScale = std::clamp(std::sqrt(4000.0f / (float)targetBodies_), 0.5f, 1.8f);
        for (int k = 0; k < batch; ++k) {
            rngState_ = rngState_ * 1664525u + 1013904223u;
            const float ang = ((float)(rngState_ & 0xFFFFu) / 65536.0f) * 6.2831853f;
            rngState_ = rngState_ * 1664525u + 1013904223u;
            const float rr = std::sqrt((float)(rngState_ & 0xFFFFu) / 65536.0f) * toolRadius_ * 0.45f;
            const float sx = std::clamp(wx + std::cos(ang) * rr, 4.0f, RigidK::kWorldW - 4.0f);
            const float sy = std::clamp(wy + std::sin(ang) * rr, 4.0f, RigidK::kWorldH - 4.0f);
            const bool isSph = (k % 3 == 0);
            const float hx = (isSph ? 0.52f : 0.72f) * brickScale;
            const float hy = (isSph ? 0.52f : 0.38f) * brickScale;
            const uint32_t m = isSph ? RigidK::kMatGranite : ((k % 2) ? RigidK::kMatBrick : RigidK::kMatLimestone);

            int slot = -1;
            if (activeCount_ < RigidK::kMaxBodies) slot = activeCount_;
            else {
                for (int t = 0; t < 32; ++t) {
                    int cand = (spawnCursor_++) % activeCount_;
                    if (invMass_[cand] > 0.0f && (!hasCable_ || cand != cableBody_)) { slot = cand; break; }
                }
            }
            if (slot < 0) continue;
            if (slot == activeCount_) activeCount_++;

            const float r = isSph ? hx : std::sqrt(hx * hx + hy * hy);
            const float area = isSph ? 3.14159f * hx * hx : 4.0f * hx * hy;
            const float mass = std::max(0.15f, area * 1.4f);
            x_[slot] = sx; y_[slot] = sy; theta_[slot] = ang * 0.15f;
            prevX_[slot] = sx; prevY_[slot] = sy; prevTheta_[slot] = theta_[slot];
            vx_[slot] = 0.0f; vy_[slot] = -4.0f; omega_[slot] = 0.0f;
            cosA_[slot] = std::cos(theta_[slot]); sinA_[slot] = std::sin(theta_[slot]);
            hx_[slot] = hx; hy_[slot] = hy; boundR_[slot] = r;
            invMass_[slot] = 1.0f / mass;
            invInertia_[slot] = 1.0f / (isSph ? 0.5f * mass * hx * hx : mass * (4.0f * hx * hx + 4.0f * hy * hy) / 12.0f);
            stress_[slot] = 0.0f;
            shape_[slot] = isSph ? RigidK::kShapeSphere : RigidK::kShapeBox;
            mat_[slot] = m; seed_[slot] = rngState_;
            isLarge_[slot] = (r > 0.48f * cellSize_) ? 1u : 0u;
            for (int s = 0; s < RigidK::kBondsPerBody; ++s) bondTarget_[slot * 4 + s] = -1;

            if (engine_ == RigidK::kEngineGpu) UploadSingleBodyToGpu(slot);
        }
    }

    void UploadSingleBodyToGpu(int slot)
    {
        GpuBody gb = PackGpuBody(slot);
        D3D11_BOX box = { (UINT)(slot * sizeof(GpuBody)), 0, 0, (UINT)((slot + 1) * sizeof(GpuBody)), 1, 1 };
        c_.ctx->UpdateSubresource(bodies_[gpuCur_].buf, 0, &box, &gb, 0, 0);
        GpuBond emptyBonds[4] = {};
        for (int s = 0; s < 4; ++s) emptyBonds[s].target = -1;
        D3D11_BOX bbox = { (UINT)(slot * 4 * sizeof(GpuBond)), 0, 0, (UINT)((slot + 1) * 4 * sizeof(GpuBond)), 1, 1 };
        c_.ctx->UpdateSubresource(bonds_.buf, 0, &bbox, emptyBonds, 0, 0);
    }

    void SeedPreset(int pIdx)
    {
        preset_ = std::clamp(pIdx, 0, kPresetCount - 1);
        activeCount_ = 0;
        spawnCursor_ = 0;
        hasCable_ = false;
        cableBody_ = 0;
        bombPending_ = false;
        bombFlash_ = 0.0f;
        rngState_ = 0x2468ACE1u + (uint32_t)preset_ * 7919u;

        if (!hasGravityOverride_) {
            gravity_ = kPresets[preset_].defaultGravity;
        }

        // Scale brick/boulder dimensions smoothly so 1,000..16,000 bodies fill the same architectural footprint
        const float scale = std::clamp(std::sqrt(4000.0f / (float)targetBodies_), 0.48f, 2.0f);
        cellSize_ = std::clamp(2.2f * scale, 1.0f, 5.0f);
        gridW_ = std::clamp((int)std::ceil(RigidK::kWorldW / cellSize_), 32, RigidK::kMaxGridW);
        gridH_ = std::clamp((int)std::ceil(RigidK::kWorldH / cellSize_), 18, RigidK::kMaxGridH);
        cellSize_ = RigidK::kWorldW / (float)gridW_;

        auto next01 = [&]() -> float {
            rngState_ = rngState_ * 1664525u + 1013904223u;
            return (float)(rngState_ >> 8) * (1.0f / 16777216.0f);
        };

        auto buildBondedWall = [&](float x0, float y0, int cols, int rows, float bw, float bh,
                                   uint32_t matA, uint32_t matB, bool stagger, float vx0, float vy0) {
            std::vector<int> grid(rows * cols, -1);
            const float hx = bw * 0.495f, hy = bh * 0.495f;
            for (int r = 0; r < rows && activeCount_ < targetBodies_; ++r) {
                const float xShift = (stagger && (r & 1)) ? (bw * 0.5f) : 0.0f;
                for (int c = 0; c < cols && activeCount_ < targetBodies_; ++c) {
                    const float cx = x0 + ((float)c + 0.5f) * bw + xShift;
                    const float cy = y0 + ((float)r + 0.5f) * bh;
                    if (cx - hx < RigidK::kWallMargin + 0.2f || cx + hx > RigidK::kWorldW - RigidK::kWallMargin - 0.2f) continue;
                    if (cy + hy > RigidK::kWorldH - RigidK::kWallMargin - 0.2f) continue;
                    const uint32_t m = ((r % 4) == 0) ? matB : matA;
                    const int id = AddBody(cx, cy, 0.0f, vx0, vy0, 0.0f, hx, hy, RigidK::kShapeBox, m, 1.5f);
                    grid[r * cols + c] = id;
                    if (c > 0 && grid[r * cols + c - 1] >= 0) {
                        LinkBond(grid[r * cols + c - 1], id, hx, 0.0f, -hx, 0.0f);
                    }
                    if (r > 0 && grid[(r - 1) * cols + c] >= 0) {
                        LinkBond(grid[(r - 1) * cols + c], id, -xShift * 0.5f, hy, -xShift * 0.5f, -hy);
                    }
                }
            }
        };

        if (preset_ == 0) {
            // Wrecking Ball: massive iron ball swinging into a stiff, tall bonded masonry citadel
            const float cScale = std::clamp(std::sqrt(3350.0f / (float)std::max(1000, targetBodies_)), 0.45f, 2.0f);
            const float bw = 1.32f * cScale;
            const float bh = 0.78f * cScale;
            const int colsL = std::max(8, (int)(18.0f / bw));
            const int rowsL = std::max(14, (int)(48.0f / bh));
            const int colsM = std::max(10, (int)(24.0f / bw));
            const int rowsM = std::max(12, (int)(36.0f / bh));
            const int colsR = std::max(8, (int)(20.0f / bw));
            const int rowsR = std::max(16, (int)(54.0f / bh));

            // Left tower, central bridge/keep, right citadel (all running-bond staggered for rock-solid vertical support)
            const float xL = 74.0f;
            const float xM = xL + (float)colsL * bw + 0.6f;
            const float xR = xM + (float)colsM * bw + 0.6f;
            buildBondedWall(xL, RigidK::kFloorY, colsL, rowsL, bw, bh, RigidK::kMatBrick, RigidK::kMatLimestone, true, 0.0f, 0.0f);
            buildBondedWall(xM, RigidK::kFloorY, colsM, rowsM, bw, bh, RigidK::kMatLimestone, RigidK::kMatBrick, true, 0.0f, 0.0f);
            buildBondedWall(xR, RigidK::kFloorY, colsR, rowsR, bw, bh, RigidK::kMatBrick, RigidK::kMatLimestone, true, 0.0f, 0.0f);

            // Battlement turrets atop keep to hit targetBodies_ cleanly
            if (activeCount_ < targetBodies_ - 1) {
                const int rem = (targetBodies_ - 1) - activeCount_;
                const int tCols = std::max(6, colsM);
                const int tRows = std::max(1, rem / tCols + 1);
                buildBondedWall(xM, RigidK::kFloorY + (float)rowsM * bh, tCols, tRows, bw, bh,
                                RigidK::kMatBrick, RigidK::kMatLimestone, true, 0.0f, 0.0f);
            }

            // Massive iron wrecking ball suspended from crane pivot (72, 86)
            cablePivotX_ = 72.0f;
            cablePivotY_ = 86.0f;
            cableLen_ = 46.0f;
            hasCable_ = true;
            const float ballX = 27.0f, ballY = 74.0f;
            cableBody_ = AddBody(ballX, ballY, 0.0f, 28.0f, -18.0f, -1.2f,
                                 6.4f, 6.4f, RigidK::kShapeSphere, RigidK::kMatIron, 42.0f);
            isLarge_[cableBody_] = 1u;
        } else if (preset_ == 1) {
            // Tower Collapse: tall skyscraper with base shear instability + fractured core
            const float bw = 1.55f * scale;
            const float bh = 0.85f * scale;
            const int cols = std::max(14, (int)(54.0f / bw));
            const int rows = std::max(24, (int)(74.0f / bh));

            std::vector<int> grid(rows * cols, -1);
            const float x0 = 53.0f;
            const float hx = bw * 0.495f, hy = bh * 0.495f;
            for (int r = 0; r < rows && activeCount_ < targetBodies_; ++r) {
                const bool isSlab = (r % 6 == 5);
                for (int c = 0; c < cols && activeCount_ < targetBodies_; ++c) {
                    // Leave architectural window bays on non-slab floors
                    if (!isSlab && (c % 5 == 2 || c % 5 == 3) && r > 3 && r < rows - 2) continue;
                    const float cx = x0 + ((float)c + 0.5f) * bw;
                    const float cy = RigidK::kFloorY + ((float)r + 0.5f) * bh;
                    // Seismic shear wave at bottom stories triggers dramatic tilt & pancaking
                    const float vxInit = (r < 6) ? (14.0f - (float)c * 0.25f) : ((r > rows / 2) ? -6.5f : 0.0f);
                    const uint32_t m = isSlab ? RigidK::kMatLimestone : ((c % 5 == 0) ? RigidK::kMatSteel : RigidK::kMatBrick);
                    const int id = AddBody(cx, cy, 0.0f, vxInit, 0.0f, 0.0f, hx, hy, RigidK::kShapeBox, m, isSlab ? 1.8f : 1.4f);
                    grid[r * cols + c] = id;
                    if (c > 0 && grid[r * cols + c - 1] >= 0) {
                        LinkBond(grid[r * cols + c - 1], id, hx, 0.0f, -hx, 0.0f);
                    }
                    // Break vertical bonds in lower-left demolition blast zone so tower buckles immediately
                    if (r > 0 && grid[(r - 1) * cols + c] >= 0 && !(r == 4 && c < cols / 2)) {
                        LinkBond(grid[(r - 1) * cols + c], id, 0.0f, hy, 0.0f, -hy);
                    }
                }
            }
            while (activeCount_ < targetBodies_) {
                const float rx = x0 + 2.0f + next01() * 50.0f;
                const float ry = RigidK::kFloorY + 60.0f + next01() * 20.0f;
                AddBody(rx, ry, next01() * 0.5f, 0.0f, -4.0f, 0.0f,
                        0.6f * scale, 0.4f * scale, RigidK::kShapeBox, RigidK::kMatBrick, 1.4f);
            }
        } else if (preset_ == 2) {
            // Rock Avalanche: staggered static steel/granite chutes + hopper baffle for continuous cascade
            AddBody(44.0f, 56.0f, -0.22f, 0, 0, 0, 40.0f, 1.3f, RigidK::kShapeBox, RigidK::kMatSteel, 0.0f, true);
            // Upper hopper baffle creates a throttled rock-crusher chute so boulders pour continuously
            AddBody(62.0f, 66.5f, -0.26f, 0, 0, 0, 18.0f, 1.2f, RigidK::kShapeBox, RigidK::kMatSteel, 0.0f, true);
            AddBody(108.0f, 34.0f,  0.19f, 0, 0, 0, 44.0f, 1.3f, RigidK::kShapeBox, RigidK::kMatSteel, 0.0f, true);
            AddBody(36.0f, 12.5f, -0.14f, 0, 0, 0, 32.0f, 1.2f, RigidK::kShapeBox, RigidK::kMatSteel, 0.0f, true);

            // Pack thousands of boulders and rock slabs in the upper hopper
            const float step = std::clamp(1.00f * scale, 0.48f, 1.9f);
            for (float ry = 63.0f; ry < 87.2f && activeCount_ < targetBodies_; ry += step) {
                for (float rx = 5.0f; rx < 44.0f && activeCount_ < targetBodies_; rx += step) {
                    const float jx = rx + (next01() - 0.5f) * step * 0.45f;
                    const float jy = ry + (next01() - 0.5f) * step * 0.40f;
                    const float rampY = 56.0f - (jx - 44.0f) * 0.225f + 2.4f;
                    if (jy < rampY) continue;
                    const bool isSph = (activeCount_ % 3 != 0);
                    const float rad = (0.35f + 0.22f * next01()) * scale;
                    const float hy = isSph ? rad : rad * (0.65f + 0.3f * next01());
                    const uint32_t m = isSph ? RigidK::kMatGranite : ((activeCount_ % 4 == 0) ? RigidK::kMatBrick : RigidK::kMatLimestone);
                    AddBody(jx, jy, next01() * 3.14f, 1.0f + next01() * 2.5f, -1.0f, (next01() - 0.5f) * 2.0f,
                            rad, hy, isSph ? RigidK::kShapeSphere : RigidK::kShapeBox, m, 2.2f);
                }
            }
            while (activeCount_ < targetBodies_) {
                const float jx = 5.0f + next01() * 38.0f;
                const float jy = 72.0f + next01() * 15.0f;
                const float rad = 0.42f * scale;
                AddBody(jx, jy, next01() * 3.14f, 1.5f, -1.0f, 0.0f, rad, rad,
                        RigidK::kShapeSphere, RigidK::kMatGranite, 2.2f);
            }
        } else if (preset_ == 3) {
            // Domino Cascade: upper domino shelf -> heavy iron ball -> lower domino sweep -> bonded brick arch
            AddBody(40.0f, 52.0f, 0.0f, 0, 0, 0, 34.0f, 1.1f, RigidK::kShapeBox, RigidK::kMatSteel, 0.0f, true);
            AddBody(82.0f, 38.0f, -0.58f, 0, 0, 0, 18.0f, 1.0f, RigidK::kShapeBox, RigidK::kMatSteel, 0.0f, true);

            // Upper shelf dominoes
            const float dHx = 0.42f, dHy = 3.2f;
            for (int d = 0; d < 22 && activeCount_ < targetBodies_; ++d) {
                const float dx = 10.0f + (float)d * 2.55f;
                const float dy = 53.1f + dHy;
                const float tilt = (d == 0) ? -0.35f : 0.0f;
                const float om = (d == 0) ? -6.5f : 0.0f;
                AddBody(dx, dy, tilt, (d == 0) ? 4.0f : 0.0f, 0.0f, om, dHx, dHy, RigidK::kShapeBox, RigidK::kMatGold, 1.6f);
            }
            // Trigger iron sphere perched at end of upper shelf
            AddBody(69.0f, 56.2f, 0.0f, 0.0f, 0.0f, 0.0f, 2.8f, 2.8f, RigidK::kShapeSphere, RigidK::kMatIron, 8.0f);

            // Lower floor dominoes
            for (int d = 0; d < 32 && activeCount_ < targetBodies_; ++d) {
                const float dx = 32.0f + (float)d * 2.65f;
                const float dy = RigidK::kFloorY + 3.4f;
                AddBody(dx, dy, 0.0f, 0.0f, 0.0f, 0.0f, 0.45f, 3.4f, RigidK::kShapeBox, RigidK::kMatGold, 1.6f);
            }
            // Plus secondary upper-left domino row / masonry target pyramid on right
            const float bw = 1.25f * scale, bh = 0.72f * scale;
            const int cols = std::max(10, (int)(32.0f / bw));
            const int rows = std::max(12, (int)(44.0f / bh));
            buildBondedWall(118.0f, RigidK::kFloorY, cols, rows, bw, bh, RigidK::kMatBrick, RigidK::kMatLimestone, true, 0.0f, 0.0f);

            // Fill remaining budget with cascading pebbles/domino bricks on the right pyramid
            while (activeCount_ < targetBodies_) {
                const float rx = 120.0f + next01() * 30.0f;
                const float ry = RigidK::kFloorY + 46.0f + next01() * 28.0f;
                AddBody(rx, ry, next01() * 0.3f, 0.0f, 0.0f, 0.0f,
                        0.55f * scale, 0.35f * scale, RigidK::kShapeBox, RigidK::kMatGold, 1.4f);
            }
        } else {
            // Zero-G Shatter: two bonded crystalline planetoids colliding head-on in center
            auto buildPlanetoid = [&](float cx, float cy, float R, float vx0, float vy0, float om0, uint32_t matRing) {
                const float step = std::clamp(1.25f * scale, 0.60f, 2.2f);
                const int gN = (int)(2.0f * R / step) + 1;
                std::vector<int> grid(gN * gN, -1);
                const float hx = step * 0.46f, hy = step * 0.46f;

                for (int gy = 0; gy < gN && activeCount_ < targetBodies_; ++gy) {
                    for (int gx = 0; gx < gN && activeCount_ < targetBodies_; ++gx) {
                        const float lx = ((float)gx + 0.5f) * step - R;
                        const float ly = ((float)gy + 0.5f) * step - R;
                        const float d = std::sqrt(lx * lx + ly * ly);
                        if (d > R) continue;
                        const float vx = vx0 - om0 * ly;
                        const float vy = vy0 + om0 * lx;
                        const uint32_t m = (d < R * 0.32f) ? RigidK::kMatIron : matRing;
                        const uint32_t sh = (d < R * 0.32f) ? RigidK::kShapeSphere : RigidK::kShapeBox;
                        const int id = AddBody(cx + lx, cy + ly, 0.0f, vx, vy, om0, hx, hy, sh, m,
                                               (m == RigidK::kMatIron) ? 3.5f : 1.5f);
                        grid[gy * gN + gx] = id;
                        if (gx > 0 && grid[gy * gN + gx - 1] >= 0) LinkBond(grid[gy * gN + gx - 1], id, hx, 0.0f, -hx, 0.0f);
                        if (gy > 0 && grid[(gy - 1) * gN + gx] >= 0) LinkBond(grid[(gy - 1) * gN + gx], id, 0.0f, hy, 0.0f, -hy);
                    }
                }
            };
            buildPlanetoid(44.0f, 46.0f, 17.5f,  24.0f,  1.2f,  0.45f, RigidK::kMatCrystal);
            buildPlanetoid(116.0f, 46.0f, 17.5f, -24.0f, -1.2f, -0.45f, RigidK::kMatGold);

            while (activeCount_ < targetBodies_) {
                const float rx = 14.0f + next01() * 132.0f;
                const float ry = 12.0f + next01() * 68.0f;
                if (std::fabs(rx - 44.0f) < 19.0f || std::fabs(rx - 116.0f) < 19.0f) continue;
                AddBody(rx, ry, next01() * 6.28f, (next01() - 0.5f) * 8.0f, (next01() - 0.5f) * 8.0f,
                        (next01() - 0.5f) * 4.0f, 0.48f * scale, 0.48f * scale,
                        RigidK::kShapeBox, RigidK::kMatCrystal, 1.4f);
            }
        }

        subAcc_ = 0.0f;
        lastSubMs_ = 0.0;
        lastChecksPerSub_ = 0;
        lastContacts_ = 0;
        lastBonds_ = 0;

        if (engine_ == RigidK::kEngineGpu) {
            UploadCpuToGpu();
        }
    }

    RigidK::Params BuildParams(float dtSub) const
    {
        RigidK::Params p = {};
        p.count = activeCount_;
        p.largeCount = 0;
        p.gridW = gridW_;
        p.gridH = gridH_;
        p.cellSize = cellSize_;
        p.invCellSize = 1.0f / cellSize_;
        p.dt = dtSub;
        p.invDt = 1.0f / std::max(dtSub, 1e-6f);
        p.gravity = gravity_;
        p.damping = damping_;
        p.angDamping = 0.25f;
        p.restitution = restitution_;
        p.friction = friction_;
        p.bondCompliance = 0.000012f / std::max(0.2f, mortarStrength_);
        p.bondBreakDist = 0.26f * mortarStrength_ * std::clamp(std::sqrt(4000.0f / (float)targetBodies_), 0.5f, 1.8f);
        p.bondBreakAng = 0.34f * mortarStrength_;
        p.solverIters = solverIters_;
        p.hasCable = hasCable_ ? 1 : 0;
        p.cableBody = cableBody_;
        p.cablePivotX = cablePivotX_;
        p.cablePivotY = cablePivotY_;
        p.cableLen = cableLen_;
        p.grabActive = grabActive_ ? 1 : 0;
        p.grabX = grabX_;
        p.grabY = grabY_;
        p.grabRadius = toolRadius_;
        p.grabStrength = 48.0f;
        return p;
    }

    SimCB BuildSimCB(const RigidK::Params& p, uint32_t phase, uint32_t iterIdx) const
    {
        SimCB cb = {};
        cb.count = (uint32_t)p.count;
        cb.gridW = (uint32_t)p.gridW;
        cb.gridH = (uint32_t)p.gridH;
        cb.gridCells = (uint32_t)(p.gridW * p.gridH);

        cb.cellSize = p.cellSize;
        cb.invCellSize = p.invCellSize;
        cb.dt = p.dt;
        cb.invDt = p.invDt;

        cb.gravity = p.gravity;
        cb.damping = p.damping;
        cb.angDamping = p.angDamping;
        cb.restitution = p.restitution;

        cb.friction = p.friction;
        cb.bondCompliance = p.bondCompliance;
        cb.bondBreakDist = p.bondBreakDist;
        cb.bondBreakAng = p.bondBreakAng;

        cb.phase = phase;
        cb.iterIndex = iterIdx;
        cb.hasCable = (uint32_t)p.hasCable;
        cb.cableBody = (uint32_t)p.cableBody;

        cb.cablePivotX = p.cablePivotX;
        cb.cablePivotY = p.cablePivotY;
        cb.cableLen = p.cableLen;
        cb.grabActive = (uint32_t)p.grabActive;

        cb.grabX = p.grabX;
        cb.grabY = p.grabY;
        cb.grabRadius = p.grabRadius;
        cb.grabStrength = p.grabStrength;

        cb.bombActive = bombPending_ ? 1u : 0u;
        cb.bombX = bombX_;
        cb.bombY = bombY_;
        cb.bombRadius = toolRadius_ * 1.4f;
        cb.bombImpulse = 75.0f;

        cb.outW = (uint32_t)curW_;
        cb.outH = (uint32_t)curH_;
        cb.colorMode = (uint32_t)colorMode_;

        cb.tankX0 = tankX0_; cb.tankY0 = tankY0_;
        cb.tankX1 = tankX1_; cb.tankY1 = tankY1_;

        cb.aoStrength = aoStrength_;
        cb.floorReflect = floorReflect_;
        cb.showBonds = showBonds_ ? 1u : 0u;
        cb.showGrid = showGrid_ ? 1u : 0u;

        cb.cursorWx = cursorWx_;
        cb.cursorWy = cursorWy_;
        cb.cursorRadiusW = toolRadius_;
        cb.cursorActive = cursorActive_ ? 1.0f : 0.0f;

        cb.aimActive = aimActive_ ? 1u : 0u;
        cb.aimX0 = aimX0_; cb.aimY0 = aimY0_;
        cb.aimX1 = aimX1_; cb.aimY1 = aimY1_;

        cb.bombFlash = bombFlash_;
        cb.bombFlashX = bombFlashX_;
        cb.bombFlashY = bombFlashY_;
        return cb;
    }

    GpuBody PackGpuBody(int i) const
    {
        GpuBody g = {};
        g.x = x_[i]; g.y = y_[i]; g.theta = theta_[i]; g.omega = omega_[i];
        g.vx = vx_[i]; g.vy = vy_[i]; g.prevX = prevX_[i]; g.prevY = prevY_[i];
        g.prevTheta = prevTheta_[i]; g.cosA = cosA_[i]; g.sinA = sinA_[i]; g.stress = stress_[i];
        g.hx = hx_[i]; g.hy = hy_[i]; g.boundR = boundR_[i]; g.invMass = invMass_[i];
        g.invInertia = invInertia_[i]; g.bounceVx = bounceVx_[i]; g.bounceVy = bounceVy_[i]; g.bounceCnt = bounceCnt_[i];
        g.shape = shape_[i]; g.mat = mat_[i]; g.seed = seed_[i]; g.isLarge = isLarge_[i];
        return g;
    }

    void UnpackGpuBody(int i, const GpuBody& g)
    {
        x_[i] = g.x; y_[i] = g.y; theta_[i] = g.theta; omega_[i] = g.omega;
        vx_[i] = g.vx; vy_[i] = g.vy; prevX_[i] = g.prevX; prevY_[i] = g.prevY;
        prevTheta_[i] = g.prevTheta; cosA_[i] = g.cosA; sinA_[i] = g.sinA; stress_[i] = g.stress;
        hx_[i] = g.hx; hy_[i] = g.hy; boundR_[i] = g.boundR; invMass_[i] = g.invMass;
        invInertia_[i] = g.invInertia; bounceVx_[i] = g.bounceVx; bounceVy_[i] = g.bounceVy; bounceCnt_[i] = g.bounceCnt;
        shape_[i] = g.shape; mat_[i] = g.mat; seed_[i] = g.seed; isLarge_[i] = g.isLarge;
    }

    void UploadCpuToGpu()
    {
        if (activeCount_ <= 0) return;
        for (int i = 0; i < activeCount_; ++i) {
            gpuBodyScratch_[i] = PackGpuBody(i);
            for (int s = 0; s < RigidK::kBondsPerBody; ++s) {
                const int bi = i * RigidK::kBondsPerBody + s;
                GpuBond& gb = gpuBondScratch_[bi];
                gb.target = bondTarget_[bi];
                gb.ax = bondAx_[bi]; gb.ay = bondAy_[bi];
                gb.bx = bondBx_[bi]; gb.by = bondBy_[bi];
                gb.restTh = bondRestTh_[bi];
                gb.pad0 = gb.pad1 = 0u;
            }
        }
        D3D11_BOX box = { 0, 0, 0, (UINT)(activeCount_ * sizeof(GpuBody)), 1, 1 };
        c_.ctx->UpdateSubresource(bodies_[gpuCur_].buf, 0, &box, gpuBodyScratch_.data(), 0, 0);
        D3D11_BOX bbox = { 0, 0, 0, (UINT)(activeCount_ * RigidK::kBondsPerBody * sizeof(GpuBond)), 1, 1 };
        c_.ctx->UpdateSubresource(bonds_.buf, 0, &bbox, gpuBondScratch_.data(), 0, 0);
    }

    void ReadbackGpuToCpu()
    {
        if (activeCount_ <= 0) return;
        c_.ctx->CopyResource(stagingBodies_, bodies_[gpuCur_].buf);
        D3D11_MAPPED_SUBRESOURCE m = {};
        if (SUCCEEDED(c_.ctx->Map(stagingBodies_, 0, D3D11_MAP_READ, 0, &m))) {
            const GpuBody* src = (const GpuBody*)m.pData;
            for (int i = 0; i < activeCount_; ++i) UnpackGpuBody(i, src[i]);
            c_.ctx->Unmap(stagingBodies_, 0);
        }
        c_.ctx->CopyResource(stagingBonds_, bonds_.buf);
        if (SUCCEEDED(c_.ctx->Map(stagingBonds_, 0, D3D11_MAP_READ, 0, &m))) {
            const GpuBond* src = (const GpuBond*)m.pData;
            const int totalB = activeCount_ * RigidK::kBondsPerBody;
            for (int bi = 0; bi < totalB; ++bi) {
                bondTarget_[bi] = src[bi].target;
                bondAx_[bi] = src[bi].ax; bondAy_[bi] = src[bi].ay;
                bondBx_[bi] = src[bi].bx; bondBy_[bi] = src[bi].by;
                bondRestTh_[bi] = src[bi].restTh;
            }
            c_.ctx->Unmap(stagingBonds_, 0);
        }
    }

    void SwitchEngine(int target)
    {
        if (target == engine_ || !avail_[target]) return;
        if (engine_ == RigidK::kEngineGpu && target != RigidK::kEngineGpu) {
            ReadbackGpuToCpu();
        } else if (engine_ != RigidK::kEngineGpu && target == RigidK::kEngineGpu) {
            UploadCpuToGpu();
        }
        engine_ = target;
        lastSubMs_ = 0.0;
    }

    void StepGpuInternal(const RigidK::Params& p, int nSub, RigidK::StepStats& out)
    {
        const UINT nCells = (UINT)(p.gridW * p.gridH);
        const UINT nBodies = (UINT)p.count;
        if (nBodies == 0) return;

        // Poll oldest stagingMeta_ slot without stalling
        const int readSlot = (metaRingIdx_ + 1) & 3;
        if (metaPending_[readSlot]) {
            D3D11_MAPPED_SUBRESOURCE mm = {};
            if (c_.ctx->Map(stagingMeta_[readSlot], 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &mm) == S_OK) {
                const uint32_t* mv = (const uint32_t*)mm.pData;
                lastChecksPerSub_ = mv[1];
                lastContacts_ = mv[2];
                lastBonds_ = mv[3] / 2u;
                c_.ctx->Unmap(stagingMeta_[readSlot], 0);
                metaPending_[readSlot] = false;
            }
        }

        timer_.Begin(c_.ctx);
        for (int s = 0; s < nSub; ++s) {
            // 1. Predict
            SimCB cb = BuildSimCB(p, 0u, 0u);
            if (s > 0) cb.bombActive = 0u;
            cb_.Update(c_.ctx, cb);
            Demos::Dispatch(c_.ctx, csIntegrate_, { {}, { bodies_[gpuCur_].uav }, { cb_.buf } }, nBodies, 1, 1, 64, 1, 1);

            // 2. Solve Bonds (2 passes for crisp rigid masonry stiffness)
            SimCB cbClr = BuildSimCB(p, (s == nSub - 1) ? 1u : 0u, 0u);
            cb_.Update(c_.ctx, cbClr);
            Demos::Dispatch(c_.ctx, csClearGrid_,
                            { {}, { nullptr, nullptr, cellHead_.uav, nullptr, nullptr, metaBuf_.uav }, { cb_.buf } },
                            nCells, 1, 1, 256, 1, 1);
            for (int bit = 0; bit < 2; ++bit) {
                SimCB cbB = BuildSimCB(p, (s == nSub - 1) ? 1u : 0u, (uint32_t)bit);
                cb_.Update(c_.ctx, cbB);
                Demos::Dispatch(c_.ctx, csSolveBonds_,
                                { { bodies_[gpuCur_].srv }, { bodies_[gpuCur_ ^ 1].uav, bonds_.uav, nullptr, nullptr, nullptr, metaBuf_.uav }, { cb_.buf } },
                                nBodies, 1, 1, 64, 1, 1);
                gpuCur_ ^= 1;
            }

            // 3. Insert Grid + Solve Contacts
            Demos::Dispatch(c_.ctx, csInsertGrid_,
                            { { bodies_[gpuCur_].srv },
                              { nullptr, nullptr, cellHead_.uav, bodyNext_.uav, largeIds_.uav, metaBuf_.uav },
                              { cb_.buf } },
                            nBodies, 1, 1, 64, 1, 1);

            for (int it = 0; it < p.solverIters; ++it) {
                SimCB cbIt = BuildSimCB(p, 0u, (uint32_t)it);
                cb_.Update(c_.ctx, cbIt);
                Demos::Dispatch(c_.ctx, csSolveContacts_,
                                { { bodies_[gpuCur_].srv, nullptr, cellHead_.srv, bodyNext_.srv, largeIds_.srv, metaBuf_.srv },
                                  { bodies_[gpuCur_ ^ 1].uav, nullptr, nullptr, nullptr, nullptr, metaBuf_.uav },
                                  { cb_.buf } },
                                nBodies, 1, 1, 64, 1, 1);
                gpuCur_ ^= 1;
            }

            // 4. Finalize velocity
            SimCB cbFin = BuildSimCB(p, 1u, 0u);
            cb_.Update(c_.ctx, cbFin);
            Demos::Dispatch(c_.ctx, csIntegrate_, { {}, { bodies_[gpuCur_].uav }, { cb_.buf } }, nBodies, 1, 1, 64, 1, 1);
        }
        timer_.End(c_.ctx);

        // Copy meta counters from final substep asynchronously
        c_.ctx->CopyResource(stagingMeta_[metaRingIdx_], metaBuf_.buf);
        metaPending_[metaRingIdx_] = true;
        metaRingIdx_ = (metaRingIdx_ + 1) & 3;

        const double ms = timer_.Ms();
        out.substepMs = (ms > 0.0 && nSub > 0) ? (ms / (double)nSub) : 0.0;
    }

    void BuildCpuGridAndSort(const RigidK::Params& p)
    {
        const int n = p.count;
        const int numCells = p.gridW * p.gridH;
        std::memset(cellCount_.data(), 0, (size_t)numCells * sizeof(int32_t));

        int nonLarge = 0;
        int nLarge = 0;
        for (int i = 0; i < n; ++i) {
            if (isLarge_[i] && nLarge < RigidK::kMaxLarge) {
                large_.x[nLarge] = x_[i]; large_.y[nLarge] = y_[i];
                large_.cosA[nLarge] = cosA_[i]; large_.sinA[nLarge] = sinA_[i];
                large_.hx[nLarge] = hx_[i]; large_.hy[nLarge] = hy_[i];
                large_.boundR[nLarge] = boundR_[i];
                large_.vx[nLarge] = vx_[i]; large_.vy[nLarge] = vy_[i]; large_.omega[nLarge] = omega_[i];
                large_.invMass[nLarge] = invMass_[i]; large_.invInertia[nLarge] = invInertia_[i];
                large_.shape[nLarge] = shape_[i]; large_.origIdx[nLarge] = i;
                ++nLarge;
            } else {
                const int c = std::clamp((int)cell_[i], 0, numCells - 1);
                cellCount_[c]++;
                ++nonLarge;
            }
        }
        cpuLargeCount_ = nLarge;

        int sum = 0;
        for (int c = 0; c < numCells; ++c) {
            cellStart_[c] = sum;
            sum += cellCount_[c];
            cellEnd_[c] = sum;
            cellCount_[c] = cellStart_[c]; // reuse as write cursor
        }

        // First pack non-large bodies sorted by cell [0 .. nonLarge-1]
        for (int i = 0; i < n; ++i) {
            if (isLarge_[i] && large_.origIdx[0] >= 0) {
                // check if placed in large_ (all isLarge up to kMaxLarge are in large_)
                bool inLarge = false;
                for (int l = 0; l < nLarge; ++l) if (large_.origIdx[l] == i) { inLarge = true; break; }
                if (inLarge) continue;
            }
            const int c = std::clamp((int)cell_[i], 0, numCells - 1);
            const int k = cellCount_[c]++;
            sorted_.x[k] = x_[i]; sorted_.y[k] = y_[i];
            sorted_.cosA[k] = cosA_[i]; sorted_.sinA[k] = sinA_[i];
            sorted_.hx[k] = hx_[i]; sorted_.hy[k] = hy_[i];
            sorted_.boundR[k] = boundR_[i];
            sorted_.vx[k] = vx_[i]; sorted_.vy[k] = vy_[i]; sorted_.omega[k] = omega_[i];
            sorted_.invMass[k] = invMass_[i]; sorted_.invInertia[k] = invInertia_[i];
            sorted_.shape[k] = shape_[i]; sorted_.origIdx[k] = i;
            sortedOfOrig_[i] = k;
        }
        // Append large dynamic bodies at the tail [nonLarge .. n-1] so SolveContacts processes them too!
        int tail = nonLarge;
        for (int l = 0; l < nLarge; ++l) {
            const int i = large_.origIdx[l];
            sorted_.x[tail] = x_[i]; sorted_.y[tail] = y_[i];
            sorted_.cosA[tail] = cosA_[i]; sorted_.sinA[tail] = sinA_[i];
            sorted_.hx[tail] = hx_[i]; sorted_.hy[tail] = hy_[i];
            sorted_.boundR[tail] = boundR_[i];
            sorted_.vx[tail] = vx_[i]; sorted_.vy[tail] = vy_[i]; sorted_.omega[tail] = omega_[i];
            sorted_.invMass[tail] = invMass_[i]; sorted_.invInertia[tail] = invInertia_[i];
            sorted_.shape[tail] = shape_[i]; sorted_.origIdx[tail] = i;
            sortedOfOrig_[i] = tail;
            ++tail;
        }
    }

    void RefreshSortedPositions(int count, int nLarge)
    {
        for (int k = 0; k < count; ++k) {
            const int i = sorted_.origIdx[k];
            sorted_.x[k] = x_[i];
            sorted_.y[k] = y_[i];
            sorted_.cosA[k] = cosA_[i];
            sorted_.sinA[k] = sinA_[i];
        }
        for (int l = 0; l < nLarge; ++l) {
            const int i = large_.origIdx[l];
            large_.x[l] = x_[i];
            large_.y[l] = y_[i];
            large_.cosA[l] = cosA_[i];
            large_.sinA[l] = sinA_[i];
        }
    }

    void StepCpuInternal(RigidK::EngineId id, const RigidK::Params& baseP, RigidK::StateSoA& soa,
                         int nSub, RigidK::StepStats& out)
    {
        if (baseP.count <= 0) return;
        const int nThreads = ActiveThreads();

        const RigidK::PredictHashFn predFn =
            (id == RigidK::kEngineAvx512 && avail_[RigidK::kEngineAvx512]) ? &RigidK::PredictHashAvx512 :
            (id == RigidK::kEngineAvx2   && avail_[RigidK::kEngineAvx2])   ? &RigidK::PredictHashAvx2   :
                                                                             &RigidK::PredictHashScalar;
        const RigidK::SolveBondsFn bondFn =
            (id == RigidK::kEngineAvx512 && avail_[RigidK::kEngineAvx512]) ? &RigidK::SolveBondsAvx512 :
            (id == RigidK::kEngineAvx2   && avail_[RigidK::kEngineAvx2])   ? &RigidK::SolveBondsAvx2   :
                                                                             &RigidK::SolveBondsScalar;
        const RigidK::SolveContactsFn contFn =
            (id == RigidK::kEngineAvx512 && avail_[RigidK::kEngineAvx512]) ? &RigidK::SolveContactsAvx512 :
            (id == RigidK::kEngineAvx2   && avail_[RigidK::kEngineAvx2])   ? &RigidK::SolveContactsAvx2   :
                                                                             &RigidK::SolveContactsScalar;
        const RigidK::FinalizeVelFn finFn =
            (id == RigidK::kEngineAvx512 && avail_[RigidK::kEngineAvx512]) ? &RigidK::FinalizeVelAvx512 :
            (id == RigidK::kEngineAvx2   && avail_[RigidK::kEngineAvx2])   ? &RigidK::FinalizeVelAvx2   :
                                                                             &RigidK::FinalizeVelScalar;

        uint64_t tChecks[kMaxCpuThreads] = {};
        uint32_t tContacts[kMaxCpuThreads] = {};
        uint32_t tBonds[kMaxCpuThreads] = {};
        uint64_t finalChecks = 0;
        uint32_t finalContacts = 0, finalBonds = 0;

        const double t0 = NowMs();
        for (int s = 0; s < nSub; ++s) {
            if (nThreads > 1 && c_.pool) {
                c_.pool->Start(nThreads, [&](int tile, int) {
                    const int i0 = (int)((long long)baseP.count * tile / nThreads) & ~15;
                    const int i1 = (tile + 1 == nThreads) ? baseP.count
                                 : ((int)((long long)baseP.count * (tile + 1) / nThreads) & ~15);
                    if (i1 > i0) predFn(baseP, soa, i0, i1);
                });
                c_.pool->Wait();

                for (int bit = 0; bit < 2; ++bit) {
                    c_.pool->Start(nThreads, [&](int tile, int) {
                        const int i0 = (int)((long long)baseP.count * tile / nThreads);
                        const int i1 = (tile + 1 == nThreads) ? baseP.count
                                     : (int)((long long)baseP.count * (tile + 1) / nThreads);
                        uint32_t b = 0;
                        if (i1 > i0) bondFn(baseP, soa, i0, i1, &b);
                        tBonds[tile] = b;
                    });
                    c_.pool->Wait();
                }
            } else {
                predFn(baseP, soa, 0, baseP.count);
                uint32_t b = 0;
                bondFn(baseP, soa, 0, baseP.count, &b);
                bondFn(baseP, soa, 0, baseP.count, &b);
                tBonds[0] = b;
            }

            BuildCpuGridAndSort(baseP);
            RigidK::Params p = baseP;
            p.largeCount = cpuLargeCount_;

            for (int it = 0; it < p.solverIters; ++it) {
                p.iterIndex = it;
                if (it > 0) RefreshSortedPositions(p.count, cpuLargeCount_);
                if (nThreads > 1 && c_.pool) {
                    c_.pool->Start(nThreads, [&](int tile, int) {
                        const int k0 = (int)((long long)p.count * tile / nThreads);
                        const int k1 = (tile + 1 == nThreads) ? p.count
                                     : (int)((long long)p.count * (tile + 1) / nThreads);
                        uint64_t ch = 0; uint32_t ct = 0;
                        if (k1 > k0) contFn(p, soa, sorted_, large_, k0, k1, &ch, &ct);
                        tChecks[tile] = ch; tContacts[tile] = ct;
                    });
                    c_.pool->Wait();
                } else {
                    uint64_t ch = 0; uint32_t ct = 0;
                    contFn(p, soa, sorted_, large_, 0, p.count, &ch, &ct);
                    tChecks[0] = ch; tContacts[0] = ct;
                }
                if (it == 0) {
                    finalChecks = 0; finalContacts = 0;
                    for (int t = 0; t < nThreads; ++t) {
                        finalChecks += tChecks[t];
                        finalContacts += tContacts[t];
                    }
                }
            }

            if (nThreads > 1 && c_.pool) {
                c_.pool->Start(nThreads, [&](int tile, int) {
                    const int i0 = (int)((long long)baseP.count * tile / nThreads) & ~15;
                    const int i1 = (tile + 1 == nThreads) ? baseP.count
                                 : ((int)((long long)baseP.count * (tile + 1) / nThreads) & ~15);
                    if (i1 > i0) finFn(baseP, soa, i0, i1);
                });
                c_.pool->Wait();
            } else {
                finFn(baseP, soa, 0, baseP.count);
            }
            finalBonds = 0;
            for (int t = 0; t < nThreads; ++t) finalBonds += tBonds[t];
        }
        const double t1 = NowMs();

        out.substepMs = (nSub > 0) ? ((t1 - t0) / (double)nSub) : 0.0;
        out.contactChecks = finalChecks;
        out.activeContacts = finalContacts;
        out.activeBonds = finalBonds;
    }

    void RenderFrame()
    {
        RigidK::Params p = BuildParams(1.0f / 360.0f);
        SimCB cb = BuildSimCB(p, 0u, 0u);
        cb_.Update(c_.ctx, cb);

        if (engine_ != RigidK::kEngineGpu && activeCount_ > 0) {
            UploadCpuToGpu();
        }
        // Always ensure GPU grid matches current bodies_[gpuCur_] before CSRender (especially on CPU tiers or after reset)
        if (engine_ != RigidK::kEngineGpu || hasFrame_ == false) {
            const UINT nCells = (UINT)(gridW_ * gridH_);
            Demos::Dispatch(c_.ctx, csClearGrid_,
                            { {}, { nullptr, nullptr, cellHead_.uav, nullptr, nullptr, metaBuf_.uav }, { cb_.buf } },
                            nCells, 1, 1, 256, 1, 1);
            if (activeCount_ > 0) {
                Demos::Dispatch(c_.ctx, csInsertGrid_,
                                { { bodies_[gpuCur_].srv },
                                  { nullptr, nullptr, cellHead_.uav, bodyNext_.uav, largeIds_.uav, metaBuf_.uav },
                                  { cb_.buf } },
                                (UINT)activeCount_, 1, 1, 64, 1, 1);
            }
        }

        Demos::Dispatch(c_.ctx, csRender_,
                        { { bodies_[gpuCur_].srv, bonds_.srv, cellHead_.srv, bodyNext_.srv, largeIds_.srv, metaBuf_.srv },
                          { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, out_.uav },
                          { cb_.buf } },
                        (UINT)curW_, (UINT)curH_, 1, 8, 8, 1);
    }

    void DrawEngineSelector(float fullWidth)
    {
        const float gap = ImGui::GetStyle().ItemSpacing.x;
        const float bw = (fullWidth - gap * 3.0f) * 0.25f;
        const char* tips[4] = {
            "D3D11 Compute: GPU parallel linked-list broadphase + Jacobi XPBD solver.",
            avail_[RigidK::kEngineAvx512]
                ? "CPU AVX-512F: 16 candidates/bodies per ZMM register."
                : "CPU AVX-512F: unavailable on this CPU / OS.",
            avail_[RigidK::kEngineAvx2]
                ? "CPU AVX2 + FMA: 8 candidates/bodies per YMM register."
                : "CPU AVX2 + FMA: unavailable on this CPU / OS.",
            "CPU Scalar: 1 candidate/body at a time, multi-threaded across CPU cores."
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
        // Cleanly probed optional PhysX 5 backend slot
        ImGui::PushID(304);
        ImGui::BeginDisabled(!avail_[RigidK::kEnginePhysX]);
        if (Glass::Button("PhysX 5 (Optional GPU SDK)", wantEngine_ == RigidK::kEnginePhysX, fullWidth)) {
            wantEngine_ = RigidK::kEnginePhysX;
        }
        ImGui::EndDisabled();
        Glass::Tip(backends_[RigidK::kEnginePhysX]
                   ? backends_[RigidK::kEnginePhysX]->UnavailableReason()
                   : physxProbe_.status.c_str());
        if (!physxProbe_.shortStatus.empty()) {
            ImGui::PushTextWrapPos(0);
            Glass::Secondary("%s", physxProbe_.shortStatus.c_str());
            ImGui::PopTextWrapPos();
        }
        ImGui::PopID();
    }

    Demos::Context c_;
    Demos::AsyncShaders shaders_;
    ID3D11ComputeShader *csClearGrid_ = nullptr, *csInsertGrid_ = nullptr, *csIntegrate_ = nullptr;
    ID3D11ComputeShader *csSolveBonds_ = nullptr, *csSolveContacts_ = nullptr, *csRender_ = nullptr;

    Demos::Buffer bodies_[2], bonds_, cellHead_, bodyNext_, largeIds_, metaBuf_;
    Demos::Tex2D out_;
    ID3D11Buffer *stagingBodies_ = nullptr, *stagingBonds_ = nullptr;
    ID3D11Buffer *stagingMeta_[4] = {};
    int metaRingIdx_ = 0;
    bool metaPending_[4] = {};
    Demos::ConstBuf<SimCB> cb_;
    Demos::GpuTimer timer_;

    std::unique_ptr<RigidK::RigidBackend> backends_[RigidK::kEngineCount];
    PhysXProbeState physxProbe_;

    // CPU SoA State
    std::vector<float> x_, y_, theta_, prevX_, prevY_, prevTheta_, vx_, vy_, omega_, cosA_, sinA_;
    std::vector<float> hx_, hy_, boundR_, invMass_, invInertia_, stress_, bounceVx_, bounceVy_, bounceCnt_;
    std::vector<uint32_t> shape_, mat_, seed_, isLarge_;
    std::vector<int32_t> cell_, bondTarget_;
    std::vector<float> bondAx_, bondAy_, bondBx_, bondBy_, bondRestTh_;
    RigidK::StateSoA soa_;

    using SortedK = RigidK::SortedSoA;
    struct SortedMem {
        std::vector<float> x, y, cosA, sinA, hx, hy, boundR, vx, vy, omega, invMass, invInertia;
        std::vector<uint32_t> shape;
        std::vector<int32_t> origIdx;
    };
    SortedMem sortedMem_, largeMem_;
    SortedK sorted_, large_;
    std::vector<int32_t> cellCount_, cellStart_, cellEnd_, sortedOfOrig_;

    std::vector<GpuBody> gpuBodyScratch_;
    std::vector<GpuBond> gpuBondScratch_;

    bool avail_[RigidK::kEngineCount] = { true, false, false, true, false };
    bool gpuFailed_ = false;
    bool hasFrame_ = false;
    bool needSeed_ = true;
    bool gpuDirty_ = false;
    bool hasGravityOverride_ = false;

    int gpuCur_ = 0;
    int engine_ = RigidK::kEngineGpu;
    int wantEngine_ = RigidK::kEngineGpu;
    int preset_ = 0;
    int tool_ = kToolCannon;
    int targetBodies_ = 4000;
    int activeCount_ = 0;
    int spawnCursor_ = 0;
    int cpuLargeCount_ = 0;
    int substeps_ = 6;
    int solverIters_ = 2;
    int gridW_ = 80, gridH_ = 45;
    float cellSize_ = 2.0f;
    uint32_t rngState_ = 0x13579BDFu;

    float subAcc_ = 0.0f;
    float gravity_ = 38.0f;
    float damping_ = 0.12f;
    float mortarStrength_ = 1.0f;
    float friction_ = 0.58f;
    float restitution_ = 0.28f;
    float toolRadius_ = 11.0f;

    int colorMode_ = 0;
    float aoStrength_ = 1.0f;
    float floorReflect_ = 0.55f;
    bool showBonds_ = true;
    bool showGrid_ = true;
    bool singleThread_ = false;

    bool hasCable_ = false;
    int cableBody_ = 0;
    float cablePivotX_ = 72.0f, cablePivotY_ = 86.0f, cableLen_ = 40.0f;

    float tankX0_ = 0, tankY0_ = 0, tankX1_ = 100, tankY1_ = 100;
    float cursorWx_ = 0, cursorWy_ = 0;
    bool cursorActive_ = false;
    bool grabActive_ = false;
    float grabX_ = 0, grabY_ = 0;
    bool aimDragging_ = false, aimActive_ = false;
    float aimStartX_ = 0, aimStartY_ = 0, aimX0_ = 0, aimY0_ = 0, aimX1_ = 0, aimY1_ = 0;
    bool bombPending_ = false;
    float bombX_ = 0, bombY_ = 0, bombFlash_ = 0, bombFlashX_ = 0, bombFlashY_ = 0;

    int curW_ = 0, curH_ = 0;
    double lastSubMs_ = 0.0;
    uint64_t lastChecksPerSub_ = 0;
    uint32_t lastContacts_ = 0;
    uint32_t lastBonds_ = 0;
};

} // namespace

REGISTER_DEMO(11, "rigidbody", RigidBodyDemo);
