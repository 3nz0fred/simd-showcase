// Zero-SDK Vulkan Compute Lab: dynamically loads vulkan-1.dll, hand-assembles a SPIR-V 1.0 compute
// shader at runtime (no glslc, no Vulkan SDK), times execution with GPU timestamp queries, and
// presents the RGBA8 frame into D3D11. Includes a live D3D11 HLSL compute mirror for switching
// between Vulkan SPIR-V and D3D11 HLSL across 4 procedural 3D scenes.
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <windows.h>

#include "demo.h"
#include "demo_gpu.h"
#include "demo_ui.h"
#include "../glass_ui.h"
#include "../gpu_adapter.h"
#include "../shader_cache.h"
#include "../vulkan_timing.h"

namespace {

constexpr float kPi = 3.14159265359f;

enum ScenePreset {
    kPresetMandelbox = 0,
    kPresetGyroid = 1,
    kPresetPlasma = 2,
    kPresetApollonian = 3,
    kPresetCount = 4
};

const char* const kPresetNames[kPresetCount] = { "Mandelbox 3D", "Gyroid Lattice", "Plasma Vortex", "Apollonian Sphere" };
const char* const kPresetShort[kPresetCount] = { "Box 3D", "Gyroid", "Plasma", "Sphere" };
const char* const kPalNames[5] = { "Vulkan", "Cyber", "Solar", "Emerald", "Chrome" };
const char* const kEngineNames[2] = { "Vulkan SPIR-V", "D3D11 HLSL" };

// 128-byte push constant / cbuffer layout shared verbatim by SPIR-V and HLSL.
struct Params {
    uint32_t width, height, mode, maxSteps; // mode = (preset & 3) | ((palette & 7) << 4)
    float time, fovScale, exposure, glow;
    float safeCx, safeCy, detail, palShift;
    float camPos[3], morph;
    float camRight[3], aoStrength;
    float camUp[3], shadowStrength;
    float camFwd[3], timeSlow;
    float extra[4]; // x = vignette, y/z/w reserved
};
static_assert(sizeof(Params) == 128, "Params must fit Vulkan 128B guaranteed push constants");

// ===================================================================================================
// Hand-assembled SPIR-V 1.0 builder for the 4 procedural 3D compute scenes
// ===================================================================================================
namespace spv {

using Id = uint32_t;

enum : uint32_t {
    opExtInstImport = 11, opExtInst = 12, opMemoryModel = 14, opEntryPoint = 15, opExecutionMode = 16,
    opCapability = 17, opTypeVoid = 19, opTypeBool = 20, opTypeInt = 21, opTypeFloat = 22,
    opTypeVector = 23, opTypeRuntimeArray = 29, opTypeStruct = 30, opTypePointer = 32, opTypeFunction = 33,
    opConstantTrue = 41, opConstantFalse = 42, opConstant = 43, opConstantComposite = 44,
    opFunction = 54, opFunctionParameter = 55, opFunctionEnd = 56, opFunctionCall = 57,
    opVariable = 59, opLoad = 61, opStore = 62, opAccessChain = 65,
    opDecorate = 71, opMemberDecorate = 72,
    opVectorShuffle = 79, opCompositeConstruct = 80, opCompositeExtract = 81,
    opConvertFToU = 109, opConvertUToF = 112,
    opFNegate = 127, opIAdd = 128, opFAdd = 129, opFSub = 131, opIMul = 132, opFMul = 133, opFDiv = 136,
    opVectorTimesScalar = 142, opDot = 148,
    opLogicalOr = 166, opLogicalAnd = 167, opLogicalNot = 168,
    opIEqual = 170, opULessThan = 176,
    opFOrdLessThan = 184, opFOrdGreaterThan = 186, opFOrdLessThanEqual = 188, opFOrdGreaterThanEqual = 190,
    opShiftLeftLogical = 196, opBitwiseAnd = 199, opBitwiseOr = 197, opShiftRightLogical = 194,
    opLoopMerge = 246, opSelectionMerge = 247, opLabel = 248, opBranch = 249, opBranchConditional = 250,
    opReturn = 253, opReturnValue = 254
};

enum : uint32_t { scInput = 1, scUniform = 2, scFunction = 7, scPushConstant = 9 };

enum : uint32_t {
    glslFAbs = 4, glslFloor = 8, glslFract = 10, glslSin = 13, glslCos = 14,
    glslPow = 26, glslExp = 27, glslSqrt = 31, glslFMin = 37, glslFMax = 40, glslFClamp = 43,
    glslSmoothStep = 49, glslLength = 66, glslCross = 68, glslNormalize = 69, glslReflect = 71
};

class Builder {
public:
    Id NewId() { return ++bound_; }

    static void Op(std::vector<uint32_t>& s, uint32_t op, std::initializer_list<uint32_t> w)
    {
        s.push_back(((uint32_t)(w.size() + 1) << 16) | op);
        s.insert(s.end(), w.begin(), w.end());
    }

    static void OpVec(std::vector<uint32_t>& s, uint32_t op, const std::vector<uint32_t>& w)
    {
        s.push_back(((uint32_t)(w.size() + 1) << 16) | op);
        s.insert(s.end(), w.begin(), w.end());
    }

    static void OpStr(std::vector<uint32_t>& s, uint32_t op, std::initializer_list<uint32_t> pre,
                      const char* str, std::initializer_list<uint32_t> post)
    {
        const size_t n = std::strlen(str) + 1;
        std::vector<uint32_t> lit((n + 3) / 4, 0);
        std::memcpy(lit.data(), str, n);
        s.push_back(((uint32_t)(pre.size() + lit.size() + post.size() + 1) << 16) | op);
        s.insert(s.end(), pre.begin(), pre.end());
        s.insert(s.end(), lit.begin(), lit.end());
        s.insert(s.end(), post.begin(), post.end());
    }

    void InitCore()
    {
        Op(caps, opCapability, { 1 }); // Shader
        glsl = NewId();
        OpStr(mem, opExtInstImport, { glsl }, "GLSL.std.450", {});
        Op(mem, opMemoryModel, { 0, 1 }); // Logical, GLSL450

        tVoid = NewId(); Op(types, opTypeVoid, { tVoid });
        tBool = NewId(); Op(types, opTypeBool, { tBool });
        tUint = NewId(); Op(types, opTypeInt, { tUint, 32, 0 });
        tFloat = NewId(); Op(types, opTypeFloat, { tFloat, 32 });
        tVec2 = NewId(); Op(types, opTypeVector, { tVec2, tFloat, 2 });
        tVec3 = NewId(); Op(types, opTypeVector, { tVec3, tFloat, 3 });
        tVec4 = NewId(); Op(types, opTypeVector, { tVec4, tFloat, 4 });
        tUvec3 = NewId(); Op(types, opTypeVector, { tUvec3, tUint, 3 });

        pFnBool = PtrTy(scFunction, tBool);
        pFnUint = PtrTy(scFunction, tUint);
        pFnFloat = PtrTy(scFunction, tFloat);
        pFnVec3 = PtrTy(scFunction, tVec3);
        pFnVec4 = PtrTy(scFunction, tVec4);

        cTrue = NewId(); Op(types, opConstantTrue, { tBool, cTrue });
        cFalse = NewId(); Op(types, opConstantFalse, { tBool, cFalse });
    }

    Id PtrTy(uint32_t sc, Id baseTy)
    {
        const uint64_t key = ((uint64_t)sc << 32) | baseTy;
        auto it = ptrCache_.find(key);
        if (it != ptrCache_.end()) return it->second;
        const Id id = NewId();
        Op(types, opTypePointer, { id, sc, baseTy });
        ptrCache_[key] = id;
        return id;
    }

    Id FnTy(Id retTy, std::initializer_list<Id> args)
    {
        std::vector<uint32_t> w = { 0, retTy };
        w.insert(w.end(), args.begin(), args.end());
        const Id id = NewId();
        w[0] = id;
        OpVec(types, opTypeFunction, w);
        return id;
    }

    Id Float(float v)
    {
        uint32_t bits; std::memcpy(&bits, &v, 4);
        auto it = fCache_.find(bits);
        if (it != fCache_.end()) return it->second;
        const Id id = NewId();
        Op(types, opConstant, { tFloat, id, bits });
        fCache_[bits] = id;
        return id;
    }

    Id Uint(uint32_t v)
    {
        auto it = uCache_.find(v);
        if (it != uCache_.end()) return it->second;
        const Id id = NewId();
        Op(types, opConstant, { tUint, id, v });
        uCache_[v] = id;
        return id;
    }

    // Active function emission state (vars go into fnVars_, body goes into fnBody_).
    void BeginFunc(Id retTy, Id fnId, Id fnTy)
    {
        Op(code, opFunction, { retTy, fnId, 0, fnTy });
        fnVars_.clear();
        fnBody_.clear();
        fnEntry_ = NewId();
        cur_ = &fnBody_;
    }

    Id Param(Id ty)
    {
        const Id id = NewId();
        Op(code, opFunctionParameter, { ty, id });
        return id;
    }

    Id Var(Id ptrTy, Id valTy)
    {
        const Id id = NewId();
        Op(fnVars_, opVariable, { ptrTy, id, scFunction });
        (void)valTy;
        return id;
    }

    void EndFunc(bool retVoid, Id retVal = 0)
    {
        if (retVoid) Op(*cur_, opReturn, {});
        else Op(*cur_, opReturnValue, { retVal });
        Op(code, opLabel, { fnEntry_ });
        code.insert(code.end(), fnVars_.begin(), fnVars_.end());
        code.insert(code.end(), fnBody_.begin(), fnBody_.end());
        Op(code, opFunctionEnd, {});
        cur_ = nullptr;
    }

    void C(uint32_t op, std::initializer_list<uint32_t> w) { Op(*cur_, op, w); }
    void CVec(uint32_t op, const std::vector<uint32_t>& w) { OpVec(*cur_, op, w); }

    Id Load(Id ty, Id ptr) { const Id r = NewId(); C(opLoad, { ty, r, ptr }); return r; }
    void Store(Id ptr, Id v) { C(opStore, { ptr, v }); }

    Id Un(uint32_t op, Id ty, Id a) { const Id r = NewId(); C(op, { ty, r, a }); return r; }
    Id Bin(uint32_t op, Id ty, Id a, Id b) { const Id r = NewId(); C(op, { ty, r, a, b }); return r; }
    Id Ext1(uint32_t inst, Id ty, Id a) { const Id r = NewId(); C(opExtInst, { ty, r, glsl, inst, a }); return r; }
    Id Ext2(uint32_t inst, Id ty, Id a, Id b) { const Id r = NewId(); C(opExtInst, { ty, r, glsl, inst, a, b }); return r; }
    Id Ext3(uint32_t inst, Id ty, Id a, Id b, Id c) { const Id r = NewId(); C(opExtInst, { ty, r, glsl, inst, a, b, c }); return r; }

    Id FAdd(Id a, Id b) { return Bin(opFAdd, tFloat, a, b); }
    Id FSub(Id a, Id b) { return Bin(opFSub, tFloat, a, b); }
    Id FMul(Id a, Id b) { return Bin(opFMul, tFloat, a, b); }
    Id FDiv(Id a, Id b) { return Bin(opFDiv, tFloat, a, b); }
    Id FNeg(Id a) { return Un(opFNegate, tFloat, a); }
    Id V3Add(Id a, Id b) { return Bin(opFAdd, tVec3, a, b); }
    Id V3Sub(Id a, Id b) { return Bin(opFSub, tVec3, a, b); }
    Id V3Mul(Id a, Id b) { return Bin(opFMul, tVec3, a, b); }
    Id V3Scl(Id v, Id s) { return Bin(opVectorTimesScalar, tVec3, v, s); }
    Id V3Neg(Id v) { return Un(opFNegate, tVec3, v); }
    Id Dot(Id a, Id b) { return Bin(opDot, tFloat, a, b); }
    Id Vec2(Id x, Id y) { const Id r = NewId(); C(opCompositeConstruct, { tVec2, r, x, y }); return r; }
    Id Vec3(Id x, Id y, Id z) { const Id r = NewId(); C(opCompositeConstruct, { tVec3, r, x, y, z }); return r; }
    Id Vec4(Id x, Id y, Id z, Id w) { const Id r = NewId(); C(opCompositeConstruct, { tVec4, r, x, y, z, w }); return r; }
    Id Splat3(Id x) { return Vec3(x, x, x); }
    Id X(Id v) { const Id r = NewId(); C(opCompositeExtract, { tFloat, r, v, 0 }); return r; }
    Id Y(Id v) { const Id r = NewId(); C(opCompositeExtract, { tFloat, r, v, 1 }); return r; }
    Id Z(Id v) { const Id r = NewId(); C(opCompositeExtract, { tFloat, r, v, 2 }); return r; }
    Id W(Id v) { const Id r = NewId(); C(opCompositeExtract, { tFloat, r, v, 3 }); return r; }
    Id XY(Id v) { const Id r = NewId(); C(opVectorShuffle, { tVec2, r, v, v, 0, 1 }); return r; }
    Id YZX(Id v) { const Id r = NewId(); C(opVectorShuffle, { tVec3, r, v, v, 1, 2, 0 }); return r; }
    Id ZXY(Id v) { const Id r = NewId(); C(opVectorShuffle, { tVec3, r, v, v, 2, 0, 1 }); return r; }

    Id Abs(Id a) { return Ext1(glslFAbs, tFloat, a); }
    Id V3Abs(Id a) { return Ext1(glslFAbs, tVec3, a); }
    Id Sin(Id a) { return Ext1(glslSin, tFloat, a); }
    Id Cos(Id a) { return Ext1(glslCos, tFloat, a); }
    Id V3Sin(Id a) { return Ext1(glslSin, tVec3, a); }
    Id V3Cos(Id a) { return Ext1(glslCos, tVec3, a); }
    Id V3Fract(Id a) { return Ext1(glslFract, tVec3, a); }
    Id Exp(Id a) { return Ext1(glslExp, tFloat, a); }
    Id Sqrt(Id a) { return Ext1(glslSqrt, tFloat, a); }
    Id FMin(Id a, Id b) { return Ext2(glslFMin, tFloat, a, b); }
    Id FMax(Id a, Id b) { return Ext2(glslFMax, tFloat, a, b); }
    Id FClamp(Id x, Id lo, Id hi) { return Ext3(glslFClamp, tFloat, x, lo, hi); }
    Id V3Clamp(Id x, Id lo, Id hi) { return Ext3(glslFClamp, tVec3, x, Splat3(lo), Splat3(hi)); }
    Id Pow(Id x, Id y) { return Ext2(glslPow, tFloat, FMax(x, Float(1e-6f)), y); }
    Id V3Pow(Id x, Id y) { return Ext2(glslPow, tVec3, Ext2(glslFMax, tVec3, x, Splat3(Float(1e-6f))), Splat3(y)); }
    Id SmoothStep(Id e0, Id e1, Id x) { return Ext3(glslSmoothStep, tFloat, e0, e1, x); }
    Id Mix(Id a, Id b, Id t) { return FAdd(a, FMul(FSub(b, a), t)); }
    Id V3Mix(Id a, Id b, Id t) { return V3Add(a, V3Scl(V3Sub(b, a), t)); }
    Id Len2(Id v) { return Ext1(glslLength, tFloat, v); }
    Id Len3(Id v) { return Ext1(glslLength, tFloat, v); }
    Id Norm3(Id v) { return Ext1(glslNormalize, tVec3, v); }
    Id Cross(Id a, Id b) { return Ext2(glslCross, tVec3, a, b); }
    Id Reflect(Id i, Id n) { return Ext2(glslReflect, tVec3, i, n); }

    Id Call(Id retTy, Id fnId, std::initializer_list<Id> args)
    {
        std::vector<uint32_t> w = { retTy, 0, fnId };
        const Id r = NewId();
        w[1] = r;
        w.insert(w.end(), args.begin(), args.end());
        CVec(opFunctionCall, w);
        return r;
    }

    template <class ThenFn>
    void If(Id cond, ThenFn&& thenFn)
    {
        const Id lThen = NewId(), lMerge = NewId();
        C(opSelectionMerge, { lMerge, 0 });
        C(opBranchConditional, { cond, lThen, lMerge });
        C(opLabel, { lThen });
        thenFn();
        C(opBranch, { lMerge });
        C(opLabel, { lMerge });
    }

    template <class ThenFn, class ElseFn>
    void IfElse(Id cond, ThenFn&& thenFn, ElseFn&& elseFn)
    {
        const Id lThen = NewId(), lElse = NewId(), lMerge = NewId();
        C(opSelectionMerge, { lMerge, 0 });
        C(opBranchConditional, { cond, lThen, lElse });
        C(opLabel, { lThen });
        thenFn();
        C(opBranch, { lMerge });
        C(opLabel, { lElse });
        elseFn();
        C(opBranch, { lMerge });
        C(opLabel, { lMerge });
    }

    // Structured loop: for (i = 0; i < limit; ++i) (or while (condFn()))
    template <class CondFn, class BodyFn>
    void Loop(CondFn&& condFn, BodyFn&& bodyFn)
    {
        const Id lHead = NewId(), lCond = NewId(), lBody = NewId(), lCont = NewId(), lMerge = NewId(), lBrk = NewId();
        C(opBranch, { lHead });
        C(opLabel, { lHead });
        C(opLoopMerge, { lMerge, lCont, 0 });
        C(opBranch, { lCond });
        C(opLabel, { lCond });
        const Id c = condFn();
        C(opSelectionMerge, { lBody, 0 });
        C(opBranchConditional, { c, lBody, lBrk });
        C(opLabel, { lBrk });
        C(opBranch, { lMerge });
        C(opLabel, { lBody });
        bodyFn();
        C(opBranch, { lCont });
        C(opLabel, { lCont });
        C(opBranch, { lHead });
        C(opLabel, { lMerge });
    }

    std::vector<uint32_t> Finish() const
    {
        std::vector<uint32_t> m = { 0x07230203u, 0x00010000u, 0u, bound_ + 1, 0u };
        for (auto* v : { &caps, &mem, &entry, &exec, &deco, &types, &code })
            m.insert(m.end(), v->begin(), v->end());
        return m;
    }

    std::vector<uint32_t> caps, mem, entry, exec, deco, types, code;
    Id glsl = 0;
    Id tVoid = 0, tBool = 0, tUint = 0, tFloat = 0, tVec2 = 0, tVec3 = 0, tVec4 = 0, tUvec3 = 0;
    Id pFnBool = 0, pFnUint = 0, pFnFloat = 0, pFnVec3 = 0, pFnVec4 = 0;
    Id cTrue = 0, cFalse = 0;

private:
    Id bound_ = 0;
    std::unordered_map<uint64_t, Id> ptrCache_;
    std::unordered_map<uint32_t, Id> fCache_, uCache_;
    std::vector<uint32_t> fnVars_, fnBody_;
    std::vector<uint32_t>* cur_ = nullptr;
    Id fnEntry_ = 0;
};

// Rotates a vec3 around the Z axis by angle `ang`.
Id RotateZ(Builder& b, Id p, Id ang)
{
    const Id ca = b.Cos(ang), sa = b.Sin(ang);
    const Id px = b.X(p), py = b.Y(p), pz = b.Z(p);
    const Id nx = b.FSub(b.FMul(px, ca), b.FMul(py, sa));
    const Id ny = b.FAdd(b.FMul(px, sa), b.FMul(py, ca));
    return b.Vec3(nx, ny, pz);
}

std::vector<uint32_t> BuildDemoSpirv()
{
    Builder b;
    b.InitCore();

    // ---- Buffer & PushConstant types (32 scalars = 128 bytes)
    const Id tRA = b.NewId(); Builder::Op(b.types, opTypeRuntimeArray, { tRA, b.tUint });
    const Id tBuf = b.NewId(); Builder::Op(b.types, opTypeStruct, { tBuf, tRA });
    std::vector<uint32_t> pushFields = { b.NewId() };
    for (int i = 0; i < 32; ++i) pushFields.push_back(i < 4 ? b.tUint : b.tFloat);
    Builder::OpVec(b.types, opTypeStruct, pushFields);
    const Id tPush = pushFields[0];

    const Id pBuf = b.PtrTy(scUniform, tBuf);
    const Id pBufElem = b.PtrTy(scUniform, b.tUint);
    const Id pPush = b.PtrTy(scPushConstant, tPush);
    const Id pPushU = b.PtrTy(scPushConstant, b.tUint);
    const Id pPushF = b.PtrTy(scPushConstant, b.tFloat);
    const Id pIn = b.PtrTy(scInput, b.tUvec3);

    const Id vBuf = b.NewId(); Builder::Op(b.types, opVariable, { pBuf, vBuf, scUniform });
    const Id vPush = b.NewId(); Builder::Op(b.types, opVariable, { pPush, vPush, scPushConstant });
    const Id vGid = b.NewId(); Builder::Op(b.types, opVariable, { pIn, vGid, scInput });

    // Pre-register member index constants 0..31
    Id idxU[32];
    for (uint32_t i = 0; i < 32; ++i) idxU[i] = b.Uint(i);

    // ---- Decorations
    Builder::Op(b.deco, opDecorate, { vGid, 11, 28 }); // BuiltIn GlobalInvocationId
    Builder::Op(b.deco, opDecorate, { vBuf, 34, 0 });  // DescriptorSet 0
    Builder::Op(b.deco, opDecorate, { vBuf, 33, 0 });  // Binding 0
    Builder::Op(b.deco, opDecorate, { tBuf, 3 });      // BufferBlock
    Builder::Op(b.deco, opDecorate, { tPush, 2 });     // Block
    Builder::Op(b.deco, opDecorate, { tRA, 6, 4 });    // ArrayStride 4
    Builder::Op(b.deco, opMemberDecorate, { tBuf, 0, 35, 0 });
    for (uint32_t i = 0; i < 32; ++i)
        Builder::Op(b.deco, opMemberDecorate, { tPush, i, 35, i * 4u });

    // ---- Entry point
    const Id fMain = b.NewId();
    Builder::OpStr(b.entry, opEntryPoint, { 5, fMain }, "main", { vGid }); // GLCompute
    Builder::Op(b.exec, opExecutionMode, { fMain, 17, 8, 8, 1 });          // LocalSize 8x8x1

    // ---- Helper Function 1: Palette(float t, uint palIdx) -> vec3
    const Id fnPalTy = b.FnTy(b.tVec3, { b.tFloat, b.tUint });
    const Id fnPal = b.NewId();
    {
        b.BeginFunc(b.tVec3, fnPal, fnPalTy);
        const Id pT = b.Param(b.tFloat);
        const Id pPal = b.Param(b.tUint);
        const Id vA = b.Var(b.pFnVec3, b.tVec3);
        const Id vB = b.Var(b.pFnVec3, b.tVec3);
        const Id vC = b.Var(b.pFnVec3, b.tVec3);
        const Id vD = b.Var(b.pFnVec3, b.tVec3);

        auto setP = [&](float ax, float ay, float az, float bx, float by, float bz,
                        float cx, float cy, float cz, float dx, float dy, float dz) {
            b.Store(vA, b.Vec3(b.Float(ax), b.Float(ay), b.Float(az)));
            b.Store(vB, b.Vec3(b.Float(bx), b.Float(by), b.Float(bz)));
            b.Store(vC, b.Vec3(b.Float(cx), b.Float(cy), b.Float(cz)));
            b.Store(vD, b.Vec3(b.Float(dx), b.Float(dy), b.Float(dz)));
        };

        b.IfElse(b.Bin(opIEqual, b.tBool, pPal, b.Uint(0)), [&] {
            setP(0.52f, 0.44f, 0.48f, 0.48f, 0.44f, 0.48f, 1.0f, 1.0f, 1.0f, 0.00f, 0.15f, 0.45f);
        }, [&] {
            b.IfElse(b.Bin(opIEqual, b.tBool, pPal, b.Uint(1)), [&] {
                setP(0.50f, 0.50f, 0.50f, 0.50f, 0.50f, 0.50f, 1.0f, 1.0f, 1.0f, 0.263f, 0.416f, 0.557f);
            }, [&] {
                b.IfElse(b.Bin(opIEqual, b.tBool, pPal, b.Uint(2)), [&] {
                    setP(0.55f, 0.35f, 0.20f, 0.45f, 0.40f, 0.30f, 1.0f, 0.8f, 0.5f, 0.00f, 0.10f, 0.25f);
                }, [&] {
                    b.IfElse(b.Bin(opIEqual, b.tBool, pPal, b.Uint(3)), [&] {
                        setP(0.20f, 0.55f, 0.55f, 0.30f, 0.45f, 0.45f, 1.0f, 1.0f, 0.8f, 0.50f, 0.20f, 0.10f);
                    }, [&] {
                        setP(0.52f, 0.54f, 0.58f, 0.42f, 0.44f, 0.48f, 1.0f, 1.0f, 1.0f, 0.05f, 0.08f, 0.12f);
                    });
                });
            });
        });

        const Id A = b.Load(b.tVec3, vA), B = b.Load(b.tVec3, vB), C = b.Load(b.tVec3, vC), D = b.Load(b.tVec3, vD);
        const Id ph = b.V3Scl(b.V3Add(b.V3Scl(C, pT), D), b.Float(6.2831853f));
        const Id col = b.V3Add(A, b.V3Mul(B, b.V3Cos(ph)));
        b.EndFunc(false, b.V3Clamp(col, b.Float(0.0f), b.Float(1.0f)));
    }

    // ---- Helper Function 2: MapScene(vec3 p, uint preset, float time, float morph) -> vec4(d, trap0, trap1, trap2)
    const Id fnMapTy = b.FnTy(b.tVec4, { b.tVec3, b.tUint, b.tFloat, b.tFloat });
    const Id fnMap = b.NewId();
    {
        b.BeginFunc(b.tVec4, fnMap, fnMapTy);
        const Id pP = b.Param(b.tVec3);
        const Id pPreset = b.Param(b.tUint);
        const Id pTime = b.Param(b.tFloat);
        const Id pMorph = b.Param(b.tFloat);

        const Id vZ = b.Var(b.pFnVec3, b.tVec3);
        const Id vDr = b.Var(b.pFnFloat, b.tFloat);
        const Id vScale = b.Var(b.pFnFloat, b.tFloat);
        const Id vT0 = b.Var(b.pFnFloat, b.tFloat);
        const Id vT1 = b.Var(b.pFnFloat, b.tFloat);
        const Id vT2 = b.Var(b.pFnFloat, b.tFloat);
        const Id vI = b.Var(b.pFnUint, b.tUint);
        const Id vOut = b.Var(b.pFnVec4, b.tVec4);

        b.IfElse(b.Bin(opIEqual, b.tBool, pPreset, b.Uint(kPresetMandelbox)), [&] {
            // Mandelbox 3D
            b.Store(vZ, pP);
            b.Store(vDr, b.Float(1.0f));
            b.Store(vT0, b.Float(1e6f));
            b.Store(vT1, b.Float(1e6f));
            b.Store(vT2, b.Float(0.0f));
            const Id sc = b.FAdd(b.Float(-1.75f), b.FAdd(b.FMul(b.Float(0.35f), pMorph),
                                 b.FMul(b.Float(0.04f), b.Sin(b.FMul(pTime, b.Float(0.4f))))));
            const Id absSc = b.Abs(sc);
            b.Store(vI, b.Uint(0));
            b.Loop([&] { return b.Bin(opULessThan, b.tBool, b.Load(b.tUint, vI), b.Uint(10)); }, [&] {
                const Id z0 = b.Load(b.tVec3, vZ);
                const Id clamped = b.V3Clamp(z0, b.Float(-1.0f), b.Float(1.0f));
                const Id zb = b.V3Sub(b.V3Scl(clamped, b.Float(2.0f)), z0);
                const Id r2 = b.Dot(zb, zb);
                b.Store(vT0, b.FMin(b.Load(b.tFloat, vT0), b.Len2(b.XY(zb))));
                b.Store(vT1, b.FMin(b.Load(b.tFloat, vT1), r2));
                const Id k = b.FClamp(b.FDiv(b.Float(1.0f), b.FMax(r2, b.Float(0.01f))), b.Float(1.0f), b.Float(4.0f));
                const Id zs = b.V3Scl(zb, k);
                const Id dr = b.FMul(b.Load(b.tFloat, vDr), k);
                b.Store(vZ, b.V3Add(b.V3Scl(zs, sc), pP));
                b.Store(vDr, b.FAdd(b.FMul(dr, absSc), b.Float(1.0f)));
                b.Store(vT2, b.FAdd(b.Load(b.tFloat, vT2), b.FSub(k, b.Float(1.0f))));
                b.Store(vI, b.Bin(opIAdd, b.tUint, b.Load(b.tUint, vI), b.Uint(1)));
            });
            const Id d = b.FMul(b.Float(0.75f), b.FDiv(b.Len3(b.Load(b.tVec3, vZ)), b.Abs(b.Load(b.tFloat, vDr))));
            b.Store(vOut, b.Vec4(d, b.Load(b.tFloat, vT0), b.Load(b.tFloat, vT1), b.Load(b.tFloat, vT2)));
        }, [&] {
            b.IfElse(b.Bin(opIEqual, b.tBool, pPreset, b.Uint(kPresetGyroid)), [&] {
                // Gyroid Lattice
                const Id ang = b.FAdd(b.FMul(b.Z(pP), b.FAdd(b.Float(0.14f), b.FMul(b.Float(0.10f), pMorph))),
                                      b.FMul(pTime, b.Float(0.12f)));
                const Id qr = RotateZ(b, pP, ang);
                const Id q = b.Vec3(b.X(qr), b.Y(qr), b.FAdd(b.Z(qr), b.FMul(pTime, b.Float(0.65f))));
                const Id q1 = b.V3Scl(q, b.Float(1.45f));
                const Id g1 = b.Dot(b.V3Sin(q1), b.V3Cos(b.YZX(q1)));
                const Id q2 = b.V3Add(b.V3Scl(q, b.Float(2.9f)), b.Vec3(b.Float(0.4f), b.Float(-0.3f), b.Float(0.7f)));
                const Id g2 = b.Dot(b.V3Sin(q2), b.V3Cos(b.YZX(q2)));
                const Id g = b.FAdd(g1, b.FMul(b.Float(0.22f), g2));
                const Id thick = b.FAdd(b.Float(0.16f), b.FMul(b.Float(0.06f), pMorph));
                const Id dShell = b.FMul(b.FSub(b.Abs(g), thick), b.Float(0.45f));
                const Id tunnel = b.FSub(b.Float(0.55f), b.Len2(b.XY(q)));
                const Id d = b.FMax(dShell, tunnel);
                const Id tr2 = b.FAdd(b.Float(0.5f), b.FMul(b.Float(0.5f), b.Sin(b.FMul(b.Z(q), b.Float(0.7f)))));
                b.Store(vOut, b.Vec4(d, b.Abs(g1), b.FMul(b.Len2(b.XY(q)), b.Float(0.35f)), tr2));
            }, [&] {
                // Apollonian Sphere
                b.Store(vZ, pP);
                b.Store(vScale, b.Float(1.0f));
                b.Store(vT0, b.Float(1e6f));
                b.Store(vT1, b.Float(0.0f));
                const Id kBias = b.FAdd(b.Float(1.22f), b.FAdd(b.FMul(b.Float(0.18f), pMorph),
                                        b.FMul(b.Float(0.04f), b.Sin(b.FMul(pTime, b.Float(0.5f))))));
                b.Store(vI, b.Uint(0));
                b.Loop([&] { return b.Bin(opULessThan, b.tBool, b.Load(b.tUint, vI), b.Uint(8)); }, [&] {
                    const Id z0 = b.Load(b.tVec3, vZ);
                    const Id frac = b.V3Fract(b.V3Add(b.V3Scl(z0, b.Float(0.5f)), b.Splat3(b.Float(0.5f))));
                    const Id q = b.V3Add(b.Splat3(b.Float(-1.0f)), b.V3Scl(frac, b.Float(2.0f)));
                    const Id r2 = b.Dot(q, q);
                    b.Store(vT0, b.FMin(b.Load(b.tFloat, vT0), r2));
                    const Id k = b.FDiv(kBias, b.FMax(r2, b.Float(0.08f)));
                    b.Store(vZ, b.V3Scl(q, k));
                    b.Store(vScale, b.FMul(b.Load(b.tFloat, vScale), k));
                    b.Store(vT1, b.FAdd(b.Load(b.tFloat, vT1), k));
                    b.Store(vI, b.Bin(opIAdd, b.tUint, b.Load(b.tUint, vI), b.Uint(1)));
                });
                const Id qf = b.Load(b.tVec3, vZ);
                const Id dLat = b.FDiv(b.FMul(b.Float(0.22f), b.Abs(b.Y(qf))), b.Load(b.tFloat, vScale));
                const Id rp = b.Len3(pP);
                const Id d = b.FMax(dLat, b.FMax(b.FSub(rp, b.Float(2.6f)), b.FSub(b.Float(0.55f), rp)));
                b.Store(vOut, b.Vec4(d, b.Load(b.tFloat, vT0), b.FMul(b.Load(b.tFloat, vT1), b.Float(0.08f)), b.FMul(rp, b.Float(0.35f))));
            });
        });

        b.EndFunc(false, b.Load(b.tVec4, vOut));
    }

    // ---- Helper Function 3: CalcNormal(vec3 p, uint preset, float time, float morph, float eps) -> vec3
    const Id fnNormTy = b.FnTy(b.tVec3, { b.tVec3, b.tUint, b.tFloat, b.tFloat, b.tFloat });
    const Id fnNorm = b.NewId();
    {
        b.BeginFunc(b.tVec3, fnNorm, fnNormTy);
        const Id pP = b.Param(b.tVec3), pPr = b.Param(b.tUint), pTm = b.Param(b.tFloat), pMo = b.Param(b.tFloat), pEps = b.Param(b.tFloat);
        auto tap = [&](float sx, float sy, float sz) {
            const Id e = b.Vec3(b.Float(sx), b.Float(sy), b.Float(sz));
            const Id q = b.V3Add(pP, b.V3Scl(e, pEps));
            const Id m = b.Call(b.tVec4, fnMap, { q, pPr, pTm, pMo });
            return b.V3Scl(e, b.X(m));
        };
        const Id n0 = tap(1.0f, -1.0f, -1.0f);
        const Id n1 = tap(-1.0f, -1.0f, 1.0f);
        const Id n2 = tap(-1.0f, 1.0f, -1.0f);
        const Id n3 = tap(1.0f, 1.0f, 1.0f);
        const Id sum = b.V3Add(b.V3Add(n0, n1), b.V3Add(n2, n3));
        b.EndFunc(false, b.Norm3(sum));
    }

    // ---- Helper Function 4: CalcAO(vec3 p, vec3 n, uint preset, float time, float morph) -> float
    const Id fnAoTy = b.FnTy(b.tFloat, { b.tVec3, b.tVec3, b.tUint, b.tFloat, b.tFloat });
    const Id fnAo = b.NewId();
    {
        b.BeginFunc(b.tFloat, fnAo, fnAoTy);
        const Id pP = b.Param(b.tVec3), pN = b.Param(b.tVec3), pPr = b.Param(b.tUint), pTm = b.Param(b.tFloat), pMo = b.Param(b.tFloat);
        auto aoTap = [&](float h, float w) {
            const Id d = b.X(b.Call(b.tVec4, fnMap, { b.V3Add(pP, b.V3Scl(pN, b.Float(h))), pPr, pTm, pMo }));
            return b.FMul(b.FSub(b.Float(h), d), b.Float(w));
        };
        const Id occ = b.FAdd(aoTap(0.04f, 1.6f), b.FAdd(aoTap(0.12f, 0.9f), aoTap(0.28f, 0.5f)));
        b.EndFunc(false, b.FClamp(b.FSub(b.Float(1.0f), occ), b.Float(0.05f), b.Float(1.0f)));
    }

    // ---- Helper Function 5: CalcShadow(vec3 ro, vec3 rd, uint preset, float time, float morph) -> float
    const Id fnShadTy = b.FnTy(b.tFloat, { b.tVec3, b.tVec3, b.tUint, b.tFloat, b.tFloat });
    const Id fnShad = b.NewId();
    {
        b.BeginFunc(b.tFloat, fnShad, fnShadTy);
        const Id pRo = b.Param(b.tVec3), pRd = b.Param(b.tVec3), pPr = b.Param(b.tUint), pTm = b.Param(b.tFloat), pMo = b.Param(b.tFloat);
        const Id vRes = b.Var(b.pFnFloat, b.tFloat);
        const Id vT = b.Var(b.pFnFloat, b.tFloat);
        const Id vI = b.Var(b.pFnUint, b.tUint);
        const Id vAlive = b.Var(b.pFnBool, b.tBool);
        b.Store(vRes, b.Float(1.0f));
        b.Store(vT, b.Float(0.04f));
        b.Store(vI, b.Uint(0));
        b.Store(vAlive, b.cTrue);
        b.Loop([&] {
            const Id c1 = b.Bin(opULessThan, b.tBool, b.Load(b.tUint, vI), b.Uint(12));
            return b.Bin(opLogicalAnd, b.tBool, c1, b.Load(b.tBool, vAlive));
        }, [&] {
            const Id t = b.Load(b.tFloat, vT);
            const Id h = b.X(b.Call(b.tVec4, fnMap, { b.V3Add(pRo, b.V3Scl(pRd, t)), pPr, pTm, pMo }));
            b.IfElse(b.Bin(opFOrdLessThan, b.tBool, h, b.Float(0.002f)), [&] {
                b.Store(vRes, b.Float(0.0f));
                b.Store(vAlive, b.cFalse);
            }, [&] {
                const Id s = b.FDiv(b.FMul(b.Float(6.0f), h), t);
                b.Store(vRes, b.FMin(b.Load(b.tFloat, vRes), s));
                const Id nt = b.FAdd(t, b.FClamp(h, b.Float(0.03f), b.Float(0.35f)));
                b.Store(vT, nt);
                b.If(b.Bin(opFOrdGreaterThan, b.tBool, nt, b.Float(4.5f)), [&] { b.Store(vAlive, b.cFalse); });
            });
            b.Store(vI, b.Bin(opIAdd, b.tUint, b.Load(b.tUint, vI), b.Uint(1)));
        });
        b.EndFunc(false, b.FClamp(b.Load(b.tFloat, vRes), b.Float(0.0f), b.Float(1.0f)));
    }

    // ---- Main entry point
    const Id fnMainTy = b.FnTy(b.tVoid, {});
    {
        b.BeginFunc(b.tVoid, fMain, fnMainTy);
        const Id vT = b.Var(b.pFnFloat, b.tFloat);
        const Id vGlow = b.Var(b.pFnFloat, b.tFloat);
        const Id vHit = b.Var(b.pFnBool, b.tBool);
        const Id vAlive = b.Var(b.pFnBool, b.tBool);
        const Id vTrap = b.Var(b.pFnVec4, b.tVec4);
        const Id vI = b.Var(b.pFnUint, b.tUint);
        const Id vCol = b.Var(b.pFnVec3, b.tVec3);
        const Id vTrans = b.Var(b.pFnFloat, b.tFloat);
        const Id vAccum = b.Var(b.pFnVec3, b.tVec3);

        auto loadU = [&](uint32_t m) {
            const Id p = b.NewId(); b.C(opAccessChain, { pPushU, p, vPush, idxU[m] });
            return b.Load(b.tUint, p);
        };
        auto loadF = [&](uint32_t m) {
            const Id p = b.NewId(); b.C(opAccessChain, { pPushF, p, vPush, idxU[m] });
            return b.Load(b.tFloat, p);
        };

        const Id gid = b.Load(b.tUvec3, vGid);
        const Id x = b.NewId(); b.C(opCompositeExtract, { b.tUint, x, gid, 0 });
        const Id y = b.NewId(); b.C(opCompositeExtract, { b.tUint, y, gid, 1 });
        const Id width = loadU(0), height = loadU(1), mode = loadU(2), maxSteps = loadU(3);
        const Id inB = b.Bin(opLogicalAnd, b.tBool,
                              b.Bin(opULessThan, b.tBool, x, width),
                              b.Bin(opULessThan, b.tBool, y, height));

        b.If(inB, [&] {
            const Id preset = b.Bin(opBitwiseAnd, b.tUint, mode, b.Uint(3));
            const Id palIdx = b.Bin(opBitwiseAnd, b.tUint, b.Bin(opShiftRightLogical, b.tUint, mode, b.Uint(4)), b.Uint(7));

            const Id time = loadF(4), fovScale = loadF(5), exposure = loadF(6), glowAmt = loadF(7);
            const Id safeCx = loadF(8), safeCy = loadF(9), detail = loadF(10), palShift = loadF(11);
            const Id camPos = b.Vec3(loadF(12), loadF(13), loadF(14));
            const Id morph = loadF(15);
            const Id camRight = b.Vec3(loadF(16), loadF(17), loadF(18));
            const Id aoStr = loadF(19);
            const Id camUp = b.Vec3(loadF(20), loadF(21), loadF(22));
            const Id shadStr = loadF(23);
            const Id camFwd = b.Vec3(loadF(24), loadF(25), loadF(26));

            const Id fx = b.FAdd(b.Un(opConvertUToF, b.tFloat, x), b.Float(0.5f));
            const Id fy = b.FAdd(b.Un(opConvertUToF, b.tFloat, y), b.Float(0.5f));
            const Id fw = b.Un(opConvertUToF, b.tFloat, width);
            const Id fh = b.Un(opConvertUToF, b.tFloat, height);
            const Id aspect = b.FDiv(fw, fh);
            const Id ux = b.FMul(b.FSub(b.FDiv(fx, fw), safeCx), aspect);
            const Id uy = b.FSub(safeCy, b.FDiv(fy, fh));
            const Id rd = b.Norm3(b.V3Add(camFwd, b.V3Scl(b.V3Add(b.V3Scl(camRight, ux), b.V3Scl(camUp, uy)), fovScale)));

            // Background sky gradient
            const Id skyT = b.FClamp(b.FAdd(b.FMul(b.Y(rd), b.Float(0.5f)), b.Float(0.5f)), b.Float(0.0f), b.Float(1.0f));
            const Id skyLo = b.Vec3(b.Float(0.015f), b.Float(0.018f), b.Float(0.030f));
            const Id skyHi = b.V3Scl(b.Call(b.tVec3, fnPal, { b.FAdd(b.Float(0.65f), palShift), palIdx }), b.Float(0.14f));
            const Id skyCol = b.V3Mix(skyLo, skyHi, skyT);

            b.IfElse(b.Bin(opIEqual, b.tBool, preset, b.Uint(kPresetPlasma)), [&] {
                // Volumetric Plasma Vortex
                b.Store(vTrans, b.Float(1.0f));
                b.Store(vAccum, b.V3Scl(skyCol, b.Float(0.55f)));
                b.Store(vT, b.Float(0.45f));
                b.Store(vI, b.Uint(0));
                const Id stepsP = b.Uint(56);
                const Id dt = b.Float(0.115f);
                b.Loop([&] {
                    const Id c1 = b.Bin(opULessThan, b.tBool, b.Load(b.tUint, vI), stepsP);
                    const Id c2 = b.Bin(opFOrdGreaterThan, b.tBool, b.Load(b.tFloat, vTrans), b.Float(0.02f));
                    return b.Bin(opLogicalAnd, b.tBool, c1, c2);
                }, [&] {
                    const Id t = b.Load(b.tFloat, vT);
                    const Id p = b.V3Add(camPos, b.V3Scl(rd, t));
                    const Id rad = b.Len2(b.XY(p));
                    const Id ang = b.FAdd(b.FMul(b.Float(0.55f), rad), b.FSub(b.FMul(morph, b.Float(1.2f)), b.FMul(time, b.Float(0.45f))));
                    const Id q = RotateZ(b, p, ang);
                    const Id w0 = b.V3Add(b.V3Scl(q, b.Float(1.1f)), b.Vec3(b.Float(0.0f), b.Float(0.0f), b.FMul(time, b.Float(0.4f))));
                    const Id w1 = b.V3Add(w0, b.V3Scl(b.V3Sin(b.V3Add(b.V3Scl(b.YZX(w0), b.Float(1.7f)), b.Splat3(b.FMul(time, b.Float(0.55f))))), b.Float(0.55f)));
                    const Id n1 = b.Abs(b.Dot(b.V3Sin(w1), b.V3Cos(b.ZXY(w1))));
                    const Id w2 = b.V3Add(b.V3Scl(w1, b.Float(2.1f)), b.Vec3(b.Float(1.7f), b.Float(-0.9f), b.FMul(time, b.Float(-0.7f))));
                    const Id n2 = b.Abs(b.Dot(b.V3Sin(w2), b.V3Cos(b.YZX(w2))));
                    const Id field = b.FSub(b.Float(1.35f), b.FAdd(b.FMul(b.Float(0.65f), n1), b.FMul(b.Float(0.35f), n2)));
                    const Id env = b.Exp(b.FMul(b.Float(-0.24f), b.Dot(p, p)));
                    const Id core = b.FMul(b.FMul(b.Exp(b.FMul(rad, b.Float(-1.8f))), b.Exp(b.FMul(b.Abs(b.Z(p)), b.Float(-0.35f)))), b.Float(0.45f));
                    const Id dens = b.FAdd(b.FMul(env, b.SmoothStep(b.Float(0.15f), b.Float(1.45f), field)), core);
                    const Id tr = b.Load(b.tFloat, vTrans);
                    const Id pcol = b.Call(b.tVec3, fnPal, { b.FAdd(b.FAdd(b.FMul(n1, b.Float(0.35f)), b.FMul(rad, b.Float(0.22f))), palShift), palIdx });
                    const Id emit = b.V3Scl(pcol, b.FMul(b.FMul(tr, dens), b.FAdd(b.Float(0.55f), b.FMul(glowAmt, b.Float(0.45f)))));
                    b.Store(vAccum, b.V3Add(b.Load(b.tVec3, vAccum), emit));
                    b.Store(vTrans, b.FMul(tr, b.Exp(b.FMul(dens, b.Float(-0.42f)))));
                    b.Store(vT, b.FAdd(t, dt));
                    b.Store(vI, b.Bin(opIAdd, b.tUint, b.Load(b.tUint, vI), b.Uint(1)));
                });
                b.Store(vCol, b.Load(b.tVec3, vAccum));
            }, [&] {
                // SDF Raymarcher (Mandelbox 3D / Gyroid Lattice / Apollonian Sphere)
                b.Store(vT, b.Float(0.05f));
                b.Store(vGlow, b.Float(0.0f));
                b.Store(vHit, b.cFalse);
                b.Store(vAlive, b.cTrue);
                b.Store(vTrap, b.Vec4(b.Float(0.0f), b.Float(0.0f), b.Float(0.0f), b.Float(0.0f)));
                b.Store(vI, b.Uint(0));

                const Id hitBase = b.FDiv(b.Float(0.0012f), b.FMax(detail, b.Float(0.25f)));
                b.Loop([&] {
                    const Id c1 = b.Bin(opULessThan, b.tBool, b.Load(b.tUint, vI), maxSteps);
                    return b.Bin(opLogicalAnd, b.tBool, c1, b.Load(b.tBool, vAlive));
                }, [&] {
                    const Id t = b.Load(b.tFloat, vT);
                    const Id p = b.V3Add(camPos, b.V3Scl(rd, t));
                    const Id res = b.Call(b.tVec4, fnMap, { p, preset, time, morph });
                    const Id d = b.X(res);
                    b.Store(vTrap, res);
                    const Id gStep = b.FMul(b.Exp(b.FMul(b.Abs(d), b.Float(-18.0f))), b.Float(0.022f));
                    b.Store(vGlow, b.FAdd(b.Load(b.tFloat, vGlow), gStep));
                    const Id eps = b.FMax(b.Float(0.0005f), b.FMul(hitBase, t));
                    b.IfElse(b.Bin(opFOrdLessThan, b.tBool, d, eps), [&] {
                        b.Store(vHit, b.cTrue);
                        b.Store(vAlive, b.cFalse);
                    }, [&] {
                        const Id nt = b.FAdd(t, d);
                        b.Store(vT, nt);
                        b.If(b.Bin(opFOrdGreaterThan, b.tBool, nt, b.Float(24.0f)), [&] { b.Store(vAlive, b.cFalse); });
                    });
                    b.Store(vI, b.Bin(opIAdd, b.tUint, b.Load(b.tUint, vI), b.Uint(1)));
                });

                const Id glowVal = b.FMul(b.Load(b.tFloat, vGlow), glowAmt);
                const Id glowCol = b.V3Scl(b.Call(b.tVec3, fnPal, { b.FAdd(b.Float(0.25f), palShift), palIdx }), glowVal);

                b.IfElse(b.Load(b.tBool, vHit), [&] {
                    const Id t = b.Load(b.tFloat, vT);
                    const Id p = b.V3Add(camPos, b.V3Scl(rd, t));
                    const Id nEps = b.FMax(b.Float(0.0008f), b.FMul(hitBase, b.FMul(t, b.Float(1.3f))));
                    const Id n = b.Call(b.tVec3, fnNorm, { p, preset, time, morph, nEps });
                    const Id aoRaw = b.Call(b.tFloat, fnAo, { p, n, preset, time, morph });
                    const Id ao = b.Mix(b.Float(1.0f), aoRaw, aoStr);

                    const Id lDir = b.Norm3(b.Vec3(b.Float(0.65f), b.Float(0.85f), b.Float(0.45f)));
                    const Id shRaw = b.Call(b.tFloat, fnShad, { b.V3Add(p, b.V3Scl(n, b.FMul(nEps, b.Float(2.5f)))), lDir, preset, time, morph });
                    const Id sh = b.Mix(b.Float(1.0f), shRaw, shadStr);

                    const Id trap = b.Load(b.tVec4, vTrap);
                    const Id matT = b.FAdd(b.FAdd(b.FMul(b.Y(trap), b.Float(0.55f)), b.FMul(b.Z(trap), b.Float(0.28f))),
                                           b.FAdd(b.FMul(b.W(trap), b.Float(0.06f)), palShift));
                    const Id baseCol = b.Call(b.tVec3, fnPal, { matT, palIdx });

                    const Id ndl = b.FMax(b.Dot(n, lDir), b.Float(0.0f));
                    const Id hVec = b.Norm3(b.V3Sub(lDir, rd));
                    const Id spec = b.Pow(b.FMax(b.Dot(n, hVec), b.Float(0.0f)), b.Float(36.0f));
                    const Id fres = b.Pow(b.FClamp(b.FAdd(b.Float(1.0f), b.Dot(rd, n)), b.Float(0.0f), b.Float(1.0f)), b.Float(3.5f));
                    const Id rimCol = b.Call(b.tVec3, fnPal, { b.FAdd(matT, b.Float(0.42f)), palIdx });

                    const Id diffTerm = b.V3Scl(baseCol, b.FAdd(b.FMul(b.Float(0.22f), ao), b.FMul(b.FMul(ndl, sh), b.Float(1.15f))));
                    const Id specTerm = b.V3Scl(b.Vec3(b.Float(1.0f), b.Float(0.95f), b.Float(0.90f)), b.FMul(b.FMul(spec, sh), b.Float(0.75f)));
                    const Id rimTerm = b.V3Scl(rimCol, b.FMul(b.FMul(fres, ao), b.FAdd(b.Float(0.35f), b.FMul(glowAmt, b.Float(0.55f)))));
                    const Id lit = b.V3Add(b.V3Add(diffTerm, specTerm), rimTerm);

                    const Id fog = b.Exp(b.FMul(b.Float(-0.008f), b.FMul(t, t)));
                    b.Store(vCol, b.V3Add(b.V3Mix(skyCol, lit, fog), glowCol));
                }, [&] {
                    b.Store(vCol, b.V3Add(skyCol, glowCol));
                });
            });

            // ACES filmic tone map + gamma 2.2 + subtle vignette
            const Id raw = b.V3Scl(b.Load(b.tVec3, vCol), exposure);
            const Id num = b.V3Mul(raw, b.V3Add(b.V3Scl(raw, b.Float(2.51f)), b.Splat3(b.Float(0.03f))));
            const Id den = b.V3Add(b.V3Mul(raw, b.V3Add(b.V3Scl(raw, b.Float(2.43f)), b.Splat3(b.Float(0.59f)))), b.Splat3(b.Float(0.14f)));
            const Id mapped = b.V3Clamp(b.Vec3(b.FDiv(b.X(num), b.X(den)), b.FDiv(b.Y(num), b.Y(den)), b.FDiv(b.Z(num), b.Z(den))),
                                        b.Float(0.0f), b.Float(1.0f));
            const Id gam = b.V3Pow(mapped, b.Float(1.0f / 2.2f));
            const Id vig = b.FClamp(b.FSub(b.Float(1.05f), b.FMul(b.Float(0.28f), b.FAdd(b.FMul(ux, ux), b.FMul(uy, uy)))), b.Float(0.45f), b.Float(1.0f));
            const Id fin = b.V3Clamp(b.V3Scl(gam, vig), b.Float(0.0f), b.Float(1.0f));

            auto toByte = [&](Id ch) {
                const Id s = b.FAdd(b.FMul(ch, b.Float(255.0f)), b.Float(0.5f));
                return b.Un(opConvertFToU, b.tUint, s);
            };
            const Id rU = toByte(b.X(fin)), gU = toByte(b.Y(fin)), bU = toByte(b.Z(fin));
            const Id pk = b.Bin(opBitwiseOr, b.tUint,
                                b.Bin(opBitwiseOr, b.tUint, rU, b.Bin(opShiftLeftLogical, b.tUint, gU, b.Uint(8))),
                                b.Bin(opBitwiseOr, b.tUint, b.Bin(opShiftLeftLogical, b.tUint, bU, b.Uint(16)), b.Uint(0xFF000000u)));
            const Id idx = b.Bin(opIAdd, b.tUint, b.Bin(opIMul, b.tUint, y, width), x);
            const Id dst = b.NewId(); b.C(opAccessChain, { pBufElem, dst, vBuf, idxU[0], idx });
            b.Store(dst, pk);
        });

        b.EndFunc(true);
    }

    return b.Finish();
}

} // namespace spv

// ===================================================================================================
// D3D11 HLSL mirror (exact same math and 128-byte constant layout)
// ===================================================================================================
const char* kHlsl = R"(
cbuffer P : register(b0) {
    uint width, height, mode, maxSteps;
    float time, fovScale, exposure, glowAmt;
    float safeCx, safeCy, detail, palShift;
    float4 camPosMorph;
    float4 camRightAo;
    float4 camUpShadow;
    float4 camFwdSlow;
    float4 extra;
};

RWTexture2D<unorm float4> outTex : register(u0);

float3 RotateZ(float3 p, float ang)
{
    float ca = cos(ang), sa = sin(ang);
    return float3(p.x * ca - p.y * sa, p.x * sa + p.y * ca, p.z);
}

float3 Palette(float t, uint palIdx)
{
    float3 a, b, c, d;
    if (palIdx == 0u)      { a = float3(0.52, 0.44, 0.48); b = float3(0.48, 0.44, 0.48); c = float3(1.0, 1.0, 1.0); d = float3(0.00, 0.15, 0.45); }
    else if (palIdx == 1u) { a = float3(0.50, 0.50, 0.50); b = float3(0.50, 0.50, 0.50); c = float3(1.0, 1.0, 1.0); d = float3(0.263, 0.416, 0.557); }
    else if (palIdx == 2u) { a = float3(0.55, 0.35, 0.20); b = float3(0.45, 0.40, 0.30); c = float3(1.0, 0.8, 0.5); d = float3(0.00, 0.10, 0.25); }
    else if (palIdx == 3u) { a = float3(0.20, 0.55, 0.55); b = float3(0.30, 0.45, 0.45); c = float3(1.0, 1.0, 0.8); d = float3(0.50, 0.20, 0.10); }
    else                   { a = float3(0.52, 0.54, 0.58); b = float3(0.42, 0.44, 0.48); c = float3(1.0, 1.0, 1.0); d = float3(0.05, 0.08, 0.12); }
    return clamp(a + b * cos(6.2831853 * (c * t + d)), 0.0, 1.0);
}

float4 MapScene(float3 p, uint preset, float tm, float morph)
{
    if (preset == 0u) {
        float3 z = p;
        float dr = 1.0, t0 = 1e6, t1 = 1e6, t2 = 0.0;
        float sc = -1.75 + 0.35 * morph + 0.04 * sin(tm * 0.4);
        float absSc = abs(sc);
        for (uint i = 0u; i < 10u; ++i) {
            z = clamp(z, -1.0, 1.0) * 2.0 - z;
            float r2 = dot(z, z);
            t0 = min(t0, length(z.xy));
            t1 = min(t1, r2);
            float k = clamp(1.0 / max(r2, 0.01), 1.0, 4.0);
            z *= k; dr *= k;
            z = z * sc + p;
            dr = dr * absSc + 1.0;
            t2 += k - 1.0;
        }
        return float4(0.75 * length(z) / abs(dr), t0, t1, t2);
    } else if (preset == 1u) {
        float ang = p.z * (0.14 + 0.10 * morph) + tm * 0.12;
        float3 q = RotateZ(p, ang);
        q.z += tm * 0.65;
        float3 q1 = q * 1.45;
        float g1 = dot(sin(q1), cos(q1.yzx));
        float3 q2 = q * 2.9 + float3(0.4, -0.3, 0.7);
        float g2 = dot(sin(q2), cos(q2.yzx));
        float g = g1 + 0.22 * g2;
        float dShell = (abs(g) - (0.16 + 0.06 * morph)) * 0.45;
        float tunnel = 0.55 - length(q.xy);
        return float4(max(dShell, tunnel), abs(g1), length(q.xy) * 0.35, 0.5 + 0.5 * sin(q.z * 0.7));
    } else {
        float3 q = p;
        float sc = 1.0, t0 = 1e6, t1 = 0.0;
        float kBias = 1.22 + 0.18 * morph + 0.04 * sin(tm * 0.5);
        for (uint i = 0u; i < 8u; ++i) {
            q = -1.0 + 2.0 * frac(0.5 * q + 0.5);
            float r2 = dot(q, q);
            t0 = min(t0, r2);
            float k = kBias / max(r2, 0.08);
            q *= k; sc *= k; t1 += k;
        }
        float dLat = 0.22 * abs(q.y) / sc;
        float rp = length(p);
        float d = max(dLat, max(rp - 2.6, 0.55 - rp));
        return float4(d, t0, t1 * 0.08, rp * 0.35);
    }
}

float3 CalcNormal(float3 p, uint preset, float tm, float morph, float eps)
{
    float3 e1 = float3( 1, -1, -1), e2 = float3(-1, -1,  1), e3 = float3(-1,  1, -1), e4 = float3( 1,  1,  1);
    return normalize(e1 * MapScene(p + e1 * eps, preset, tm, morph).x +
                     e2 * MapScene(p + e2 * eps, preset, tm, morph).x +
                     e3 * MapScene(p + e3 * eps, preset, tm, morph).x +
                     e4 * MapScene(p + e4 * eps, preset, tm, morph).x);
}

float CalcAO(float3 p, float3 n, uint preset, float tm, float morph)
{
    float occ = (0.04 - MapScene(p + n * 0.04, preset, tm, morph).x) * 1.6 +
                (0.12 - MapScene(p + n * 0.12, preset, tm, morph).x) * 0.9 +
                (0.28 - MapScene(p + n * 0.28, preset, tm, morph).x) * 0.5;
    return clamp(1.0 - occ, 0.05, 1.0);
}

float CalcShadow(float3 ro, float3 rd, uint preset, float tm, float morph)
{
    float res = 1.0, t = 0.04;
    for (uint i = 0u; i < 12u; ++i) {
        float h = MapScene(ro + rd * t, preset, tm, morph).x;
        if (h < 0.002) return 0.0;
        res = min(res, 6.0 * h / t);
        t += clamp(h, 0.03, 0.35);
        if (t > 4.5) break;
    }
    return clamp(res, 0.0, 1.0);
}

[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= width || id.y >= height) return;
    uint preset = mode & 3u;
    uint palIdx = (mode >> 4) & 7u;

    float3 camPos = camPosMorph.xyz; float morph = camPosMorph.w;
    float3 camRight = camRightAo.xyz; float aoStr = camRightAo.w;
    float3 camUp = camUpShadow.xyz; float shadStr = camUpShadow.w;
    float3 camFwd = camFwdSlow.xyz;

    float fw = (float)width, fh = (float)height;
    float aspect = fw / fh;
    float ux = (((float)id.x + 0.5) / fw - safeCx) * aspect;
    float uy = safeCy - ((float)id.y + 0.5) / fh;
    float3 rd = normalize(camFwd + (camRight * ux + camUp * uy) * fovScale);

    float skyT = clamp(rd.y * 0.5 + 0.5, 0.0, 1.0);
    float3 skyLo = float3(0.015, 0.018, 0.030);
    float3 skyHi = Palette(0.65 + palShift, palIdx) * 0.14;
    float3 skyCol = lerp(skyLo, skyHi, skyT);
    float3 col = skyCol;

    if (preset == 2u) {
        float trans = 1.0;
        float3 accum = skyCol * 0.55;
        float t = 0.45;
        for (uint i = 0u; i < 56u && trans > 0.02; ++i) {
            float3 p = camPos + rd * t;
            float rad = length(p.xy);
            float ang = 0.55 * rad + morph * 1.2 - time * 0.45;
            float3 q = RotateZ(p, ang);
            float3 w0 = q * 1.1 + float3(0.0, 0.0, time * 0.4);
            float3 w1 = w0 + sin(w0.yzx * 1.7 + time * 0.55) * 0.55;
            float n1 = abs(dot(sin(w1), cos(w1.zxy)));
            float3 w2 = w1 * 2.1 + float3(1.7, -0.9, -time * 0.7);
            float n2 = abs(dot(sin(w2), cos(w2.yzx)));
            float field = 1.35 - (0.65 * n1 + 0.35 * n2);
            float env = exp(-0.24 * dot(p, p));
            float core = exp(rad * -1.8) * exp(abs(p.z) * -0.35) * 0.45;
            float dens = env * smoothstep(0.15, 1.45, field) + core;
            float3 pcol = Palette(n1 * 0.35 + rad * 0.22 + palShift, palIdx);
            accum += pcol * (trans * dens * (0.55 + glowAmt * 0.45));
            trans *= exp(-0.42 * dens);
            t += 0.115;
        }
        col = accum;
    } else {
        float t = 0.05, glowAcc = 0.0;
        bool hit = false;
        float4 trap = 0.0;
        float hitBase = 0.0012 / max(detail, 0.25);
        for (uint i = 0u; i < maxSteps; ++i) {
            float3 p = camPos + rd * t;
            float4 res = MapScene(p, preset, time, morph);
            float d = res.x;
            trap = res;
            glowAcc += exp(-abs(d) * 18.0) * 0.022;
            float eps = max(0.0005, hitBase * t);
            if (d < eps) { hit = true; break; }
            t += d;
            if (t > 24.0) break;
        }
        float3 glowCol = Palette(0.25 + palShift, palIdx) * (glowAcc * glowAmt);
        if (hit) {
            float3 p = camPos + rd * t;
            float nEps = max(0.0008, hitBase * t * 1.3);
            float3 n = CalcNormal(p, preset, time, morph, nEps);
            float ao = lerp(1.0, CalcAO(p, n, preset, time, morph), aoStr);
            float3 lDir = normalize(float3(0.65, 0.85, 0.45));
            float sh = lerp(1.0, CalcShadow(p + n * (nEps * 2.5), lDir, preset, time, morph), shadStr);
            float matT = trap.y * 0.55 + trap.z * 0.28 + trap.w * 0.06 + palShift;
            float3 baseCol = Palette(matT, palIdx);
            float ndl = max(dot(n, lDir), 0.0);
            float3 hVec = normalize(lDir - rd);
            float spec = pow(max(dot(n, hVec), 1e-6), 36.0);
            float fres = pow(clamp(1.0 + dot(rd, n), 1e-6, 1.0), 3.5);
            float3 rimCol = Palette(matT + 0.42, palIdx);
            float3 lit = baseCol * (0.22 * ao + ndl * sh * 1.15)
                       + float3(1.0, 0.95, 0.90) * (spec * sh * 0.75)
                       + rimCol * (fres * ao * (0.35 + glowAmt * 0.55));
            float fog = exp(-0.008 * t * t);
            col = lerp(skyCol, lit, fog) + glowCol;
        } else {
            col = skyCol + glowCol;
        }
    }

    float3 raw = col * exposure;
    float3 mapped = clamp((raw * (2.51 * raw + 0.03)) / (raw * (2.43 * raw + 0.59) + 0.14), 0.0, 1.0);
    float3 gam = pow(max(mapped, 1e-6), 1.0 / 2.2);
    float vig = clamp(1.05 - 0.28 * (ux * ux + uy * uy), 0.45, 1.0);
    outTex[id.xy] = float4(clamp(gam * vig, 0.0, 1.0), 1.0);
}
)";

// ===================================================================================================
// Self-contained Zero-SDK Vulkan Compute Runner (dynamically loads vulkan-1.dll)
// ===================================================================================================
class VkRunner {
public:
    ~VkRunner() { Shutdown(); }

    bool Init()
    {
        lib_ = LoadLibraryW(L"vulkan-1.dll");
        if (!lib_) return Fail("No Vulkan loader (vulkan-1.dll not found)");
        using PFN_vkVoidFunction = void (__stdcall*)();
        auto getInst = reinterpret_cast<PFN_vkVoidFunction(__stdcall*)(void*, const char*)>(
            GetProcAddress(lib_, "vkGetInstanceProcAddr"));
        if (!getInst) return Fail("vulkan-1.dll lacks vkGetInstanceProcAddr");
        auto createInst = reinterpret_cast<int32_t(__stdcall*)(const void*, const void*, void**)>(
            getInst(nullptr, "vkCreateInstance"));
        if (!createInst) return Fail("vkCreateInstance not found");

        uint32_t instApi = (1u << 22);
        auto enumInstVer = reinterpret_cast<int32_t(__stdcall*)(uint32_t*)>(getInst(nullptr, "vkEnumerateInstanceVersion"));
        if (enumInstVer) {
            uint32_t v = 0;
            if (enumInstVer(&v) == 0 && v > instApi) instApi = v;
        }
        const uint32_t reqApi = std::min(instApi, (1u << 22) | (3u << 12)); // up to 1.3

        struct VkAppInfo { int32_t sType; const void* pNext; const char* app; uint32_t appV; const char* eng; uint32_t engV; uint32_t apiV; };
        struct VkInstCI { int32_t sType; const void* pNext; uint32_t flags; const VkAppInfo* app; uint32_t lc; const char* const* ln; uint32_t ec; const char* const* en; };
        VkAppInfo app = { 0, nullptr, "Vulkan Compute Lab", 1, "SIMDShowcase", 1, reqApi };
        VkInstCI ici = { 1, nullptr, 0, &app, 0, nullptr, 0, nullptr };
        if (createInst(&ici, nullptr, &instance_) != 0) {
            app.apiV = (1u << 22);
            if (createInst(&ici, nullptr, &instance_) != 0) { instance_ = nullptr; return Fail("vkCreateInstance failed"); }
        }

        auto loadI = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(getInst(instance_, name));
            return fn != nullptr;
        };
        if (!loadI(vkDestroyInstance_, "vkDestroyInstance") ||
            !loadI(vkEnumeratePhysicalDevices_, "vkEnumeratePhysicalDevices") ||
            !loadI(vkGetPhysicalDeviceProperties_, "vkGetPhysicalDeviceProperties") ||
            !loadI(vkGetPhysicalDeviceQueueFamilyProperties_, "vkGetPhysicalDeviceQueueFamilyProperties") ||
            !loadI(vkGetPhysicalDeviceMemoryProperties_, "vkGetPhysicalDeviceMemoryProperties") ||
            !loadI(vkCreateDevice_, "vkCreateDevice") ||
            !loadI(vkGetDeviceProcAddr_, "vkGetDeviceProcAddr")) {
            return Fail("Vulkan instance functions missing");
        }
        auto getProps2 = reinterpret_cast<void(__stdcall*)(void*, void*)>(getInst(instance_, "vkGetPhysicalDeviceProperties2"));

        uint32_t n = 0;
        vkEnumeratePhysicalDevices_(instance_, &n, nullptr);
        if (n == 0) return Fail("No Vulkan physical devices");
        std::vector<void*> devs(n);
        vkEnumeratePhysicalDevices_(instance_, &n, devs.data());
        devs.resize(n);

        const GpuAdapterTarget target = GpuAdapter::Get();
        void* best = nullptr; uint32_t bestQ = 0, bestTs = 0, bestApi = 0; int bestRank = -1;
        std::vector<char> props(1024);
        std::string bestName; float bestPeriod = 1.0f;
        for (void* d : devs) {
            std::memset(props.data(), 0, props.size());
            vkGetPhysicalDeviceProperties_(d, props.data());
            uint32_t devApi = 0, vendorId = 0, deviceId = 0, type = 0;
            std::memcpy(&devApi, props.data(), 4);
            std::memcpy(&vendorId, props.data() + 8, 4);
            std::memcpy(&deviceId, props.data() + 12, 4);
            std::memcpy(&type, props.data() + 16, 4);

            bool luidMatched = false;
            if (target.valid && getProps2 && devApi >= ((1u << 22) | (1u << 12))) {
                struct { int32_t sType; void* pNext; uint8_t dUuid[16], drUuid[16], luid[8]; uint32_t nodeMask, luidValid; }
                    idP = { 1000071004, nullptr, {}, {}, {}, 0, 0 };
                struct { int32_t sType; void* pNext; alignas(8) uint8_t p[1024]; }
                    p2 = { 1000059001, &idP, {} };
                getProps2(d, &p2);
                luidMatched = idP.luidValid && GpuAdapter::MatchesLuid(idP.luid, target.luid);
            }
            const bool idMatched = target.valid && vendorId == target.vendorId && deviceId == target.deviceId;
            const int rank = luidMatched ? 3 : (idMatched ? 2 : (type == 2 ? 1 : 0));

            uint32_t qn = 0;
            vkGetPhysicalDeviceQueueFamilyProperties_(d, &qn, nullptr);
            struct QFP { uint32_t flags, count, tsBits, w, h, dep; };
            std::vector<QFP> qf(qn);
            vkGetPhysicalDeviceQueueFamilyProperties_(d, &qn, qf.data());
            uint32_t computeQ = ~0u, timedQ = ~0u;
            for (uint32_t i = 0; i < qn; ++i) {
                if (!(qf[i].flags & 2u)) continue; // VK_QUEUE_COMPUTE_BIT
                if (computeQ == ~0u) computeQ = i;
                if (qf[i].tsBits > 0 && timedQ == ~0u) timedQ = i;
            }
            if (computeQ != ~0u) {
                const uint32_t selectedQ = (timedQ != ~0u) ? timedQ : computeQ;
                if (!best || rank > bestRank || (rank == bestRank && bestTs == 0 && qf[selectedQ].tsBits > 0)) {
                    best = d; bestQ = selectedQ; bestRank = rank; bestTs = qf[selectedQ].tsBits; bestApi = devApi;
                    cacheId_.resize(32);
                    std::memcpy(cacheId_.data(), props.data(), 16);
                    std::memcpy(cacheId_.data() + 16, props.data() + 276, 16);
                    bestName.assign(props.data() + 20, strnlen(props.data() + 20, 256));
                    std::memcpy(&bestPeriod, props.data() + 296 + 424, 4);
                }
            }
        }
        if (!best) return Fail("No Vulkan compute device");
        phys_ = best; qFam_ = bestQ; tsBits_ = bestTs; name_ = bestName;
        tsPeriod_ = bestPeriod;
        const uint32_t ver = std::min(bestApi, instApi);
        char vbuf[32];
        std::snprintf(vbuf, sizeof vbuf, "Vulkan %u.%u", (ver >> 22) & 0x7Fu, (ver >> 12) & 0x3FFu);
        apiLabel_ = vbuf;

        const float prio = 1.0f;
        struct { int32_t sType; const void* pNext; uint32_t flags, qf, qc; const float* prio; } qci = { 2, nullptr, 0, qFam_, 1, &prio };
        struct { int32_t sType; const void* pNext; uint32_t flags, qcc; const void* qci; uint32_t lc; const char* const* ln; uint32_t ec; const char* const* en; const void* feat; }
            dci = { 3, nullptr, 0, 1, &qci, 0, nullptr, 0, nullptr, nullptr };
        if (vkCreateDevice_(phys_, &dci, nullptr, &device_) != 0) { device_ = nullptr; return Fail("vkCreateDevice failed"); }

        auto loadD = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(vkGetDeviceProcAddr_(device_, name));
            return fn != nullptr;
        };
        if (!loadD(vkDestroyDevice_, "vkDestroyDevice") || !loadD(vkGetDeviceQueue_, "vkGetDeviceQueue") ||
            !loadD(vkDeviceWaitIdle_, "vkDeviceWaitIdle") || !loadD(vkCreateBuffer_, "vkCreateBuffer") ||
            !loadD(vkDestroyBuffer_, "vkDestroyBuffer") || !loadD(vkGetBufferMemoryRequirements_, "vkGetBufferMemoryRequirements") ||
            !loadD(vkAllocateMemory_, "vkAllocateMemory") || !loadD(vkFreeMemory_, "vkFreeMemory") ||
            !loadD(vkMapMemory_, "vkMapMemory") || !loadD(vkUnmapMemory_, "vkUnmapMemory") ||
            !loadD(vkInvalidateMappedMemoryRanges_, "vkInvalidateMappedMemoryRanges") ||
            !loadD(vkBindBufferMemory_, "vkBindBufferMemory") || !loadD(vkCreateShaderModule_, "vkCreateShaderModule") ||
            !loadD(vkDestroyShaderModule_, "vkDestroyShaderModule") ||
            !loadD(vkCreateDescriptorSetLayout_, "vkCreateDescriptorSetLayout") ||
            !loadD(vkDestroyDescriptorSetLayout_, "vkDestroyDescriptorSetLayout") ||
            !loadD(vkCreatePipelineLayout_, "vkCreatePipelineLayout") ||
            !loadD(vkDestroyPipelineLayout_, "vkDestroyPipelineLayout") ||
            !loadD(vkCreateComputePipelines_, "vkCreateComputePipelines") ||
            !loadD(vkDestroyPipeline_, "vkDestroyPipeline") ||
            !loadD(vkCreatePipelineCache_, "vkCreatePipelineCache") ||
            !loadD(vkGetPipelineCacheData_, "vkGetPipelineCacheData") ||
            !loadD(vkDestroyPipelineCache_, "vkDestroyPipelineCache") ||
            !loadD(vkCreateDescriptorPool_, "vkCreateDescriptorPool") ||
            !loadD(vkDestroyDescriptorPool_, "vkDestroyDescriptorPool") ||
            !loadD(vkAllocateDescriptorSets_, "vkAllocateDescriptorSets") ||
            !loadD(vkUpdateDescriptorSets_, "vkUpdateDescriptorSets") ||
            !loadD(vkCreateCommandPool_, "vkCreateCommandPool") ||
            !loadD(vkDestroyCommandPool_, "vkDestroyCommandPool") ||
            !loadD(vkAllocateCommandBuffers_, "vkAllocateCommandBuffers") ||
            !loadD(vkBeginCommandBuffer_, "vkBeginCommandBuffer") ||
            !loadD(vkEndCommandBuffer_, "vkEndCommandBuffer") ||
            !loadD(vkResetCommandBuffer_, "vkResetCommandBuffer") ||
            !loadD(vkCmdBindPipeline_, "vkCmdBindPipeline") ||
            !loadD(vkCmdBindDescriptorSets_, "vkCmdBindDescriptorSets") ||
            !loadD(vkCmdPushConstants_, "vkCmdPushConstants") ||
            !loadD(vkCmdDispatch_, "vkCmdDispatch") ||
            !loadD(vkCmdCopyBuffer_, "vkCmdCopyBuffer") ||
            !loadD(vkCmdPipelineBarrier_, "vkCmdPipelineBarrier") ||
            !loadD(vkCmdResetQueryPool_, "vkCmdResetQueryPool") ||
            !loadD(vkCmdWriteTimestamp_, "vkCmdWriteTimestamp") ||
            !loadD(vkCreateQueryPool_, "vkCreateQueryPool") ||
            !loadD(vkDestroyQueryPool_, "vkDestroyQueryPool") ||
            !loadD(vkGetQueryPoolResults_, "vkGetQueryPoolResults") ||
            !loadD(vkCreateFence_, "vkCreateFence") || !loadD(vkDestroyFence_, "vkDestroyFence") ||
            !loadD(vkWaitForFences_, "vkWaitForFences") || !loadD(vkResetFences_, "vkResetFences") ||
            !loadD(vkQueueSubmit_, "vkQueueSubmit")) {
            return Fail("Vulkan device functions missing");
        }

        vkGetDeviceQueue_(device_, qFam_, 0, &queue_);
        vkGetPhysicalDeviceMemoryProperties_(phys_, &memProps_);

        // Descriptor set layout: binding 0 = STORAGE_BUFFER
        struct { uint32_t binding, type, count, stages; const void* samp; } bind0 = { 0, 7, 1, 0x20, nullptr };
        struct { int32_t sType; const void* pNext; uint32_t flags, count; const void* bindings; } dlci = { 32, nullptr, 0, 1, &bind0 };
        if (vkCreateDescriptorSetLayout_(device_, &dlci, nullptr, &dsl_) != 0) return Fail("vkCreateDescriptorSetLayout failed");
        struct { uint32_t type, count; } ps = { 7, 1 };
        struct { int32_t sType; const void* pNext; uint32_t flags, maxSets, count; const void* sizes; } dpci = { 33, nullptr, 0, 1, 1, &ps };
        if (vkCreateDescriptorPool_(device_, &dpci, nullptr, &dpool_) != 0) return Fail("vkCreateDescriptorPool failed");
        struct { int32_t sType; const void* pNext; uint64_t pool; uint32_t count; const uint64_t* setLayouts; } dsai = { 34, nullptr, dpool_, 1, &dsl_ };
        if (vkAllocateDescriptorSets_(device_, &dsai, &set_) != 0) return Fail("vkAllocateDescriptorSets failed");

        const std::vector<uint32_t> spv = spv::BuildDemoSpirv();
        spvWords_ = spv.size();
        const uint64_t spvHash = ShaderCache::Hash64(spv.data(), spv.size() * 4);
        char spvHex[20];
        std::snprintf(spvHex, sizeof spvHex, "%016llx", (unsigned long long)spvHash);
        const std::string cacheKey = ShaderCache::MakeKey({ "vk-demo-cache", std::string_view(cacheId_.data(), cacheId_.size()), spvHex });
        std::vector<uint8_t> cacheBlob;
        const bool cacheHit = ShaderCache::Load("vk", cacheKey, cacheBlob);
        struct { int32_t sType; const void* pNext; uint32_t flags; size_t sz; const void* data; }
            pcci = { 17, nullptr, 0, cacheHit ? cacheBlob.size() : 0, cacheHit ? cacheBlob.data() : nullptr };
        if (vkCreatePipelineCache_(device_, &pcci, nullptr, &pcache_) != 0) pcache_ = 0;

        struct { int32_t sType; const void* pNext; uint32_t flags; size_t sz; const uint32_t* code; } smci = { 16, nullptr, 0, spv.size() * 4, spv.data() };
        uint64_t mod = 0;
        if (vkCreateShaderModule_(device_, &smci, nullptr, &mod) != 0) return Fail("vkCreateShaderModule failed");

        struct { uint32_t stage, off, sz; } pcr = { 0x20, 0, sizeof(Params) };
        struct { int32_t sType; const void* pNext; uint32_t flags, setC; const uint64_t* sets; uint32_t pcrC; const void* pcrs; }
            plci = { 30, nullptr, 0, 1, &dsl_, 1, &pcr };
        if (vkCreatePipelineLayout_(device_, &plci, nullptr, &layout_) != 0) {
            vkDestroyShaderModule_(device_, mod, nullptr);
            return Fail("vkCreatePipelineLayout failed");
        }

        struct StageCI { int32_t sType; const void* pNext; uint32_t flags, stage; uint64_t mod; const char* name; const void* spec; };
        struct PipeCI { int32_t sType; const void* pNext; uint32_t flags; StageCI stage; uint64_t layout, base; int32_t baseIdx; };
        PipeCI cpci = { 29, nullptr, 0, { 18, nullptr, 0, 0x20, mod, "main", nullptr }, layout_, 0, -1 };
        const int32_t pr = vkCreateComputePipelines_(device_, pcache_, 1, &cpci, nullptr, &pipe_);
        vkDestroyShaderModule_(device_, mod, nullptr);
        if (pr != 0) return Fail("vkCreateComputePipelines failed");

        if (pcache_) {
            size_t sz = 0;
            if (vkGetPipelineCacheData_(device_, pcache_, &sz, nullptr) == 0 && sz > 0) {
                std::vector<uint8_t> data(sz);
                if (vkGetPipelineCacheData_(device_, pcache_, &sz, data.data()) == 0 && sz > 0) {
                    const bool chg = !cacheHit || sz != cacheBlob.size() ||
                        ShaderCache::Hash64(data.data(), sz) != ShaderCache::Hash64(cacheBlob.data(), cacheBlob.size());
                    if (chg) ShaderCache::Store("vk", cacheKey, data.data(), sz);
                }
            }
        }

        struct { int32_t sType; const void* pNext; uint32_t flags, qf; } cpci2 = { 39, nullptr, 2, qFam_ };
        if (vkCreateCommandPool_(device_, &cpci2, nullptr, &cpool_) != 0) return Fail("vkCreateCommandPool failed");
        struct { int32_t sType; const void* pNext; uint64_t cp; uint32_t level, count; } cbai = { 40, nullptr, cpool_, 0, 1 };
        if (vkAllocateCommandBuffers_(device_, &cbai, &cb_) != 0) return Fail("vkAllocateCommandBuffers failed");
        if (tsBits_ && tsBits_ <= 64 && std::isfinite(tsPeriod_) && tsPeriod_ > 0) {
            struct { int32_t sType; const void* pNext; uint32_t flags, qt, qc, ps; } qpci = { 11, nullptr, 0, 2, 2, 0 };
            if (vkCreateQueryPool_(device_, &qpci, nullptr, &qp_) != 0) qp_ = 0;
        }
        struct { int32_t sType; const void* pNext; uint32_t flags; } fci = { 8, nullptr, 0 };
        if (vkCreateFence_(device_, &fci, nullptr, &fence_) != 0) return Fail("vkCreateFence failed");
        ok_ = true;
        return true;
    }

    enum class RenderResult { Success, Timeout, DeviceLost, Failure };

    RenderResult Render(const Params& p, double& gpuMs, const void*& outRgba, bool& gpuTimed)
    {
        if (!ok_) return RenderResult::Failure;
        gpuTimed = false;
        outRgba = nullptr;
        // A previous frame may still own cb_, fence_, query pool and staging memory.
        // Poll once without blocking; do not touch or resize any in-flight resource.
        if (submitted_) {
            const int32_t poll = vkWaitForFences_(device_, 1, &fence_, 1, 0);
            if (poll == 2) return RenderResult::Timeout; // VK_TIMEOUT
            if (poll == -4) return RenderResult::DeviceLost; // VK_ERROR_DEVICE_LOST
            if (poll != 0) return RenderResult::Failure;
            submitted_ = false;
            if (vkResetFences_(device_, 1, &fence_) != 0) return RenderResult::Failure;
            if (pendingW_ == p.width && pendingH_ == p.height)
                return ReadCompleted(gpuMs, outRgba, gpuTimed);
        }
        const size_t bytes = (size_t)p.width * p.height * 4;
        if (bytes > cap_ && !AllocBuffer(bytes)) return RenderResult::Failure;

        if (vkResetCommandBuffer_(cb_, 0) != 0) return RenderResult::Failure;
        struct { int32_t sType; const void* pNext; uint32_t flags; const void* inh; } bi = { 42, nullptr, 1, nullptr };
        if (vkBeginCommandBuffer_(cb_, &bi) != 0) return RenderResult::Failure;

        if (tsBits_ > 0 && qp_) vkCmdResetQueryPool_(cb_, qp_, 0, 2);
        vkCmdBindPipeline_(cb_, 1, pipe_);
        vkCmdBindDescriptorSets_(cb_, 1, layout_, 0, 1, &set_, 0, nullptr);
        vkCmdPushConstants_(cb_, layout_, 0x20, 0, sizeof(Params), &p);
        if (tsBits_ > 0 && qp_) vkCmdWriteTimestamp_(cb_, 1 /* TOP_OF_PIPE */, qp_, 0);
        vkCmdDispatch_(cb_, (p.width + 7) / 8, (p.height + 7) / 8, 1);

        struct BMB { int32_t sType; const void* pNext; uint32_t srcA, dstA, srcQ, dstQ; uint64_t buf, off, sz; };
        BMB toCopy = { 44, nullptr, 0x40, 0x800, ~0u, ~0u, devBuf_, 0, bytes };
        vkCmdPipelineBarrier_(cb_, 0x800 /* COMPUTE */, 0x1000 /* TRANSFER */, 0, 0, nullptr, 1, &toCopy, 0, nullptr);
        if (tsBits_ > 0 && qp_) vkCmdWriteTimestamp_(cb_, 0x2000 /* BOTTOM_OF_PIPE */, qp_, 1);

        struct { uint64_t srcOff, dstOff, sz; } reg = { 0, 0, bytes };
        vkCmdCopyBuffer_(cb_, devBuf_, stageBuf_, 1, &reg);
        BMB toHost = { 44, nullptr, 0x1000, 0x2000, ~0u, ~0u, stageBuf_, 0, bytes };
        vkCmdPipelineBarrier_(cb_, 0x1000, 0x4000 /* HOST */, 0, 0, nullptr, 1, &toHost, 0, nullptr);
        if (vkEndCommandBuffer_(cb_) != 0) return RenderResult::Failure;

        struct { int32_t sType; const void* pNext; uint32_t wc; const void* ws, *wm; uint32_t cc; void* const* cb; uint32_t sc; const void* ss; }
            si = { 4, nullptr, 0, nullptr, nullptr, 1, &cb_, 0, nullptr };
        LARGE_INTEGER q0; QueryPerformanceCounter(&q0);
        const int32_t submit = vkQueueSubmit_(queue_, 1, &si, fence_);
        if (submit == -4) return RenderResult::DeviceLost;
        if (submit != 0) return RenderResult::Failure;
        submitted_ = true;
        submittedQpc_ = q0;
        submittedAt_ = GetTickCount64();
        pendingW_ = p.width;
        pendingH_ = p.height;
        const int32_t wait = vkWaitForFences_(device_, 1, &fence_, 1, 2000000ull); // 2 ms per frame
        if (wait == 2) return RenderResult::Timeout;
        if (wait == -4) return RenderResult::DeviceLost;
        if (wait != 0) return RenderResult::Failure;
        submitted_ = false;
        if (vkResetFences_(device_, 1, &fence_) != 0) return RenderResult::Failure;

        return ReadCompleted(gpuMs, outRgba, gpuTimed);
    }

    RenderResult ReadCompleted(double& gpuMs, const void*& outRgba, bool& gpuTimed)
    {
        if (!stageCoherent_) {
            struct { int32_t sType; const void* pNext; uint64_t mem, off, sz; } rng = { 6, nullptr, stageMem_, 0, ~0ull };
            if (vkInvalidateMappedMemoryRanges_(device_, 1, &rng) != 0) return RenderResult::Failure;
        }

        double ms = 0.0;
        bool haveTs = false;
        if (tsBits_ > 0 && qp_) {
            uint64_t ts[2] = {};
            if (vkGetQueryPoolResults_(device_, qp_, 0, 2, sizeof(ts), ts, sizeof(uint64_t), 3 /* 64_BIT | WAIT */) == 0) {
                ms = VulkanTimestampMs(tsBits_, tsPeriod_, ts[0], ts[1]);
                haveTs = ms > 0.0;
            }
        }
        if (!haveTs) {
            LARGE_INTEGER q1, qf; QueryPerformanceCounter(&q1); QueryPerformanceFrequency(&qf);
            ms = (qf.QuadPart > 0 && q1.QuadPart > submittedQpc_.QuadPart) ? double(q1.QuadPart - submittedQpc_.QuadPart) * 1000.0 / double(qf.QuadPart) : 0.0;
        }
        gpuMs = ms;
        gpuTimed = haveTs;
        outRgba = mapped_;
        retryable_ = false;
        error_.clear();
        return RenderResult::Success;
    }

    void Shutdown()
    {
        if (device_) {
            if (vkDeviceWaitIdle_) vkDeviceWaitIdle_(device_);
            FreeBuffer();
            if (fence_ && vkDestroyFence_) vkDestroyFence_(device_, fence_, nullptr);
            if (qp_ && vkDestroyQueryPool_) vkDestroyQueryPool_(device_, qp_, nullptr);
            if (cpool_ && vkDestroyCommandPool_) vkDestroyCommandPool_(device_, cpool_, nullptr);
            if (pipe_ && vkDestroyPipeline_) vkDestroyPipeline_(device_, pipe_, nullptr);
            if (pcache_ && vkDestroyPipelineCache_) vkDestroyPipelineCache_(device_, pcache_, nullptr);
            if (layout_ && vkDestroyPipelineLayout_) vkDestroyPipelineLayout_(device_, layout_, nullptr);
            if (dpool_ && vkDestroyDescriptorPool_) vkDestroyDescriptorPool_(device_, dpool_, nullptr);
            if (dsl_ && vkDestroyDescriptorSetLayout_) vkDestroyDescriptorSetLayout_(device_, dsl_, nullptr);
            if (vkDestroyDevice_) vkDestroyDevice_(device_, nullptr);
            device_ = nullptr;
        }
        if (instance_ && vkDestroyInstance_) { vkDestroyInstance_(instance_, nullptr); instance_ = nullptr; }
        ok_ = false;
    }

    bool Ok() const { return ok_; }
    const std::string& Error() const { return error_; }
    void Disable(const char* reason) { error_ = reason; retryable_ = false; ok_ = false; }
    void SetRetryableStatus(const char* status) { error_ = status; retryable_ = true; }
    bool Retryable() const { return retryable_; }
    bool HasOutstanding() const { return submitted_; }
    bool Delayed() const { return submitted_ && GetTickCount64() - submittedAt_ >= 100; }
    const std::string& DeviceName() const { return name_; }
    const std::string& ApiLabel() const { return apiLabel_; }
    size_t SpvWords() const { return spvWords_; }

private:
    bool Fail(const std::string& e) { error_ = e; ok_ = false; return false; }

    uint32_t FindMem(uint32_t bits, uint32_t req) const
    {
        for (uint32_t i = 0; i < memProps_.memTypeCount; ++i)
            if ((bits & (1u << i)) && (memProps_.types[i].flags & req) == req) return i;
        return ~0u;
    }

    bool AllocBuffer(size_t bytes)
    {
        FreeBuffer();
        struct BCI { int32_t sType; const void* pNext; uint32_t flags; uint64_t sz; uint32_t usage, sharing, qfc; const uint32_t* qfi; };
        struct MR { uint64_t sz, align; uint32_t bits; };
        struct MAI { int32_t sType; const void* pNext; uint64_t sz; uint32_t idx; };

        BCI dbci = { 12, nullptr, 0, bytes, 0x20 | 0x1, 0, 0, nullptr };
        if (vkCreateBuffer_(device_, &dbci, nullptr, &devBuf_) != 0) { devBuf_ = 0; return false; }
        MR dr = {}; vkGetBufferMemoryRequirements_(device_, devBuf_, &dr);
        uint32_t dt = FindMem(dr.bits, 1); if (dt == ~0u) dt = FindMem(dr.bits, 0);
        if (dt == ~0u) { FreeBuffer(); return false; }
        MAI dmai = { 5, nullptr, dr.sz, dt };
        if (vkAllocateMemory_(device_, &dmai, nullptr, &devMem_) != 0) { devMem_ = 0; FreeBuffer(); return false; }
        if (vkBindBufferMemory_(device_, devBuf_, devMem_, 0) != 0) { FreeBuffer(); return false; }

        BCI sbci = { 12, nullptr, 0, bytes, 0x2, 0, 0, nullptr };
        if (vkCreateBuffer_(device_, &sbci, nullptr, &stageBuf_) != 0) { stageBuf_ = 0; FreeBuffer(); return false; }
        MR sr = {}; vkGetBufferMemoryRequirements_(device_, stageBuf_, &sr);
        uint32_t st = FindMem(sr.bits, 2 | 8 | 4);
        if (st == ~0u) st = FindMem(sr.bits, 2 | 8);
        if (st == ~0u) st = FindMem(sr.bits, 2 | 4);
        if (st == ~0u) st = FindMem(sr.bits, 2);
        if (st == ~0u) { FreeBuffer(); return false; }
        stageCoherent_ = (memProps_.types[st].flags & 4) != 0;
        MAI smai = { 5, nullptr, sr.sz, st };
        if (vkAllocateMemory_(device_, &smai, nullptr, &stageMem_) != 0) { stageMem_ = 0; FreeBuffer(); return false; }
        if (vkBindBufferMemory_(device_, stageBuf_, stageMem_, 0) != 0) { FreeBuffer(); return false; }
        if (vkMapMemory_(device_, stageMem_, 0, ~0ull, 0, &mapped_) != 0) { mapped_ = nullptr; FreeBuffer(); return false; }

        struct { uint64_t buf, off, rng; } dbi = { devBuf_, 0, ~0ull };
        struct { int32_t sType; const void* pNext; uint64_t set; uint32_t b, a, cnt, ty; const void* ii, *bi, *tbv; }
            wds = { 35, nullptr, set_, 0, 0, 1, 7, nullptr, &dbi, nullptr };
        vkUpdateDescriptorSets_(device_, 1, &wds, 0, nullptr);
        cap_ = bytes;
        return true;
    }

    void FreeBuffer()
    {
        if (mapped_ && vkUnmapMemory_) { vkUnmapMemory_(device_, stageMem_); mapped_ = nullptr; }
        if (stageBuf_ && vkDestroyBuffer_) { vkDestroyBuffer_(device_, stageBuf_, nullptr); stageBuf_ = 0; }
        if (stageMem_ && vkFreeMemory_) { vkFreeMemory_(device_, stageMem_, nullptr); stageMem_ = 0; }
        if (devBuf_ && vkDestroyBuffer_) { vkDestroyBuffer_(device_, devBuf_, nullptr); devBuf_ = 0; }
        if (devMem_ && vkFreeMemory_) { vkFreeMemory_(device_, devMem_, nullptr); devMem_ = 0; }
        stageCoherent_ = true;
        cap_ = 0;
    }

    HMODULE lib_ = nullptr;
    void* instance_ = nullptr, *phys_ = nullptr, *device_ = nullptr, *queue_ = nullptr, *cb_ = nullptr;
    uint32_t qFam_ = 0, tsBits_ = 0;
    float tsPeriod_ = 1.0f;
    struct { uint32_t memTypeCount; struct { uint32_t flags, heap; } types[32]; uint32_t heapCount; struct { uint64_t sz; uint32_t flags, pad; } heaps[16]; } memProps_ = {};
    uint64_t dsl_ = 0, dpool_ = 0, set_ = 0, layout_ = 0, pipe_ = 0, pcache_ = 0, cpool_ = 0, qp_ = 0, fence_ = 0;
    uint64_t devBuf_ = 0, stageBuf_ = 0, devMem_ = 0, stageMem_ = 0;
    void* mapped_ = nullptr;
    size_t cap_ = 0, spvWords_ = 0;
    bool stageCoherent_ = true, ok_ = false, submitted_ = false, retryable_ = false;
    LARGE_INTEGER submittedQpc_{};
    ULONGLONG submittedAt_ = 0;
    uint32_t pendingW_ = 0, pendingH_ = 0;
    std::string name_, apiLabel_ = "Vulkan", error_;
    std::vector<char> cacheId_;

    void (__stdcall* vkDestroyInstance_)(void*, const void*) = nullptr;
    int32_t (__stdcall* vkEnumeratePhysicalDevices_)(void*, uint32_t*, void**) = nullptr;
    void (__stdcall* vkGetPhysicalDeviceProperties_)(void*, void*) = nullptr;
    void (__stdcall* vkGetPhysicalDeviceQueueFamilyProperties_)(void*, uint32_t*, void*) = nullptr;
    void (__stdcall* vkGetPhysicalDeviceMemoryProperties_)(void*, void*) = nullptr;
    int32_t (__stdcall* vkCreateDevice_)(void*, const void*, const void*, void**) = nullptr;
    void* (__stdcall* vkGetDeviceProcAddr_)(void*, const char*) = nullptr;

    void (__stdcall* vkDestroyDevice_)(void*, const void*) = nullptr;
    void (__stdcall* vkGetDeviceQueue_)(void*, uint32_t, uint32_t, void**) = nullptr;
    int32_t (__stdcall* vkDeviceWaitIdle_)(void*) = nullptr;
    int32_t (__stdcall* vkCreateBuffer_)(void*, const void*, const void*, uint64_t*) = nullptr;
    void (__stdcall* vkDestroyBuffer_)(void*, uint64_t, const void*) = nullptr;
    void (__stdcall* vkGetBufferMemoryRequirements_)(void*, uint64_t, void*) = nullptr;
    int32_t (__stdcall* vkAllocateMemory_)(void*, const void*, const void*, uint64_t*) = nullptr;
    void (__stdcall* vkFreeMemory_)(void*, uint64_t, const void*) = nullptr;
    int32_t (__stdcall* vkMapMemory_)(void*, uint64_t, uint64_t, uint64_t, uint32_t, void**) = nullptr;
    void (__stdcall* vkUnmapMemory_)(void*, uint64_t) = nullptr;
    int32_t (__stdcall* vkInvalidateMappedMemoryRanges_)(void*, uint32_t, const void*) = nullptr;
    int32_t (__stdcall* vkBindBufferMemory_)(void*, uint64_t, uint64_t, uint64_t) = nullptr;
    int32_t (__stdcall* vkCreateShaderModule_)(void*, const void*, const void*, uint64_t*) = nullptr;
    void (__stdcall* vkDestroyShaderModule_)(void*, uint64_t, const void*) = nullptr;
    int32_t (__stdcall* vkCreateDescriptorSetLayout_)(void*, const void*, const void*, uint64_t*) = nullptr;
    void (__stdcall* vkDestroyDescriptorSetLayout_)(void*, uint64_t, const void*) = nullptr;
    int32_t (__stdcall* vkCreatePipelineLayout_)(void*, const void*, const void*, uint64_t*) = nullptr;
    void (__stdcall* vkDestroyPipelineLayout_)(void*, uint64_t, const void*) = nullptr;
    int32_t (__stdcall* vkCreateComputePipelines_)(void*, uint64_t, uint32_t, const void*, const void*, uint64_t*) = nullptr;
    void (__stdcall* vkDestroyPipeline_)(void*, uint64_t, const void*) = nullptr;
    int32_t (__stdcall* vkCreatePipelineCache_)(void*, const void*, const void*, uint64_t*) = nullptr;
    int32_t (__stdcall* vkGetPipelineCacheData_)(void*, uint64_t, size_t*, void*) = nullptr;
    void (__stdcall* vkDestroyPipelineCache_)(void*, uint64_t, const void*) = nullptr;
    int32_t (__stdcall* vkCreateDescriptorPool_)(void*, const void*, const void*, uint64_t*) = nullptr;
    void (__stdcall* vkDestroyDescriptorPool_)(void*, uint64_t, const void*) = nullptr;
    int32_t (__stdcall* vkAllocateDescriptorSets_)(void*, const void*, uint64_t*) = nullptr;
    void (__stdcall* vkUpdateDescriptorSets_)(void*, uint32_t, const void*, uint32_t, const void*) = nullptr;
    int32_t (__stdcall* vkCreateCommandPool_)(void*, const void*, const void*, uint64_t*) = nullptr;
    void (__stdcall* vkDestroyCommandPool_)(void*, uint64_t, const void*) = nullptr;
    int32_t (__stdcall* vkAllocateCommandBuffers_)(void*, const void*, void**) = nullptr;
    int32_t (__stdcall* vkBeginCommandBuffer_)(void*, const void*) = nullptr;
    int32_t (__stdcall* vkEndCommandBuffer_)(void*) = nullptr;
    int32_t (__stdcall* vkResetCommandBuffer_)(void*, uint32_t) = nullptr;
    void (__stdcall* vkCmdBindPipeline_)(void*, uint32_t, uint64_t) = nullptr;
    void (__stdcall* vkCmdBindDescriptorSets_)(void*, uint32_t, uint64_t, uint32_t, uint32_t, const uint64_t*, uint32_t, const uint32_t*) = nullptr;
    void (__stdcall* vkCmdPushConstants_)(void*, uint64_t, uint32_t, uint32_t, uint32_t, const void*) = nullptr;
    void (__stdcall* vkCmdDispatch_)(void*, uint32_t, uint32_t, uint32_t) = nullptr;
    void (__stdcall* vkCmdCopyBuffer_)(void*, uint64_t, uint64_t, uint32_t, const void*) = nullptr;
    void (__stdcall* vkCmdPipelineBarrier_)(void*, uint32_t, uint32_t, uint32_t, uint32_t, const void*, uint32_t, const void*, uint32_t, const void*) = nullptr;
    void (__stdcall* vkCmdResetQueryPool_)(void*, uint64_t, uint32_t, uint32_t) = nullptr;
    void (__stdcall* vkCmdWriteTimestamp_)(void*, uint32_t, uint64_t, uint32_t) = nullptr;
    int32_t (__stdcall* vkCreateQueryPool_)(void*, const void*, const void*, uint64_t*) = nullptr;
    void (__stdcall* vkDestroyQueryPool_)(void*, uint64_t, const void*) = nullptr;
    int32_t (__stdcall* vkGetQueryPoolResults_)(void*, uint64_t, uint32_t, uint32_t, size_t, void*, uint64_t, uint32_t) = nullptr;
    int32_t (__stdcall* vkCreateFence_)(void*, const void*, const void*, uint64_t*) = nullptr;
    void (__stdcall* vkDestroyFence_)(void*, uint64_t, const void*) = nullptr;
    int32_t (__stdcall* vkWaitForFences_)(void*, uint32_t, const uint64_t*, uint32_t, uint64_t) = nullptr;
    int32_t (__stdcall* vkResetFences_)(void*, uint32_t, const uint64_t*) = nullptr;
    int32_t (__stdcall* vkQueueSubmit_)(void*, uint32_t, const void*, uint64_t) = nullptr;
};

// ===================================================================================================
// Demo implementation
// ===================================================================================================
class VkComputeDemo final : public Demos::Demo {
public:
    const Demos::Info& GetInfo() const override
    {
        static const Demos::Info i{
            "vkcompute", "Vulkan Compute Lab", "VK",
            "Zero-SDK Vulkan SPIR-V compute raymarcher (hand-assembled SPIR-V, vulkan-1.dll) with a live D3D11 HLSL mirror engine.",
            Glass::kRed
        };
        return i;
    }

    void Init(const Demos::Context& c) override
    {
        c_ = c;
        cb_.Create(c.dev);
        d3dTimer_.Create(c.dev);
        shaders_.Start(c.dev, kHlsl, "vkcompute.hlsl", { { "CSMain", &cs_ } });
        vkDone_ = false;
        vkInitThread_ = std::thread([this] {
            vk_.Init();
            vkDone_.store(true, std::memory_order_release);
        });
        ApplyPresetDefaults(preset_);
    }

    void Shutdown() override
    {
        if (vkInitThread_.joinable()) vkInitThread_.join();
        shaders_.Join();
        vk_.Shutdown();
        Demos::SafeRelease(cs_);
        outTex_.Release();
        cb_.Release();
        d3dTimer_.Release();
    }

    bool Ready() const override { return shaders_.Ready() && vkDone_.load(std::memory_order_acquire); }
    const char* Status() const override
    {
        if (shaders_.Failed()) return "D3D11 shader compile failed";
        return "Assembling SPIR-V & compiling shaders...";
    }

    ID3D11ShaderResourceView* Frame(const Demos::FrameArgs& a) override
    {
        if (!Ready()) return nullptr;
        if (api_ == 0 && !vk_.Ok() && !vk_.Retryable()) api_ = 1; // fallback if unavailable or lost

        const int w = std::max(128, (int)(a.width * res_));
        const int h = std::max(128, (int)(a.height * res_));
        if (outTex_.w != w || outTex_.h != h) outTex_.Create(c_.dev, w, h, DXGI_FORMAT_R8G8B8A8_UNORM);

        bool moved = false;
        if (a.input.hover) {
            if (a.input.down[0]) {
                yaw_ += a.input.du * 4.5f;
                pitch_ = std::clamp(pitch_ + a.input.dv * 3.5f, -1.35f, 1.35f);
                moved = true;
            }
            if (a.input.down[1]) {
                morph_ = std::clamp(morph_ + a.input.du * 2.0f, -1.0f, 1.0f);
                moved = true;
            }
            if (a.input.wheel != 0.0f) {
                dist_ = std::clamp(dist_ * std::pow(0.90f, a.input.wheel), 1.0f, 12.0f);
                moved = true;
            }
        }
        if (a.paused && !a.refresh && !moved && curW_ == w && curH_ == h && lastApi_ == api_ && (api_ != 0 || !vk_.HasOutstanding())) return outTex_.srv;

        if (!a.paused) {
            t_ += a.dt * speed_;
            if (autoOrbit_ && !(a.input.hover && a.input.down[0])) yaw_ += a.dt * 0.28f * speed_;
        }

        // Camera frame
        const float cp = std::cos(pitch_), sp = std::sin(pitch_), cy = std::cos(yaw_), sy = std::sin(yaw_);
        float px, py, pz, tx = 0, ty = 0, tz = 0;
        if (preset_ == kPresetGyroid) {
            px = std::sin(yaw_) * 0.28f;
            py = std::sin(pitch_) * 0.28f;
            pz = 0.0f;
            tx = px + sy * cp * 2.0f;
            ty = py + sp * 2.0f;
            tz = pz - cy * cp * 2.0f;
        } else {
            px = dist_ * sy * cp;
            py = dist_ * sp;
            pz = dist_ * cy * cp;
        }
        auto norm3 = [](float& x, float& y, float& z) {
            const float l = std::sqrt(x * x + y * y + z * z);
            if (l > 1e-6f) { x /= l; y /= l; z /= l; }
        };
        float fx = tx - px, fy = ty - py, fz = tz - pz; norm3(fx, fy, fz);
        // right = normalize(cross(fwd, up(0,1,0))) -> (-fz, 0, fx)
        float rx = -fz, ry = 0.0f, rz = fx; norm3(rx, ry, rz);
        // up = cross(right, fwd)
        float ux = ry * fz - rz * fy;
        float uy = rz * fx - rx * fz;
        float uz = rx * fy - ry * fx;

        float safeCx = 0.5f, safeCy = 0.5f;
        if (a.width > 0 && a.height > 0 && a.safe.x1 > a.safe.x0 && a.safe.y1 > a.safe.y0) {
            safeCx = std::clamp((a.safe.x0 + a.safe.x1) * 0.5f / (float)a.width, 0.2f, 0.8f);
            safeCy = std::clamp((a.safe.y0 + a.safe.y1) * 0.5f / (float)a.height, 0.2f, 0.8f);
        }

        Params p{};
        p.width = (uint32_t)w; p.height = (uint32_t)h;
        p.mode = (uint32_t)(preset_ & 3) | ((uint32_t)(palette_ & 7) << 4);
        p.maxSteps = (uint32_t)maxSteps_;
        p.time = t_;
        p.fovScale = 2.0f * std::tan(fovDeg_ * kPi / 360.0f);
        p.exposure = exposure_;
        p.glow = glow_;
        p.safeCx = safeCx;
        p.safeCy = safeCy;
        p.detail = detail_;
        p.palShift = palShift_;
        p.camPos[0] = px; p.camPos[1] = py; p.camPos[2] = pz; p.morph = morph_;
        p.camRight[0] = rx; p.camRight[1] = ry; p.camRight[2] = rz; p.aoStrength = ao_;
        p.camUp[0] = ux; p.camUp[1] = uy; p.camUp[2] = uz; p.shadowStrength = shadow_;
        p.camFwd[0] = fx; p.camFwd[1] = fy; p.camFwd[2] = fz; p.timeSlow = t_ * 0.25f;

        bool renderedVulkan = false;
        if (api_ == 0 && vk_.Ok()) {
            double ms = 0.0;
            const void* rgba = nullptr;
            bool gpuTimed = false;
            const VkRunner::RenderResult result = vk_.Render(p, ms, rgba, gpuTimed);
            if (result == VkRunner::RenderResult::Success && rgba) {
                c_.ctx->UpdateSubresource(outTex_.tex, 0, nullptr, rgba, (UINT)(w * 4), 0);
                lastMs_ = ms;
                lastMsIsGpu_ = gpuTimed;
                lastMsWasVulkan_ = true;
                vkLastGpu_ = gpuTimed;
                vkLastMs_ = ms;
                renderedVulkan = true;
            } else if (result == VkRunner::RenderResult::Timeout) {
                // A normal frame can outlast the short wait. Keep presenting the last
                // image instead of submitting duplicate work to the same adapter.
                if (!vk_.Delayed() && curW_ == w && curH_ == h) return outTex_.srv;
                if (vk_.Delayed()) vk_.SetRetryableStatus("Vulkan delayed. Showing D3D11 while waiting.");
            } else {
                vk_.Disable(result == VkRunner::RenderResult::DeviceLost
                    ? "Vulkan device lost; using D3D11 fallback"
                    : "Vulkan compute dispatch failed; using D3D11 fallback");
                api_ = 1;
            }
        }
        if (!renderedVulkan) {
            cb_.Update(c_.ctx, p);
            d3dTimer_.Begin(c_.ctx);
            Demos::Dispatch(c_.ctx, cs_, { {}, { outTex_.uav }, { cb_.buf } }, (UINT)w, (UINT)h, 1, 8, 8, 1);
            d3dTimer_.End(c_.ctx);
            const double ms = d3dTimer_.Ms();
            if (ms > 0.0) d3dLastMs_ = ms;
            lastMs_ = d3dLastMs_;
            lastMsIsGpu_ = true;
            lastMsWasVulkan_ = false;
        }
        curW_ = w; curH_ = h;
        lastApi_ = api_;
        pixels_ = (double)w * h;
        return outTex_.srv;
    }

    void Ui(Demos::Pane pane) override
    {
        if (pane == Glass::kQuick) {
            int p = preset_;
            if (Glass::Segmented("##qpreset", &p, kPresetShort, kPresetCount, 0,
                                 "Choose one of four procedural 3D Vulkan compute scenes.")) {
                SetPreset(p);
            }
            Glass::ToggleRow("Auto-orbit", &autoOrbit_);
            Glass::SliderFloat("Speed", &speed_, 0.0f, 2.5f, "%.2fx");
            Glass::SliderFloat("Zoom", &dist_, 1.2f, 12.0f, "%.2f");
            if (Glass::Button("Reset Camera", false, 0, Glass::kRed)) Reset();
            return;
        }
        if (pane == Glass::kMain) {
            if (Glass::Section("SCENE", true)) {
                int p = preset_;
                if (Glass::Segmented("##preset", &p, kPresetShort, kPresetCount)) SetPreset(p);
                Glass::SliderFloat("Morph", &morph_, -1.0f, 1.0f, "%.2f");
                Glass::SliderFloat("Detail", &detail_, 0.5f, 2.0f, "%.2fx");
                Glass::SliderInt("Max Steps", &maxSteps_, 32, 128, "%d");
            }
            if (Glass::Section("CAMERA", true)) {
                Glass::ToggleRow("Auto-orbit", &autoOrbit_);
                Glass::SliderFloat("Orbit Speed", &speed_, 0.0f, 2.5f, "%.2fx");
                Glass::SliderFloat("FOV", &fovDeg_, 35.0f, 90.0f, "%.0f deg");
                Glass::SliderFloat("Distance", &dist_, 1.2f, 12.0f, "%.2f");
            }
            return;
        }
        if (pane == Glass::kLook) {
            if (Glass::Section("PALETTE & LIGHTING", true)) {
                Glass::Segmented("##pal", &palette_, kPalNames, 5);
                Glass::SliderFloat("Palette Shift", &palShift_, 0.0f, 1.0f, "%.2f");
                Glass::SliderFloat("Exposure", &exposure_, 0.5f, 2.5f, "%.2f");
                Glass::SliderFloat("Glow", &glow_, 0.0f, 2.0f, "%.2f");
                if (Glass::More(2)) {
                    Glass::SliderFloat("AO Strength", &ao_, 0.0f, 1.5f, "%.2f");
                    Glass::SliderFloat("Shadows", &shadow_, 0.0f, 1.0f, "%.2f");
                }
            }
            return;
        }
        if (pane == Glass::kEngine) {
            if (Glass::Section("COMPUTE BACKEND", true)) {
                int eng = api_;
                if (Glass::Segmented("##engine", &eng, kEngineNames, 2, 0,
                                     "Switch live between hand-assembled Vulkan SPIR-V and D3D11 HLSL compute.")) {
                    if (eng == 0 && vk_.Ok()) api_ = 0;
                    else if (eng == 1) api_ = 1;
                }
                if (!vk_.Ok()) Glass::Secondary("Vulkan unavailable: %s", vk_.Error().c_str());
                else if (vk_.Retryable()) Glass::Secondary("%s", vk_.Error().c_str());
                Glass::SliderFloat("Resolution", &res_, 0.35f, 1.0f, "%.2fx");
                if (vk_.Ok()) {
                    Demos::Readout("SPIR-V Module", "%zu words", vk_.SpvWords());
                    if (vkLastMs_ > 0.0) Demos::Readout(vkLastGpu_ ? "Vulkan GPU" : "Vulkan host", "%.2f ms", vkLastMs_);
                }
                if (d3dLastMs_ > 0.0) Demos::Readout("D3D11 GPU", "%.2f ms", d3dLastMs_);
            }
        }
    }

    void Settings(Demos::SettingsIO& io) override
    {
        io.Int("api", api_); io.Int("preset", preset_); io.Int("palette", palette_);
        io.Int("maxSteps", maxSteps_); io.Bool("autoOrbit", autoOrbit_);
        io.Float("speed", speed_); io.Float("dist", dist_); io.Float("fov", fovDeg_);
        io.Float("morph", morph_); io.Float("detail", detail_); io.Float("palShift", palShift_);
        io.Float("exposure", exposure_); io.Float("glow", glow_); io.Float("ao", ao_);
        io.Float("shadow", shadow_); io.Float("res", res_);
        if (io.Loading()) {
            api_ = std::clamp(api_, 0, 1);
            preset_ = std::clamp(preset_, 0, kPresetCount - 1);
            palette_ = std::clamp(palette_, 0, 4);
            maxSteps_ = std::clamp(maxSteps_, 32, 128);
            dist_ = std::clamp(dist_, 1.0f, 12.0f);
            res_ = std::clamp(res_, 0.35f, 1.0f);
        }
    }

    void GetStats(Demos::Stats& s) const override
    {
        const double ms = lastMs_;
        const double mpix = ms > 0.001 ? pixels_ / (ms * 1e3) : 0.0;
        char b0[32], b1[32], b3[32];
        std::snprintf(b0, sizeof b0, "%.2f", ms);
        std::snprintf(b1, sizeof b1, "%.0f", mpix);
        std::snprintf(b3, sizeof b3, "%dx%d", curW_, curH_);

        s.cards[0] = { lastMsIsGpu_ ? "GPU TIME" : "HOST ELAPSED", b0, "ms",
            lastMsIsGpu_ ? (lastMsWasVulkan_ ? "Vulkan GPU timestamp query." : "D3D11 GPU timer.")
                         : "Vulkan host elapsed time, including submission, wait and readback; not GPU kernel time." };
        s.cards[1] = { lastMsIsGpu_ ? "PIXELS" : "HOST PIXELS", b1, "Mpix/s",
            lastMsIsGpu_ ? "Shaded 3D raymarch throughput measured against GPU time." : "Host throughput includes submission, wait and readback; not comparable to GPU-only rankings." };
        s.cards[2] = { "API", lastMsWasVulkan_ ? vk_.ApiLabel() : std::string("D3D11"), "", "Active compute backend." };
        s.cards[3] = { "RESOLUTION", b3, "", "Current compute dispatch dimensions." };
        s.history = (float)ms;
        s.capsule = std::string(kPresetNames[preset_]) + "  \xC2\xB7  " +
                    (lastMsWasVulkan_ ? "Hand-assembled SPIR-V" : "HLSL cs_5_0");
        s.subtitle = std::string("Vulkan Compute Lab  \xC2\xB7  ") +
                     (vk_.Ok() ? vk_.DeviceName() : std::string("D3D11 Fallback"));
    }

    void Reset() override
    {
        t_ = 0.0f;
        morph_ = 0.0f;
        ApplyPresetDefaults(preset_);
    }

    void Arg(const std::string& kv) override
    {
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) return;
        std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
        for (char& ch : k) ch = (char)std::tolower((unsigned char)ch);
        for (char& ch : v) ch = (char)std::tolower((unsigned char)ch);
        if (k == "api") {
            if (v == "vulkan" || v == "vk") api_ = 0;
            else if (v == "d3d11" || v == "hlsl") api_ = 1;
        } else if (k == "preset") {
            SetPreset(std::clamp(std::atoi(v.c_str()), 0, kPresetCount - 1));
        } else if (k == "palette") {
            palette_ = std::clamp(std::atoi(v.c_str()), 0, 4);
        } else if (k == "res") {
            res_ = std::clamp((float)std::atof(v.c_str()), 0.35f, 1.0f);
        }
    }

private:
    void ApplyPresetDefaults(int p)
    {
        if (p == kPresetMandelbox)      { yaw_ = 0.58f; pitch_ = 0.34f; dist_ = 7.4f; }
        else if (p == kPresetGyroid)    { yaw_ = 0.15f; pitch_ = 0.10f; dist_ = 3.5f; }
        else if (p == kPresetPlasma)    { yaw_ = 0.40f; pitch_ = 0.25f; dist_ = 3.8f; }
        else                            { yaw_ = 0.65f; pitch_ = 0.28f; dist_ = 4.6f; }
    }

    void SetPreset(int p)
    {
        preset_ = std::clamp(p, 0, kPresetCount - 1);
        ApplyPresetDefaults(preset_);
    }

    Demos::Context c_;
    Demos::AsyncShaders shaders_;
    ID3D11ComputeShader* cs_ = nullptr;
    Demos::Tex2D outTex_;
    Demos::ConstBuf<Params> cb_;
    Demos::GpuTimer d3dTimer_;

    VkRunner vk_;
    std::thread vkInitThread_;
    std::atomic<bool> vkDone_{ false };

    int api_ = 0; // 0 = Vulkan SPIR-V, 1 = D3D11 HLSL
    int lastApi_ = -1;
    int preset_ = kPresetMandelbox;
    int palette_ = 0;
    int maxSteps_ = 80;
    bool autoOrbit_ = true;
    float speed_ = 1.0f, yaw_ = 0.58f, pitch_ = 0.34f, dist_ = 7.4f, fovDeg_ = 54.0f;
    float morph_ = 0.0f, detail_ = 1.0f, palShift_ = 0.0f;
    float exposure_ = 1.25f, glow_ = 0.95f, ao_ = 0.85f, shadow_ = 0.65f, res_ = 1.0f;
    float t_ = 0.0f;
    int curW_ = 0, curH_ = 0;
    double pixels_ = 0.0, lastMs_ = 0.0, vkLastMs_ = 0.0, d3dLastMs_ = 0.0;
    bool vkLastGpu_ = false;
    bool lastMsIsGpu_ = true;
    bool lastMsWasVulkan_ = false;
};

} // namespace

REGISTER_DEMO(15, "vkcompute", VkComputeDemo);
