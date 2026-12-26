// Vulkan compute backend with no Vulkan SDK: vulkan-1.dll ships with every GPU driver, so we load it at
// runtime, declare the handful of Vulkan types we need by hand, and emit the compute shader as raw SPIR-V
// words from a tiny assembler below (no glslc, no glslang). If there is no Vulkan loader or no suitable
// device the tier simply reports unavailable.
#include "gpu_backend.h"
#include "vulkan_timing.h"
#include "gpu_adapter.h"
#include "shader_cache.h"
#include <cstdio>

#include <windows.h>
#include <cstring>
#include <initializer_list>
#include <map>
#include <string>
#include <vector>

ComputeBackend* CreateVulkanBackend();

namespace {

// ---------------------------------------------------------------------------------------------
// SPIR-V emitter
// ---------------------------------------------------------------------------------------------
using Id = uint32_t;

class Spv {
public:
    Id NewId() { return ++bound_; }

    // Appends [wordcount << 16 | opcode] followed by the operand words.
    static void Op(std::vector<uint32_t>& s, uint32_t op, std::initializer_list<uint32_t> w)
    {
        s.push_back(((uint32_t)(w.size() + 1) << 16) | op);
        s.insert(s.end(), w.begin(), w.end());
    }
    // Same, with a nul-terminated string literal packed little-endian between two operand groups.
    static void OpStr(std::vector<uint32_t>& s, uint32_t op, std::initializer_list<uint32_t> pre, const char* str,
                      std::initializer_list<uint32_t> post)
    {
        const size_t n = strlen(str) + 1;
        std::vector<uint32_t> lit((n + 3) / 4, 0);
        memcpy(lit.data(), str, n);
        s.push_back(((uint32_t)(pre.size() + lit.size() + post.size() + 1) << 16) | op);
        s.insert(s.end(), pre.begin(), pre.end());
        s.insert(s.end(), lit.begin(), lit.end());
        s.insert(s.end(), post.begin(), post.end());
    }

    // Module sections, concatenated in the order the SPIR-V spec mandates.
    std::vector<uint32_t> caps, mem, entry, exec, deco, types, code;

    std::vector<uint32_t> Finish() const
    {
        std::vector<uint32_t> m = { 0x07230203u, 0x00010000u, 0u, bound_ + 1, 0u };
        for (auto* v : { &caps, &mem, &entry, &exec, &deco, &types, &code }) m.insert(m.end(), v->begin(), v->end());
        return m;
    }
private:
    Id bound_ = 0;
};

enum : uint32_t {
    opMemoryModel = 14, opEntryPoint = 15, opExecutionMode = 16, opCapability = 17, opTypeVoid = 19, opTypeBool = 20,
    opTypeInt = 21, opTypeFloat = 22, opTypeVector = 23, opTypeRuntimeArray = 29, opTypeStruct = 30,
    opTypePointer = 32, opTypeFunction = 33, opConstant = 43, opFunction = 54, opFunctionEnd = 56,
    opVariable = 59, opLoad = 61, opStore = 62, opAccessChain = 65, opDecorate = 71, opMemberDecorate = 72,
    opCompositeExtract = 81, opConvertUToF = 112, opIAdd = 128, opFAdd = 129, opFSub = 131, opIMul = 132,
    opFMul = 133, opLogicalAnd = 167, opULessThan = 176, opFOrdGreaterThan = 186, opFUnordGreaterThan = 187, opLoopMerge = 246,
    opSelectionMerge = 247, opLabel = 248, opBranch = 249, opBranchConditional = 250, opReturn = 253,
    opExtInstImport = 11, opExtInst = 12, opConvertFToU = 109, opFConvert = 115, opSelect = 169,
    opShiftLeftLogical = 196, opBitwiseOr = 197
};
enum : uint32_t { scInput = 1, scUniform = 2, scFunction = 7, scPushConstant = 9 };

// Builds the equivalent of:
//   layout(local_size_x=16, local_size_y=16) in;
//   layout(set=0, binding=0) buffer B { uint out[]; };
//   layout(push_constant) uniform P { F cx, cy, scale; uint width, height, maxIter; };
// following the kernel contract in gpu_backend.h / the PTX in gpu_cuda.cpp.
// A variant (another formula, Julia, smooth) adds the Julia constant to the push constants; with no
// variant the module produced is exactly the plain Mandelbrot one.
// FP16 uses 32-bit float push constants converted to FP16 in the shader so only OpCapability Float16
// (VK_KHR_shader_float16_int8) is required, without needing VK_KHR_16bit_storage.
std::vector<uint32_t> BuildMandelSpirv(GpuPrecision prec, uint32_t& pushSize, const FractalVariant* var = nullptr)
{
    const bool fp64 = prec == GpuPrecision::FP64;
    const bool fp16 = prec == GpuPrecision::FP16;
    const int formula = var ? var->formula : kMandelbrot;
    const bool smooth = var && var->smooth && !fp16;
    const bool julia = formula == kJulia;
    Spv s;
    auto T = [&](uint32_t op, std::initializer_list<uint32_t> w) { Spv::Op(s.types, op, w); };
    auto C = [&](uint32_t op, std::initializer_list<uint32_t> w) { Spv::Op(s.code, op, w); };

    Spv::Op(s.caps, opCapability, { 1 });                 // Shader
    if (fp64) Spv::Op(s.caps, opCapability, { 10 });      // Float64
    if (fp16) Spv::Op(s.caps, opCapability, { 9 });       // Float16

    const Id glsl = var ? s.NewId() : 0;
    if (var) Spv::OpStr(s.mem, opExtInstImport, { glsl }, "GLSL.std.450", {});
    Spv::Op(s.mem, opMemoryModel, { 0, 1 });              // Logical, GLSL450

    // ---- types
    const Id tVoid = s.NewId(), tFn = s.NewId(), tBool = s.NewId(), tUint = s.NewId(), tF = s.NewId();
    const Id tUvec3 = s.NewId(), tRA = s.NewId(), tBuf = s.NewId(), tPush = s.NewId();
    const Id pBuf = s.NewId(), pBufElem = s.NewId(), pPush = s.NewId(), pPushF = s.NewId(), pPushU = s.NewId();
    const Id pIn = s.NewId(), pFnF = s.NewId(), pFnU = s.NewId();
    T(opTypeVoid, { tVoid });
    T(opTypeFunction, { tFn, tVoid });
    T(opTypeBool, { tBool });
    T(opTypeInt, { tUint, 32, 0 });
    T(opTypeFloat, { tF, fp64 ? 64u : (fp16 ? 16u : 32u) });
    const Id tF32 = (!fp64 && !fp16) ? tF : s.NewId();
    if (tF32 != tF) T(opTypeFloat, { tF32, 32u });
    const Id tPushF = fp64 ? tF : tF32;
    T(opTypeVector, { tUvec3, tUint, 3 });
    T(opTypeRuntimeArray, { tRA, tUint });
    T(opTypeStruct, { tBuf, tRA });
    if (var) T(opTypeStruct, { tPush, tPushF, tPushF, tPushF, tUint, tUint, tUint, tPushF, tPushF });
    else T(opTypeStruct, { tPush, tPushF, tPushF, tPushF, tUint, tUint, tUint });
    T(opTypePointer, { pBuf, scUniform, tBuf });
    T(opTypePointer, { pBufElem, scUniform, tUint });
    T(opTypePointer, { pPush, scPushConstant, tPush });
    T(opTypePointer, { pPushF, scPushConstant, tPushF });
    T(opTypePointer, { pPushU, scPushConstant, tUint });
    T(opTypePointer, { pIn, scInput, tUvec3 });
    T(opTypePointer, { pFnF, scFunction, tF });
    T(opTypePointer, { pFnU, scFunction, tUint });

    // ---- constants
    Id u[8] = {};
    for (uint32_t i = 0; i < (var ? 8u : 6u); ++i) { u[i] = s.NewId(); T(opConstant, { tUint, u[i], i }); }
    const Id cF0 = s.NewId(), cF4 = s.NewId();
    auto fconst = [&](Id id, double d, float f, uint16_t h) {
        if (fp64) {
            uint64_t b; memcpy(&b, &d, 8);
            T(opConstant, { tF, id, (uint32_t)(b & 0xFFFFFFFFu), (uint32_t)(b >> 32) });
        } else if (fp16) {
            T(opConstant, { tF, id, (uint32_t)h });
        } else {
            uint32_t b; memcpy(&b, &f, 4);
            T(opConstant, { tF, id, b });
        }
    };
    fconst(cF0, 0.0, 0.0f, 0x0000u);
    if (smooth) fconst(cF4, 65536.0, 65536.0f, 0x7BFFu); else fconst(cF4, 4.0, 4.0f, 0x4400u);   // the bailout
    Id cPushHalf = 0;
    if (fp64) {
        cPushHalf = s.NewId();
        double d = 0.5; uint64_t b; memcpy(&b, &d, 8);
        T(opConstant, { tPushF, cPushHalf, (uint32_t)(b & 0xFFFFFFFFu), (uint32_t)(b >> 32) });
    } else {
        cPushHalf = s.NewId();
        float f = 0.5f; uint32_t b; memcpy(&b, &f, 4);
        T(opConstant, { tPushF, cPushHalf, b });
    }

    // Smooth fraction constants are float32 even in the FP64 module (GLSL.std.450 Log2 has no double).
    Id cSixteenth = 0, cOne = 0, cZero32 = 0, cInv = 0, cScale = 0, cRound = 0, cShift = 0;
    if (smooth) {
        auto f32 = [&](float f) { uint32_t b; memcpy(&b, &f, 4); const Id id = s.NewId(); T(opConstant, { tF32, id, b }); return id; };
        cSixteenth = f32(0.0625f); cOne = f32(1.0f); cZero32 = f32(0.0f);
        cInv = f32(formula == kMultibrot3 ? 0.63092975f : (formula == kMultibrot4 ? 0.5f : 1.0f));
        cScale = f32(65535.0f); cRound = f32(0.5f);
        cShift = s.NewId(); T(opConstant, { tUint, cShift, 16u });
    }

    // ---- global variables
    const Id vBuf = s.NewId(), vPush = s.NewId(), vGid = s.NewId();
    T(opVariable, { pBuf, vBuf, scUniform });
    T(opVariable, { pPush, vPush, scPushConstant });
    T(opVariable, { pIn, vGid, scInput });

    // ---- decorations
    const uint32_t fsz = fp64 ? 8 : 4;
    Spv::Op(s.deco, opDecorate, { vGid, 11, 28 });                 // BuiltIn GlobalInvocationId
    Spv::Op(s.deco, opDecorate, { vBuf, 34, 0 });                  // DescriptorSet 0
    Spv::Op(s.deco, opDecorate, { vBuf, 33, 0 });                  // Binding 0
    Spv::Op(s.deco, opDecorate, { tBuf, 3 });                      // BufferBlock
    Spv::Op(s.deco, opDecorate, { tPush, 2 });                     // Block
    Spv::Op(s.deco, opDecorate, { tRA, 6, 4 });                    // ArrayStride 4
    Spv::Op(s.deco, opMemberDecorate, { tBuf, 0, 35, 0 });         // Offset 0
    const uint32_t offs[6] = { 0, fsz, 2 * fsz, 3 * fsz, 3 * fsz + 4, 3 * fsz + 8 };
    for (uint32_t i = 0; i < 6; ++i) Spv::Op(s.deco, opMemberDecorate, { tPush, i, 35, offs[i] });
    pushSize = (offs[5] + 4 + 7) & ~7u;
    if (var) {
        const uint32_t jx = (offs[5] + 4 + fsz - 1) / fsz * fsz;
        Spv::Op(s.deco, opMemberDecorate, { tPush, 6, 35, jx });
        Spv::Op(s.deco, opMemberDecorate, { tPush, 7, 35, jx + fsz });
        pushSize = (jx + 2 * fsz + 7) & ~7u;
    }

    // ---- entry point / execution mode
    const Id fMain = s.NewId();
    Spv::OpStr(s.entry, opEntryPoint, { 5, fMain }, "main", { vGid });   // GLCompute
    Spv::Op(s.exec, opExecutionMode, { fMain, 17, 16, 16, 1 });          // LocalSize 16 16 1

    // ---- function
    const Id lEntry = s.NewId(), lBody = s.NewId(), lEnd = s.NewId(), lHead = s.NewId(), lCond = s.NewId(),
             lTest = s.NewId(), lStep = s.NewId(), lCont = s.NewId(), lMerge = s.NewId(), lBrk = s.NewId(),
             lAfterTest = s.NewId(), lAfterCond = s.NewId();
    (void)lAfterCond;
    C(opFunction, { tVoid, fMain, 0, tFn });
    C(opLabel, { lEntry });
    const Id vZr = s.NewId(), vZi = s.NewId(), vI = s.NewId();
    C(opVariable, { pFnF, vZr, scFunction });
    C(opVariable, { pFnF, vZi, scFunction });
    C(opVariable, { pFnU, vI, scFunction });
    const Id vMag = smooth ? s.NewId() : 0;
    if (smooth) C(opVariable, { pFnF, vMag, scFunction });

    auto id = [&] { return s.NewId(); };
    const Id gid = id(); C(opLoad, { tUvec3, gid, vGid });
    const Id x = id(); C(opCompositeExtract, { tUint, x, gid, 0 });
    const Id y = id(); C(opCompositeExtract, { tUint, y, gid, 1 });
    auto loadPush = [&](Id ptrTy, Id valTy, uint32_t member) {
        const Id p = id(); C(opAccessChain, { ptrTy, p, vPush, u[member] });
        const Id v = id(); C(opLoad, { valTy, v, p });
        return v;
    };
    const Id cx = loadPush(pPushF, tPushF, 0), cy = loadPush(pPushF, tPushF, 1), scale = loadPush(pPushF, tPushF, 2);
    const Id w = loadPush(pPushU, tUint, 3), h = loadPush(pPushU, tUint, 4), maxIter = loadPush(pPushU, tUint, 5);
    const Id inX = id(); C(opULessThan, { tBool, inX, x, w });
    const Id inY = id(); C(opULessThan, { tBool, inY, y, h });
    const Id inB = id(); C(opLogicalAnd, { tBool, inB, inX, inY });
    C(opSelectionMerge, { lEnd, 0 });
    C(opBranchConditional, { inB, lBody, lEnd });

    // body: compute cr / ci, init state
    C(opLabel, { lBody });
    const Id fx = id(); C(opConvertUToF, { tPushF, fx, x });
    const Id fy = id(); C(opConvertUToF, { tPushF, fy, y });
    const Id fw = id(); C(opConvertUToF, { tPushF, fw, w });
    const Id fh = id(); C(opConvertUToF, { tPushF, fh, h });
    const Id hw = id(); C(opFMul, { tPushF, hw, fw, cPushHalf });
    const Id hh = id(); C(opFMul, { tPushF, hh, fh, cPushHalf });
    const Id dx = id(); C(opFSub, { tPushF, dx, fx, hw });
    const Id dy = id(); C(opFSub, { tPushF, dy, hh, fy });
    const Id sx = id(); C(opFMul, { tPushF, sx, dx, scale });
    const Id sy = id(); C(opFMul, { tPushF, sy, dy, scale });
    const Id crP = id(); C(opFAdd, { tPushF, crP, sx, cx });
    const Id ciP = id(); C(opFAdd, { tPushF, ciP, sy, cy });
    auto toF = [&](Id v) { if (!fp16) return v; const Id r = id(); C(opFConvert, { tF, r, v }); return r; };
    const Id cr = toF(crP), ci = toF(ciP);
    // Julia: z starts at the pixel and c is the constant.
    const Id kr = julia ? toF(loadPush(pPushF, tPushF, 6)) : cr, ki = julia ? toF(loadPush(pPushF, tPushF, 7)) : ci;
    C(opStore, { vZr, julia ? cr : cF0 });
    C(opStore, { vZi, julia ? ci : cF0 });
    C(opStore, { vI, u[0] });
    if (smooth) C(opStore, { vMag, cF0 });
    C(opBranch, { lHead });

    // loop header
    C(opLabel, { lHead });
    C(opLoopMerge, { lMerge, lCont, 0 });
    C(opBranch, { lCond });

    // while (i < maxIter)
    C(opLabel, { lCond });
    const Id iv = id(); C(opLoad, { tUint, iv, vI });
    const Id more = id(); C(opULessThan, { tBool, more, iv, maxIter });
    C(opSelectionMerge, { lAfterTest, 0 });
    C(opBranchConditional, { more, lAfterTest, lBrk });
    C(opLabel, { lBrk });
    C(opBranch, { lMerge });

    // if (zr^2 + zi^2 > 4) break;
    C(opLabel, { lAfterTest });
    const Id zr = id(); C(opLoad, { tF, zr, vZr });
    const Id zi = id(); C(opLoad, { tF, zi, vZi });
    const Id zr2 = id(); C(opFMul, { tF, zr2, zr, zr });
    const Id zi2 = id(); C(opFMul, { tF, zi2, zi, zi });
    const Id mag = id(); C(opFAdd, { tF, mag, zr2, zi2 });
    const Id esc = id(); C(fp16 ? opFUnordGreaterThan : opFOrdGreaterThan, { tBool, esc, mag, cF4 });
    const Id lEsc = s.NewId();
    C(opSelectionMerge, { lTest, 0 });
    C(opBranchConditional, { esc, lEsc, lTest });
    C(opLabel, { lEsc });
    if (smooth) C(opStore, { vMag, mag });
    C(opBranch, { lMerge });

    // z = step(z) + c
    C(opLabel, { lTest });
    // Variants forbid fused contraction (NoContraction) so chaotic orbits such as the Burning Ship's
    // round the same way as the other backends'. The plain module is left as it was.
    auto bin = [&](uint32_t op, Id a, Id b) { const Id r = id(); C(op, { tF, r, a, b }); if (var) Spv::Op(s.deco, opDecorate, { r, 42 }); return r; };
    auto add = [&](Id a, Id b) { return bin(opFAdd, a, b); };
    auto sub = [&](Id a, Id b) { return bin(opFSub, a, b); };
    auto mul = [&](Id a, Id b) { return bin(opFMul, a, b); };
    Id nzr, nzi;
    if (formula == kMultibrot3) {
        nzr = add(mul(zr, sub(zr2, add(add(zi2, zi2), zi2))), kr);
        nzi = add(mul(zi, sub(add(add(zr2, zr2), zr2), zi2)), ki);
    } else if (formula == kMultibrot4) {
        const Id a = sub(zr2, zi2), b = mul(add(zr, zr), zi);
        nzr = add(sub(mul(a, a), mul(b, b)), kr);
        nzi = add(mul(add(a, a), b), ki);
    } else {
        if (formula == kBurningShip) {
            const Id t = mul(zr, zi), at = id();
            C(opExtInst, { tF, at, glsl, 4u /* FAbs */, t });
            nzi = sub(ki, add(at, at));
        } else if (formula == kTricorn) {
            nzi = sub(ki, mul(add(zr, zr), zi));
        } else {
            nzi = add(mul(add(zr, zr), zi), ki);
        }
        nzr = add(sub(zr2, zi2), kr);
    }
    C(opStore, { vZi, nzi });
    C(opStore, { vZr, nzr });
    C(opBranch, { lStep });

    // continue target
    C(opLabel, { lStep });
    C(opBranch, { lCont });
    C(opLabel, { lCont });
    const Id i2 = id(); C(opLoad, { tUint, i2, vI });
    const Id i3 = id(); C(opIAdd, { tUint, i3, i2, u[1] });
    C(opStore, { vI, i3 });
    C(opBranch, { lHead });

    // loop exit: write count
    C(opLabel, { lMerge });
    const Id iFin = id(); C(opLoad, { tUint, iFin, vI });
    const Id row = id(); C(opIMul, { tUint, row, y, w });
    const Id idx = id(); C(opIAdd, { tUint, idx, row, x });
    const Id dst = id(); C(opAccessChain, { pBufElem, dst, vBuf, u[0], idx });
    Id result = iFin;
    if (smooth) {
        auto f32 = [&](uint32_t op, Id a, Id b) { const Id r = id(); C(op, { tF32, r, a, b }); return r; };
        auto ext = [&](uint32_t inst, Id a) { const Id r = id(); C(opExtInst, { tF32, r, glsl, inst, a }); return r; };
        Id m = id(); C(opLoad, { tF, m, vMag });
        if (fp64) { const Id c = id(); C(opFConvert, { tF32, c, m }); m = c; }
        const Id l = ext(30u /* Log2 */, f32(opFMul, ext(30u, m), cSixteenth));
        const Id frac = f32(opFSub, cOne, f32(opFMul, l, cInv));
        const Id clamped = id(); C(opExtInst, { tF32, clamped, glsl, 43u /* FClamp */, frac, cZero32, cOne });
        const Id scaled = f32(opFAdd, f32(opFMul, clamped, cScale), cRound);
        const Id q = id(); C(opConvertFToU, { tUint, q, scaled });
        const Id hi = id(); C(opShiftLeftLogical, { tUint, hi, q, cShift });
        const Id both = id(); C(opBitwiseOr, { tUint, both, iFin, hi });
        const Id escaped = id(); C(opULessThan, { tBool, escaped, iFin, maxIter });
        result = id(); C(opSelect, { tUint, result, escaped, both, iFin });
    }
    C(opStore, { dst, result });
    C(opBranch, { lEnd });

    C(opLabel, { lEnd });
    C(opReturn, {});
    C(opFunctionEnd, {});
    return s.Finish();
}

// ---------------------------------------------------------------------------------------------
// Minimal Vulkan declarations (ABI-exact subset of vulkan_core.h)
// ---------------------------------------------------------------------------------------------
#define VKAPI __stdcall
using VkResult = int32_t;
using VkBool32 = uint32_t;
using VkFlags = uint32_t;
using VkDeviceSize = uint64_t;
using VkInstance = void*; using VkPhysicalDevice = void*; using VkDevice = void*; using VkQueue = void*;
using VkCommandBuffer = void*;
using VkBuffer = uint64_t; using VkDeviceMemory = uint64_t; using VkShaderModule = uint64_t;
using VkDescriptorSetLayout = uint64_t; using VkPipelineLayout = uint64_t; using VkPipeline = uint64_t;
using VkDescriptorPool = uint64_t; using VkDescriptorSet = uint64_t; using VkCommandPool = uint64_t;
using VkFence = uint64_t; using VkQueryPool = uint64_t; using VkPipelineCache = uint64_t;
using VkSemaphore = uint64_t;
using PFN_vkVoidFunction = void (VKAPI*)();

constexpr VkResult VK_SUCCESS = 0;
constexpr VkResult VK_NOT_READY = 1;
constexpr uint32_t VK_QUEUE_COMPUTE_BIT = 2;
constexpr uint32_t VK_QUEUE_FAMILY_IGNORED = ~0u;
constexpr uint32_t VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2;
constexpr uint32_t VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 1, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 2,
                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 4, VK_MEMORY_PROPERTY_HOST_CACHED_BIT = 8;
constexpr uint32_t VK_BUFFER_USAGE_TRANSFER_SRC_BIT = 0x1, VK_BUFFER_USAGE_TRANSFER_DST_BIT = 0x2,
                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x20;
constexpr uint32_t VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7;
constexpr uint32_t VK_SHADER_STAGE_COMPUTE_BIT = 0x20;
constexpr uint32_t VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT = 1, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x800,
                   VK_PIPELINE_STAGE_TRANSFER_BIT = 0x1000, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT = 0x2000,
                   VK_PIPELINE_STAGE_HOST_BIT = 0x4000;
constexpr uint32_t VK_ACCESS_SHADER_WRITE_BIT = 0x40, VK_ACCESS_TRANSFER_READ_BIT = 0x800,
                   VK_ACCESS_TRANSFER_WRITE_BIT = 0x1000, VK_ACCESS_HOST_READ_BIT = 0x2000;
constexpr uint32_t VK_QUERY_TYPE_TIMESTAMP = 2;
constexpr uint32_t VK_QUERY_RESULT_64_BIT = 1, VK_QUERY_RESULT_WAIT_BIT = 2;
constexpr uint32_t VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 2;
constexpr uint32_t VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 1;
constexpr uint32_t VK_PIPELINE_BIND_POINT_COMPUTE = 1;
constexpr uint64_t VK_WHOLE_SIZE = ~0ull;
constexpr uint32_t kVkApiVersion10 = (1u << 22) | (0u << 12);
constexpr uint32_t kVkApiVersion11 = (1u << 22) | (1u << 12);
constexpr uint32_t kVkApiVersion12 = (1u << 22) | (2u << 12);

enum VkStructureType : int32_t {
    VK_STRUCTURE_TYPE_APPLICATION_INFO = 0, VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1,
    VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2, VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3,
    VK_STRUCTURE_TYPE_SUBMIT_INFO = 4, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5,
    VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE = 6,
    VK_STRUCTURE_TYPE_FENCE_CREATE_INFO = 8, VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO = 11,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12, VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18, VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29,
    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30, VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32,
    VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33, VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35, VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40, VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42,
    VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER = 44,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 = 1000059000,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 = 1000059001,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES = 1000071004,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES = 1000082000
};

struct VkApplicationInfo {
    VkStructureType sType; const void* pNext; const char* pApplicationName; uint32_t applicationVersion;
    const char* pEngineName; uint32_t engineVersion; uint32_t apiVersion;
};
struct VkInstanceCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags; const VkApplicationInfo* pApplicationInfo;
    uint32_t enabledLayerCount; const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount; const char* const* ppEnabledExtensionNames;
};
struct VkExtent3D { uint32_t width, height, depth; };
struct VkQueueFamilyProperties {
    VkFlags queueFlags; uint32_t queueCount; uint32_t timestampValidBits; VkExtent3D minImageTransferGranularity;
};
struct VkMemoryType { VkFlags propertyFlags; uint32_t heapIndex; };
struct VkMemoryHeap { VkDeviceSize size; VkFlags flags; };
struct VkPhysicalDeviceMemoryProperties {
    uint32_t memoryTypeCount; VkMemoryType memoryTypes[32]; uint32_t memoryHeapCount; VkMemoryHeap memoryHeaps[16];
};
struct VkMemoryRequirements { VkDeviceSize size; VkDeviceSize alignment; uint32_t memoryTypeBits; };
struct VkPhysicalDeviceFeatures { VkBool32 f[55]; };   // shaderFloat64 is member #39
constexpr int kFeatureShaderFloat64 = 39;
struct VkExtensionProperties { char extensionName[256]; uint32_t specVersion; };
struct VkPhysicalDeviceFeatures2 { VkStructureType sType; void* pNext; VkPhysicalDeviceFeatures features; };
struct VkPhysicalDeviceShaderFloat16Int8Features {
    VkStructureType sType; void* pNext; VkBool32 shaderFloat16; VkBool32 shaderInt8;
};
struct VkDeviceQueueCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags; uint32_t queueFamilyIndex; uint32_t queueCount;
    const float* pQueuePriorities;
};
struct VkDeviceCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags; uint32_t queueCreateInfoCount;
    const VkDeviceQueueCreateInfo* pQueueCreateInfos; uint32_t enabledLayerCount; const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount; const char* const* ppEnabledExtensionNames;
    const VkPhysicalDeviceFeatures* pEnabledFeatures;
};
struct VkBufferCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags; VkDeviceSize size; VkFlags usage; uint32_t sharingMode;
    uint32_t queueFamilyIndexCount; const uint32_t* pQueueFamilyIndices;
};
struct VkMemoryAllocateInfo { VkStructureType sType; const void* pNext; VkDeviceSize allocationSize; uint32_t memoryTypeIndex; };
struct VkShaderModuleCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags; size_t codeSize; const uint32_t* pCode;
};
struct VkDescriptorSetLayoutBinding {
    uint32_t binding; uint32_t descriptorType; uint32_t descriptorCount; VkFlags stageFlags; const void* pImmutableSamplers;
};
struct VkDescriptorSetLayoutCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags; uint32_t bindingCount; const VkDescriptorSetLayoutBinding* pBindings;
};
struct VkPushConstantRange { VkFlags stageFlags; uint32_t offset; uint32_t size; };
struct VkPipelineLayoutCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags; uint32_t setLayoutCount; const VkDescriptorSetLayout* pSetLayouts;
    uint32_t pushConstantRangeCount; const VkPushConstantRange* pPushConstantRanges;
};
struct VkPipelineShaderStageCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags; VkFlags stage; VkShaderModule module; const char* pName;
    const void* pSpecializationInfo;
};
struct VkComputePipelineCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags; VkPipelineShaderStageCreateInfo stage; VkPipelineLayout layout;
    VkPipeline basePipelineHandle; int32_t basePipelineIndex;
};
struct VkPipelineCacheCreateInfo {   // VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO = 17
    VkStructureType sType; const void* pNext; VkFlags flags; size_t initialDataSize; const void* pInitialData;
};
struct VkDescriptorPoolSize { uint32_t type; uint32_t descriptorCount; };
struct VkDescriptorPoolCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags; uint32_t maxSets; uint32_t poolSizeCount;
    const VkDescriptorPoolSize* pPoolSizes;
};
struct VkDescriptorSetAllocateInfo {
    VkStructureType sType; const void* pNext; VkDescriptorPool descriptorPool; uint32_t descriptorSetCount;
    const VkDescriptorSetLayout* pSetLayouts;
};
struct VkDescriptorBufferInfo { VkBuffer buffer; VkDeviceSize offset; VkDeviceSize range; };
struct VkWriteDescriptorSet {
    VkStructureType sType; const void* pNext; VkDescriptorSet dstSet; uint32_t dstBinding; uint32_t dstArrayElement;
    uint32_t descriptorCount; uint32_t descriptorType; const void* pImageInfo; const VkDescriptorBufferInfo* pBufferInfo;
    const void* pTexelBufferView;
};
struct VkCommandPoolCreateInfo { VkStructureType sType; const void* pNext; VkFlags flags; uint32_t queueFamilyIndex; };
struct VkCommandBufferAllocateInfo {
    VkStructureType sType; const void* pNext; VkCommandPool commandPool; uint32_t level; uint32_t commandBufferCount;
};
struct VkCommandBufferBeginInfo { VkStructureType sType; const void* pNext; VkFlags flags; const void* pInheritanceInfo; };
struct VkQueryPoolCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags; uint32_t queryType; uint32_t queryCount; VkFlags pipelineStatistics;
};
struct VkFenceCreateInfo { VkStructureType sType; const void* pNext; VkFlags flags; };
struct VkSubmitInfo {
    VkStructureType sType; const void* pNext; uint32_t waitSemaphoreCount; const VkSemaphore* pWaitSemaphores;
    const VkFlags* pWaitDstStageMask; uint32_t commandBufferCount; const VkCommandBuffer* pCommandBuffers;
    uint32_t signalSemaphoreCount; const VkSemaphore* pSignalSemaphores;
};
struct VkBufferMemoryBarrier {
    VkStructureType sType; const void* pNext; VkFlags srcAccessMask; VkFlags dstAccessMask; uint32_t srcQueueFamilyIndex;
    uint32_t dstQueueFamilyIndex; VkBuffer buffer; VkDeviceSize offset; VkDeviceSize size;
};
struct VkBufferCopy { VkDeviceSize srcOffset; VkDeviceSize dstOffset; VkDeviceSize size; };
struct VkMappedMemoryRange {
    VkStructureType sType; const void* pNext; VkDeviceMemory memory; VkDeviceSize offset; VkDeviceSize size;
};

// VkPhysicalDeviceProperties: apiVersion, driverVersion, vendorID, deviceID, deviceType (5 x u32), deviceName[256],
// pipelineCacheUUID[16] at offset 276, then VkPhysicalDeviceLimits at offset 296 (8-aligned); timestampPeriod sits at +424.
constexpr size_t kPropsVendorId = 8, kPropsDeviceId = 12, kPropsDeviceType = 16, kPropsDeviceName = 20,
                 kPropsPipelineCacheUUID = 276, kPropsTimestampPeriod = 296 + 424, kPropsSize = 1024;

struct VkPhysicalDeviceIDProperties {
    VkStructureType sType;
    void* pNext;
    uint8_t deviceUUID[16];
    uint8_t driverUUID[16];
    uint8_t deviceLUID[8];
    uint32_t deviceNodeMask;
    VkBool32 deviceLUIDValid;
};
struct VkPhysicalDeviceProperties2 {
    VkStructureType sType;
    void* pNext;
    alignas(8) uint8_t properties[kPropsSize];
};

#define VK_FNS_INSTANCE(X) \
    X(vkDestroyInstance, void (VKAPI*)(VkInstance, const void*)) \
    X(vkEnumeratePhysicalDevices, VkResult (VKAPI*)(VkInstance, uint32_t*, VkPhysicalDevice*)) \
    X(vkGetPhysicalDeviceProperties, void (VKAPI*)(VkPhysicalDevice, void*)) \
    X(vkGetPhysicalDeviceFeatures, void (VKAPI*)(VkPhysicalDevice, VkPhysicalDeviceFeatures*)) \
    X(vkGetPhysicalDeviceQueueFamilyProperties, void (VKAPI*)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*)) \
    X(vkGetPhysicalDeviceMemoryProperties, void (VKAPI*)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*)) \
    X(vkEnumerateDeviceExtensionProperties, VkResult (VKAPI*)(VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*)) \
    X(vkCreateDevice, VkResult (VKAPI*)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*)) \
    X(vkGetDeviceProcAddr, PFN_vkVoidFunction (VKAPI*)(VkDevice, const char*))

#define VK_FNS_DEVICE(X) \
    X(vkDestroyDevice, void (VKAPI*)(VkDevice, const void*)) \
    X(vkGetDeviceQueue, void (VKAPI*)(VkDevice, uint32_t, uint32_t, VkQueue*)) \
    X(vkDeviceWaitIdle, VkResult (VKAPI*)(VkDevice)) \
    X(vkCreateBuffer, VkResult (VKAPI*)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*)) \
    X(vkDestroyBuffer, void (VKAPI*)(VkDevice, VkBuffer, const void*)) \
    X(vkGetBufferMemoryRequirements, void (VKAPI*)(VkDevice, VkBuffer, VkMemoryRequirements*)) \
    X(vkAllocateMemory, VkResult (VKAPI*)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*)) \
    X(vkFreeMemory, void (VKAPI*)(VkDevice, VkDeviceMemory, const void*)) \
    X(vkMapMemory, VkResult (VKAPI*)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**)) \
    X(vkUnmapMemory, void (VKAPI*)(VkDevice, VkDeviceMemory)) \
    X(vkInvalidateMappedMemoryRanges, VkResult (VKAPI*)(VkDevice, uint32_t, const VkMappedMemoryRange*)) \
    X(vkBindBufferMemory, VkResult (VKAPI*)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize)) \
    X(vkCreateShaderModule, VkResult (VKAPI*)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*)) \
    X(vkDestroyShaderModule, void (VKAPI*)(VkDevice, VkShaderModule, const void*)) \
    X(vkCreateDescriptorSetLayout, VkResult (VKAPI*)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, VkDescriptorSetLayout*)) \
    X(vkDestroyDescriptorSetLayout, void (VKAPI*)(VkDevice, VkDescriptorSetLayout, const void*)) \
    X(vkCreatePipelineLayout, VkResult (VKAPI*)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*)) \
    X(vkDestroyPipelineLayout, void (VKAPI*)(VkDevice, VkPipelineLayout, const void*)) \
    X(vkCreateComputePipelines, VkResult (VKAPI*)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*)) \
    X(vkDestroyPipeline, void (VKAPI*)(VkDevice, VkPipeline, const void*)) \
    X(vkCreatePipelineCache, VkResult (VKAPI*)(VkDevice, const VkPipelineCacheCreateInfo*, const void*, VkPipelineCache*)) \
    X(vkGetPipelineCacheData, VkResult (VKAPI*)(VkDevice, VkPipelineCache, size_t*, void*)) \
    X(vkDestroyPipelineCache, void (VKAPI*)(VkDevice, VkPipelineCache, const void*)) \
    X(vkCreateDescriptorPool, VkResult (VKAPI*)(VkDevice, const VkDescriptorPoolCreateInfo*, const void*, VkDescriptorPool*)) \
    X(vkDestroyDescriptorPool, void (VKAPI*)(VkDevice, VkDescriptorPool, const void*)) \
    X(vkAllocateDescriptorSets, VkResult (VKAPI*)(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*)) \
    X(vkUpdateDescriptorSets, void (VKAPI*)(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*)) \
    X(vkCreateCommandPool, VkResult (VKAPI*)(VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*)) \
    X(vkDestroyCommandPool, void (VKAPI*)(VkDevice, VkCommandPool, const void*)) \
    X(vkAllocateCommandBuffers, VkResult (VKAPI*)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*)) \
    X(vkBeginCommandBuffer, VkResult (VKAPI*)(VkCommandBuffer, const VkCommandBufferBeginInfo*)) \
    X(vkEndCommandBuffer, VkResult (VKAPI*)(VkCommandBuffer)) \
    X(vkResetCommandBuffer, VkResult (VKAPI*)(VkCommandBuffer, VkFlags)) \
    X(vkCmdBindPipeline, void (VKAPI*)(VkCommandBuffer, uint32_t, VkPipeline)) \
    X(vkCmdBindDescriptorSets, void (VKAPI*)(VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*)) \
    X(vkCmdPushConstants, void (VKAPI*)(VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void*)) \
    X(vkCmdDispatch, void (VKAPI*)(VkCommandBuffer, uint32_t, uint32_t, uint32_t)) \
    X(vkCmdCopyBuffer, void (VKAPI*)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy*)) \
    X(vkCmdPipelineBarrier, void (VKAPI*)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const void*, uint32_t, const VkBufferMemoryBarrier*, uint32_t, const void*)) \
    X(vkCmdResetQueryPool, void (VKAPI*)(VkCommandBuffer, VkQueryPool, uint32_t, uint32_t)) \
    X(vkCmdWriteTimestamp, void (VKAPI*)(VkCommandBuffer, VkFlags, VkQueryPool, uint32_t)) \
    X(vkCreateQueryPool, VkResult (VKAPI*)(VkDevice, const VkQueryPoolCreateInfo*, const void*, VkQueryPool*)) \
    X(vkDestroyQueryPool, void (VKAPI*)(VkDevice, VkQueryPool, const void*)) \
    X(vkGetQueryPoolResults, VkResult (VKAPI*)(VkDevice, VkQueryPool, uint32_t, uint32_t, size_t, void*, VkDeviceSize, VkFlags)) \
    X(vkCreateFence, VkResult (VKAPI*)(VkDevice, const VkFenceCreateInfo*, const void*, VkFence*)) \
    X(vkDestroyFence, void (VKAPI*)(VkDevice, VkFence, const void*)) \
    X(vkGetFenceStatus, VkResult (VKAPI*)(VkDevice, VkFence)) \
    X(vkResetFences, VkResult (VKAPI*)(VkDevice, uint32_t, const VkFence*)) \
    X(vkQueueSubmit, VkResult (VKAPI*)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence))

class VulkanBackend final : public ComputeBackend {
public:
    VulkanBackend() { ok_ = Init(); }
    ~VulkanBackend() override { Shutdown(); }

    bool Ok() const override { return ok_; }
    bool SupportsFp64() const override { return ok_ && pipeD_ != 0; }
    bool SupportsPrecision(GpuPrecision p) const override
    {
        if (!ok_) return false;
        if (p == GpuPrecision::FP32) return true;
        if (p == GpuPrecision::FP64) return pipeD_ != 0;
        if (p == GpuPrecision::FP16) return pipeH_ != 0;
        return false;
    }
    const std::string& DeviceName() const override { return name_; }
    const std::string& Error() const override { return error_; }
    bool Busy() const override { return busy_; }

    bool Begin(double cx, double cy, double scale, int w, int h, int maxIter, bool fp64) override
    {
        return Submit({}, cx, cy, scale, w, h, maxIter, fp64 ? GpuPrecision::FP64 : GpuPrecision::FP32);
    }

    bool BeginPrecision(double cx, double cy, double scale, int w, int h, int maxIter, GpuPrecision p) override
    {
        if (!SupportsPrecision(p)) return false;
        return Submit({}, cx, cy, scale, w, h, maxIter, p);
    }

    bool SupportsVariant(const FractalVariant& v, GpuPrecision p) const override
    {
        if (!SupportsPrecision(p) || !ok_) return false;
        if (p == GpuPrecision::FP16 && v.smooth) return false;
        if (IsPlain(v)) return true;
        const int key = v.formula * 16 + (v.smooth ? 8 : 0) + (int)p;
        const auto it = variants_.find(key);
        return it == variants_.end() || !it->second.failed;
    }

    bool BeginVariant(const FractalVariant& v, double cx, double cy, double scale, int w, int h, int maxIter, GpuPrecision p) override
    {
        if (!SupportsPrecision(p)) return false;
        if (p == GpuPrecision::FP16 && v.smooth) return false;
        return Submit(v, cx, cy, scale, w, h, maxIter, p);
    }

    bool Submit(const FractalVariant& v, double cx, double cy, double scale, int w, int h, int maxIter, GpuPrecision prec)
    {
        const bool fp64 = prec == GpuPrecision::FP64;
        const bool fp16 = prec == GpuPrecision::FP16;
        if (!ok_ || busy_) return false;
        if (fp64 && !pipeD_) { error_ = "Vulkan FP64 unavailable"; return false; }
        if (fp16 && !pipeH_) { error_ = "Vulkan FP16 unavailable"; return false; }
        if (w <= 0 || h <= 0) return false;
        const size_t bytes = (size_t)w * h * 4;
        if (bytes > capacity_ && !AllocBuffer(bytes)) return false;

        // Plain pipelines take only the leading members (their push constant range ends before the Julia constant).
        struct PushF { float cx, cy, scale; uint32_t w, h, maxIter; float jx, jy; }
            pf = { (float)cx, (float)cy, (float)scale, (uint32_t)w, (uint32_t)h, (uint32_t)maxIter, (float)v.jx, (float)v.jy };
        struct PushD { double cx, cy, scale; uint32_t w, h, maxIter; uint32_t pad; double jx, jy; }
            pd = { cx, cy, scale, (uint32_t)w, (uint32_t)h, (uint32_t)maxIter, 0, v.jx, v.jy };

        VkPipeline pipe = fp64 ? pipeD_ : (fp16 ? pipeH_ : pipeF_);
        VkPipelineLayout layout = fp64 ? layoutD_ : (fp16 ? layoutH_ : layoutF_);
        uint32_t pushSize = fp64 ? pushSizeD_ : (fp16 ? pushSizeH_ : pushSizeF_);
        if (!IsPlain(v)) {
            Variant& vk = variants_[v.formula * 16 + (v.smooth ? 8 : 0) + (int)prec];
            if (vk.failed) return false;
            if (!vk.pipe) {
                const std::vector<uint32_t> spv = BuildMandelSpirv(prec, vk.pushSize, &v);
                if (!MakePipeline(prec, spv, vk.pushSize, vk.layout, vk.pipe)) { vk.failed = true; return false; }
            }
            pipe = vk.pipe; layout = vk.layout; pushSize = vk.pushSize;
        }

        if (fn_.vkResetCommandBuffer(cb_, 0) != VK_SUCCESS) return Fail("vkResetCommandBuffer failed");
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr };
        if (fn_.vkBeginCommandBuffer(cb_, &bi) != VK_SUCCESS) return Fail("vkBeginCommandBuffer failed");
        if (qp_) fn_.vkCmdResetQueryPool(cb_, qp_, 0, 2);
        fn_.vkCmdBindPipeline(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        fn_.vkCmdBindDescriptorSets(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set_, 0, nullptr);
        fn_.vkCmdPushConstants(cb_, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pushSize, fp64 ? (const void*)&pd : (const void*)&pf);

        if (qp_) fn_.vkCmdWriteTimestamp(cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp_, 0);
        fn_.vkCmdDispatch(cb_, (uint32_t)(w + 15) / 16, (uint32_t)(h + 15) / 16, 1);
        VkBufferMemoryBarrier toCopy = {
            VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            devBuf_, 0, bytes
        };
        fn_.vkCmdPipelineBarrier(cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 1, &toCopy, 0, nullptr);
        if (qp_) fn_.vkCmdWriteTimestamp(cb_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp_, 1);
        VkBufferCopy region = { 0, 0, bytes };
        fn_.vkCmdCopyBuffer(cb_, devBuf_, stageBuf_, 1, &region);
        VkBufferMemoryBarrier toHost = {
            VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            stageBuf_, 0, bytes
        };
        fn_.vkCmdPipelineBarrier(cb_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 0, nullptr, 1, &toHost, 0, nullptr);
        if (fn_.vkEndCommandBuffer(cb_) != VK_SUCCESS) return Fail("vkEndCommandBuffer failed");

        VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb_, 0, nullptr };
        LARGE_INTEGER q0; QueryPerformanceCounter(&q0);
        submitTicks_ = q0.QuadPart;
        if (fn_.vkQueueSubmit(queue_, 1, &si, fence_) != VK_SUCCESS) return Fail("vkQueueSubmit failed");
        pixels_ = (size_t)w * h;
        busy_ = true;
        return true;
    }

    bool LastTimingIsHost() const override { return hostTiming_; }

    bool Poll(double& kernelMs, const uint32_t*& counts) override
    {
        if (!busy_) return false;
        const VkResult st = fn_.vkGetFenceStatus(device_, fence_);
        if (st == VK_NOT_READY) return false;
        busy_ = false;
        if (st != VK_SUCCESS) {
            error_ = (st < 0) ? ("Vulkan device lost (" + std::to_string(st) + ")")
                              : ("vkGetFenceStatus failed (" + std::to_string(st) + ")");
            counts = nullptr;
            return true;
        }

        if (!stageCoherent_) {
            VkMappedMemoryRange range = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, stageMem_, 0, VK_WHOLE_SIZE };
            fn_.vkInvalidateMappedMemoryRanges(device_, 1, &range);
        }
        host_.resize(pixels_);
        memcpy(host_.data(), mapped_, pixels_ * 4);

        double ms = 0.0;
        bool haveTs = false;
        if (qp_) {
            uint64_t ts[2] = {};
            if (fn_.vkGetQueryPoolResults(device_, qp_, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                ms = VulkanTimestampMs(tsBits_, tsPeriod_, ts[0], ts[1]);
                haveTs = ms > 0.0;
            }
        }
        if (!haveTs) {
            LARGE_INTEGER q1, qf;
            QueryPerformanceCounter(&q1);
            QueryPerformanceFrequency(&qf);
            ms = (qf.QuadPart > 0 && q1.QuadPart > submitTicks_)
                     ? double(q1.QuadPart - submitTicks_) * 1000.0 / double(qf.QuadPart)
                     : 0.0;
        }
        hostTiming_ = !haveTs;
        kernelMs = ms;
        fn_.vkResetFences(device_, 1, &fence_);
        counts = host_.data();
        return true;
    }

private:
    bool Fail(const std::string& e) { error_ = e; busy_ = false; return false; }

    bool Init()
    {
        lib_ = LoadLibraryW(L"vulkan-1.dll");
        if (!lib_) return Fail("No Vulkan loader (vulkan-1.dll not found)");
        auto getInst = reinterpret_cast<PFN_vkVoidFunction (VKAPI*)(VkInstance, const char*)>(GetProcAddress(lib_, "vkGetInstanceProcAddr"));
        if (!getInst) return Fail("vulkan-1.dll lacks vkGetInstanceProcAddr");
        auto createInstance = reinterpret_cast<VkResult (VKAPI*)(const VkInstanceCreateInfo*, const void*, VkInstance*)>(getInst(nullptr, "vkCreateInstance"));
        if (!createInstance) return Fail("vkCreateInstance not found");

        uint32_t reqApiVersion = kVkApiVersion10;
        auto enumInstVer = reinterpret_cast<VkResult (VKAPI*)(uint32_t*)>(getInst(nullptr, "vkEnumerateInstanceVersion"));
        if (enumInstVer) {
            uint32_t loaderVer = 0;
            if (enumInstVer(&loaderVer) == VK_SUCCESS && loaderVer >= kVkApiVersion11) {
                reqApiVersion = std::min(loaderVer, kVkApiVersion12);
            }
        }
        VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "SIMD Showcase", 1, "none", 0, reqApiVersion };
        VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app, 0, nullptr, 0, nullptr };
        VkResult r = createInstance(&ici, nullptr, &instance_);
        if (r != VK_SUCCESS && reqApiVersion > kVkApiVersion10) {
            app.apiVersion = kVkApiVersion10;
            r = createInstance(&ici, nullptr, &instance_);
        }
        if (r != VK_SUCCESS) { instance_ = nullptr; return Fail("vkCreateInstance failed (" + std::to_string(r) + ")"); }

#define X(name, ...) \
        fn_.name = reinterpret_cast<Fns::PFN_##name>(getInst(instance_, #name)); \
        if (!fn_.name) return Fail(std::string("Vulkan loader lacks ") + #name);
        VK_FNS_INSTANCE(X)
#undef X
        auto getProps2 = reinterpret_cast<void (VKAPI*)(VkPhysicalDevice, VkPhysicalDeviceProperties2*)>(
            getInst(instance_, "vkGetPhysicalDeviceProperties2"));
        auto getFeatures2 = reinterpret_cast<void (VKAPI*)(VkPhysicalDevice, VkPhysicalDeviceFeatures2*)>(
            getInst(instance_, "vkGetPhysicalDeviceFeatures2"));

        uint32_t n = 0;
        fn_.vkEnumeratePhysicalDevices(instance_, &n, nullptr);
        if (n == 0) return Fail("No Vulkan physical devices");
        std::vector<VkPhysicalDevice> devs(n);
        fn_.vkEnumeratePhysicalDevices(instance_, &n, devs.data());
        devs.resize(n);

        // Prefer matching the D3D11 adapter LUID (or vendor/device ID), then discrete GPU with a compute queue.
        const GpuAdapterTarget target = GpuAdapter::Get();
        VkPhysicalDevice best = nullptr; uint32_t bestQ = 0, bestTs = 0, bestApi = 0; int bestRank = -1;
        std::vector<char> props(kPropsSize);
        std::string bestName; float bestPeriod = 1.0f;
        for (VkPhysicalDevice d : devs) {
            memset(props.data(), 0, props.size());
            fn_.vkGetPhysicalDeviceProperties(d, props.data());
            uint32_t devApi = 0, vendorId = 0, deviceId = 0, type = 0;
            memcpy(&devApi, props.data(), 4);
            memcpy(&vendorId, props.data() + kPropsVendorId, 4);
            memcpy(&deviceId, props.data() + kPropsDeviceId, 4);
            memcpy(&type, props.data() + kPropsDeviceType, 4);

            bool luidMatched = false;
            if (target.valid && getProps2 && devApi >= kVkApiVersion11) {
                VkPhysicalDeviceIDProperties idProps = {};
                idProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
                VkPhysicalDeviceProperties2 props2 = {};
                props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
                props2.pNext = &idProps;
                getProps2(d, &props2);
                luidMatched = idProps.deviceLUIDValid && GpuAdapter::MatchesLuid(idProps.deviceLUID, target.luid);
            }

            const bool idMatched = target.valid && vendorId == target.vendorId && deviceId == target.deviceId;
            const bool discrete = type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
            const int rank = luidMatched ? 3 : (idMatched ? 2 : (discrete ? 1 : 0));

            uint32_t qn = 0;
            fn_.vkGetPhysicalDeviceQueueFamilyProperties(d, &qn, nullptr);
            std::vector<VkQueueFamilyProperties> qf(qn);
            fn_.vkGetPhysicalDeviceQueueFamilyProperties(d, &qn, qf.data());
            for (uint32_t i = 0; i < qn; ++i) {
                if (!(qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) continue;
                if (!best || rank > bestRank || (best == d && !bestTs && qf[i].timestampValidBits)) {
                    best = d; bestQ = i; bestRank = rank; bestTs = qf[i].timestampValidBits; bestApi = devApi;
                    // apiVersion, driverVersion, vendorID, deviceID (16 B) + pipelineCacheUUID (16 B)
                    cacheId_.resize(32);
                    memcpy(cacheId_.data(), props.data(), 16);
                    memcpy(cacheId_.data() + 16, props.data() + kPropsPipelineCacheUUID, 16);
                    bestName.assign(props.data() + kPropsDeviceName, strnlen(props.data() + kPropsDeviceName, 256));
                    memcpy(&bestPeriod, props.data() + kPropsTimestampPeriod, 4);
                }
                if (qf[i].timestampValidBits) break;
            }
        }
        if (!best) return Fail("No Vulkan device with a compute queue");
        phys_ = best; queueFamily_ = bestQ; tsBits_ = bestTs; name_ = bestName;
        tsPeriod_ = bestPeriod;

        VkPhysicalDeviceFeatures have = {};
        fn_.vkGetPhysicalDeviceFeatures(phys_, &have);
        const bool wantF64 = have.f[kFeatureShaderFloat64] != 0;
        VkPhysicalDeviceFeatures enable = {};
        if (wantF64) enable.f[kFeatureShaderFloat64] = 1;

        bool hasF16Ext = false, wantF16 = false;
        const uint32_t api = std::min(app.apiVersion, bestApi);
        if (api >= kVkApiVersion11 && getFeatures2) {
            uint32_t extCount = 0;
            if (fn_.vkEnumerateDeviceExtensionProperties(phys_, nullptr, &extCount, nullptr) == VK_SUCCESS && extCount > 0) {
                std::vector<VkExtensionProperties> exts(extCount);
                if (fn_.vkEnumerateDeviceExtensionProperties(phys_, nullptr, &extCount, exts.data()) == VK_SUCCESS) {
                    for (const auto& e : exts)
                        if (std::strcmp(e.extensionName, "VK_KHR_shader_float16_int8") == 0) { hasF16Ext = true; break; }
                }
            }
            if (api >= kVkApiVersion12 || hasF16Ext) {
                VkPhysicalDeviceShaderFloat16Int8Features f16have = {
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, nullptr, 0, 0
                };
                VkPhysicalDeviceFeatures2 feats2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f16have, {} };
                getFeatures2(phys_, &feats2);
                wantF16 = f16have.shaderFloat16 != 0;
            }
        }

        const char* devExts[1] = { "VK_KHR_shader_float16_int8" };
        VkPhysicalDeviceShaderFloat16Int8Features f16enable = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, nullptr, 1, 0
        };
        const float prio = 1.0f;
        VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, queueFamily_, 1, &prio };
        VkDeviceCreateInfo dci = {
            VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, wantF16 ? &f16enable : nullptr, 0, 1, &qci,
            0, nullptr, wantF16 && api < kVkApiVersion12 ? 1u : 0u, devExts, &enable
        };
        r = fn_.vkCreateDevice(phys_, &dci, nullptr, &device_);
        if (r != VK_SUCCESS && wantF16) {
            // A failed optional feature must not take down FP32 and FP64.
            wantF16 = false;
            dci.pNext = nullptr;
            dci.enabledExtensionCount = 0;
            device_ = nullptr;
            r = fn_.vkCreateDevice(phys_, &dci, nullptr, &device_);
        }
        if (r != VK_SUCCESS) { device_ = nullptr; return Fail("vkCreateDevice failed (" + std::to_string(r) + ")"); }

#define X(name, ...) \
        fn_.name = reinterpret_cast<Fns::PFN_##name>(fn_.vkGetDeviceProcAddr(device_, #name)); \
        if (!fn_.name) return Fail(std::string("Vulkan device lacks ") + #name);
        VK_FNS_DEVICE(X)
#undef X
        fn_.vkGetDeviceQueue(device_, queueFamily_, 0, &queue_);
        fn_.vkGetPhysicalDeviceMemoryProperties(phys_, &memProps_);

        // Descriptor set layout: one storage buffer at binding 0.
        VkDescriptorSetLayoutBinding b = { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
        VkDescriptorSetLayoutCreateInfo dlci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &b };
        if (fn_.vkCreateDescriptorSetLayout(device_, &dlci, nullptr, &dsl_) != VK_SUCCESS) return Fail("vkCreateDescriptorSetLayout failed");
        VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 };
        VkDescriptorPoolCreateInfo dpci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &ps };
        if (fn_.vkCreateDescriptorPool(device_, &dpci, nullptr, &dpool_) != VK_SUCCESS) return Fail("vkCreateDescriptorPool failed");
        VkDescriptorSetAllocateInfo dsai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool_, 1, &dsl_ };
        if (fn_.vkAllocateDescriptorSets(device_, &dsai, &set_) != VK_SUCCESS) return Fail("vkAllocateDescriptorSets failed");

        // Build SPIR-V modules up front so their hashes are part of the pipeline cache key.
        const std::vector<uint32_t> spvF = BuildMandelSpirv(GpuPrecision::FP32, pushSizeF_);
        const std::vector<uint32_t> spvD = wantF64 ? BuildMandelSpirv(GpuPrecision::FP64, pushSizeD_) : std::vector<uint32_t>{};
        const std::vector<uint32_t> spvH = wantF16 ? BuildMandelSpirv(GpuPrecision::FP16, pushSizeH_) : std::vector<uint32_t>{};
        uint64_t spvHash = ShaderCache::Hash64(spvF.data(), spvF.size() * 4);
        if (!spvD.empty()) spvHash = ShaderCache::Hash64(spvD.data(), spvD.size() * 4, spvHash);
        if (!spvH.empty()) spvHash = ShaderCache::Hash64(spvH.data(), spvH.size() * 4, spvHash);
        char spvHex[20];
        std::snprintf(spvHex, sizeof(spvHex), "%016llx", (unsigned long long)spvHash);

        // Pipeline cache seeded from disk (keyed by device/driver/UUID + SPIR-V hashes).
        cacheKey_ = ShaderCache::MakeKey({ "vk-pipeline-cache", std::string_view(cacheId_.data(), cacheId_.size()), spvHex });
        std::vector<uint8_t> cacheBlob;
        const bool cacheHit = ShaderCache::Load("vk", cacheKey_, cacheBlob);
        VkPipelineCacheCreateInfo pcci = { (VkStructureType)17, nullptr, 0, cacheHit ? cacheBlob.size() : 0, cacheHit ? cacheBlob.data() : nullptr };
        if (fn_.vkCreatePipelineCache(device_, &pcci, nullptr, &pcache_) != VK_SUCCESS) pcache_ = 0;

        // FP32 pipeline is mandatory; FP64 and FP16 are optional.
        if (!MakePipeline(GpuPrecision::FP32, spvF, pushSizeF_, layoutF_, pipeF_)) return false;
        if (wantF64) {
            const std::string keep = error_;
            if (!MakePipeline(GpuPrecision::FP64, spvD, pushSizeD_, layoutD_, pipeD_)) {
                // Not fatal: leave FP64 unsupported.
                pipeD_ = 0;
                error_ = keep;
            }
        }
        if (wantF16) {
            const std::string keep = error_;
            if (!MakePipeline(GpuPrecision::FP16, spvH, pushSizeH_, layoutH_, pipeH_)) {
                pipeH_ = 0;
                error_ = keep;
            }
        }
        if (pcache_) {
            size_t sz = 0;
            if (fn_.vkGetPipelineCacheData(device_, pcache_, &sz, nullptr) == VK_SUCCESS && sz > 0) {
                std::vector<uint8_t> data(sz);
                if (fn_.vkGetPipelineCacheData(device_, pcache_, &sz, data.data()) == VK_SUCCESS && sz > 0) {
                    const bool changed = !cacheHit || sz != cacheBlob.size() ||
                        ShaderCache::Hash64(data.data(), sz) != ShaderCache::Hash64(cacheBlob.data(), cacheBlob.size());
                    if (changed) ShaderCache::Store("vk", cacheKey_, data.data(), sz);
                }
            }
        }

        VkCommandPoolCreateInfo cpci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, queueFamily_ };
        if (fn_.vkCreateCommandPool(device_, &cpci, nullptr, &cpool_) != VK_SUCCESS) return Fail("vkCreateCommandPool failed");
        VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cpool_, 0, 1 };
        if (fn_.vkAllocateCommandBuffers(device_, &cbai, &cb_) != VK_SUCCESS) return Fail("vkAllocateCommandBuffers failed");
        VkQueryPoolCreateInfo qpci = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 2, 0 };
        if (tsBits_ && tsBits_ <= 64 && std::isfinite(tsPeriod_) && tsPeriod_ > 0 &&
            fn_.vkCreateQueryPool(device_, &qpci, nullptr, &qp_) != VK_SUCCESS) qp_ = 0;
        VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0 };
        if (fn_.vkCreateFence(device_, &fci, nullptr, &fence_) != VK_SUCCESS) return Fail("vkCreateFence failed");
        return true;
    }

    bool MakePipeline(GpuPrecision prec, const std::vector<uint32_t>& spv, uint32_t pushSize, VkPipelineLayout& layout, VkPipeline& pipe)
    {
        const char* tag = (prec == GpuPrecision::FP64) ? "FP64" : ((prec == GpuPrecision::FP16) ? "FP16" : "FP32");
        VkShaderModuleCreateInfo smci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv.size() * 4, spv.data() };
        VkShaderModule mod = 0;
        VkResult r = fn_.vkCreateShaderModule(device_, &smci, nullptr, &mod);
        if (r != VK_SUCCESS) return Fail(std::string("vkCreateShaderModule (") + tag + ") failed (" + std::to_string(r) + ")");

        VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, pushSize };
        VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl_, 1, &pcr };
        r = fn_.vkCreatePipelineLayout(device_, &plci, nullptr, &layout);
        if (r != VK_SUCCESS) { fn_.vkDestroyShaderModule(device_, mod, nullptr); layout = 0; return Fail("vkCreatePipelineLayout failed"); }

        VkComputePipelineCreateInfo cpci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
            { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr },
            layout, 0, -1 };
        r = fn_.vkCreateComputePipelines(device_, pcache_, 1, &cpci, nullptr, &pipe);
        fn_.vkDestroyShaderModule(device_, mod, nullptr);
        if (r != VK_SUCCESS) {
            pipe = 0;
            fn_.vkDestroyPipelineLayout(device_, layout, nullptr);
            layout = 0;
            return Fail(std::string("vkCreateComputePipelines (") + tag + ") failed (" + std::to_string(r) + ")");
        }
        return true;
    }

    uint32_t FindMemType(uint32_t typeBits, uint32_t requiredFlags) const
    {
        for (uint32_t i = 0; i < memProps_.memoryTypeCount; ++i)
            if ((typeBits & (1u << i)) && (memProps_.memoryTypes[i].propertyFlags & requiredFlags) == requiredFlags)
                return i;
        return ~0u;
    }

    bool AllocBuffer(size_t bytes)
    {
        FreeBuffer();

        // 1) Device-local storage buffer for compute writes + transfer source.
        VkBufferCreateInfo dbci = {
            VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0, 0, nullptr
        };
        if (fn_.vkCreateBuffer(device_, &dbci, nullptr, &devBuf_) != VK_SUCCESS) { devBuf_ = 0; return Fail("vkCreateBuffer (device) failed"); }
        VkMemoryRequirements dreq = {};
        fn_.vkGetBufferMemoryRequirements(device_, devBuf_, &dreq);
        uint32_t dtype = FindMemType(dreq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (dtype == ~0u) dtype = FindMemType(dreq.memoryTypeBits, 0);
        if (dtype == ~0u) { FreeBuffer(); return Fail("No compatible Vulkan device memory type"); }
        VkMemoryAllocateInfo dmai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, dreq.size, dtype };
        if (fn_.vkAllocateMemory(device_, &dmai, nullptr, &devMem_) != VK_SUCCESS) { devMem_ = 0; FreeBuffer(); return Fail("vkAllocateMemory (device) failed"); }
        if (fn_.vkBindBufferMemory(device_, devBuf_, devMem_, 0) != VK_SUCCESS) { FreeBuffer(); return Fail("vkBindBufferMemory (device) failed"); }

        // 2) Host-visible cached staging buffer for fast CPU readback.
        VkBufferCreateInfo sbci = {
            VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0, 0, nullptr
        };
        if (fn_.vkCreateBuffer(device_, &sbci, nullptr, &stageBuf_) != VK_SUCCESS) { stageBuf_ = 0; FreeBuffer(); return Fail("vkCreateBuffer (staging) failed"); }
        VkMemoryRequirements sreq = {};
        fn_.vkGetBufferMemoryRequirements(device_, stageBuf_, &sreq);
        uint32_t stype = FindMemType(sreq.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (stype == ~0u)
            stype = FindMemType(sreq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (stype == ~0u)
            stype = FindMemType(sreq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (stype == ~0u)
            stype = FindMemType(sreq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        if (stype == ~0u) { FreeBuffer(); return Fail("No host-visible Vulkan staging memory type"); }
        stageCoherent_ = (memProps_.memoryTypes[stype].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
        VkMemoryAllocateInfo smai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, sreq.size, stype };
        if (fn_.vkAllocateMemory(device_, &smai, nullptr, &stageMem_) != VK_SUCCESS) { stageMem_ = 0; FreeBuffer(); return Fail("vkAllocateMemory (staging) failed"); }
        if (fn_.vkBindBufferMemory(device_, stageBuf_, stageMem_, 0) != VK_SUCCESS) { FreeBuffer(); return Fail("vkBindBufferMemory (staging) failed"); }
        if (fn_.vkMapMemory(device_, stageMem_, 0, VK_WHOLE_SIZE, 0, &mapped_) != VK_SUCCESS) { mapped_ = nullptr; FreeBuffer(); return Fail("vkMapMemory failed"); }

        VkDescriptorBufferInfo dbi = { devBuf_, 0, VK_WHOLE_SIZE };
        VkWriteDescriptorSet wds = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set_, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi, nullptr };
        fn_.vkUpdateDescriptorSets(device_, 1, &wds, 0, nullptr);
        capacity_ = bytes;
        return true;
    }

    void FreeBuffer()
    {
        if (mapped_ && fn_.vkUnmapMemory) { fn_.vkUnmapMemory(device_, stageMem_); mapped_ = nullptr; }
        if (stageBuf_ && fn_.vkDestroyBuffer) { fn_.vkDestroyBuffer(device_, stageBuf_, nullptr); stageBuf_ = 0; }
        if (stageMem_ && fn_.vkFreeMemory) { fn_.vkFreeMemory(device_, stageMem_, nullptr); stageMem_ = 0; }
        if (devBuf_ && fn_.vkDestroyBuffer) { fn_.vkDestroyBuffer(device_, devBuf_, nullptr); devBuf_ = 0; }
        if (devMem_ && fn_.vkFreeMemory) { fn_.vkFreeMemory(device_, devMem_, nullptr); devMem_ = 0; }
        stageCoherent_ = true;
        capacity_ = 0;
    }

    void Shutdown()
    {
        if (device_) {
            if (fn_.vkDeviceWaitIdle) fn_.vkDeviceWaitIdle(device_);
            FreeBuffer();
            if (fence_ && fn_.vkDestroyFence) fn_.vkDestroyFence(device_, fence_, nullptr);
            if (qp_ && fn_.vkDestroyQueryPool) fn_.vkDestroyQueryPool(device_, qp_, nullptr);
            if (cpool_ && fn_.vkDestroyCommandPool) fn_.vkDestroyCommandPool(device_, cpool_, nullptr);
            for (auto& [key, vk] : variants_) {
                if (vk.pipe && fn_.vkDestroyPipeline) fn_.vkDestroyPipeline(device_, vk.pipe, nullptr);
                if (vk.layout && fn_.vkDestroyPipelineLayout) fn_.vkDestroyPipelineLayout(device_, vk.layout, nullptr);
            }
            if (pipeF_ && fn_.vkDestroyPipeline) fn_.vkDestroyPipeline(device_, pipeF_, nullptr);
            if (pipeD_ && fn_.vkDestroyPipeline) fn_.vkDestroyPipeline(device_, pipeD_, nullptr);
            if (pipeH_ && fn_.vkDestroyPipeline) fn_.vkDestroyPipeline(device_, pipeH_, nullptr);
            if (pcache_ && fn_.vkDestroyPipelineCache) fn_.vkDestroyPipelineCache(device_, pcache_, nullptr);
            if (layoutF_ && fn_.vkDestroyPipelineLayout) fn_.vkDestroyPipelineLayout(device_, layoutF_, nullptr);
            if (layoutD_ && fn_.vkDestroyPipelineLayout) fn_.vkDestroyPipelineLayout(device_, layoutD_, nullptr);
            if (layoutH_ && fn_.vkDestroyPipelineLayout) fn_.vkDestroyPipelineLayout(device_, layoutH_, nullptr);
            if (dpool_ && fn_.vkDestroyDescriptorPool) fn_.vkDestroyDescriptorPool(device_, dpool_, nullptr);
            if (dsl_ && fn_.vkDestroyDescriptorSetLayout) fn_.vkDestroyDescriptorSetLayout(device_, dsl_, nullptr);
            if (fn_.vkDestroyDevice) fn_.vkDestroyDevice(device_, nullptr);
        }
        if (instance_ && fn_.vkDestroyInstance) fn_.vkDestroyInstance(instance_, nullptr);
        // vulkan-1.dll is left loaded on purpose: some drivers crash if the loader is unloaded.
    }

    struct Fns {
#define X(name, ...) using PFN_##name = __VA_ARGS__; PFN_##name name = nullptr;
        VK_FNS_INSTANCE(X)
        VK_FNS_DEVICE(X)
#undef X
    };

    HMODULE lib_ = nullptr;
    Fns fn_;
    bool ok_ = false, busy_ = false;
    std::string name_, error_;
    VkInstance instance_ = nullptr; VkPhysicalDevice phys_ = nullptr; VkDevice device_ = nullptr; VkQueue queue_ = nullptr;
    uint32_t queueFamily_ = 0, tsBits_ = 0;
    float tsPeriod_ = 1.0f;
    bool hostTiming_ = false;
    long long submitTicks_ = 0;
    VkPhysicalDeviceMemoryProperties memProps_ = {};
    VkDescriptorSetLayout dsl_ = 0; VkDescriptorPool dpool_ = 0; VkDescriptorSet set_ = 0;
    VkPipelineLayout layoutF_ = 0, layoutD_ = 0, layoutH_ = 0; VkPipeline pipeF_ = 0, pipeD_ = 0, pipeH_ = 0;
    VkPipelineCache pcache_ = 0; std::string cacheKey_; std::vector<char> cacheId_;
    uint32_t pushSizeF_ = 0, pushSizeD_ = 0, pushSizeH_ = 0;
    struct Variant { VkPipeline pipe = 0; VkPipelineLayout layout = 0; uint32_t pushSize = 0; bool failed = false; };
    std::map<int, Variant> variants_;   // built on first use
    VkCommandPool cpool_ = 0; VkCommandBuffer cb_ = nullptr; VkQueryPool qp_ = 0; VkFence fence_ = 0;
    VkBuffer devBuf_ = 0, stageBuf_ = 0;
    VkDeviceMemory devMem_ = 0, stageMem_ = 0;
    bool stageCoherent_ = true;
    void* mapped_ = nullptr; size_t capacity_ = 0, pixels_ = 0;
    std::vector<uint32_t> host_;
};

} // namespace

ComputeBackend* CreateVulkanBackend() { return new VulkanBackend(); }
