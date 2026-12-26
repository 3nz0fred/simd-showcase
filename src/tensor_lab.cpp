// Low-Precision Lab: warp-level tensor-core `mma.sync` in every format the GPU
// accepts (TF32..FP4) via CUDA driver API + hand-written PTX, plus Vulkan
// Cooperative Matrix (`VK_KHR_cooperative_matrix`) via dynamic `vulkan-1.dll`
// and hand-assembled SPIR-V (no CUDA toolkit, no Vulkan SDK).
// Fragment layout (lane = 4*g + t, K = instruction K, epr = elements per 32-bit reg):
//   A reg i (0..3): row g + 8*(i&1), k = epr*t + (K/2)*(i>>1) + e
//   B reg i (0..1): k = epr*t + (K/2)*i + e, col g
//   C reg i (0..3): row g + 8*(i>>1), col 2*t + (i&1)
// The verification GEMM has the host pre-pack fragments in that order.
#include "tensor_lab.h"
#include "cuda_cache.h"

#include <windows.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <string>
#include <vector>

namespace {

using CUresult = int;
using CUdevice = int;
using CUdeviceptr = unsigned long long;
struct CUctx_st; struct CUmod_st; struct CUfunc_st; struct CUstream_st; struct CUevent_st;
using CUcontext = CUctx_st*; using CUmodule = CUmod_st*; using CUfunction = CUfunc_st*;
using CUstream = CUstream_st*; using CUevent = CUevent_st*;
constexpr CUresult CUDA_SUCCESS = 0;
constexpr int CU_JIT_ERROR_LOG_BUFFER = 5, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6;

struct Api {
    CUresult (__stdcall* cuInit)(unsigned);
    CUresult (__stdcall* cuDeviceGet)(CUdevice*, int);
    CUresult (__stdcall* cuDeviceGetName)(char*, int, CUdevice);
    CUresult (__stdcall* cuDeviceGetAttribute)(int*, int, CUdevice);
    CUresult (__stdcall* cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice);
    CUresult (__stdcall* cuDevicePrimaryCtxRelease)(CUdevice);
    CUresult (__stdcall* cuCtxSetCurrent)(CUcontext);
    CUresult (__stdcall* cuModuleLoadDataEx)(CUmodule*, const void*, unsigned, int*, void**);
    CUresult (__stdcall* cuModuleUnload)(CUmodule);
    CUresult (__stdcall* cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
    CUresult (__stdcall* cuMemAlloc)(CUdeviceptr*, size_t);
    CUresult (__stdcall* cuMemFree)(CUdeviceptr);
    CUresult (__stdcall* cuMemcpyHtoD)(CUdeviceptr, const void*, size_t);
    CUresult (__stdcall* cuMemcpyDtoH)(void*, CUdeviceptr, size_t);
    CUresult (__stdcall* cuStreamCreate)(CUstream*, unsigned);
    CUresult (__stdcall* cuStreamDestroy)(CUstream);
    CUresult (__stdcall* cuStreamSynchronize)(CUstream);
    CUresult (__stdcall* cuEventCreate)(CUevent*, unsigned);
    CUresult (__stdcall* cuEventDestroy)(CUevent);
    CUresult (__stdcall* cuEventRecord)(CUevent, CUstream);
    CUresult (__stdcall* cuEventSynchronize)(CUevent);
    CUresult (__stdcall* cuEventElapsedTime)(float*, CUevent, CUevent);
    CUresult (__stdcall* cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                         unsigned, CUstream, void**, void**);
};

const std::vector<TensorFormat> kFormats = {
    { "TF32",       19, 8, 10, "Ampere+ default for FP32 matmuls: FP32 range, 10-bit mantissa; drop-in training speedup" },
    { "FP16",       16, 5, 10, "Classic mixed-precision training and inference; needs loss scaling for range" },
    { "BF16",       16, 8,  7, "FP32 range with a short mantissa; the standard LLM training format" },
    { "FP8 E4M3",    8, 4,  3, "Hopper/Ada FP8 for weights and activations in the forward pass (no infinities)" },
    { "FP8 E5M2",    8, 5,  2, "Wider-range FP8 used for gradients in the backward pass" },
    { "FP6 E3M2",    6, 3,  2, "Blackwell 6-bit: wider range, used for weights in OCP microscaling (MX) formats" },
    { "FP6 E2M3",    6, 2,  3, "Blackwell 6-bit: more mantissa, less range; near-FP8 accuracy at 25% less memory" },
    { "FP4 E2M1",    4, 2,  1, "Blackwell 4-bit: 16 values (+-0.5..6); for quantised LLM inference, normally block-scaled" },
    { "MXFP4",       4, 2,  1, "OCP microscaling FP4: 32-element blocks sharing a power-of-two (E8M0) scale" },
    { "NVFP4",       4, 2,  1, "NVIDIA FP4: 16-element blocks with an FP8 (E4M3) scale; Blackwell's flagship inference format" },
    { "VK FP16",    16, 5, 10, "Vulkan VK_KHR_cooperative_matrix FP16 subgroup matrix multiply-add" },
    { "VK BF16",    16, 8,  7, "Vulkan VK_KHR_cooperative_matrix BF16 subgroup matrix multiply-add" },
    { "VK INT8",     8, 0,  7, "Vulkan VK_KHR_cooperative_matrix INT8 subgroup matrix multiply-add (TOPS)" },
};
constexpr size_t kCudaFormatCount = 10;

enum Mode { kIeee = 0, kE4M3 = 1, kFinite = 2, kTf32 = 3 };
struct Attempt { const char* ver; const char* target; };

struct Spec {
    int K, cbits, shift, e, m, bias, mode;
    const char* op;
    bool scaled;
    int blockSize;                 // elements per scale (0 = unscaled)
    uint32_t sa, sb;              // uniform scale registers for the throughput kernel
    int bidA, tidA, bidB, tidB;    // byte-id / thread-id selectors of the block-scale mma
    std::vector<Attempt> attempts;
};

const std::vector<Attempt> kA80  = { { "7.0", "sm_80" } };
const std::vector<Attempt> kA89  = { { "8.4", "sm_89" }, { "8.7", "sm_120" } };
const std::vector<Attempt> kA120 = { { "8.7", "sm_120a" }, { "8.8", "sm_120a" }, { "9.0", "sm_120a" },
                                     { "9.1", "sm_120a" }, { "9.2", "sm_120a" }, { "8.7", "sm_100a" } };

std::vector<Spec> MakeSpecs()
{
    std::vector<Spec> s(kCudaFormatCount);
    s[0] = { 8, 32, 0, 8, 10, 127, kTf32, "m16n8k8.row.col.f32.tf32.tf32.f32", false, 0, 0, 0, 0, 0, 0, 0, kA80 };
    s[1] = { 16, 16, 0, 5, 10, 15, kIeee, "m16n8k16.row.col.f32.f16.f16.f32", false, 0, 0, 0, 0, 0, 0, 0, kA80 };
    s[2] = { 16, 16, 0, 8, 7, 127, kIeee, "m16n8k16.row.col.f32.bf16.bf16.f32", false, 0, 0, 0, 0, 0, 0, 0, kA80 };
    s[3] = { 32, 8, 0, 4, 3, 7, kE4M3, "m16n8k32.row.col.f32.e4m3.e4m3.f32", false, 0, 0, 0, 0, 0, 0, 0, kA89 };
    s[4] = { 32, 8, 0, 5, 2, 15, kIeee, "m16n8k32.row.col.f32.e5m2.e5m2.f32", false, 0, 0, 0, 0, 0, 0, 0, kA89 };
    s[5] = { 32, 8, 0, 3, 2, 3, kFinite, "m16n8k32.row.col.kind::f8f6f4.f32.e3m2.e3m2.f32", false, 0, 0, 0, 0, 0, 0, 0, kA120 };
    s[6] = { 32, 8, 0, 2, 3, 1, kFinite, "m16n8k32.row.col.kind::f8f6f4.f32.e2m3.e2m3.f32", false, 0, 0, 0, 0, 0, 0, 0, kA120 };
    s[7] = { 32, 8, 2, 2, 1, 1, kFinite, "m16n8k32.row.col.kind::f8f6f4.f32.e2m1.e2m1.f32", false, 0, 0, 0, 0, 0, 0, 0, kA120 };
    // Throughput scale registers: UE8M0 0x7F = 1.0 / UE4M3 0x38 = 1.0 in every byte, nudged per byte so
    // the scale operands are not all-identical. Selectors (byte-id, thread-id) per the layout the probe found.
    s[8] = { 64, 4, 0, 2, 1, 1, kFinite,
             "m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0",
             true, 32, 0x7E7F8080u, 0x7F80807Fu, 0, 0, 0, 0, kA120 };
    s[9] = { 64, 4, 0, 2, 1, 1, kFinite,
             "m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3",
             true, 16, 0x38393A38u, 0x3A393838u, 0, 0, 0, 0, kA120 };
    return s;
}

double Decode(uint32_t code, const Spec& sp, bool& finite)
{
    finite = true;
    if (sp.mode == kTf32) { float f; memcpy(&f, &code, 4); finite = std::isfinite(f); return f; }
    const int e = sp.e, m = sp.m;
    const uint32_t man = code & ((1u << m) - 1), ex = (code >> m) & ((1u << e) - 1), sign = (code >> (e + m)) & 1;
    if (sp.mode == kIeee && ex == (1u << e) - 1) { finite = false; return 0; }
    if (sp.mode == kE4M3 && ex == 15 && man == 7) { finite = false; return 0; }
    double v = ex == 0 ? std::ldexp((double)man, 1 - sp.bias - m) : std::ldexp(1.0 + man / (double)(1 << m), (int)ex - sp.bias);
    return sign ? -v : v;
}

std::string MakePtx(const Spec& sp, const Attempt& at)
{
    char buf[512];
    std::string p;
    p += std::string(".version ") + at.ver + "\n.target " + at.target + "\n.address_size 64\n\n";
    const std::string extra = sp.scaled ? ", %sa, {%ba, %ta}, %sb, {%bb, %tb}" : "";
    char sel[160];
    snprintf(sel, sizeof sel, "    mov.b16 %%ba, %d;\n    mov.b16 %%ta, %d;\n    mov.b16 %%bb, %d;\n    mov.b16 %%tb, %d;\n",
             sp.bidA, sp.tidA, sp.bidB, sp.tidB);
    const int cb = sp.cbits >= 32 ? 0 : sp.cbits;   // rotate amounts that keep container-aligned elements
    char rot[512];
    snprintf(rot, sizeof rot,
             "    shf.l.wrap.b32 %%a1, %%a0, %%a0, %d;\n    shf.l.wrap.b32 %%a2, %%a0, %%a0, %d;\n    shf.l.wrap.b32 %%a3, %%a0, %%a0, %d;\n"
             "    shf.l.wrap.b32 %%b1, %%b0, %%b0, %d;\n",
             cb % 32, (2 * cb) % 32, (3 * cb) % 32, cb % 32);
    p += ".visible .entry tp(.param .u64 pOut, .param .u32 pIters, .param .u32 pZero, .param .u32 pPatA,\n"
         "    .param .u32 pPatB, .param .u32 pSa, .param .u32 pSb)\n{\n"
         "    .reg .pred %p<2>;\n    .reg .b32 %r<8>;\n    .reg .b32 %a<4>;\n    .reg .b32 %b<2>;\n"
         "    .reg .b32 %sa, %sb;\n    .reg .b16 %ba, %ta, %bb, %tb;\n    .reg .f32 %f<32>;\n    .reg .f32 %s<4>;\n"
         "    .reg .b64 %rd<4>;\n"
         "    ld.param.u64 %rd0, [pOut];\n    cvta.to.global.u64 %rd0, %rd0;\n"
         "    ld.param.u32 %r0, [pIters];\n    ld.param.u32 %r1, [pZero];\n"
         "    ld.param.u32 %r2, [pPatA];\n    ld.param.u32 %r3, [pPatB];\n"
         "    ld.param.u32 %sa, [pSa];\n    ld.param.u32 %sb, [pSb];\n"
         + std::string(sel) +
         "    mov.u32 %r4, %tid.x;\n    and.b32 %r4, %r4, %r1;\n"
         "    or.b32 %a0, %r2, %r4;\n    or.b32 %b0, %r3, %r4;\n" + rot;
    for (int i = 0; i < 32; i++) { snprintf(buf, sizeof buf, "    mov.f32 %%f%d, 0f00000000;\n", i); p += buf; }
    p += "$L:\n";
    for (int j = 0; j < 8; j++) {
        snprintf(buf, sizeof buf, "    mma.sync.aligned.%s {%%f%d,%%f%d,%%f%d,%%f%d}, {%%a0,%%a1,%%a2,%%a3}, {%%b0,%%b1}, {%%f%d,%%f%d,%%f%d,%%f%d}%s;\n",
                 sp.op, 4*j, 4*j+1, 4*j+2, 4*j+3, 4*j, 4*j+1, 4*j+2, 4*j+3, extra.c_str());
        p += buf;
    }
    p += "    sub.u32 %r0, %r0, 1;\n    setp.ne.u32 %p0, %r0, 0;\n    @%p0 bra $L;\n"
         "    mov.f32 %s0, 0f00000000;\n";
    for (int i = 0; i < 32; i++) { snprintf(buf, sizeof buf, "    add.f32 %%s0, %%s0, %%f%d;\n", i); p += buf; }
    p += "    mov.u32 %r5, %ctaid.x;\n    mov.u32 %r6, %ntid.x;\n    mov.u32 %r7, %tid.x;\n"
         "    mad.lo.u32 %r5, %r5, %r6, %r7;\n    mul.wide.u32 %rd1, %r5, 4;\n    add.s64 %rd1, %rd0, %rd1;\n"
         "    st.global.f32 [%rd1], %s0;\n    ret;\n}\n\n";

    p += ".visible .entry gemm(.param .u64 pA, .param .u64 pB, .param .u64 pC, .param .u32 pKs,\n"
         "    .param .u64 pSaP, .param .u64 pSbP)\n{\n"
         "    .reg .pred %p<2>;\n    .reg .b32 %r<8>;\n    .reg .b32 %a<4>;\n    .reg .b32 %b<2>;\n"
         "    .reg .b32 %sa, %sb;\n    .reg .b16 %ba, %ta, %bb, %tb;\n    .reg .f32 %c<4>;\n    .reg .b64 %rd<10>;\n"
         "    ld.param.u64 %rd0, [pA];\n    cvta.to.global.u64 %rd0, %rd0;\n"
         "    ld.param.u64 %rd1, [pB];\n    cvta.to.global.u64 %rd1, %rd1;\n"
         "    ld.param.u64 %rd2, [pC];\n    cvta.to.global.u64 %rd2, %rd2;\n"
         "    ld.param.u64 %rd4, [pSaP];\n    cvta.to.global.u64 %rd4, %rd4;\n"
         "    ld.param.u64 %rd5, [pSbP];\n    cvta.to.global.u64 %rd5, %rd5;\n"
         "    ld.param.u32 %r3, [pKs];\n"
         + std::string(sel) +
         "    mov.u32 %r0, %tid.x;\n    mov.u32 %r1, %ctaid.x;\n    mov.u32 %r2, %ctaid.y;\n"
         "    mul.lo.u32 %r4, %r2, %r3;\n    mul.wide.u32 %rd3, %r4, 512;\n    add.s64 %rd0, %rd0, %rd3;\n"
         "    mul.wide.u32 %rd3, %r4, 128;\n    add.s64 %rd4, %rd4, %rd3;\n"
         "    mul.wide.u32 %rd3, %r0, 16;\n    add.s64 %rd0, %rd0, %rd3;\n"
         "    mul.wide.u32 %rd3, %r0, 4;\n    add.s64 %rd4, %rd4, %rd3;\n    add.s64 %rd5, %rd5, %rd3;\n"
         "    mul.lo.u32 %r4, %r1, %r3;\n    mul.wide.u32 %rd3, %r4, 256;\n    add.s64 %rd1, %rd1, %rd3;\n"
         "    mul.wide.u32 %rd3, %r4, 128;\n    add.s64 %rd5, %rd5, %rd3;\n"
         "    mul.wide.u32 %rd3, %r0, 8;\n    add.s64 %rd1, %rd1, %rd3;\n"
         "    mov.f32 %c0, 0f00000000;\n    mov.f32 %c1, 0f00000000;\n    mov.f32 %c2, 0f00000000;\n    mov.f32 %c3, 0f00000000;\n"
         "$G:\n"
         "    ld.global.v4.u32 {%a0,%a1,%a2,%a3}, [%rd0];\n    ld.global.v2.u32 {%b0,%b1}, [%rd1];\n";
    if (sp.scaled) p += "    ld.global.u32 %sa, [%rd4];\n    ld.global.u32 %sb, [%rd5];\n";
    snprintf(buf, sizeof buf, "    mma.sync.aligned.%s {%%c0,%%c1,%%c2,%%c3}, {%%a0,%%a1,%%a2,%%a3}, {%%b0,%%b1}, {%%c0,%%c1,%%c2,%%c3}%s;\n",
             sp.op, extra.c_str());
    p += buf;
    p += "    add.s64 %rd0, %rd0, 512;\n    add.s64 %rd1, %rd1, 256;\n    add.s64 %rd4, %rd4, 128;\n    add.s64 %rd5, %rd5, 128;\n"
         "    sub.u32 %r3, %r3, 1;\n    setp.ne.u32 %p0, %r3, 0;\n    @%p0 bra $G;\n"
         "    mov.u32 %r5, %nctaid.x;\n    mad.lo.u32 %r4, %r2, %r5, %r1;\n    mul.wide.u32 %rd3, %r4, 512;\n    add.s64 %rd2, %rd2, %rd3;\n"
         "    mul.wide.u32 %rd3, %r0, 16;\n    add.s64 %rd2, %rd2, %rd3;\n"
         "    st.global.v4.f32 [%rd2], {%c0,%c1,%c2,%c3};\n    ret;\n}\n";
    return p;
}

struct Lab {
    HMODULE lib = nullptr;
    Api api = {};
    CudaModuleCache cache;
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    CUstream stream = nullptr;
    int smCount = 0;
    std::string error;

    template <class F> bool Load(F& fn, const char* name)
    {
        fn = reinterpret_cast<F>(GetProcAddress(lib, name));
        if (!fn) error = std::string("nvcuda.dll lacks ") + name;
        return fn != nullptr;
    }

    bool Init()
    {
        lib = LoadNvCudaOnce();
        if (!lib) { error = "No NVIDIA driver (nvcuda.dll not found)"; return false; }
        if (!(Load(api.cuInit, "cuInit") && Load(api.cuDeviceGet, "cuDeviceGet") &&
              Load(api.cuDeviceGetName, "cuDeviceGetName") && Load(api.cuDeviceGetAttribute, "cuDeviceGetAttribute") &&
              Load(api.cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain") &&
              Load(api.cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2") &&
              Load(api.cuCtxSetCurrent, "cuCtxSetCurrent") &&
              Load(api.cuModuleLoadDataEx, "cuModuleLoadDataEx") && Load(api.cuModuleUnload, "cuModuleUnload") &&
              Load(api.cuModuleGetFunction, "cuModuleGetFunction") &&
              Load(api.cuMemAlloc, "cuMemAlloc_v2") && Load(api.cuMemFree, "cuMemFree_v2") &&
              Load(api.cuMemcpyHtoD, "cuMemcpyHtoD_v2") && Load(api.cuMemcpyDtoH, "cuMemcpyDtoH_v2") &&
              Load(api.cuStreamCreate, "cuStreamCreate") && Load(api.cuStreamDestroy, "cuStreamDestroy_v2") &&
              Load(api.cuStreamSynchronize, "cuStreamSynchronize") &&
              Load(api.cuEventCreate, "cuEventCreate") && Load(api.cuEventDestroy, "cuEventDestroy_v2") &&
              Load(api.cuEventRecord, "cuEventRecord") && Load(api.cuEventSynchronize, "cuEventSynchronize") &&
              Load(api.cuEventElapsedTime, "cuEventElapsedTime") && Load(api.cuLaunchKernel, "cuLaunchKernel")))
            return false;
        if (api.cuInit(0) != CUDA_SUCCESS) { error = "cuInit failed (no usable NVIDIA GPU)"; return false; }
        if (api.cuDeviceGet(&dev, 0) != CUDA_SUCCESS) { error = "No CUDA device"; return false; }
        api.cuDeviceGetAttribute(&smCount, 16, dev);
        if (api.cuDevicePrimaryCtxRetain(&ctx, dev) != CUDA_SUCCESS) { error = "No CUDA context"; ctx = nullptr; return false; }
        api.cuCtxSetCurrent(ctx);
        if (api.cuStreamCreate(&stream, 1 /*CU_STREAM_NON_BLOCKING*/) != CUDA_SUCCESS || !stream) {
            error = "cuStreamCreate failed";
            stream = nullptr;
            return false;
        }
        char devName[128] = {};
        api.cuDeviceGetName(devName, sizeof(devName) - 1, dev);
        cache.Init(lib, dev, devName);
        return true;
    }

    ~Lab()
    {
        if (ctx) {
            if (api.cuCtxSetCurrent) api.cuCtxSetCurrent(ctx);
            if (stream) {
                if (api.cuStreamSynchronize) api.cuStreamSynchronize(stream);
                if (api.cuStreamDestroy) api.cuStreamDestroy(stream);
            }
            if (api.cuCtxSetCurrent) api.cuCtxSetCurrent(nullptr);
            if (api.cuDevicePrimaryCtxRelease) api.cuDevicePrimaryCtxRelease(dev);
        }
    }

    bool LoadModule(const Spec& sp, CUmodule& mod, std::string& note, std::string& used)
    {
        std::string lastLog;
        for (const Attempt& at : sp.attempts) {
            const std::string ptx = MakePtx(sp, at);
            char log[4096] = {};
            mod = nullptr;
            const CUresult r = cache.Load(ptx, (void**)&mod, log, sizeof(log));
            if (r == CUDA_SUCCESS) { used = std::string("PTX ") + at.ver + " " + at.target; return true; }
            std::string l = log;
            while (!l.empty() && (l.back() == '\n' || l.back() == '\r')) l.pop_back();
            const size_t nl = l.find('\n');
            if (nl != std::string::npos) l.resize(nl);
            lastLog = std::string("[") + at.ver + "/" + at.target + " err " + std::to_string(r) + "] " + l;
        }
        note = "driver rejected PTX: " + lastLog;
        return false;
    }
};

uint32_t Lcg(uint32_t& s) { s = s * 1664525u + 1013904223u; return s >> 8; }

struct CodePool {
    std::vector<uint32_t> normals, smalls;
    uint32_t one = 0;
    void Build(const Spec& sp)
    {
        if (sp.mode == kTf32) return;
        const int bits = sp.e + sp.m + 1;
        for (uint32_t c = 0; c < (1u << bits); c++) {
            bool fin; const double v = Decode(c, sp, fin);
            if (!fin) continue;
            if (v == 1.0) one = c;
            const double a = std::fabs(v);
            if (a > 16.0) continue;
            if (a >= 1.0 / 64 || a == 0) normals.push_back(c); else smalls.push_back(c);
        }
    }
    uint32_t Pick(uint32_t& rng, const Spec& sp)
    {
        if (sp.mode == kTf32) {
            float f = (float)((int)(Lcg(rng) % 8001) - 4000) / 1000.0f;
            uint32_t u; memcpy(&u, &f, 4);
            u += 0x0FFFu + ((u >> 13) & 1);
            return u & ~0x1FFFu;
        }
        if (!smalls.empty() && Lcg(rng) % 10 == 0) return smalls[Lcg(rng) % smalls.size()];
        return normals[Lcg(rng) % normals.size()];
    }
};

uint32_t Replicate(uint32_t code, int cbits)
{
    if (cbits >= 32) return code;
    uint32_t r = 0;
    for (int i = 0; i < 32; i += cbits) r |= (code & ((1u << cbits) - 1)) << i;
    return r;
}

struct Dev {
    Api& api; CUdeviceptr p = 0;
    explicit Dev(Api& a) : api(a) {}
    ~Dev() { if (p) api.cuMemFree(p); }
    bool Alloc(size_t n) { return api.cuMemAlloc(&p, n) == CUDA_SUCCESS; }
};

// Block-scale helpers. MXFP4 scales are UE8M0 (2^(code-127)); NVFP4 scales are UE4M3 (bias 7, 3 mantissa bits).
double ScaleValue(uint32_t code, bool ue8m0)
{
    if (ue8m0) return std::ldexp(1.0, (int)code - 127);
    const int ex = (code >> 3) & 15, man = code & 7;
    return ex == 0 ? std::ldexp(man / 8.0, 1 - 7) : std::ldexp(1.0 + man / 8.0, ex - 7);
}

// A distinct, deliberately varied scale per (row-or-column, K-block):
// UE8M0 2^-3..2^3, UE4M3 about 0.25..4.
uint32_t PickScale(uint32_t& rng, bool ue8m0)
{
    if (ue8m0) return 127u + (Lcg(rng) % 7u) - 3u;
    return ((5u + Lcg(rng) % 5u) << 3) | (Lcg(rng) % 8u);
}

// Builds one lane's 32-bit scale register for an mma step. `codes` is [rows][nb] (A: 16-row tile rows, B: columns).
// Layout (found by probing which lane/byte moves which output row/column, selectors byte-id 0, thread-id 0):
//   A: lane 4g+0 supplies row g, lane 4g+1 supplies row g+8 (other lanes ignored; filled like their pair)
//   B: lane 4n+0 supplies column n (the other lanes of the quad are ignored; filled identically)
//   byte j of the register is the scale of K-block (step * blocks-per-step + j).
uint32_t ScaleReg(const std::vector<uint32_t>& codes, int nb, int tile, int rowsPerTile, bool isA, int step, int bps, int lane)
{
    const int g = lane >> 2, t = lane & 3;
    uint32_t r = 0;
    const int row = tile * rowsPerTile + g + (isA ? 8 * (t & 1) : 0);
    for (int j = 0; j < bps; j++) r |= codes[(size_t)row * nb + step * bps + j] << (8 * j);
    return r;
}

// 32-bit word of random element codes for the throughput kernel operands.
uint32_t RandomWord(CodePool& pool, uint32_t& rng, const Spec& sp)
{
    const int epr = 32 / sp.cbits;
    const uint32_t cmask = sp.cbits >= 32 ? 0xFFFFFFFFu : ((1u << sp.cbits) - 1);
    uint32_t r = 0;
    for (int e = 0; e < epr; e++) r |= ((pool.Pick(rng, sp) << sp.shift) & cmask) << (e * sp.cbits);
    return r;
}

void RunFormat(Lab& lab, size_t idx, const Spec& sp, TensorResult& res, const std::atomic<bool>* cancel)
{
    Api& api = lab.api;
    auto cancelled = [&] { return cancel && cancel->load(std::memory_order_relaxed); };
    if (cancelled()) { res.note = "cancelled"; return; }
    CUmodule mod = nullptr;
    std::string used;
    if (!lab.LoadModule(sp, mod, res.note, used)) return;
    CUfunction fTp = nullptr, fGemm = nullptr;
    if (api.cuModuleGetFunction(&fTp, mod, "tp") != CUDA_SUCCESS || api.cuModuleGetFunction(&fGemm, mod, "gemm") != CUDA_SUCCESS) {
        res.note = "kernel entry points missing"; api.cuModuleUnload(mod); return;
    }
    res.supported = true;
    res.note = used;
    if (cancelled()) { res.note += "; cancelled"; api.cuModuleUnload(mod); return; }

    CodePool pool; pool.Build(sp);
    if (sp.mode == kTf32) pool.one = 0x3F800000u;

    {
        const int M = 64, N = 64, K = 128, ks = K / sp.K, epr = 32 / sp.cbits;
        const uint32_t cmask = sp.cbits >= 32 ? 0xFFFFFFFFu : ((1u << sp.cbits) - 1);
        std::vector<uint32_t> A((size_t)M * K), B((size_t)K * N);
        uint32_t rng = 12345u + (uint32_t)idx * 977u;
        for (auto& c : A) c = pool.Pick(rng, sp);
        for (auto& c : B) c = pool.Pick(rng, sp);
        // Block scales: one per (row of A, K-block) and per (column of B, K-block).
        const int bs = sp.blockSize, nb = bs ? K / bs : 0, bps = bs ? sp.K / bs : 0;
        const bool ue8m0 = bs == 32;
        std::vector<uint32_t> scaleCodeA((size_t)M * std::max(nb, 1)), scaleCodeB((size_t)N * std::max(nb, 1));
        if (sp.scaled) {
            for (auto& c : scaleCodeA) c = PickScale(rng, ue8m0);
            for (auto& c : scaleCodeB) c = PickScale(rng, ue8m0);
        }
        auto pack = [&](auto&& code) {
            uint32_t r = 0;
            for (int e = 0; e < epr; e++) r |= ((code(e) << sp.shift) & cmask) << (e * sp.cbits);
            return r;
        };
        std::vector<uint32_t> Af((size_t)(M / 16) * ks * 32 * 4), Bf((size_t)(N / 8) * ks * 32 * 2);
        std::vector<uint32_t> SAf((size_t)(M / 16) * ks * 32, 0), SBf((size_t)(N / 8) * ks * 32, 0);
        for (int mt = 0; mt < M / 16; mt++) for (int s = 0; s < ks; s++) for (int lane = 0; lane < 32; lane++) {
            const int g = lane >> 2, t = lane & 3;
            for (int i = 0; i < 4; i++) {
                const int row = mt * 16 + g + 8 * (i & 1);
                const int kb = s * sp.K + epr * t + (sp.K / 2) * (i >> 1);
                Af[(((size_t)mt * ks + s) * 32 + lane) * 4 + i] = pack([&](int e) { return A[(size_t)row * K + kb + e]; });
            }
            if (sp.scaled) SAf[((size_t)mt * ks + s) * 32 + lane] = ScaleReg(scaleCodeA, nb, mt, 16, true, s, bps, lane);
        }
        for (int nt = 0; nt < N / 8; nt++) for (int s = 0; s < ks; s++) for (int lane = 0; lane < 32; lane++) {
            const int g = lane >> 2, t = lane & 3;
            for (int i = 0; i < 2; i++) {
                const int kb = s * sp.K + epr * t + (sp.K / 2) * i, col = nt * 8 + g;
                Bf[(((size_t)nt * ks + s) * 32 + lane) * 2 + i] = pack([&](int e) { return B[(size_t)(kb + e) * N + col]; });
            }
            if (sp.scaled) SBf[((size_t)nt * ks + s) * 32 + lane] = ScaleReg(scaleCodeB, nb, nt, 8, false, s, bps, lane);
        }
        std::vector<float> Cf((size_t)(M / 16) * (N / 8) * 32 * 4, -1.0f);
        Dev dA(api), dB(api), dC(api), dSa(api), dSb(api);
        const bool allocOk = dA.Alloc(Af.size() * 4) && dB.Alloc(Bf.size() * 4) && dC.Alloc(Cf.size() * 4) &&
                             (!sp.scaled || (dSa.Alloc(SAf.size() * 4) && dSb.Alloc(SBf.size() * 4)));
        if (!allocOk) {
            res.note += "; verify: alloc failed"; api.cuModuleUnload(mod); return;
        }
        bool copyOk = api.cuMemcpyHtoD(dA.p, Af.data(), Af.size() * 4) == CUDA_SUCCESS &&
                      api.cuMemcpyHtoD(dB.p, Bf.data(), Bf.size() * 4) == CUDA_SUCCESS;
        if (copyOk && sp.scaled) {
            copyOk = api.cuMemcpyHtoD(dSa.p, SAf.data(), SAf.size() * 4) == CUDA_SUCCESS &&
                     api.cuMemcpyHtoD(dSb.p, SBf.data(), SBf.size() * 4) == CUDA_SUCCESS;
        }
        if (!copyOk) {
            res.note += "; verify: upload failed"; api.cuModuleUnload(mod); return;
        }
        unsigned uks = ks;
        void* args[] = { &dA.p, &dB.p, &dC.p, &uks, &dSa.p, &dSb.p };
        const CUresult lr = api.cuLaunchKernel(fGemm, N / 8, M / 16, 1, 32, 1, 1, 0, lab.stream, args, nullptr);
        const CUresult sr = api.cuStreamSynchronize(lab.stream);
        if (lr != CUDA_SUCCESS || sr != CUDA_SUCCESS) {
            res.note += "; verify launch failed (" + std::to_string(lr) + "/" + std::to_string(sr) + ")";
            api.cuModuleUnload(mod); return;
        }
        if (api.cuMemcpyDtoH(Cf.data(), dC.p, Cf.size() * 4) != CUDA_SUCCESS) {
            res.note += "; verify readback failed"; api.cuModuleUnload(mod); return;
        }
        double maxErr = 0;
        for (int mt = 0; mt < M / 16; mt++) for (int nt = 0; nt < N / 8; nt++) for (int lane = 0; lane < 32; lane++) {
            const int g = lane >> 2, t = lane & 3;
            for (int i = 0; i < 4; i++) {
                const int row = mt * 16 + g + 8 * (i >> 1), col = nt * 8 + 2 * t + (i & 1);
                double ref = 0, mag = 0;
                for (int k = 0; k < K; k++) {
                    bool f; double a = Decode(A[(size_t)row * K + k], sp, f), b = Decode(B[(size_t)k * N + col], sp, f);
                    if (sp.scaled)
                        a *= ScaleValue(scaleCodeA[(size_t)row * nb + k / bs], ue8m0), b *= ScaleValue(scaleCodeB[(size_t)col * nb + k / bs], ue8m0);
                    ref += a * b; mag += std::fabs(a * b);
                }
                const double got = Cf[((size_t)(mt * (N / 8) + nt) * 32 + lane) * 4 + i];
                const double err = std::fabs(got - ref) / std::max(mag, 1e-30);
                if (std::isnan(err)) maxErr = 1e9; else maxErr = std::max(maxErr, err);
            }
        }
        res.maxRelErr = maxErr;
        // Per-format tolerance: TF32/FP16/BF16 accumulate in full FP32 (1e-5). The FP8/FP6/FP4 and block-scaled
        // paths may accumulate with fewer bits on some GPUs (Ada/Hopper), so allow 1e-3 - still far below a
        // single wrong term, which moves a 128-term sum by roughly 1/128 of sum|a*b| (~8e-3).
        const double tol = idx <= 2 ? 1e-5 : 1e-3;
        res.verified = maxErr <= tol;
        if (!res.verified) res.note += "; MISMATCH vs CPU reference";
    }
    if (cancelled()) { res.note += "; cancelled"; api.cuModuleUnload(mod); return; }

    {
        const unsigned blocks = (unsigned)std::max(lab.smCount, 1) * 2, threads = 512;
        Dev dOut(api);
        CUevent e0 = nullptr, e1 = nullptr;
        if (!dOut.Alloc((size_t)blocks * threads * 4) || api.cuEventCreate(&e0, 0) != CUDA_SUCCESS ||
            api.cuEventCreate(&e1, 0) != CUDA_SUCCESS) {
            if (e0) api.cuEventDestroy(e0);
            if (e1) api.cuEventDestroy(e1);
            res.note += "; throughput setup failed (allocation or event creation)";
            api.cuModuleUnload(mod);
            return;
        }
        // Random (non-trivial) operand bit patterns: an all-ones pattern would understate switching power.
        uint32_t prng = 0xC0FFEEu + (uint32_t)idx * 31u;
        unsigned zero = 0, patA = RandomWord(pool, prng, sp), patB = RandomWord(pool, prng, sp), usa = sp.sa, usb = sp.sb;
        double best = 1e30;
        const unsigned kIters = 16384;
        for (int rep = 0; rep < 3 && !cancelled(); rep++) {
            unsigned iters = rep == 0 ? 64 : kIters;
            void* args[] = { &dOut.p, &iters, &zero, &patA, &patB, &usa, &usb };
            api.cuEventRecord(e0, lab.stream);
            const CUresult lr = api.cuLaunchKernel(fTp, blocks, 1, 1, threads, 1, 1, 0, lab.stream, args, nullptr);
            api.cuEventRecord(e1, lab.stream);
            if (lr != CUDA_SUCCESS || api.cuEventSynchronize(e1) != CUDA_SUCCESS) { res.note += "; throughput launch failed"; break; }
            float ms = 0;
            if (api.cuEventElapsedTime(&ms, e0, e1) == CUDA_SUCCESS && ms > 0.0f && rep > 0)
                best = std::min(best, (double)ms);
        }
        if (cancelled()) res.note += "; cancelled";
        if (best < 1e29 && best > 0.0) {
            const double warps = (double)blocks * (threads / 32), mmas = warps * kIters * 8;
            res.tflops = 2.0 * 16 * 8 * sp.K * mmas / (best * 1e-3) / 1e12;
        }
        api.cuEventDestroy(e0); api.cuEventDestroy(e1);
    }
    api.cuModuleUnload(mod);
}

// ---------------------------------------------------------------------------------------------
// Vulkan Cooperative Matrix (VK_KHR_cooperative_matrix) benchmark & verification
// ---------------------------------------------------------------------------------------------
namespace vk_coop {

#define VKAPI __stdcall
using VkResult = int32_t;
using VkBool32 = uint32_t;
using VkFlags = uint32_t;
using VkDeviceSize = uint64_t;
using VkInstance = void*;
using VkPhysicalDevice = void*;
using VkDevice = void*;
using VkQueue = void*;
using VkCommandBuffer = void*;
using VkBuffer = uint64_t;
using VkDeviceMemory = uint64_t;
using VkShaderModule = uint64_t;
using VkDescriptorSetLayout = uint64_t;
using VkPipelineLayout = uint64_t;
using VkPipeline = uint64_t;
using VkDescriptorPool = uint64_t;
using VkDescriptorSet = uint64_t;
using VkCommandPool = uint64_t;
using VkFence = uint64_t;
using VkQueryPool = uint64_t;
using VkPipelineCache = uint64_t;
using VkSemaphore = uint64_t;
using PFN_vkVoidFunction = void (VKAPI*)();

constexpr VkResult VK_SUCCESS = 0;
constexpr uint32_t VK_QUEUE_COMPUTE_BIT = 2;
constexpr uint32_t VK_QUEUE_FAMILY_IGNORED = ~0u;
constexpr uint32_t VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2;
constexpr uint32_t VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 1;
constexpr uint32_t VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 2;
constexpr uint32_t VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 4;
constexpr uint32_t VK_BUFFER_USAGE_TRANSFER_SRC_BIT = 0x1;
constexpr uint32_t VK_BUFFER_USAGE_TRANSFER_DST_BIT = 0x2;
constexpr uint32_t VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x20;
constexpr uint32_t VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7;
constexpr uint32_t VK_SHADER_STAGE_COMPUTE_BIT = 0x20;
constexpr uint32_t VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT = 1;
constexpr uint32_t VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x800;
constexpr uint32_t VK_PIPELINE_STAGE_TRANSFER_BIT = 0x1000;
constexpr uint32_t VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT = 0x2000;
constexpr uint32_t VK_PIPELINE_STAGE_HOST_BIT = 0x4000;
constexpr uint32_t VK_ACCESS_SHADER_READ_BIT = 0x20;
constexpr uint32_t VK_ACCESS_SHADER_WRITE_BIT = 0x40;
constexpr uint32_t VK_ACCESS_TRANSFER_READ_BIT = 0x800;
constexpr uint32_t VK_ACCESS_TRANSFER_WRITE_BIT = 0x1000;
constexpr uint32_t VK_ACCESS_HOST_READ_BIT = 0x2000;
constexpr uint32_t VK_QUERY_TYPE_TIMESTAMP = 2;
constexpr uint32_t VK_QUERY_RESULT_64_BIT = 1;
constexpr uint32_t VK_QUERY_RESULT_WAIT_BIT = 2;
constexpr uint32_t VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 2;
constexpr uint32_t VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 1;
constexpr uint32_t VK_PIPELINE_BIND_POINT_COMPUTE = 1;
constexpr uint64_t VK_WHOLE_SIZE = ~0ull;

enum VkStructureType : int32_t {
    VK_STRUCTURE_TYPE_APPLICATION_INFO = 0,
    VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1,
    VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2,
    VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3,
    VK_STRUCTURE_TYPE_SUBMIT_INFO = 4,
    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5,
    VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE = 6,
    VK_STRUCTURE_TYPE_FENCE_CREATE_INFO = 8,
    VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO = 11,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12,
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29,
    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32,
    VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35,
    VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42,
    VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER = 44,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 = 1000059000,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 = 1000059001,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES = 1000082000,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES = 1000083000,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES = 1000094000,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR = 1000141000,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES = 1000177000,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES = 1000211000,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR = 1000506000,
    VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR = 1000506001,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR = 1000506002,
};

enum VkComponentTypeKHR : int32_t {
    VK_COMPONENT_TYPE_FLOAT16_KHR = 0,
    VK_COMPONENT_TYPE_FLOAT32_KHR = 1,
    VK_COMPONENT_TYPE_SINT8_KHR = 3,
    VK_COMPONENT_TYPE_SINT32_KHR = 5,
    VK_COMPONENT_TYPE_BFLOAT16_KHR = 1000141000,
};
constexpr int32_t VK_SCOPE_SUBGROUP_KHR = 3;

struct VkApplicationInfo {
    VkStructureType sType; const void* pNext; const char* pApplicationName; uint32_t applicationVersion;
    const char* pEngineName; uint32_t engineVersion; uint32_t apiVersion;
};
struct VkInstanceCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags; const VkApplicationInfo* pApplicationInfo;
    uint32_t enabledLayerCount; const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount; const char* const* ppEnabledExtensionNames;
};
struct VkExtensionProperties { char extensionName[256]; uint32_t specVersion; };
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
struct VkPhysicalDeviceFeatures { VkBool32 f[55]; };
struct VkPhysicalDeviceFeatures2 { VkStructureType sType; void* pNext; VkPhysicalDeviceFeatures features; };
struct VkPhysicalDeviceProperties2 { VkStructureType sType; void* pNext; uint8_t properties[1024]; };
struct VkPhysicalDeviceSubgroupProperties {
    VkStructureType sType; void* pNext; uint32_t subgroupSize; VkFlags supportedStages;
    VkFlags supportedOperations; VkBool32 quadOperationsInAllStages;
};
struct VkPhysicalDeviceCooperativeMatrixPropertiesKHR {
    VkStructureType sType; void* pNext; VkFlags cooperativeMatrixSupportedStages;
};
struct VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
    VkStructureType sType; void* pNext; VkBool32 cooperativeMatrix; VkBool32 cooperativeMatrixRobustBufferAccess;
};
struct VkPhysicalDeviceVulkanMemoryModelFeatures {
    VkStructureType sType; void* pNext; VkBool32 vulkanMemoryModel;
    VkBool32 vulkanMemoryModelDeviceScope; VkBool32 vulkanMemoryModelAvailabilityVisibilityChains;
};
struct VkPhysicalDeviceShaderFloat16Int8Features {
    VkStructureType sType; void* pNext; VkBool32 shaderFloat16; VkBool32 shaderInt8;
};
struct VkPhysicalDevice16BitStorageFeatures {
    VkStructureType sType; void* pNext; VkBool32 storageBuffer16BitAccess;
    VkBool32 uniformAndStorageBuffer16BitAccess; VkBool32 storagePushConstant16; VkBool32 storageInputOutput16;
};
struct VkPhysicalDevice8BitStorageFeatures {
    VkStructureType sType; void* pNext; VkBool32 storageBuffer8BitAccess;
    VkBool32 uniformAndStorageBuffer8BitAccess; VkBool32 storagePushConstant8;
};
struct VkPhysicalDeviceShaderBfloat16FeaturesKHR {
    VkStructureType sType; void* pNext; VkBool32 shaderBFloat16Type;
    VkBool32 shaderBFloat16DotProduct; VkBool32 shaderBFloat16CooperativeMatrix;
};
struct VkCooperativeMatrixPropertiesKHR {
    VkStructureType sType; void* pNext;
    uint32_t MSize, NSize, KSize;
    int32_t AType, BType, CType, ResultType;
    VkBool32 saturatingAccumulation;
    int32_t scope;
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
struct VkPipelineLayoutCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags; uint32_t setLayoutCount; const VkDescriptorSetLayout* pSetLayouts;
    uint32_t pushConstantRangeCount; const void* pPushConstantRanges;
};
struct VkPipelineShaderStageCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags; VkFlags stage; VkShaderModule module; const char* pName;
    const void* pSpecializationInfo;
};
struct VkComputePipelineCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags; VkPipelineShaderStageCreateInfo stage; VkPipelineLayout layout;
    VkPipeline basePipelineHandle; int32_t basePipelineIndex;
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

constexpr size_t kPropsDeviceType = 16, kPropsDeviceName = 20, kPropsTimestampPeriod = 296 + 424;

#define VK_COOP_FNS_INST(X) \
    X(vkDestroyInstance, void (VKAPI*)(VkInstance, const void*)) \
    X(vkEnumeratePhysicalDevices, VkResult (VKAPI*)(VkInstance, uint32_t*, VkPhysicalDevice*)) \
    X(vkEnumerateDeviceExtensionProperties, VkResult (VKAPI*)(VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*)) \
    X(vkGetPhysicalDeviceProperties, void (VKAPI*)(VkPhysicalDevice, void*)) \
    X(vkGetPhysicalDeviceProperties2, void (VKAPI*)(VkPhysicalDevice, VkPhysicalDeviceProperties2*)) \
    X(vkGetPhysicalDeviceFeatures2, void (VKAPI*)(VkPhysicalDevice, VkPhysicalDeviceFeatures2*)) \
    X(vkGetPhysicalDeviceQueueFamilyProperties, void (VKAPI*)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*)) \
    X(vkGetPhysicalDeviceMemoryProperties, void (VKAPI*)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*)) \
    X(vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR, VkResult (VKAPI*)(VkPhysicalDevice, uint32_t*, VkCooperativeMatrixPropertiesKHR*)) \
    X(vkCreateDevice, VkResult (VKAPI*)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*)) \
    X(vkGetDeviceProcAddr, PFN_vkVoidFunction (VKAPI*)(VkDevice, const char*))

#define VK_COOP_FNS_DEV(X) \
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
    X(vkFlushMappedMemoryRanges, VkResult (VKAPI*)(VkDevice, uint32_t, const VkMappedMemoryRange*)) \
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
    X(vkWaitForFences, VkResult (VKAPI*)(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t)) \
    X(vkResetFences, VkResult (VKAPI*)(VkDevice, uint32_t, const VkFence*)) \
    X(vkQueueSubmit, VkResult (VKAPI*)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence))

// ---------------------------------------------------------------------------------------------
// Minimal SPIR-V 1.5/1.6 assembler for Cooperative Matrix compute shaders
// ---------------------------------------------------------------------------------------------
using Id = uint32_t;

class Spv {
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
    static void OpStr(std::vector<uint32_t>& s, uint32_t op, std::initializer_list<uint32_t> pre, const char* str,
                      std::initializer_list<uint32_t> post)
    {
        const size_t n = std::strlen(str) + 1;
        std::vector<uint32_t> lit((n + 3) / 4, 0);
        std::memcpy(lit.data(), str, n);
        s.push_back(((uint32_t)(pre.size() + lit.size() + post.size() + 1) << 16) | op);
        s.insert(s.end(), pre.begin(), pre.end());
        s.insert(s.end(), lit.begin(), lit.end());
        s.insert(s.end(), post.begin(), post.end());
    }

    std::vector<uint32_t> caps, exts, mem, entry, exec, deco, types, code;

    std::vector<uint32_t> Finish(uint32_t spvVer) const
    {
        std::vector<uint32_t> m = { 0x07230203u, spvVer, 0u, bound_ + 1, 0u };
        for (auto* v : { &caps, &exts, &mem, &entry, &exec, &deco, &types, &code })
            m.insert(m.end(), v->begin(), v->end());
        return m;
    }
private:
    Id bound_ = 0;
};

enum : uint32_t {
    opExtension = 10, opMemoryModel = 14, opEntryPoint = 15, opExecutionMode = 16, opCapability = 17,
    opTypeVoid = 19, opTypeBool = 20, opTypeInt = 21, opTypeFloat = 22, opTypeVector = 23,
    opTypeRuntimeArray = 29, opTypeStruct = 30, opTypePointer = 32, opTypeFunction = 33,
    opConstant = 43, opFunction = 54, opFunctionEnd = 56, opVariable = 59, opLoad = 61,
    opAccessChain = 65, opDecorate = 71, opMemberDecorate = 72, opCompositeExtract = 81,
    opIAdd = 128, opFAdd = 129, opIMul = 132, opUDiv = 134, opIEqual = 170, opULessThan = 176,
    opPhi = 245, opLoopMerge = 246, opSelectionMerge = 247, opLabel = 248, opBranch = 249,
    opBranchConditional = 250, opReturn = 253,
    opTypeCooperativeMatrixKHR = 4456, opCooperativeMatrixLoadKHR = 4457,
    opCooperativeMatrixStoreKHR = 4458, opCooperativeMatrixMulAddKHR = 4459
};
enum : uint32_t { scInput = 1, scStorageBuffer = 12 };

enum class ElemKind { F16, BF16, F32, I8, I32 };

ElemKind ToElemKind(int32_t vkCompType)
{
    switch (vkCompType) {
    case VK_COMPONENT_TYPE_FLOAT16_KHR:  return ElemKind::F16;
    case VK_COMPONENT_TYPE_BFLOAT16_KHR: return ElemKind::BF16;
    case VK_COMPONENT_TYPE_FLOAT32_KHR:  return ElemKind::F32;
    case VK_COMPONENT_TYPE_SINT8_KHR:    return ElemKind::I8;
    case VK_COMPONENT_TYPE_SINT32_KHR:   return ElemKind::I32;
    default: return ElemKind::F32;
    }
}

uint32_t ElemBytes(ElemKind k)
{
    switch (k) {
    case ElemKind::I8: return 1;
    case ElemKind::F16: case ElemKind::BF16: return 2;
    case ElemKind::F32: case ElemKind::I32: return 4;
    }
    return 4;
}

const char* ElemLabel(ElemKind k)
{
    switch (k) {
    case ElemKind::F16: return "f16";
    case ElemKind::BF16: return "bf16";
    case ElemKind::F32: return "f32";
    case ElemKind::I8: return "i8";
    case ElemKind::I32: return "i32";
    }
    return "?";
}

struct CoopMatShaderDesc {
    uint32_t spvVer;
    uint32_t wgSizeX;
    uint32_t subgroupSize;
    uint32_t mTile, nTile, kTile;
    uint32_t mTot, nTot, kTot;   // GEMM dims
    uint32_t iters;              // throughput loop iters
    ElemKind kA, kB, kC;
    uint32_t mulAddOps;          // CooperativeMatrixOperands bitmask
};

struct SpvTypes {
    Id tVoid = 0, tFn = 0, tBool = 0, tU32 = 0, tUvec3 = 0;
    std::map<ElemKind, Id> scalar;
    std::map<ElemKind, Id> bufStruct;
    std::map<ElemKind, Id> ptrElem;
    std::map<uint32_t, Id> u32Const;
    Id tMatA = 0, tMatB = 0, tMatC = 0;
    Id vBuf[4] = {};

    Id U32(Spv& s, uint32_t v)
    {
        auto it = u32Const.find(v);
        if (it != u32Const.end()) return it->second;
        const Id id = s.NewId();
        Spv::Op(s.types, opConstant, { tU32, id, v });
        u32Const[v] = id;
        return id;
    }

    Id Scalar(Spv& s, ElemKind k)
    {
        auto it = scalar.find(k);
        if (it != scalar.end()) return it->second;
        const Id id = s.NewId();
        switch (k) {
        case ElemKind::F16:  Spv::Op(s.types, opTypeFloat, { id, 16 }); break;
        case ElemKind::BF16: Spv::Op(s.types, opTypeFloat, { id, 16, 0 }); break; // BFloat16KHR = 0
        case ElemKind::F32:  Spv::Op(s.types, opTypeFloat, { id, 32 }); break;
        case ElemKind::I8:   Spv::Op(s.types, opTypeInt, { id, 8, 1 }); break;
        case ElemKind::I32:  Spv::Op(s.types, opTypeInt, { id, 32, 1 }); break;
        }
        scalar[k] = id;
        return id;
    }

    void EnsureStorageTypes(Spv& s, ElemKind k)
    {
        if (bufStruct.count(k)) return;
        const Id tE = Scalar(s, k);
        const Id tRA = s.NewId(), tS = s.NewId(), pE = s.NewId();
        Spv::Op(s.types, opTypeRuntimeArray, { tRA, tE });
        Spv::Op(s.deco, opDecorate, { tRA, 6, ElemBytes(k) });   // ArrayStride
        Spv::Op(s.types, opTypeStruct, { tS, tRA });
        Spv::Op(s.deco, opDecorate, { tS, 2 });                   // Block
        Spv::Op(s.deco, opMemberDecorate, { tS, 0, 35, 0 });      // Offset 0
        Spv::Op(s.types, opTypePointer, { pE, scStorageBuffer, tE });
        bufStruct[k] = tS;
        ptrElem[k] = pE;
    }

    void EmitCommon(Spv& s, const CoopMatShaderDesc& d)
    {
        const bool needF16 = (d.kA == ElemKind::F16 || d.kB == ElemKind::F16 || d.kC == ElemKind::F16);
        const bool needBF16 = (d.kA == ElemKind::BF16 || d.kB == ElemKind::BF16 || d.kC == ElemKind::BF16);
        const bool needI8 = (d.kA == ElemKind::I8 || d.kB == ElemKind::I8 || d.kC == ElemKind::I8);
        const bool need16BitStorage = needF16 || needBF16;

        Spv::Op(s.caps, opCapability, { 1 });       // Shader
        Spv::Op(s.caps, opCapability, { 5345 });    // VulkanMemoryModel
        Spv::Op(s.caps, opCapability, { 6022 });    // CooperativeMatrixKHR
        if (needF16) Spv::Op(s.caps, opCapability, { 9 });                 // Float16
        if (needBF16) {
            Spv::Op(s.caps, opCapability, { 5116 }); // BFloat16TypeKHR
            Spv::Op(s.caps, opCapability, { 5118 }); // BFloat16CooperativeMatrixKHR
        }
        if (need16BitStorage) Spv::Op(s.caps, opCapability, { 4433 });     // StorageBuffer16BitAccess
        if (needI8) {
            Spv::Op(s.caps, opCapability, { 39 });   // Int8
            Spv::Op(s.caps, opCapability, { 4448 }); // StorageBuffer8BitAccess
        }

        Spv::OpStr(s.exts, opExtension, {}, "SPV_KHR_vulkan_memory_model", {});
        Spv::OpStr(s.exts, opExtension, {}, "SPV_KHR_cooperative_matrix", {});
        if (needBF16) Spv::OpStr(s.exts, opExtension, {}, "SPV_KHR_bfloat16", {});

        Spv::Op(s.mem, opMemoryModel, { 0, 3 });    // Logical, Vulkan

        tVoid = s.NewId(); tFn = s.NewId(); tBool = s.NewId(); tU32 = s.NewId(); tUvec3 = s.NewId();
        Spv::Op(s.types, opTypeVoid, { tVoid });
        Spv::Op(s.types, opTypeFunction, { tFn, tVoid });
        Spv::Op(s.types, opTypeBool, { tBool });
        Spv::Op(s.types, opTypeInt, { tU32, 32, 0 });
        Spv::Op(s.types, opTypeVector, { tUvec3, tU32, 3 });

        const Id cScope = U32(s, 3); // Subgroup
        const Id cUseA = U32(s, 0), cUseB = U32(s, 1), cUseC = U32(s, 2);
        const Id cM = U32(s, d.mTile), cN = U32(s, d.nTile), cK = U32(s, d.kTile);
        const Id tA = Scalar(s, d.kA), tB = Scalar(s, d.kB), tC = Scalar(s, d.kC);

        tMatA = s.NewId(); tMatB = s.NewId(); tMatC = s.NewId();
        Spv::Op(s.types, opTypeCooperativeMatrixKHR, { tMatA, tA, cScope, cM, cK, cUseA });
        Spv::Op(s.types, opTypeCooperativeMatrixKHR, { tMatB, tB, cScope, cK, cN, cUseB });
        Spv::Op(s.types, opTypeCooperativeMatrixKHR, { tMatC, tC, cScope, cM, cN, cUseC });

        EnsureStorageTypes(s, d.kA);
        EnsureStorageTypes(s, d.kB);
        EnsureStorageTypes(s, d.kC);
        const ElemKind bKinds[4] = { d.kA, d.kB, d.kC, d.kC };
        for (uint32_t i = 0; i < 4; ++i) {
            const Id pS = s.NewId();
            Spv::Op(s.types, opTypePointer, { pS, scStorageBuffer, bufStruct[bKinds[i]] });
            vBuf[i] = s.NewId();
            Spv::Op(s.types, opVariable, { pS, vBuf[i], scStorageBuffer });
            Spv::Op(s.deco, opDecorate, { vBuf[i], 34, 0 });   // DescriptorSet 0
            Spv::Op(s.deco, opDecorate, { vBuf[i], 33, i });   // Binding i
        }
    }
};

void EmitMulAdd(Spv& s, Id tMatC, Id dst, Id mA, Id mB, Id mC, uint32_t ops)
{
    if (ops != 0) Spv::Op(s.code, opCooperativeMatrixMulAddKHR, { tMatC, dst, mA, mB, mC, ops });
    else Spv::Op(s.code, opCooperativeMatrixMulAddKHR, { tMatC, dst, mA, mB, mC });
}

std::vector<uint32_t> BuildCoopMatGemmSpirv(const CoopMatShaderDesc& d)
{
    Spv s;
    SpvTypes ty;
    ty.EmitCommon(s, d);

    const Id pInUvec3 = s.NewId(), vWgid = s.NewId();
    Spv::Op(s.types, opTypePointer, { pInUvec3, scInput, ty.tUvec3 });
    Spv::Op(s.types, opVariable, { pInUvec3, vWgid, scInput });
    Spv::Op(s.deco, opDecorate, { vWgid, 11, 26 }); // BuiltIn WorkgroupId

    const Id fMain = s.NewId();
    Spv::OpStr(s.entry, opEntryPoint, { 5, fMain }, "main", { ty.vBuf[0], ty.vBuf[1], ty.vBuf[2], ty.vBuf[3], vWgid });
    Spv::Op(s.exec, opExecutionMode, { fMain, 17, d.subgroupSize, 1, 1 });

    const Id c0 = ty.U32(s, 0), c1 = ty.U32(s, 1), cRowMajor = ty.U32(s, 0);
    const Id cM = ty.U32(s, d.mTile), cN = ty.U32(s, d.nTile), cK = ty.U32(s, d.kTile);
    const Id cNtot = ty.U32(s, d.nTot), cKtot = ty.U32(s, d.kTot), cKs = ty.U32(s, d.kTot / d.kTile);
    const Id pA = ty.ptrElem[d.kA], pB = ty.ptrElem[d.kB], pC = ty.ptrElem[d.kC];

    const Id lEntry = s.NewId(), lHead = s.NewId(), lBody = s.NewId(), lCont = s.NewId(), lMerge = s.NewId();
    auto id = [&] { return s.NewId(); };
    auto C = [&](uint32_t op, std::initializer_list<uint32_t> w) { Spv::Op(s.code, op, w); };

    C(opFunction, { ty.tVoid, fMain, 0, ty.tFn });
    C(opLabel, { lEntry });
    const Id wg = id(); C(opLoad, { ty.tUvec3, wg, vWgid });
    const Id wgX = id(); C(opCompositeExtract, { ty.tU32, wgX, wg, 0 });
    const Id wgY = id(); C(opCompositeExtract, { ty.tU32, wgY, wg, 1 });
    const Id baseRow = id(); C(opIMul, { ty.tU32, baseRow, wgY, cM });
    const Id baseCol = id(); C(opIMul, { ty.tU32, baseCol, wgX, cN });
    const Id cRowOff = id(); C(opIMul, { ty.tU32, cRowOff, baseRow, cNtot });
    const Id cBase = id(); C(opIAdd, { ty.tU32, cBase, cRowOff, baseCol });
    const Id aRowOff = id(); C(opIMul, { ty.tU32, aRowOff, baseRow, cKtot });
    const Id ptrC0 = id(); C(opAccessChain, { pC, ptrC0, ty.vBuf[2], c0, cBase });
    const Id acc0 = id(); C(opCooperativeMatrixLoadKHR, { ty.tMatC, acc0, ptrC0, cRowMajor, cNtot });
    C(opBranch, { lHead });

    const Id iNext = id(), accNext = id();
    C(opLabel, { lHead });
    const Id i = id(); C(opPhi, { ty.tU32, i, c0, lEntry, iNext, lCont });
    const Id acc = id(); C(opPhi, { ty.tMatC, acc, acc0, lEntry, accNext, lCont });
    const Id cond = id(); C(opULessThan, { ty.tBool, cond, i, cKs });
    C(opLoopMerge, { lMerge, lCont, 0 });
    C(opBranchConditional, { cond, lBody, lMerge });

    C(opLabel, { lBody });
    const Id kBase = id(); C(opIMul, { ty.tU32, kBase, i, cK });
    const Id aIdx = id(); C(opIAdd, { ty.tU32, aIdx, aRowOff, kBase });
    const Id bRowOff = id(); C(opIMul, { ty.tU32, bRowOff, kBase, cNtot });
    const Id bIdx = id(); C(opIAdd, { ty.tU32, bIdx, bRowOff, baseCol });
    const Id ptrA = id(); C(opAccessChain, { pA, ptrA, ty.vBuf[0], c0, aIdx });
    const Id ptrB = id(); C(opAccessChain, { pB, ptrB, ty.vBuf[1], c0, bIdx });
    const Id matA = id(); C(opCooperativeMatrixLoadKHR, { ty.tMatA, matA, ptrA, cRowMajor, cKtot });
    const Id matB = id(); C(opCooperativeMatrixLoadKHR, { ty.tMatB, matB, ptrB, cRowMajor, cNtot });
    EmitMulAdd(s, ty.tMatC, accNext, matA, matB, acc, d.mulAddOps);
    C(opBranch, { lCont });

    C(opLabel, { lCont });
    C(opIAdd, { ty.tU32, iNext, i, c1 });
    C(opBranch, { lHead });

    C(opLabel, { lMerge });
    const Id ptrD = id(); C(opAccessChain, { pC, ptrD, ty.vBuf[3], c0, cBase });
    C(opCooperativeMatrixStoreKHR, { ptrD, acc, cRowMajor, cNtot });
    C(opReturn, {});
    C(opFunctionEnd, {});
    return s.Finish(d.spvVer);
}

std::vector<uint32_t> BuildCoopMatTpSpirv(const CoopMatShaderDesc& d)
{
    Spv s;
    SpvTypes ty;
    ty.EmitCommon(s, d);

    const Id pInUvec3 = s.NewId(), vWgid = s.NewId(), pInU32 = s.NewId(), vLid = s.NewId();
    Spv::Op(s.types, opTypePointer, { pInUvec3, scInput, ty.tUvec3 });
    Spv::Op(s.types, opVariable, { pInUvec3, vWgid, scInput });
    Spv::Op(s.deco, opDecorate, { vWgid, 11, 26 }); // BuiltIn WorkgroupId
    Spv::Op(s.types, opTypePointer, { pInU32, scInput, ty.tU32 });
    Spv::Op(s.types, opVariable, { pInU32, vLid, scInput });
    Spv::Op(s.deco, opDecorate, { vLid, 11, 29 });  // BuiltIn LocalInvocationIndex

    const Id fMain = s.NewId();
    Spv::OpStr(s.entry, opEntryPoint, { 5, fMain }, "main",
               { ty.vBuf[0], ty.vBuf[1], ty.vBuf[2], ty.vBuf[3], vWgid, vLid });
    Spv::Op(s.exec, opExecutionMode, { fMain, 17, d.wgSizeX, 1, 1 });

    const Id c0 = ty.U32(s, 0), c1 = ty.U32(s, 1), cRowMajor = ty.U32(s, 0);
    const Id cN = ty.U32(s, d.nTile), cK = ty.U32(s, d.kTile);
    const Id cMN = ty.U32(s, d.mTile * d.nTile);
    const Id cSgSize = ty.U32(s, d.subgroupSize);
    const Id cSgPerWg = ty.U32(s, d.wgSizeX / d.subgroupSize);
    const Id cIters = ty.U32(s, d.iters);
    const Id pA = ty.ptrElem[d.kA], pB = ty.ptrElem[d.kB], pC = ty.ptrElem[d.kC];

    const Id lEntry = s.NewId(), lHead = s.NewId(), lBody = s.NewId(), lCont = s.NewId(), lMerge = s.NewId();
    auto id = [&] { return s.NewId(); };
    auto C = [&](uint32_t op, std::initializer_list<uint32_t> w) { Spv::Op(s.code, op, w); };

    C(opFunction, { ty.tVoid, fMain, 0, ty.tFn });
    C(opLabel, { lEntry });
    const Id ptrA = id(); C(opAccessChain, { pA, ptrA, ty.vBuf[0], c0, c0 });
    const Id ptrB = id(); C(opAccessChain, { pB, ptrB, ty.vBuf[1], c0, c0 });
    const Id matA = id(); C(opCooperativeMatrixLoadKHR, { ty.tMatA, matA, ptrA, cRowMajor, cK });
    const Id matB = id(); C(opCooperativeMatrixLoadKHR, { ty.tMatB, matB, ptrB, cRowMajor, cN });
    Id initAcc[8] = {};
    for (uint32_t j = 0; j < 8; ++j) {
        const Id cOff = ty.U32(s, j * d.mTile * d.nTile);
        const Id ptrCj = id(); C(opAccessChain, { pC, ptrCj, ty.vBuf[2], c0, cOff });
        initAcc[j] = id(); C(opCooperativeMatrixLoadKHR, { ty.tMatC, initAcc[j], ptrCj, cRowMajor, cN });
    }
    C(opBranch, { lHead });

    const Id iNext = id();
    Id acc[8] = {}, nextAcc[8] = {};
    for (int j = 0; j < 8; ++j) nextAcc[j] = id();

    C(opLabel, { lHead });
    const Id i = id(); C(opPhi, { ty.tU32, i, c0, lEntry, iNext, lCont });
    for (int j = 0; j < 8; ++j) {
        acc[j] = id();
        C(opPhi, { ty.tMatC, acc[j], initAcc[j], lEntry, nextAcc[j], lCont });
    }
    const Id cond = id(); C(opULessThan, { ty.tBool, cond, i, cIters });
    C(opLoopMerge, { lMerge, lCont, 0 });
    C(opBranchConditional, { cond, lBody, lMerge });

    C(opLabel, { lBody });
    for (int j = 0; j < 8; ++j) EmitMulAdd(s, ty.tMatC, nextAcc[j], matA, matB, acc[j], d.mulAddOps);
    C(opBranch, { lCont });

    C(opLabel, { lCont });
    C(opIAdd, { ty.tU32, iNext, i, c1 });
    C(opBranch, { lHead });

    C(opLabel, { lMerge });
    const uint32_t addOp = (d.kC == ElemKind::I32) ? opIAdd : opFAdd;
    Id sum = acc[0];
    for (int j = 1; j < 8; ++j) {
        const Id nextSum = id();
        C(addOp, { ty.tMatC, nextSum, sum, acc[j] });
        sum = nextSum;
    }
    const Id wg = id(); C(opLoad, { ty.tUvec3, wg, vWgid });
    const Id wgX = id(); C(opCompositeExtract, { ty.tU32, wgX, wg, 0 });
    const Id lid = id(); C(opLoad, { ty.tU32, lid, vLid });
    const Id sgId = id(); C(opUDiv, { ty.tU32, sgId, lid, cSgSize });
    const Id wgBase = id(); C(opIMul, { ty.tU32, wgBase, wgX, cSgPerWg });
    const Id globalSg = id(); C(opIAdd, { ty.tU32, globalSg, wgBase, sgId });
    const Id outIdx = id(); C(opIMul, { ty.tU32, outIdx, globalSg, cMN });
    const Id ptrOut = id(); C(opAccessChain, { pC, ptrOut, ty.vBuf[3], c0, outIdx });
    C(opCooperativeMatrixStoreKHR, { ptrOut, sum, cRowMajor, cN });
    C(opReturn, {});
    C(opFunctionEnd, {});
    return s.Finish(d.spvVer);
}

// ---------------------------------------------------------------------------------------------
// FP16 / BF16 CPU conversion helpers (IEEE 754 round-to-nearest-even)
// ---------------------------------------------------------------------------------------------
uint16_t FloatToFp16(float f)
{
    uint32_t x; std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u + ((mant >> 13) & 1u)) >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t res = sign | ((uint32_t)exp << 10) | ((mant + 0x1000u + ((mant >> 13) & 1u)) >> 13);
    return (uint16_t)res;
}

double Fp16ToDouble(uint16_t h)
{
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t man = h & 0x3FFu;
    if (exp == 31) return man ? std::nan("") : (sign ? -INFINITY : INFINITY);
    const double v = exp == 0 ? std::ldexp((double)man, -24) : std::ldexp(1.0 + man / 1024.0, (int)exp - 15);
    return sign ? -v : v;
}

uint16_t FloatToBf16(float f)
{
    uint32_t x; std::memcpy(&x, &f, 4);
    if ((x & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((x >> 16) | 0x0040u);
    const uint32_t roundBit = (x >> 16) & 1u;
    x += 0x7FFFu + roundBit;
    return (uint16_t)(x >> 16);
}

double Bf16ToDouble(uint16_t b)
{
    const uint32_t x = (uint32_t)b << 16;
    float f; std::memcpy(&f, &x, 4);
    return (double)f;
}

struct VkLab {
    struct Fns {
#define X(name, ...) using PFN_##name = __VA_ARGS__; PFN_##name name = nullptr;
        VK_COOP_FNS_INST(X)
        VK_COOP_FNS_DEV(X)
#undef X
    };

    HMODULE lib = nullptr;
    Fns fn = {};
    VkInstance instance = nullptr;
    VkPhysicalDevice phys = nullptr;
    VkDevice device = nullptr;
    VkQueue queue = nullptr;
    uint32_t queueFamily = 0, tsBits = 0, subgroupSize = 32, spvVer = 0x00010500u;
    float tsPeriod = 1.0f;
    VkPhysicalDeviceMemoryProperties memProps = {};
    VkDescriptorSetLayout dsl = 0;
    VkPipelineLayout pipeLayout = 0;
    VkDescriptorPool dpool = 0;
    VkDescriptorSet dset = 0;
    VkCommandPool cpool = 0;
    VkCommandBuffer cb = nullptr;
    VkQueryPool qp = 0;
    VkFence fence = 0;

    bool hasF16 = false, hasI8 = false, has16BitStorage = false, has8BitStorage = false;
    bool hasBF16 = false, hasMemModel = false;
    uint32_t supportedStages = 0;
    std::vector<VkCooperativeMatrixPropertiesKHR> matProps;
    std::string devName, error;

    struct Buf {
        VkLab* lab = nullptr;
        VkBuffer buf = 0;
        VkDeviceMemory mem = 0;
        VkDeviceSize size = 0;
        bool coherent = true;
        void* mapped = nullptr;

        ~Buf() { Destroy(); }
        void Destroy()
        {
            if (!lab || !lab->device) return;
            if (mapped && lab->fn.vkUnmapMemory) { lab->fn.vkUnmapMemory(lab->device, mem); mapped = nullptr; }
            if (buf && lab->fn.vkDestroyBuffer) { lab->fn.vkDestroyBuffer(lab->device, buf, nullptr); buf = 0; }
            if (mem && lab->fn.vkFreeMemory) { lab->fn.vkFreeMemory(lab->device, mem, nullptr); mem = 0; }
            size = 0;
        }
        bool Create(VkLab& owner, VkDeviceSize bytes, VkFlags usage, uint32_t prefMemFlags, uint32_t fallbackMemFlags, bool mapIt)
        {
            Destroy();
            lab = &owner;
            size = bytes;
            VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bytes, usage, 0, 0, nullptr };
            if (lab->fn.vkCreateBuffer(lab->device, &bci, nullptr, &buf) != VK_SUCCESS) { buf = 0; return false; }
            VkMemoryRequirements req = {};
            lab->fn.vkGetBufferMemoryRequirements(lab->device, buf, &req);
            uint32_t mtype = lab->FindMemType(req.memoryTypeBits, prefMemFlags);
            if (mtype == ~0u) mtype = lab->FindMemType(req.memoryTypeBits, fallbackMemFlags);
            if (mtype == ~0u) mtype = lab->FindMemType(req.memoryTypeBits, 0);
            if (mtype == ~0u) { Destroy(); return false; }
            coherent = (lab->memProps.memoryTypes[mtype].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
            VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, mtype };
            if (lab->fn.vkAllocateMemory(lab->device, &mai, nullptr, &mem) != VK_SUCCESS) { mem = 0; Destroy(); return false; }
            if (lab->fn.vkBindBufferMemory(lab->device, buf, mem, 0) != VK_SUCCESS) { Destroy(); return false; }
            if (mapIt && lab->fn.vkMapMemory(lab->device, mem, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) {
                mapped = nullptr; Destroy(); return false;
            }
            return true;
        }
    };

    uint32_t FindMemType(uint32_t typeBits, uint32_t requiredFlags) const
    {
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i)
            if ((typeBits & (1u << i)) && (memProps.memoryTypes[i].propertyFlags & requiredFlags) == requiredFlags)
                return i;
        return ~0u;
    }

    bool Fail(const std::string& msg) { error = msg; return false; }

    bool Init()
    {
        static HMODULE s_vkLib = LoadLibraryW(L"vulkan-1.dll");
        lib = s_vkLib;
        if (!lib) return Fail("No Vulkan loader (vulkan-1.dll not found)");
        auto getInst = reinterpret_cast<PFN_vkVoidFunction (VKAPI*)(VkInstance, const char*)>(GetProcAddress(lib, "vkGetInstanceProcAddr"));
        if (!getInst) return Fail("vulkan-1.dll lacks vkGetInstanceProcAddr");
        auto createInstance = reinterpret_cast<VkResult (VKAPI*)(const VkInstanceCreateInfo*, const void*, VkInstance*)>(getInst(nullptr, "vkCreateInstance"));
        if (!createInstance) return Fail("vkCreateInstance not found");
        auto enumInstVer = reinterpret_cast<VkResult (VKAPI*)(uint32_t*)>(getInst(nullptr, "vkEnumerateInstanceVersion"));
        uint32_t instVer = (1u << 22);
        if (enumInstVer) enumInstVer(&instVer);
        const uint32_t appApi = std::min(instVer, (1u << 22) | (3u << 12));

        VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "SIMD Showcase", 1, "none", 0, appApi };
        VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app, 0, nullptr, 0, nullptr };
        if (createInstance(&ici, nullptr, &instance) != VK_SUCCESS) { instance = nullptr; return Fail("vkCreateInstance failed"); }

#define X(name, ...) \
        fn.name = reinterpret_cast<Fns::PFN_##name>(getInst(instance, #name));
        VK_COOP_FNS_INST(X)
#undef X
        if (!fn.vkDestroyInstance || !fn.vkEnumeratePhysicalDevices || !fn.vkEnumerateDeviceExtensionProperties ||
            !fn.vkGetPhysicalDeviceProperties || !fn.vkGetPhysicalDeviceQueueFamilyProperties ||
            !fn.vkGetPhysicalDeviceMemoryProperties || !fn.vkCreateDevice || !fn.vkGetDeviceProcAddr)
            return Fail("Vulkan loader lacks required instance entry points");
        if (!fn.vkGetPhysicalDeviceProperties2 || !fn.vkGetPhysicalDeviceFeatures2 || !fn.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
            return Fail("VK_KHR_cooperative_matrix not supported (Vulkan 1.1+ / extension missing)");

        uint32_t devCount = 0;
        fn.vkEnumeratePhysicalDevices(instance, &devCount, nullptr);
        if (devCount == 0) return Fail("No Vulkan physical devices");
        std::vector<VkPhysicalDevice> devs(devCount);
        fn.vkEnumeratePhysicalDevices(instance, &devCount, devs.data());
        devs.resize(devCount);

        auto hasExt = [](const std::vector<VkExtensionProperties>& exts, const char* name) {
            for (const auto& e : exts) if (std::strcmp(e.extensionName, name) == 0) return true;
            return false;
        };

        VkPhysicalDevice best = nullptr;
        uint32_t bestQ = 0, bestTs = 0, bestApi = 0;
        bool bestDiscrete = false;
        float bestPeriod = 1.0f;
        std::string bestName;
        std::vector<VkExtensionProperties> bestExts;
        std::vector<uint8_t> rawProps(1024);

        for (VkPhysicalDevice d : devs) {
            uint32_t extCount = 0;
            fn.vkEnumerateDeviceExtensionProperties(d, nullptr, &extCount, nullptr);
            std::vector<VkExtensionProperties> exts(extCount);
            if (extCount) fn.vkEnumerateDeviceExtensionProperties(d, nullptr, &extCount, exts.data());
            if (!hasExt(exts, "VK_KHR_cooperative_matrix")) continue;

            std::memset(rawProps.data(), 0, rawProps.size());
            fn.vkGetPhysicalDeviceProperties(d, rawProps.data());
            uint32_t qn = 0;
            fn.vkGetPhysicalDeviceQueueFamilyProperties(d, &qn, nullptr);
            std::vector<VkQueueFamilyProperties> qf(qn);
            fn.vkGetPhysicalDeviceQueueFamilyProperties(d, &qn, qf.data());
            for (uint32_t i = 0; i < qn; ++i) {
                if (!(qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) continue;
                uint32_t type = 0, api = 0;
                std::memcpy(&api, rawProps.data(), 4);
                std::memcpy(&type, rawProps.data() + kPropsDeviceType, 4);
                const bool discrete = (type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);
                if (!best || (discrete && !bestDiscrete)) {
                    best = d; bestQ = i; bestTs = qf[i].timestampValidBits; bestDiscrete = discrete; bestApi = api;
                    bestName.assign((const char*)(rawProps.data() + kPropsDeviceName),
                                    strnlen((const char*)(rawProps.data() + kPropsDeviceName), 256));
                    std::memcpy(&bestPeriod, rawProps.data() + kPropsTimestampPeriod, 4);
                    bestExts = std::move(exts);
                }
                break;
            }
        }
        if (!best) return Fail("No Vulkan compute GPU advertising VK_KHR_cooperative_matrix");
        phys = best; queueFamily = bestQ; tsBits = bestTs; devName = bestName;
        tsPeriod = (bestPeriod > 0.0f && bestPeriod < 1e6f) ? bestPeriod : 1.0f;
        spvVer = (bestApi >= ((1u << 22) | (3u << 12))) ? 0x00010600u : 0x00010500u;

        VkPhysicalDeviceSubgroupProperties sgProps = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES, nullptr, 32, 0, 0, 0 };
        VkPhysicalDeviceCooperativeMatrixPropertiesKHR cmProps = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR, &sgProps, 0
        };
        VkPhysicalDeviceProperties2 p2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &cmProps, {} };
        fn.vkGetPhysicalDeviceProperties2(phys, &p2);
        subgroupSize = sgProps.subgroupSize ? sgProps.subgroupSize : 32;
        supportedStages = cmProps.cooperativeMatrixSupportedStages;
        if (!(supportedStages & VK_SHADER_STAGE_COMPUTE_BIT))
            return Fail("VK_KHR_cooperative_matrix does not support compute stage on " + devName);

        const bool advBF16 = hasExt(bestExts, "VK_KHR_shader_bfloat16");
        VkPhysicalDeviceShaderBfloat16FeaturesKHR bf16Feat = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR, nullptr, 0, 0, 0 };
        VkPhysicalDevice8BitStorageFeatures s8Feat = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES, advBF16 ? &bf16Feat : nullptr, 0, 0, 0 };
        VkPhysicalDevice16BitStorageFeatures s16Feat = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, &s8Feat, 0, 0, 0, 0 };
        VkPhysicalDeviceShaderFloat16Int8Features f16i8Feat = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, &s16Feat, 0, 0 };
        VkPhysicalDeviceVulkanMemoryModelFeatures mmFeat = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES, &f16i8Feat, 0, 0, 0 };
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmFeat = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, &mmFeat, 0, 0 };
        VkPhysicalDeviceFeatures2 f2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &cmFeat, {} };
        fn.vkGetPhysicalDeviceFeatures2(phys, &f2);

        if (!cmFeat.cooperativeMatrix) return Fail("cooperativeMatrix feature disabled on " + devName);
        hasMemModel = (mmFeat.vulkanMemoryModel != 0);
        if (!hasMemModel) return Fail("vulkanMemoryModel feature unsupported on " + devName);
        hasF16 = (f16i8Feat.shaderFloat16 != 0);
        hasI8 = (f16i8Feat.shaderInt8 != 0);
        has16BitStorage = (s16Feat.storageBuffer16BitAccess != 0);
        has8BitStorage = (s8Feat.storageBuffer8BitAccess != 0);
        hasBF16 = advBF16 && bf16Feat.shaderBFloat16Type && bf16Feat.shaderBFloat16CooperativeMatrix && has16BitStorage;

        uint32_t propCount = 0;
        fn.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(phys, &propCount, nullptr);
        if (propCount == 0) return Fail("No cooperative matrix properties reported on " + devName);
        matProps.assign(propCount, { VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR, nullptr, 0, 0, 0, 0, 0, 0, 0, 0, 0 });
        fn.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(phys, &propCount, matProps.data());
        matProps.resize(propCount);

        std::vector<const char*> enableExts = { "VK_KHR_cooperative_matrix" };
        for (const char* opt : { "VK_KHR_vulkan_memory_model", "VK_KHR_shader_float16_int8",
                                 "VK_KHR_16bit_storage", "VK_KHR_8bit_storage", "VK_KHR_storage_buffer_storage_class" }) {
            if (hasExt(bestExts, opt)) enableExts.push_back(opt);
        }
        if (hasBF16) enableExts.push_back("VK_KHR_shader_bfloat16");

        VkPhysicalDeviceShaderBfloat16FeaturesKHR enBf16 = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR, nullptr, 1, 0, 1
        };
        VkPhysicalDevice8BitStorageFeatures enS8 = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES, hasBF16 ? &enBf16 : nullptr, has8BitStorage ? 1u : 0u, 0, 0
        };
        VkPhysicalDevice16BitStorageFeatures enS16 = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, &enS8, has16BitStorage ? 1u : 0u, 0, 0, 0
        };
        VkPhysicalDeviceShaderFloat16Int8Features enF16I8 = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, &enS16, hasF16 ? 1u : 0u, hasI8 ? 1u : 0u
        };
        VkPhysicalDeviceVulkanMemoryModelFeatures enMm = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES, &enF16I8, 1, 0, 0
        };
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR enCm = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, &enMm, 1, 0
        };

        const float prio = 1.0f;
        VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, queueFamily, 1, &prio };
        VkDeviceCreateInfo dci = {
            VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &enCm, 0, 1, &qci, 0, nullptr,
            (uint32_t)enableExts.size(), enableExts.data(), nullptr
        };
        if (fn.vkCreateDevice(phys, &dci, nullptr, &device) != VK_SUCCESS) {
            device = nullptr; return Fail("vkCreateDevice failed for VK_KHR_cooperative_matrix");
        }

#define X(name, ...) \
        fn.name = reinterpret_cast<Fns::PFN_##name>(fn.vkGetDeviceProcAddr(device, #name)); \
        if (!fn.name) return Fail(std::string("Vulkan device lacks ") + #name);
        VK_COOP_FNS_DEV(X)
#undef X

        fn.vkGetDeviceQueue(device, queueFamily, 0, &queue);
        fn.vkGetPhysicalDeviceMemoryProperties(phys, &memProps);

        VkDescriptorSetLayoutBinding bindings[4] = {};
        for (uint32_t i = 0; i < 4; ++i)
            bindings[i] = { i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
        VkDescriptorSetLayoutCreateInfo dlci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 4, bindings };
        if (fn.vkCreateDescriptorSetLayout(device, &dlci, nullptr, &dsl) != VK_SUCCESS)
            return Fail("vkCreateDescriptorSetLayout failed");
        VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 0, nullptr };
        if (fn.vkCreatePipelineLayout(device, &plci, nullptr, &pipeLayout) != VK_SUCCESS)
            return Fail("vkCreatePipelineLayout failed");
        VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4 };
        VkDescriptorPoolCreateInfo dpci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &ps };
        if (fn.vkCreateDescriptorPool(device, &dpci, nullptr, &dpool) != VK_SUCCESS)
            return Fail("vkCreateDescriptorPool failed");
        VkDescriptorSetAllocateInfo dsai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1, &dsl };
        if (fn.vkAllocateDescriptorSets(device, &dsai, &dset) != VK_SUCCESS)
            return Fail("vkAllocateDescriptorSets failed");

        VkCommandPoolCreateInfo cpci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, queueFamily };
        if (fn.vkCreateCommandPool(device, &cpci, nullptr, &cpool) != VK_SUCCESS) return Fail("vkCreateCommandPool failed");
        VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cpool, 0, 1 };
        if (fn.vkAllocateCommandBuffers(device, &cbai, &cb) != VK_SUCCESS) return Fail("vkAllocateCommandBuffers failed");
        VkQueryPoolCreateInfo qpci = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 2, 0 };
        if (fn.vkCreateQueryPool(device, &qpci, nullptr, &qp) != VK_SUCCESS) return Fail("vkCreateQueryPool failed");
        VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0 };
        if (fn.vkCreateFence(device, &fci, nullptr, &fence) != VK_SUCCESS) return Fail("vkCreateFence failed");
        return true;
    }

    ~VkLab()
    {
        if (device) {
            if (fn.vkDeviceWaitIdle) fn.vkDeviceWaitIdle(device);
            if (fence && fn.vkDestroyFence) fn.vkDestroyFence(device, fence, nullptr);
            if (qp && fn.vkDestroyQueryPool) fn.vkDestroyQueryPool(device, qp, nullptr);
            if (cpool && fn.vkDestroyCommandPool) fn.vkDestroyCommandPool(device, cpool, nullptr);
            if (dpool && fn.vkDestroyDescriptorPool) fn.vkDestroyDescriptorPool(device, dpool, nullptr);
            if (pipeLayout && fn.vkDestroyPipelineLayout) fn.vkDestroyPipelineLayout(device, pipeLayout, nullptr);
            if (dsl && fn.vkDestroyDescriptorSetLayout) fn.vkDestroyDescriptorSetLayout(device, dsl, nullptr);
            if (fn.vkDestroyDevice) fn.vkDestroyDevice(device, nullptr);
        }
        if (instance && fn.vkDestroyInstance) fn.vkDestroyInstance(instance, nullptr);
    }

    bool CreatePipeline(const std::vector<uint32_t>& spv, VkPipeline& outPipe, std::string& err)
    {
        VkShaderModuleCreateInfo smci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv.size() * 4, spv.data() };
        VkShaderModule mod = 0;
        VkResult r = fn.vkCreateShaderModule(device, &smci, nullptr, &mod);
        if (r != VK_SUCCESS) { err = "vkCreateShaderModule failed (" + std::to_string(r) + ")"; return false; }
        VkComputePipelineCreateInfo cpci = {
            VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
            { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr },
            pipeLayout, 0, -1
        };
        r = fn.vkCreateComputePipelines(device, 0, 1, &cpci, nullptr, &outPipe);
        fn.vkDestroyShaderModule(device, mod, nullptr);
        if (r != VK_SUCCESS) { outPipe = 0; err = "vkCreateComputePipelines failed (" + std::to_string(r) + ")"; return false; }
        return true;
    }

    void BindBuffers(const Buf& a, const Buf& b, const Buf& c, const Buf& d)
    {
        VkDescriptorBufferInfo info[4] = {
            { a.buf, 0, VK_WHOLE_SIZE }, { b.buf, 0, VK_WHOLE_SIZE },
            { c.buf, 0, VK_WHOLE_SIZE }, { d.buf, 0, VK_WHOLE_SIZE }
        };
        VkWriteDescriptorSet writes[4] = {};
        for (uint32_t i = 0; i < 4; ++i)
            writes[i] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &info[i], nullptr };
        fn.vkUpdateDescriptorSets(device, 4, writes, 0, nullptr);
    }

    bool CopyBuffer(VkBuffer src, VkBuffer dst, VkDeviceSize bytes, VkFlags dstStage, VkFlags dstAccess)
    {
        fn.vkResetFences(device, 1, &fence);
        if (fn.vkResetCommandBuffer(cb, 0) != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr };
        if (fn.vkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) return false;
        VkBufferCopy region = { 0, 0, bytes };
        fn.vkCmdCopyBuffer(cb, src, dst, 1, &region);
        VkBufferMemoryBarrier bar = {
            VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_WRITE_BIT, dstAccess, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, dst, 0, bytes
        };
        fn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, dstStage, 0, 0, nullptr, 1, &bar, 0, nullptr);
        if (fn.vkEndCommandBuffer(cb) != VK_SUCCESS) return false;
        VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr };
        if (fn.vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS) return false;
        return fn.vkWaitForFences(device, 1, &fence, 1, 5000000000ull) == VK_SUCCESS;
    }

    bool Upload(Buf& dst, const void* src, size_t bytes)
    {
        Buf stg;
        if (!stg.Create(*this, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, true))
            return false;
        std::memcpy(stg.mapped, src, bytes);
        if (!stg.coherent) {
            VkMappedMemoryRange rng = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, stg.mem, 0, VK_WHOLE_SIZE };
            fn.vkFlushMappedMemoryRanges(device, 1, &rng);
        }
        return CopyBuffer(stg.buf, dst.buf, bytes, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    }

    bool Download(const Buf& src, void* dst, size_t bytes)
    {
        Buf stg;
        if (!stg.Create(*this, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, true))
            return false;
        if (!CopyBuffer(src.buf, stg.buf, bytes, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT)) return false;
        if (!stg.coherent) {
            VkMappedMemoryRange rng = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, stg.mem, 0, VK_WHOLE_SIZE };
            fn.vkInvalidateMappedMemoryRanges(device, 1, &rng);
        }
        std::memcpy(dst, stg.mapped, bytes);
        return true;
    }

    bool DispatchTimed(VkPipeline pipe, uint32_t gx, uint32_t gy, uint32_t gz, VkBuffer outBuf, VkDeviceSize outBytes,
                       double& outMs, uint64_t* outDt = nullptr)
    {
        fn.vkResetFences(device, 1, &fence);
        if (fn.vkResetCommandBuffer(cb, 0) != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr };
        if (fn.vkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) return false;
        fn.vkCmdResetQueryPool(cb, qp, 0, 2);
        fn.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        fn.vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout, 0, 1, &dset, 0, nullptr);
        fn.vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        fn.vkCmdDispatch(cb, gx, gy, gz);
        VkBufferMemoryBarrier toRead = {
            VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            outBuf, 0, outBytes
        };
        fn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                0, 0, nullptr, 1, &toRead, 0, nullptr);
        fn.vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
        if (fn.vkEndCommandBuffer(cb) != VK_SUCCESS) return false;

        LARGE_INTEGER q0, q1, qf;
        QueryPerformanceFrequency(&qf);
        QueryPerformanceCounter(&q0);
        VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr };
        if (fn.vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS) return false;
        if (fn.vkWaitForFences(device, 1, &fence, 1, 5000000000ull) != VK_SUCCESS) return false;
        QueryPerformanceCounter(&q1);

        outMs = (qf.QuadPart > 0 && q1.QuadPart > q0.QuadPart) ? double(q1.QuadPart - q0.QuadPart) * 1000.0 / double(qf.QuadPart) : 0.0;
        if (tsBits > 0) {
            uint64_t ts[2] = {};
            if (fn.vkGetQueryPoolResults(device, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                const uint64_t mask = (tsBits >= 64) ? ~0ull : ((1ull << tsBits) - 1ull);
                const uint64_t t0 = ts[0] & mask, t1 = ts[1] & mask;
                if (outDt) *outDt = (t1 > t0) ? (t1 - t0) : 0;
                if (t1 > t0) outMs = double(t1 - t0) * double(tsPeriod) * 1e-6;
            }
        }
        return true;
    }

    const VkCooperativeMatrixPropertiesKHR* FindProp(int32_t abType, int32_t prefC, int32_t altC) const
    {
        auto score = [](const VkCooperativeMatrixPropertiesKHR& p, int32_t targetC) -> int {
            int s = 0;
            if (p.CType == targetC) s += 1000000;
            if (p.MSize == 16 && p.NSize == 16 && p.KSize == 16) s += 100000;
            s += (int)(p.MSize * p.NSize * p.KSize);
            return s;
        };
        const VkCooperativeMatrixPropertiesKHR* best = nullptr;
        int bestScore = -1;
        for (const auto& p : matProps) {
            if (p.scope != VK_SCOPE_SUBGROUP_KHR) continue;
            if (p.AType != abType || p.BType != abType) continue;
            if (p.CType != p.ResultType) continue;
            if (p.CType != prefC && p.CType != altC) continue;
            const int sc = score(p, prefC);
            if (!best || sc > bestScore) { best = &p; bestScore = sc; }
        }
        return best;
    }
};

uint32_t NextLcg(uint32_t& s) { s = s * 1664525u + 1013904223u; return s >> 8; }

void RunVkCoopFormat(VkLab& lab, size_t vkIdx, TensorResult& res, const std::atomic<bool>* cancel)
{
    auto cancelled = [&] { return cancel && cancel->load(std::memory_order_relaxed); };
    if (cancelled()) { res.note = "cancelled"; return; }

    const VkCooperativeMatrixPropertiesKHR* prop = nullptr;
    if (vkIdx == 0) {
        if (!lab.hasF16 || !lab.has16BitStorage) { res.note = "shaderFloat16 / storageBuffer16BitAccess unsupported on " + lab.devName; return; }
        prop = lab.FindProp(VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR);
        if (!prop) { res.note = "no FP16 subgroup coopmat property on " + lab.devName; return; }
    } else if (vkIdx == 1) {
        if (!lab.hasBF16) { res.note = "VK_KHR_shader_bfloat16 coopmat unsupported on " + lab.devName; return; }
        prop = lab.FindProp(VK_COMPONENT_TYPE_BFLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_BFLOAT16_KHR);
        if (!prop) { res.note = "no BF16 subgroup coopmat property on " + lab.devName; return; }
    } else {
        if (!lab.hasI8 || !lab.has8BitStorage) { res.note = "shaderInt8 / storageBuffer8BitAccess unsupported on " + lab.devName; return; }
        prop = lab.FindProp(VK_COMPONENT_TYPE_SINT8_KHR, VK_COMPONENT_TYPE_SINT32_KHR, VK_COMPONENT_TYPE_SINT32_KHR);
        if (!prop) { res.note = "no INT8 subgroup coopmat property on " + lab.devName; return; }
    }

    const ElemKind kA = ToElemKind(prop->AType), kB = ToElemKind(prop->BType), kC = ToElemKind(prop->CType);
    uint32_t mulAddOps = (kA == ElemKind::I8) ? 0x0Fu : 0u; // MatrixA/B/C/ResultSignedComponentsKHR
    if (prop->saturatingAccumulation) mulAddOps |= 0x10u;   // SaturatingAccumulationKHR

    char shapeBuf[96];
    std::snprintf(shapeBuf, sizeof(shapeBuf), "OpCooperativeMatrixMulAddKHR %ux%ux%u (%s*%s+%s)",
                  prop->MSize, prop->NSize, prop->KSize, ElemLabel(kA), ElemLabel(kB), ElemLabel(kC));
    res.instruction = shapeBuf;

    const uint32_t mT = prop->MSize, nT = prop->NSize, kT = prop->KSize;
    const uint32_t mTot = ((64u + mT - 1u) / mT) * mT;
    const uint32_t nTot = ((64u + nT - 1u) / nT) * nT;
    const uint32_t kTot = ((128u + kT - 1u) / kT) * kT;

    CoopMatShaderDesc gd = { lab.spvVer, lab.subgroupSize, lab.subgroupSize, mT, nT, kT, mTot, nTot, kTot, 1, kA, kB, kC, mulAddOps };
    std::string pipeErr;
    VkPipeline gemmPipe = 0;
    if (!lab.CreatePipeline(BuildCoopMatGemmSpirv(gd), gemmPipe, pipeErr)) {
        res.note = pipeErr;
        return;
    }
    res.supported = true;
    char noteBuf[128];
    std::snprintf(noteBuf, sizeof(noteBuf), "%ux%ux%u subgroup coopmat (%s%s, Vulkan)",
                  mT, nT, kT, (kA == ElemKind::I8) ? "TOPS, " : "", lab.devName.c_str());
    res.note = noteBuf;

    // 1. Verification pass: D = A * B + C
    if (!cancelled()) {
        const size_t nA = (size_t)mTot * kTot, nB = (size_t)kTot * nTot, nC = (size_t)mTot * nTot;
        const size_t szA = nA * ElemBytes(kA), szB = nB * ElemBytes(kB), szC = nC * ElemBytes(kC);
        std::vector<double> refA(nA), refB(nB), refC(nC);
        std::vector<uint8_t> rawA(szA), rawB(szB), rawC(szC), rawD(szC);
        uint32_t rng = 54321u + (uint32_t)vkIdx * 7919u;

        auto fillInputs = [&](std::vector<uint8_t>& raw, std::vector<double>& ref, ElemKind k, double scale) {
            for (size_t idx = 0; idx < ref.size(); ++idx) {
                if (k == ElemKind::I8) {
                    const int8_t v = (int8_t)((int)(NextLcg(rng) % 65u) - 32);
                    std::memcpy(raw.data() + idx, &v, 1);
                    ref[idx] = (double)v;
                } else if (k == ElemKind::I32) {
                    const int32_t v = (int32_t)((int)(NextLcg(rng) % 2001u) - 1000);
                    std::memcpy(raw.data() + idx * 4, &v, 4);
                    ref[idx] = (double)v;
                } else if (k == ElemKind::F16) {
                    const float fv = (float)((int)(NextLcg(rng) % 4001u) - 2000) / (1000.0f * (float)scale);
                    const uint16_t h = FloatToFp16(fv);
                    std::memcpy(raw.data() + idx * 2, &h, 2);
                    ref[idx] = Fp16ToDouble(h);
                } else if (k == ElemKind::BF16) {
                    const float fv = (float)((int)(NextLcg(rng) % 4001u) - 2000) / (1000.0f * (float)scale);
                    const uint16_t b = FloatToBf16(fv);
                    std::memcpy(raw.data() + idx * 2, &b, 2);
                    ref[idx] = Bf16ToDouble(b);
                } else {
                    const float fv = (float)((int)(NextLcg(rng) % 4001u) - 2000) / 1000.0f;
                    std::memcpy(raw.data() + idx * 4, &fv, 4);
                    ref[idx] = (double)fv;
                }
            }
        };
        fillInputs(rawA, refA, kA, 1.0);
        fillInputs(rawB, refB, kB, 1.0);
        fillInputs(rawC, refC, kC, 1.0);

        VkLab::Buf dA, dB, dC, dD;
        const VkFlags devUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        const bool allocOk = dA.Create(lab, szA, devUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, false) &&
                             dB.Create(lab, szB, devUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, false) &&
                             dC.Create(lab, szC, devUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, false) &&
                             dD.Create(lab, szC, devUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, false);
        double gemmMs = 0.0;
        if (!allocOk || !lab.Upload(dA, rawA.data(), szA) || !lab.Upload(dB, rawB.data(), szB) || !lab.Upload(dC, rawC.data(), szC)) {
            res.note += "; verify upload failed";
            lab.fn.vkDestroyPipeline(lab.device, gemmPipe, nullptr);
            return;
        }
        lab.BindBuffers(dA, dB, dC, dD);
        if (!lab.DispatchTimed(gemmPipe, nTot / nT, mTot / mT, 1, dD.buf, szC, gemmMs) || !lab.Download(dD, rawD.data(), szC)) {
            res.note += "; verify dispatch/readback failed";
            lab.fn.vkDestroyPipeline(lab.device, gemmPipe, nullptr);
            return;
        }

        double maxErr = 0.0;
        for (uint32_t r = 0; r < mTot; ++r) {
            for (uint32_t c = 0; c < nTot; ++c) {
                double ref = refC[(size_t)r * nTot + c];
                double mag = std::fabs(ref);
                for (uint32_t k = 0; k < kTot; ++k) {
                    const double prod = refA[(size_t)r * kTot + k] * refB[(size_t)k * nTot + c];
                    ref += prod;
                    mag += std::fabs(prod);
                }
                double got = 0.0;
                const size_t idx = (size_t)r * nTot + c;
                if (kC == ElemKind::I32) { int32_t v; std::memcpy(&v, rawD.data() + idx * 4, 4); got = (double)v; }
                else if (kC == ElemKind::F16) { uint16_t h; std::memcpy(&h, rawD.data() + idx * 2, 2); got = Fp16ToDouble(h); }
                else if (kC == ElemKind::BF16) { uint16_t b; std::memcpy(&b, rawD.data() + idx * 2, 2); got = Bf16ToDouble(b); }
                else { float v; std::memcpy(&v, rawD.data() + idx * 4, 4); got = (double)v; }

                const double err = std::fabs(got - ref) / std::max(mag, 1e-30);
                if (std::isnan(err)) maxErr = 1e9; else maxErr = std::max(maxErr, err);
            }
        }
        res.maxRelErr = maxErr;
        const double tol = (kC == ElemKind::F32 || kC == ElemKind::I32) ? 1e-4 : 1e-2;
        res.verified = (maxErr <= tol);
        if (!res.verified) res.note += "; MISMATCH vs CPU reference";
    }
    lab.fn.vkDestroyPipeline(lab.device, gemmPipe, nullptr);
    if (cancelled()) { res.note += "; cancelled"; return; }

    // 2. Throughput pass: register-resident 8-accumulator coopmat loop in DEVICE_LOCAL buffers
    {
        const uint32_t sgPerWg = std::clamp(256u / lab.subgroupSize, 1u, 8u);
        const uint32_t wgSizeX = sgPerWg * lab.subgroupSize;
        const uint32_t numWg = 1024u;
        const size_t tileA = (size_t)mT * kT, tileB = (size_t)kT * nT, tileC = (size_t)mT * nT;
        const size_t szA = tileA * ElemBytes(kA), szB = tileB * ElemBytes(kB);
        const size_t szC = 8u * tileC * ElemBytes(kC), szOut = (size_t)numWg * sgPerWg * tileC * ElemBytes(kC);

        std::vector<uint8_t> initA(szA), initB(szB), initC(szC);
        uint32_t prng = 0xBEEFu + (uint32_t)vkIdx * 131u;
        auto fillTp = [&](std::vector<uint8_t>& buf, size_t count, ElemKind k, double amp) {
            for (size_t i = 0; i < count; ++i) {
                const int s = (NextLcg(prng) & 1u) ? 1 : -1;
                const double v = s * amp * (0.25 + (double)(NextLcg(prng) % 75u) / 100.0);
                if (k == ElemKind::I8) {
                    const int8_t iv = (int8_t)(s * (1 + (int)(NextLcg(prng) % 3u)));
                    std::memcpy(buf.data() + i, &iv, 1);
                } else if (k == ElemKind::I32) {
                    const int32_t iv = (int32_t)(s * (1 + (int)(NextLcg(prng) % 17u)));
                    std::memcpy(buf.data() + i * 4, &iv, 4);
                } else if (k == ElemKind::F16) {
                    const uint16_t h = FloatToFp16((float)v);
                    std::memcpy(buf.data() + i * 2, &h, 2);
                } else if (k == ElemKind::BF16) {
                    const uint16_t b = FloatToBf16((float)v);
                    std::memcpy(buf.data() + i * 2, &b, 2);
                } else {
                    const float fv = (float)v;
                    std::memcpy(buf.data() + i * 4, &fv, 4);
                }
            }
        };
        fillTp(initA, tileA, kA, 0.25);
        fillTp(initB, tileB, kB, 0.25);
        fillTp(initC, 8u * tileC, kC, 0.5);

        VkLab::Buf dA, dB, dC, dOut;
        const VkFlags devUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (!dA.Create(lab, szA, devUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, false) ||
            !dB.Create(lab, szB, devUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, false) ||
            !dC.Create(lab, szC, devUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, false) ||
            !dOut.Create(lab, szOut, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, false) ||
            !lab.Upload(dA, initA.data(), szA) || !lab.Upload(dB, initB.data(), szB) || !lab.Upload(dC, initC.data(), szC)) {
            res.note += "; throughput buffer setup failed";
            return;
        }
        lab.BindBuffers(dA, dB, dC, dOut);

        // Warmup with small iteration count to size the timed dispatch safely (< 25 ms)
        const uint32_t warmIters = 64u;
        CoopMatShaderDesc tdWarm = { lab.spvVer, wgSizeX, lab.subgroupSize, mT, nT, kT, mT, nT, kT, warmIters, kA, kB, kC, mulAddOps };
        VkPipeline warmPipe = 0;
        if (!lab.CreatePipeline(BuildCoopMatTpSpirv(tdWarm), warmPipe, pipeErr)) {
            res.note += "; throughput shader failed: " + pipeErr;
            return;
        }
        double warmMs = 0.0;
        const bool warmOk = lab.DispatchTimed(warmPipe, numWg, 1, 1, dOut.buf, szOut, warmMs);
        lab.fn.vkDestroyPipeline(lab.device, warmPipe, nullptr);
        if (!warmOk || cancelled()) { if (cancelled()) res.note += "; cancelled"; return; }

        uint32_t timedIters = 1024u;
        if (warmMs > 0.01) {
            const double target = (double)warmIters * (15.0 / warmMs);
            timedIters = (uint32_t)std::clamp(target, 256.0, 8192.0);
        }

        CoopMatShaderDesc td = { lab.spvVer, wgSizeX, lab.subgroupSize, mT, nT, kT, mT, nT, kT, timedIters, kA, kB, kC, mulAddOps };
        VkPipeline tpPipe = 0;
        if (!lab.CreatePipeline(BuildCoopMatTpSpirv(td), tpPipe, pipeErr)) {
            res.note += "; throughput shader failed: " + pipeErr;
            return;
        }
        double bestMs = 1e30;
        for (int rep = 0; rep < 3 && !cancelled(); ++rep) {
            double ms = 0.0;
            if (lab.DispatchTimed(tpPipe, numWg, 1, 1, dOut.buf, szOut, ms) && ms > 0.0 && rep > 0)
                bestMs = std::min(bestMs, ms);
        }
        lab.fn.vkDestroyPipeline(lab.device, tpPipe, nullptr);
        if (cancelled()) { res.note += "; cancelled"; return; }
        if (bestMs < 1e29 && bestMs > 0.0) {
            const double subgroups = (double)numWg * sgPerWg;
            const double mmas = subgroups * (double)timedIters * 8.0;
            res.tflops = 2.0 * (double)mT * (double)nT * (double)kT * mmas / (bestMs * 1e-3) / 1e12;
        }
    }
}

} // namespace vk_coop

} // namespace

const std::vector<TensorFormat>& TensorFormats() { return kFormats; }

std::vector<TensorResult> RunTensorLab() { return RunTensorLab(nullptr); }

std::vector<TensorResult> RunTensorLab(const std::atomic<bool>* cancel)
{
    std::vector<TensorResult> out(kFormats.size());
    const std::vector<Spec> specs = MakeSpecs();
    for (size_t i = 0; i < kCudaFormatCount; i++) {
        out[i].format = kFormats[i];
        out[i].instruction = std::string("mma.sync.aligned.") + specs[i].op;
    }
    for (size_t i = kCudaFormatCount; i < kFormats.size(); i++) {
        out[i].format = kFormats[i];
        out[i].instruction = "VK_KHR_cooperative_matrix";
    }

    {
        Lab lab;
        if (!lab.Init()) {
            for (size_t i = 0; i < kCudaFormatCount; i++) out[i].note = lab.error;
        } else {
            for (size_t i = 0; i < kCudaFormatCount; i++) {
                if (cancel && cancel->load(std::memory_order_relaxed)) break;
                RunFormat(lab, i, specs[i], out[i], cancel);
            }
        }
    }

    if (!cancel || !cancel->load(std::memory_order_relaxed)) {
        vk_coop::VkLab vkl;
        if (!vkl.Init()) {
            for (size_t i = kCudaFormatCount; i < kFormats.size(); i++) out[i].note = vkl.error;
        } else {
            for (size_t i = kCudaFormatCount; i < kFormats.size(); i++) {
                if (cancel && cancel->load(std::memory_order_relaxed)) break;
                vk_coop::RunVkCoopFormat(vkl, i - kCudaFormatCount, out[i], cancel);
            }
        }
    }
    return out;
}

static FILE* g_tlog = nullptr;
static void TOut(const char* fmt, ...)
{
    va_list a; va_start(a, fmt); std::vprintf(fmt, a); va_end(a);
    if (g_tlog) { va_start(a, fmt); std::vfprintf(g_tlog, fmt, a); va_end(a); }
}

int RunTensorLabSelfTest()
{
    wchar_t exe[MAX_PATH];
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    std::wstring logPath(exe);
    logPath = logPath.substr(0, logPath.find_last_of(L'\\') + 1) + L"tensorlab.txt";
    _wfopen_s(&g_tlog, logPath.c_str(), L"w");
    if (AttachConsole(ATTACH_PARENT_PROCESS) || AllocConsole()) {
        FILE* f;
        freopen_s(&f, "CONOUT$", "w", stdout);
    }
    TOut("Low-Precision Lab (tensor-core mma, FP32 accumulate)\n");
    const std::vector<TensorResult> res = RunTensorLab();
    int bad = 0, supported = 0;
    for (const TensorResult& r : res) {
        TOut("%-9s %2d-bit  %-9s %8.1f TFLOPS  verified=%-3s maxRelErr=%.2e  %s\n    %s\n",
             r.format.name, r.format.bits, r.supported ? "supported" : "UNSUPP", r.tflops,
             r.verified ? "yes" : "no", r.maxRelErr, r.note.c_str(), r.instruction.c_str());
        if (r.supported) { supported++; if (!r.verified) bad++; }
    }
    TOut("\n%d of %zu formats supported, %d failed verification\n", supported, res.size(), bad);
    if (g_tlog) { fclose(g_tlog); g_tlog = nullptr; }
    return bad ? 1 : 0;
}
