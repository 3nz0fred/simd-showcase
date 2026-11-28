// Low-Precision Lab: warp-level tensor-core `mma.sync` in every format the GPU
// accepts (TF32..FP4), via the CUDA driver API + hand-written PTX (no toolkit).
// Each format is its own PTX module so one driver rejection doesn't stop the rest.
// Fragment layout (lane = 4*g + t, K = instruction K, epr = elements per 32-bit reg):
//   A reg i (0..3): row g + 8*(i&1), k = epr*t + (K/2)*(i>>1) + e
//   B reg i (0..1): k = epr*t + (K/2)*i + e, col g
//   C reg i (0..3): row g + 8*(i>>1), col 2*t + (i&1)
// The verification GEMM has the host pre-pack fragments in that order.
#include "tensor_lab.h"

#include <windows.h>
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using CUresult = int;
using CUdevice = int;
using CUdeviceptr = unsigned long long;
struct CUctx_st; struct CUmod_st; struct CUfunc_st; struct CUevent_st;
using CUcontext = CUctx_st*; using CUmodule = CUmod_st*; using CUfunction = CUfunc_st*; using CUevent = CUevent_st*;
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
    CUresult (__stdcall* cuCtxSynchronize)();
    CUresult (__stdcall* cuModuleLoadDataEx)(CUmodule*, const void*, unsigned, int*, void**);
    CUresult (__stdcall* cuModuleUnload)(CUmodule);
    CUresult (__stdcall* cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
    CUresult (__stdcall* cuMemAlloc)(CUdeviceptr*, size_t);
    CUresult (__stdcall* cuMemFree)(CUdeviceptr);
    CUresult (__stdcall* cuMemcpyHtoD)(CUdeviceptr, const void*, size_t);
    CUresult (__stdcall* cuMemcpyDtoH)(void*, CUdeviceptr, size_t);
    CUresult (__stdcall* cuEventCreate)(CUevent*, unsigned);
    CUresult (__stdcall* cuEventDestroy)(CUevent);
    CUresult (__stdcall* cuEventRecord)(CUevent, void*);
    CUresult (__stdcall* cuEventSynchronize)(CUevent);
    CUresult (__stdcall* cuEventElapsedTime)(float*, CUevent, CUevent);
    CUresult (__stdcall* cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                         unsigned, void*, void**, void**);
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
};

enum Mode { kIeee = 0, kE4M3 = 1, kFinite = 2, kTf32 = 3 };
struct Attempt { const char* ver; const char* target; };

struct Spec {
    int K, cbits, shift, e, m, bias, mode;
    const char* op;
    bool scaled;
    uint32_t sa, sb;
    double scaleMul;
    std::vector<Attempt> attempts;
};

const std::vector<Attempt> kA80  = { { "7.0", "sm_80" } };
const std::vector<Attempt> kA89  = { { "8.4", "sm_89" }, { "8.7", "sm_120" } };
const std::vector<Attempt> kA120 = { { "8.7", "sm_120a" }, { "8.8", "sm_120a" }, { "9.0", "sm_120a" },
                                     { "9.1", "sm_120a" }, { "9.2", "sm_120a" }, { "8.7", "sm_100a" } };

std::vector<Spec> MakeSpecs()
{
    std::vector<Spec> s(kFormats.size());
    s[0] = { 8, 32, 0, 8, 10, 127, kTf32, "m16n8k8.row.col.f32.tf32.tf32.f32", false, 0, 0, 1, kA80 };
    s[1] = { 16, 16, 0, 5, 10, 15, kIeee, "m16n8k16.row.col.f32.f16.f16.f32", false, 0, 0, 1, kA80 };
    s[2] = { 16, 16, 0, 8, 7, 127, kIeee, "m16n8k16.row.col.f32.bf16.bf16.f32", false, 0, 0, 1, kA80 };
    s[3] = { 32, 8, 0, 4, 3, 7, kE4M3, "m16n8k32.row.col.f32.e4m3.e4m3.f32", false, 0, 0, 1, kA89 };
    s[4] = { 32, 8, 0, 5, 2, 15, kIeee, "m16n8k32.row.col.f32.e5m2.e5m2.f32", false, 0, 0, 1, kA89 };
    s[5] = { 32, 8, 0, 3, 2, 3, kFinite, "m16n8k32.row.col.kind::f8f6f4.f32.e3m2.e3m2.f32", false, 0, 0, 1, kA120 };
    s[6] = { 32, 8, 0, 2, 3, 1, kFinite, "m16n8k32.row.col.kind::f8f6f4.f32.e2m3.e2m3.f32", false, 0, 0, 1, kA120 };
    s[7] = { 32, 8, 2, 2, 1, 1, kFinite, "m16n8k32.row.col.kind::f8f6f4.f32.e2m1.e2m1.f32", false, 0, 0, 1, kA120 };
    s[8] = { 64, 4, 0, 2, 1, 1, kFinite,
             "m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0",
             true, 0x80808080u, 0x7F7F7F7Fu, 2.0, kA120 };
    s[9] = { 64, 4, 0, 2, 1, 1, kFinite,
             "m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3",
             true, 0x40404040u, 0x38383838u, 2.0, kA120 };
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
    const std::string extra = sp.scaled ? ", %sa, {%bid, %tid2}, %sb, {%bid, %tid2}" : "";
    p += ".visible .entry tp(.param .u64 pOut, .param .u32 pIters, .param .u32 pZero, .param .u32 pPatA,\n"
         "    .param .u32 pPatB, .param .u32 pSa, .param .u32 pSb)\n{\n"
         "    .reg .pred %p<2>;\n    .reg .b32 %r<8>;\n    .reg .b32 %a<4>;\n    .reg .b32 %b<2>;\n"
         "    .reg .b32 %sa, %sb;\n    .reg .b16 %bid, %tid2;\n    .reg .f32 %f<32>;\n    .reg .f32 %s<4>;\n"
         "    .reg .b64 %rd<4>;\n"
         "    ld.param.u64 %rd0, [pOut];\n    cvta.to.global.u64 %rd0, %rd0;\n"
         "    ld.param.u32 %r0, [pIters];\n    ld.param.u32 %r1, [pZero];\n"
         "    ld.param.u32 %r2, [pPatA];\n    ld.param.u32 %r3, [pPatB];\n"
         "    ld.param.u32 %sa, [pSa];\n    ld.param.u32 %sb, [pSb];\n"
         "    mov.b16 %bid, 0;\n    mov.b16 %tid2, 0;\n"
         "    mov.u32 %r4, %tid.x;\n    and.b32 %r4, %r4, %r1;\n"
         "    or.b32 %a0, %r2, %r4;\n    or.b32 %a1, %r2, %r4;\n    or.b32 %a2, %r2, %r4;\n    or.b32 %a3, %r2, %r4;\n"
         "    or.b32 %b0, %r3, %r4;\n    or.b32 %b1, %r3, %r4;\n";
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
         "    .param .u32 pSa, .param .u32 pSb)\n{\n"
         "    .reg .pred %p<2>;\n    .reg .b32 %r<8>;\n    .reg .b32 %a<4>;\n    .reg .b32 %b<2>;\n"
         "    .reg .b32 %sa, %sb;\n    .reg .b16 %bid, %tid2;\n    .reg .f32 %c<4>;\n    .reg .b64 %rd<10>;\n"
         "    ld.param.u64 %rd0, [pA];\n    cvta.to.global.u64 %rd0, %rd0;\n"
         "    ld.param.u64 %rd1, [pB];\n    cvta.to.global.u64 %rd1, %rd1;\n"
         "    ld.param.u64 %rd2, [pC];\n    cvta.to.global.u64 %rd2, %rd2;\n"
         "    ld.param.u32 %r3, [pKs];\n    ld.param.u32 %sa, [pSa];\n    ld.param.u32 %sb, [pSb];\n"
         "    mov.b16 %bid, 0;\n    mov.b16 %tid2, 0;\n"
         "    mov.u32 %r0, %tid.x;\n    mov.u32 %r1, %ctaid.x;\n    mov.u32 %r2, %ctaid.y;\n"
         "    mul.lo.u32 %r4, %r2, %r3;\n    mul.wide.u32 %rd3, %r4, 512;\n    add.s64 %rd0, %rd0, %rd3;\n"
         "    mul.wide.u32 %rd3, %r0, 16;\n    add.s64 %rd0, %rd0, %rd3;\n"
         "    mul.lo.u32 %r4, %r1, %r3;\n    mul.wide.u32 %rd3, %r4, 256;\n    add.s64 %rd1, %rd1, %rd3;\n"
         "    mul.wide.u32 %rd3, %r0, 8;\n    add.s64 %rd1, %rd1, %rd3;\n"
         "    mov.f32 %c0, 0f00000000;\n    mov.f32 %c1, 0f00000000;\n    mov.f32 %c2, 0f00000000;\n    mov.f32 %c3, 0f00000000;\n"
         "$G:\n"
         "    ld.global.v4.u32 {%a0,%a1,%a2,%a3}, [%rd0];\n    ld.global.v2.u32 {%b0,%b1}, [%rd1];\n";
    snprintf(buf, sizeof buf, "    mma.sync.aligned.%s {%%c0,%%c1,%%c2,%%c3}, {%%a0,%%a1,%%a2,%%a3}, {%%b0,%%b1}, {%%c0,%%c1,%%c2,%%c3}%s;\n",
             sp.op, extra.c_str());
    p += buf;
    p += "    add.s64 %rd0, %rd0, 512;\n    add.s64 %rd1, %rd1, 256;\n"
         "    sub.u32 %r3, %r3, 1;\n    setp.ne.u32 %p0, %r3, 0;\n    @%p0 bra $G;\n"
         "    mad.lo.u32 %r4, %r2, 8, %r1;\n    mul.wide.u32 %rd3, %r4, 512;\n    add.s64 %rd2, %rd2, %rd3;\n"
         "    mul.wide.u32 %rd3, %r0, 16;\n    add.s64 %rd2, %rd2, %rd3;\n"
         "    st.global.v4.f32 [%rd2], {%c0,%c1,%c2,%c3};\n    ret;\n}\n";
    return p;
}

struct Lab {
    HMODULE lib = nullptr;
    Api api = {};
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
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
        lib = LoadLibraryW(L"nvcuda.dll");
        if (!lib) { error = "No NVIDIA driver (nvcuda.dll not found)"; return false; }
        if (!(Load(api.cuInit, "cuInit") && Load(api.cuDeviceGet, "cuDeviceGet") &&
              Load(api.cuDeviceGetName, "cuDeviceGetName") && Load(api.cuDeviceGetAttribute, "cuDeviceGetAttribute") &&
              Load(api.cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain") &&
              Load(api.cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2") &&
              Load(api.cuCtxSetCurrent, "cuCtxSetCurrent") && Load(api.cuCtxSynchronize, "cuCtxSynchronize") &&
              Load(api.cuModuleLoadDataEx, "cuModuleLoadDataEx") && Load(api.cuModuleUnload, "cuModuleUnload") &&
              Load(api.cuModuleGetFunction, "cuModuleGetFunction") &&
              Load(api.cuMemAlloc, "cuMemAlloc_v2") && Load(api.cuMemFree, "cuMemFree_v2") &&
              Load(api.cuMemcpyHtoD, "cuMemcpyHtoD_v2") && Load(api.cuMemcpyDtoH, "cuMemcpyDtoH_v2") &&
              Load(api.cuEventCreate, "cuEventCreate") && Load(api.cuEventDestroy, "cuEventDestroy_v2") &&
              Load(api.cuEventRecord, "cuEventRecord") && Load(api.cuEventSynchronize, "cuEventSynchronize") &&
              Load(api.cuEventElapsedTime, "cuEventElapsedTime") && Load(api.cuLaunchKernel, "cuLaunchKernel")))
            return false;
        if (api.cuInit(0) != CUDA_SUCCESS) { error = "cuInit failed (no usable NVIDIA GPU)"; return false; }
        if (api.cuDeviceGet(&dev, 0) != CUDA_SUCCESS) { error = "No CUDA device"; return false; }
        api.cuDeviceGetAttribute(&smCount, 16, dev);
        if (api.cuDevicePrimaryCtxRetain(&ctx, dev) != CUDA_SUCCESS) { error = "No CUDA context"; ctx = nullptr; return false; }
        api.cuCtxSetCurrent(ctx);
        return true;
    }

    ~Lab() { if (ctx && api.cuDevicePrimaryCtxRelease) api.cuDevicePrimaryCtxRelease(dev); }

    bool LoadModule(const Spec& sp, CUmodule& mod, std::string& note, std::string& used)
    {
        std::string lastLog;
        for (const Attempt& at : sp.attempts) {
            const std::string ptx = MakePtx(sp, at);
            char log[4096] = {};
            int opts[] = { CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES };
            void* vals[] = { log, (void*)(uintptr_t)sizeof(log) };
            mod = nullptr;
            const CUresult r = api.cuModuleLoadDataEx(&mod, ptx.c_str(), 2, opts, vals);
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

void RunFormat(Lab& lab, size_t idx, const Spec& sp, TensorResult& res)
{
    Api& api = lab.api;
    CUmodule mod = nullptr;
    std::string used;
    if (!lab.LoadModule(sp, mod, res.note, used)) return;
    CUfunction fTp = nullptr, fGemm = nullptr;
    if (api.cuModuleGetFunction(&fTp, mod, "tp") != CUDA_SUCCESS || api.cuModuleGetFunction(&fGemm, mod, "gemm") != CUDA_SUCCESS) {
        res.note = "kernel entry points missing"; api.cuModuleUnload(mod); return;
    }
    res.supported = true;
    res.note = used;

    CodePool pool; pool.Build(sp);
    if (sp.mode == kTf32) pool.one = 0x3F800000u;

    {
        const int M = 64, N = 64, K = 128, ks = K / sp.K, epr = 32 / sp.cbits;
        const uint32_t cmask = sp.cbits >= 32 ? 0xFFFFFFFFu : ((1u << sp.cbits) - 1);
        std::vector<uint32_t> A((size_t)M * K), B((size_t)K * N);
        uint32_t rng = 12345u + (uint32_t)idx * 977u;
        for (auto& c : A) c = pool.Pick(rng, sp);
        for (auto& c : B) c = pool.Pick(rng, sp);
        auto pack = [&](auto&& code) {
            uint32_t r = 0;
            for (int e = 0; e < epr; e++) r |= ((code(e) << sp.shift) & cmask) << (e * sp.cbits);
            return r;
        };
        std::vector<uint32_t> Af((size_t)(M / 16) * ks * 32 * 4), Bf((size_t)(N / 8) * ks * 32 * 2);
        for (int mt = 0; mt < M / 16; mt++) for (int s = 0; s < ks; s++) for (int lane = 0; lane < 32; lane++) {
            const int g = lane >> 2, t = lane & 3;
            for (int i = 0; i < 4; i++) {
                const int row = mt * 16 + g + 8 * (i & 1);
                const int kb = s * sp.K + epr * t + (sp.K / 2) * (i >> 1);
                Af[(((size_t)mt * ks + s) * 32 + lane) * 4 + i] = pack([&](int e) { return A[(size_t)row * K + kb + e]; });
            }
        }
        for (int nt = 0; nt < N / 8; nt++) for (int s = 0; s < ks; s++) for (int lane = 0; lane < 32; lane++) {
            const int g = lane >> 2, t = lane & 3;
            for (int i = 0; i < 2; i++) {
                const int kb = s * sp.K + epr * t + (sp.K / 2) * i, col = nt * 8 + g;
                Bf[(((size_t)nt * ks + s) * 32 + lane) * 2 + i] = pack([&](int e) { return B[(size_t)(kb + e) * N + col]; });
            }
        }
        std::vector<float> Cf((size_t)(M / 16) * (N / 8) * 32 * 4, -1.0f);
        Dev dA(api), dB(api), dC(api);
        if (!dA.Alloc(Af.size() * 4) || !dB.Alloc(Bf.size() * 4) || !dC.Alloc(Cf.size() * 4)) {
            res.note += "; verify: alloc failed"; api.cuModuleUnload(mod); return;
        }
        api.cuMemcpyHtoD(dA.p, Af.data(), Af.size() * 4);
        api.cuMemcpyHtoD(dB.p, Bf.data(), Bf.size() * 4);
        unsigned uks = ks, usa = sp.sa, usb = sp.sb;
        void* args[] = { &dA.p, &dB.p, &dC.p, &uks, &usa, &usb };
        const CUresult lr = api.cuLaunchKernel(fGemm, N / 8, M / 16, 1, 32, 1, 1, 0, nullptr, args, nullptr);
        const CUresult sr = api.cuCtxSynchronize();
        if (lr != CUDA_SUCCESS || sr != CUDA_SUCCESS) {
            res.note += "; verify launch failed (" + std::to_string(lr) + "/" + std::to_string(sr) + ")";
            api.cuModuleUnload(mod); return;
        }
        api.cuMemcpyDtoH(Cf.data(), dC.p, Cf.size() * 4);
        double maxErr = 0;
        for (int mt = 0; mt < M / 16; mt++) for (int nt = 0; nt < N / 8; nt++) for (int lane = 0; lane < 32; lane++) {
            const int g = lane >> 2, t = lane & 3;
            for (int i = 0; i < 4; i++) {
                const int row = mt * 16 + g + 8 * (i >> 1), col = nt * 8 + 2 * t + (i & 1);
                double ref = 0, mag = 0;
                for (int k = 0; k < K; k++) {
                    bool f; const double a = Decode(A[(size_t)row * K + k], sp, f), b = Decode(B[(size_t)k * N + col], sp, f);
                    ref += a * b; mag += std::fabs(a * b);
                }
                ref *= sp.scaleMul; mag *= sp.scaleMul;
                const double got = Cf[((size_t)(mt * (N / 8) + nt) * 32 + lane) * 4 + i];
                const double err = std::fabs(got - ref) / std::max(mag, 1e-30);
                if (std::isnan(err)) maxErr = 1e9; else maxErr = std::max(maxErr, err);
            }
        }
        res.maxRelErr = maxErr;
        res.verified = maxErr <= 5e-5;
        if (!res.verified) res.note += "; MISMATCH vs CPU reference";
    }

    {
        const unsigned blocks = (unsigned)std::max(lab.smCount, 1) * 2, threads = 512;
        Dev dOut(api);
        if (!dOut.Alloc((size_t)blocks * threads * 4)) { api.cuModuleUnload(mod); return; }
        const uint32_t pat = Replicate(pool.one << sp.shift, sp.cbits);
        unsigned zero = 0, patA = pat, patB = pat, usa = sp.sa, usb = sp.sb;
        CUevent e0 = nullptr, e1 = nullptr;
        api.cuEventCreate(&e0, 0); api.cuEventCreate(&e1, 0);
        double best = 1e30;
        const unsigned kIters = 16384;
        for (int rep = 0; rep < 3; rep++) {
            unsigned iters = rep == 0 ? 64 : kIters;
            void* args[] = { &dOut.p, &iters, &zero, &patA, &patB, &usa, &usb };
            api.cuEventRecord(e0, nullptr);
            const CUresult lr = api.cuLaunchKernel(fTp, blocks, 1, 1, threads, 1, 1, 0, nullptr, args, nullptr);
            api.cuEventRecord(e1, nullptr);
            if (lr != CUDA_SUCCESS || api.cuEventSynchronize(e1) != CUDA_SUCCESS) { res.note += "; throughput launch failed"; break; }
            float ms = 0; api.cuEventElapsedTime(&ms, e0, e1);
            if (rep > 0) best = std::min(best, (double)ms);
        }
        if (best < 1e29) {
            const double warps = (double)blocks * (threads / 32), mmas = warps * kIters * 8;
            res.tflops = 2.0 * 16 * 8 * sp.K * mmas / (best * 1e-3) / 1e12;
        }
        api.cuEventDestroy(e0); api.cuEventDestroy(e1);
    }
    api.cuModuleUnload(mod);
}

} // namespace

const std::vector<TensorFormat>& TensorFormats() { return kFormats; }

std::vector<TensorResult> RunTensorLab()
{
    std::vector<TensorResult> out(kFormats.size());
    const std::vector<Spec> specs = MakeSpecs();
    for (size_t i = 0; i < kFormats.size(); i++) {
        out[i].format = kFormats[i];
        out[i].instruction = std::string("mma.sync.aligned.") + specs[i].op;
    }
    Lab lab;
    if (!lab.Init()) {
        for (auto& r : out) r.note = lab.error;
        return out;
    }
    for (size_t i = 0; i < kFormats.size(); i++) RunFormat(lab, i, specs[i], out[i]);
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
