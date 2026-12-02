// CUDA backend with no CUDA toolkit dependency: nvcuda.dll ships with every
// NVIDIA driver, so we load it at runtime, hand it hand-written PTX (NVIDIA's
// virtual GPU assembly) and let the driver JIT-compile it for whatever GPU is
// installed. If there's no NVIDIA driver the tier simply reports unsupported.
#include "gpu_backend.h"
#include "cuda_cache.h"

#include <windows.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

// One kernel per precision. Threads are 16x16 blocks, one pixel each.
const char* kPtx = R"(
.version 7.0
.target sm_52
.address_size 64

.visible .entry mandel_f32(
    .param .u64 p_out, .param .f32 p_cx, .param .f32 p_cy, .param .f32 p_scale,
    .param .u32 p_width, .param .u32 p_height, .param .u32 p_maxIter)
{
    .reg .pred  %p<4>;
    .reg .b32   %r<12>;
    .reg .f32   %f<16>;
    .reg .b64   %rd<4>;

    ld.param.u64    %rd1, [p_out];
    cvta.to.global.u64 %rd1, %rd1;
    ld.param.f32    %f1, [p_cx];
    ld.param.f32    %f2, [p_cy];
    ld.param.f32    %f3, [p_scale];
    ld.param.u32    %r1, [p_width];
    ld.param.u32    %r2, [p_height];
    ld.param.u32    %r3, [p_maxIter];

    mov.u32         %r4, %ctaid.x;
    mov.u32         %r5, %ntid.x;
    mov.u32         %r6, %tid.x;
    mad.lo.u32      %r7, %r4, %r5, %r6;          // x
    mov.u32         %r4, %ctaid.y;
    mov.u32         %r5, %ntid.y;
    mov.u32         %r6, %tid.y;
    mad.lo.u32      %r8, %r4, %r5, %r6;          // y
    setp.ge.u32     %p1, %r7, %r1;
    setp.ge.u32     %p2, %r8, %r2;
    or.pred         %p1, %p1, %p2;
    @%p1 bra        $F_EXIT;

    cvt.rn.f32.u32  %f4, %r7;
    cvt.rn.f32.u32  %f5, %r1;
    mul.rn.f32      %f5, %f5, 0f3F000000;        // width * 0.5
    sub.rn.f32      %f4, %f4, %f5;
    fma.rn.f32      %f6, %f4, %f3, %f1;          // cr = cx + (x - w/2) * scale
    cvt.rn.f32.u32  %f4, %r8;
    cvt.rn.f32.u32  %f5, %r2;
    mul.rn.f32      %f5, %f5, 0f3F000000;
    sub.rn.f32      %f4, %f5, %f4;               // (h/2 - y)
    fma.rn.f32      %f7, %f4, %f3, %f2;          // ci = cy - (y - h/2) * scale

    mov.f32         %f8, 0f00000000;             // zr
    mov.f32         %f9, 0f00000000;             // zi
    mov.u32         %r9, 0;                      // i
$F_LOOP:
    setp.ge.u32     %p3, %r9, %r3;
    @%p3 bra        $F_DONE;
    mul.rn.f32      %f10, %f8, %f8;              // zr^2
    mul.rn.f32      %f11, %f9, %f9;              // zi^2
    add.rn.f32      %f12, %f10, %f11;
    setp.gt.f32     %p3, %f12, 0f40800000;       // > 4.0
    @%p3 bra        $F_DONE;
    add.rn.f32      %f13, %f8, %f8;              // 2*zr
    fma.rn.f32      %f9, %f13, %f9, %f7;         // zi = 2*zr*zi + ci
    sub.rn.f32      %f14, %f10, %f11;
    add.rn.f32      %f8, %f14, %f6;              // zr = zr^2 - zi^2 + cr
    add.u32         %r9, %r9, 1;
    bra             $F_LOOP;
$F_DONE:
    mad.lo.u32      %r10, %r8, %r1, %r7;         // y * width + x
    mul.wide.u32    %rd2, %r10, 4;
    add.s64         %rd3, %rd1, %rd2;
    st.global.u32   [%rd3], %r9;
$F_EXIT:
    ret;
}

.visible .entry mandel_f64(
    .param .u64 p_out, .param .f64 p_cx, .param .f64 p_cy, .param .f64 p_scale,
    .param .u32 p_width, .param .u32 p_height, .param .u32 p_maxIter)
{
    .reg .pred  %p<4>;
    .reg .b32   %r<12>;
    .reg .f64   %fd<16>;
    .reg .b64   %rd<4>;

    ld.param.u64    %rd1, [p_out];
    cvta.to.global.u64 %rd1, %rd1;
    ld.param.f64    %fd1, [p_cx];
    ld.param.f64    %fd2, [p_cy];
    ld.param.f64    %fd3, [p_scale];
    ld.param.u32    %r1, [p_width];
    ld.param.u32    %r2, [p_height];
    ld.param.u32    %r3, [p_maxIter];

    mov.u32         %r4, %ctaid.x;
    mov.u32         %r5, %ntid.x;
    mov.u32         %r6, %tid.x;
    mad.lo.u32      %r7, %r4, %r5, %r6;
    mov.u32         %r4, %ctaid.y;
    mov.u32         %r5, %ntid.y;
    mov.u32         %r6, %tid.y;
    mad.lo.u32      %r8, %r4, %r5, %r6;
    setp.ge.u32     %p1, %r7, %r1;
    setp.ge.u32     %p2, %r8, %r2;
    or.pred         %p1, %p1, %p2;
    @%p1 bra        $D_EXIT;

    cvt.rn.f64.u32  %fd4, %r7;
    cvt.rn.f64.u32  %fd5, %r1;
    mul.rn.f64      %fd5, %fd5, 0d3FE0000000000000;
    sub.rn.f64      %fd4, %fd4, %fd5;
    fma.rn.f64      %fd6, %fd4, %fd3, %fd1;
    cvt.rn.f64.u32  %fd4, %r8;
    cvt.rn.f64.u32  %fd5, %r2;
    mul.rn.f64      %fd5, %fd5, 0d3FE0000000000000;
    sub.rn.f64      %fd4, %fd5, %fd4;
    fma.rn.f64      %fd7, %fd4, %fd3, %fd2;

    mov.f64         %fd8, 0d0000000000000000;
    mov.f64         %fd9, 0d0000000000000000;
    mov.u32         %r9, 0;
$D_LOOP:
    setp.ge.u32     %p3, %r9, %r3;
    @%p3 bra        $D_DONE;
    mul.rn.f64      %fd10, %fd8, %fd8;
    mul.rn.f64      %fd11, %fd9, %fd9;
    add.rn.f64      %fd12, %fd10, %fd11;
    setp.gt.f64     %p3, %fd12, 0d4010000000000000;
    @%p3 bra        $D_DONE;
    add.rn.f64      %fd13, %fd8, %fd8;
    fma.rn.f64      %fd9, %fd13, %fd9, %fd7;
    sub.rn.f64      %fd14, %fd10, %fd11;
    add.rn.f64      %fd8, %fd14, %fd6;
    add.u32         %r9, %r9, 1;
    bra             $D_LOOP;
$D_DONE:
    mad.lo.u32      %r10, %r8, %r1, %r7;
    mul.wide.u32    %rd2, %r10, 4;
    add.s64         %rd3, %rd1, %rd2;
    st.global.u32   [%rd3], %r9;
$D_EXIT:
    ret;
}
)";

// ---- Low-precision kernels, generated as text (one module per precision) ----
// Lines of the form ADD(d,a,b) / SUB / MUL / FMA(d,a,b,c) / RND(f) are expanded
// per format by ExpandMacros.
const char* kPackedBody = R"(
.visible .entry mandel_lp(
    .param .u64 p_out, .param .f32 p_cx, .param .f32 p_cy, .param .f32 p_scale,
    .param .u32 p_width, .param .u32 p_height, .param .u32 p_maxIter)
{
    .reg .pred  %p<6>;
    .reg .b32   %r<24>;
    .reg .f32   %f<16>;
    .reg .b64   %rd<4>;
    .reg .b16   %hl, %hh;
    .reg .b32   %cr, %ci, %zr, %zi, %zr2, %zi2, %mg, %t1, %t2, %one, %nzero, %mone;

    ld.param.u64    %rd1, [p_out];
    cvta.to.global.u64 %rd1, %rd1;
    ld.param.f32    %f1, [p_cx];
    ld.param.f32    %f2, [p_cy];
    ld.param.f32    %f3, [p_scale];
    ld.param.u32    %r1, [p_width];
    ld.param.u32    %r2, [p_height];
    ld.param.u32    %r3, [p_maxIter];

    mov.u32         %r4, %ctaid.x;
    mov.u32         %r5, %ntid.x;
    mov.u32         %r6, %tid.x;
    mad.lo.u32      %r7, %r4, %r5, %r6;
    shl.b32         %r7, %r7, 1;                 // x0 = 2 * thread
    mov.u32         %r4, %ctaid.y;
    mov.u32         %r5, %ntid.y;
    mov.u32         %r6, %tid.y;
    mad.lo.u32      %r8, %r4, %r5, %r6;          // y
    setp.ge.u32     %p1, %r7, %r1;
    setp.ge.u32     %p2, %r8, %r2;
    or.pred         %p1, %p1, %p2;
    @%p1 bra        $P_EXIT;

    cvt.rn.f32.u32  %f5, %r1;
    mul.rn.f32      %f5, %f5, 0f3F000000;        // width * 0.5
    cvt.rn.f32.u32  %f4, %r7;
    sub.rn.f32      %f4, %f4, %f5;
    fma.rn.f32      %f6, %f4, %f3, %f1;          // cr0
    add.u32         %r10, %r7, 1;
    cvt.rn.f32.u32  %f4, %r10;
    sub.rn.f32      %f4, %f4, %f5;
    fma.rn.f32      %f10, %f4, %f3, %f1;         // cr1
    cvt.rn.f32.u32  %f4, %r8;
    cvt.rn.f32.u32  %f5, %r2;
    mul.rn.f32      %f5, %f5, 0f3F000000;
    sub.rn.f32      %f4, %f5, %f4;
    fma.rn.f32      %f7, %f4, %f3, %f2;          // ci
    PACKCOORDS

    mov.b32         %zr, 0;
    mov.b32         %zi, 0;
    mov.b32         %one, ONEBITS;
    mov.b32         %mone, MONEBITS;
    mov.b32         %nzero, NZEROBITS;
    mov.u32         %r11, 1;                     // lane 0 active
    mov.u32         %r12, 1;                     // lane 1 active
    mov.u32         %r14, 0;                     // count 0
    mov.u32         %r15, 0;                     // count 1
    mov.u32         %r9, 0;                      // i
$P_LOOP:
    setp.ge.u32     %p3, %r9, %r3;
    @%p3 bra        $P_DONE;
    MUL(%zr2, %zr, %zr)
    MUL(%zi2, %zi, %zi)
    ADD(%mg, %zr2, %zi2)
    UNPACKMAG
    setp.gtu.f32    %p4, %f11, 0f40800000;       // > 4.0 (or NaN)
    setp.gtu.f32    %p5, %f12, 0f40800000;
    @%p4 mov.u32    %r11, 0;
    @%p5 mov.u32    %r12, 0;
    or.b32          %r13, %r11, %r12;
    setp.eq.u32     %p3, %r13, 0;
    @%p3 bra        $P_DONE;
    add.u32         %r14, %r14, %r11;
    add.u32         %r15, %r15, %r12;
    ADD(%t1, %zr, %zr)
    FMA(%zi, %t1, %zi, %ci)
    SUB(%t2, %zr2, %zi2)
    ADD(%zr, %t2, %cr)
    add.u32         %r9, %r9, 1;
    bra             $P_LOOP;
$P_DONE:
    mad.lo.u32      %r10, %r8, %r1, %r7;         // y * width + x0
    mul.wide.u32    %rd2, %r10, 4;
    add.s64         %rd3, %rd1, %rd2;
    st.global.u32   [%rd3], %r14;
    add.u32         %r10, %r7, 1;
    setp.ge.u32     %p1, %r10, %r1;              // second pixel off the edge
    @%p1 bra        $P_EXIT;
    st.global.u32   [%rd3+4], %r15;
$P_EXIT:
    ret;
}
)";

const char* kEmuBody = R"(
.visible .entry mandel_lp(
    .param .u64 p_out, .param .f32 p_cx, .param .f32 p_cy, .param .f32 p_scale,
    .param .u32 p_width, .param .u32 p_height, .param .u32 p_maxIter)
{
    .reg .pred  %p<4>;
    .reg .b32   %r<12>;
    .reg .f32   %f<24>;
    .reg .b64   %rd<4>;
    .reg .b16   %qh, %qg, %q16;
    .reg .b8    %q8;
    .reg .b32   %q32;

    ld.param.u64    %rd1, [p_out];
    cvta.to.global.u64 %rd1, %rd1;
    ld.param.f32    %f1, [p_cx];
    ld.param.f32    %f2, [p_cy];
    ld.param.f32    %f3, [p_scale];
    ld.param.u32    %r1, [p_width];
    ld.param.u32    %r2, [p_height];
    ld.param.u32    %r3, [p_maxIter];

    mov.u32         %r4, %ctaid.x;
    mov.u32         %r5, %ntid.x;
    mov.u32         %r6, %tid.x;
    mad.lo.u32      %r7, %r4, %r5, %r6;
    mov.u32         %r4, %ctaid.y;
    mov.u32         %r5, %ntid.y;
    mov.u32         %r6, %tid.y;
    mad.lo.u32      %r8, %r4, %r5, %r6;
    setp.ge.u32     %p1, %r7, %r1;
    setp.ge.u32     %p2, %r8, %r2;
    or.pred         %p1, %p1, %p2;
    @%p1 bra        $E_EXIT;

    mov.f32         %f20, 0f00000000;
    cvt.rn.f32.u32  %f4, %r7;
    cvt.rn.f32.u32  %f5, %r1;
    mul.rn.f32      %f5, %f5, 0f3F000000;
    sub.rn.f32      %f4, %f4, %f5;
    fma.rn.f32      %f6, %f4, %f3, %f1;          // cr
    cvt.rn.f32.u32  %f4, %r8;
    cvt.rn.f32.u32  %f5, %r2;
    mul.rn.f32      %f5, %f5, 0f3F000000;
    sub.rn.f32      %f4, %f5, %f4;
    fma.rn.f32      %f7, %f4, %f3, %f2;          // ci
    RND(%f6)
    RND(%f7)

    mov.f32         %f8, 0f00000000;             // zr
    mov.f32         %f9, 0f00000000;             // zi
    mov.u32         %r9, 0;
$E_LOOP:
    setp.ge.u32     %p3, %r9, %r3;
    @%p3 bra        $E_DONE;
    mul.rn.f32      %f10, %f8, %f8;
    RND(%f10)
    mul.rn.f32      %f11, %f9, %f9;
    RND(%f11)
    add.rn.f32      %f12, %f10, %f11;
    RND(%f12)
    setp.gtu.f32    %p3, %f12, 0f40800000;
    @%p3 bra        $E_DONE;
    add.rn.f32      %f13, %f8, %f8;
    RND(%f13)
    mul.rn.f32      %f14, %f13, %f9;
    RND(%f14)
    add.rn.f32      %f9, %f14, %f7;
    RND(%f9)
    sub.rn.f32      %f15, %f10, %f11;
    RND(%f15)
    add.rn.f32      %f8, %f15, %f6;
    RND(%f8)
    add.u32         %r9, %r9, 1;
    bra             $E_LOOP;
$E_DONE:
    mad.lo.u32      %r10, %r8, %r1, %r7;
    mul.wide.u32    %rd2, %r10, 4;
    add.s64         %rd3, %rd1, %rd2;
    st.global.u32   [%rd3], %r9;
$E_EXIT:
    ret;
}
)";

std::string ExpandMacros(const std::string& src, bool bf16, const std::string& rnd)
{
    auto trim = [](std::string s) {
        size_t a = s.find_first_not_of(" \t"), b = s.find_last_not_of(" \t");
        return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
    };
    const char* ty = bf16 ? "bf16x2" : "f16x2";
    std::string out;
    size_t pos = 0;
    while (pos < src.size()) {
        size_t nl = src.find('\n', pos);
        if (nl == std::string::npos) nl = src.size();
        std::string line = src.substr(pos, nl - pos);
        pos = nl + 1;
        std::string t = trim(line);
        size_t lp = t.find('(');
        std::string op = lp == std::string::npos ? "" : t.substr(0, lp);
        if ((op == "ADD" || op == "SUB" || op == "MUL" || op == "FMA" || op == "RND") && t.back() == ')') {
            std::vector<std::string> a;
            std::string inner = t.substr(lp + 1, t.size() - lp - 2), cur;
            for (char c : inner) { if (c == ',') { a.push_back(trim(cur)); cur.clear(); } else cur += c; }
            a.push_back(trim(cur));
            std::string n = std::string(ty);
            if (op == "RND") {
                std::string r = rnd, key = "$";
                for (size_t p; (p = r.find(key)) != std::string::npos;) r.replace(p, 1, a[0]);
                out += r;
            } else if (!bf16) {
                if (op == "ADD") out += "    add.rn.f16x2 " + a[0] + ", " + a[1] + ", " + a[2] + ";\n";
                if (op == "SUB") out += "    sub.rn.f16x2 " + a[0] + ", " + a[1] + ", " + a[2] + ";\n";
                if (op == "MUL") out += "    mul.rn.f16x2 " + a[0] + ", " + a[1] + ", " + a[2] + ";\n";
                if (op == "FMA") out += "    fma.rn.f16x2 " + a[0] + ", " + a[1] + ", " + a[2] + ", " + a[3] + ";\n";
            } else {
                if (op == "ADD") out += "    fma.rn.bf16x2 " + a[0] + ", " + a[1] + ", %one, " + a[2] + ";\n";
                if (op == "SUB") out += "    fma.rn.bf16x2 " + a[0] + ", " + a[2] + ", %mone, " + a[1] + ";\n";
                if (op == "MUL") out += "    fma.rn.bf16x2 " + a[0] + ", " + a[1] + ", " + a[2] + ", %nzero;\n";
                if (op == "FMA") out += "    fma.rn.bf16x2 " + a[0] + ", " + a[1] + ", " + a[2] + ", " + a[3] + ";\n";
            }
            continue;
        }
        out += line + "\n";
    }
    return out;
}

void ReplaceAll(std::string& s, const std::string& from, const std::string& to)
{
    for (size_t p = 0; (p = s.find(from, p)) != std::string::npos; p += to.size()) s.replace(p, from.size(), to);
}

// A way to build one precision's PTX: version/target to try, in order.
struct PtxTarget { const char* version; const char* target; };

std::string BuildLowPrecisionPtx(GpuPrecision p, const PtxTarget& t)
{
    std::string head = std::string(".version ") + t.version + "\n.target " + t.target + "\n.address_size 64\n";
    if (p == GpuPrecision::FP16 || p == GpuPrecision::BF16) {
        const bool bf = p == GpuPrecision::BF16;
        std::string body = ExpandMacros(kPackedBody, bf, "");
        if (bf) {
            ReplaceAll(body, "PACKCOORDS",
                "cvt.rn.bf16x2.f32 %cr, %f10, %f6;\n    cvt.rn.bf16x2.f32 %ci, %f7, %f7;");
            ReplaceAll(body, "UNPACKMAG",
                "shl.b32 %r16, %mg, 16;\n    mov.b32 %f11, %r16;\n    and.b32 %r16, %mg, 0xFFFF0000;\n    mov.b32 %f12, %r16;");
            ReplaceAll(body, "MONEBITS", "0xBF80BF80");
            ReplaceAll(body, "ONEBITS", "0x3F803F80");
            ReplaceAll(body, "NZEROBITS", "0x80008000");
        } else {
            ReplaceAll(body, "PACKCOORDS",
                "cvt.rn.f16.f32 %hl, %f6;\n    cvt.rn.f16.f32 %hh, %f10;\n    mov.b32 %cr, {%hl,%hh};\n"
                "    cvt.rn.f16.f32 %hl, %f7;\n    mov.b32 %ci, {%hl,%hl};");
            ReplaceAll(body, "UNPACKMAG",
                "mov.b32 {%hl,%hh}, %mg;\n    cvt.f32.f16 %f11, %hl;\n    cvt.f32.f16 %f12, %hh;");
            ReplaceAll(body, "MONEBITS", "0xBC00BC00");
            ReplaceAll(body, "ONEBITS", "0x3C003C00");
            ReplaceAll(body, "NZEROBITS", "0x80008000");
        }
        return head + body;
    }
    const char* rnd = nullptr;
    if (p == GpuPrecision::FP8)
        rnd = "    cvt.rn.satfinite.e4m3x2.f32 %q16, %f20, $;\n    cvt.rn.f16x2.e4m3x2 %q32, %q16;\n"
              "    mov.b32 {%qh,%qg}, %q32;\n    cvt.f32.f16 $, %qh;\n";
    else if (p == GpuPrecision::FP6)
        rnd = "    cvt.rn.satfinite.e3m2x2.f32 %q16, %f20, $;\n    cvt.rn.f16x2.e3m2x2 %q32, %q16;\n"
              "    mov.b32 {%qh,%qg}, %q32;\n    cvt.f32.f16 $, %qh;\n";
    else
        rnd = "    cvt.rn.satfinite.e2m1x2.f32 %q8, %f20, $;\n    cvt.rn.f16x2.e2m1x2 %q32, %q8;\n"
              "    mov.b32 {%qh,%qg}, %q32;\n    cvt.f32.f16 $, %qh;\n";
    return head + ExpandMacros(kEmuBody, false, rnd);
}

// Targets to try per precision, minimal first.
std::vector<PtxTarget> TargetsFor(GpuPrecision p)
{
    switch (p) {
    case GpuPrecision::FP16: return { {"7.0", "sm_53"}, {"7.0", "sm_70"}, {"8.0", "sm_80"}, {"8.7", "sm_120"} };
    case GpuPrecision::BF16: return { {"7.0", "sm_80"}, {"7.8", "sm_90"}, {"8.7", "sm_120"} };
    case GpuPrecision::FP8:  return { {"7.8", "sm_89"}, {"8.7", "sm_120"}, {"8.7", "sm_120a"}, {"8.6", "sm_120a"} };
    default:                 return { {"8.7", "sm_120a"}, {"8.6", "sm_120a"}, {"8.8", "sm_120a"},
                                      {"8.7", "sm_100a"}, {"8.6", "sm_100a"}, {"8.8", "sm_100a"} };
    }
}

// Minimal slice of the CUDA driver API, resolved from nvcuda.dll at runtime.
using CUresult = int;
using CUdevice = int;
using CUdeviceptr = unsigned long long;
struct CUctx_st; struct CUmod_st; struct CUfunc_st; struct CUstream_st; struct CUevent_st;
using CUcontext = CUctx_st*; using CUmodule = CUmod_st*; using CUfunction = CUfunc_st*;
using CUstream = CUstream_st*; using CUevent = CUevent_st*;
constexpr CUresult CUDA_SUCCESS = 0;
constexpr CUresult kCudaErrorNotReady = 600;   // CUDA_ERROR_NOT_READY
constexpr int CU_JIT_ERROR_LOG_BUFFER = 5, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6;

struct CudaApi {
    CUresult (__stdcall* cuInit)(unsigned);
    CUresult (__stdcall* cuDeviceGet)(CUdevice*, int);
    CUresult (__stdcall* cuDeviceGetName)(char*, int, CUdevice);
    CUresult (__stdcall* cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice);
    CUresult (__stdcall* cuDevicePrimaryCtxRelease)(CUdevice);
    CUresult (__stdcall* cuCtxSetCurrent)(CUcontext);
    CUresult (__stdcall* cuModuleLoadDataEx)(CUmodule*, const void*, unsigned, int*, void**);
    CUresult (__stdcall* cuModuleUnload)(CUmodule);
    CUresult (__stdcall* cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
    CUresult (__stdcall* cuMemAlloc)(CUdeviceptr*, size_t);
    CUresult (__stdcall* cuMemFree)(CUdeviceptr);
    CUresult (__stdcall* cuMemAllocHost)(void**, size_t);
    CUresult (__stdcall* cuMemFreeHost)(void*);
    CUresult (__stdcall* cuMemcpyDtoHAsync)(void*, CUdeviceptr, size_t, CUstream);
    CUresult (__stdcall* cuMemsetD32Async)(CUdeviceptr, unsigned, size_t, CUstream);
    CUresult (__stdcall* cuStreamCreate)(CUstream*, unsigned);
    CUresult (__stdcall* cuStreamDestroy)(CUstream);
    CUresult (__stdcall* cuStreamSynchronize)(CUstream);
    CUresult (__stdcall* cuEventCreate)(CUevent*, unsigned);
    CUresult (__stdcall* cuEventDestroy)(CUevent);
    CUresult (__stdcall* cuEventRecord)(CUevent, CUstream);
    CUresult (__stdcall* cuEventQuery)(CUevent);
    CUresult (__stdcall* cuEventElapsedTime)(float*, CUevent, CUevent);
    CUresult (__stdcall* cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                         unsigned, CUstream, void**, void**);
};

class CudaBackend final : public ComputeBackend {
public:
    CudaBackend() { ok_ = Init(); }
    ~CudaBackend() override
    {
        if (!lib_) return;
        if (ctx_) {
            api_.cuCtxSetCurrent(ctx_);
            if (stream_) api_.cuStreamSynchronize(stream_);
            if (dOut_) api_.cuMemFree(dOut_);
            if (hOut_) api_.cuMemFreeHost(hOut_);
            for (CUevent e : { evStart_, evStop_, evDone_ }) if (e) api_.cuEventDestroy(e);
            if (stream_) api_.cuStreamDestroy(stream_);
            if (module_) api_.cuModuleUnload(module_);
            for (CUmodule m : lpMod_) if (m) api_.cuModuleUnload(m);
            api_.cuCtxSetCurrent(nullptr);
            api_.cuDevicePrimaryCtxRelease(dev_);
        }
        // nvcuda.dll is loaded once per process via LoadNvCudaOnce() and deliberately kept loaded.
    }

    bool Ok() const override { return ok_; }
    bool SupportsFp64() const override { return ok_; }
    const std::string& DeviceName() const override { return name_; }
    const std::string& Error() const override { return error_; }
    bool Busy() const override { return busy_; }

    bool SupportsPrecision(GpuPrecision p) const override
    {
        if (!ok_) return false;
        if (p == GpuPrecision::FP32 || p == GpuPrecision::FP64) return true;
        return (int)p >= 0 && (int)p < kGpuPrecisionCount && lpFn_[(int)p] != nullptr;
    }
    bool BeginPrecision(double cx, double cy, double scale, int w, int h, int maxIter, GpuPrecision p) override
    {
        if (p == GpuPrecision::FP32 || p == GpuPrecision::FP64) return Begin(cx, cy, scale, w, h, maxIter, p == GpuPrecision::FP64);
        if (!SupportsPrecision(p)) return false;
        return BeginImpl(cx, cy, scale, w, h, maxIter, false, p);
    }
    // JIT log / accepted target per low-precision format, for diagnostics.
    const std::string& PrecisionLog(GpuPrecision p) const { return lpLog_[(int)p]; }

    bool Begin(double cx, double cy, double scale, int w, int h, int maxIter, bool fp64) override
    {
        return BeginImpl(cx, cy, scale, w, h, maxIter, fp64, fp64 ? GpuPrecision::FP64 : GpuPrecision::FP32);
    }

    bool BeginImpl(double cx, double cy, double scale, int w, int h, int maxIter, bool fp64, GpuPrecision lp)
    {
        if (!ok_ || busy_ || w <= 0 || h <= 0) return false;
        api_.cuCtxSetCurrent(ctx_);
        const size_t bytes = (size_t)w * h * 4;
        if (bytes > capacity_) {
            if (dOut_) api_.cuMemFree(dOut_);
            if (hOut_) api_.cuMemFreeHost(hOut_);
            dOut_ = 0; hOut_ = nullptr; capacity_ = 0;
            if (api_.cuMemAlloc(&dOut_, bytes) != CUDA_SUCCESS) {
                dOut_ = 0;
                error_ = "CUDA device allocation failed";
                return false;
            }
            if (api_.cuMemAllocHost(&hOut_, bytes) != CUDA_SUCCESS) {
                api_.cuMemFree(dOut_);
                dOut_ = 0; hOut_ = nullptr;
                error_ = "CUDA host allocation failed";
                return false;
            }
            capacity_ = bytes;
        }
        unsigned uw = w, uh = h, ui = maxIter;
        float fx = (float)cx, fy = (float)cy, fs = (float)scale;
        void* argsF[] = { &dOut_, &fx, &fy, &fs, &uw, &uh, &ui };
        void* argsD[] = { &dOut_, &cx, &cy, &scale, &uw, &uh, &ui };
        CUfunction fn = fp64 ? fnD_ : fnF_;
        unsigned gridX = (w + 15) / 16;
        const bool isLowPrec = lp >= GpuPrecision::FP16;
        if (isLowPrec) {
            fn = lpFn_[(int)lp];
            if (lp == GpuPrecision::FP16 || lp == GpuPrecision::BF16) gridX = ((w + 1) / 2 + 15) / 16;  // 2 pixels/thread
            // Sentinel fill for low-precision kernels: any pixel never written (e.g. an odd-width tail) reads back as 0xFFFFFFFF.
            api_.cuMemsetD32Async(dOut_, 0xFFFFFFFFu, (size_t)w * h, stream_);
        }
        api_.cuEventRecord(evStart_, stream_);
        const CUresult r = api_.cuLaunchKernel(fn, gridX, (h + 15) / 16, 1, 16, 16, 1, 0, stream_,
                                               fp64 ? argsD : argsF, nullptr);
        if (r != CUDA_SUCCESS) { error_ = "cuLaunchKernel failed (" + std::to_string(r) + ")"; return false; }
        api_.cuEventRecord(evStop_, stream_);
        const CUresult cr = api_.cuMemcpyDtoHAsync(hOut_, dOut_, bytes, stream_);
        if (cr != CUDA_SUCCESS) {
            api_.cuStreamSynchronize(stream_);
            error_ = "cuMemcpyDtoHAsync failed (" + std::to_string(cr) + ")";
            return false;
        }
        api_.cuEventRecord(evDone_, stream_);
        busy_ = true;
        return true;
    }

    bool Poll(double& kernelMs, const uint32_t*& counts) override
    {
        if (!busy_) return false;
        api_.cuCtxSetCurrent(ctx_);
        const CUresult q = api_.cuEventQuery(evDone_);
        if (q == kCudaErrorNotReady) return false;
        busy_ = false;
        if (q != CUDA_SUCCESS) {
            // Fault / TDR / lost device: report completion with no data so the caller can recover.
            error_ = "CUDA job failed (cuEventQuery " + std::to_string(q) + ")";
            counts = nullptr;
            return true;
        }
        float ms = 0;
        kernelMs = (api_.cuEventElapsedTime(&ms, evStart_, evStop_) == CUDA_SUCCESS) ? (double)ms : 0.0;
        counts = (const uint32_t*)hOut_;
        return true;
    }

private:
    template <class F> bool Load(F& fn, const char* name)
    {
        fn = reinterpret_cast<F>(GetProcAddress(lib_, name));
        if (!fn) error_ = std::string("nvcuda.dll lacks ") + name;
        return fn != nullptr;
    }

    bool Init()
    {
        lib_ = LoadNvCudaOnce();
        if (!lib_) { error_ = "No NVIDIA driver (nvcuda.dll not found)"; return false; }
        if (!(Load(api_.cuInit, "cuInit") && Load(api_.cuDeviceGet, "cuDeviceGet") &&
              Load(api_.cuDeviceGetName, "cuDeviceGetName") &&
              Load(api_.cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain") &&
              Load(api_.cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2") &&
              Load(api_.cuCtxSetCurrent, "cuCtxSetCurrent") &&
              Load(api_.cuModuleLoadDataEx, "cuModuleLoadDataEx") && Load(api_.cuModuleUnload, "cuModuleUnload") &&
              Load(api_.cuModuleGetFunction, "cuModuleGetFunction") &&
              Load(api_.cuMemAlloc, "cuMemAlloc_v2") && Load(api_.cuMemFree, "cuMemFree_v2") &&
              Load(api_.cuMemAllocHost, "cuMemAllocHost_v2") && Load(api_.cuMemFreeHost, "cuMemFreeHost") &&
              Load(api_.cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2") && Load(api_.cuMemsetD32Async, "cuMemsetD32Async") &&
              Load(api_.cuStreamCreate, "cuStreamCreate") && Load(api_.cuStreamDestroy, "cuStreamDestroy_v2") &&
              Load(api_.cuStreamSynchronize, "cuStreamSynchronize") &&
              Load(api_.cuEventCreate, "cuEventCreate") && Load(api_.cuEventDestroy, "cuEventDestroy_v2") &&
              Load(api_.cuEventRecord, "cuEventRecord") && Load(api_.cuEventQuery, "cuEventQuery") &&
              Load(api_.cuEventElapsedTime, "cuEventElapsedTime") && Load(api_.cuLaunchKernel, "cuLaunchKernel")))
            return false;

        if (api_.cuInit(0) != CUDA_SUCCESS) { error_ = "cuInit failed"; return false; }
        if (api_.cuDeviceGet(&dev_, 0) != CUDA_SUCCESS) { error_ = "No CUDA device"; return false; }
        char name[128] = {};
        api_.cuDeviceGetName(name, sizeof(name) - 1, dev_);
        name_ = name;
        if (api_.cuDevicePrimaryCtxRetain(&ctx_, dev_) != CUDA_SUCCESS) { error_ = "No CUDA context"; ctx_ = nullptr; return false; }
        api_.cuCtxSetCurrent(ctx_);

        char log[4096] = {};
        cache_.Init(lib_, dev_, name_.c_str());
        if (cache_.Load(kPtx, (void**)&module_, log, sizeof(log)) != CUDA_SUCCESS) {
            error_ = std::string("PTX JIT failed: ") + log;
            OutputDebugStringA(error_.c_str());
            return false;
        }
        if (api_.cuModuleGetFunction(&fnF_, module_, "mandel_f32") != CUDA_SUCCESS ||
            api_.cuModuleGetFunction(&fnD_, module_, "mandel_f64") != CUDA_SUCCESS) { error_ = "Kernel not found"; return false; }
        api_.cuStreamCreate(&stream_, 1 /*CU_STREAM_NON_BLOCKING*/);
        api_.cuEventCreate(&evStart_, 0);
        api_.cuEventCreate(&evStop_, 0);
        api_.cuEventCreate(&evDone_, 0);
        LoadLowPrecision();
        return stream_ && evStart_ && evStop_ && evDone_;
    }

    // Each low-precision format gets its own module so one failing JIT only
    // disables that format.
    void LoadLowPrecision()
    {
        for (GpuPrecision p : { GpuPrecision::FP16, GpuPrecision::BF16, GpuPrecision::FP8, GpuPrecision::FP6, GpuPrecision::FP4 }) {
            const int i = (int)p;
            std::string& all = lpLog_[i];
            for (const PtxTarget& t : TargetsFor(p)) {
                const std::string ptx = BuildLowPrecisionPtx(p, t);
                char log[4096] = {};
                CUmodule m = nullptr;
                CUfunction f = nullptr;
                if (cache_.Load(ptx, (void**)&m, log, sizeof(log)) == CUDA_SUCCESS &&
                    api_.cuModuleGetFunction(&f, m, "mandel_lp") == CUDA_SUCCESS) {
                    lpMod_[i] = m; lpFn_[i] = f;
                    all = std::string("OK ") + t.target + " ptx " + t.version;
                    break;
                }
                if (m) api_.cuModuleUnload(m);
                all += std::string("[") + t.target + " ptx " + t.version + "] " + log + "\n";
            }
            if (!lpFn_[i]) {
                const std::string msg = "CUDA low-precision JIT failed (precision " + std::to_string(i) + "):\n" + all;
                OutputDebugStringA(msg.c_str());
            }
        }
    }

    HMODULE lib_ = nullptr;
    CudaApi api_ = {};
    CudaModuleCache cache_;
    bool ok_ = false, busy_ = false;
    std::string name_, error_;
    CUdevice dev_ = 0;
    CUcontext ctx_ = nullptr;
    CUmodule module_ = nullptr;
    CUfunction fnF_ = nullptr, fnD_ = nullptr;
    CUmodule lpMod_[kGpuPrecisionCount] = {};
    CUfunction lpFn_[kGpuPrecisionCount] = {};
    std::string lpLog_[kGpuPrecisionCount];
    CUstream stream_ = nullptr;
    CUevent evStart_ = nullptr, evStop_ = nullptr, evDone_ = nullptr;
    CUdeviceptr dOut_ = 0;
    void* hOut_ = nullptr;
    size_t capacity_ = 0;
};

} // namespace

ComputeBackend* CreateCudaBackend() { return new CudaBackend(); }
