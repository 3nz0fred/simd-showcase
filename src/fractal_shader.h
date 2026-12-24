#pragma once
// Source text for the fractal variants (other formulas, Julia, smooth colouring), shared by the
// HLSL, GLSL, OpenCL C and HIP backends so there is one definition of each formula. CUDA (PTX) and
// Vulkan (SPIR-V) assemble their own. The plain Mandelbrot shaders are separate and unchanged.
//
// The caller provides px, py (the pixel's point), jx, jy, maxIter, and these names:
//   uint, TOF(x) (convert to float), TOU(x) (convert to uint), log2 and clamp on floats.
// The result is left in `v`: the iteration count, plus (smooth) the fraction * 65535 in the high bits.
#include <string>

#include "kernels/kernels.h"

inline std::string FractalInitSrc(int formula, const std::string& real)
{
    return formula == kJulia ? real + " zr = px, zi = py, cr = jx, ci = jy;\n"
                             : real + " zr = 0, zi = 0, cr = px, ci = py;\n";
}

// One iteration; reads zr, zi and their squares zr2, zi2.
inline std::string FractalStepSrc(int formula, const std::string& real)
{
    switch (formula) {
    case kBurningShip:
        return "{ " + real + " t = zr * zi; if (t < 0) t = -t; zi = ci - (t + t); zr = (zr2 - zi2) + cr; }\n";
    case kTricorn:
        return "zi = ci - (zr + zr) * zi; zr = (zr2 - zi2) + cr;\n";
    case kMultibrot3:
        return "{ " + real + " t = zr * (zr2 - (zi2 + zi2 + zi2)) + cr; zi = zi * ((zr2 + zr2 + zr2) - zi2) + ci; zr = t; }\n";
    case kMultibrot4:
        return "{ " + real + " a = zr2 - zi2, b = (zr + zr) * zi; zr = (a * a - b * b) + cr; zi = (a + a) * b + ci; }\n";
    default:
        return "zi = (zr + zr) * zi + ci; zr = (zr2 - zi2) + cr;\n";
    }
}

// Declares `float f`, the smooth fraction, from the escaping |z|^2 in m2 (bailout 256).
inline std::string FractalFracSrc(int formula)
{
    const char* inv = formula == kMultibrot3 ? "0.63092975f" : (formula == kMultibrot4 ? "0.5f" : "1.0f");   // 1 / log2(power)
    return std::string("float f = clamp(1.0f - log2(log2(TOF(m2)) * 0.0625f) * ") + inv + ", 0.0f, 1.0f);\n";
}

inline std::string FractalLoopSrc(int formula, bool smooth, const std::string& real)
{
    std::string s = FractalInitSrc(formula, real) + real + " m2 = 0;\nuint v = 0;\n"
        "for (; v < maxIter; ++v) {\n" + real + " zr2 = zr * zr, zi2 = zi * zi;\n"
        "if (zr2 + zi2 > " + (smooth ? "65536" : "4") + ") { m2 = zr2 + zi2; break; }\n" + FractalStepSrc(formula, real) + "}\n";
    if (smooth) s += "if (v < maxIter) { " + FractalFracSrc(formula) + "v |= TOU(f * 65535.0f + 0.5f) << 16; }\n";
    return s;
}

// HLSL compute shader "CSMain" for D3D11 and D3D12: counts into u0, constants as FractalShaderParams.
inline std::string FractalHlsl(int formula, bool smooth, bool fp64)
{
    std::string s = R"(
#define TOF(x) ((float)(x))
#define TOU(x) ((uint)(x))
cbuffer P : register(b0) {
    uint2 cxBits; uint2 cyBits; uint2 scBits;
    uint width; uint height; uint maxIter;
    float cxF; float cyF; float scF;
    uint2 jxBits; uint2 jyBits;
    float jxF; float jyF;
};
RWStructuredBuffer<uint> outCounts : register(u0);
[numthreads(16, 16, 1)]
void CSMain(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height) return;
)";
    if (fp64)
        s += "double sc = asdouble(scBits.x, scBits.y);\n"
             "double px = asdouble(cxBits.x, cxBits.y) + (double)((float)id.x - width * 0.5) * sc;\n"
             "double py = asdouble(cyBits.x, cyBits.y) - (double)((float)id.y - height * 0.5) * sc;\n"
             "double jx = asdouble(jxBits.x, jxBits.y), jy = asdouble(jyBits.x, jyBits.y);\n";
    else
        s += "float px = cxF + ((float)id.x - width * 0.5) * scF;\n"
             "float py = cyF - ((float)id.y - height * 0.5) * scF;\n"
             "float jx = jxF, jy = jyF;\n";
    s += FractalLoopSrc(formula, smooth, fp64 ? "double" : "float");
    s += "outCounts[id.y * width + id.x] = v;\n}\n";
    return s;
}

struct FractalShaderParams {   // matches the cbuffer above
    double cx, cy, scale;
    uint32_t width, height, maxIter;
    float cxF, cyF, scF;
    double jx, jy;
    float jxF, jyF;
    uint32_t pad[2];
};
static_assert(sizeof(FractalShaderParams) == 80, "cbuffer layout");

inline FractalShaderParams MakeFractalShaderParams(const FractalVariant& v, double cx, double cy, double scale, int w, int h, int maxIter)
{
    return { cx, cy, scale, (uint32_t)w, (uint32_t)h, (uint32_t)maxIter, (float)cx, (float)cy, (float)scale, v.jx, v.jy, (float)v.jx, (float)v.jy, {} };
}

// Cache key for a compiled variant.
inline int FractalVariantKey(const FractalVariant& v, bool fp64) { return v.formula * 4 + (v.smooth ? 2 : 0) + (fp64 ? 1 : 0); }
