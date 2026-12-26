#pragma once
// Small drawing helpers shared by the tool panels (app_ui.cpp) and the UI shell (app_shell.cpp).
#include <cstring>
#include "glass_ui.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "tiers.h"

namespace UiCommon {

inline const char* TierGlyph(Tier t)
{
    switch (t) {
    case Tier::Scalar: return "x1";    case Tier::MMX: return "MMX";    case Tier::AMD3DNow: return "3D!";
    case Tier::SSE: return "SSE";      case Tier::SSE2: return "S2";    case Tier::SSE3: return "S3";
    case Tier::SSE41: return "4.1";    case Tier::AVX: return "AVX";    case Tier::FMA4: return "F4";
    case Tier::AVX2: return "AV2";     case Tier::AVX512VL: return "VL";   case Tier::AVX512: return "512";
    case Tier::AVX10_1: return "10.1"; case Tier::AVX10_2: return "10.2";
    case Tier::D3D9FP32: return "9";      case Tier::D3D10FP32: return "10";
    case Tier::OpenGLFP32: case Tier::OpenGLFP64: return "GL";
    case Tier::OpenCLFP32: case Tier::OpenCLFP64: return "CL";
    case Tier::VulkanFP32: case Tier::VulkanFP64: case Tier::VulkanFP16: return "VK";
    case Tier::HipFP32: case Tier::HipFP64: return "HIP";
    case Tier::D3D11FP32: case Tier::D3D11FP64: return "11";
    case Tier::D3D12FP32: case Tier::D3D12FP64: return "12";
    case Tier::CudaFP32: case Tier::CudaFP64: return "CU";
    case Tier::CudaFP16: return "F16"; case Tier::CudaBF16: return "BF";
    case Tier::CudaFP8: return "F8";   case Tier::CudaFP6: return "F6"; case Tier::CudaFP4: return "F4";
    default: return "?";
    }
}

// App-icon style rounded square with a vertical gradient and a glyph.
inline void IconSquare(ImDrawList* dl, ImVec2 p, float size, ImU32 color, const char* glyph, float alpha = 1.0f)
{
    const ImVec2 b(p.x + size, p.y + size);
    const float r = size * 0.28f;
    const int v0 = dl->VtxBuffer.Size;
    dl->AddRectFilled(p, b, IM_COL32_WHITE, r);
    ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, v0, dl->VtxBuffer.Size, p, ImVec2(p.x, b.y),
        Glass::Alpha(Glass::Mix(color, IM_COL32_WHITE, 0.25f), alpha), Glass::Alpha(Glass::Mix(color, IM_COL32_BLACK, 0.25f), alpha));
    dl->AddRect(p, b, IM_COL32(255, 255, 255, (int)(60 * alpha)), r);
    ImFont* f = Glass::GetFonts().bold;
    const float fs = size * (std::strlen(glyph) >= 4 ? 0.34f : (std::strlen(glyph) == 3 ? 0.38f : 0.46f));
    const ImVec2 ts = f->CalcTextSizeA(fs, FLT_MAX, 0, glyph);
    dl->AddText(f, fs, ImVec2(p.x + (size - ts.x) * 0.5f, p.y + (size - ts.y) * 0.5f), IM_COL32(255, 255, 255, (int)(255 * alpha)), glyph);
}

} // namespace UiCommon
