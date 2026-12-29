#include "silicon_view.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "badges.h"
#include "cpu_features.h"
#include "glass_ui.h"
#include "hw_stats.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "sys_hw_info.h"

namespace {

// ---------------------------------------------------------------------------
// Visual & formatting helpers (matching badges.cpp / Glass aesthetic)
// ---------------------------------------------------------------------------
inline float Clamp01(float x) { return std::clamp(x, 0.0f, 1.0f); }

inline ImU32 Col(int r, int g, int b, float a = 1.0f)
{
    return IM_COL32(r, g, b, static_cast<int>(Clamp01(a) * 255.0f));
}

inline ImU32 WithAlpha(ImU32 c, float a) { return Glass::Alpha(c, Clamp01(a)); }
inline ImU32 Mix32(ImU32 a, ImU32 b, float t) { return Glass::Mix(a, b, Clamp01(t)); }

inline ImU32 Hsv(float h, float s, float v, float a = 1.0f)
{
    float r = 0, g = 0, b = 0;
    ImGui::ColorConvertHSVtoRGB(h - std::floor(h), s, v, r, g, b);
    return IM_COL32(static_cast<int>(r * 255.0f), static_cast<int>(g * 255.0f),
                    static_cast<int>(b * 255.0f), static_cast<int>(Clamp01(a) * 255.0f));
}

inline uint32_t Hash32(uint32_t x)
{
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

void GradRect(ImDrawList* dl, ImVec2 a, ImVec2 b, float r, ImU32 topCol, ImU32 botCol, float alpha = 1.0f)
{
    const int v0 = dl->VtxBuffer.Size;
    dl->AddRectFilled(a, b, IM_COL32_WHITE, r);
    ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, v0, dl->VtxBuffer.Size, a, ImVec2(a.x, b.y),
                                                  WithAlpha(topCol, alpha), WithAlpha(botCol, alpha));
}

void DrawHatchedRect(ImDrawList* dl, ImVec2 a, ImVec2 b, ImU32 col, float step)
{
    if (b.x <= a.x || b.y <= a.y || step < 2.0f) return;
    dl->PushClipRect(a, b, true);
    const float h = b.y - a.y;
    const float span = (b.x - a.x) + h;
    for (float x = step * 0.5f; x < span; x += step)
        dl->AddLine(ImVec2(a.x + x, a.y), ImVec2(a.x + x - h, b.y), col, 1.0f);
    dl->PopClipRect();
}

void DrawDashedLine(ImDrawList* dl, ImVec2 p0, ImVec2 p1, ImU32 col, float dashLen, float gapLen, float thickness)
{
    const float dx = p1.x - p0.x, dy = p1.y - p0.y;
    const float len = std::sqrt(dx * dx + dy * dy);
    if (len < 1.0f) return;
    const float ux = dx / len, uy = dy / len;
    const float step = std::max(2.0f, dashLen + gapLen);
    for (float d = 0.0f; d < len; d += step) {
        const float d2 = std::min(len, d + dashLen);
        dl->AddLine(ImVec2(p0.x + ux * d, p0.y + uy * d),
                    ImVec2(p0.x + ux * d2, p0.y + uy * d2), col, thickness);
    }
}

void DrawDashedRect(ImDrawList* dl, ImVec2 a, ImVec2 b, ImU32 col, float dashLen = 5.0f, float gapLen = 4.0f, float thickness = 1.0f)
{
    DrawDashedLine(dl, ImVec2(a.x, a.y), ImVec2(b.x, a.y), col, dashLen, gapLen, thickness);
    DrawDashedLine(dl, ImVec2(b.x, a.y), ImVec2(b.x, b.y), col, dashLen, gapLen, thickness);
    DrawDashedLine(dl, ImVec2(b.x, b.y), ImVec2(a.x, b.y), col, dashLen, gapLen, thickness);
    DrawDashedLine(dl, ImVec2(a.x, b.y), ImVec2(a.x, a.y), col, dashLen, gapLen, thickness);
}

void DrawTextFit(ImDrawList* dl, ImFont* font, float size, ImVec2 pos, float maxW, ImU32 col, const char* text)
{
    if (!text || !*text || maxW <= 2.0f) return;
    ImFont* f = font ? font : ImGui::GetFont();
    std::string s = text;
    if (f->CalcTextSizeA(size, FLT_MAX, 0, s.c_str()).x > maxW) {
        while (!s.empty() && f->CalcTextSizeA(size, FLT_MAX, 0, (s + "..").c_str()).x > maxW) {
            while (!s.empty() && (static_cast<unsigned char>(s.back()) & 0xC0u) == 0x80u) s.pop_back();
            if (!s.empty()) s.pop_back();
        }
        s += "..";
    }
    dl->AddText(f, size, pos, col, s.c_str());
}

void DrawCenteredText(ImDrawList* dl, ImFont* font, float size, ImVec2 minP, ImVec2 maxP, ImU32 col, const char* text)
{
    if (!text || !*text) return;
    ImFont* f = font ? font : ImGui::GetFont();
    const ImVec2 ts = f->CalcTextSizeA(size, FLT_MAX, 0, text);
    const float x = minP.x + ((maxP.x - minP.x) - ts.x) * 0.5f;
    const float y = minP.y + ((maxP.y - minP.y) - ts.y) * 0.5f;
    dl->AddText(f, size, ImVec2(x, y), col, text);
}

std::string FormatSizeKB(uint32_t kb)
{
    char buf[32];
    if (kb >= 1024u) {
        const double mb = kb / 1024.0;
        if (std::fabs(mb - std::round(mb)) < 0.05) std::snprintf(buf, sizeof(buf), "%.0f MB", mb);
        else std::snprintf(buf, sizeof(buf), "%.1f MB", mb);
    } else {
        std::snprintf(buf, sizeof(buf), "%u KB", kb);
    }
    return buf;
}

std::string FormatCompactCacheKB(uint32_t kb)
{
    char buf[24];
    if (kb >= 1024u) {
        const double mb = kb / 1024.0;
        if (std::fabs(mb - std::round(mb)) < 0.05) std::snprintf(buf, sizeof(buf), "%.0fM", mb);
        else std::snprintf(buf, sizeof(buf), "%.1fM", mb);
    } else {
        std::snprintf(buf, sizeof(buf), "%uK", kb);
    }
    return buf;
}

struct CacheRoleInfo {
    const char* shortRole;
    const char* latency;
    const char* detail;
};

CacheRoleInfo DescribeCacheRole(int level, int type, bool has3DV, bool hasBllc, uint32_t sizeKB)
{
    if (level == 1 && type == 1) {
        return {
            "I-Fetch",
            "~4 cycles (~1 ns)",
            "Supplies decoded instructions / macro-ops to the fetch & decode pipeline."
        };
    }
    if (level == 1 && type == 2) {
        return {
            "Load/Store",
            "~4-5 cycles (~1 ns)",
            "Lowest-latency data working set feeding integer ALUs, AGUs, and SIMD execution ports."
        };
    }
    if (level == 2) {
        return {
            "Unified L2",
            "~12-16 cycles (~3-5 ns)",
            "High-bandwidth unified instruction + data cache absorbing L1 misses before the LLC."
        };
    }
    if (level == 3) {
        if (has3DV && sizeKB >= 98304u) {
            return {
                "3D V-Cache",
                "~44-58 cycles (~12-18 ns)",
                "Hybrid-bonded Cu-Cu 3D SRAM die stacked over base L3 via TSVs; boosts gaming & simulation hit rates."
            };
        }
        if (hasBllc) {
            return {
                "bLLC LLC",
                "~40-55 cycles (~11-16 ns)",
                "Enlarged Big Last-Level Cache (bLLC) keeping hot working sets on-die to minimize DRAM stalls."
            };
        }
        return {
            "Shared LLC",
            "~40-55 cycles (~11-18 ns)",
            "Coherent Last-Level Cache shared across cores in the CCX/ring domain to filter DRAM traffic."
        };
    }
    if (level >= 4) {
        return {
            "eDRAM/HBM",
            "~65-90 ns",
            "High-bandwidth on-package L4+ cache acting as a giant victim/memory-side buffer above DRAM."
        };
    }
    return {
        "Unified Cache",
        "-",
        "Hardware cache tier in the CPU memory hierarchy."
    };
}

std::string FormatRamSizeMB(uint64_t mb)
{
    char buf[32];
    if (mb >= 1024u) {
        const double gb = mb / 1024.0;
        if (std::fabs(gb - std::round(gb)) < 0.05) std::snprintf(buf, sizeof(buf), "%.0f GB", gb);
        else std::snprintf(buf, sizeof(buf), "%.1f GB", gb);
    } else if (mb > 0) {
        std::snprintf(buf, sizeof(buf), "%llu MB", static_cast<unsigned long long>(mb));
    } else {
        std::snprintf(buf, sizeof(buf), "-");
    }
    return buf;
}

std::string FormatWays(uint16_t ways)
{
    if (ways == 0xFFu || ways == 0xFFFFu) return "Full";
    if (ways == 0u) return "-";
    if (ways == 1u) return "Direct";
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%u-way", static_cast<unsigned>(ways));
    return buf;
}

const char* CacheLabel(int level, int type)
{
    if (level == 1 && type == 1) return "L1I";
    if (level == 1 && type == 2) return "L1D";
    static char buf[8];
    if (type == 1) std::snprintf(buf, sizeof(buf), "L%dI", level);
    else if (type == 2) std::snprintf(buf, sizeof(buf), "L%dD", level);
    else std::snprintf(buf, sizeof(buf), "L%d", level);
    return buf;
}

bool HasCI(const std::string& hay, const char* needle)
{
    if (!needle || !*needle) return false;
    auto low = [](const std::string& s) {
        std::string r = s;
        for (char& ch : r) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        return r;
    };
    return low(hay).find(low(needle)) != std::string::npos;
}

bool HitZone(const char* id, ImVec2 a, ImVec2 b)
{
    const ImVec2 sz(std::max(2.0f, b.x - a.x), std::max(2.0f, b.y - a.y));
    ImGui::SetCursorScreenPos(a);
    ImGui::InvisibleButton(id, sz);
    return ImGui::IsItemHovered();
}

void DrawCircuitTraces(ImDrawList* dl, ImVec2 a, ImVec2 b, ImU32 acc, float time, uint32_t seed, bool reducedMotion)
{
    dl->PushClipRect(a, b, true);
    const float w = b.x - a.x, h = b.y - a.y;
    for (int i = 0; i < 24; ++i) {
        const uint32_t h32 = Hash32(seed + static_cast<uint32_t>(i) * 977u);
        const float x = a.x + (h32 & 1023u) / 1023.0f * w;
        const float y = a.y + ((h32 >> 10) & 1023u) / 1023.0f * h;
        const float len1 = 24.0f + ((h32 >> 20) & 63u);
        const float len2 = 16.0f + ((h32 >> 26) & 31u);
        const float pulse = reducedMotion ? 0.5f : (0.5f + 0.5f * std::sin(time * 2.0f + i * 0.7f));
        const ImU32 col = WithAlpha(acc, 0.08f + 0.08f * pulse);
        const ImVec2 p1(x + len1, y);
        const ImVec2 p2(x + len1 + len2 * 0.7f, y + ((h32 & 1u) ? len2 : -len2) * 0.7f);
        dl->AddLine(ImVec2(x, y), p1, col, 1.1f);
        dl->AddLine(p1, p2, col, 1.1f);
        dl->AddCircleFilled(p2, 2.0f, col);
    }
    dl->PopClipRect();
}

void DrawPackageSubstrate(ImDrawList* dl, ImVec2 a, ImVec2 b, ImU32 acc, float time, uint32_t seed, bool emeraldTint, bool reducedMotion)
{
    const float r = 12.0f;
    dl->AddRectFilled(ImVec2(a.x + 4, a.y + 6), ImVec2(b.x + 4, b.y + 6), Col(0, 0, 0, 0.40f), r);
    const ImU32 topC = emeraldTint ? Col(18, 52, 44) : Col(20, 32, 52);
    const ImU32 botC = emeraldTint ? Col(8, 24, 20)  : Col(9, 14, 26);
    GradRect(dl, a, b, r, topC, botC, Glass::HighContrast() ? 0.98f : 0.92f);
    DrawCircuitTraces(dl, a, b, acc, time, seed, reducedMotion);

    // Gold perimeter contact pads
    const ImU32 gold = Col(226, 186, 86, 0.72f);
    const float w = b.x - a.x, h = b.y - a.y;
    const int nx = std::max(8, static_cast<int>(w / 26.0f));
    const int ny = std::max(6, static_cast<int>(h / 26.0f));
    for (int i = 1; i < nx; ++i) {
        const float x = a.x + w * (static_cast<float>(i) / nx);
        dl->AddRectFilled(ImVec2(x - 2.5f, a.y + 3), ImVec2(x + 2.5f, a.y + 7), gold, 1.0f);
        dl->AddRectFilled(ImVec2(x - 2.5f, b.y - 7), ImVec2(x + 2.5f, b.y - 3), gold, 1.0f);
    }
    for (int i = 1; i < ny; ++i) {
        const float y = a.y + h * (static_cast<float>(i) / ny);
        dl->AddRectFilled(ImVec2(a.x + 3, y - 2.5f), ImVec2(a.x + 7, y + 2.5f), gold, 1.0f);
        dl->AddRectFilled(ImVec2(b.x - 7, y - 2.5f), ImVec2(b.x - 3, y + 2.5f), gold, 1.0f);
    }
    dl->AddRect(a, b, WithAlpha(acc, Glass::HighContrast() ? 0.75f : 0.45f), r, 0, 1.5f);
}

void DrawSiliconDieSlab(ImDrawList* dl, ImVec2 a, ImVec2 b, float r, ImU32 borderCol, float time, uint32_t seed, bool reducedMotion)
{
    const float t = reducedMotion ? 0.0f : time;
    const float phase = static_cast<float>(seed % 17u) * 0.4f;
    const ImU32 c0 = Hsv(0.61f + 0.03f * std::sin(t * 0.8f + phase), 0.44f, 0.27f, 1.0f);
    const ImU32 c1 = Hsv(0.76f + 0.04f * std::sin(t * 0.6f + phase), 0.38f, 0.17f, 1.0f);
    const int v0 = dl->VtxBuffer.Size;
    dl->AddRectFilled(a, b, IM_COL32_WHITE, r);
    ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, v0, dl->VtxBuffer.Size, a, b, c0, c1);
    dl->AddRect(a, b, borderCol, r, 0, 1.2f);
}

void DrawAnimatedLink(ImDrawList* dl, ImVec2 p0, ImVec2 p1, ImU32 col, float activity, float time, int phaseIdx, bool reducedMotion)
{
    const float bright = 0.25f + 0.65f * Clamp01(activity);
    dl->AddLine(p0, p1, WithAlpha(col, bright * 0.45f), 3.0f);
    dl->AddLine(p0, p1, WithAlpha(col, bright * 0.90f), 1.2f);
    if (!reducedMotion) {
        const float speed = 0.7f + 1.8f * Clamp01(activity);
        const float u = std::fmod(time * speed + phaseIdx * 0.31f, 1.0f);
        const ImVec2 dot(p0.x + (p1.x - p0.x) * u, p0.y + (p1.y - p0.y) * u);
        dl->AddCircleFilled(dot, 2.8f, WithAlpha(IM_COL32_WHITE, 0.55f + 0.4f * Clamp01(activity)));
    }
}

void DrawGlassCardFrame(ImDrawList* dl, ImVec2 a, ImVec2 b, ImU32 accent, const char* title, const char* badge = nullptr)
{
    const float em = Glass::Em();
    const float r = em * 0.55f;
    dl->AddRectFilled(a, b, Col(14, 17, 26, Glass::HighContrast() ? 0.92f : 0.78f), r);
    dl->AddRect(a, b, WithAlpha(accent, Glass::HighContrast() ? 0.55f : 0.28f), r, 0, 1.1f);
    ImFont* bf = Glass::GetFonts().bold ? Glass::GetFonts().bold : ImGui::GetFont();
    dl->AddText(bf, em * 0.86f, ImVec2(a.x + em * 0.8f, a.y + em * 0.55f), WithAlpha(accent, 0.95f), title);
    if (badge && *badge) {
        const ImVec2 ts = ImGui::CalcTextSize(badge);
        const float fs = em * 0.75f;
        const float bw = ts.x * (fs / em) + em * 0.9f;
        const float bh = em * 1.15f;
        const ImVec2 ba(b.x - em * 0.75f - bw, a.y + em * 0.45f);
        const ImVec2 bb(b.x - em * 0.75f, ba.y + bh);
        dl->AddRectFilled(ba, bb, WithAlpha(accent, 0.16f), bh * 0.5f);
        dl->AddRect(ba, bb, WithAlpha(accent, 0.45f), bh * 0.5f);
        DrawCenteredText(dl, Glass::GetFonts().semibold, fs, ba, bb, Col(235, 242, 255, 0.92f), badge);
    }
}

// ---------------------------------------------------------------------------
// Thread Load Lookup (handles both 2*core + smt and flat logical indices)
// ---------------------------------------------------------------------------
inline float ReadThreadLoad(const CpuFeatures& cpu, const std::vector<float>& cpuLoad,
                            int coreId, int smtSlot, int logicalIdx)
{
    if (cpuLoad.empty()) return 0.0f;
    const size_t nCores = static_cast<size_t>(std::max(1, cpu.physicalCores));
    const size_t nLogical = cpu.logical.size();
    // App::cpuCard_.threadLoad is sized physicalCores * 2 and indexed by 2 * core + smt.
    // Fall back to global logical index when cpuLoad matches logical.size() rather than 2*cores.
    const bool useLogical = (nLogical > 0 && cpuLoad.size() == nLogical && cpuLoad.size() != nCores * 2);
    if (!useLogical) {
        const size_t slot = static_cast<size_t>(std::max(0, coreId)) * 2u + static_cast<size_t>(std::max(0, smtSlot));
        if (slot < cpuLoad.size()) return Clamp01(cpuLoad[slot]);
    }
    if (logicalIdx >= 0 && static_cast<size_t>(logicalIdx) < cpuLoad.size())
        return Clamp01(cpuLoad[static_cast<size_t>(logicalIdx)]);
    return 0.0f;
}

// ---------------------------------------------------------------------------
// Interactive PCIe Root Block (inside CPU I/O Die / SoC Uncore strip)
// ---------------------------------------------------------------------------
void DrawPcieRootTile(ImDrawList* dl, const char* id, ImVec2 a, ImVec2 b,
                      const PcieTopologyInfo& pcie, float time, bool reducedMotion, bool& clickedOut)
{
    const float em = Glass::Em();
    const ImVec2 sz(std::max(2.0f, b.x - a.x), std::max(2.0f, b.y - a.y));
    ImGui::SetCursorScreenPos(a);
    const bool pressed = ImGui::InvisibleButton(id, sz);
    const bool hov = ImGui::IsItemHovered();
    if (pressed) clickedOut = true;
    if (hov) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);

    const float pulse = reducedMotion ? 0.5f : (0.5f + 0.5f * std::sin(time * 2.5f));
    const ImU32 baseCol = Mix32(Glass::kPurple, Glass::kTeal, hov ? 0.85f : 0.45f);
    dl->AddRectFilled(a, b, WithAlpha(baseCol, hov ? 0.30f : 0.17f), 4.0f);
    dl->AddRect(a, b,
                hov ? Glass::kTeal : WithAlpha(Glass::kTeal, 0.52f + 0.18f * pulse),
                4.0f, 0, hov ? 2.0f : 1.15f);

    const float h = b.y - a.y;
    if (h >= em * 1.9f) {
        const float midY = a.y + h * 0.54f;
        DrawCenteredText(dl, Glass::GetFonts().semibold, em * 0.72f, a, ImVec2(b.x, midY),
                         Col(236, 245, 255, 0.96f), "PCIe Root");
        DrawCenteredText(dl, nullptr, em * 0.60f, ImVec2(a.x, midY - 2.0f), b,
                         WithAlpha(Glass::kTeal, hov ? 1.0f : 0.82f), "Click -> PCIe");
    } else {
        DrawCenteredText(dl, Glass::GetFonts().semibold, em * 0.70f, a, b,
                         Col(236, 245, 255, 0.96f), hov ? "Click -> PCIe" : "PCIe Root");
    }

    if (hov && Glass::TipBegin()) {
        ImGui::Text("PCIe Root Complex  [Click -> PCIe Fabric & Devices]");
        if (pcie.queried && pcie.totalDevices > 0) {
            ImGui::Text("Active Peak: PCIe Gen %d  \xC2\xB7  %d Active Endpoint Lanes",
                        pcie.highestGen, pcie.activeLanes);
            Glass::Secondary("%.1f GB/s aggregate endpoint bandwidth  \xC2\xB7  %d PCIe devices detected.",
                             pcie.totalEndpointBwGBs, pcie.totalDevices);
        } else {
            Glass::Secondary("Inspect PCIe Gen, lane widths, bandwidth, and endpoint topology.");
        }
        Glass::TipEnd();
    }
}

// ---------------------------------------------------------------------------
// CPU Model & Topology Analysis
// ---------------------------------------------------------------------------
using CoreTier = CpuFeatures::CoreTier;

struct CpuCoreModel {
    int id = 0;
    int l3Group = 0;
    int procGroup = 0;
    int effClass = 0;
    CoreTier tier = CoreTier::Medium;
    std::vector<int> threads;
    uint32_t l1iKB = 0, l1dKB = 0, l2KB = 0;
    uint16_t l1iWays = 0, l1dWays = 0, l2Ways = 0;
    uint16_t l1iLine = 64, l1dLine = 64, l2Line = 64;
    int l1iShared = 1, l1dShared = 1;
    uint32_t l2ClusterKB = 0;
    int l2SharedCores = 1;
    uint32_t l3DomainKB = 0;
    uint16_t l3Ways = 0;
    uint16_t l3Line = 64;
    int l3Shared = 1;
    int l3ClusterCores = 1;
};

struct CpuClusterModel {
    int id = 0;
    int l3Group = 0;
    int procGroup = 0;
    CoreTier tier = CoreTier::Medium;
    std::string label;
    std::vector<int> coreIndices;
    uint32_t l1iKB = 0, l1dKB = 0, l2KB = 0, l2SharedKB = 0;
    uint16_t l2Ways = 0, l2Line = 64;
    int l2SharedCores = 1;
    uint32_t l3KB = 0;
    uint16_t l3Ways = 0;
    uint16_t l3Line = 64;
    int l3Shared = 1;
    bool hasSharedL2Bar = false;
};

struct CpuExplorerModel {
    std::vector<CpuCoreModel> cores;
    std::vector<CpuClusterModel> clusters;
    std::vector<int> socCoreIndices;
    std::string vendorShort;
    std::string fabricName;
    bool isZenChiplet = false;
    bool isMesh = false;
    bool hasBigTier = false;
    bool hasMediumTier = false;
    bool hasSmallTier = false;
    bool hasSocTier = false;
    uint32_t totalL1IKB = 0, totalL1DKB = 0;
    uint32_t totalL1KB = 0, totalL2KB = 0, totalL3KB = 0, totalL4KB = 0;
    const CpuFeatures::CacheDesc* l1iSample = nullptr;
    const CpuFeatures::CacheDesc* l1dSample = nullptr;
    const CpuFeatures::CacheDesc* l2Sample = nullptr;
    const CpuFeatures::CacheDesc* l3Sample = nullptr;
    const CpuFeatures::CacheDesc* l4Sample = nullptr;
};

std::string ShortCpuVendor(const CpuFeatures& cpu)
{
    if (cpu.vendor == "AuthenticAMD") return "AMD";
    if (cpu.vendor == "GenuineIntel") return "Intel";
    if (HasCI(cpu.brand, "Qualcomm") || HasCI(cpu.brand, "Snapdragon") || HasCI(cpu.vendor, "QCOM")) return "Qualcomm";
    if (HasCI(cpu.brand, "Apple")) return "Apple";
    return cpu.vendor.empty() ? "CPU" : cpu.vendor;
}

CpuExplorerModel BuildCpuModel(const CpuFeatures& cpu)
{
    CpuExplorerModel m;
    m.vendorShort = ShortCpuVendor(cpu);

    const int nCores = std::max(1, cpu.physicalCores);
    m.cores.resize(static_cast<size_t>(nCores));
    for (int i = 0; i < nCores; ++i) m.cores[static_cast<size_t>(i)].id = i;

    bool anyExplicitTier = false;
    for (const auto& l : cpu.logical) {
        if (l.tier != CoreTier::Medium) anyExplicitTier = true;
        if (l.core < 0 || l.core >= nCores) continue;
        auto& c = m.cores[static_cast<size_t>(l.core)];
        c.l3Group = l.l3Group;
        c.procGroup = l.group;
        c.effClass = l.efficiencyClass;
        c.tier = l.tier;
        c.threads.push_back(l.index);
    }

    // Fall back to efficiencyClass tiering only if cpu.hybrid is true and logical.tier was left at default Medium.
    if (!anyExplicitTier && cpu.hybrid) {
        std::vector<int> classes;
        for (const auto& c : m.cores) {
            if (std::find(classes.begin(), classes.end(), c.effClass) == classes.end())
                classes.push_back(c.effClass);
        }
        std::sort(classes.begin(), classes.end());
        for (auto& c : m.cores) {
            if (classes.size() == 2) {
                c.tier = (c.effClass == classes[1]) ? CoreTier::Big : CoreTier::Small;
            } else if (classes.size() >= 3) {
                const int pClass = classes.back();
                const int eClass = classes[classes.size() - 2];
                if (c.effClass == pClass) c.tier = CoreTier::Big;
                else if (c.effClass == eClass) c.tier = CoreTier::Small;
                else c.tier = CoreTier::Soc;
            }
        }
    }

    for (const auto& c : m.cores) {
        if (c.tier == CoreTier::Big) m.hasBigTier = true;
        else if (c.tier == CoreTier::Medium) m.hasMediumTier = true;
        else if (c.tier == CoreTier::Small) m.hasSmallTier = true;
        else if (c.tier == CoreTier::Soc) m.hasSocTier = true;
    }

    // Cache summaries & accurate per-core allocations (handling P/E/Soc hybrid & shared L2 clusters)
    const CpuFeatures::CacheDesc* pL1I = nullptr;
    const CpuFeatures::CacheDesc* pL1D = nullptr;
    const CpuFeatures::CacheDesc* pL2 = nullptr;
    const CpuFeatures::CacheDesc* eL1I = nullptr;
    const CpuFeatures::CacheDesc* eL1D = nullptr;
    const CpuFeatures::CacheDesc* eL2 = nullptr;

    const int maxThreadsPerCore = [&] {
        int mt = 1;
        for (const auto& c : m.cores) mt = std::max(mt, static_cast<int>(c.threads.size()));
        return mt;
    }();

    for (const auto& cd : cpu.caches) {
        const uint32_t tot = cd.sizeKB * static_cast<uint32_t>(std::max(1, cd.instanceCount));
        if (cd.level == 1) {
            m.totalL1KB += tot;
            const bool matchP = cpu.hybrid && cpu.pCoreCount > 0 && cd.instanceCount == cpu.pCoreCount;
            const bool matchE = cpu.hybrid && cpu.eCoreCount > 0 && cd.instanceCount == cpu.eCoreCount;
            if (cd.type == 1) {
                m.totalL1IKB += tot;
                if (!m.l1iSample || cd.sizeKB > m.l1iSample->sizeKB) m.l1iSample = &cd;
                if (matchP) pL1I = &cd;
                else if (matchE) eL1I = &cd;
                else {
                    if (!pL1I || cd.sharedByLogical >= maxThreadsPerCore) pL1I = &cd;
                    if (!eL1I || cd.sharedByLogical == 1) eL1I = &cd;
                }
            } else if (cd.type == 2) {
                m.totalL1DKB += tot;
                if (!m.l1dSample || cd.sizeKB > m.l1dSample->sizeKB) m.l1dSample = &cd;
                if (matchP) pL1D = &cd;
                else if (matchE) eL1D = &cd;
                else {
                    if (!pL1D || cd.sizeKB >= pL1D->sizeKB) pL1D = &cd;
                    if (!eL1D || cd.sizeKB <= eL1D->sizeKB) eL1D = &cd;
                }
            }
        } else if (cd.level == 2) {
            m.totalL2KB += tot;
            if (!m.l2Sample || cd.sizeKB > m.l2Sample->sizeKB) m.l2Sample = &cd;
            if (cd.sharedByLogical <= maxThreadsPerCore) {
                if (!pL2 || cd.sizeKB > pL2->sizeKB) pL2 = &cd;
            } else {
                // Shared L2 (e.g. Intel E-core 4-core L2 module)
                if (!eL2 || cd.sizeKB >= eL2->sizeKB) eL2 = &cd;
            }
        } else if (cd.level == 3) {
            m.totalL3KB += tot;
            if (!m.l3Sample || cd.sizeKB > m.l3Sample->sizeKB) m.l3Sample = &cd;
        } else if (cd.level >= 4) {
            m.totalL4KB += tot;
            if (!m.l4Sample || cd.level > m.l4Sample->level) m.l4Sample = &cd;
        }
    }

    if (!pL2 && eL2) pL2 = eL2;

    // Count cores in each L3 domain for exact per-core shared L3 allocation
    const int maxL3Idx = [&] {
        int mx = std::max(0, cpu.l3Groups - 1);
        for (const auto& c : m.cores) mx = std::max(mx, c.l3Group);
        return mx;
    }();
    std::vector<int> coresInL3(static_cast<size_t>(maxL3Idx + 1), 0);
    for (const auto& c : m.cores) {
        if (c.l3Group >= 0 && c.l3Group <= maxL3Idx)
            ++coresInL3[static_cast<size_t>(c.l3Group)];
    }

    for (auto& c : m.cores) {
        const bool isBigOrMed = (c.tier == CoreTier::Big || c.tier == CoreTier::Medium);
        const CpuFeatures::CacheDesc* d1i = isBigOrMed ? (pL1I ? pL1I : eL1I) : (eL1I ? eL1I : pL1I);
        const CpuFeatures::CacheDesc* d1d = isBigOrMed ? (pL1D ? pL1D : eL1D) : (eL1D ? eL1D : pL1D);
        const CpuFeatures::CacheDesc* d2  = isBigOrMed ? (pL2  ? pL2  : eL2)  : (eL2  ? eL2  : pL2);

        if (d1i) {
            c.l1iKB = d1i->sizeKB;
            c.l1iWays = d1i->ways;
            c.l1iLine = d1i->lineBytes ? d1i->lineBytes : 64;
            c.l1iShared = d1i->sharedByLogical;
        }
        if (d1d) {
            c.l1dKB = d1d->sizeKB;
            c.l1dWays = d1d->ways;
            c.l1dLine = d1d->lineBytes ? d1d->lineBytes : 64;
            c.l1dShared = d1d->sharedByLogical;
        }
        if (d2) {
            const int coresSharing = (d2->sharedByLogical > maxThreadsPerCore) ? std::max(1, d2->sharedByLogical) : 1;
            c.l2ClusterKB = d2->sizeKB;
            c.l2SharedCores = coresSharing;
            c.l2KB = d2->sizeKB / static_cast<uint32_t>(coresSharing);
            c.l2Ways = d2->ways;
            c.l2Line = d2->lineBytes ? d2->lineBytes : 64;
        }
        if (m.l3Sample) {
            const bool lpNoL3 = (c.tier == CoreTier::Soc && cpu.l3Groups > 1 &&
                                 m.l3Sample->sharedByLogical < static_cast<int>(cpu.logical.size()));
            if (!lpNoL3) {
                c.l3DomainKB = m.l3Sample->sizeKB;
                c.l3Ways = m.l3Sample->ways;
                c.l3Line = m.l3Sample->lineBytes ? m.l3Sample->lineBytes : 64;
                c.l3Shared = m.l3Sample->sharedByLogical;
                c.l3ClusterCores = (c.l3Group >= 0 && c.l3Group <= maxL3Idx)
                                 ? std::max(1, coresInL3[static_cast<size_t>(c.l3Group)])
                                 : std::max(1, nCores);
            }
        }
    }

    const bool amdZen = (cpu.vendor == "AuthenticAMD" && cpu.microarch.find("Zen") != std::string::npos);
    m.isZenChiplet = amdZen && (cpu.l3Groups > 1 || nCores >= 6);
    m.isMesh = !m.isZenChiplet && !cpu.hybrid && (nCores >= 10 || cpu.l3Groups > 1 ||
                cpu.microarch == "Skylake-X" || cpu.microarch == "Cascade Lake" ||
                cpu.microarch == "Sapphire Rapids" || cpu.microarch == "Emerald Rapids" ||
                cpu.microarch == "Granite Rapids");

    if (m.isZenChiplet) m.fabricName = "Infinity Fabric (cIOD / sIOD)";
    else if (cpu.hybrid && ShortCpuVendor(cpu) == "Qualcomm") m.fabricName = "SoC Oryon Interconnect";
    else if (cpu.hybrid) m.fabricName = "Ring + SoC Fabric";
    else if (m.isMesh) m.fabricName = "2D Mesh Interconnect";
    else m.fabricName = "Bi-Directional Ring Bus";

    // Separate SoC-island LP-E cores when non-Soc compute cores exist so they render inside the I/O / SoC Die.
    bool anyNonSoc = false;
    for (const auto& c : m.cores) {
        if (c.tier != CoreTier::Soc) { anyNonSoc = true; break; }
    }
    if (anyNonSoc) {
        for (int i = 0; i < nCores; ++i) {
            if (m.cores[static_cast<size_t>(i)].tier == CoreTier::Soc)
                m.socCoreIndices.push_back(i);
        }
    }

    auto populateClusterCaches = [&](CpuClusterModel& cl, bool sharedL2Bar) {
        if (cl.coreIndices.empty()) return;
        const auto& c0 = m.cores[static_cast<size_t>(cl.coreIndices[0])];
        cl.l1iKB = c0.l1iKB;
        cl.l1dKB = c0.l1dKB;
        cl.l2KB = c0.l2KB;
        cl.l2SharedKB = c0.l2ClusterKB;
        cl.l2Ways = c0.l2Ways;
        cl.l2Line = c0.l2Line;
        cl.l2SharedCores = c0.l2SharedCores;
        cl.hasSharedL2Bar = sharedL2Bar && (c0.l2ClusterKB > 0);
        if (m.l3Sample && cl.tier != CoreTier::Soc) {
            cl.l3KB = m.l3Sample->sizeKB;
            cl.l3Ways = m.l3Sample->ways;
            cl.l3Line = m.l3Sample->lineBytes ? m.l3Sample->lineBytes : 64;
            cl.l3Shared = m.l3Sample->sharedByLogical;
        }
    };

    // Build visual compute clusters
    if (cpu.hybrid) {
        const CoreTier order[] = { CoreTier::Big, CoreTier::Medium, CoreTier::Small, CoreTier::Soc };
        for (CoreTier wantTier : order) {
            if (wantTier == CoreTier::Soc && anyNonSoc) continue; // rendered in SoC Island
            std::vector<int> ids;
            for (int i = 0; i < nCores; ++i) {
                if (m.cores[static_cast<size_t>(i)].tier == wantTier) ids.push_back(i);
            }
            if (ids.empty()) continue;

            if (wantTier == CoreTier::Small && !cpu.isZenCompactHybrid) {
                // Intel E-cores: group tightly in 4-core clusters sharing one L2 bar underneath
                const int modCount = static_cast<int>((ids.size() + 3) / 4);
                for (int k = 0; k < modCount; ++k) {
                    CpuClusterModel cl;
                    cl.id = static_cast<int>(m.clusters.size());
                    cl.tier = wantTier;
                    cl.procGroup = m.cores[static_cast<size_t>(ids[static_cast<size_t>(k * 4)])].procGroup;
                    cl.l3Group = m.cores[static_cast<size_t>(ids[static_cast<size_t>(k * 4)])].l3Group;
                    char lb[32];
                    std::snprintf(lb, sizeof(lb), "E-Core Cluster %d", k);
                    cl.label = lb;
                    for (size_t j = static_cast<size_t>(k * 4); j < std::min(ids.size(), static_cast<size_t>((k + 1) * 4)); ++j)
                        cl.coreIndices.push_back(ids[j]);
                    populateClusterCaches(cl, true);
                    m.clusters.push_back(std::move(cl));
                }
            } else if (m.isZenChiplet) {
                // Split by L3 CCX domain so Zen Classic and Zen-c compact CCXs stay distinct
                const int maxL3 = std::max(1, maxL3Idx + 1);
                for (int g = 0; g < maxL3; ++g) {
                    std::vector<int> sub;
                    for (int cid : ids) {
                        if (m.cores[static_cast<size_t>(cid)].l3Group == g) sub.push_back(cid);
                    }
                    if (sub.empty()) continue;
                    CpuClusterModel cl;
                    cl.id = static_cast<int>(m.clusters.size());
                    cl.tier = wantTier;
                    cl.l3Group = g;
                    cl.procGroup = m.cores[static_cast<size_t>(sub[0])].procGroup;
                    char lb[40];
                    if (wantTier == CoreTier::Small && cpu.isZenCompactHybrid)
                        std::snprintf(lb, sizeof(lb), "Zen-c Compact CCX %d", g);
                    else if (cpu.isZenCompactHybrid)
                        std::snprintf(lb, sizeof(lb), "Zen Classic CCX %d", g);
                    else
                        std::snprintf(lb, sizeof(lb), "CCX %d", g);
                    cl.label = lb;
                    cl.coreIndices = std::move(sub);
                    populateClusterCaches(cl, false);
                    m.clusters.push_back(std::move(cl));
                }
            } else {
                CpuClusterModel cl;
                cl.id = static_cast<int>(m.clusters.size());
                cl.tier = wantTier;
                cl.procGroup = m.cores[static_cast<size_t>(ids[0])].procGroup;
                cl.l3Group = m.cores[static_cast<size_t>(ids[0])].l3Group;
                if (wantTier == CoreTier::Big) cl.label = "P-Core Cluster";
                else if (wantTier == CoreTier::Medium) cl.label = "Standard Cluster";
                else if (wantTier == CoreTier::Small) cl.label = cpu.isZenCompactHybrid ? "Zen-c Compact Cluster" : "E-Core Cluster";
                else cl.label = "LP-E SoC Island";
                cl.coreIndices = std::move(ids);
                populateClusterCaches(cl, false);
                m.clusters.push_back(std::move(cl));
            }
        }
    } else {
        const int maxL3 = std::max(1, cpu.l3Groups);
        for (int g = 0; g < maxL3; ++g) {
            CpuClusterModel cl;
            cl.id = g;
            cl.l3Group = g;
            cl.tier = m.cores[0].tier;
            for (int i = 0; i < nCores; ++i) {
                if (m.cores[static_cast<size_t>(i)].l3Group == g) {
                    cl.procGroup = m.cores[static_cast<size_t>(i)].procGroup;
                    cl.coreIndices.push_back(i);
                }
            }
            if (cl.coreIndices.empty()) continue;
            char lb[32];
            if (m.isZenChiplet) std::snprintf(lb, sizeof(lb), "CCX %d", g);
            else if (maxL3 > 1) std::snprintf(lb, sizeof(lb), "L3 Domain %d", g);
            else std::snprintf(lb, sizeof(lb), "Compute Die");
            cl.label = lb;
            populateClusterCaches(cl, false);
            m.clusters.push_back(std::move(cl));
        }
        if (m.clusters.empty()) {
            CpuClusterModel cl;
            cl.label = "Compute Die";
            cl.tier = m.cores[0].tier;
            for (int i = 0; i < nCores; ++i) cl.coreIndices.push_back(i);
            populateClusterCaches(cl, false);
            m.clusters.push_back(std::move(cl));
        }
    }

    return m;
}

ImU32 CoreTierColor(CoreTier tier, bool isAmdZen, int l3Group, ImU32 vendorAcc)
{
    if (tier == CoreTier::Big) return Col(28, 152, 255); // Electric blue/cyan
    if (tier == CoreTier::Small) return Glass::kOrange;   // Warm amber/gold
    if (tier == CoreTier::Soc) return Mix32(Glass::kTeal, Glass::kGreen, 0.45f);
    if (isAmdZen) return Mix32(vendorAcc, Hsv(0.03f + 0.03f * (l3Group % 4), 0.78f, 1.0f), 0.35f);
    return Glass::kBlue;
}

const char* CoreTierPrefix(CoreTier tier, bool hybrid, bool isZenCompact)
{
    if (!hybrid) return "C";
    if (tier == CoreTier::Big) return "P";
    if (tier == CoreTier::Small) return isZenCompact ? "c" : "E";
    if (tier == CoreTier::Soc) return "LP";
    return "C";
}

const char* CoreTierBadge(CoreTier tier, bool isZenCompact)
{
    if (tier == CoreTier::Big) return "P";
    if (tier == CoreTier::Small) return isZenCompact ? "c" : "E";
    if (tier == CoreTier::Soc) return "LP-E";
    return "";
}

void DrawCoreTile(ImDrawList* dl, const CpuExplorerModel& model, const CpuCoreModel& core,
                  const CpuFeatures& cpu, const std::vector<float>& cpuLoad,
                  ImVec2 a, ImVec2 b, ImU32 vendorAcc, float time, bool reducedMotion)
{
    const float w = b.x - a.x, h = b.y - a.y;
    const float em = Glass::Em();
    const bool isBig = (core.tier == CoreTier::Big);
    const bool isSmall = (core.tier == CoreTier::Small);
    const bool isSoc = (core.tier == CoreTier::Soc);
    const ImU32 tierCol = CoreTierColor(core.tier, model.isZenChiplet, core.l3Group, vendorAcc);

    float avgLoad = 0.0f;
    const int nThreads = std::max(1, static_cast<int>(core.threads.size()));
    for (int t = 0; t < nThreads; ++t) {
        const int tidx = (t < static_cast<int>(core.threads.size())) ? core.threads[static_cast<size_t>(t)] : -1;
        avgLoad = std::max(avgLoad, ReadThreadLoad(cpu, cpuLoad, core.id, t, tidx));
    }

    // Tile background per tier
    const float rounding = isBig ? 5.5f : (isSmall ? 3.0f : (isSoc ? std::min(w, h) * 0.42f : 4.0f));
    const ImU32 bgTop = isBig
        ? Mix32(Col(24, 34, 52), tierCol, 0.14f + 0.18f * avgLoad)
        : (isSmall ? Mix32(Col(28, 25, 22), tierCol, 0.10f + 0.16f * avgLoad)
                   : Mix32(Col(26, 30, 42), tierCol, 0.08f + 0.14f * avgLoad));
    const ImU32 bgBot = Mix32(Col(12, 15, 24), tierCol, 0.04f + 0.08f * avgLoad);
    GradRect(dl, a, b, rounding, bgTop, bgBot, 0.96f);

    // Big-core metallic sheen & corner armor bevels
    if (isBig && w >= 24.0f && h >= 24.0f) {
        dl->PushClipRect(a, b, true);
        const ImVec2 s0(a.x + w * 0.06f, a.y), s1(a.x + w * 0.46f, a.y);
        const ImVec2 s2(a.x + w * 0.18f, b.y), s3(a.x - w * 0.10f, b.y);
        dl->AddQuadFilled(s0, s1, s2, s3, Col(190, 235, 255, 0.065f));
        dl->PopClipRect();

        const float bl = std::clamp(std::min(w, h) * 0.18f, 4.0f, 9.0f);
        const ImU32 armor = WithAlpha(Col(110, 220, 255), 0.72f);
        dl->AddLine(ImVec2(a.x + 1.5f, a.y + bl), ImVec2(a.x + 1.5f, a.y + 1.5f), armor, 1.8f);
        dl->AddLine(ImVec2(a.x + 1.5f, a.y + 1.5f), ImVec2(a.x + bl, a.y + 1.5f), armor, 1.8f);
        dl->AddLine(ImVec2(b.x - bl, a.y + 1.5f), ImVec2(b.x - 1.5f, a.y + 1.5f), armor, 1.8f);
        dl->AddLine(ImVec2(b.x - 1.5f, a.y + 1.5f), ImVec2(b.x - 1.5f, a.y + bl), armor, 1.8f);
        dl->AddLine(ImVec2(a.x + 1.5f, b.y - bl), ImVec2(a.x + 1.5f, b.y - 1.5f), armor, 1.8f);
        dl->AddLine(ImVec2(a.x + 1.5f, b.y - 1.5f), ImVec2(a.x + bl, b.y - 1.5f), armor, 1.8f);
        dl->AddLine(ImVec2(b.x - bl, b.y - 1.5f), ImVec2(b.x - 1.5f, b.y - 1.5f), armor, 1.8f);
        dl->AddLine(ImVec2(b.x - 1.5f, b.y - 1.5f), ImVec2(b.x - 1.5f, b.y - bl), armor, 1.8f);
    } else if (isSmall && w >= 18.0f && h >= 18.0f) {
        // Tight chamfered die-density inner trim for E-cores / Zen-c
        dl->AddRect(ImVec2(a.x + 2.0f, a.y + 2.0f), ImVec2(b.x - 2.0f, b.y - 2.0f),
                    WithAlpha(tierCol, 0.22f), 2.0f, 0, 1.0f);
    }

    // Header label (e.g. C0 / P0 / E8 / c4) + tier badge when hybrid
    const bool showHeader = (h >= 22.0f && w >= 20.0f);
    const float headH = showHeader ? std::clamp(h * 0.23f, 10.0f, em * 1.05f) : 0.0f;
    if (showHeader) {
        char cid[16];
        std::snprintf(cid, sizeof(cid), "%s%d", CoreTierPrefix(core.tier, cpu.hybrid, cpu.isZenCompactHybrid), core.id);
        const char* badge = cpu.hybrid ? CoreTierBadge(core.tier, cpu.isZenCompactHybrid) : "";
        const bool showBadge = (*badge != '\0') && (w >= em * 2.5f);
        const float badgeW = showBadge ? (isBig ? em * 1.5f : em * 1.25f) : 0.0f;
        DrawTextFit(dl, Glass::GetFonts().semibold, std::clamp(headH * 0.78f, 8.0f, em * 0.78f),
                    ImVec2(a.x + 4.5f, a.y + 2.5f), w - 9.0f - badgeW, Col(228, 236, 248, 0.90f), cid);
        if (showBadge) {
            const ImVec2 ba(b.x - 4.0f - badgeW, a.y + 2.5f), bb(b.x - 4.0f, a.y + headH);
            dl->AddRectFilled(ba, bb, WithAlpha(tierCol, 0.26f), 2.5f);
            dl->AddRect(ba, bb, WithAlpha(tierCol, 0.65f), 2.5f);
            DrawCenteredText(dl, Glass::GetFonts().bold, std::clamp(headH * 0.65f, 7.5f, em * 0.64f),
                             ba, bb, Col(242, 248, 255, 0.96f), isBig ? "BIG" : badge);
        }
    }

    // Private L1I + L1D + L2 sub-strips at the bottom (individually hoverable when large enough)
    const bool showCacheStrips = (h >= 20.0f && w >= 18.0f);
    const float pad = std::clamp(w * 0.07f, 2.0f, 4.5f);
    const bool labeledStrips = (h >= 42.0f && w >= 42.0f);
    const float zenCScale = (isSmall && cpu.isZenCompactHybrid) ? 0.72f : 1.0f;
    const float stripH = showCacheStrips
        ? (labeledStrips ? std::clamp(h * 0.21f * zenCScale, 9.5f, em * 1.05f)
                         : std::clamp(h * 0.14f * zenCScale, 3.2f, 6.5f))
        : 0.0f;

    ImVec2 l1iA{}, l1iB{}, l1dA{}, l1dB{}, l2A{}, l2B{};
    if (showCacheStrips) {
        const float sy0 = b.y - pad - stripH;
        const float sy1 = b.y - pad;
        const float swTotal = w - pad * 2.0f;
        const float gap = 1.5f;
        const float sW = (swTotal - gap * 2.0f) / 3.0f;
        const ImU32 cL1I = Glass::kPurple;
        const ImU32 cL1D = Glass::kTeal;
        const ImU32 cL2  = Glass::kGreen;

        l1iA = ImVec2(a.x + pad, sy0);                         l1iB = ImVec2(a.x + pad + sW, sy1);
        l1dA = ImVec2(a.x + pad + sW + gap, sy0);              l1dB = ImVec2(a.x + pad + sW * 2.0f + gap, sy1);
        l2A  = ImVec2(a.x + pad + (sW + gap) * 2.0f, sy0);     l2B  = ImVec2(a.x + pad + swTotal, sy1);

        const float fillAlpha = isSmall ? 0.65f : 0.78f;
        dl->AddRectFilled(l1iA, l1iB, WithAlpha(cL1I, fillAlpha * 0.42f), 2.0f);
        dl->AddRect(l1iA, l1iB, WithAlpha(cL1I, fillAlpha), 2.0f);
        dl->AddRectFilled(l1dA, l1dB, WithAlpha(cL1D, fillAlpha * 0.42f), 2.0f);
        dl->AddRect(l1dA, l1dB, WithAlpha(cL1D, fillAlpha), 2.0f);
        dl->AddRectFilled(l2A,  l2B,  WithAlpha(cL2,  fillAlpha * 0.44f), 2.0f);
        dl->AddRect(l2A,  l2B,  WithAlpha(cL2,  fillAlpha), 2.0f);

        if (labeledStrips) {
            const float cfs = std::clamp(stripH * 0.68f, 7.5f, em * 0.60f);
            char t1i[24], t1d[24], t2[24];
            if (w >= em * 5.2f) {
                if (core.l1iKB) std::snprintf(t1i, sizeof(t1i), "L1I %s", FormatCompactCacheKB(core.l1iKB).c_str());
                else std::snprintf(t1i, sizeof(t1i), "L1I");
                if (core.l1dKB) std::snprintf(t1d, sizeof(t1d), "L1D %s", FormatCompactCacheKB(core.l1dKB).c_str());
                else std::snprintf(t1d, sizeof(t1d), "L1D");
                if (core.l2KB)  std::snprintf(t2,  sizeof(t2),  "L2 %s",  FormatCompactCacheKB(core.l2KB).c_str());
                else std::snprintf(t2,  sizeof(t2),  "L2");
            } else {
                std::snprintf(t1i, sizeof(t1i), "L1I");
                std::snprintf(t1d, sizeof(t1d), "L1D");
                std::snprintf(t2,  sizeof(t2),  "L2");
            }
            DrawCenteredText(dl, Glass::GetFonts().semibold, cfs, l1iA, l1iB, Col(242, 228, 255, 0.94f), t1i);
            DrawCenteredText(dl, Glass::GetFonts().semibold, cfs, l1dA, l1dB, Col(220, 248, 255, 0.94f), t1d);
            DrawCenteredText(dl, Glass::GetFonts().semibold, cfs, l2A,  l2B,  Col(220, 252, 232, 0.94f), t2);
        }
    }

    // Live per-thread SMT activity bars
    const float barTop = a.y + headH + 2.5f;
    const float barBot = b.y - pad - (showCacheStrips ? (stripH + 3.0f) : 0.0f);
    if (barBot > barTop + 3.0f) {
        const float bwTotal = w - pad * 2.0f;
        const float bgap = (nThreads > 1) ? std::clamp(bwTotal * 0.08f, 1.5f, 4.0f) : 0.0f;
        const float tw = (bwTotal - bgap * (nThreads - 1)) / nThreads;
        for (int t = 0; t < nThreads; ++t) {
            const int tidx = (t < static_cast<int>(core.threads.size())) ? core.threads[static_cast<size_t>(t)] : -1;
            const float load = ReadThreadLoad(cpu, cpuLoad, core.id, t, tidx);
            const ImVec2 ta(a.x + pad + t * (tw + bgap), barTop);
            const ImVec2 tb(ta.x + tw, barBot);
            const bool idle = load < 0.02f;
            const ImU32 fill = idle ? Col(42, 46, 58, 0.90f) : Mix32(Col(54, 60, 74), tierCol, 0.25f + 0.75f * load);
            dl->AddRectFilled(ta, tb, fill, 2.0f);
            if (!idle) {
                const float fillH = (tb.y - ta.y) * std::max(0.15f, load);
                const ImVec2 fa(ta.x, tb.y - fillH);
                dl->AddRectFilled(fa, tb, WithAlpha(tierCol, 0.78f + 0.22f * load), 2.0f);
                if (load > 0.35f || isBig) dl->AddRect(ta, tb, WithAlpha(tierCol, 0.35f + 0.45f * load), 2.0f);
            } else {
                DrawHatchedRect(dl, ta, tb, Col(140, 150, 175, 0.28f), 4.0f);
            }
        }
    }

    // Hover interaction: allow individual L1I/L1D/L2 strips to take hover priority over core body
    char hid[32];
    std::snprintf(hid, sizeof(hid), "##core_%d", core.id);
    if (showCacheStrips && w >= 24.0f) ImGui::SetNextItemAllowOverlap();
    const bool coreHov = HitZone(hid, a, b);

    bool l1iHov = false, l1dHov = false, l2Hov = false;
    if (showCacheStrips && w >= 24.0f) {
        char s1i[36], s1d[36], s2[36];
        std::snprintf(s1i, sizeof(s1i), "##core_%d_l1i", core.id);
        std::snprintf(s1d, sizeof(s1d), "##core_%d_l1d", core.id);
        std::snprintf(s2,  sizeof(s2),  "##core_%d_l2",  core.id);
        l1iHov = HitZone(s1i, l1iA, l1iB);
        l1dHov = HitZone(s1d, l1dA, l1dB);
        l2Hov  = HitZone(s2,  l2A,  l2B);
        if (l1iHov) dl->AddRect(l1iA, l1iB, IM_COL32_WHITE, 2.0f, 0, 1.4f);
        if (l1dHov) dl->AddRect(l1dA, l1dB, IM_COL32_WHITE, 2.0f, 0, 1.4f);
        if (l2Hov)  dl->AddRect(l2A,  l2B,  IM_COL32_WHITE, 2.0f, 0, 1.4f);
    }

    const bool anyHov = coreHov || l1iHov || l1dHov || l2Hov;
    const ImU32 border = anyHov ? IM_COL32_WHITE : WithAlpha(tierCol, (isBig ? 0.55f : 0.35f) + 0.40f * avgLoad);
    dl->AddRect(a, b, border, rounding, 0, anyHov ? 1.8f : (isBig ? 1.35f : 1.0f));

    if ((l1iHov || l1dHov || l2Hov) && Glass::TipBegin()) {
        if (l1iHov) {
            const auto info = DescribeCacheRole(1, 1, cpu.has3DVCache, cpu.hasBllc, core.l1iKB);
            ImGui::Text("L1 Instruction Cache (L1I)  |  Core %d", core.id);
            ImGui::Text("Per-Core: %s  \xC2\xB7  Chip Total: %s",
                        core.l1iKB ? FormatSizeKB(core.l1iKB).c_str() : "-",
                        model.totalL1IKB ? FormatSizeKB(model.totalL1IKB).c_str() : "-");
            ImGui::Text("Assoc: %s  \xC2\xB7  Line: %u B  \xC2\xB7  Latency: %s",
                        FormatWays(core.l1iWays).c_str(), static_cast<unsigned>(core.l1iLine), info.latency);
            Glass::Secondary("Scope: Private per core (%d thread%s). %s",
                             core.l1iShared, core.l1iShared == 1 ? "" : "s", info.detail);
        } else if (l1dHov) {
            const auto info = DescribeCacheRole(1, 2, cpu.has3DVCache, cpu.hasBllc, core.l1dKB);
            ImGui::Text("L1 Data Cache (L1D)  |  Core %d", core.id);
            ImGui::Text("Per-Core: %s  \xC2\xB7  Chip Total: %s",
                        core.l1dKB ? FormatSizeKB(core.l1dKB).c_str() : "-",
                        model.totalL1DKB ? FormatSizeKB(model.totalL1DKB).c_str() : "-");
            ImGui::Text("Assoc: %s  \xC2\xB7  Line: %u B  \xC2\xB7  Latency: %s",
                        FormatWays(core.l1dWays).c_str(), static_cast<unsigned>(core.l1dLine), info.latency);
            Glass::Secondary("Scope: Private per core (%d thread%s). %s",
                             core.l1dShared, core.l1dShared == 1 ? "" : "s", info.detail);
        } else {
            const auto info = DescribeCacheRole(2, 0, cpu.has3DVCache, cpu.hasBllc, core.l2KB);
            ImGui::Text("L2 Unified Cache  |  Core %d", core.id);
            if (core.l2SharedCores > 1 && core.l2ClusterKB > 0) {
                ImGui::Text("Per-Core Share: %s (%s cluster / %d cores)  \xC2\xB7  Chip Total: %s",
                            FormatSizeKB(core.l2KB).c_str(), FormatSizeKB(core.l2ClusterKB).c_str(),
                            core.l2SharedCores, model.totalL2KB ? FormatSizeKB(model.totalL2KB).c_str() : "-");
            } else {
                ImGui::Text("Per-Core: %s  \xC2\xB7  Chip Total: %s",
                            core.l2KB ? FormatSizeKB(core.l2KB).c_str() : "-",
                            model.totalL2KB ? FormatSizeKB(model.totalL2KB).c_str() : "-");
            }
            ImGui::Text("Assoc: %s  \xC2\xB7  Line: %u B  \xC2\xB7  Latency: %s",
                        FormatWays(core.l2Ways).c_str(), static_cast<unsigned>(core.l2Line), info.latency);
            Glass::Secondary("Scope: %s. %s",
                             core.l2SharedCores > 1 ? "Shared across compact E-core module" : "Private to core",
                             info.detail);
        }
        Glass::TipEnd();
    } else if (coreHov && Glass::TipBegin()) {
        const char* tierName = !cpu.hybrid ? (model.isZenChiplet ? "Standard Zen Core" : "Standard Physical Core")
                             : (core.tier == CoreTier::Big ? "Performance / Prime Core (Big)"
                             : (core.tier == CoreTier::Medium ? "Standard Core (Medium)"
                             : (core.tier == CoreTier::Small ? (cpu.isZenCompactHybrid ? "Zen-c Compact Core (Small)" : "Efficiency Core (E-Core / Small)")
                                                             : "Low-Power SoC Island Core (LP-E)")));
        ImGui::Text("Core %d  |  %s", core.id, tierName);
        if (cpu.groupCount > 1)
            Glass::Secondary("L3 Domain %d  \xC2\xB7  Processor Group %d", core.l3Group, core.procGroup);
        else
            Glass::Secondary("L3 Domain %d  \xC2\xB7  Efficiency Class %d", core.l3Group, core.effClass);
        for (size_t t = 0; t < core.threads.size(); ++t) {
            const int tidx = core.threads[t];
            const float load = ReadThreadLoad(cpu, cpuLoad, core.id, static_cast<int>(t), tidx);
            ImGui::Text("Thread %zu (CPU %d): %.1f%%%s", t, tidx, load * 100.0f, load < 0.02f ? " (idle/parked)" : "");
        }
        if (core.l1iKB || core.l1dKB || core.l2KB) {
            if (core.l2SharedCores > 1 && core.l2ClusterKB > 0) {
                Glass::Secondary("L1I %s (%s)  \xC2\xB7  L1D %s (%s)  \xC2\xB7  L2 %s/core (%s / %dC, %s)",
                                 core.l1iKB ? FormatSizeKB(core.l1iKB).c_str() : "-", FormatWays(core.l1iWays).c_str(),
                                 core.l1dKB ? FormatSizeKB(core.l1dKB).c_str() : "-", FormatWays(core.l1dWays).c_str(),
                                 FormatSizeKB(core.l2KB).c_str(), FormatSizeKB(core.l2ClusterKB).c_str(),
                                 core.l2SharedCores, FormatWays(core.l2Ways).c_str());
            } else {
                Glass::Secondary("L1I %s (%s)  \xC2\xB7  L1D %s (%s)  \xC2\xB7  L2 %s (%s)",
                                 core.l1iKB ? FormatSizeKB(core.l1iKB).c_str() : "-", FormatWays(core.l1iWays).c_str(),
                                 core.l1dKB ? FormatSizeKB(core.l1dKB).c_str() : "-", FormatWays(core.l1dWays).c_str(),
                                 core.l2KB  ? FormatSizeKB(core.l2KB).c_str()  : "-", FormatWays(core.l2Ways).c_str());
            }
        }
        if (core.l3DomainKB > 0) {
            const uint32_t l3PerCoreKB = core.l3DomainKB / static_cast<uint32_t>(std::max(1, core.l3ClusterCores));
            Glass::Secondary("Shared L3: %s / core  (%s cluster / %d core%s, %s, %uB)",
                             FormatSizeKB(l3PerCoreKB).c_str(), FormatSizeKB(core.l3DomainKB).c_str(),
                             core.l3ClusterCores, core.l3ClusterCores == 1 ? "" : "s",
                             FormatWays(core.l3Ways).c_str(), static_cast<unsigned>(core.l3Line));
        }
        if (isSmall && cpu.isZenCompactHybrid) {
            Glass::Secondary("Zen-c Compact Architecture: ~35%% smaller core die area & reduced L3 per core vs classic Zen.");
        }
        (void)time; (void)reducedMotion;
        Glass::TipEnd();
    }
}

void DrawSocCoreCapsule(ImDrawList* dl, const CpuCoreModel& core, const CpuFeatures& cpu,
                        const std::vector<float>& cpuLoad, ImVec2 a, ImVec2 b)
{
    const float w = b.x - a.x, h = b.y - a.y;
    const float em = Glass::Em();
    const ImU32 socCol = Mix32(Glass::kTeal, Glass::kGreen, 0.45f);
    const float r = std::min(w, h) * 0.45f;

    float load = 0.0f;
    const int nThreads = std::max(1, static_cast<int>(core.threads.size()));
    for (int t = 0; t < nThreads; ++t) {
        const int tidx = (t < static_cast<int>(core.threads.size())) ? core.threads[static_cast<size_t>(t)] : -1;
        load = std::max(load, ReadThreadLoad(cpu, cpuLoad, core.id, t, tidx));
    }

    GradRect(dl, a, b, r, Mix32(Col(18, 42, 46), socCol, 0.16f + 0.30f * load), Col(10, 24, 28), 0.96f);
    if (load > 0.02f) {
        const float fw = std::max(r * 1.2f, w * load);
        dl->PushClipRect(a, ImVec2(a.x + fw, b.y), true);
        dl->AddRectFilled(a, b, WithAlpha(socCol, 0.28f + 0.35f * load), r);
        dl->PopClipRect();
    }

    char lbl[24];
    std::snprintf(lbl, sizeof(lbl), w >= em * 4.0f ? "LP-E %d" : "LP%d", core.id);
    DrawCenteredText(dl, Glass::GetFonts().semibold, std::clamp(h * 0.56f, 8.0f, em * 0.68f),
                     a, b, Col(220, 252, 245, 0.95f), lbl);

    char hid[32];
    std::snprintf(hid, sizeof(hid), "##soc_core_%d", core.id);
    const bool hov = HitZone(hid, a, b);
    dl->AddRect(a, b, hov ? IM_COL32_WHITE : WithAlpha(socCol, 0.65f + 0.30f * load), r, 0, hov ? 1.6f : 1.1f);
    if (hov && Glass::TipBegin()) {
        ImGui::Text("LP-E Micro-Core %d  |  Low-Power SoC Island", core.id);
        for (size_t t = 0; t < core.threads.size(); ++t) {
            const int tidx = core.threads[t];
            const float tLoad = ReadThreadLoad(cpu, cpuLoad, core.id, static_cast<int>(t), tidx);
            ImGui::Text("Thread %zu (CPU %d): %.1f%%", t, tidx, tLoad * 100.0f);
        }
        if (core.l1iKB || core.l1dKB || core.l2KB) {
            Glass::Secondary("L1I %s  \xC2\xB7  L1D %s  \xC2\xB7  L2 %s (No L3 ring access)",
                             core.l1iKB ? FormatSizeKB(core.l1iKB).c_str() : "-",
                             core.l1dKB ? FormatSizeKB(core.l1dKB).c_str() : "-",
                             core.l2KB  ? FormatSizeKB(core.l2KB).c_str()  : "-");
        }
        Glass::Secondary("Resides on the isolated SoC die so the main Compute Tile & L3 ring can fully power-gate during idle, audio, or video playback.");
        Glass::TipEnd();
    }
}

void Draw3DStackedCacheSlab(ImDrawList* dl, ImVec2 a, ImVec2 b, bool is3DV, bool isBllc,
                            float time, bool reducedMotion, const char* badgeText)
{
    const float em = Glass::Em();
    const float h = b.y - a.y;
    const float slabDrop = std::clamp(h * 0.34f, 6.0f, 12.0f);
    const float skewX = std::clamp(slabDrop * 0.85f, 5.0f, 11.0f);
    const float pulse = reducedMotion ? 0.55f : (0.5f + 0.5f * std::sin(time * 2.5f));

    const ImU32 glowCol   = is3DV ? Col(56, 232, 148) : Col(56, 212, 255);
    const ImU32 rimCol    = is3DV ? Col(245, 206, 86) : Col(120, 230, 255);
    const ImU32 topLeftC  = is3DV ? Col(36, 128, 92)  : Col(28, 92, 198);
    const ImU32 topRightC = is3DV ? Col(185, 148, 42) : Col(48, 178, 240);
    const ImU32 frontTop  = is3DV ? Col(22, 82, 64)   : Col(22, 68, 152);
    const ImU32 frontBot  = is3DV ? Col(12, 42, 34)   : Col(12, 36, 86);

    // Base L3 silicon die layer underneath
    const ImVec2 baseA(a.x, a.y + slabDrop), baseB(b.x, b.y);
    GradRect(dl, baseA, baseB, 4.0f, Col(24, 30, 44), Col(12, 16, 26), 0.96f);
    dl->AddRect(baseA, baseB, WithAlpha(glowCol, 0.45f), 4.0f);

    // Vertical Through-Silicon Via (TSV) micro-pillars bridging base L3 and stacked SRAM
    const float viaSpan = (b.x - a.x) - skewX * 2.0f;
    const int nVias = std::clamp(static_cast<int>(viaSpan / 10.0f), 8, 36);
    for (int i = 0; i < nVias; ++i) {
        const float vx = a.x + skewX + viaSpan * (static_cast<float>(i) + 0.5f) / nVias;
        const float wave = reducedMotion ? 0.6f : (0.45f + 0.55f * std::sin(time * 3.5f + i * 0.55f));
        dl->AddLine(ImVec2(vx, baseA.y + 3.0f), ImVec2(vx, a.y + slabDrop * 0.58f),
                    WithAlpha(rimCol, 0.30f + 0.45f * wave), 1.4f);
    }

    // 3D isometric top bevel face + stacked SRAM front slab
    const ImVec2 t0(a.x + skewX, a.y);
    const ImVec2 t1(b.x - 2.0f, a.y);
    const ImVec2 t2(b.x - skewX - 2.0f, a.y + slabDrop * 0.58f);
    const ImVec2 t3(a.x + 2.0f, a.y + slabDrop * 0.58f);
    const int v0 = dl->VtxBuffer.Size;
    dl->AddQuadFilled(t0, t1, t2, t3, IM_COL32_WHITE);
    ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, v0, dl->VtxBuffer.Size, t0, t1, topLeftC, topRightC);
    dl->AddLine(t0, t1, WithAlpha(rimCol, 0.75f + 0.25f * pulse), 1.3f);
    dl->AddLine(t3, t2, WithAlpha(glowCol, 0.85f), 1.2f);

    const ImVec2 fA(a.x + 2.0f, a.y + slabDrop * 0.58f);
    const ImVec2 fB(b.x - skewX - 2.0f, b.y - 3.0f);
    GradRect(dl, fA, fB, 3.0f, frontTop, frontBot, 0.94f);
    dl->AddRect(ImVec2(fA.x - 1.0f, fA.y - 1.0f), ImVec2(fB.x + 1.0f, fB.y + 1.0f),
                WithAlpha(glowCol, 0.35f + 0.35f * pulse), 3.5f, 0, 1.3f);

    // Holographic pill badge on right side of slab
    if (badgeText && *badgeText && (fB.x - fA.x) > em * 8.0f) {
        const float bw = is3DV ? em * 5.8f : em * 3.4f;
        const float bh = std::clamp((fB.y - fA.y) * 0.72f, 11.0f, em * 1.1f);
        const ImVec2 pa(fB.x - bw - 6.0f, (fA.y + fB.y - bh) * 0.5f);
        const ImVec2 pb(fB.x - 6.0f, pa.y + bh);
        dl->AddRectFilled(pa, pb, WithAlpha(rimCol, 0.22f + 0.10f * pulse), bh * 0.5f);
        dl->AddRect(pa, pb, WithAlpha(rimCol, 0.85f), bh * 0.5f, 0, 1.1f);
        DrawCenteredText(dl, Glass::GetFonts().bold, std::clamp(bh * 0.64f, 7.5f, em * 0.66f),
                         pa, pb, Col(255, 250, 228, 0.98f), badgeText);
    }
    (void)isBllc;
}

void DrawL3Bar(ImDrawList* dl, const char* id, ImVec2 a, ImVec2 b, uint32_t sizeKB, uint16_t ways, uint16_t lineBytes,
               int sharedBy, uint32_t totalChipL3KB, bool has3DV, bool hasBllc, ImU32 accent, float time, bool reducedMotion)
{
    const float em = Glass::Em();
    const bool stacked3DV = has3DV && sizeKB >= 98304u;
    const bool stackedBllc = hasBllc && !stacked3DV;
    const bool hasStack = stacked3DV || stackedBllc;
    const ImU32 barAccent = stacked3DV ? Col(56, 232, 148) : (stackedBllc ? Col(56, 212, 255) : accent);

    if (hasStack) {
        Draw3DStackedCacheSlab(dl, a, b, stacked3DV, stackedBllc, time, reducedMotion,
                               stacked3DV ? "3D V-CACHE" : "bLLC");
    } else {
        GradRect(dl, a, b, 4.0f, Mix32(Col(28, 34, 48), barAccent, 0.18f),
                 Mix32(Col(14, 18, 28), barAccent, 0.10f), 0.96f);
    }

    char label[112];
    const float w = b.x - a.x;
    if (sizeKB > 0) {
        if (w >= em * 20.0f && ways > 0) {
            std::snprintf(label, sizeof(label), "%s Shared L3  \xC2\xB7  %s  \xC2\xB7  %uB",
                          FormatSizeKB(sizeKB).c_str(), FormatWays(ways).c_str(),
                          static_cast<unsigned>(lineBytes ? lineBytes : 64));
        } else if (w >= em * 11.0f && ways > 0) {
            std::snprintf(label, sizeof(label), "%s L3  \xC2\xB7  %s",
                          FormatSizeKB(sizeKB).c_str(), FormatWays(ways).c_str());
        } else {
            std::snprintf(label, sizeof(label), "%s Shared L3", FormatSizeKB(sizeKB).c_str());
        }
    } else {
        std::snprintf(label, sizeof(label), "Shared L3 Cache");
    }

    const ImVec2 txtA(a.x + 8.0f, hasStack ? a.y + (b.y - a.y) * 0.22f : a.y);
    const ImVec2 txtB(b.x - (hasStack ? (stacked3DV ? em * 6.5f : em * 4.2f) : 8.0f), b.y);
    DrawCenteredText(dl, Glass::GetFonts().semibold, std::clamp((b.y - a.y) * 0.46f, 9.0f, em * 0.78f),
                     txtA, txtB,
                     stacked3DV ? Col(236, 255, 224, 0.98f)
                                : (stackedBllc ? Col(220, 248, 255, 0.98f) : Col(220, 230, 248, 0.92f)),
                     label);

    const bool hov = HitZone(id, a, b);
    if (!hasStack || hov) {
        dl->AddRect(a, b, hov ? IM_COL32_WHITE : WithAlpha(barAccent, 0.55f), 4.0f, 0, hov ? 1.5f : 1.0f);
    }
    if (hov && Glass::TipBegin()) {
        const auto info = DescribeCacheRole(3, 0, stacked3DV, stackedBllc, sizeKB);
        ImGui::Text("Shared L3 Cache%s", stacked3DV ? "  [3D V-Cache]" : (stackedBllc ? "  [bLLC]" : ""));
        if (sizeKB > 0) {
            ImGui::Text("Domain Size: %s  \xC2\xB7  Chip Total: %s",
                        FormatSizeKB(sizeKB).c_str(),
                        totalChipL3KB ? FormatSizeKB(totalChipL3KB).c_str() : FormatSizeKB(sizeKB).c_str());
            ImGui::Text("Assoc: %s  \xC2\xB7  Line: %u B  \xC2\xB7  Latency: %s",
                        FormatWays(ways).c_str(), static_cast<unsigned>(lineBytes ? lineBytes : 64), info.latency);
            Glass::Secondary("Sharing Scope: %d logical thread%s in this L3 domain.", sharedBy, sharedBy == 1 ? "" : "s");
        }
        Glass::Secondary("%s", info.detail);
        Glass::TipEnd();
    }
}

void DrawClusterBox(ImDrawList* dl, const CpuExplorerModel& model, const CpuClusterModel& cl,
                    const CpuFeatures& cpu, const std::vector<float>& cpuLoad,
                    ImVec2 a, ImVec2 b, ImU32 vendorAcc, float time, bool reducedMotion)
{
    const float em = Glass::Em();
    const ImU32 tierAcc = CoreTierColor(cl.tier, model.isZenChiplet, cl.l3Group, vendorAcc);
    const ImU32 frameCol = (cpu.groupCount > 1)
                         ? WithAlpha(Hsv(0.08f + 0.31f * cl.procGroup, 0.68f, 1.0f), 0.75f)
                         : WithAlpha(tierAcc, 0.48f);
    DrawSiliconDieSlab(dl, a, b, 6.0f, frameCol, time, static_cast<uint32_t>(cl.id + 11), reducedMotion);

    const float pad = (cl.tier == CoreTier::Small) ? 5.5f : 7.0f;
    const float cwBox = b.x - a.x;
    const float headH = em * 1.15f;

    char hdr[96];
    std::string cacheTag;
    if (cwBox >= em * 10.5f && (cl.l1dKB || cl.l2KB)) {
        cacheTag = " \xC2\xB7 L1 " + FormatCompactCacheKB(cl.l1iKB + cl.l1dKB)
                 + " \xC2\xB7 L2 " + FormatCompactCacheKB(cl.hasSharedL2Bar ? cl.l2SharedKB : cl.l2KB);
        if (cl.l3KB > 0 && !model.isZenChiplet && cwBox >= em * 19.0f) {
            cacheTag += " \xC2\xB7 L3 " + FormatCompactCacheKB(cl.l3KB);
        }
    }
    if (cpu.groupCount > 1)
        std::snprintf(hdr, sizeof(hdr), "%s (%zuC, Grp %d)%s", cl.label.c_str(), cl.coreIndices.size(), cl.procGroup, cacheTag.c_str());
    else
        std::snprintf(hdr, sizeof(hdr), "%s (%zuC)%s", cl.label.c_str(), cl.coreIndices.size(), cacheTag.c_str());
    DrawTextFit(dl, Glass::GetFonts().semibold, em * 0.76f, ImVec2(a.x + pad, a.y + 4.0f), cwBox - pad * 2.0f,
                Col(235, 240, 250, 0.92f), hdr);

    const bool drawL3 = (cl.l3KB > 0) && model.isZenChiplet;
    const bool drawSharedL2 = cl.hasSharedL2Bar && !drawL3;
    const bool hasBottom3D = drawL3 && (cpu.has3DVCache && cl.l3KB >= 98304u || cpu.hasBllc);
    const float bottomBarH = drawL3
        ? std::clamp((b.y - a.y) * (hasBottom3D ? 0.22f : 0.16f), em * (hasBottom3D ? 1.45f : 1.1f), em * (hasBottom3D ? 2.05f : 1.45f))
        : (drawSharedL2 ? std::clamp((b.y - a.y) * 0.16f, em * 1.0f, em * 1.35f) : 0.0f);

    const ImVec2 ga(a.x + pad, a.y + headH + 2.0f);
    const ImVec2 gb(b.x - pad, b.y - pad - (bottomBarH > 0.0f ? (bottomBarH + 5.0f) : 0.0f));

    const int n = std::max(1, static_cast<int>(cl.coreIndices.size()));
    const float gw = std::max(1.0f, gb.x - ga.x);
    const float gh = std::max(1.0f, gb.y - ga.y);

    // Choose (cols, rows) to minimize empty wasted cells FIRST (so e.g. 8 cores NEVER draws a 3x3
    // 9-slot grid with an empty 9th-core gap), then match the cluster box aspect ratio cleanly.
    int cols = 1;
    if (drawSharedL2 && n <= 4) {
        cols = (gw >= gh * 1.8f) ? n : std::min(2, n);
    } else {
        const float boxAspect = gw / std::max(1.0f, gh);
        const float targetTileAspect = (cl.tier == CoreTier::Big) ? 1.15f : (cl.tier == CoreTier::Small ? 0.95f : 1.05f);
        int bestCols = 1;
        int bestWaste = 1000000;
        float bestScore = 1e9f;
        for (int c = 1; c <= n; ++c) {
            const int r = (n + c - 1) / c;
            const int waste = c * r - n;
            const float tileAspect = boxAspect * (static_cast<float>(r) / static_cast<float>(c));
            const float ratioErr = std::fabs(std::log(std::max(0.05f, tileAspect / targetTileAspect)));
            // Penalize extreme skinny/squished tiles if an exact factorization is absurdly tall/wide
            const bool extreme = (tileAspect < 0.28f || tileAspect > 4.2f);
            const int effWaste = waste + (extreme ? 100 : 0);
            if (effWaste < bestWaste || (effWaste == bestWaste && ratioErr < bestScore)) {
                bestWaste = effWaste;
                bestScore = ratioErr;
                bestCols = c;
            }
        }
        cols = bestCols;
    }
    const int rows = (n + cols - 1) / cols;
    const float gap = (cl.tier == CoreTier::Small) ? std::clamp(gw * 0.015f, 2.0f, 4.0f)
                                                   : std::clamp(gw * 0.020f, 3.0f, 5.5f);
    // Always fill the full width (gw) of the die/cluster box with cores
    const float cw = (gw - gap * (cols - 1)) / cols;
    float ch = (gh - gap * (rows - 1)) / rows;
    if (cpu.hybrid && cl.tier == CoreTier::Small) {
        ch = std::min(ch, em * 4.4f);
    }
    const float usedH = rows * ch + (rows - 1) * gap;
    const float ox = ga.x;
    const float oy = ga.y + std::max(0.0f, (gh - usedH) * 0.5f);

    // Subtle 2D Mesh lines behind cores when in Mesh mode
    if (model.isMesh && cols > 1 && rows > 1) {
        for (int c = 0; c < cols; ++c) {
            const float x = ox + c * (cw + gap) + cw * 0.5f;
            dl->AddLine(ImVec2(x, oy), ImVec2(x, oy + usedH), WithAlpha(vendorAcc, 0.28f), 1.4f);
        }
        for (int r = 0; r < rows; ++r) {
            const float y = oy + r * (ch + gap) + ch * 0.5f;
            dl->AddLine(ImVec2(ox, y), ImVec2(ox + gw, y), WithAlpha(vendorAcc, 0.28f), 1.4f);
        }
    }

    for (int k = 0; k < n; ++k) {
        const int gy = k / cols;
        const int gx = k % cols;
        const int rowStart = gy * cols;
        const int rowCount = std::min(cols, n - rowStart);
        // If a prime core count leaves a partial final row, stretch that row cleanly across gw
        const float rowCw = (rowCount < cols) ? ((gw - gap * (rowCount - 1)) / rowCount) : cw;
        const ImVec2 ca(ox + gx * (rowCw + gap), oy + gy * (ch + gap));
        const ImVec2 cb(ca.x + rowCw, ca.y + ch);
        DrawCoreTile(dl, model, model.cores[static_cast<size_t>(cl.coreIndices[static_cast<size_t>(k)])],
                     cpu, cpuLoad, ca, cb, vendorAcc, time, reducedMotion);
    }

    if (drawL3) {
        char l3id[32];
        std::snprintf(l3id, sizeof(l3id), "##ccx_l3_%d", cl.id);
        DrawL3Bar(dl, l3id, ImVec2(a.x + pad, b.y - pad - bottomBarH), ImVec2(b.x - pad, b.y - pad),
                  cl.l3KB, cl.l3Ways, cl.l3Line, cl.l3Shared, model.totalL3KB,
                  cpu.has3DVCache, cpu.hasBllc, tierAcc, time, reducedMotion);
    } else if (drawSharedL2) {
        const ImVec2 l2a(a.x + pad, b.y - pad - bottomBarH), l2b(b.x - pad, b.y - pad);
        GradRect(dl, l2a, l2b, 3.5f, Mix32(Col(24, 34, 28), Glass::kGreen, 0.22f), Col(12, 20, 16), 0.95f);
        char l2txt[64];
        std::snprintf(l2txt, sizeof(l2txt), "Shared L2: %s (%s)",
                      FormatSizeKB(cl.l2SharedKB).c_str(), FormatWays(cl.l2Ways).c_str());
        DrawCenteredText(dl, Glass::GetFonts().semibold, std::clamp(bottomBarH * 0.56f, 8.0f, em * 0.72f),
                         l2a, l2b, Col(215, 250, 228, 0.95f), l2txt);
        char l2id[32];
        std::snprintf(l2id, sizeof(l2id), "##eclust_l2_%d", cl.id);
        const bool l2hov = HitZone(l2id, l2a, l2b);
        dl->AddRect(l2a, l2b, l2hov ? IM_COL32_WHITE : WithAlpha(Glass::kGreen, 0.55f), 3.5f);
        if (l2hov && Glass::TipBegin()) {
            const auto info = DescribeCacheRole(2, 0, false, false, cl.l2SharedKB);
            ImGui::Text("E-Core Cluster Shared L2 Cache");
            ImGui::Text("Cluster L2: %s  (%s/core)  \xC2\xB7  Chip Total L2: %s",
                        FormatSizeKB(cl.l2SharedKB).c_str(), FormatSizeKB(cl.l2KB).c_str(),
                        model.totalL2KB ? FormatSizeKB(model.totalL2KB).c_str() : "-");
            ImGui::Text("Assoc: %s  \xC2\xB7  Line: %u B  \xC2\xB7  Latency: %s",
                        FormatWays(cl.l2Ways).c_str(), static_cast<unsigned>(cl.l2Line), info.latency);
            Glass::Secondary("Shared across %zu compact E-cores in this module. %s",
                             cl.coreIndices.size(), info.detail);
            Glass::TipEnd();
        }
    }
}

void DrawNpuTile(ImDrawList* dl, const char* id, ImVec2 a, ImVec2 b, const CpuFeatures::CpuAiInfo& ai,
                 float time, bool reducedMotion)
{
    const float em = Glass::Em();
    const float pulse = reducedMotion ? 0.55f : (0.5f + 0.5f * std::sin(time * 2.8f));
    const ImU32 npuCol = Mix32(Glass::kPurple, Glass::kTeal, 0.35f);
    GradRect(dl, a, b, 4.5f, Mix32(Col(26, 20, 44), npuCol, 0.25f + 0.12f * pulse), Col(12, 12, 24), 0.96f);

    const float h = b.y - a.y;
    const char* archTag = !ai.npuArch.empty() ? ai.npuArch.c_str() : "NPU";
    char topTxt[48], botTxt[48];
    std::snprintf(topTxt, sizeof(topTxt), "NPU (%s)", archTag);
    if (ai.npuTops > 0) std::snprintf(botTxt, sizeof(botTxt), "%d INT8 TOPS", ai.npuTops);
    else std::snprintf(botTxt, sizeof(botTxt), "AI Engine");

    if (h >= em * 1.9f) {
        const float midY = a.y + h * 0.52f;
        DrawCenteredText(dl, Glass::GetFonts().bold, em * 0.72f, a, ImVec2(b.x, midY),
                         Col(242, 232, 255, 0.98f), topTxt);
        DrawCenteredText(dl, Glass::GetFonts().semibold, em * 0.62f, ImVec2(a.x, midY - 1.5f), b,
                         WithAlpha(Glass::kTeal, 0.95f), botTxt);
    } else {
        char oneLine[64];
        if (ai.npuTops > 0) std::snprintf(oneLine, sizeof(oneLine), "NPU %s · %d TOPS", archTag, ai.npuTops);
        else std::snprintf(oneLine, sizeof(oneLine), "NPU (%s)", archTag);
        DrawCenteredText(dl, Glass::GetFonts().semibold, em * 0.68f, a, b, Col(240, 232, 255, 0.96f), oneLine);
    }

    const bool hov = HitZone(id, a, b);
    dl->AddRect(a, b, hov ? IM_COL32_WHITE : WithAlpha(npuCol, 0.60f + 0.30f * pulse), 4.5f, 0, hov ? 1.8f : 1.2f);
    if (hov && Glass::TipBegin()) {
        ImGui::Text("%s", !ai.npuName.empty() ? ai.npuName.c_str() : "Dedicated On-Die NPU");
        ImGui::Text("Architecture: %s  \xC2\xB7  Peak AI: %s",
                    archTag, ai.npuTops > 0 ? (std::to_string(ai.npuTops) + " INT8 TOPS").c_str() : "Detected");
        Glass::Secondary("Dedicated low-power Neural Processing Unit offloads sustained INT8/BF16 inference from CPU cores and GPU.");
        Glass::TipEnd();
    }
}

void DrawL4CacheTile(ImDrawList* dl, const CpuExplorerModel& model, ImVec2 a, ImVec2 b,
                     ImVec2 srcAnchor, float time, bool reducedMotion)
{
    const float em = Glass::Em();
    const float pulse = reducedMotion ? 0.55f : (0.5f + 0.5f * std::sin(time * 2.2f));
    const ImU32 l4Col = Col(42, 210, 235);

    // Animated high-bandwidth eDRAM/HBM bus traces from CPU die into L4+ tile
    const float busX = std::clamp(srcAnchor.x, a.x + em * 3.0f, b.x - em * 3.0f);
    for (int i = 0; i < 6; ++i) {
        const float off = (static_cast<float>(i) - 2.5f) * em * 0.7f;
        DrawAnimatedLink(dl, ImVec2(busX + off, srcAnchor.y), ImVec2(busX + off, a.y + 2.0f),
                         l4Col, 0.75f, time, i, reducedMotion);
    }

    GradRect(dl, a, b, 7.0f, Mix32(Col(16, 30, 48), l4Col, 0.22f + 0.08f * pulse), Col(10, 18, 30), 0.96f);

    // Subtle eDRAM/HBM bank blocks on left & right sides
    const float bankW = std::clamp((b.x - a.x) * 0.14f, em * 3.2f, em * 6.5f);
    const float bankPad = 6.0f;
    for (int side = 0; side < 2; ++side) {
        const float bx0 = (side == 0) ? (a.x + bankPad) : (b.x - bankPad - bankW);
        const float bh = ((b.y - a.y) - bankPad * 2.0f - 4.0f) * 0.5f;
        for (int r = 0; r < 2; ++r) {
            const ImVec2 ba(bx0, a.y + bankPad + r * (bh + 4.0f)), bb(bx0 + bankW, ba.y + bh);
            dl->AddRectFilled(ba, bb, WithAlpha(l4Col, 0.18f + 0.10f * pulse), 3.0f);
            dl->AddRect(ba, bb, WithAlpha(l4Col, 0.52f), 3.0f);
            DrawCenteredText(dl, nullptr, em * 0.60f, ba, bb, Col(195, 244, 255, 0.85f), "eDRAM/HBM");
        }
    }

    const int lvl = model.l4Sample ? model.l4Sample->level : 4;
    const uint16_t ways = model.l4Sample ? model.l4Sample->ways : 0;
    const uint16_t line = model.l4Sample && model.l4Sample->lineBytes ? model.l4Sample->lineBytes : 64;
    const int shared = model.l4Sample ? model.l4Sample->sharedByLogical : 0;

    char title[96], spec[96];
    std::snprintf(title, sizeof(title), "%s On-Package L%d+ Cache (eDRAM / HBM)", FormatSizeKB(model.totalL4KB).c_str(), lvl);
    std::snprintf(spec, sizeof(spec), "Assoc: %s  \xC2\xB7  Line: %u B  \xC2\xB7  Scope: %d Logical Thread%s",
                  FormatWays(ways).c_str(), static_cast<unsigned>(line), shared, shared == 1 ? "" : "s");

    const ImVec2 midA(a.x + bankW + 14.0f, a.y), midB(b.x - bankW - 14.0f, b.y);
    const float midY = (a.y + b.y) * 0.5f;
    DrawCenteredText(dl, Glass::GetFonts().bold, em * 0.84f, midA, ImVec2(midB.x, midY + 2.0f),
                     Col(215, 250, 255, 0.98f), title);
    DrawCenteredText(dl, nullptr, em * 0.70f, ImVec2(midA.x, midY - 1.0f), midB,
                     Col(175, 224, 242, 0.86f), spec);

    const bool hov = HitZone("##pkg_l4_tile", a, b);
    dl->AddRect(a, b, hov ? IM_COL32_WHITE : WithAlpha(l4Col, 0.55f + 0.30f * pulse), 7.0f, 0, hov ? 1.8f : 1.25f);
    if (hov && Glass::TipBegin()) {
        const auto info = DescribeCacheRole(lvl, 0, false, false, model.totalL4KB);
        ImGui::Text("On-Package L%d+ Cache (eDRAM / HBM)", lvl);
        ImGui::Text("Total Capacity: %s  \xC2\xB7  Assoc: %s  \xC2\xB7  Line: %u B",
                    FormatSizeKB(model.totalL4KB).c_str(), FormatWays(ways).c_str(), static_cast<unsigned>(line));
        ImGui::Text("Sharing Scope: %d logical threads  \xC2\xB7  Typical Latency: %s", shared, info.latency);
        Glass::Secondary("%s", info.detail);
        Glass::TipEnd();
    }
}

struct CpuDieResult {
    bool pcieClicked = false;
    bool igpuClicked = false;
    ImVec2 memAnchor{};
};

void DrawIgpuTile(ImDrawList* dl, const char* id, ImVec2 a, ImVec2 b,
                  const SystemGpuAdapterInfo& igpu, float time, bool reducedMotion, bool& clicked)
{
    const float em = Glass::Em();
    const float pulse = reducedMotion ? 0.55f : (0.5f + 0.5f * std::sin(time * 2.6f));
    const ImU32 col = Mix32(Glass::kTeal, Glass::kGreen, 0.35f);
    GradRect(dl, a, b, 4.0f, Mix32(Col(14, 34, 40), col, 0.20f + 0.10f * pulse), Col(10, 20, 26), 0.96f);

    const bool hov = HitZone(id, a, b);
    if (hov && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) clicked = true;
    dl->AddRect(a, b, hov ? IM_COL32_WHITE : WithAlpha(col, 0.62f + 0.25f * pulse), 4.0f, 0, hov ? 1.6f : 1.15f);

    const float h = b.y - a.y;
    char topTxt[48], subTxt[64];
    std::snprintf(topTxt, sizeof(topTxt), "On-Die iGPU  \xE2\x86\x92");
    std::snprintf(subTxt, sizeof(subTxt), "%d %s \xC2\xB7 UMA", igpu.units.units, igpu.units.unitName);
    if (h >= em * 2.15f) {
        const float mid = (a.y + b.y) * 0.5f;
        DrawCenteredText(dl, Glass::GetFonts().semibold, em * 0.70f, a, ImVec2(b.x, mid + 1.0f),
                         Col(220, 252, 245, 0.98f), topTxt);
        DrawCenteredText(dl, nullptr, em * 0.60f, ImVec2(a.x, mid - 1.0f), b,
                         WithAlpha(col, 0.92f), subTxt);
    } else {
        DrawCenteredText(dl, Glass::GetFonts().semibold, em * 0.68f, a, b, Col(220, 252, 245, 0.98f), topTxt);
    }

    if (hov && Glass::TipBegin()) {
        ImGui::Text("On-Die Integrated GPU (UMA)  [Click to inspect]");
        ImGui::Text("%s", igpu.name.c_str());
        ImGui::Text("%d %s (%d %s)  \xC2\xB7  %s",
                    igpu.units.units, igpu.units.unitName,
                    igpu.units.groups, igpu.units.groupName,
                    (igpu.units.archName && *igpu.units.archName) ? igpu.units.archName : "iGPU");
        Glass::Secondary("Shared System Memory: %.1f GB  \xC2\xB7  Reserved UMA: %llu MB%s",
                         static_cast<double>(igpu.sharedSysMemMB) / 1024.0,
                         static_cast<unsigned long long>(igpu.dedicatedVramMB),
                         igpu.umaVerified ? "  (D3D12 UMA Verified)" : "");
        Glass::Secondary("Click to jump directly to GPU Die & Architecture for this integrated GPU.");
        Glass::TipEnd();
    }
}

CpuDieResult DrawCpuDie(const SiliconViewContext& ctx, const CpuExplorerModel& model,
                        const PcieTopologyInfo& pcie, const SystemGpuAdapterInfo* igpu, float width)
{
    CpuDieResult res;
    const CpuFeatures& cpu = ctx.cpu;
    const float em = Glass::Em();
    const bool rm = Glass::ReducedMotion();
    const ImU32 acc = VendorAccent(model.vendorShort);
    const bool emeraldPkg = (model.vendorShort == "AMD");
    const bool hasL4 = cpu.hasL4OrHigher || (model.l4Sample != nullptr);
    const bool hasSocIsland = !model.socCoreIndices.empty();

    // Compute dynamic diagram height from core/cluster count and active tiers
    const int nClust = std::max(1, static_cast<int>(model.clusters.size()));
    float dieH = em * 21.0f;
    if (model.isZenChiplet) {
        const int perSide = (nClust == 1) ? 1 : (nClust + 1) / 2;
        const int flankRows = (perSide > 2) ? (perSide + 1) / 2 : perSide;
        dieH = std::max(em * 20.0f, flankRows * em * 8.8f + em * 4.2f);
        if (hasSocIsland || cpu.ai.hasNpu) dieH = std::max(dieH, em * 23.0f);
    } else if (cpu.hybrid) {
        int bigMedClust = 0, smallClust = 0;
        for (const auto& cl : model.clusters) {
            if (cl.tier == CoreTier::Small) ++smallClust;
            else ++bigMedClust;
        }
        const int bigRows = bigMedClust > 0 ? 1 : 0;
        const int smallCols = std::max(1, std::min(smallClust, std::max(1, static_cast<int>(width / (em * 13.5f)))));
        const int smallRows = smallClust > 0 ? (smallClust + smallCols - 1) / smallCols : 0;
        const float coreH = bigRows * em * 8.4f + smallRows * em * 7.2f;
        const float extraSoc = hasSocIsland ? em * 2.2f : 0.0f;
        dieH = std::max(em * 22.0f, coreH + em * 10.0f + extraSoc);
    } else {
        const int rows = std::max(1, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(cpu.physicalCores) * 0.55))));
        dieH = std::clamp(rows * em * 3.6f + em * 10.5f, em * 19.5f, em * 33.5f);
    }
    if (cpu.hybrid) dieH += em * 1.65f; // Hybrid core tier legend strip at bottom of die

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const ImVec2 pkgA = origin;
    const ImVec2 pkgB(origin.x + width, origin.y + dieH);
    DrawPackageSubstrate(dl, pkgA, pkgB, acc, ctx.time, 1234u, emeraldPkg, rm);
    res.memAnchor = ImVec2((pkgA.x + pkgB.x) * 0.5f, pkgB.y);

    // Top-inside package header strip
    const float pad = em * 1.15f;
    char pkgHdr[160];
    std::snprintf(pkgHdr, sizeof(pkgHdr), "%s  \xC2\xB7  %s  \xC2\xB7  %d Package%s  \xC2\xB7  %d NUMA  \xC2\xB7  %d Proc Group%s",
                  model.vendorShort.c_str(), model.fabricName.c_str(),
                  cpu.packages, cpu.packages == 1 ? "" : "s",
                  cpu.numaNodes, cpu.groupCount, cpu.groupCount == 1 ? "" : "s");
    DrawTextFit(dl, Glass::GetFonts().semibold, em * 0.80f, ImVec2(pkgA.x + pad, pkgA.y + em * 0.65f),
                width - pad * 2.0f, Col(220, 232, 245, 0.85f), pkgHdr);

    const float legendH = cpu.hybrid ? em * 1.55f : 0.0f;
    const ImVec2 innerA(pkgA.x + pad, pkgA.y + em * 2.0f);
    const ImVec2 innerB(pkgB.x - pad, pkgB.y - em * 1.0f - legendH);
    const float iw = innerB.x - innerA.x;
    const float ih = innerB.y - innerA.y;

    auto drawSocIslandSubPanel = [&](ImVec2 sa, ImVec2 sb) {
        const ImU32 socCol = Mix32(Glass::kTeal, Glass::kGreen, 0.45f);
        const float pulse = rm ? 0.55f : (0.5f + 0.5f * std::sin(ctx.time * 2.0f));
        GradRect(dl, sa, sb, 5.0f, Mix32(Col(14, 30, 34), socCol, 0.14f), Col(8, 18, 22), 0.95f);
        dl->AddRect(sa, sb, WithAlpha(socCol, 0.55f + 0.25f * pulse), 5.0f, 0, 1.2f);
        const float hdrH = em * 1.05f;
        DrawTextFit(dl, Glass::GetFonts().bold, em * 0.64f, ImVec2(sa.x + 6.0f, sa.y + 2.5f),
                    (sb.x - sa.x) - 12.0f, WithAlpha(socCol, 0.98f), "LOW-POWER SoC ISLAND");
        const int nSoc = static_cast<int>(model.socCoreIndices.size());
        const float capPad = 5.0f;
        const float gap = 4.0f;
        const int cols = std::max(1, std::min(nSoc, static_cast<int>((sb.x - sa.x) / (em * 3.4f))));
        const int rows = (nSoc + cols - 1) / cols;
        const float cw = ((sb.x - sa.x) - capPad * 2.0f - gap * (cols - 1)) / cols;
        const float ch = std::min(em * 1.45f, ((sb.y - sa.y - hdrH) - capPad - gap * (rows - 1)) / rows);
        for (int k = 0; k < nSoc; ++k) {
            const int gx = k % cols, gy = k / cols;
            const ImVec2 ca(sa.x + capPad + gx * (cw + gap), sa.y + hdrH + gy * (ch + gap));
            const ImVec2 cb(ca.x + cw, ca.y + ch);
            DrawSocCoreCapsule(dl, model.cores[static_cast<size_t>(model.socCoreIndices[static_cast<size_t>(k)])],
                               cpu, ctx.cpuLoad, ca, cb);
        }
    };

    if (model.isZenChiplet) {
        // AMD Zen Chiplet Floorplan: CCD/CCX flanks + Infinity Fabric + Central I/O Die
        const bool singleCcd = (nClust == 1);
        const float iodW = singleCcd ? iw * 0.27f : std::clamp(iw * 0.21f, em * 8.2f, em * 14.0f);
        const float linkGap = std::clamp(iw * 0.035f, em * 1.2f, em * 2.4f);

        const ImVec2 iodA = singleCcd
            ? ImVec2(innerB.x - iodW, innerA.y + ih * 0.04f)
            : ImVec2(innerA.x + (iw - iodW) * 0.5f, innerA.y + ih * 0.03f);
        const ImVec2 iodB = singleCcd
            ? ImVec2(innerB.x, innerB.y - ih * 0.04f)
            : ImVec2(iodA.x + iodW, innerB.y - ih * 0.03f);
        res.memAnchor = ImVec2((iodA.x + iodB.x) * 0.5f, pkgB.y);

        auto clusterActivity = [&](const CpuClusterModel& cl) {
            float sum = 0.0f; int cnt = 0;
            for (int cid : cl.coreIndices) {
                const auto& cm = model.cores[static_cast<size_t>(cid)];
                const int nT = std::max(1, static_cast<int>(cm.threads.size()));
                for (int t = 0; t < nT; ++t) {
                    const int tidx = (t < static_cast<int>(cm.threads.size())) ? cm.threads[static_cast<size_t>(t)] : -1;
                    sum += ReadThreadLoad(cpu, ctx.cpuLoad, cid, t, tidx);
                    ++cnt;
                }
            }
            return cnt > 0 ? sum / cnt : 0.0f;
        };

        auto layoutFlank = [&](int startIdx, int count, ImVec2 fa, ImVec2 fb, bool onLeft) {
            if (count <= 0) return;
            const int cols = (count > 3 && (fb.x - fa.x) > em * 16.0f) ? 2 : 1;
            const int rows = (count + cols - 1) / cols;
            const float gap = em * 0.6f;
            const float cw = (fb.x - fa.x - gap * (cols - 1)) / cols;
            const float ch = (fb.y - fa.y - gap * (rows - 1)) / rows;
            for (int k = 0; k < count; ++k) {
                const auto& cl = model.clusters[static_cast<size_t>(startIdx + k)];
                const int gx = k % cols, gy = k / cols;
                const ImVec2 ca(fa.x + gx * (cw + gap), fa.y + gy * (ch + gap));
                const ImVec2 cb(ca.x + cw, ca.y + ch);

                const float cy = (ca.y + cb.y) * 0.5f;
                const ImVec2 src(onLeft ? cb.x : ca.x, cy);
                const ImVec2 dst(onLeft ? iodA.x : iodB.x, std::clamp(cy, iodA.y + 12.0f, iodB.y - 12.0f));
                const float act = clusterActivity(cl);
                DrawAnimatedLink(dl, ImVec2(src.x, src.y - 3.5f), ImVec2(dst.x, dst.y - 3.5f), acc, act, ctx.time, k, rm);
                DrawAnimatedLink(dl, ImVec2(src.x, src.y + 3.5f), ImVec2(dst.x, dst.y + 3.5f), Glass::kYellow, act, ctx.time, k + 3, rm);

                DrawClusterBox(dl, model, cl, cpu, ctx.cpuLoad, ca, cb, acc, ctx.time, rm);
            }
        };

        if (singleCcd) {
            layoutFlank(0, 1, innerA, ImVec2(iodA.x - linkGap, innerB.y), true);
        } else {
            const int leftN = (nClust + 1) / 2;
            const int rightN = nClust - leftN;
            layoutFlank(0, leftN, innerA, ImVec2(iodA.x - linkGap, innerB.y), true);
            layoutFlank(leftN, rightN, ImVec2(iodB.x + linkGap, innerA.y), innerB, false);
        }

        // Draw Central I/O Die (submit background HitZone with AllowOverlap BEFORE clickable PCIe Root / NPU / SoC Island)
        DrawSiliconDieSlab(dl, iodA, iodB, 7.0f, WithAlpha(acc, 0.70f), ctx.time, 77u, rm);
        ImGui::SetNextItemAllowOverlap();
        const bool iodHov = HitZone("##cpu_iod", iodA, iodB);

        const float ip = 6.0f;
        DrawCenteredText(dl, Glass::GetFonts().bold, em * 0.85f,
                         ImVec2(iodA.x + ip, iodA.y + ip), ImVec2(iodB.x - ip, iodA.y + em * 1.95f),
                         WithAlpha(acc, 0.98f), "I/O DIE");

        const int totalSlots = 4 + (cpu.ai.hasNpu ? 1 : 0) + (hasSocIsland ? 1 : 0) + (igpu ? 1 : 0);
        const float availIodH = (iodB.y - iodA.y - em * 2.25f - ip);
        const float gapB = 4.5f;
        const float socExtra = hasSocIsland ? em * 0.7f : 0.0f;
        const float bh = std::clamp((availIodH - socExtra - gapB * (totalSlots - 1)) / totalSlots, em * 1.45f, em * 2.45f);
        float by = iodA.y + em * 2.05f;

        struct IodEntry { int kind; const char* label; ImU32 col; };
        std::vector<IodEntry> entries;
        entries.push_back({ 0, "Infinity Fabric", acc });
        entries.push_back({ 1, "Memory Ctrl", Glass::kTeal });
        entries.push_back({ 2, "PCIe Root", Glass::kPurple });
        if (igpu) entries.push_back({ 6, "On-Die iGPU", Glass::kTeal });
        if (cpu.ai.hasNpu) entries.push_back({ 4, "NPU", Glass::kPurple });
        if (hasSocIsland) entries.push_back({ 5, "SoC Island", Glass::kGreen });
        entries.push_back({ 3, "UMC / SMU", Glass::kOrange });

        for (size_t i = 0; i < entries.size(); ++i) {
            const float curH = (entries[i].kind == 5) ? (bh + socExtra) : bh;
            const ImVec2 ba(iodA.x + ip, by);
            const ImVec2 bb(iodB.x - ip, std::min(iodB.y - ip, by + curH));
            if (bb.y <= ba.y + 4.0f) break;
            if (entries[i].kind == 2) {
                DrawPcieRootTile(dl, "##cpu_iod_pcie_root", ba, bb, pcie, ctx.time, rm, res.pcieClicked);
            } else if (entries[i].kind == 6 && igpu) {
                DrawIgpuTile(dl, "##cpu_iod_igpu", ba, bb, *igpu, ctx.time, rm, res.igpuClicked);
            } else if (entries[i].kind == 4) {
                DrawNpuTile(dl, "##cpu_iod_npu", ba, bb, cpu.ai, ctx.time, rm);
            } else if (entries[i].kind == 5) {
                drawSocIslandSubPanel(ba, bb);
            } else {
                dl->AddRectFilled(ba, bb, WithAlpha(entries[i].col, 0.16f), 4.0f);
                dl->AddRect(ba, bb, WithAlpha(entries[i].col, 0.50f), 4.0f);
                DrawCenteredText(dl, Glass::GetFonts().semibold, em * 0.70f, ba, bb, Col(230, 238, 250, 0.92f), entries[i].label);
            }
            by = bb.y + gapB;
        }
        if (iodHov && Glass::TipBegin()) {
            ImGui::Text("Central I/O Die (cIOD / sIOD)");
            ImGui::Text("Interconnect: %s", model.fabricName.c_str());
            Glass::Secondary("Houses multi-channel DDR memory controllers, PCIe lanes, USB/SATA I/O, and the coherent Infinity Fabric switch connecting %d CCX/CCD domain%s.",
                             nClust, nClust == 1 ? "" : "s");
            Glass::TipEnd();
        }
    } else {
        // Hybrid (P+E+LP-E) or Monolithic (Ring / 2D Mesh) with SoC / Uncore I/O strip
        const bool hasL3Bar = (model.l3Sample != nullptr);
        const bool hasStackedL3 = hasL3Bar && ((cpu.has3DVCache && model.l3Sample->sizeKB >= 98304u) || cpu.hasBllc);
        const float cacheBandH = hasL3Bar ? (hasStackedL3 ? em * 2.15f : em * 1.55f) : 0.0f;
        const float busH = em * 1.0f;
        const float socIoH = hasSocIsland ? em * 3.8f : (cpu.ai.hasNpu ? em * 2.65f : em * 2.25f);
        const ImVec2 coresAreaA = innerA;
        const ImVec2 coresAreaB(innerB.x, innerB.y - cacheBandH - busH - socIoH - 8.0f);

        if (cpu.hybrid) {
            // Tier-aware cluster layout: Big/Medium clusters get wider/taller allocation; Small E-clusters pack denser underneath
            std::vector<int> bigMedIdx, smallIdx;
            for (int k = 0; k < nClust; ++k) {
                if (model.clusters[static_cast<size_t>(k)].tier == CoreTier::Small) smallIdx.push_back(k);
                else bigMedIdx.push_back(k);
            }
            const float gap = em * 0.65f;
            const float totalH = coresAreaB.y - coresAreaA.y;
            const float bigShare = (!bigMedIdx.empty() && !smallIdx.empty()) ? 0.56f : (!bigMedIdx.empty() ? 1.0f : 0.0f);
            float curY = coresAreaA.y;

            if (!bigMedIdx.empty()) {
                const float rowH = (!smallIdx.empty()) ? (totalH * bigShare - gap * 0.5f) : totalH;
                const int bCols = static_cast<int>(bigMedIdx.size());
                const float cw = (iw - gap * (bCols - 1)) / bCols;
                for (int i = 0; i < bCols; ++i) {
                    const ImVec2 ca(coresAreaA.x + i * (cw + gap), curY);
                    const ImVec2 cb(ca.x + cw, curY + rowH);
                    DrawClusterBox(dl, model, model.clusters[static_cast<size_t>(bigMedIdx[static_cast<size_t>(i)])],
                                   cpu, ctx.cpuLoad, ca, cb, acc, ctx.time, rm);
                }
                curY += rowH + gap;
            }
            if (!smallIdx.empty()) {
                const float remH = coresAreaB.y - curY;
                const int sN = static_cast<int>(smallIdx.size());
                const int sCols = std::max(1, std::min(sN, static_cast<int>(iw / (em * 13.5f))));
                const int sRows = (sN + sCols - 1) / sCols;
                const float cw = (iw - gap * (sCols - 1)) / sCols;
                const float ch = (remH - gap * (sRows - 1)) / sRows;
                for (int i = 0; i < sN; ++i) {
                    const int gx = i % sCols, gy = i / sCols;
                    const ImVec2 ca(coresAreaA.x + gx * (cw + gap), curY + gy * (ch + gap));
                    const ImVec2 cb(ca.x + cw, ca.y + ch);
                    DrawClusterBox(dl, model, model.clusters[static_cast<size_t>(smallIdx[static_cast<size_t>(i)])],
                                   cpu, ctx.cpuLoad, ca, cb, acc, ctx.time, rm);
                }
            }
        } else {
            DrawClusterBox(dl, model, model.clusters[0], cpu, ctx.cpuLoad, coresAreaA, coresAreaB, acc, ctx.time, rm);
        }

        // Interconnect Bus Rail
        const float railY = coresAreaB.y + busH * 0.5f + 2.0f;
        DrawAnimatedLink(dl, ImVec2(innerA.x + 8.0f, railY), ImVec2(innerB.x - 8.0f, railY), acc, 0.6f, ctx.time, 0, rm);
        DrawCenteredText(dl, Glass::GetFonts().semibold, em * 0.70f,
                         ImVec2(innerA.x, coresAreaB.y), ImVec2(innerB.x, coresAreaB.y + busH),
                         Col(190, 215, 250, 0.85f), model.fabricName.c_str());

        // Shared L3 bar (with conditional 3D V-Cache / bLLC)
        float cy = coresAreaB.y + busH + 3.0f;
        if (hasL3Bar) {
            const float h3 = hasStackedL3 ? em * 2.0f : em * 1.40f;
            DrawL3Bar(dl, "##mono_l3", ImVec2(innerA.x, cy), ImVec2(innerB.x, cy + h3),
                      model.l3Sample->sizeKB, model.l3Sample->ways, model.l3Sample->lineBytes,
                      model.l3Sample->sharedByLogical, model.totalL3KB,
                      cpu.has3DVCache, cpu.hasBllc, acc, ctx.time, rm);
            cy += h3 + 4.0f;
        }

        // SoC / Ring / Mesh Uncore I/O Strip: Memory Ctrl | PCIe Root | [On-Die iGPU] | [NPU] | [LP-E SoC Island] | Uncore
        const ImVec2 ioA(innerA.x, cy + 2.0f), ioB(innerB.x, innerB.y);
        const float ioGap = em * 0.50f;
        const int blocks = 3 + (igpu ? 1 : 0) + (cpu.ai.hasNpu ? 1 : 0) + (hasSocIsland ? 1 : 0);
        const float unitW = ((ioB.x - ioA.x) - ioGap * (blocks - 1)) / static_cast<float>(blocks + (hasSocIsland ? 0.45f : 0.0f));
        float ix = ioA.x;

        const ImVec2 mcA(ix, ioA.y), mcB(ix + unitW, ioB.y);
        res.memAnchor = ImVec2((mcA.x + mcB.x) * 0.5f, pkgB.y);
        dl->AddRectFilled(mcA, mcB, WithAlpha(Glass::kTeal, 0.16f), 4.0f);
        dl->AddRect(mcA, mcB, WithAlpha(Glass::kTeal, 0.50f), 4.0f);
        DrawCenteredText(dl, Glass::GetFonts().semibold, em * 0.72f, mcA, mcB, Col(220, 242, 255, 0.94f), "Memory Ctrl");
        if (HitZone("##soc_mc", mcA, mcB) && Glass::TipBegin()) {
            ImGui::Text("Integrated Memory Controller (IMC)");
            Glass::Secondary("Connects CPU cores and shared LLC to system DRAM DIMM channels below.");
            Glass::TipEnd();
        }
        ix = mcB.x + ioGap;

        const ImVec2 pcA(ix, ioA.y), pcB(ix + unitW, ioB.y);
        DrawPcieRootTile(dl, "##soc_pcie_root", pcA, pcB, pcie, ctx.time, rm, res.pcieClicked);
        ix = pcB.x + ioGap;

        if (igpu) {
            const ImVec2 igA(ix, ioA.y), igB(ix + unitW, ioB.y);
            DrawIgpuTile(dl, "##soc_igpu", igA, igB, *igpu, ctx.time, rm, res.igpuClicked);
            ix = igB.x + ioGap;
        }

        if (cpu.ai.hasNpu) {
            const ImVec2 npuA(ix, ioA.y), npuB(ix + unitW, ioB.y);
            DrawNpuTile(dl, "##soc_npu", npuA, npuB, cpu.ai, ctx.time, rm);
            ix = npuB.x + ioGap;
        }

        if (hasSocIsland) {
            const float socW = unitW * 1.45f;
            const ImVec2 socA(ix, ioA.y), socB(ix + socW, ioB.y);
            drawSocIslandSubPanel(socA, socB);
            ix = socB.x + ioGap;
        }

        const ImVec2 unA(ix, ioA.y), unB(ioB.x, ioB.y);
        dl->AddRectFilled(unA, unB, WithAlpha(acc, 0.14f), 4.0f);
        dl->AddRect(unA, unB, WithAlpha(acc, 0.44f), 4.0f);
        DrawCenteredText(dl, Glass::GetFonts().semibold, em * 0.72f, unA, unB, Col(225, 232, 248, 0.90f),
                         ShortCpuVendor(cpu) == "Qualcomm" ? "SoC Fabric" : "Uncore / DMI");
        if (HitZone("##soc_uncore", unA, unB) && Glass::TipBegin()) {
            ImGui::Text("Uncore / Chipset Link");
            Glass::Secondary("Bridges platform I/O, chipset DMI lanes, and integrated display/media engines.");
            Glass::TipEnd();
        }
    }

    // Hybrid Core Tier Legend Strip (ONLY shown when cpu.hybrid is true)
    if (cpu.hybrid) {
        const float ly = pkgB.y - em * 1.65f;
        float lx = innerA.x;
        auto drawLegendItem = [&](const char* label, const char* tag, ImU32 col) {
            const ImVec2 ba(lx, ly), bb(lx + em * 1.6f, ly + em * 1.05f);
            dl->AddRectFilled(ba, bb, WithAlpha(col, 0.24f), 3.0f);
            dl->AddRect(ba, bb, WithAlpha(col, 0.80f), 3.0f);
            DrawCenteredText(dl, Glass::GetFonts().bold, em * 0.58f, ba, bb, Col(242, 248, 255, 0.96f), tag);
            dl->AddText(Glass::GetFonts().semibold, em * 0.68f, ImVec2(bb.x + 5.0f, ly + 1.0f),
                        Col(215, 226, 244, 0.88f), label);
            lx += em * 1.6f + 12.0f + ImGui::CalcTextSize(label).x * 0.72f + em * 0.75f;
        };
        if (model.hasBigTier)    drawLegendItem("Performance (Big)", "P", CoreTierColor(CoreTier::Big, model.isZenChiplet, 0, acc));
        if (model.hasMediumTier) drawLegendItem("Standard (Medium)", "C", CoreTierColor(CoreTier::Medium, model.isZenChiplet, 0, acc));
        if (model.hasSmallTier)  drawLegendItem(cpu.isZenCompactHybrid ? "Zen-c Compact (Small)" : "Efficiency (Small)",
                                                cpu.isZenCompactHybrid ? "c" : "E", CoreTierColor(CoreTier::Small, model.isZenChiplet, 0, acc));
        if (model.hasSocTier)    drawLegendItem("SoC Island (LP-E)", "LP", CoreTierColor(CoreTier::Soc, model.isZenChiplet, 0, acc));
    }

    // Conditional On-Package L4+ eDRAM / HBM Cache Tile (ONLY shown when level >= 4 exists)
    if (hasL4 && model.totalL4KB > 0) {
        const float l4Gap = em * 0.85f;
        const float l4H = em * 3.6f;
        const ImVec2 l4A(origin.x, pkgB.y + l4Gap);
        const ImVec2 l4B(origin.x + width, l4A.y + l4H);
        DrawL4CacheTile(dl, model, l4A, l4B, res.memAnchor, ctx.time, rm);
        res.memAnchor = ImVec2(res.memAnchor.x, l4B.y);
        ImGui::SetCursorScreenPos(ImVec2(origin.x, l4B.y));
    } else {
        ImGui::SetCursorScreenPos(ImVec2(origin.x, pkgB.y));
    }

    ImGui::Dummy(ImVec2(width, em * 0.05f));
    return res;
}

// ---------------------------------------------------------------------------
// System Memory Subsystem Card (attached beneath CPU Die)
// ---------------------------------------------------------------------------
std::string ChannelCountLabel(int channels)
{
    if (channels <= 0) return "Multi-Channel";
    if (channels == 1) return "Single-Channel";
    if (channels == 2) return "Dual-Channel";
    if (channels == 3) return "Triple-Channel";
    if (channels == 4) return "Quad-Channel";
    if (channels == 6) return "Hexa-Channel";
    if (channels == 8) return "Octa-Channel";
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%d-Channel", channels);
    return buf;
}

void DrawSystemMemorySubsystem(const SiliconViewContext& ctx, const CpuExplorerModel& model,
                               float width, ImVec2 memAnchor)
{
    static bool s_memProbeTriggered = false;
    if (!s_memProbeTriggered) {
        s_memProbeTriggered = true;
        StartMemoryBenchmarkProbe(model.totalL3KB);
    }

    const SystemMemoryInfo& mem = GetSystemMemoryInfo();
    const float em = Glass::Em();
    const bool rm = Glass::ReducedMotion();
    ImDrawList* dl = ImGui::GetWindowDrawList();

    // Animated memory channel bus traces connecting CPU Memory Ctrl down into the DRAM card
    const float busGapH = em * 1.15f;
    const ImVec2 topOrigin = ImGui::GetCursorScreenPos();
    const ImVec2 cardA(topOrigin.x, topOrigin.y + busGapH);
    const float busX = std::clamp(memAnchor.x, topOrigin.x + em * 4.0f, topOrigin.x + width - em * 4.0f);
    const int nTraces = std::clamp(mem.channels > 0 ? mem.channels : 2, 2, 8);
    for (int i = 0; i < nTraces; ++i) {
        const float off = (static_cast<float>(i) - (nTraces - 1) * 0.5f) * em * 0.75f;
        DrawAnimatedLink(dl, ImVec2(busX + off, topOrigin.y - em * 0.15f),
                         ImVec2(busX + off, cardA.y + 2.0f),
                         Glass::kTeal, mem.measuring ? 0.95f : 0.45f, ctx.time, i, rm);
    }

    // Card height depends on whether DIMMs exist and if >8 DIMMs wrap into 2 rows
    const int slotCount = static_cast<int>(mem.slots.size());
    const int dimmRows = (slotCount > 8) ? 2 : (slotCount > 0 ? 1 : 0);
    const float dimmSectionH = (dimmRows > 0) ? (dimmRows * em * 6.4f + (dimmRows - 1) * em * 0.55f + em * 1.1f) : em * 2.5f;
    const float headerH = em * 4.4f;
    const float metricsH = em * 4.1f;
    const float cardH = headerH + metricsH + dimmSectionH + em * 1.3f;
    const ImVec2 cardB(cardA.x + width, cardA.y + cardH);

    const char* ramBadge = mem.typeName.empty() ? "DRAM" : mem.typeName.c_str();
    DrawGlassCardFrame(dl, cardA, cardB, Glass::kTeal, "SYSTEM MEMORY SUBSYSTEM", ramBadge);

    // Interactive "Re-test RAM" button inside top-right of card (left of badge)
    {
        const float btnW = em * 7.6f;
        const float badgeReserve = em * 6.8f;
        ImGui::SetCursorScreenPos(ImVec2(cardB.x - badgeReserve - btnW, cardA.y + em * 0.32f));
        const char* btnLabel = mem.measuring ? "Testing..." : "Re-test RAM";
        if (Glass::Button(btnLabel, false, btnW, Glass::kTeal) && !mem.measuring) {
            StartMemoryBenchmarkProbe(model.totalL3KB);
        }
        Glass::Tip("Re-runs the live multi-threaded sequential read and pointer-chase DRAM latency benchmark.");
    }

    // Summary specs line under header
    const std::string totalStr = FormatRamSizeMB(mem.totalMB);
    const std::string chanStr = ChannelCountLabel(mem.channels);
    const std::string interleaveStr = !mem.interleaving.empty()
                                    ? mem.interleaving
                                    : (mem.channels > 1 ? (std::to_string(mem.channels) + "-Way Channel Interleave") : "Single-Channel");
    char spdBuf[32];
    if (mem.speedMTs > 0) std::snprintf(spdBuf, sizeof(spdBuf), "%u MT/s", mem.speedMTs);
    else std::snprintf(spdBuf, sizeof(spdBuf), "- MT/s");

    {
        const float sumY = cardA.y + em * 2.45f;
        char busStr[32] = {};
        if (mem.totalBusBits > 0) std::snprintf(busStr, sizeof(busStr), "%d-bit Bus  \xC2\xB7  ", mem.totalBusBits);
        char sumLine[256];
        std::snprintf(sumLine, sizeof(sumLine), "%s %s  \xC2\xB7  %s  \xC2\xB7  %s%s  \xC2\xB7  %s  \xC2\xB7  %s",
                      totalStr.c_str(),
                      mem.typeName.empty() ? "RAM" : mem.typeName.c_str(),
                      spdBuf,
                      busStr,
                      chanStr.c_str(),
                      mem.ecc ? "ECC Enabled" : "Non-ECC",
                      interleaveStr.c_str());
        DrawTextFit(dl, Glass::GetFonts().semibold, em * 0.80f,
                    ImVec2(cardA.x + em * 0.85f, sumY), width - em * 1.7f,
                    Col(228, 240, 255, 0.92f), sumLine);
    }

    // Bandwidth & Latency 3-tile row
    const float innerX = cardA.x + em * 0.8f;
    const float innerW = width - em * 1.6f;
    const float mY = cardA.y + headerH;
    const float mGap = em * 0.6f;
    const float tileW = (innerW - mGap * 2.0f) / 3.0f;
    const float tileH = em * 3.55f;

    struct MemMetric { const char* label; std::string val; const char* sub; ImU32 col; };
    char theoBuf[32], readBuf[32], latBuf[32];
    if (mem.theoreticalGBs > 0.0) std::snprintf(theoBuf, sizeof(theoBuf), "%.1f GB/s", mem.theoreticalGBs);
    else std::snprintf(theoBuf, sizeof(theoBuf), "-");

    if (mem.measuring) std::snprintf(readBuf, sizeof(readBuf), "Measuring...");
    else if (mem.measured && mem.measuredReadGBs > 0.0) std::snprintf(readBuf, sizeof(readBuf), "%.1f GB/s", mem.measuredReadGBs);
    else std::snprintf(readBuf, sizeof(readBuf), "-");

    if (mem.measuring) std::snprintf(latBuf, sizeof(latBuf), "Measuring...");
    else if (mem.measured && mem.measuredLatencyNs > 0.0) std::snprintf(latBuf, sizeof(latBuf), "%.1f ns", mem.measuredLatencyNs);
    else std::snprintf(latBuf, sizeof(latBuf), "-");

    const MemMetric metrics[3] = {
        { "THEORETICAL PEAK",      theoBuf, "Channels x 8B x MT/s", Glass::kTeal },
        { "MEASURED SEQ. READ",    readBuf, "Multi-threaded stream", Glass::kGreen },
        { "MEASURED DRAM LATENCY", latBuf,  "Pointer-chase > L3",    Glass::kOrange },
    };
    for (int i = 0; i < 3; ++i) {
        const ImVec2 ta(innerX + i * (tileW + mGap), mY);
        const ImVec2 tb(ta.x + tileW, ta.y + tileH);
        dl->AddRectFilled(ta, tb, Col(255, 255, 255, 0.045f), 6.0f);
        dl->AddRect(ta, tb, WithAlpha(metrics[i].col, 0.35f), 6.0f);
        dl->AddRectFilled(ImVec2(ta.x, ta.y + 4.0f), ImVec2(ta.x + 3.0f, tb.y - 4.0f), metrics[i].col, 2.0f);
        DrawTextFit(dl, Glass::GetFonts().semibold, em * 0.68f, ImVec2(ta.x + em * 0.65f, ta.y + em * 0.38f),
                    tileW - em * 1.0f, Col(175, 190, 212, 0.85f), metrics[i].label);
        DrawTextFit(dl, Glass::GetFonts().bold, em * 1.05f, ImVec2(ta.x + em * 0.65f, ta.y + em * 1.25f),
                    tileW - em * 1.0f, Col(242, 248, 255, 0.98f), metrics[i].val.c_str());
        DrawTextFit(dl, nullptr, em * 0.64f, ImVec2(ta.x + em * 0.65f, ta.y + em * 2.50f),
                    tileW - em * 1.0f, Col(160, 175, 198, 0.72f), metrics[i].sub);
    }

    // Physical DIMM Slot Layout
    const float dimmY0 = mY + tileH + em * 0.8f;
    if (slotCount > 0) {
        const int perRow = (dimmRows == 2) ? ((slotCount + 1) / 2) : slotCount;
        const float dGap = em * 0.55f;
        const float stickW = (innerW - dGap * (perRow - 1)) / std::max(1, perRow);
        const float stickH = em * 6.1f;

        for (int i = 0; i < slotCount; ++i) {
            const auto& slot = mem.slots[static_cast<size_t>(i)];
            const int row = i / perRow;
            const int col = i % perRow;
            const ImVec2 sa(innerX + col * (stickW + dGap), dimmY0 + row * (stickH + em * 0.55f));
            const ImVec2 sb(sa.x + stickW, sa.y + stickH);

            char sid[32];
            std::snprintf(sid, sizeof(sid), "##dimm_slot_%d", i);
            const bool hov = HitZone(sid, sa, sb);

            if (slot.populated) {
                GradRect(dl, sa, sb, 5.0f, Mix32(Col(20, 44, 58), Glass::kTeal, 0.25f),
                         Col(10, 22, 32), 0.96f);
                // Top retention notch / heatspreader bevel
                dl->AddRectFilled(ImVec2(sa.x + 6.0f, sa.y + 3.0f), ImVec2(sb.x - 6.0f, sa.y + 6.0f),
                                  WithAlpha(Glass::kTeal, 0.55f), 1.5f);
                // Bottom gold DIMM edge connector pins with key notch
                const int nPins = std::clamp(static_cast<int>(stickW / 6.0f), 6, 22);
                const float pinStep = (stickW - 10.0f) / nPins;
                for (int p = 0; p < nPins; ++p) {
                    if (p == nPins / 2) continue; // DIMM key notch
                    const float px = sa.x + 5.0f + p * pinStep;
                    dl->AddRectFilled(ImVec2(px, sb.y - 5.0f), ImVec2(px + std::max(2.0f, pinStep - 2.0f), sb.y - 1.5f),
                                      Col(228, 188, 86, 0.85f), 0.5f);
                }
                // DRAM IC chips along middle band
                const int nChips = std::clamp(static_cast<int>(stickW / 24.0f), 3, 8);
                const float chipAreaW = stickW - 14.0f;
                const float chipW = (chipAreaW - (nChips - 1) * 3.0f) / nChips;
                for (int ic = 0; ic < nChips; ++ic) {
                    const float cx = sa.x + 7.0f + ic * (chipW + 3.0f);
                    dl->AddRectFilled(ImVec2(cx, sb.y - 15.0f), ImVec2(cx + chipW, sb.y - 8.0f),
                                      Col(14, 18, 28, 0.85f), 1.5f);
                }

                const std::string capStr = FormatRamSizeMB(slot.sizeMB);
                const uint32_t effSpd = slot.configuredSpeedMTs ? slot.configuredSpeedMTs : slot.speedMTs;
                char specTxt[48];
                if (slot.rank > 0 && effSpd > 0)
                    std::snprintf(specTxt, sizeof(specTxt), "%u MT/s  \xC2\xB7  %uR", effSpd, static_cast<unsigned>(slot.rank));
                else if (effSpd > 0)
                    std::snprintf(specTxt, sizeof(specTxt), "%u MT/s", effSpd);
                else if (slot.rank > 0)
                    std::snprintf(specTxt, sizeof(specTxt), "%uR", static_cast<unsigned>(slot.rank));
                else
                    std::snprintf(specTxt, sizeof(specTxt), "%s", slot.typeName.empty() ? "Populated" : slot.typeName.c_str());

                const char* loc = slot.deviceLocator.empty() ? "DIMM" : slot.deviceLocator.c_str();
                DrawTextFit(dl, Glass::GetFonts().semibold, em * 0.72f, ImVec2(sa.x + 7.0f, sa.y + em * 0.65f),
                            stickW - 14.0f, Col(175, 238, 255, 0.92f), loc);
                DrawTextFit(dl, Glass::GetFonts().bold, em * 0.95f, ImVec2(sa.x + 7.0f, sa.y + em * 1.65f),
                            stickW - 14.0f, Col(242, 248, 255, 0.98f), capStr.c_str());
                DrawTextFit(dl, nullptr, em * 0.68f, ImVec2(sa.x + 7.0f, sa.y + em * 2.95f),
                            stickW - 14.0f, Col(210, 228, 245, 0.84f), specTxt);

                dl->AddRect(sa, sb, hov ? IM_COL32_WHITE : WithAlpha(Glass::kTeal, 0.62f), 5.0f, 0, hov ? 1.8f : 1.1f);
            } else {
                dl->AddRectFilled(sa, sb, Col(16, 20, 30, 0.48f), 5.0f);
                DrawDashedRect(dl, sa, sb, hov ? IM_COL32_WHITE : Col(140, 155, 180, 0.32f), 5.0f, 4.0f, hov ? 1.4f : 1.0f);
                const char* loc = slot.deviceLocator.empty() ? "DIMM" : slot.deviceLocator.c_str();
                DrawTextFit(dl, Glass::GetFonts().semibold, em * 0.72f, ImVec2(sa.x + 7.0f, sa.y + em * 0.65f),
                            stickW - 14.0f, Col(150, 165, 190, 0.65f), loc);
                DrawCenteredText(dl, nullptr, em * 0.74f, ImVec2(sa.x, sa.y + em * 1.4f), sb,
                                 Col(140, 155, 180, 0.50f), "Empty");
            }

            if (hov && Glass::TipBegin()) {
                ImGui::Text("%s  [%s]",
                            slot.deviceLocator.empty() ? "DIMM Slot" : slot.deviceLocator.c_str(),
                            slot.populated ? "Populated" : "Empty");
                if (!slot.bankLocator.empty()) Glass::Secondary("Bank / Channel: %s", slot.bankLocator.c_str());
                if (slot.populated) {
                    ImGui::Text("Capacity: %s %s  \xC2\xB7  Rank: %s",
                                FormatRamSizeMB(slot.sizeMB).c_str(),
                                slot.typeName.empty() ? "DRAM" : slot.typeName.c_str(),
                                slot.rank > 0 ? (std::to_string(slot.rank) + "R").c_str() : "-");
                    ImGui::Text("Configured Speed: %u MT/s  (Rated: %u MT/s)",
                                slot.configuredSpeedMTs ? slot.configuredSpeedMTs : slot.speedMTs,
                                slot.speedMTs);
                    ImGui::Text("Bus Width: %u-bit data / %u-bit total%s",
                                static_cast<unsigned>(slot.dataWidthBits),
                                static_cast<unsigned>(slot.totalWidthBits),
                                slot.totalWidthBits > slot.dataWidthBits ? " (ECC)" : "");
                    if (!slot.manufacturer.empty() || !slot.partNumber.empty()) {
                        Glass::Secondary("Module: %s  %s",
                                         slot.manufacturer.empty() ? "-" : slot.manufacturer.c_str(),
                                         slot.partNumber.c_str());
                    }
                } else {
                    Glass::Secondary("No DIMM installed in this physical slot.");
                }
                Glass::TipEnd();
            }
        }
    } else {
        const ImVec2 fbA(innerX, dimmY0), fbB(innerX + innerW, dimmY0 + em * 2.0f);
        dl->AddRectFilled(fbA, fbB, Col(255, 255, 255, 0.03f), 5.0f);
        DrawDashedRect(dl, fbA, fbB, Col(140, 160, 190, 0.30f));
        DrawCenteredText(dl, nullptr, em * 0.74f, fbA, fbB, Col(180, 195, 220, 0.72f),
                         mem.queried ? "SMBIOS Type 17 physical DIMM slot table unavailable on this firmware/VM."
                                     : "Memory slot layout pending SMBIOS query.");
    }

    ImGui::SetCursorScreenPos(ImVec2(topOrigin.x, cardB.y));
    ImGui::Dummy(ImVec2(width, em * 0.65f));
}

// ---------------------------------------------------------------------------
// CPU Dedicated Hardware Layers (2x2 Grid below Die + Memory)
// ---------------------------------------------------------------------------
struct IsaChip {
    const char* name;
    const char* width;
    bool supported;
    const char* desc;
};

void DrawIsaPillGrid(ImDrawList* dl, ImVec2 origin, float availW, const IsaChip* chips, int count, ImU32 accent, const char* idPrefix)
{
    const float em = Glass::Em();
    const float gapX = em * 0.4f, gapY = em * 0.4f;
    float x = origin.x, y = origin.y;
    const float right = origin.x + availW;
    const float pillH = em * 1.65f;

    for (int i = 0; i < count; ++i) {
        const auto& c = chips[i];
        const ImVec2 ns = ImGui::CalcTextSize(c.name);
        const ImVec2 ws = c.width && *c.width ? ImGui::CalcTextSize(c.width) : ImVec2(0, 0);
        const float w = ns.x * 0.86f + (ws.x > 0 ? ws.x * 0.72f + em * 0.45f : 0.0f) + em * 1.45f;
        if (x > origin.x && x + w > right) {
            x = origin.x;
            y += pillH + gapY;
        }
        const ImVec2 pa(x, y), pb(x + w, y + pillH);
        const float r = pillH * 0.5f;
        if (c.supported) {
            dl->AddRectFilled(pa, pb, WithAlpha(accent, 0.16f), r);
            dl->AddCircleFilled(ImVec2(pa.x + em * 0.52f, pa.y + pillH * 0.5f), em * 0.18f, Glass::kGreen);
            dl->AddText(Glass::GetFonts().semibold, em * 0.80f, ImVec2(pa.x + em * 0.88f, pa.y + em * 0.40f),
                        Col(240, 246, 255, 0.96f), c.name);
            if (ws.x > 0) {
                dl->AddText(nullptr, em * 0.68f, ImVec2(pb.x - em * 0.48f - ws.x * 0.68f, pa.y + em * 0.48f),
                            WithAlpha(accent, 0.90f), c.width);
            }
        } else {
            dl->AddRectFilled(pa, pb, Col(255, 255, 255, 0.04f), r);
            dl->AddText(nullptr, em * 0.80f, ImVec2(pa.x + em * 0.62f, pa.y + em * 0.40f),
                        Col(255, 255, 255, 0.30f), c.name);
        }
        char hid[48];
        std::snprintf(hid, sizeof(hid), "##%s_%d", idPrefix, i);
        const bool hov = HitZone(hid, pa, pb);
        dl->AddRect(pa, pb, hov ? IM_COL32_WHITE : WithAlpha(c.supported ? accent : Col(255, 255, 255), c.supported ? 0.42f : 0.08f), r);
        if (hov && Glass::TipBegin()) {
            ImGui::Text("%s  [%s]", c.name, c.supported ? "Supported" : "Unavailable");
            if (c.width && *c.width) Glass::Secondary("Register / Vector Width: %s", c.width);
            ImGui::TextUnformatted(c.desc);
            Glass::TipEnd();
        }
        x += w + gapX;
    }
}

void DrawCpuHardwareLayers(const SiliconViewContext& ctx, const CpuExplorerModel& model, float width)
{
    const CpuFeatures& cpu = ctx.cpu;
    const float em = Glass::Em();
    const ImU32 acc = VendorAccent(model.vendorShort);
    const bool twoCol = width >= em * 42.0f;
    const float gap = em * 0.75f;
    const float cardW = twoCol ? (width - gap) * 0.5f : width;

    // 1. Cache Hierarchy Table  &  2. Vector / SIMD Execution Units
    {
        const ImVec2 rowStart = ImGui::GetCursorScreenPos();
        const float cacheH = std::max(em * 10.5f, (static_cast<float>(cpu.caches.size()) + 2.2f) * em * 1.48f + em * 2.5f);
        const float simdH = cacheH;

        ImDrawList* dl = ImGui::GetWindowDrawList();
        const ImVec2 c1A = rowStart, c1B(c1A.x + cardW, c1A.y + cacheH);
        char totBadge[64];
        std::snprintf(totBadge, sizeof(totBadge), "L3 %s", model.totalL3KB ? FormatSizeKB(model.totalL3KB).c_str() : "-");
        DrawGlassCardFrame(dl, c1A, c1B, Glass::kTeal, "CACHE HIERARCHY", totBadge);

        ImGui::SetCursorScreenPos(ImVec2(c1A.x + em * 0.75f, c1A.y + em * 2.2f));
        ImGui::BeginChild("##cache_tbl_wrap", ImVec2(cardW - em * 1.5f, cacheH - em * 2.7f), ImGuiChildFlags_None, ImGuiWindowFlags_NoBackground);
        if (cpu.caches.empty()) {
            Glass::Secondary("Cache descriptors unavailable on this OS/VM.");
        } else if (ImGui::BeginTable("##caches_tbl", 7, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
            ImGui::TableSetupColumn("Level", ImGuiTableColumnFlags_WidthFixed, em * 2.5f);
            ImGui::TableSetupColumn("Size", ImGuiTableColumnFlags_WidthFixed, em * 3.8f);
            ImGui::TableSetupColumn("Cnt", ImGuiTableColumnFlags_WidthFixed, em * 2.3f);
            ImGui::TableSetupColumn("Total", ImGuiTableColumnFlags_WidthFixed, em * 4.0f);
            ImGui::TableSetupColumn("Assoc / Line", ImGuiTableColumnFlags_WidthFixed, em * 5.4f);
            ImGui::TableSetupColumn("Share", ImGuiTableColumnFlags_WidthFixed, em * 2.6f);
            ImGui::TableSetupColumn("Role / Notes", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableHeadersRow();
            for (size_t i = 0; i < cpu.caches.size(); ++i) {
                const auto& cd = cpu.caches[i];
                const uint32_t totalKB = cd.sizeKB * static_cast<uint32_t>(std::max(1, cd.instanceCount));
                const bool row3DV = (cd.level == 3 && cpu.has3DVCache && cd.sizeKB >= 98304u);
                const bool rowBllc = (cd.level == 3 && cpu.hasBllc && !row3DV);
                const auto roleInfo = DescribeCacheRole(cd.level, cd.type, row3DV, rowBllc, cd.sizeKB);

                bool rowHov = false;
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::TextColored(ImVec4(0.45f, 0.85f, 1.0f, 1.0f), "%s", CacheLabel(cd.level, cd.type));
                rowHov |= ImGui::IsItemHovered();
                ImGui::TableNextColumn();
                ImGui::Text("%s%s", FormatSizeKB(cd.sizeKB).c_str(), row3DV ? " 3D" : (rowBllc ? " bLLC" : ""));
                rowHov |= ImGui::IsItemHovered();
                ImGui::TableNextColumn(); ImGui::Text("x%d", cd.instanceCount);
                rowHov |= ImGui::IsItemHovered();
                ImGui::TableNextColumn(); ImGui::TextUnformatted(FormatSizeKB(totalKB).c_str());
                rowHov |= ImGui::IsItemHovered();
                ImGui::TableNextColumn(); ImGui::Text("%s / %uB", FormatWays(cd.ways).c_str(), static_cast<unsigned>(cd.lineBytes ? cd.lineBytes : 64));
                rowHov |= ImGui::IsItemHovered();
                ImGui::TableNextColumn(); ImGui::Text("%dT", cd.sharedByLogical);
                rowHov |= ImGui::IsItemHovered();
                ImGui::TableNextColumn(); ImGui::TextDisabled("%s", roleInfo.shortRole);
                rowHov |= ImGui::IsItemHovered();

                if (rowHov && Glass::TipBegin()) {
                    ImGui::Text("%s Cache  |  %s", CacheLabel(cd.level, cd.type), roleInfo.shortRole);
                    ImGui::Text("Instance: %s (x%d)  \xC2\xB7  Chip Total: %s",
                                FormatSizeKB(cd.sizeKB).c_str(), cd.instanceCount, FormatSizeKB(totalKB).c_str());
                    ImGui::Text("Assoc: %s  \xC2\xB7  Line: %u B  \xC2\xB7  Sharing: %d logical thread%s",
                                FormatWays(cd.ways).c_str(), static_cast<unsigned>(cd.lineBytes ? cd.lineBytes : 64),
                                cd.sharedByLogical, cd.sharedByLogical == 1 ? "" : "s");
                    ImGui::Text("Typical Latency: %s", roleInfo.latency);
                    Glass::Secondary("%s", roleInfo.detail);
                    Glass::TipEnd();
                }
            }
            ImGui::EndTable();
        }
        ImGui::EndChild();

        // Card 2: Vector / SIMD Execution Units
        const ImVec2 c2A = twoCol ? ImVec2(rowStart.x + cardW + gap, rowStart.y) : ImVec2(rowStart.x, rowStart.y + cacheH + gap);
        const ImVec2 c2B(c2A.x + cardW, c2A.y + simdH);
        const char* topVec = cpu.avx10_512 || cpu.avx512f ? "512-bit SIMD"
                           : (cpu.avx2 || cpu.avx ? "256-bit SIMD" : "128-bit SIMD");
        DrawGlassCardFrame(dl, c2A, c2B, acc, "VECTOR / SIMD EXECUTION UNITS", topVec);

        const bool sseAll = cpu.sse && cpu.sse2 && cpu.sse3 && cpu.ssse3 && cpu.sse41 && cpu.sse42;
        const IsaChip vecChips[] = {
            { "MMX",          "64b",  cpu.mmx,        "64-bit integer SIMD (x87 aliased registers)." },
            { "SSE1-4.2",     "128b", sseAll,         "128-bit XMM registers (SP/DP float & integer SIMD)." },
            { "AVX",          "256b", cpu.avx,        "256-bit YMM floating-point vector pipelines (3-operand VEX)." },
            { "AVX2+FMA",     "256b", cpu.avx2 && cpu.fma, "256-bit integer SIMD + fused multiply-add (FMA3)." },
            { "AVX-512",      "512b", cpu.avx512f,    "512-bit ZMM registers, 32 vector regs & 8 opmask regs." },
            { "AVX-512 FP16", "512b", cpu.avx512fp16, "Native IEEE-754 half-precision FP16 vector arithmetic." },
            { "AVX10.1",      "256/512", cpu.avx10 && cpu.avx10Version >= 1, "Converged AVX10 vector ISA (256-bit & optional 512-bit)." },
            { "AVX10.2",      "512b", cpu.avx10 && cpu.avx10Version >= 2, "AVX10.2 with mandatory 512-bit vectors & media/AI ops." },
            { "NEON",         "128b", cpu.hasNeon,    "ARM64 Advanced SIMD 128-bit vector execution units." },
        };
        DrawIsaPillGrid(dl, ImVec2(c2A.x + em * 0.8f, c2A.y + em * 2.35f), cardW - em * 1.6f,
                        vecChips, static_cast<int>(std::size(vecChips)), acc, "vec");

        const float nextY = twoCol ? (rowStart.y + cacheH + gap) : (c2B.y + gap);
        ImGui::SetCursorScreenPos(ImVec2(rowStart.x, nextY));
    }

    // 3. Matrix / AI & Crypto Engines  &  4. Interconnect & I/O Fabric
    {
        const ImVec2 rowStart = ImGui::GetCursorScreenPos();
        const float h2 = em * 10.2f;
        ImDrawList* dl = ImGui::GetWindowDrawList();

        const ImVec2 c3A = rowStart, c3B(c3A.x + cardW, c3A.y + h2);
        DrawGlassCardFrame(dl, c3A, c3B, Glass::kPurple, "MATRIX / AI & CRYPTO ENGINES",
                           (cpu.amxTile || cpu.avxVnni || cpu.armDotProd) ? "AI Accel" : "Crypto");
        const IsaChip aiCryptoChips[] = {
            { "AMX",        "Tile", cpu.amxTile,    "Intel Advanced Matrix Extensions (BF16/INT8 2D tile matrix engines)." },
            { "AVX-VNNI",   "256b", cpu.avxVnni || cpu.avx512vnni, "Vector Neural Network Instructions (INT8/INT16 dot-product)." },
            { "AES-NI/VAES","256/512", cpu.aes || cpu.vaes, "Hardware AES encryption/decryption (scalar & wide vector VAES)." },
            { "SHA-256/512","HW",   cpu.sha || cpu.sha512, "Hardware SHA-1/SHA-256 and SHA-512 cryptographic pipelines." },
            { "SM3/SM4",    "HW",   cpu.sm3 || cpu.sm4,    "SM3 hash & SM4 block cipher acceleration." },
            { "GFNI",       "Vec",  cpu.gfni,       "Galois Field New Instructions (affine transforms & GF(2^8))." },
            { "BMI1/2",     "GPR",  cpu.bmi1 && cpu.bmi2, "Bit Manipulation Instructions (PDEP, PEXT, TZCNT, BZHI)." },
            { "ADX",        "GPR",  cpu.adx,        "Multi-precision ADCX/ADOX dual carry-chain arithmetic." },
            { "DotProd/Cry","ARM",  cpu.armDotProd || cpu.armCrypto, "ARMv8.2 DotProd & ARMv8 Crypto extensions." },
        };
        DrawIsaPillGrid(dl, ImVec2(c3A.x + em * 0.8f, c3A.y + em * 2.35f), cardW - em * 1.6f,
                        aiCryptoChips, static_cast<int>(std::size(aiCryptoChips)), Glass::kPurple, "aic");

        const ImVec2 c4A = twoCol ? ImVec2(rowStart.x + cardW + gap, rowStart.y) : ImVec2(rowStart.x, rowStart.y + h2 + gap);
        const ImVec2 c4B(c4A.x + cardW, c4A.y + h2);
        DrawGlassCardFrame(dl, c4A, c4B, Glass::kOrange, "INTERCONNECT & I/O FABRIC",
                           cpu.has3DVCache ? "3D V-Cache" : (cpu.hybrid ? "Hybrid" : "Symmetric"));

        struct FabricSpec { const char* k; std::string v; ImU32 c; };
        const std::string memCtrl = model.isZenChiplet ? "Unified Multi-Channel DDR / UMC"
                                  : (ShortCpuVendor(cpu) == "Qualcomm" ? "LPDDR5X SoC Memory Fabric" : "Integrated Memory Controller");
        const FabricSpec specs[] = {
            { "Fabric",   model.fabricName, acc },
            { "Memory",   memCtrl, Glass::kTeal },
            { "Groups",   std::to_string(cpu.groupCount) + " Proc Grp / " + std::to_string(cpu.numaNodes) + " NUMA", Glass::kOrange },
            { "Topology", std::to_string(cpu.physicalCores) + "C / " + std::to_string(cpu.logical.size()) + "T  (" + std::to_string(cpu.packages) + " Pkg)", Glass::kGreen },
        };
        float sy = c4A.y + em * 2.3f;
        const float rowH = (h2 - em * 2.8f) / 4.0f;
        for (int i = 0; i < 4; ++i) {
            const ImVec2 ra(c4A.x + em * 0.75f, sy), rb(c4B.x - em * 0.75f, sy + rowH - 3.0f);
            dl->AddRectFilled(ra, rb, Col(255, 255, 255, 0.04f), 4.0f);
            dl->AddRectFilled(ra, ImVec2(ra.x + 3.0f, rb.y), specs[i].c, 2.0f);
            dl->AddText(Glass::GetFonts().semibold, em * 0.78f, ImVec2(ra.x + em * 0.65f, ra.y + (rowH - em * 0.9f) * 0.4f),
                        Col(175, 185, 205, 0.85f), specs[i].k);
            DrawTextFit(dl, Glass::GetFonts().semibold, em * 0.80f, ImVec2(ra.x + em * 5.4f, ra.y + (rowH - em * 0.9f) * 0.4f),
                        (rb.x - ra.x) - em * 6.0f, Col(240, 245, 255, 0.95f), specs[i].v.c_str());
            sy += rowH;
        }
        if (HitZone("##cpu_fabric_card", c4A, c4B) && Glass::TipBegin()) {
            ImGui::Text("Interconnect & Platform Topology");
            ImGui::Text("Fabric: %s", model.fabricName.c_str());
            Glass::Secondary("Packages: %d  \xC2\xB7  NUMA Nodes: %d  \xC2\xB7  Processor Groups: %d  \xC2\xB7  L3 Domains: %d",
                             cpu.packages, cpu.numaNodes, cpu.groupCount, std::max(1, cpu.l3Groups));
            Glass::TipEnd();
        }

        const float endY = twoCol ? (rowStart.y + h2 + gap) : (c4B.y + gap);
        ImGui::SetCursorScreenPos(ImVec2(rowStart.x, endY));
    }

    // 5. Onboard CPU AI Accelerators (Full-width dedicated card)
    {
        const ImVec2 aiStart = ImGui::GetCursorScreenPos();
        const bool wideAi = width >= em * 50.0f;
        const float aiH = wideAi ? em * 10.9f : em * 18.2f;
        const ImVec2 aiA = aiStart, aiB(aiA.x + width, aiA.y + aiH);
        ImDrawList* dl = ImGui::GetWindowDrawList();

        char aiBadge[48];
        if (cpu.ai.hasNpu && cpu.ai.npuTops > 0) std::snprintf(aiBadge, sizeof(aiBadge), "%d TOPS NPU", cpu.ai.npuTops);
        else if (cpu.ai.hasNpu) std::snprintf(aiBadge, sizeof(aiBadge), "On-Die NPU");
        else if (cpu.amxTile || cpu.ai.hasMatrixUnit) std::snprintf(aiBadge, sizeof(aiBadge), "AMX Matrix");
        else if (cpu.avx512vnni || cpu.avxVnni || cpu.armDotProd || cpu.ai.hasVectorAi) std::snprintf(aiBadge, sizeof(aiBadge), "Vector Neural");
        else std::snprintf(aiBadge, sizeof(aiBadge), "Baseline SIMD");

        const ImU32 aiAcc = Mix32(Glass::kPurple, Glass::kTeal, 0.35f);
        DrawGlassCardFrame(dl, aiA, aiB, aiAcc, "ONBOARD CPU AI ACCELERATORS", aiBadge);

        const float padX = em * 0.85f;
        const float topY = aiA.y + em * 2.25f;
        const float subGap = em * 0.75f;
        const float subW = wideAi ? (width - padX * 2.0f - subGap * 2.0f) / 3.0f : (width - padX * 2.0f);
        const float subH = wideAi ? (aiH - em * 2.85f) : em * 4.8f;

        // Sub-block 1: Dedicated NPU Status
        const ImVec2 npuA(aiA.x + padX, topY);
        const ImVec2 npuB(npuA.x + subW, npuA.y + subH);
        const ImU32 npuCol = cpu.ai.hasNpu ? aiAcc : Col(130, 145, 170);
        dl->AddRectFilled(npuA, npuB, WithAlpha(npuCol, cpu.ai.hasNpu ? 0.14f : 0.04f), 5.0f);
        dl->AddRect(npuA, npuB, WithAlpha(npuCol, cpu.ai.hasNpu ? 0.55f : 0.16f), 5.0f);
        DrawTextFit(dl, Glass::GetFonts().semibold, em * 0.68f, ImVec2(npuA.x + em * 0.6f, npuA.y + em * 0.4f),
                    subW - em * 1.2f, WithAlpha(npuCol, 0.92f), "DEDICATED NPU");
        if (cpu.ai.hasNpu) {
            const char* npuTitle = !cpu.ai.npuName.empty() ? cpu.ai.npuName.c_str() : "On-Die Neural Processing Unit";
            char npuSpec[96];
            if (cpu.ai.npuTops > 0 && !cpu.ai.npuArch.empty())
                std::snprintf(npuSpec, sizeof(npuSpec), "%s  \xC2\xB7  %d INT8 TOPS", cpu.ai.npuArch.c_str(), cpu.ai.npuTops);
            else if (cpu.ai.npuTops > 0)
                std::snprintf(npuSpec, sizeof(npuSpec), "%d INT8 TOPS", cpu.ai.npuTops);
            else if (!cpu.ai.npuArch.empty())
                std::snprintf(npuSpec, sizeof(npuSpec), "Arch: %s", cpu.ai.npuArch.c_str());
            else
                std::snprintf(npuSpec, sizeof(npuSpec), "Active on SoC / I/O Die");
            DrawTextFit(dl, Glass::GetFonts().bold, em * 0.86f, ImVec2(npuA.x + em * 0.6f, npuA.y + em * 1.45f),
                        subW - em * 1.2f, Col(242, 246, 255, 0.96f), npuTitle);
            DrawTextFit(dl, Glass::GetFonts().semibold, em * 0.72f, ImVec2(npuA.x + em * 0.6f, npuA.y + em * 2.75f),
                        subW - em * 1.2f, WithAlpha(Glass::kTeal, 0.92f), npuSpec);
        } else {
            DrawTextFit(dl, Glass::GetFonts().semibold, em * 0.82f, ImVec2(npuA.x + em * 0.6f, npuA.y + em * 1.45f),
                        subW - em * 1.2f, Col(185, 198, 218, 0.78f), "None (no on-die NPU)");
            DrawTextFit(dl, nullptr, em * 0.68f, ImVec2(npuA.x + em * 0.6f, npuA.y + em * 2.75f),
                        subW - em * 1.2f, Col(150, 165, 190, 0.64f), "AI workloads execute on CPU SIMD / Matrix or GPU.");
        }
        if (HitZone("##ai_card_npu", npuA, npuB) && Glass::TipBegin()) {
            ImGui::Text("Dedicated On-Die NPU: %s", cpu.ai.hasNpu ? "Present" : "Absent");
            if (cpu.ai.hasNpu) {
                ImGui::Text("Unit: %s (%s)", !cpu.ai.npuName.empty() ? cpu.ai.npuName.c_str() : "NPU",
                            !cpu.ai.npuArch.empty() ? cpu.ai.npuArch.c_str() : "-");
                if (cpu.ai.npuTops > 0) ImGui::Text("Peak Throughput: %d INT8 TOPS", cpu.ai.npuTops);
                Glass::Secondary("Low-power spatial/systolic NPU integrated on the CPU SoC/I/O die.");
            } else {
                Glass::Secondary("This processor has no dedicated NPU silicon (XDNA / AI Boost / Hexagon).");
            }
            Glass::TipEnd();
        }

        // Sub-block 2: In-Core Matrix Units (Intel AMX)
        const ImVec2 matA = wideAi ? ImVec2(npuB.x + subGap, topY) : ImVec2(npuA.x, npuB.y + subGap * 0.7f);
        const ImVec2 matB(matA.x + subW, matA.y + subH);
        const bool anyAmx = cpu.amxTile || cpu.amxInt8 || cpu.amxBf16;
        const ImU32 matCol = anyAmx ? Glass::kBlue : Col(130, 145, 170);
        dl->AddRectFilled(matA, matB, WithAlpha(matCol, anyAmx ? 0.12f : 0.04f), 5.0f);
        dl->AddRect(matA, matB, WithAlpha(matCol, anyAmx ? 0.48f : 0.16f), 5.0f);
        DrawTextFit(dl, Glass::GetFonts().semibold, em * 0.68f, ImVec2(matA.x + em * 0.6f, matA.y + em * 0.4f),
                    subW - em * 1.2f, WithAlpha(matCol, 0.92f), "IN-CORE MATRIX UNITS (AMX)");
        const IsaChip amxChips[] = {
            { "AMX-TILE", "1KB", cpu.amxTile, "2D tile registers (TMM0-TMM7) for systolic matrix multiply inside each core." },
            { "AMX-INT8", "TMUL", cpu.amxInt8, "INT8 2D tile matrix multiply-accumulate (TDPBSSD/TDPBSUD)." },
            { "AMX-BF16", "TMUL", cpu.amxBf16, "BFloat16 2D tile matrix multiply-accumulate (TDPBF16PS)." },
        };
        DrawIsaPillGrid(dl, ImVec2(matA.x + em * 0.6f, matA.y + em * 1.55f), subW - em * 1.2f,
                        amxChips, static_cast<int>(std::size(amxChips)), Glass::kBlue, "ai_amx");
        if (wideAi) {
            char amxNote[64];
            if (anyAmx) std::snprintf(amxNote, sizeof(amxNote), "OS XCR0 AMX State: %s", cpu.osAmx ? "Enabled" : "Disabled");
            else std::snprintf(amxNote, sizeof(amxNote), "Intel AMX matrix engines not present on this CPU.");
            DrawTextFit(dl, nullptr, em * 0.66f, ImVec2(matA.x + em * 0.6f, matB.y - em * 1.35f),
                        subW - em * 1.2f, Col(165, 180, 204, 0.72f), amxNote);
        }

        // Sub-block 3: In-Core Vector Neural Units
        const ImVec2 vecA = wideAi ? ImVec2(matB.x + subGap, topY) : ImVec2(npuA.x, matB.y + subGap * 0.7f);
        const ImVec2 vecB(vecA.x + subW, vecA.y + subH);
        const bool anyVecAi = cpu.avx512vnni || cpu.avx512bf16 || cpu.avx512fp16 || cpu.avxVnni || cpu.avxVnniInt8 || cpu.avxVnniInt16 || cpu.armDotProd;
        const ImU32 vecCol = anyVecAi ? Glass::kGreen : Col(130, 145, 170);
        dl->AddRectFilled(vecA, vecB, WithAlpha(vecCol, anyVecAi ? 0.10f : 0.04f), 5.0f);
        dl->AddRect(vecA, vecB, WithAlpha(vecCol, anyVecAi ? 0.45f : 0.16f), 5.0f);
        DrawTextFit(dl, Glass::GetFonts().semibold, em * 0.68f, ImVec2(vecA.x + em * 0.6f, vecA.y + em * 0.4f),
                    subW - em * 1.2f, WithAlpha(vecCol, 0.92f), "IN-CORE VECTOR NEURAL UNITS");
        const IsaChip vecNeuralChips[] = {
            { "AVX512-VNNI",    "512b", cpu.avx512vnni,   "512-bit INT8/INT16 vector neural dot-product (VPDPBUSD)." },
            { "AVX512-BF16",    "512b", cpu.avx512bf16,   "512-bit BFloat16 dot-product & FP32->BF16 conversion." },
            { "AVX512-FP16",    "512b", cpu.avx512fp16,   "512-bit native IEEE FP16 vector FMA & transcendental ops." },
            { "AVX-VNNI",       "256b", cpu.avxVnni,      "256-bit VEX-encoded INT8/INT16 neural dot-product (P/E cores)." },
            { "AVX-VNNI-INT8",  "256b", cpu.avxVnniInt8,  "256-bit signed/unsigned INT8 4-element neural accumulation." },
            { "AVX-VNNI-INT16", "256b", cpu.avxVnniInt16, "256-bit INT16 2-element neural multiply-accumulate." },
            { "ARM64 DotProd",  "128b", cpu.armDotProd,   "ARMv8.2-A SDOT/UDOT 128-bit NEON INT8 dot-product pipeline." },
        };
        DrawIsaPillGrid(dl, ImVec2(vecA.x + em * 0.6f, vecA.y + em * 1.55f), subW - em * 1.2f,
                        vecNeuralChips, static_cast<int>(std::size(vecNeuralChips)), Glass::kGreen, "ai_vec");

        ImGui::SetCursorScreenPos(ImVec2(aiA.x, aiB.y));
        ImGui::Dummy(ImVec2(width, em * 0.5f));
    }
}

// ---------------------------------------------------------------------------
// PCIe Fabric & Devices Explorer (Tab 1)
// ---------------------------------------------------------------------------
ImU32 PcieLinkColor(int gen, bool downgraded, float time, bool reducedMotion)
{
    if (downgraded) {
        const float pulse = reducedMotion ? 0.65f : (0.5f + 0.5f * std::sin(time * 4.5f));
        return Mix32(Glass::kOrange, Col(255, 92, 32), 0.45f * pulse);
    }
    if (gen >= 5) return Col(48, 224, 132);  // Gen 5/6 Emerald
    if (gen == 4) return Glass::kTeal;       // Gen 4 Cyan
    if (gen == 3) return Glass::kBlue;       // Gen 3 Blue
    if (gen >= 1) return Glass::kOrange;     // Gen 1-2 Amber
    return Col(135, 150, 175);
}

const char* PcieClassTag(const PcieDeviceInfo& d)
{
    if (d.isRootOrBridge) return "ROOT";
    if (HasCI(d.deviceClass, "Display")) return "GPU";
    if (HasCI(d.deviceClass, "SCSI") || HasCI(d.deviceClass, "NVMe") || HasCI(d.deviceClass, "Disk")) return "NVMe";
    if (HasCI(d.deviceClass, "Net")) return "NIC";
    if (HasCI(d.deviceClass, "USB")) return "USB";
    if (HasCI(d.deviceClass, "Media") || HasCI(d.deviceClass, "Audio")) return "AUDIO";
    return "PCIe";
}

void DrawPcieExplorer(const SiliconViewContext& ctx, const CpuExplorerModel& cpuModel, float width, int& tabRef)
{
    const PcieTopologyInfo& pcie = GetPcieTopologyInfo();
    const float em = Glass::Em();
    const bool rm = Glass::ReducedMotion();
    const ImU32 cpuAcc = VendorAccent(cpuModel.vendorShort);
    ImDrawList* dl = ImGui::GetWindowDrawList();

    int endpointCount = 0;
    int internalCount = 0;
    int downgradedCount = 0;
    std::string downgradedList;
    for (const auto& d : pcie.devices) {
        if (d.linkKind == PcieLinkKind::DiscretePcie && !d.sharedSlotFunction) ++endpointCount;
        else if (d.linkKind == PcieLinkKind::InternalFabric) ++internalCount;
        if (d.downgraded) {
            ++downgradedCount;
            if (downgradedCount <= 4) {
                if (!downgradedList.empty()) downgradedList += ", ";
                downgradedList += d.name.empty() ? "Device" : d.name;
            }
        }
    }

    // 1. Top KPI Strip
    {
        const ImVec2 rowA = ImGui::GetCursorScreenPos();
        const float kpiGap = em * 0.55f;
        const int cols = (width >= em * 44.0f) ? 5 : 2;
        const float cardW = (width - kpiGap * (cols - 1)) / cols;
        const float cardH = em * 3.8f;

        struct KpiItem { const char* title; std::string val; std::string sub; ImU32 col; };
        char genVal[24], laneVal[24], bwVal[32], devVal[24], devSub[32], warnVal[32];
        if (pcie.highestGen > 0) std::snprintf(genVal, sizeof(genVal), "PCIe Gen %d", pcie.highestGen);
        else std::snprintf(genVal, sizeof(genVal), "N/A");
        std::snprintf(laneVal, sizeof(laneVal), "%dx", pcie.activeLanes);
        std::snprintf(bwVal, sizeof(bwVal), "%.1f GB/s", pcie.totalEndpointBwGBs);
        std::snprintf(devVal, sizeof(devVal), "%d", pcie.totalDevices);
        std::snprintf(devSub, sizeof(devSub), "%d endpoint%s", endpointCount, endpointCount == 1 ? "" : "s");
        if (downgradedCount > 0) std::snprintf(warnVal, sizeof(warnVal), "%d Downgraded", downgradedCount);
        else std::snprintf(warnVal, sizeof(warnVal), pcie.totalDevices > 0 ? "All Optimal" : "No Data");

        const ImU32 genCol = PcieLinkColor(pcie.highestGen, false, ctx.time, rm);
        const ImU32 warnCol = downgradedCount > 0
                            ? PcieLinkColor(1, true, ctx.time, rm)
                            : (pcie.totalDevices > 0 ? Glass::kGreen : Col(145, 160, 185));

        const KpiItem kpis[5] = {
            { "HIGHEST LINK GEN",    genVal,  "Peak active link",       genCol },
            { "ACTIVE ENDPOINT LANES",laneVal,"Active endpoint width",   Glass::kTeal },
            { "AGGREGATE ENDPOINT BW",bwVal,  "Unidirectional sum",     Glass::kBlue },
            { "PCIe DEVICES DETECTED",devVal, devSub,                   Glass::kPurple },
            { "LINK HEALTH",         warnVal, downgradedCount > 0 ? "Below max speed/width" : "Running at rated link", warnCol },
        };

        for (int i = 0; i < 5; ++i) {
            const int r = i / cols, c = i % cols;
            const ImVec2 a(rowA.x + c * (cardW + kpiGap), rowA.y + r * (cardH + kpiGap));
            const ImVec2 b(a.x + cardW, a.y + cardH);
            const bool isWarn = (i == 4 && downgradedCount > 0);
            dl->AddRectFilled(a, b, isWarn ? WithAlpha(Glass::kOrange, 0.14f) : Col(14, 17, 26, 0.80f), em * 0.55f);
            dl->AddRect(a, b, WithAlpha(kpis[i].col, isWarn ? 0.72f : 0.38f), em * 0.55f, 0, isWarn ? 1.4f : 1.0f);
            DrawTextFit(dl, Glass::GetFonts().semibold, em * 0.66f, ImVec2(a.x + em * 0.65f, a.y + em * 0.42f),
                        cardW - em * 1.3f, Col(175, 190, 212, 0.86f), kpis[i].title);
            DrawTextFit(dl, Glass::GetFonts().bold, em * 1.04f, ImVec2(a.x + em * 0.65f, a.y + em * 1.35f),
                        cardW - em * 1.3f, isWarn ? Col(255, 215, 145, 0.98f) : Col(240, 246, 255, 0.98f), kpis[i].val.c_str());
            DrawTextFit(dl, nullptr, em * 0.64f, ImVec2(a.x + em * 0.65f, a.y + em * 2.65f),
                        cardW - em * 1.3f, Col(165, 180, 202, 0.74f), kpis[i].sub.c_str());
            if (i == 4 && downgradedCount > 0 && HitZone("##pcie_warn_kpi", a, b) && Glass::TipBegin()) {
                ImGui::TextColored(ImVec4(1.0f, 0.72f, 0.28f, 1.0f), "%d Downgraded Link Warning%s",
                                   downgradedCount, downgradedCount == 1 ? "" : "s");
                Glass::Secondary("Running below maximum rated PCIe generation or lane width: %s", downgradedList.c_str());
                Glass::TipEnd();
            }
        }
        const int totalRows = (5 + cols - 1) / cols;
        ImGui::SetCursorScreenPos(ImVec2(rowA.x, rowA.y + totalRows * cardH + (totalRows - 1) * kpiGap + em * 0.75f));
    }

    // 2. Visual PCIe Root Complex Diagram
    {
        std::vector<const PcieDeviceInfo*> vis;
        for (const auto& d : pcie.devices) {
            if (d.linkKind == PcieLinkKind::DiscretePcie && !d.sharedSlotFunction) vis.push_back(&d);
        }
        if (vis.empty()) {
            for (const auto& d : pcie.devices) {
                if (d.linkKind == PcieLinkKind::DiscretePcie) vis.push_back(&d);
            }
        }
        auto prioScore = [](const PcieDeviceInfo* d) {
            int s = 0;
            if (d->downgraded) s += 10000;
            if (HasCI(d->deviceClass, "Display")) s += 5000;
            else if (HasCI(d->deviceClass, "SCSI") || HasCI(d->deviceClass, "NVMe")) s += 3000;
            else if (HasCI(d->deviceClass, "Net")) s += 2000;
            s += d->currentWidth * 100 + d->currentGen * 20;
            return s;
        };
        std::sort(vis.begin(), vis.end(), [&](const PcieDeviceInfo* a, const PcieDeviceInfo* b) {
            const int sa = prioScore(a), sb = prioScore(b);
            if (sa != sb) return sa > sb;
            return a->currentBwGBs > b->currentBwGBs;
        });
        const size_t maxNodes = std::min<size_t>(vis.size(), 8);
        const int diagCols = (maxNodes <= 4) ? std::max(1, static_cast<int>(maxNodes)) : static_cast<int>((maxNodes + 1) / 2);
        const int diagRows = maxNodes > 0 ? static_cast<int>((maxNodes + static_cast<size_t>(diagCols) - 1) / static_cast<size_t>(diagCols)) : 0;

        const ImVec2 diagA = ImGui::GetCursorScreenPos();
        const float diagH = diagRows == 0 ? em * 9.5f : (diagRows == 1 ? em * 14.5f : em * 19.2f);
        const ImVec2 diagB(diagA.x + width, diagA.y + diagH);
        DrawGlassCardFrame(dl, diagA, diagB, Glass::kTeal, "PCIe ROOT COMPLEX TOPOLOGY",
                           maxNodes > 0 ? "Live Link Map" : "No Endpoints");

        // Color legend in top-right (left of badge)
        if (width >= em * 40.0f) {
            struct Leg { const char* name; ImU32 col; };
            const Leg legs[] = {
                { "Gen 5+", Col(48, 224, 132) },
                { "Gen 4",  Glass::kTeal },
                { "Gen 3",  Glass::kBlue },
                { "Gen 1-2",Glass::kOrange },
                { "Downgraded", PcieLinkColor(1, true, ctx.time, rm) },
            };
            float lx = diagB.x - em * 33.5f;
            const float ly = diagA.y + em * 0.65f;
            for (const auto& l : legs) {
                dl->AddCircleFilled(ImVec2(lx, ly + em * 0.38f), em * 0.22f, l.col);
                dl->AddText(nullptr, em * 0.68f, ImVec2(lx + em * 0.40f, ly + em * 0.04f),
                            Col(205, 218, 238, 0.85f), l.name);
                lx += em * 5.1f;
            }
        }

        // CPU PCIe Root Complex hub
        const float hubW = std::clamp(width * 0.42f, em * 16.0f, em * 26.0f);
        const float hubH = em * 3.3f;
        const ImVec2 hubA(diagA.x + (width - hubW) * 0.5f, diagA.y + em * 2.5f);
        const ImVec2 hubB(hubA.x + hubW, hubA.y + hubH);
        DrawSiliconDieSlab(dl, hubA, hubB, 6.0f, WithAlpha(cpuAcc, 0.72f), ctx.time, 505u, rm);
        DrawCenteredText(dl, Glass::GetFonts().bold, em * 0.88f, hubA, ImVec2(hubB.x, hubA.y + hubH * 0.55f),
                         Col(240, 246, 255, 0.96f), "CPU PCIe Root Complex");
        char hubSub[64];
        std::snprintf(hubSub, sizeof(hubSub), "%s  \xC2\xB7  %d Lanes Active  \xC2\xB7  %.1f GB/s",
                      cpuModel.vendorShort.c_str(), pcie.activeLanes, pcie.totalEndpointBwGBs);
        DrawCenteredText(dl, nullptr, em * 0.68f, ImVec2(hubA.x, hubA.y + hubH * 0.50f), hubB,
                         Col(185, 222, 250, 0.85f), hubSub);

        if (maxNodes > 0) {
            const int cols = (maxNodes <= 4) ? static_cast<int>(maxNodes) : static_cast<int>((maxNodes + 1) / 2);
            const int rows = static_cast<int>((maxNodes + static_cast<size_t>(cols) - 1) / static_cast<size_t>(cols));
            const float padX = em * 0.9f;
            const float gapX = em * 0.65f;
            const float gapY = em * 1.15f;
            const float areaTop = hubB.y + em * 2.55f;
            const float areaBot = diagB.y - em * 0.85f;
            const float nodeW = (width - padX * 2.0f - gapX * (cols - 1)) / cols;
            const float nodeH = (areaBot - areaTop - gapY * (rows - 1)) / rows;

            for (size_t i = 0; i < maxNodes; ++i) {
                const PcieDeviceInfo& dev = *vis[i];
                const int r = static_cast<int>(i) / cols;
                const int c = static_cast<int>(i) % cols;
                const ImVec2 na(diagA.x + padX + c * (nodeW + gapX), areaTop + r * (nodeH + gapY));
                const ImVec2 nb(na.x + nodeW, na.y + nodeH);

                const ImU32 linkCol = PcieLinkColor(dev.currentGen, dev.downgraded, ctx.time, rm);
                const float laneAct = std::clamp(0.25f + dev.currentWidth / 16.0f * 0.70f, 0.25f, 0.95f);

                // Branching trace from Root Complex Hub down to node
                const float hubFrac = (static_cast<float>(c) + 0.5f) / static_cast<float>(cols);
                const ImVec2 src(hubA.x + hubW * (0.12f + 0.76f * hubFrac), hubB.y);
                const ImVec2 mid0(src.x, hubB.y + em * 1.0f + r * em * 0.35f);
                const ImVec2 mid1((na.x + nb.x) * 0.5f, mid0.y);
                const ImVec2 dst((na.x + nb.x) * 0.5f, na.y);
                dl->AddLine(src, mid0, WithAlpha(linkCol, 0.55f), 1.6f);
                dl->AddLine(mid0, mid1, WithAlpha(linkCol, 0.55f), 1.6f);
                DrawAnimatedLink(dl, mid1, dst, linkCol, laneAct, ctx.time, static_cast<int>(i), rm);

                GradRect(dl, na, nb, 5.0f, Mix32(Col(20, 26, 38), linkCol, 0.14f), Col(12, 16, 25), 0.95f);
                char nid[32];
                std::snprintf(nid, sizeof(nid), "##pcie_node_%zu", i);
                const bool hov = HitZone(nid, na, nb);
                if (hov && !dev.attachedDriveName.empty() && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                    tabRef = 2;
                }
                dl->AddRect(na, nb, hov ? IM_COL32_WHITE : WithAlpha(linkCol, dev.downgraded ? 0.85f : 0.58f),
                            5.0f, 0, (hov || dev.downgraded) ? 1.6f : 1.0f);

                // Class tag pill
                const char* tag = !dev.attachedDriveName.empty() ? "NVMe" : PcieClassTag(dev);
                const ImVec2 tagA(na.x + 6.0f, na.y + 5.0f), tagB(tagA.x + em * 2.9f, tagA.y + em * 1.05f);
                dl->AddRectFilled(tagA, tagB, WithAlpha(linkCol, 0.22f), 3.0f);
                DrawCenteredText(dl, Glass::GetFonts().semibold, em * 0.64f, tagA, tagB,
                                 Col(238, 245, 255, 0.95f), tag);

                // Link speed + width on top-right
                char lnk[24];
                if (dev.currentGen > 0 && dev.currentWidth > 0)
                    std::snprintf(lnk, sizeof(lnk), "Gen %d x%d", dev.currentGen, dev.currentWidth);
                else
                    std::snprintf(lnk, sizeof(lnk), "Link ?");
                DrawTextFit(dl, Glass::GetFonts().semibold, em * 0.68f, ImVec2(tagB.x + 6.0f, na.y + 6.0f),
                            nb.x - tagB.x - 10.0f, WithAlpha(linkCol, 0.98f), lnk);

                const char* primaryLabel = !dev.attachedDriveName.empty()
                                         ? dev.attachedDriveName.c_str()
                                         : (dev.name.empty() ? "PCIe Endpoint" : dev.name.c_str());
                DrawTextFit(dl, Glass::GetFonts().semibold, em * 0.74f, ImVec2(na.x + 6.0f, na.y + em * 1.78f),
                            nodeW - 12.0f, Col(235, 242, 252, 0.94f), primaryLabel);

                const double uniBw = dev.currentBwGBs > 0.0 ? dev.currentBwGBs : PcieBandwidthGBs(dev.currentGen, dev.currentWidth);
                char bwStr[48];
                if (dev.downgraded)
                    std::snprintf(bwStr, sizeof(bwStr), "%.1f GB/s  [DOWNGRADED]", uniBw);
                else
                    std::snprintf(bwStr, sizeof(bwStr), "%.1f GB/s  (%02X:%02X.%X)", uniBw, dev.bus, dev.device, dev.function);
                DrawTextFit(dl, nullptr, em * 0.64f, ImVec2(na.x + 6.0f, na.y + em * 2.90f),
                            nodeW - 12.0f, dev.downgraded ? Col(255, 195, 120, 0.94f) : Col(175, 192, 214, 0.78f), bwStr);

                if (hov && Glass::TipBegin()) {
                    ImGui::Text("%s", primaryLabel);
                    if (!dev.attachedDriveName.empty()) {
                        Glass::Secondary("Controller: %s  (Click to open Storage / Drives)", dev.name.c_str());
                    }
                    Glass::Secondary("Class: %s  \xC2\xB7  BDF: %02X:%02X.%X  \xC2\xB7  %s",
                                     dev.deviceClass.c_str(), dev.bus, dev.device, dev.function,
                                     dev.manufacturer.empty() ? "-" : dev.manufacturer.c_str());
                    ImGui::Text("Current: Gen %d x%d (%.2f GB/s uni / %.2f GB/s bidi)",
                                dev.currentGen, dev.currentWidth, uniBw, uniBw * 2.0);
                    const double maxBw = dev.maxBwGBs > 0.0 ? dev.maxBwGBs : PcieBandwidthGBs(dev.maxGen, dev.maxWidth);
                    ImGui::Text("Max Rated: Gen %d x%d (%.2f GB/s uni)",
                                dev.maxGen, dev.maxWidth, maxBw);
                    if (dev.downgraded) {
                        ImGui::TextColored(ImVec4(1.0f, 0.68f, 0.22f, 1.0f),
                                           "Status: Downgraded (slot, riser, bifurcation, or ASPM power state)");
                    }
                    Glass::TipEnd();
                }
            }
        } else {
            DrawCenteredText(dl, nullptr, em * 0.78f, ImVec2(diagA.x, hubB.y), diagB,
                             Col(175, 190, 212, 0.75f), "No PCIe endpoints reported by SetupDi.");
        }

        ImGui::SetCursorScreenPos(ImVec2(diagA.x, diagB.y));
        ImGui::Dummy(ImVec2(width, em * 0.75f));
    }

    // 3. Detailed PCIe Devices Table with Filter Toggles
    {
        static int s_pcieFilter = 0; // 0 = Discrete PCIe, 1 = On-Die Fabric, 2 = All PCI/PCIe
        const char* const kFilters[] = { "Discrete PCIe", "On-Die Fabric", "All PCI / PCIe" };
        Glass::Segmented("##pcie_filter_seg", &s_pcieFilter, kFilters, 3, std::min(width, em * 26.0f));
        ImGui::SameLine();
        int shownCount = 0;
        for (const auto& d : pcie.devices) {
            if (s_pcieFilter == 0 && d.linkKind != PcieLinkKind::DiscretePcie) continue;
            if (s_pcieFilter == 1 && d.linkKind != PcieLinkKind::InternalFabric) continue;
            ++shownCount;
        }
        char cntBadge[48];
        std::snprintf(cntBadge, sizeof(cntBadge), "%d device%s", shownCount, shownCount == 1 ? "" : "s");
        Glass::Capsule(cntBadge, Glass::kTeal, false);
        ImGui::Dummy(ImVec2(0, em * 0.35f));

        const ImVec2 tblA = ImGui::GetCursorScreenPos();
        const float tblH = std::clamp((static_cast<float>(std::max(3, shownCount)) + 2.2f) * em * 1.55f + em * 2.4f,
                                      em * 12.0f, em * 26.0f);
        const ImVec2 tblB(tblA.x + width, tblA.y + tblH);
        const char* tblBadge = s_pcieFilter == 0 ? "Physical Slots & M.2" : (s_pcieFilter == 1 ? "SoC / NBIF / RCiEP" : "Full Bus");
        DrawGlassCardFrame(dl, tblA, tblB, Glass::kBlue, "DETAILED PCIe DEVICES", tblBadge);

        ImGui::SetCursorScreenPos(ImVec2(tblA.x + em * 0.75f, tblA.y + em * 2.2f));
        ImGui::BeginChild("##pcie_tbl_wrap", ImVec2(width - em * 1.5f, tblH - em * 2.7f),
                          ImGuiChildFlags_None, ImGuiWindowFlags_NoBackground);
        if (shownCount == 0) {
            Glass::Secondary(pcie.devices.empty()
                             ? "No PCIe devices enumerated on this system."
                             : "No devices in this filter. Switch to \"All PCI / PCIe\" to inspect the full bus.");
        } else if (ImGui::BeginTable("##pcie_dev_tbl", 7,
                                     ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingStretchProp)) {
            ImGui::TableSetupScrollFreeze(0, 1);
            ImGui::TableSetupColumn("Device", ImGuiTableColumnFlags_WidthStretch, 2.2f);
            ImGui::TableSetupColumn("Class", ImGuiTableColumnFlags_WidthFixed, em * 5.8f);
            ImGui::TableSetupColumn("BDF", ImGuiTableColumnFlags_WidthFixed, em * 4.8f);
            ImGui::TableSetupColumn("Link (Cur / Max)", ImGuiTableColumnFlags_WidthFixed, em * 10.2f);
            ImGui::TableSetupColumn("Uni GB/s", ImGuiTableColumnFlags_WidthFixed, em * 4.8f);
            ImGui::TableSetupColumn("Bidi GB/s", ImGuiTableColumnFlags_WidthFixed, em * 4.8f);
            ImGui::TableSetupColumn("Status", ImGuiTableColumnFlags_WidthFixed, em * 6.2f);
            ImGui::TableHeadersRow();

            for (const auto& d : pcie.devices) {
                if (s_pcieFilter == 0 && d.linkKind != PcieLinkKind::DiscretePcie) continue;
                if (s_pcieFilter == 1 && d.linkKind != PcieLinkKind::InternalFabric) continue;
                const double uniBw = (d.linkKind == PcieLinkKind::DiscretePcie) ? d.currentBwGBs : 0.0;
                const double bidiBw = uniBw * 2.0;

                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                const char* rowLabel = !d.attachedDriveName.empty()
                                     ? d.attachedDriveName.c_str()
                                     : (d.name.empty() ? "PCIe Device" : d.name.c_str());
                if (!d.attachedDriveName.empty()) {
                    ImGui::TextColored(ImVec4(0.45f, 0.90f, 0.98f, 1.0f), "%s", rowLabel);
                } else {
                    ImGui::TextUnformatted(rowLabel);
                }
                if (ImGui::IsItemHovered() && Glass::TipBegin()) {
                    ImGui::TextUnformatted(rowLabel);
                    if (!d.attachedDriveName.empty()) {
                        Glass::Secondary("Controller: %s", d.name.c_str());
                    }
                    if (!d.manufacturer.empty()) Glass::Secondary("Manufacturer: %s", d.manufacturer.c_str());
                    Glass::Secondary("PCI Class: 0x%02X / 0x%02X  ·  BDF %02X:%02X.%X", d.baseClass, d.subClass, d.bus, d.device, d.function);
                    if (d.linkKind == PcieLinkKind::InternalFabric)
                        Glass::Secondary("On-die SoC / NBIF / RCiEP peripheral (internal fabric, not a physical external PCIe slot).");
                    else if (d.sharedSlotFunction)
                        Glass::Secondary("Secondary function sharing the physical PCIe slot with function 0 on bus %02X:%02X.", d.bus, d.device);
                    Glass::TipEnd();
                }

                ImGui::TableNextColumn();
                ImGui::TextUnformatted(d.deviceClass.empty() ? "-" : d.deviceClass.c_str());

                ImGui::TableNextColumn();
                ImGui::Text("%02X:%02X.%X", d.bus, d.device, d.function);

                ImGui::TableNextColumn();
                if (d.linkKind == PcieLinkKind::InternalFabric) {
                    ImGui::TextDisabled("On-Die Fabric");
                } else if (d.linkKind == PcieLinkKind::ConventionalPci) {
                    ImGui::TextDisabled("PCI / Legacy");
                } else if (d.currentGen > 0 || d.maxGen > 0) {
                    ImGui::Text("Gen %d x%d / Gen %d x%d", d.currentGen, d.currentWidth, d.maxGen, d.maxWidth);
                } else {
                    ImGui::TextUnformatted("-");
                }

                ImGui::TableNextColumn();
                if (uniBw > 0.0 && !d.sharedSlotFunction) ImGui::Text("%.2f", uniBw);
                else ImGui::TextDisabled("-");

                ImGui::TableNextColumn();
                if (bidiBw > 0.0 && !d.sharedSlotFunction) ImGui::Text("%.2f", bidiBw);
                else ImGui::TextDisabled("-");

                ImGui::TableNextColumn();
                if (d.linkKind == PcieLinkKind::InternalFabric) {
                    ImGui::TextDisabled("Internal");
                } else if (d.linkKind == PcieLinkKind::ConventionalPci) {
                    ImGui::TextDisabled("Legacy PCI");
                } else if (d.linkKind == PcieLinkKind::BridgeOrRoot) {
                    ImGui::TextDisabled("Bridge");
                } else if (d.sharedSlotFunction) {
                    ImGui::TextDisabled("Shared Slot");
                } else if (d.downgraded) {
                    ImGui::TextColored(ImVec4(1.0f, 0.68f, 0.22f, 1.0f), "Downgraded");
                } else if (d.currentGen > 0 && d.currentWidth > 0) {
                    ImGui::TextColored(ImVec4(0.32f, 0.88f, 0.50f, 1.0f), "Optimal");
                } else {
                    ImGui::TextDisabled("Unknown");
                }
            }
            ImGui::EndTable();
        }
        ImGui::EndChild();

        ImGui::SetCursorScreenPos(ImVec2(tblA.x, tblB.y));
        ImGui::Dummy(ImVec2(width, em * 0.5f));
    }
}

// ---------------------------------------------------------------------------
// Storage / Drives Explorer (Tab 2: NVMe SSD, SATA SSD, Rotational HDD, USB)
// ---------------------------------------------------------------------------
std::string FormatStorageCapacity(uint64_t bytes)
{
    if (bytes == 0) return "Unknown";
    char buf[32];
    const double tb = static_cast<double>(bytes) / 1e12;
    const double gb = static_cast<double>(bytes) / 1e9;
    if (tb >= 0.95) std::snprintf(buf, sizeof(buf), "%.2f TB", tb);
    else if (gb >= 1.0) std::snprintf(buf, sizeof(buf), "%.0f GB", gb);
    else std::snprintf(buf, sizeof(buf), "%.0f MB", static_cast<double>(bytes) / 1e6);
    return buf;
}

const char* StorageMediaBadge(const StorageDriveInfo& d)
{
    if (d.isNvme) return "NVMe SSD";
    if (!d.isSsd) return "HDD";
    if (d.busType == "SATA") return "SATA SSD";
    return "SSD / Flash";
}

ImU32 StorageDriveAccent(const StorageDriveInfo& d)
{
    if (d.isNvme) return Glass::kTeal;
    if (!d.isSsd) return Glass::kOrange;
    if (d.busType == "SATA") return Glass::kGreen;
    return Glass::kPurple;
}

void DrawStorageExplorer(const SiliconViewContext& ctx, float width, int& tabRef)
{
    const StorageTopologyInfo& stor = GetStorageTopologyInfo();
    const float em = Glass::Em();
    const bool rm = Glass::ReducedMotion();
    ImDrawList* dl = ImGui::GetWindowDrawList();

    // 1. Top KPI Strip
    {
        const ImVec2 rowA = ImGui::GetCursorScreenPos();
        const float kpiGap = em * 0.55f;
        const int cols = (width >= em * 44.0f) ? 5 : 2;
        const float cardW = (width - kpiGap * (cols - 1)) / cols;
        const float cardH = em * 3.8f;

        struct KpiItem { const char* title; std::string val; std::string sub; ImU32 col; };
        char totSub[48], nvmeVal[24], nvmeSub[48], sataVal[24], hddVal[24], bwVal[32], bwSub[48];
        std::snprintf(totSub, sizeof(totSub), "%d physical drive%s", stor.totalDrives, stor.totalDrives == 1 ? "" : "s");
        std::snprintf(nvmeVal, sizeof(nvmeVal), "%d", stor.nvmeCount);
        if (stor.highestNvmeGen > 0) std::snprintf(nvmeSub, sizeof(nvmeSub), "Up to PCIe Gen %d", stor.highestNvmeGen);
        else std::snprintf(nvmeSub, sizeof(nvmeSub), "M.2 / PCIe Flash");
        std::snprintf(sataVal, sizeof(sataVal), "%d", stor.sataCount);
        std::snprintf(hddVal, sizeof(hddVal), "%d", stor.hddCount);
        std::snprintf(bwVal, sizeof(bwVal), "%.1f GB/s", stor.totalNvmeBwGBs);
        std::snprintf(bwSub, sizeof(bwSub), "Sum of NVMe PCIe links");

        const KpiItem kpis[5] = {
            { "TOTAL STORAGE",       FormatStorageCapacity(stor.totalBytes), totSub,  Glass::kBlue },
            { "NVMe SSDs",           nvmeVal,  nvmeSub,                               Glass::kTeal },
            { "SATA SSDs",           sataVal,  "2.5\" / M.2 SATA",                    Glass::kGreen },
            { "HDDs (ROTATIONAL)",   hddVal,   "Spinning magnetic platters",          Glass::kOrange },
            { "AGGREGATE NVMe BW",   bwVal,    bwSub,                                 Glass::kPurple },
        };

        for (int i = 0; i < 5; ++i) {
            const int r = i / cols, c = i % cols;
            const ImVec2 a(rowA.x + c * (cardW + kpiGap), rowA.y + r * (cardH + kpiGap));
            const ImVec2 b(a.x + cardW, a.y + cardH);
            dl->AddRectFilled(a, b, Col(14, 17, 26, 0.80f), em * 0.55f);
            dl->AddRect(a, b, WithAlpha(kpis[i].col, 0.42f), em * 0.55f, 0, 1.0f);
            DrawTextFit(dl, Glass::GetFonts().semibold, em * 0.66f, ImVec2(a.x + em * 0.65f, a.y + em * 0.42f),
                        cardW - em * 1.3f, Col(175, 190, 212, 0.86f), kpis[i].title);
            DrawTextFit(dl, Glass::GetFonts().bold, em * 1.04f, ImVec2(a.x + em * 0.65f, a.y + em * 1.35f),
                        cardW - em * 1.3f, Col(240, 246, 255, 0.98f), kpis[i].val.c_str());
            DrawTextFit(dl, nullptr, em * 0.64f, ImVec2(a.x + em * 0.65f, a.y + em * 2.65f),
                        cardW - em * 1.3f, Col(165, 180, 202, 0.74f), kpis[i].sub.c_str());
        }
        const int totalRows = (5 + cols - 1) / cols;
        ImGui::SetCursorScreenPos(ImVec2(rowA.x, rowA.y + totalRows * cardH + (totalRows - 1) * kpiGap + em * 0.75f));
    }

    // 2. Visual Drive Bays & Hardware Silhouettes
    {
        const int nDrv = static_cast<int>(stor.drives.size());
        const int cols = (width >= em * 56.0f && nDrv >= 3) ? 3 : ((width >= em * 34.0f && nDrv >= 2) ? 2 : 1);
        const int rows = nDrv > 0 ? (nDrv + cols - 1) / cols : 1;
        const float padX = em * 0.85f;
        const float gapX = em * 0.75f;
        const float gapY = em * 0.75f;
        const float bayH = em * 8.6f;

        const ImVec2 secA = ImGui::GetCursorScreenPos();
        const float secH = nDrv == 0 ? em * 7.0f : (em * 2.55f + rows * bayH + (rows - 1) * gapY + em * 0.85f);
        const ImVec2 secB(secA.x + width, secA.y + secH);
        char bayBadge[48];
        std::snprintf(bayBadge, sizeof(bayBadge), "%d Drive%s", nDrv, nDrv == 1 ? "" : "s");
        DrawGlassCardFrame(dl, secA, secB, Glass::kTeal, "PHYSICAL STORAGE BAYS", bayBadge);

        if (nDrv == 0) {
            DrawCenteredText(dl, nullptr, em * 0.80f, ImVec2(secA.x, secA.y + em * 2.0f), secB,
                             Col(175, 190, 212, 0.75f), "No physical storage drives detected.");
        } else {
            const float cardW = (width - padX * 2.0f - gapX * (cols - 1)) / cols;
            const float startY = secA.y + em * 2.45f;

            for (int i = 0; i < nDrv; ++i) {
                const StorageDriveInfo& d = stor.drives[static_cast<size_t>(i)];
                const int r = i / cols, c = i % cols;
                const ImVec2 ca(secA.x + padX + c * (cardW + gapX), startY + r * (bayH + gapY));
                const ImVec2 cb(ca.x + cardW, ca.y + bayH);
                const ImU32 acc = StorageDriveAccent(d);

                GradRect(dl, ca, cb, 6.0f, Mix32(Col(18, 23, 34), acc, 0.12f), Col(11, 14, 22), 0.96f);

                // Left hardware silhouette graphic
                const float gfxW = std::clamp(cardW * 0.28f, em * 4.6f, em * 6.8f);
                const ImVec2 ga(ca.x + em * 0.65f, ca.y + em * 0.75f);
                const ImVec2 gb(ga.x + gfxW, cb.y - em * 0.75f);

                if (d.isNvme) {
                    // M.2 2280 NVMe stick silhouette (horizontal dark PCB, gold M-key edge pins, controller + NAND ICs)
                    const float stickH = std::min(gb.y - ga.y, em * 3.1f);
                    const float sy = (ga.y + gb.y - stickH) * 0.5f;
                    const ImVec2 sa(ga.x + 6.0f, sy), sb(gb.x, sy + stickH);
                    // Gold M-key edge pins on left
                    const int nPins = 7;
                    const float pStep = (stickH - 6.0f) / nPins;
                    for (int p = 0; p < nPins; ++p) {
                        if (p == 2) continue; // M-key notch
                        const float py = sa.y + 3.0f + p * pStep;
                        dl->AddRectFilled(ImVec2(ga.x, py), ImVec2(sa.x + 1.0f, py + std::max(1.8f, pStep - 1.5f)),
                                          Col(232, 192, 84, 0.92f), 0.5f);
                    }
                    // Dark PCB body
                    dl->AddRectFilled(sa, sb, Col(14, 24, 34, 0.98f), 2.5f);
                    dl->AddRect(sa, sb, WithAlpha(acc, 0.70f), 2.5f, 0, 1.1f);
                    // Metallic controller chip + 2 NAND flash packages
                    const float innerW = sb.x - sa.x - 10.0f;
                    const float chipY0 = sa.y + 5.0f, chipY1 = sb.y - 5.0f;
                    dl->AddRectFilled(ImVec2(sa.x + 4.0f, chipY0), ImVec2(sa.x + 4.0f + innerW * 0.28f, chipY1),
                                      Col(140, 162, 188, 0.55f), 1.5f);
                    dl->AddRectFilled(ImVec2(sa.x + 7.0f + innerW * 0.28f, chipY0), ImVec2(sa.x + 7.0f + innerW * 0.62f, chipY1),
                                      Col(22, 28, 38, 0.95f), 1.5f);
                    dl->AddRectFilled(ImVec2(sa.x + 10.0f + innerW * 0.62f, chipY0), ImVec2(sb.x - 4.0f, chipY1),
                                      Col(22, 28, 38, 0.95f), 1.5f);
                    // Mounting screw half-circle notch on right edge
                    dl->AddCircleFilled(ImVec2(sb.x, (sa.y + sb.y) * 0.5f), 3.0f, Col(190, 200, 215, 0.65f));
                } else if (!d.isSsd) {
                    // Rotational HDD silhouette (metallic chassis + spinning platter + spindle + actuator arm)
                    const float hw = std::min(gb.x - ga.x, em * 4.8f);
                    const float hh = std::min(gb.y - ga.y, em * 5.8f);
                    const ImVec2 ha(ga.x + (gb.x - ga.x - hw) * 0.5f, ga.y + (gb.y - ga.y - hh) * 0.5f);
                    const ImVec2 hb(ha.x + hw, ha.y + hh);
                    dl->AddRectFilled(ha, hb, Col(26, 28, 36, 0.96f), 4.0f);
                    dl->AddRect(ha, hb, WithAlpha(acc, 0.68f), 4.0f, 0, 1.1f);
                    const ImVec2 ctr((ha.x + hb.x) * 0.5f, ha.y + hh * 0.44f);
                    const float rad = std::min(hw, hh) * 0.36f;
                    dl->AddCircleFilled(ctr, rad, Col(68, 76, 92, 0.65f), 28);
                    dl->AddCircle(ctr, rad, WithAlpha(acc, 0.72f), 28, 1.2f);
                    dl->AddCircle(ctr, rad * 0.62f, Col(190, 205, 225, 0.28f), 24, 1.0f);
                    dl->AddCircleFilled(ctr, rad * 0.24f, Col(215, 220, 232, 0.85f), 16);
                    // Subtle spinning platter highlight arc
                    const float ang = rm ? 0.6f : (ctx.time * 2.4f + static_cast<float>(i));
                    dl->AddLine(ctr, ImVec2(ctr.x + std::cos(ang) * rad * 0.85f, ctr.y + std::sin(ang) * rad * 0.85f),
                                WithAlpha(acc, 0.60f), 1.4f);
                    // Actuator arm
                    const ImVec2 pivot(ha.x + hw * 0.24f, hb.y - hh * 0.18f);
                    dl->AddCircleFilled(pivot, 3.2f, WithAlpha(acc, 0.85f));
                    dl->AddLine(pivot, ImVec2(ctr.x + rad * 0.35f, ctr.y + rad * 0.32f), Col(220, 228, 240, 0.85f), 2.0f);
                } else if (d.busType == "SATA") {
                    // 2.5" SATA SSD casing
                    const float sw = std::min(gb.x - ga.x, em * 4.8f);
                    const float sh = std::min(gb.y - ga.y, em * 5.6f);
                    const ImVec2 sa(ga.x + (gb.x - ga.x - sw) * 0.5f, ga.y + (gb.y - ga.y - sh) * 0.5f);
                    const ImVec2 sb(sa.x + sw, sa.y + sh);
                    GradRect(dl, sa, sb, 4.0f, Col(30, 38, 46), Col(16, 22, 28), 0.96f);
                    dl->AddRect(sa, sb, WithAlpha(acc, 0.70f), 4.0f, 0, 1.1f);
                    // Accent stripe + 4 corner screw dots + SATA connector bar at bottom
                    dl->AddRectFilled(ImVec2(sa.x + 5.0f, sa.y + sh * 0.36f), ImVec2(sb.x - 5.0f, sa.y + sh * 0.54f),
                                      WithAlpha(acc, 0.28f), 2.0f);
                    DrawCenteredText(dl, Glass::GetFonts().bold, em * 0.62f,
                                     ImVec2(sa.x, sa.y + sh * 0.34f), ImVec2(sb.x, sa.y + sh * 0.56f),
                                     Col(220, 255, 232, 0.95f), "SATA");
                    dl->AddRectFilled(ImVec2(sa.x + 8.0f, sb.y - 5.0f), ImVec2(sb.x - 8.0f, sb.y - 1.5f),
                                      Col(228, 188, 86, 0.82f), 1.0f);
                } else {
                    // Compact USB / External / SCSI module
                    const float uw = std::min(gb.x - ga.x, em * 4.6f);
                    const float uh = std::min(gb.y - ga.y, em * 3.4f);
                    const ImVec2 ua(ga.x + (gb.x - ga.x - uw) * 0.5f, ga.y + (gb.y - ga.y - uh) * 0.5f);
                    const ImVec2 ub(ua.x + uw, ua.y + uh);
                    GradRect(dl, ua, ub, 5.0f, Col(32, 26, 48), Col(18, 16, 30), 0.96f);
                    dl->AddRect(ua, ub, WithAlpha(acc, 0.70f), 5.0f, 0, 1.1f);
                    DrawCenteredText(dl, Glass::GetFonts().bold, em * 0.68f, ua, ub,
                                     Col(236, 224, 255, 0.94f), d.busType.c_str());
                }

                // Right text info area
                const float tx = gb.x + em * 0.70f;
                const float tw = cb.x - tx - em * 0.65f;

                // Top badge row: Media type badge + Capacity pill
                const char* badge = StorageMediaBadge(d);
                const float bW = em * 4.5f;
                const ImVec2 ba(tx, ca.y + em * 0.62f), bb(tx + bW, ca.y + em * 1.72f);
                dl->AddRectFilled(ba, bb, WithAlpha(acc, 0.22f), 3.0f);
                dl->AddRect(ba, bb, WithAlpha(acc, 0.62f), 3.0f);
                DrawCenteredText(dl, Glass::GetFonts().semibold, em * 0.62f, ba, bb, Col(240, 248, 255, 0.96f), badge);

                const std::string capStr = FormatStorageCapacity(d.sizeBytes);
                DrawTextFit(dl, Glass::GetFonts().bold, em * 0.86f, ImVec2(bb.x + em * 0.48f, ca.y + em * 0.66f),
                            tw - bW - em * 0.48f, Col(242, 248, 255, 0.98f), capStr.c_str());

                // Model name
                DrawTextFit(dl, Glass::GetFonts().semibold, em * 0.80f, ImVec2(tx, ca.y + em * 2.25f),
                            tw, Col(236, 242, 252, 0.96f), d.model.c_str());

                // Interface / Link line
                char linkLine[96];
                if (d.hasPcieLink && d.pcieCurGen > 0 && d.pcieCurWidth > 0) {
                    std::snprintf(linkLine, sizeof(linkLine), "PCIe Gen %d x%d  \xC2\xB7  %.2f GB/s",
                                  d.pcieCurGen, d.pcieCurWidth, d.pcieBwGBs);
                } else {
                    std::snprintf(linkLine, sizeof(linkLine), "%s Interface  \xC2\xB7  %s",
                                  d.busType.c_str(), d.isSsd ? "Solid State" : "Rotational");
                }
                DrawTextFit(dl, nullptr, em * 0.70f, ImVec2(tx, ca.y + em * 3.55f),
                            tw, WithAlpha(acc, 0.92f), linkLine);

                // Firmware + TRIM line
                char fwLine[96];
                std::snprintf(fwLine, sizeof(fwLine), "FW %s  \xC2\xB7  TRIM %s",
                              d.firmware.empty() ? "-" : d.firmware.c_str(),
                              d.trimSupported ? "On" : "Off");
                DrawTextFit(dl, nullptr, em * 0.66f, ImVec2(tx, ca.y + em * 4.75f),
                            tw, Col(175, 190, 212, 0.80f), fwLine);

                // Clickable PCIe BDF pill (jumps to PCIe tab)
                bool bdfHov = false;
                if (d.hasPcieLink) {
                    char bdfTxt[32];
                    std::snprintf(bdfTxt, sizeof(bdfTxt), "PCIe %02X:%02X.%X  \xE2\x86\x92", d.pcieBus, d.pcieDevice, d.pcieFunction);
                    const ImVec2 pa(tx, cb.y - em * 2.05f), pb(std::min(cb.x - em * 0.65f, tx + em * 8.6f), cb.y - em * 0.72f);
                    char bid[32];
                    std::snprintf(bid, sizeof(bid), "##drv_pcie_%d", i);
                    ImGui::SetNextItemAllowOverlap();
                    bdfHov = HitZone(bid, pa, pb);
                    if (bdfHov && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                        tabRef = 1;
                    }
                    dl->AddRectFilled(pa, pb, WithAlpha(Glass::kTeal, bdfHov ? 0.34f : 0.16f), 4.0f);
                    dl->AddRect(pa, pb, bdfHov ? IM_COL32_WHITE : WithAlpha(Glass::kTeal, 0.62f), 4.0f);
                    DrawCenteredText(dl, Glass::GetFonts().semibold, em * 0.64f, pa, pb,
                                     Col(215, 248, 255, 0.96f), bdfTxt);
                }

                char cid[32];
                std::snprintf(cid, sizeof(cid), "##drv_card_%d", i);
                const bool cardHov = HitZone(cid, ca, cb);
                dl->AddRect(ca, cb, (cardHov || bdfHov) ? IM_COL32_WHITE : WithAlpha(acc, 0.45f), 6.0f, 0,
                            (cardHov || bdfHov) ? 1.5f : 1.0f);

                if (bdfHov && Glass::TipBegin()) {
                    ImGui::Text("Jump to PCIe Fabric & Devices (BDF %02X:%02X.%X)", d.pcieBus, d.pcieDevice, d.pcieFunction);
                    if (d.pcieCurGen > 0 && d.pcieCurWidth > 0) {
                        Glass::Secondary("Active Link: Gen %d x%d (Max Gen %d x%d)  \xC2\xB7  %.2f GB/s",
                                         d.pcieCurGen, d.pcieCurWidth, d.pcieMaxGen, d.pcieMaxWidth, d.pcieBwGBs);
                    } else {
                        Glass::Secondary("On-Die %s Controller (Internal Fabric)", d.busType.c_str());
                    }
                    Glass::TipEnd();
                } else if (cardHov && Glass::TipBegin()) {
                    ImGui::Text("%s", d.model.c_str());
                    if (d.driveIndex >= 0) Glass::Secondary("Device: PhysicalDrive%d  \xC2\xB7  Bus: %s", d.driveIndex, d.busType.c_str());
                    if (!d.vendor.empty()) Glass::Secondary("Vendor: %s", d.vendor.c_str());
                    ImGui::Text("Capacity: %s (%.2f TiB)", capStr.c_str(), static_cast<double>(d.sizeBytes) / (1024.0 * 1024.0 * 1024.0 * 1024.0));
                    ImGui::Text("Media: %s  \xC2\xB7  TRIM: %s",
                                d.isSsd ? "Solid State (No Seek Penalty)" : "Rotational HDD (Seek Penalty)",
                                d.trimSupported ? "Enabled" : "Not Reported");
                    if (!d.firmware.empty()) ImGui::Text("Firmware: %s", d.firmware.c_str());
                    if (!d.serial.empty()) Glass::Secondary("Serial: %s", d.serial.c_str());
                    if (d.hasPcieLink) {
                        if (d.pcieCurGen > 0 && d.pcieCurWidth > 0) {
                            ImGui::Text("PCIe Link: BDF %02X:%02X.%X  \xC2\xB7  Gen %d x%d (Max Gen %d x%d)  \xC2\xB7  %.2f GB/s",
                                        d.pcieBus, d.pcieDevice, d.pcieFunction,
                                        d.pcieCurGen, d.pcieCurWidth, d.pcieMaxGen, d.pcieMaxWidth, d.pcieBwGBs);
                        } else {
                            ImGui::Text("Controller: BDF %02X:%02X.%X (On-Die %s Fabric)",
                                        d.pcieBus, d.pcieDevice, d.pcieFunction, d.busType.c_str());
                        }
                    }
                    Glass::TipEnd();
                }
            }
        }

        ImGui::SetCursorScreenPos(ImVec2(secA.x, secB.y));
        ImGui::Dummy(ImVec2(width, em * 0.75f));
    }

    // 3. Detailed Storage Drives Table
    {
        const ImVec2 tblA = ImGui::GetCursorScreenPos();
        const float tblH = std::clamp((static_cast<float>(std::max(3, stor.totalDrives)) + 2.2f) * em * 1.55f + em * 2.4f,
                                      em * 10.5f, em * 22.0f);
        const ImVec2 tblB(tblA.x + width, tblA.y + tblH);
        DrawGlassCardFrame(dl, tblA, tblB, Glass::kBlue, "DETAILED STORAGE DRIVES", "SetupDi + IOCTL");

        ImGui::SetCursorScreenPos(ImVec2(tblA.x + em * 0.75f, tblA.y + em * 2.2f));
        ImGui::BeginChild("##stor_tbl_wrap", ImVec2(width - em * 1.5f, tblH - em * 2.7f),
                          ImGuiChildFlags_None, ImGuiWindowFlags_NoBackground);
        if (stor.drives.empty()) {
            Glass::Secondary("No storage drives enumerated on this system.");
        } else if (ImGui::BeginTable("##stor_drv_tbl", 9,
                                     ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingStretchProp)) {
            ImGui::TableSetupScrollFreeze(0, 1);
            ImGui::TableSetupColumn("#",          ImGuiTableColumnFlags_WidthFixed, em * 2.2f);
            ImGui::TableSetupColumn("Drive Model",ImGuiTableColumnFlags_WidthStretch, 2.3f);
            ImGui::TableSetupColumn("Media",      ImGuiTableColumnFlags_WidthFixed, em * 5.2f);
            ImGui::TableSetupColumn("Interface",  ImGuiTableColumnFlags_WidthFixed, em * 4.5f);
            ImGui::TableSetupColumn("Capacity",   ImGuiTableColumnFlags_WidthFixed, em * 5.2f);
            ImGui::TableSetupColumn("Link / BW",  ImGuiTableColumnFlags_WidthFixed, em * 10.5f);
            ImGui::TableSetupColumn("PCIe BDF",   ImGuiTableColumnFlags_WidthFixed, em * 4.8f);
            ImGui::TableSetupColumn("Firmware",   ImGuiTableColumnFlags_WidthFixed, em * 5.6f);
            ImGui::TableSetupColumn("TRIM",       ImGuiTableColumnFlags_WidthFixed, em * 3.4f);
            ImGui::TableHeadersRow();

            for (const auto& d : stor.drives) {
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                if (d.driveIndex >= 0) ImGui::Text("%d", d.driveIndex);
                else ImGui::TextDisabled("-");

                ImGui::TableNextColumn();
                ImGui::TextUnformatted(d.model.c_str());

                ImGui::TableNextColumn();
                if (d.isNvme) ImGui::TextColored(ImVec4(0.35f, 0.88f, 0.96f, 1.0f), "NVMe SSD");
                else if (!d.isSsd) ImGui::TextColored(ImVec4(1.0f, 0.70f, 0.30f, 1.0f), "HDD");
                else if (d.busType == "SATA") ImGui::TextColored(ImVec4(0.35f, 0.90f, 0.55f, 1.0f), "SATA SSD");
                else ImGui::TextColored(ImVec4(0.75f, 0.62f, 1.0f, 1.0f), "%s", d.busType.c_str());

                ImGui::TableNextColumn();
                ImGui::TextUnformatted(d.busType.c_str());

                ImGui::TableNextColumn();
                ImGui::TextUnformatted(FormatStorageCapacity(d.sizeBytes).c_str());

                ImGui::TableNextColumn();
                if (d.hasPcieLink && d.pcieCurGen > 0 && d.pcieCurWidth > 0) {
                    ImGui::Text("Gen %d x%d (%.1f GB/s)", d.pcieCurGen, d.pcieCurWidth, d.pcieBwGBs);
                } else {
                    ImGui::TextDisabled("-");
                }

                ImGui::TableNextColumn();
                if (d.hasPcieLink) ImGui::Text("%02X:%02X.%X", d.pcieBus, d.pcieDevice, d.pcieFunction);
                else ImGui::TextDisabled("-");

                ImGui::TableNextColumn();
                ImGui::TextUnformatted(d.firmware.empty() ? "-" : d.firmware.c_str());

                ImGui::TableNextColumn();
                if (d.trimSupported) ImGui::TextColored(ImVec4(0.32f, 0.88f, 0.50f, 1.0f), "Yes");
                else ImGui::TextDisabled("No");
            }
            ImGui::EndTable();
        }
        ImGui::EndChild();

        ImGui::SetCursorScreenPos(ImVec2(tblA.x, tblB.y));
        ImGui::Dummy(ImVec2(width, em * 0.5f));
    }
}

// ---------------------------------------------------------------------------
// GPU Interactive Die Diagram & Surrounding Hardware Layer Cards (Tab 2)
// ---------------------------------------------------------------------------
struct D3d12Feature {
    const char* name;
    bool active;
    const char* tip;
};

struct GpuViewTarget {
    std::string name;
    std::string vendor;
    GpuUnits units;
    uint64_t dedicatedVramMB = 0;
    uint64_t sharedSysMemMB = 0;
    float util = 0.0f;
    bool isIntegrated = false;
    bool umaVerified = false;
    bool isActive = true;
    std::string d3d12Summary;
};

GpuViewTarget ResolveGpuViewTarget(const SiliconViewContext& ctx,
                                   const std::vector<SystemGpuAdapterInfo>& gpus,
                                   int selectedIdx)
{
    GpuViewTarget t;
    if (!gpus.empty() && selectedIdx >= 0 && selectedIdx < static_cast<int>(gpus.size())) {
        const auto& g = gpus[static_cast<size_t>(selectedIdx)];
        t.name = g.name;
        t.vendor = g.vendor;
        t.units = g.isActive ? ctx.gpuUnits : g.units;
        t.dedicatedVramMB = g.dedicatedVramMB;
        t.sharedSysMemMB = g.sharedSysMemMB;
        t.util = g.isActive ? ctx.gpuUtil : 0.0f;
        t.isIntegrated = g.isIntegrated;
        t.umaVerified = g.umaVerified;
        t.isActive = g.isActive;
        t.d3d12Summary = g.isActive ? ctx.d3d12CapsSummary : std::string{};
        return t;
    }
    t.name = ctx.gpuName;
    t.vendor = ctx.gpuVendor;
    t.units = ctx.gpuUnits;
    t.dedicatedVramMB = ctx.gpuVramMB;
    t.util = ctx.gpuUtil;
    t.isIntegrated = HasCI(ctx.gpuUnits.memType, "Unified") || HasCI(ctx.gpuUnits.memType, "DDR");
    t.isActive = true;
    t.d3d12Summary = ctx.d3d12CapsSummary;
    return t;
}

std::vector<D3d12Feature> ParseD3d12Features(const GpuViewTarget& gpu)
{
    const std::string& sum = gpu.d3d12Summary;
    const bool hasSummary = !sum.empty();
    const GpuUnits& u = gpu.units;
    const bool dxrBase = u.rtPerUnit > 0 || HasCI(u.archName, "RDNA 2") || HasCI(u.archName, "RDNA 3") || HasCI(u.archName, "RDNA 4")
                      || HasCI(u.archName, "Xe2") || HasCI(u.archName, "Alchemist");
    const bool meshBase = dxrBase;
    const bool wgBase = HasCI(u.archName, "Blackwell") || HasCI(u.archName, "Ada") || HasCI(u.archName, "Ampere")
                     || HasCI(u.archName, "RDNA 3") || HasCI(u.archName, "RDNA 4") || HasCI(u.archName, "Xe2");
    return {
        { "DXR",             hasSummary ? (HasCI(sum, "DXR") || HasCI(sum, "Ray")) : dxrBase,
          "DirectX Raytracing (Tier 1.1 inline + trace-ray acceleration)." },
        { "Mesh Shaders",    hasSummary ? HasCI(sum, "Mesh") : meshBase,
          "D3D12 Mesh & Amplification Shaders replacing fixed-function IA." },
        { "Work Graphs",     hasSummary ? (HasCI(sum, "Work Graph") || HasCI(sum, "WorkGraph")) : wgBase,
          "Shader Model 6.8 GPU-driven producer/consumer Work Graphs." },
        { "VRS",             hasSummary ? (HasCI(sum, "VRS") || HasCI(sum, "Variable")) : meshBase,
          "Variable Rate Shading Tier 1/2." },
        { "Sampler Feedback",hasSummary ? HasCI(sum, "Sampler") : meshBase,
          "Hardware texture streaming & mip-level residency feedback." },
    };
}

void DrawGpuDieAndLayers(const SiliconViewContext& ctx, const GpuViewTarget& gpu, float width)
{
    const float em = Glass::Em();
    const bool rm = Glass::ReducedMotion();
    const GpuUnits& u = gpu.units;
    const ImU32 acc = gpu.isIntegrated ? Mix32(VendorAccent(gpu.vendor), Glass::kTeal, 0.35f) : VendorAccent(gpu.vendor);
    const int units = std::max(1, u.units);
    const int groups = std::clamp(u.groups, 1, units);
    const float util = Clamp01(gpu.util);
    const bool unifiedMem = gpu.isIntegrated || HasCI(u.memType, "Unified") || HasCI(u.memType, "DDR");

    const int totalAlus = units * u.coresPerUnit;
    const int totalTensor = units * u.tensorPerUnit;
    const int totalRt = units * u.rtPerUnit;
    const uint32_t totalL1KB = static_cast<uint32_t>(units * std::max(0, u.l1PerUnitKB));

    // Layout geometry for GPU Package Substrate
    const float pad = em * 1.15f;
    const float memColW = std::clamp(width * 0.11f, em * 5.2f, em * 7.6f);
    const float topBarH = em * 3.1f;

    const int gcols = std::max(1, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(groups) * 1.65))));
    const int grows = (groups + gcols - 1) / gcols;
    const int unitsPerGrpMax = (units + groups - 1) / groups;
    const int urows = std::max(1, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(unitsPerGrpMax) * 0.65))));
    const float coreAreaH = std::clamp(grows * (urows * em * 2.15f + em * 2.6f), em * 16.0f, em * 30.0f);
    const float diePkgH = topBarH + coreAreaH + pad * 2.3f;

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const ImVec2 pkgA = origin;
    const ImVec2 pkgB(origin.x + width, origin.y + diePkgH);
    DrawPackageSubstrate(dl, pkgA, pkgB, acc, ctx.time, 777u, false, rm);

    // PCIe / SoC Interconnect Edge Fingers along bottom edge
    if (!unifiedMem) {
        const float fw = std::min(width * 0.55f, em * 28.0f);
        const float fx0 = origin.x + (width - fw) * 0.5f;
        const int pins = static_cast<int>(fw / 8.0f);
        for (int p = 0; p < pins; ++p) {
            if (p == pins / 4) continue;   // PCIe key notch
            const float px = fx0 + p * 8.0f;
            dl->AddRectFilled(ImVec2(px, pkgB.y - 7.0f), ImVec2(px + 4.5f, pkgB.y + 2.0f), Col(232, 188, 80, 0.92f), 1.0f);
        }
    }

    // Inner die bounds
    const ImVec2 dieA(pkgA.x + pad + memColW + em * 0.6f, pkgA.y + pad);
    const ImVec2 dieB(pkgB.x - pad - memColW - em * 0.6f, pkgB.y - pad);
    DrawSiliconDieSlab(dl, dieA, dieB, 8.0f, WithAlpha(acc, 0.55f), ctx.time, 99u, rm);

    // Left & Right Memory Controllers + PHY
    const double vramGB = gpu.dedicatedVramMB >= 1024 ? std::ceil(gpu.dedicatedVramMB / 1024.0 - 0.25) : 0.0;
    const double sharedGB = gpu.sharedSysMemMB > 0 ? (static_cast<double>(gpu.sharedSysMemMB) / 1024.0) : 0.0;
    const char* memLabel = (u.memType && *u.memType) ? u.memType : (unifiedMem ? "Unified RAM" : "VRAM");
    char busDesc[48];
    if (u.memBusBits > 0) std::snprintf(busDesc, sizeof(busDesc), "%d-bit %s", u.memBusBits, memLabel);
    else std::snprintf(busDesc, sizeof(busDesc), "%s", memLabel);

    // Correlate visual memory controller count & per-controller bus width with u.memBusBits
    const int totalMc = (u.memBusBits >= 64) ? std::clamp(u.memBusBits / 64, 2, 16) : 2;
    const int chansPerSide = std::clamp((totalMc + 1) / 2, 1, 8);
    const int actualMcCount = chansPerSide * 2;
    const int bitsPerMc = (u.memBusBits > 0) ? std::max(16, u.memBusBits / actualMcCount) : 64;
    char mcBusTxt[32];
    std::snprintf(mcBusTxt, sizeof(mcBusTxt), "%d-bit %s", bitsPerMc, memLabel);

    for (int side = 0; side < 2; ++side) {
        const ImVec2 ma(side == 0 ? (pkgA.x + pad) : (dieB.x + em * 0.6f), dieA.y);
        const ImVec2 mb(side == 0 ? (dieA.x - em * 0.6f) : (pkgB.x - pad), dieB.y);
        const int chans = chansPerSide;
        const float chGap = em * 0.40f;
        const float chH = ((mb.y - ma.y) - chGap * (chans - 1)) / chans;
        for (int c = 0; c < chans; ++c) {
            const ImVec2 ca(ma.x, ma.y + c * (chH + chGap));
            const ImVec2 cb(mb.x, ca.y + chH);
            GradRect(dl, ca, cb, 5.0f, Col(26, 38, 56), Col(14, 20, 34), 0.95f);
            dl->AddRect(ca, cb, WithAlpha(Glass::kTeal, 0.55f), 5.0f);
            const float cy = (ca.y + cb.y) * 0.5f;
            DrawAnimatedLink(dl, ImVec2(side == 0 ? cb.x : ca.x, cy),
                             ImVec2(side == 0 ? dieA.x : dieB.x, cy),
                             Glass::kTeal, 0.25f + 0.75f * util, ctx.time, c + side * chans, rm);
            char mcTxt[24];
            std::snprintf(mcTxt, sizeof(mcTxt), "MC %d", side * chans + c);
            DrawCenteredText(dl, Glass::GetFonts().semibold, em * 0.70f, ca, ImVec2(cb.x, cy),
                             Col(180, 235, 255, 0.92f), mcTxt);
            DrawCenteredText(dl, nullptr, em * 0.62f, ImVec2(ca.x, cy), cb,
                             Col(220, 230, 245, 0.78f), mcBusTxt);
        }
        char mid[24];
        std::snprintf(mid, sizeof(mid), "##gpu_mem_%d", side);
        if (HitZone(mid, ma, mb) && Glass::TipBegin()) {
            ImGui::Text("Memory Controllers & PHY (%s)", busDesc);
            if (unifiedMem) {
                ImGui::Text("UMA Shared System RAM: %.1f GB  (Carved-out: %llu MB)",
                            sharedGB, static_cast<unsigned long long>(gpu.dedicatedVramMB));
            } else if (vramGB > 0) {
                ImGui::Text("Dedicated VRAM: %.0f GB  (%s)", vramGB, busDesc);
            } else {
                ImGui::Text("Video Memory: %llu MB (%s)", static_cast<unsigned long long>(gpu.dedicatedVramMB), busDesc);
            }
            if (u.l2CacheMB > 0) ImGui::Text("L2 / Infinity Cache: %d MB", u.l2CacheMB);
            Glass::Secondary("Feeds the L2 / Infinity Cache crossbar across distributed memory channels.");
            Glass::TipEnd();
        }
    }

    // Top inside Silicon Die: Command Processor + L2 / Infinity Cache Crossbar
    const ImVec2 l2A(dieA.x + em * 0.6f, dieA.y + em * 0.5f);
    const ImVec2 l2B(dieB.x - em * 0.6f, l2A.y + topBarH - em * 0.4f);
    GradRect(dl, l2A, l2B, 5.0f, Mix32(Col(26, 32, 48), acc, 0.24f), Col(14, 18, 28), 0.96f);
    const bool l2Hov = HitZone("##gpu_l2_bar", l2A, l2B);
    dl->AddRect(l2A, l2B, l2Hov ? IM_COL32_WHITE : WithAlpha(acc, 0.65f), 5.0f);
    {
        char l2Txt[128];
        const char* cacheKind = (HasCI(u.archName, "RDNA 2") || HasCI(u.archName, "RDNA 3") || HasCI(u.archName, "RDNA 4"))
                              ? "Infinity Cache / L2 Crossbar" : "L2 Cache Crossbar & Command Processor";
        if (u.l2CacheMB > 0 && u.l1PerUnitKB > 0)
            std::snprintf(l2Txt, sizeof(l2Txt), "%d MB %s  \xC2\xB7  %d KB L1/unit", u.l2CacheMB, cacheKind, u.l1PerUnitKB);
        else if (u.l2CacheMB > 0)
            std::snprintf(l2Txt, sizeof(l2Txt), "%d MB %s", u.l2CacheMB, cacheKind);
        else
            std::snprintf(l2Txt, sizeof(l2Txt), "%s", cacheKind);
        DrawCenteredText(dl, Glass::GetFonts().semibold, em * 0.82f, l2A, l2B, Col(238, 244, 255, 0.95f), l2Txt);
    }
    if (l2Hov && Glass::TipBegin()) {
        ImGui::Text("L2 / Last-Level Cache & Scheduler");
        if (u.l2CacheMB > 0) ImGui::Text("L2 / Infinity Cache: %d MB", u.l2CacheMB);
        if (u.l1PerUnitKB > 0)
            ImGui::Text("L1 / Shared Memory: %d KB / unit (%s chip total)", u.l1PerUnitKB, FormatSizeKB(totalL1KB).c_str());
        Glass::Secondary("Coherent crossbar connecting all %d %s (%d %s, %d FP32 ALUs) to %s.",
                         groups, u.groupName, units, u.unitName, totalAlus, busDesc);
        Glass::TipEnd();
    }

    // Center Compute Array: GPCs / Shader Engines / Render Slices -> SMs / CUs / Xe-Cores
    const ImVec2 arrA(dieA.x + em * 0.6f, l2B.y + em * 0.55f);
    const ImVec2 arrB(dieB.x - em * 0.6f, dieB.y - em * 0.55f);
    const float gGap = em * 0.55f;
    const float gw = (arrB.x - arrA.x - gGap * (gcols - 1)) / gcols;
    const float gh = (arrB.y - arrA.y - gGap * (grows - 1)) / grows;

    const char* unitPrefix = (std::strcmp(u.unitName, "SMs") == 0) ? "SM"
                           : (std::strcmp(u.unitName, "CUs") == 0) ? "CU"
                           : (std::strcmp(u.unitName, "Xe-cores") == 0) ? "Xe" : "U";
    const char* grpSingular = (std::strcmp(u.groupName, "GPCs") == 0) ? "GPC"
                            : (std::strcmp(u.groupName, "Shader Engines") == 0) ? "SE"
                            : (std::strcmp(u.groupName, "Render Slices") == 0) ? "Slice" : "Cluster";

    int unitIdx = 0;
    for (int g = 0; g < groups; ++g) {
        const int gx = g % gcols, gy = g / gcols;
        const ImVec2 ga(arrA.x + gx * (gw + gGap), arrA.y + gy * (gh + gGap));
        const ImVec2 gb(ga.x + gw, ga.y + gh);
        dl->AddRectFilled(ga, gb, Col(10, 13, 22, 0.52f), 5.0f);

        const float hdrH = em * 1.15f;
        char ghdr[48];
        const int nInGrp = units / groups + (g < (units % groups) ? 1 : 0);
        std::snprintf(ghdr, sizeof(ghdr), "%s %d (%d)", grpSingular, g, nInGrp);
        DrawTextFit(dl, Glass::GetFonts().semibold, em * 0.74f, ImVec2(ga.x + 5.0f, ga.y + 3.0f),
                    gw - 10.0f, Col(220, 232, 248, 0.88f), ghdr);

        char gid[24];
        std::snprintf(gid, sizeof(gid), "##gpu_grp_%d", g);
        const bool gHov = HitZone(gid, ga, ImVec2(gb.x, ga.y + hdrH));
        dl->AddRect(ga, gb, gHov ? IM_COL32_WHITE : WithAlpha(acc, 0.35f), 5.0f);
        if (gHov && Glass::TipBegin()) {
            ImGui::Text("%s %d  (%s)", grpSingular, g, u.archName);
            ImGui::Text("%d %s (of %d total)  \xC2\xB7  %d FP32 ALUs (%d total)",
                        nInGrp, u.unitName, units, nInGrp * u.coresPerUnit, totalAlus);
            if (u.tensorPerUnit > 0)
                ImGui::Text("Tensor/AI/XMX: %d/unit (%d in %s, %d chip total)",
                            u.tensorPerUnit, nInGrp * u.tensorPerUnit, grpSingular, totalTensor);
            if (u.rtPerUnit > 0)
                ImGui::Text("RT Cores: %d/unit (%d in %s, %d chip total)",
                            u.rtPerUnit, nInGrp * u.rtPerUnit, grpSingular, totalRt);
            if (u.l1PerUnitKB > 0)
                ImGui::Text("L1 / Shared: %d KB/unit (%s in %s)",
                            u.l1PerUnitKB, FormatSizeKB(static_cast<uint32_t>(nInGrp * u.l1PerUnitKB)).c_str(), grpSingular);
            Glass::TipEnd();
        }

        const ImVec2 ua(ga.x + 4.0f, ga.y + hdrH + 2.0f);
        const ImVec2 ub(gb.x - 4.0f, gb.y - 4.0f);
        const float uwTotal = std::max(1.0f, ub.x - ua.x);
        const float uhTotal = std::max(1.0f, ub.y - ua.y);
        const int ucols = std::max(1, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(nInGrp) * uwTotal / uhTotal))));
        const int ur = (nInGrp + ucols - 1) / ucols;
        const float ugap = std::clamp(uwTotal * 0.02f, 1.5f, 3.5f);
        const float cw = (uwTotal - ugap * (ucols - 1)) / ucols;
        const float ch = (uhTotal - ugap * (ur - 1)) / ur;

        for (int k = 0; k < nInGrp; ++k, ++unitIdx) {
            const ImVec2 ca(ua.x + (k % ucols) * (cw + ugap), ua.y + (k / ucols) * (ch + ugap));
            const ImVec2 cb(ca.x + cw, ca.y + ch);

            const uint32_t h32 = Hash32(static_cast<uint32_t>(unitIdx) * 2654435761u + 17u);
            const float h = (h32 & 1023u) / 1023.0f;
            float act = rm ? (0.08f + 0.85f * util) : (0.06f + 0.05f * std::sin(ctx.time * 1.4f + h * 40.0f));
            if (!rm && h < util * 1.08f) {
                const float shimmer = 0.5f + 0.5f * std::sin(ctx.time * (2.5f + h * 3.0f) + h * 40.0f);
                const float wave = 0.5f + 0.5f * std::sin(ctx.time * 4.0f - (g * 1.7f + k * 0.45f));
                act = Clamp01(0.42f + 0.36f * shimmer + 0.25f * wave * util);
            }

            dl->AddRectFilled(ca, cb, Mix32(Col(38, 43, 56), acc, act * 0.65f), 2.0f);

            if (cw >= 24.0f && ch >= 16.0f) {
                char ulb[12];
                std::snprintf(ulb, sizeof(ulb), "%s%d", unitPrefix, unitIdx);
                DrawTextFit(dl, nullptr, std::clamp(ch * 0.36f, 8.0f, em * 0.66f),
                            ImVec2(ca.x + 2.0f, ca.y + 1.5f), cw - 4.0f, Col(235, 242, 255, 0.85f), ulb);
            }

            // Internal execution sub-bars: FP32/INT32, Tensor/AI/XMX, RT Core
            if (ch >= 8.0f && cw >= 6.0f) {
                const int subBars = 1 + (u.tensorPerUnit > 0 ? 1 : 0) + (u.rtPerUnit > 0 ? 1 : 0);
                const float barH = std::clamp(ch * 0.16f, 2.0f, 4.5f);
                const float totalBarH = subBars * barH + (subBars - 1) * 1.0f;
                float by = cb.y - 2.0f - totalBarH;
                if (by < ca.y + 2.0f) by = ca.y + 2.0f;

                dl->AddRectFilled(ImVec2(ca.x + 2.0f, by), ImVec2(cb.x - 2.0f, by + barH),
                                  Mix32(Col(55, 62, 78), acc, 0.30f + 0.70f * act), 1.0f);
                by += barH + 1.0f;
                if (u.tensorPerUnit > 0 && by + barH <= cb.y) {
                    dl->AddRectFilled(ImVec2(ca.x + 2.0f, by), ImVec2(cb.x - 2.0f, by + barH),
                                      WithAlpha(Glass::kPurple, 0.35f + 0.60f * act), 1.0f);
                    by += barH + 1.0f;
                }
                if (u.rtPerUnit > 0 && by + barH <= cb.y) {
                    dl->AddRectFilled(ImVec2(ca.x + 2.0f, by), ImVec2(cb.x - 2.0f, by + barH),
                                      WithAlpha(Glass::kTeal, 0.35f + 0.60f * act), 1.0f);
                }
            }

            char uid[24];
            std::snprintf(uid, sizeof(uid), "##gpu_u_%d", unitIdx);
            const bool uHov = HitZone(uid, ca, cb);
            if (uHov || act > 0.65f) {
                dl->AddRect(ca, cb, uHov ? IM_COL32_WHITE : WithAlpha(acc, 0.50f * act), 2.0f);
            }
            if (uHov && Glass::TipBegin()) {
                ImGui::Text("%s %d  (%s %d)  |  %d %s total", unitPrefix, unitIdx, grpSingular, g, units, u.unitName);
                ImGui::Text("FP32 ALUs: %d / unit (%d chip total)  \xC2\xB7  Est. Activity: %.0f%%",
                            u.coresPerUnit, totalAlus, act * 100.0f);
                if (u.tensorPerUnit > 0)
                    ImGui::Text("Tensor / AI / XMX: %d / unit (%d chip total)", u.tensorPerUnit, totalTensor);
                if (u.rtPerUnit > 0)
                    ImGui::Text("RT Cores / Ray Accel: %d / unit (%d chip total)", u.rtPerUnit, totalRt);
                if (u.l1PerUnitKB > 0)
                    ImGui::Text("L1 / Shared: %d KB / unit (%s chip total)", u.l1PerUnitKB, FormatSizeKB(totalL1KB).c_str());
                Glass::Secondary("L2 / Infinity Cache: %d MB  \xC2\xB7  Memory Bus: %s", u.l2CacheMB, busDesc);
                Glass::TipEnd();
            }
        }
    }

    ImGui::SetCursorScreenPos(ImVec2(origin.x, pkgB.y));
    ImGui::Dummy(ImVec2(width, em * 0.75f));

    // Hardware Layer Cards Grid below GPU Package Substrate (2x2 on wide, stacked on narrow)
    const bool twoCol = width >= em * 42.0f;
    const float gap = em * 0.75f;
    const float cardW = twoCol ? (width - gap) * 0.5f : width;

    // Row 1: Compute & Memory Subsystem  |  D3D12.2 Ultimate / Compute Layer
    {
        const ImVec2 rowStart = ImGui::GetCursorScreenPos();
        const float h1 = em * 10.6f;

        // Card 1: Compute & Memory Subsystem Breakdown
        const ImVec2 c1A = rowStart, c1B(c1A.x + cardW, c1A.y + h1);
        DrawGlassCardFrame(dl, c1A, c1B, acc, "COMPUTE & MEMORY SUBSYSTEM", busDesc);

        struct GpuSpec { const char* k; std::string v; ImU32 c; };
        char cuVal[48], aluVal[48], aiRtVal[64], cacheVal[64], memVal[64];
        std::snprintf(cuVal, sizeof(cuVal), "%d %s  (%d %s)", units, u.unitName, groups, u.groupName);
        std::snprintf(aluVal, sizeof(aluVal), "%d / unit  (%d chip total)", u.coresPerUnit, totalAlus);
        if (u.tensorPerUnit > 0 && u.rtPerUnit > 0)
            std::snprintf(aiRtVal, sizeof(aiRtVal), "%d Tensor (%d)  \xC2\xB7  %d RT (%d)",
                          u.tensorPerUnit, totalTensor, u.rtPerUnit, totalRt);
        else if (u.tensorPerUnit > 0)
            std::snprintf(aiRtVal, sizeof(aiRtVal), "%d Tensor / AI (%d total)", u.tensorPerUnit, totalTensor);
        else if (u.rtPerUnit > 0)
            std::snprintf(aiRtVal, sizeof(aiRtVal), "%d RT / unit (%d total)", u.rtPerUnit, totalRt);
        else
            std::snprintf(aiRtVal, sizeof(aiRtVal), "Shader-only (no fixed Tensor/RT)");

        std::snprintf(cacheVal, sizeof(cacheVal), "%d KB L1/unit  \xC2\xB7  %d MB L2/LLC", u.l1PerUnitKB, u.l2CacheMB);
        if (unifiedMem) {
            if (sharedGB > 0.0)
                std::snprintf(memVal, sizeof(memVal), "UMA %.1f GB Shared (+%llu MB)  \xC2\xB7  %s",
                              sharedGB, static_cast<unsigned long long>(gpu.dedicatedVramMB), busDesc);
            else
                std::snprintf(memVal, sizeof(memVal), "UMA System RAM  \xC2\xB7  %s", busDesc);
        } else if (vramGB > 0)
            std::snprintf(memVal, sizeof(memVal), "%.0f GB  \xC2\xB7  %s", vramGB, busDesc);
        else
            std::snprintf(memVal, sizeof(memVal), "%llu MB  \xC2\xB7  %s",
                          static_cast<unsigned long long>(gpu.dedicatedVramMB), busDesc);

        const GpuSpec specs[] = {
            { "Units",     cuVal,    acc },
            { "FP32 ALUs", aluVal,   Glass::kBlue },
            { "AI / RT",   aiRtVal,  Glass::kPurple },
            { "Caches",    cacheVal, Glass::kYellow },
            { unifiedMem ? "UMA Memory" : "VRAM Bus", memVal, Glass::kTeal },
        };
        float sy = c1A.y + em * 2.15f;
        const float rowH = (h1 - em * 2.55f) / 5.0f;
        for (int i = 0; i < 5; ++i) {
            const ImVec2 ra(c1A.x + em * 0.75f, sy), rb(c1B.x - em * 0.75f, sy + rowH - 2.5f);
            dl->AddRectFilled(ra, rb, Col(255, 255, 255, 0.04f), 4.0f);
            dl->AddRectFilled(ra, ImVec2(ra.x + 3.0f, rb.y), specs[i].c, 2.0f);
            dl->AddText(Glass::GetFonts().semibold, em * 0.74f, ImVec2(ra.x + em * 0.55f, ra.y + (rowH - em * 0.9f) * 0.35f),
                        Col(175, 188, 208, 0.85f), specs[i].k);
            DrawTextFit(dl, Glass::GetFonts().semibold, em * 0.76f, ImVec2(ra.x + em * 5.2f, ra.y + (rowH - em * 0.9f) * 0.35f),
                        (rb.x - ra.x) - em * 5.7f, Col(240, 245, 255, 0.96f), specs[i].v.c_str());
            sy += rowH;
        }

        // Card 2: D3D12.2 Ultimate / Compute Layer
        const ImVec2 c2A = twoCol ? ImVec2(rowStart.x + cardW + gap, rowStart.y) : ImVec2(rowStart.x, rowStart.y + h1 + gap);
        const ImVec2 c2B(c2A.x + cardW, c2A.y + h1);
        DrawGlassCardFrame(dl, c2A, c2B, Glass::kBlue, "D3D12.2 ULTIMATE / COMPUTE LAYER", u.archName);
        const auto feats = ParseD3d12Features(gpu);
        std::vector<IsaChip> chips;
        chips.reserve(feats.size());
        for (const auto& f : feats) chips.push_back({ f.name, "", f.active, f.tip });
        DrawIsaPillGrid(dl, ImVec2(c2A.x + em * 0.8f, c2A.y + em * 2.35f), cardW - em * 1.6f,
                        chips.data(), static_cast<int>(chips.size()), Glass::kBlue, "d3d12");
        if (!gpu.d3d12Summary.empty()) {
            DrawTextFit(dl, nullptr, em * 0.72f, ImVec2(c2A.x + em * 0.8f, c2B.y - em * 1.65f),
                        cardW - em * 1.6f, Col(185, 200, 222, 0.80f), gpu.d3d12Summary.c_str());
        } else if (!gpu.isActive) {
            DrawTextFit(dl, nullptr, em * 0.72f, ImVec2(c2A.x + em * 0.8f, c2B.y - em * 1.65f),
                        cardW - em * 1.6f, Col(165, 185, 205, 0.72f), "Secondary adapter (architecture capabilities shown)");
        }

        const float nextY = twoCol ? (rowStart.y + h1 + gap) : (c2B.y + gap);
        ImGui::SetCursorScreenPos(ImVec2(rowStart.x, nextY));
    }

    // Row 2: Media Engines (with engine block icons)  |  Display Engines (with display pipe icons)
    {
        const ImVec2 rowStart = ImGui::GetCursorScreenPos();
        const float h2 = em * 9.8f;

        // Card 3: Media Engines
        const ImVec2 c3A = rowStart, c3B(c3A.x + cardW, c3A.y + h2);
        const char* mediaName = (u.mediaEngine && *u.mediaEngine) ? u.mediaEngine : "Video Codec";
        DrawGlassCardFrame(dl, c3A, c3B, Glass::kOrange, "MEDIA ENGINES", mediaName);

        char mediaCounts[96];
        if (u.encodeEngines > 0 && u.decodeEngines > 0) {
            const char* encName = HasCI(mediaName, "NVENC") ? "NVENC"
                                : (HasCI(mediaName, "VCN") ? "VCN"
                                : (HasCI(mediaName, "QuickSync") ? "QuickSync" : "Encode"));
            const char* decName = HasCI(mediaName, "NVDEC") ? "NVDEC"
                                : (HasCI(mediaName, "VCN") ? "VCN"
                                : (HasCI(mediaName, "QuickSync") ? "QuickSync" : "Decode"));
            std::snprintf(mediaCounts, sizeof(mediaCounts), "%dx %s (Encode)  \xC2\xB7  %dx %s (Decode)",
                          u.encodeEngines, encName, u.decodeEngines, decName);
        } else if (u.encodeEngines > 0) {
            std::snprintf(mediaCounts, sizeof(mediaCounts), "%dx %s Hardware Engines", u.encodeEngines, mediaName);
        } else {
            std::snprintf(mediaCounts, sizeof(mediaCounts), "%s Hardware Encode & Decode", mediaName);
        }
        DrawTextFit(dl, Glass::GetFonts().semibold, em * 0.80f, ImVec2(c3A.x + em * 0.8f, c3A.y + em * 2.25f),
                    cardW - em * 1.6f, Col(242, 246, 255, 0.95f), mediaCounts);

        // Visual engine block icons (ENC blocks + DEC blocks)
        {
            const bool hasMediaCounts = (u.encodeEngines > 0 || u.decodeEngines > 0);
            const int nEnc = hasMediaCounts ? std::min(u.encodeEngines, 6) : 1;
            const int nDec = hasMediaCounts ? std::min(u.decodeEngines, 6) : 1;
            const int totalBlocks = nEnc + nDec;
            const float bx0 = c3A.x + em * 0.8f;
            const float by0 = c3A.y + em * 3.85f;
            const float blockGap = em * 0.4f;
            const float availBW = cardW - em * 1.6f;
            const float bw = std::min(em * 4.4f, (availBW - blockGap * (totalBlocks - 1)) / std::max(1, totalBlocks));
            const float bh = em * 2.45f;
            float bx = bx0;
            for (int i = 0; i < nEnc; ++i) {
                const ImVec2 ba(bx, by0), bb(bx + bw, by0 + bh);
                dl->AddRectFilled(ba, bb, WithAlpha(Glass::kOrange, 0.22f), 4.0f);
                dl->AddRect(ba, bb, WithAlpha(Glass::kOrange, 0.72f), 4.0f);
                char lb[16];
                std::snprintf(lb, sizeof(lb), u.encodeEngines > 0 ? "ENC %d" : "ENC", i);
                DrawCenteredText(dl, Glass::GetFonts().semibold, em * 0.68f, ba, bb, Col(255, 232, 195, 0.96f), lb);
                bx += bw + blockGap;
            }
            for (int i = 0; i < nDec; ++i) {
                const ImVec2 ba(bx, by0), bb(bx + bw, by0 + bh);
                dl->AddRectFilled(ba, bb, WithAlpha(Glass::kPurple, 0.22f), 4.0f);
                dl->AddRect(ba, bb, WithAlpha(Glass::kPurple, 0.72f), 4.0f);
                char lb[16];
                std::snprintf(lb, sizeof(lb), u.decodeEngines > 0 ? "DEC %d" : "DEC", i);
                DrawCenteredText(dl, Glass::GetFonts().semibold, em * 0.68f, ba, bb, Col(238, 210, 255, 0.96f), lb);
                bx += bw + blockGap;
            }
        }
        DrawTextFit(dl, nullptr, em * 0.72f, ImVec2(c3A.x + em * 0.8f, c3B.y - em * 1.85f),
                    cardW - em * 1.6f, Col(185, 198, 218, 0.82f), "AV1 / HEVC (H.265) / H.264 Fixed-Function Silicon");

        if (HitZone("##gpu_media_card", c3A, c3B) && Glass::TipBegin()) {
            ImGui::Text("Hardware Media Engines (%s)", mediaName);
            ImGui::Text("%s", mediaCounts);
            Glass::Secondary("Dedicated fixed-function video encode/decode engines operate independently of %s.", u.unitName);
            Glass::TipEnd();
        }

        // Card 4: Display Engines
        const ImVec2 c4A = twoCol ? ImVec2(rowStart.x + cardW + gap, rowStart.y) : ImVec2(rowStart.x, rowStart.y + h2 + gap);
        const ImVec2 c4B(c4A.x + cardW, c4A.y + h2);
        const char* dispBadge = (u.displayOutputs && *u.displayOutputs) ? u.displayOutputs : "HDR10 / scRGB";
        DrawGlassCardFrame(dl, c4A, c4B, Glass::kTeal, "DISPLAY ENGINES", dispBadge);

        char dispHeader[128];
        if (u.displayEngines > 0 && u.displayOutputs && *u.displayOutputs)
            std::snprintf(dispHeader, sizeof(dispHeader), "%dx Display Heads  \xC2\xB7  %s", u.displayEngines, u.displayOutputs);
        else if (u.displayEngines > 0)
            std::snprintf(dispHeader, sizeof(dispHeader), "%dx Concurrent Display Heads / Scanout Pipes", u.displayEngines);
        else
            std::snprintf(dispHeader, sizeof(dispHeader), "Multi-Head HDR10 / scRGB Display Scanout");

        DrawTextFit(dl, Glass::GetFonts().semibold, em * 0.80f, ImVec2(c4A.x + em * 0.8f, c4A.y + em * 2.25f),
                    cardW - em * 1.6f, Col(242, 246, 255, 0.95f), dispHeader);

        // Visual display pipe / monitor icons
        {
            const int nHeads = u.displayEngines > 0 ? std::min(u.displayEngines, 6) : 4;
            const float px0 = c4A.x + em * 0.8f;
            const float py0 = c4A.y + em * 3.85f;
            const float pipeGap = em * 0.45f;
            const float availPW = cardW - em * 1.6f;
            const float pw = std::min(em * 4.8f, (availPW - pipeGap * (nHeads - 1)) / std::max(1, nHeads));
            const float ph = em * 2.15f;
            for (int i = 0; i < nHeads; ++i) {
                const ImVec2 pa(px0 + i * (pw + pipeGap), py0), pb(pa.x + pw, py0 + ph);
                dl->AddRectFilled(pa, pb, WithAlpha(Glass::kTeal, 0.18f), 3.5f);
                dl->AddRect(pa, pb, WithAlpha(Glass::kTeal, 0.72f), 3.5f);
                // Tiny monitor stand neck + base
                const float mx = (pa.x + pb.x) * 0.5f;
                dl->AddLine(ImVec2(mx, pb.y), ImVec2(mx, pb.y + em * 0.28f), WithAlpha(Glass::kTeal, 0.65f), 1.4f);
                dl->AddLine(ImVec2(mx - em * 0.7f, pb.y + em * 0.28f), ImVec2(mx + em * 0.7f, pb.y + em * 0.28f),
                            WithAlpha(Glass::kTeal, 0.65f), 1.4f);
                char lb[16];
                std::snprintf(lb, sizeof(lb), "PIPE %d", i);
                DrawCenteredText(dl, Glass::GetFonts().semibold, em * 0.66f, pa, pb, Col(215, 245, 255, 0.95f), lb);
            }
        }

        const char* maxSpec = (u.maxDisplaySpec && *u.maxDisplaySpec)
                            ? u.maxDisplaySpec
                            : "10/12/16-bit HDR10 & scRGB  \xC2\xB7  VRR Adaptive Sync";
        DrawTextFit(dl, nullptr, em * 0.72f, ImVec2(c4A.x + em * 0.8f, c4B.y - em * 1.85f),
                    cardW - em * 1.6f, Col(185, 212, 228, 0.85f), maxSpec);

        if (HitZone("##gpu_disp_card", c4A, c4B) && Glass::TipBegin()) {
            ImGui::Text("Display Scanout Engines");
            ImGui::Text("%s", dispHeader);
            Glass::Secondary("Max Output: %s", maxSpec);
            Glass::TipEnd();
        }

        const float endY = twoCol ? (rowStart.y + h2 + gap) : (c4B.y + gap);
        ImGui::SetCursorScreenPos(ImVec2(rowStart.x, endY));
        ImGui::Dummy(ImVec2(width, em * 0.5f));
    }
}

// ---------------------------------------------------------------------------
// Header Identity Strip
// ---------------------------------------------------------------------------
void DrawIdentityHeader(const SiliconViewContext& ctx, int viewMode, const CpuExplorerModel& cpuModel,
                        const GpuViewTarget& gpuView)
{
    const float em = Glass::Em();
    if (viewMode == 0) {
        const CpuFeatures& cpu = ctx.cpu;
        const ImU32 acc = VendorAccent(cpuModel.vendorShort);
        ImGui::PushFont(Glass::GetFonts().bold);
        ImGui::TextUnformatted(cpu.brand.empty() ? "CPU Processor" : cpu.brand.c_str());
        ImGui::PopFont();
        ImGui::SameLine();
        Glass::Capsule(cpu.microarch.empty() ? "x86-64" : cpu.microarch.c_str(), acc, true);
        if (cpu.has3DVCache) {
            ImGui::SameLine();
            Glass::Capsule("3D V-Cache", Glass::kYellow);
        }
        if (cpu.hasBllc) {
            ImGui::SameLine();
            Glass::Capsule("bLLC", Glass::kTeal);
        }
        if (cpu.hasL4OrHigher) {
            ImGui::SameLine();
            Glass::Capsule("L4+", Glass::kBlue);
        }
        if (cpu.ai.hasNpu) {
            ImGui::SameLine();
            char npuCap[32];
            if (cpu.ai.npuTops > 0) std::snprintf(npuCap, sizeof(npuCap), "NPU %dT", cpu.ai.npuTops);
            else std::snprintf(npuCap, sizeof(npuCap), "NPU");
            Glass::Capsule(npuCap, Glass::kPurple);
        }

        char coreSpec[96];
        if (cpu.hybrid) {
            if (cpu.lpECoreCount > 0)
                std::snprintf(coreSpec, sizeof(coreSpec), "%dP + %dE + %dLP-E Cores (%zu Threads)",
                              cpu.pCoreCount, cpu.eCoreCount, cpu.lpECoreCount, cpu.logical.size());
            else
                std::snprintf(coreSpec, sizeof(coreSpec), "%dP + %dE Cores (%zu Threads)",
                              cpu.pCoreCount, cpu.eCoreCount, cpu.logical.size());
        } else {
            std::snprintf(coreSpec, sizeof(coreSpec), "%d Cores / %zu Threads", cpu.physicalCores, cpu.logical.size());
        }
        Glass::Secondary("%s  \xC2\xB7  %d NUMA / %d Grp  \xC2\xB7  L1 %s  \xC2\xB7  L2 %s  \xC2\xB7  L3 %s",
                         coreSpec, cpu.numaNodes, cpu.groupCount,
                         cpuModel.totalL1KB ? FormatSizeKB(cpuModel.totalL1KB).c_str() : "-",
                         cpuModel.totalL2KB ? FormatSizeKB(cpuModel.totalL2KB).c_str() : "-",
                         cpuModel.totalL3KB ? FormatSizeKB(cpuModel.totalL3KB).c_str() : "-");
    } else if (viewMode == 1) {
        const PcieTopologyInfo& pcie = GetPcieTopologyInfo();
        const ImU32 acc = VendorAccent(cpuModel.vendorShort);
        ImGui::PushFont(Glass::GetFonts().bold);
        ImGui::TextUnformatted("PCIe Root Complex & Bus Topology");
        ImGui::PopFont();
        ImGui::SameLine();
        if (pcie.highestGen > 0) {
            char genCap[24];
            std::snprintf(genCap, sizeof(genCap), "PCIe Gen %d", pcie.highestGen);
            Glass::Capsule(genCap, PcieLinkColor(pcie.highestGen, false, ctx.time, Glass::ReducedMotion()), true);
        } else {
            Glass::Capsule("PCIe Bus", acc, true);
        }
        int endpoints = 0, downgraded = 0;
        for (const auto& d : pcie.devices) {
            if (d.linkKind == PcieLinkKind::DiscretePcie && !d.sharedSlotFunction) ++endpoints;
            if (d.downgraded) ++downgraded;
        }
        if (downgraded > 0) {
            ImGui::SameLine();
            char dwCap[32];
            std::snprintf(dwCap, sizeof(dwCap), "%d Downgraded", downgraded);
            Glass::Capsule(dwCap, Glass::kOrange, true);
        }
        Glass::Secondary("%d PCIe Devices (%d Endpoints)  \xC2\xB7  %d Active Endpoint Lanes  \xC2\xB7  %.1f GB/s Aggregate Endpoint BW",
                         pcie.totalDevices, endpoints, pcie.activeLanes, pcie.totalEndpointBwGBs);
    } else if (viewMode == 2) {
        const StorageTopologyInfo& stor = GetStorageTopologyInfo();
        ImGui::PushFont(Glass::GetFonts().bold);
        ImGui::TextUnformatted("Physical Storage & NVMe Subsystem");
        ImGui::PopFont();
        ImGui::SameLine();
        Glass::Capsule(FormatStorageCapacity(stor.totalBytes).c_str(), Glass::kTeal, true);
        if (stor.nvmeCount > 0) {
            ImGui::SameLine();
            char nvCap[24];
            std::snprintf(nvCap, sizeof(nvCap), "%d NVMe", stor.nvmeCount);
            Glass::Capsule(nvCap, Glass::kBlue);
        }
        if (stor.sataCount > 0) {
            ImGui::SameLine();
            char saCap[24];
            std::snprintf(saCap, sizeof(saCap), "%d SATA SSD", stor.sataCount);
            Glass::Capsule(saCap, Glass::kGreen);
        }
        if (stor.hddCount > 0) {
            ImGui::SameLine();
            char hdCap[24];
            std::snprintf(hdCap, sizeof(hdCap), "%d HDD", stor.hddCount);
            Glass::Capsule(hdCap, Glass::kOrange);
        }
        Glass::Secondary("%d Physical Drive%s  \xC2\xB7  %d NVMe  \xC2\xB7  %d SATA SSD  \xC2\xB7  %d HDD  \xC2\xB7  %.1f GB/s Aggregate NVMe Link BW",
                         stor.totalDrives, stor.totalDrives == 1 ? "" : "s",
                         stor.nvmeCount, stor.sataCount, stor.hddCount, stor.totalNvmeBwGBs);
    } else {
        const GpuUnits& u = gpuView.units;
        const ImU32 acc = VendorAccent(gpuView.vendor);
        ImGui::PushFont(Glass::GetFonts().bold);
        ImGui::TextUnformatted(gpuView.name.empty() ? "GPU Adapter" : gpuView.name.c_str());
        ImGui::PopFont();
        if (u.archName && *u.archName) {
            ImGui::SameLine();
            Glass::Capsule(u.archName, acc, true);
        }
        if (gpuView.isIntegrated) {
            ImGui::SameLine();
            Glass::Capsule("Integrated GPU (UMA)", Glass::kTeal, true);
        }
        if (!gpuView.isActive) {
            ImGui::SameLine();
            Glass::Capsule("Secondary Adapter", Glass::kOrange);
        }
        const double vramGB = gpuView.dedicatedVramMB >= 1024 ? std::ceil(gpuView.dedicatedVramMB / 1024.0 - 0.25) : 0.0;
        const double sharedGB = gpuView.sharedSysMemMB > 0 ? (static_cast<double>(gpuView.sharedSysMemMB) / 1024.0) : 0.0;
        const int totalAlus = u.units * u.coresPerUnit;
        char busStr[48];
        if (u.memBusBits > 0) std::snprintf(busStr, sizeof(busStr), "%d-bit %s", u.memBusBits, (u.memType && *u.memType) ? u.memType : "VRAM");
        else std::snprintf(busStr, sizeof(busStr), "%s", (u.memType && *u.memType) ? u.memType : "VRAM");

        if (gpuView.isIntegrated && sharedGB > 0.0) {
            Glass::Secondary("%d %s (%d %s)  \xC2\xB7  %d FP32 ALUs (%d/unit)  \xC2\xB7  UMA %.1f GB Shared  \xC2\xB7  %s",
                             u.units, u.unitName, u.groups, u.groupName, totalAlus, u.coresPerUnit,
                             sharedGB, busStr);
        } else if (vramGB > 0) {
            Glass::Secondary("%d %s (%d %s)  \xC2\xB7  %d FP32 ALUs (%d/unit)  \xC2\xB7  %.0f GB %s  \xC2\xB7  %.0f%% Util",
                             u.units, u.unitName, u.groups, u.groupName, totalAlus, u.coresPerUnit,
                             vramGB, busStr, Clamp01(gpuView.util) * 100.0f);
        } else {
            Glass::Secondary("%d %s (%d %s)  \xC2\xB7  %d FP32 ALUs (%d/unit)  \xC2\xB7  %s  \xC2\xB7  %.0f%% Util",
                             u.units, u.unitName, u.groups, u.groupName, totalAlus, u.coresPerUnit,
                             busStr, Clamp01(gpuView.util) * 100.0f);
        }
    }
    ImGui::Dummy(ImVec2(0, em * 0.35f));
}

} // namespace

void DrawSiliconExplorer(const SiliconViewContext& ctx)
{
    static int s_tab = 0;   // 0 = CPU Die & Topology, 1 = PCIe Fabric & Devices, 2 = Storage / Drives, 3 = GPU Die & Architecture
    static int s_gpuIdx = 0;
    const float em = Glass::Em();
    const char* const kTabs[] = { "CPU Die & Topology", "PCIe Fabric & Devices", "Storage / Drives", "GPU Die & Architecture" };

    const auto& gpus = GetSystemGpuAdapters();
    if (s_gpuIdx < 0 || s_gpuIdx >= static_cast<int>(gpus.size())) s_gpuIdx = 0;

    int igpuIdx = -1;
    for (int i = 0; i < static_cast<int>(gpus.size()); ++i) {
        if (gpus[static_cast<size_t>(i)].isIntegrated) { igpuIdx = i; break; }
    }
    const SystemGpuAdapterInfo* igpuPtr = (igpuIdx >= 0) ? &gpus[static_cast<size_t>(igpuIdx)] : nullptr;

    Glass::Segmented("##silicon_explorer_tab", &s_tab, kTabs, 4, std::min(ImGui::GetContentRegionAvail().x, em * 54.0f));
    ImGui::Dummy(ImVec2(0, em * 0.35f));

    // Multi-GPU Switcher (shown on GPU tab whenever > 1 GPU adapter exists, e.g. dGPU + iGPU)
    if (s_tab == 3 && gpus.size() > 1) {
        std::vector<std::string> labels;
        std::vector<const char*> ptrs;
        labels.reserve(gpus.size());
        ptrs.reserve(gpus.size());
        for (const auto& g : gpus) {
            std::string lb = g.isIntegrated ? "[iGPU] " : "[dGPU] ";
            lb += g.name;
            if (g.isActive) lb += " (Active)";
            labels.push_back(std::move(lb));
        }
        for (const auto& lb : labels) ptrs.push_back(lb.c_str());
        Glass::Segmented("##silicon_gpu_picker", &s_gpuIdx, ptrs.data(), static_cast<int>(ptrs.size()),
                         std::min(ImGui::GetContentRegionAvail().x, em * 54.0f));
        ImGui::Dummy(ImVec2(0, em * 0.30f));
    }

    const CpuExplorerModel cpuModel = BuildCpuModel(ctx.cpu);
    const GpuViewTarget gpuView = ResolveGpuViewTarget(ctx, gpus, s_gpuIdx);
    DrawIdentityHeader(ctx, s_tab, cpuModel, gpuView);

    ImGui::BeginChild("##silicon_canvas", ImVec2(0, 0), ImGuiChildFlags_None, ImGuiWindowFlags_NoBackground);
    const float availW = std::max(em * 18.0f, ImGui::GetContentRegionAvail().x);
    if (s_tab == 0) {
        const PcieTopologyInfo& pcie = GetPcieTopologyInfo();
        const CpuDieResult dieRes = DrawCpuDie(ctx, cpuModel, pcie, igpuPtr, availW);
        if (dieRes.pcieClicked) s_tab = 1;
        if (dieRes.igpuClicked && igpuIdx >= 0) { s_gpuIdx = igpuIdx; s_tab = 3; }
        DrawSystemMemorySubsystem(ctx, cpuModel, availW, dieRes.memAnchor);
        DrawCpuHardwareLayers(ctx, cpuModel, availW);
    } else if (s_tab == 1) {
        DrawPcieExplorer(ctx, cpuModel, availW, s_tab);
    } else if (s_tab == 2) {
        DrawStorageExplorer(ctx, availW, s_tab);
    } else {
        DrawGpuDieAndLayers(ctx, gpuView, availW);
    }
    ImGui::EndChild();
}
