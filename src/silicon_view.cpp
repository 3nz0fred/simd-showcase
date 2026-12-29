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
// CPU Model & Topology Analysis
// ---------------------------------------------------------------------------
enum class CoreRole { Performance, Efficiency, LpEfficiency };

struct CpuCoreModel {
    int id = 0;
    int l3Group = 0;
    int procGroup = 0;
    int effClass = 0;
    CoreRole role = CoreRole::Performance;
    std::vector<int> threads;
    uint32_t l1iKB = 0, l1dKB = 0, l2KB = 0;
};

struct CpuClusterModel {
    int id = 0;
    int l3Group = 0;
    int procGroup = 0;
    CoreRole role = CoreRole::Performance;
    std::string label;
    std::vector<int> coreIndices;
    uint32_t l3KB = 0;
    uint16_t l3Ways = 0;
    uint16_t l3Line = 64;
    int l3Shared = 1;
};

struct CpuExplorerModel {
    std::vector<CpuCoreModel> cores;
    std::vector<CpuClusterModel> clusters;
    std::string vendorShort;
    std::string fabricName;
    bool isZenChiplet = false;
    bool isMesh = false;
    uint32_t totalL1KB = 0, totalL2KB = 0, totalL3KB = 0, totalL4KB = 0;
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

    for (const auto& l : cpu.logical) {
        if (l.core < 0 || l.core >= nCores) continue;
        auto& c = m.cores[static_cast<size_t>(l.core)];
        c.l3Group = l.l3Group;
        c.procGroup = l.group;
        c.effClass = l.efficiencyClass;
        c.threads.push_back(l.index);
    }

    // Distinct efficiency classes -> Performance / Efficiency / LP-Efficiency roles
    std::vector<int> classes;
    for (const auto& c : m.cores) {
        if (std::find(classes.begin(), classes.end(), c.effClass) == classes.end())
            classes.push_back(c.effClass);
    }
    std::sort(classes.begin(), classes.end());
    for (auto& c : m.cores) {
        if (classes.size() <= 1) {
            c.role = CoreRole::Performance;
        } else if (classes.size() == 2) {
            c.role = (c.effClass == classes[1]) ? CoreRole::Performance : CoreRole::Efficiency;
        } else {
            const int pClass = classes.back();
            const int eClass = classes[classes.size() - 2];
            if (c.effClass == pClass) c.role = CoreRole::Performance;
            else if (c.effClass == eClass) c.role = CoreRole::Efficiency;
            else c.role = CoreRole::LpEfficiency;
        }
    }

    // Cache summaries
    uint32_t pL1I = 0, pL1D = 0, pL2 = 0;
    uint32_t eL1I = 0, eL1D = 0, eL2 = 0;
    for (const auto& cd : cpu.caches) {
        const uint32_t tot = cd.sizeKB * static_cast<uint32_t>(std::max(1, cd.instanceCount));
        if (cd.level == 1) {
            m.totalL1KB += tot;
            if (cd.type == 1) { if (!pL1I || cd.sizeKB >= pL1I) pL1I = cd.sizeKB; if (!eL1I || cd.sizeKB <= eL1I) eL1I = cd.sizeKB; }
            if (cd.type == 2) { if (!pL1D || cd.sizeKB >= pL1D) pL1D = cd.sizeKB; if (!eL1D || cd.sizeKB <= eL1D) eL1D = cd.sizeKB; }
        } else if (cd.level == 2) {
            m.totalL2KB += tot;
            if (!pL2 || (cd.sharedByLogical <= 2 && cd.sizeKB > pL2)) pL2 = cd.sizeKB;
            if (!eL2 || cd.sharedByLogical > 2 || cd.sizeKB < eL2) eL2 = cd.sizeKB;
        } else if (cd.level == 3) {
            m.totalL3KB += tot;
            if (!m.l3Sample || cd.sizeKB > m.l3Sample->sizeKB) m.l3Sample = &cd;
        } else if (cd.level == 4) {
            m.totalL4KB += tot;
            if (!m.l4Sample) m.l4Sample = &cd;
        }
    }
    for (auto& c : m.cores) {
        const bool isP = (c.role == CoreRole::Performance);
        c.l1iKB = isP ? pL1I : (eL1I ? eL1I : pL1I);
        c.l1dKB = isP ? pL1D : (eL1D ? eL1D : pL1D);
        c.l2KB  = isP ? pL2  : (eL2  ? eL2  : pL2);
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

    // Build visual clusters
    if (cpu.hybrid) {
        // Group by (role, l3Group, procGroup) and split large E-core pools into 4-core L2 modules
        for (int rIdx = 0; rIdx < 3; ++rIdx) {
            const CoreRole wantRole = rIdx == 0 ? CoreRole::Performance : (rIdx == 1 ? CoreRole::Efficiency : CoreRole::LpEfficiency);
            std::vector<int> ids;
            for (int i = 0; i < nCores; ++i) {
                if (m.cores[static_cast<size_t>(i)].role == wantRole) ids.push_back(i);
            }
            if (ids.empty()) continue;
            if (wantRole == CoreRole::Efficiency && ids.size() > 4) {
                const int modCount = static_cast<int>((ids.size() + 3) / 4);
                for (int k = 0; k < modCount; ++k) {
                    CpuClusterModel cl;
                    cl.id = static_cast<int>(m.clusters.size());
                    cl.role = wantRole;
                    cl.procGroup = m.cores[static_cast<size_t>(ids[static_cast<size_t>(k * 4)])].procGroup;
                    cl.l3Group = m.cores[static_cast<size_t>(ids[static_cast<size_t>(k * 4)])].l3Group;
                    char lb[32];
                    std::snprintf(lb, sizeof(lb), "E-Core Cluster %d", k);
                    cl.label = lb;
                    for (size_t j = static_cast<size_t>(k * 4); j < std::min(ids.size(), static_cast<size_t>((k + 1) * 4)); ++j)
                        cl.coreIndices.push_back(ids[j]);
                    m.clusters.push_back(std::move(cl));
                }
            } else {
                CpuClusterModel cl;
                cl.id = static_cast<int>(m.clusters.size());
                cl.role = wantRole;
                cl.procGroup = m.cores[static_cast<size_t>(ids[0])].procGroup;
                cl.l3Group = m.cores[static_cast<size_t>(ids[0])].l3Group;
                cl.label = wantRole == CoreRole::Performance ? "P-Core Cluster"
                         : (wantRole == CoreRole::Efficiency ? "E-Core Cluster" : "LP-E SoC Island");
                cl.coreIndices = std::move(ids);
                m.clusters.push_back(std::move(cl));
            }
        }
    } else {
        const int maxL3 = std::max(1, cpu.l3Groups);
        for (int g = 0; g < maxL3; ++g) {
            CpuClusterModel cl;
            cl.id = g;
            cl.l3Group = g;
            cl.role = CoreRole::Performance;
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
            if (m.l3Sample) {
                cl.l3KB = m.l3Sample->sizeKB;
                cl.l3Ways = m.l3Sample->ways;
                cl.l3Line = m.l3Sample->lineBytes;
                cl.l3Shared = m.l3Sample->sharedByLogical;
            }
            m.clusters.push_back(std::move(cl));
        }
        if (m.clusters.empty()) {
            CpuClusterModel cl;
            cl.label = "Compute Die";
            for (int i = 0; i < nCores; ++i) cl.coreIndices.push_back(i);
            m.clusters.push_back(std::move(cl));
        }
    }

    return m;
}

ImU32 CoreRoleColor(CoreRole role, bool isAmdZen, int l3Group, ImU32 vendorAcc)
{
    if (role == CoreRole::Efficiency) return Glass::kOrange;
    if (role == CoreRole::LpEfficiency) return Mix32(Glass::kTeal, Glass::kGreen, 0.4f);
    if (isAmdZen) return Mix32(vendorAcc, Hsv(0.03f + 0.03f * (l3Group % 4), 0.78f, 1.0f), 0.35f);
    return Glass::kBlue;
}

const char* CoreRolePrefix(CoreRole role, bool hybrid)
{
    if (!hybrid) return "C";
    if (role == CoreRole::Performance) return "P";
    if (role == CoreRole::Efficiency) return "E";
    return "LP";
}

void DrawCoreTile(ImDrawList* dl, const CpuExplorerModel& model, const CpuCoreModel& core,
                  const CpuFeatures& cpu, const std::vector<float>& cpuLoad,
                  ImVec2 a, ImVec2 b, ImU32 vendorAcc, float time, bool reducedMotion)
{
    const float w = b.x - a.x, h = b.y - a.y;
    const float em = Glass::Em();
    const ImU32 roleCol = CoreRoleColor(core.role, model.isZenChiplet, core.l3Group, vendorAcc);

    // Average core load
    float avgLoad = 0.0f;
    for (int tidx : core.threads) {
        if (tidx >= 0 && tidx < static_cast<int>(cpuLoad.size())) avgLoad = std::max(avgLoad, Clamp01(cpuLoad[static_cast<size_t>(tidx)]));
    }

    // Tile background
    const ImU32 bgTop = Mix32(Col(26, 30, 42), roleCol, 0.08f + 0.14f * avgLoad);
    const ImU32 bgBot = Mix32(Col(14, 16, 24), roleCol, 0.04f + 0.08f * avgLoad);
    GradRect(dl, a, b, 4.0f, bgTop, bgBot, 0.96f);

    // Header label (e.g. C0 / P0 / E8)
    const bool showHeader = (h >= 24.0f && w >= 22.0f);
    const float headH = showHeader ? std::clamp(h * 0.25f, 10.0f, em * 0.95f) : 0.0f;
    if (showHeader) {
        char cid[16];
        std::snprintf(cid, sizeof(cid), "%s%d", CoreRolePrefix(core.role, cpu.hybrid), core.id);
        DrawTextFit(dl, Glass::GetFonts().semibold, std::clamp(headH * 0.78f, 8.5f, em * 0.76f),
                    ImVec2(a.x + 4.0f, a.y + 2.0f), w - 8.0f, Col(225, 232, 245, 0.85f), cid);
    }

    // Private L1I + L1D + L2 sub-strips at the bottom
    const bool showCacheStrips = (h >= 20.0f && w >= 18.0f);
    const float stripH = showCacheStrips ? std::clamp(h * 0.14f, 3.5f, 7.0f) : 0.0f;
    const float pad = std::clamp(w * 0.08f, 2.0f, 4.5f);
    if (showCacheStrips) {
        const float sy0 = b.y - pad - stripH;
        const float sy1 = b.y - pad;
        const float swTotal = w - pad * 2.0f;
        const float gap = 1.5f;
        const float sW = (swTotal - gap * 2.0f) / 3.0f;
        const ImU32 cL1I = Glass::kPurple;
        const ImU32 cL1D = Glass::kTeal;
        const ImU32 cL2  = Glass::kGreen;
        dl->AddRectFilled(ImVec2(a.x + pad, sy0), ImVec2(a.x + pad + sW, sy1), WithAlpha(cL1I, 0.75f), 1.0f);
        dl->AddRectFilled(ImVec2(a.x + pad + sW + gap, sy0), ImVec2(a.x + pad + sW * 2.0f + gap, sy1), WithAlpha(cL1D, 0.75f), 1.0f);
        dl->AddRectFilled(ImVec2(a.x + pad + (sW + gap) * 2.0f, sy0), ImVec2(a.x + pad + swTotal, sy1), WithAlpha(cL2, 0.80f), 1.0f);
    }

    // Live per-thread SMT activity bars
    const float barTop = a.y + headH + 2.0f;
    const float barBot = b.y - pad - (showCacheStrips ? (stripH + 3.0f) : 0.0f);
    if (barBot > barTop + 3.0f) {
        const int nThreads = std::max(1, static_cast<int>(core.threads.size()));
        const float bwTotal = w - pad * 2.0f;
        const float bgap = (nThreads > 1) ? std::clamp(bwTotal * 0.08f, 1.5f, 3.5f) : 0.0f;
        const float tw = (bwTotal - bgap * (nThreads - 1)) / nThreads;
        for (int t = 0; t < nThreads; ++t) {
            const int tidx = (t < static_cast<int>(core.threads.size())) ? core.threads[static_cast<size_t>(t)] : -1;
            const float load = (tidx >= 0 && tidx < static_cast<int>(cpuLoad.size())) ? Clamp01(cpuLoad[static_cast<size_t>(tidx)]) : 0.0f;
            const ImVec2 ta(a.x + pad + t * (tw + bgap), barTop);
            const ImVec2 tb(ta.x + tw, barBot);
            const bool idle = load < 0.02f;
            const ImU32 fill = idle ? Col(42, 46, 58, 0.90f) : Mix32(Col(54, 60, 74), roleCol, 0.25f + 0.75f * load);
            dl->AddRectFilled(ta, tb, fill, 2.0f);
            if (!idle) {
                const float fillH = (tb.y - ta.y) * std::max(0.15f, load);
                const ImVec2 fa(ta.x, tb.y - fillH);
                dl->AddRectFilled(fa, tb, WithAlpha(roleCol, 0.75f + 0.25f * load), 2.0f);
                if (load > 0.35f) dl->AddRect(ta, tb, WithAlpha(roleCol, 0.55f * load), 2.0f);
            } else {
                // Hatched when idle / parked
                DrawHatchedRect(dl, ta, tb, Col(140, 150, 175, 0.30f), 4.0f);
            }
        }
    }

    // Hover interaction + Glass tooltip
    char hid[32];
    std::snprintf(hid, sizeof(hid), "##core_%d", core.id);
    const bool hov = HitZone(hid, a, b);
    const ImU32 border = hov ? IM_COL32_WHITE : WithAlpha(roleCol, 0.35f + 0.45f * avgLoad);
    dl->AddRect(a, b, border, 4.0f, 0, hov ? 1.8f : 1.0f);

    if (hov && Glass::TipBegin()) {
        const char* roleName = !cpu.hybrid ? (model.isZenChiplet ? "Zen Core" : "Physical Core")
                             : (core.role == CoreRole::Performance ? "Performance Core (P-Core)"
                             : (core.role == CoreRole::Efficiency ? "Efficiency Core (E-Core)" : "Low-Power E-Core (LP-E)"));
        ImGui::Text("Core %d  |  %s", core.id, roleName);
        if (cpu.groupCount > 1)
            Glass::Secondary("L3 Domain %d  \xC2\xB7  Processor Group %d", core.l3Group, core.procGroup);
        else
            Glass::Secondary("L3 Domain %d  \xC2\xB7  Efficiency Class %d", core.l3Group, core.effClass);
        for (size_t t = 0; t < core.threads.size(); ++t) {
            const int tidx = core.threads[t];
            const float load = (tidx >= 0 && tidx < static_cast<int>(cpuLoad.size())) ? Clamp01(cpuLoad[static_cast<size_t>(tidx)]) : 0.0f;
            ImGui::Text("Thread %zu (CPU %d): %.1f%%%s", t, tidx, load * 100.0f, load < 0.02f ? " (idle/parked)" : "");
        }
        if (core.l1iKB || core.l1dKB || core.l2KB) {
            Glass::Secondary("Private: L1I %s  \xC2\xB7  L1D %s  \xC2\xB7  L2 %s",
                             core.l1iKB ? FormatSizeKB(core.l1iKB).c_str() : "-",
                             core.l1dKB ? FormatSizeKB(core.l1dKB).c_str() : "-",
                             core.l2KB  ? FormatSizeKB(core.l2KB).c_str()  : "-");
        }
        (void)time; (void)reducedMotion;
        Glass::TipEnd();
    }
}

void DrawL3Bar(ImDrawList* dl, const char* id, ImVec2 a, ImVec2 b, uint32_t sizeKB, uint16_t ways, uint16_t lineBytes,
               int sharedBy, bool has3DV, ImU32 accent, float time, bool reducedMotion)
{
    const float em = Glass::Em();
    const bool stacked = has3DV && sizeKB >= 98304u;
    const ImU32 barAccent = stacked ? Glass::kYellow : accent;
    GradRect(dl, a, b, 4.0f, Mix32(Col(28, 34, 48), barAccent, stacked ? 0.30f : 0.18f),
             Mix32(Col(14, 18, 28), barAccent, 0.10f), 0.96f);

    if (stacked) {
        const float pulse = reducedMotion ? 0.6f : (0.5f + 0.5f * std::sin(time * 2.4f));
        dl->AddRect(ImVec2(a.x - 1, a.y - 1), ImVec2(b.x + 1, b.y + 1), WithAlpha(Glass::kYellow, 0.35f + 0.35f * pulse), 4.5f, 0, 1.5f);
    }

    char label[96];
    if (sizeKB > 0) {
        std::snprintf(label, sizeof(label), "%s Shared L3%s", FormatSizeKB(sizeKB).c_str(), stacked ? "  [3D V-Cache]" : "");
    } else {
        std::snprintf(label, sizeof(label), "Shared L3 Cache");
    }
    DrawCenteredText(dl, Glass::GetFonts().semibold, std::clamp((b.y - a.y) * 0.62f, 9.0f, em * 0.78f),
                     a, b, stacked ? Col(255, 240, 175, 0.96f) : Col(220, 230, 248, 0.92f), label);

    const bool hov = HitZone(id, a, b);
    dl->AddRect(a, b, hov ? IM_COL32_WHITE : WithAlpha(barAccent, 0.55f), 4.0f, 0, hov ? 1.5f : 1.0f);
    if (hov && Glass::TipBegin()) {
        ImGui::Text("Shared L3 Cache%s", stacked ? " (3D V-Cache)" : "");
        if (sizeKB > 0) {
            ImGui::Text("Size: %s  |  Assoc: %s  |  Line: %u B",
                        FormatSizeKB(sizeKB).c_str(), FormatWays(ways).c_str(), static_cast<unsigned>(lineBytes));
            Glass::Secondary("Shared across %d logical thread%s in this domain.", sharedBy, sharedBy == 1 ? "" : "s");
        }
        if (stacked) Glass::Secondary("Stacked 3D V-Cache die (>= 96 MB per CCX/CCD) for low-latency working sets.");
        Glass::TipEnd();
    }
}

void DrawClusterBox(ImDrawList* dl, const CpuExplorerModel& model, const CpuClusterModel& cl,
                    const CpuFeatures& cpu, const std::vector<float>& cpuLoad,
                    ImVec2 a, ImVec2 b, ImU32 vendorAcc, float time, bool reducedMotion)
{
    const float em = Glass::Em();
    const ImU32 roleAcc = CoreRoleColor(cl.role, model.isZenChiplet, cl.l3Group, vendorAcc);
    const ImU32 frameCol = (cpu.groupCount > 1)
                         ? WithAlpha(Hsv(0.08f + 0.31f * cl.procGroup, 0.68f, 1.0f), 0.75f)
                         : WithAlpha(roleAcc, 0.45f);
    DrawSiliconDieSlab(dl, a, b, 6.0f, frameCol, time, static_cast<uint32_t>(cl.id + 11), reducedMotion);

    const float pad = 7.0f;
    const float headH = em * 1.1f;
    char hdr[64];
    if (cpu.groupCount > 1)
        std::snprintf(hdr, sizeof(hdr), "%s  (%zuC, Grp %d)", cl.label.c_str(), cl.coreIndices.size(), cl.procGroup);
    else
        std::snprintf(hdr, sizeof(hdr), "%s  (%zu core%s)", cl.label.c_str(), cl.coreIndices.size(), cl.coreIndices.size() == 1 ? "" : "s");
    DrawTextFit(dl, Glass::GetFonts().semibold, em * 0.78f, ImVec2(a.x + pad, a.y + 4.0f), (b.x - a.x) - pad * 2.0f,
                Col(235, 240, 250, 0.90f), hdr);

    const bool drawL3 = (cl.l3KB > 0) && model.isZenChiplet;
    const float l3H = drawL3 ? std::clamp((b.y - a.y) * 0.16f, em * 1.1f, em * 1.45f) : 0.0f;
    const ImVec2 ga(a.x + pad, a.y + headH + 2.0f);
    const ImVec2 gb(b.x - pad, b.y - pad - (drawL3 ? (l3H + 5.0f) : 0.0f));

    const int n = std::max(1, static_cast<int>(cl.coreIndices.size()));
    const float gw = std::max(1.0f, gb.x - ga.x);
    const float gh = std::max(1.0f, gb.y - ga.y);
    const int cols = std::max(1, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(n) * gw / gh))));
    const int rows = (n + cols - 1) / cols;
    const float gap = std::clamp(gw * 0.025f, 3.0f, 6.0f);
    const float cw = (gw - gap * (cols - 1)) / cols;
    const float ch = (gh - gap * (rows - 1)) / rows;

    // Subtle 2D Mesh lines behind cores when in Mesh mode
    if (model.isMesh && cols > 1 && rows > 1) {
        for (int c = 0; c < cols; ++c) {
            const float x = ga.x + c * (cw + gap) + cw * 0.5f;
            dl->AddLine(ImVec2(x, ga.y), ImVec2(x, gb.y), WithAlpha(vendorAcc, 0.28f), 1.4f);
        }
        for (int r = 0; r < rows; ++r) {
            const float y = ga.y + r * (ch + gap) + ch * 0.5f;
            dl->AddLine(ImVec2(ga.x, y), ImVec2(gb.x, y), WithAlpha(vendorAcc, 0.28f), 1.4f);
        }
    }

    for (int k = 0; k < static_cast<int>(cl.coreIndices.size()); ++k) {
        const int gx = k % cols, gy = k / cols;
        const ImVec2 ca(ga.x + gx * (cw + gap), ga.y + gy * (ch + gap));
        const ImVec2 cb(ca.x + cw, ca.y + ch);
        DrawCoreTile(dl, model, model.cores[static_cast<size_t>(cl.coreIndices[static_cast<size_t>(k)])],
                     cpu, cpuLoad, ca, cb, vendorAcc, time, reducedMotion);
    }

    if (drawL3) {
        char l3id[32];
        std::snprintf(l3id, sizeof(l3id), "##ccx_l3_%d", cl.id);
        DrawL3Bar(dl, l3id, ImVec2(a.x + pad, b.y - pad - l3H), ImVec2(b.x - pad, b.y - pad),
                  cl.l3KB, cl.l3Ways, cl.l3Line, cl.l3Shared, cpu.has3DVCache, roleAcc, time, reducedMotion);
    }
}

void DrawCpuDie(const SiliconViewContext& ctx, const CpuExplorerModel& model, float width)
{
    const CpuFeatures& cpu = ctx.cpu;
    const float em = Glass::Em();
    const bool rm = Glass::ReducedMotion();
    const ImU32 acc = VendorAccent(model.vendorShort);
    const bool emeraldPkg = (model.vendorShort == "AMD");

    // Compute dynamic diagram height from core/cluster count
    const int nClust = std::max(1, static_cast<int>(model.clusters.size()));
    float dieH = em * 20.5f;
    if (model.isZenChiplet) {
        const int perSide = (nClust == 1) ? 1 : (nClust + 1) / 2;
        const int flankRows = (perSide > 2) ? (perSide + 1) / 2 : perSide;
        dieH = std::max(em * 19.0f, flankRows * em * 8.6f + em * 3.8f);
    } else if (cpu.hybrid) {
        dieH = std::max(em * 20.0f, nClust * em * 6.5f + em * 6.0f);
    } else {
        const int rows = std::max(1, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(cpu.physicalCores) * 0.55))));
        dieH = std::clamp(rows * em * 3.6f + em * 8.0f, em * 18.0f, em * 32.0f);
    }

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const ImVec2 pkgA = origin;
    const ImVec2 pkgB(origin.x + width, origin.y + dieH);
    DrawPackageSubstrate(dl, pkgA, pkgB, acc, ctx.time, 1234u, emeraldPkg, rm);

    // Top-inside package header strip
    const float pad = em * 1.15f;
    char pkgHdr[128];
    std::snprintf(pkgHdr, sizeof(pkgHdr), "%s  \xC2\xB7  %s  \xC2\xB7  %d Package%s  \xC2\xB7  %d NUMA  \xC2\xB7  %d Proc Group%s",
                  model.vendorShort.c_str(), model.fabricName.c_str(),
                  cpu.packages, cpu.packages == 1 ? "" : "s",
                  cpu.numaNodes, cpu.groupCount, cpu.groupCount == 1 ? "" : "s");
    DrawTextFit(dl, Glass::GetFonts().semibold, em * 0.80f, ImVec2(pkgA.x + pad, pkgA.y + em * 0.65f),
                width - pad * 2.0f, Col(220, 232, 245, 0.85f), pkgHdr);

    const ImVec2 innerA(pkgA.x + pad, pkgA.y + em * 2.0f);
    const ImVec2 innerB(pkgB.x - pad, pkgB.y - em * 1.0f);
    const float iw = innerB.x - innerA.x;
    const float ih = innerB.y - innerA.y;

    if (model.isZenChiplet) {
        // AMD Zen Chiplet Floorplan: CCD/CCX flanks + Infinity Fabric + Central I/O Die
        const bool singleCcd = (nClust == 1);
        const float iodW = singleCcd ? iw * 0.25f : std::clamp(iw * 0.19f, em * 7.5f, em * 13.0f);
        const float linkGap = std::clamp(iw * 0.035f, em * 1.2f, em * 2.4f);

        const ImVec2 iodA = singleCcd
            ? ImVec2(innerB.x - iodW, innerA.y + ih * 0.08f)
            : ImVec2(innerA.x + (iw - iodW) * 0.5f, innerA.y + ih * 0.04f);
        const ImVec2 iodB = singleCcd
            ? ImVec2(innerB.x, innerB.y - ih * 0.08f)
            : ImVec2(iodA.x + iodW, innerB.y - ih * 0.04f);

        auto clusterActivity = [&](const CpuClusterModel& cl) {
            float sum = 0.0f; int cnt = 0;
            for (int cid : cl.coreIndices) {
                for (int tidx : model.cores[static_cast<size_t>(cid)].threads) {
                    if (tidx >= 0 && tidx < static_cast<int>(ctx.cpuLoad.size())) { sum += ctx.cpuLoad[static_cast<size_t>(tidx)]; ++cnt; }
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

                // Infinity Fabric links to I/O Die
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

        // Draw Central I/O Die
        DrawSiliconDieSlab(dl, iodA, iodB, 7.0f, WithAlpha(acc, 0.70f), ctx.time, 77u, rm);
        const float ip = 6.0f;
        DrawCenteredText(dl, Glass::GetFonts().bold, em * 0.85f,
                         ImVec2(iodA.x + ip, iodA.y + ip), ImVec2(iodB.x - ip, iodA.y + em * 2.0f),
                         WithAlpha(acc, 0.98f), "I/O DIE");
        const float bh = std::clamp((iodB.y - iodA.y - em * 3.0f) / 4.2f, em * 1.5f, em * 2.4f);
        const char* iodBlocks[] = { "Infinity Fabric", "Memory Ctrl", "PCIe Root", "UMC / SMU" };
        const ImU32 iodCols[] = { acc, Glass::kTeal, Glass::kPurple, Glass::kOrange };
        for (int b = 0; b < 4; ++b) {
            const ImVec2 ba(iodA.x + ip, iodA.y + em * 2.2f + b * (bh + 5.0f));
            const ImVec2 bb(iodB.x - ip, ba.y + bh);
            if (bb.y > iodB.y - ip) break;
            dl->AddRectFilled(ba, bb, WithAlpha(iodCols[b], 0.16f), 4.0f);
            dl->AddRect(ba, bb, WithAlpha(iodCols[b], 0.50f), 4.0f);
            DrawCenteredText(dl, Glass::GetFonts().semibold, em * 0.72f, ba, bb, Col(230, 238, 250, 0.92f), iodBlocks[b]);
        }
        if (HitZone("##cpu_iod", iodA, iodB) && Glass::TipBegin()) {
            ImGui::Text("Central I/O Die (cIOD / sIOD)");
            ImGui::Text("Interconnect: %s", model.fabricName.c_str());
            Glass::Secondary("Houses multi-channel DDR memory controllers, PCIe lanes, USB/SATA I/O, and the coherent Infinity Fabric switch connecting %d CCX/CCD domain%s.",
                             nClust, nClust == 1 ? "" : "s");
            Glass::TipEnd();
        }
    } else {
        // Hybrid (P+E+LP-E) or Monolithic (Ring / 2D Mesh)
        const bool hasL3Bar = (model.l3Sample != nullptr);
        const bool hasL4Bar = (model.l4Sample != nullptr);
        const float cacheBandH = (hasL3Bar ? em * 1.6f : 0.0f) + (hasL4Bar ? em * 1.45f : 0.0f);
        const float busH = em * 1.0f;
        const ImVec2 coresAreaA = innerA;
        const ImVec2 coresAreaB(innerB.x, innerB.y - cacheBandH - busH - 4.0f);

        if (cpu.hybrid) {
            // Lay clusters side-by-side / grid inside coresArea
            const int cols = (nClust == 1) ? 1 : (nClust == 2 ? 2 : std::min(3, nClust));
            const int rows = (nClust + cols - 1) / cols;
            const float gap = em * 0.65f;
            const float cw = (coresAreaB.x - coresAreaA.x - gap * (cols - 1)) / cols;
            const float ch = (coresAreaB.y - coresAreaA.y - gap * (rows - 1)) / rows;
            for (int k = 0; k < nClust; ++k) {
                const int gx = k % cols, gy = k / cols;
                const ImVec2 ca(coresAreaA.x + gx * (cw + gap), coresAreaA.y + gy * (ch + gap));
                const ImVec2 cb(ca.x + cw, ca.y + ch);
                DrawClusterBox(dl, model, model.clusters[static_cast<size_t>(k)], cpu, ctx.cpuLoad, ca, cb, acc, ctx.time, rm);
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

        // Shared L3 & L4 bars
        float cy = coresAreaB.y + busH + 3.0f;
        if (hasL3Bar) {
            const float h3 = em * 1.45f;
            DrawL3Bar(dl, "##mono_l3", ImVec2(innerA.x, cy), ImVec2(innerB.x, cy + h3),
                      model.totalL3KB, model.l3Sample->ways, model.l3Sample->lineBytes,
                      model.l3Sample->sharedByLogical, cpu.has3DVCache, acc, ctx.time, rm);
            cy += h3 + 4.0f;
        }
        if (hasL4Bar) {
            const float h4 = em * 1.30f;
            const ImVec2 a4(innerA.x, cy), b4(innerB.x, cy + h4);
            GradRect(dl, a4, b4, 4.0f, Col(24, 38, 56), Col(14, 22, 34), 0.95f);
            char l4txt[64];
            std::snprintf(l4txt, sizeof(l4txt), "%s L4 / eDRAM Cache", FormatSizeKB(model.totalL4KB).c_str());
            DrawCenteredText(dl, Glass::GetFonts().semibold, em * 0.74f, a4, b4, Col(175, 235, 255, 0.92f), l4txt);
            const bool hov4 = HitZone("##mono_l4", a4, b4);
            dl->AddRect(a4, b4, hov4 ? IM_COL32_WHITE : WithAlpha(Glass::kTeal, 0.55f), 4.0f);
            if (hov4 && Glass::TipBegin()) {
                ImGui::Text("L4 / eDRAM Cache: %s (%s, %u B line)", FormatSizeKB(model.totalL4KB).c_str(),
                            FormatWays(model.l4Sample->ways).c_str(), static_cast<unsigned>(model.l4Sample->lineBytes));
                Glass::TipEnd();
            }
        }
    }

    ImGui::SetCursorScreenPos(ImVec2(origin.x, origin.y + dieH));
    ImGui::Dummy(ImVec2(width, em * 0.55f));
}

// ---------------------------------------------------------------------------
// CPU Dedicated Hardware Layers (2x2 Grid below Die)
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
        } else if (ImGui::BeginTable("##caches_tbl", 6, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
            ImGui::TableSetupColumn("Level", ImGuiTableColumnFlags_WidthFixed, em * 3.0f);
            ImGui::TableSetupColumn("Size", ImGuiTableColumnFlags_WidthFixed, em * 4.4f);
            ImGui::TableSetupColumn("Count", ImGuiTableColumnFlags_WidthFixed, em * 3.2f);
            ImGui::TableSetupColumn("Total", ImGuiTableColumnFlags_WidthFixed, em * 4.6f);
            ImGui::TableSetupColumn("Assoc / Line", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableSetupColumn("Share", ImGuiTableColumnFlags_WidthFixed, em * 4.2f);
            ImGui::TableHeadersRow();
            for (size_t i = 0; i < cpu.caches.size(); ++i) {
                const auto& cd = cpu.caches[i];
                const uint32_t totalKB = cd.sizeKB * static_cast<uint32_t>(std::max(1, cd.instanceCount));
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::TextColored(ImVec4(0.45f, 0.85f, 1.0f, 1.0f), "%s", CacheLabel(cd.level, cd.type));
                ImGui::TableNextColumn();
                ImGui::Text("%s%s", FormatSizeKB(cd.sizeKB).c_str(), (cd.level == 3 && cd.sizeKB >= 98304u) ? " 3D" : "");
                ImGui::TableNextColumn(); ImGui::Text("x%d", cd.instanceCount);
                ImGui::TableNextColumn(); ImGui::TextUnformatted(FormatSizeKB(totalKB).c_str());
                ImGui::TableNextColumn(); ImGui::Text("%s / %uB", FormatWays(cd.ways).c_str(), static_cast<unsigned>(cd.lineBytes));
                ImGui::TableNextColumn(); ImGui::Text("%dT", cd.sharedByLogical);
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
        ImGui::Dummy(ImVec2(width, em * 0.5f));
    }
}

// ---------------------------------------------------------------------------
// GPU Interactive Die Diagram & Surrounding Architectural Layers
// ---------------------------------------------------------------------------
struct D3d12Feature {
    const char* name;
    bool active;
    const char* tip;
};

std::vector<D3d12Feature> ParseD3d12Features(const SiliconViewContext& ctx)
{
    const std::string& sum = ctx.d3d12CapsSummary;
    const bool hasSummary = !sum.empty();
    const GpuUnits& u = ctx.gpuUnits;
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

void DrawGpuDieAndLayers(const SiliconViewContext& ctx, float width)
{
    const float em = Glass::Em();
    const bool rm = Glass::ReducedMotion();
    const GpuUnits& u = ctx.gpuUnits;
    const ImU32 acc = VendorAccent(ctx.gpuVendor);
    const int units = std::max(1, u.units);
    const int groups = std::clamp(u.groups, 1, units);
    const float util = Clamp01(ctx.gpuUtil);
    const bool unifiedMem = HasCI(u.memType, "Unified") || HasCI(u.memType, "DDR");

    // Layout geometry
    const float pad = em * 1.15f;
    const float memColW = std::clamp(width * 0.10f, em * 4.8f, em * 7.2f);
    const float topBarH = em * 3.1f;
    const float botBarH = em * 7.2f;

    const int gcols = std::max(1, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(groups) * 1.65))));
    const int grows = (groups + gcols - 1) / gcols;
    const int unitsPerGrpMax = (units + groups - 1) / groups;
    const int urows = std::max(1, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(unitsPerGrpMax) * 0.65))));
    const float coreAreaH = std::clamp(grows * (urows * em * 2.15f + em * 2.6f), em * 16.0f, em * 32.0f);
    const float totalH = topBarH + coreAreaH + botBarH + pad * 2.6f;

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const ImVec2 pkgA = origin;
    const ImVec2 pkgB(origin.x + width, origin.y + totalH);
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
    const ImVec2 dieB(pkgB.x - pad - memColW - em * 0.6f, pkgB.y - pad - botBarH - em * 0.65f);
    DrawSiliconDieSlab(dl, dieA, dieB, 8.0f, WithAlpha(acc, 0.55f), ctx.time, 99u, rm);

    // Left & Right Memory Controllers + PHY
    const double vramGB = ctx.gpuVramMB >= 1024 ? std::ceil(ctx.gpuVramMB / 1024.0 - 0.25) : 0.0;
    const char* memLabel = (u.memType && *u.memType) ? u.memType : "VRAM";
    for (int side = 0; side < 2; ++side) {
        const ImVec2 ma(side == 0 ? (pkgA.x + pad) : (dieB.x + em * 0.6f), dieA.y);
        const ImVec2 mb(side == 0 ? (dieA.x - em * 0.6f) : (pkgB.x - pad), dieB.y);
        const int chans = 4;
        const float chGap = em * 0.45f;
        const float chH = ((mb.y - ma.y) - chGap * (chans - 1)) / chans;
        for (int c = 0; c < chans; ++c) {
            const ImVec2 ca(ma.x, ma.y + c * (chH + chGap));
            const ImVec2 cb(mb.x, ca.y + chH);
            GradRect(dl, ca, cb, 5.0f, Col(26, 38, 56), Col(14, 20, 34), 0.95f);
            dl->AddRect(ca, cb, WithAlpha(Glass::kTeal, 0.55f), 5.0f);
            const float cy = (ca.y + cb.y) * 0.5f;
            DrawAnimatedLink(dl, ImVec2(side == 0 ? cb.x : ca.x, cy),
                             ImVec2(side == 0 ? dieA.x : dieB.x, cy),
                             Glass::kTeal, 0.25f + 0.75f * util, ctx.time, c + side * 4, rm);
            char mcTxt[24];
            std::snprintf(mcTxt, sizeof(mcTxt), "MC %d", side * chans + c);
            DrawCenteredText(dl, Glass::GetFonts().semibold, em * 0.72f, ca, ImVec2(cb.x, cy),
                             Col(180, 235, 255, 0.92f), mcTxt);
            DrawCenteredText(dl, nullptr, em * 0.66f, ImVec2(ca.x, cy), cb,
                             Col(220, 230, 245, 0.75f), memLabel);
        }
        char mid[24];
        std::snprintf(mid, sizeof(mid), "##gpu_mem_%d", side);
        if (HitZone(mid, ma, mb) && Glass::TipBegin()) {
            ImGui::Text("Memory Controllers & PHY (%s)", memLabel);
            if (vramGB > 0) ImGui::Text("Dedicated VRAM: %.0f GB %s", vramGB, memLabel);
            else ImGui::Text("Shared System Memory (%llu MB)", static_cast<unsigned long long>(ctx.gpuVramMB));
            Glass::Secondary("Feeds the L2 / Infinity Cache crossbar across distributed memory channels.");
            Glass::TipEnd();
        }
    }

    // Top inside Silicon Die: GigaThread / Command Processor + L2 / Infinity Cache Crossbar
    const ImVec2 l2A(dieA.x + em * 0.6f, dieA.y + em * 0.5f);
    const ImVec2 l2B(dieB.x - em * 0.6f, l2A.y + topBarH - em * 0.4f);
    GradRect(dl, l2A, l2B, 5.0f, Mix32(Col(26, 32, 48), acc, 0.24f), Col(14, 18, 28), 0.96f);
    const bool l2Hov = HitZone("##gpu_l2_bar", l2A, l2B);
    dl->AddRect(l2A, l2B, l2Hov ? IM_COL32_WHITE : WithAlpha(acc, 0.65f), 5.0f);
    {
        char l2Txt[96];
        const char* cacheKind = (HasCI(u.archName, "RDNA 2") || HasCI(u.archName, "RDNA 3") || HasCI(u.archName, "RDNA 4"))
                              ? "Infinity Cache / L2 Crossbar" : "L2 Cache Crossbar & Command Processor";
        if (u.l2CacheMB > 0) std::snprintf(l2Txt, sizeof(l2Txt), "%d MB %s", u.l2CacheMB, cacheKind);
        else std::snprintf(l2Txt, sizeof(l2Txt), "%s", cacheKind);
        DrawCenteredText(dl, Glass::GetFonts().semibold, em * 0.84f, l2A, l2B, Col(238, 244, 255, 0.95f), l2Txt);
    }
    if (l2Hov && Glass::TipBegin()) {
        ImGui::Text("L2 / Last-Level Cache & Scheduler");
        if (u.l2CacheMB > 0) ImGui::Text("Estimated Cache: %d MB", u.l2CacheMB);
        Glass::Secondary("Coherent crossbar connecting all %d %s (%d %s) to memory controllers.",
                         groups, u.groupName, units, u.unitName);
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
            ImGui::Text("%d %s  \xC2\xB7  %d FP32 ALUs", nInGrp, u.unitName, nInGrp * u.coresPerUnit);
            if (u.tensorPerUnit > 0) ImGui::Text("Tensor/AI/XMX: %d per unit (%d total)", u.tensorPerUnit, nInGrp * u.tensorPerUnit);
            if (u.rtPerUnit > 0) ImGui::Text("RT Accelerators: %d per unit", u.rtPerUnit);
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

            // Unit label when cell is large enough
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

                // FP32/INT32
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
                ImGui::Text("%s %d  (%s %d)", unitPrefix, unitIdx, grpSingular, g);
                ImGui::Text("FP32/INT32 ALUs: %d  \xC2\xB7  Est. Activity: %.0f%%", u.coresPerUnit, act * 100.0f);
                if (u.tensorPerUnit > 0) ImGui::Text("Tensor / AI / XMX Units: %d", u.tensorPerUnit);
                if (u.rtPerUnit > 0) ImGui::Text("Ray Tracing Cores / RTUs: %d", u.rtPerUnit);
                Glass::TipEnd();
            }
        }
    }

    // Bottom Architectural Layer Row: Media Engine | Display Engine | D3D12.2 Ultimate Layer
    const ImVec2 botA(pkgA.x + pad, dieB.y + em * 0.65f);
    const ImVec2 botB(pkgB.x - pad, pkgB.y - pad);
    const float bwGap = em * 0.65f;
    const float mediaW = (botB.x - botA.x - bwGap * 2.0f) * 0.27f;
    const float dispW  = (botB.x - botA.x - bwGap * 2.0f) * 0.27f;
    const float d3dW   = (botB.x - botA.x - bwGap * 2.0f) - mediaW - dispW;

    // 1. Hardware Media Engine
    {
        const ImVec2 a(botA.x, botA.y), b(botA.x + mediaW, botB.y);
        DrawGlassCardFrame(dl, a, b, Glass::kOrange, "MEDIA ENGINE", (u.mediaEngine && *u.mediaEngine) ? u.mediaEngine : "Video");
        DrawTextFit(dl, Glass::GetFonts().semibold, em * 0.78f, ImVec2(a.x + em * 0.8f, a.y + em * 2.4f),
                    mediaW - em * 1.6f, Col(235, 240, 250, 0.90f), "AV1 / HEVC / H.264");
        DrawTextFit(dl, nullptr, em * 0.74f, ImVec2(a.x + em * 0.8f, a.y + em * 3.8f),
                    mediaW - em * 1.6f, Col(185, 195, 215, 0.78f), "Dedicated Encode & Decode");
        if (HitZone("##gpu_media", a, b) && Glass::TipBegin()) {
            ImGui::Text("Hardware Media Engine: %s", (u.mediaEngine && *u.mediaEngine) ? u.mediaEngine : "Video Codec");
            Glass::Secondary("Offloads AV1, HEVC (H.265), and H.264 hardware encode/decode without consuming %s.", u.unitName);
            Glass::TipEnd();
        }
    }

    // 2. Display Engine
    {
        const ImVec2 a(botA.x + mediaW + bwGap, botA.y), b(a.x + dispW, botB.y);
        DrawGlassCardFrame(dl, a, b, Glass::kTeal, "DISPLAY ENGINE", "HDR10 / scRGB");
        DrawTextFit(dl, Glass::GetFonts().semibold, em * 0.78f, ImVec2(a.x + em * 0.8f, a.y + em * 2.4f),
                    dispW - em * 1.6f, Col(235, 240, 250, 0.90f), "10/12/16-bit Scanout");
        DrawTextFit(dl, nullptr, em * 0.74f, ImVec2(a.x + em * 0.8f, a.y + em * 3.8f),
                    dispW - em * 1.6f, Col(185, 195, 215, 0.78f), "DP / HDMI / VRR Timing");
        if (HitZone("##gpu_display", a, b) && Glass::TipBegin()) {
            ImGui::Text("Display Engine (HDR10 / scRGB)");
            Glass::Secondary("Drives high-refresh DisplayPort / HDMI outputs, wide-gamut Rec.2020 / scRGB FP16 composition, and VRR sync.");
            Glass::TipEnd();
        }
    }

    // 3. D3D12.2 Ultimate / Compute API Layer
    {
        const ImVec2 a(botA.x + mediaW + dispW + bwGap * 2.0f, botA.y), b(botB.x, botB.y);
        DrawGlassCardFrame(dl, a, b, acc, "D3D12.2 ULTIMATE / COMPUTE LAYER", u.archName);
        const auto feats = ParseD3d12Features(ctx);
        std::vector<IsaChip> chips;
        chips.reserve(feats.size());
        for (const auto& f : feats) chips.push_back({ f.name, "", f.active, f.tip });
        DrawIsaPillGrid(dl, ImVec2(a.x + em * 0.8f, a.y + em * 2.25f), d3dW - em * 1.6f,
                        chips.data(), static_cast<int>(chips.size()), acc, "d3d12");
    }

    ImGui::SetCursorScreenPos(ImVec2(origin.x, origin.y + totalH));
    ImGui::Dummy(ImVec2(width, em * 0.6f));
}

// ---------------------------------------------------------------------------
// Header Identity Strip
// ---------------------------------------------------------------------------
void DrawIdentityHeader(const SiliconViewContext& ctx, int viewMode, const CpuExplorerModel& cpuModel)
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
    } else {
        const GpuUnits& u = ctx.gpuUnits;
        const ImU32 acc = VendorAccent(ctx.gpuVendor);
        ImGui::PushFont(Glass::GetFonts().bold);
        ImGui::TextUnformatted(ctx.gpuName.empty() ? "GPU Adapter" : ctx.gpuName.c_str());
        ImGui::PopFont();
        if (u.archName && *u.archName) {
            ImGui::SameLine();
            Glass::Capsule(u.archName, acc, true);
        }
        const double vramGB = ctx.gpuVramMB >= 1024 ? std::ceil(ctx.gpuVramMB / 1024.0 - 0.25) : 0.0;
        const int totalAlus = u.units * u.coresPerUnit;
        if (vramGB > 0) {
            Glass::Secondary("%d %s (%d %s)  \xC2\xB7  %d FP32 ALUs  \xC2\xB7  %.0f GB %s  \xC2\xB7  %.0f%% Util",
                             u.units, u.unitName, u.groups, u.groupName, totalAlus,
                             vramGB, (u.memType && *u.memType) ? u.memType : "VRAM", Clamp01(ctx.gpuUtil) * 100.0f);
        } else {
            Glass::Secondary("%d %s (%d %s)  \xC2\xB7  %d FP32 ALUs  \xC2\xB7  %s  \xC2\xB7  %.0f%% Util",
                             u.units, u.unitName, u.groups, u.groupName, totalAlus,
                             (u.memType && *u.memType) ? u.memType : "Shared", Clamp01(ctx.gpuUtil) * 100.0f);
        }
    }
    ImGui::Dummy(ImVec2(0, em * 0.35f));
}

} // namespace

void DrawSiliconExplorer(const SiliconViewContext& ctx)
{
    static int s_viewMode = 0;   // 0 = CPU Die & Topology, 1 = GPU Die & Architecture
    const float em = Glass::Em();
    const char* const kTabs[] = { "CPU Die & Topology", "GPU Die & Architecture" };

    Glass::Segmented("##silicon_explorer_tab", &s_viewMode, kTabs, 2, std::min(ImGui::GetContentRegionAvail().x, em * 26.0f));
    ImGui::Dummy(ImVec2(0, em * 0.35f));

    const CpuExplorerModel cpuModel = BuildCpuModel(ctx.cpu);
    DrawIdentityHeader(ctx, s_viewMode, cpuModel);

    ImGui::BeginChild("##silicon_canvas", ImVec2(0, 0), ImGuiChildFlags_None, ImGuiWindowFlags_NoBackground);
    const float availW = std::max(em * 18.0f, ImGui::GetContentRegionAvail().x);
    if (s_viewMode == 0) {
        DrawCpuDie(ctx, cpuModel, availW);
        DrawCpuHardwareLayers(ctx, cpuModel, availW);
    } else {
        DrawGpuDieAndLayers(ctx, availW);
    }
    ImGui::EndChild();
}
