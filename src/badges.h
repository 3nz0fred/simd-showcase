#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "imgui.h"
#include "tiers.h"

// Procedurally drawn, era-flavoured badges for each ISA tier. All artwork is
// original (gradients, bevels, chrome, gloss) - no vendor logos are reproduced.
struct BadgeFonts {
    ImFont* heavy = nullptr;   // Arial Black or similar
    ImFont* impact = nullptr;  // condensed display face
    ImFont* ui = nullptr;      // small captions
};
void Badges_SetFonts(const BadgeFonts& f);

constexpr float kBadgeW = 420.0f, kBadgeH = 160.0f;

// shine: 0..1 sweeps a highlight across the badge; <0 = none.
void DrawBadge(ImDrawList* dl, Tier t, ImVec2 center, float scale, float alpha, float shine, float time);

// Signature colour for each mode (used by badges and the UI).
ImU32 TierAccent(Tier t);

// Extra effects layered on a badge.
struct BadgeFx {
    float yaw = 0, pitch = 0;   // 3D tilt in radians (perspective-projected)
    float holo = 0;             // holographic foil sheen, 0..1
    float glow = 0;             // accent-coloured outer glow, 0..1
    float sparkle = 0;          // twinkling star glints, 0..1
    bool reflection = false;    // mirror-floor reflection underneath
    bool comet = true;          // a light running around the rim
};
void DrawBadgeFx(ImDrawList* dl, Tier t, ImVec2 center, float scale, float alpha, float shine, float time, const BadgeFx& fx);

// Hardware cards (same 420x160 footprint and effects as the mode badges).
struct CpuCardData {
    std::string vendor, model, extra;   // extra: e.g. "Zen 2  ·  hybrid off"
    int cores = 0, threads = 0, groups = 1;
    bool hybrid = false;
    int procGroups = 1;                 // Windows processor groups (more than one on >64-thread CPUs)
    std::vector<int> dieProcGroup;      // processor group of each L3 domain
    std::vector<int> coreGroup;         // L3 domain of each physical core
    std::vector<int> coreEff;           // efficiency class of each core (hybrid CPUs)
    std::vector<float> load;            // 0..1 activity per core (busiest thread)
    // Per hardware thread, slot 2*core + k (k = 0 first thread, 1 = SMT sibling).
    std::vector<float> threadLoad;      // 0..1 load of that logical CPU
    std::vector<unsigned char> coreSmt; // hardware threads this core has (1 or 2)
    std::vector<unsigned char> threadOn;// bit k set = thread k is allowed by the core/SMT selector
    std::vector<ImU32> tierDots;        // accent colours of the supported modes
};
struct GpuCardData {
    std::string vendor, model, apis;
    uint64_t vramMB = 0;
    float activity = 0;                 // 0..1, a GPU mode is running (drives fans and the compute grid)
    float util = 0;                     // 0..1, measured GPU engine utilisation
    bool dieView = false;               // draw the compute-unit die instead of the fans
    int units = 0, groups = 1;          // SMs / CUs / Xe-cores and their GPC / shader-engine groups
    std::string unitName;               // "SMs", "CUs", "Xe-cores"
    mutable float fanAngle = 0.0f;
    mutable float lastFanTime = -1.0f;
};
void DrawCpuCard(ImDrawList* dl, const CpuCardData& d, ImVec2 center, float scale, float alpha, float shine, float time, const BadgeFx& fx);
void DrawGpuCard(ImDrawList* dl, const GpuCardData& d, ImVec2 center, float scale, float alpha, float shine, float time, const BadgeFx& fx);
void SplitDeviceName(const std::string& full, std::string& vendor, std::string& model);
ImU32 VendorAccent(const std::string& vendor);

// Plays the "mode engaged" animation whenever the tier changes, then parks the
// badge in the top-right corner of the viewport.
class BadgeAnimator {
public:
    void Trigger(Tier t);
    void Draw(ImDrawList* dl, ImVec2 vpMin, ImVec2 vpSize, float dt, float time);
private:
    Tier tier_ = Tier::Scalar;
    bool has_ = false;
    float t_ = 0;
};
