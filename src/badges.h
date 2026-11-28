#pragma once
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
