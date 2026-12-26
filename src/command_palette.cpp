#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "command_palette.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string_view>

#include "glass_ui.h"
#include "imgui.h"
#include "imgui_internal.h"

namespace {

constexpr int kNegInf = -1000000;

char Lower(char c) { return (char)std::tolower((unsigned char)c); }

bool IsWordSep(char c)
{
    return c == ' ' || c == '-' || c == '_' || c == '+' || c == '/' || c == '(' || c == ':' || c == '.';
}

bool IsBoundary(std::string_view s, size_t idx)
{
    if (idx == 0) return true;
    const char prev = s[idx - 1];
    if (IsWordSep(prev)) return true;
    return std::islower((unsigned char)prev) && std::isupper((unsigned char)s[idx]);
}

std::string_view Trim(std::string_view s)
{
    while (!s.empty() && std::isspace((unsigned char)s.front())) s.remove_prefix(1);
    while (!s.empty() && std::isspace((unsigned char)s.back())) s.remove_suffix(1);
    return s;
}

bool IsSubsequence(std::string_view q, std::string_view text)
{
    size_t qi = 0;
    for (size_t ti = 0; ti < text.size() && qi < q.size(); ++ti) {
        if (Lower(text[ti]) == Lower(q[qi])) ++qi;
    }
    return qi == q.size();
}

int BestSubstringScore(std::string_view q, std::string_view text)
{
    if (q.empty() || q.size() > text.size()) return -1;
    if (q.size() == text.size()) {
        for (size_t i = 0; i < q.size(); ++i)
            if (Lower(q[i]) != Lower(text[i])) return -1;
        return 1200;
    }

    int best = -1;
    const size_t limit = text.size() - q.size();
    for (size_t pos = 0; pos <= limit; ++pos) {
        bool ok = true;
        for (size_t k = 0; k < q.size(); ++k) {
            if (Lower(text[pos + k]) != Lower(q[k])) { ok = false; break; }
        }
        if (!ok) continue;
        int score = 0;
        if (pos == 0) score = 900 - (int)std::min<size_t>(40, text.size() / 3);
        else if (IsBoundary(text, pos)) score = 700 - (int)std::min<size_t>(80, pos * 2);
        else score = 450 - (int)std::min<size_t>(120, pos * 2);
        best = std::max(best, score);
    }
    return best;
}

// Scores a single non-empty query against a candidate text using substring + DP subsequence alignment.
int ScoreText(std::string_view q, std::string_view text)
{
    if (q.empty()) return 0;
    if (q.size() > text.size() || !IsSubsequence(q, text)) return -1;

    int best = BestSubstringScore(q, text);
    if (q.size() > 64 || text.size() > 192) return std::max(best, 1);

    const size_t m = q.size();
    const size_t n = text.size();
    std::vector<int> prev(n, kNegInf);
    std::vector<int> curr(n, kNegInf);

    const char q0 = Lower(q[0]);
    for (size_t j = 0; j < n; ++j) {
        if (Lower(text[j]) == q0) {
            prev[j] = 100 + (IsBoundary(text, j) ? 55 : 0) - (int)std::min<size_t>(40, j * 2);
        }
    }

    for (size_t i = 1; i < m; ++i) {
        std::fill(curr.begin(), curr.end(), kNegInf);
        const char qi = Lower(q[i]);
        int bestPrev = kNegInf;
        for (size_t j = 0; j < n; ++j) {
            if (j > 0) {
                if (bestPrev > kNegInf) bestPrev -= 4;
                bestPrev = std::max(bestPrev, prev[j - 1]);
            }
            if (Lower(text[j]) == qi) {
                int cand = kNegInf;
                if (j > 0 && prev[j - 1] > kNegInf) {
                    cand = std::max(cand, prev[j - 1] + 45 + (IsBoundary(text, j) ? 25 : 0));
                }
                if (bestPrev > kNegInf) {
                    cand = std::max(cand, bestPrev + (IsBoundary(text, j) ? 50 : 10));
                }
                curr[j] = cand;
            }
        }
        prev.swap(curr);
    }

    int seqBest = kNegInf;
    for (int v : prev) seqBest = std::max(seqBest, v);
    if (seqBest > kNegInf) {
        seqBest = std::max(1, seqBest - (int)std::min<size_t>(20, n / 4));
        best = std::max(best, seqBest);
    }
    return best;
}

int ScoreSingleQuery(std::string_view q, const PaletteItem& item)
{
    const int sLabel = ScoreText(q, item.label);
    const std::string catLabel = item.category + " " + item.label;
    const int sCat = ScoreText(q, catLabel);
    const int sKey = ScoreText(q, item.keywords);

    int best = sLabel;
    if (sCat >= 0) best = std::max(best, (sCat * 85) / 100);
    if (sKey >= 0) best = std::max(best, (sKey * 65) / 100);
    return best;
}

ImU32 CategoryColor(std::string_view cat)
{
    if (cat == "Mode")       return Glass::kBlue;
    if (cat == "Demo")       return Glass::kOrange;
    if (cat == "Visualizer") return Glass::kPurple;
    if (cat == "Sheet")      return Glass::kGreen;
    if (cat == "Setting")    return Glass::kTeal;
    if (cat == "Action")     return Glass::kYellow;
    return Glass::kPink;
}

std::string FitText(std::string_view s, ImFont* font, float fontSize, float maxWidth)
{
    std::string tmp(s);
    if (maxWidth <= 4.0f || font->CalcTextSizeA(fontSize, FLT_MAX, 0.0f, tmp.c_str()).x <= maxWidth)
        return tmp;
    while (!tmp.empty() && font->CalcTextSizeA(fontSize, FLT_MAX, 0.0f, (tmp + "...").c_str()).x > maxWidth) {
        while (!tmp.empty() && ((unsigned char)tmp.back() & 0xC0) == 0x80) tmp.pop_back();
        if (!tmp.empty()) tmp.pop_back();
    }
    return tmp + "...";
}

} // namespace

void CommandPalette::Open()
{
    open_ = true;
    focusInput_ = true;
    query_[0] = '\0';
    selected_ = 0;
    scrollToSelected_ = true;
    dirtyFilter_ = true;
    if (Glass::ReducedMotion()) openAnim_ = 1.0f;
}

void CommandPalette::Close()
{
    open_ = false;
    focusInput_ = false;
}

void CommandPalette::Toggle()
{
    if (open_) Close();
    else Open();
}

void CommandPalette::SetItems(std::vector<PaletteItem> items)
{
    items_ = std::move(items);
    dirtyFilter_ = true;
}

void CommandPalette::Clear()
{
    items_.clear();
    filtered_.clear();
    selected_ = 0;
    dirtyFilter_ = true;
}

void CommandPalette::Add(PaletteItem item)
{
    items_.push_back(std::move(item));
    dirtyFilter_ = true;
}

bool CommandPalette::HandleHotkey()
{
    if (ImGui::IsKeyDown(ImGuiMod_Ctrl) && ImGui::IsKeyPressed(ImGuiKey_K, false)) {
        Toggle();
    }
    return open_;
}

int CommandPalette::ScoreMatch(const std::string& query, const PaletteItem& item)
{
    const std::string_view q = Trim(query);
    if (q.empty()) return 0;

    int best = ScoreSingleQuery(q, item);
    if (best >= 0) return best;

    // Multi-word fallback: allow matching space-separated tokens in any order across category/label/keywords.
    std::vector<std::string_view> tokens;
    size_t i = 0;
    while (i < q.size()) {
        while (i < q.size() && std::isspace((unsigned char)q[i])) ++i;
        const size_t start = i;
        while (i < q.size() && !std::isspace((unsigned char)q[i])) ++i;
        if (i > start) tokens.push_back(q.substr(start, i - start));
    }
    if (tokens.size() < 2) return -1;

    int sum = 0;
    for (std::string_view tok : tokens) {
        const int s = ScoreSingleQuery(tok, item);
        if (s < 0) return -1;
        sum += s;
    }
    return std::max(1, (sum * 60) / 100);
}

void CommandPalette::RebuildFilter()
{
    dirtyFilter_ = false;
    filtered_.clear();
    const std::string q(query_);
    for (size_t i = 0; i < items_.size(); ++i) {
        const int s = ScoreMatch(q, items_[i]);
        if (s >= 0) filtered_.push_back({ i, s });
    }
    if (!Trim(q).empty()) {
        std::stable_sort(filtered_.begin(), filtered_.end(), [](const Match& a, const Match& b) {
            return a.score > b.score;
        });
    }
    if (filtered_.empty()) selected_ = 0;
    else selected_ = std::clamp(selected_, 0, (int)filtered_.size() - 1);
}

bool CommandPalette::Draw()
{
    if (!open_) {
        openAnim_ = 0.0f;
        return false;
    }

    const ImGuiViewport* vp = ImGui::GetMainViewport();
    if (!vp || vp->Size.x <= 0.0f || vp->Size.y <= 0.0f) return false;

    if (Glass::ReducedMotion()) {
        openAnim_ = 1.0f;
    } else {
        const float dt = std::clamp(ImGui::GetIO().DeltaTime, 0.0f, 0.1f);
        openAnim_ = std::min(1.0f, openAnim_ + dt * 12.0f);
    }

    if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
        Close();
        ImGui::ClearActiveID();
        return false;
    }

    if (dirtyFilter_) RebuildFilter();

    const bool hc = Glass::HighContrast();
    const float em = Glass::Em();

    // Full-viewport dimming scrim behind the palette, blocking clicks to underlying panels.
    ImGui::SetNextWindowPos(vp->Pos, ImGuiCond_Always);
    ImGui::SetNextWindowSize(vp->Size, ImGuiCond_Always);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    const ImGuiWindowFlags bdFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                     ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBackground |
                                     ImGuiWindowFlags_NoFocusOnAppearing;
    ImGui::Begin("##CommandPaletteBackdrop", nullptr, bdFlags);
    ImGui::PopStyleVar();
    if (ImGuiWindow* bdWin = ImGui::GetCurrentWindow()) ImGui::BringWindowToDisplayFront(bdWin);
    {
        ImDrawList* bdl = ImGui::GetWindowDrawList();
        const int dimAlpha = (int)((hc ? 196 : 148) * openAnim_);
        bdl->AddRectFilled(vp->Pos, ImVec2(vp->Pos.x + vp->Size.x, vp->Pos.y + vp->Size.y),
                           IM_COL32(6, 8, 14, dimAlpha));
    }
    const bool clickedOutside = ImGui::IsWindowHovered() && ImGui::IsMouseClicked(ImGuiMouseButton_Left);
    ImGui::End();

    if (clickedOutside) {
        Close();
        return false;
    }

    // Centered Glass palette card
    const float winW = std::min(vp->Size.x - em * 2.0f, std::clamp(vp->Size.x * 0.48f, em * 26.0f, em * 38.0f));
    const float rowH = Glass::Hit(em * 2.35f);
    const float maxListH = std::max(rowH + em * 0.5f, std::min(vp->Size.y * 0.52f, rowH * 9.5f));
    const float wantRows = (float)std::max<size_t>(1, filtered_.size());
    const float listH = std::clamp(wantRows * rowH + em * 0.35f, rowH * 1.4f, maxListH);
    const float chromeH = em * 5.8f;
    const float winH = std::min(vp->Size.y - em * 2.0f, chromeH + listH);
    const float actualListH = std::max(rowH, winH - chromeH);

    const float posY = vp->Pos.y + std::max(em * 1.5f, vp->Size.y * 0.14f);
    ImGui::SetNextWindowPos(ImVec2(vp->Pos.x + vp->Size.x * 0.5f, posY), ImGuiCond_Always, ImVec2(0.5f, 0.0f));
    ImGui::SetNextWindowSize(ImVec2(winW, winH), ImGuiCond_Always);
    if (focusInput_) ImGui::SetNextWindowFocus();

    const ImGuiWindowFlags palFlags = ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
                                      ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoScrollbar |
                                      ImGuiWindowFlags_NoScrollWithMouse;
    Glass::Begin("##CommandPalette", nullptr, palFlags, nullptr, Glass::kBlue);
    if (ImGuiWindow* palWin = ImGui::GetCurrentWindow()) ImGui::BringWindowToDisplayFront(palWin);

    // Keyboard navigation (works smoothly while the search input is active)
    if (!filtered_.empty()) {
        const int n = (int)filtered_.size();
        if (ImGui::IsKeyPressed(ImGuiKey_DownArrow, true)) {
            selected_ = (selected_ + 1) % n;
            scrollToSelected_ = true;
        }
        if (ImGui::IsKeyPressed(ImGuiKey_UpArrow, true)) {
            selected_ = (selected_ + n - 1) % n;
            scrollToSelected_ = true;
        }
        if (ImGui::IsKeyPressed(ImGuiKey_PageDown, true)) {
            selected_ = std::min(n - 1, selected_ + 6);
            scrollToSelected_ = true;
        }
        if (ImGui::IsKeyPressed(ImGuiKey_PageUp, true)) {
            selected_ = std::max(0, selected_ - 6);
            scrollToSelected_ = true;
        }
    }

    // Search row: magnifying glass icon + input + count pill
    const ImGuiStyle& st = ImGui::GetStyle();
    const float availW = ImGui::GetContentRegionAvail().x;
    char countText[32];
    std::snprintf(countText, sizeof(countText), "%zu/%zu", filtered_.size(), items_.size());
    const float countW = ImGui::CalcTextSize(countText).x + em * 1.1f;
    const float iconW = em * 1.6f;
    const float inputW = std::max(em * 8.0f, availW - iconW - countW - st.ItemSpacing.x * 1.5f);

    const ImVec2 searchRowPos = ImGui::GetCursorScreenPos();
    const float inputH = ImGui::GetFrameHeight();
    {
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const ImVec2 c(searchRowPos.x + iconW * 0.45f, searchRowPos.y + inputH * 0.5f);
        const float r = em * 0.34f;
        const ImU32 iconCol = IM_COL32(255, 255, 255, hc ? 235 : 175);
        dl->AddCircle(c, r, iconCol, 18, 1.7f);
        dl->AddLine(ImVec2(c.x + r * 0.72f, c.y + r * 0.72f),
                    ImVec2(c.x + r * 1.38f, c.y + r * 1.38f), iconCol, 2.0f);
    }

    ImGui::SetCursorScreenPos(ImVec2(searchRowPos.x + iconW, searchRowPos.y));
    ImGui::SetNextItemWidth(inputW);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, em * 0.55f);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, hc ? 1.3f : 1.0f);
    ImGui::PushStyleColor(ImGuiCol_FrameBg, hc ? ImVec4(0.12f, 0.15f, 0.22f, 0.96f) : ImVec4(1, 1, 1, 0.08f));
    ImGui::PushStyleColor(ImGuiCol_Border, hc ? ImVec4(0.45f, 0.78f, 1.0f, 0.75f) : ImVec4(1, 1, 1, 0.16f));
    if (focusInput_) {
        ImGui::SetKeyboardFocusHere();
        focusInput_ = false;
    }
    const bool enterFromInput = ImGui::InputTextWithHint(
        "##pal_search", "Type a command, mode, demo, or setting...",
        query_, sizeof(query_),
        ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll);
    if (ImGui::IsItemEdited()) {
        dirtyFilter_ = true;
        selected_ = 0;
        scrollToSelected_ = true;
    }
    ImGui::PopStyleColor(2);
    ImGui::PopStyleVar(2);

    // Match count pill on the right of search bar
    {
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const ImVec2 pillPos(searchRowPos.x + availW - countW, searchRowPos.y + (inputH - em * 1.35f) * 0.5f);
        const ImVec2 pillEnd(pillPos.x + countW, pillPos.y + em * 1.35f);
        dl->AddRectFilled(pillPos, pillEnd, IM_COL32(255, 255, 255, hc ? 36 : 18), em * 0.68f);
        if (hc) dl->AddRect(pillPos, pillEnd, IM_COL32(255, 255, 255, 130), em * 0.68f);
        const ImVec2 ts = ImGui::CalcTextSize(countText);
        dl->AddText(ImVec2(pillPos.x + (countW - ts.x) * 0.5f, pillPos.y + (em * 1.35f - ts.y) * 0.5f),
                    IM_COL32(255, 255, 255, hc ? 245 : 185), countText);
    }

    ImGui::Dummy(ImVec2(0, em * 0.2f));
    {
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const ImVec2 sp = ImGui::GetCursorScreenPos();
        dl->AddLine(sp, ImVec2(sp.x + availW, sp.y), IM_COL32(255, 255, 255, hc ? 95 : 28));
    }
    ImGui::Dummy(ImVec2(0, em * 0.25f));

    if (dirtyFilter_) RebuildFilter();

    int executeIdx = -1;
    const Glass::Fonts& fonts = Glass::GetFonts();
    ImFont* bodyFont = fonts.body ? fonts.body : ImGui::GetFont();
    ImFont* semiFont = fonts.semibold ? fonts.semibold : bodyFont;

    // Scrollable results list
    ImGui::BeginChild("##pal_list", ImVec2(0, actualListH), ImGuiChildFlags_None);
    if (filtered_.empty()) {
        ImGui::Dummy(ImVec2(0, actualListH * 0.28f));
        const char* emptyMsg = "No matching commands";
        const float mw = semiFont->CalcTextSizeA(em * 1.05f, FLT_MAX, 0, emptyMsg).x;
        ImGui::SetCursorPosX(std::max(0.0f, (ImGui::GetContentRegionAvail().x - mw) * 0.5f));
        ImGui::PushFont(semiFont, em * 1.05f);
        ImGui::TextUnformatted(emptyMsg);
        ImGui::PopFont();
        const char* subMsg = "Try another keyword or press Esc to close.";
        const float sw = ImGui::CalcTextSize(subMsg).x;
        ImGui::SetCursorPosX(std::max(0.0f, (ImGui::GetContentRegionAvail().x - sw) * 0.5f));
        Glass::Secondary("%s", subMsg);
    } else {
        const float listW = ImGui::GetContentRegionAvail().x;
        const float chipW = em * 5.3f;
        const float chipH = em * 1.35f;
        const ImGuiIO& io = ImGui::GetIO();
        const bool mouseMoved = (io.MouseDelta.x != 0.0f || io.MouseDelta.y != 0.0f);
        const float winTop = ImGui::GetWindowPos().y;
        const float winBot = winTop + ImGui::GetWindowHeight();

        for (int i = 0; i < (int)filtered_.size(); ++i) {
            const PaletteItem& item = items_[filtered_[(size_t)i].index];
            const bool isSelected = (i == selected_);

            ImGui::PushID(i);
            const ImVec2 p = ImGui::GetCursorScreenPos();
            const ImVec2 b(p.x + listW, p.y + rowH);
            if (ImGui::InvisibleButton("##row", ImVec2(listW, rowH))) {
                executeIdx = i;
            }
            const bool hov = ImGui::IsItemHovered();
            if (hov && mouseMoved) selected_ = i;
            ImGui::PopID();

            if (isSelected && scrollToSelected_) {
                if (p.y < winTop) ImGui::SetScrollHereY(0.0f);
                else if (b.y > winBot) ImGui::SetScrollHereY(1.0f);
                scrollToSelected_ = false;
            }

            ImDrawList* dl = ImGui::GetWindowDrawList();
            const ImU32 catCol = CategoryColor(item.category);
            const float rowRound = em * 0.55f;

            if (isSelected) {
                dl->AddRectFilled(p, b,
                                  hc ? IM_COL32(22, 122, 240, 145) : IM_COL32(10, 132, 255, 58),
                                  rowRound);
                dl->AddRect(p, b,
                            hc ? IM_COL32(140, 210, 255, 235) : Glass::Alpha(catCol, 0.55f),
                            rowRound, 0, hc ? 1.4f : 1.0f);
                // Crisp left accent bar
                dl->AddRectFilled(ImVec2(p.x + 2.0f, p.y + rowH * 0.2f),
                                  ImVec2(p.x + 5.0f, b.y - rowH * 0.2f),
                                  hc ? IM_COL32(255, 255, 255, 255) : catCol, 2.0f);
            } else if (hov) {
                dl->AddRectFilled(p, b, IM_COL32(255, 255, 255, hc ? 36 : 18), rowRound);
                if (hc) dl->AddRect(p, b, IM_COL32(255, 255, 255, 110), rowRound);
            }

            // Category badge chip
            const ImVec2 chipA(p.x + em * 0.7f, p.y + (rowH - chipH) * 0.5f);
            const ImVec2 chipB(chipA.x + chipW, chipA.y + chipH);
            dl->AddRectFilled(chipA, chipB, Glass::Alpha(catCol, hc ? 0.34f : 0.20f), chipH * 0.5f);
            if (hc) dl->AddRect(chipA, chipB, Glass::Alpha(catCol, 0.90f), chipH * 0.5f);
            const float catFs = em * 0.76f;
            const std::string catText = FitText(item.category, semiFont, catFs, chipW - em * 0.6f);
            const ImVec2 catSz = semiFont->CalcTextSizeA(catFs, FLT_MAX, 0.0f, catText.c_str());
            dl->AddText(semiFont, catFs,
                        ImVec2(chipA.x + (chipW - catSz.x) * 0.5f, chipA.y + (chipH - catSz.y) * 0.5f),
                        Glass::Mix(catCol, IM_COL32_WHITE, hc ? 0.72f : 0.48f), catText.c_str());

            // Shortcut keycap pill on the right
            float rightEdge = b.x - em * 0.65f;
            if (!item.shortcut.empty()) {
                const float keyFs = em * 0.78f;
                const ImVec2 keySz = semiFont->CalcTextSizeA(keyFs, FLT_MAX, 0.0f, item.shortcut.c_str());
                const float keyPadX = em * 0.55f;
                const float keyW = keySz.x + keyPadX * 2.0f;
                const float keyH = em * 1.35f;
                const ImVec2 ka(rightEdge - keyW, p.y + (rowH - keyH) * 0.5f);
                const ImVec2 kb(rightEdge, ka.y + keyH);
                dl->AddRectFilled(ka, kb, IM_COL32(255, 255, 255, hc ? 42 : 20), em * 0.35f);
                dl->AddRect(ka, kb, IM_COL32(255, 255, 255, hc ? 165 : 50), em * 0.35f);
                dl->AddText(semiFont, keyFs,
                            ImVec2(ka.x + keyPadX, ka.y + (keyH - keySz.y) * 0.5f),
                            IM_COL32(255, 255, 255, hc ? 255 : 210), item.shortcut.c_str());
                rightEdge = ka.x - em * 0.65f;
            }

            // Label
            ImFont* labelFont = isSelected ? semiFont : bodyFont;
            const float labelFs = em * 0.96f;
            const float labelX = chipB.x + em * 0.75f;
            const float labelMaxW = std::max(em * 4.0f, rightEdge - labelX);
            const std::string labelText = FitText(item.label, labelFont, labelFs, labelMaxW);
            const ImVec2 labelSz = labelFont->CalcTextSizeA(labelFs, FLT_MAX, 0.0f, labelText.c_str());
            dl->AddText(labelFont, labelFs,
                        ImVec2(labelX, p.y + (rowH - labelSz.y) * 0.5f),
                        IM_COL32(255, 255, 255, isSelected || hc ? 255 : 235),
                        labelText.c_str());
        }
    }
    const bool listFocused = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows);
    ImGui::EndChild();

    // Footer legend
    ImGui::Dummy(ImVec2(0, em * 0.15f));
    {
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const ImVec2 sp = ImGui::GetCursorScreenPos();
        dl->AddLine(sp, ImVec2(sp.x + availW, sp.y), IM_COL32(255, 255, 255, hc ? 95 : 28));
    }
    ImGui::Dummy(ImVec2(0, em * 0.2f));
    Glass::Secondary("Up/Down Navigate  \xC2\xB7  Enter Run  \xC2\xB7  Esc Close  \xC2\xB7  Ctrl+K Toggle");

    const bool enterKey = listFocused && (ImGui::IsKeyPressed(ImGuiKey_Enter, false) ||
                                          ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false));
    if (executeIdx < 0 && (enterFromInput || enterKey) && !filtered_.empty()) {
        executeIdx = std::clamp(selected_, 0, (int)filtered_.size() - 1);
    }

    Glass::End();

    if (executeIdx >= 0 && executeIdx < (int)filtered_.size()) {
        auto fn = items_[filtered_[(size_t)executeIdx].index].run;
        Close();
        if (fn) fn();
        return true;
    }
    return false;
}
