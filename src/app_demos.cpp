// Demos mode inside App: input routing, simulation/render, the inspector panes,
// the Throughput cards and the "not ready" overlay. The demos themselves live in src/demos/.
#include "app.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "glass_ui.h"
#include "imgui.h"
#include "imgui_internal.h"

void App::UpdateDemos(float dt)
{
    if (!demoMode_ || Measuring() || job_ != Job::Idle) { for (bool& b : demoBtn_) b = false; return; }   // measuring, or a fractal frame is still in flight
    Demos::Demo* d = demos_.Cur();
    if (!d) return;

    const ImGuiIO& io = ImGui::GetIO();
    Demos::FrameArgs a;
    a.dt = dt; a.time = time_;
    a.width = std::max(1, (int)winW_); a.height = std::max(1, (int)winH_);
    a.safe = SafeArea();
    a.audio = bands_;

    Demos::Input& in = a.input;
    const bool overUi = io.WantCaptureMouse;
    in.aspect = winW_ / std::max(1.0f, winH_);
    const bool mouseValid = ImGui::IsMousePosValid();
    if (mouseValid) {
        demoU_ = io.MousePos.x / std::max(1.0f, winW_); demoV_ = io.MousePos.y / std::max(1.0f, winH_);
        in.du = io.MouseDelta.x / std::max(1.0f, winW_); in.dv = io.MouseDelta.y / std::max(1.0f, winH_);
    }
    in.u = demoU_; in.v = demoV_;   // the pointer left the window: stay at its last place, so a stroke doesn't jump to the corner
    // A press counts for the demo only if it started over the canvas; it keeps "down" while dragging
    // over panels until released (so a stroke doesn't stop when it brushes the UI).
    for (int b = 0; b < 3; ++b) {
        if (ImGui::IsMouseClicked(b) && !overUi) { demoBtn_[b] = true; in.pressed[b] = true; }
        if (!ImGui::IsMouseDown(b)) { if (demoBtn_[b]) in.released[b] = true; demoBtn_[b] = false; }
        in.down[b] = demoBtn_[b];
    }
    in.hover = (!overUi && mouseValid) || demoBtn_[0] || demoBtn_[1] || demoBtn_[2];
    in.wheel = overUi ? 0.0f : io.MouseWheel;
    in.shift = io.KeyShift; in.ctrl = io.KeyCtrl; in.alt = io.KeyAlt;

    if (demoShown_ != demos_.Current()) { demoShown_ = demos_.Current(); demoSrv_ = nullptr; demoWarm_ = 60; }
    if (!d->Ready()) { demoSrv_ = nullptr; return; }
    // Pause freezes the simulation, but changing a setting or dragging on the canvas still redraws.
    if (ImGui::IsAnyItemActive() || in.down[0] || in.down[1] || in.down[2] || in.wheel != 0) demoRefreshT_ = 0.5f;
    a.paused = paused_ && demoWarm_ <= 0;
    a.refresh = demoRefreshT_ > 0;
    if (demoWarm_ > 0) --demoWarm_;
    demoRefreshT_ = std::max(0.0f, demoRefreshT_ - dt);
    if (ID3D11ShaderResourceView* srv = d->Frame(a)) demoSrv_ = srv;

    demoStats_ = Demos::Stats{};
    d->GetStats(demoStats_);
    if ((demoHistT_ += dt) > 0.1f && !paused_) {
        demoHistT_ = 0;
        history_[histPos_] = demoStats_.history;
        histPos_ = (histPos_ + 1) % (int)history_.size();
    }
}

void App::DrawDemoOverlay()
{
    Demos::Demo* d = demos_.Cur();
    if (!d) return;
    if (d->Ready()) {
        ImGui::PushID(d->GetInfo().id);
        d->Overlay(SafeArea());
        ImGui::PopID();
        return;
    }
    ImDrawList* dl = ImGui::GetBackgroundDrawList();
    const char* msg = d->Status();
    const ImVec2 ts = ImGui::CalcTextSize(msg);
    dl->AddText(ImVec2((winW_ - ts.x) * 0.5f, winH_ * 0.5f - ts.y * 0.5f), Glass::Alpha(IM_COL32_WHITE, 0.65f), msg);
}

void App::UiDemoControls(int pane)
{
    Demos::Demo* d = demos_.Cur();
    if (!d) return;
    if (!d->Ready()) { if (pane != Glass::kQuick) Glass::Secondary("%s", d->Status()); return; }
    ImGui::PushID(d->GetInfo().id);
    ImGui::PushID(pane);
    d->Ui((Demos::Pane)pane);
    ImGui::PopID();
    ImGui::PopID();
}

void App::UiDemoStats()
{
    // Called from UiStatsBody() inside the Throughput card when demoMode_ is on.
    const float em = Glass::Em();
    const float cw = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
    Demos::Demo* d = demos_.Cur();
    const ImU32 acc = d ? d->GetInfo().accent : Glass::kTeal;
    static const ImU32 cols[4] = { 0, Glass::kOrange, Glass::kTeal, Glass::kPurple };
    for (int i = 0; i < 4; ++i) {
        const Demos::Card& c = demoStats_.cards[i];
        if (i % 2) ImGui::SameLine();
        Glass::StatCard(c.label && *c.label ? c.label : " ", c.value.empty() ? "-" : c.value.c_str(), c.unit ? c.unit : "", i == 0 ? acc : cols[i], cw);
        if (c.tip) Glass::Tip(c.tip);
    }
    float hmax = 0;
    for (float h : history_) hmax = std::max(hmax, h);
    Glass::AreaChart(history_.data(), (int)history_.size(), histPos_, hmax * 1.15f + 0.01f, ImVec2(ImGui::GetContentRegionAvail().x, em * 3.2f), acc);
    if (!demoStats_.capsule.empty()) Glass::Capsule(demoStats_.capsule.c_str(), acc);
}
