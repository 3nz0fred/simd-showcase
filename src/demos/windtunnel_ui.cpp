// Wind Tunnel: left-panel UI, settings persistence, throughput stats and --demoarg scripting.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "windtunnel.h"

namespace wt {

namespace {
const char* const kToolGlyph[kToolCount] = { "Brush", "Erase", "Line", "Rect", "Oval", "Wing", "Cyl", "Car", "Fan", "Smoke" };
const char* const kToolTip[kToolCount] = {
    "Freehand brush: paint solid obstacles. Hold Ctrl for a straight line, Shift or right-click to erase. Wheel changes the size.",
    "Eraser: remove obstacles. Wheel changes the size.",
    "Line: drag from one point to another to draw a thick wall. Shift or right-click erases. Wheel changes the thickness.",
    "Rectangle: drag out a box (filled). The mouse wheel rotates it. Shift or right-click erases.",
    "Ellipse: drag out an oval (filled). The mouse wheel rotates it. Shift or right-click erases.",
    "Airfoil: a NACA 4-digit wing. Click or drag to place it, the mouse wheel changes the angle of attack. Thickness and camber are below.",
    "Cylinder: stamp a round pillar. Click or drag to place it, the wheel changes its size. The classic von Karman vortex street.",
    "Car: a sedan silhouette with wheels, facing into the wind. The wheel rotates it. Drag to place it.",
    "Fan: drag to push the fluid along with the mouse. Stand still to hold the flow back. Wheel changes the radius.",
    "Smoke: hold to inject smoke and dye under the cursor, handy for tracing a wake. Wheel changes the radius." };
const char* const kViewGlyph[kViewCount] = { "Dye", "Smoke", "Speed", "Vort", "Press", "Parts", "Lines" };
const char* const kViewTip[kViewCount] = {
    "Dye streaks: coloured lanes of dye carried by the flow - the classic wind tunnel picture.",
    "Smoke: a density field (with optional buoyancy) rendered like real tunnel smoke.",
    "Speed: velocity magnitude relative to the free stream. Fast air over a wing, dead air behind a block.",
    "Vorticity: the signed curl of the velocity - spinning air, with each rotation direction at an end of the palette.",
    "Pressure: pressure coefficient Cp. High at stagnation points, low (suction) over a wing's upper surface.",
    "Particles: hundreds of thousands of tracer particles advected by the flow, with fading trails.",
    "Lines: animated line integral convolution - streamlines drawn as flowing texture." };
const char* const kPresetGlyph[kPresetCount] = { "Karman", "Wing", "City", "Porous", "Nozzle", "Pins", "Car", "Empty" };
const char* const kPresetTip[kPresetCount] = {
    "A single cylinder: the textbook von Karman vortex street.",
    "A cambered NACA wing at the chosen angle of attack. Push the angle up until it stalls.",
    "A skyline of buildings on the floor: wakes, downdrafts and recirculation zones.",
    "A block of scattered pebbles: flow through porous media.",
    "A venturi nozzle: the flow speeds up in the throat and the pressure drops.",
    "Staggered rows of pins, like a heat-exchanger tube bank.",
    "A sedan on a road, nose into the wind.",
    "Nothing at all - draw your own." };

bool KeyVal(const std::string& kv, const char* key, std::string& val)
{
    const size_t n = std::strlen(key);
    if (kv.size() > n && kv.compare(0, n, key) == 0 && kv[n] == '=') { val = kv.substr(n + 1); return true; }
    return false;
}
int Lookup(const std::string& v, const char* const* names, int n)
{
    std::string l; for (char c : v) l += (char)std::tolower((unsigned char)c);
    for (int i = 0; i < n; ++i) {
        std::string s; for (const char* p = names[i]; *p; ++p) s += (char)std::tolower((unsigned char)*p);
        if (s == l) return i;
    }
    if (!l.empty() && std::isdigit((unsigned char)l[0])) return std::clamp(std::atoi(l.c_str()), 0, n - 1);
    return -1;
}
bool Floats(const std::string& v, float* out, int n)
{
    const char* p = v.c_str();
    for (int i = 0; i < n; ++i) {
        char* e = nullptr;
        out[i] = std::strtof(p, &e);
        if (e == p) return false;
        p = e; if (*p == ',') ++p;
    }
    return true;
}
} // namespace

// ------------------------------------------------------------------------------------------ scripting
void WindTunnel::Arg(const std::string& kv)
{
    std::string v;
    if (KeyVal(kv, "api", v)) {
        api_ = (v == "12" || v == "d3d12") ? 1 : 0;
        return;
    }
    args_.push_back(kv);
}

void WindTunnel::ProcessArgs()
{
    if (args_.empty() || !mask_.W) return;
    const std::vector<std::string> list = std::move(args_);
    args_.clear();
    for (const std::string& kv : list) {
        std::string v; float f[4];
        if (KeyVal(kv, "api", v)) {
            api_ = (v == "12" || v == "d3d12") ? 1 : 0;
        } else if (KeyVal(kv, "preset", v)) {
            static const char* n[] = { "karman", "wing", "city", "porous", "nozzle", "pins", "car", "empty" };
            const int i = Lookup(v, n, kPresetCount);
            if (i >= 0) SetPreset(i);
        } else if (KeyVal(kv, "view", v)) {
            static const char* n[] = { "dye", "smoke", "speed", "vorticity", "pressure", "particles", "lines" };
            int i = Lookup(v, n, kViewCount);
            if (i < 0) { static const char* s[] = { "dye", "smoke", "speed", "vort", "press", "parts", "lic" }; i = Lookup(v, s, kViewCount); }
            if (i >= 0) view_ = i;
        } else if (KeyVal(kv, "tool", v)) {
            static const char* n[] = { "brush", "eraser", "line", "rect", "ellipse", "wing", "cylinder", "car", "fan", "smoke" };
            int i = Lookup(v, n, kToolCount);
            if (i < 0) { static const char* s[] = { "brush", "erase", "line", "rect", "oval", "airfoil", "cyl", "car", "fan", "smoke" }; i = Lookup(v, s, kToolCount); }
            if (i >= 0) tool_ = i;
        } else if (KeyVal(kv, "stroke", v) && Floats(v, f, 4)) {
            PushUndo(); haveScene_ = true;
            if (tool_ == kFan) { scriptFan_ = { f[0], f[1], f[2], f[3], 90, 90 }; }
            else if (tool_ == kSmoke) { /* smoke is interactive only */ }
            else ApplyShape(tool_, f[0] * gw_, f[1] * gh_, f[2] * gw_, f[3] * gh_, false);
        } else if (KeyVal(kv, "quality", v)) {
            const int n = std::atoi(v.c_str());
            int best = 3;
            if (n >= 0 && n < kQualityCount) best = n;
            else { int d = 1 << 30; for (int i = 0; i < kQualityCount; ++i) if (std::abs(kQualityWidth[i] - n) < d) { d = std::abs(kQualityWidth[i] - n); best = i; } }
            quality_ = best;
        } else if (KeyVal(kv, "palette", v)) { palette_ = std::clamp(std::atoi(v.c_str()), 0, Demos::kPaletteCount - 1); palDirty_ = true; }
        else if (KeyVal(kv, "aoa", v)) { aoa_ = std::clamp((float)std::atof(v.c_str()), -45.0f, 45.0f); if (preset_ == kPWing && tool_ != kWing) SetPreset(kPWing); }
        else if (KeyVal(kv, "size", v)) size_ = std::clamp((float)std::atof(v.c_str()), 0.04f, 0.8f);
        else if (KeyVal(kv, "brush", v)) brush_ = std::clamp((float)std::atof(v.c_str()), 0.003f, 0.15f);
        else if (KeyVal(kv, "angle", v)) angle_ = (float)std::atof(v.c_str());
        else if (KeyVal(kv, "speed", v)) speed_ = std::clamp((float)std::atof(v.c_str()), 0.05f, 0.6f);
        else if (KeyVal(kv, "wrap", v)) wrap_ = std::atoi(v.c_str()) != 0;
        else if (KeyVal(kv, "particles", v)) pcount_ = std::clamp(std::atoi(v.c_str()), 0, kMaxParticles);
        else if (KeyVal(kv, "exposure", v)) exps_[view_] = std::clamp((float)std::atof(v.c_str()), 0.2f, 4.0f);
        else if (KeyVal(kv, "buoy", v)) buoy_ = std::clamp((float)std::atof(v.c_str()), -1.0f, 1.0f);
        else if (KeyVal(kv, "wobble", v)) wobble_ = std::clamp((float)std::atof(v.c_str()), 0.0f, 1.0f);
        else if (KeyVal(kv, "vort", v)) vort_ = std::clamp((float)std::atof(v.c_str()), 0.0f, 1.0f);
        else if (KeyVal(kv, "visc", v)) visc_ = std::clamp((float)std::atof(v.c_str()), 0.0f, 1.0f);
        else if (KeyVal(kv, "sharp", v)) sharp_ = std::atoi(v.c_str()) != 0;
        else if (KeyVal(kv, "sharpv", v)) sharpV_ = std::atoi(v.c_str()) != 0;
        else if (KeyVal(kv, "iters", v)) iters_ = std::clamp(std::atoi(v.c_str()), 2, 200);
        else if (KeyVal(kv, "subs", v)) subs_ = std::clamp(std::atoi(v.c_str()), 1, 8);
        else if (KeyVal(kv, "lanes", v)) lanes_ = std::clamp(std::atoi(v.c_str()), 2, 48);
        else if (KeyVal(kv, "overlay", v)) overlay_ = std::atoi(v.c_str()) != 0;
        else if (KeyVal(kv, "colors", v)) { static const char* n[] = { "lanes", "rainbow", "single" }; const int i = Lookup(v, n, 3); if (i >= 0) colorMode_ = i; }
        else if (KeyVal(kv, "probe", v) && Floats(v, f, 2)) { ptrU_ = f[0]; ptrV_ = f[1]; }
        else if (KeyVal(kv, "sponge", v)) sponge_ = std::clamp((float)std::atof(v.c_str()), 0.0f, 0.3f);
        else if (KeyVal(kv, "solver", v)) { static const char* n[] = { "mg", "sor" }; const int i = Lookup(v, n, 2); if (i >= 0) solver_ = i; }
        else if (KeyVal(kv, "cycles", v)) cycles_ = std::clamp(std::atoi(v.c_str()), 1, 6);
        else if (KeyVal(kv, "cpavg", v)) cpAverage_ = std::atoi(v.c_str()) != 0;
        else if (KeyVal(kv, "cprange", v)) cpRange_ = std::clamp((float)std::atof(v.c_str()), 0.25f, 4.0f);
        else if (KeyVal(kv, "log", v)) {   // per-frame statistics as CSV, for verification
            if (log_) std::fclose(log_);
            log_ = nullptr;
            if (fopen_s(&log_, v.c_str(), "w") == 0 && log_) std::fprintf(log_, "t,cd,cl,divrms,divmax,noise,backflow,wakev,gpums\n");
        }
    }
}

// ------------------------------------------------------------------------------------------ settings
void WindTunnel::Settings(Demos::SettingsIO& io)
{
    io.Int("api", api_);
    io.Int("preset", preset_); io.Int("tool", tool_);
    io.Float("brush", brush_); io.Float("size", size_); io.Float("angle", angle_);
    io.Float("aoa", aoa_); io.Float("thick", thick_); io.Float("camber", camber_);
    io.Float("speed", speed_); io.Float("wobble", wobble_); io.Float("visc", visc_); io.Float("vort", vort_);
    io.Float("damp", damp_); io.Float("fade", fade_); io.Float("buoy", buoy_); io.Float("fan", fanStr_); io.Float("tscale", tscale_);
    io.Bool("wrap", wrap_); io.Float("sponge", sponge_);
    io.Int("quality", quality_); io.Int("subs", subs_); io.Int("iters", iters_); io.Float("omega", omega_);
    io.Int("psolver", solver_); io.Int("cycles", cycles_);
    io.Bool("sharp", sharp_); io.Bool("sharpv", sharpV_);
    io.Int("view", view_); io.Int("palette", palette_); io.Bool("rev", reversed_);
    io.Int("cmode", colorMode_); io.Int("lanes", lanes_); io.Float("duty", duty_);
    io.Bool("overlay", overlay_); io.Bool("probe", probeOn_);
    static const char* ek[kViewCount] = { "exp0", "exp1", "exp2", "exp3", "exp4", "exp5", "exp6" };
    for (int i = 0; i < kViewCount; ++i) io.Float(ek[i], exps_[i]);
    io.Bool("cpavg", cpAverage_); io.Float("cprange", cpRange_); io.Float("cptau", cpTau_);
    io.Float("glow", glow_); io.Float("rim", rim_); io.Float("smokein", smokeIn_);
    io.Color("bg", bg_); io.Color("dyecol", dyeCol_);
    io.Int("pcount", pcount_); io.Int("pcol", pcol_);
    io.Float("psize", psize_); io.Float("pgain", pgain_); io.Float("ptrail", ptrail_); io.Float("plife", plife_);
    if (io.Loading()) {
        api_ = std::clamp(api_, 0, 1);
        preset_ = std::clamp(preset_, 0, kPresetCount - 1); tool_ = std::clamp(tool_, 0, kToolCount - 1);
        view_ = std::clamp(view_, 0, kViewCount - 1); palette_ = std::clamp(palette_, 0, Demos::kPaletteCount - 1);
        quality_ = std::clamp(quality_, 0, kQualityCount - 1); subs_ = std::clamp(subs_, 1, 8); iters_ = std::clamp(iters_, 2, 200);
        colorMode_ = std::clamp(colorMode_, 0, 2); pcol_ = std::clamp(pcol_, 0, 2);
        pcount_ = std::clamp(pcount_, 0, kMaxParticles); lanes_ = std::clamp(lanes_, 2, 48);
        cpRange_ = std::clamp(cpRange_, 0.25f, 4.0f); cpTau_ = std::clamp(cpTau_, 0.5f, 20.0f);
        sponge_ = std::clamp(sponge_, 0.0f, 0.3f);
        solver_ = std::clamp(solver_, 0, 1); cycles_ = std::clamp(cycles_, 1, 6);
        speed_ = std::clamp(speed_, 0.05f, 0.6f); omega_ = std::clamp(omega_, 1.0f, 1.98f);
        for (float& e : exps_) e = std::clamp(e, 0.2f, 4.0f);
        palDirty_ = true; presetPending_ = true;
    }
}

// ------------------------------------------------------------------------------------------ stats
void WindTunnel::GetStats(Demos::Stats& s) const
{
    const double ms = xc_.TimerMs(0, timer_);
    char b[64];
    std::snprintf(b, sizeof b, "%.2f", ms);
    s.cards[0] = { "GPU TIME", b, "ms", "GPU time for one frame: all solver substeps, the pressure solve, particles and the final render." };
    s.cards[1] = { "GRID", std::to_string(gw_) + "x" + std::to_string(gh_), "", "Simulation grid. Dye is carried on a finer grid (2x) up to 1024 wide." };
    if (solver_ == kMultigrid) {
        std::snprintf(b, sizeof b, "%.0f", itersPerSec_);
        s.cards[2] = { "SOLVER", b, "V/s", "Multigrid V-cycles per second in the pressure solve." };
    } else {
        std::snprintf(b, sizeof b, "%.1f", itersPerSec_ / 1000.0f);
        s.cards[2] = { "SOLVER", b, "k it/s", "Pressure solver iterations per second (red-black Gauss-Seidel with over-relaxation)." };
    }
    const float U = speed_ * (float)std::max(gw_, 1) * lastDtSub_;
    const float D = (float)std::max(frontalRows_, 1);
    const float nuNum = 0.12f * (sharp_ ? 0.45f : 1.0f) * (sharpV_ ? 0.5f : 1.0f) * U;
    const float nu = std::min(0.24f, visc_ * 20.0f * lastDtSub_) + nuNum + 0.005f;
    const float re = frontalRows_ > 0 ? U * D / nu : 0.0f;
    std::snprintf(b, sizeof b, "%.0f", re);
    s.cards[3] = { "REYNOLDS", frontalRows_ > 0 ? b : "-", "~", "Rough Reynolds number: free-stream speed times obstacle height over the effective viscosity (explicit + numerical)." };
    s.history = (float)ms;
    const char* regime = re <= 0 ? "no obstacle" : re < 10 ? "creeping flow" : re < 45 ? "steady wake" : re < 250 ? "laminar vortex street" : re < 3000 ? "Karman street / transition" : "turbulent wake";
    std::snprintf(b, sizeof b, "Re ~ %.0f  -  %s  -  max %.2fx U", re, regime, maxSpeedRel_);
    s.capsule = b;
    s.subtitle = std::string("Wind tunnel  \xC2\xB7  ") + Demos::ApiName(xc_.G()) + "  \xC2\xB7  " + std::to_string(gw_) + " x " + std::to_string(gh_);
}

// ------------------------------------------------------------------------------------------ UI
void WindTunnel::Ui(Demos::Pane pane)
{
    using namespace Glass;
    const float gap = ImGui::GetStyle().ItemSpacing.x;

    if (pane == kQuick) {
        int sel = preset_;
        if (Demos::ToolPalette("preset", &sel, kPresetGlyph, kPresetTip, kPresetCount, 4)) { presetPending_ = false; SetPreset(sel); }
        const float w = (ImGui::GetContentRegionAvail().x - 3 * gap) / 4;
        if (Button("Undo", false, w)) Undo();
        Tip("Undo the last obstacle edit (Ctrl+Z). Up to 32 steps are kept.");
        ImGui::SameLine();
        if (Button("Redo", false, w)) Redo();
        Tip("Redo an undone edit (Ctrl+Y).");
        ImGui::SameLine();
        if (Button("Clear", false, w)) ClearObstacles();
        Tip("Remove every obstacle (undoable).");
        ImGui::SameLine();
        if (Button("Restart", false, w)) resetPending_ = true;
        Tip("Restart the fluid from rest in the current scene, keeping the obstacles.");
        Demos::ToolPalette("tool", &tool_, kToolGlyph, kToolTip, kToolCount, 5);
        switch (tool_) {
        case kBrush: case kEraser: case kLine: case kFan: case kSmoke:
            SliderFloat(tool_ == kLine ? "Thickness" : "Radius", &brush_, 0.004f, 0.12f, "%.3f", true);
            Tip("Brush radius as a fraction of the window height. The mouse wheel changes it too.");
            break;
        case kWing: case kCylinder: case kCar:
            SliderFloat(tool_ == kCylinder ? "Diameter" : tool_ == kWing ? "Chord" : "Length", &size_, 0.05f, 0.6f, "%.2f", true);
            Tip("Size of the placed shape relative to the window height.");
            break;
        default: break;
        }
        SliderFloat("Speed", &speed_, 0.05f, 0.6f, "%.2f w/s");
        Tip("Free-stream speed in window widths per second. Faster flow means higher Reynolds number and livelier wakes.");
        Demos::ToolPalette("view", &view_, kViewGlyph, kViewTip, kViewCount, 4);
    } else if (pane == kMain) {
        if (Section("DRAW", true)) {
            if (tool_ == kWing) {
                SliderFloat("Angle of attack", &aoa_, -30.0f, 30.0f, "%.1f deg");
                Tip("Nose-up pitch. Lift grows with angle until the flow separates and the wing stalls (around 15 degrees). The mouse wheel rotates the wing.");
                SliderFloat("Thickness", &thick_, 4.0f, 30.0f, "%.0f %%");
                Tip("NACA thickness as a percentage of the chord. Thin wings are fast, thick ones stall gently.");
                SliderFloat("Camber", &camber_, 0.0f, 9.0f, "%.1f %%");
                Tip("NACA camber: how curved the wing's centre line is. More camber means more lift at zero angle.");
            }
            if (tool_ == kRect || tool_ == kEllipse || tool_ == kCar) {
                SliderFloat("Rotation", &angle_, -180.0f, 180.0f, "%.0f deg");
                Tip("Rotation of the shape. The mouse wheel changes it too.");
            }
            if (tool_ == kFan) {
                SliderFloat("Fan strength", &fanStr_, 0.2f, 4.0f, "%.1f");
                Tip("How hard the fan drags the local fluid towards the speed of your mouse movement.");
            }
            if (tool_ == kSmoke) {
                SliderFloat("Smoke in lanes", &smokeIn_, 0.0f, 1.0f, "%.2f");
                Tip("How much smoke density the inflow lanes carry (the Smoke view and buoyancy use it). The Smoke tool adds more by hand.");
            }
            Secondary("Shift or right-click erases. Ctrl = straight line.");
        }
        if (Section("FLOW", true)) {
            SliderFloat("Turbulence", &wobble_, 0.0f, 1.0f, "%.2f");
            Tip("Wobble added to the inflow. A little breaks the symmetry so vortex streets start; a lot makes gusty, turbulent air.");
            SliderFloat("Viscosity", &visc_, 0.0f, 1.0f, "%.2f");
            Tip("Thickens the fluid. High viscosity gives smooth, syrupy, laminar flow with no vortex shedding.");
            ToggleRow("Wrap top / bottom", &wrap_, true, "periodic");
            Tip("Off: solid walls above and below, like a real tunnel. On: the top and bottom edges connect, so the flow is an endless channel.");
            if (More(6)) {
                SliderFloat("Outflow sponge", &sponge_, 0.0f, 0.3f, "%.2f w");
                Tip("Width of the calming zone at the right edge, as a fraction of the window. Vortices fade out there instead of reflecting back. 0 turns it off.");
                SliderFloat("Vorticity", &vort_, 0.0f, 1.0f, "%.2f");
                Tip("Vorticity confinement: puts back the small swirls that numerical damping would smear out. More means crisper, livelier eddies.");
                SliderFloat("Buoyancy", &buoy_, -1.0f, 1.0f, "%+.2f");
                Tip("Smoke is lighter (positive) or heavier (negative) than the surrounding air, so it rises or sinks. Visible in the Smoke view.");
                SliderFloat("Dye fade", &fade_, 0.0f, 1.5f, "%.2f /s");
                Tip("How quickly dye and smoke dissipate. Zero keeps them forever.");
                SliderFloat("Drag", &damp_, 0.0f, 1.0f, "%.2f /s");
                Tip("Global friction that slows the whole flow. Zero is a perfect fluid.");
                SliderFloat("Time scale", &tscale_, 0.1f, 2.0f, "%.2fx");
                Tip("Plays the simulation slower or faster than real time.");
            }
        }
    } else if (pane == kLook) {
        if (Section("VIEW", true)) {
            if (Demos::PalettePicker("pal", &palette_, &reversed_, "Colour palette for the current view.")) palDirty_ = true;
            {
                float& e = exps_[std::clamp(view_, 0, kViewCount - 1)];
                SliderFloat("Intensity", &e, 0.2f, 4.0f, "%.2f", true);
                Tip("Exposure for the current view. Each view remembers its own setting.");
            }
            if (view_ == kVPress) {
                SliderFloat("Cp range", &cpRange_, 0.25f, 4.0f, "+/- %.2f");
                Tip("Pressure coefficient at full colour, the same both ways. Free-stream pressure (Cp 0, measured at the inflow) stays neutral.");
                ToggleRow("Time-averaged Cp", &cpAverage_, true, "mean flow");
                Tip("Shows the mean pressure instead of the instantaneous one, so the steady loading stands out from the passing vortices.");
                if (cpAverage_ && More(1)) {
                    SliderFloat("Averaging time", &cpTau_, 0.5f, 20.0f, "%.1f s");
                    Tip("How much simulated time the average remembers.");
                }
            }
            Demos::ColorRow("Background", bg_, "Colour of the empty tunnel.");
            ToggleRow("Particles overlay", &overlay_, true, "on any view");
            Tip("Draw the tracer particles on top of the current view, not only in the Parts view.");
            ToggleRow("Probe readout", &probeOn_, true, "at cursor");
            Tip("Show the speed and pressure coefficient under the mouse pointer.");
            if (More(2)) {
                SliderFloat("Glow", &glow_, 0.0f, 1.5f, "%.2f");
                Tip("Soft halo around bright dye and smoke.");
                SliderFloat("Rim light", &rim_, 0.0f, 2.0f, "%.2f");
                Tip("Neon edge light on the obstacles.");
            }
        }
        if (Section("DYE", true)) {
            static const char* m[] = { "Lanes", "Rainbow", "Single" };
            Segmented("cmode", &colorMode_, m, 3, 0, "Lanes: separate coloured streaks from the palette. Rainbow: one continuous gradient. Single: all streaks in one colour.");
            SliderInt("Streaks", &lanes_, 3, 40, "%d");
            Tip("Number of dye lanes released at the inlet.");
            if (More(4)) {
                SliderFloat("Streak width", &duty_, 0.1f, 1.0f, "%.2f");
                Tip("How much of each lane is filled with dye. 1.0 touches its neighbours.");
                if (colorMode_ == 2) Demos::ColorRow("Dye colour", dyeCol_, "Colour used in Single mode, and by the Smoke tool.");
                ToggleRow("Sharp dye", &sharp_, true, "MacCormack");
                Tip("MacCormack advection keeps dye filaments thin and crisp instead of smearing. Costs two extra passes on the dye grid.");
                ToggleRow("Sharp velocity", &sharpV_, true, "less smearing");
                Tip("Also uses MacCormack for the velocity field. Reduces numerical viscosity, so wakes shed vortices at a lower resolution.");
            }
        }
        if (Section("PARTICLES", true)) {
            SliderInt("Count", &pcount_, 0, kMaxParticles, "%d", true);
            Tip("Number of GPU tracer particles. Up to a million are advected and drawn every frame.");
            SliderFloat("Brightness", &pgain_, 0.1f, 4.0f, "%.1f", true);
            Tip("How bright each particle is.");
            if (More(4)) {
                SliderFloat("Size", &psize_, 0.4f, 3.0f, "%.1f");
                Tip("Particle footprint on screen.");
                SliderFloat("Trail", &ptrail_, 0.0f, 1.0f, "%.2f");
                Tip("Length of the fading trails.");
                SliderFloat("Lifetime", &plife_, 1.0f, 20.0f, "%.0f s");
                Tip("How long a particle lives before it is released again at the inlet.");
                {
                    static const char* m[] = { "Speed", "Lane", "Vorticity" };
                    Segmented("pcol", &pcol_, m, 3, 0, "What colours the particles: their speed, the lane they started in, or the local vorticity.");
                }
            }
        }
    } else if (pane == kEngine) {
        if (Section("SOLVER", true)) {
            Demos::ApiSelector(c_.gpu12, xc_.G(), &api_);
            static const char* q[] = { "256", "512", "768", "1K", "1.5K", "2K" };
            Segmented("quality", &quality_, q, kQualityCount, 0, "Grid width in cells. Doubling it quadruples the work but resolves much smaller eddies. Changing it keeps your obstacles but restarts the flow.");
            static const char* s[] = { "Multigrid", "Gauss-Seidel" };
            if (Segmented("psolver", &solver_, s, 2, 0, "Pressure solver. Multigrid solves on coarser and coarser grids, so pressure spreads across the whole tunnel every step. Gauss-Seidel moves it one cell per iteration.")) itersPerSec_ = 0;
            Demos::Readout("Residual divergence", "%.1e", divRms_);
            Tip("RMS velocity divergence left after the pressure solve, in units of U per cell. Zero would be perfectly incompressible.");
            if (More(solver_ == kMultigrid ? 2 : 3)) {
                SliderInt("Substeps", &subs_, 1, 8, "%d");
                Tip("Simulation steps per frame. More steps mean a smaller timestep: better accuracy and stability, higher cost.");
                if (solver_ == kMultigrid) {
                    SliderInt("V-cycles", &cycles_, 1, 6, "%d");
                    Tip("Multigrid cycles per step. One is already very close to incompressible; more drives the leftover divergence lower still.");
                } else {
                    SliderInt("Pressure iterations", &iters_, 4, 160, "%d");
                    Tip("Pressure solver iterations per step. Too few leaves the flow slightly compressible: fluid squeezes through walls and speeds look wrong.");
                    SliderFloat("Over-relaxation", &omega_, 1.0f, 1.98f, "%.2f");
                    Tip("SOR factor. 1.0 is plain Gauss-Seidel; values near 1.9 converge several times faster. If the flow gets noisy, back it off.");
                }
            }
        }
        if (Section("PROBE", true)) {
            Demos::Readout("Speed at cursor", "%.2f x U", probeSpeed_);
            Demos::Readout("Pressure Cp", "%+.2f", probeCp_);
            Demos::Readout("Max speed", "%.2f x U", maxSpeedRel_);
            Demos::Readout("Obstacle", "%d cells", obsCells_);
            Demos::Readout("Drag Cd", "%+.2f", cdMean_);
            Tip("Pressure drag on all obstacles over the free-stream dynamic pressure and their frontal height (smoothed).");
            Demos::Readout("Lift Cl", "%+.2f", clMean_);
            Tip("Pressure lift, same scaling; positive is up (smoothed).");
        }
    }
}

} // namespace wt
