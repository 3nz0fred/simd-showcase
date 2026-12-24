#pragma once
// Demos mode: self-contained interactive GPU/CPU showpieces (wind tunnel, path tracer, ...).
//
// Each demo is one class implementing Demo, in its own file(s) under src/demos/, registered with
// REGISTER_DEMO at file scope - no central list to edit. The app owns the mode switch, the left
// panel (demo picker + the demo's own Ui()), the Throughput panel (fed by Stats()), settings
// persistence (via Settings()), and draws the SRV returned by Frame() full-screen behind the UI.
//
// Threading: everything here is called on the main thread with the D3D11 immediate context.
// Long work (shader compiles, CPU simulations) may run on other threads, but only the main thread
// touches ctx. Never block the main thread for more than a frame; report "not ready" instead.
#include <d3d11.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../audio_capture.h"
#include "../cpu_features.h"
#include "../glass_ui.h"
#include "imgui.h"

class ThreadPool;

namespace Demos {

class Gpu12;   // demo_gpu12.h

struct Context {
    ID3D11Device* dev = nullptr;
    ID3D11DeviceContext* ctx = nullptr;
    const CpuFeatures* cpu = nullptr;
    ThreadPool* pool = nullptr;     // the app's worker pool (resize-safe; only use it from Frame())
    float dpi = 1.0f;
    Gpu12* gpu12 = nullptr;         // D3D12 path: only for demos whose WantsGpu12() is true; null if unavailable
};

// Mouse/keyboard state for the demo canvas. Only delivered while the pointer is not over a UI panel
// (hover == false otherwise; buttons are then reported released). Coordinates are normalised to the
// whole window: u to the right, v downward, both 0..1, so a demo maps them onto its own grid.
struct Input {
    bool hover = false;               // pointer is over the canvas, not a panel
    float u = 0, v = 0;               // pointer position, 0..1
    float du = 0, dv = 0;             // movement since last frame, in the same units
    float wheel = 0;                  // mouse wheel notches (+ = away from the user)
    bool down[3] = {};                // left, right, middle currently held (and pressed over the canvas)
    bool pressed[3] = {};             // went down this frame
    bool released[3] = {};            // went up this frame
    bool shift = false, ctrl = false, alt = false;
    float aspect = 1.0f;              // window width / height
};

// Which part of the inspector is being drawn: the Quick block at the top, or one of the three tabs.
using Pane = Glass::Pane;

// A rectangle in window pixels.
struct Rect { float x0 = 0, y0 = 0, x1 = 0, y1 = 0; };

struct FrameArgs {
    float dt = 0;                     // seconds since last frame (clamped to 0.1)
    double time = 0;                  // seconds since the app started
    bool paused = false;              // the big pause button: don't advance the simulation, keep the GPU idle
    bool refresh = false;             // the user just touched a setting or the canvas: while paused, redraw the
                                      // current state (no time step) so the change shows; otherwise ignore it
    int width = 0, height = 0;        // window size in pixels; render at or below this (your own quality/resolution setting)
    Input input;
    Rect safe;                        // the part of the window not covered by the UI
    AudioBands audio;                 // live audio analysis (bass/mid/treble/beat/level 0..~1.5; spectrum[64]); optional use
};

// Four big-number cards plus extras for the Throughput panel.
struct Card { const char* label = ""; std::string value; const char* unit = ""; const char* tip = nullptr; };
struct Stats {
    Card cards[4];
    float history = 0;                // one sample per frame for the area chart (e.g. the first card's value)
    std::string capsule;              // short status line under the chart, e.g. "Re = 420  -  vortex street"
    std::string subtitle;             // panel subtitle, e.g. "Wind tunnel  -  D3D11 compute  -  512 x 256"
};

// Bidirectional settings visitor: the same Settings() function saves and loads. Keys are short ASCII
// identifiers, unique within one demo. Values persist in the ImGui ini under [SimdShowcase][Demo:<id>].
class SettingsIO {
public:
    virtual ~SettingsIO() = default;
    virtual void Float(const char* key, float& v) = 0;
    virtual void Int(const char* key, int& v) = 0;
    virtual void Bool(const char* key, bool& v) = 0;
    virtual void Color(const char* key, float rgb[3]) = 0;
    virtual bool Loading() const = 0;
};

struct Info {
    const char* id;          // stable, lowercase, used for --demo=<id> and settings, e.g. "windtunnel"
    const char* name;        // "Wind Tunnel"
    const char* glyph;       // 1-3 chars for the picker tile, e.g. "WT"
    const char* blurb;       // one sentence for the picker tooltip
    ImU32 accent;            // tile / panel accent colour
};

class Demo {
public:
    virtual ~Demo() = default;
    virtual const Info& GetInfo() const = 0;

    // Called once, the first time the demo is shown. Create resources; start shader compiles on a
    // background thread (see demo_gpu.h AsyncShaders) rather than blocking.
    virtual void Init(const Context& c) = 0;
    virtual void Shutdown() = 0;
    // False while shaders compile etc. The app shows Status() instead of the image meanwhile.
    virtual bool Ready() const = 0;
    virtual const char* Status() const { return "Compiling shaders..."; }

    // Simulate (unless args.paused) and render. Return the image to show full-screen (any size; it is
    // stretched to the window), or nullptr to keep showing the previous one.
    virtual ID3D11ShaderResourceView* Frame(const FrameArgs& args) = 0;

    // Draw the controls of one pane inside the app's inspector (fixed width ~23 em). Use the Glass:: widgets
    // (glass_ui.h) and Glass::Tip(); group with Glass::Section(name, open) and put advanced controls behind
    // one Glass::More(n) per section. Quick holds at most 8 everyday controls. The app does the layout.
    // A demo that only overrides Ui() shows everything in the Main tab.
    virtual void Ui(Pane pane) { if (pane == Glass::kMain) Ui(); }
    virtual void Ui() {}
    // Labels and insets drawn over the image, every frame whether or not the controls are on screen.
    // Draw on the background draw list, inside `safe`.
    virtual void Overlay(const Rect& safe) { (void)safe; }
    // Visit every persistent setting (both directions). Called after Init() to load, and on save.
    virtual void Settings(SettingsIO& io) = 0;
    virtual void GetStats(Stats& out) const = 0;

    virtual bool WantsGpu12() const { return false; }    // true: create the shared D3D12 device before Init()
    virtual void Reset() {}                              // the panel's Reset button / R key
    virtual void Arg(const std::string& kv) { (void)kv; } // --demoarg=key=value (repeatable): for scripted screenshots/tests
};

using Factory = std::unique_ptr<Demo> (*)();
struct Registration { int order; const char* id; Factory make; };
// Called by REGISTER_DEMO; the list is sorted by order (1 = first in the picker).
int Register(int order, const char* id, Factory make);
const std::vector<Registration>& Registry();

} // namespace Demos

#define DEMOS_CAT2(a, b) a##b
#define DEMOS_CAT(a, b) DEMOS_CAT2(a, b)
// At file scope in the demo's .cpp:  REGISTER_DEMO(1, "windtunnel", WindTunnelDemo);
#define REGISTER_DEMO(order, id, Class) \
    static const int DEMOS_CAT(kDemoReg_, Class) = ::Demos::Register(order, id, []() -> std::unique_ptr<::Demos::Demo> { return std::make_unique<Class>(); })
