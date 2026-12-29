#pragma once
// Audio-reactive "visualizer" scenes in the spirit of the Winamp / Windows Media
// Player plug-ins - but deliberately compute-heavy, all on the GPU via D3D11
// compute shaders: supersampled Julia sets, a raymarched Mandelbulb, a 4D
// rotating Nebulabrot (millions of orbits per frame), an Electric-Sheep style
// fractal flame, and a MilkDrop-style feedback tunnel.
#include <d3d11.h>
#include <wrl/client.h>
#include <atomic>
#include <cstdint>
#include "vis_pack.h"

enum class VisScene : int {
    // Original (0..5)
    Julia = 0,
    Mandelbulb,
    Nebulabrot,
    Flame,
    Tunnel,
    Coaster,
    // Classic (6..15)
    ClassicLissajous,
    ClassicMilkDrop,
    ClassicGeiss,
    ClassicGForce,
    ClassicAlchemy,
    ClassicMagnetosphere,
    ClassicRackEQ,
    ClassicAmiga,
    ClassicWaterfall,
    ClassicMandala,
    // Modern (16..25)
    ModernFerrofluid,
    ModernChladni,
    ModernFluidInk,
    ModernCurlSwarm,
    ModernAurora,
    ModernSynthwave,
    ModernCoral,
    ModernLiquidGlass,
    ModernJellyfish,
    ModernCathedral,
    Count
};
constexpr int kVisSceneCount = (int)VisScene::Count;
static_assert(kVisSceneCount == 26, "expected 26 visualizer scenes");

struct VisSceneInfo {
    const char* name;
    const char* blurb;
    const char* metric;      // what the "work" counter measures
    const char* glyph;       // 2-char badge glyph
    uint32_t    color;       // ImU32 ABGR tint
    VisCategory category;
};
const VisSceneInfo& GetVisScene(VisScene s);

// Everything the scenes react to (filled from the audio analyser each frame).
struct VisInputs {
    float bass = 0, mid = 0, treble = 0, level = 0, beat = 0;
    float flux = 0;
    float centroid = 0.5f;
    float spectrum[64] = {};
    float peakHold[64] = {};
    float waveL[256] = {};
    float waveR[256] = {};
    bool synthetic = true;
    int toneMode = 0;          // 0 = Standard, 1 = AgX Filmic, 2 = HDR Vivid
    float hdrHeadroom = 1.0f;  // 0.6..2.0 highlight punch / headroom
};

class Visualizer {
public:
    // Creates the cheap objects now; the nine shaders compile on a startup worker thread (Startup::Async).
    // Ok() stays false until Finished(); until then the UI shows a "compiling" state.
    bool Init(ID3D11Device* dev, ID3D11DeviceContext* ctx);
    bool Finished() const { return finished_.load(std::memory_order_acquire); }
    void Shutdown();
    // Renders one frame at width x height. quality 0..1 scales supersampling,
    // iteration counts and sample budgets. Returns the frame to display.
    ID3D11ShaderResourceView* Render(VisScene scene, const VisInputs& in, int width, int height, float dt, float quality, float intensity);
    double GpuMs() const { return gpuMs_; }          // last measured GPU time
    double WorkPerFrame() const { return work_; }    // samples/iterations launched last frame
    bool Ok() const { return ok_.load(std::memory_order_acquire); }
    const char* Error() const { return Finished() ? error_ : "compiling shaders..."; }
    void SetToneGrading(int mode, float hdrHeadroom);
    int ToneMode() const { return toneMode_; }
    float HdrHeadroom() const { return hdrHeadroom_; }

private:
    struct Tex {
        Microsoft::WRL::ComPtr<ID3D11Texture2D> t;
        Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> srv;
        Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> uav;
    };
    void CompileShaders();
    bool Resize(int w, int h);
    void ReleaseTargets();
    void Dispatch(ID3D11ComputeShader* cs, int gx, int gy, bool usePrev);
    void ApplyTonePass(int w, int h, int toneMode, float hdrHeadroom);
    void PollTimers();

    Microsoft::WRL::ComPtr<ID3D11Device> dev_;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> ctx_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csJulia_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csBulb_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csDecay_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csBuddha_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csBuddhaResolve_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csFlame_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csFlameResolve_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csTunnel_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csCoaster_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csTone_;
    ClassicVisPack classic_;
    ModernVisPack modern_;
    Microsoft::WRL::ComPtr<ID3D11Buffer> cb_;
    Microsoft::WRL::ComPtr<ID3D11Buffer> toneCb_;
    Microsoft::WRL::ComPtr<ID3D11SamplerState> samp_;
    Tex tex_[2];                     // ping-pong (feedback scenes read the previous frame)
    Microsoft::WRL::ComPtr<ID3D11Buffer> accum_;  // 4 x uint per pixel for the splatting scenes
    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> accumUav_;
    int cur_ = 0, w_ = 0, h_ = 0;
    uint32_t frame_ = 0;
    float time_ = 0;
    float phase_[4] = {};            // audio-advanced phases (smooth, monotonic)
    VisScene lastScene_ = VisScene::Count;
    double coasterS_ = 0;            // position along the rollercoaster track (radians of the closed curve)
    float coasterE_ = 0;             // smoothed music energy

    struct Timer {
        Microsoft::WRL::ComPtr<ID3D11Query> disjoint;
        Microsoft::WRL::ComPtr<ID3D11Query> t0;
        Microsoft::WRL::ComPtr<ID3D11Query> t1;
        bool pending = false;
    };
    Timer timers_[4];
    int timerIdx_ = 0;
    double gpuMs_ = 0, work_ = 0;
    int toneMode_ = 0;
    float hdrHeadroom_ = 1.0f;
    std::atomic<bool> ok_{ false }, finished_{ false };
    const char* error_ = "";
};
