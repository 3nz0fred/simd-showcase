// TEMPLATE demo (dev-only: its id starts with '_', so the picker hides it; start it with --demo=_template).
// Copy this file as the starting point for a new demo: it shows every part of the Demo interface -
// async shader compile, a ping-pong float texture, a palette texture, settings that persist, mouse
// input, a GPU timer and stats for the Throughput panel.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include "demo.h"
#include "demo_gpu.h"
#include "demo_ui.h"
#include "../glass_ui.h"

namespace {

const char* kHlsl = R"(
cbuffer P : register(b0) { float2 res; float time; float speed; float2 mouse; float ripple; float intensity; }
Texture2D<float4> prevTex : register(t0);
Texture2D<float4> palTex  : register(t1);
SamplerState lin : register(s0);
RWTexture2D<float4> outTex : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)res.x || id.y >= (uint)res.y) return;
    float2 uv = (id.xy + 0.5) / res;
    float2 p = (uv - 0.5) * float2(res.x / res.y, 1);
    float t = time * speed;
    float v = sin(p.x * 6 + t) + sin(p.y * 7 - t * 1.3) + sin(length(p) * 9 - t * 2);
    float d = length((uv - mouse) * float2(res.x / res.y, 1));
    v += ripple * sin(d * 60 - time * 8) * exp(-d * 6);
    float k = frac(v * 0.12 + 0.5);
    float3 col = palTex.SampleLevel(lin, float2(k, 0.5), 0).rgb * intensity;
    float3 prev = prevTex[id.xy].rgb;
    outTex[id.xy] = float4(lerp(prev, col, 0.2), 1);   // a little feedback, to show ping-pong use
}
)";

struct Params { float res[2]; float time; float speed; float mouse[2]; float ripple; float intensity; };

class TemplateDemo : public Demos::Demo {
public:
    const Demos::Info& GetInfo() const override
    {
        static const Demos::Info i{ "_template", "Template", "TP", "Developer template: copy this file to start a new demo.", Glass::kTeal };
        return i;
    }
    void Init(const Demos::Context& c) override
    {
        c_ = c;
        cb_.Create(c.dev);
        timer_.Create(c.dev);
        shaders_.Start(c.dev, kHlsl, "template.hlsl", { { "CSMain", &cs_ } });
    }
    void Shutdown() override
    {
        shaders_.Join();
        Demos::SafeRelease(cs_);
        img_.Release(); pal_.Release(); cb_.Release(); timer_.Release();
    }
    bool Ready() const override { return shaders_.Ready(); }
    const char* Status() const override { return shaders_.Failed() ? "Shader compile failed" : "Compiling shaders..."; }

    ID3D11ShaderResourceView* Frame(const Demos::FrameArgs& a) override
    {
        if (!Ready()) return nullptr;
        // Render at a fraction of the window: the "Resolution" setting.
        const int w = std::max(64, (int)(a.width * res_)), h = std::max(64, (int)(a.height * res_));
        if (img_.W() != w || img_.H() != h) { img_.Create(c_.dev, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT); img_.Src().Clear(c_.ctx); }
        if (palDirty_) { Demos::PaletteTexture(c_.dev, c_.ctx, pal_, palette_, reversed_); palDirty_ = false; }
        if (a.input.hover && a.input.down[0]) { mouse_[0] = a.input.u; mouse_[1] = a.input.v; rippleT_ = 1.0f; }
        rippleT_ = std::max(0.0f, rippleT_ - a.dt * 0.7f);
        if (a.paused && !a.refresh) return img_.Src().srv;   // keep the last image

        if (!a.paused) t_ += a.dt;
        Params p{ { (float)w, (float)h }, t_, speed_, { mouse_[0], mouse_[1] }, rippleT_, intensity_ };
        cb_.Update(c_.ctx, p);
        timer_.Begin(c_.ctx);
        Demos::Dispatch(c_.ctx, cs_, { { img_.Src().srv, pal_.srv }, { img_.Dst().uav }, { cb_.buf }, { Demos::LinearClamp(c_.dev) } }, w, h);
        timer_.End(c_.ctx);
        img_.Swap();
        pixels_ = (double)w * h;
        return img_.Src().srv;
    }

    void Ui() override
    {
        Glass::Section("LOOK");
        if (Demos::PalettePicker("pal", &palette_, &reversed_)) palDirty_ = true;
        Glass::SliderFloat("Intensity", &intensity_, 0.2f, 2.0f, "%.2f");
        Glass::Section("MOTION");
        Glass::SliderFloat("Speed", &speed_, 0.0f, 3.0f, "%.2fx");
        Glass::Section("QUALITY");
        Glass::SliderFloat("Resolution", &res_, 0.25f, 1.0f, "%.2fx");
    }
    void Settings(Demos::SettingsIO& io) override
    {
        io.Int("palette", palette_); io.Bool("reversed", reversed_);
        io.Float("intensity", intensity_); io.Float("speed", speed_); io.Float("res", res_);
        if (io.Loading()) { palette_ = std::clamp(palette_, 0, Demos::kPaletteCount - 1); palDirty_ = true; }
    }
    void GetStats(Demos::Stats& s) const override
    {
        const double ms = timer_.Ms();
        char b[32];
        std::snprintf(b, sizeof b, "%.2f", ms); s.cards[0] = { "GPU TIME", b, "ms", "GPU time for the last frame." };
        std::snprintf(b, sizeof b, "%.0f", ms > 0 ? pixels_ / (ms * 1e3) : 0.0); s.cards[1] = { "PIXELS", b, "Mpix/s" };
        s.cards[2] = { "RESOLUTION", std::to_string(img_.W()) + "x" + std::to_string(img_.H()), "" };
        std::snprintf(b, sizeof b, "%.2f", speed_); s.cards[3] = { "SPEED", b, "x" };
        s.history = (float)(ms > 0 ? pixels_ / (ms * 1e3) : 0);
        s.capsule = "Template demo";
        s.subtitle = "Template  \xC2\xB7  D3D11 compute";
    }
    void Reset() override { img_.Src().Clear(c_.ctx); t_ = 0; }
    void Arg(const std::string& kv) override { if (kv.rfind("palette=", 0) == 0) { palette_ = std::atoi(kv.c_str() + 8); palDirty_ = true; } }

private:
    Demos::Context c_;
    Demos::AsyncShaders shaders_;
    ID3D11ComputeShader* cs_ = nullptr;
    Demos::PingPong img_;
    Demos::Tex2D pal_;
    Demos::ConstBuf<Params> cb_;
    Demos::GpuTimer timer_;
    int palette_ = 0; bool reversed_ = false, palDirty_ = true;
    float intensity_ = 1.0f, speed_ = 1.0f, res_ = 1.0f, t_ = 0;
    float mouse_[2] = { 0.5f, 0.5f }, rippleT_ = 0;
    double pixels_ = 0;
};

} // namespace

REGISTER_DEMO(999, "_template", TemplateDemo);
