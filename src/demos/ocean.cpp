// Ocean demo: a Tessendorf-style FFT ocean on D3D11 compute (JONSWAP wind-sea + swell spectrum, three
// cascades at different tile sizes, radix-2 Stockham FFTs in groupshared memory, choppy displacement,
// Jacobian foam that accumulates and decays) rendered as a projected-grid mesh with an analytic
// time-of-day sky (sun, moon, stars, clouds), Fresnel reflection, subsurface tint, sun/moon glints,
// bloom and ACES tone mapping.
//
// Per frame: for each cascade  spectrum(k,t) -> 4 packed complex 2D FFTs (rows then columns) ->
// finalize (displacement + slopes + Jacobian foam, mip chain) ;  then sky + water draw, bloom, tonemap.
#include <d3dcompiler.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "demo.h"
#include "demo_gpu.h"
#include "demo_gpu12.h"
#include "demo_shaders.h"
#include "demo_ui.h"
#include "../glass_ui.h"
#include "../shader_cache.h"

namespace {

using Demos::SafeRelease;
constexpr float kPi = 3.14159265359f;
constexpr float kG = 9.81f;
constexpr int kMaxCascades = 3;
constexpr float kTileRatio[kMaxCascades] = { 1.0f, 0.234f, 0.0537f };
constexpr float kLoopSeconds = 300.0f;

// Must match the HLSL cbuffer P exactly.
struct Params {
    uint32_t N; float L, kLo, kHi;
    float wind, windDir, alpha, wp;
    float gam, spreadS, swellAmp, swellDir;
    float swellWp, swellS, ampScale, time;
    float lambda, dt, foamGain, foamDecay;
    uint32_t seed, cascade; float foamThr, windNorm;
    float swellNorm, hsRef, maxDist, lodBias;
    float camPos[3], tanH;
    float camR[3], aspect;
    float camU[3], nearZ;
    float camF[3], farZ;
    float sunDir[3], sunI;
    float sunCol[3], exposure;
    float moonDir[3], moonI;
    float zenCol[3], horFall;
    float horCol[3], fogDen;
    float glowCol[3], starVis;
    float waterCol[3], sssAmt;
    float scatCol[3], foamAmt;
    float tileL[4];
    float gridInfo[4];
    float cloud[4];
    float misc[4];
    float res[4];
    float dirv[4];
    float sky2[4];
    float gridExt[4];
    float postParams[4];
};

// A texture with a full mip chain: SRV (all mips), UAV (mip 0). GenerateMips() after writing mip 0.
struct MipTex {
    ID3D11Texture2D* tex = nullptr;
    ID3D11ShaderResourceView* srv = nullptr;
    ID3D11UnorderedAccessView* uav = nullptr;
    int n = 0;
    bool Create(ID3D11Device* dev, int size, DXGI_FORMAT fmt)
    {
        Release();
        n = size;
        D3D11_TEXTURE2D_DESC d = {};
        d.Width = d.Height = (UINT)size; d.MipLevels = 0; d.ArraySize = 1; d.Format = fmt;
        d.SampleDesc.Count = 1; d.Usage = D3D11_USAGE_DEFAULT;
        d.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_RENDER_TARGET;
        d.MiscFlags = D3D11_RESOURCE_MISC_GENERATE_MIPS;
        if (FAILED(dev->CreateTexture2D(&d, nullptr, &tex))) { Release(); return false; }
        if (FAILED(dev->CreateShaderResourceView(tex, nullptr, &srv)) || FAILED(dev->CreateUnorderedAccessView(tex, nullptr, &uav))) { Release(); return false; }
        return true;
    }
    void Release() { SafeRelease(uav); SafeRelease(srv); SafeRelease(tex); n = 0; }
};

// The same mipped texture on whichever API is running the frame.
struct XMip {
    MipTex a; Demos::Res12 b;
    Demos::XRef Ref() const
    {
        Demos::XRef x; x.srv = a.srv; x.uav = a.uav; x.r = const_cast<Demos::Res12*>(&b); return x;
    }
};

// Compiles vertex / pixel shaders on a background thread (through the app's shader cache), and builds the
// two D3D12 raster pipelines (from DXIL) when that path exists.
class AsyncGfx {
public:
    struct Entry { const char* entry; bool vertex; void** out; };
    ~AsyncGfx() { Join(); }
    void Start(ID3D11Device* dev, Demos::Gpu12* g, std::string src, std::vector<Entry> entries, ID3D12PipelineState** water, ID3D12PipelineState** sky)
    {
        Join(); done_ = false; ok_ = false; done12_ = false; ok12_ = false;
        th_ = std::thread([this, dev, g, src = std::move(src), entries = std::move(entries), water, sky] {
            if (g) {
                namespace Sh = Demos::Shaders;
                const Sh::Blob vw = Sh::Dxil("ocean", "VSWater"), pw = Sh::Dxil("ocean", "PSWater"), vs = Sh::Dxil("ocean", "VSSky"), ps = Sh::Dxil("ocean", "PSSky");
                *water = g->GraphicsPso(vw.data, vw.size, pw.data, pw.size, DXGI_FORMAT_R16G16B16A16_FLOAT, true);
                *sky = g->GraphicsPso(vs.data, vs.size, ps.data, ps.size, DXGI_FORMAT_R16G16B16A16_FLOAT, false);
                ok12_ = *water && *sky;
            }
            done12_.store(true, std::memory_order_release);
            bool ok = true; std::string err;
            for (const Entry& e : entries) {
                ID3DBlob* blob = nullptr; ID3DBlob* log = nullptr;
                HRESULT hr = ShaderCache::CompileHlsl(src.data(), src.size(), "ocean.hlsl", e.entry, e.vertex ? "vs_5_0" : "ps_5_0",
                                                      D3DCOMPILE_OPTIMIZATION_LEVEL3, &blob, &log);
                if (FAILED(hr) || !blob) {
                    ok = false; err += std::string(e.entry) + ": " + (log ? std::string((const char*)log->GetBufferPointer(), log->GetBufferSize()) : "compile failed") + "\n";
                } else if (e.vertex) {
                    if (FAILED(dev->CreateVertexShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, (ID3D11VertexShader**)e.out))) ok = false;
                } else {
                    if (FAILED(dev->CreatePixelShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, (ID3D11PixelShader**)e.out))) ok = false;
                }
                SafeRelease(log); SafeRelease(blob);
            }
            { std::lock_guard<std::mutex> l(mu_); err_ = err; }
            ok_ = ok; done_.store(true, std::memory_order_release);
        });
    }
    bool Ready() const { return done_.load(std::memory_order_acquire) && ok_; }
    bool Failed() const { return done_.load(std::memory_order_acquire) && !ok_; }
    bool Done12() const { return done12_.load(std::memory_order_acquire); }
    bool Ready12() const { return Done12() && ok12_; }
    void Join() { if (th_.joinable()) th_.join(); }
private:
    std::thread th_; std::atomic<bool> done_{ false }, done12_{ false }; bool ok_ = false, ok12_ = false; std::mutex mu_; std::string err_;
};

float Sat(float x) { return std::clamp(x, 0.0f, 1.0f); }
float Smooth(float a, float b, float x) { const float t = Sat((x - a) / (b - a)); return t * t * (3 - 2 * t); }
float Lerp(float a, float b, float t) { return a + (b - a) * t; }

float Jonswap(float w, float wpk, float al, float g)
{
    const float sg = w <= wpk ? 0.07f : 0.09f;
    const float r = std::exp(-(w - wpk) * (w - wpk) / (2 * sg * sg * wpk * wpk));
    return al * kG * kG / std::pow(w, 5.0f) * std::exp(-1.25f * std::pow(wpk / w, 4.0f)) * std::pow(g, r);
}
float SpreadNorm(float s)
{
    double sum = 0; const int n = 720;
    for (int i = 0; i < n; ++i) { const double th = -kPi + (i + 0.5) * 2 * kPi / n; sum += std::pow(std::max(0.0, std::cos(0.5 * th)), 2.0 * s); }
    return (float)(1.0 / (sum * 2 * kPi / n));
}

struct SkyKey { float e; float zen[3]; float hor[3]; };
const SkyKey kSkyKeys[] = {
    { -90, { 0.0008f, 0.0014f, 0.0045f }, { 0.0020f, 0.0030f, 0.0075f } },
    { -18, { 0.0008f, 0.0014f, 0.0045f }, { 0.0020f, 0.0030f, 0.0075f } },
    { -9,  { 0.004f, 0.008f, 0.030f },    { 0.030f, 0.025f, 0.060f } },
    { -4,  { 0.020f, 0.040f, 0.140f },    { 0.350f, 0.160f, 0.200f } },
    { 0,   { 0.050f, 0.100f, 0.340f },    { 0.950f, 0.420f, 0.260f } },
    { 5,   { 0.100f, 0.200f, 0.550f },    { 1.000f, 0.600f, 0.400f } },
    { 12,  { 0.160f, 0.320f, 0.720f },    { 0.850f, 0.760f, 0.720f } },
    { 25,  { 0.200f, 0.400f, 0.850f },    { 0.680f, 0.820f, 0.960f } },
    { 90,  { 0.180f, 0.380f, 0.850f },    { 0.620f, 0.780f, 0.950f } },
};

class OceanDemo : public Demos::Demo {
public:
    const Demos::Info& GetInfo() const override
    {
        static const Demos::Info i{ "ocean", "Ocean", "OC",
            "A real FFT ocean: Tessendorf spectral waves in three cascades on GPU compute, choppy crests, Jacobian foam, and a dawn-to-night sky with sun, moon, stars and clouds.",
            IM_COL32(62, 170, 255, 255) };
        return i;
    }

    bool WantsGpu12() const override { return true; }

    void Init(const Demos::Context& c) override
    {
        c_ = c;
        xc_.Init(c);
        ok_ = cb_.Create(c.dev);
        timerSim_.Create(c.dev); timerGfx_.Create(c.dev);
        cs_.Start(c.dev, c.gpu12, "ocean", {
            { "CSSpectrum", &kSpectrum_ }, { "CSFFTH", &kFftH_ }, { "CSFFTV", &kFftV_ }, { "CSFinalize", &kFinal_ },
            { "CSDown", &kDown_ }, { "CSBlur", &kBlur_ }, { "CSPost", &kPost_ } });
        gfx_.Start(c.dev, c.gpu12, Demos::Shaders::Source("ocean"), {
            { "VSWater", true, (void**)&vsWater_ }, { "PSWater", false, (void**)&psWater_ },
            { "VSSky", true, (void**)&vsSky_ }, { "PSSky", false, (void**)&psSky_ } }, &psoWater_, &psoSky_);
        D3D11_RASTERIZER_DESC rd = {}; rd.FillMode = D3D11_FILL_SOLID; rd.CullMode = D3D11_CULL_NONE; rd.DepthClipEnable = TRUE;
        c.dev->CreateRasterizerState(&rd, &rs_);
        D3D11_DEPTH_STENCIL_DESC dd = {}; dd.DepthEnable = TRUE; dd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL; dd.DepthFunc = D3D11_COMPARISON_LESS;
        c.dev->CreateDepthStencilState(&dd, &dsOn_);
        dd.DepthEnable = FALSE; c.dev->CreateDepthStencilState(&dd, &dsOff_);
        D3D11_SAMPLER_DESC sd = {}; sd.Filter = D3D11_FILTER_ANISOTROPIC; sd.MaxAnisotropy = 8;
        sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_WRAP; sd.MaxLOD = D3D11_FLOAT32_MAX;
        c.dev->CreateSamplerState(&sd, &sampWrap_);
        if (!rs_ || !dsOn_ || !dsOff_ || !sampWrap_) ok_ = false;
    }

    void Shutdown() override
    {
        cs_.Join(); gfx_.Join();
        log_.Flush("ocean", Demos::ApiName(xc_.G()));
        ReleaseSim(); ReleaseTargets();
        for (Demos::XKernel* k : { &kSpectrum_, &kFftH_, &kFftV_, &kFinal_, &kDown_, &kBlur_, &kPost_ }) Demos::XShaders::Release(*k);
        SafeRelease(psoWater_); SafeRelease(psoSky_);
        SafeRelease(vsWater_); SafeRelease(psWater_); SafeRelease(vsSky_); SafeRelease(psSky_);
        SafeRelease(rs_); SafeRelease(dsOn_); SafeRelease(dsOff_); SafeRelease(sampWrap_);
        xc_.Shutdown();
        cb_.Release(); timerSim_.Release(); timerGfx_.Release();
    }

    bool Ready() const override
    {
        if (!ok_) return false;
        if (Want12()) {
            if (!cs_.Done12() || !gfx_.Done12()) return false;
            if (cs_.Ready12() && gfx_.Ready12()) return true;
        }
        return cs_.Ready11() && gfx_.Ready();
    }
    const char* Status() const override
    {
        if (!ok_) return "GPU resource creation failed";
        if (cs_.Failed11() || gfx_.Failed()) return "Shader compile failed";
        if (failed_) return "GPU resource creation failed (try a smaller FFT size)";
        return "Compiling shaders...";
    }

    // ------------------------------------------------------------------------------------------ frame
    ID3D11ShaderResourceView* Frame(const Demos::FrameArgs& a) override
    {
        if (!Ready() || failed_) return nullptr;
        const float scale = std::clamp(resScale_, 0.4f, 1.6f);
        const int w = std::clamp((int)(a.width * scale), 160, 3840), h = std::clamp((int)(a.height * scale), 90, 2160);
        const int n = 128 << std::clamp(fftIdx_, 0, 2);

        // Pick the API for this frame. Switching (or losing the D3D12 device) rebuilds the resources.
        Demos::Gpu12* want = Want12() && cs_.Ready12() && gfx_.Ready12() ? c_.gpu12 : nullptr;
        if (want != xc_.G()) SwitchApi(want);
        if (!EnsureTargets(w, h) || !EnsureSim(n)) {
            if (!xc_.D3D12()) { failed_ = true; return nullptr; }
            api_ = 0; SwitchApi(nullptr);   // D3D12 could not allocate: fall back rather than fail
            if (!EnsureTargets(w, h) || !EnsureSim(n)) { failed_ = true; return nullptr; }
        }

        // camera input
        const float aspect = (float)w / (float)h;
        const float fovV = fov_ * kPi / 180.0f;
        if (a.input.hover && a.input.down[0]) {
            yaw_ -= a.input.du * (2.0f * std::atan(std::tan(fovV * 0.5f) * aspect)) * 180.0f / kPi;
            pitch_ -= a.input.dv * fov_;
            pitch_ = std::clamp(pitch_, -85.0f, 70.0f);
        }
        if (a.input.hover && a.input.wheel != 0) height_ = std::clamp(height_ * std::pow(1.12f, -a.input.wheel), 1.5f, 400.0f);

        if (a.paused && !a.refresh && !redraw_) return out_.Srv();

        const float dt = a.paused || freeze_ ? 0.0f : std::min(a.dt, 0.1f);
        simT_ += dt * timeScale_;
        animT_ += dt;
        if (todAnim_) { tod_ += dt * todRate_ / 60.0f; if (tod_ >= 24.0f) tod_ -= 24.0f; }
        cloudOff_[0] += dt * cloudSpeed_ * 0.0016f; cloudOff_[1] += dt * cloudSpeed_ * 0.0007f;

        Params p = {};
        FillParams(p, w, h, aspect, dt);

        // ---- ocean simulation
        if (!xc_.Begin()) return out_.Srv();   // device lost: the next frame runs on D3D11
        if (slopeClear_) { ClearSlopes(); slopeClear_ = false; }
        xc_.TimerBegin(0, timerSim_);
        const int nc = std::clamp(cascades_, 1, kMaxCascades);
        for (int c = 0; c < nc; ++c) {
            SetCascade(p, c, nc, n);
            const UINT nn = (UINT)n;
            xc_.Run(kSpectrum_, {}, { fftA_ }, &p, sizeof p, (nn + 7) / 8, (nn + 7) / 8, 1, { Demos::LinearClamp(c_.dev) });
            xc_.Run(kFftH_, { fftA_ }, { fftB_ }, &p, sizeof p, 1, 4 * nn);
            xc_.Run(kFftV_, { fftB_ }, { fftA_ }, &p, sizeof p, nn, 4);
            const int prev = slopeCur_[c], next = prev ^ 1;
            xc_.Run(kFinal_, { fftA_, slope_[c][prev].Ref() }, { disp_[c].Ref(), slope_[c][next].Ref() }, &p, sizeof p, (nn + 7) / 8, (nn + 7) / 8);
            slopeCur_[c] = next;
            Mips(disp_[c]);
            Mips(slope_[c][next]);
        }
        xc_.TimerEnd(0, timerSim_);

        // ---- render
        xc_.TimerBegin(1, timerGfx_);
        Render(p, w, h, nc);
        xc_.TimerEnd(1, timerGfx_);
        xc_.End();
        log_.Add(xc_.TimerMs(0, timerSim_) + xc_.TimerMs(1, timerGfx_));
        redraw_ = false;
        frames_++;
        return out_.Srv();
    }

    // ------------------------------------------------------------------------------------------ UI
    void Ui(Demos::Pane pane) override
    {
        if (pane == Glass::kQuick) {
            {
                static const char* const names[] = { "Calm", "Breezy", "Storm", "Dusk", "Night" };
                int sel = -1;
                if (Glass::Segmented("preset", &sel, names, 5, 0, "One-click looks: sets wind, waves, foam, sky, time of day and camera together. Everything can still be tweaked afterwards.") && sel >= 0) ApplyPreset(sel);
            }
            Glass::SliderFloat("Time of day", &tod_, 0.0f, 24.0f, "%.1f h");
            Glass::Tip("Sun and moon position: 6 h sunrise, 12 h noon, 18 h sunset, 0 h midnight. The sky colours, sun colour, stars, moon and moonlit glints all follow.");
            Glass::SliderFloat("Wind speed", &wind_, 1.0f, 35.0f, "%.1f m/s");
            Glass::Tip("Wind speed 10 m above the sea. Sets the wave-height spectrum (JONSWAP): bigger wind builds longer, taller waves. 3 m/s is a glassy swell, 25+ m/s a storm.");
            Glass::SliderFloat("Wave height", &waveScale_, 0.2f, 3.0f, "%.2fx");
            Glass::Tip("Overall amplitude multiplier on top of what the wind produces.");
            Glass::SliderFloat("Exposure", &exposure_, 0.3f, 3.0f, "%.2fx");
            Glass::Tip("Overall brightness before tone mapping.");
        } else if (pane == Glass::kMain) {
            if (Glass::Section("WAVES", true)) {
                Glass::SliderFloat("Wind direction", &windDeg_, 0.0f, 360.0f, "%.0f deg");
                Glass::Tip("Direction the waves travel (0 = away from the default camera, 180 = toward it).");
                Glass::SliderFloat("Choppiness", &chop_, 0.0f, 2.0f, "%.2f");
                Glass::Tip("Horizontal displacement: pinches the crests sharp and rounds the troughs. 0 is smooth sine-like water; above ~1.5 the surface starts to fold over itself.");
                if (Glass::More(5)) {
                    Glass::SliderFloat("Swell", &swell_, 0.0f, 1.0f, "%.2f");
                    Glass::Tip("Amount of long, orderly swell from a distant storm, mixed with the local wind sea.");
                    Glass::SliderFloat("Swell direction", &swellDeg_, -180.0f, 180.0f, "%.0f deg");
                    Glass::Tip("Swell direction relative to the wind. Non-zero values make the cross-hatched, confused sea you see in real life.");
                    Glass::SliderFloat("Directionality", &spread_, 0.0f, 1.0f, "%.2f");
                    Glass::Tip("How tightly the waves line up with the wind. Low gives a choppy, multi-directional sea; high gives neat parallel ridges.");
                    Glass::SliderFloat("Fetch", &fetch_, 10.0f, 1000.0f, "%.0f km", true);
                    Glass::Tip("How far the wind has blown over open water. A longer fetch lets the sea mature into bigger, longer waves for the same wind speed.");
                    Glass::SliderFloat("Wave speed", &timeScale_, 0.0f, 2.5f, "%.2fx");
                    Glass::Tip("Time scale for the whole sea. 0 freezes it, which is useful for taking a picture.");
                }
            }
            if (Glass::Section("FOAM", true)) {
                Glass::SliderFloat("Foam amount", &foam_, 0.0f, 2.0f, "%.2f");
                Glass::Tip("How readily crests break. Foam appears where the surface is squeezed (a negative Jacobian) and needs some Choppiness to form.");
                if (Glass::More(1)) {
                    Glass::SliderFloat("Foam persistence", &foamDecay_, 0.1f, 2.5f, "%.2f");
                    Glass::Tip("How long foam lingers before it fades: low values leave long trailing streaks, high values make short flashes.");
                }
            }
        } else if (pane == Glass::kLook) {
            if (Glass::Section("SKY", true)) {
                Glass::ToggleRow("Animate time", &todAnim_);
                Glass::Tip("Lets the day cycle run by itself.");
                if (todAnim_) { Glass::SliderFloat("Day speed", &todRate_, 0.2f, 12.0f, "%.1f h/min"); Glass::Tip("How many in-game hours pass each real minute."); }
                Glass::SliderFloat("Clouds", &cloudCover_, 0.0f, 1.0f, "%.2f");
                Glass::Tip("Cloud cover from clear to a full overcast. Heavy cover also dims the sun and greys the sky.");
                if (Glass::More(3)) {
                    Glass::SliderFloat("Sun azimuth", &sunAz_, -180.0f, 180.0f, "%.0f deg");
                    Glass::Tip("Compass direction of the sun (0 = straight ahead at the default camera). Moves the glitter path across the water.");
                    Glass::SliderFloat("Cloud speed", &cloudSpeed_, 0.0f, 6.0f, "%.1fx");
                    Glass::Tip("How fast the cloud layer drifts.");
                    Glass::SliderFloat("Haze", &haze_, 0.0f, 3.0f, "%.2fx");
                    Glass::Tip("Distance fog: pulls the far water toward the horizon colour. Lower is crisper, higher is moodier.");
                }
            }
            if (Glass::Section("WATER", true)) {
                Demos::ColorRow("Water colour", waterCol_, "Deep-water body colour, lit by the sky.");
                Demos::ColorRow("Scatter colour", scatCol_, "Colour of sunlight scattered through thin crests (the glowing turquoise).");
                if (Glass::More(3)) {
                    Glass::SliderFloat("Subsurface", &sss_, 0.0f, 3.0f, "%.2f");
                    Glass::Tip("Strength of light glowing through the wave crests when the sun is behind them.");
                    Glass::SliderFloat("Glint", &glint_, 0.0f, 3.0f, "%.2f");
                    Glass::Tip("Strength of the sun and moon glitter on the surface.");
                    Glass::SliderFloat("Roughness", &rough_, 0.0f, 0.3f, "%.2f");
                    Glass::Tip("Extra microscopic roughness: widens and softens the glitter path.");
                }
            }
            if (Glass::Section("CAMERA", true)) {
                Glass::ToggleRow("Auto drift", &drift_);
                Glass::Tip("Slowly sails the camera forward and sways the view. Dragging still steers it.");
                Glass::SliderFloat("Height", &height_, 1.5f, 120.0f, "%.1f m", true);
                Glass::Tip("Camera height above the mean sea level (mouse wheel changes it too). Drag on the canvas to look around.");
                Glass::SliderFloat("Field of view", &fov_, 35.0f, 100.0f, "%.0f deg");
                Glass::Tip("Vertical field of view.");
                if (Glass::More(1)) {
                    Glass::SliderFloat("Look up/down", &pitch_, -85.0f, 70.0f, "%.0f deg");
                    Glass::Tip("Camera pitch. Dragging on the canvas changes this and the heading.");
                }
                Glass::Secondary("Drag to look  -  wheel: camera height");
            }
            if (Glass::Section("TONEMAPPING & EXPOSURE", true)) {
                static const char* const kToneNames[3] = { "ACES", "AgX", "HDR" };
                if (Glass::Segmented("tonemap", &tonemap_, kToneNames, 3, 0,
                    "ACES: punchy filmic curve. AgX: preserves saturated hues in sun glints & sunset sky. HDR: extended highlight shoulder for wider specular headroom.")) {
                    redraw_ = true;
                }
                if (Glass::SliderFloat("Highlight shoulder", &shoulder_, 0.5f, 2.5f, "%.2fx")) redraw_ = true;
                Glass::Tip("Highlight compression knee / headroom. Higher values retain more detail and colour in sun glitter and bright sky gradients.");
                Glass::ToggleRow("Auto exposure", &autoExp_);
                Glass::Tip("Brightens the scene automatically as the sun sets so night and twilight stay readable.");
                if (Glass::More(2)) {
                    Glass::SliderFloat("Glow", &glow_, 0.0f, 2.0f, "%.2f");
                    Glass::Tip("Bloom around the sun, moon and bright glints.");
                    Glass::SliderFloat("Saturation", &sat_, 0.5f, 1.5f, "%.2f");
                    Glass::Tip("Colour intensity of the final image.");
                }
            }
        } else if (pane == Glass::kEngine) {
            if (Glass::Section("QUALITY", true)) {
                Demos::ApiSelector(c_.gpu12, xc_.G(), &api_);
                {
                    static const char* const sizes[] = { "128", "256", "512" };
                    if (Glass::Segmented("fft", &fftIdx_, sizes, 3, 0, "FFT grid size per cascade. 512 resolves the finest ripples; 128 is for slow GPUs. Cost grows about 4x per step.")) {}
                    Glass::SliderInt("Cascades", &cascades_, 1, 3, "%d");
                    Glass::Tip("Number of FFT tiles at different scales (big swell / mid waves / fine ripples). More cascades add detail and hide tiling.");
                }
                Glass::SliderFloat("Resolution", &resScale_, 0.5f, 1.5f, "%.2fx");
                Glass::Tip("Render resolution relative to the window. Above 1x supersamples to smooth shimmering glints.");
                if (Glass::More(1)) {
                    Glass::SliderInt("Mesh density", &meshCells_, 192, 1536, "%d");
                    Glass::Tip("Number of water-grid cells across the screen. More cells give sharper crests at the cost of vertex work.");
                }
            }
        }
    }

    void Settings(Demos::SettingsIO& io) override
    {
        io.Float("tod", tod_); io.Bool("todAnim", todAnim_); io.Float("todRate", todRate_); io.Float("sunAz", sunAz_);
        io.Float("clouds", cloudCover_); io.Float("cloudSpeed", cloudSpeed_); io.Float("haze", haze_);
        io.Float("wind", wind_); io.Float("windDeg", windDeg_); io.Float("waveScale", waveScale_); io.Float("chop", chop_);
        io.Float("swell", swell_); io.Float("swellDeg", swellDeg_); io.Float("spread", spread_); io.Float("fetch", fetch_);
        io.Float("timeScale", timeScale_);
        io.Float("foam", foam_); io.Float("foamDecay", foamDecay_);
        io.Color("waterCol", waterCol_); io.Color("scatCol", scatCol_);
        io.Float("sss", sss_); io.Float("glint", glint_); io.Float("rough", rough_);
        io.Bool("drift", drift_); io.Float("height", height_); io.Float("yaw", yaw_); io.Float("pitch", pitch_); io.Float("fov", fov_);
        io.Float("exposure", exposure_); io.Bool("autoExp", autoExp_); io.Float("glow", glow_); io.Float("sat", sat_);
        io.Int("tonemap", tonemap_); io.Float("shoulder", shoulder_);
        io.Int("api", api_); io.Int("fft", fftIdx_); io.Int("cascades", cascades_); io.Float("res", resScale_); io.Int("mesh", meshCells_);
        if (io.Loading()) {
            api_ = std::clamp(api_, 0, 1);
            tonemap_ = std::clamp(tonemap_, 0, 2); shoulder_ = std::clamp(shoulder_, 0.5f, 2.5f);
            fftIdx_ = std::clamp(fftIdx_, 0, 2); cascades_ = std::clamp(cascades_, 1, 3);
            resScale_ = std::clamp(resScale_, 0.5f, 1.5f); meshCells_ = std::clamp(meshCells_, 192, 1536);
            height_ = std::clamp(height_, 1.5f, 400.0f); pitch_ = std::clamp(pitch_, -85.0f, 70.0f);
        }
    }

    void GetStats(Demos::Stats& s) const override
    {
        char b[48];
        const double sim = xc_.TimerMs(0, timerSim_), gfx = xc_.TimerMs(1, timerGfx_), tot = sim + gfx;
        const int n = 128 << std::clamp(fftIdx_, 0, 2), nc = std::clamp(cascades_, 1, kMaxCascades);
        std::snprintf(b, sizeof b, "%.2f", tot); s.cards[0] = { "GPU TIME", b, "ms", "GPU time for the whole frame: FFT simulation plus drawing." };
        const double mpts = sim > 0 ? (double)nc * 4.0 * n * n / (sim * 1e3) : 0.0;
        std::snprintf(b, sizeof b, "%.0f", mpts); s.cards[1] = { "FFT RATE", b, "Mpts/s", "Throughput of the ocean simulation stage: complex FFT points per second (4 packed 2D FFTs per cascade per frame, plus spectrum and displacement passes)." };
        std::snprintf(b, sizeof b, "%dx%d", n, n); s.cards[2] = { "FFT GRID", std::string(b) + " x" + std::to_string(nc), "", "FFT size per cascade times the number of cascades." };
        std::snprintf(b, sizeof b, "%.1f", hs_); s.cards[3] = { "SIG. HEIGHT", b, "m", "Significant wave height (mean of the highest third of waves) of the current spectrum." };
        s.history = (float)tot;
        std::snprintf(b, sizeof b, "FFTs/s %.0f", sim > 0 ? nc * 4.0 / (sim * 1e-3) : 0.0);
        char cap[160];
        std::snprintf(cap, sizeof cap, "%.1f m/s wind  -  Hs %.1f m  -  sun %.0f deg  -  %s", wind_, hs_, sunEl_, b);
        s.capsule = cap;
        s.subtitle = std::string("Ocean  \xC2\xB7  FFT + raster, ") + Demos::ApiName(xc_.G()) + "  \xC2\xB7  " + std::to_string(outW_) + " x " + std::to_string(outH_);
    }

    void Reset() override
    {
        simT_ = 0; animT_ = 0;
        slopeClear_ = true;
    }

    void Arg(const std::string& kv) override
    {
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) return;
        const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
        const float f = (float)std::atof(v.c_str());
        if (k == "tod") { tod_ = f; todAnim_ = false; }
        else if (k == "api") api_ = v == "12" || v == "d3d12" ? 1 : 0;
        else if (k == "freeze") freeze_ = f != 0;   // hold the sea, clouds and camera still (repeatable screenshots)
        else if (k == "wind") wind_ = f;
        else if (k == "dir") windDeg_ = f;
        else if (k == "chop") chop_ = f;
        else if (k == "fft") { const int n = std::atoi(v.c_str()); fftIdx_ = n >= 512 ? 2 : n >= 256 ? 1 : 0; }
        else if (k == "cascades") cascades_ = std::clamp(std::atoi(v.c_str()), 1, 3);
        else if (k == "clouds") cloudCover_ = f;
        else if (k == "foam") foam_ = f;
        else if (k == "swell") swell_ = f;
        else if (k == "scale") waveScale_ = f;
        else if (k == "az") sunAz_ = f;
        else if (k == "res") resScale_ = f;
        else if (k == "t") { simT_ = f; }
        else if (k == "cam") {
            float y = yaw_, p = pitch_, h = height_;
            char* e = nullptr;
            y = std::strtof(v.c_str(), &e);
            if (e && *e == ',') { p = std::strtof(e + 1, &e); if (e && *e == ',') h = std::strtof(e + 1, &e); }
            yaw_ = y; pitch_ = p; height_ = std::max(1.5f, h); drift_ = false;
        }
        else if (k == "tonemap") {
            std::string lv = v; for (char& ch : lv) ch = (char)std::tolower((unsigned char)ch);
            if (lv == "aces") tonemap_ = 0;
            else if (lv == "agx") tonemap_ = 1;
            else if (lv == "hdr") tonemap_ = 2;
            else tonemap_ = std::clamp(std::atoi(v.c_str()), 0, 2);
            redraw_ = true;
        }
        else if (k == "shoulder") { shoulder_ = std::clamp(f, 0.5f, 2.5f); redraw_ = true; }
        else if (k == "preset") {
            static const char* const names[] = { "calm", "breezy", "storm", "dusk", "night" };
            for (int i = 0; i < 5; ++i) if (v == names[i]) ApplyPreset(i);
        }
    }

private:
    // ------------------------------------------------------------------------------------------ presets
    void ApplyPreset(int i)
    {
        auto water = [&](float r, float g, float b, float sr, float sg, float sb) { waterCol_[0] = r; waterCol_[1] = g; waterCol_[2] = b; scatCol_[0] = sr; scatCol_[1] = sg; scatCol_[2] = sb; };
        todAnim_ = false; drift_ = true; swellDeg_ = 25.0f; spread_ = 0.5f; waveScale_ = 1.0f; timeScale_ = 1.0f;
        water(0.015f, 0.12f, 0.20f, 0.10f, 0.55f, 0.45f);
        yaw_ = 0; sunAz_ = 15.0f; windDeg_ = 160.0f;
        switch (i) {
        case 0: tod_ = 16.8f; wind_ = 4.5f; fetch_ = 80; chop_ = 0.7f; swell_ = 0.3f; foam_ = 0.3f; foamDecay_ = 1.0f; cloudCover_ = 0.28f; height_ = 5; pitch_ = -4; sunAz_ = 12; haze_ = 1.0f; sss_ = 1.0f; break;
        case 1: tod_ = 15.0f; wind_ = 9.0f; fetch_ = 150; chop_ = 1.0f; swell_ = 0.35f; foam_ = 0.8f; foamDecay_ = 0.8f; cloudCover_ = 0.5f; height_ = 8; pitch_ = -8; haze_ = 1.0f; sss_ = 1.0f; break;
        case 2: tod_ = 14.0f; wind_ = 19.0f; fetch_ = 250; chop_ = 1.2f; swell_ = 0.5f; foam_ = 1.6f; foamDecay_ = 0.6f; cloudCover_ = 1.0f; height_ = 9; pitch_ = -7; waveScale_ = 0.9f; haze_ = 1.5f;
            spread_ = 0.35f; windDeg_ = 150; sss_ = 0.8f; water(0.012f, 0.07f, 0.09f, 0.12f, 0.40f, 0.34f); break;
        case 3: tod_ = 17.8f; wind_ = 8.0f; fetch_ = 120; chop_ = 1.0f; swell_ = 0.4f; foam_ = 0.7f; foamDecay_ = 0.9f; cloudCover_ = 0.5f; height_ = 7; pitch_ = -5; haze_ = 1.0f; sss_ = 1.3f; sunAz_ = 8; break;
        default: tod_ = 23.5f; wind_ = 7.0f; fetch_ = 100; chop_ = 0.95f; swell_ = 0.35f; foam_ = 0.6f; foamDecay_ = 0.9f; cloudCover_ = 0.3f; height_ = 7; pitch_ = 14; haze_ = 0.8f; sss_ = 1.0f; sunAz_ = 15; break;
        }
    }

    // ------------------------------------------------------------------------------------------ resources
    bool Want12() const { return api_ == 1 && c_.gpu12 && !c_.gpu12->Lost(); }
    void SwitchApi(Demos::Gpu12* g)
    {
        log_.Flush("ocean", Demos::ApiName(xc_.G()));
        ReleaseSim(); ReleaseTargets();   // on the API that made them
        xc_.Use(g);
        redraw_ = true;
    }
    void ReleaseMip(XMip& m) { m.a.Release(); if (m.b && xc_.G()) xc_.G()->Release(m.b); }
    bool CreateMip(XMip& m, int n)
    {
        ReleaseMip(m);
        if (xc_.D3D12()) return xc_.G()->CreateTexture(m.b, n, n, DXGI_FORMAT_R16G16B16A16_FLOAT, 0);
        return m.a.Create(c_.dev, n, DXGI_FORMAT_R16G16B16A16_FLOAT);
    }
    void Mips(XMip& m) { if (xc_.D3D12()) xc_.G()->GenerateMips(m.b); else c_.ctx->GenerateMips(m.a.srv); }
    void ReleaseSim()
    {
        xc_.Release(fftA_); xc_.Release(fftB_);
        for (int c = 0; c < kMaxCascades; ++c) { ReleaseMip(disp_[c]); ReleaseMip(slope_[c][0]); ReleaseMip(slope_[c][1]); }
        simN_ = 0;
    }
    void ReleaseTargets()
    {
        xc_.Release(hdr_); xc_.Release(out_);
        for (auto& t : bloom_) xc_.Release(t);
        SafeRelease(depthDsv_); SafeRelease(depthTex_);
        if (depth12_ && xc_.G()) xc_.G()->Release(depth12_);
        outW_ = outH_ = 0;
    }
    bool EnsureSim(int n)
    {
        if (simN_ == n) return true;
        ReleaseSim();
        if (!xc_.Create(fftA_, n, 4 * n, DXGI_FORMAT_R32G32_FLOAT) || !xc_.Create(fftB_, n, 4 * n, DXGI_FORMAT_R32G32_FLOAT)) return false;
        for (int c = 0; c < kMaxCascades; ++c)
            if (!CreateMip(disp_[c], n) || !CreateMip(slope_[c][0], n) || !CreateMip(slope_[c][1], n)) return false;
        simN_ = n; slopeCur_[0] = slopeCur_[1] = slopeCur_[2] = 0;
        slopeClear_ = true;   // cleared at the start of the next frame's work
        redraw_ = true;
        return true;
    }
    void ClearSlopes()
    {
        const float z[4] = {};
        for (int c = 0; c < kMaxCascades; ++c) for (int k = 0; k < 2; ++k) {
            if (xc_.D3D12()) xc_.G()->Clear(slope_[c][k].b, z);
            else if (slope_[c][k].a.uav) c_.ctx->ClearUnorderedAccessViewFloat(slope_[c][k].a.uav, z);
        }
    }
    bool EnsureTargets(int w, int h)
    {
        if (outW_ == w && outH_ == h) return true;
        ReleaseTargets();
        Demos::Gpu12* g = xc_.G();
        const DXGI_FORMAT hdrFmt = DXGI_FORMAT_R16G16B16A16_FLOAT;
        if (g ? !g->CreateTexture(hdr_.b, w, h, hdrFmt, 1, true) : !hdr_.a.Create(c_.dev, w, h, hdrFmt, true)) return false;
        hdr_.w = w; hdr_.h = h;
        if (!xc_.Create(out_, w, h, DXGI_FORMAT_R8G8B8A8_UNORM)) return false;
        const int qw = std::max(8, w / 4), qh = std::max(8, h / 4), sw = std::max(4, w / 16), sh = std::max(4, h / 16);
        if (!xc_.Create(bloom_[0], qw, qh, hdrFmt) || !xc_.Create(bloom_[1], qw, qh, hdrFmt) ||
            !xc_.Create(bloom_[2], sw, sh, hdrFmt) || !xc_.Create(bloom_[3], sw, sh, hdrFmt)) return false;
        if (g) { if (!g->CreateDepth(depth12_, w, h)) return false; }
        else {
            D3D11_TEXTURE2D_DESC d = {};
            d.Width = (UINT)w; d.Height = (UINT)h; d.MipLevels = 1; d.ArraySize = 1; d.Format = DXGI_FORMAT_D32_FLOAT;
            d.SampleDesc.Count = 1; d.Usage = D3D11_USAGE_DEFAULT; d.BindFlags = D3D11_BIND_DEPTH_STENCIL;
            if (FAILED(c_.dev->CreateTexture2D(&d, nullptr, &depthTex_)) || FAILED(c_.dev->CreateDepthStencilView(depthTex_, nullptr, &depthDsv_))) return false;
        }
        outW_ = w; outH_ = h;
        redraw_ = true;
        return true;
    }

    // ------------------------------------------------------------------------------------------ parameters
    void FillParams(Params& p, int w, int h, float aspect, float dt)
    {
        // sun / moon
        const float todN = tod_;
        sunEl_ = 66.0f * std::sin((todN - 6.0f) / 12.0f * kPi);
        const float el = sunEl_ * kPi / 180.0f, az = sunAz_ * kPi / 180.0f;
        const float sd[3] = { std::sin(az) * std::cos(el), std::sin(el), std::cos(az) * std::cos(el) };
        const float moonEl = std::clamp(-sunEl_ * 0.5f + 6.0f, -30.0f, 62.0f) * kPi / 180.0f, maz = az + 0.30f;
        const float md[3] = { std::sin(maz) * std::cos(moonEl), std::sin(moonEl), std::cos(maz) * std::cos(moonEl) };
        std::copy(sd, sd + 3, p.sunDir); std::copy(md, md + 3, p.moonDir);

        // sky colours from the keyframes
        float zen[3] = {}, hor[3] = {};
        const int nk = (int)(sizeof(kSkyKeys) / sizeof(kSkyKeys[0]));
        for (int i = 0; i + 1 < nk; ++i) if (sunEl_ >= kSkyKeys[i].e && sunEl_ <= kSkyKeys[i + 1].e) {
            const float t = Smooth(0.0f, 1.0f, (sunEl_ - kSkyKeys[i].e) / (kSkyKeys[i + 1].e - kSkyKeys[i].e));
            for (int k = 0; k < 3; ++k) { zen[k] = Lerp(kSkyKeys[i].zen[k], kSkyKeys[i + 1].zen[k], t); hor[k] = Lerp(kSkyKeys[i].hor[k], kSkyKeys[i + 1].hor[k], t); }
        }
        // sun colour: Kasten-Young air mass with Rayleigh-ish extinction
        const float ec = std::max(sunEl_, -1.0f);
        const float air = 1.0f / (std::sin(ec * kPi / 180.0f) + 0.15f * std::pow(ec + 3.885f, -1.253f));
        const float tau[3] = { 0.04f, 0.09f, 0.20f };
        float sunCol[3];
        for (int k = 0; k < 3; ++k) sunCol[k] = std::exp(-tau[k] * air);
        const float overcast = Smooth(0.5f, 1.0f, cloudCover_);
        const float day = Smooth(-9.0f, 2.0f, sunEl_);
        const float sunI = 5.5f * Smooth(-2.5f, 1.5f, sunEl_) * (1.0f - 0.78f * overcast);
        float glow[3];
        for (int k = 0; k < 3; ++k) {
            glow[k] = sunCol[k] * 0.42f * day * (1.0f - 0.85f * overcast);
            const float lum = 0.3f * zen[k] + 0.0f, grey = (0.3f * zen[0] + 0.55f * zen[1] + 0.15f * zen[2]) * 1.5f + 0.0f * lum;
            const float greyH = (0.3f * hor[0] + 0.55f * hor[1] + 0.15f * hor[2]) * 0.9f;
            zen[k] = Lerp(zen[k], grey * (k == 2 ? 1.1f : 0.95f), overcast * 0.8f);
            hor[k] = Lerp(hor[k], greyH * (k == 2 ? 1.05f : 0.97f), overcast * 0.85f);
        }
        const float night = 1.0f - day;
        const float moonI = 0.75f * Smooth(-0.02f, 0.15f, md[1]) * night * (1.0f - 0.6f * overcast);
        for (int k = 0; k < 3; ++k) {   // moonlit sky
            const float mc[3] = { 0.72f, 0.82f, 1.0f };
            zen[k] += mc[k] * moonI * 0.0045f; hor[k] += mc[k] * moonI * 0.009f;
        }
        const float starVis = Smooth(-8.0f, -16.0f, sunEl_) * (1.0f - 0.9f * overcast) * (1.0f - 0.5f * Smooth(0.2f, 1.0f, moonI));

        p.N = (uint32_t)simN_; p.time = 0;
        p.seed = 1337u; p.cascade = 0;
        p.lambda = chop_; p.dt = dt; p.foamDecay = foamDecay_;
        p.foamGain = std::min(1.0f, foam_ * 1.2f); p.foamThr = 0.30f + 0.35f * std::min(foam_, 1.6f);
        p.foamAmt = std::clamp(foam_ * 0.8f + 0.25f, 0.0f, 2.0f) * (foam_ > 0.001f ? 1.0f : 0.0f);
        p.wind = wind_;
        // spectrum
        const float U = std::max(wind_, 0.5f), F = fetch_ * 1000.0f;
        p.alpha = 0.076f * std::pow(U * U / (F * kG), 0.22f);
        p.wp = 22.0f * std::pow(kG * kG / (U * F), 1.0f / 3.0f);
        p.gam = 3.3f;
        p.spreadS = 1.0f + 20.0f * spread_ * spread_;
        p.windDir = kPi * 0.5f - windDeg_ * kPi / 180.0f;
        p.swellAmp = 0.09f * swell_ * swell_ * (2.0f - swell_);
        p.swellDir = swellDeg_ * kPi / 180.0f;
        p.swellWp = p.wp * 0.55f; p.swellS = 30.0f;
        p.windNorm = SpreadNorm(p.spreadS); p.swellNorm = SpreadNorm(p.swellS);
        p.ampScale = waveScale_;
        // significant height from the spectrum (for crest shading and the stats card)
        double m0 = 0;
        for (float wv = 0.15f; wv < 9.0f; wv += 0.01f)
            m0 += (Jonswap(wv, p.wp, p.alpha, 3.3f) + p.swellAmp * Jonswap(wv, p.swellWp, p.alpha, 5.0f)) * 0.01;
        hs_ = 4.0f * std::sqrt((float)m0) * waveScale_;
        p.hsRef = std::max(hs_, 0.4f);
        p.maxDist = 9000.0f; p.lodBias = 0.8f;

        // camera
        float yawD = yaw_, pitchD = pitch_, camH = std::max(height_, 1.5f);
        float camX = 0, camZ = 0;
        if (drift_) {
            yawD += 9.0f * std::sin(animT_ * 0.07f) + 4.0f * std::sin(animT_ * 0.19f + 1.0f);
            pitchD += 1.5f * std::sin(animT_ * 0.11f);
            const float yr = yawD * kPi / 180.0f;
            camX = std::sin(yr) * animT_ * 2.5f; camZ = std::cos(yr) * animT_ * 2.5f;
            camH *= 1.0f + 0.04f * std::sin(animT_ * 0.23f);
        }
        const float yr = yawD * kPi / 180.0f, pr = pitchD * kPi / 180.0f;
        const float F3[3] = { std::sin(yr) * std::cos(pr), std::sin(pr), std::cos(yr) * std::cos(pr) };
        const float R3[3] = { std::cos(yr), 0, -std::sin(yr) };
        const float U3[3] = { F3[1] * R3[2] - F3[2] * R3[1], F3[2] * R3[0] - F3[0] * R3[2], F3[0] * R3[1] - F3[1] * R3[0] };
        std::copy(F3, F3 + 3, p.camF); std::copy(R3, R3 + 3, p.camR); std::copy(U3, U3 + 3, p.camU);
        p.camPos[0] = camX; p.camPos[1] = camH; p.camPos[2] = camZ;
        p.tanH = std::tan(fov_ * kPi / 360.0f); p.aspect = aspect; p.nearZ = 0.3f; p.farZ = 30000.0f;
        camY_ = camH;

        // grid: from the bottom of the screen up to just above the horizon
        const float fhl = std::sqrt(F3[0] * F3[0] + F3[2] * F3[2]);
        float top = 1.0f;
        if (fhl > 0.02f) {
            const float fh[3] = { F3[0] / fhl, 0, F3[2] / fhl };
            const float yc = fh[0] * U3[0] + fh[2] * U3[2], zc = fh[0] * F3[0] + fh[2] * F3[2];
            const float ndcH = zc > 0.02f ? yc / (zc * p.tanH) : (yc > 0 ? 9.0f : -9.0f);
            top = std::min(1.0f, ndcH + 0.05f);
        } else top = (pitchD < 0) ? 1.0f : -2.0f;
        drawWater_ = top > -1.0f;
        // the mesh border is displaced along with the waves, so over-scan the screen by the expected displacement
        const float marg = std::clamp(0.7f * hs_ * std::max(chop_, 0.3f) / (camH * p.tanH), 0.2f, 1.6f);
        const int gx = std::clamp((int)(meshCells_ * (1.0f + marg)), 64, 3072);
        const int gy = std::clamp((int)std::lround(gx / aspect * 0.8f * (1.0f + marg) / (1.0f + marg)), 32, 3072);
        p.gridInfo[0] = (float)gx; p.gridInfo[1] = (float)gy; p.gridInfo[2] = top; p.gridInfo[3] = -1.0f - marg;
        p.gridExt[0] = 1.0f + marg;
        gridX_ = gx; gridY_ = gy;

        // lighting
        std::copy(sunCol, sunCol + 3, p.sunCol); p.sunI = sunI;
        p.moonI = moonI;
        std::copy(zen, zen + 3, p.zenCol); std::copy(hor, hor + 3, p.horCol); std::copy(glow, glow + 3, p.glowCol);
        p.horFall = Lerp(5.5f, 7.5f, Smooth(8.0f, -2.0f, sunEl_));
        p.starVis = starVis;
        p.fogDen = 0.00038f * haze_ * (1.0f + 1.2f * overcast);
        std::copy(waterCol_, waterCol_ + 3, p.waterCol); std::copy(scatCol_, scatCol_ + 3, p.scatCol); p.sssAmt = sss_;
        const float ev = autoExp_ ? 3.4f * Smooth(0.0f, -14.0f, sunEl_) + 0.5f * Smooth(10.0f, 0.0f, sunEl_) * Smooth(-9.0f, 0.0f, sunEl_) : 0.0f;
        p.exposure = exposure_ * std::exp2(ev) * 0.9f;
        p.cloud[0] = cloudCover_; p.cloud[1] = cloudOff_[0]; p.cloud[2] = cloudOff_[1]; p.cloud[3] = 1800.0f;
        p.misc[0] = glint_; p.misc[1] = rough_; p.misc[2] = glow_ * 0.9f; p.misc[3] = 0.22f;
        p.res[0] = (float)w; p.res[1] = (float)h; p.res[2] = 1.0f / w; p.res[3] = 1.0f / h;
        p.sky2[0] = cloudCover_ > 0.01f ? 1.0f : 0.0f; p.sky2[1] = overcast; p.sky2[2] = animT_; p.sky2[3] = sat_;
        p.postParams[0] = (float)tonemap_; p.postParams[1] = shoulder_; p.postParams[2] = 0.0f; p.postParams[3] = 0.0f;
    }

    void SetCascade(Params& p, int c, int nc, int n)
    {
        const float L0 = 800.0f;
        for (int i = 0; i < 4; ++i) p.tileL[i] = (i < nc && i < kMaxCascades) ? L0 * kTileRatio[i] : 0.0f;
        const float L = L0 * kTileRatio[c];
        const float nyq = kPi * n / L;
        const float edge = 0.62f;
        p.L = L; p.cascade = (uint32_t)c;
        p.kLo = c == 0 ? 0.0f : edge * kPi * n / (L0 * kTileRatio[c - 1]);
        p.kHi = c == nc - 1 ? 0.92f * nyq : edge * nyq;
        p.time = std::fmod(simT_, kLoopSeconds);
    }

    // ------------------------------------------------------------------------------------------ drawing
    void DrawScene11(const Params& p, int w, int h, int nc)
    {
        ID3D11DeviceContext* ctx = c_.ctx;
        // save the pipeline state we touch
        ID3D11RenderTargetView* oldRtv = nullptr; ID3D11DepthStencilView* oldDsv = nullptr;
        ctx->OMGetRenderTargets(1, &oldRtv, &oldDsv);
        UINT nvp = 1; D3D11_VIEWPORT oldVp = {}; ctx->RSGetViewports(&nvp, &oldVp);
        ID3D11RasterizerState* oldRs = nullptr; ctx->RSGetState(&oldRs);
        ID3D11DepthStencilState* oldDs = nullptr; UINT oldRef = 0; ctx->OMGetDepthStencilState(&oldDs, &oldRef);
        ID3D11BlendState* oldBs = nullptr; float oldBf[4] = {}; UINT oldSm = 0; ctx->OMGetBlendState(&oldBs, oldBf, &oldSm);
        ID3D11InputLayout* oldIl = nullptr; ctx->IAGetInputLayout(&oldIl);
        D3D11_PRIMITIVE_TOPOLOGY oldTopo; ctx->IAGetPrimitiveTopology(&oldTopo);
        ID3D11VertexShader* oldVs = nullptr; ctx->VSGetShader(&oldVs, nullptr, nullptr);
        ID3D11PixelShader* oldPs = nullptr; ctx->PSGetShader(&oldPs, nullptr, nullptr);

        cb_.Update(ctx, p);
        D3D11_VIEWPORT vp = { 0, 0, (float)w, (float)h, 0, 1 };
        ctx->RSSetViewports(1, &vp);
        ctx->RSSetState(rs_);
        ctx->OMSetBlendState(nullptr, nullptr, 0xffffffff);
        ctx->IASetInputLayout(nullptr);
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx->OMSetRenderTargets(1, &hdr_.a.rtv, depthDsv_);
        ctx->ClearDepthStencilView(depthDsv_, D3D11_CLEAR_DEPTH, 1.0f, 0);
        ID3D11Buffer* cbs[1] = { cb_.buf };
        ctx->VSSetConstantBuffers(0, 1, cbs); ctx->PSSetConstantBuffers(0, 1, cbs);
        ctx->VSSetSamplers(0, 1, &sampWrap_); ctx->PSSetSamplers(0, 1, &sampWrap_);

        // sky
        ctx->OMSetDepthStencilState(dsOff_, 0);
        ctx->VSSetShader(vsSky_, nullptr, 0); ctx->PSSetShader(psSky_, nullptr, 0);
        ctx->Draw(3, 0);

        // water
        if (drawWater_) {
            ID3D11ShaderResourceView* srvs[6] = {};
            for (int c = 0; c < nc; ++c) { srvs[c] = disp_[c].a.srv; srvs[3 + c] = slope_[c][slopeCur_[c]].a.srv; }
            ctx->VSSetShaderResources(0, 3, srvs); ctx->PSSetShaderResources(3, 3, srvs + 3);
            ctx->OMSetDepthStencilState(dsOn_, 0);
            ctx->VSSetShader(vsWater_, nullptr, 0); ctx->PSSetShader(psWater_, nullptr, 0);
            ctx->Draw((UINT)(gridX_ * gridY_ * 6), 0);
            ID3D11ShaderResourceView* none[6] = {};
            ctx->VSSetShaderResources(0, 3, none); ctx->PSSetShaderResources(3, 3, none);
        }
        ID3D11RenderTargetView* nullRtv = nullptr;
        ctx->OMSetRenderTargets(1, &nullRtv, nullptr);

        // restore
        ctx->OMSetRenderTargets(1, &oldRtv, oldDsv);
        ctx->RSSetViewports(1, &oldVp); ctx->RSSetState(oldRs);
        ctx->OMSetDepthStencilState(oldDs, oldRef); ctx->OMSetBlendState(oldBs, oldBf, oldSm);
        ctx->IASetInputLayout(oldIl); ctx->IASetPrimitiveTopology(oldTopo);
        ctx->VSSetShader(oldVs, nullptr, 0); ctx->PSSetShader(oldPs, nullptr, 0);
        SafeRelease(oldRtv); SafeRelease(oldDsv); SafeRelease(oldRs); SafeRelease(oldDs); SafeRelease(oldBs);
        SafeRelease(oldIl); SafeRelease(oldVs); SafeRelease(oldPs);
    }

    void DrawScene12(const Params& p, int nc)
    {
        Demos::Gpu12* g = xc_.G();
        g->Draw(psoSky_, nullptr, 0, &p, sizeof p, hdr_.b, depth12_, true, 3);
        if (!drawWater_) return;
        Demos::Res12* srvs[6] = {};
        for (int c = 0; c < nc; ++c) { srvs[c] = &disp_[c].b; srvs[3 + c] = &slope_[c][slopeCur_[c]].b; }
        g->Draw(psoWater_, srvs, 6, &p, sizeof p, hdr_.b, depth12_, false, (UINT)(gridX_ * gridY_ * 6));
    }

    void Render(Params& p, int w, int h, int nc)
    {
        SetCascade(p, 0, nc, simN_);
        if (xc_.D3D12()) DrawScene12(p, nc);
        else DrawScene11(p, w, h, nc);

        // bloom + tonemap
        ID3D11SamplerState* lin = Demos::LinearClamp(c_.dev);
        auto pass = [&](const Demos::XKernel& k, const Demos::XTex& src, const Demos::XTex& dst, float x, float y) {
            p.dirv[0] = (float)dst.w; p.dirv[1] = (float)dst.h; p.dirv[2] = x; p.dirv[3] = y;
            xc_.Run(k, { src }, { dst }, &p, sizeof p, (dst.w + 7) / 8, (dst.h + 7) / 8, 1, { lin });
        };
        pass(kDown_, hdr_, bloom_[0], 1, 0);
        pass(kBlur_, bloom_[0], bloom_[1], 1, 0);
        pass(kBlur_, bloom_[1], bloom_[0], 0, 1);
        pass(kDown_, bloom_[0], bloom_[2], 0, 0);
        pass(kBlur_, bloom_[2], bloom_[3], 1, 0);
        pass(kBlur_, bloom_[3], bloom_[2], 0, 1);
        xc_.Run(kPost_, { hdr_, bloom_[0], bloom_[2] }, { out_ }, &p, sizeof p, (w + 7) / 8, (h + 7) / 8, 1, { lin });
    }

    // ------------------------------------------------------------------------------------------ state
    Demos::Context c_;
    bool ok_ = false, failed_ = false, drawWater_ = true, slopeClear_ = false;
    Demos::XCompute xc_;
    Demos::XShaders cs_;
    AsyncGfx gfx_;
    Demos::XKernel kSpectrum_, kFftH_, kFftV_, kFinal_, kDown_, kBlur_, kPost_;
    ID3D12PipelineState *psoWater_ = nullptr, *psoSky_ = nullptr;
    Demos::GpuLog log_;
    bool redraw_ = false, freeze_ = false;
    int api_ = 1;   // D3D12 where it works (about the same GPU time as D3D11 here)
    ID3D11VertexShader *vsWater_ = nullptr, *vsSky_ = nullptr;
    ID3D11PixelShader *psWater_ = nullptr, *psSky_ = nullptr;
    ID3D11RasterizerState* rs_ = nullptr;
    ID3D11DepthStencilState *dsOn_ = nullptr, *dsOff_ = nullptr;
    ID3D11SamplerState* sampWrap_ = nullptr;
    Demos::ConstBuf<Params> cb_;
    Demos::GpuTimer timerSim_, timerGfx_;

    Demos::XTex fftA_, fftB_;
    XMip disp_[kMaxCascades], slope_[kMaxCascades][2];
    int slopeCur_[kMaxCascades] = {};
    int simN_ = 0;
    Demos::XTex hdr_, bloom_[4];
    Demos::XOut out_;
    Demos::Res12 depth12_;
    ID3D11Texture2D* depthTex_ = nullptr; ID3D11DepthStencilView* depthDsv_ = nullptr;
    int outW_ = 0, outH_ = 0, gridX_ = 0, gridY_ = 0;
    uint64_t frames_ = 0;

    // settings
    float tod_ = 17.0f, todRate_ = 2.0f, sunAz_ = 8.0f, cloudCover_ = 0.28f, cloudSpeed_ = 1.0f, haze_ = 1.0f;
    bool todAnim_ = false;
    float wind_ = 8.0f, windDeg_ = 160.0f, waveScale_ = 1.0f, chop_ = 1.0f, swell_ = 0.4f, swellDeg_ = 25.0f, spread_ = 0.5f, fetch_ = 120.0f, timeScale_ = 1.0f;
    float foam_ = 0.7f, foamDecay_ = 0.9f;
    float waterCol_[3] = { 0.015f, 0.12f, 0.20f }, scatCol_[3] = { 0.10f, 0.55f, 0.45f };
    float sss_ = 1.3f, glint_ = 1.0f, rough_ = 0.0f;
    bool drift_ = true; float height_ = 7.0f, yaw_ = 0.0f, pitch_ = -4.0f, fov_ = 62.0f;
    float exposure_ = 1.0f; bool autoExp_ = true; float glow_ = 0.8f, sat_ = 1.05f;
    int tonemap_ = 0; float shoulder_ = 1.0f;
    int fftIdx_ = 1, cascades_ = 3; float resScale_ = 1.0f; int meshCells_ = 768;

    // transient
    float simT_ = 0, animT_ = 0, cloudOff_[2] = { 0.3f, 0.7f };
    float hs_ = 1.0f, sunEl_ = 0, camY_ = 7;
};

} // namespace

REGISTER_DEMO(7, "ocean", OceanDemo);
