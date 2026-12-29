#include "app.h"

#include <windows.h>
#include <dxgi1_6.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <timeapi.h>

#include "imgui.h"
#include "imgui_internal.h"
#include "app_paths.h"
#include "bench_profile.h"
#include "glass_ui.h"
#include "settings_store.h"
#include "shader_cache.h"
#include "startup.h"
#include "updater.h"
#include "version.h"

namespace fs = std::filesystem;
using Microsoft::WRL::ComPtr;

namespace {

template <typename T>
void ReleaseComPtr(T*& p)
{
    ComPtr<T> tmp;
    tmp.Attach(p);
    p = nullptr;
}

int CountSigDigits(const std::string& s)
{
    int digits = 0;
    bool started = false;
    for (unsigned char c : s) {
        if (c == 'e' || c == 'E') break;
        if (c == '+' || c == '-' || c == '.') continue;
        if (c < '0' || c > '9') break;
        if (c != '0' || started) { started = true; ++digits; }
    }
    return digits;
}

bool ParseBigViewArg(const std::wstring& cmd, BigReal& outCx, BigReal& outCy, BigReal& outSpan, bool& outWantBig)
{
    const size_t p = cmd.find(L"--view=");
    if (p == std::wstring::npos) return false;
    std::string raw;
    for (size_t i = p + 7; i < cmd.size() && cmd[i] != L' ' && cmd[i] != L'"'; ++i) raw += (char)cmd[i];
    const size_t c1 = raw.find(',');
    const size_t c2 = c1 == std::string::npos ? std::string::npos : raw.find(',', c1 + 1);
    if (c1 == std::string::npos || c2 == std::string::npos || raw.find(',', c2 + 1) != std::string::npos) return false;
    const std::string sx = raw.substr(0, c1);
    const std::string sy = raw.substr(c1 + 1, c2 - c1 - 1);
    const std::string ss = raw.substr(c2 + 1);
    if (sx.empty() || sy.empty() || ss.empty()) return false;
    const BigReal bx = BigReal::FromString(sx);
    const BigReal by = BigReal::FromString(sy);
    BigReal bs = BigReal::FromString(ss);
    if (bs <= BigReal::FromDouble(0.0) || !std::isfinite(bx.ToDouble()) || !std::isfinite(by.ToDouble())) return false;
    const BigReal minSpan = BigReal::FromString("1e-65");
    const BigReal maxSpan = BigReal::FromDouble(8.0);
    if (bs < minSpan) bs = minSpan;
    if (bs > maxSpan) bs = maxSpan;
    outCx = bx;
    outCy = by;
    outSpan = bs;
    outWantBig = (bs < BigReal::FromString("1e-12")) || CountSigDigits(sx) > 15 || CountSigDigits(sy) > 15;
    return true;
}

uint64_t HashBigReal(uint64_t seed, const BigReal& v)
{
    struct { uint64_t l[4]; int32_t exp; uint32_t neg; } b{
        { v.limb[0], v.limb[1], v.limb[2], v.limb[3] }, v.exp, v.neg ? 1u : 0u
    };
    return ShaderCache::Hash64(&b, sizeof(b), seed);
}

} // namespace

std::string FormatGpuDeviceName(const GpuCardData& gpu)
{
    if (gpu.vendor.empty()) return gpu.model;
    if (gpu.model.empty()) return gpu.vendor;
    if (gpu.model.find(gpu.vendor) != std::string::npos) return gpu.model;
    return gpu.vendor + " " + gpu.model;
}

namespace {
constexpr int kTile = 64;

// Tier priority for "auto" mode, best first.
const Tier kAutoOrder[] = { Tier::CudaFP64, Tier::HipFP64, Tier::VulkanFP64, Tier::D3D12FP64, Tier::OpenCLFP64, Tier::OpenGLFP64, Tier::D3D11FP64,
                            Tier::CudaFP32, Tier::HipFP32, Tier::VulkanFP32, Tier::D3D12FP32, Tier::OpenCLFP32, Tier::OpenGLFP32, Tier::D3D11FP32,
                            Tier::D3D10FP32, Tier::D3D9FP32,
                            Tier::AVX10_2, Tier::AVX10_1, Tier::AVX512, Tier::AVX512VL, Tier::AVX2, Tier::FMA4, Tier::AVX,
                            Tier::SSE41, Tier::SSE3, Tier::SSE2, Tier::SSE, Tier::AMD3DNow, Tier::MMX, Tier::Scalar };
// Number-key shortcuts 1..9, 0
const Tier kHotkeys[] = { Tier::Scalar, Tier::MMX, Tier::SSE, Tier::SSE2, Tier::AVX, Tier::AVX2,
                          Tier::AVX512, Tier::AVX10_1, Tier::AVX10_2, Tier::CudaFP32 };

// Compact GPU API list for the hardware card: "D3D9-12 · GL · CL · VK · CUDA".
std::string FormatGpuApis(const GpuCaps& caps)
{
    std::string apis;
    int firstDx = 0, lastDx = 0;
    for (int v : { 9, 10, 11, 12 }) {
        const GpuApi a = v == 9 ? GpuApi::D3D9 : v == 10 ? GpuApi::D3D10 : v == 11 ? GpuApi::D3D11 : GpuApi::D3D12;
        if (caps.Has(a)) { if (!firstDx) firstDx = v; lastDx = v; }
    }
    if (firstDx) apis = firstDx == lastDx ? "D3D" + std::to_string(firstDx) : "D3D" + std::to_string(firstDx) + "-" + std::to_string(lastDx);
    const struct { GpuApi a; const char* s; } shortNames[] = { { GpuApi::OpenGL, "GL" }, { GpuApi::OpenCL, "CL" }, { GpuApi::Vulkan, "VK" },
                                                                { GpuApi::Cuda, "CUDA" }, { GpuApi::Hip, "HIP" } };
    for (auto& n : shortNames)
        if (caps.Has(n.a)) apis += (apis.empty() ? "" : " \xC2\xB7 ") + std::string(n.s);
    return apis;
}

fs::path ResultsDir()
{
    return fs::path(AppPaths::ResultsDir());
}

int TierFromName(const std::string& n)
{
    for (int i = 0; i < kTierCount; ++i) if (n == GetTier((Tier)i).name) return i;
    return -1;
}
} // namespace

bool App::Init(ID3D11Device* dev, ID3D11DeviceContext* ctx, const BadgeFonts& fonts)
{
    dev_ = dev; ctx_ = ctx;
    Badges_SetFonts(fonts);
    Updater::Init(SIMD_SHOWCASE_VERSION, SIMD_SHOWCASE_GIT_HASH);   // also tidies *.old files from a previous update
    cpu_ = DetectCpu();
    // The other GPU backends compile on worker threads (started in WinMain); PollStartup() adopts them
    // as they finish and, until then, caps_ says they are unsupported.
    // The D3D11 fractal and the visualizer compile on worker threads too; the D3D11 tier counts as unsupported
    // until PollStartup() sees gpu_.Finished().
    gpu_.Init(dev, ctx);
    caps_.ok[(int)GpuApi::D3D11] = false;
    caps_.fp64[(int)GpuApi::D3D11] = false;
    labResults_.resize(LabTests().size());
    InitHardwareCards();
    LoadSettings();
    InitFractalOptions();
    vis_.Init(dev, ctx);
    { Demos::Context dc; dc.dev = dev; dc.ctx = ctx; dc.cpu = &cpu_; dc.pool = &pool_; demos_.Init(dc); demos_.RegisterIni(); }
    audio_.Start();
    for (int i = 0; i < kTierCount; ++i) enabled_[i] = !IsGpuTier((Tier)i);
    threads_ = (int)cpu_.logical.size();
    ApplyThreadSettings();
    return true;
}

bool App::LoadSettings(const std::wstring& path)
{
    SettingsData data;
    const bool loaded = SettingsStore::LoadFromFile(path, data);
    if (!dieArg_) gpuCard_.dieView = data.gpuDie;
    vsync_ = data.vsync;
    fpsCap_ = data.fpsCap;
    priority_ = data.priority;
    hiResTimer_ = data.hiResTimer;
    checkUpdates_ = data.checkUpdates;
    updateChannel_ = data.updateChannel;
    showCacheHud_ = data.showCacheHud;
    inspectorOpen_ = data.inspectorOpen;
    pane_ = std::clamp(data.pane, (int)Glass::kMain, (int)Glass::kEngine);
    statsOpen_ = data.statsOpen;
    pinWall_ = data.pinWall;
    return loaded;
}

bool App::SaveSettings(const std::wstring& path) const
{
    SettingsData data;
    data.gpuDie = gpuCard_.dieView;
    data.vsync = vsync_;
    data.fpsCap = fpsCap_;
    data.priority = priority_;
    data.hiResTimer = hiResTimer_;
    data.checkUpdates = checkUpdates_;
    data.updateChannel = updateChannel_;
    data.showCacheHud = showCacheHud_;
    data.shaderCacheDisabledMask = ShaderCache::DisabledMask();
    data.inspectorOpen = inspectorOpen_;
    data.pane = std::clamp(pane_, (int)Glass::kMain, (int)Glass::kEngine);
    data.statsOpen = statsOpen_;
    data.pinWall = pinWall_;
    return SettingsStore::SaveToFileAtomic(path, data, true);
}

// Adopts backends whose startup compile just finished: they become selectable immediately.
void App::PollStartup()
{
    bool changed = Startup::Collect(backends_);
    if (!gpuAdopted_ && gpu_.Finished()) {
        gpuAdopted_ = true; changed = true;
        caps_.ok[(int)GpuApi::D3D11] = gpu_.Ok();
        caps_.fp64[(int)GpuApi::D3D11] = gpu_.Ok() && gpu_.SupportsDoubles();
    }
    if (!changed) return;
    for (int i = 0; i < kGpuApiCount; ++i) {
        if (!backends_[i]) continue;
        caps_.ok[i] = backends_[i]->Ok();
        caps_.fp64[i] = backends_[i]->Ok() && backends_[i]->SupportsFp64();
        if (i == (int)GpuApi::Vulkan && backends_[i]->Ok())
            caps_.vulkanFP16 = backends_[i]->SupportsPrecision(GpuPrecision::FP16);
        if (i == (int)GpuApi::Cuda && backends_[i]->Ok())
            for (int p = 2; p < kGpuPrecisionCount; ++p) caps_.cudaLowp[p] = backends_[i]->SupportsPrecision((GpuPrecision)p);
    }
    // Refresh the GPU card's API list ("D3D9-12 · GL · CL · VK · CUDA") from the new caps.
    gpuCard_.apis = FormatGpuApis(caps_);
}

void App::InitHardwareCards()
{
    // CPU: names, topology and the supported modes.
    SplitDeviceName(cpu_.brand, cpuCard_.vendor, cpuCard_.model);
    if (cpuCard_.vendor.empty()) cpuCard_.vendor = cpu_.vendor == "AuthenticAMD" ? "AMD" : (cpu_.vendor == "GenuineIntel" ? "Intel" : "");
    cpuCard_.cores = cpu_.physicalCores;
    cpuCard_.threads = (int)cpu_.logical.size();
    cpuCard_.groups = std::max(1, cpu_.l3Groups);
    cpuCard_.procGroups = std::max(1, cpu_.groupCount);
    cpuCard_.dieProcGroup.assign(cpuCard_.groups, 0);
    cpuCard_.hybrid = cpu_.hybrid;
    cpuCard_.coreGroup.assign(std::max(1, cpu_.physicalCores), 0);
    cpuCard_.coreEff.assign(std::max(1, cpu_.physicalCores), 1);
    for (auto& l : cpu_.logical)
        if (l.core < (int)cpuCard_.coreGroup.size()) { cpuCard_.coreGroup[l.core] = l.l3Group; cpuCard_.coreEff[l.core] = l.efficiencyClass; }
    for (auto& l : cpu_.logical)
        if (l.l3Group < (int)cpuCard_.dieProcGroup.size()) cpuCard_.dieProcGroup[l.l3Group] = l.group;
    cpuCard_.load.assign(cpuCard_.coreGroup.size(), 0.0f);
    cpuCard_.threadLoad.assign(cpuCard_.coreGroup.size() * 2, 0.0f);
    cpuCard_.coreSmt.assign(cpuCard_.coreGroup.size(), 1);
    cpuCard_.threadOn.assign(cpuCard_.coreGroup.size(), 3);
    for (int k = 0; k < 2; ++k) cardLogical_[k].assign(cpuCard_.coreGroup.size(), -1);
    for (auto& l : cpu_.logical) {                       // first thread of each core, then its SMT sibling
        if (l.core >= (int)cardLogical_[0].size()) continue;
        if (cardLogical_[0][l.core] < 0) cardLogical_[0][l.core] = l.index;
        else if (cardLogical_[1][l.core] < 0) { cardLogical_[1][l.core] = l.index; cpuCard_.coreSmt[l.core] = 2; }
    }
    Tier best = Tier::Scalar;
    for (int i = 0; i < kTierCount; ++i) {
        const Tier t = (Tier)i;
        if (IsGpuTier(t) || !TierSupported(t, cpu_, caps_)) continue;
        cpuCard_.tierDots.push_back(TierAccent(t));
        best = t;
    }
    cpuCard_.extra = std::string("Top mode: ") + GetTier(best).name + (cpu_.hybrid ? "  \xC2\xB7  P + E cores" : "");

    // GPU: the high-performance adapter's name and dedicated memory.
    ComPtr<IDXGIFactory6> f;
    if (SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&f)))) {
        ComPtr<IDXGIAdapter1> ad;
        if (SUCCEEDED(f->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad)))) {
            DXGI_ADAPTER_DESC1 d; ad->GetDesc1(&d);
            char name[128] = {};
            WideCharToMultiByte(CP_UTF8, 0, d.Description, -1, name, sizeof(name) - 1, nullptr, nullptr);
            SplitDeviceName(name, gpuCard_.vendor, gpuCard_.model);
            gpuCard_.vramMB = d.DedicatedVideoMemory / (1024 * 1024);
            gpuSampler_.Start(d.AdapterLuid.LowPart, d.AdapterLuid.HighPart, true);
        }
    }
    {
        const GpuUnits u = QueryGpuUnits(gpuCard_.vendor, gpuCard_.model, gpuCard_.vramMB);
        gpuCard_.units = u.units; gpuCard_.groups = u.groups; gpuCard_.unitName = u.unitName;
    }
    RegisterCardSettings();
    gpuCard_.apis = FormatGpuApis(caps_);
}

void App::UpdateHardwareCards(float dt)
{
    // Real per-logical-CPU load (system-wide), sampled ~8 times a second and smoothed per frame.
    if ((cpuSampleT_ += dt) > 0.12f) { cpuSampleT_ = 0; cpuSampler_.Sample(sysBusy_); }
    // Ensure cached allowed-CPU mask is up to date (recomputed only when coreSel_/smt_ changes).
    (void)AllowedCpus();
    const float k = std::min(1.0f, dt * 6.0f);
    for (size_t core = 0; core < cpuCard_.load.size(); ++core) {
        float mx = 0;
        for (int th = 0; th < 2; ++th) {
            const int idx = cardLogical_[th][core];
            // (a fake topology has more CPUs than the sampler: wrap so the card still shows activity)
            const int si = cpu_.fakeTopology && !sysBusy_.empty() && idx >= 0 ? idx % (int)sysBusy_.size() : idx;
            const float t = (si >= 0 && si < (int)sysBusy_.size()) ? sysBusy_[si] : 0.0f;
            float& v = cpuCard_.threadLoad[core * 2 + th];
            v += (t - v) * k;
            mx = std::max(mx, v);
        }
        cpuCard_.load[core] = mx;
        unsigned on = 0;
        for (int th = 0; th < 2; ++th) {
            const int idx = cardLogical_[th][core];
            if (idx >= 0 && IsCpuAllowed(idx)) on |= 1u << th;
        }
        cpuCard_.threadOn[core] = (unsigned char)on;
    }
    gpuCard_.activity += ((IsGpuTier(shownTier_) ? 1.0f : 0.0f) - gpuCard_.activity) * k;
    gpuCard_.util += (gpuSampler_.Get() - gpuCard_.util) * std::min(1.0f, dt * 3.0f);
}

void SynthesizeAudioBands(AudioBands& b, float dt)
{
    static double synthT = 0.0;
    static float synthPeak[64] = {};
    static float synthPeakVel[64] = {};
    if (dt > 0.0f) synthT += std::clamp((double)dt, 0.0, 0.1);
    const double t = synthT;
    constexpr double kTau = 6.283185307179586;

    // 120 BPM musical groove (0.5 s per beat, 4-bar harmonic cycle)
    const double beatPos = t * 2.0;
    const int beatIdx = (int)std::floor(beatPos) & 3;
    const float beatPhase = (float)(beatPos - std::floor(beatPos));
    const double subPos = t * 8.0;
    const int subIdx = (int)std::floor(subPos) & 3;
    const float subPhase = (float)(subPos - std::floor(subPos));

    const float kickEnv = std::exp(-beatPhase * 8.5f);
    const float snareEnv = (beatIdx == 1 || beatIdx == 3) ? std::exp(-beatPhase * 11.0f) : 0.0f;
    const float hatAccent = (subIdx == 2) ? 1.0f : (subIdx == 0 ? 0.55f : 0.35f);
    const float hatEnv = std::exp(-subPhase * 16.0f) * hatAccent;

    const float padSwirl = 0.5f + 0.5f * std::sin((float)(t * 0.55));
    const float arpCenter = 0.42f + 0.20f * std::sin((float)(t * 1.65)) + 0.08f * std::cos((float)(t * 0.7));

    b.beat = std::clamp(std::pow(std::max(0.0f, 1.0f - beatPhase * 2.8f), 1.6f), 0.0f, 1.0f);
    b.bass = std::clamp(0.28f + 0.54f * kickEnv + 0.12f * (0.5f + 0.5f * std::sin((float)(t * 1.5))), 0.0f, 1.0f);
    b.mid = std::clamp(0.24f + 0.44f * snareEnv + 0.20f * padSwirl, 0.0f, 1.0f);
    b.treble = std::clamp(0.18f + 0.46f * hatEnv + 0.22f * snareEnv + 0.10f * (0.5f + 0.5f * std::cos((float)(t * 2.9))), 0.0f, 1.0f);
    b.level = std::clamp(0.45f * b.bass + 0.35f * b.mid + 0.20f * b.treble, 0.0f, 1.0f);

    // Crisp positive spectral flux for snare / hi-hat transients
    const float snareTrans = (beatIdx == 1 || beatIdx == 3) ? std::exp(-beatPhase * 18.0f) : 0.0f;
    const float hatTrans = std::exp(-subPhase * 24.0f) * hatAccent;
    const float kickTrans = std::exp(-beatPhase * 20.0f);
    b.flux = std::clamp(0.75f * snareTrans + 0.55f * hatTrans + 0.35f * kickTrans, 0.0f, 1.0f);

    // Evolving 64-band log-spaced spectrum + gravity-decaying peakHold
    float cenNum = 0.0f, cenDen = 0.0f;
    for (int i = 0; i < 64; ++i) {
        const float x = (float)i / 63.0f;
        const float kickBump = kickEnv * std::exp(-std::pow((x - 0.11f) / 0.09f, 2.0f));
        const float bassBump = (0.35f + 0.25f * std::sin((float)(t * 1.3 + i * 0.2))) * std::exp(-std::pow((x - 0.22f) / 0.10f, 2.0f));
        const float arpBump = (0.28f + 0.28f * padSwirl) * std::exp(-std::pow((x - arpCenter) / 0.08f, 2.0f));
        const float snareBump = snareEnv * 0.72f * std::exp(-std::pow((x - 0.48f) / 0.18f, 2.0f));
        const float hatBump = hatEnv * 0.78f * std::exp(-std::pow((x - 0.84f) / 0.12f, 2.0f));
        const float shimmer = 0.05f + 0.04f * std::sin((float)(t * 3.7 + i * 0.45));
        const float v = std::clamp(kickBump + bassBump + arpBump + snareBump + hatBump + shimmer, 0.0f, 1.0f);
        b.spectrum[i] = v;

        if (v >= synthPeak[i]) {
            synthPeak[i] = v;
            synthPeakVel[i] = 0.0f;
        } else {
            synthPeakVel[i] += 2.0f * std::max(dt, 0.0f);
            synthPeak[i] = std::max(v, synthPeak[i] - synthPeakVel[i] * std::max(dt, 0.0f));
        }
        b.peakHold[i] = std::clamp(synthPeak[i], 0.0f, 1.0f);

        cenNum += v * x;
        cenDen += v;
    }
    b.centroid = cenDen > 1e-6f ? std::clamp(cenNum / cenDen, 0.0f, 1.0f) : 0.5f;

    // Rich harmonic stereo waveform with slowly precessing quadrature phase for XY Lissajous
    const double stereoPhase = 1.57079632679 + 0.65 * std::sin(t * 0.48);
    const float amp = 0.52f + 0.38f * b.level;
    for (int i = 0; i < 256; ++i) {
        const double u = (double)i / 256.0;
        const double th = kTau * (2.5 * u) + t * 4.5;
        const double l = 0.54 * std::sin(th)
                       + 0.24 * std::sin(2.0 * th + t * 0.85)
                       + 0.14 * std::sin(3.0 * th - t * 1.25)
                       + 0.08 * std::sin(5.0 * th + t * 2.10);
        const double r = 0.54 * std::sin(th + stereoPhase)
                       + 0.24 * std::sin(2.0 * th + stereoPhase * 1.3 + t * 0.92)
                       + 0.14 * std::sin(3.0 * th - stereoPhase * 0.7 - t * 1.15)
                       + 0.08 * std::sin(5.0 * th + stereoPhase * 0.5 + t * 2.25);
        b.waveL[i] = std::clamp((float)(l * amp), -1.0f, 1.0f);
        b.waveR[i] = std::clamp((float)(r * amp), -1.0f, 1.0f);
    }
}

void App::UpdateVisualizer(float dt)
{
    bands_ = audio_.Get();
    if (!visMode_ || !vis_.Ok() || Measuring()) return;   // measuring: keep showing the last frame
    const int visW = std::max(64, (int)(winW_ * visRes_)), visH = std::max(64, (int)(winH_ * visRes_));
    {   // Paused: only draw when the scene or a setting changed (a new scene needs a few frames to build up).
        const float f[3] = { visQuality_, visRes_, visIntensity_ };
        const uint64_t sceneKey = (uint64_t)scene_ + 1;
        const uint64_t key = (ShaderCache::Hash64(f, sizeof f) ^ ((uint64_t)visW << 20) ^ ((uint64_t)visH << 40)) * 32 + sceneKey;
        const bool newScene = (key & 31) != (visKey_ & 31);
        if (key != visKey_) { visKey_ = key; visWarm_ = newScene ? 45 : 3; }
        if (paused_) {
            if (visWarm_ <= 0) return;
            if (visWarm_ <= 3) dt = 0;
        }
        if (visWarm_ > 0) --visWarm_;
    }
    if (visCycle_ && !paused_ && (visCycleT_ += dt) > 30.0f) {        // auto-cycle scenes
        visCycleT_ = 0;
        scene_ = (VisScene)(((int)scene_ + 1) % kVisSceneCount);
        sceneTitleT_ = 0;
    }
    sceneTitleT_ += dt;
    if (!bands_.live) SynthesizeAudioBands(bands_, dt);
    VisInputs in;
    // Reactivity weights let the user choose what drives the visuals.
    in.bass = std::min(1.5f, bands_.bass * visWeight_[0]); in.mid = std::min(1.5f, bands_.mid * visWeight_[1]);
    in.treble = std::min(1.5f, bands_.treble * visWeight_[2]); in.beat = std::min(1.5f, bands_.beat * visWeight_[3]);
    in.level = bands_.level;
    in.flux = bands_.flux;
    in.centroid = bands_.centroid;
    in.synthetic = !bands_.live;
    std::memcpy(in.spectrum, bands_.spectrum, sizeof(in.spectrum));
    std::memcpy(in.peakHold, bands_.peakHold, sizeof(in.peakHold));
    std::memcpy(in.waveL, bands_.waveL, sizeof(in.waveL));
    std::memcpy(in.waveR, bands_.waveR, sizeof(in.waveR));
    const int w = visW, h = visH;
    visSrv_ = vis_.Render(scene_, in, w, h, dt, visQuality_, visIntensity_);
    // Track the visualizer's throughput in the same history graph (G work-units per second).
    static float acc = 0;
    acc += dt;
    if (acc > 0.1f && vis_.GpuMs() > 0) {
        acc = 0;
        lastHostTiming_ = false;
        lastMs_ = vis_.GpuMs();
        lastGiter_ = 1000.0 / vis_.GpuMs();   // GPU frames per second (the work budget is only an upper bound)
        lastMpix_ = (double)w * h / (vis_.GpuMs() * 1e3);
        history_[histPos_] = (float)lastGiter_;
        histPos_ = (histPos_ + 1) % (int)history_.size();
    }
}

void App::DrawVisualizerOverlay()
{
    ImDrawList* dl = ImGui::GetBackgroundDrawList();
    const ImU32 acc = GetVisScene(scene_).color;
    if (!vis_.Finished()) {
        const char* msg = "Compiling visualizer shaders...";
        const ImVec2 ts = ImGui::CalcTextSize(msg);
        dl->AddText(ImVec2((winW_ - ts.x) * 0.5f, winH_ * 0.5f - ts.y * 0.5f), Glass::Alpha(IM_COL32_WHITE, 0.6f), msg);
    }
    if (visSpectrum_) {
        // Winamp-style spectrum: mirrored bars with peak glow along the bottom edge.
        const int n = 64;
        // Centred, but moved left (and narrowed if it must) so the HUD strip never sits on top of the bars.
        const float right = uiHidden_ || hudW_ <= 0 ? winW_ : winW_ - hudW_ - Glass::Em() * 1.6f;
        const float left = uiHidden_ ? 0.0f : SafeArea().x0;
        const float W = std::max(64.0f, std::min({ winW_ * 0.6f, 1400.0f, right - left - 18.0f })), H = winH_ * 0.12f;
        const float x0 = std::min((winW_ - W) * 0.5f, right - W), y0 = winH_ - 18.0f, bw = W / n;
        for (int i = 0; i < n; ++i) {
            const float v = std::clamp(bands_.spectrum[i], 0.0f, 1.0f);
            const float h = 3.0f + H * v;
            const ImVec2 a(x0 + i * bw + bw * 0.15f, y0 - h), b(x0 + (i + 1) * bw - bw * 0.15f, y0);
            const ImU32 c = ImColor::HSV(0.62f - 0.62f * (float)i / n, 0.7f, 1.0f, 0.85f);
            dl->AddRectFilled(ImVec2(a.x - 2, a.y - 2), ImVec2(b.x + 2, b.y), Glass::Alpha(c, 0.25f), 3.0f);
            const int v0 = dl->VtxBuffer.Size;
            dl->AddRectFilled(a, b, IM_COL32_WHITE, 2.0f);
            ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, v0, dl->VtxBuffer.Size, a, ImVec2(a.x, b.y), c, Glass::Alpha(c, 0.35f));
            dl->AddRectFilled(ImVec2(a.x, y0 + 3), ImVec2(b.x, y0 + 3 + h * 0.25f), Glass::Alpha(c, 0.12f), 2.0f);   // reflection
        }
    }
    // Scene title card fades in and out when a scene starts.
    if (sceneTitleT_ < 3.5f) {
        const float k = std::clamp(sceneTitleT_ * 3.0f, 0.0f, 1.0f) * std::clamp((3.5f - sceneTitleT_) * 1.5f, 0.0f, 1.0f);
        const VisSceneInfo& si = GetVisScene(scene_);
        ImFont* f = Glass::GetFonts().bold;
        const float fs = Glass::Em() * 3.2f;
        const ImVec2 ts = f->CalcTextSizeA(fs, FLT_MAX, 0, si.name);
        const ImVec2 p((winW_ - ts.x) * 0.5f, winH_ * 0.70f - (1 - k) * 20);
        dl->AddText(f, fs, ImVec2(p.x + 3, p.y + 4), IM_COL32(0, 0, 0, (int)(140 * k)), si.name);
        dl->AddText(f, fs, p, Glass::Alpha(IM_COL32_WHITE, k), si.name);
        const char* sub = bands_.live ? "live audio" : "waiting for audio  \xC2\xB7  play some music";
        const ImVec2 ss = ImGui::CalcTextSize(sub);
        dl->AddText(ImVec2((winW_ - ss.x) * 0.5f, p.y + ts.y + 6), Glass::Alpha(acc, k), sub);
    }
}

void App::ApplyArgs(const wchar_t* cmd)
{
    if (!cmd) return;
    const std::wstring s(cmd);
    const size_t p = s.find(L"--tier=");
    if (p != std::wstring::npos) {
        const std::wstring v = s.substr(p + 7, s.find(L' ', p) - (p + 7));
        for (int i = 0; i < kTierCount; ++i) {
            const char* n = GetTier((Tier)i).name;
            if (std::wstring(n, n + std::strlen(n)) == v) { manualTier_ = (Tier)i; autoTier_ = false; }
        }
        static const struct { const wchar_t* alias; Tier t; } aliases[] = {
            { L"D3D11", Tier::D3D11FP32 }, { L"D3D11-64", Tier::D3D11FP64 }, { L"D3D12", Tier::D3D12FP32 },
            { L"D3D12-64", Tier::D3D12FP64 }, { L"CUDA", Tier::CudaFP32 }, { L"CUDA-64", Tier::CudaFP64 },
            { L"CUDA-FP16", Tier::CudaFP16 }, { L"CUDA-BF16", Tier::CudaBF16 }, { L"CUDA-FP8", Tier::CudaFP8 },
            { L"CUDA-FP6", Tier::CudaFP6 }, { L"CUDA-FP4", Tier::CudaFP4 },
            { L"AVX512VL", Tier::AVX512VL }, { L"AVX512FP16", Tier::AVX512FP16 }, { L"AVX512-FP16", Tier::AVX512FP16 },
            { L"D3D9", Tier::D3D9FP32 }, { L"D3D10", Tier::D3D10FP32 },
            { L"OPENGL", Tier::OpenGLFP32 }, { L"OPENGL-64", Tier::OpenGLFP64 }, { L"OPENCL", Tier::OpenCLFP32 }, { L"OPENCL-64", Tier::OpenCLFP64 },
            { L"VULKAN", Tier::VulkanFP32 }, { L"VULKAN-64", Tier::VulkanFP64 }, { L"VULKAN-FP16", Tier::VulkanFP16 }, { L"HIP", Tier::HipFP32 }, { L"HIP-64", Tier::HipFP64 },
            { L"PERTURB", Tier::Perturb }, { L"PERTURB256", Tier::Perturb }, { L"PERTURB-256", Tier::Perturb } };
        for (auto& a : aliases) if (v == a.alias) { manualTier_ = a.t; autoTier_ = false; }
    }
    fxArgs_ = s;   // fractal switches are applied after the ini has loaded (UpdateFractalOptions)
    if (ParseBigViewArg(s, cliBigCx_, cliBigCy_, cliBigSpan_, cliWantBigView_)) {
        hasCliBigView_ = true;
        bigCx_ = cliBigCx_;
        bigCy_ = cliBigCy_;
        bigSpan_ = cliBigSpan_;
        useBigView_ = cliWantBigView_;
        SyncDoubleFromBigView();
        autoZoom_ = false;
    }
    if (s.find(L"--gpudie") != std::wstring::npos) { gpuCard_.dieView = true; dieArg_ = true; }
    if (const size_t tp = s.find(L"--threads="); tp != std::wstring::npos)
        threads_ = std::clamp(_wtoi(s.c_str() + tp + 10), 1, std::max(1, (int)cpu_.logical.size()));
    if (s.find(L"--nosmt") != std::wstring::npos) smt_ = false;
    if (s.find(L"--tiles") != std::wstring::npos) showTiles_ = true;
    if (s.find(L"--paused") != std::wstring::npos) paused_ = true;
    if (s.find(L"--gallery") != std::wstring::npos) OpenSheet(Sheet::Info, 1);
    if (s.find(L"--nowall") != std::wstring::npos) noWall_ = true;
    if (s.find(L"--sweep") != std::wstring::npos) { OpenSheet(Sheet::Bench); RequestScalingSweep(); }
    if (s.find(L"--bench") != std::wstring::npos) { OpenSheet(Sheet::Bench); benchPending_ = true; }   // started once the GPU backends are in
    if (const size_t bo = s.find(L"--benchout="); bo != std::wstring::npos) {
        benchOut_ = s.substr(bo + 11, s.find(L' ', bo) - (bo + 11));
        OpenSheet(Sheet::Bench); benchPending_ = true; offline_ = true;
    }
    if (s.find(L"--lab") != std::wstring::npos) { OpenSheet(Sheet::Labs, 0); labPending_ = true; }
    if (s.find(L"--lowp") != std::wstring::npos) { OpenSheet(Sheet::Labs, 1); precPending_ = true; }
    if (s.find(L"--capture") != std::wstring::npos || s.find(L"--modeflip") != std::wstring::npos) offline_ = true;
    if (s.find(L"--checkupdates") != std::wstring::npos) { offline_ = false; checkUpdates_ = true; }
    if (s.find(L"--settings") != std::wstring::npos) OpenSheet(Sheet::Settings);
    if (const size_t st = s.find(L"--settingstab="); st != std::wstring::npos) {
        const int tab = std::clamp(_wtoi(s.c_str() + st + 14), 0, 3);
        if (tab == 3) OpenSheet(Sheet::Info, 3);   // About lives in the Info sheet
        else OpenSheet(Sheet::Settings, tab);
    }
    // UI switches for screenshots and tests.
    auto value = [&](const wchar_t* key) {
        const size_t at = s.find(key);
        if (at == std::wstring::npos) return std::wstring();
        const size_t from = at + std::wcslen(key);
        return s.substr(from, s.find(L' ', from) - from);
    };
    if (const std::wstring v = value(L"--uitab="); !v.empty()) {
        uiTabArg_ = v == L"quick" ? Glass::kQuick : v == L"look" ? Glass::kLook : v == L"engine" ? Glass::kEngine : Glass::kMain;
    }
    if (const std::wstring v = value(L"--sheet="); !v.empty()) {
        static const struct { const wchar_t* name; Sheet sheet; int tab; } sheets[] = {
            { L"bench", Sheet::Bench, 0 }, { L"ext", Sheet::Labs, 0 }, { L"lowp", Sheet::Labs, 1 }, { L"features", Sheet::Info, 0 },
            { L"badges", Sheet::Info, 1 }, { L"machine", Sheet::Info, 2 }, { L"about", Sheet::Info, 3 }, { L"general", Sheet::Settings, 0 },
            { L"performance", Sheet::Settings, 1 }, { L"updates", Sheet::Settings, 2 } };
        for (const auto& e : sheets) if (v == e.name) OpenSheet(e.sheet, e.tab);
    }
    if (s.find(L"--hideui") != std::wstring::npos) { uiHidden_ = true; restoreHintT_ = 600.0f; }
    if (s.find(L"--picker") != std::wstring::npos) pickerArg_ = true;
    if (s.find(L"--statscard") != std::wstring::npos) statsArg_ = true;
    if (s.find(L"--pinwall") != std::wstring::npos) wallArg_ = true;
    if (s.find(L"--uiexpand") != std::wstring::npos) Glass::expandAll = true;
    if (s.find(L"--modeflip") != std::wstring::npos) {
        modeFlip_ = true; noWall_ = true; autoZoom_ = false; g_poisonNewTextures = true;
        wchar_t buf[MAX_PATH];
        GetModuleFileNameW(nullptr, buf, MAX_PATH);
        std::error_code ec;
        fs::remove(fs::path(buf).parent_path() / "modeflip.txt", ec);
    }
    if (const size_t dp = s.find(L"--demo="); dp != std::wstring::npos) {
        const std::wstring id = s.substr(dp + 7, s.find(L' ', dp) - (dp + 7));
        demoMode_ = true; visMode_ = false; { std::string a; for (wchar_t ch : id) a += (char)ch; demos_.ForceId(a); }
    }
    for (size_t da = s.find(L"--demoarg="); da != std::wstring::npos; da = s.find(L"--demoarg=", da + 10)) {
        const std::wstring kv = s.substr(da + 10, s.find(L' ', da) - (da + 10));
        { std::string a; for (wchar_t ch : kv) a += (char)ch; demos_.QueueArg(a); }
    }
    const size_t vp = s.find(L"--vis=");
    if (vp != std::wstring::npos) {
        visMode_ = true; visCycle_ = false;
        scene_ = (VisScene)std::clamp(_wtoi(s.c_str() + vp + 6), 0, kVisSceneCount - 1);
    }
}

// ---------------------------------------------------------------------------
// --modeflip: debug repro for blank / solid-colour frames on mode switches
// ---------------------------------------------------------------------------
static double g_flipJobSpan = 3.5;
static double g_flipShownSpan = 3.5;

static void FlipLog(const std::string& line)
{
    wchar_t buf[MAX_PATH];
    GetModuleFileNameW(nullptr, buf, MAX_PATH);
    std::ofstream f(fs::path(buf).parent_path() / "modeflip.txt", std::ios::app);
    f << line << "\n";
}

void App::ModeFlipStep()
{
    ++flipFrame_; ++flipSince_;
    // Switch a few frames after the previous one, normally once the in-flight job has landed
    // (like a user click), but force a switch mid-job now and then.
    if (flipFrame_ < 20 || flipSince_ < 3 || (job_ != Job::Idle && flipSince_ < 90 && flipStep_ % 3 != 0)) return;
    std::vector<Tier> ts;
    for (int i = 0; i < kTierCount; ++i)
        if (TierSupported((Tier)i, cpu_, caps_)) ts.push_back((Tier)i);
    if (ts.empty()) return;
    const int n = (int)ts.size();
    const int s = flipStep_++;
    const bool visStep = (s % 5) == 4;                       // every 5th step toggles the visualizer
    char b[160];
    std::string t;
    if (visStep) {
        visMode_ = !visMode_;
        if (visMode_) { scene_ = (VisScene)((s / 10) % kVisSceneCount); visCycle_ = false; }
        std::snprintf(b, sizeof b, "visualizer %s", visMode_ ? "ON" : "OFF");
        t = b;
    } else {
        const Tier nt = ts[(size_t)(s * 7 + s / n) % n];
        std::snprintf(b, sizeof b, "tier %s -> %s", GetTier(manualTier_).name, GetTier(nt).name);
        manualTier_ = nt; autoTier_ = false; t = b;
    }
    if (s % 23 == 22) { resScale_ = resScale_ > 0.75f ? 0.5f : 1.0f; t += " +resScale"; }
    if (s % 7 == 6) {
        static constexpr double kFlipSpans[] = { 3.5, 1e-5, 1e-9 };
        static int spanIdx = 0;
        spanIdx = (spanIdx + 1) % 3;
        span_ = kFlipSpans[spanIdx];
        std::snprintf(b, sizeof b, " +span=%.0e", span_);
        t += b;
    }
    if (s % 11 == 10) {                                      // resize the window (new display textures everywhere)
        static bool shrunk = false; shrunk = !shrunk;
        if (HWND h = (HWND)ImGui::GetMainViewport()->PlatformHandle)
            SetWindowPos(h, nullptr, 0, 0, shrunk ? 1000 : 1400, shrunk ? 600 : 800, SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);
        t += shrunk ? " +window 1000x600" : " +window 1400x800";
    }
    flipTransition_ = t; flipSince_ = 0;
    FlipLog("step " + std::to_string(s) + ": " + t);
}

void App::ModeFlipCheck(ID3D11ShaderResourceView* srv)
{
    ++flipChecked_;
    char hdr[256];
    auto bad = [&](const char* why, const std::string& detail) {
        ++flipBad_;
        std::snprintf(hdr, sizeof hdr, "frame %d BAD(%s) %d frames after [%s] showingGpu=%d vis=%d ", flipFrame_, why, flipSince_,
                      flipTransition_.c_str(), showingGpu_ ? 1 : 0, visMode_ ? 1 : 0);
        FlipLog(std::string(hdr) + detail);
    };
    if (!srv) { bad("no image", ""); return; }
    ComPtr<ID3D11Resource> res; srv->GetResource(&res);
    ComPtr<ID3D11Texture2D> tex;
    if (!res || FAILED(res.As(&tex)) || !tex) return;
    res.Reset();
    D3D11_TEXTURE2D_DESC d; tex->GetDesc(&d);
    if (!flipStaging_ || flipStageW_ != (int)d.Width || flipStageH_ != (int)d.Height || flipStageFmt_ != (int)d.Format) {
        ReleaseComPtr(flipStaging_);
        D3D11_TEXTURE2D_DESC sd = d;
        sd.Usage = D3D11_USAGE_STAGING; sd.BindFlags = 0; sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ; sd.MiscFlags = 0;
        ComPtr<ID3D11Texture2D> staging;
        if (FAILED(dev_->CreateTexture2D(&sd, nullptr, &staging))) return;
        flipStaging_ = staging.Detach();
        flipStageW_ = d.Width; flipStageH_ = d.Height; flipStageFmt_ = d.Format;
    }
    ctx_->CopyResource(flipStaging_, tex.Get());
    tex.Reset();
    D3D11_MAPPED_SUBRESOURCE m;
    if (FAILED(ctx_->Map(flipStaging_, 0, D3D11_MAP_READ, 0, &m))) return;
    const int bpp = d.Format == DXGI_FORMAT_R16G16B16A16_FLOAT ? 8 : 4;
    uint8_t first[8] = {}; bool uniform = true; std::string px;
    for (int gy = 0; gy < 24 && uniform; ++gy)
        for (int gx = 0; gx < 24; ++gx) {
            const uint8_t* p = (const uint8_t*)m.pData + (size_t)((gy * (int)d.Height) / 24) * m.RowPitch + (size_t)((gx * (int)d.Width) / 24) * bpp;
            if (gy == 0 && gx == 0) std::memcpy(first, p, bpp);
            else if (std::memcmp(first, p, bpp) != 0) { uniform = false; break; }
        }
    if (uniform) {
        char hx[40] = {};
        for (int i = 0; i < bpp; ++i) std::snprintf(hx + i * 2, 4, "%02X", first[i]);
        px = std::string("uniform pixel bytes=") + hx + " tex=" + std::to_string(d.Width) + "x" + std::to_string(d.Height);
    }
    int poisoned = 0;                                         // pixels still holding the creation-time turquoise fill
    if (bpp == 4)
        for (int gy = 0; gy < 24; ++gy)
            for (int gx = 0; gx < 24; ++gx) {
                const uint32_t v = *(const uint32_t*)((const uint8_t*)m.pData + (size_t)((gy * (int)d.Height) / 24) * m.RowPitch + (size_t)((gx * (int)d.Width) / 24) * 4);
                if (v == 0xFFC8C800u) ++poisoned;
            }
    ctx_->Unmap(flipStaging_, 0);
    const bool fractalSrv = (srv == cpuSrv_ || srv == gpu_.Srv());
    const double mag = std::max({ std::fabs(cx_), std::fabs(cy_), 0.5 });
    const double tierLimit = (shownTier_ == Tier::MMX) ? GetTier(shownTier_).epsilon : GetTier(shownTier_).epsilon * mag;
    const bool precisionCollapsed = fractalSrv && g_flipShownSpan <= tierLimit * 2.0;
    if (poisoned) bad("uninitialised", std::to_string(poisoned) + "/576 samples are the turquoise creation fill; tex=" + std::to_string(d.Width) + "x" + std::to_string(d.Height));
    else if (uniform && !precisionCollapsed) bad("uniform", px);
}

void App::Shutdown()
{
    CancelScalingSweep();
    if (modeFlip_)
        FlipLog("SUMMARY frames checked=" + std::to_string(flipChecked_) + " bad=" + std::to_string(flipBad_) + " steps=" + std::to_string(flipStep_));
    ReleaseComPtr(flipStaging_);

    // Stop worker pool (waits for any in-flight CPU/Colorize job and joins workers).
    pool_.Stop();

    labCancel_ = true;
    if (labThread_.joinable()) labThread_.join();
    precCancel_ = true;   // the lab stops between formats instead of running to the end
    if (precThread_.joinable()) precThread_.join();
    {
        std::lock_guard<std::mutex> lk(selfTestProcMutex_);
        selfTestCancel_ = true;
        if (selfTestCancelEvt_) SetEvent(selfTestCancelEvt_);
        if (selfTestProcess_) TerminateProcess(selfTestProcess_, 1);
    }
    if (selfTestThread_.joinable()) selfTestThread_.join();
    {
        std::lock_guard<std::mutex> lk(selfTestProcMutex_);
        if (selfTestCancelEvt_) { CloseHandle(selfTestCancelEvt_); selfTestCancelEvt_ = nullptr; }
    }

    gpuSampler_.Stop();
    Updater::Shutdown();
    if (appliedTimer_) { timeEndPeriod(1); appliedTimer_ = false; }
    Startup::Shutdown();
    for (auto& b : backends_) {
        if (b && b->Busy()) {
            const auto t0 = std::chrono::steady_clock::now();
            double ms = 0; const uint32_t* counts = nullptr;
            while (b->Busy() && !b->Poll(ms, counts) &&
                   std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2))
                Sleep(1);
        }
        b.reset();
    }
    audio_.Stop();
    demoSrv_.Reset();
    demos_.Shutdown();
    vis_.Shutdown();
    gpu_.Shutdown();
    ReleaseComPtr(cpuSrv_);
    ReleaseComPtr(cpuTex_);
    SecureZeroMemory(tokenBuf_, sizeof(tokenBuf_));
}

bool App::TierVariantSupported(Tier t, const FractalVariant& v) const
{
    const GpuApi api = TierGpuApi(t);
    if (api == GpuApi::None) return true;
    if (api == GpuApi::D3D11) return gpu_.SupportsVariant(v, TierIsFp64Gpu(t));
    if (const ComputeBackend* be = BackendFor(t)) return be->SupportsVariant(v, (GpuPrecision)TierGpuPrecision(t));
    return false;
}

Tier App::ActiveTier() const
{
    // Fractal mode skips tiers that cannot draw the chosen formula or failed to compile that variant
    // (a manual choice falls back to Auto, keeping manualTier_ intact for plain Mandelbrot).
    const int formula = visMode_ || demoMode_ ? (int)kMandelbrot : fx_.formula;
    auto variantFor = [&](Tier t) {
        if (visMode_ || demoMode_) return FractalVariant{};
        const int smooth = (fx_.look.smooth && !TierSmoothReason(t)) ? 1 : 0;
        return FractalVariant{ fx_.formula, smooth, fx_.jx, fx_.jy };
    };
    if (!autoTier_) {
        if (!TierSupported(manualTier_, cpu_, caps_)) return Tier::Scalar;
        if (!TierFormulaReason(manualTier_, formula) && TierVariantSupported(manualTier_, variantFor(manualTier_)))
            return manualTier_;
    }
    for (Tier t : kAutoOrder)
        if (enabled_[(int)t] && TierSupported(t, cpu_, caps_) && !TierFormulaReason(t, formula) &&
            TierVariantSupported(t, variantFor(t)))
            return t;
    return Tier::Scalar;
}

ComputeBackend* App::BackendFor(Tier t) const
{
    const GpuApi api = TierGpuApi(t);
    if (api == GpuApi::None || api == GpuApi::D3D11) return nullptr;
    return backends_[(int)api].get();
}

void App::ApplyThreadSettings()
{
    if (job_ != Job::Idle) return;
    const int want = benchRunning_ && benchIdx_ < benchQueue_.size() && !IsGpuTier(benchQueue_[benchIdx_].tier)
                         ? benchQueue_[benchIdx_].threads : threads_;
    if (want == appliedThreads_ && pinMode_ == appliedPin_ && coreSel_ == appliedCoreSel_ && smt_ == appliedSmt_) return;
    const std::vector<int>& allowed = AllowedCpus();
    std::vector<int> order;
    if (pinMode_ == 1) { for (int c : cpu_.spreadOrder) if (IsCpuAllowed(c)) order.push_back(c); }
    else if (pinMode_ == 2) order = allowed;
    // "OS" scheduling still has to respect a core/SMT restriction: confine the
    // threads to the allowed set and let Windows place them within it.
    std::vector<int> confine;
    if (pinMode_ == 0 && (int)allowed.size() < (int)cpu_.logical.size()) confine = allowed;
    pool_.Resize(want, order, confine);
    appliedThreads_ = want;
    appliedPin_ = pinMode_;
    appliedCoreSel_ = coreSel_;
    appliedSmt_ = smt_;
}

// Logical processors the user has allowed: big/small core filter (hybrid CPUs)
// and SMT/Hyper-Threading on or off (off = the first thread of each core only).
// Cached so per-frame card updates don't reallocate.
const std::vector<int>& App::AllowedCpus() const
{
    if (!allowedDirty_ && coreSel_ == cachedCoreSel_ && smt_ == cachedSmt_) return cachedAllowed_;
    int maxEff = 0, minEff = 255;
    int maxIdx = 0;
    for (auto& l : cpu_.logical) {
        maxEff = std::max(maxEff, l.efficiencyClass);
        minEff = std::min(minEff, l.efficiencyClass);
        maxIdx = std::max(maxIdx, l.index);
    }
    cachedAllowed_.clear();
    std::vector<bool> coreUsed((size_t)std::max(1, cpu_.physicalCores) + 1, false);
    for (auto& l : cpu_.logical) {
        if (cpu_.hybrid && coreSel_ == 1 && l.efficiencyClass != maxEff) continue;   // big (P) cores only
        if (cpu_.hybrid && coreSel_ == 2 && l.efficiencyClass != minEff) continue;   // small (E) cores only
        if (!smt_) {
            if (l.core >= 0 && l.core < (int)coreUsed.size()) {
                if (coreUsed[l.core]) continue;
                coreUsed[l.core] = true;
            }
        }
        cachedAllowed_.push_back(l.index);
    }
    if (cachedAllowed_.empty()) for (auto& l : cpu_.logical) cachedAllowed_.push_back(l.index);
    cachedAllowedMask_.assign((size_t)maxIdx + 1, 0);
    for (int idx : cachedAllowed_)
        if (idx >= 0 && idx < (int)cachedAllowedMask_.size()) cachedAllowedMask_[idx] = 1;
    cachedCoreSel_ = coreSel_;
    cachedSmt_ = smt_;
    allowedDirty_ = false;
    return cachedAllowed_;
}

bool App::IsCpuAllowed(int idx) const
{
    (void)AllowedCpus();
    return idx >= 0 && idx < (int)cachedAllowedMask_.size() && cachedAllowedMask_[idx] != 0;
}

// ---------------------------------------------------------------------------
// Jobs
// ---------------------------------------------------------------------------

void App::StartJob()
{
    if (job_ != Job::Idle || labRunning_ || precRunning_ || ScalingSweepRunning()) return;
    if (!benchRunning_ && (scalingPending_ || labPending_ || precPending_ || visMode_ || demoMode_)) return;
    ApplyThreadSettings();

    FractalParams p{};
    Tier t;
    jobIsBench_ = benchRunning_;
    jobBenchRunId_ = benchRunning_ ? benchRunId_ : 0;
    if (benchRunning_) {
        const BenchItem& item = benchQueue_[benchIdx_];
        t = item.tier;
        p.cx = kBenchCx; p.cy = kBenchCy;
        p.width = kBenchW; p.height = kBenchH;
        p.scale = kBenchSpan / kBenchW;
        p.maxIter = kBenchIter;
    } else {
        t = ActiveTier();
        if (t == Tier::Perturb || useBigView_) {
            p.cx = bigCx_.ToDouble();
            p.cy = bigCy_.ToDouble();
            p.width = std::max(64, (int)(winW_ * resScale_));
            p.height = std::max(64, (int)(winH_ * resScale_));
            p.scale = (bigSpan_ / BigReal::FromUInt64((uint64_t)p.width)).ToDouble();
        } else {
            p.cx = cx_; p.cy = cy_;
            p.width = std::max(64, (int)(winW_ * resScale_));
            p.height = std::max(64, (int)(winH_ * resScale_));
            p.scale = span_ / p.width;
        }
        p.maxIter = maxIter_;
    }
    p.unroll = unroll_;
    // Reset the interactive 1x1 guard when supersample is turned off or faster settings are chosen.
    if (!benchRunning_ && ssGuarded_) {
        if (!fx_.look.supersample || t != ssGuardTier_ || fx_.formula != ssGuardFormula_ ||
            p.maxIter < ssGuardMaxIter_ || resScale_ < ssGuardRes_ || span_ > ssGuardSpan_ * 2.0) {
            ssGuarded_ = false;
            ssGuardTrips_ = 0;
        }
    }
    // The benchmark always renders the plain default: Mandelbrot, no extras.
    jobFx_ = benchRunning_ ? FractalSettings{} : fx_;
    if (!benchRunning_ && ssGuarded_) jobFx_.look.supersample = false;
    if (TierSmoothReason(t)) jobFx_.look.smooth = false;   // drawn in bands; the options panel says why
    const FractalLook& look = jobFx_.look;
    const float phase = look.offset + (benchRunning_ ? 0.0f : cyclePhase_);
    // Fingerprint of everything that changes the picture or its timing. Paused: render once per change.
    struct { double cx, cy, scale; int w, h, it, unroll, tier, threads, pin; } k{ p.cx, p.cy, p.scale, p.width, p.height, p.maxIter, p.unroll, (int)t, threads_, pinMode_ };
    struct { double jx, jy; float phase, density, r, g, b; int formula, palette, flags; } fk{
        jobFx_.jx, jobFx_.jy, phase, look.density, look.interior[0], look.interior[1], look.interior[2], jobFx_.formula, look.palette,
        (look.reverse ? 1 : 0) | (look.histogram ? 2 : 0) | (look.supersample ? 4 : 0) | (look.smooth ? 8 : 0) };
    uint64_t key = ShaderCache::Hash64(&k, offsetof(decltype(k), pin) + sizeof(k.pin));
    key = ShaderCache::Hash64(&fk, offsetof(decltype(fk), flags) + sizeof(fk.flags), key);
    if (!benchRunning_ && (t == Tier::Perturb || useBigView_)) {
        key = HashBigReal(key, bigCx_);
        key = HashBigReal(key, bigCy_);
        key = HashBigReal(key, bigSpan_);
    }
    key |= 1;
    if (paused_ && !benchRunning_ && key == renderedKey_) return;
    const uint64_t startedKey = benchRunning_ ? 0 : key;   // after a benchmark the user's own view is redrawn
    jobTier_ = t;
    outW_ = p.width; outH_ = p.height;
    if (look.supersample) {   // 2x2 samples around each pixel centre
        p.width *= 2; p.height *= 2; p.scale *= 0.5;
        p.cx -= p.scale * 0.5; p.cy += p.scale * 0.5;
    }
    jobSimple_ = !look.supersample && !look.histogram;
    jobParams_ = p;
    if (!benchRunning_) g_flipJobSpan = span_;
    jobVariant_ = { jobFx_.formula, look.smooth ? 1 : 0, jobFx_.jx, jobFx_.jy };
    const bool plain = IsPlain(jobVariant_);
    colors_.Build(look, phase, p.maxIter);
    badge_.Trigger(t);

    if (TierGpuApi(t) == GpuApi::D3D11) {
        // The shader colours straight into the texture unless the CPU has to see the counts first.
        const uint32_t* lut = jobSimple_ ? colors_.Lut() : nullptr;
        if (plain ? gpu_.Begin(p.cx, p.cy, p.scale, p.width, p.height, p.maxIter, TierIsFp64Gpu(t), lut)
                  : gpu_.BeginVariant(jobVariant_, p.cx, p.cy, p.scale, p.width, p.height, p.maxIter, TierIsFp64Gpu(t))) {
            job_ = Job::Gpu11;
            watchedJob_ = job_;
            jobSince_ = std::chrono::steady_clock::now();
            jobThreads_ = 0;
            renderedKey_ = startedKey;
            beginRefusedAt_ = -1;
        } else if (!plain && gpu_.Ok() && !gpu_.Busy() && !gpu_.SupportsVariant(jobVariant_, TierIsFp64Gpu(t))) {
            VariantUnavailable(GpuApi::D3D11, gpu_.Error());
        } else GpuBeginRefused(GpuApi::D3D11, gpu_.Error().empty() ? "could not start a frame" : gpu_.Error());
        return;
    }
    if (ComputeBackend* be = BackendFor(t)) {
        const GpuPrecision gp = (GpuPrecision)TierGpuPrecision(t);
        if (be->BeginVariant(jobVariant_, p.cx, p.cy, p.scale, p.width, p.height, p.maxIter, gp)) {
            job_ = Job::GpuExt;
            watchedJob_ = job_;
            jobSince_ = std::chrono::steady_clock::now();
            jobThreads_ = 0;
            renderedKey_ = startedKey;
            beginRefusedAt_ = -1;
        } else if (!plain && be->Ok() && !be->Busy() && !be->SupportsVariant(jobVariant_, gp)) {
            VariantUnavailable(TierGpuApi(t), be->Error());
        } else GpuBeginRefused(TierGpuApi(t), be->Error());
        return;
    }
    if (!benchRunning_ && t == Tier::Perturb) {
        BigReal jobCx = bigCx_;
        BigReal jobCy = bigCy_;
        if (look.supersample) {
            const BigReal halfScale = BigReal::FromDouble(p.scale * 0.5);
            jobCx -= halfScale;
            jobCy += halfScale;
        }
        Perturb_SetViewCenter(p.cx, p.cy, jobCx, jobCy);
    } else {
        Perturb_ClearViewCenter();
    }
    StartCpuJob(t, p);
    watchedJob_ = job_;
    jobSince_ = std::chrono::steady_clock::now();
    renderedKey_ = startedKey;
}

void App::PrepareCpuBuffers(const FractalParams& p)
{
    const size_t px = (size_t)p.width * p.height;
    if (iters_.size() != px) iters_.assign(px, 0);
    if (rgba_.size() != (size_t)outW_ * outH_) rgba_.assign((size_t)outW_ * outH_, 0);
    tilesX_ = (p.width + kTile - 1) / kTile;
    tilesY_ = (p.height + kTile - 1) / kTile;
    tileOwner_.assign((size_t)tilesX_ * tilesY_, 0);
    srcCounts_ = nullptr;
    histWorker_.assign(jobFx_.look.histogram ? (size_t)pool_.Threads() : 0, std::vector<uint64_t>((size_t)p.maxIter + 1, 0));
    iterSum_ = 0;
}

// Histogram of escape counts over the finished image, one per worker.
void App::StartFractalPost(const uint32_t* counts)
{
    srcCounts_ = counts;
    if (!jobFx_.look.histogram) { StartColorPass(); return; }
    const FractalParams params = jobParams_;
    pool_.Start(params.height, [this, params](int y, int worker) {
        std::vector<uint64_t>& h = histWorker_[(size_t)worker];
        const size_t row = (size_t)y * params.width;
        for (int x = 0; x < params.width; ++x)
            ++h[std::min<uint32_t>(SourceCount(row + x) & 0xFFFFu, (uint32_t)params.maxIter)];
    });
    job_ = Job::Histogram;
}

// Colour the output image from the counts (averaging 2x2 samples when supersampling).
void App::StartColorPass()
{
    if (jobFx_.look.histogram) {
        std::vector<uint64_t> total((size_t)jobParams_.maxIter + 1, 0);
        for (const auto& h : histWorker_)
            for (size_t i = 0; i < total.size(); ++i) total[i] += h[i];
        colors_.Equalise(total);
    }
    const FractalParams params = jobParams_;
    const int ow = outW_, oh = outH_, tx = (ow + kTile - 1) / kTile, ty = (oh + kTile - 1) / kTile;
    const bool sumHere = jobThreads_ == 0;   // GPU counts: not summed yet (the CPU kernels already did)
    pool_.Start(tx * ty, [this, params, ow, oh, tx, sumHere](int tile, int) {
        const int x0 = (tile % tx) * kTile, y0 = (tile / tx) * kTile;
        const int x1 = std::min(x0 + kTile, ow), y1 = std::min(y0 + kTile, oh);
        const int s = params.width / ow;          // 1, or 2 when supersampling
        uint64_t sum = 0;
        auto count = [&](uint32_t v) { return std::min<uint32_t>(v & 0xFFFFu, (uint32_t)params.maxIter); };
        for (int y = y0; y < y1; ++y) {
            uint32_t* out = rgba_.data() + (size_t)y * ow;
            const size_t row = (size_t)y * s * params.width;
            if (s == 1) {
                for (int x = x0; x < x1; ++x) {
                    const uint32_t v = SourceCount(row + x);
                    sum += count(v);
                    out[x] = colors_.Color(v);
                }
            } else {
                for (int x = x0; x < x1; ++x) {
                    const size_t a = row + (size_t)x * 2, b = a + params.width;
                    uint32_t r = 2, g = 2, bl = 2;
                    for (const size_t i : { a, a + 1, b, b + 1 }) {
                        const uint32_t v = SourceCount(i);
                        sum += count(v);
                        const uint32_t c = colors_.Color(v);
                        r += c & 255; g += (c >> 8) & 255; bl += (c >> 16) & 255;
                    }
                    out[x] = (r / 4) | ((g / 4) << 8) | ((bl / 4) << 16) | 0xFF000000u;
                }
            }
        }
        if (sumHere) iterSum_.fetch_add(sum, std::memory_order_relaxed);
    });
    job_ = Job::Colorize;
}

// Other backends hand back raw counts; colour them on the CPU pool.
void App::StartColorizeJob(const uint32_t* counts)
{
    PrepareCpuBuffers(jobParams_);
    StartFractalPost(counts);
}

void App::StartCpuJob(Tier t, const FractalParams& p)
{
    PrepareCpuBuffers(p);
    jobThreads_ = pool_.Threads();

    const KernelFn kernel = GetTier(t).kernel;
    const FractalParams params = p;
    const bool inline_ = jobSimple_;
    if (!IsPlain(jobVariant_)) {   // other formulas and smooth colouring: separate kernels with 32-bit results
        const KernelExFn ex = TierKernelEx(t);
        const FractalVariant v = jobVariant_;
        raw_.resize((size_t)p.width * p.height);
        pool_.Start(tilesX_ * tilesY_, [this, ex, v, params, inline_](int tile, int worker) {
            const int x0 = (tile % tilesX_) * kTile, y0 = (tile / tilesX_) * kTile;
            const int w = std::min(kTile, params.width - x0), h = std::min(kTile, params.height - y0);
            ex(params, v, x0, y0, w, h, raw_.data());
            uint64_t sum = 0;
            for (int y = y0; y < y0 + h; ++y) {
                const size_t row = (size_t)y * params.width;
                for (int x = x0; x < x0 + w; ++x) {
                    sum += raw_[row + x] & 0xFFFFu;
                    if (inline_) rgba_[row + x] = colors_.Color(raw_[row + x]);
                }
            }
            tileOwner_[tile] = (uint16_t)worker;
            iterSum_.fetch_add(sum, std::memory_order_relaxed);
        });
        job_ = Job::Cpu;
        return;
    }
    pool_.Start(tilesX_ * tilesY_, [this, kernel, params, inline_](int tile, int worker) {
        const int tx = tile % tilesX_, ty = tile / tilesX_;
        const int x0 = tx * kTile, y0 = ty * kTile;
        const int w = std::min(kTile, params.width - x0), h = std::min(kTile, params.height - y0);
        kernel(params, x0, y0, w, h, iters_.data());
        uint64_t sum = 0;
        for (int y = y0; y < y0 + h; ++y) {
            const size_t row = (size_t)y * params.width;
            if (inline_) {
                for (int x = x0; x < x0 + w; ++x) {
                    const uint16_t it = iters_[row + x];
                    sum += it;
                    rgba_[row + x] = colors_.Color(it);
                }
            } else {
                for (int x = x0; x < x0 + w; ++x) sum += iters_[row + x];
            }
        }
        tileOwner_[tile] = (uint16_t)worker;
        iterSum_.fetch_add(sum, std::memory_order_relaxed);
    });
    job_ = Job::Cpu;
}

void App::FinishFractalJob()
{
    UploadCpuImage();
    showingGpu_ = false;
    job_ = Job::Idle;
    RecordResult(kernelMs_, iterSum_.load());
}

void App::UploadCpuImage()
{
    const int w = outW_, h = outH_;
    if ((size_t)w * h != rgba_.size()) return;   // buffers belong to a different job: nothing valid to show
    if (w != cpuTexW_ || h != cpuTexH_ || !cpuTex_) {
        // Build the replacement with the finished image as its initial data and only then retire the
        // old texture, so the screen never holds a texture whose contents are undefined.
        D3D11_TEXTURE2D_DESC td = {};
        td.Width = w; td.Height = h; td.MipLevels = 1; td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DYNAMIC;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        td.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        D3D11_SUBRESOURCE_DATA sd = { rgba_.data(), (UINT)w * 4, 0 };
        ComPtr<ID3D11Texture2D> nt;
        ComPtr<ID3D11ShaderResourceView> ns;
        if (FAILED(dev_->CreateTexture2D(&td, &sd, &nt))) return;
        if (FAILED(dev_->CreateShaderResourceView(nt.Get(), nullptr, &ns))) return;
        ReleaseComPtr(cpuSrv_);
        ReleaseComPtr(cpuTex_);
        cpuTex_ = nt.Detach();
        cpuSrv_ = ns.Detach();
        cpuTexW_ = w; cpuTexH_ = h;
        shownTileOwner_ = tileOwner_;
        shownTilesX_ = tilesX_; shownTilesY_ = tilesY_;
        shownComputeW_ = jobParams_.width; shownComputeH_ = jobParams_.height;
        return;
    }
    D3D11_MAPPED_SUBRESOURCE m;
    if (SUCCEEDED(ctx_->Map(cpuTex_, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
        for (int y = 0; y < h; ++y)
            std::memcpy((uint8_t*)m.pData + (size_t)y * m.RowPitch, rgba_.data() + (size_t)y * w, (size_t)w * 4);
        ctx_->Unmap(cpuTex_, 0);
    }
    shownTileOwner_ = tileOwner_;
    shownTilesX_ = tilesX_; shownTilesY_ = tilesY_;
    shownComputeW_ = jobParams_.width; shownComputeH_ = jobParams_.height;
}

void App::PollJob()
{
    // Watchdog: note when the current job started; a GPU frame taking over 10 s is treated as hung.
    if (job_ != watchedJob_) { watchedJob_ = job_; jobSince_ = std::chrono::steady_clock::now(); }
    const bool jobOverdue = job_ != Job::Idle && std::chrono::steady_clock::now() - jobSince_ > std::chrono::seconds(10);
    if (job_ == Job::Cpu && pool_.Done()) {
        lastWorkers_ = pool_.Stats();
        kernelMs_ = pool_.LastJobMs();
        if (jobSimple_) FinishFractalJob();
        else StartFractalPost(IsPlain(jobVariant_) ? nullptr : raw_.data());
    } else if (job_ == Job::GpuExt) {
        const uint32_t* counts = nullptr;
        ComputeBackend* be = BackendFor(jobTier_);
        const bool done = be->Poll(extKernelMs_, counts);
        if (done && counts) { kernelMs_ = extKernelMs_; lastWorkers_.clear(); StartColorizeJob(counts); }   // the pool only colours
        // A backend that errored (Poll false but no longer busy, or "done" with no data) or hung would
        // otherwise leave job_ stuck and the display frozen: drop that API and carry on with another mode.
        else if (done || !be->Busy() || jobOverdue) GpuJobFailed(TierGpuApi(jobTier_), jobOverdue ? "timed out" : be->Error());
    } else if (job_ == Job::Histogram && pool_.Done()) {
        StartColorPass();
    } else if (job_ == Job::Colorize && pool_.Done()) {
        FinishFractalJob();
    } else if (job_ == Job::Gpu11) {
        double ms; uint64_t iters; const uint32_t* counts = nullptr;
        if (gpu_.Poll(ms, iters, counts)) {
            if (counts) { kernelMs_ = ms; lastWorkers_.clear(); StartColorizeJob(counts); }
            else {
                showingGpu_ = true;
                job_ = Job::Idle;
                RecordResult(ms, iters);
            }
        } else if (jobOverdue) {
            GpuJobFailed(GpuApi::D3D11, "timed out");
        }
    }
}

// Begin() may refuse now and then (still busy), so only a full second of refusals counts as a failure.
// Without this the same frame, or the same benchmark item, would be retried forever.
void App::GpuBeginRefused(GpuApi api, const std::string& why)
{
    if (beginRefusedAt_ < 0) { beginRefusedAt_ = time_; return; }
    if (time_ - beginRefusedAt_ < 1.0) return;
    beginRefusedAt_ = -1;
    GpuJobFailed(api, why);
}

void App::VariantUnavailable(GpuApi api, const std::string& why)
{
    // Keep caps_.ok[(int)api] alive: only this shader variant failed on this backend.
    // ActiveTier() skips this backend for the failing variant and falls back cleanly.
    beginRefusedAt_ = -1;
    job_ = Job::Idle;
    gpuFault_ = std::string(GpuApiName(api)) + " could not compile this fractal variant (" +
                (why.empty() ? "unsupported" : why) + "); switched to another mode (plain Mandelbrot still works)";
    OutputDebugStringA(("SimdShowcase: " + gpuFault_ + "\n").c_str());
}

void App::GpuJobFailed(GpuApi api, const std::string& why)
{
    if (benchRunning_) {             // drop this API's remaining items and carry on with the next one
        const size_t from = std::min(benchIdx_, benchQueue_.size());
        benchQueue_.erase(std::remove_if(benchQueue_.begin() + from, benchQueue_.end(),
            [&](const BenchItem& b) { return IsGpuTier(b.tier) && TierGpuApi(b.tier) == api; }), benchQueue_.end());
        benchRep_ = 0; benchBadSamples_ = 0; benchBestMs_ = 0; benchBestGiter_ = 0;
        if (benchIdx_ >= benchQueue_.size()) { benchRunning_ = false; benchStatus_ = "Finished."; appliedThreads_ = -1; }
    }
    caps_.ok[(int)api] = false;
    caps_.fp64[(int)api] = false;
    job_ = Job::Idle;
    gpuFault_ = std::string(GpuApiName(api)) + " stopped working (" + (why.empty() ? "unknown error" : why) + ") and was switched off";
    OutputDebugStringA(("SimdShowcase: " + gpuFault_ + "\n").c_str());
}

void App::RecordResult(double ms, uint64_t iterations)
{
    shownTier_ = jobTier_;
    g_flipShownSpan = g_flipJobSpan;
    const ComputeBackend* timingBackend = BackendFor(jobTier_);
    lastHostTiming_ = timingBackend && timingBackend->LastTimingIsHost();
    const bool validMs = std::isfinite(ms) && ms > 0.0;
    if (validMs) {
        lastMs_ = ms;
        lastGiter_ = (double)iterations / (ms * 1e6);
        lastMpix_ = (double)outW_ * outH_ / (ms * 1e3);
        history_[histPos_] = (float)lastGiter_;
        histPos_ = (histPos_ + 1) % (int)history_.size();
    }

    if (!jobIsBench_) {
        const double wallMs = jobSince_.time_since_epoch().count() != 0
            ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - jobSince_).count()
            : 0.0;
        const double frameMs = validMs ? ms : wallMs;
        if (jobFx_.look.supersample && frameMs > 450.0) {
            ssGuarded_ = true;
            ssGuardTier_ = jobTier_;
            ssGuardFormula_ = jobFx_.formula;
            ssGuardMaxIter_ = jobParams_.maxIter;
            ssGuardRes_ = resScale_;
            ssGuardSpan_ = span_;
            ++ssGuardTrips_;
        } else if (ssGuarded_ && ssGuardTrips_ < 2 && validMs && ms < 60.0) {
            ssGuarded_ = false;
        }
        return;
    }
    if (!benchRunning_ || jobBenchRunId_ != benchRunId_) return;
    if (!validMs || lastHostTiming_) {
        // Host elapsed time includes queueing and readback, so never rank it as GPU time.
        // Disjoint/corrupt GPU timestamp: skip sample and retry without recording a fake spike.
        if (++benchBadSamples_ <= 3) return;
        // Too many consecutive invalid timings on this tier: move on without corrupting results.
        benchBadSamples_ = 0;
        if (benchBestMs_ > 0.0 && benchIdx_ < benchQueue_.size()) {
            const BenchItem& item = benchQueue_[benchIdx_];
            benchResults_.push_back({ item.tier, item.threads, unroll_, benchBestMs_, benchBestGiter_ });
        }
        benchRep_ = 0; benchBestMs_ = 0; benchBestGiter_ = 0;
        if (++benchIdx_ >= benchQueue_.size()) {
            benchRunning_ = false;
            benchStatus_ = "Finished.";
            appliedThreads_ = -1;
        }
        return;
    }
    benchBadSamples_ = 0;
    if (benchBestMs_ <= 0.0 || ms < benchBestMs_) { benchBestMs_ = ms; benchBestGiter_ = lastGiter_; }
    if (++benchRep_ < kBenchReps) return;
    if (benchIdx_ < benchQueue_.size()) {
        const BenchItem& item = benchQueue_[benchIdx_];
        benchResults_.push_back({ item.tier, item.threads, unroll_, benchBestMs_, benchBestGiter_ });
    }
    benchRep_ = 0; benchBestMs_ = 0; benchBestGiter_ = 0;
    if (++benchIdx_ >= benchQueue_.size()) {
        benchRunning_ = false;
        benchStatus_ = "Finished.";
        appliedThreads_ = -1;   // restore the interactive thread count
    }
}

// ---------------------------------------------------------------------------
// Benchmark
// ---------------------------------------------------------------------------

void App::BenchStart(bool includeDisabled)
{
    ++benchRunId_;
    benchQueue_.clear();
    benchResults_.clear();
    for (int i = 0; i < kTierCount; ++i) {
        const Tier t = (Tier)i;
        if ((!includeDisabled && !enabled_[i]) || !TierSupported(t, cpu_, caps_)) continue;
        if (IsGpuTier(t)) { benchQueue_.push_back({ t, 0 }); continue; }
        if (benchSingleThread_ && threads_ > 1) benchQueue_.push_back({ t, 1 });
        benchQueue_.push_back({ t, threads_ });
    }
    benchIdx_ = 0; benchRep_ = 0; benchBadSamples_ = 0;
    benchBestMs_ = 0; benchBestGiter_ = 0;
    benchRunning_ = !benchQueue_.empty();
    benchStatus_ = benchRunning_ ? "Running..." : "No enabled modes to benchmark.";
}

void App::BenchExport()
{
    std::error_code ec;
    fs::create_directories(ResultsDir(), ec);
    const std::string brand = SanitizeProfileFilename(cpu_.brand.empty() ? "Unknown CPU" : cpu_.brand);
    const std::string timestamp = CurrentUtcTimestampIso8601();
    const std::string gpu = SanitizeProfileFilename(FormatGpuDeviceName(gpuCard_));
    const fs::path file = UniqueProfilePath(ResultsDir(), brand + "-" + gpu + "-" + timestamp, ".csv");
    std::ofstream out(file);
    out << "cpu,gpu,timestamp_utc,tier,threads,unroll,ms,giter_per_s,app_version,width,height,iterations\n";
    for (auto& r : benchResults_)
        out << brand << ',' << gpu << ',' << timestamp << ',' << GetTier(r.tier).name << ',' << r.threads << ',' << r.unroll << ',' << r.ms << ',' << r.giter
            << ',' << SIMD_SHOWCASE_VERSION << ',' << kBenchW << ',' << kBenchH << ',' << kBenchIter << '\n';
    out.flush();
    benchStatus_ = out.good() ? ("Saved " + file.string()) : ("Error: failed to write " + file.string());
}

void App::BenchFinishCli()
{
    if (benchOut_.empty() || benchPending_ || benchRunning_ || benchResults_.empty()) return;
    std::ofstream out{ fs::path(benchOut_) };
    out << "tier,threads,ms,giter_per_s\n";
    for (auto& r : benchResults_) out << GetTier(r.tier).name << ',' << r.threads << ',' << r.ms << ',' << r.giter << '\n';
    benchOut_.clear();
    PostQuitMessage(0);
}

void App::BenchImport()
{
    imported_.clear();
    std::map<std::string, unsigned> runCounts;
    std::error_code ec;
    for (auto& e : fs::directory_iterator(ResultsDir(), ec)) {
        if (e.path().extension() != ".csv") continue;
        std::ifstream in(e.path());
        std::string line;
        std::getline(in, line); // header
        std::map<std::string, std::string> fileLabels;
        const bool modern = line.find("cpu,gpu,timestamp_utc,") == 0;
        while (std::getline(in, line)) {
            std::stringstream ss(line);
            std::string cpu, gpu, timestamp, tier, threads, unroll, ms, giter;
            if (!std::getline(ss, cpu, ',')) continue;
            if (modern) {
                if (!std::getline(ss, gpu, ',') || !std::getline(ss, timestamp, ',') || !std::getline(ss, tier, ',') ||
                    !std::getline(ss, threads, ',') || !std::getline(ss, unroll, ',') || !std::getline(ss, ms, ',') || !std::getline(ss, giter, ',')) continue;
            } else if (!std::getline(ss, tier, ',') || !std::getline(ss, threads, ',') || !std::getline(ss, unroll, ',') ||
                       !std::getline(ss, ms, ',') || !std::getline(ss, giter, ',')) continue;
            if (modern) {
                std::string version, w, h, it;
                if (!std::getline(ss, version, ',') || !std::getline(ss, w, ',') ||
                    !std::getline(ss, h, ',') || !std::getline(ss, it, ',') ||
                    w != std::to_string(kBenchW) || h != std::to_string(kBenchH) || it != std::to_string(kBenchIter)) continue;
            }
            const int ti = TierFromName(tier);
            if (ti < 0) continue;
            char* end = nullptr;
            const double val = std::strtod(giter.c_str(), &end);
            if (end == giter.c_str() || !std::isfinite(val) || val <= 0.0) continue;
            std::string label = cpu;
            if (modern) { if (!gpu.empty()) label += " / " + gpu; if (!timestamp.empty()) label += " / " + timestamp; }
            auto& run = fileLabels[label];
            if (run.empty()) {
                const unsigned index = ++runCounts[label];
                run = label + (index > 1 ? " #" + std::to_string(index) : "") + " [CSV]";
            }
            double& best = imported_[run][ti];
            best = std::max(best, val);
        }
    }
    benchStatus_ = "Loaded " + std::to_string(imported_.size()) + " run(s) from " + ResultsDir().string();
}

// ---------------------------------------------------------------------------
// Frame
// ---------------------------------------------------------------------------

void App::Frame()
{
    ImGuiIO& io = ImGui::GetIO();
    const float dt = std::min(io.DeltaTime, 0.1f);
    time_ += dt;
    winW_ = io.DisplaySize.x; winH_ = io.DisplaySize.y;

    PollStartup();
    if (modeFlip_) ModeFlipStep();
    // Settings come from the ini, which ImGui reads during the first NewFrame: apply them once that's done.
    if (ImGui::GetFrameCount() == 2) {
        ApplyPerfSettings();
        if (checkUpdates_ && !offline_) Updater::CheckAsync(updateChannel_ ? Updater::Channel::Nightly : Updater::Channel::Stable);
        // Command-line UI switches win over the saved state.
        if (uiTabArg_ >= 0) { pane_ = uiTabArg_; inspectorOpen_ = true; }
        if (statsArg_) statsOpen_ = true;
        if (wallArg_) pinWall_ = true;
    }
    if (benchPending_ && Startup::Done()) { benchPending_ = false; BenchStart(true); }   // --bench: include every GPU API
    if (restartForUpdate_) {
        restartForUpdate_ = false;
        if (Updater::InstallAndRestart()) PostQuitMessage(0);   // the new exe is already starting
    }
    const bool hadFxArgs = !fxArgs_.empty();
    if (ImGui::GetFrameCount() >= 2) UpdateFractalOptions(dt);
    if (hadFxArgs && fxArgs_.empty() && hasCliBigView_) {
        bigCx_ = cliBigCx_;
        bigCy_ = cliBigCy_;
        bigSpan_ = cliBigSpan_;
        useBigView_ = cliWantBigView_;
        SyncDoubleFromBigView();
        autoZoom_ = false;
        hasCliBigView_ = false;
    }
    SyncBigViewFromExternal();
    HandleInput(dt);
    UpdateHardwareCards(dt);
    UpdateVisualizer(dt);
    UpdateDemos(dt);
    if (autoIter_) {
        const int maxCap = (ActiveTier() == Tier::Perturb) ? 32768 : 8000;
        const double mult = (ActiveTier() == Tier::Perturb && span_ < 1e-12) ? 160.0 : 80.0;
        maxIter_ = std::clamp((int)(200 + mult * std::log2(3.5 / span_)), 200, maxCap);
    }

    PollJob();
    BenchFinishCli();
    // Labs and the benchmark take turns: a lab waits for the in-flight frame and for a running benchmark.
    if (labPending_ && job_ == Job::Idle && !labRunning_ && !precRunning_ && !benchRunning_ && !ScalingSweepRunning()) LabStart();
    if (precPending_ && job_ == Job::Idle && !precRunning_ && !labRunning_ && !benchRunning_ && !ScalingSweepRunning()) PrecLabStart();
    if (scalingPending_ && Startup::Done() && !benchPending_ && job_ == Job::Idle &&
        !labRunning_ && !precRunning_ && !labPending_ && !precPending_ && !benchRunning_ && !ScalingSweepRunning()) {
        scalingPending_ = false;
        scaling_.Start(cpu_);
    }
    StartJob();

    DrawBackground();
    if (!uiHidden_) {
        UiRail();
        if (inspectorOpen_) UiInspector();
        if (pinWall_ && !noWall_) UiPinnedWall();
        if (sheet_ != Sheet::None) UiSheet();
        if (statsOpen_) UiStatsCard();
        UiHud();
    } else UiRestoreHint();
    Startup::DrawSplash(dt);
    UiCommandPalette();

    const ImGuiViewport* vp = ImGui::GetMainViewport();
    if (!Startup::SplashActive() && !uiHidden_) {
        const Demos::Rect safe = SafeArea();   // the badge lands in the corner of the picture, not on a panel
        const Layout l = ComputeLayout();
        const float badgeRight = sheet_ != Sheet::None ? l.sheetX
                                 : (pinWall_ && !noWall_ ? winW_ - l.m - l.inspW : winW_);
        const bool badgeFits = badgeRight - safe.x0 >= Glass::Em() * 14.0f;
        const float badgeW = badgeFits ? (badgeRight - safe.x0) : (safe.x1 - safe.x0);
        ImDrawList* badgeDl = badgeFits ? ImGui::GetForegroundDrawList() : ImGui::GetBackgroundDrawList();
        badge_.Draw(badgeDl, ImVec2(vp->Pos.x + safe.x0, vp->Pos.y), ImVec2(badgeW, safe.y1), dt, time_);
    }
}

void App::SyncDoubleFromBigView()
{
    cx_ = bigCx_.ToDouble();
    cy_ = bigCy_.ToDouble();
    span_ = std::max(1e-300, bigSpan_.ToDouble());
    syncedCx_ = cx_;
    syncedCy_ = cy_;
    syncedSpan_ = span_;
}

void App::SyncBigFromDoubleView()
{
    bigCx_ = BigReal::FromDouble(cx_);
    bigCy_ = BigReal::FromDouble(cy_);
    bigSpan_ = BigReal::FromDouble(span_);
    useBigView_ = false;
    syncedCx_ = cx_;
    syncedCy_ = cy_;
    syncedSpan_ = span_;
}

void App::SyncBigViewFromExternal()
{
    if (cx_ != syncedCx_ || cy_ != syncedCy_ || span_ != syncedSpan_) SyncBigFromDoubleView();
}

void App::HandleInput(float dt)
{
    if (winW_ <= 0 || winH_ <= 0) return;
    ImGuiIO& io = ImGui::GetIO();
    const bool bigNav = (ActiveTier() == Tier::Perturb) || useBigView_;
    if (autoZoom_ && !Measuring() && !paused_) {
        if (bigNav) {
            const BigReal minSpan = (ActiveTier() == Tier::Perturb) ? BigReal::FromString("1e-65") : BigReal::FromDouble(2e-13);
            bigSpan_ *= BigReal::FromDouble(std::exp(-zoomSpeed_ * dt));
            if (bigSpan_ < minSpan) bigSpan_ = BigReal::FromDouble(3.5);
            if (bigSpan_ < BigReal::FromString("1e-12")) useBigView_ = true;
            SyncDoubleFromBigView();
        } else {
            span_ *= std::exp(-zoomSpeed_ * dt);
            if (span_ < 2e-13) span_ = 3.5;
            SyncBigFromDoubleView();
        }
    }
    if (!io.WantCaptureKeyboard) {
        static const ImGuiKey keys[10] = { ImGuiKey_1, ImGuiKey_2, ImGuiKey_3, ImGuiKey_4, ImGuiKey_5,
                                           ImGuiKey_6, ImGuiKey_7, ImGuiKey_8, ImGuiKey_9, ImGuiKey_0 };
        for (int i = 0; i < 10; ++i)
            if (ImGui::IsKeyPressed(keys[i], false) && TierSupported(kHotkeys[i], cpu_, caps_)) {
                manualTier_ = kHotkeys[i]; autoTier_ = false;
            }
        if (ImGui::IsKeyPressed(ImGuiKey_A, false)) autoTier_ = true;
        if (ImGui::IsKeyPressed(ImGuiKey_Space, false)) autoZoom_ = !autoZoom_;
        if (ImGui::IsKeyPressed(ImGuiKey_T, false)) showTiles_ = !showTiles_;
        if (ImGui::IsKeyPressed(ImGuiKey_B, false)) ToggleSheet(Sheet::Bench);
        if (ImGui::IsKeyPressed(ImGuiKey_L, false)) ToggleSheet(Sheet::Labs, 0);
        if (ImGui::IsKeyPressed(ImGuiKey_Q, false)) ToggleSheet(Sheet::Labs, 1);
        if (ImGui::IsKeyPressed(ImGuiKey_S, false)) ToggleSheet(Sheet::Settings);
        if (ImGui::IsKeyPressed(ImGuiKey_H, false) && !io.KeyCtrl) { uiHidden_ = !uiHidden_; restoreHintT_ = 3.0f; }
        // Esc closes the sheet (an open picker or colour popup closes first, on its own).
        if (ImGui::IsKeyPressed(ImGuiKey_Escape, false) && !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId)) sheet_ = Sheet::None;
        if (ImGui::IsKeyPressed(ImGuiKey_V, false)) { visMode_ = !visMode_; if (visMode_) demoMode_ = false; }
        if (ImGui::IsKeyPressed(ImGuiKey_P, false) || ImGui::IsKeyPressed(ImGuiKey_Pause, false)) paused_ = !paused_;
        if (ImGui::IsKeyPressed(ImGuiKey_D, false)) { demoMode_ = !demoMode_; if (demoMode_) visMode_ = false; }
        if (demoMode_ && ImGui::IsKeyPressed(ImGuiKey_N, false)) { int n = demos_.Current(); do n = (n + 1) % demos_.Count(); while (!demos_.Visible(n) && n != demos_.Current()); demos_.Select(n); }
        if (demoMode_ && ImGui::IsKeyPressed(ImGuiKey_R, false)) { if (Demos::Demo* d = demos_.Cur()) d->Reset(); }
        if (ImGui::IsKeyPressed(ImGuiKey_N, false) && visMode_) { scene_ = (VisScene)(((int)scene_ + 1) % kVisSceneCount); sceneTitleT_ = 0; visCycleT_ = 0; }
    }
    if (io.WantCaptureMouse || benchRunning_ || demoMode_) return;   // demos read the mouse themselves (UpdateDemos)
    const double aspect = (double)winH_ / winW_;
    if (io.MouseWheel != 0) {
        const double f = std::pow(0.8, (double)io.MouseWheel);
        if (bigNav) {
            const double u = io.MousePos.x / winW_ - 0.5;
            const double v = (io.MousePos.y / winH_ - 0.5) * aspect;
            const BigReal minSpan = (ActiveTier() == Tier::Perturb) ? BigReal::FromString("1e-65") : BigReal::FromDouble(1e-15);
            const BigReal maxSpan = BigReal::FromDouble(8.0);
            BigReal newSpan = bigSpan_ * BigReal::FromDouble(f);
            if (newSpan < minSpan) newSpan = minSpan;
            if (newSpan > maxSpan) newSpan = maxSpan;
            const BigReal k = BigReal::FromDouble(1.0) - (newSpan / bigSpan_);
            bigCx_ += bigSpan_ * BigReal::FromDouble(u) * k;
            bigCy_ -= bigSpan_ * BigReal::FromDouble(v) * k;
            bigSpan_ = newSpan;
            if (bigSpan_ < BigReal::FromString("1e-12")) useBigView_ = true;
            SyncDoubleFromBigView();
        } else {
            const double mx = cx_ + (io.MousePos.x / winW_ - 0.5) * span_;
            const double my = cy_ - (io.MousePos.y / winH_ - 0.5) * span_ * aspect;
            cx_ = mx + (cx_ - mx) * f; cy_ = my + (cy_ - my) * f;
            span_ = std::clamp(span_ * f, 1e-15, 8.0);
            SyncBigFromDoubleView();
        }
    }
    FractalMouse();
    if (ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
        if (bigNav) {
            bigCx_ -= bigSpan_ * BigReal::FromDouble((double)io.MouseDelta.x / winW_);
            bigCy_ += bigSpan_ * BigReal::FromDouble((double)io.MouseDelta.y / winH_ * aspect);
            SyncDoubleFromBigView();
        } else {
            cx_ -= io.MouseDelta.x / winW_ * span_;
            cy_ += io.MouseDelta.y / winH_ * span_ * aspect;
            SyncBigFromDoubleView();
        }
        autoZoom_ = false;
    }
}

void App::DrawBackground()
{
    ImDrawList* dl = ImGui::GetBackgroundDrawList();
    const ImVec2 p0(0, 0), p1(winW_, winH_);
    dl->AddRectFilled(p0, p1, IM_COL32(0, 0, 0, 255));
    // Show the newest complete image. Whichever source is current may not have delivered a frame
    // yet (first use, or just after a resize), so fall back to the other fractal image and finally
    // to the last visualizer frame rather than showing nothing or an uninitialised texture.
    ID3D11ShaderResourceView* srv = showingGpu_ ? gpu_.Srv() : cpuSrv_;
    if (!srv) srv = showingGpu_ ? cpuSrv_ : gpu_.Srv();
    if (demoMode_ && !benchRunning_ && demoSrv_) srv = demoSrv_.Get();
    else if (visMode_ && !benchRunning_ && visSrv_) srv = visSrv_;
    else if (!srv && visSrv_ && !visMode_) srv = visSrv_;   // fractal not ready after leaving the visualizer: hold its last frame
    if (srv) dl->AddImage((ImTextureID)(intptr_t)srv, p0, p1);
    if (modeFlip_) ModeFlipCheck(srv);
    Glass::UpdateBackdrop(srv);   // frosted-glass panels sample a blurred copy of this
    if (demoMode_ && !benchRunning_) { DrawDemoOverlay(); return; }
    if (visMode_ && !benchRunning_) { DrawVisualizerOverlay(); return; }

    if (showTiles_ && !IsGpuTier(shownTier_) && shownTilesX_ > 0) {
        const float tw = winW_ / ((float)shownComputeW_ / kTile), th = winH_ / ((float)shownComputeH_ / kTile);
        const int n = std::max(1, (int)lastWorkers_.size());
        for (int ty = 0; ty < shownTilesY_; ++ty)
            for (int tx = 0; tx < shownTilesX_; ++tx) {
                const int w = shownTileOwner_[(size_t)ty * shownTilesX_ + tx];
                const ImVec2 a(tx * tw, ty * th), b(a.x + tw, a.y + th);
                dl->AddRectFilled(a, b, WorkerColor(w, n, 0.28f));
                dl->AddRect(a, b, IM_COL32(0, 0, 0, 90));
            }
    }
}

// ---------------------------------------------------------------------------
// Extensions Lab
// ---------------------------------------------------------------------------

void App::LabStart()
{
    labPending_ = false;
    if (labRunning_) return;
    if (labThread_.joinable()) labThread_.join();
    {
        std::lock_guard<std::mutex> lock(labMutex_);
        for (auto& r : labResults_) r = LabResult{};
    }
    labCancel_ = false;
    labRunning_ = true;
    labThread_ = std::thread([this] {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
        const auto& tests = LabTests();
        for (size_t i = 0; i < tests.size(); ++i) {
            if (labCancel_) break;
            if (!tests[i].supported(cpu_)) continue;
            labCurrent_ = (int)i;
            LabResult r = tests[i].run();
            std::lock_guard<std::mutex> lock(labMutex_);
            labResults_[i] = std::move(r);
        }
        labCurrent_ = -1;
        labRunning_ = false;
    });
}

// ---------------------------------------------------------------------------
// Low-Precision Lab (tensor cores)
// ---------------------------------------------------------------------------

void App::PrecLabStart()
{
    precPending_ = false;
    if (precRunning_) return;
    if (precThread_.joinable()) precThread_.join();
    {
        std::lock_guard<std::mutex> lock(precMutex_);
        precResults_.clear();
    }
    precCancel_ = false;
    precRunning_ = true;
    precThread_ = std::thread([this] {
        std::vector<TensorResult> r = RunTensorLab(&precCancel_);
        std::lock_guard<std::mutex> lock(precMutex_);
        precResults_ = std::move(r);
        precRunning_ = false;
    });
}

