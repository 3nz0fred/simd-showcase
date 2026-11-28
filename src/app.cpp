#include "app.h"

#include <windows.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "imgui.h"
#include "imgui_internal.h"
#include "version.h"

namespace fs = std::filesystem;

namespace {
constexpr int kTile = 64;

// Must match Palette() in the GPU shader.
uint32_t Palette(int i)
{
    const float t = i * 0.025f;
    auto ch = [&](float ph) { return (uint32_t)std::lround(255.0f * (0.5f + 0.5f * std::cos(6.2831853f * (t + ph)))); };
    return ch(0.0f) | (ch(0.15f) << 8) | (ch(0.30f) << 16) | 0xFF000000u;
}

// Tier priority for "auto" mode, best first.
const Tier kAutoOrder[] = { Tier::CudaFP64, Tier::D3D12FP64, Tier::D3D11FP64, Tier::CudaFP32, Tier::D3D12FP32, Tier::D3D11FP32,
                            Tier::AVX10_2, Tier::AVX10_1, Tier::AVX512, Tier::AVX512VL, Tier::AVX2, Tier::FMA4, Tier::AVX,
                            Tier::SSE41, Tier::SSE3, Tier::SSE2, Tier::SSE, Tier::MMX, Tier::Scalar };
// Number-key shortcuts 1..9, 0
const Tier kHotkeys[] = { Tier::Scalar, Tier::MMX, Tier::SSE, Tier::SSE2, Tier::AVX, Tier::AVX2,
                          Tier::AVX512, Tier::AVX10_1, Tier::AVX10_2, Tier::CudaFP32 };

// Benchmark scene: the whole set, fixed size, so results compare across machines.
constexpr int kBenchW = 1280, kBenchH = 720, kBenchIter = 1024, kBenchReps = 3;
constexpr double kBenchCx = -0.65, kBenchCy = 0.0, kBenchSpan = 3.2;

ImU32 WorkerColor(int w, int n, float a) { return ImColor::HSV(n > 0 ? (float)w / (float)n : 0.0f, 0.75f, 1.0f, a); }

fs::path ResultsDir()
{
    wchar_t buf[MAX_PATH];
    GetModuleFileNameW(nullptr, buf, MAX_PATH);
    return fs::path(buf).parent_path() / "results";
}

std::string Sanitize(std::string s)
{
    for (char& c : s) if (c == ',' || c == '\\' || c == '/' || c == ':' || c == '*' || c == '?' || c == '"' || c == '<' || c == '>' || c == '|') c = ' ';
    return s;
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
    cpu_ = DetectCpu();
    gpu_.Init(dev, ctx);
    d3d12_.reset(CreateD3D12Backend());
    cuda_.reset(CreateCudaBackend());
    caps_.d3d11 = gpu_.Ok();
    caps_.d3d11Fp64 = gpu_.SupportsDoubles();
    caps_.d3d12 = d3d12_->Ok();
    caps_.d3d12Fp64 = d3d12_->Ok() && d3d12_->SupportsFp64();
    caps_.cuda = cuda_->Ok();
    labResults_.resize(LabTests().size());
    for (int i = 0; i < kTierCount; ++i) enabled_[i] = !IsGpuTier((Tier)i);
    threads_ = (int)cpu_.logical.size();
    ApplyThreadSettings();
    return true;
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
            { L"AVX512VL", Tier::AVX512VL } };
        for (auto& a : aliases) if (v == a.alias) { manualTier_ = a.t; autoTier_ = false; }
    }
    if (s.find(L"--tiles") != std::wstring::npos) showTiles_ = true;
    if (s.find(L"--gallery") != std::wstring::npos) showGallery_ = true;
    if (s.find(L"--nowall") != std::wstring::npos) showWall_ = false;
    if (s.find(L"--bench") != std::wstring::npos) { showBench_ = true; BenchStart(); }
    if (s.find(L"--lab") != std::wstring::npos) { showLab_ = true; labPending_ = true; }
}

void App::Shutdown()
{
    // Let in-flight work finish before the pool and backends are destroyed.
    while ((job_ == Job::Cpu || job_ == Job::Colorize) && !pool_.Done()) Sleep(1);
    if (labThread_.joinable()) labThread_.join();
    gpu_.Shutdown();
    if (cpuSrv_) cpuSrv_->Release();
    if (cpuTex_) cpuTex_->Release();
}

Tier App::ActiveTier() const
{
    if (!autoTier_) return TierSupported(manualTier_, cpu_, caps_) ? manualTier_ : Tier::Scalar;
    for (Tier t : kAutoOrder)
        if (enabled_[(int)t] && TierSupported(t, cpu_, caps_)) return t;
    return Tier::Scalar;
}

ComputeBackend* App::BackendFor(Tier t) const
{
    switch (TierGpuApi(t)) {
    case GpuApi::D3D12: return d3d12_.get();
    case GpuApi::Cuda:  return cuda_.get();
    default:            return nullptr;
    }
}

void App::ApplyThreadSettings()
{
    if (job_ != Job::Idle) return;
    const int want = benchRunning_ && benchIdx_ < benchQueue_.size() && !IsGpuTier(benchQueue_[benchIdx_].tier)
                         ? benchQueue_[benchIdx_].threads : threads_;
    if (want == appliedThreads_ && pinMode_ == appliedPin_) return;
    std::vector<int> order;
    if (pinMode_ == 1) order = cpu_.spreadOrder;
    else if (pinMode_ == 2) for (auto& l : cpu_.logical) order.push_back(l.index);
    pool_.Resize(want, order);
    appliedThreads_ = want;
    appliedPin_ = pinMode_;
}

// ---------------------------------------------------------------------------
// Jobs
// ---------------------------------------------------------------------------

void App::StartJob()
{
    if (job_ != Job::Idle || labRunning_ || labPending_) return;
    ApplyThreadSettings();

    FractalParams p{};
    Tier t;
    jobIsBench_ = benchRunning_;
    if (benchRunning_) {
        const BenchItem& item = benchQueue_[benchIdx_];
        t = item.tier;
        p.cx = kBenchCx; p.cy = kBenchCy;
        p.width = kBenchW; p.height = kBenchH;
        p.scale = kBenchSpan / kBenchW;
        p.maxIter = kBenchIter;
    } else {
        t = ActiveTier();
        p.cx = cx_; p.cy = cy_;
        p.width = std::max(64, (int)(winW_ * resScale_));
        p.height = std::max(64, (int)(winH_ * resScale_));
        p.scale = span_ / p.width;
        p.maxIter = maxIter_;
    }
    p.unroll = unroll_;
    jobTier_ = t;
    jobParams_ = p;
    badge_.Trigger(t);

    if (TierGpuApi(t) == GpuApi::D3D11) {
        if (gpu_.Begin(p.cx, p.cy, p.scale, p.width, p.height, p.maxIter, TierIsFp64Gpu(t))) {
            job_ = Job::Gpu11;
            jobThreads_ = 0;
        }
        return;
    }
    if (ComputeBackend* be = BackendFor(t)) {
        if (be->Begin(p.cx, p.cy, p.scale, p.width, p.height, p.maxIter, TierIsFp64Gpu(t))) {
            job_ = Job::GpuExt;
            jobThreads_ = 0;
        }
        return;
    }
    StartCpuJob(t, p);
}

void App::PrepareCpuBuffers(const FractalParams& p)
{
    const size_t px = (size_t)p.width * p.height;
    if (iters_.size() != px) { iters_.assign(px, 0); rgba_.assign(px, 0); }
    tilesX_ = (p.width + kTile - 1) / kTile;
    tilesY_ = (p.height + kTile - 1) / kTile;
    tileOwner_.assign((size_t)tilesX_ * tilesY_, 0);
    if (lutIter_ != p.maxIter) {
        lut_.resize(p.maxIter + 1);
        for (int i = 0; i < p.maxIter; ++i) lut_[i] = Palette(i);
        lut_[p.maxIter] = 0xFF000000u;
        lutIter_ = p.maxIter;
    }
    iterSum_ = 0;
}

// D3D12 / CUDA hand back raw counts; colour them on the CPU pool.
void App::StartColorizeJob(const uint32_t* counts)
{
    PrepareCpuBuffers(jobParams_);
    const FractalParams params = jobParams_;
    pool_.Start(tilesX_ * tilesY_, [this, counts, params](int tile, int worker) {
        const int tx = tile % tilesX_, ty = tile / tilesX_;
        const int x0 = tx * kTile, y0 = ty * kTile;
        const int w = std::min(kTile, params.width - x0), h = std::min(kTile, params.height - y0);
        uint64_t sum = 0;
        for (int y = y0; y < y0 + h; ++y) {
            const size_t row = (size_t)y * params.width;
            for (int x = x0; x < x0 + w; ++x) {
                const uint32_t c = counts[row + x];
                sum += c;
                rgba_[row + x] = lut_[std::min<uint32_t>(c, (uint32_t)params.maxIter)];
            }
        }
        tileOwner_[tile] = (uint8_t)worker;
        iterSum_.fetch_add(sum, std::memory_order_relaxed);
    });
    job_ = Job::Colorize;
}

void App::StartCpuJob(Tier t, const FractalParams& p)
{
    PrepareCpuBuffers(p);
    jobThreads_ = pool_.Threads();

    const KernelFn kernel = GetTier(t).kernel;
    const FractalParams params = p;
    pool_.Start(tilesX_ * tilesY_, [this, kernel, params](int tile, int worker) {
        const int tx = tile % tilesX_, ty = tile / tilesX_;
        const int x0 = tx * kTile, y0 = ty * kTile;
        const int w = std::min(kTile, params.width - x0), h = std::min(kTile, params.height - y0);
        kernel(params, x0, y0, w, h, iters_.data());
        uint64_t sum = 0;
        for (int y = y0; y < y0 + h; ++y) {
            const size_t row = (size_t)y * params.width;
            for (int x = x0; x < x0 + w; ++x) {
                const uint16_t it = iters_[row + x];
                sum += it;
                rgba_[row + x] = lut_[std::min<int>(it, params.maxIter)];
            }
        }
        tileOwner_[tile] = (uint8_t)worker;
        iterSum_.fetch_add(sum, std::memory_order_relaxed);
    });
    job_ = Job::Cpu;
}

void App::UploadCpuImage()
{
    const int w = jobParams_.width, h = jobParams_.height;
    if (w != cpuTexW_ || h != cpuTexH_ || !cpuTex_) {
        if (cpuSrv_) { cpuSrv_->Release(); cpuSrv_ = nullptr; }
        if (cpuTex_) { cpuTex_->Release(); cpuTex_ = nullptr; }
        D3D11_TEXTURE2D_DESC td = {};
        td.Width = w; td.Height = h; td.MipLevels = 1; td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DYNAMIC;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        td.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        if (FAILED(dev_->CreateTexture2D(&td, nullptr, &cpuTex_))) return;
        dev_->CreateShaderResourceView(cpuTex_, nullptr, &cpuSrv_);
        cpuTexW_ = w; cpuTexH_ = h;
    }
    D3D11_MAPPED_SUBRESOURCE m;
    if (SUCCEEDED(ctx_->Map(cpuTex_, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
        for (int y = 0; y < h; ++y)
            std::memcpy((uint8_t*)m.pData + (size_t)y * m.RowPitch, rgba_.data() + (size_t)y * w, (size_t)w * 4);
        ctx_->Unmap(cpuTex_, 0);
    }
    shownTileOwner_ = tileOwner_;
    shownTilesX_ = tilesX_; shownTilesY_ = tilesY_;
}

void App::PollJob()
{
    if (job_ == Job::Cpu && pool_.Done()) {
        UploadCpuImage();
        lastWorkers_ = pool_.Stats();
        showingGpu_ = false;
        job_ = Job::Idle;
        RecordResult(pool_.LastJobMs(), iterSum_.load());
    } else if (job_ == Job::GpuExt) {
        const uint32_t* counts = nullptr;
        if (BackendFor(jobTier_)->Poll(extKernelMs_, counts)) StartColorizeJob(counts);
    } else if (job_ == Job::Colorize && pool_.Done()) {
        UploadCpuImage();
        lastWorkers_.clear();          // the pool only coloured this frame
        showingGpu_ = false;
        job_ = Job::Idle;
        RecordResult(extKernelMs_, iterSum_.load());
    } else if (job_ == Job::Gpu11) {
        double ms; uint64_t iters;
        if (gpu_.Poll(ms, iters)) {
            showingGpu_ = true;
            job_ = Job::Idle;
            RecordResult(ms, iters);
        }
    }
}

void App::RecordResult(double ms, uint64_t iterations)
{
    ms = std::max(ms, 1e-3);
    shownTier_ = jobTier_;
    lastMs_ = ms;
    lastGiter_ = (double)iterations / (ms * 1e6);
    lastMpix_ = (double)jobParams_.width * jobParams_.height / (ms * 1e3);
    history_[histPos_] = (float)lastGiter_;
    histPos_ = (histPos_ + 1) % (int)history_.size();

    if (!jobIsBench_ || !benchRunning_) return;
    if (benchRep_ == 0 || ms < benchBestMs_) { benchBestMs_ = ms; benchBestGiter_ = lastGiter_; }
    if (++benchRep_ < kBenchReps) return;
    const BenchItem& item = benchQueue_[benchIdx_];
    benchResults_.push_back({ item.tier, item.threads, unroll_, benchBestMs_, benchBestGiter_ });
    benchRep_ = 0;
    if (++benchIdx_ >= benchQueue_.size()) {
        benchRunning_ = false;
        benchStatus_ = "Finished.";
        appliedThreads_ = -1;   // restore the interactive thread count
    }
}

// ---------------------------------------------------------------------------
// Benchmark
// ---------------------------------------------------------------------------

void App::BenchStart()
{
    benchQueue_.clear();
    benchResults_.clear();
    for (int i = 0; i < kTierCount; ++i) {
        const Tier t = (Tier)i;
        if (!TierSupported(t, cpu_, caps_)) continue;
        if (IsGpuTier(t)) { benchQueue_.push_back({ t, 0 }); continue; }
        if (benchSingleThread_ && threads_ > 1) benchQueue_.push_back({ t, 1 });
        benchQueue_.push_back({ t, threads_ });
    }
    benchIdx_ = 0; benchRep_ = 0;
    benchRunning_ = !benchQueue_.empty();
    benchStatus_ = "Running...";
}

void App::BenchExport()
{
    std::error_code ec;
    fs::create_directories(ResultsDir(), ec);
    const std::string brand = Sanitize(cpu_.brand.empty() ? "Unknown CPU" : cpu_.brand);
    const fs::path file = ResultsDir() / (brand + ".csv");
    std::ofstream out(file);
    out << "cpu,tier,threads,unroll,ms,giter_per_s,app_version\n";
    for (auto& r : benchResults_)
        out << brand << ',' << GetTier(r.tier).name << ',' << r.threads << ',' << r.unroll << ',' << r.ms << ',' << r.giter
            << ',' << SIMD_SHOWCASE_VERSION << '\n';
    benchStatus_ = "Saved " + file.string();
}

void App::BenchImport()
{
    imported_.clear();
    std::error_code ec;
    for (auto& e : fs::directory_iterator(ResultsDir(), ec)) {
        if (e.path().extension() != ".csv") continue;
        std::ifstream in(e.path());
        std::string line;
        std::getline(in, line); // header
        while (std::getline(in, line)) {
            std::stringstream ss(line);
            std::string cpu, tier, threads, unroll, ms, giter;
            if (!std::getline(ss, cpu, ',') || !std::getline(ss, tier, ',') || !std::getline(ss, threads, ',') ||
                !std::getline(ss, unroll, ',') || !std::getline(ss, ms, ',') || !std::getline(ss, giter, ',')) continue;
            const int ti = TierFromName(tier);
            if (ti < 0) continue;
            double& best = imported_[cpu][ti];
            best = std::max(best, std::atof(giter.c_str()));
        }
    }
    benchStatus_ = "Loaded " + std::to_string(imported_.size()) + " machine(s) from " + ResultsDir().string();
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

    HandleInput(dt);
    if (autoIter_) maxIter_ = std::clamp((int)(200 + 80 * std::log2(3.5 / span_)), 200, 8000);

    PollJob();
    if (labPending_ && job_ == Job::Idle && !labRunning_) LabStart();   // lab waits for the in-flight frame
    StartJob();

    DrawBackground();
    UiControls();
    UiStats();
    if (showWall_) UiFeatureWall();
    if (showBench_) UiBenchmark();
    if (showGallery_) UiGallery();
    if (showLab_) UiLab();

    const ImGuiViewport* vp = ImGui::GetMainViewport();
    badge_.Draw(ImGui::GetForegroundDrawList(), vp->Pos, vp->Size, dt, time_);
}

void App::HandleInput(float dt)
{
    ImGuiIO& io = ImGui::GetIO();
    if (autoZoom_ && !benchRunning_) {
        span_ *= std::exp(-zoomSpeed_ * dt);
        if (span_ < 2e-13) span_ = 3.5;
    }
    if (!io.WantCaptureKeyboard) {
        static const ImGuiKey keys[10] = { ImGuiKey_1, ImGuiKey_2, ImGuiKey_3, ImGuiKey_4, ImGuiKey_5,
                                           ImGuiKey_6, ImGuiKey_7, ImGuiKey_8, ImGuiKey_9, ImGuiKey_0 };
        for (int i = 0; i < 10; ++i)
            if (ImGui::IsKeyPressed(keys[i], false)) { manualTier_ = kHotkeys[i]; autoTier_ = false; }
        if (ImGui::IsKeyPressed(ImGuiKey_A, false)) autoTier_ = true;
        if (ImGui::IsKeyPressed(ImGuiKey_Space, false)) autoZoom_ = !autoZoom_;
        if (ImGui::IsKeyPressed(ImGuiKey_T, false)) showTiles_ = !showTiles_;
        if (ImGui::IsKeyPressed(ImGuiKey_B, false)) showBench_ = !showBench_;
        if (ImGui::IsKeyPressed(ImGuiKey_L, false)) showLab_ = !showLab_;
    }
    if (io.WantCaptureMouse || benchRunning_) return;
    const double aspect = (double)winH_ / winW_;
    if (io.MouseWheel != 0) {
        const double mx = cx_ + (io.MousePos.x / winW_ - 0.5) * span_;
        const double my = cy_ - (io.MousePos.y / winH_ - 0.5) * span_ * aspect;
        const double f = std::pow(0.8, (double)io.MouseWheel);
        cx_ = mx + (cx_ - mx) * f; cy_ = my + (cy_ - my) * f;
        span_ = std::clamp(span_ * f, 1e-15, 8.0);
    }
    if (ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
        cx_ -= io.MouseDelta.x / winW_ * span_;
        cy_ += io.MouseDelta.y / winH_ * span_ * aspect;
        autoZoom_ = false;
    }
}

void App::DrawBackground()
{
    ImDrawList* dl = ImGui::GetBackgroundDrawList();
    const ImVec2 p0(0, 0), p1(winW_, winH_);
    dl->AddRectFilled(p0, p1, IM_COL32(0, 0, 0, 255));
    ID3D11ShaderResourceView* srv = showingGpu_ ? gpu_.Srv() : cpuSrv_;
    if (srv) dl->AddImage((ImTextureID)(intptr_t)srv, p0, p1);

    if (showTiles_ && !IsGpuTier(shownTier_) && shownTilesX_ > 0) {
        const float tw = winW_ / ((float)cpuTexW_ / kTile), th = winH_ / ((float)cpuTexH_ / kTile);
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
// UI panels
// ---------------------------------------------------------------------------

void App::UiControls()
{
    ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(400, 0), ImGuiCond_FirstUseEver);
    ImGui::Begin("SIMD Showcase", nullptr, ImGuiWindowFlags_AlwaysAutoResize);

    ImGui::TextColored(ImVec4(0.6f, 0.85f, 1, 1), "%s", cpu_.brand.c_str());
    ImGui::SameLine(ImGui::GetContentRegionMax().x - ImGui::CalcTextSize("v" SIMD_SHOWCASE_VERSION).x);
    ImGui::TextDisabled("v" SIMD_SHOWCASE_VERSION);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("SIMD Showcase " SIMD_SHOWCASE_VERSION " (%s)", SIMD_SHOWCASE_GIT_HASH[0] ? SIMD_SHOWCASE_GIT_HASH : "no git");
    ImGui::TextDisabled("%d cores / %d threads  |  %d L3 domain%s%s", cpu_.physicalCores, (int)cpu_.logical.size(),
                        cpu_.l3Groups, cpu_.l3Groups == 1 ? "" : "s", cpu_.hybrid ? "  |  hybrid P+E" : "");
    auto gpuLine = [](const char* api, bool ok, const std::string& name, const std::string& err) {
        if (ok) ImGui::TextDisabled("%s: %s", api, name.c_str());
        else ImGui::TextColored(ImVec4(0.8f, 0.45f, 0.4f, 1), "%s: unavailable (%s)", api, err.c_str());
    };
    gpuLine("D3D12", caps_.d3d12, d3d12_->DeviceName(), d3d12_->Error());
    gpuLine("CUDA", caps_.cuda, cuda_->DeviceName(), cuda_->Error());
    ImGui::Separator();

    ImGui::Checkbox("Auto: best enabled accelerator", &autoTier_);
    ImGui::SameLine(); ImGui::TextDisabled("(A)");
    const Tier active = ActiveTier();
    const float tableH = ImGui::GetTextLineHeightWithSpacing() * 13.5f;
    if (ImGui::BeginTable("tiers", 4, ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY,
                          ImVec2(ImGui::GetFontSize() * 24, tableH))) {
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn("On");
        ImGui::TableSetupColumn("Mode", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFontSize() * 7);
        ImGui::TableSetupColumn("Year");
        ImGui::TableSetupColumn("Lanes", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableHeadersRow();
        for (int i = 0; i < kTierCount; ++i) {
            const Tier t = (Tier)i;
            const TierInfo& ti = GetTier(t);
            const bool sup = TierSupported(t, cpu_, caps_);
            ImGui::TableNextRow();
            ImGui::PushID(i);
            ImGui::TableNextColumn();
            ImGui::BeginDisabled(!sup);
            ImGui::Checkbox("##en", &enabled_[i]);
            ImGui::EndDisabled();
            ImGui::TableNextColumn();
            if (!sup) ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.45f, 0.45f, 0.48f, 1));
            if (ImGui::Selectable(ti.name, t == active, ImGuiSelectableFlags_SpanAllColumns) && sup) {
                manualTier_ = t; autoTier_ = false;
            }
            if (!sup) ImGui::PopStyleColor();
            if (ImGui::IsItemHovered()) {
                ImGui::BeginTooltip();
                ImGui::Text("%s  (%s, %s)", ti.name, ti.vendor, ti.year);
                ImGui::TextDisabled("%s  |  %s", ti.lanes, ti.precision);
                ImGui::PushTextWrapPos(320);
                ImGui::TextUnformatted(ti.blurb);
                if (!sup) ImGui::TextColored(ImVec4(1, 0.5f, 0.4f, 1), t == Tier::AMD3DNow ? "Badge only - no kernel." : "Not supported on this machine.");
                ImGui::PopTextWrapPos();
                ImGui::EndTooltip();
            }
            ImGui::TableNextColumn(); ImGui::TextDisabled("%s", ti.year);
            ImGui::TableNextColumn(); ImGui::TextDisabled("%s", ti.lanes);
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    ImGui::TextDisabled("Keys: 1-9 / 0 modes, A auto, Space zoom, T tiles, B bench, L lab");
    ImGui::Separator();

    ImGui::BeginDisabled(benchRunning_);
    ImGui::SliderInt("Threads", &threads_, 1, (int)cpu_.logical.size());
    const char* pins[] = { "OS scheduler", "Pinned: one per core first", "Pinned: packed (SMT pairs)" };
    ImGui::Combo("Affinity", &pinMode_, pins, 3);
    ImGui::TextUnformatted("ILP interleave"); ImGui::SameLine();
    ImGui::RadioButton("x1", &unroll_, 1); ImGui::SameLine();
    ImGui::RadioButton("x2", &unroll_, 2); ImGui::SameLine();
    ImGui::RadioButton("x4", &unroll_, 4);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Independent vector chains per loop. One chain is latency-bound;\nseveral keep the FMA pipes full.");
    ImGui::EndDisabled();

    ImGui::Checkbox("Auto iterations", &autoIter_); ImGui::SameLine();
    ImGui::BeginDisabled(autoIter_);
    ImGui::SetNextItemWidth(150);
    ImGui::SliderInt("##iter", &maxIter_, 32, 8000, "%d iters", ImGuiSliderFlags_Logarithmic);
    ImGui::EndDisabled();
    ImGui::SliderFloat("Resolution", &resScale_, 0.25f, 1.0f, "%.2fx");
    ImGui::Checkbox("Auto zoom", &autoZoom_); ImGui::SameLine();
    ImGui::SetNextItemWidth(150);
    ImGui::SliderFloat("##zs", &zoomSpeed_, 0.05f, 1.5f, "speed %.2f");
    ImGui::Checkbox("Tile heatmap", &showTiles_);
    ImGui::SameLine();
    if (ImGui::Button("Reset view")) { cx_ = -0.743643887037151; cy_ = 0.131825904205330; span_ = 3.5; }
    ImGui::Separator();
    ImGui::Checkbox("Feature wall", &showWall_); ImGui::SameLine();
    ImGui::Checkbox("Benchmark", &showBench_); ImGui::SameLine();
    ImGui::Checkbox("Badge gallery", &showGallery_);
    ImGui::Checkbox("Extensions Lab", &showLab_);
    ImGui::End();
}

void App::UiStats()
{
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    const float dpi = ImGui::GetStyle().FontScaleDpi;
    ImGui::SetNextWindowPos(ImVec2(vp->Size.x * 0.5f, 12), ImGuiCond_FirstUseEver, ImVec2(0.5f, 0));
    ImGui::Begin("Throughput", nullptr, ImGuiWindowFlags_AlwaysAutoResize);
    const TierInfo& ti = GetTier(shownTier_);
    ImGui::Text("Mode: %s  (%s)", ti.name, ti.lanes);
    ImGui::Text("%.2f ms / frame   %.0f Mpix/s", lastMs_, lastMpix_);
    ImGui::TextColored(ImVec4(1, 0.85f, 0.3f, 1), "%.2f G iterations/s   ~%.0f GFLOP/s", lastGiter_, lastGiter_ * 8.0);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Useful iterations only (lanes that already escaped are not counted).\nGFLOP/s assumes 8 floating point ops per iteration.");
    float hmax = 0;
    for (float v : history_) hmax = std::max(hmax, v);
    ImGui::PlotLines("##hist", history_.data(), (int)history_.size(), histPos_, nullptr, 0, hmax * 1.1f + 0.01f, ImVec2(380, 50));

    const double pixelStep = span_ / std::max(64.0f, winW_ * resScale_);
    const double mag = std::max({ std::fabs(cx_), std::fabs(cy_), 0.5 });
    const double limit = shownTier_ == Tier::MMX ? ti.epsilon : ti.epsilon * mag;
    if (!benchRunning_ && pixelStep < limit * 4)
        ImGui::TextColored(ImVec4(1, 0.35f, 0.3f, 1), "Precision limit reached for %s (%s)", ti.name, ti.precision);
    else
        ImGui::TextDisabled("Zoom %.1e   pixel step %.1e", 3.5 / span_, pixelStep);

    if (!IsGpuTier(shownTier_) && !lastWorkers_.empty()) {
        ImGui::Separator();
        const int n = (int)lastWorkers_.size();
        int maxTiles = 1; double busySum = 0, busyMax = 0;
        for (auto& w : lastWorkers_) { maxTiles = std::max(maxTiles, w.tiles); busySum += w.busyMs; busyMax = std::max(busyMax, w.busyMs); }
        ImGui::Text("Tiles per thread (%d threads)", n);
        ImGui::SameLine();
        ImGui::TextDisabled("efficiency %.0f%%", busyMax > 0 ? 100.0 * busySum / (busyMax * n) : 0.0);
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const float W = 380, H = 46, bw = W / n;
        ImDrawList* dl = ImGui::GetWindowDrawList();
        dl->AddRectFilled(p, ImVec2(p.x + W, p.y + H), IM_COL32(20, 20, 24, 255), 3);
        for (int i = 0; i < n; ++i) {
            const float h = H * lastWorkers_[i].tiles / (float)maxTiles;
            dl->AddRectFilled(ImVec2(p.x + i * bw + 1, p.y + H - h), ImVec2(p.x + (i + 1) * bw - 1, p.y + H), WorkerColor(i, n, 0.9f));
        }
        ImGui::InvisibleButton("##workers", ImVec2(W, H));
        if (ImGui::IsItemHovered()) {
            const int i = std::clamp((int)((ImGui::GetIO().MousePos.x - p.x) / bw), 0, n - 1);
            const auto& w = lastWorkers_[i];
            std::string where = w.cpu >= 0 ? "CPU " + std::to_string(w.cpu) : "unpinned";
            if (w.cpu >= 0 && cpu_.hybrid)
                for (auto& l : cpu_.logical) if (l.index == w.cpu) where += l.efficiencyClass > 0 ? " (P-core)" : " (E-core)";
            ImGui::SetTooltip("Thread %d  |  %s\n%d tiles, busy %.2f ms", i, where.c_str(), w.tiles, w.busyMs);
        }
    }
    ImGui::End();
}

void App::UiFeatureWall()
{
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    const float dpi = ImGui::GetStyle().FontScaleDpi;
    ImGui::SetNextWindowPos(ImVec2(vp->Size.x - 12, 120 * dpi), ImGuiCond_FirstUseEver, ImVec2(1, 0));
    ImGui::SetNextWindowSize(ImVec2(500 * dpi, 0), ImGuiCond_FirstUseEver);
    ImGui::Begin("Feature wall", &showWall_);
    ImGui::TextDisabled("%s  |  AVX10 version: %d", cpu_.vendor.c_str(), cpu_.avx10Version);
    const TierInfo& active = GetTier(shownTier_);
    const auto chips = FeatureWall(cpu_);
    const char* group = "";
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float right = ImGui::GetWindowContentRegionMax().x + ImGui::GetWindowPos().x;
    bool first = true;
    for (auto& c : chips) {
        if (std::strcmp(group, c.group) != 0) {
            group = c.group;
            ImGui::Spacing();
            ImGui::TextColored(ImVec4(0.6f, 0.7f, 0.9f, 1), "%s", group);
            first = true;
        }
        bool used = false;
        for (const char* f : active.features) if (f && std::strcmp(f, c.name) == 0) used = true;
        const ImVec2 ts = ImGui::CalcTextSize(c.name);
        const ImVec2 sz(ts.x + 14, ts.y + 6);
        if (!first) {
            ImGui::SameLine(0, 5);
            if (ImGui::GetCursorScreenPos().x + sz.x > right) ImGui::NewLine();
        }
        first = false;
        const ImVec2 p = ImGui::GetCursorScreenPos();
        ImGui::InvisibleButton(c.name, sz);
        const bool on = *c.flag;
        ImU32 bg = on ? IM_COL32(30, 110, 70, 255) : IM_COL32(38, 38, 44, 255);
        ImU32 fg = on ? IM_COL32(220, 255, 230, 255) : IM_COL32(110, 110, 118, 255);
        if (used && on) {
            const float k = 0.5f + 0.5f * std::sin(time_ * 5.0f);
            bg = IM_COL32(150, 110, 20, 255);
            dl->AddRect(ImVec2(p.x - 2, p.y - 2), ImVec2(p.x + sz.x + 2, p.y + sz.y + 2), (ImU32)IM_COL32(255, 210, 80, (int)(120 + 135 * k)), 6.0f, ImDrawFlags_None, 2.0f);
            fg = IM_COL32(255, 245, 210, 255);
        }
        dl->AddRectFilled(p, ImVec2(p.x + sz.x, p.y + sz.y), bg, 5);
        dl->AddText(ImVec2(p.x + 7, p.y + 3), fg, c.name);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s: %s%s", c.name, on ? "supported" : "not supported", used && on ? " - in use right now" : "");
    }
    ImGui::End();
}

void App::UiBenchmark()
{
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    const float dpi = ImGui::GetStyle().FontScaleDpi;
    ImGui::SetNextWindowPos(ImVec2(vp->Size.x * 0.5f, vp->Size.y - 12), ImGuiCond_FirstUseEver, ImVec2(0.5f, 1));
    ImGui::SetNextWindowSize(ImVec2(620 * dpi, 460 * dpi), ImGuiCond_FirstUseEver);
    ImGui::Begin("Benchmark", &showBench_);
    ImGui::TextDisabled("Fixed scene: %dx%d, %d iterations, best of %d, ILP x%d", kBenchW, kBenchH, kBenchIter, kBenchReps, unroll_);
    if (!benchRunning_) {
        if (ImGui::Button("Run all supported modes")) BenchStart();
        ImGui::SameLine();
        ImGui::Checkbox("Include single-thread pass", &benchSingleThread_);
    } else {
        if (ImGui::Button("Stop")) { benchRunning_ = false; benchStatus_ = "Stopped."; appliedThreads_ = -1; }
        ImGui::SameLine();
        ImGui::Text("%d / %d", (int)benchIdx_ + 1, (int)benchQueue_.size());
    }
    if (!benchStatus_.empty()) ImGui::TextDisabled("%s", benchStatus_.c_str());

    double scalar1 = 0, best = 0;
    for (auto& r : benchResults_) {
        if (r.tier == Tier::Scalar && (r.threads == 1 || scalar1 == 0)) scalar1 = r.giter;
        best = std::max(best, r.giter);
    }
    if (!benchResults_.empty() && ImGui::BeginTable("bench", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupColumn("Mode", ImGuiTableColumnFlags_WidthFixed, 80);
        ImGui::TableSetupColumn("Threads");
        ImGui::TableSetupColumn("Giter/s", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("vs scalar");
        ImGui::TableHeadersRow();
        for (auto& r : benchResults_) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn(); ImGui::TextUnformatted(GetTier(r.tier).name);
            ImGui::TableNextColumn();
            if (IsGpuTier(r.tier)) ImGui::TextDisabled("GPU"); else ImGui::Text("%d", r.threads);
            ImGui::TableNextColumn();
            char buf[64]; std::snprintf(buf, sizeof(buf), "%.2f  (%.1f ms)", r.giter, r.ms);
            ImGui::PushStyleColor(ImGuiCol_PlotHistogram, ImGui::ColorConvertU32ToFloat4(WorkerColor((int)r.tier, kTierCount, 1)));
            // log scale so scalar and GPU both stay visible
            const float frac = best > 0 ? (float)(std::log10(1 + r.giter * 100) / std::log10(1 + best * 100)) : 0;
            ImGui::ProgressBar(frac, ImVec2(-1, 0), buf);
            ImGui::PopStyleColor();
            ImGui::TableNextColumn();
            if (scalar1 > 0) ImGui::Text("%.1fx", r.giter / scalar1);
        }
        ImGui::EndTable();
    }
    ImGui::BeginDisabled(benchRunning_ || benchResults_.empty());
    if (ImGui::Button("Export CSV")) BenchExport();
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Button("Compare machines (load results\\*.csv)")) BenchImport();

    if (!imported_.empty()) {
        ImGui::Separator();
        ImGui::TextDisabled("Best Giter/s per machine");
        const int cols = 1 + (int)imported_.size();
        if (ImGui::BeginTable("cmp", cols, ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders | ImGuiTableFlags_ScrollX)) {
            ImGui::TableSetupColumn("Mode");
            for (auto& [cpu, _] : imported_) ImGui::TableSetupColumn(cpu.c_str());
            ImGui::TableHeadersRow();
            for (int i = 0; i < kTierCount; ++i) {
                bool any = false;
                for (auto& [cpu, m] : imported_) if (m.count(i)) any = true;
                if (!any) continue;
                ImGui::TableNextRow();
                ImGui::TableNextColumn(); ImGui::TextUnformatted(GetTier((Tier)i).name);
                for (auto& [cpu, m] : imported_) {
                    ImGui::TableNextColumn();
                    auto it = m.find(i);
                    if (it != m.end()) ImGui::Text("%.2f", it->second); else ImGui::TextDisabled("-");
                }
            }
            ImGui::EndTable();
        }
    }
    ImGui::End();
}

void App::UiGallery()
{
    const float dpi = ImGui::GetStyle().FontScaleDpi;
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(ImVec2(vp->Size.x * 0.5f, vp->Size.y * 0.5f), ImGuiCond_FirstUseEver, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(500 * dpi, 720 * dpi), ImGuiCond_FirstUseEver);
    ImGui::Begin("Badge gallery", &showGallery_);
    const float s = std::clamp((ImGui::GetContentRegionAvail().x - 10) / kBadgeW, 0.3f, 1.0f);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    for (int i = 0; i < kTierCount; ++i) {
        const Tier t = (Tier)i;
        const bool sup = TierSupported(t, cpu_, caps_);
        const ImVec2 p = ImGui::GetCursorScreenPos();
        ImGui::PushID(i);
        if (ImGui::InvisibleButton("badge", ImVec2(kBadgeW * s, kBadgeH * s + 8)) && sup) { manualTier_ = t; autoTier_ = false; }
        const bool hov = ImGui::IsItemHovered();
        ImGui::PopID();
        DrawBadge(dl, t, ImVec2(p.x + kBadgeW * s * 0.5f, p.y + kBadgeH * s * 0.5f), s * (hov ? 1.0f : 0.97f),
                  sup ? 1.0f : 0.35f, hov ? std::fmod(time_ * 0.8f, 1.4f) : -1, time_);
        if (!sup) dl->AddText(ImVec2(p.x + 8, p.y + 6), IM_COL32(255, 140, 120, 255), t == Tier::AMD3DNow ? "badge only" : "not on this machine");
    }
    ImGui::End();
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
    labRunning_ = true;
    labThread_ = std::thread([this] {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
        const auto& tests = LabTests();
        for (size_t i = 0; i < tests.size(); ++i) {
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

void App::UiLab()
{
    const float dpi = ImGui::GetStyle().FontScaleDpi;
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(ImVec2(vp->Size.x * 0.5f, vp->Size.y * 0.5f), ImGuiCond_FirstUseEver, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(820 * dpi, 640 * dpi), ImGuiCond_FirstUseEver);
    ImGui::Begin("Extensions Lab", &showLab_);
    ImGui::TextWrapped("Each oddball extension doing the job it was designed for, against a portable C++ version of the same job. "
                       "Single-threaded; results are checked for correctness. The fractal pauses while the lab runs.");
    if (labRunning_) {
        const int c = labCurrent_;
        ImGui::Text("Running: %s ...", c >= 0 ? LabTests()[c].ext : "");
    } else if (ImGui::Button("Run all supported tests")) {
        labPending_ = true;
    }

    const auto& tests = LabTests();
    std::lock_guard<std::mutex> lock(labMutex_);
    double maxLog = 1;
    for (auto& r : labResults_) if (r.ran && r.extMs > 0) maxLog = std::max(maxLog, std::fabs(std::log10(r.scalarMs / r.extMs)));
    if (ImGui::BeginTable("lab", 6, ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_BordersInnerV)) {
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn("Extension", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFontSize() * 7.5f);
        ImGui::TableSetupColumn("Task", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFontSize() * 9);
        ImGui::TableSetupColumn("Reference");
        ImGui::TableSetupColumn("Extension ");
        ImGui::TableSetupColumn("Speed-up", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("Check");
        ImGui::TableHeadersRow();
        for (size_t i = 0; i < tests.size(); ++i) {
            const LabTest& t = tests[i];
            const LabResult& r = labResults_[i];
            const bool sup = t.supported(cpu_);
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            if (sup) ImGui::TextColored(ImVec4(0.55f, 0.95f, 0.65f, 1), "%s", t.ext);
            else ImGui::TextDisabled("%s", t.ext);
            if (ImGui::IsItemHovered()) {
                ImGui::BeginTooltip();
                ImGui::Text("%s  (%s)", t.ext, t.year);
                ImGui::PushTextWrapPos(ImGui::GetFontSize() * 22);
                ImGui::TextUnformatted(t.blurb);
                ImGui::TextDisabled("Reference: %s", t.reference);
                if (!r.note.empty()) ImGui::TextUnformatted(r.note.c_str());
                ImGui::PopTextWrapPos();
                ImGui::EndTooltip();
            }
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(t.name);
            if (!sup) {
                ImGui::TableNextColumn(); ImGui::TextDisabled("-");
                ImGui::TableNextColumn(); ImGui::TextDisabled("-");
                ImGui::TableNextColumn(); ImGui::TextDisabled("not on this CPU");
                ImGui::TableNextColumn();
                continue;
            }
            if (!r.ran) {
                ImGui::TableNextColumn(); ImGui::TextDisabled("...");
                ImGui::TableNextColumn(); ImGui::TextDisabled("...");
                ImGui::TableNextColumn(); ImGui::TextDisabled((int)i == labCurrent_ ? "running" : "");
                ImGui::TableNextColumn();
                continue;
            }
            ImGui::TableNextColumn(); ImGui::Text("%.3f ms", r.scalarMs);
            ImGui::TableNextColumn(); ImGui::Text("%.3f ms", r.extMs);
            ImGui::TableNextColumn();
            {
                // Centre-anchored log bar: green to the right = faster, red to the left = slower.
                const double sp = r.scalarMs / std::max(r.extMs, 1e-9);
                const ImVec2 p = ImGui::GetCursorScreenPos();
                const float w = ImGui::GetContentRegionAvail().x, h = ImGui::GetTextLineHeight();
                ImDrawList* dl = ImGui::GetWindowDrawList();
                const float mid = p.x + w * 0.5f;
                const float len = (float)(std::log10(sp) / maxLog) * w * 0.5f;
                dl->AddRectFilled(ImVec2(std::min(mid, mid + len), p.y + 2), ImVec2(std::max(mid, mid + len), p.y + h - 2),
                                  sp >= 1 ? IM_COL32(60, 200, 110, 220) : IM_COL32(230, 80, 70, 220), 2);
                dl->AddLine(ImVec2(mid, p.y), ImVec2(mid, p.y + h), IM_COL32(200, 200, 200, 120));
                char buf[32]; std::snprintf(buf, sizeof(buf), "%.2fx", sp);
                const float tw = ImGui::CalcTextSize(buf).x;
                dl->AddText(ImVec2(sp >= 1 ? mid - tw - 4 : mid + 4, p.y), IM_COL32(240, 240, 240, 255), buf);
                ImGui::Dummy(ImVec2(w, h));
                if (ImGui::IsItemHovered() && !r.note.empty()) ImGui::SetTooltip("%s", r.note.c_str());
            }
            ImGui::TableNextColumn();
            if (r.verified) ImGui::TextColored(ImVec4(0.4f, 1, 0.5f, 1), "OK");
            else ImGui::TextColored(ImVec4(1, 0.35f, 0.3f, 1), "FAIL");
        }
        ImGui::EndTable();
    }
    ImGui::End();
}
