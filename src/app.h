#pragma once
#include <d3d11.h>
#include <wrl/client.h>
#include <atomic>
#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "app_bench.h"
#include "audio_capture.h"
#include "badges.h"
#include "bench_profile.h"
#include "visualizer.h"
#include "command_palette.h"
#include "demos/demo_host.h"
#include "glass_ui.h"
#include "cpu_features.h"
#include "ext_lab.h"
#include "fractal_state.h"
#include "gpu_backend.h"
#include "gpu_fractal.h"
#include "hw_stats.h"
#include "perturb.h"
#include "tensor_lab.h"
#include "thread_pool.h"
#include "tiers.h"

inline ImU32 WorkerColor(int w, int n, float a) { return ImColor::HSV(n > 0 ? (float)w / (float)n : 0.0f, 0.75f, 1.0f, a); }

class App {
public:
    bool Init(ID3D11Device* dev, ID3D11DeviceContext* ctx, const BadgeFonts& fonts);
    void Shutdown();
    void Frame();   // between ImGui::NewFrame() and ImGui::Render()
    // Demo/capture switches from the command line (parsed via ParseCliOptions).
    void ApplyArgs(const wchar_t* cmdLine);
    // Settings persistence (delegated to SettingsStore).
    bool LoadSettings(const std::wstring& path = {});
    bool SaveSettings(const std::wstring& path = {}) const;
    // Display settings the main loop reads (Settings > Performance).
    bool VSync() const { return vsyncInterval_ > 0; }
    int VSyncInterval() const { return vsyncInterval_; }
    int FpsCap() const { return fpsCap_; }
    bool ExitRequested() const { return exitRequested_; }
    bool FullResetRequested() const { return fullResetRequested_; }
    bool FullResetClearResults() const { return fullResetClearResults_; }
    int RenderWidth() const;
    int RenderHeight() const;
    void ResetCurrentMode();

private:
    enum class Job { Idle, Cpu, Gpu11, GpuExt, Histogram, Colorize };

    // jobs
    void PollJob();
    void StartJob();
    void StartCpuJob(Tier t, const FractalParams& p);
    void PrepareCpuBuffers(const FractalParams& p);
    void StartColorizeJob(const uint32_t* counts);   // counts == nullptr: colour iters_ (CPU kernels)
    void StartColorPass();
    void StartFractalPost(const uint32_t* counts);    // histogram (if wanted), then colour
    void FinishFractalJob();
    uint32_t SourceCount(size_t i) const { return srcCounts_ ? srcCounts_[i] : iters_[i]; }

    // Fractal mode options (src/fractal_ui.cpp)
    void UiFractalOptions(int pane);                  // 0 Quick, 1 Main, 2 Look, 3 Engine
    void SetFractalFormula(int formula);              // also moves to that formula's home view
    void ResetFractalView();
    void ApplyFractalPreset(int index);
    void FractalMouse();                              // right button: the Julia constant
    void InitFractalOptions();
    void UpdateFractalOptions(float dt);              // command-line switches, palette cycling
    FractalSettings fx_, jobFx_;                      // live settings; snapshot for the job in flight
    FractalColorizer colors_;
    std::wstring fxArgs_;
    float cyclePhase_ = 0;
    int outW_ = 0, outH_ = 0;                         // displayed size (the kernels compute 2x when supersampling)
    bool jobSimple_ = true;                           // one pass: the CPU kernels colour their own tiles
    const uint32_t* srcCounts_ = nullptr;
    std::vector<uint32_t> raw_;                       // CPU results of the other formulas / smooth (count | fraction)
    FractalVariant jobVariant_{};
    double kernelMs_ = 0;
    std::vector<std::vector<uint64_t>> histWorker_;
    int shownComputeW_ = 0, shownComputeH_ = 0;
    ComputeBackend* BackendFor(Tier t) const;
    void UploadCpuImage();
    void ModeFlipStep();                              // --modeflip repro: switch modes every few frames
    void ModeFlipCheck(ID3D11ShaderResourceView* srv); // --modeflip repro: detect a uniform/uninitialised displayed frame
    void RecordResult(double ms, uint64_t iterations);
    Tier ActiveTier() const;
    bool TierVariantSupported(Tier t, const FractalVariant& v) const;
    void ApplyThreadSettings();
    const std::vector<int>& AllowedCpus() const;
    bool IsCpuAllowed(int idx) const;
    // UI. The shell (app_shell.cpp) owns all layout: a labelled rail, one inspector for the current subject,
    // a HUD strip with the expandable Throughput card, and at most one sheet (tools, info, settings).
    enum class Sheet { None, Bench, Labs, Silicon, Info, Settings };
    struct Layout { float m, railW, inspX, inspW, sheetX, sheetW, sheetH, hudH; };
    Layout ComputeLayout() const;
    Demos::Rect SafeArea() const;             // the part of the window the UI leaves uncovered
    void OpenSheet(Sheet s, int tab = -1);
    void ToggleSheet(Sheet s, int tab = -1);
    bool SheetIs(Sheet s, int tab) const;
    void UiHud();
    void UiRail();
    void UiInspector();
    void UiSubjectHeader();
    void UiPicker();
    void UiTierPicker(const ImGuiTextFilter& filter);
    void UiScenePicker(const ImGuiTextFilter& filter);
    void UiDemoPicker(const ImGuiTextFilter& filter);
    void UiSheet();
    void UiStatsCard();
    void UiPinnedWall();
    void UiCommandPalette();
    void UiRestoreHint();
    void UiViewportControl();
    void UiFullResetModal();
    void StepSubject(int dir);
    void ResetSubject();

    // Panes: kQuick, kMain, kLook or kEngine (Glass::Pane)
    void HandleInput(float dt);
    void DrawBackground();
    void UiFractalControls(int pane);
    void UiStatsBody();
    void UiFeatureWallBody();
    void UiBenchmarkBody();
    void RequestScalingSweep() { bench_.RequestScalingSweep(); }
    void CancelScalingSweep() { bench_.CancelScalingSweep(); }
    bool ScalingSweepRunning() const { return bench_.ScalingSweepRunning(); }
    void UiGalleryBody();
    void UiLabBody();
    void LabStart();
    void UiPrecisionLabBody();
    void PrecLabStart();
    void UiSettingsBody(int tab);
    void UiAboutBody();
    void UiThisMachineBody();
    void ApplyPerfSettings();
    void SelfTestStart();
    void ScanShaderCache();
    std::string SystemInfoText() const;
    void UiVisualizerControls(int pane);
    void AudioDeviceCombo();
    void UpdateVisualizer(float dt);
    void UpdateDemos(float dt);         // Demos mode: input, simulate, render (src/app_demos.cpp)
    void UiDemoControls(int pane);
    void UiDemoStats();
    void DrawDemoOverlay();
    void DrawVisualizerOverlay();
    void PollStartup();
    void InitHardwareCards();
    void UpdateHardwareCards(float dt);
    void DrawHardwareCards(float width, bool reflection);
    void DrawDisplayHdrSection();
    std::string DisplayHdrSummary() const;
    void RegisterCardSettings();   // persists the GPU card style (fans / die) in the ImGui ini

    // benchmark
    void BenchStart(bool includeDisabled = false);
    void BenchExport();
    void BenchExportJson();
    void BenchImport();
    void BenchFinishCli();   // --benchout=: write the CSV and quit once the run is over

    ID3D11Device* dev_ = nullptr;
    ID3D11DeviceContext* ctx_ = nullptr;
    CpuFeatures cpu_;
    GpuFractal gpu_;
    bool gpuAdopted_ = false;                                   // gpu_ finished compiling and caps_ has been updated
    std::unique_ptr<ComputeBackend> backends_[kGpuApiCount];   // all but D3D11 (gpu_)
    GpuCaps caps_;
    double extKernelMs_ = 0;
    CpuCardData cpuCard_;
    GpuCardData gpuCard_;
    CpuLoadSampler cpuSampler_;
    GpuUtilSampler gpuSampler_;
    float cpuSampleT_ = 0;
    std::vector<float> sysBusy_;                 // latest per-logical-CPU load (global index)
    std::vector<int> cardLogical_[2];            // per core: logical CPU index of thread 0 / thread 1 (-1 = none)
    bool dieArg_ = false;                        // --gpudie given: wins over the saved choice
    friend struct CardSettingsAccess;

    // visualizer mode
    Visualizer vis_;
    AudioAnalyzer audio_;
    AudioBands bands_;
    std::vector<AudioDevice> audioDevices_;
    int audioDev_ = 0;   // index into audioDevices_ (0 = default system output)
    std::wstring audioDevId_;
    bool visMode_ = false;
    bool demoMode_ = false;             // third mode: interactive demos (wind tunnel, path tracer, ...)
    Demos::Host demos_;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> demoSrv_;   // owned: a demo may free its image and then return no new one
    Demos::Stats demoStats_;
    float demoU_ = 0, demoV_ = 0;        // last valid pointer position over the demo, 0..1
    bool demoBtn_[3] = {};               // mouse button went down over the demo canvas
    float demoHistT_ = 0;
    VisScene scene_ = VisScene::Julia;
    float visQuality_ = 0.6f, visRes_ = 0.75f, visIntensity_ = 1.0f;
    bool visCycle_ = true, visSpectrum_ = true;
    float visCycleT_ = 0, sceneTitleT_ = 0;
    ID3D11ShaderResourceView* visSrv_ = nullptr;
    double visFrameMs_ = 0;
    BadgeAnimator badge_;

    // settings
    bool enabled_[kTierCount];
    bool autoTier_ = true;
    Tier manualTier_ = Tier::Scalar;
    int threads_ = 1;
    int pinMode_ = 0;       // 0 = OS, 1 = spread (one per core first), 2 = packed (SMT siblings adjacent)
    int unroll_ = 2;
    int maxIter_ = 512;
    bool autoIter_ = true;
    float resScale_ = 1.0f;
    bool autoZoom_ = true;
    float zoomSpeed_ = 0.35f;
    bool showTiles_ = false;
    // UI state. The first four persist in the ini as [SimdShowcase][UI].
    bool inspectorOpen_ = true, statsOpen_ = false, pinWall_ = false;
    int pane_ = Glass::kMain;          // selected tab
    Sheet sheet_ = Sheet::None;
    int labTab_ = 0;                   // Extensions, Low precision
    int infoTab_ = 0;                  // Features, Badges, This machine, About
    bool uiHidden_ = false;
    bool noWall_ = false;              // --nowall: don't show the pinned feature wall this run
    int uiTabArg_ = -1;                // --uitab=
    bool statsArg_ = false, wallArg_ = false;   // --statscard, --pinwall
    bool pickerArg_ = false;           // --picker: open the subject picker (screenshots)
    float restoreHintT_ = 0;           // seconds the "show UI" hint stays after the mouse moved
    float hudW_ = 0;                   // measured width of the HUD strip
    int appliedThreads_ = -1, appliedPin_ = -1;
    int coreSel_ = 0, appliedCoreSel_ = -1;   // 0 all cores, 1 big (P) only, 2 small (E) only
    bool smt_ = true, appliedSmt_ = true;      // SMT / Hyper-Threading on or off
    mutable std::vector<int> cachedAllowed_;
    mutable std::vector<uint8_t> cachedAllowedMask_;
    mutable int cachedCoreSel_ = -1;
    mutable bool cachedSmt_ = true;
    mutable bool allowedDirty_ = true;
    bool paused_ = false;
    float visWeight_[4] = { 1, 1, 1, 1 };     // reactivity to bass, mids, treble, beat
    int visPreset_ = 0;

    // view
    double cx_ = -0.743643887037151, cy_ = 0.131825904205330, span_ = 3.5;
    BigReal bigCx_ = BigReal::FromDouble(-0.743643887037151);
    BigReal bigCy_ = BigReal::FromDouble(0.131825904205330);
    BigReal bigSpan_ = BigReal::FromDouble(3.5);
    bool useBigView_ = false;
    double syncedCx_ = -0.743643887037151, syncedCy_ = 0.131825904205330, syncedSpan_ = 3.5;
    bool hasCliBigView_ = false, cliWantBigView_ = false;
    BigReal cliBigCx_, cliBigCy_, cliBigSpan_;
    void SyncDoubleFromBigView();
    void SyncBigFromDoubleView();
    void SyncBigViewFromExternal();
    float winW_ = 1, winH_ = 1;

    // current job
    Job job_ = Job::Idle;
    Tier jobTier_ = Tier::Scalar;
    FractalParams jobParams_{};
    int jobThreads_ = 1;
    bool jobIsBench_ = false;
    uint64_t jobBenchRunId_ = 0;
    std::atomic<uint64_t> iterSum_{0};

    // CPU image (declared before pool_ so reverse destruction stops workers before freeing buffers)
    std::vector<uint16_t> iters_;
    std::vector<uint32_t> rgba_;
    std::vector<uint16_t> tileOwner_, shownTileOwner_;
    int tilesX_ = 0, tilesY_ = 0, shownTilesX_ = 0, shownTilesY_ = 0;
    ThreadPool pool_;
    ID3D11Texture2D* cpuTex_ = nullptr;
    ID3D11ShaderResourceView* cpuSrv_ = nullptr;
    int cpuTexW_ = 0, cpuTexH_ = 0;
    bool showingGpu_ = false;
    Tier shownTier_ = Tier::Scalar;

    // --modeflip debug repro
    bool modeFlip_ = false;
    int flipFrame_ = 0, flipStep_ = 0, flipSince_ = 0, flipBad_ = 0, flipChecked_ = 0;
    std::string flipTransition_ = "start";
    ID3D11Texture2D* flipStaging_ = nullptr;
    int flipStageW_ = 0, flipStageH_ = 0, flipStageFmt_ = 0;

    // stats
    bool lastHostTiming_ = false;
    double lastMs_ = 0, lastGiter_ = 0, lastMpix_ = 0;
    std::vector<float> history_ = std::vector<float>(180, 0.0f);
    int histPos_ = 0;
    std::vector<ThreadPool::WorkerStats> lastWorkers_;

    // benchmark
    BenchmarkSuite bench_;
    bool& benchRunning_ = bench_.running;   // alias for app_shell.cpp compatibility

    // extensions lab (runs on its own thread; fractal jobs pause meanwhile)
    std::thread labThread_;
    std::mutex labMutex_;
    std::vector<LabResult> labResults_;
    std::atomic<int> labCurrent_{-1};
    std::atomic<bool> labRunning_{false};
    std::atomic<bool> labCancel_{false};
    bool labPending_ = false;

    // low-precision lab (tensor-core mma; runs on its own thread, GPU fractal jobs pause meanwhile)
    // settings (persisted in the ini as [SimdShowcase][Settings])
    int settingsTab_ = 0;          // General, Performance, Updates
    int vsyncInterval_ = 1;       // 0 = Off, 1 = 1x (native), 2 = 1/2, 3 = 1/3, 4 = 1/4
    int fpsCap_ = 0;              // 0 = unlimited, or 24..1000 Hz
    int priority_ = 0;             // Normal, Above normal, High
    bool hiResTimer_ = false;
    int appliedPriority_ = 0;
    bool appliedTimer_ = false;
    bool checkUpdates_ = true;
    int updateChannel_ = 0;        // Updater::Channel
    bool updateCheckDone_ = false;
    bool restartForUpdate_ = false;
    bool offline_ = false;         // --capture / --modeflip runs never touch the network
    char tokenBuf_[256] = {};
    std::thread selfTestThread_;
    std::mutex selfTestMutex_;
    std::string selfTestSummary_;
    std::atomic<int> selfTestState_{0};   // 0 idle, 1 running, 2 passed, 3 failed
    // GPU job watchdog (see PollJob)
    void GpuJobFailed(GpuApi api, const std::string& why);
    void GpuBeginRefused(GpuApi api, const std::string& why);
    void VariantUnavailable(GpuApi api, const std::string& why);
    double beginRefusedAt_ = -1;     // time_ of the first of a run of refused Begin() calls (-1 = none)
    Job watchedJob_ = Job::Idle;
    // Interactive 2x2 supersampling guard (never affects benchmark runs):
    // steps back to 1x1 when a frame exceeds 450 ms to avoid sluggish UI / WDDM TDR.
    bool ssGuarded_ = false;
    Tier ssGuardTier_ = Tier::Scalar;
    int ssGuardFormula_ = kMandelbrot;
    int ssGuardMaxIter_ = 0;
    float ssGuardRes_ = 1.0f;
    double ssGuardSpan_ = 3.5;
    int ssGuardTrips_ = 0;
    // Pause stops the continuous load, not the app: while paused, a changed view or setting still renders
    // just enough frames to show the change, then everything goes idle again.
    uint64_t renderedKey_ = 0;       // fractal: fingerprint of the view/settings last rendered (0 = none)
    uint64_t visKey_ = 0;            // visualizer: same idea
    int visWarm_ = 0;                // frames still to render while paused
    int demoShown_ = -1;             // demo index the current demoSrv_ belongs to
    int demoWarm_ = 0;               // frames a newly picked demo may run while paused, so it isn't blank
    float demoRefreshT_ = 0;         // seconds left in which a paused demo may redraw after an interaction
    // A benchmark or a lab is measuring: nothing else may load the CPU or GPU.
    bool Measuring() const { return benchRunning_ || labRunning_ || labPending_ || precRunning_ || precPending_ || bench_.scalingPending || ScalingSweepRunning(); }
    std::chrono::steady_clock::time_point jobSince_{};
    std::string gpuFault_;           // last GPU failure, shown in the stats panel
    std::mutex selfTestProcMutex_;
    HANDLE selfTestProcess_ = nullptr;    // the running --selftest child (guarded by selfTestProcMutex_)
    HANDLE selfTestCancelEvt_ = nullptr;  // manual-reset event signalled on shutdown (guarded by selfTestProcMutex_)
    bool selfTestCancel_ = false;         // guarded by selfTestProcMutex_
    uint64_t cacheBytes_ = 0;
    int cacheFiles_ = 0;
    float cacheScanT_ = 0;
    bool showCacheHud_ = false;
    std::thread precThread_;
    std::mutex precMutex_;
    std::vector<TensorResult> precResults_;
    std::atomic<bool> precRunning_{false};
    std::atomic<bool> precCancel_{false};
    bool precPending_ = false;

    float time_ = 0;
    CommandPalette palette_;

    // lifecycle & factory reset
    bool exitRequested_ = false;
    bool fullResetRequested_ = false;
    bool fullResetClearResults_ = false;
    bool openFullResetModal_ = false;
    bool fullResetClearResultsUi_ = false;

    // internal render viewport override (8K / Dual-4K scaling without leaving fullscreen)
    int viewportPreset_ = 0;       // 0 = Native, 1..11 = presets, 12 = Custom
    int viewportCustomW_ = 1920;
    int viewportCustomH_ = 1080;
    float viewportScale_ = 1.0f;
};
