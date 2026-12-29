# Changelog

All notable changes to SIMD Showcase are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

To release: bump `VERSION` in `CMakeLists.txt`, add a section below, commit, then
push a `vX.Y.Z` tag. CI checks that the tag matches the version, builds and
self-tests the exe, and publishes the release with this section as its notes.

## [Unreleased]

## [0.16.1] - 2026-12-29

### Changed
- **Correlated CPU / GPU / iGPU Memory Bus Widths (`src/sys_hw_info.*`, `src/silicon_view.cpp`):**
  - Computes exact aggregate system memory bus width (`totalBusBits`, e.g. `256-bit Bus · Quad-Channel` / `128-bit Bus · Dual-Channel`) from SMBIOS Type 17 channels & DIMM widths and displays it in the **System Memory Subsystem** card.
  - Automatically correlates **Integrated GPU (UMA)** `memBusBits` and `memType` directly with the system's live RAM channels & DDR/LPDDR type.
  - Scales the left/right **Memory Controller (`MC`)** blocks on the GPU die diagram to match `memBusBits` and displays each controller's per-channel width rather than repeating total bus width on every MC.
- **Full-Width Exact-Factorization CPU Core Grid (`src/silicon_view.cpp`):** replaced `ceil(sqrt(n * gw / gh))` in `DrawClusterBox` with a minimal-waste grid layout spanning the full die width (`gw`) so an 8 P-core cluster lays out as `8×1` or `4×2` with zero empty 9th-core gap, and prime core counts stretch their final row cleanly across the full width.
- **Start App Paused (`src/app.h`, `src/app.cpp`):** interactive GUI launches now start paused (rendering one initial frame without auto-zooming or burning CPU/GPU until unpaused with `P`), while automated CLI runs (`--bench`, `--modeflip`, `--demo=...`, `--vis`) continue unpaused unless `--pause` is passed.
- **Docs & Roadmap (`ROADMAP.md`, `README.md`, `docs/images/silicon.jpg`):** added the full **Mode Optimization Roadmap** (18 prioritized Easy / Medium / Deep optimization items across CPU SIMD, GPU Backends, Demos & Visualizers with speedups and hour estimates) and added a Silicon Architecture Explorer screenshot to the README gallery.

## [0.16.0] - 2026-12-29

### Added
- **Integrated GPU (iGPU) & Multi-GPU Integration (`src/sys_hw_info.*`, `src/hw_stats.cpp`, `src/silicon_view.cpp`, `src/app_ui.cpp`):**
  - Added DXGI multi-adapter enumeration (`GetSystemGpuAdapters()`) with `D3D12_FEATURE_ARCHITECTURE1` UMA verification, WDDM virtual-clone deduplication against physical PCIe display controllers, and hardware iGPU classification.
  - Added a conditional glowing **`On-Die iGPU`** tile inside both the **AMD Zen I/O Die** and **Intel/ARM Monolithic SoC I/O Strip** (hidden on CPUs without an iGPU); clicking it jumps straight to **`GPU Die & Architecture`** with the iGPU selected.
  - Added a **Multi-GPU Switcher** (`[dGPU] ... (Active)` | `[iGPU] ...`) on **`GPU Die & Architecture`** when multiple GPUs exist, with full **Integrated GPU (UMA)** shared system memory reporting, plus a **Graphics Adapters (dGPU / iGPU)** table in **Info > This machine**.
  - Expanded factual iGPU specs across AMD (`8060S`/`8050S`, `890M`/`880M`/`860M`/`840M`, `780M`/`760M`/`740M`, `680M`/`660M`/`610M`, Ryzen 7000/9000 2-CU desktop `Radeon Graphics`, `Vega 11/8/7/6/3`), Intel (`Arc 140V/140T/130V/130T`, Meteor Lake `Arc Graphics`, `Iris Xe`, `UHD 770/750/730/710/630/620`), and Qualcomm `Adreno`, with `(R)`/`(TM)` normalization in `Has()`.
- **Silicon Architecture Explorer — Physical Storage / NVMe / SATA / HDD Tab & PCIe Cross-Linking (`src/sys_hw_info.*`, `src/silicon_view.cpp`):**
  - Enumerates all physical drives (NVMe SSDs, SATA SSDs, rotational HDDs, USB/SCSI/SAS/RAID) with zero Admin rights via `SetupDiGetClassDevsW(GUID_DEVINTERFACE_DISK)` + `IOCTL_STORAGE_QUERY_PROPERTY` (`StorageDeviceProperty`, `StorageDeviceSeekPenaltyProperty`, `StorageDeviceTrimProperty`) + `IOCTL_DISK_GET_LENGTH_INFO` + `CM_Get_Parent` (`cfgmgr32.lib`) up to parent PCIe controller BDFs.
  - Added a 4th Silicon Explorer tab (**`Storage / Drives`**) with top KPI cards (Total Storage, NVMe SSDs, SATA SSDs, HDDs, Aggregate NVMe Link BW), custom vector drive bay cards (M.2 NVMe sticks with gold M-key pins and clickable PCIe BDF pills, 2.5" SATA SSD casings, spinning-platter rotational HDDs, and compact USB modules), and a detailed drives table.
  - Cross-links real attached NVMe SSD models & capacities (`PcieDeviceInfo::attachedDriveName`) into **PCIe Fabric & Devices** so `"Standard NVM Express Controller"` entries display the actual installed SSD models (clickable to jump straight to `Storage / Drives`), while keeping on-die SATA AHCI controllers cleanly separated from discrete PCIe link speeds.
- **Live NVIDIA CUDA Driver Hardware Truth & Full Laptop/Mobile GPU Specs Audit (`src/hw_stats.cpp`):**
  - Added dedicated Mobile/Laptop GPU tables matched before desktop rows across NVIDIA RTX 50/40/30/20 Laptop/Mobile (fixing e.g. `RTX 4080 Laptop GPU` -> `58 SMs, 5 GPCs, 48 MB L2, 192-bit GDDR6, 2× NVENC, 1× NVDEC`), AMD RX 7000M/S & 6000M, and Intel Arc A-series Mobile.
  - Audited and corrected desktop specs (`RTX 4050` 24 MB L2, `RTX 4070` 4 GPCs, `RTX 2070` 4 GPCs, `RX 7800 XT` 4 Shader Engines, `RTX 3080 12GB` 70 SMs / 384-bit vs `10GB` 68 SMs / 320-bit).
  - Queries live NVIDIA hardware attributes via `CudaDriver::Instance()` (`cuDeviceGetAttribute`: `MULTIPROCESSOR_COUNT`, `L2_CACHE_SIZE`, `GLOBAL_MEMORY_BUS_WIDTH`) for verified driver-exact specs (`exact = true`).

## [0.15.0] - 2026-12-29

### Added
- **Silicon Architecture Explorer — Tiered Core Geometry, Rich L1/L2/L3/3D/bLLC/L4+ Caches & Onboard CPU AI Accelerators (`src/cpu_features.*`, `src/silicon_view.cpp`):**
  - **On-Die L1I / L1D / L2 / L3 Cache Labels & Role Info:** every core tile renders individually hoverable `L1I`, `L1D`, and `L2` strips with cluster summaries (`L1` / `L2` / `L3`), associativity, line size, sharing scope, typical latency, and a `Role / Notes` column in the Cache Hierarchy panel.
  - **Conditional 3D V-Cache, Intel bLLC & L4+ Cache Graphics:** renders a 3D isometric stacked TSV SRAM slab when `has3DVCache` (AMD X3D / ≥96 MB L3) or `hasBllc` (Intel bLLC) is detected, and a dedicated on-package eDRAM/HBM L4+ tile when `level >= 4` exists — kept 100% hidden on CPUs without them.
  - **4-Tier Core Visual Designs (`Big` / `Medium` / `Small` / `Soc`):** classifies cores across 1, 2, and 3+ efficiency classes and L3 membership (`l3Group < 0` for SoC LP-E islands): wide armored **Big** (P/Super) cores, balanced **Medium** homogeneous cores, compact **Small** (Intel 4-core E-clusters with shared L2 & AMD Zen 4c/5c compact cores with smaller cache strips), and sleek **SoC** micro-core capsules inside a glowing Low-Power SoC Island on the I/O Die.
  - **Onboard CPU AI Accelerators:** detects dedicated on-die NPUs via `SetupDi` (AMD XDNA / XDNA 2, Intel AI Boost, Qualcomm Hexagon NPU with arch & TOPS) plus in-core Matrix (`AMX-TILE/INT8/BF16`) and Vector Neural (`AVX512-VNNI/BF16/FP16`, `AVX-VNNI/INT8/INT16`, `ARM64 DotProd`) units, shown in a dedicated hardware card and a conditional glowing I/O Die NPU tile.
- **Automatic Windows OS HDR Toggle (`src/hdr_output.*`, `src/main.cpp`):** toggling HDR ON/OFF in the app now automatically enables/disables Windows OS HDR on HDR-capable monitors via `DisplayConfigSetDeviceInfo` (`DISPLAYCONFIG_DEVICE_INFO_SET_ADVANCED_COLOR_STATE`), and cleanly restores the monitor's original Windows HDR state on exit.

### Changed
- **All Supported APIs Enabled & Highest API Selected by Default (`src/app.cpp`, `src/demos/galaxy.cpp`):** all supported CPU SIMD and GPU API tiers now start enabled (`enabled_[i] = true`) so Automatic mode picks the highest supported accelerator out of the box (including `Tier::NEON` on ARM64), and all 9 Direct3D 12.2 demos (including Galaxy Collider) now default to D3D12.2 with automatic D3D11 fallback.

## [0.14.0] - 2026-12-29

### Added
- **Interactive Silicon Architecture Explorer (`Silicon` sidebar tab, `--sheet=silicon`, `src/silicon_view.*`, `src/sys_hw_info.*`):** full-canvas interactive **CPU, PCIe & GPU** architecture explorer covering all Windows 10/11 architectures:
  - **CPU Die & Topology:** audited per-core/SMT heatbar mapping (`2 * core + smt`) and per-core L1I/L1D/L2/L3 cache allocations, AMD Zen 1–5 CCD/CCX chiplets + Central I/O Die + 3D V-Cache detection, Intel P/E/LP-E hybrid & Ring/Mesh, ARM64 Oryon/big.LITTLE, exact `L1I/L1D/L2/L3/L4` cache hierarchy, dedicated Vector/Matrix/AI/Crypto/Interconnect layers, and a **System Memory Subsystem** card powered by SMBIOS Type 17 (DIMM slot visual layout, DDR3–DDR5/LPDDR5X type, MT/s, channels, ECC, interleaving, theoretical peak GB/s, plus live async DRAM pointer-chase latency & sequential read bandwidth probe).
  - **PCIe Fabric & Devices (3rd tab, also clickable directly from the `PCIe Root` graphic in the I/O Die):** live `SetupDi` PCIe topology & link speed/width inspection (`Bus:Dev.Fn`, Gen 1–6, x1–x16, exact unidirectional & bidirectional GB/s, downgraded-link warnings, visual Root Complex → Endpoint diagram) with universal spec-based classification separating **Discrete PCIe** physical slots/M.2 from **On-Die Fabric** (AMD NBIF / RCiEP / SoC integrated controllers) and **Legacy PCI**, deduplicating multi-function slots (`Shared Slot`), and a 3-way **`Discrete PCIe | On-Die Fabric | All PCI / PCIe`** filter.
  - **GPU Die & Architecture:** audited per-SM/CU/Xe-Core allocations (FP32, Tensor/AI/XMX, RT Cores, L1/Shared KB, L2/Infinity Cache MB, memory bus width/type) across NVIDIA (Maxwell–Blackwell), AMD (GCN/RDNA 1–4), Intel (Gen9–Battlemage), and Qualcomm Adreno, plus dedicated **Media Engines** (exact encode/decode counts, e.g. `3× NVENC · 2× NVDEC`) and **Display Engines** (display heads, outputs & max resolution/FPS specs).
- **Always-Present Sidebar Controls (`src/app_shell.cpp`, `src/app.*`, `src/main.cpp`):**
  - Pinned **`Exit`** button on the bottom of the left rail (plus a top-right `Show UI (H) | Exit` floating pill when the UI is hidden).
  - **`Reset Mode`** (resets only the active Fractal, Demo, or Visualizer) and **`Full Reset`** (confirmation modal that wipes shader cache & app settings, optionally preserves benchmark results, and relaunches cleanly from scratch via `--waitpid`) right on the main sidebar.
  - **Viewport Size Adjuster** right on the main sidebar for 8K / Dual-4K displays: **`Native`**, **32:9 Odyssey G95NC** (`2560×720`, `3840×1080`, `5120×1440`, `7680×2160`), **16:9** (`720p`–`4K`), **21:9** (`2560×1080`–`5K2K`), and **Custom `W×H` / `25%–100%` Scale**, applied across Fractals, all 17 Demos, and all 26 Visualizers.

### Changed
- **Defaults:** **Windows scRGB FP16 HDR** is now **ON by default** (auto-engaging on HDR10 displays and staying cleanly armed in SDR fallback on SDR monitors), and directional **Sun lighting** is now **ON by default** in Path Tracer and Ocean.

## [0.13.0] - 2026-12-29

### Added
- **3-Mode Display System (`Windowed` | `Borderless Fullscreen` | `Exclusive Fullscreen`):** added `F11` (Borderless Fullscreen / `--borderless`), `Alt+Enter` (Exclusive Fullscreen / `--fullscreen`), `Settings > General > Display mode`, and `Ctrl+K` display commands with Independent Flip + `DXGI_PRESENT_ALLOW_TEARING` VRR support, `DXGI_MWA_NO_ALT_ENTER`, graceful Borderless fallback, and clean fullscreen exit on shutdown.
- **VSync Intervals & 24 Hz – 1 kHz Frame-Rate Cap (`Settings > Performance`):** expanded VSync into `Off | 1x | 1/2 | 1/3 | 1/4` sync intervals and added 12 common frame-rate cap presets (`Unlimited`, `24 Hz`, `30 Hz`, `60 Hz`, `120 Hz`, `144 Hz`, `165 Hz`, `240 Hz`, `360 Hz`, `480 Hz`, `500 Hz`, `1 kHz`) plus a manual `24–1000 Hz` slider and numeric input with floating-point `QueryPerformanceCounter` pacing.
- **Windows scRGB FP16 HDR Output (`src/hdr_output.*`, `src/main.cpp`, `src/settings_ui.cpp`, `src/app_ui.cpp`):**
  - Detects HDR10/scRGB monitors live via fresh `CreateDXGIFactory2` + `IDXGIOutput6::GetDesc1()` + `DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO` and Windows' SDR Content Brightness slider (`DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL`), auto-reacting to `Win+Alt+B`, `WM_DISPLAYCHANGE`, and `WM_SETTINGCHANGE`.
  - Supports live swapchain switching between `DXGI_FORMAT_R8G8B8A8_UNORM` (SDR) and `DXGI_FORMAT_R16G16B16A16_FLOAT` (`DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709` scRGB HDR) via `--hdr`, **Settings > General > HDR Display** (always-interactive enable/disable toggle with 4-state status capsule: `HDR Active`, `HDR Armed`, `HDR Ready`, `SDR Display`), or `Ctrl+K`, with DWM-safe clamped soft-knee highlight expansion, auto-synced UI paper white, FP16-aware PNG capture, and an automated FP16 scRGB compositor check in `--selftest`.
  - Added a **DISPLAY & HDR** diagnostics section to **Info > This machine** and appended display HDR info to **Copy system info**.
- **Selectable `ACES | AgX | HDR` Filmic Tonemapping & Highlight Shoulder:** added Troy Sobotka's AgX filmic curve and an extended HDR shoulder curve alongside ACES in the `Look` tab (`--demoarg=tonemap=0|1|2,shoulder=1.0`) for **DXR RayQuery Lab**, **Work Graphs Lab**, **Black Hole**, **Path Tracer**, **Ocean**, and **Galaxy Collider**, plus a **`Standard | AgX | HDR Vivid`** tone-grading pass (`CSVisTone`) with `Highlight punch` across all **26 visualizers**.
- **`BenchmarkSuite` Extraction (`src/app_bench.*`):** extracted benchmark/export/scaling orchestration out of `App` (`-153` net lines in `src/app.cpp`).
- **Wide Frosted-Glass Card-Grid Browser (`src/app_shell.cpp`):** replaced the cramped narrow dropdown picker with a responsive 3-column frosted-glass modal card-grid browser across Modes (`All | CPU SIMD | Direct3D | Vulkan & GL | CUDA / CL / HIP`), all 17 Demos (`All | Physics & Fluids | Ray Tracing & GPU | Neural & AI | Cellular`), and all 26 Visualizers (`All | Original | Classic | Modern`), with an auto-focused live search bar, category pills, concise descriptions, hardware/API badges, and inline `Auto` mode toggles.
- **Shader Model 6.6 D3D12 Fractals (`src/shaders/fractal12_sm6.hlsl`, `src/gpu_d3d12.cpp`):** precompiled DXC `cs_6_6` FP32 and native FP64 Mandelbrot compute shaders with `WaveActiveAllTrue` warp-level early exit (eliminating the FXC `/Od` workaround, improving RTX 5090 `D3D12 FP64` from `0.707 ms` to `0.599 ms`), with automatic `cs_5_0` fallback on older GPUs.
- **True Dual-Chain `MULX`/`ADCX`/`ADOX` MASM64 Kernel (`src/kernels/k_adx.asm`, `src/ext_lab.cpp`):** hand-written Win64 MASM 1024-bit multiply kernel with SEH unwind info (`2.90×` speedup over scalar in Extensions Lab, bit-exact).
- **`CliOptions` Subsystem & `--d3d12debug` (`src/cli_options.*`, `src/demos/demo_gpu12.*`):** extracted CLI argument parsing out of `App` into a dedicated module and added `--d3d12debug` / `SIMD_D3D12_DEBUG=1` to dynamically enable the D3D12 debug layer and `ID3D12InfoQueue` diagnostics on demand.

## [0.12.0] - 2026-12-29

### Added
- **20 New Audio Visualizers (10 Classic + 10 Modern, 26 total) & DSP Upgrade (`src/vis_classic.cpp`, `src/vis_modern.cpp`, `src/vis_pack.h`):**
  - **DSP pipeline upgrade (`src/audio_capture.*`):** added stereo time-domain waveforms (`waveL[256]`, `waveR[256]`), positive spectral flux (`flux`), log-frequency spectral centroid (`centroid`), and gravity-decaying `peakHold[64]` markers (plus a musical 120 BPM stereo synthetic groove when no audio is playing).
  - **10 Classic GPU Visualizers:** `Phosphor XY Lissajous`, `MilkDrop Warp Deck`, `Geiss Liquid Fire`, `G-Force FlowField`, `Alchemy Ribbon Prism`, `Magnetosphere`, `Rack 64-Band LED`, `Amiga Copper & Sine`, `Spectrogram Waterfall`, and `Psykedelia Mandala`.
  - **10 Modern GPU Visualizers:** `Audio Ferrofluid Core`, `Chladni Cymatics Plate`, `Navier-Stokes Neon Ink`, `Curl-Noise Galaxy Swarm`, `Volumetric Aurora`, `Synthwave Cyber Horizon`, `Reaction-Diffusion Coral`, `Liquid-Glass Metaballs`, `Bioluminescent Jellyfish`, and `Crystal Audio Cathedral`.
  - **Categorized Visualizer Picker & `Ctrl+K` Palette:** filter pills (`All (26)` | `Original (6)` | `Classic (10)` | `Modern (10)`) with scrollable scene list and `--vis=0..25` CLI support.
- **D3D12.2 Work Graphs Lab (`--demo=workgraph`):** real Direct3D 12.2 Shader Model 6.8 Work Graphs (`lib_6_8`, `ID3D12GraphicsCommandList10::SetProgram` + `DispatchGraph`) with a 3-node GPU-driven amplification pipeline (`NodeEmit` → `NodeFracture` → `NodeSpark`), 4 procedural presets (`Crystal Shatter`, `Chain Reaction`, `Supernova Cascade`, `Fractal Lightning`), live GPU-amplified records/frame HUD telemetry (`0.26 ms`, `8.9K–12.0K` nodes/frame, `4.8×–6.8×` amplification at ~850 FPS on RTX 5090), and automatic D3D11 compute fallback.
- **DXR RayQuery Lab (`--demo=dxr`) + ReSTIR GI:** hardware-accelerated Direct3D 12.2 DXR 1.1 inline `RayQuery` path tracing over BLAS/TLAS acceleration structures (`Gpu12::BuildTriangleAccel`) with an identical D3D11 8-bin SAH software BVH fallback and live toggle. Includes four procedural triangle-mesh scenes (`Glass & Mirrors`, `Faceted Prism`, `Sierpinski Pyramid`, `Mirror Hall`), async GPU ray-counter readback (~25–30 Grays/s on RTX 5090 RT Cores, ~20–24× faster than software BVH), and live **ReSTIR GI** (temporal + spatial reservoir resampling with DXR 1.1 visibility validation rays, split-screen `1-spp PT | ReSTIR GI` comparison, and an animated orbiting emissive light; `1.30–1.69 ms`, `14–15 Grays/s` at 2378×1354 on RTX 5090).
- **Windows on ARM64 (NEON) support:** added `<arm_neon.h>` 4×FP32 & 2×FP64 fractal kernels (`src/kernels/k_neon.cpp`), ARM64 CPU feature detection (`src/cpu_features.*`), `Tier::NEON`, and architecture-aware CMake guards (preserving x64 MASM & `/arch:AVX*` unchanged).
- **Automated robustness self-tests (`--selftest`):** added `ScalingRunner` live cancel/resume verification, `BenchProfile` JSON v2 corruption/NaN/legacy-v1 checks (23 invalid cases), and Vulkan zero-timestamp / delayed-fence guard checks.
- **Optional Intel SDE CI validation job (`.github/workflows/windows-build.yml`):** added an opt-in (`workflow_dispatch` `run_sde`) and nightly (`schedule`) `intel-sde-selftest` job running `--selftest` under Intel SDE (`-gnr`) to exercise AVX-512 FP16, AVX-VNNI-INT8/16, SHA-512, SM3, and SM4 codepaths in CI.

### Changed
- **Complete `ComPtr` modernization & shared `CudaDriver`:** finished replacing all remaining raw `->Release()` COM calls across `src/*.cpp` (`main.cpp`, `app.cpp`, `glass_ui.cpp`, `visualizer.*`, `selftest.cpp`, `gpu_fractal.*`, `gpu_d3d12.cpp`, `gpu_adapter.cpp`, `logo_export.cpp`, `gpu_d3d9.cpp`, `gpu_d3d10.cpp`, `audio_capture.cpp`) with `Microsoft::WRL::ComPtr` (0 remaining raw `->Release()` in `src/*.cpp`); extracted shared zero-dependency `CudaDriver` (`src/cuda_driver.*`) for `nvcuda.dll` + DXGI LUID matching; reported D3D12.2 Mesh Shaders (`Tier 1`) & Work Graphs (`1.0`) tiers in `D3D12Backend`; extracted `SettingsStore` (`src/settings_store.*`); hardened the zero-dependency dynamic PhysX 5 runtime probe in `RigidBodyDemo`.
- **Neural Paint D3D12 re-measurement:** confirmed quiet-GPU 3-repeat medians on RTX 5090 — Fourier MLP `0.0614 ms/step` D3D12 vs `0.0780 ms/step` D3D11 (**1.27× faster**), Hash Grid `0.1004 ms/step` D3D12 vs `0.1241 ms/step` D3D11 (**1.24× faster**).

## [0.11.0] - 2026-12-29

### Added
- **Direct3D 12 (SM 6.6) for Path Tracer & Wind Tunnel:** all seven original demos (`Ocean`, `Neural Paint`, `Galaxy Collider`, `Bit-packed Life`, `Living Patterns`, `Path Tracer`, and `Wind Tunnel`) now run on Direct3D 12.2 SM 6.6 with automatic fallback to Direct3D 11 (`Engine > Compute API`, `--demoarg=api=11|12`). On an RTX 5090, Path Tracer runs ~25% faster per sample on Mandelbulb (`5.81 ms` vs `7.28 ms`) and ~12% faster on Studio (`0.67 ms` vs `0.75 ms`); Wind Tunnel runs cleanly on both APIs (`3.49–3.53 ms` D3D12 vs `2.93–2.94 ms` D3D11 at `2048 x 1168` multigrid).
- **Interactive deep zoom past `1e-15` (R5):** `Perturb 256` now drives interactive pan, zoom, auto-zoom, `--tier=PERTURB`, and `--view=` in 256-bit `BigReal` arithmetic down to `1e-65` (verified at `span = 1e-20` in `--selftest` and live captures), hashing `BigReal` coordinates into `renderedKey_` and suppressing the `"Zoom limit"` chip until `1e-70`.
- **Clean AVX2 TU isolation (`neural_avx2.cpp`):** removed all STL headers from `src/demos/neural_avx2.cpp` so zero `std::` / `COMDAT` inline functions are compiled under `/arch:AVX2` (down from 267).
- **Vulkan Compute Lab demo (`--demo=vkcompute`):** four procedural 3D scenes that switch between Vulkan SPIR-V and Direct3D 11 HLSL, with GPU timings.
- **Vulkan FP16 fractal mode (`--tier=VULKAN-FP16`)** on devices with `shaderFloat16`.
- **Shader cache controls (Settings > Performance):** a saved master switch, a switch per GPU API, hit and miss counts and an optional HUD counter. `--nocache` bypasses the cache for one launch.
- **Direct3D 12 Ultimate report (Info > This machine):** feature level, DXR, mesh shaders, variable rate shading, sampler feedback and Work Graphs.
- **Benchmark sweeps** can be started with `--sweep`. JSON v2 profiles record separate workload dimensions and iteration counts for full benchmarks and scaling sweeps.
- **Perturbation deep-zoom fractal tier (`Perturb 256`):** zero-dependency 256-bit `BigReal` reference orbit + FP64 perturbation delta loop with Zhuoran automatic rebasing, interactive 256-bit pan/zoom/auto-zoom down to `1e-65`, `--tier=PERTURB` & `--view=` high-precision parsing, a badge, and `--selftest` deep-zoom checks at `span = 1e-18` and `1e-20`.
- **JSON benchmark profiles & Thread/ILP scaling charts:** RFC-8259 JSON export/import (`Export JSON` / `Import JSON`) plus an asynchronous `THREAD & ILP SCALING` sweep in the Benchmark sheet with a custom scaling curve (actual vs ideal linear + efficiency %) and `ILP x1 / x2 / x4` comparison bars.
- **Unified GPU adapter selection (`gpu_adapter.*`):** captures the primary D3D11 adapter's DXGI LUID, vendor/device IDs, and name and matches them across D3D12, Vulkan (`VkPhysicalDeviceIDProperties`), CUDA (`cuDeviceGetLuid`), OpenCL, and HIP so multi-GPU systems target the same discrete GPU consistently.
- **Neural Physics Surrogate demo (`--demo=surrogate`):** live split-screen PDE vs online-trained `16 -> 48 -> 2` residual neural surrogate MLP across Direct3D 11 compute (`0.017 ms` inference, `38.1 dB` FP32 PSNR vs `16.6 dB` FP4) and CPU SIMD (Scalar, AVX2 + FMA, AVX-512; ~4.4x AVX2 speedup), with selectable `FP32 / FP16 / FP8 E4M3 / FP4 E2M1` quantization, 5× magnified Error Heatmap, Autoregressive Rollout, and five presets (`Wave Tank`, `Vortex Mixing`, `Thermal Plume`, `Double Slit Wave`, `Precision Drift`).
- **Command Palette (`Ctrl+K`):** fuzzy subsequence/substring search across all fractal modes, demos, visualizer scenes, sheets, actions, and settings.
- **Accessibility (`Settings > General`):** added WCAG AA **High-contrast glass** mode and **Reduced motion** toggle, persisted across sessions.
- **Zoom-limit HUD chip & deep-zoom `--modeflip`:** displays an amber `"Zoom limit"` chip when the active fractal tier's numeric precision is exceeded (clicking switches to an FP64 tier or resets zoom), and extends `--modeflip` across deep zoom spans (`1e-5`, `1e-9`).
- **Rigid-Body & Destruction Lab (`--demo=rigidbody`):** spatial-hash XPBD/SAT rigid-body and breakable-mortar destruction solver simulating thousands of colliding blocks and spheres across Direct3D 11 compute and multi-threaded CPU SIMD (Scalar, AVX2 + FMA, and AVX-512), structured behind a pluggable `RigidBackend` interface with an optional dynamic `PhysXGpu_64.dll` probe slot for future PhysX 5 support. Includes five presets (`Wrecking Ball`, `Tower Collapse`, `Rock Avalanche`, `Domino Cascade`, `Zero-G Shatter`) and interactive `Cannon`, `Bomb`, `Spawn` and `Grab` tools.
- **Cloth & Soft Body Lab (`--demo=cloth`):** 3D graph-colored XPBD cloth simulation (up to `192 x 192` = 36,864 vertices) with aerodynamic wind drag/lift, 3D sphere collisions, smooth double-sided lit shading, and live interactive tearing across Direct3D 11 compute and CPU SIMD (Scalar, AVX2 + FMA, AVX-512; ~6.2x single-thread AVX2 speedup). Includes five presets (`Drape on Sphere`, `Wind Flag`, `Tearing Curtain`, `Trampoline`, `Silk Ribbon`) and `Pull`, `Cut`, `Wind` and `Ball` tools.
- **EM Wave Lab (`--demo=fdtd`):** 2D TMz Maxwell's equations Yee-grid FDTD optics and RF simulator with impedance-matched PML absorbing boundaries, dielectric lenses, PEC mirrors, and photonic crystal waveguides across Direct3D 11 compute (~34 Gcells/s on an RTX 5090) and temporal-blocked CPU SIMD (Scalar, AVX2 + FMA, AVX-512). Includes five presets (`Convex Lens`, `Double Slit`, `Photonic Crystal`, `Parabolic Dish`, `Waveguide Splitter`) and `Source`, `Glass`, `Metal` and `Erase` tools.
- **3D Airflow & Smoke Lab (`--demo=lbm3d`):** 3D D3Q19 Lattice Boltzmann fluid solver with Smagorinsky LES turbulence, five 3D aerodynamic obstacles (`Sphere Wake`, `3D Wing`, `Ahmed Body`, `Jet Plume`, `Porous Lattice`), volumetric Beer-Lambert smoke and 3D vorticity raymarching, and standard **MLUPS** readouts (up to ~2420 MLUPS on an RTX 5090).
- **Vulkan Cooperative Matrix (`VK_KHR_cooperative_matrix`):** added zero-SDK hand-assembled SPIR-V 1.6 FP16, BF16, and INT8 cooperative matrix verification and throughput benchmarks to the Low-Precision Lab (`--tensorlab` and `--selftest`).
- **Expanded `--selftest`:** added deterministic `ThreadPool`, `ShaderCache` hit/miss, and bit-exact MMX Q3.12 fixed-point reference checks.
- **Material Lab (MLS-MPM) demo** (`--demo=mpm`): 2D Moving Least Squares Material Point Method simulating water (weakly compressible fluid), snow (elastoplastic SVD fracture), sand (Drucker-Prager granular plasticity), and elastic jelly simultaneously on a shared Eulerian grid across Direct3D 11 compute and multi-threaded CPU SIMD (Scalar, AVX2 + FMA, and AVX-512), with 5 presets (`Snowball Smash`, `Dam Break`, `Sand & Water`, `Jelly Drop`, `Avalanche`) and interactive stir/spawn tools.
- **AVX-512 FP16 fractal mode** (`32 x FP16`): native half-precision 512-bit ZMM fractal kernel (`k_avx512_fp16.cpp`, `VFMADD213PH`) for all six fractal formulas (counts-only) with badge, `--tier=AVX512FP16` support, and self-test integration.
- **Extensions Lab & CPUID:** added detection, feature-wall chips, and reference-verified micro-benchmarks for `AVX-VNNI-INT8`, `AVX-VNNI-INT16`, `SHA-512`, `SM3`, and `SM4`.
- **Black Hole demo** (`--demo=blackhole`): relativistic Kerr / Schwarzschild geodesic ray tracing with a Novikov-Thorne accretion disc, Doppler beaming, gravitational redshift, photon-ring corona and Einstein-lensed starfield across Direct3D 11 compute and multi-threaded CPU SIMD engines (Scalar, AVX2 + FMA, and AVX-512), with five presets (Gargantua, EHT M87* Ring, Schwarzschild, Einstein Ring and Retrograde Spin).
- **Galaxy Collider:** two new scenarios, The Antennae and The Mice, set up after Toomre & Toomre (1972), with long tidal tails.
- **Direct3D 12 for the demos:** Ocean, Neural Paint, Galaxy Collider, Bit-packed Life and Living Patterns can run on Direct3D 12 with Shader Model 6.6 (Engine tab, "Compute API"), and fall back to Direct3D 11 if it is missing or the device is lost. On an RTX 5090 Neural Paint trains 12-20% faster per step; Ocean takes about the same time; Galaxy is no faster, so it stays on Direct3D 11 by default.
- **Fractal options**, on every CPU and GPU mode that can do them:
  - **Formulas:** Julia, Burning Ship, Tricorn and Multibrot 3/4 beside Mandelbrot. Right-click the Mandelbrot set to see that point's Julia set; choose the Julia constant on a pad or by right-dragging. MMX and 3DNow! draw Mandelbrot and Julia only, and Auto skips them for the rest.
  - **Colour:** 11 palettes with offset, density, reverse and cycling, smooth colouring, histogram equalisation, interior colour and 2x2 supersampling.
  - **Presets:** eleven locations and looks.
  - The benchmark still renders the plain Mandelbrot scene, so results stay comparable.
- Command-line switches for the fractal options (`--formula`, `--julia`, `--preset`, `--palette`, ...), the interface (`--uitab`, `--sheet`, `--hideui`, ...) and `--benchout=<file>`, which runs the benchmark, writes a CSV and quits.
- The self-test checks every formula on every supported mode against scalar code.
- README: screenshots, a demo guide, fractal options, and the missing shortcuts and command-line switches.

### Changed
- **Galaxy Collider:** discs are colder and thinner and rotate according to their own gravity, so they stay crisp and show spiral structure. Dark halos end just outside the disc, the main collision makes a wider first pass, faint tails are easier to see, and the view is centred in the space the panels leave open.
- **Path Tracer:** Mandelbulb distance estimation replaces per-iteration inverse/forward trig calls with exact power-8 double-angle polynomials, marches in unit SDF space with adaptive step sizing, and skips finite-difference normals on shadow rays (~63% more samples per second on an RTX 5090).
- **Bit-packed Life:** adaptive CPU thread and tile scaling avoids waking all worker threads on small L2-resident grids where synchronisation dominates compute (~3.8x faster AVX2 on `2048 x 1024`).
- **Direct3D 11 Fractal engine:** double-buffered display textures (`tex_[2]`), shared-memory binary tree reduction replacing 256-way `groupshared InterlockedAdd`, and low-priority background prewarming of non-plain formula/smooth shader variants to eliminate first-use compile hitches.
- **Windowing:** added live `WM_DPICHANGED` handling for multi-monitor mixed-DPI transitions.
- **Build & hybrid GPU hygiene:** extracted Dear ImGui into its own `dear_imgui` static library target, enabled Release PDBs (`/Zi /DEBUG /OPT:REF /OPT:ICF`), and exported `NvOptimusEnablement` / `AmdPowerXpressRequestHighPerformance` for automatic discrete GPU selection on hybrid laptops.
- Neural Paint and Galaxy Collider do no demo work on the GPU while paused and unchanged. Galaxy's automatic rotation stops too.
- **Wind Tunnel:** a new solver on a staggered grid with a multigrid pressure solve removes the grid-scale noise, most visibly under the car. Gauss-Seidel is still available, and the remaining divergence is shown. An outflow sponge lets vortices leave without bouncing back. It costs about 0.7 ms more per frame at the default quality on an RTX 5090.
- **Wind Tunnel:** pressure is measured from the inflow on a symmetric colour scale with an adjustable range and an optional time average. Drag and lift are shown under Engine.
- **Compact interface.** A slim rail on the left picks the mode; one panel shows a few everyday controls and three tabs (Main, Look, Engine), with rarely used settings under "More". Live numbers moved to a small strip that expands to the full Throughput card. Benchmark, Labs, Info and Settings open one at a time on the right (`Esc` closes). `H` hides the whole interface.
- The hardware cards, badges and feature wall are now under Info. The feature wall is off by default and can be pinned.
- **Pause** (`P`) now stops only the picture and its compute load. Panels, settings, the benchmark and the labs keep working, and changing the view, a setting, the scene or the demo while paused redraws it once. `--paused` starts the app paused.
- **Benchmark** runs even when the app is paused, and pauses the visualizer, demos and auto-zoom while it runs. The labs and the benchmark now take turns.

### Fixed
- Rigid-Body Lab: the AVX2 and AVX-512 code no longer shares an inline maths function with the rest of the app. A different link order could have run unsupported instructions on older CPUs.
- Scaling sweeps wait for live rendering to drain, run separately from benchmarks and labs, and release the scene when cancelled or complete.
- The comparison table keeps scaling-only results out of full benchmark scores. Repeated UI exports retain earlier runs, including saves in the same second.
- Vulkan fractals and Compute Lab guard optional timestamps and label host timing. Compute Lab polls delayed frames and falls back to Direct3D 11 during prolonged waits or device loss.
- CUDA now respects live cache toggles even when the master switch was off at startup.
- Galaxy Collider ran faster on faster displays (four times too fast at 240 Hz). It now runs at the same speed at any frame rate from 60 up.
- Galaxy Collider: rare Plummer bulge draws near `u = 1` at high star counts (such as 4 million tracers) could produce `NaN` in the rotation-curve lookup and crash (`0xC0000005`).
- Demos: if the pointer was lost in the middle of a stroke, the brush drew a wall to the top-left corner.
- OpenGL modes did not start in the app (`wglMakeCurrent failed`), which also left the benchmark stuck on OpenGL forever.
- A GPU API that refuses to start is now switched off with a message after a second, and the benchmark skips its modes.
- Settings were saved from freed memory when the app closed, which occasionally crashed it on exit.
- Direct3D 11 GPU timings in Ocean, Neural Paint and Galaxy Collider no longer include the wait for the frame-rate cap (`5eca518`).
- Labs sheet: the mode badge now docks to the left of narrow sheets or draws behind wide sheets instead of covering the `[X]` close button.
- Local incremental builds now refresh the embedded git commit hash whenever `HEAD` changes without unnecessary recompiles.
- GPU fractal backends now keep plain Mandelbrot enabled if a non-baseline formula or smooth-colouring shader variant fails to compile.
- Interactive Fractal mode steps back from 2x2 supersampling to 1x1 if a frame takes over 450 ms (such as heavy zoomed FP64 views), keeping the UI responsive and avoiding driver timeouts without affecting `--bench`.
- Nightly CI builds now use `simd-showcase-nightly-<commit>-*` filenames, and packaged `README.md` copies strip relative screenshot and logo image blocks for offline viewing.

## [0.10.0] - 2026-12-18

### Added
- **Demos mode** (`D`, or the third mode button). Interactive GPU and CPU showpieces, each with its own settings panel, palettes, quality controls and stats; settings are remembered per demo. `N` picks the next demo and `R` resets it. `--demo=<id>` starts in a demo, and `--demoarg=key=value` scripts it.
  - **Wind Tunnel:**
    - **Solver:** a stable-fluids solver up to 2048 wide, with vorticity confinement and a Gauss-Seidel pressure solve.
    - **Tools:** brush, eraser, line, rectangle, oval, an adjustable NACA wing, cylinder, car, fan and smoke, with undo/redo.
    - **Presets:** Karman, Wing, City, Porous, Nozzle, Pins, Car and Empty.
    - **Views:** thin dye streaklines, smoke, speed, vorticity, pressure (Cp), up to a million particles, and animated flow lines.
    - **Readouts:** a probe under the cursor and a rough Reynolds number.
  - **Path Tracer:**
    - **Rendering:** progressive GPU path tracing with area-light sampling and MIS, GGX metals, glass with dispersion, clearcoat, depth of field and an edge-aware denoiser.
    - **Scenes:** Studio, Cornell box, Glass menagerie, Material swatch, Mirror room, Mandelbulb and Menger sponge.
    - **Editing:** click an object to edit its material.
  - **Living Patterns:**
    - **Modes:** Physarum slime (up to 6 million agents), multi-species slime and Gray-Scott reaction-diffusion.
    - **Controls:** presets, painting tools (food, walls, seed, erase) and full tuning.
    - **Audio:** reacts to live music, with a synthetic beat when nothing is playing.
  - **Galaxy Collider:**
    - **Physics:** tiled all-pairs gravity with up to 16k massive bodies and millions of tracer stars.
    - **Scenarios:** collision, minor merger, triple, grand-design spiral, globular cluster and solar-system disc.
    - **Precision:** an FP32 vs FP16 split screen with a live drift readout.
    - **Camera:** auto-framing.
  - **Bit-packed Life:**
    - **Engines:** one bit per cell, stepped by bitwise adder trees on scalar, AVX2 and AVX-512 (VPTERNLOG) CPU engines plus a GPU engine. Each engine is checked against a reference at start-up.
    - **Comparison:** an engine benchmark with speed-up bars.
    - **Field:** grids up to 16384 x 8192 and 11 rules, with an "under the hood" view of the adder tree.
  - **Neural Paint:**
    - **Models:** a Fourier-feature MLP or an Instant-NGP-style hash grid learns an image live on the GPU, with gradients verified against a CPU reference.
    - **Precision:** FP32, FP16, BF16 or FP8, with race mode, master weights and loss scaling.
    - **Comparison:** an AVX2 CPU trainer for comparison.
  - **Ocean:**
    - **Simulation:** a Tessendorf FFT ocean with three cascades and JONSWAP plus swell spectra, choppy waves and Jacobian foam.
    - **Rendering:** a projected-grid mesh with a time-of-day sky (sun, moon, stars, clouds) and presets from calm to storm.
- **Installer and portable exe.** Releases now ship `simd-showcase-<ver>-setup.exe` (Inno Setup, per-user, no admin), `-portable.exe` (single self-contained exe; static CRT) and the existing `-win64.zip`. `Sign-Release.ps1` signs all three.
- **Portable mode and `AppPaths`.** A file name containing "portable" (or a `portable.txt` next to the exe) keeps all data in `SimdShowcaseData` next to the exe. Installed mode keeps the ImGui ini in `%APPDATA%\SimdShowcase` and benchmark results in `Documents\SimdShowcase\results`. Settings > About shows the data folders.
- The updater replaces only the exe when the running file was renamed (portable).

## [0.9.1] - 2026-12-02

### Security
- **Signed release manifest v2 (anti-rollback).** Release signatures now sign a canonical UTF-8 manifest binding the release `tag`, `asset` filename, and ZIP `sha256` with ECDSA P-256 (`simd-showcase-signature v2`). Stable releases strictly require a valid signature (v1 remains accepted only for `0.9.0` and offline `--sigfile` checks).
- **In-process ZIP pre-validation.** Before invoking any extractor, the updater parses the ZIP EOCD, Central Directory, and Local Headers to block Zip Slip (`..`), absolute/colon paths, Unix symlinks, Windows reserved device names, zip bombs, and unexpected executables/DLLs/scripts. System tools are resolved via `GetSystemDirectoryW()`, and PowerShell `Expand-Archive` is never used as a fallback when `tar.exe` rejects an archive.
- **WinHTTP & signing script hardening.** Eliminated the `Shutdown()` HTTP handle use-after-close race, fixed TLS 1.3 fallback to TLS 1.2 with `WINHTTP_ENABLE_SSL_REVOCATION`, pinned `Authorization` headers to port 443, hardened `RemoveTree` against root junctions and `IsOldFileUnder` against `/` traversal, validated tokens against CRLF injection with `SecureZeroMemory` cleanup, and hardened `Sign-Release.ps1` (`-ZipPath` / `-ExpectedSha256` / interactive archive check / public-key-only `-VerifyOnly`), `Backup-ReleaseKey.ps1`, and `Restore-ReleaseKey.ps1`.
- **Offline updater security tests.** `--updatetest --offline` (also run in CI) verifies v1/v2 signature policy, live P-256 tag/asset binding, JSON parser edge cases, and 11 ZIP security test cases without network access.

### Performance
- **Vulkan ~46x faster on RTX 5090 (0.88 ms -> 0.019 ms FP32, 0.72 ms -> 0.52 ms FP64).** Switched from a single host-visible buffer to a `DEVICE_LOCAL` compute buffer + `HOST_CACHED` staging buffer with real GPU timestamps, and removed the per-frame `std::thread` fence waiter (which also risked a shutdown deadlock on GPU hang).
- **CUDA FP32 ~8.6x faster (0.19 ms -> 0.022 ms).** Skipped the per-frame `cuMemsetD32Async` debug fill on FP32/FP64 (kept on low-precision tiers for odd-width self-test coverage) and moved both CUDA and the Low-Precision Lab onto dedicated `CU_STREAM_NON_BLOCKING` streams.
- **D3D9 & D3D10 FP32 shaders** now compile with `-O3` + IEEE strictness instead of `-Od`.
- **Badge gallery & thread pool.** Added `ImGui::IsRectVisible` culling and raw `PrimReserve` quads for GPU badge grids (~80%+ vertex reduction), 64-byte cache-line alignment on `ThreadPool` atomics/stats, cached `AllowedCpus()`, and removed the synchronous main-thread `nvcuda.dll` load during start-up.

### Fixed
- **Exit-time `0xC0000005` crash after `--selftest`.** Stopped unloading `nvcuda.dll` and `OpenCL.dll` on teardown and released the primary CUDA context cleanly in `TensorLab::Lab::~Lab()`.
- **Concurrency & lifecycle.** Fixed the `selfTestProcess_` handle use-after-close and 3-minute shutdown hang, the `Startup::Shutdown()` Win32 `MsgWaitForMultipleObjects` deadlock, `DrawSplash` mutex contention, unchecked swapchain `GetBuffer`/`ResizeBuffers`, minimized-window `0/0` NaN camera corruption, and `App` shutdown ordering.
- **>64-thread CPU load card.** `CpuLoadSampler` now queries every processor group via `NtQuerySystemInformationEx` instead of stopping at group 0 (64 threads).
- **CPU/SIMD & Extensions Lab.** Added Windows AMX XFD (`EnableProcessOptionalXStateFeatures`) opt-in and `CPUID(0x1D, 1)` checks, guarded `CPUID(7, 1)` behind `r7.a >= 1`, fixed signed `maxExt` comparison and `osApx` masking, added Win64 `PROC FRAME` unwind info to `k_3dnow.asm`, fixed MMX Q3.12 `PMADDWD` overflow and negative `maxIter` loops, removed `AVX-512DQ` reduction leaks in `TestVpopcnt`/`TestBf16`, stopped MSVC from auto-vectorizing scalar lab baselines (`#pragma loop(no_vector)`), and switched `TimeMs` to calibrated batch loops.
- **GPU backends.** Fixed D3D12 `UINT64_MAX` device-removed handling and unchecked HRESULTs, `GpuFractal::Resize()` partial-failure rollback and `--modeflip` poison preservation, OpenCL discrete-GPU selection and `CL_CONTEXT_PLATFORM`, and device-lost `Poll()` handling across OpenGL/HIP/D3D9/D3D10/Vulkan.
- **Audio, Visualizer & UI.** Fixed WASAPI float NaN latching, `double` beat timestamps on long-uptime Windows systems, 100 ms WASAPI buffers, active-channel surround downmix, and `IMMNotificationClient` auto-reconnect; fixed `CSCoaster` OOB constant-buffer read (`trk[80..81]`), `CSTunnel` FP16 negative-RGB NaN feedback, inverted HLSL `smoothstep` UB, and adaptive TDR protection at extreme quality; fixed `Glass::Segmented` off-screen pill when `visPreset_ == -1`, `TransformRange` clip-rect corruption, UTF-8 middot truncation, GPU fan spin reversal, `logo_export.cpp` leaks/`ftell` guard, and Nightly's amber unsigned badge.
- **Build & CI.** `build.cmd` now discovers Visual Studio via `vswhere.exe` (supporting VS 2022/2026); CI restricts top-level permissions, adds `concurrency`, runs `--updatetest --offline`, and updates the rolling `latest` pre-release atomically.

## [0.9.0] - 2026-11-29

### Added
- **App logo and icon.**
  - The design is a glossy indigo chip with a chrome-to-neon rim. A Mandelbrot silhouette is sliced into cyan-to-pink SIMD lanes, above an 8-cell vector register.
  - It is drawn procedurally, simplifies itself at small sizes, and animates with a sweeping glint on the About tab.
  - The exe, window, taskbar and Alt-Tab now show it through a multi-size `resources/app.ico`. The README header uses it too.
  - `--rendericon=DIR` re-exports the PNGs and the `.ico`.
- **Signed releases.**
  - Stable releases from 0.9.0 on carry an ECDSA P-256 signature (`<zip>.sig`), made with a key that never touches CI. The updater checks it against a public key built into the app, through Windows CNG.
  - An unsigned or badly signed stable release is refused.
  - Nightly builds are CI-made, so they are unsigned. They are still checked against their SHA-256, and the Updates tab labels them "Unsigned nightly".
  - `scripts/New-ReleaseKey.ps1` creates the maintainer key, protected with DPAPI. `scripts/Sign-Release.ps1` signs and uploads a release.
- **CPUs with more than 64 threads.** Topology, thread pinning (`SetThreadGroupAffinity`), the core and SMT selectors, and the CPU card now cover every processor group. The card switches to a dense layout above 40 cores and tints each group. Set `SIMD_FAKE_TOPOLOGY=96x2,groups=3` to try a big layout on any PC, and use `--threads=N` to pick a thread count.
- **D3D12 pipeline and CUDA module caching.** D3D12 pipeline state goes in an `ID3D12PipelineLibrary`, and CUDA modules are kept as linked cubins in the shader cache. Most of the start-up time is device creation, so the saving is small, but neither recompiles any more.

### Changed
- **Cold first launch.** The D3D11, visualizer and glass-blur shaders compile on worker threads, so the window and splash appear in under a second on a first launch instead of after about 3.5 s of blank window. Until they're ready, the D3D11 mode is unavailable, the visualizer says it's compiling, and panels draw without the blur. A failed compile shows as "Failed" in the splash.

## [0.8.0] - 2026-11-29

### Added
- **Settings window.** Open it with the gear beside the version, the `S` key, or by clicking the version capsule (which opens About).
  - **General:** tooltips, GPU card style, which panels are shown, and a keyboard-shortcut list. A reset button restores the defaults.
  - **Performance:** VSync, a frame-rate cap (30/60/120/144), process priority and 1 ms timer resolution. The shader cache shows its size, with buttons to open its folder or clear it. "Run self-test" runs the full CPU/GPU self-test in the background and shows the result.
  - **Updates:** see the self-updater below.
  - **About:** version, commit and build date, this machine's CPU, GPU and supported modes ("Copy system info" for bug reports), credits and licences.
  - Settings are remembered in `simd_showcase_v2.ini`.
- **Self-updater.**
  - Checks GitHub Releases at start-up (optional), for stable releases or the nightly build of `main`.
  - Downloads the release zip, checks its size and SHA-256 digest, and unpacks it.
  - On "Restart and update", it swaps the files in place and relaunches. The old files are kept as `.old` until the next start.
  - An "Update available" chip appears next to the FPS counter.
  - Works anonymously for public releases. It falls back to a signed-in GitHub CLI, or a pasted token stored encrypted with Windows DPAPI.
  - `--updatetest` checks both channels from the command line.
- **MIT licence.** The release zip now carries `LICENSE` and Dear ImGui's licence.

### Fixed
- **Display freeze when a GPU API fails.** A backend that errored or hung mid-frame (driver reset, device error) left the screen frozen for good. A watchdog now switches that API off after an error or 10 s, says so in the Throughput panel, and carries on in another mode.
- **Block-scaled FP4 verification.** The MXFP4 and NVFP4 checks now give every block its own scale, which proves the scale layout; the old uniform-scale check could not.
- **CUDA fault handling.** A CUDA fault now ends the frame with an error instead of waiting forever.
- **Low-Precision Lab cancel.** Closing the app mid-run stops the lab between formats instead of hanging.
- **Precision ladder units.** Every tier's epsilon is now one unit in the last place. FP64, FP8, FP6 and FP4 had used half that, which overstated their deepest zoom by 2x.
- **Start-up:**
  - No crash on exit when Direct3D 11 is unavailable.
  - No hang when closing while shaders compile.
  - DPI awareness is set before any window exists, so text is no longer blurry on high-DPI screens.
  - `--bench` now includes every GPU API.
- **Frame-rate cap:** accurate without the 1 ms timer option.
- **Self-test from Settings:** quitting mid-test no longer leaves a hidden process running.
- **Self-test coverage:** it now covers odd image widths for the two-pixel FP16/BF16 kernels, and runs the tensor-core lab.

## [0.7.0] - 2026-11-28

### Added
- **Low-precision CUDA fractal tiers.**
  - Real FP16 and BF16 Mandelbrot kernels with packed half2/bf16x2 PTX maths (two pixels per instruction).
  - Emulated FP8 (E4M3), FP6 (E3M2) and FP4 (E2M1) tiers: FP32 maths rounded through the GPU's own format converters after every operation, so you can watch the image fall apart.
  - Each format is its own PTX module, so a driver that rejects one keeps the rest. On an RTX 5090: FP16 sm_53, BF16 sm_90, FP8 sm_120, FP6 and FP4 sm_120a.
- **Low-Precision Lab** (`Q`, or the PANELS tile; `--lowp` opens and runs it).
  - Tensor-core `mma.sync` matrix multiplies in TF32, FP16, BF16, FP8 E4M3/E5M2, FP6 E3M2/E2M3, FP4 E2M1 and the block-scaled MXFP4/NVFP4, through hand-written PTX and the driver JIT (no toolkit).
  - Reports TFLOPS per format and checks every result against a CPU reference.
  - Draws each format's sign/exponent/mantissa bit layout.
  - A fractal precision ladder shows how deep each CUDA precision can zoom, and warns when the current view is past a format's limit.
  - `--tensorlab` prints the table and writes `tensorlab.txt`.
- **Hover explanations on every control**, after a short delay, saying what the control does and why it matters. A Tooltips toggle under PANELS turns them off, and the choice is remembered.
- **CPU card shows the SMT split.** Each core is drawn as its hardware threads, lit by live per-thread load. The second thread is hatched when SMT is off, cores excluded by the selector dim, and E-cores are drawn smaller on hybrid CPUs.
- **GPU die view.** An alternative GPU card draws the chip's compute units (SMs, CUs or Xe-cores) grouped into a die and lit by live GPU utilisation. A Fans | Die switch on the card picks the style; spinning fans stay the default and the choice is remembered. `--gpudie` starts in die view.
- **Parallel, cached shader compilation with a start-up splash.**
  - The GPU backends compile on worker threads, and a mode becomes selectable as soon as its own backend is ready.
  - A Shaders panel lists each API's status and time.
  - Results are cached in `%LOCALAPPDATA%\SimdShowcase\shadercache`: D3D blobs, the Vulkan pipeline cache, GL program binaries, OpenCL and HIP binaries. CUDA uses the driver's own JIT cache.
  - Warm starts take about 0.46 s instead of about 4 s. `--nocache` bypasses the cache.

### Fixed
- **Blank frames when switching modes.** The previous image now stays up until the new mode delivers a complete frame. New display textures are cleared on creation, CPU textures are swapped only after the new one exists, and the backdrop blur never samples a missing image. `--modeflip` is a stress test that flips modes, scenes and window sizes and logs any bad frame to `modeflip.txt`.

## [0.6.0] - 2026-11-28

### Added
- **Rollercoaster visualizer scene.**
  - You ride a neon track through a synthwave world, past climbs, drops and banked turns, under arches that flash on the beat.
  - Speed, shake and colour follow the music.
  - The rungs stream under the camera to sell the speed.
- **Audio input picker.**
  - Captures system output by default, live.
  - The dropdown also lists every output device (to hear what that output plays) and every microphone or line-in.
  - The status reads Live, No signal or Device error.
- **Reactivity weights.** Separate sliders for bass, mids, treble and beat set what the visuals respond to. Presets: Balanced, Beat, Bass, Mids and Highs.
- **Pause and resume.** A big pause button in the bottom-right, or `P`, freezes everything: fractal jobs, auto-zoom, the benchmark and the visualizer.
- **FPS counter** beside the pause button, colour-coded by frame rate.
- **Core selection.**
  - Big (P) or small (E) cores only, on hybrid CPUs.
  - SMT / Hyper-Threading on or off.
  - Worker threads are confined to the chosen cores, and the thread slider limit follows the selection.

### Changed
- **No synthetic motion:** with no audio, the visualizer's audio inputs settle to zero instead of following a fake rhythm.
- **Panels stay on screen:** they cap their height to the visible screen (the Feature Wall leaves room for the HUD) and scroll instead.

### Fixed
- **Badge gallery layout:** captions sit right under each badge, and the grid is tight, so the lower captions are no longer cut off.
- **Hardware card text** shortens with an ellipsis instead of spilling past the card. The GPU's API list is compact.
- **Mode list** shows whole rows rather than a half-cut row at the bottom.

## [0.5.0] - 2026-11-28

### Added
- **Six more GPU paths**, all checked by `--selftest` against the CPU reference:
  - **D3D9** and **D3D10:** graphics-pipeline modes. Neither API has compute shaders, so the fractal runs in a `ps_3_0` / `ps_4_0` pixel shader on a full-screen quad and is read back as counts.
  - **OpenGL 4.3:** GLSL compute shader, FP32 and FP64.
  - **OpenCL:** OpenCL C kernel built by the driver at runtime, FP32 and FP64.
  - **Vulkan:** compute with hand-assembled SPIR-V (no SDK and no shader compiler), FP32 and FP64. Vulkan grew out of AMD's Mantle.
  - **HIP:** AMD's CUDA-style API, compiled with hipRTC at runtime when the AMD HIP runtime is installed. It can't be tested on NVIDIA hardware.
- **Visualizer mode** (`V`): audio-reactive scenes in the spirit of Winamp and Windows Media Player, all as heavy D3D11 compute:
  - **Julia Dance:** a supersampled Julia set whose constant rides the edge of the Mandelbrot cardioid.
  - **Mandelbulb:** raymarched, with ambient occlusion and glow, and a power that breathes with the bass.
  - **Nebulabrot:** a 4D-rotating Buddhabrot, with up to around a million orbit threads per frame splatted with atomics.
  - **Fractal Flame:** an iterated function system with four morphing transforms and eight non-linear variations, like the Electric Sheep screensaver.
  - **Liquid Tunnel:** MilkDrop-style feedback with a live spectrum ring.
  - Also: a Winamp-style spectrum bar overlay, scene title cards, auto-cycling, and a quality range up to "extreme" (36 samples per pixel).
- **Audio analyser:** WASAPI loopback capture of whatever the PC is playing, run through an FFT to get bass, mid, treble, level, beat and 64 spectrum bands. It falls back to a synthetic rhythm when nothing is playing. Use `--audiotest` to check it.
- **Self-test filter:** `--selftest --backend=NAME` tests a single GPU backend.

### Changed
- **GPU capabilities** are now a table indexed by API, rather than one flag per API.
- **Vulkan timing** comes from a fence waiter thread. On the NVIDIA driver tested, timestamp queries around the dispatch read about 2 µs for a 0.6 ms kernel.

## [0.4.0] - 2026-11-28

### Added
- **3DNow! kernel.** It is hand-written MASM using `PFMUL`/`PFADD`/`PFSUB`/`PFCMPGT`, with two FP32 pixels per MMX register, and runs on K6-2 through Phenom II. No modern CPU or emulator can execute 3DNow!, so `--selftest` instead checks the same instruction sequence translated one-for-one into SSE.
- **AMX in the Extensions Lab.**
  - INT8 tile GEMM (`TDPBSSD`) and BF16 tile GEMM (`TDPBF16PS`) tests, using tile configuration, `TILELOADD`/`TILESTORED` and VNNI-packed B matrices.
  - They need Sapphire Rapids or newer, and haven't been run on hardware yet.
- **Glass UI.**
  - Panels are frosted glass. A GPU compute blur of the fractal sits behind each one, plus vibrancy, a specular rim, soft shadows and large rounded corners.
  - New controls: iOS-style toggle switches, sliding segmented controls, thin sliders, Control Center-style panel tiles, big-number stat cards and a gradient area chart.
  - The mode list shows app-icon chips.
  - Uses Segoe UI Variable.
- **Badge effects.**
  - Badges get a perspective 3D tilt (it follows the mouse in the gallery), extruded and bevelled lettering, a holographic foil sheen, sparkles, a light that runs round the rim, an accent glow and a mirror-floor reflection.
  - Engaging a mode plays a 3D flip-in with god-rays, a particle burst, shockwave rings, a letter-by-letter caption and motion trails as the badge flies to its dock.
- **Hardware cards** for the detected CPU and GPU, with the same effects:
  - The CPU card is an original "delidded chip" drawing that shows the real L3/core topology. Each core lights with its thread's share of the work.
  - The GPU card shows spinning fans, PCIe fingers, an RGB strip and a compute grid that lights when a GPU mode runs. It also shows VRAM and the available APIs.
  - The cards appear in the controls panel and in a "Your hardware" section of the gallery.

### Changed
- All panels were rebuilt on the new Glass widgets (`src/glass_ui.*`, `src/app_ui.cpp`). The window layout file is now `simd_showcase_v2.ini`.

## [0.3.0] - 2026-11-28

### Added
- **D3D12 compute mode** (FP32/FP64). It has its own device on the high-performance adapter, root constants, a root UAV, fences, timestamp queries and a readback heap.
- **CUDA mode** (FP32/FP64). It uses a hand-written PTX kernel that is loaded through `nvcuda.dll` and JIT-compiled by the NVIDIA driver, so no CUDA toolkit is needed.
- **New Mandelbrot tiers:**
  - SSE3: `ADDSUBPD`/`HADDPD` complex arithmetic.
  - SSE4.1: `BLENDVPD` lane freezing and a `PTEST` exit check.
  - FMA4: AMD Bulldozer's four-operand FMA.
  - AVX-512/256: AVX-512VL opmasks on YMM registers.
- **Extensions Lab** (`L`). It holds 28 verified micro-benchmarks, each timed against a plain C++ version of the same task:
  - Bit manipulation: POPCNT, LZCNT, BMI1, BMI2, ADX+MULX, MOVBE.
  - Checksums and crypto: SSE4.2 CRC-32C, PCLMULQDQ, AES-NI (checked against FIPS-197), SHA-256 (checked against the "abc" test vector), VAES, VPCLMULQDQ, GFNI.
  - AMD-only: SSE4a, XOP.
  - Number formats and random numbers: F16C, RDRAND, RDSEED.
  - Vector maths: AVX-VNNI, AVX512-VNNI, BF16, FP16, VPOPCNTDQ, BITALG, compress-store, conflict detection, IFMA52, VBMI.
- **Self-test additions.** `--selftest` now checks D3D12 and CUDA output against the CPU reference and runs every supported lab test.
- **New badges** for every new mode, with per-API styles for D3D11, D3D12 and CUDA.
- **Version information:**
  - The version is set once in CMake and shown in the window title, the UI, the self-test output, the exe's file properties and benchmark CSV exports.
  - This changelog was added.
  - Tagged releases are published automatically.
- **Feature wall:** new "Bits & misc" group (LZCNT, ADX, MOVBE, RDRAND, RDSEED) and an AMD TBM chip.

### Fixed
- FP64 GPU shaders produced wrong images (about 55% of pixels), because FXC's optimiser miscompiles the double-precision loop. The FP64 entry points are now compiled unoptimised, in both D3D11 and D3D12.

### Changed
- The GPU tiers are now named by API (`D3D11 FP32` and so on) instead of `GPU FP32`/`GPU FP64`.
- The mode table scrolls, so the larger list fits at high DPI.

## [0.2.0] - 2026-11-28

### Added
- GitHub Actions Windows build: MSVC + Ninja, with `--selftest` run on the build machine.
- Each push to `main` publishes the zip to a rolling `latest` pre-release. Release assets avoid the Actions artifact storage quota.

## [0.1.0] - 2026-11-28

### Added
- Live Mandelbrot renderer with switchable ISA tiers: Scalar, MMX (hand-written MASM, Q3.12 fixed point), SSE, SSE2, AVX, AVX2+FMA3, AVX-512, AVX10.1 and AVX10.2 (using `VCVTTPD2QQS`), plus D3D11 GPU FP32/FP64.
- Each tier is compiled in its own translation unit with its own `/arch` flag, and the app dispatches to it at runtime from CPUID and XGETBV.
- Tile-based thread pool with affinity modes (OS scheduler, one thread per core first, or SMT pairs packed together), a tile heatmap and per-thread load bars.
- ILP interleave control (x1/x2/x4).
- Animated original badges for each mode, a badge gallery, and a CPU feature wall.
- Benchmark over all modes, with CSV export and cross-machine comparison.
- `--selftest` correctness checks and `--capture` screenshots.

[Unreleased]: https://github.com/3nz0fred/simd-showcase/compare/v0.10.0...HEAD
[0.10.0]: https://github.com/3nz0fred/simd-showcase/releases/tag/v0.10.0
[0.9.1]: https://github.com/3nz0fred/simd-showcase/compare/v0.9.0...v0.9.1
[0.9.0]: https://github.com/3nz0fred/simd-showcase/releases/tag/v0.9.0
[0.8.0]: https://github.com/3nz0fred/simd-showcase/releases/tag/v0.8.0
[0.7.0]: https://github.com/3nz0fred/simd-showcase/releases/tag/v0.7.0
[0.6.0]: https://github.com/3nz0fred/simd-showcase/releases/tag/v0.6.0
[0.5.0]: https://github.com/3nz0fred/simd-showcase/releases/tag/v0.5.0
[0.4.0]: https://github.com/3nz0fred/simd-showcase/releases/tag/v0.4.0
[0.3.0]: https://github.com/3nz0fred/simd-showcase/releases/tag/v0.3.0
[0.2.0]: https://github.com/3nz0fred/simd-showcase/commit/7b7caf7
[0.1.0]: https://github.com/3nz0fred/simd-showcase/commit/1e2d65e
