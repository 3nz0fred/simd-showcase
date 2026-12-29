# Roadmap

A floating list of ideas for upcoming versions. Nothing here is committed to a
release until it moves into [CHANGELOG.md](CHANGELOG.md). Add ideas freely; tick
them off or move them to "Done" when they ship.

## Next version (0.16.0)

### Hardware validation & follow-on work
- [ ] Validate on AMD, Intel and NVIDIA hardware matrix (D3D11 fallback, Vulkan FP16 availability, zero-timestamp handling, D3D12 debug layer, hybrid Intel P/E-core styling, AMD HIP shader cache, ARM64 NEON hardware).

### Next: newest graphics APIs
- [ ] Direct3D 12 for the six original visualizer scenes (and/or Classic/Modern visualizer packs). Expected performance gains are small.
- [ ] Test the Direct3D 12 demos on AMD and Intel GPUs, and with the D3D12 debug layer (`--d3d12debug`).

### Next: new demos & cutting-edge GPU APIs
- [ ] **Optional dynamic PhysX 5 GPU adapter:** plug into `RigidBodyDemo`'s `RigidBackend` when `PhysXGpu_64.dll` is present next to the exe (DLL/version/symbol runtime probe done; full simulation bridge remains open, keeping zero bundled dependencies).

### Maintenance
- [ ] Finish decomposing `App` into focused subsystems (`SettingsStore`, `CliOptions`, and `BenchmarkSuite` extracted; `FractalEngine`, `HardwareMonitor`, and stateless UI views remain).
- [ ] Test P/E-core styling and SMT-off hatching on a hybrid Intel CPU, and test the HIP shader cache on an AMD GPU.

## 1.0.0 ideas

- [x] **Shader Model 6.x for the fractal modes (FP32 + native FP64 + wave intrinsics):** precompiled DXC `cs_6_6` Mandelbrot kernels with `WaveActiveAllTrue` early exit (`src/shaders/fractal12_sm6.hlsl`, `src/gpu_d3d12.cpp`); native `float16_t` D3D12 tier remains open.
- [ ] **Shader Model 6.10 LinAlg** for Neural Paint: matrix hardware through Direct3D 12. On NVIDIA it still needs a developer driver.
- [ ] **HIP WMMA** in the Low-Precision Lab for AMD RDNA 3/4.
- [ ] **More x86:** native AVX10.2 lab benchmarks and APX (true dual-chain `ADCX`/`ADOX` MASM kernel `src/kernels/k_adx.asm` done, `2.90×` speedup).

## Done
_Moved here when shipped (see the changelog for details)._

- [x] **v0.15.0 (2026-12-29):** Upgraded **Silicon Architecture Explorer** with rich on-die `L1I`/`L1D`/`L2`/`L3` labels & role tooltips, conditional glowing 3D-stacked **3D V-Cache** & **Intel bLLC** TSV slabs, conditional on-package **L4+ eDRAM/HBM** tile (hidden unless present), **4-tier core visual designs** (`Big` P/Super, `Medium` homogeneous, `Small` E / AMD Zen 4c/5c compact, `Soc` LP-E island micro-capsules), and **Onboard CPU AI Accelerators** (SetupDi NPU detection for AMD XDNA/XDNA 2, Intel AI Boost, Qualcomm Hexagon + AMX/VNNI); **automatic Windows OS HDR on/off toggling** via `DisplayConfigSetDeviceInfo` with original-state restore on exit; **all supported CPU & GPU APIs enabled by default** with highest API level auto-selected (and all 9 D3D12.2 demos defaulting to D3D12.2 with D3D11 fallback).
- [x] **v0.14.0 (2026-12-29):** Dedicated **Silicon Architecture Explorer** (`Silicon` sidebar tab / `--sheet=silicon`) with 3 interactive views (**CPU Die & Topology**, **PCIe Fabric & Devices** clickable from `PCIe Root`, **GPU Die & Architecture**) covering all Windows 10/11 CPUs & GPUs — audited per-core/SMT heatbars & L1I/L1D/L2/L3/L4 caches, SMBIOS Type 17 **System Memory Subsystem** (DIMM layout, type, MT/s, channels, interleaving, theoretical + live measured DRAM bandwidth & latency), universal spec-based PCIe vs On-Die NBIF/RCiEP vs Legacy PCI classification with multi-function slot deduplication, and GPU encode/decode media & display engine counts/max specs; always-present **`Exit`** button (rail + hidden-UI pill), **`Reset Mode`** & **`Full Reset`** (cache/data wipe + `--waitpid` relaunch), main-sidebar **Viewport Resolution Adjuster** (32:9 Dual-4K G95NC, 16:9, 21:9, Custom/Scale across Fractals, Demos & Visualizers), and **HDR + Demo Sun ON by default**.
- [x] **v0.13.0 (2026-12-29):** Wide frosted-glass 3-column Card-Grid Browser replacing the narrow dropdown picker; 3-mode display system (**Windowed**, **Borderless Fullscreen** `F11`, **Exclusive Fullscreen** `Alt+Enter`) with VRR/tearing support; **VSync sync intervals** (`Off | 1x | 1/2 | 1/3 | 1/4`) and **24 Hz – 1 kHz** frame-rate cap presets + manual control; **Windows scRGB FP16 HDR output** with live `Win+Alt+B` detection, calibrated paper white, DWM-safe highlight expansion, always-interactive Settings toggle & FP16 `--selftest`; `ACES | AgX | HDR` filmic tonemapping across 6 flagship demos + `Standard | AgX | HDR Vivid` across all 26 visualizers; Shader Model 6.6 D3D12 fractals (`WaveActiveAllTrue` early exit, native FP64); true dual-chain `MULX`/`ADCX`/`ADOX` MASM64 kernel (`2.97×` speedup); `CliOptions` + `BenchmarkSuite` decomposition and `--d3d12debug`.
- [x] **v0.12.0 (2026-12-29):** DXR 1.1 inline `RayQuery` Lab (`--demo=dxr`, BLAS/TLAS RT Cores ~20–24× faster than D3D11 SAH BVH) + temporal/spatial **ReSTIR GI** with split-screen compare & animated area light; Direct3D 12.2 **Work Graphs (SM 6.8)** Lab (`--demo=workgraph`, `lib_6_8` 3-node GPU amplification + D3D11 compute fallback); **20 new audio visualizers** (10 Classic + 10 Modern, 26 total) with stereo `waveL/R`, `flux`, `centroid`, `peakHold` DSP upgrade and categorized picker; **Windows on ARM64 (NEON)** kernels & CMake/CPUID support; complete `ComPtr` modernization (0 remaining raw `->Release()` across `src/*.cpp`), shared `CudaDriver`, `SettingsStore` extraction, hardened PhysX 5 dynamic runtime probe, automated robustness `--selftest` checks, D3D12.2 Mesh Shaders / Work Graphs tier reporting, and opt-in/nightly Intel SDE CI job.
- [x] **v0.11.0 (2026-12-29):** Compact Glass interface, `Ctrl+K` Command Palette, High-Contrast Glass & Reduced Motion, 6 fractal formulas + 11 palettes + 11 presets + interactive 1×1 supersampling guard + background D3D11 variant prewarm & double-buffering, `Perturb 256` interactive deep zoom past `1e-15` (down to `1e-65`), `AVX-512 FP16` (32× FP16) & `Vulkan FP16` fractal modes, Extensions Lab (`AVX-VNNI-INT8/16`, `SHA-512`, `SM3`, `SM4`), zero-SDK Vulkan Cooperative Matrix (`VK_KHR_cooperative_matrix` FP16/BF16/INT8), Direct3D 12.2 Ultimate reporting & SM 6.6 ports of all 7 original demos (`Ocean`, `Neural Paint`, `Galaxy Collider`, `Bit-packed Life`, `Living Patterns`, `Path Tracer`, `Wind Tunnel`) with automatic D3D11 fallback, 8 new demos (`Black Hole`, `Material Lab MLS-MPM`, `3D Airflow LBM`, `Rigid-Body Lab`, `Cloth & Soft Body`, `EM Wave Lab FDTD`, `Neural Physics Surrogate`, `Vulkan Compute Lab`), JSON v2 benchmark profiles & Thread/ILP scaling charts, shader cache master/per-backend toggles & HUD telemetry, unified DXGI LUID adapter selection, Dear ImGui static lib + Release PDBs, and all 7 review findings (R1–R7) closed.

- [x] **v0.10.0:** Demos mode with seven demos, an installer and a portable exe, and per-user data folders (`%APPDATA%`, `%LOCALAPPDATA%`, `Documents\SimdShowcase`).
- [x] **v0.9.1 security, stability & performance hardening:** v2 canonical manifest release signatures (anti-rollback), in-process ZIP pre-validation, WinHTTP/TLS/revocation hardening, hardened PowerShell key scripts, ~46x faster Vulkan (`DEVICE_LOCAL` + `HOST_CACHED` + GPU timestamps), ~8.6x faster CUDA FP32, exit crash (`0xC0000005`) fix, multi-group >64-thread CPU load sampling (`NtQuerySystemInformationEx`), Windows AMX XFD opt-in, Win64 SEH unwind info in `k_3dnow.asm`, calibrated Extensions Lab benchmarks (`#pragma loop(no_vector)`), WASAPI NaN protection & auto-reconnect, `CSCoaster`/`CSTunnel`/Glass/Badges fixes, and `vswhere` + atomic CI releases.
- [x] **App logo and icon** (`src/logo.cpp`, `resources/app.ico`, `--rendericon=DIR`).
- [x] **Signed releases** (ECDSA P-256 via Windows CNG, maintainer key `7a2a44041b25ded2`, DPAPI + offline AES-256-GCM backup/restore).
- [x] **Cold first launch, D3D12 pipeline & CUDA cubin caching, >64-thread topology & CPU card.**
- [x] **Low-precision formats, FP32 down to FP4** + tensor-core Low-Precision Lab (TF32 through MXFP4/NVFP4, verified on RTX 5090).
- [x] **Hover explanations everywhere**, CPU card SMT split, GPU die view, parallel cached shader compilation, and `--modeflip`.
