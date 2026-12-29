# Roadmap

A floating list of ideas for upcoming versions. Nothing here is committed to a
release until it moves into [CHANGELOG.md](CHANGELOG.md). Add ideas freely; tick
them off or move them to "Done" when they ship.

## Next version (0.11.0)

### Review priorities for 0.11.0

The [code review](docs/code-review-2026-12-26.md) gives source evidence and acceptance checks for R1–R7. Phase 8 addressed six findings on `main`. R5 remains open for the next phase. Checked items indicate implemented changes. Hardware and recovery testing still needed is listed below.

1. **Before publishing benchmark results**
   - [x] R1 — Pause live rendering and serialize scaling sweeps with benchmarks and labs. Use this as the first step in extracting the planned benchmark subsystem.
   - [x] R2 — Separate scaling-only results from full benchmark comparisons and identify each workload.
   - [x] R3 — Guard Vulkan timestamp commands on both compute paths and distinguish host timing from GPU timing.
2. **Before the release candidate**
   - [x] R4 — Preserve repeated CSV and JSON exports. Distinguish machines and runs that share a CPU model.
   - [x] R5 — Connect exact Perturb coordinates to navigation and command-line input (`BigReal` pan/zoom/auto-zoom down to `1e-65`, `--view=` high-precision parsing, `renderedKey_` hashing, and `--selftest` 1-pixel pan verification at `span = 1e-20`).
   - [x] R6 — Make CUDA cache re-enabling work after starting with the saved master switch off.
   - [x] R7 — Distinguish a delayed Vulkan frame from device loss and support safe recovery.
3. **Release checks and follow-on work**
   - [x] Add self-tests for workload separation, legacy profiles, run identity, CUDA cache re-enabling and Vulkan timestamp arithmetic.
   - [ ] Automate cancellation and scene-resume checks during sweeps. Simulate delayed fences and device loss. Verify zero timestamp writes on a queue without timestamp support.
   - [ ] Validate on the existing AMD, Intel and NVIDIA hardware matrix below. Include D3D11 fallback, Vulkan FP16 availability, zero-timestamp handling and driver diagnostics.
   - [ ] Re-measure Neural Paint after timing fixes. Continue the Path Tracer and Wind Tunnel ports before the six visualizer scenes. Keep DXR, Work Graphs and PhysX as separate feature work.

### Done on `main`, waiting for a release
- [x] **Shader cache controls** — Saved master and per-backend preferences, live statistics, HUD and a temporary `--nocache` override.
- [x] **Direct3D 12 Ultimate** — Feature reporting in Info > This machine, plus Life and Living Patterns on SM 6.6 with D3D11 fallback.
- [x] **Vulkan** — FP16 fractal tier and Vulkan Compute Lab (`--demo=vkcompute`) with a D3D11 mirror.
- [x] **Compact interface:** a left rail, one panel with Main / Look / Engine tabs, a small stats strip and one side sheet at a time. Every setting was kept.
- [x] **Fractal options:** six formulas, 11 palettes, smooth and histogram colouring, supersampling (with interactive 1×1 long-frame guard), background D3D11 variant prewarming, double-buffered `GpuFractal`, per-variant GPU resilience, and eleven presets.
- [x] **Direct3D 12 for demos (Shader Model 6.6):** Ocean, Neural Paint and Galaxy Collider, with automatic fallback to Direct3D 11.
- [x] **Wind Tunnel solver:** staggered grid, multigrid pressure solve and an outflow that lets vortices leave cleanly.
- [x] **Galaxy Collider:** cold spiral discs, the Antennae and Mice encounters, same speed at any display rate, and 4M-tracer Plummer NaN fix.
- [x] **Six new physics & compute demos:** Black Hole (`--demo=blackhole`), Material Lab MLS-MPM (`--demo=mpm`), 3D Airflow LBM (`--demo=lbm3d`), Rigid-Body & Destruction Lab (`--demo=rigidbody`), Cloth & Soft Body (`--demo=cloth`), and EM Wave Lab FDTD (`--demo=fdtd`) — all zero-dependency on D3D11 Compute and (except 3D LBM) CPU Scalar / AVX2 / AVX-512.
- [x] **Architecture & matrix labs:** AVX-512 FP16 fractal mode (`32 x FP16`), Extensions Lab `AVX-VNNI-INT8/16`, `SHA-512`, `SM3`, `SM4`, and zero-SDK Vulkan Cooperative Matrix (`VK_KHR_cooperative_matrix` FP16/BF16/INT8) in the Low-Precision Lab.
- [x] **Pause** stops only the picture; the benchmark and labs keep working.
- [x] **Core hardening:** build-time git hash refresh, Labs badge close-button fix, expanded `--selftest` (`ThreadPool`, `ShaderCache`, MMX Q3.12), live `WM_DPICHANGED`, and Nightly packaging cleanup.

### Next: newest graphics APIs
- [x] Direct3D 12 for the Path Tracer and Wind Tunnel (all 7 original v0.10.0 demos now run on D3D12.2 SM 6.6 with automatic D3D11 fallback).
- [ ] Direct3D 12 for the six visualizer scenes. Expected performance gains are small.
- [ ] Test the Direct3D 12 demos on AMD and Intel GPUs, and with the D3D12 debug layer.

### Next: refine existing demos
- [x] Path Tracer: measure and improve the Mandelbulb frame rate.
- [ ] Neural Paint: re-measure the per-step submission overhead on Direct3D 12.
- [x] Life: multithreaded AVX2 gains little on small grids.
- [x] Fractals: keep a GPU API alive if one shader variant fails to compile.
- [x] Fractals: prewarm or remove the first-use shader compile hitch for optional variants.
- [x] Labs sheet: the mode badge covers the close button (`Esc` still closes it).

### Next: new demos
- [x] **Black hole:** ray-traced gravitational lensing on every CPU mode and the GPU (`--demo=blackhole`).
- [x] **Material simulation (MLS-MPM):** sand, snow, water and jelly (`--demo=mpm`).
- [x] **3D smoke or air flow** with a D3Q19 lattice Boltzmann solver (`--demo=lbm3d`).
- [x] **Rigid-Body & Destruction Lab** (`--demo=rigidbody`, spatial-hash XPBD/SAT + breakable mortar, pluggable backend slot ready for optional dynamic `PhysXGpu_64.dll`).
- [x] **Cloth & Soft Body Lab** (`--demo=cloth`, 3D graph-colored XPBD cloth with wind, collisions and tearing).
- [x] **EM Wave Lab (FDTD)** (`--demo=fdtd`, 2D TMz Maxwell's equations optics & RF with PML boundaries).
- [ ] **Optional dynamic PhysX 5 GPU adapter:** plug into `RigidBodyDemo`'s `RigidBackend` when `PhysXGpu_64.dll` is present next to the exe (keeping zero bundled dependencies).
- [ ] **Hardware Ray Tracing (`DXR` / SM 6.5 `RayQuery`) & ReSTIR GI** for dynamic real-time path tracing and caustics.
- [ ] **D3D12 Work Graphs (SM 6.8) / Mesh Shaders** adaptive GPU-driven physics & fracture.
- [x] **Neural Physics Surrogate:** split-screen Blackwell FP8/FP4 Tensor-Core surrogate vs live PDE solver (`--demo=surrogate`, online-trained MLP with FP32/FP16/FP8/FP4 quantization and autoregressive rollout).

### Next: architecture support
- [x] Extensions Lab tests for AVX-VNNI-INT8/INT16, SHA-512, SM3 and SM4.
- [x] An AVX-512 FP16 fractal kernel (32 pixels per instruction).
- [x] Vulkan cooperative matrix (`VK_KHR_cooperative_matrix`) in the Low-Precision Lab, for AMD and Intel matrix units.
- [ ] A Windows on ARM (ARM64, NEON) build.

### Maintenance
- [ ] Decompose `App` into focused subsystems (`FractalEngine`, `BenchmarkSuite`, `HardwareMonitor`, `SettingsStore`, `CliOptions`, and stateless UI views).
- [ ] Adopt `Microsoft::WRL::ComPtr` in the older D3D9/10/11/12, DXGI, WIC and WASAPI code (the new demo layer already uses it); extract a shared `CudaDriver` loader and `ComputeBackend` base helper.
- [x] Separate Dear ImGui into its own CMake static library target so `/W4` (working toward `/W4 /WX`) and Release PDBs can be enabled cleanly on project sources.
- [x] Expand `--selftest` to cover `ThreadPool`, `ShaderCache`, and a fixed-point Q3.12 MMX reference check.
- [ ] Add an optional Intel SDE CI matrix job for AVX-512 / AVX10.1 / AVX10.2 / AMX.
- [x] Unify GPU adapter selection across all 9 GPU APIs via a shared DXGI LUID/Vendor/Device target (including `NvOptimusEnablement` / `AmdPowerXpressRequestHighPerformance`).
- [x] Double-buffer `GpuFractal` (`tex_[2]`) and replace its 256-way `groupshared InterlockedAdd` with a shared-memory tree reduction.
- [ ] Test P/E-core styling and SMT-off hatching on a hybrid Intel CPU, and test the HIP shader cache on an AMD GPU.
- [x] Add live `WM_DPICHANGED` handling for multi-monitor mixed-DPI setups.
- [x] Extend `--modeflip` to switches across deep zoom levels (`span = 1e-5, 1e-9`) and show an on-screen banner when the active mode is past its zoom limit.

## 1.0.0 ideas

- [ ] **Shader Model 6.x for the fractal modes:** native FP64 without FXC's optimiser bug, wave intrinsics, and native `float16_t` across AMD, Intel and NVIDIA GPUs.
- [ ] **Shader Model 6.10 LinAlg** for Neural Paint: matrix hardware through Direct3D 12. On NVIDIA it still needs a developer driver.
- [ ] **HIP WMMA** in the Low-Precision Lab for AMD RDNA 3/4.
- [ ] **More x86:** native AVX10.2 lab benchmarks, APX, and a true dual-chain `ADCX`/`ADOX` MASM kernel for `BigMulAdx`.
- [x] **Settings search** (`Ctrl+K`) across every mode and demo.
- [x] **Accessibility & UX:** high-contrast Glass mode (WCAG AA), reduced motion (`Settings > General`), and JSON benchmark profiles with thread/ILP scaling charts.
- [x] **Perturbation / arbitrary-precision deep zoom tier:** `Perturb 256` works interactively past FP64's `~1e-15` wall (256-bit `BigReal` reference orbit + Zhuoran rebasing, `BigReal` pan/zoom/CLI down to `1e-65`).

## Done
_Moved here when shipped (see the changelog for details)._

- [x] **v0.10.0:** Demos mode with seven demos, an installer and a portable exe, and per-user data folders (`%APPDATA%`, `%LOCALAPPDATA%`, `Documents\SimdShowcase`).
- [x] **v0.9.1 security, stability & performance hardening:** v2 canonical manifest release signatures (anti-rollback), in-process ZIP pre-validation, WinHTTP/TLS/revocation hardening, hardened PowerShell key scripts, ~46x faster Vulkan (`DEVICE_LOCAL` + `HOST_CACHED` + GPU timestamps), ~8.6x faster CUDA FP32, exit crash (`0xC0000005`) fix, multi-group >64-thread CPU load sampling (`NtQuerySystemInformationEx`), Windows AMX XFD opt-in, Win64 SEH unwind info in `k_3dnow.asm`, calibrated Extensions Lab benchmarks (`#pragma loop(no_vector)`), WASAPI NaN protection & auto-reconnect, `CSCoaster`/`CSTunnel`/Glass/Badges fixes, and `vswhere` + atomic CI releases.
- [x] **App logo and icon** (`src/logo.cpp`, `resources/app.ico`, `--rendericon=DIR`).
- [x] **Signed releases** (ECDSA P-256 via Windows CNG, maintainer key `7a2a44041b25ded2`, DPAPI + offline AES-256-GCM backup/restore).
- [x] **Cold first launch, D3D12 pipeline & CUDA cubin caching, >64-thread topology & CPU card.**
- [x] **Low-precision formats, FP32 down to FP4** + tensor-core Low-Precision Lab (TF32 through MXFP4/NVFP4, verified on RTX 5090).
- [x] **Hover explanations everywhere**, CPU card SMT split, GPU die view, parallel cached shader compilation, and `--modeflip`.
