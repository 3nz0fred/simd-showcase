# Roadmap

A floating list of ideas for upcoming versions. Nothing here is committed to a
release until it moves into [CHANGELOG.md](CHANGELOG.md). Add ideas freely; tick
them off or move them to "Done" when they ship.

## Next version (0.12.0)

### Remaining validation & follow-on work
- [x] Automate cancellation and scene-resume checks during sweeps, delayed-fence/zero-timestamp guard verification, and JSON v2 corruption checks in `--selftest`.
- [ ] Validate on AMD, Intel and NVIDIA hardware matrix (D3D11 fallback, Vulkan FP16 availability, zero-timestamp handling, D3D12 debug layer, hybrid Intel P/E-core styling, AMD HIP shader cache).
- [x] Re-measure Neural Paint D3D12 per-step submission overhead (Fourier MLP 1.27× faster, Hash Grid 1.24× faster on D3D12.2 SM 6.6).

### Next: newest graphics APIs
- [ ] Direct3D 12 for the six visualizer scenes. Expected performance gains are small.
- [ ] Test the Direct3D 12 demos on AMD and Intel GPUs, and with the D3D12 debug layer.

### Next: new demos & cutting-edge GPU APIs
- [x] **20 New Audio Visualizers (10 Classic + 10 Modern) & DSP Upgrade** (`waveL/R`, `flux`, `centroid`, `peakHold`, 26 categorized scenes in `src/vis_classic.cpp` & `src/vis_modern.cpp`, `All | Original | Classic | Modern` picker).
- [ ] **Optional dynamic PhysX 5 GPU adapter:** plug into `RigidBodyDemo`'s `RigidBackend` when `PhysXGpu_64.dll` is present next to the exe (DLL/version/symbol runtime probe done; full simulation bridge remains open, keeping zero bundled dependencies).
- [x] **Hardware Ray Tracing (`DXR` / SM 6.5 `RayQuery`) & ReSTIR GI** (`--demo=dxr`, BLAS/TLAS RT-Core path tracer vs identical D3D11 software SAH BVH, ~20–24× RT-Core speedup on RTX 5090, plus temporal + spatial ReSTIR GI with visibility validation, split-screen compare, and animated area light).
- [x] **D3D12 Work Graphs (SM 6.8)** adaptive GPU-driven fracture & cascade lab (`--demo=workgraph`, `lib_6_8` 3-node amplification `NodeEmit` → `NodeFracture` → `NodeSpark` + D3D11 compute fallback, `0.26 ms` / ~850 FPS on RTX 5090).

### Next: architecture support
- [x] Windows on ARM (ARM64, NEON) build & kernel support (`src/kernels/k_neon.cpp`, ARM64 CPUID & CMake guards; awaiting ARM64 hardware test).

### Maintenance
- [ ] Decompose `App` into focused subsystems (`SettingsStore` extracted; `FractalEngine`, `BenchmarkSuite`, `HardwareMonitor`, `CliOptions`, and stateless UI views remain).
- [x] Adopt `Microsoft::WRL::ComPtr` across all core D3D9/10/11/12, DXGI, WIC and WASAPI files (`0` remaining raw `->Release()` calls in `src/*.cpp`) and extract shared `CudaDriver` (`src/cuda_driver.*`).
- [x] Add an optional Intel SDE CI matrix job for AVX-512 / AVX10.1 / AVX10.2 / AMX (`intel-sde-selftest` opt-in/nightly job in `.github/workflows/windows-build.yml`).
- [ ] Test P/E-core styling and SMT-off hatching on a hybrid Intel CPU, and test the HIP shader cache on an AMD GPU.

## 1.0.0 ideas

- [ ] **Shader Model 6.x for the fractal modes:** native FP64 without FXC's optimiser bug, wave intrinsics, and native `float16_t` across AMD, Intel and NVIDIA GPUs.
- [ ] **Shader Model 6.10 LinAlg** for Neural Paint: matrix hardware through Direct3D 12. On NVIDIA it still needs a developer driver.
- [ ] **HIP WMMA** in the Low-Precision Lab for AMD RDNA 3/4.
- [ ] **More x86:** native AVX10.2 lab benchmarks, APX, and a true dual-chain `ADCX`/`ADOX` MASM kernel for `BigMulAdx`.

## Done
_Moved here when shipped (see the changelog for details)._

- [x] **v0.11.0 (2026-12-29):** Compact Glass interface, `Ctrl+K` Command Palette, High-Contrast Glass & Reduced Motion, 6 fractal formulas + 11 palettes + 11 presets + interactive 1×1 supersampling guard + background D3D11 variant prewarm & double-buffering, `Perturb 256` interactive deep zoom past `1e-15` (down to `1e-65`), `AVX-512 FP16` (32× FP16) & `Vulkan FP16` fractal modes, Extensions Lab (`AVX-VNNI-INT8/16`, `SHA-512`, `SM3`, `SM4`), zero-SDK Vulkan Cooperative Matrix (`VK_KHR_cooperative_matrix` FP16/BF16/INT8), Direct3D 12.2 Ultimate reporting & SM 6.6 ports of all 7 original demos (`Ocean`, `Neural Paint`, `Galaxy Collider`, `Bit-packed Life`, `Living Patterns`, `Path Tracer`, `Wind Tunnel`) with automatic D3D11 fallback, 8 new demos (`Black Hole`, `Material Lab MLS-MPM`, `3D Airflow LBM`, `Rigid-Body Lab`, `Cloth & Soft Body`, `EM Wave Lab FDTD`, `Neural Physics Surrogate`, `Vulkan Compute Lab`), JSON v2 benchmark profiles & Thread/ILP scaling charts, shader cache master/per-backend toggles & HUD telemetry, unified DXGI LUID adapter selection, Dear ImGui static lib + Release PDBs, and all 7 review findings (R1–R7) closed.

- [x] **v0.10.0:** Demos mode with seven demos, an installer and a portable exe, and per-user data folders (`%APPDATA%`, `%LOCALAPPDATA%`, `Documents\SimdShowcase`).
- [x] **v0.9.1 security, stability & performance hardening:** v2 canonical manifest release signatures (anti-rollback), in-process ZIP pre-validation, WinHTTP/TLS/revocation hardening, hardened PowerShell key scripts, ~46x faster Vulkan (`DEVICE_LOCAL` + `HOST_CACHED` + GPU timestamps), ~8.6x faster CUDA FP32, exit crash (`0xC0000005`) fix, multi-group >64-thread CPU load sampling (`NtQuerySystemInformationEx`), Windows AMX XFD opt-in, Win64 SEH unwind info in `k_3dnow.asm`, calibrated Extensions Lab benchmarks (`#pragma loop(no_vector)`), WASAPI NaN protection & auto-reconnect, `CSCoaster`/`CSTunnel`/Glass/Badges fixes, and `vswhere` + atomic CI releases.
- [x] **App logo and icon** (`src/logo.cpp`, `resources/app.ico`, `--rendericon=DIR`).
- [x] **Signed releases** (ECDSA P-256 via Windows CNG, maintainer key `7a2a44041b25ded2`, DPAPI + offline AES-256-GCM backup/restore).
- [x] **Cold first launch, D3D12 pipeline & CUDA cubin caching, >64-thread topology & CPU card.**
- [x] **Low-precision formats, FP32 down to FP4** + tensor-core Low-Precision Lab (TF32 through MXFP4/NVFP4, verified on RTX 5090).
- [x] **Hover explanations everywhere**, CPU card SMT split, GPU die view, parallel cached shader compilation, and `--modeflip`.
