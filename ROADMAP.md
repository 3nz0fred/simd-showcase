# Roadmap

A floating list of ideas for upcoming versions. Nothing here is committed to a
release until it moves into [CHANGELOG.md](CHANGELOG.md). Add ideas freely; tick
them off or move them to "Done" when they ship.

## Next version (0.10.0) - architecture, DX & deeper hardware coverage

### Architecture & maintainability
- [ ] Decompose `App` into focused subsystems (`FractalEngine`, `BenchmarkSuite`, `HardwareMonitor`, `SettingsStore`, `CliOptions`, and stateless UI views).
- [ ] Adopt `Microsoft::WRL::ComPtr` across D3D9/10/11/12, DXGI, WIC, and WASAPI code; extract a shared `CudaDriver` loader and `ComputeBackend` base helper.
- [ ] Move user-writable state (`simd_showcase_v2.ini`, `results/`, logs) to `%LOCALAPPDATA%\SimdShowcase\` by default, with a `--portable` flag for USB/folder installs.
- [ ] Separate Dear ImGui into its own CMake static library target so `/W4` (working toward `/W4 /WX`) and Release PDBs (`/Zi` + `/DEBUG /OPT:REF /OPT:ICF`) can be enabled cleanly on project sources.

### Testing, hardware validation & GPU polish
- [ ] Expand `--selftest` to cover D3D11 (`GpuFractal`), `ThreadPool`, `ShaderCache`, and a fixed-point Q3.12 MMX reference check; add an optional Intel SDE CI matrix job for AVX-512 / AVX10.1 / AVX10.2 / AMX.
- [ ] Unify GPU adapter selection across all 9 GPU APIs via a shared DXGI LUID/Vendor/Device target (including `NvOptimusEnablement` / `AmdPowerXpressRequestHighPerformance`).
- [ ] Double-buffer `GpuFractal` (`tex_[2]`) and replace its 256-way `groupshared InterlockedAdd` with a shared-memory tree reduction.
- [ ] Test P/E-core styling and SMT-off hatching on a hybrid Intel CPU, and test the HIP shader cache on an AMD GPU.
- [ ] Add live `WM_DPICHANGED` handling for multi-monitor mixed-DPI setups.

### Bug watch: turquoise screen
- [x] Found two causes: `GpuFractal::Resize()` immediately cleared `--modeflip`'s `0xFFC8C800` turquoise poison to black (now fixed), and switching from deep FP64 zoom to a lower-precision tier collapses all pixels to one iteration count in `Palette()`'s turquoise band.
- [ ] Extend `--modeflip` to test switches across deep zoom levels (`span = 1e-5, 1e-9`) and show an on-screen precision-floor banner when the active tier is past its zoom limit.

## 1.0.0 ideas

- [ ] **D3D12 Shader Model 6.x (DXC) path:** native FP64 without FXC's optimiser bug, wave intrinsics, and native `float16_t` compute across AMD/Intel/NVIDIA GPUs.
- [ ] **Non-NVIDIA tensor cores:** Vulkan Cooperative Matrix (`VK_KHR_cooperative_matrix`) / HIP WMMA in the Low-Precision Lab for AMD RDNA 3/4 and Intel Arc XMX.
- [ ] **Modern x86 extensions:** AVX-VNNI-INT8/INT16, SHA-512 / SM3 / SM4, native AVX10.2 lab benchmarks, and a true dual-chain `ADCX`/`ADOX` MASM kernel for `BigMulAdx`.
- [ ] **Accessibility & UX:** high-contrast Glass mode (WCAG AA), full keyboard navigation on custom Glass widgets, and JSON benchmark profiles with thread/ILP scaling charts.
- [ ] **Perturbation / arbitrary-precision deep zoom tier:** showcase life past FP64's `~1e-15` wall.

## Done
_Moved here when shipped (see the changelog for details)._

- [x] **v0.9.1 security, stability & performance hardening:** v2 canonical manifest release signatures (anti-rollback), in-process ZIP pre-validation, WinHTTP/TLS/revocation hardening, hardened PowerShell key scripts, ~46x faster Vulkan (`DEVICE_LOCAL` + `HOST_CACHED` + GPU timestamps), ~8.6x faster CUDA FP32, exit crash (`0xC0000005`) fix, multi-group >64-thread CPU load sampling (`NtQuerySystemInformationEx`), Windows AMX XFD opt-in, Win64 SEH unwind info in `k_3dnow.asm`, calibrated Extensions Lab benchmarks (`#pragma loop(no_vector)`), WASAPI NaN protection & auto-reconnect, `CSCoaster`/`CSTunnel`/Glass/Badges fixes, and `vswhere` + atomic CI releases.
- [x] **App logo and icon** (`src/logo.cpp`, `resources/app.ico`, `--rendericon=DIR`).
- [x] **Signed releases** (ECDSA P-256 via Windows CNG, maintainer key `7a2a44041b25ded2`, DPAPI + offline AES-256-GCM backup/restore).
- [x] **Cold first launch, D3D12 pipeline & CUDA cubin caching, >64-thread topology & CPU card.**
- [x] **Low-precision formats, FP32 down to FP4** + tensor-core Low-Precision Lab (TF32 through MXFP4/NVFP4, verified on RTX 5090).
- [x] **Hover explanations everywhere**, CPU card SMT split, GPU die view, parallel cached shader compilation, and `--modeflip`.
