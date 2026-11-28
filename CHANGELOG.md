# Changelog

All notable changes to SIMD Showcase are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

To release: bump `VERSION` in `CMakeLists.txt`, add a section below, commit, then
push a `vX.Y.Z` tag. CI checks that the tag matches the version, builds and
self-tests the exe, and publishes the release with this section as its notes.

## [Unreleased]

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

[Unreleased]: https://github.com/3nz0fred/simd-showcase/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/3nz0fred/simd-showcase/releases/tag/v0.6.0
[0.5.0]: https://github.com/3nz0fred/simd-showcase/releases/tag/v0.5.0
[0.4.0]: https://github.com/3nz0fred/simd-showcase/releases/tag/v0.4.0
[0.3.0]: https://github.com/3nz0fred/simd-showcase/releases/tag/v0.3.0
[0.2.0]: https://github.com/3nz0fred/simd-showcase/commit/7b7caf7
[0.1.0]: https://github.com/3nz0fred/simd-showcase/commit/1e2d65e
