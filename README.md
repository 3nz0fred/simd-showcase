<p align="center"><img src="resources/logo-256.png" width="128" alt="SIMD Showcase logo"></p>

<h1 align="center">SIMD Showcase</h1>

<p align="center">
  <a href="https://github.com/3nz0fred/simd-showcase/releases/latest"><img src="https://img.shields.io/github/v/release/3nz0fred/simd-showcase?style=flat-square&color=0A84FF" alt="Latest Release"></a>
  <a href="https://github.com/3nz0fred/simd-showcase/actions/workflows/windows-build.yml"><img src="https://img.shields.io/github/actions/workflow/status/3nz0fred/simd-showcase/windows-build.yml?branch=main&style=flat-square&label=Windows%20build" alt="Windows Build"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/3nz0fred/simd-showcase?style=flat-square" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/platform-Windows%20x64-blue?style=flat-square" alt="Windows x64">
  <img src="https://img.shields.io/badge/C%2B%2B-20%20%2B%20MASM-purple?style=flat-square" alt="C++20 + MASM">
</p>

<p align="center">
  <a href="https://github.com/3nz0fred/simd-showcase/releases/latest">Download</a> ·
  <a href="CHANGELOG.md">Changelog</a> ·
  <a href="ROADMAP.md">Roadmap</a> ·
  <a href="SECURITY.md">Security</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

**SIMD Showcase is a free, open-source Windows app that shows what your CPU and GPU can do.** It draws live fractals on every x86 SIMD generation from MMX (1997) to AVX-512 and AVX10.2 (plus Windows on ARM64 NEON), and on nine GPU APIs including Direct3D 12, Vulkan, OpenGL, OpenCL and CUDA, so you can compare them side by side. It also has 17 interactive demos (including DXR 1.1 ReSTIR GI and Direct3D 12.2 SM 6.8 Work Graphs), 26 audio-reactive music visualizers (6 original, 10 classic, 10 modern), an interactive **Silicon Architecture Explorer** (CPU dies, caches, SMBIOS RAM, PCIe fabric, NVMe/SATA/HDD storage & multi-GPU dGPU/iGPU dies), a CPU and GPU benchmark, and labs for unusual instructions and 4-bit tensor-core maths.

<p align="center"><img src="docs/images/fractal.jpg" width="100%" alt="SIMD Showcase drawing Seahorse Valley in the Mandelbrot set, with the mode panel on the left and live throughput at the bottom right"></p>

| | |
|:---:|:---:|
| <img src="docs/images/galaxy.jpg" alt="Galaxy Collider demo: two spiral galaxies pulling long tidal tails out of each other"><br>**Galaxy Collider**: N-body gravity | <img src="docs/images/ocean.jpg" alt="Ocean demo: FFT ocean waves at dusk with sun glitter"><br>**Ocean**: FFT waves |
| <img src="docs/images/pathtracer.jpg" alt="Path Tracer demo: glass, chrome and coloured spheres lit by neon softboxes"><br>**Path Tracer**: glass, metal, fractals | <img src="docs/images/windtunnel.jpg" alt="Wind Tunnel demo: dye streaklines flowing past an obstacle and shedding vortices"><br>**Wind Tunnel**: draw your own shapes |
| <img src="docs/images/living.jpg" alt="Living Patterns demo: slime-mould agents forming glowing networks"><br>**Living Patterns**: slime mould, reaction-diffusion | <img src="docs/images/neural.jpg" alt="Neural Paint demo: a neural network learning a fractal image beside the target"><br>**Neural Paint**: a network learns a picture |
| <img src="docs/images/life.jpg" alt="Bit-packed Life demo: Conway's Game of Life at one bit per cell"><br>**Bit-packed Life**: up to 134 million cells | <img src="docs/images/visualizer.jpg" alt="Rollercoaster visualizer scene: a neon coaster through a synthwave night"><br>**Visualizer**: reacts to your music |
| <img src="docs/images/blackhole.jpg" alt="Black Hole demo: a glowing accretion disc bent around a spinning black hole"><br>**Black Hole**: bent light | <img src="docs/images/cloth.jpg" alt="Cloth and Soft Body demo: lilac cloth draped over a sphere"><br>**Cloth & Soft Body**: drape, pull and tear |
| <img src="docs/images/rigidbody.jpg" alt="Rigid-Body Lab demo: a wrecking ball and collapsing brick towers"><br>**Rigid-Body Lab**: thousands of bricks | <img src="docs/images/mpm.jpg" alt="Material Lab demo: water, snow, sand and jelly mixing in a tank"><br>**Material Lab**: water, snow, sand and jelly |
| <img src="docs/images/fdtd.jpg" alt="EM Wave Lab demo: light waves focused by a convex lens"><br>**EM Wave Lab**: light through lenses | <img src="docs/images/lbm3d.jpg" alt="3D Airflow demo: coloured smoke flowing around a sphere"><br>**3D Airflow**: smoke in a wind tunnel |
| <img src="docs/images/surrogate.jpg" alt="Neural Physics demo: a wave simulation beside a neural network predicting it"><br>**Neural Physics**: a network predicts waves | <img src="docs/images/vkcompute.jpg" alt="Vulkan Compute Lab demo: a glowing 3D fractal box"><br>**Vulkan Compute Lab**: Vulkan against Direct3D 11 |
| <img src="docs/images/dxr.jpg" alt="DXR RayQuery Lab: split-screen 1-spp path tracing vs ReSTIR GI on hardware RT Cores"><br>**DXR RayQuery Lab**: RT Cores & ReSTIR GI | <img src="docs/images/workgraph.jpg" alt="Work Graphs Lab: SM 6.8 GPU-driven 3-node fracture cascade"><br>**Work Graphs Lab**: SM 6.8 GPU amplification |
| <img src="docs/images/vis_classic.jpg" alt="Classic Visualizer: Rack 64-Band LED studio spectrum analyzer with peak-hold caps"><br>**Classic Visualizers (10)**: Lissajous, MilkDrop, Rack LED | <img src="docs/images/vis_modern.jpg" alt="Modern Visualizer: Synthwave Cyber Horizon audio-reactive wireframe canyon"><br>**Modern Visualizers (10)**: Ferrofluid, Fluid Ink, Synthwave |
| <img src="docs/images/silicon.jpg" alt="Silicon Architecture Explorer: interactive CPU die, caches, SMBIOS RAM, PCIe, Storage/NVMe and GPU/iGPU inspector"><br>**Silicon Explorer**: CPU dies, RAM, PCIe, NVMe & GPUs | <img src="docs/images/benchmark.jpg" alt="SIMD Showcase benchmark ranking CPU SIMD tiers and GPU APIs side by side"><br>**Benchmark Suite**: CPU SIMD & GPU API ranking |

*Screenshots show the current `main` build (Nightly). The latest stable release may look different; [CHANGELOG.md](CHANGELOG.md) lists what is still unreleased.*

**Contents:** [Download](#download) · [Demos](#demos) · [Modes](#modes) · [Fractal options](#fractal-options) · [Visualizer](#visualizer) · [Extensions Lab](#extensions-lab) · [Low-Precision Lab](#low-precision-lab) · [Controls](#controls) · [Build](#build-and-run) · [Command line](#command-line-switches)

## Download

Prebuilt Windows x64 builds are on the [Releases](https://github.com/3nz0fred/simd-showcase/releases) page. Every release has three downloads:

| File | Use it when |
|---|---|
| `simd-showcase-<ver>-setup.exe` | **Recommended.** Installer: per-user (no admin rights), Start-menu entry, optional desktop shortcut, in-app updates. |
| `simd-showcase-<ver>-portable.exe` | A single exe for USB sticks or a folder you control. No install, no registry, nothing outside its own folder. |
| `simd-showcase-<ver>-win64.zip` | The exe plus README, changelog and licences, for unpacking by hand. The in-app updater downloads this one. |

- Versioned releases are listed there, and each version's changes are in [CHANGELOG.md](CHANGELOG.md).
- Ideas for upcoming versions live in [ROADMAP.md](ROADMAP.md).
- The `latest` pre-release is rebuilt on every push to `main`. Nightly files are named `simd-showcase-nightly-<commit>-setup.exe`, `simd-showcase-nightly-<commit>-portable.exe` and `simd-showcase-nightly-<commit>-win64.zip`.

**Where your data lives**

- *Installed / zip:* settings (window layout) in `%APPDATA%\SimdShowcase`, shader cache and updater files in `%LOCALAPPDATA%\SimdShowcase`, benchmark CSVs in `Documents\SimdShowcase\results`. Settings > About > Data has "Open" buttons.
- *Portable:* used automatically when the exe's file name contains "portable" (e.g. `simd-showcase-0.10.0-portable.exe`), or when a file named `portable` or `portable.txt` sits next to the exe. Everything, including results, goes into a `SimdShowcaseData` folder next to the exe; nothing touches `%APPDATA%`, `%LOCALAPPDATA%` or the registry. Delete the folder and the exe to remove it. The in-app updater replaces just the portable exe.

**Uninstall:** Settings > Apps > Installed apps > SIMD Showcase (or the Start-menu uninstaller). It asks whether to also delete your settings and cached data (default: keep). Saved benchmark results in `Documents\SimdShowcase` are never deleted.

**"Windows protected your PC" (SmartScreen):** the binaries are not Authenticode-signed (a code-signing certificate costs money), so Windows may warn on first run. Click *More info*, then *Run anyway*. You can verify a download instead: compare its SHA-256 with the digest GitHub shows on the release, and check the ECDSA `.sig` published next to each file with `.\scripts\Sign-Release.ps1 -Tag vX.Y.Z -VerifyOnly` (public key in `src/release_key.h`).

## Build and run

```powershell
.\build.cmd
.\build\simd_showcase.exe
```

You need Visual Studio 2022 or 2026 (or Build Tools with the C++ x64 toolchain, CMake and Ninja — `build.cmd` locates it automatically with `vswhere.exe`). Dear ImGui is a git submodule in `third_party/imgui`, pinned to v1.92.9b, so clone with:

```powershell
git clone --recurse-submodules https://github.com/3nz0fred/simd-showcase
```

## Demos

Press `D`, or pick **Demos** on the left rail. Each demo has its own presets, palettes, quality settings and live stats, and remembers what you chose.

| Demo | What it does |
|---|---|
| **Wind Tunnel** | Draw wings, cars and cities into a 2D airflow and watch dye, vortices and pressure respond, with drag and lift readouts |
| **Path Tracer** | Progressive GPU path tracing: glass with dispersion, metals, depth of field, a Mandelbulb and a Menger sponge. Click an object to change its material |
| **Living Patterns** | Millions of slime-mould agents or reaction-diffusion chemistry. Paint food and walls, or let music drive it |
| **Galaxy Collider** | Millions of stars under all-pairs gravity, including models of the Antennae and Mice galaxies, with an FP32 vs FP16 comparison |
| **Bit-packed Life** | Game of Life at one bit per cell on scalar, AVX2, AVX-512 and the GPU, up to 134 million cells |
| **Neural Paint** | A small neural network learns an image live, in FP32, FP16, BF16 or FP8, on the GPU or the CPU |
| **Ocean** | Tessendorf FFT waves with foam and a dawn-to-night sky |
| **Black Hole** | Curved-spacetime Kerr geodesic ray tracing with a Novikov-Thorne accretion disc, Doppler beaming and lensed starfield on scalar, AVX2, AVX-512 and the GPU |
| **Material Lab** | 2D Moving Least Squares Material Point Method (MLS-MPM) simulating water, snow, sand and elastic jelly together on scalar, AVX2, AVX-512 and D3D11 compute |
| **3D Airflow (LBM)** | 3D D3Q19 Lattice Boltzmann fluid & smoke simulation around spheres, wings, Ahmed bodies and porous lattices with volumetric raymarching and MLUPS readouts |
| **Rigid-Body Lab** | Thousands of colliding rigid blocks & spheres with breakable mortar bonds, spatial-hash broadphase and XPBD/SAT contact solving on scalar, AVX2, AVX-512 and D3D11 compute (with a pluggable backend slot for optional PhysX 5) |
| **Cloth & Soft Body** | 3D graph-colored XPBD cloth with wind drag/lift, 3D sphere collisions and live tearing on scalar, AVX2, AVX-512 and D3D11 compute |
| **EM Wave Lab (FDTD)** | 2D TMz Maxwell's equations Yee-grid optics & RF simulation (convex lens, double slit, photonic crystal, parabolic dish, waveguide splitter) with PML boundaries on scalar, AVX2, AVX-512 and D3D11 compute |
| **Neural Physics** | Live split-screen PDE vs online-trained Neural Surrogate MLP with selectable FP32/FP16/FP8/FP4 quantization, error heatmap and autoregressive rollout on scalar, AVX2, AVX-512 and D3D11 compute |
| **Vulkan Compute Lab** | Four procedural 3D scenes switching live between Vulkan SPIR-V and Direct3D 11 HLSL with GPU timings |
| **DXR RayQuery Lab** | Hardware-accelerated Direct3D 12.2 DXR 1.1 inline `RayQuery` path tracing (BLAS/TLAS RT Cores) vs an identical D3D11 software SAH BVH, with live **ReSTIR GI** (temporal + spatial reservoir resampling), split-screen comparison and animated area light |
| **Work Graphs Lab** | Direct3D 12.2 Shader Model 6.8 Work Graphs (`lib_6_8`) 3-node GPU-driven fracture & spark amplification (`NodeEmit` -> `NodeFracture` -> `NodeSpark`) across four presets, with live records/frame telemetry and D3D11 compute fallback |

The demos run on Direct3D 11 compute shaders. Ocean, Neural Paint, Galaxy Collider, Bit-packed Life, Living Patterns, Path Tracer, Wind Tunnel, DXR RayQuery Lab and Work Graphs Lab can also use Direct3D 12.2 (Shader Model 6.6 / 6.8, **Engine > Compute API**) and fall back to Direct3D 11 if it is unavailable.

## Modes

| Mode | Width | Notes |
|---|---|---|
| Scalar | 1 x FP64 | Baseline |
| MMX | 4 x INT16 | Hand-written MASM, Q3.12 fixed point (`PMADDWD` tricks); goes blocky when you zoom |
| 3DNow! | 2 x FP32 | Hand-written MASM (PFMUL/PFADD/PFCMPGT). Runs on K6-2 to Phenom II; the self-test checks its logic through a 1:1 SSE translation |
| SSE | 4 x FP32 | Counters kept in float lanes (SSE1 has no integer SIMD) |
| SSE2 | 2 x FP64 | |
| SSE3 | 1 complex per XMM | `ADDSUBPD` + `HADDPD` complex multiply, one `[re, im]` per register |
| SSE4.1 | 2 x FP64 | `BLENDVPD` freezes escaped lanes, `PTEST` checks them |
| AVX | 4 x FP64 | No FMA, no 256-bit integer ops |
| FMA4 | 4 x FP64 | AMD Bulldozer-family only, four-operand FMA |
| AVX2 + FMA3 | 4 x FP64 | |
| AVX-512/256 | 4 x FP64 | AVX-512VL: opmasks on YMM, avoiding the old 512-bit downclock |
| AVX-512 | 8 x FP64 | Opmask escape test, masked adds, `VPMOVQW` |
| AVX-512 FP16 | 32 x FP16 | Native half-precision vector maths (`VFMADD213PH`, Sapphire Rapids+), counts-only |
| AVX10.1 | 8 x FP64 | Same instructions as AVX-512, enumerated through CPUID leaf 0x24 |
| AVX10.2 | 8 x FP64 | Uses the AVX10.2-only `VCVTTPD2QQS` saturating convert |
| Perturb 256 | 256-bit ref + FP64 | Perturbation theory with 256-bit `BigReal` reference orbit and Zhuoran automatic rebasing — zooms interactively past FP64's `1e-15` wall down to `1e-65` |
| ARM64 NEON | 4 x FP32 / 2 x FP64 | Windows on ARM64 `<arm_neon.h>` fused multiply-add vector kernels (`Tier::NEON`) |
| D3D11 FP32 / FP64 | per pixel | Direct3D 11 compute shader |
| D3D9 PS3 / D3D10 PS4 | per pixel | Graphics-pipeline modes: no compute shaders in these APIs, so a pixel shader (`-O3` + IEEE strictness) on a full-screen quad |
| OpenGL FP32 / FP64 | per pixel | GLSL 4.3 compute shader, driver-compiled |
| OpenCL FP32 / FP64 | per pixel | OpenCL C kernel built by the vendor's driver at runtime (prefers discrete GPUs) |
| Vulkan FP16 / FP32 / FP64 | per pixel | Hand-assembled SPIR-V (`DEVICE_LOCAL` compute buffer + `HOST_CACHED` staging + GPU timestamps): no SDK, no shader compiler |
| HIP FP32 / FP64 | per pixel | AMD HIP + hipRTC when AMD's runtime is installed (prefers discrete GPUs; untested on NVIDIA) |
| D3D12 FP32 / FP64 | per pixel | Direct3D 12: root constants, root UAV, fences, timestamp queries, readback heap |
| CUDA FP32 / FP64 | per pixel | Hand-written PTX loaded through `nvcuda.dll` on a non-blocking stream and JIT-compiled by the driver, so no CUDA toolkit is needed |
| CUDA FP16 / BF16 | 2 px per instruction | Packed `half2` / `bf16x2` maths on the CUDA cores |
| CUDA FP8 / FP6 / FP4 | per pixel | Emulated: FP32 maths rounded through the GPU's own E4M3 / E3M2 / E2M1 converters after every operation, so you can watch the image fall apart |

Every GPU mode except D3D11 returns raw iteration counts, which the CPU thread pool then colours. Their timings are GPU kernel time only. Shaders compile on worker threads at start-up and are cached in `%LOCALAPPDATA%\SimdShowcase\shadercache`, so later launches are ready in about half a second. The FP64 shaders are compiled with FXC's optimiser off, because `--selftest` caught FXC miscompiling the double-precision loop.

## Fractal options

Every fractal mode shares the same options, on the **Main** and **Look** tabs:

- **Formulas:** Mandelbrot, Julia, Burning Ship, Tricorn, Multibrot 3 and Multibrot 4. MMX and 3DNow! draw Mandelbrot and Julia only; Perturb 256 draws Mandelbrot only.
- **Colour:** 11 palettes with offset, density, reverse and cycling, smooth colouring, histogram equalisation, interior colour and 2x2 supersampling. Smooth colouring is not available on MMX, 3DNow!, AVX-512 FP16, Vulkan FP16 or the low-precision CUDA modes (FP16 to FP4).
- **Presets:** eleven locations and looks, from Seahorse Valley to the Burning Ship's armada.

The benchmark always draws the same plain Mandelbrot scene, so results stay comparable.

## Visualizer

Press `V`, or pick **Visual** on the left rail, for **26 audio-reactive GPU compute visualizers** grouped into three filterable categories (**All**, **Original**, **Classic**, **Modern**):

- **Original (6):** Julia Dance, Mandelbulb, Nebulabrot, Fractal Flame, Liquid Tunnel, Rollercoaster.
- **Classic (10):** Phosphor XY Lissajous, MilkDrop Warp Deck, Geiss Liquid Fire, G-Force FlowField, Alchemy Ribbon Prism, Magnetosphere, Rack 64-Band LED, Amiga Copper & Sine, Spectrogram Waterfall, Psykedelia Mandala.
- **Modern (10):** Audio Ferrofluid Core, Chladni Cymatics Plate, Navier-Stokes Neon Ink, Curl-Noise Galaxy Swarm, Volumetric Aurora, Synthwave Cyber Horizon, Reaction-Diffusion Coral, Liquid-Glass Metaballs, Bioluminescent Jellyfish, Crystal Audio Cathedral.

They react to whatever your PC is playing, captured live with WASAPI loopback (automatically following default-device switches and recovering from device resets) and analysed into 64 log-spaced FFT bands, gravity-decaying peak-hold markers, stereo time-domain waveforms (`waveL`/`waveR`), positive spectral flux, spectral centroid and beat onset (falling back to a musical synthetic groove when silent). Pick another output or a microphone from the audio dropdown, and use the reactivity sliders to weight bass, mids, treble or the beat.

The **Quality** slider runs up to 2.0 ("extreme"), with an adaptive TDR guard that scales back if a frame runs too long on slower GPUs. Press `N` for the next scene, or search all 26 scenes in the `Ctrl+K` command palette.

## Extensions Lab

A table of micro-benchmarks for the "little" extensions. Each one does the job its instruction was designed for, runs a plain C++ version of the same job, and checks that both give the same answer. The extensions covered are:
- **Bit manipulation:** POPCNT, LZCNT, BMI1, BMI2 (`PDEP`/`PEXT`), ADX + MULX, MOVBE.
- **AMD-only:** SSE4a, XOP.
- **Checksums and crypto:** SSE4.2 CRC-32C, PCLMULQDQ, AES-NI, SHA-256, SHA-512, SM3, SM4, VAES, VPCLMULQDQ, GFNI.
- **Number formats:** F16C, AVX512-BF16, AVX512-FP16.
- **Random numbers:** RDRAND, RDSEED.
- **Integer dot products:** AVX-VNNI, AVX-VNNI-INT8, AVX-VNNI-INT16, AVX512-VNNI.
- **Other AVX-512:** VPOPCNTDQ, BITALG, compress-store, conflict detection, IFMA52, VBMI.
- **AMX:** INT8 and BF16 tile matrix multiplies (Sapphire Rapids and later, with Windows XFD optional-XState opt-in).

The results bring out quirks of each chip. Zen 1/2 run `PDEP`/`PEXT` in microcode, about 50x slower than the portable C++ code, and Zen 4's compress-to-memory is notoriously slow. Press `L` to open the lab; `--selftest` runs every lab check too.

Each tier is compiled in its own translation unit with its own `/arch` flag (see `CMakeLists.txt`), and the app dispatches to it at runtime from CPUID and XGETBV.

What runs where:
- **Zen 2 / Zen 3 and most Intel desktop chips up to 14th gen:** up to AVX2 (14th gen adds AVX-VNNI, but no AVX-512).
- **Zen 4 / Zen 5:** AVX-512 (Zen 5 at full 512-bit width).
- **AVX10:** needs Granite Rapids (AVX10.1), or Diamond Rapids / Nova Lake (AVX10.2).

## Low-Precision Lab

Press `Q` for matrix-multiply benchmarks across every tensor-core format the GPU supports: CUDA TF32, FP16, BF16, FP8 (E4M3 / E5M2), FP6 (E3M2 / E2M3), FP4 (E2M1), block-scaled MXFP4 / NVFP4, plus cross-vendor Vulkan Cooperative Matrix (`VK_KHR_cooperative_matrix` FP16, BF16 and INT8 via hand-assembled SPIR-V). Each result is checked against a CPU reference, each format's bit layout is drawn, and a precision ladder shows how deep each CUDA fractal precision can zoom before it goes blocky. FP6 and FP4 need a Blackwell GPU; the PTX and SPIR-V are hand-written with zero SDK dependencies.

## Controls

| Key | Action |
|---|---|
| `1`-`9`, `0` | Pick a mode |
| `A` | Auto mode: best enabled mode |
| `Space` | Toggle auto zoom |
| `T` | Tile heatmap: which thread rendered which tile |
| `B` | Benchmark panel |
| `L` | Extensions Lab |
| `Q` | Low-Precision Lab |
| `V` | Visualizer on / off |
| `D` | Demos on / off |
| `N` | Next demo or visualizer scene |
| `R` | Reset the current demo |
| `P` / `Pause` | Pause the picture; panels, benchmark and labs keep working |
| `S` | Settings |
| `F11` | Toggle Borderless Fullscreen |
| `Alt+Enter` | Toggle Exclusive Fullscreen |
| `H` | Hide / show the whole interface |
| `Ctrl+K` | Command palette: fuzzy search across all modes, demos, visualizers, labs and settings |
| `Esc` | Close the open sheet |

The mouse wheel zooms and dragging pans. Right-click the Mandelbrot set to see that point's Julia set, and right-drag a Julia set to change its constant. Hover over any control for an explanation.

## Settings and updates

Open **Info > This machine** to see feature level 12_2, DXR, mesh shaders, variable rate shading, sampler feedback and Work Graphs support.

**Settings > Performance** saves the shader cache master switch, individual backend switches and optional HUD counter. The hit rate counts hits and misses only. Bypassed lookups are listed separately. Reset counters leaves the cached files in place.

**Settings** at the bottom of the left rail (or `S`) has display mode (**Windowed / Borderless / Exclusive**), **Windows scRGB FP16 HDR** controls (ON by default on HDR10 displays, auto-reacting to `Win+Alt+B`), **VSync sync intervals** (`Off`, `1x`, `1/2`, `1/3`, `1/4`), a **24 Hz – 1 kHz** frame-rate cap (12 presets + manual Hz input), process priority, the shader cache and a background self-test. Right on the main sidebar are an always-visible **Exit** button, **Reset Mode**, **Full Reset** (clears cache & settings and relaunches cleanly), and a **Viewport** resolution adjuster (with 32:9 Dual-4K G95NC, 16:9, 21:9, and Custom/Scale presets for high-DPI/8K displays). Pick **Silicon** on the left rail for the interactive **CPU Die & Topology**, **PCIe Fabric & Devices**, and **GPU Die & Architecture** explorer. **Info > This machine** reports D3D12.2 Ultimate capabilities and live display/HDR luminance; **Info > About** has the credits and a "Copy system info" button for bug reports.

The app can update itself from this repository's releases. It checks at start-up (you can turn that off), shows an **Update available** chip, then downloads the release zip, verifies its SHA-256, swaps the files in and restarts. The old files are kept as `.old` until the next launch. Choose **Stable** for tagged releases or **Nightly** for the latest build of `main`.

Stable releases are **signed** and verified end to end: each carries a `<zip>.sig` file (ECDSA P-256 over a canonical v2 manifest binding the release tag, asset filename and zip SHA-256, checked against the public key built into the app via Windows CNG; v1 signatures remain accepted for `0.9.0`). Before unpacking, an in-process ZIP validator inspects the archive headers to block path traversal, symlinks, reserved filenames, zip bombs and unexpected binaries. A bad or missing signature refuses the install; the Nightly channel (built by CI) is unsigned by design and carries an amber warning in Settings.

Each accelerator has its own on/off switch in the mode picker. Auto mode falls back to the best mode that is still enabled, and clicking **Run all modes** in the Benchmark panel benchmarks the enabled modes (`--bench` runs every supported CPU and GPU mode). **ILP interleave** runs 1, 2 or 4 independent vector chains per loop, which shows the difference between being latency-bound and throughput-bound. **Affinity** compares letting the OS schedule threads against pinning one thread per core first, or packing SMT siblings together.

## Releasing

1. Tag and push (`git tag vX.Y.Z; git push origin vX.Y.Z`), then wait for the release workflow to publish the three downloads (setup.exe, portable.exe, zip).
2. On your own machine run `.\scripts\Sign-Release.ps1 -Tag vX.Y.Z` (pass `-ZipPath <local.zip>` to sign a local build or `-ExpectedSha256 <hex>` to verify an independent digest; otherwise it displays the archive contents and asks for confirmation before signing). It signs every asset (zip, setup.exe, portable.exe), writing a v2 `<asset>.sig` for each and uploading them to the release (`-Asset zip` limits it to one; with `-ZipPath` the other two files must sit next to the zip). The self-updater only uses the zip and its `.sig`. `-VerifyOnly` re-checks a published release against `src/release_key.h` without touching the private key.

One-time setup (done for this repository; key id `7a2a44041b25ded2`):
- `.\scripts\New-ReleaseKey.ps1` creates the keypair. The private key is saved outside the repo (default `%USERPROFILE%\.simd-showcase\release-signing.key`), DPAPI-encrypted for your Windows user, and never printed or sent to CI. Paste the generated public-key snippet into `src/release_key.h`.
- **Make an offline backup:** `.\scripts\Backup-ReleaseKey.ps1` asks for a passphrase and writes `release-signing.key.backup`, encrypted with AES-256-GCM (PBKDF2-SHA256, 600,000 rounds). Keep it offline, with the passphrase stored separately. The DPAPI file alone won't decrypt after a Windows reinstall or on another PC.
- **Restore after a reinstall or on a new PC:** `.\scripts\Restore-ReleaseKey.ps1 -Backup <file>`. Add `-CheckOnly` to just test a backup.
- If the key is lost for good, existing installs can't verify releases signed with a new key, and users must update once by hand.
- **Key rotation:** add the new key to `kReleaseKeys` while keeping the old one.

## Cross-machine comparison

<p align="center"><img src="docs/images/benchmark.jpg" width="80%" alt="Benchmark sheet comparing scalar, MMX, SSE and AVX speed on one and 48 threads"></p>

1. Run the **Benchmark** on each machine (a fixed 1280x720 scene, so results are comparable) and optionally run **Thread & ILP Scaling** to chart multi-core efficiency and ILP `x1/x2/x4` speedups.
2. Click **Export CSV** or **Export JSON**. Each export gets a CPU, GPU and UTC timestamp in its filename, plus a suffix for repeated saves. Files go to `Documents\SimdShowcase\results` or `SimdShowcaseData\results` in portable mode.
3. Copy all the CSV/JSON files into that `results` folder on one machine.
4. Click **Compare machines** for CSV or **Import JSON** for profiles. Each run has its own column. Scaling-only profiles appear in the scaling chart.

Full benchmarks use 1280 × 720 with 1,024 iterations. Scaling sweeps use 640 × 360 with 500 iterations. JSON v2 records both workloads. Older v1 profiles and legacy CSVs are accepted with their original workload assumptions. Sweeps wait for startup and active rendering to finish, hold the scene during measurement and resume it afterwards. **Stop sweep** cancels a queued or running sweep.

If a Vulkan device cannot provide GPU timestamps, the display identifies host elapsed time. These samples are excluded from the fractal benchmark rankings.

## Testing modes your CPU lacks

`simd_showcase.exe --selftest` checks every supported kernel against the scalar reference and writes `selftest.txt` next to the exe. To exercise AVX-512 or AVX10 on hardware that lacks them, run the self-test under Intel's Software Development Emulator:

```powershell
sde64 -<cpu> -- .\build\simd_showcase.exe --selftest
```

Replace `-<cpu>` with the flag for a CPU that has the feature (see `sde64 -help`). The emulator's timings are meaningless, but correctness is checked.

## Command-line switches

| Switch | What it does |
|---|---|
| `--selftest` | Check every CPU and GPU kernel against reference images, write `selftest.txt` and exit (`--backend=NAME` tests one GPU API) |
| `--tensorlab` | Run the Low-Precision Lab headless, write `tensorlab.txt` and exit |
| `--audiotest` | Check audio capture and exit |
| `--updatetest` | Check both update channels and exit (`--offline` runs offline crypto/JSON/ZIP security unit tests; developer: `--download`, `--install`, `--pretend-version=X.Y.Z`; `--sigfile=F.sig --zipfile=F.zip [--tag=vX.Y.Z]` verifies a local signature) |
| `--tier=NAME` | Start in a mode, e.g. `AVX2`, `MMX`, `D3D11`, `CUDA` |
| `--vis=N` | Start in visualizer scene N (`0..25`: 0–5 Original, 6–15 Classic, 16–25 Modern) |
| `--demo=ID` | Start in a demo: `windtunnel`, `pathtracer`, `living`, `galaxy`, `life`, `neural`, `ocean`, `blackhole`, `mpm`, `lbm3d`, `rigidbody`, `cloth`, `fdtd`, `surrogate`, `vkcompute`, `dxr` or `workgraph`. `--demoarg=key=value` sets one of its options (repeat it for more) |
| `--formula=`, `--julia=re,im`, `--preset=`, `--palette=` | Fractal formula, Julia constant, preset and palette. Also `--offset=`, `--density=`, `--reverse`, `--cycle`, `--histogram`, `--smooth`, `--ss`, `--interior=`, `--view=`, `--iters=` |
| `--sweep` | Open Benchmark and run the CPU thread and ILP scaling sweep after startup |
| `--benchout=FILE` | Run the benchmark, write a CSV and exit |
| `--paused` | Start with the picture paused |
| `--uitab=quick\|main\|look\|engine`, `--sheet=NAME`, `--hideui` | Open a panel tab or a side sheet (`bench`, `ext`, `lowp`, `silicon`, `features`, `badges`, `machine`, `about`, `general`, `performance`, `updates`), or hide the interface |
| `--bench`, `--lab`, `--lowp`, `--gallery`, `--settings` | Open (and run) that panel; `--settingstab=0..3` picks a Settings tab |
| `--tiles`, `--nowall`, `--gpudie`, `--nosmt` | Tile heatmap on, feature wall off, GPU die view, SMT off |
| `--threads=N` | Set the worker thread count for CPU modes |
| `--nocache` | Bypass the shader disk cache for this launch and preserve saved cache preferences |
| `--tier=VULKAN-FP16` | Start in half precision on a Vulkan device with shaderFloat16 support |
| `--capture=out.png --at=SECONDS` | Save a screenshot after N seconds and exit (no update check; add `--checkupdates` to allow one) |
| `--picker`, `--pinwall`, `--statscard`, `--uiexpand`, `--rendericon=DIR` | Developer/screenshot switches: open the mode picker, pin the feature wall, open the Throughput card, expand "More" sections, or export logo PNGs and `.ico` |
| `--borderless`, `--fullscreen`, `--hdr` | Start in Borderless Fullscreen, Exclusive Fullscreen, or with scRGB FP16 HDR output armed |
| `--d3d12debug` | Enable the Direct3D 12 debug layer & `ID3D12InfoQueue` diagnostics (when Windows Graphics Tools are installed) |
| `--modeflip` | Stress test: flip modes, scenes and sizes quickly and log any bad frame to `modeflip.txt` |

The badges are original procedural artwork in era-inspired styles. No vendor logos are reproduced.

## Licence

SIMD Showcase is released under the [MIT licence](LICENSE). It bundles [Dear ImGui](https://github.com/ocornut/imgui) (MIT, Copyright (c) 2014-2026 Omar Cornut).

CPU, GPU and API names (Intel, AMD, NVIDIA, Microsoft, Khronos and their products) are trademarks of their owners and are used only to describe what the app runs on. The licence doesn't cover them.
