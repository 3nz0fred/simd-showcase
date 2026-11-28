# SIMD Showcase

A live Mandelbrot renderer that runs the same workload on every x86 SIMD generation, from MMX (1997) to AVX10.2, plus a D3D11 GPU path. You can switch modes on and off as it runs, scale the thread count, and watch each mode's badge animate in as it engages.

## Build and run

```powershell
.\build.cmd
.\build\simd_showcase.exe
```

You need the Visual Studio 2026 Build Tools (MSVC, plus the CMake and Ninja that ship with it). Dear ImGui is a git submodule in `third_party/imgui`, pinned to v1.92.9b, so clone with:

```powershell
git clone --recurse-submodules https://github.com/3nz0fred/simd-showcase
```

## Modes

| Mode | Width | Notes |
|---|---|---|
| Scalar | 1 x FP64 | Baseline |
| MMX | 4 x INT16 | Hand-written MASM, Q3.12 fixed point (`PMADDWD` tricks); goes blocky when you zoom |
| 3DNow! | 2 x FP32 | Badge and detection only. No x64 CPU since the Phenom II supports it |
| SSE | 4 x FP32 | Counters kept in float lanes (SSE1 has no integer SIMD) |
| SSE2 | 2 x FP64 | |
| AVX | 4 x FP64 | No FMA, no 256-bit integer ops |
| AVX2 + FMA3 | 4 x FP64 | |
| AVX-512 | 8 x FP64 | Opmask escape test, masked adds, `VPMOVQW` |
| AVX10.1 | 8 x FP64 | Same instructions as AVX-512, enumerated through CPUID leaf 0x24 |
| AVX10.2 | 8 x FP64 | Uses the AVX10.2-only `VCVTTPD2QQS` saturating convert |
| GPU FP32 / FP64 | per pixel | D3D11 compute shader |

Each tier is compiled in its own translation unit with its own `/arch` flag (see `CMakeLists.txt`), and the app dispatches to it at runtime from CPUID and XGETBV.

What runs on your machines:
- **Threadripper 3960X (Zen 2) and Zen 3:** up to AVX2.
- **i9-14900HX:** up to AVX2. It also has AVX-VNNI, but no AVX-512.
- **Zen 5:** AVX-512 at full 512-bit width.
- **AVX10:** needs Granite Rapids (AVX10.1), or Diamond Rapids / Nova Lake (AVX10.2).

## Controls

| Key | Action |
|---|---|
| `1`-`9`, `0` | Pick a mode |
| `A` | Auto mode: best enabled mode |
| `Space` | Toggle auto zoom |
| `T` | Tile heatmap: which thread rendered which tile |
| `B` | Benchmark panel |

The mouse wheel zooms and dragging pans.

The **checkboxes** are the on/off switches for each accelerator. Auto mode falls back to the best mode that is still enabled. **ILP interleave** runs 1, 2 or 4 independent vector chains per loop, which shows the difference between being latency-bound and throughput-bound. **Affinity** compares letting the OS schedule threads against pinning one thread per core first, or packing SMT siblings together.

## Cross-machine comparison

1. Run the **Benchmark** on each machine (a fixed 1280x720 scene, so results are comparable).
2. Click **Export CSV**. The results land in `build\results\<cpu>.csv`.
3. Copy all the CSVs into one `results` folder.
4. Click **Compare machines** to see them side by side.

## Testing modes your CPU lacks

`simd_showcase.exe --selftest` checks every supported kernel against the scalar reference and writes `selftest.txt` next to the exe. To exercise AVX-512 or AVX10 on hardware that lacks them, run the self-test under Intel's Software Development Emulator:

```powershell
sde64 -<cpu> -- .\build\simd_showcase.exe --selftest
```

Replace `-<cpu>` with the flag for a CPU that has the feature (see `sde64 -help`). The emulator's timings are meaningless, but correctness is checked.

## Capture switches (for screenshots)

`--tier=AVX2|MMX|...|GPU32|GPU64  --tiles  --gallery  --bench  --nowall  --capture=out.png --at=<seconds>`

The badges are original procedural artwork in era-inspired styles. No vendor logos are reproduced.
