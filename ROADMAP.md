# Roadmap

A floating list of ideas for upcoming versions. Nothing here is committed to a
release until it moves into [CHANGELOG.md](CHANGELOG.md). Add ideas freely; tick
them off or move them to "Done" when they ship.

## Next version (0.7.0) - ideas

### Shader compilation at startup
- [ ] Make start-up shader compilation fast and visible.
  - **Today:** every GPU path already compiles its shaders when the app starts. That covers the D3D9/10/11/12 HLSL, the visualizer and glass-blur shaders, the CUDA PTX JIT, OpenCL, GLSL, the Vulkan SPIR-V pipelines and HIP. But they run one after another on the main thread, nothing is cached between runs, and you can't see any of it happening.
  - **Ideas:**
    - Compile on worker threads in parallel.
    - Show a start-up splash listing each API and its compile status and time.
    - Cache the results to disk so later launches skip the work: D3D shader blobs, a Vulkan pipeline cache, GL program binaries, the CUDA module and OpenCL program binaries.
    - Let a mode start the moment its own shaders are ready.

### Hover explanations everywhere
- [ ] Hovering any control explains what it does and why it matters.
  - **Today:** only some controls have tooltips, such as the mode rows, ILP, SMT and quality.
  - **Ideas:**
    - Give every toggle, slider, segmented option, panel tile and stat card its own tooltip.
    - Allow a short delay, and a setting to turn tooltips off.

### Bug: blank or solid turquoise screen when switching modes
- [ ] Occasionally, switching modes shows a blank or solid turquoise frame.
  - **Suspects to check first:**
    - A GPU texture shown before its first dispatch has finished. The D3D11 mode displays its output texture straight away, so the first frame could be uninitialised memory.
    - The visualizer's ping-pong textures after a resize.
    - The frosted-glass blur sampling a texture that has just been released or recreated.
  - **Fix approach:**
    - Keep showing the previous image until the new mode delivers its first complete frame.
    - Clear new textures on creation.
    - Add a `--capture` repro that flips modes quickly.

### CPU card: show the SMT split
- [ ] Draw each core on the CPU card as its hardware threads, two halves for SMT/Hyper-Threading.
  - Light each half by that logical CPU's load.
  - Dim the second half when SMT is switched off in the core selector.
  - Mark P and E cores differently on hybrid CPUs.

### GPU card: a core display like the CPU's
- [ ] An alternative GPU card showing the chip's compute units laid out as a die, lit by activity, in the same style as the CPU card.
  - The unit counts are SMs on NVIDIA, CUs/WGPs on AMD, and Xe-cores on Intel.
  - They can come from the CUDA attributes or vendor tables.
- [ ] An option to switch between this "die view" and the current spinning-fans card, which stays the default look. Remember the choice between sessions.

### Low-precision number formats, FP32 down to the smallest NVIDIA supports
- [ ] New GPU precision modes stepping down from FP32: TF32, FP16, BF16, FP8 (E4M3 / E5M2), FP6 (E3M2 / E2M3) and FP4 (E2M1, plus the block-scaled NVFP4 / MXFP4 variants on Blackwell). The exact list to be confirmed against the RTX 5090 (sm_120) and the driver's PTX support.
  - **The catch:** the general-purpose CUDA cores only do arithmetic in FP64, FP32 and FP16/BF16. FP16 and BF16 come as packed pairs, two values per instruction. FP8, FP6 and FP4 exist only inside the **tensor cores** (matrix multiply) and in format conversions. So a Mandelbrot iteration can't natively run in FP8 or FP4.
  - **Fractal side:**
    - Real FP16 and BF16 Mandelbrot tiers, using hand-written PTX with packed half-precision maths, so two pixels per instruction.
    - FP8, FP6 and FP4 as clearly labelled *emulated* tiers: the maths runs in FP32 but is rounded to the narrow format after every operation, so you can watch the image fall apart, like the MMX fixed-point tier.
    - Precision-limit warnings for each format.
  - **Tensor-core side**, where these formats actually belong:
    - A "Low-Precision Lab" running matrix multiplies through PTX `mma` instructions in TF32, FP16, BF16, FP8, FP6 and FP4. Same approach as the CUDA tier: driver JIT, no toolkit.
    - Each format's TFLOPS reported, with results checked against a CPU reference within the format's expected error.
    - The format bit-layouts drawn as badges.
  - **CPU counterparts already exist:** AVX512-FP16, AVX512-BF16 and AMX in the Extensions Lab; F16C and BF16 conversions.
  - **Risks:**
    - The FP4/FP6 `mma` forms and block scaling are new in PTX. The driver must accept them, so check the PTX ISA version the 5090 driver supports first.
    - Results can only be verified on Blackwell hardware.

## Done
_Moved here when shipped (see the changelog for details)._
