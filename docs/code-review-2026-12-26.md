# SIMD Showcase code review

Reviewed local main at `08e4ad1` on 26 December 2026. [Delivery order](../ROADMAP.md#review-priorities-for-0110)

**Recommendation** — Fix benchmark comparability and Vulkan timestamp handling before publishing 0.11.0 scores. Preserve existing profiles before changing the export format. The deep-zoom kernel works at a precision the application cannot currently request.

This was a targeted source review of rendering, benchmark scheduling and reporting, settings, startup, cache behaviour and test coverage. I checked the existing RTX 5090 self-test log against the reviewed code. No new GPU runs, fault injection, cross-vendor tests or exhaustive kernel audit were performed. The checks below are proposed regression tests. P1 means release priority and P2 means a narrower issue to fix or disclose.

## P1 — Measurement correctness and compatibility

### R1. A scaling sweep competes with the scene it measures

[Benchmark UI](../src/app_ui.cpp#L468) · [Sweep launch](../src/app_ui.cpp#L850) · [Worker pool](../src/bench_profile.cpp#L842) · [Measurement state](../src/app.h#L339) · [Frame scheduling](../src/app.cpp#L670)

The scaling runner owns a separate thread pool. Its running state disables the benchmark button but is absent from the application's measurement state and fractal job guard. A live CPU fractal can keep consuming the same cores during the sweep. Demo and visualizer updates also depend on that incomplete state. Changing the background can therefore change the scaling curve.

**Fix and check.** Schedule sweeps through the same coordinator as benchmarks and labs. Drain the current frame, hold the picture and resume after completion or cancellation. Run a sweep over an unpaused CPU fractal and a demo. Assert that neither submits new work during sampling and both resume correctly.

### R2. Scaling-only profiles enter the full benchmark table

[Comparison logic](../src/app_ui.cpp#L917) · [Scaling workload](../src/bench_profile.cpp#L23) · [Full workload](../src/app.h#L30)

When a profile has no mode results, the importer inserts its best scaling point into the same table as full benchmark scores. The sweep uses 640 × 360 at 500 iterations. The full benchmark uses 1280 × 720 at 1,024 iterations. Both report billions of iterations per second, but the amount of work, cache behaviour and iteration distribution differ.

**Fix and check.** Keep scaling-only data in the scaling chart. Record workload parameters in future exports and compare compatible runs. Load one scaling-only JSON and one full profile. Only the full run should populate the mode table.

### R3. Both Vulkan paths issue timestamp commands on queues that may lack support

[Fractal queue](../src/gpu_vulkan.cpp#L847) · [Fractal dispatch](../src/gpu_vulkan.cpp#L687) · [Lab queue](../src/demos/vkcompute.cpp#L1127) · [Lab dispatch](../src/demos/vkcompute.cpp#L1283)

Both paths accept a compute queue with zero timestamp bits. They check the bit count when reading results, after recording unconditional timestamp writes. Vulkan requires a nonzero bit count for those writes. [Khronos valid usage, VUID 00829](https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdWriteTimestamp.html)

The fallback also passes host elapsed time through the GPU time field. Compute Lab labels it as kernel time even though it includes submission, waiting and readback. See [fallback](../src/demos/vkcompute.cpp#L1319) and [label](../src/demos/vkcompute.cpp#L1734).

**Fix and check.** Prefer a timestamp-capable queue on the selected adapter. Guard query setup and recording as well as readback. Label host timing separately and exclude it from GPU-only rankings. Exercise a zero-bit queue using a test double and verify zero timestamp writes in both paths. Run validation on supported hardware.

## P2 — Data preservation, feature limits and recovery

### R4. Repeated exports replace earlier results and imports merge different machines

[JSON export](../src/app_ui.cpp#L975) · [File write](../src/bench_profile.cpp#L627) · [CSV export](../src/app.cpp#L1112) · [Profile grouping](../src/app_ui.cpp#L919)

CSV and JSON use the CPU brand as the filename. A second export replaces the first without a prompt. Even if users rename the files, the comparison table merges all machines with that CPU and keeps each tier's maximum. Two different GPUs can appear as one machine. The scaling selector also uses the CPU brand as its sole label and widget ID.

**Fix and check.** Give runs unique filenames and stable IDs, retain the existing import format and display CPU, GPU and run date. Save twice on the same CPU, then load two same-CPU profiles with different GPUs. Both files and both selectable results must survive.

### R5. Perturb 256 precision stops at the application boundary

[View parsing](../src/fractal_ui.cpp#L304) · [Zoom and pan](../src/app.cpp#L1229) · [Centre resolution](../src/perturb.cpp#L617) · [Kernel test](../src/selftest.cpp#L598)

The self-test passes exact decimal coordinates directly to the kernel at a span of `1e-18`. It recorded 148 distinct counts. The app stores the centre as doubles, clamps manual and command-line spans to `1e-15` and resets automatic zoom below `2e-13`. The exact-centre hook has no application caller. At the test location even a one-pixel pan can round away. The kernel test does not verify the advertised interactive experience.

**Fix and check.** Carry an exact centre through parsing, navigation, job identity and rendering for Perturb. Keep limits appropriate to other modes. Replay the self-test coordinates through the application at `1e-18` and verify the requested span, a one-pixel pan and a return to the original view. Until then, describe the limit in the UI and README.

### R6. CUDA cache re-enabling depends on launch state

[Cache initialization and load](../src/cuda_cache.h#L52) · [CUDA initialization](../src/gpu_cuda.cpp#L884) · [Later variant load](../src/gpu_cuda.cpp#L732)

CUDA captures the master switch in its capability flag at startup. Starting with the saved master off permanently skips the cache branch for that helper instance, even after the user enables caching. New variants skip lookup, storage and bypass accounting. This is separate from the intentional session-wide `--nocache` override.

**Fix and check.** Keep driver capability independent of user preferences and consult live policy on each lookup. Launch with the saved master off, enable it and compile an unused CUDA variant. Verify a lookup and subsequent reuse after restart. Repeat with `--nocache` and verify no disk writes.

### R7. One slow Vulkan frame disables the Lab backend for the session

[Fence wait](../src/demos/vkcompute.cpp#L1301) · [Fallback](../src/demos/vkcompute.cpp#L1615)

A two-second fence timeout and a hard failure take the same path. The UI waits synchronously, then disables Vulkan and selects D3D11. A delayed completion cannot restore Vulkan in that instance. This is a conditional recovery risk, not a failure observed on the RTX 5090.

**Fix and check.** Keep D3D11 fallback. Track outstanding work, distinguish timeout from device loss and allow safe retry after completion. Simulate a timeout followed by success, then a device loss. Confirm no in-flight resource reuse and a clear status for each case.

## Existing verification and remaining coverage

The previous Phase 7 run passed the built-in self-test, including Vulkan FP16 odd-width output and a cache hit. Those checks do not cover interactive navigation, timing provenance, profile comparisons or live CUDA cache re-enabling. [Windows CI](../.github/workflows/windows-build.yml#L64) already runs the self-test and offline updater test. Add deterministic profile, scheduling and capability tests there. Keep real driver validation in the hardware test matrix on the roadmap.
