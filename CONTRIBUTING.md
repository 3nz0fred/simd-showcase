# Contributing to SIMD Showcase

Thanks for your interest in contributing! Bug reports, hardware test results (especially on Intel hybrid P/E-core CPUs, AVX-512/AVX10/AMX parts, >64-thread machines, and AMD HIP GPUs), performance improvements, and clean pull requests are all welcome.

## Getting Started

1. **Prerequisites:** Windows 10/11 x64 and Visual Studio 2022 or 2026 (or Build Tools) with the C++ x64 desktop toolchain, CMake, and Ninja. No GPU SDKs are required — Vulkan, OpenCL, CUDA, and HIP are dynamically loaded at runtime.
2. **Clone with submodules** (Dear ImGui is a git submodule in `third_party/imgui`):
   ```powershell
   git clone --recurse-submodules https://github.com/3nz0fred/simd-showcase
   cd simd-showcase
   ```
3. **Build:**
   ```powershell
   .\build.cmd
   ```
   `build.cmd` locates Visual Studio automatically via `vswhere.exe` and produces `build\simd_showcase.exe`.

## Verification & Self-Tests

Before opening a pull request, run the built-in verification suites and make sure every command exits with code `0`:

```powershell
# CPU kernels, all available GPU backends, Tensor Lab, startup jobs, and Extensions Lab
$p = Start-Process build\simd_showcase.exe -ArgumentList '--selftest' -Wait -PassThru -NoNewWindow
Get-Content build\selftest.txt
$p.ExitCode

# Offline updater security tests (v1/v2 signatures, P-256 binding, JSON & ZIP validation)
$p = Start-Process build\simd_showcase.exe -ArgumentList '--updatetest','--offline' -Wait -PassThru -NoNewWindow
Get-Content build\updatetest.txt
$p.ExitCode

# WASAPI audio capture smoke test
$p = Start-Process build\simd_showcase.exe -ArgumentList '--audiotest' -Wait -PassThru -NoNewWindow
Get-Content build\audio_test.txt
$p.ExitCode
```

Other helpful developer switches:
- `--selftest --backend=Vulkan` (or `D3D9`, `D3D10`, `D3D12`, `OpenGL`, `OpenCL`, `CUDA`, `HIP`) to iterate on one GPU backend.
- `--modeflip` to stress-test rapid mode/scene/window-size transitions (`modeflip.txt`).
- `sde64 -dmr -- .\build\simd_showcase.exe --selftest` to emulate AVX-512 / AVX10.1 / AVX10.2 / AMX via Intel SDE.
- `SIMD_FAKE_TOPOLOGY=96x2,groups=3` to test multi-processor-group CPU card layouts on any PC.

## Key Engineering Conventions

- **Per-ISA kernel isolation (`src/kernels/`):** Each SIMD Mandelbrot tier lives in its own translation unit with its own `/arch:` flag in `CMakeLists.txt` and must **not** include STL headers (avoiding cross-ISA ODR leaks). Include `kernel_template.inl` inside an anonymous namespace, and end AVX/AVX-512/AVX10 functions with `_mm256_zeroupper()`.
- **MASM x64 ABI (`src/kernels/*.asm`):** Any non-leaf routine that touches `RSP` or non-volatile registers (`XMM6`–`XMM15`, `RBX`, etc.) must use `PROC FRAME` with proper `.allocstack` / `.savexmm128` / `.endprolog` unwind directives. Put read-only constants in `.const`.
- **Zero-SDK GPU backends:** Keep GPU APIs dynamically loaded (`LoadLibraryW` / `GetProcAddress`) with graceful fallback when a driver is absent, and never `FreeLibrary` GPU driver DLLs (`vulkan-1.dll`, `nvcuda.dll`, `OpenCL.dll`, `amdhip64*.dll`) during teardown.
- **Keep `CHANGELOG.md` updated:** Note user-visible changes under `## [Unreleased]`.

## Pull Requests

- Keep PRs focused on a single bug fix, optimization, or feature.
- Include your `--selftest` output (or relevant subsystem test output) in the PR description.
- See [ROADMAP.md](ROADMAP.md) for open ideas and untested hardware areas.
