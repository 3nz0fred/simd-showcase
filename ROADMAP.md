# Roadmap

A floating list of ideas for upcoming versions. Nothing here is committed to a
release until it moves into [CHANGELOG.md](CHANGELOG.md). Add ideas freely; tick
them off or move them to "Done" when they ship.

## Next version (0.9.0) - open ideas and loose ends

### Shader compilation
- [ ] Show the splash during a *cold* first launch too. The D3D11, visualizer and glass-blur shaders still compile on the main thread before the first frame, so the window stays blank for about 3.5 s until they are cached. Compiling them off-thread (D3DCompile needs no device context) would fix it.
- [ ] Cache D3D12 pipeline state (ID3D12PipelineLibrary).
- [ ] Cache CUDA modules ourselves (cuLink to a cubin) instead of relying on the driver's JIT cache.

### Logo and app icon
- [ ] A super snazzy logo, used as the app icon. Today the exe has no icon, so Windows shows the generic one.
  - **Style:** in the spirit of the badges, e.g. a glossy chip or vector "lane" motif with a Mandelbrot silhouette, chrome and neon edges, and the glass UI's colours.
  - **Readability:** it must read clearly at 16x16 in the taskbar, Explorer and Alt-Tab as well as at 256x256.
  - **Formats:**
    - A multi-size `.ico` (16, 24, 32, 48, 64, 128 and 256 px) embedded through `version.rc`, so it shows on the exe, the window and the taskbar.
    - Set on the window class and the title bar.
    - A PNG/SVG master in the repo for the README header and the GitHub social preview.
  - **Bonus:** draw it procedurally with the same badge renderer (`badges.cpp`) so it can animate on the About tab and the start-up splash.

### Updater
- [ ] Sign releases with a key that never touches CI (e.g. minisign/Ed25519, or Authenticode) and have the updater check the signature against a public key built into the app. Today it verifies the zip against GitHub's published SHA-256, which catches corruption and tampering in transit but trusts whoever can publish releases on the repository.

### Bug watch: turquoise screen
- [ ] The *blank* frame on mode switches is fixed, but a solid **turquoise** frame was never reproduced. If it shows up again, note what you switched from and to, and run `--modeflip` to check the log in `modeflip.txt`.

### Hardware cards
- [ ] The CPU core layout only covers processor group 0, so CPUs with more than 64 threads are cut off on the card. The load sampler already reads every group.
- [ ] P/E-core styling and the SMT-off hatching are untested on a hybrid Intel CPU.

### Low-precision formats
- [ ] Test the HIP shader cache on an AMD GPU.

## Done
_Moved here when shipped (see the changelog for details)._

- [x] **Low-precision formats, FP32 down to FP4.** Real FP16/BF16 and emulated FP8/FP6/FP4 CUDA fractal tiers. The tensor-core Low-Precision Lab covers TF32, FP16, BF16, FP8 E4M3/E5M2, FP6 E3M2/E2M3, FP4 E2M1, MXFP4 and NVFP4, verified on an RTX 5090. It includes bit-layout graphics and a precision-limit ladder.
- [x] **Hover explanations everywhere**, with a setting to turn them off.
- [x] **CPU card SMT split**: hardware threads per core, live per-thread load, SMT-off and core-selector states, P/E styling.
- [x] **GPU die view** with a Fans | Die switch; fans stay the default and the choice is remembered.
- [x] **Parallel, cached shader compilation with a start-up splash.**
- [x] **Blank frame when switching modes**, with the `--modeflip` stress test.
- [x] **Block-scaled MXFP4/NVFP4 verified with varied per-block scales** (0.8.0); the check now proves the scale layout.
