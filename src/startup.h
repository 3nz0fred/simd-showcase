#pragma once
// Start-up shader compilation: every GPU backend is created on its own worker
// thread (so the HLSL / GLSL / SPIR-V / PTX / OpenCL compiles overlap), the UI
// treats an API as unsupported until its backend is ready, and a glass splash
// lists each API with its status and compile time until everything is done.
#include <windows.h>
#include <functional>
#include <memory>

#include "gpu_backend.h"
#include "tiers.h"

namespace Startup {

// Call first thing in WinMain (main thread). Spawns the worker threads.
void Begin(bool useCache);

// Backends that own a window (D3D9, OpenGL) must create it on a thread that outlives them, because Windows
// destroys a window with its creating thread. Begin() pre-creates those on the main thread; the backends
// call this instead of CreateWindowExW. Falls back to a plain CreateWindowExW when nothing was pre-created
// (e.g. --selftest, which creates its backends on the main thread).
HWND AcquireHiddenWindow(const wchar_t* cls, const wchar_t* title, DWORD style, int w, int h);

// Times work the main thread does itself (D3D11 fractal, visualizer, glass blur) so it shows up in the splash.
struct Phase {
    explicit Phase(const char* name);
    ~Phase();
    int index;
    int hits0, misses0;
};

// Runs `job` on its own worker thread as a splash entry (state Compiling until it returns). Used for the D3D11 fractal,
// visualizer and glass-blur shader compiles so the first frame is not held up by them. The job may create D3D11
// objects on the (free-threaded) device but must never touch the immediate context. Joined by Shutdown().
void Async(const char* name, std::function<bool()> job);   // job returns false if it failed (shown as "Failed")

// Main thread: records when the first frame was presented (reported by WriteTimings).
void MarkFirstFrame();

// Main thread, once per frame: moves every finished backend into `out` (indexed by GpuApi).
// Returns true when at least one new backend arrived.
bool Collect(std::unique_ptr<ComputeBackend> (&out)[kGpuApiCount]);

bool Done();                         // everything finished (compiled, failed or unavailable)
void DrawSplash(float dt);           // glass overlay; draws nothing once it has faded out
bool SplashActive();                 // true while the splash is (still) on screen
void WriteTimings(const wchar_t* path);   // one line per API (used by --capture)
void Shutdown();                     // joins the workers

// Test helpers used by --selftest to exercise real threaded Startup::Async workers.
void InitForTest();
void QueryForTest(int& ready, int& failed);

} // namespace Startup
