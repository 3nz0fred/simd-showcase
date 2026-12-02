#include "startup.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "glass_ui.h"
#include "imgui.h"
#include "shader_cache.h"

namespace Startup {
namespace {

enum class State { Pending, Compiling, Ready, Failed, Unavailable };

struct Item {
    std::string name;
    int api = -1;                 // GpuApi index for worker-created backends, -1 for main-thread phases
    State state = State::Pending;
    double startMs = 0, endMs = 0;
    int hits = 0, misses = 0;     // disk-cache lookups made while building this item
    std::string error;
    std::unique_ptr<ComputeBackend> backend;
    bool handedOver = false;
    std::thread th;
};

struct PreWindow { std::wstring cls, title; DWORD style; int w, h; HWND hwnd; bool taken; };

std::mutex g_mu;
std::deque<Item> g_items;          // deque: references stay valid while phases are appended
std::vector<PreWindow> g_windows;
std::chrono::steady_clock::time_point g_t0;
std::atomic<bool> g_began{ false };
float g_doneTimer = 0;             // seconds since everything finished
constexpr float kHold = 2.2f, kFade = 0.6f;

double g_firstFrameMs = -1;
int g_lastReady = 0, g_lastFailed = 0;

double NowMs() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g_t0).count(); }

bool IsDone(State s) { return s == State::Ready || s == State::Failed || s == State::Unavailable; }

bool ContainsNoCase(const std::string& s, const char* needle)
{
    std::string a = s, b = needle;
    for (char& c : a) c = (char)std::tolower((unsigned char)c);
    for (char& c : b) c = (char)std::tolower((unsigned char)c);
    return a.find(b) != std::string::npos;
}

// "No NVIDIA driver", "OpenCL.dll not found" ... mean the API simply isn't there; a failed compile is a real failure.
State Classify(const ComputeBackend& be)
{
    if (be.Ok()) return State::Ready;
    const std::string& e = be.Error();
    if (ContainsNoCase(e, "compile") || ContainsNoCase(e, "jit") || ContainsNoCase(e, "build") || ContainsNoCase(e, "shader") ||
        ContainsNoCase(e, "pipeline") || ContainsNoCase(e, "hiprtc"))
        return State::Failed;
    return State::Unavailable;
}

void Worker(int idx, ComputeBackend* (*make)())
{
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_items[idx].state = State::Compiling;
        g_items[idx].startMs = NowMs();
    }
    ShaderCache::ThreadCounters() = {};
    ComputeBackend* be = nullptr;
    try { be = make(); } catch (...) { be = nullptr; }
    if (!be) be = new UnavailableBackend("backend creation threw");
    const ShaderCache::Counters c = ShaderCache::ThreadCounters();
    std::lock_guard<std::mutex> lk(g_mu);
    Item& it = g_items[idx];
    it.hits = c.hits; it.misses = c.misses;
    it.error = be->Error();
    it.backend.reset(be);
    it.endMs = NowMs();
    it.state = Classify(*be);   // last: the UI only looks at the backend once the state says it is done
}

void AsyncWorker(int idx, std::function<bool()> job)
{
    ShaderCache::ThreadCounters() = {};
    bool ok = false;
    try { ok = job(); } catch (...) {}
    const ShaderCache::Counters c = ShaderCache::ThreadCounters();
    std::lock_guard<std::mutex> lk(g_mu);
    Item& it = g_items[idx];
    it.hits = c.hits; it.misses = c.misses;
    it.endMs = NowMs();
    it.state = ok ? State::Ready : State::Failed;
}

struct ItemSnap {
    std::string name;
    State state;
    double startMs, endMs;
    int hits, misses;
};

const char* StateText(State st, int hits, int misses)
{
    switch (st) {
    case State::Pending: return "Queued";
    case State::Compiling: return "Compiling";
    case State::Ready: return (hits > 0 && misses == 0) ? "Cached" : "Ready";
    case State::Failed: return "Failed";
    default: return "Unavailable";
    }
}

ImU32 StateColor(State st, int hits, int misses)
{
    switch (st) {
    case State::Pending: return IM_COL32(150, 150, 160, 255);
    case State::Compiling: return Glass::kBlue;
    case State::Ready: return (hits > 0 && misses == 0) ? Glass::kTeal : Glass::kGreen;
    case State::Failed: return Glass::kRed;
    default: return IM_COL32(150, 150, 160, 255);
    }
}

void Summary(double& totalMs, int& cached, int& ready)
{
    totalMs = 0; cached = 0; ready = 0;
    for (const Item& it : g_items) {
        if (!IsDone(it.state)) continue;
        totalMs = std::max(totalMs, it.endMs);
        if (it.state == State::Ready) { ++ready; if (it.hits > 0 && it.misses == 0) ++cached; }
    }
}

} // namespace

void Begin(bool useCache)
{
    ShaderCache::SetEnabled(useCache);

    // Pre-create the hidden windows the D3D9 and OpenGL backends need (see AcquireHiddenWindow).
    HINSTANCE inst = GetModuleHandleW(nullptr);
    WNDCLASSW wc = {};
    wc.lpfnWndProc = DefWindowProcW;
    wc.hInstance = inst;
    wc.lpszClassName = L"SimdShowcaseGLHidden";
    wc.style = CS_OWNDC;
    RegisterClassW(&wc);
    std::vector<PreWindow> pre;
    pre.push_back({ L"STATIC", L"d3d9-hidden", WS_POPUP, 1, 1, nullptr, false });
    pre.push_back({ L"SimdShowcaseGLHidden", L"gl", WS_OVERLAPPED, 16, 16, nullptr, false });
    for (PreWindow& w : pre)
        w.hwnd = CreateWindowExW(0, w.cls.c_str(), w.title.c_str(), w.style, 0, 0, w.w, w.h, nullptr, nullptr, inst, nullptr);

    static ComputeBackend* (*const factories[])() = { CreateD3D9Backend, CreateD3D10Backend, CreateD3D12Backend, CreateOpenGLBackend,
                                                      CreateOpenCLBackend, CreateVulkanBackend, CreateCudaBackend, CreateHipBackend };
    static const GpuApi apis[] = { GpuApi::D3D9, GpuApi::D3D10, GpuApi::D3D12, GpuApi::OpenGL, GpuApi::OpenCL, GpuApi::Vulkan, GpuApi::Cuda, GpuApi::Hip };
    static const char* const names[] = { "D3D9", "D3D10", "D3D12", "OpenGL", "OpenCL", "Vulkan", "CUDA", "HIP" };
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_t0 = std::chrono::steady_clock::now();
        g_doneTimer = 0;
        g_firstFrameMs = -1;
        g_lastReady = 0;
        g_lastFailed = 0;
        g_items.clear();
        g_windows = std::move(pre);
        g_began.store(true, std::memory_order_release);
        for (int i = 0; i < 8; ++i) {
            g_items.emplace_back();
            g_items.back().name = names[i];
            g_items.back().api = (int)apis[i];
            g_items.back().th = std::thread(Worker, i, factories[i]);
        }
    }
}

HWND AcquireHiddenWindow(const wchar_t* cls, const wchar_t* title, DWORD style, int w, int h)
{
    {
        std::lock_guard<std::mutex> lk(g_mu);
        for (PreWindow& p : g_windows)
            if (!p.taken && p.hwnd && p.cls == cls) { p.taken = true; return p.hwnd; }
    }
    return CreateWindowExW(0, cls, title, style, 0, 0, w, h, nullptr, nullptr, GetModuleHandleW(nullptr), nullptr);
}

void Async(const char* name, std::function<bool()> job)
{
    {
        std::lock_guard<std::mutex> lk(g_mu);
        if (g_began.load(std::memory_order_relaxed)) {
            g_items.emplace_back();
            const int idx = (int)g_items.size() - 1;
            Item& it = g_items.back();
            it.name = name; it.state = State::Compiling; it.startMs = NowMs();
            it.th = std::thread(AsyncWorker, idx, std::move(job));
            return;
        }
    }
    job();   // no splash (e.g. --selftest without InitForTest): run inline
}

void MarkFirstFrame()
{
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_firstFrameMs < 0) g_firstFrameMs = NowMs();
}

Phase::Phase(const char* name)
{
    std::lock_guard<std::mutex> lk(g_mu);
    g_items.emplace_back();
    index = (int)g_items.size() - 1;
    Item& it = g_items.back();
    it.name = name; it.state = State::Compiling; it.startMs = NowMs();
    const ShaderCache::Counters& c = ShaderCache::ThreadCounters();
    hits0 = c.hits; misses0 = c.misses;
}

Phase::~Phase()
{
    std::lock_guard<std::mutex> lk(g_mu);
    Item& it = g_items[index];
    const ShaderCache::Counters& c = ShaderCache::ThreadCounters();
    it.hits = c.hits - hits0; it.misses = c.misses - misses0;
    it.endMs = NowMs();
    it.state = State::Ready;
}

bool Collect(std::unique_ptr<ComputeBackend> (&out)[kGpuApiCount])
{
    std::lock_guard<std::mutex> lk(g_mu);
    bool any = false;
    for (Item& it : g_items) {
        if (it.api < 0 || it.handedOver || !IsDone(it.state) || !it.backend) continue;
        out[it.api] = std::move(it.backend);
        it.handedOver = true;
        any = true;
    }
    return any;
}

bool Done()
{
    std::lock_guard<std::mutex> lk(g_mu);
    for (const Item& it : g_items) if (!IsDone(it.state)) return false;
    return true;
}

void DrawSplash(float dt)
{
    if (!g_began.load(std::memory_order_acquire)) return;
    std::vector<ItemSnap> snap;
    bool done = true;
    float alpha = 1.0f;
    double total = 0;
    int cached = 0, ready = 0, finished = 0;
    double now = 0;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        if (!g_began.load(std::memory_order_relaxed)) return;
        for (const Item& it : g_items) {
            if (!IsDone(it.state)) done = false;
            else ++finished;
        }
        if (done) g_doneTimer += dt;
        if (g_doneTimer > kHold + kFade) return;
        alpha = g_doneTimer <= kHold ? 1.0f : 1.0f - (g_doneTimer - kHold) / kFade;
        Summary(total, cached, ready);
        now = NowMs();
        snap.reserve(g_items.size());
        for (const Item& it : g_items)
            snap.push_back({ it.name, it.state, it.startMs, it.endMs, it.hits, it.misses });
    }

    const float em = Glass::Em();
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(ImVec2(vp->Pos.x + vp->Size.x * 0.5f, vp->Pos.y + vp->Size.y * 0.5f), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(em * 27, 0), ImGuiCond_Always);
    ImGui::SetNextWindowFocus();
    char sub[128];
    if (done) std::snprintf(sub, sizeof(sub), "Shaders ready in %.0f ms (%d cached)", total, cached);
    else std::snprintf(sub, sizeof(sub), "Compiling GPU shaders on %d threads...", (int)snap.size());
    Glass::Begin("Shaders", nullptr,
                 ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoInputs,
                 sub, done ? Glass::kGreen : Glass::kBlue);

    // Progress bar.
    {
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const float w = ImGui::GetContentRegionAvail().x, h = em * 0.3f;
        ImDrawList* dl = ImGui::GetWindowDrawList();
        dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h), IM_COL32(255, 255, 255, 28), h * 0.5f);
        const float k = snap.empty() ? 1.0f : (float)finished / (float)snap.size();
        if (k > 0) dl->AddRectFilled(p, ImVec2(p.x + w * k, p.y + h), done ? Glass::kGreen : Glass::kBlue, h * 0.5f);
        ImGui::Dummy(ImVec2(w, h + em * 0.4f));
    }

    for (const ItemSnap& it : snap) {
        ImGui::TextUnformatted(it.name.c_str());
        ImGui::SameLine(em * 7.5f);
        Glass::Capsule(StateText(it.state, it.hits, it.misses), StateColor(it.state, it.hits, it.misses));
        char t[32] = "";
        if (it.state == State::Compiling) std::snprintf(t, sizeof(t), "%.0f ms", now - it.startMs);
        else if (IsDone(it.state) && it.state != State::Unavailable) std::snprintf(t, sizeof(t), "%.0f ms", it.endMs - it.startMs);
        ImGui::SameLine(em * 17.0f);
        Glass::Secondary("%s", t);
    }

    // Fade the whole panel: scale the alpha of every vertex it drew.
    if (alpha < 1.0f) {
        ImDrawList* dl = ImGui::GetWindowDrawList();
        for (int i = 0; i < dl->VtxBuffer.Size; ++i) {
            ImDrawVert& v = dl->VtxBuffer[i];
            const ImU32 a = (ImU32)((float)(v.col >> IM_COL32_A_SHIFT) * alpha);
            v.col = (v.col & ~IM_COL32_A_MASK) | (a << IM_COL32_A_SHIFT);
        }
    }
    Glass::End();
}

bool SplashActive()
{
    std::lock_guard<std::mutex> lk(g_mu);
    return g_began.load(std::memory_order_acquire) && g_doneTimer <= kHold + kFade;
}

void WriteTimings(const wchar_t* path)
{
    std::lock_guard<std::mutex> lk(g_mu);
    FILE* f = _wfopen(path, L"w");
    if (!f) return;
    double total; int cached, ready;
    Summary(total, cached, ready);
    std::fprintf(f, "cache=%s\n", ShaderCache::Enabled() ? "on" : "off");
    for (const Item& it : g_items) {
        const char* st = it.state == State::Ready ? "ready" : it.state == State::Failed ? "failed" : it.state == State::Unavailable ? "unavailable" : "pending";
        std::fprintf(f, "%-12s %-11s %8.1f ms  cache %d/%d hit%s%s%s\n", it.name.c_str(), st, it.endMs > 0 ? it.endMs - it.startMs : 0.0, it.hits, it.hits + it.misses,
                     (it.hits > 0 && it.misses == 0) ? "  (fully cached)" : "", it.error.empty() ? "" : "  - ", it.error.c_str());
    }
    std::fprintf(f, "first frame at %.0f ms\n", g_firstFrameMs);
    std::fprintf(f, "TOTAL        %8.1f ms  (%d of %d ready, %d fully cached)\n", total, ready, (int)g_items.size(), cached);
    std::fclose(f);
}

void Shutdown()
{
    // The D3D9 / OpenGL hidden windows belong to this thread, and a worker still creating its device can
    // SendMessage to them; drain queued messages first and keep pumping while waiting so that can't deadlock.
    std::vector<std::thread> threads;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        for (Item& it : g_items)
            if (it.th.joinable()) threads.push_back(std::move(it.th));
    }
    for (std::thread& th : threads) {
        HANDLE h = (HANDLE)th.native_handle();
        for (;;) {
            MSG m;
            while (PeekMessageW(&m, nullptr, 0, 0, PM_REMOVE)) { TranslateMessage(&m); DispatchMessageW(&m); }
            const DWORD r = MsgWaitForMultipleObjectsEx(1, &h, INFINITE, QS_ALLINPUT, MWMO_INPUTAVAILABLE);
            if (r == WAIT_OBJECT_0 || r == WAIT_FAILED) break;
        }
        th.join();
    }
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_lastReady = 0; g_lastFailed = 0;
        for (Item& it : g_items) {
            if (it.state == State::Ready) ++g_lastReady;
            else if (it.state == State::Failed) ++g_lastFailed;
            it.backend.reset();   // finished but never collected
        }
        g_items.clear();
        for (PreWindow& p : g_windows) if (p.hwnd && !p.taken) DestroyWindow(p.hwnd);
        g_windows.clear();
        g_began.store(false, std::memory_order_release);
        g_doneTimer = 0;
        g_firstFrameMs = -1;
    }
    UnregisterClassW(L"SimdShowcaseGLHidden", GetModuleHandleW(nullptr));
}

void InitForTest()
{
    std::lock_guard<std::mutex> lk(g_mu);
    g_items.clear();
    g_doneTimer = 0;
    g_firstFrameMs = -1;
    g_lastReady = 0;
    g_lastFailed = 0;
    g_t0 = std::chrono::steady_clock::now();
    g_began.store(true, std::memory_order_release);
}

void QueryForTest(int& ready, int& failed)
{
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_items.empty()) {
        ready = 0; failed = 0;
        for (const Item& it : g_items) {
            if (it.state == State::Ready) ++ready;
            else if (it.state == State::Failed) ++failed;
        }
    } else {
        ready = g_lastReady;
        failed = g_lastFailed;
    }
}

} // namespace Startup
