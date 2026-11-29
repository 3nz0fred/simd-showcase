#include "startup.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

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
bool g_began = false;
float g_doneTimer = 0;             // seconds since everything finished
constexpr float kHold = 2.2f, kFade = 0.6f;

double g_firstFrameMs = -1;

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

const char* StateText(const Item& it)
{
    switch (it.state) {
    case State::Pending: return "Queued";
    case State::Compiling: return "Compiling";
    case State::Ready: return (it.hits > 0 && it.misses == 0) ? "Cached" : "Ready";
    case State::Failed: return "Failed";
    default: return "Unavailable";
    }
}

ImU32 StateColor(const Item& it)
{
    switch (it.state) {
    case State::Pending: return IM_COL32(150, 150, 160, 255);
    case State::Compiling: return Glass::kBlue;
    case State::Ready: return (it.hits > 0 && it.misses == 0) ? Glass::kTeal : Glass::kGreen;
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
    g_t0 = std::chrono::steady_clock::now();
    g_began = true;

    // Pre-create the hidden windows the D3D9 and OpenGL backends need (see AcquireHiddenWindow).
    HINSTANCE inst = GetModuleHandleW(nullptr);
    WNDCLASSW wc = {};
    wc.lpfnWndProc = DefWindowProcW;
    wc.hInstance = inst;
    wc.lpszClassName = L"SimdShowcaseGLHidden";
    wc.style = CS_OWNDC;
    RegisterClassW(&wc);
    g_windows.push_back({ L"STATIC", L"d3d9-hidden", WS_POPUP, 1, 1, nullptr, false });
    g_windows.push_back({ L"SimdShowcaseGLHidden", L"gl", WS_OVERLAPPED, 16, 16, nullptr, false });
    for (PreWindow& w : g_windows)
        w.hwnd = CreateWindowExW(0, w.cls.c_str(), w.title.c_str(), w.style, 0, 0, w.w, w.h, nullptr, nullptr, inst, nullptr);

    static ComputeBackend* (*const factories[])() = { CreateD3D9Backend, CreateD3D10Backend, CreateD3D12Backend, CreateOpenGLBackend,
                                                      CreateOpenCLBackend, CreateVulkanBackend, CreateCudaBackend, CreateHipBackend };
    static const GpuApi apis[] = { GpuApi::D3D9, GpuApi::D3D10, GpuApi::D3D12, GpuApi::OpenGL, GpuApi::OpenCL, GpuApi::Vulkan, GpuApi::Cuda, GpuApi::Hip };
    static const char* const names[] = { "D3D9", "D3D10", "D3D12", "OpenGL", "OpenCL", "Vulkan", "CUDA", "HIP" };
    {
        std::lock_guard<std::mutex> lk(g_mu);
        for (int i = 0; i < 8; ++i) { g_items.emplace_back(); g_items.back().name = names[i]; g_items.back().api = (int)apis[i]; }
    }
    for (int i = 0; i < 8; ++i) g_items[i].th = std::thread(Worker, i, factories[i]);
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
    if (!g_began) { job(); return; }   // no splash (e.g. --selftest): just run it inline
    int idx;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_items.emplace_back();
        idx = (int)g_items.size() - 1;
        Item& it = g_items.back();
        it.name = name; it.state = State::Compiling; it.startMs = NowMs();
    }
    g_items[idx].th = std::thread(AsyncWorker, idx, std::move(job));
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
    if (!g_began) return;
    std::lock_guard<std::mutex> lk(g_mu);
    bool done = true;
    for (const Item& it : g_items) if (!IsDone(it.state)) done = false;
    if (done) g_doneTimer += dt;
    if (g_doneTimer > kHold + kFade) return;
    const float alpha = g_doneTimer <= kHold ? 1.0f : 1.0f - (g_doneTimer - kHold) / kFade;

    const float em = Glass::Em();
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(ImVec2(vp->Pos.x + vp->Size.x * 0.5f, vp->Pos.y + vp->Size.y * 0.5f), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(em * 27, 0), ImGuiCond_Always);
    ImGui::SetNextWindowFocus();
    double total; int cached, ready;
    Summary(total, cached, ready);
    char sub[128];
    if (done) std::snprintf(sub, sizeof(sub), "Shaders ready in %.0f ms (%d cached)", total, cached);
    else std::snprintf(sub, sizeof(sub), "Compiling GPU shaders on %d threads...", (int)g_items.size());
    Glass::Begin("Shaders", nullptr,
                 ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoInputs,
                 sub, done ? Glass::kGreen : Glass::kBlue);

    // Progress bar.
    int finished = 0;
    for (const Item& it : g_items) if (IsDone(it.state)) ++finished;
    {
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const float w = ImGui::GetContentRegionAvail().x, h = em * 0.3f;
        ImDrawList* dl = ImGui::GetWindowDrawList();
        dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h), IM_COL32(255, 255, 255, 28), h * 0.5f);
        const float k = g_items.empty() ? 1.0f : (float)finished / (float)g_items.size();
        if (k > 0) dl->AddRectFilled(p, ImVec2(p.x + w * k, p.y + h), done ? Glass::kGreen : Glass::kBlue, h * 0.5f);
        ImGui::Dummy(ImVec2(w, h + em * 0.4f));
    }

    const double now = NowMs();
    for (const Item& it : g_items) {
        ImGui::TextUnformatted(it.name.c_str());
        ImGui::SameLine(em * 7.5f);
        Glass::Capsule(StateText(it), StateColor(it));
        if (it.state == State::Unavailable || it.state == State::Failed) {
            if (ImGui::IsItemHovered() && !it.error.empty()) ImGui::SetTooltip("%s", it.error.c_str());
        }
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
    return g_began && g_doneTimer <= kHold + kFade;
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
    // SendMessage to them; keep pumping messages while waiting so that can't deadlock.
    for (Item& it : g_items) {
        if (!it.th.joinable()) continue;
        HANDLE h = (HANDLE)it.th.native_handle();
        while (MsgWaitForMultipleObjects(1, &h, FALSE, INFINITE, QS_ALLINPUT) == WAIT_OBJECT_0 + 1) {
            MSG m;
            while (PeekMessageW(&m, nullptr, 0, 0, PM_REMOVE)) { TranslateMessage(&m); DispatchMessageW(&m); }
        }
        it.th.join();
    }
    std::lock_guard<std::mutex> lk(g_mu);
    for (Item& it : g_items) it.backend.reset();   // finished but never collected
    for (PreWindow& p : g_windows) if (p.hwnd && !p.taken) DestroyWindow(p.hwnd);
    g_windows.clear();
}

} // namespace Startup
