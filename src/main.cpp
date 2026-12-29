// SIMD Showcase - Win32 + D3D11 + Dear ImGui shell.
#include <windows.h>
#include <d3d11.h>
#include <dxgi1_6.h>
#include <shellapi.h>
#include <cmath>
#include <cstring>
#include <cwchar>

#include "imgui.h"
#include "imgui_impl_dx11.h"
#include "imgui_impl_win32.h"

#include "app.h"
#include "app_paths.h"
#include "audio_capture.h"
#include "tensor_lab.h"
#include "updater.h"
#include "glass_ui.h"
#include "hdr_output.h"
#include "shader_cache.h"
#include "gpu_adapter.h"
#include "startup.h"
#include "version.h"
#include "app_icon.h"
#include "logo.h"

#include <wincodec.h>
#include <wrl/client.h>
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;

// Request discrete GPU on hybrid NVIDIA Optimus / AMD PowerXpress laptops.
extern "C" {
__declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001;
__declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;
}

int RunSelfTest();

static float HalfToFloat(uint16_t h)
{
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127 - 14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static uint8_t ScRgbChannelToSrgb8(float linearVal, float paperScale)
{
    if (!std::isfinite(linearVal) || linearVal <= 0.0f) return 0;
    float v = linearVal / std::max(paperScale, 1.0f);
    constexpr float kKnee = 0.85f;
    if (v > kKnee) {
        const float over = v - kKnee;
        v = kKnee + (1.0f - kKnee) * (over / (over + (1.0f - kKnee)));
    }
    v = std::clamp(v, 0.0f, 1.0f);
    const float s = (v <= 0.0031308f) ? (12.92f * v) : (1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f);
    return static_cast<uint8_t>(std::clamp(std::lround(s * 255.0f), 0l, 255l));
}

// Saves the current back buffer as PNG (used by --capture for screenshots).
static bool SaveBackbufferPng(IDXGISwapChain* swap, ID3D11Device* dev, ID3D11DeviceContext* ctx, const std::wstring& path)
{
    ComPtr<ID3D11Texture2D> bb;
    if (FAILED(swap->GetBuffer(0, IID_PPV_ARGS(&bb)))) return false;
    D3D11_TEXTURE2D_DESC td; bb->GetDesc(&td);
    td.Usage = D3D11_USAGE_STAGING; td.BindFlags = 0; td.CPUAccessFlags = D3D11_CPU_ACCESS_READ; td.MiscFlags = 0;
    ComPtr<ID3D11Texture2D> st;
    if (FAILED(dev->CreateTexture2D(&td, nullptr, &st)) || !st) return false;
    ctx->CopyResource(st.Get(), bb.Get());
    bb.Reset();
    D3D11_MAPPED_SUBRESOURCE m;
    if (FAILED(ctx->Map(st.Get(), 0, D3D11_MAP_READ, 0, &m))) return false;
    std::vector<uint8_t> px((size_t)td.Width * td.Height * 4);
    if (td.Format == DXGI_FORMAT_R16G16B16A16_FLOAT) {
        const float paperScale = std::clamp(HdrOutput::Config().paperWhiteNits, 80.0f, 400.0f) / 80.0f;
        for (UINT y = 0; y < td.Height; ++y) {
            const uint16_t* srcRow = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(m.pData) + (size_t)y * m.RowPitch);
            uint8_t* dstRow = px.data() + (size_t)y * td.Width * 4;
            for (UINT x = 0; x < td.Width; ++x) {
                const float r = HalfToFloat(srcRow[x * 4 + 0]);
                const float g = HalfToFloat(srcRow[x * 4 + 1]);
                const float b = HalfToFloat(srcRow[x * 4 + 2]);
                dstRow[x * 4 + 0] = ScRgbChannelToSrgb8(b, paperScale);
                dstRow[x * 4 + 1] = ScRgbChannelToSrgb8(g, paperScale);
                dstRow[x * 4 + 2] = ScRgbChannelToSrgb8(r, paperScale);
                dstRow[x * 4 + 3] = 255;
            }
        }
    } else if (td.Format == DXGI_FORMAT_B8G8R8A8_UNORM || td.Format == DXGI_FORMAT_B8G8R8X8_UNORM) {
        for (UINT y = 0; y < td.Height; ++y) {
            uint8_t* row = px.data() + (size_t)y * td.Width * 4;
            std::memcpy(row, (uint8_t*)m.pData + (size_t)y * m.RowPitch, td.Width * 4);
            for (UINT x = 0; x < td.Width; ++x) row[x * 4 + 3] = 255;
        }
    } else {
        for (UINT y = 0; y < td.Height; ++y) {
            uint8_t* row = px.data() + (size_t)y * td.Width * 4;
            std::memcpy(row, (uint8_t*)m.pData + (size_t)y * m.RowPitch, td.Width * 4);
            for (UINT x = 0; x < td.Width; ++x) { std::swap(row[x * 4], row[x * 4 + 2]); row[x * 4 + 3] = 255; }   // RGBA -> BGRA
        }
    }
    ctx->Unmap(st.Get(), 0);
    st.Reset();

    const HRESULT hrCom = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool needUninit = SUCCEEDED(hrCom);
    if (FAILED(hrCom) && hrCom != RPC_E_CHANGED_MODE) return false;
    bool ok = false;
    {
        ComPtr<IWICImagingFactory> f;
        if (SUCCEEDED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&f))) && f) {
            ComPtr<IWICStream> s;
            ComPtr<IWICBitmapEncoder> enc;
            ComPtr<IWICBitmapFrameEncode> fr;
            if (SUCCEEDED(f->CreateStream(&s)) && s &&
                SUCCEEDED(s->InitializeFromFilename(path.c_str(), GENERIC_WRITE)) &&
                SUCCEEDED(f->CreateEncoder(GUID_ContainerFormatPng, nullptr, &enc)) && enc &&
                SUCCEEDED(enc->Initialize(s.Get(), WICBitmapEncoderNoCache)) &&
                SUCCEEDED(enc->CreateNewFrame(&fr, nullptr)) && fr &&
                SUCCEEDED(fr->Initialize(nullptr))) {
                WICPixelFormatGUID fmt = GUID_WICPixelFormat32bppBGRA;
                if (SUCCEEDED(fr->SetSize(td.Width, td.Height)) &&
                    SUCCEEDED(fr->SetPixelFormat(&fmt)) &&
                    IsEqualGUID(fmt, GUID_WICPixelFormat32bppBGRA)) {
                    ok = SUCCEEDED(fr->WritePixels(td.Height, td.Width * 4, (UINT)px.size(), px.data())) &&
                         SUCCEEDED(fr->Commit()) && SUCCEEDED(enc->Commit());
                }
            }
        }
    }
    if (needUninit) CoUninitialize();
    return ok;
}

static std::wstring ArgValue(const wchar_t* cmd, const wchar_t* key)
{
    if (!cmd) return {};
    const std::wstring s(cmd);
    const size_t p = s.find(key);
    if (p == std::wstring::npos) return {};
    const size_t b = p + std::wcslen(key);
    return s.substr(b, s.find(L' ', b) - b);
}

static bool HasCliFlag(const wchar_t* cmd, const wchar_t* flag)
{
    if (!cmd || !flag) return false;
    const std::wstring s(cmd);
    const size_t len = std::wcslen(flag);
    for (size_t p = s.find(flag); p != std::wstring::npos; p = s.find(flag, p + 1)) {
        const bool leftOk = (p == 0 || s[p - 1] == L' ' || s[p - 1] == L'\t' || s[p - 1] == L'"');
        const size_t e = p + len;
        const bool rightOk = (e >= s.size() || s[e] == L' ' || s[e] == L'\t' || s[e] == L'"');
        if (leftOk && rightOk) return true;
    }
    return false;
}

static ComPtr<ID3D11Device> g_device;
static ComPtr<ID3D11DeviceContext> g_ctx;
static ComPtr<IDXGISwapChain> g_swap;
static ComPtr<ID3D11RenderTargetView> g_rtv;
static HdrCompositor g_hdrCompositor;
static UINT g_bbW = 0, g_bbH = 0;
static UINT g_resizeW = 0, g_resizeH = 0;
static bool g_occluded = false;
static float g_dpi = 1.0f;
static float g_pendingDpi = 0.0f;
static bool g_displayCheckPending = false;
static ULONGLONG g_lastDisplayCheckTick = 0;

static bool CreateRenderTarget()
{
    ComPtr<ID3D11Texture2D> bb;
    if (FAILED(g_swap->GetBuffer(0, IID_PPV_ARGS(&bb))) || !bb) return false;
    D3D11_TEXTURE2D_DESC td = {};
    bb->GetDesc(&td);
    g_bbW = td.Width;
    g_bbH = td.Height;
    const HRESULT hr = g_device->CreateRenderTargetView(bb.Get(), nullptr, &g_rtv);
    return SUCCEEDED(hr) && g_rtv != nullptr;
}
static void CleanupRenderTarget() { g_rtv.Reset(); }

static void UpdateSwapchainFormatAndSize()
{
    if (g_ctx) g_ctx->OMSetRenderTargets(0, nullptr, nullptr);
    CleanupRenderTarget();
    g_hdrCompositor.ReleaseTargets();

    const UINT w = g_resizeW;
    const UINT h = g_resizeH;
    g_resizeW = g_resizeH = 0;

    const bool wantHdr = HdrOutput::Config().enabled && HdrOutput::Info().hdrSupported;
    const DXGI_FORMAT targetFmt = wantHdr ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R8G8B8A8_UNORM;
    HRESULT rhr = g_swap->ResizeBuffers(0, w, h, targetFmt, 0);

    bool hdrActive = false;
    if (SUCCEEDED(rhr) && wantHdr) {
        ComPtr<IDXGISwapChain3> swap3;
        UINT colorSpaceSupport = 0;
        if (SUCCEEDED(g_swap.As(&swap3)) && swap3 &&
            SUCCEEDED(swap3->CheckColorSpaceSupport(DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709, &colorSpaceSupport)) &&
            (colorSpaceSupport & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT) &&
            SUCCEEDED(swap3->SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709))) {
            hdrActive = true;
        } else {
            rhr = g_swap->ResizeBuffers(0, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, 0);
            if (swap3) swap3->SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
            HdrOutput::Config().enabled = false;
        }
    } else if (SUCCEEDED(rhr) && !wantHdr) {
        ComPtr<IDXGISwapChain3> swap3;
        if (SUCCEEDED(g_swap.As(&swap3)) && swap3) {
            swap3->SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
        }
    } else if (FAILED(rhr) && wantHdr) {
        rhr = g_swap->ResizeBuffers(0, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, 0);
        ComPtr<IDXGISwapChain3> swap3;
        if (SUCCEEDED(g_swap.As(&swap3)) && swap3) {
            swap3->SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
        }
        HdrOutput::Config().enabled = false;
    }

    HdrOutput::Info().hdrActive = hdrActive;
    HdrOutput::Config().dirty = false;
    if (SUCCEEDED(rhr)) CreateRenderTarget();
}

static bool CreateDevice(HWND hwnd)
{
    DXGI_SWAP_CHAIN_DESC sd = {};
    sd.BufferCount = 2;
    sd.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.OutputWindow = hwnd;
    sd.SampleDesc.Count = 1;
    sd.Windowed = TRUE;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    const D3D_FEATURE_LEVEL levels[] = { D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0 };
    D3D_FEATURE_LEVEL got{};
    HRESULT hr = E_FAIL;
    // Prefer the high-performance adapter so D3D11 matches InitHardwareCards() on hybrid laptops.
    ComPtr<IDXGIFactory6> factory;
    if (SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))) && factory) {
        ComPtr<IDXGIAdapter1> adapter;
        if (SUCCEEDED(factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter))) && adapter) {
            DXGI_ADAPTER_DESC1 desc = {};
            if (SUCCEEDED(adapter->GetDesc1(&desc)) && !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
                hr = D3D11CreateDeviceAndSwapChain(adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, levels, 2, D3D11_SDK_VERSION,
                                                   &sd, &g_swap, &g_device, &got, &g_ctx);
            }
        }
    }
    if (FAILED(hr))
        hr = D3D11CreateDeviceAndSwapChain(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, levels, 2, D3D11_SDK_VERSION,
                                           &sd, &g_swap, &g_device, &got, &g_ctx);
    if (FAILED(hr))
        hr = D3D11CreateDeviceAndSwapChain(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, levels, 2, D3D11_SDK_VERSION,
                                           &sd, &g_swap, &g_device, &got, &g_ctx);
    if (FAILED(hr)) return false;
    return CreateRenderTarget();
}

static void CleanupDevice()
{
    g_hdrCompositor.Shutdown();
    CleanupRenderTarget();
    g_swap.Reset();
    g_ctx.Reset();
    g_device.Reset();
}

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND, UINT, WPARAM, LPARAM);

static LRESULT WINAPI WndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp)
{
    if (ImGui_ImplWin32_WndProcHandler(hwnd, msg, wp, lp)) return true;
    switch (msg) {
    case WM_SIZE:
        if (wp == SIZE_MINIMIZED) return 0;
        g_resizeW = LOWORD(lp); g_resizeH = HIWORD(lp);
        return 0;
    case WM_DISPLAYCHANGE:
        g_displayCheckPending = true;
        g_lastDisplayCheckTick = 0;
        return 0;
    case WM_MOVE:
        g_displayCheckPending = true;
        return 0;
    case WM_DPICHANGED: {
        const float newDpi = (float)HIWORD(wp) / 96.0f;
        if (newDpi > 0.0f) g_pendingDpi = newDpi;
        if (const RECT* r = reinterpret_cast<const RECT*>(lp)) {
            SetWindowPos(hwnd, nullptr, r->left, r->top, r->right - r->left, r->bottom - r->top,
                         SWP_NOZORDER | SWP_NOACTIVATE);
        }
        return 0;
    }
    case WM_SYSCOMMAND:
        if ((wp & 0xfff0) == SC_KEYMENU) return 0;
        break;
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static ImFont* TryFont(const char* path, float size)
{
    if (GetFileAttributesA(path) == INVALID_FILE_ATTRIBUTES) return nullptr;
    return ImGui::GetIO().Fonts->AddFontFromFileTTF(path, size);
}

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE, LPWSTR cmdLine, int)
{
    // After a self-update the old process may still be shutting down (and writing its ini): wait for it first.
    if (cmdLine) {
        if (const wchar_t* wp = std::wcsstr(cmdLine, L"--waitpid=")) {
            const DWORD pid = (DWORD)_wtol(wp + 10);
            if (pid) {
                if (HANDLE hp = OpenProcess(SYNCHRONIZE, FALSE, pid)) { WaitForSingleObject(hp, 10000); CloseHandle(hp); }
            }
        }
    }
    const bool useCache = !(cmdLine && std::wcsstr(cmdLine, L"--nocache"));
    ShaderCache::SetEnabled(useCache);
    if (cmdLine && std::wcsstr(cmdLine, L"--selftest")) return RunSelfTest();
    if (cmdLine && std::wcsstr(cmdLine, L"--audiotest")) return RunAudioSelfTest();
    if (cmdLine && std::wcsstr(cmdLine, L"--tensorlab")) return RunTensorLabSelfTest();
    if (cmdLine && std::wcsstr(cmdLine, L"--updatetest")) return Updater::RunUpdaterSelfTest();
    if (cmdLine && std::wcsstr(cmdLine, L"--rendericon=")) return RenderLogoIcons(std::wcsstr(cmdLine, L"--rendericon=") + 13);   // offscreen: writes the PNGs and app.ico

    ImGui_ImplWin32_EnableDpiAwareness();   // before any window exists (Startup::Begin creates hidden ones)
    ShaderCache::LoadPreferences(!useCache);
    Startup::Begin();   // GPU backends compile their shaders on worker threads from here on
    const float dpi = ImGui_ImplWin32_GetDpiScaleForMonitor(MonitorFromPoint(POINT{ 0, 0 }, MONITOR_DEFAULTTOPRIMARY));
    g_dpi = dpi;

    // Taskbar / Alt-Tab icon and title-bar icon, picked from the multi-size .ico embedded in the exe.
    HICON bigIcon = (HICON)LoadImageW(inst, MAKEINTRESOURCEW(IDI_APPICON), IMAGE_ICON, GetSystemMetrics(SM_CXICON), GetSystemMetrics(SM_CYICON), LR_DEFAULTCOLOR);
    HICON smallIcon = (HICON)LoadImageW(inst, MAKEINTRESOURCEW(IDI_APPICON), IMAGE_ICON, GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON), LR_DEFAULTCOLOR);
    WNDCLASSEXW wc = { sizeof(wc), CS_CLASSDC, WndProc, 0, 0, inst, bigIcon, LoadCursor(nullptr, IDC_ARROW), nullptr, nullptr, L"SimdShowcase", smallIcon };
    RegisterClassExW(&wc);
    const std::string ver = SIMD_SHOWCASE_VERSION;
    const std::wstring title = L"SIMD Showcase v" + std::wstring(ver.begin(), ver.end()) + L" - MMX to AVX10 + GPU";
    HWND hwnd = CreateWindowW(wc.lpszClassName, title.c_str(), WS_OVERLAPPEDWINDOW,
                              80, 60, (int)(1600 * dpi), (int)(940 * dpi), nullptr, nullptr, inst, nullptr);
    if (!CreateDevice(hwnd)) {
        CleanupDevice();
        Startup::Shutdown();
        if (hwnd) DestroyWindow(hwnd);
        UnregisterClassW(wc.lpszClassName, wc.hInstance);
        if (bigIcon) DestroyIcon(bigIcon);
        if (smallIcon) DestroyIcon(smallIcon);
        return 1;
    }
    GpuAdapter::SetFromD3D11(g_device.Get());
    HdrOutput::QueryDisplay(hwnd, g_swap.Get());
    ShowWindow(hwnd, SW_SHOWDEFAULT);
    UpdateWindow(hwnd);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = AppPaths::IniPathUtf8();   // absolute; storage is static for the process lifetime
    HdrOutput::RegisterSettings();
    Glass::ApplyStyle(dpi);
    Glass::LoadFonts(dpi);
    Glass::Init(g_device.Get(), g_ctx.Get());   // the blur shaders compile on a startup worker

    BadgeFonts fonts;
    fonts.ui = Glass::GetFonts().semibold;
    char winDir[MAX_PATH] = {};
    const UINT wn = GetWindowsDirectoryA(winDir, MAX_PATH);
    const std::string fontDir = (wn > 0 && wn < MAX_PATH) ? std::string(winDir) + "\\Fonts\\" : "C:\\Windows\\Fonts\\";
    fonts.heavy = TryFont((fontDir + "ariblk.ttf").c_str(), 32.0f);
    fonts.impact = TryFont((fontDir + "impact.ttf").c_str(), 32.0f);
    if (!fonts.heavy) fonts.heavy = fonts.impact;

    ImGui_ImplWin32_Init(hwnd);
    ImGui_ImplDX11_Init(g_device.Get(), g_ctx.Get());

    HANDLE frameTimer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    {
        App app;
        app.Init(g_device.Get(), g_ctx.Get(), fonts);
        app.ApplyArgs(cmdLine);
        if (HasCliFlag(cmdLine, L"--hdr")) {
            HdrOutput::SetCliForced(true);
        }

        const std::wstring capturePath = ArgValue(cmdLine, L"--capture=");
        const std::wstring captureAt = ArgValue(cmdLine, L"--at=");
        const double captureSeconds = captureAt.empty() ? 3.0 : _wtof(captureAt.c_str());
        const ULONGLONG startTick = GetTickCount64();

        LARGE_INTEGER freq{}, next{};
        QueryPerformanceFrequency(&freq);

        bool done = false;
        while (!done) {
            MSG msg;
            while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
                if (msg.message == WM_QUIT) done = true;
            }
            if (done) break;
            if (IsIconic(hwnd)) { Sleep(16); continue; }
            if (g_occluded && g_swap->Present(0, DXGI_PRESENT_TEST) == DXGI_STATUS_OCCLUDED) { Sleep(10); continue; }
            g_occluded = false;
            if (g_displayCheckPending) {
                const ULONGLONG nowTick = GetTickCount64();
                if (g_lastDisplayCheckTick == 0 || nowTick - g_lastDisplayCheckTick >= 250) {
                    g_displayCheckPending = false;
                    g_lastDisplayCheckTick = nowTick;
                    HdrOutput::QueryDisplay(hwnd, g_swap.Get());
                    const bool wantHdr = HdrOutput::Config().enabled && HdrOutput::Info().hdrSupported;
                    if (wantHdr != HdrOutput::Info().hdrActive) {
                        HdrOutput::Config().dirty = true;
                    }
                }
            }
            if ((g_resizeW && g_resizeH) || HdrOutput::Config().dirty) {
                UpdateSwapchainFormatAndSize();
            }
            if (g_pendingDpi > 0.0f) {
                if (std::fabs(g_pendingDpi - g_dpi) > 0.001f) {
                    g_dpi = g_pendingDpi;
                    Glass::ApplyStyle(g_dpi);
                }
                g_pendingDpi = 0.0f;
            }

            ImGui_ImplDX11_NewFrame();
            ImGui_ImplWin32_NewFrame();
            ImGui::NewFrame();
            // On the first frame, ImGui::NewFrame() loads the INI ([HdrOutput][Settings]) and may mark Config().dirty.
            if (HdrOutput::Config().dirty) {
                UpdateSwapchainFormatAndSize();
            }
            app.Frame();
            ImGui::Render();

            if (g_rtv) {
                const float clear[4] = { 0, 0, 0, 1 };
                if (HdrOutput::Info().hdrActive && g_hdrCompositor.EnsureSize(g_device.Get(), g_bbW, g_bbH)) {
                    ID3D11RenderTargetView* interRtv = g_hdrCompositor.IntermediateRtv();
                    g_ctx->OMSetRenderTargets(1, &interRtv, nullptr);
                    g_ctx->ClearRenderTargetView(interRtv, clear);
                    ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
                    g_hdrCompositor.PresentToScRgb(g_ctx.Get(), g_rtv.Get());
                } else {
                    ID3D11RenderTargetView* rtv = g_rtv.Get();
                    g_ctx->OMSetRenderTargets(1, &rtv, nullptr);
                    g_ctx->ClearRenderTargetView(rtv, clear);
                    ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
                }
            }
            if (!capturePath.empty() && (GetTickCount64() - startTick) / 1000.0 >= captureSeconds) {
                SaveBackbufferPng(g_swap.Get(), g_device.Get(), g_ctx.Get(), capturePath);
                { wchar_t exe[MAX_PATH]; GetModuleFileNameW(nullptr, exe, MAX_PATH);   // build\startup.txt next to the exe
                  std::wstring p(exe); p = p.substr(0, p.find_last_of(L'\\') + 1) + L"startup.txt"; Startup::WriteTimings(p.c_str()); }
                done = true;
            }
            g_occluded = g_swap->Present(app.VSync() ? 1 : 0, 0) == DXGI_STATUS_OCCLUDED;
            Startup::MarkFirstFrame();

            // Optional frame-rate cap (Settings > Performance): sleep the rest of the frame's budget,
            // spinning only for the last fraction of a millisecond.
            if (const int cap = app.FpsCap(); cap > 0) {
                LARGE_INTEGER now; QueryPerformanceCounter(&now);
                const LONGLONG step = freq.QuadPart / cap;
                if (next.QuadPart == 0 || now.QuadPart - next.QuadPart > step) next.QuadPart = now.QuadPart;   // fell behind: resync
                next.QuadPart += step;
                for (;;) {
                    QueryPerformanceCounter(&now);
                    const LONGLONG left = next.QuadPart - now.QuadPart;
                    if (left <= 0) break;
                    const double ms = 1000.0 * left / freq.QuadPart;
                    if (ms > 1.0 && frameTimer) {
                        LARGE_INTEGER due; due.QuadPart = -(LONGLONG)((ms - 0.5) * 10000.0);   // relative, 100 ns units
                        if (SetWaitableTimer(frameTimer, &due, 0, nullptr, nullptr, FALSE)) WaitForSingleObject(frameTimer, INFINITE);
                        else Sleep(1);
                    } else if (ms > 2.0) {
                        Sleep(1);
                    } else {
                        YieldProcessor();
                    }
                }
            }
        }

        // The settings handlers read from App and the demo host, so save while both are alive. Left to itself,
        // DestroyContext would save after App is gone (use-after-free on every exit, an occasional crash).
        if (const char* ini = ImGui::GetIO().IniFilename) {
            ImGui::SaveIniSettingsToDisk(ini);
            ImGui::GetIO().IniFilename = nullptr;
        }
        app.Shutdown();
    }
    if (frameTimer) CloseHandle(frameTimer);
    Glass::Shutdown();
    ImGui_ImplDX11_Shutdown();
    ImGui_ImplWin32_Shutdown();
    ImGui::DestroyContext();
    CleanupDevice();
    DestroyWindow(hwnd);
    UnregisterClassW(wc.lpszClassName, wc.hInstance);
    if (bigIcon) DestroyIcon(bigIcon);
    if (smallIcon) DestroyIcon(smallIcon);
    return 0;
}
