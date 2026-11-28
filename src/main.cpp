// SIMD Showcase - Win32 + D3D11 + Dear ImGui shell.
#include <windows.h>
#include <d3d11.h>
#include <shellapi.h>
#include <cstring>
#include <cwchar>

#include "imgui.h"
#include "imgui_impl_dx11.h"
#include "imgui_impl_win32.h"

#include "app.h"
#include "version.h"

#include <wincodec.h>
#include <string>
#include <vector>

int RunSelfTest();

// Saves the current back buffer as PNG (used by --capture for screenshots).
static bool SaveBackbufferPng(IDXGISwapChain* swap, ID3D11Device* dev, ID3D11DeviceContext* ctx, const std::wstring& path)
{
    ID3D11Texture2D* bb = nullptr;
    if (FAILED(swap->GetBuffer(0, IID_PPV_ARGS(&bb)))) return false;
    D3D11_TEXTURE2D_DESC td; bb->GetDesc(&td);
    td.Usage = D3D11_USAGE_STAGING; td.BindFlags = 0; td.CPUAccessFlags = D3D11_CPU_ACCESS_READ; td.MiscFlags = 0;
    ID3D11Texture2D* st = nullptr;
    dev->CreateTexture2D(&td, nullptr, &st);
    ctx->CopyResource(st, bb);
    bb->Release();
    D3D11_MAPPED_SUBRESOURCE m;
    if (FAILED(ctx->Map(st, 0, D3D11_MAP_READ, 0, &m))) { st->Release(); return false; }
    std::vector<uint8_t> px((size_t)td.Width * td.Height * 4);
    for (UINT y = 0; y < td.Height; ++y) {
        uint8_t* row = px.data() + (size_t)y * td.Width * 4;
        std::memcpy(row, (uint8_t*)m.pData + (size_t)y * m.RowPitch, td.Width * 4);
        for (UINT x = 0; x < td.Width; ++x) { std::swap(row[x * 4], row[x * 4 + 2]); row[x * 4 + 3] = 255; }   // RGBA -> BGRA
    }
    ctx->Unmap(st, 0);
    st->Release();

    CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    IWICImagingFactory* f = nullptr;
    bool ok = false;
    if (SUCCEEDED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&f)))) {
        IWICStream* s = nullptr; IWICBitmapEncoder* enc = nullptr; IWICBitmapFrameEncode* fr = nullptr;
        f->CreateStream(&s);
        if (s && SUCCEEDED(s->InitializeFromFilename(path.c_str(), GENERIC_WRITE)) &&
            SUCCEEDED(f->CreateEncoder(GUID_ContainerFormatPng, nullptr, &enc)) &&
            SUCCEEDED(enc->Initialize(s, WICBitmapEncoderNoCache)) &&
            SUCCEEDED(enc->CreateNewFrame(&fr, nullptr)) && SUCCEEDED(fr->Initialize(nullptr))) {
            WICPixelFormatGUID fmt = GUID_WICPixelFormat32bppBGRA;
            fr->SetSize(td.Width, td.Height);
            fr->SetPixelFormat(&fmt);
            ok = SUCCEEDED(fr->WritePixels(td.Height, td.Width * 4, (UINT)px.size(), px.data())) &&
                 SUCCEEDED(fr->Commit()) && SUCCEEDED(enc->Commit());
        }
        if (fr) fr->Release();
        if (enc) enc->Release();
        if (s) s->Release();
        f->Release();
    }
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

static ID3D11Device* g_device = nullptr;
static ID3D11DeviceContext* g_ctx = nullptr;
static IDXGISwapChain* g_swap = nullptr;
static ID3D11RenderTargetView* g_rtv = nullptr;
static UINT g_resizeW = 0, g_resizeH = 0;
static bool g_occluded = false;

static void CreateRenderTarget()
{
    ID3D11Texture2D* bb = nullptr;
    g_swap->GetBuffer(0, IID_PPV_ARGS(&bb));
    g_device->CreateRenderTargetView(bb, nullptr, &g_rtv);
    bb->Release();
}
static void CleanupRenderTarget() { if (g_rtv) { g_rtv->Release(); g_rtv = nullptr; } }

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
    D3D_FEATURE_LEVEL got;
    HRESULT hr = D3D11CreateDeviceAndSwapChain(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, levels, 2, D3D11_SDK_VERSION,
                                               &sd, &g_swap, &g_device, &got, &g_ctx);
    if (FAILED(hr))
        hr = D3D11CreateDeviceAndSwapChain(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, levels, 2, D3D11_SDK_VERSION,
                                           &sd, &g_swap, &g_device, &got, &g_ctx);
    if (FAILED(hr)) return false;
    CreateRenderTarget();
    return true;
}

static void CleanupDevice()
{
    CleanupRenderTarget();
    if (g_swap) g_swap->Release();
    if (g_ctx) g_ctx->Release();
    if (g_device) g_device->Release();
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

static void ApplyStyle(float dpi)
{
    ImGuiStyle& s = ImGui::GetStyle();
    ImGui::StyleColorsDark();
    s.WindowRounding = 8; s.FrameRounding = 5; s.GrabRounding = 5; s.PopupRounding = 6; s.ChildRounding = 6;
    s.WindowBorderSize = 1; s.FramePadding = ImVec2(8, 4); s.ItemSpacing = ImVec2(8, 6);
    ImVec4* c = s.Colors;
    c[ImGuiCol_WindowBg]       = ImVec4(0.06f, 0.07f, 0.09f, 0.86f);
    c[ImGuiCol_Border]         = ImVec4(0.30f, 0.40f, 0.55f, 0.35f);
    c[ImGuiCol_TitleBg]        = ImVec4(0.08f, 0.10f, 0.14f, 0.95f);
    c[ImGuiCol_TitleBgActive]  = ImVec4(0.10f, 0.22f, 0.38f, 0.95f);
    c[ImGuiCol_FrameBg]        = ImVec4(0.14f, 0.16f, 0.20f, 0.90f);
    c[ImGuiCol_Header]         = ImVec4(0.16f, 0.36f, 0.62f, 0.55f);
    c[ImGuiCol_HeaderHovered]  = ImVec4(0.20f, 0.45f, 0.75f, 0.70f);
    c[ImGuiCol_Button]         = ImVec4(0.16f, 0.32f, 0.55f, 0.80f);
    c[ImGuiCol_ButtonHovered]  = ImVec4(0.22f, 0.42f, 0.70f, 0.90f);
    c[ImGuiCol_CheckMark]      = ImVec4(0.40f, 0.85f, 1.00f, 1.00f);
    c[ImGuiCol_SliderGrab]     = ImVec4(0.40f, 0.75f, 1.00f, 1.00f);
    s.ScaleAllSizes(dpi);
    s.FontScaleDpi = dpi;
}

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE, LPWSTR cmdLine, int)
{
    if (cmdLine && std::wcsstr(cmdLine, L"--selftest")) return RunSelfTest();

    ImGui_ImplWin32_EnableDpiAwareness();
    const float dpi = ImGui_ImplWin32_GetDpiScaleForMonitor(MonitorFromPoint(POINT{ 0, 0 }, MONITOR_DEFAULTTOPRIMARY));

    WNDCLASSEXW wc = { sizeof(wc), CS_CLASSDC, WndProc, 0, 0, inst, nullptr, LoadCursor(nullptr, IDC_ARROW), nullptr, nullptr, L"SimdShowcase", nullptr };
    RegisterClassExW(&wc);
    const std::string ver = SIMD_SHOWCASE_VERSION;
    const std::wstring title = L"SIMD Showcase v" + std::wstring(ver.begin(), ver.end()) + L" - MMX to AVX10 + GPU";
    HWND hwnd = CreateWindowW(wc.lpszClassName, title.c_str(), WS_OVERLAPPEDWINDOW,
                              80, 60, (int)(1600 * dpi), (int)(940 * dpi), nullptr, nullptr, inst, nullptr);
    if (!CreateDevice(hwnd)) { CleanupDevice(); return 1; }
    ShowWindow(hwnd, SW_SHOWDEFAULT);
    UpdateWindow(hwnd);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = "simd_showcase.ini";
    ApplyStyle(dpi);

    BadgeFonts fonts;
    fonts.ui = TryFont("C:\\Windows\\Fonts\\segoeui.ttf", 17.0f);
    if (!fonts.ui) io.Fonts->AddFontDefault();
    fonts.heavy = TryFont("C:\\Windows\\Fonts\\ariblk.ttf", 32.0f);
    fonts.impact = TryFont("C:\\Windows\\Fonts\\impact.ttf", 32.0f);
    if (!fonts.heavy) fonts.heavy = fonts.impact;

    ImGui_ImplWin32_Init(hwnd);
    ImGui_ImplDX11_Init(g_device, g_ctx);

    App app;
    app.Init(g_device, g_ctx, fonts);
    app.ApplyArgs(cmdLine);

    const std::wstring capturePath = ArgValue(cmdLine, L"--capture=");
    const std::wstring captureAt = ArgValue(cmdLine, L"--at=");
    const double captureSeconds = captureAt.empty() ? 3.0 : _wtof(captureAt.c_str());
    const ULONGLONG startTick = GetTickCount64();

    bool done = false;
    while (!done) {
        MSG msg;
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
            if (msg.message == WM_QUIT) done = true;
        }
        if (done) break;
        if (g_occluded && g_swap->Present(0, DXGI_PRESENT_TEST) == DXGI_STATUS_OCCLUDED) { Sleep(10); continue; }
        g_occluded = false;
        if (g_resizeW && g_resizeH) {
            CleanupRenderTarget();
            g_swap->ResizeBuffers(0, g_resizeW, g_resizeH, DXGI_FORMAT_UNKNOWN, 0);
            g_resizeW = g_resizeH = 0;
            CreateRenderTarget();
        }

        ImGui_ImplDX11_NewFrame();
        ImGui_ImplWin32_NewFrame();
        ImGui::NewFrame();
        app.Frame();
        ImGui::Render();

        const float clear[4] = { 0, 0, 0, 1 };
        g_ctx->OMSetRenderTargets(1, &g_rtv, nullptr);
        g_ctx->ClearRenderTargetView(g_rtv, clear);
        ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
        if (!capturePath.empty() && (GetTickCount64() - startTick) / 1000.0 >= captureSeconds) {
            SaveBackbufferPng(g_swap, g_device, g_ctx, capturePath);
            done = true;
        }
        g_occluded = g_swap->Present(1, 0) == DXGI_STATUS_OCCLUDED;
    }

    app.Shutdown();
    ImGui_ImplDX11_Shutdown();
    ImGui_ImplWin32_Shutdown();
    ImGui::DestroyContext();
    CleanupDevice();
    DestroyWindow(hwnd);
    UnregisterClassW(wc.lpszClassName, wc.hInstance);
    return 0;
}
