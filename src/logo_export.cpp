// --rendericon=<dir>: renders the logo offscreen (D3D11 + Dear ImGui) at every icon size, writes logo-<N>.png
// for each plus a multi-image app.ico (PNG-compressed entries), with a transparent background.
#include <windows.h>
#include <d3d11.h>
#include <wincodec.h>
#include <wrl/client.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "imgui.h"
#include "imgui_impl_dx11.h"
#include "logo.h"

namespace {

using Microsoft::WRL::ComPtr;

bool WritePng(const std::wstring& path, int w, int h, const std::vector<uint8_t>& bgra)
{
    ComPtr<IWICImagingFactory> f;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&f))) || !f)
        return false;
    ComPtr<IWICStream> s;
    ComPtr<IWICBitmapEncoder> enc;
    ComPtr<IWICBitmapFrameEncode> fr;
    if (FAILED(f->CreateStream(&s)) || !s ||
        FAILED(s->InitializeFromFilename(path.c_str(), GENERIC_WRITE)) ||
        FAILED(f->CreateEncoder(GUID_ContainerFormatPng, nullptr, &enc)) || !enc ||
        FAILED(enc->Initialize(s.Get(), WICBitmapEncoderNoCache)) ||
        FAILED(enc->CreateNewFrame(&fr, nullptr)) || !fr ||
        FAILED(fr->Initialize(nullptr)))
        return false;
    WICPixelFormatGUID fmt = GUID_WICPixelFormat32bppBGRA;   // straight (non-premultiplied) alpha
    return SUCCEEDED(fr->SetSize((UINT)w, (UINT)h)) &&
           SUCCEEDED(fr->SetPixelFormat(&fmt)) &&
           IsEqualGUID(fmt, GUID_WICPixelFormat32bppBGRA) &&
           SUCCEEDED(fr->WritePixels((UINT)h, (UINT)w * 4, (UINT)bgra.size(), const_cast<BYTE*>(bgra.data()))) &&
           SUCCEEDED(fr->Commit()) && SUCCEEDED(enc->Commit());
}

std::vector<uint8_t> ReadFile(const std::wstring& path)
{
    std::vector<uint8_t> d;
    FILE* fp = nullptr;
    if (_wfopen_s(&fp, path.c_str(), L"rb") == 0 && fp) {
        if (fseek(fp, 0, SEEK_END) == 0) {
            const long n = ftell(fp);
            if (n > 0 && fseek(fp, 0, SEEK_SET) == 0) {
                d.resize((size_t)n);
                if (fread(d.data(), 1, (size_t)n, fp) != (size_t)n) d.clear();
            }
        }
        fclose(fp);
    }
    return d;
}

#pragma pack(push, 1)
struct IconDir { uint16_t reserved, type, count; };
struct IconEntry { uint8_t w, h, colors, reserved; uint16_t planes, bpp; uint32_t bytes, offset; };
#pragma pack(pop)

} // namespace

int RenderLogoIcons(const wchar_t* dirArg)
{
    std::wstring dir = dirArg ? dirArg : L".";
    if (dir.size() >= 2 && dir.front() == L'"' && dir.back() == L'"') dir = dir.substr(1, dir.size() - 2);
    while (!dir.empty() && (dir.back() == L'\\' || dir.back() == L'/' || dir.back() == L'"')) dir.pop_back();
    if (dir.empty()) dir = L".";
    CreateDirectoryW(dir.c_str(), nullptr);
    const HRESULT hrCo = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    struct CoInitGuard {
        HRESULT hr;
        ~CoInitGuard() { if (SUCCEEDED(hr)) CoUninitialize(); }
    } coGuard{ hrCo };

    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    const D3D_FEATURE_LEVEL levels[] = { D3D_FEATURE_LEVEL_11_0 };
    HRESULT hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, levels, 1, D3D11_SDK_VERSION, &dev, nullptr, &ctx);
    if (FAILED(hr)) hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, levels, 1, D3D11_SDK_VERSION, &dev, nullptr, &ctx);
    if (FAILED(hr) || !dev || !ctx) return 1;

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    ImGui_ImplDX11_Init(dev.Get(), ctx.Get());

    const int sizes[] = { 16, 20, 24, 32, 40, 48, 64, 128, 256, 1024 };
    struct Img { int n; std::wstring file; };
    std::vector<Img> icoImgs;
    int rc = 0;

    for (const int N : sizes) {
        const int ss = N <= 64 ? 4 : (N <= 256 ? 2 : 1);   // supersample small sizes for clean edges
        const int R = N * ss;

        D3D11_TEXTURE2D_DESC td = {};
        td.Width = td.Height = (UINT)R; td.MipLevels = td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R8G8B8A8_UNORM; td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT; td.BindFlags = D3D11_BIND_RENDER_TARGET;
        ComPtr<ID3D11Texture2D> rt, st;
        ComPtr<ID3D11RenderTargetView> rtv;
        dev->CreateTexture2D(&td, nullptr, &rt);
        td.Usage = D3D11_USAGE_STAGING; td.BindFlags = 0; td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        dev->CreateTexture2D(&td, nullptr, &st);
        if (!rt || !st || FAILED(dev->CreateRenderTargetView(rt.Get(), nullptr, &rtv))) { rc = 2; break; }

        io.DisplaySize = ImVec2((float)R, (float)R);
        io.DeltaTime = 1.0f / 60.0f;
        ImGui_ImplDX11_NewFrame();
        ImGui::NewFrame();
        DrawAppLogo(ImGui::GetBackgroundDrawList(), ImVec2(R * 0.5f, R * 0.5f), (float)R, 0.0f, AppLogoDetailForPixels((float)N));
        ImGui::Render();

        const float clear[4] = { 0, 0, 0, 0 };
        ID3D11RenderTargetView* rtvs[] = { rtv.Get() };
        ctx->OMSetRenderTargets(1, rtvs, nullptr);
        ctx->ClearRenderTargetView(rtv.Get(), clear);
        ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
        ctx->CopyResource(st.Get(), rt.Get());

        D3D11_MAPPED_SUBRESOURCE m;
        if (FAILED(ctx->Map(st.Get(), 0, D3D11_MAP_READ, 0, &m))) { rc = 3; break; }
        // ImGui blends into a cleared (0,0,0,0) target, so colour is premultiplied by alpha: box-filter down, then un-premultiply.
        std::vector<uint8_t> out((size_t)N * N * 4);
        for (int y = 0; y < N; ++y)
            for (int x = 0; x < N; ++x) {
                int sum[4] = { 0, 0, 0, 0 };
                for (int j = 0; j < ss; ++j)
                    for (int i = 0; i < ss; ++i) {
                        const uint8_t* p = (const uint8_t*)m.pData + (size_t)(y * ss + j) * m.RowPitch + (size_t)(x * ss + i) * 4;
                        for (int k = 0; k < 4; ++k) sum[k] += p[k];
                    }
                const int cnt = ss * ss;
                const int a = (sum[3] + cnt / 2) / cnt;
                uint8_t* o = &out[((size_t)y * N + x) * 4];
                for (int k = 0; k < 3; ++k) {
                    const float v = sum[3] ? (float)sum[k] * 255.0f / (float)sum[3] : 0.0f;
                    o[k == 0 ? 2 : (k == 2 ? 0 : 1)] = (uint8_t)(v > 255.0f ? 255.0f : (v < 0.0f ? 0.0f : v + 0.5f));   // RGBA -> BGRA
                }
                o[3] = (uint8_t)a;
            }
        ctx->Unmap(st.Get(), 0);

        const std::wstring file = dir + L"\\logo-" + std::to_wstring(N) + L".png";
        if (!WritePng(file, N, N, out)) { rc = 4; break; }
        if (N <= 256) icoImgs.push_back({ N, file });
    }

    ImGui_ImplDX11_Shutdown();
    ImGui::DestroyContext();
    ctx.Reset();
    dev.Reset();
    if (rc) return rc;

    // Pack the PNGs into app.ico.
    std::vector<std::vector<uint8_t>> blobs;
    for (const Img& im : icoImgs) {
        blobs.push_back(ReadFile(im.file));
        if (blobs.back().empty()) return 5;
    }
    std::vector<uint8_t> ico(sizeof(IconDir) + sizeof(IconEntry) * icoImgs.size());
    IconDir hdr = { 0, 1, (uint16_t)icoImgs.size() };
    std::memcpy(ico.data(), &hdr, sizeof(hdr));
    uint32_t off = (uint32_t)ico.size();
    for (size_t i = 0; i < icoImgs.size(); ++i) {
        const int n = icoImgs[i].n;
        IconEntry e = { (uint8_t)(n >= 256 ? 0 : n), (uint8_t)(n >= 256 ? 0 : n), 0, 0, 1, 32, (uint32_t)blobs[i].size(), off };
        std::memcpy(ico.data() + sizeof(IconDir) + sizeof(IconEntry) * i, &e, sizeof(e));
        off += (uint32_t)blobs[i].size();
    }
    for (const auto& b : blobs) ico.insert(ico.end(), b.begin(), b.end());
    FILE* fp = nullptr;
    if (_wfopen_s(&fp, (dir + L"\\app.ico").c_str(), L"wb") != 0 || !fp) return 5;
    const size_t written = fwrite(ico.data(), 1, ico.size(), fp);
    fclose(fp);
    if (written != ico.size()) return 5;
    return 0;
}
