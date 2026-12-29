#pragma once

#include <windows.h>
#include <d3d11.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <string>

struct HdrDisplayInfo {
    bool hdrSupported = false;      // IDXGIOutput6::GetDesc1() -> DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020
    bool hdrActive = false;         // Swapchain running DXGI_FORMAT_R16G16B16A16_FLOAT + DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709
    float minNits = 0.0f;
    float maxNits = 250.0f;
    float maxFullFrameNits = 250.0f;
    float sdrWhiteNits = 200.0f;    // DisplayConfigGetDeviceInfo SDR white level (fallback 200.0f)
    std::string monitorName;
};

struct HdrConfig {
    bool enabled = false;           // User opt-in (Settings > General or --hdr)
    float peakNits = 600.0f;        // Clamped [200..2000], auto-seeded from monitor maxNits if > 250
    float paperWhiteNits = 200.0f;  // UI/SDR white level in nits [80..400]
    float highlightBoost = 1.35f;   // Smooth inverse-tonemap boost for bright specular/emissive pixels [1.0..2.5]
    bool dirty = false;             // Triggers swapchain ResizeBuffers / color-space update in main.cpp
};

namespace HdrOutput {

HdrDisplayInfo& Info();
HdrConfig& Config();

// Queries DXGI output capabilities and Windows DisplayConfig SDR white level for the monitor intersecting hwnd.
void QueryDisplay(HWND hwnd, IDXGISwapChain* swap);

// Registers the [HdrOutput][Settings] ImGui INI settings handler so HDR preferences persist cleanly.
void RegisterSettings();

// Applies --hdr CLI override for the current session without overwriting saved INI preference unless toggled.
void SetCliForced(bool on);

// Marks peakNits/enabled as explicitly adjusted by the user so auto-seeding won't overwrite it.
void MarkUserModified();

// Resets HDR configuration to defaults (respecting current monitor maxNits if > 250).
void ResetToDefaults();

} // namespace HdrOutput

class HdrCompositor {
public:
    // Ensures the offscreen R8G8B8A8_UNORM intermediate target and shaders match (width, height).
    bool EnsureSize(ID3D11Device* dev, UINT width, UINT height);

    ID3D11RenderTargetView* IntermediateRtv() const { return rtv_.Get(); }
    UINT Width() const { return width_; }
    UINT Height() const { return height_; }

    // Linearizes sRGB intermediate target, scales to calibrated paperWhiteNits / 80.0f,
    // and smoothly expands bright highlights (luma > 0.78) into scRGB FP16 output.
    void PresentToScRgb(ID3D11DeviceContext* ctx, ID3D11RenderTargetView* scRgbBackbuffer);

    // Releases size-dependent render target resources before IDXGISwapChain::ResizeBuffers.
    void ReleaseTargets();

    // Releases all D3D11 resources.
    void Shutdown();

private:
    bool EnsureShaders(ID3D11Device* dev);

    Microsoft::WRL::ComPtr<ID3D11Device> dev_;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> tex_;
    Microsoft::WRL::ComPtr<ID3D11RenderTargetView> rtv_;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> srv_;
    Microsoft::WRL::ComPtr<ID3D11VertexShader> vs_;
    Microsoft::WRL::ComPtr<ID3D11PixelShader> ps_;
    Microsoft::WRL::ComPtr<ID3D11Buffer> cb_;
    Microsoft::WRL::ComPtr<ID3D11SamplerState> samp_;
    Microsoft::WRL::ComPtr<ID3D11RasterizerState> rs_;
    UINT width_ = 0;
    UINT height_ = 0;
};
