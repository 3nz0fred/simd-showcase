#pragma once

#include <windows.h>
#include <d3d11.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <string>

enum class DisplayMode : int {
    Windowed = 0,
    Borderless = 1,
    Exclusive = 2
};

struct DisplayState {
    DisplayMode current = DisplayMode::Windowed;
    DisplayMode requested = DisplayMode::Windowed;
    bool dirty = false;
    bool cliForced = false;
};

struct HdrDisplayInfo {
    bool monitorHdrCapable = false; // Monitor hardware supports HDR (even if Windows HDR is currently off)
    bool hdrSupported = false;      // Fresh DXGIOutput6 + DisplayConfig advanced color currently active
    bool hdrActive = false;         // Swapchain running DXGI_FORMAT_R16G16B16A16_FLOAT + DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709
    float minNits = 0.0f;
    float maxNits = 250.0f;
    float maxFullFrameNits = 250.0f;
    float sdrWhiteNits = 200.0f;    // DisplayConfigGetDeviceInfo SDR white level (fallback 200.0f)
    std::string monitorName;
};

struct HdrConfig {
    bool enabled = true;            // Enabled by default (Settings > General or --hdr)
    float peakNits = 600.0f;        // Clamped [200..2000], auto-seeded from monitor maxNits if > 250
    float paperWhiteNits = 200.0f;  // UI/SDR white level in nits [80..400]
    float highlightBoost = 1.35f;   // Smooth inverse-tonemap boost for bright specular/emissive pixels [1.0..2.5]
    bool dirty = false;             // Triggers swapchain ResizeBuffers / color-space update in main.cpp
};

namespace HdrOutput {

HdrDisplayInfo& Info();
HdrConfig& Config();
DisplayState& Display();
DisplayMode& DisplayModeState();
DisplayMode CurrentDisplayMode();

// Requests a display mode transition (Windowed / Borderless / Exclusive) to be applied in main.cpp.
void RequestDisplayMode(DisplayMode mode, bool markUserModified = true);

// Applies --borderless or --fullscreen CLI override without overwriting saved INI preference unless changed.
void SetDisplayCliForced(DisplayMode mode);

// Queries DXGI output capabilities and Windows DisplayConfig SDR white / advanced color state for hwnd.
void QueryDisplay(HWND hwnd, IDXGISwapChain* swap);

// Automatically toggles Windows OS HDR (DISPLAYCONFIG_DEVICE_INFO_SET_ADVANCED_COLOR_STATE)
// for hwnd's monitor when the monitor is HDR-capable. Remembers the original OS state on first change.
bool SetOsHdrEnabled(HWND hwnd, bool enable);

// Restores the monitor's original Windows OS HDR state on app exit if this session changed it.
void RestoreOsHdrOnExit();

// Registers the [HdrOutput][Settings] ImGui INI settings handler so HDR and display preferences persist cleanly.
void RegisterSettings();

// Applies --hdr CLI override for the current session without overwriting saved INI preference unless toggled.
void SetCliForced(bool on);

// Marks peakNits/enabled as explicitly adjusted by the user so auto-seeding won't overwrite it.
void MarkUserModified();

// Marks paperWhiteNits as manually adjusted by the user so Windows SDR brightness auto-sync stops overwriting it.
void MarkPaperWhiteUserModified();
bool IsPaperWhiteUserModified();

// Resets HDR and display configuration to defaults (respecting current monitor maxNits / sdrWhiteNits).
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
