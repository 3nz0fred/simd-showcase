#include "hdr_output.h"

#include <wingdi.h>
#include <d3dcompiler.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#include "imgui.h"
#include "imgui_internal.h"
#include "shader_cache.h"

using Microsoft::WRL::ComPtr;

namespace {

HdrDisplayInfo g_info;
HdrConfig g_config;
DisplayState g_display;
bool g_userModified = false;
bool g_paperWhiteUserModified = false;
bool g_cliForced = false;
bool g_savedEnabled = true;
bool g_osHdrSaved = false;
bool g_initialOsHdrEnabled = false;
bool g_osHdrChangedByApp = false;
LUID g_osHdrAdapterId = {};
UINT32 g_osHdrTargetId = 0;
DisplayMode g_savedDisplayMode = DisplayMode::Windowed;
DisplayMode g_cliDisplayMode = DisplayMode::Windowed;

struct DisplayConfigDetails {
    float sdrWhiteNits = 200.0f;
    std::string friendlyName;
    bool hasAdvColor = false;
    bool advColorSupported = false;
    bool advColorEnabled = false;
    bool advColorForceDisabled = false;
    bool wideColorEnforced = false;
    bool hasAdvColor2 = false;
    bool adv2HdrActive = false;
};

std::string WideToUtf8(const wchar_t* w)
{
    if (!w || !*w) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string out(static_cast<size_t>(n) - 1, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, out.data(), n, nullptr, nullptr);
    return out;
}

DisplayConfigDetails QueryDisplayConfigDetails(const wchar_t* gdiDeviceName)
{
    DisplayConfigDetails details;
    if (!gdiDeviceName || !*gdiDeviceName) return details;

    UINT32 pathCount = 0;
    UINT32 modeCount = 0;
    if (GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &pathCount, &modeCount) != ERROR_SUCCESS || pathCount == 0) {
        return details;
    }

    std::vector<DISPLAYCONFIG_PATH_INFO> paths(pathCount);
    std::vector<DISPLAYCONFIG_MODE_INFO> modes(modeCount);
    if (QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &pathCount, paths.data(), &modeCount, modes.data(), nullptr) != ERROR_SUCCESS) {
        return details;
    }

    for (UINT32 i = 0; i < pathCount; ++i) {
        const auto& path = paths[i];
        DISPLAYCONFIG_SOURCE_DEVICE_NAME srcName = {};
        srcName.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME;
        srcName.header.size = sizeof(srcName);
        srcName.header.adapterId = path.sourceInfo.adapterId;
        srcName.header.id = path.sourceInfo.id;
        if (DisplayConfigGetDeviceInfo(&srcName.header) != ERROR_SUCCESS) continue;
        if (std::wcscmp(srcName.viewGdiDeviceName, gdiDeviceName) != 0) continue;

        DISPLAYCONFIG_TARGET_DEVICE_NAME tgtName = {};
        tgtName.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_TARGET_NAME;
        tgtName.header.size = sizeof(tgtName);
        tgtName.header.adapterId = path.targetInfo.adapterId;
        tgtName.header.id = path.targetInfo.id;
        if (DisplayConfigGetDeviceInfo(&tgtName.header) == ERROR_SUCCESS && tgtName.monitorFriendlyDeviceName[0]) {
            details.friendlyName = WideToUtf8(tgtName.monitorFriendlyDeviceName);
        }

        DISPLAYCONFIG_SDR_WHITE_LEVEL sdrLevel = {};
        sdrLevel.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL;
        sdrLevel.header.size = sizeof(sdrLevel);
        sdrLevel.header.adapterId = path.targetInfo.adapterId;
        sdrLevel.header.id = path.targetInfo.id;
        if (DisplayConfigGetDeviceInfo(&sdrLevel.header) == ERROR_SUCCESS && sdrLevel.SDRWhiteLevel > 0) {
            const float nits = static_cast<float>(sdrLevel.SDRWhiteLevel) * 80.0f / 1000.0f;
            details.sdrWhiteNits = std::clamp(nits, 80.0f, 400.0f);
        }

        DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO adv = {};
        adv.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO;
        adv.header.size = sizeof(adv);
        adv.header.adapterId = path.targetInfo.adapterId;
        adv.header.id = path.targetInfo.id;
        if (DisplayConfigGetDeviceInfo(&adv.header) == ERROR_SUCCESS) {
            details.hasAdvColor = true;
            details.advColorSupported = (adv.advancedColorSupported != 0);
            details.advColorEnabled = (adv.advancedColorEnabled != 0);
            details.advColorForceDisabled = (adv.advancedColorForceDisabled != 0);
            details.wideColorEnforced = (adv.wideColorEnforced != 0);
        }

#ifdef DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO_2
        DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO_2 adv2 = {};
        adv2.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO_2;
        adv2.header.size = sizeof(adv2);
        adv2.header.adapterId = path.targetInfo.adapterId;
        adv2.header.id = path.targetInfo.id;
        if (DisplayConfigGetDeviceInfo(&adv2.header) == ERROR_SUCCESS) {
            details.hasAdvColor2 = true;
            details.adv2HdrActive = (adv2.activeColorMode == DISPLAYCONFIG_ADVANCED_COLOR_MODE_HDR);
        }
#endif
        return details;
    }
    return details;
}

ComPtr<IDXGIOutput6> FindOutputForMonitor(HMONITOR hmon, IDXGISwapChain* swap)
{
    // Always create a fresh IDXGIFactory6 first so live Win+Alt+B toggles are never masked by
    // stale SDR state cached on the swapchain's creation-time factory.
    ComPtr<IDXGIFactory6> factory6;
    if (SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory6))) && factory6) {
        ComPtr<IDXGIOutput6> fallback;
        for (UINT ai = 0;; ++ai) {
            ComPtr<IDXGIAdapter1> adapter;
            if (factory6->EnumAdapters1(ai, &adapter) == DXGI_ERROR_NOT_FOUND) break;
            if (!adapter) continue;
            for (UINT oi = 0;; ++oi) {
                ComPtr<IDXGIOutput> output;
                if (adapter->EnumOutputs(oi, &output) == DXGI_ERROR_NOT_FOUND) break;
                if (!output) continue;
                ComPtr<IDXGIOutput6> out6;
                if (FAILED(output.As(&out6)) || !out6) continue;
                DXGI_OUTPUT_DESC1 d1 = {};
                if (FAILED(out6->GetDesc1(&d1))) continue;
                if (!fallback) fallback = out6;
                if (hmon && d1.Monitor == hmon) return out6;
            }
        }
        if (fallback) return fallback;
    }

    if (swap) {
        ComPtr<IDXGIOutput> containing;
        if (SUCCEEDED(swap->GetContainingOutput(&containing)) && containing) {
            ComPtr<IDXGIOutput6> out6;
            if (SUCCEEDED(containing.As(&out6)) && out6) {
                DXGI_OUTPUT_DESC1 d1 = {};
                if (SUCCEEDED(out6->GetDesc1(&d1)) && (!hmon || d1.Monitor == hmon)) {
                    return out6;
                }
            }
        }
    }
    return nullptr;
}

void* HdrIniReadOpen(ImGuiContext*, ImGuiSettingsHandler*, const char* name)
{
    return std::strcmp(name, "Settings") == 0 ? reinterpret_cast<void*>(1) : nullptr;
}

void HdrIniReadLine(ImGuiContext*, ImGuiSettingsHandler*, void* entry, const char* line)
{
    if (!entry || !line) return;
    int enabledInt = 0;
    int displayModeInt = 0;
    int pwUserModInt = 0;
    float f = 0.0f;
    if (sscanf_s(line, "DisplayMode=%d", &displayModeInt) == 1) {
        g_savedDisplayMode = static_cast<DisplayMode>(std::clamp(displayModeInt, 0, 2));
        if (!g_display.cliForced) {
            g_display.requested = g_savedDisplayMode;
        }
    } else if (sscanf_s(line, "HdrEnabled=%d", &enabledInt) == 1) {
        g_savedEnabled = (enabledInt != 0);
        if (!g_cliForced) {
            g_config.enabled = g_savedEnabled;
        }
        g_userModified = true;
    } else if (sscanf_s(line, "HdrPeakNits=%f", &f) == 1) {
        g_config.peakNits = std::clamp(f, 200.0f, 2000.0f);
        g_userModified = true;
    } else if (sscanf_s(line, "HdrPaperWhiteUserModified=%d", &pwUserModInt) == 1) {
        g_paperWhiteUserModified = (pwUserModInt != 0);
    } else if (sscanf_s(line, "HdrPaperWhiteNits=%f", &f) == 1) {
        g_config.paperWhiteNits = std::clamp(f, 80.0f, 400.0f);
    } else if (sscanf_s(line, "HdrHighlightBoost=%f", &f) == 1) {
        g_config.highlightBoost = std::clamp(f, 1.0f, 2.5f);
    }
}

void HdrIniApplyAll(ImGuiContext*, ImGuiSettingsHandler*)
{
    if (g_cliForced) {
        g_config.enabled = true;
    }
    if (!g_paperWhiteUserModified) {
        g_config.paperWhiteNits = std::clamp(g_info.sdrWhiteNits, 80.0f, 400.0f);
    }
    const bool wantActive = g_config.enabled && g_info.hdrSupported;
    if (wantActive != g_info.hdrActive) {
        g_config.dirty = true;
    }
    if (g_display.cliForced) {
        g_display.requested = g_cliDisplayMode;
    }
    if (g_display.requested != g_display.current) {
        g_display.dirty = true;
    }
}

void HdrIniWriteAll(ImGuiContext*, ImGuiSettingsHandler* h, ImGuiTextBuffer* out)
{
    const bool persistEnabled = g_cliForced ? g_savedEnabled : g_config.enabled;
    const DisplayMode persistMode = g_display.cliForced ? g_savedDisplayMode : g_display.requested;
    out->appendf("[%s][Settings]\n", h->TypeName);
    out->appendf("DisplayMode=%d\n", static_cast<int>(persistMode));
    out->appendf("HdrEnabled=%d\n", persistEnabled ? 1 : 0);
    out->appendf("HdrPeakNits=%.1f\n", std::clamp(g_config.peakNits, 200.0f, 2000.0f));
    out->appendf("HdrPaperWhiteUserModified=%d\n", g_paperWhiteUserModified ? 1 : 0);
    out->appendf("HdrPaperWhiteNits=%.1f\n", std::clamp(g_config.paperWhiteNits, 80.0f, 400.0f));
    out->appendf("HdrHighlightBoost=%.2f\n\n", std::clamp(g_config.highlightBoost, 1.0f, 2.5f));
}

const char* kHdrCompositorHlsl = R"(
Texture2D<float4> srcTex : register(t0);
SamplerState sampLinear : register(s0);

cbuffer HdrConstants : register(b0) {
    float paperWhiteNits;
    float peakNits;
    float maxMonitorNits;
    float highlightBoost;
};

struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

VSOut VSMain(uint id : SV_VertexID) {
    VSOut o;
    o.uv = float2((id << 1) & 2, id & 2);
    o.pos = float4(o.uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return o;
}

float3 SrgbToLinear(float3 c) {
    c = saturate(c);
    float3 lo = c / 12.92;
    float3 hi = pow((c + 0.055) / 1.055, 2.4);
    return lerp(lo, hi, step(0.04045, c));
}

float4 PSMain(VSOut i) : SV_Target {
    float4 srgb = srcTex.SampleLevel(sampLinear, i.uv, 0);
    srgb.rgb = isfinite(srgb.rgb) ? saturate(srgb.rgb) : float3(0.0, 0.0, 0.0);
    float3 lin = SrgbToLinear(srgb.rgb);

    // Windows scRGB defines 1.0 == 80 nits. Calibrate SDR/UI paper white accurately
    // and ensure peakScale never exceeds maxAllowedNits / 80.0 (zero DWM clipping).
    float paperNits = clamp(paperWhiteNits, 80.0, 400.0);
    float paperScale = paperNits / 80.0;
    float maxAllowedNits = max(paperNits, min(peakNits, maxMonitorNits));
    float peakScale = maxAllowedNits / 80.0;

    // highlightBoost (1.0..2.5) lowers the soft-knee threshold and increases highlight curve steepness.
    float boostNorm = saturate((clamp(highlightBoost, 1.0, 2.5) - 1.0) / 1.5);
    float kneeStart = lerp(0.82, 0.55, boostNorm);
    float luma = dot(lin, float3(0.2126, 0.7152, 0.0722));
    float t = saturate((luma - kneeStart) / max(1.0 - kneeStart, 1e-4));
    float s = t * t * (3.0 - 2.0 * t);
    float inv = 1.0 - s;
    float knee = lerp(s, 1.0 - inv * inv * inv, boostNorm);
    float scale = lerp(paperScale, peakScale, knee);

    float3 outRgb = lin * scale;
    float outLuma = dot(outRgb, float3(0.2126, 0.7152, 0.0722));
    float maxChan = max(outRgb.r, max(outRgb.g, outRgb.b));
    float bound = max(outLuma, maxChan);
    if (bound > peakScale && bound > 1e-6) {
        outRgb *= peakScale / bound;
    }
    outRgb = clamp(outRgb, 0.0, peakScale);
    return float4(outRgb, 1.0);
}
)";

struct HdrCbData {
    float paperWhiteNits;
    float peakNits;
    float maxMonitorNits;
    float highlightBoost;
};

} // namespace

namespace HdrOutput {

HdrDisplayInfo& Info() { return g_info; }
HdrConfig& Config() { return g_config; }
DisplayState& Display() { return g_display; }
DisplayMode& DisplayModeState() { return g_display.requested; }
DisplayMode CurrentDisplayMode() { return g_display.current; }

void RequestDisplayMode(DisplayMode mode, bool markUserModified)
{
    if (markUserModified) {
        g_display.cliForced = false;
        g_savedDisplayMode = mode;
        if (ImGui::GetCurrentContext()) {
            ImGui::MarkIniSettingsDirty();
        }
    }
    g_display.requested = mode;
    if (g_display.requested != g_display.current) {
        g_display.dirty = true;
    }
}

void SetDisplayCliForced(DisplayMode mode)
{
    g_display.cliForced = true;
    g_cliDisplayMode = mode;
    g_display.requested = mode;
    if (g_display.requested != g_display.current) {
        g_display.dirty = true;
    }
}

void QueryDisplay(HWND hwnd, IDXGISwapChain* swap)
{
    const HMONITOR hmon = hwnd
        ? MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)
        : MonitorFromPoint(POINT{ 0, 0 }, MONITOR_DEFAULTTOPRIMARY);

    MONITORINFOEXW mi = {};
    mi.cbSize = sizeof(mi);
    const bool hasMonInfo = hmon && GetMonitorInfoW(hmon, &mi);

    HdrDisplayInfo next;
    next.hdrActive = g_info.hdrActive;

    bool dxgiHdr = false;
    bool hasOut6 = false;
    if (ComPtr<IDXGIOutput6> out6 = FindOutputForMonitor(hmon, swap)) {
        DXGI_OUTPUT_DESC1 d1 = {};
        if (SUCCEEDED(out6->GetDesc1(&d1))) {
            hasOut6 = true;
            dxgiHdr = (d1.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020);
            next.minNits = d1.MinLuminance;
            next.maxNits = (d1.MaxLuminance > 1.0f) ? d1.MaxLuminance : 250.0f;
            next.maxFullFrameNits = (d1.MaxFullFrameLuminance > 1.0f) ? d1.MaxFullFrameLuminance : next.maxNits;
            if (d1.DeviceName[0]) next.monitorName = WideToUtf8(d1.DeviceName);
        }
    }

    const wchar_t* gdiDev = hasMonInfo ? mi.szDevice : nullptr;
    DisplayConfigDetails dc = QueryDisplayConfigDetails(gdiDev);
    next.sdrWhiteNits = dc.sdrWhiteNits;

    next.monitorHdrCapable = (dc.hasAdvColor && dc.advColorSupported && !dc.advColorForceDisabled) || dxgiHdr;
    if (dc.hasAdvColor2) {
        next.hdrSupported = dc.adv2HdrActive;
    } else if (dc.hasAdvColor) {
        const bool dcHdr = dc.advColorSupported && dc.advColorEnabled && !dc.advColorForceDisabled;
        next.hdrSupported = dcHdr && (dxgiHdr || !hasOut6 || !dc.wideColorEnforced);
    } else {
        next.hdrSupported = dxgiHdr;
    }

    if (dc.friendlyName.empty() && gdiDev && *gdiDev) {
        DISPLAY_DEVICEW dd = {};
        dd.cb = sizeof(dd);
        if (EnumDisplayDevicesW(gdiDev, 0, &dd, 0) && dd.DeviceString[0]) {
            dc.friendlyName = WideToUtf8(dd.DeviceString);
        }
    }
    if (!dc.friendlyName.empty()) {
        next.monitorName = std::move(dc.friendlyName);
    }

    if (!g_userModified && next.maxNits > 250.0f) {
        g_config.peakNits = std::clamp(next.maxNits, 200.0f, 2000.0f);
    }
    if (!g_paperWhiteUserModified) {
        g_config.paperWhiteNits = std::clamp(next.sdrWhiteNits, 80.0f, 400.0f);
    }

    if ((g_config.enabled && (next.hdrSupported || next.monitorHdrCapable) && !next.hdrActive) ||
        (!g_config.enabled && (next.hdrActive || next.hdrSupported))) {
        g_config.dirty = true;
    }

    g_info = std::move(next);
}

bool SetOsHdrEnabled(HWND hwnd, bool enable)
{
    const HMONITOR hmon = hwnd
        ? MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)
        : MonitorFromPoint(POINT{ 0, 0 }, MONITOR_DEFAULTTOPRIMARY);
    MONITORINFOEXW mi = {};
    mi.cbSize = sizeof(mi);
    if (!hmon || !GetMonitorInfoW(hmon, &mi) || !mi.szDevice[0]) return false;

    UINT32 pathCount = 0, modeCount = 0;
    if (GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &pathCount, &modeCount) != ERROR_SUCCESS || pathCount == 0) {
        return false;
    }
    std::vector<DISPLAYCONFIG_PATH_INFO> paths(pathCount);
    std::vector<DISPLAYCONFIG_MODE_INFO> modes(modeCount);
    if (QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &pathCount, paths.data(), &modeCount, modes.data(), nullptr) != ERROR_SUCCESS) {
        return false;
    }

    for (UINT32 i = 0; i < pathCount; ++i) {
        const auto& path = paths[i];
        DISPLAYCONFIG_SOURCE_DEVICE_NAME srcName = {};
        srcName.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME;
        srcName.header.size = sizeof(srcName);
        srcName.header.adapterId = path.sourceInfo.adapterId;
        srcName.header.id = path.sourceInfo.id;
        if (DisplayConfigGetDeviceInfo(&srcName.header) != ERROR_SUCCESS) continue;
        if (std::wcscmp(srcName.viewGdiDeviceName, mi.szDevice) != 0) continue;

        DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO adv = {};
        adv.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO;
        adv.header.size = sizeof(adv);
        adv.header.adapterId = path.targetInfo.adapterId;
        adv.header.id = path.targetInfo.id;
        if (DisplayConfigGetDeviceInfo(&adv.header) != ERROR_SUCCESS) return false;
        if (!adv.advancedColorSupported || adv.advancedColorForceDisabled) return false;

        const bool currentlyOn = (adv.advancedColorEnabled != 0);
        if (!g_osHdrSaved) {
            g_osHdrSaved = true;
            g_initialOsHdrEnabled = currentlyOn;
            g_osHdrAdapterId = path.targetInfo.adapterId;
            g_osHdrTargetId = path.targetInfo.id;
        }
        if (currentlyOn == enable) return true;

        DISPLAYCONFIG_SET_ADVANCED_COLOR_STATE setAdv = {};
        setAdv.header.type = DISPLAYCONFIG_DEVICE_INFO_SET_ADVANCED_COLOR_STATE;
        setAdv.header.size = sizeof(setAdv);
        setAdv.header.adapterId = path.targetInfo.adapterId;
        setAdv.header.id = path.targetInfo.id;
        setAdv.enableAdvancedColor = enable ? 1u : 0u;
        if (DisplayConfigSetDeviceInfo(&setAdv.header) == ERROR_SUCCESS) {
            g_osHdrChangedByApp = true;
            return true;
        }
        return false;
    }
    return false;
}

void RestoreOsHdrOnExit()
{
    if (!g_osHdrSaved || !g_osHdrChangedByApp) return;

    DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO adv = {};
    adv.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO;
    adv.header.size = sizeof(adv);
    adv.header.adapterId = g_osHdrAdapterId;
    adv.header.id = g_osHdrTargetId;
    if (DisplayConfigGetDeviceInfo(&adv.header) != ERROR_SUCCESS) return;
    if (!adv.advancedColorSupported || adv.advancedColorForceDisabled) return;

    const bool currentlyOn = (adv.advancedColorEnabled != 0);
    if (currentlyOn == g_initialOsHdrEnabled) return;

    DISPLAYCONFIG_SET_ADVANCED_COLOR_STATE setAdv = {};
    setAdv.header.type = DISPLAYCONFIG_DEVICE_INFO_SET_ADVANCED_COLOR_STATE;
    setAdv.header.size = sizeof(setAdv);
    setAdv.header.adapterId = g_osHdrAdapterId;
    setAdv.header.id = g_osHdrTargetId;
    setAdv.enableAdvancedColor = g_initialOsHdrEnabled ? 1u : 0u;
    DisplayConfigSetDeviceInfo(&setAdv.header);
}

void RegisterSettings()
{
    if (!ImGui::GetCurrentContext()) return;
    if (ImGui::FindSettingsHandler("HdrOutput")) return;
    ImGuiSettingsHandler h;
    h.TypeName = "HdrOutput";
    h.TypeHash = ImHashStr("HdrOutput");
    h.ReadOpenFn = HdrIniReadOpen;
    h.ReadLineFn = HdrIniReadLine;
    h.ApplyAllFn = HdrIniApplyAll;
    h.WriteAllFn = HdrIniWriteAll;
    ImGui::AddSettingsHandler(&h);
}

void SetCliForced(bool on)
{
    g_cliForced = on;
    if (on) {
        g_config.enabled = true;
        g_config.dirty = true;
    }
}

void MarkUserModified()
{
    g_userModified = true;
    g_cliForced = false;
    g_savedEnabled = g_config.enabled;
}

void MarkPaperWhiteUserModified()
{
    g_paperWhiteUserModified = true;
}

bool IsPaperWhiteUserModified()
{
    return g_paperWhiteUserModified;
}

void ResetToDefaults()
{
    const bool wasActive = g_info.hdrActive;
    g_cliForced = false;
    g_userModified = false;
    g_paperWhiteUserModified = false;
    g_savedEnabled = true;
    g_config = HdrConfig{};
    if (g_info.maxNits > 250.0f) {
        g_config.peakNits = std::clamp(g_info.maxNits, 200.0f, 2000.0f);
    }
    g_config.paperWhiteNits = std::clamp(g_info.sdrWhiteNits, 80.0f, 400.0f);
    const bool wantActive = g_config.enabled && g_info.hdrSupported;
    if (wantActive != wasActive) {
        g_config.dirty = true;
    }
    RequestDisplayMode(DisplayMode::Windowed, true);
}

} // namespace HdrOutput

bool HdrCompositor::EnsureShaders(ID3D11Device* dev)
{
    if (vs_ && ps_ && cb_ && samp_ && rs_) return true;

    ComPtr<ID3DBlob> vsBlob, psBlob, err;
    const size_t srcLen = std::strlen(kHdrCompositorHlsl);
    if (FAILED(ShaderCache::CompileHlsl(kHdrCompositorHlsl, srcLen, "hdr_compositor.hlsl", "VSMain", "vs_5_0",
                                        D3DCOMPILE_OPTIMIZATION_LEVEL3, &vsBlob, &err)) || !vsBlob) {
        if (err) OutputDebugStringA(static_cast<const char*>(err->GetBufferPointer()));
        return false;
    }
    err.Reset();
    if (FAILED(ShaderCache::CompileHlsl(kHdrCompositorHlsl, srcLen, "hdr_compositor.hlsl", "PSMain", "ps_5_0",
                                        D3DCOMPILE_OPTIMIZATION_LEVEL3, &psBlob, &err)) || !psBlob) {
        if (err) OutputDebugStringA(static_cast<const char*>(err->GetBufferPointer()));
        return false;
    }

    if (FAILED(dev->CreateVertexShader(vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), nullptr, &vs_)) || !vs_) {
        return false;
    }
    if (FAILED(dev->CreatePixelShader(psBlob->GetBufferPointer(), psBlob->GetBufferSize(), nullptr, &ps_)) || !ps_) {
        return false;
    }

    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = sizeof(HdrCbData);
    bd.Usage = D3D11_USAGE_DYNAMIC;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(dev->CreateBuffer(&bd, nullptr, &cb_)) || !cb_) return false;

    D3D11_SAMPLER_DESC sd = {};
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
    sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    sd.MaxLOD = D3D11_FLOAT32_MAX;
    if (FAILED(dev->CreateSamplerState(&sd, &samp_)) || !samp_) return false;

    D3D11_RASTERIZER_DESC rd = {};
    rd.FillMode = D3D11_FILL_SOLID;
    rd.CullMode = D3D11_CULL_NONE;
    rd.DepthClipEnable = FALSE;
    rd.ScissorEnable = FALSE;
    if (FAILED(dev->CreateRasterizerState(&rd, &rs_)) || !rs_) return false;

    return true;
}

bool HdrCompositor::EnsureSize(ID3D11Device* dev, UINT width, UINT height)
{
    if (!dev || width == 0 || height == 0) return false;
    if (dev_.Get() != dev) {
        Shutdown();
        dev_ = dev;
    }
    if (!EnsureShaders(dev)) return false;

    if (tex_ && rtv_ && srv_ && width_ == width && height_ == height) {
        return true;
    }

    ReleaseTargets();

    D3D11_TEXTURE2D_DESC td = {};
    td.Width = width;
    td.Height = height;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;

    if (FAILED(dev->CreateTexture2D(&td, nullptr, &tex_)) || !tex_) {
        ReleaseTargets();
        return false;
    }
    if (FAILED(dev->CreateRenderTargetView(tex_.Get(), nullptr, &rtv_)) || !rtv_) {
        ReleaseTargets();
        return false;
    }
    if (FAILED(dev->CreateShaderResourceView(tex_.Get(), nullptr, &srv_)) || !srv_) {
        ReleaseTargets();
        return false;
    }

    width_ = width;
    height_ = height;
    return true;
}

void HdrCompositor::PresentToScRgb(ID3D11DeviceContext* ctx, ID3D11RenderTargetView* scRgbBackbuffer)
{
    if (!ctx || !scRgbBackbuffer || !srv_ || !vs_ || !ps_ || !cb_ || !samp_ || !rs_ || width_ == 0 || height_ == 0) {
        return;
    }

    const HdrConfig& cfg = HdrOutput::Config();
    const HdrDisplayInfo& info = HdrOutput::Info();

    D3D11_MAPPED_SUBRESOURCE mapped = {};
    if (SUCCEEDED(ctx->Map(cb_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
        HdrCbData data = {
            std::clamp(cfg.paperWhiteNits, 80.0f, 400.0f),
            std::clamp(cfg.peakNits, 200.0f, 2000.0f),
            std::max(info.maxNits, 250.0f),
            std::clamp(cfg.highlightBoost, 1.0f, 2.5f)
        };
        std::memcpy(mapped.pData, &data, sizeof(data));
        ctx->Unmap(cb_.Get(), 0);
    }

    D3D11_VIEWPORT vp = { 0.0f, 0.0f, static_cast<float>(width_), static_cast<float>(height_), 0.0f, 1.0f };
    D3D11_RECT fullRect = { 0, 0, static_cast<LONG>(width_), static_cast<LONG>(height_) };

    ctx->OMSetRenderTargets(1, &scRgbBackbuffer, nullptr);
    ctx->RSSetViewports(1, &vp);
    ctx->RSSetScissorRects(1, &fullRect);
    ctx->RSSetState(rs_.Get());
    ctx->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
    ctx->OMSetDepthStencilState(nullptr, 0);

    ctx->IASetInputLayout(nullptr);
    ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    ID3D11Buffer* cbs[] = { cb_.Get() };
    ID3D11ShaderResourceView* srvs[] = { srv_.Get() };
    ID3D11SamplerState* samps[] = { samp_.Get() };

    ctx->VSSetShader(vs_.Get(), nullptr, 0);
    ctx->PSSetShader(ps_.Get(), nullptr, 0);
    ctx->PSSetConstantBuffers(0, 1, cbs);
    ctx->PSSetShaderResources(0, 1, srvs);
    ctx->PSSetSamplers(0, 1, samps);

    ctx->Draw(3, 0);

    ID3D11ShaderResourceView* nullSrv = nullptr;
    ctx->PSSetShaderResources(0, 1, &nullSrv);
}

void HdrCompositor::ReleaseTargets()
{
    srv_.Reset();
    rtv_.Reset();
    tex_.Reset();
    width_ = 0;
    height_ = 0;
}

void HdrCompositor::Shutdown()
{
    ReleaseTargets();
    rs_.Reset();
    samp_.Reset();
    cb_.Reset();
    ps_.Reset();
    vs_.Reset();
    dev_.Reset();
}
