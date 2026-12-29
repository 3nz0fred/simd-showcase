#include "glass_ui.h"
#include "shader_cache.h"
#include "startup.h"
#include <atomic>

#include <d3dcompiler.h>
#include <windows.h>
#include <wrl/client.h>
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "imgui_internal.h"

namespace Glass {
namespace {

Fonts g_fonts;
std::map<ImGuiID, bool> g_open;   // remembered open state of sections / More expanders
ImGuiID g_section = 0;            // the section More() belongs to
int* g_pane = nullptr;
bool g_highContrast = false;
bool g_reducedMotion = false;
float g_lastDpi = 1.0f;

// ---------------------------------------------------------------------------
// Backdrop blur: downsample x4, separable Gaussian, then a "vibrancy" boost
// (more saturation, slightly darker) like the system materials.
// ---------------------------------------------------------------------------
const char* kBlurShader = R"(
Texture2D<float4> src : register(t0);
SamplerState samp : register(s0);
RWTexture2D<float4> dst : register(u0);
cbuffer C : register(b0) { float2 invDst; float2 dir; float vibrancy; float darken; uint dstW; uint dstH; };

[numthreads(8, 8, 1)]
void CSDown(uint3 id : SV_DispatchThreadID) {
    if (id.x >= dstW || id.y >= dstH) return;
    float2 uv = (id.xy + 0.5) * invDst;
    float2 o = invDst * 0.25;
    float4 c = src.SampleLevel(samp, uv + float2(-o.x, -o.y), 0) + src.SampleLevel(samp, uv + float2(o.x, -o.y), 0)
             + src.SampleLevel(samp, uv + float2(-o.x,  o.y), 0) + src.SampleLevel(samp, uv + float2(o.x,  o.y), 0);
    dst[id.xy] = c * 0.25;
}

[numthreads(8, 8, 1)]
void CSBlur(uint3 id : SV_DispatchThreadID) {
    if (id.x >= dstW || id.y >= dstH) return;
    float2 uv = (id.xy + 0.5) * invDst;
    float4 acc = 0; float wsum = 0;
    [unroll] for (int i = -10; i <= 10; ++i) {
        float w = exp(-(i * i) / (2.0 * 5.0 * 5.0));
        acc += src.SampleLevel(samp, uv + dir * invDst * (i * 1.5), 0) * w;
        wsum += w;
    }
    acc /= wsum;
    if (vibrancy > 0) {
        float l = dot(acc.rgb, float3(0.299, 0.587, 0.114));
        acc.rgb = saturate(lerp(l.xxx, acc.rgb, vibrancy)) * darken;
    }
    dst[id.xy] = float4(acc.rgb, 1);
}
)";

struct Cb { float invDst[2]; float dir[2]; float vibrancy; float darken; uint32_t dstW; uint32_t dstH; };

using Microsoft::WRL::ComPtr;

struct Tex {
    ComPtr<ID3D11Texture2D> tex;
    ComPtr<ID3D11ShaderResourceView> srv;
    ComPtr<ID3D11UnorderedAccessView> uav;
    void Reset() { srv.Reset(); uav.Reset(); tex.Reset(); }
};

struct Backdrop {
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    ComPtr<ID3D11ComputeShader> down;
    ComPtr<ID3D11ComputeShader> blur;
    ComPtr<ID3D11Buffer> cb;
    ComPtr<ID3D11SamplerState> samp;
    Tex a, b, c;
    int w = 0, h = 0;
} g_bd;
bool g_bdValid = false;
std::atomic<bool> g_blurReady{ false };   // set (release) by the compile worker once down / blur exist

ComPtr<ID3D11ComputeShader> CompileCs(const char* entry)
{
    ComPtr<ID3DBlob> blob, err;
    const HRESULT hr = ShaderCache::CompileHlsl(kBlurShader, std::strlen(kBlurShader), "glass.hlsl", entry, "cs_5_0",
                          D3DCOMPILE_OPTIMIZATION_LEVEL3, &blob, &err);
    if (FAILED(hr)) {
        if (err) OutputDebugStringA((const char*)err->GetBufferPointer());
        return nullptr;
    }
    ComPtr<ID3D11ComputeShader> cs;
    if (FAILED(g_bd.dev->CreateComputeShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, &cs)))
        return nullptr;
    return cs;
}

bool MakeTex(Tex& t, int w, int h)
{
    D3D11_TEXTURE2D_DESC d = {};
    d.Width = w; d.Height = h; d.MipLevels = 1; d.ArraySize = 1;
    d.Format = DXGI_FORMAT_R8G8B8A8_UNORM; d.SampleDesc.Count = 1;
    d.Usage = D3D11_USAGE_DEFAULT;
    d.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    if (FAILED(g_bd.dev->CreateTexture2D(&d, nullptr, &t.tex))) return false;
    if (FAILED(g_bd.dev->CreateShaderResourceView(t.tex.Get(), nullptr, &t.srv))) return false;
    if (FAILED(g_bd.dev->CreateUnorderedAccessView(t.tex.Get(), nullptr, &t.uav))) return false;
    return t.srv && t.uav;
}

void Pass(ID3D11ComputeShader* cs, ID3D11ShaderResourceView* in, Tex& out, float dx, float dy, float vib, float dark)
{
    D3D11_MAPPED_SUBRESOURCE m;
    if (SUCCEEDED(g_bd.ctx->Map(g_bd.cb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
        Cb c = { { 1.0f / g_bd.w, 1.0f / g_bd.h }, { dx, dy }, vib, dark, (uint32_t)g_bd.w, (uint32_t)g_bd.h };
        std::memcpy(m.pData, &c, sizeof(c));
        g_bd.ctx->Unmap(g_bd.cb.Get(), 0);
    }
    ID3D11Buffer* cbs[] = { g_bd.cb.Get() };
    ID3D11SamplerState* samps[] = { g_bd.samp.Get() };
    ID3D11UnorderedAccessView* uavs[] = { out.uav.Get() };
    g_bd.ctx->CSSetShader(cs, nullptr, 0);
    g_bd.ctx->CSSetConstantBuffers(0, 1, cbs);
    g_bd.ctx->CSSetSamplers(0, 1, samps);
    g_bd.ctx->CSSetShaderResources(0, 1, &in);
    g_bd.ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
    g_bd.ctx->Dispatch((g_bd.w + 7) / 8, (g_bd.h + 7) / 8, 1);
    ID3D11ShaderResourceView* nullSrv = nullptr;
    ID3D11UnorderedAccessView* nullUav = nullptr;
    g_bd.ctx->CSSetShaderResources(0, 1, &nullSrv);
    g_bd.ctx->CSSetUnorderedAccessViews(0, 1, &nullUav, nullptr);
}

// ---------------------------------------------------------------------------
// Drawing helpers
// ---------------------------------------------------------------------------
float Smooth(ImGuiID id, float target, float speed = 14.0f)
{
    float* v = ImGui::GetStateStorage()->GetFloatRef(id, target);
    if (g_reducedMotion) {
        *v = target;
        return target;
    }
    const float dt = std::clamp(ImGui::GetIO().DeltaTime, 0.0f, 0.1f);
    *v += (target - *v) * (1.0f - std::exp(-speed * dt));
    return *v;
}

void SoftShadow(ImDrawList* dl, ImVec2 a, ImVec2 b, float rounding, float spread, float alpha, float dy)
{
    for (int i = 6; i >= 1; --i) {
        const float k = i / 6.0f;
        const float g = spread * k;
        dl->AddRectFilled(ImVec2(a.x - g, a.y - g + dy), ImVec2(b.x + g, b.y + g + dy),
                          IM_COL32(0, 0, 0, (int)(255 * alpha * (1 - k) * 0.35f)), rounding + g);
    }
}

// Vertical RGBA gradient over shapes drawn (in opaque white) since v0. Unlike
// ImGui's ShadeVerts...KeepAlpha this also fades alpha, while still respecting
// the anti-aliasing fringe (whose original alpha is multiplied in).
void VerticalShade(ImDrawList* dl, int v0, ImVec2 a, ImVec2 b, ImU32 top, ImU32 bottom)
{
    const ImVec4 t = ImGui::ColorConvertU32ToFloat4(top), u = ImGui::ColorConvertU32ToFloat4(bottom);
    const float h = std::max(1.0f, b.y - a.y);
    for (int i = v0; i < dl->VtxBuffer.Size; ++i) {
        ImDrawVert& v = dl->VtxBuffer[i];
        const float k = std::clamp((v.pos.y - a.y) / h, 0.0f, 1.0f);
        const float fringe = ((v.col >> IM_COL32_A_SHIFT) & 0xFF) / 255.0f;
        v.col = ImGui::ColorConvertFloat4ToU32(ImVec4(t.x + (u.x - t.x) * k, t.y + (u.y - t.y) * k, t.z + (u.z - t.z) * k,
                                                      (t.w + (u.w - t.w) * k) * fringe));
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Public
// ---------------------------------------------------------------------------
ImU32 Mix(ImU32 a, ImU32 b, float t)
{
    const ImVec4 x = ImGui::ColorConvertU32ToFloat4(a), y = ImGui::ColorConvertU32ToFloat4(b);
    return ImGui::ColorConvertFloat4ToU32(ImVec4(x.x + (y.x - x.x) * t, x.y + (y.y - x.y) * t, x.z + (y.z - x.z) * t, x.w + (y.w - x.w) * t));
}
ImU32 Alpha(ImU32 c, float a)
{
    const int ca = (c >> IM_COL32_A_SHIFT) & 0xFF;
    return (c & ~IM_COL32_A_MASK) | ((ImU32)std::clamp(ca * a, 0.0f, 255.0f) << IM_COL32_A_SHIFT);
}
float Em() { return ImGui::GetFontSize(); }

bool tooltipsEnabled = true;
bool expandAll = false;

bool HighContrast() { return g_highContrast; }

void SetHighContrast(bool on)
{
    if (g_highContrast == on) return;
    g_highContrast = on;
    if (ImGui::GetCurrentContext()) {
        ApplyStyle(g_lastDpi);
        ImGui::MarkIniSettingsDirty();
    }
}

bool ReducedMotion() { return g_reducedMotion; }

void SetReducedMotion(bool on)
{
    if (g_reducedMotion == on) return;
    g_reducedMotion = on;
    if (ImGui::GetCurrentContext()) ImGui::MarkIniSettingsDirty();
}

float Hit(float height) { return std::max(height, 24.0f * ImGui::GetStyle().FontScaleDpi); }

bool TipBegin()
{
    if (!tooltipsEnabled) return false;
    if (!ImGui::IsItemHovered(ImGuiHoveredFlags_Stationary | ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_AllowWhenDisabled)) return false;
    ImGui::BeginTooltip();
    ImGui::PushTextWrapPos(Em() * 20);
    return true;
}

void TipEnd()
{
    ImGui::PopTextWrapPos();
    ImGui::EndTooltip();
}

void Tip(const char* text)
{
    if (!text || !TipBegin()) return;
    ImGui::TextUnformatted(text);
    TipEnd();
}

namespace {
// "Tooltips" preference stored in the ImGui ini ([Glass][Prefs]).
void* PrefsReadOpen(ImGuiContext*, ImGuiSettingsHandler*, const char* name)
{
    return std::strcmp(name, "Prefs") == 0 ? (void*)1 : (std::strcmp(name, "Open") == 0 ? (void*)2 : nullptr);
}
void PrefsReadLine(ImGuiContext*, ImGuiSettingsHandler*, void* entry, const char* line)
{
    int v;
    unsigned id;
    if (entry == (void*)1) {
        if (sscanf_s(line, "Tooltips=%d", &v) == 1) tooltipsEnabled = v != 0;
        else if (sscanf_s(line, "HighContrast=%d", &v) == 1) g_highContrast = v != 0;
        else if (sscanf_s(line, "ReducedMotion=%d", &v) == 1) g_reducedMotion = v != 0;
    } else if (entry == (void*)2 && sscanf_s(line, "%08X=%d", &id, &v) == 2) {
        g_open[id] = v != 0;
    }
}
void PrefsApplyAll(ImGuiContext*, ImGuiSettingsHandler*)
{
    if (ImGui::GetCurrentContext()) ApplyStyle(g_lastDpi);
}
void PrefsWriteAll(ImGuiContext*, ImGuiSettingsHandler* h, ImGuiTextBuffer* out)
{
    out->appendf("[%s][Prefs]\nTooltips=%d\nHighContrast=%d\nReducedMotion=%d\n\n",
                 h->TypeName, tooltipsEnabled ? 1 : 0, g_highContrast ? 1 : 0, g_reducedMotion ? 1 : 0);
    if (g_open.empty()) return;
    out->appendf("[%s][Open]\n", h->TypeName);
    for (const auto& [id, open] : g_open) out->appendf("%08X=%d\n", id, open ? 1 : 0);
    out->append("\n");
}
}

bool Init(ID3D11Device* dev, ID3D11DeviceContext* ctx)
{
    if (!ImGui::FindSettingsHandler("Glass")) {
        ImGuiSettingsHandler h;
        h.TypeName = "Glass"; h.TypeHash = ImHashStr("Glass");
        h.ReadOpenFn = PrefsReadOpen; h.ReadLineFn = PrefsReadLine; h.ApplyAllFn = PrefsApplyAll; h.WriteAllFn = PrefsWriteAll;
        ImGui::AddSettingsHandler(&h);
    }
    g_bd.dev = dev; g_bd.ctx = ctx;
    g_bdValid = false;
    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = sizeof(Cb); bd.Usage = D3D11_USAGE_DYNAMIC;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER; bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    dev->CreateBuffer(&bd, nullptr, &g_bd.cb);
    D3D11_SAMPLER_DESC sd = {};
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    sd.MaxLOD = D3D11_FLOAT32_MAX;
    dev->CreateSamplerState(&sd, &g_bd.samp);
    // The blur shaders compile on a startup worker; until g_blurReady the panels draw a plain translucent fill.
    Startup::Async("Glass blur", [] {
        g_bd.down = CompileCs("CSDown");
        g_bd.blur = CompileCs("CSBlur");
        g_blurReady.store(g_bd.down && g_bd.blur, std::memory_order_release);
        return g_bd.down && g_bd.blur;
    });
    return g_bd.cb && g_bd.samp;
}

void Shutdown()
{
    g_bd.a.Reset(); g_bd.b.Reset(); g_bd.c.Reset();
    g_bd.down.Reset();
    g_bd.blur.Reset();
    g_bd.cb.Reset();
    g_bd.samp.Reset();
    g_bd.ctx.Reset();
    g_bd.dev.Reset();
    g_bd = {};
    g_bdValid = false;
    g_blurReady = false;
}

void UpdateBackdrop(ID3D11ShaderResourceView* src)
{
    if (!src) { g_bdValid = false; return; }
    if (!g_bd.cb || !g_bd.samp || !g_blurReady.load(std::memory_order_acquire)) return;
    const ImVec2 ds = ImGui::GetIO().DisplaySize;
    const int w = std::max(1, (int)ds.x / 4), h = std::max(1, (int)ds.y / 4);
    if (w != g_bd.w || h != g_bd.h) {
        g_bd.a.Reset(); g_bd.b.Reset(); g_bd.c.Reset();
        g_bd.w = w; g_bd.h = h;
        if (!MakeTex(g_bd.a, w, h) || !MakeTex(g_bd.b, w, h) || !MakeTex(g_bd.c, w, h)) {
            g_bd.a.Reset(); g_bd.b.Reset(); g_bd.c.Reset();
            g_bd.w = g_bd.h = 0;
            g_bdValid = false;
            return;
        }
    }
    Pass(g_bd.down.Get(), src, g_bd.a, 0, 0, 0, 1);
    Pass(g_bd.blur.Get(), g_bd.a.srv.Get(), g_bd.b, 1, 0, 0, 1);
    Pass(g_bd.blur.Get(), g_bd.b.srv.Get(), g_bd.c, 0, 1, 1.45f, 0.78f);
    g_bd.ctx->CSSetShader(nullptr, nullptr, 0);
    g_bdValid = true;
}

void LoadFonts(float)
{
    ImGuiIO& io = ImGui::GetIO();
    char winDir[MAX_PATH] = "C:\\Windows";
    const UINT winLen = GetWindowsDirectoryA(winDir, MAX_PATH);
    std::string fontDir = (winLen > 0 && winLen < MAX_PATH) ? std::string(winDir, winLen) : std::string("C:\\Windows");
    if (!fontDir.empty() && fontDir.back() != '\\' && fontDir.back() != '/') fontDir += '\\';
    fontDir += "Fonts\\";
    auto load = [&](const char* file, float size) -> ImFont* {
        const std::string path = fontDir + file;
        if (GetFileAttributesA(path.c_str()) == INVALID_FILE_ATTRIBUTES) return nullptr;
        return io.Fonts->AddFontFromFileTTF(path.c_str(), size);
    };
    g_fonts.body = load("SegUIVar.ttf", 17.0f);
    if (!g_fonts.body) g_fonts.body = load("segoeui.ttf", 17.0f);
    if (!g_fonts.body) g_fonts.body = io.Fonts->AddFontDefault();
    g_fonts.semibold = load("seguisb.ttf", 17.0f);
    g_fonts.bold = load("segoeuib.ttf", 17.0f);
    g_fonts.black = load("seguibl.ttf", 17.0f);
    if (!g_fonts.semibold) g_fonts.semibold = g_fonts.body;
    if (!g_fonts.bold) g_fonts.bold = g_fonts.semibold;
    if (!g_fonts.black) g_fonts.black = g_fonts.bold;
    io.FontDefault = g_fonts.body;
}

const Fonts& GetFonts() { return g_fonts; }

void ApplyStyle(float dpi)
{
    g_lastDpi = dpi > 0.0f ? dpi : 1.0f;
    ImGuiStyle& s = ImGui::GetStyle();
    s = ImGuiStyle();
    s.HoverDelayNormal = 0.45f; s.HoverStationaryDelay = 0.15f;
    ImGui::StyleColorsDark(&s);
    s.WindowRounding = 22; s.ChildRounding = 14; s.FrameRounding = 10; s.PopupRounding = 14;
    s.ScrollbarRounding = 12; s.GrabRounding = 12; s.TabRounding = 10;
    s.WindowPadding = ImVec2(18, 16); s.FramePadding = ImVec2(12, 6); s.ItemSpacing = ImVec2(10, 8);
    s.ItemInnerSpacing = ImVec2(8, 6); s.CellPadding = ImVec2(8, 5); s.ScrollbarSize = 10;
    s.WindowBorderSize = 0; s.PopupBorderSize = g_highContrast ? 1.5f : 1.0f;
    s.FrameBorderSize = g_highContrast ? 1.0f : 0.0f; s.ChildBorderSize = 0;
    s.WindowMinSize = ImVec2(120, 60);
    ImVec4* c = s.Colors;
    if (g_highContrast) {
        c[ImGuiCol_Text]                 = ImVec4(1, 1, 1, 1.00f);
        c[ImGuiCol_TextDisabled]         = ImVec4(0.88f, 0.90f, 0.95f, 0.92f);
        c[ImGuiCol_WindowBg]             = ImVec4(0, 0, 0, 0);
        c[ImGuiCol_ChildBg]              = ImVec4(0, 0, 0, 0);
        c[ImGuiCol_PopupBg]              = ImVec4(0.05f, 0.06f, 0.08f, 0.98f);
        c[ImGuiCol_Border]               = ImVec4(1, 1, 1, 0.55f);
        c[ImGuiCol_FrameBg]              = ImVec4(0.14f, 0.16f, 0.22f, 0.92f);
        c[ImGuiCol_FrameBgHovered]       = ImVec4(0.20f, 0.23f, 0.30f, 0.96f);
        c[ImGuiCol_FrameBgActive]        = ImVec4(0.24f, 0.28f, 0.38f, 1.00f);
        c[ImGuiCol_TitleBg]              = ImVec4(0, 0, 0, 0);
        c[ImGuiCol_TitleBgActive]        = ImVec4(0, 0, 0, 0);
        c[ImGuiCol_TitleBgCollapsed]     = ImVec4(0, 0, 0, 0);
        c[ImGuiCol_ScrollbarBg]          = ImVec4(0, 0, 0, 0);
        c[ImGuiCol_ScrollbarGrab]        = ImVec4(1, 1, 1, 0.42f);
        c[ImGuiCol_ScrollbarGrabHovered] = ImVec4(1, 1, 1, 0.58f);
        c[ImGuiCol_ScrollbarGrabActive]  = ImVec4(1, 1, 1, 0.72f);
        c[ImGuiCol_CheckMark]            = ImVec4(0.25f, 0.68f, 1, 1);
        c[ImGuiCol_SliderGrab]           = ImVec4(1, 1, 1, 1.00f);
        c[ImGuiCol_Button]               = ImVec4(1, 1, 1, 0.18f);
        c[ImGuiCol_ButtonHovered]        = ImVec4(1, 1, 1, 0.28f);
        c[ImGuiCol_ButtonActive]         = ImVec4(1, 1, 1, 0.38f);
        c[ImGuiCol_Header]               = ImVec4(0.12f, 0.58f, 1, 0.55f);
        c[ImGuiCol_HeaderHovered]        = ImVec4(0.12f, 0.58f, 1, 0.32f);
        c[ImGuiCol_HeaderActive]         = ImVec4(0.12f, 0.58f, 1, 0.48f);
        c[ImGuiCol_Separator]            = ImVec4(1, 1, 1, 0.35f);
        c[ImGuiCol_ResizeGrip]           = ImVec4(0, 0, 0, 0);
        c[ImGuiCol_ResizeGripHovered]    = ImVec4(1, 1, 1, 0.35f);
        c[ImGuiCol_ResizeGripActive]     = ImVec4(1, 1, 1, 0.50f);
        c[ImGuiCol_TableHeaderBg]        = ImVec4(1, 1, 1, 0.14f);
        c[ImGuiCol_TableBorderStrong]    = ImVec4(1, 1, 1, 0.38f);
        c[ImGuiCol_TableBorderLight]     = ImVec4(1, 1, 1, 0.22f);
        c[ImGuiCol_TableRowBg]           = ImVec4(0, 0, 0, 0);
        c[ImGuiCol_TableRowBgAlt]        = ImVec4(1, 1, 1, 0.06f);
        c[ImGuiCol_PlotHistogram]        = ImVec4(0.25f, 0.68f, 1, 1);
        c[ImGuiCol_PlotLines]            = ImVec4(0.25f, 0.68f, 1, 1);
        c[ImGuiCol_NavCursor]            = ImVec4(0.45f, 0.82f, 1, 1);
    } else {
        c[ImGuiCol_Text]                 = ImVec4(1, 1, 1, 0.94f);
        c[ImGuiCol_TextDisabled]         = ImVec4(1, 1, 1, 0.72f);
        c[ImGuiCol_WindowBg]             = ImVec4(0, 0, 0, 0);
        c[ImGuiCol_ChildBg]              = ImVec4(0, 0, 0, 0);
        c[ImGuiCol_PopupBg]              = ImVec4(0.10f, 0.10f, 0.12f, 0.94f);
        c[ImGuiCol_Border]               = ImVec4(1, 1, 1, 0.12f);
        c[ImGuiCol_FrameBg]              = ImVec4(1, 1, 1, 0.08f);
        c[ImGuiCol_FrameBgHovered]       = ImVec4(1, 1, 1, 0.12f);
        c[ImGuiCol_FrameBgActive]        = ImVec4(1, 1, 1, 0.16f);
        c[ImGuiCol_TitleBg]              = ImVec4(0, 0, 0, 0);
        c[ImGuiCol_TitleBgActive]        = ImVec4(0, 0, 0, 0);
        c[ImGuiCol_TitleBgCollapsed]     = ImVec4(0, 0, 0, 0);
        c[ImGuiCol_ScrollbarBg]          = ImVec4(0, 0, 0, 0);
        c[ImGuiCol_ScrollbarGrab]        = ImVec4(1, 1, 1, 0.18f);
        c[ImGuiCol_ScrollbarGrabHovered] = ImVec4(1, 1, 1, 0.28f);
        c[ImGuiCol_ScrollbarGrabActive]  = ImVec4(1, 1, 1, 0.36f);
        c[ImGuiCol_CheckMark]            = ImVec4(0.04f, 0.52f, 1, 1);
        c[ImGuiCol_SliderGrab]           = ImVec4(1, 1, 1, 0.9f);
        c[ImGuiCol_Button]               = ImVec4(1, 1, 1, 0.10f);
        c[ImGuiCol_ButtonHovered]        = ImVec4(1, 1, 1, 0.16f);
        c[ImGuiCol_ButtonActive]         = ImVec4(1, 1, 1, 0.22f);
        c[ImGuiCol_Header]               = ImVec4(0.04f, 0.52f, 1, 0.28f);
        c[ImGuiCol_HeaderHovered]        = ImVec4(1, 1, 1, 0.08f);
        c[ImGuiCol_HeaderActive]         = ImVec4(1, 1, 1, 0.12f);
        c[ImGuiCol_Separator]            = ImVec4(1, 1, 1, 0.08f);
        c[ImGuiCol_ResizeGrip]           = ImVec4(0, 0, 0, 0);
        c[ImGuiCol_ResizeGripHovered]    = ImVec4(1, 1, 1, 0.15f);
        c[ImGuiCol_ResizeGripActive]     = ImVec4(1, 1, 1, 0.25f);
        c[ImGuiCol_TableHeaderBg]        = ImVec4(1, 1, 1, 0.05f);
        c[ImGuiCol_TableBorderStrong]    = ImVec4(1, 1, 1, 0.08f);
        c[ImGuiCol_TableBorderLight]     = ImVec4(1, 1, 1, 0.05f);
        c[ImGuiCol_TableRowBg]           = ImVec4(0, 0, 0, 0);
        c[ImGuiCol_TableRowBgAlt]        = ImVec4(1, 1, 1, 0.03f);
        c[ImGuiCol_PlotHistogram]        = ImVec4(0.04f, 0.52f, 1, 1);
        c[ImGuiCol_PlotLines]            = ImVec4(0.04f, 0.52f, 1, 1);
    }
    s.ScaleAllSizes(g_lastDpi);
    s.FontScaleDpi = g_lastDpi;
}

bool Begin(const char* title, bool* open, ImGuiWindowFlags flags, const char* subtitle, ImU32 accent)
{
    const bool visible = ImGui::Begin(title, open, flags | ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoCollapse);
    ImGuiWindow* win = ImGui::GetCurrentWindow();
    ImDrawList* dl = win->DrawList;
    const ImVec2 a = win->Pos, b(win->Pos.x + win->Size.x, win->Pos.y + win->Size.y);
    const float r = ImGui::GetStyle().WindowRounding;

    dl->PushClipRectFullScreen();
    SoftShadow(dl, a, b, r, Em() * 1.6f, 0.9f, Em() * 0.5f);
    dl->PopClipRect();

    // Frosted backdrop: the blurred fractal, positioned exactly behind the panel.
    const ImVec2 ds = ImGui::GetIO().DisplaySize;
    if (g_bdValid && g_bd.c.srv && ds.x > 0 && ds.y > 0) {
        dl->AddImageRounded((ImTextureID)(intptr_t)g_bd.c.srv.Get(), a, b, ImVec2(a.x / ds.x, a.y / ds.y), ImVec2(b.x / ds.x, b.y / ds.y),
                            IM_COL32_WHITE, r);
    }
    else dl->AddRectFilled(a, b, g_highContrast ? IM_COL32(8, 10, 14, 240) : IM_COL32(16, 16, 22, 90), r);   // blur not ready yet: plain translucent fill
    // Tint, top sheen and a specular rim that fades towards the bottom. The tint is dark enough to keep
    // secondary text at 4.5:1 or better even over a pure white scene.
    dl->AddRectFilled(a, b, g_highContrast ? IM_COL32(8, 10, 14, 236) : IM_COL32(16, 16, 22, 184), r);
    int v0 = dl->VtxBuffer.Size;
    dl->AddRectFilled(a, ImVec2(b.x, a.y + std::min(win->Size.y, Em() * 6)), IM_COL32_WHITE, r, ImDrawFlags_RoundCornersTop);
    VerticalShade(dl, v0, a, ImVec2(b.x, a.y + std::min(win->Size.y, Em() * 6)),
                  IM_COL32(255, 255, 255, g_highContrast ? 16 : 22), IM_COL32(255, 255, 255, 0));
    v0 = dl->VtxBuffer.Size;
    dl->AddRect(a, b, IM_COL32_WHITE, r, 0, g_highContrast ? 1.6f : 1.2f);
    VerticalShade(dl, v0, a, b,
                  IM_COL32(255, 255, 255, g_highContrast ? 195 : 70),
                  IM_COL32(255, 255, 255, g_highContrast ? 120 : 14));
    // a whisper of the accent colour along the top edge
    const float halfW = (b.x - a.x) * 0.5f - r;
    if (halfW > 1.0f && b.x - r > a.x + r) {
        v0 = dl->VtxBuffer.Size;
        dl->AddRectFilled(ImVec2(a.x + r, a.y), ImVec2(b.x - r, a.y + (g_highContrast ? 2.5f : 2.0f)), IM_COL32_WHITE);
        for (int i = v0; i < dl->VtxBuffer.Size; ++i) {
            ImDrawVert& v = dl->VtxBuffer[i];
            const float k = 1.0f - std::fabs((v.pos.x - (a.x + b.x) * 0.5f) / halfW);
            v.col = Alpha(accent, std::clamp(k, 0.0f, 1.0f) * (g_highContrast ? 1.0f : 0.85f));
        }
    }

    // Header: large bold title, optional subtitle, round close button. A "##name" title has no header.
    const char* titleEnd = ImGui::FindRenderedTextEnd(title);
    if (titleEnd == title) return visible;
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + r * 0.3f);
    ImGui::PushFont(g_fonts.bold, ImGui::GetStyle().FontSizeBase * 1.3f);
    ImGui::TextUnformatted(title, titleEnd);
    ImGui::PopFont();
    if (open) {
        const float bs = Em() * 1.45f;
        const ImVec2 bp(b.x - ImGui::GetStyle().WindowPadding.x - bs, a.y + ImGui::GetStyle().WindowPadding.y);
        ImGui::SetCursorScreenPos(bp);
        ImGui::PushID("##close");
        if (ImGui::InvisibleButton("x", ImVec2(bs, bs))) *open = false;
        const bool hov = ImGui::IsItemHovered();
        ImGui::PopID();
        const ImVec2 c(bp.x + bs * 0.5f, bp.y + bs * 0.5f);
        dl->AddCircleFilled(c, bs * 0.5f, IM_COL32(255, 255, 255, hov ? (g_highContrast ? 95 : 50) : (g_highContrast ? 46 : 24)));
        if (g_highContrast) dl->AddCircle(c, bs * 0.5f, IM_COL32(255, 255, 255, hov ? 225 : 140));
        const float k = bs * 0.18f;
        const ImU32 xCol = IM_COL32(255, 255, 255, g_highContrast ? 255 : 200);
        dl->AddLine(ImVec2(c.x - k, c.y - k), ImVec2(c.x + k, c.y + k), xCol, 1.6f);
        dl->AddLine(ImVec2(c.x - k, c.y + k), ImVec2(c.x + k, c.y - k), xCol, 1.6f);
        ImGui::SetCursorScreenPos(ImVec2(a.x + ImGui::GetStyle().WindowPadding.x, bp.y + bs + 2));
        ImGui::Dummy(ImVec2(0, 0));
    }
    if (subtitle) {
        ImGui::PushTextWrapPos(0);
        Secondary("%s", subtitle);
        ImGui::PopTextWrapPos();
    }
    ImGui::Spacing();
    return visible;
}

void End() { ImGui::End(); }

void Secondary(const char* fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    ImGui::PushStyleColor(ImGuiCol_Text, g_highContrast ? ImVec4(0.90f, 0.92f, 0.96f, 0.94f) : ImVec4(1, 1, 1, 0.74f));
    ImGui::TextV(fmt, args);
    ImGui::PopStyleColor();
    va_end(args);
}

void Section(const char* title)
{
    ImGui::Dummy(ImVec2(0, Em() * 0.25f));
    ImGui::PushFont(g_fonts.semibold, ImGui::GetStyle().FontSizeBase * 0.78f);
    ImGui::PushStyleColor(ImGuiCol_Text, g_highContrast ? ImVec4(0.94f, 0.96f, 1.0f, 0.98f) : ImVec4(1, 1, 1, 0.74f));
    ImGui::TextUnformatted(title);
    ImGui::PopStyleColor();
    ImGui::PopFont();
    g_section = ImGui::GetID(title);
}

namespace {
// A full-width clickable header row: chevron + label. Returns the (remembered) open state.
bool Disclosure(ImGuiID id, const char* label, bool defaultOpen, bool heading)
{
    const auto it = g_open.find(id);
    bool open = it != g_open.end() ? it->second : defaultOpen;
    const float w = std::max(1.0f, ImGui::GetContentRegionAvail().x), h = Hit(Em() * (heading ? 1.5f : 1.4f));
    const ImVec2 p = ImGui::GetCursorScreenPos();
    ImGui::PushID((int)id);
    if (ImGui::InvisibleButton("disc", ImVec2(w, h))) {
        open = !open;
        g_open[id] = open;
        ImGui::MarkIniSettingsDirty();
    }
    const bool hov = ImGui::IsItemHovered();
    ImGui::PopID();
    open |= expandAll;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    if (hov) {
        dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h), IM_COL32(255, 255, 255, g_highContrast ? 42 : 18), Em() * 0.45f);
        if (g_highContrast) dl->AddRect(p, ImVec2(p.x + w, p.y + h), IM_COL32(255, 255, 255, 160), Em() * 0.45f);
    }
    if (heading) dl->AddLine(ImVec2(p.x, p.y), ImVec2(p.x + w, p.y), IM_COL32(255, 255, 255, g_highContrast ? 90 : 26));
    const int alpha = hov ? 255 : (g_highContrast ? (heading ? 250 : 235) : (heading ? 220 : 190));
    const ImU32 col = IM_COL32(255, 255, 255, alpha);
    const float k = Em() * 0.2f;
    const ImVec2 c(p.x + Em() * 0.45f, p.y + h * 0.5f);
    if (open) dl->AddTriangleFilled(ImVec2(c.x - k, c.y - k * 0.6f), ImVec2(c.x + k, c.y - k * 0.6f), ImVec2(c.x, c.y + k * 0.9f), col);
    else dl->AddTriangleFilled(ImVec2(c.x - k * 0.6f, c.y - k), ImVec2(c.x + k * 0.9f, c.y), ImVec2(c.x - k * 0.6f, c.y + k), col);
    const float fs = Em() * (heading ? 0.82f : 0.86f);
    ImFont* f = heading ? g_fonts.semibold : g_fonts.body;
    dl->AddText(f, fs, ImVec2(p.x + Em() * 1.1f, p.y + (h - fs) * 0.5f), col, label);
    return open;
}
}

bool Section(const char* title, bool defaultOpen)
{
    g_section = ImGui::GetID(title);
    return Disclosure(g_section, title, defaultOpen, true);
}

bool More(int count)
{
    ImGui::PushOverrideID(g_section);
    const ImGuiID id = ImGui::GetID("##more");
    ImGui::PopID();
    char label[32];
    std::snprintf(label, sizeof(label), "More (%d)", count);
    return Disclosure(id, label, false, false);
}

void BeginTabs(const char* id, int* pane)
{
    g_pane = pane;
    static const char* names[] = { "Main", "Look", "Engine" };
    int sel = *pane - kMain;
    if (Segmented(id, &sel, names, 3)) { *pane = sel + kMain; ImGui::MarkIniSettingsDirty(); }
}
bool Tab(int pane) { return g_pane && *g_pane == pane; }
void EndTabs() { g_pane = nullptr; }

bool Toggle(const char* id, bool* v, bool enabled)
{
    const float h = Em() * 1.35f, w = h * 1.72f;
    const ImVec2 top = ImGui::GetCursorScreenPos();
    const float hit = Hit(h);
    const ImVec2 p(top.x, top.y + (hit - h) * 0.5f);
    ImGui::BeginDisabled(!enabled);
    bool changed = false;
    if (ImGui::InvisibleButton(id, ImVec2(w, hit)) && enabled) { *v = !*v; changed = true; }
    ImGui::EndDisabled();
    const float t = Smooth(ImGui::GetItemID(), *v ? 1.0f : 0.0f);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float a = enabled ? 1.0f : (g_highContrast ? 0.48f : 0.35f);
    const ImU32 offTrack = g_highContrast ? IM_COL32(68, 74, 88, 230) : IM_COL32(120, 120, 128, 80);
    const ImU32 onTrack = g_highContrast ? IM_COL32(36, 218, 92, 255) : kGreen;
    dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h), Alpha(Mix(offTrack, onTrack, t), a), h * 0.5f);
    if (g_highContrast)
        dl->AddRect(p, ImVec2(p.x + w, p.y + h), Alpha(IM_COL32(255, 255, 255, 170), a), h * 0.5f, 0, 1.2f);
    const float kr = h * 0.5f - 2.0f;
    const ImVec2 kc(p.x + h * 0.5f + (w - h) * t, p.y + h * 0.5f);
    dl->AddCircleFilled(ImVec2(kc.x, kc.y + 1.2f), kr + 0.5f, IM_COL32(0, 0, 0, (int)(70 * a)));
    dl->AddCircleFilled(kc, kr, Alpha(IM_COL32(255, 255, 255, 255), a));
    return changed;
}

bool ToggleRow(const char* label, bool* v, bool enabled, const char* hint)
{
    ImGui::PushID(label);
    const float h = Hit(Em() * 1.35f), w = Em() * 1.35f * 1.72f;
    const float y = ImGui::GetCursorPosY();
    if (!enabled) ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1, 1, 1, 0.4f));
    ImGui::SetCursorPosY(y + (h - ImGui::GetTextLineHeight()) * 0.5f);
    ImGui::TextUnformatted(label);
    if (!enabled) ImGui::PopStyleColor();
    Tip(hint);
    ImGui::SameLine();
    ImGui::SetCursorPos(ImVec2(ImGui::GetWindowContentRegionMax().x - w, y));
    const bool changed = Toggle("##t", v, enabled);
    Tip(hint);
    ImGui::PopID();
    return changed;
}

bool Segmented(const char* id, int* v, const char* const* labels, int count, float width, const char* tip)
{
    if (count <= 0) return false;
    ImGui::PushID(id);
    const float w = width > 0 ? width : ImGui::GetContentRegionAvail().x;
    const float h = Em() * 1.75f;
    const ImVec2 p = ImGui::GetCursorScreenPos();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h),
                      g_highContrast ? IM_COL32(24, 28, 38, 235) : IM_COL32(255, 255, 255, 22), h * 0.5f);
    if (g_highContrast)
        dl->AddRect(p, ImVec2(p.x + w, p.y + h), IM_COL32(255, 255, 255, 130), h * 0.5f, 0, 1.2f);
    const float segW = w / count;
    const bool valid = (*v >= 0 && *v < count);
    const float pillAlpha = Smooth(ImGui::GetID("selA"), valid ? 1.0f : 0.0f);
    const float curX = std::clamp(ImGui::GetStateStorage()->GetFloat(ImGui::GetID("sel"), 0.0f), 0.0f, (float)(count - 1));
    const float x = std::clamp(Smooth(ImGui::GetID("sel"), valid ? (float)*v : curX), 0.0f, (float)(count - 1));
    if (pillAlpha > 0.01f) {
        const ImVec2 sa(p.x + 2 + segW * x, p.y + 2), sb(sa.x + segW - 4, p.y + h - 2);
        if (sb.x > sa.x) {
            dl->AddRectFilled(ImVec2(sa.x, sa.y + 1.5f), ImVec2(sb.x, sb.y + 1.5f), IM_COL32(0, 0, 0, (int)(60 * pillAlpha)), h * 0.5f);
            if (g_highContrast) {
                dl->AddRectFilled(sa, sb, Alpha(IM_COL32(24, 132, 248, 245), pillAlpha), h * 0.5f);
                dl->AddRect(sa, sb, Alpha(IM_COL32(255, 255, 255, 210), pillAlpha), h * 0.5f, 0, 1.2f);
            } else {
                const int v0 = dl->VtxBuffer.Size;
                dl->AddRectFilled(sa, sb, IM_COL32_WHITE, h * 0.5f);
                VerticalShade(dl, v0, sa, sb, IM_COL32(255, 255, 255, (int)(80 * pillAlpha)), IM_COL32(255, 255, 255, (int)(52 * pillAlpha)));
            }
        }
    }
    bool changed = false;
    for (int i = 0; i < count; ++i) {
        ImGui::SetCursorScreenPos(ImVec2(p.x + segW * i, p.y));
        ImGui::PushID(i);
        if (ImGui::InvisibleButton("seg", ImVec2(segW, h)) && *v != i) { *v = i; changed = true; }
        ImGui::PopID();
        const ImVec2 ts = ImGui::CalcTextSize(labels[i]);
        const float sel = pillAlpha * (1.0f - std::min(1.0f, std::fabs(x - i)));
        const float k = std::min(1.0f, (segW - 6) / std::max(1.0f, ts.x));   // long labels shrink to fit
        const int baseA = g_highContrast ? 235 : 195;
        dl->AddText(ImGui::GetFont(), Em() * k, ImVec2(p.x + segW * i + (segW - ts.x * k) * 0.5f, p.y + (h - ts.y * k) * 0.5f),
                    IM_COL32(255, 255, 255, (int)(baseA + (255 - baseA) * sel)), labels[i]);
    }
    ImGui::SetCursorScreenPos(ImVec2(p.x, p.y + h));
    ImGui::Dummy(ImVec2(w, ImGui::GetStyle().ItemSpacing.y * 0.25f));
    if (tip && tooltipsEnabled && ImGui::IsMouseHoveringRect(p, ImVec2(p.x + w, p.y + h)) && ImGui::IsWindowHovered() &&
        ImGui::GetCurrentContext()->HoveredIdTimer > 0.45f && ImGui::GetCurrentContext()->HoveredIdNotActiveTimer > 0.45f &&
        ImGui::GetIO().MouseDelta.x == 0 && ImGui::GetIO().MouseDelta.y == 0 && !ImGui::IsMouseDown(0)) {
        ImGui::BeginTooltip(); ImGui::PushTextWrapPos(Em() * 20); ImGui::TextUnformatted(tip); ImGui::PopTextWrapPos(); ImGui::EndTooltip();
    }
    ImGui::PopID();
    return changed;
}

namespace {
bool SliderCore(const char* label, double* v, double lo, double hi, const char* valueText, bool logarithmic, bool enabled)
{
    ImGui::PushID(label);
    const float w = ImGui::GetContentRegionAvail().x;
    // Label row
    if (!enabled) ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1, 1, 1, 0.4f));
    ImGui::TextUnformatted(label);
    if (!enabled) ImGui::PopStyleColor();
    const ImVec2 vs = ImGui::CalcTextSize(valueText);
    ImGui::SameLine();
    ImGui::SetCursorPosX(ImGui::GetWindowContentRegionMax().x - vs.x);
    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1, 1, 1, enabled ? (g_highContrast ? 0.94f : 0.78f) : 0.45f));
    ImGui::TextUnformatted(valueText);
    ImGui::PopStyleColor();
    // Track
    const float h = Hit(Em() * 1.25f);
    const ImVec2 p = ImGui::GetCursorScreenPos();
    ImGui::BeginDisabled(!enabled);
    ImGui::InvisibleButton("track", ImVec2(w, h));
    ImGui::EndDisabled();
    bool changed = false;
    const bool useLog = logarithmic && lo > 0.0 && hi > lo;
    auto toT = [&](double x) {
        if (useLog) return (std::log(std::max(x, lo)) - std::log(lo)) / (std::log(hi) - std::log(lo));
        return (hi > lo) ? (x - lo) / (hi - lo) : 0.0;
    };
    auto fromT = [&](double t) {
        t = std::clamp(t, 0.0, 1.0);
        if (useLog) return std::exp(std::log(lo) + t * (std::log(hi) - std::log(lo)));
        return lo + t * (hi - lo);
    };
    const float kr = Em() * 1.25f * 0.42f;
    const float trackW = std::max(w - 2 * kr, 1.0f);
    if (enabled && ImGui::IsItemActive()) {
        const double t = (ImGui::GetIO().MousePos.x - (p.x + kr)) / trackW;
        const double nv = fromT(t);
        if (nv != *v) { *v = nv; changed = true; }
    }
    const float t = (float)std::clamp(toT(*v), 0.0, 1.0);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float a = enabled ? 1.0f : (g_highContrast ? 0.48f : 0.35f);
    const float ty = p.y + h * 0.5f, th = Em() * (g_highContrast ? 0.18f : 0.14f);
    const float kx = p.x + kr + trackW * t;
    dl->AddRectFilled(ImVec2(p.x, ty - th), ImVec2(p.x + w, ty + th),
                      Alpha(IM_COL32(255, 255, 255, g_highContrast ? 95 : 40), a), th);
    dl->AddRectFilled(ImVec2(p.x, ty - th), ImVec2(kx, ty + th), Alpha(kBlue, a), th);
    const bool hot = ImGui::IsItemHovered() || ImGui::IsItemActive();
    dl->AddCircleFilled(ImVec2(kx, ty + 1.5f), kr + 1, IM_COL32(0, 0, 0, (int)(80 * a)));
    dl->AddCircleFilled(ImVec2(kx, ty), hot && enabled ? kr * 1.06f : kr, Alpha(IM_COL32_WHITE, a));
    ImGui::PopID();
    return changed;
}
}

bool SliderFloat(const char* label, float* v, float lo, float hi, const char* fmt, bool logarithmic, bool enabled)
{
    char buf[64]; std::snprintf(buf, sizeof(buf), fmt, *v);
    double d = *v;
    const bool c = SliderCore(label, &d, lo, hi, buf, logarithmic, enabled);
    if (c) *v = (float)d;
    return c;
}

bool SliderInt(const char* label, int* v, int lo, int hi, const char* fmt, bool logarithmic, bool enabled)
{
    char buf[64]; std::snprintf(buf, sizeof(buf), fmt, *v);
    double d = *v;
    const bool c = SliderCore(label, &d, lo, hi, buf, logarithmic, enabled);
    if (!c) return false;
    const int nv = (int)std::lround(d);
    if (nv == *v) return false;
    *v = nv;
    return true;
}

bool Button(const char* label, bool primary, float width, ImU32 color)
{
    const ImVec2 ts = ImGui::CalcTextSize(label, nullptr, true);
    const float h = Em() * 1.9f;
    const float w = width > 0 ? width : ts.x + Em() * 2.0f;
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const bool pressed = ImGui::InvisibleButton(label, ImVec2(w, h));
    const bool hov = ImGui::IsItemHovered(), act = ImGui::IsItemActive();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 b(p.x + w, p.y + h);
    if (primary) {
        dl->AddRectFilled(ImVec2(p.x, p.y + 2), ImVec2(b.x, b.y + 2), Alpha(color, 0.35f), h * 0.5f);
        const int v0 = dl->VtxBuffer.Size;
        dl->AddRectFilled(p, b, IM_COL32_WHITE, h * 0.5f);
        const ImU32 base = act ? Mix(color, IM_COL32(0, 0, 0, 255), 0.2f) : (hov ? Mix(color, IM_COL32_WHITE, 0.12f) : color);
        VerticalShade(dl, v0, p, b, Mix(base, IM_COL32_WHITE, 0.15f), base);
        if (g_highContrast) dl->AddRect(p, b, IM_COL32(255, 255, 255, hov ? 240 : 180), h * 0.5f, 0, 1.2f);
    } else {
        const int bgA = g_highContrast ? (act ? 95 : (hov ? 68 : 42)) : (act ? 60 : (hov ? 42 : 26));
        const int rimA = g_highContrast ? (hov ? 210 : 145) : 30;
        dl->AddRectFilled(p, b, IM_COL32(255, 255, 255, bgA), h * 0.5f);
        dl->AddRect(p, b, IM_COL32(255, 255, 255, rimA), h * 0.5f, 0, g_highContrast ? 1.2f : 1.0f);
    }
    const float k = std::min(1.0f, (w - 6) / std::max(1.0f, ts.x));
    dl->AddText(ImGui::GetFont(), Em() * k, ImVec2(p.x + (w - ts.x * k) * 0.5f, p.y + (h - ts.y * k) * 0.5f), IM_COL32_WHITE, label, ImGui::FindRenderedTextEnd(label));
    return pressed;
}

bool Tile(const char* label, const char* glyph, bool* v, ImVec2 size, ImU32 color)
{
    const ImVec2 p = ImGui::GetCursorScreenPos();
    bool changed = false;
    if (ImGui::InvisibleButton(label, size)) { *v = !*v; changed = true; }
    const bool hov = ImGui::IsItemHovered();
    const float t = Smooth(ImGui::GetItemID(), *v ? 1.0f : 0.0f);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 b(p.x + size.x, p.y + size.y);
    const float r = Em() * 0.9f;
    const int offA = g_highContrast ? (hov ? 68 : 42) : (hov ? 34 : 22);
    dl->AddRectFilled(p, b, Mix(IM_COL32(255, 255, 255, offA), IM_COL32(255, 255, 255, 240), t), r);
    if (g_highContrast)
        dl->AddRect(p, b, Mix(IM_COL32(255, 255, 255, hov ? 200 : 120), color, t), r, 0, 1.2f);
    // glyph bubble
    const float gr = Em() * 0.95f;
    const ImVec2 gc(p.x + Em() * 0.6f + gr, p.y + size.y * 0.5f);
    dl->AddCircleFilled(gc, gr, Mix(IM_COL32(255, 255, 255, 40), color, t));
    const ImVec2 gs = ImGui::CalcTextSize(glyph);
    dl->AddText(ImVec2(gc.x - gs.x * 0.5f, gc.y - gs.y * 0.5f), Mix(IM_COL32(255, 255, 255, 230), IM_COL32_WHITE, t), glyph);
    const ImVec2 ls = ImGui::CalcTextSize(label, nullptr, true);
    dl->AddText(g_fonts.semibold, Em(), ImVec2(gc.x + gr + Em() * 0.45f, p.y + (size.y - ls.y) * 0.5f),
                Mix(IM_COL32(255, 255, 255, 235), IM_COL32(20, 20, 24, 255), t), label, ImGui::FindRenderedTextEnd(label));
    return changed;
}

void StatCard(const char* label, const char* value, const char* unit, ImU32 accent, float width)
{
    const float h = Em() * 3.6f;
    const ImVec2 p = ImGui::GetCursorScreenPos();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 b(p.x + width, p.y + h);
    dl->AddRectFilled(p, b, g_highContrast ? IM_COL32(16, 18, 26, 225) : IM_COL32(255, 255, 255, 16), Em() * 0.8f);
    dl->AddRect(p, b, IM_COL32(255, 255, 255, g_highContrast ? 115 : 18), Em() * 0.8f, 0, g_highContrast ? 1.2f : 1.0f);
    dl->AddCircleFilled(ImVec2(p.x + Em() * 0.85f, p.y + Em() * 0.95f), Em() * 0.22f, accent);
    dl->AddText(g_fonts.semibold, Em() * 0.78f, ImVec2(p.x + Em() * 1.3f, p.y + Em() * 0.5f),
                IM_COL32(255, 255, 255, g_highContrast ? 242 : 190), label);
    const float big = Em() * 1.65f;
    dl->AddText(g_fonts.bold, big, ImVec2(p.x + Em() * 0.7f, p.y + Em() * 1.45f), IM_COL32_WHITE, value);
    const float vw = g_fonts.bold->CalcTextSizeA(big, FLT_MAX, 0, value).x;
    dl->AddText(g_fonts.semibold, Em() * 0.8f, ImVec2(p.x + Em() * 0.85f + vw, p.y + Em() * 2.2f), Alpha(accent, 0.95f), unit);
    ImGui::Dummy(ImVec2(width, h));
}

void AreaChart(const float* values, int count, int offset, float maxValue, ImVec2 size, ImU32 color)
{
    if (!values || count < 2) { ImGui::Dummy(size); return; }
    const ImVec2 p = ImGui::GetCursorScreenPos();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 b(p.x + size.x, p.y + size.y);
    dl->AddRectFilled(p, b, g_highContrast ? IM_COL32(14, 16, 22, 215) : IM_COL32(255, 255, 255, 10), Em() * 0.6f);
    if (g_highContrast) dl->AddRect(p, b, IM_COL32(255, 255, 255, 90), Em() * 0.6f);
    if (maxValue <= 0) maxValue = 1;
    const float dx = size.x / (count - 1);
    std::vector<ImVec2> pts((size_t)count);
    for (int i = 0; i < count; ++i) {
        const int idx = ((offset + i) % count + count) % count;
        const float v = values[idx] / maxValue;
        pts[(size_t)i] = ImVec2(p.x + i * dx, b.y - 3 - (size.y - 8) * std::clamp(v, 0.0f, 1.0f));
    }
    // gradient fill: one quad strip, then fade by height
    const int v0 = dl->VtxBuffer.Size;
    for (int i = 0; i + 1 < count; ++i) {
        const ImVec2 a0 = pts[(size_t)i], a1 = pts[(size_t)(i + 1)];
        // two triangles (AddQuadFilled would anti-alias the seams between strips)
        dl->PrimReserve(6, 4);
        const ImVec2 uv = dl->_Data->TexUvWhitePixel;
        const ImDrawIdx idx = (ImDrawIdx)dl->_VtxCurrentIdx;
        dl->PrimWriteIdx(idx); dl->PrimWriteIdx(idx + 1); dl->PrimWriteIdx(idx + 2);
        dl->PrimWriteIdx(idx); dl->PrimWriteIdx(idx + 2); dl->PrimWriteIdx(idx + 3);
        dl->PrimWriteVtx(a0, uv, IM_COL32_WHITE); dl->PrimWriteVtx(a1, uv, IM_COL32_WHITE);
        dl->PrimWriteVtx(ImVec2(a1.x, b.y), uv, IM_COL32_WHITE); dl->PrimWriteVtx(ImVec2(a0.x, b.y), uv, IM_COL32_WHITE);
    }
    VerticalShade(dl, v0, p, b, Alpha(color, 0.45f), Alpha(color, 0.0f));
    dl->AddPolyline(pts.data(), count, color, ImDrawFlags_None, 2.0f);
    const ImVec2 last = pts.back();
    dl->AddCircleFilled(last, 4.5f, Alpha(color, 0.35f));
    dl->AddCircleFilled(last, 2.8f, IM_COL32_WHITE);
    ImGui::Dummy(size);
}

void Capsule(const char* text, ImU32 color, bool filled)
{
    // A capsule wider than the room left shrinks its text rather than being cut off.
    const float room = ImGui::GetContentRegionAvail().x - Em();
    ImVec2 ts = ImGui::CalcTextSize(text);
    const float fit = room > Em() * 4 && ts.x > room ? std::max(0.72f, room / ts.x) : 1.0f;
    std::string cut;
    if (ts.x * fit > room && room > Em() * 4) {
        cut = text;
        while (cut.size() > 4 && ImGui::CalcTextSize((cut + "...").c_str()).x * fit > room) cut.pop_back();
        while (!cut.empty() && (cut.back() & 0xC0) == 0x80) cut.pop_back();   // not mid UTF-8 sequence
        if (!cut.empty() && (unsigned char)cut.back() >= 0xC0) cut.pop_back();
        cut += "...";
        text = cut.c_str();
        ts = ImGui::CalcTextSize(text);
    }
    ts.x *= fit;
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const ImVec2 sz(ts.x + Em() * 1.0f, ts.y + Em() * 0.3f);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(p, ImVec2(p.x + sz.x, p.y + sz.y),
                      filled ? color : Alpha(color, g_highContrast ? 0.30f : 0.18f), sz.y * 0.5f);
    if (g_highContrast && !filled)
        dl->AddRect(p, ImVec2(p.x + sz.x, p.y + sz.y), Alpha(color, 0.85f), sz.y * 0.5f);
    dl->AddText(ImGui::GetFont(), Em() * fit, ImVec2(p.x + Em() * 0.5f, p.y + Em() * 0.15f + Em() * (1 - fit) * 0.5f),
                filled ? IM_COL32(10, 10, 12, 255) : Mix(color, IM_COL32_WHITE, g_highContrast ? 0.72f : 0.45f), text);
    ImGui::Dummy(sz);
}

} // namespace Glass
