// Direct3D 9 backend: no compute shaders in D3D9, so the fractal runs in a
// ps_3_0 pixel shader over a full-screen quad (pre-transformed XYZRHW
// vertices) into an R32F render target; iteration counts are read back with
// GetRenderTargetData. FP32 only (SM3 has no doubles).
#include "gpu_backend.h"
#include "shader_cache.h"
#include "fractal_shader.h"
#include "startup.h"

#include <windows.h>
#include <d3d9.h>
#include <d3dcompiler.h>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#pragma comment(lib, "d3d9.lib")

namespace {

// ps_3_0 dynamic loops need literal trip counts of at most 255, so the
// iteration loop is nested (outer blocks x inner 128) with an early exit.
// That caps maxIter at 128 * 128 = 16384 (the app's maximum is 8000).
constexpr int kMaxIterD3D9 = 128 * 128;

const char* kShader9 = R"(
float4 P0 : register(c0);   // cx, cy, scale, maxIter
float4 P1 : register(c1);   // width, height, 0, 0

float4 PSMain(float2 vpos : VPOS) : COLOR0 {
    // VPOS is the integer pixel coordinate; floor() also tolerates a +0.5 centre.
    float px = floor(vpos.x), py = floor(vpos.y);
    float cr = P0.x + (px - P1.x * 0.5) * P0.z;
    float ci = P0.y - (py - P1.y * 0.5) * P0.z;
    float zr = 0, zi = 0;
    float n = 0;
    float maxIter = P0.w;
    bool done = false;
    [loop] for (int blk = 0; blk < 128; ++blk) {
        [loop] for (int j = 0; j < 128; ++j) {
            if (n >= maxIter) { done = true; break; }
            float zr2 = zr * zr, zi2 = zi * zi;
            if (zr2 + zi2 > 4.0) { done = true; break; }
            zi = 2.0 * zr * zi + ci;
            zr = zr2 - zi2 + cr;
            n += 1.0;
        }
        if (done) break;
    }
    return float4(n, 0, 0, 1);
}
)";

// The same loop for another formula. SM3 has no integers, so a smooth result is returned as
// count * 256 + fraction * 255 (exact in a float up to 2^24) and repacked after readback.
std::string VariantShader9(const FractalVariant& v)
{
    const bool smooth = v.smooth != 0;
    std::string s = "#define TOF(x) (x)\nfloat4 P0 : register(c0); float4 P1 : register(c1); float4 P2 : register(c2);\n"
        "float4 PSMain(float2 vpos : VPOS) : COLOR0 {\n"
        "float x = floor(vpos.x), y = floor(vpos.y);\n"
        "float px = P0.x + (x - P1.x * 0.5) * P0.z, py = P0.y - (y - P1.y * 0.5) * P0.z;\n"
        "float jx = P2.x, jy = P2.y;\n";
    s += FractalInitSrc(v.formula, "float");
    s += "float n = 0, m2 = 0, maxIter = P0.w;\nbool done = false;\n"
         "[loop] for (int blk = 0; blk < 128; ++blk) {\n[loop] for (int j = 0; j < 128; ++j) {\n"
         "if (n >= maxIter) { done = true; break; }\n"
         "float zr2 = zr * zr, zi2 = zi * zi;\n"
         "if (zr2 + zi2 > " + std::string(smooth ? "65536" : "4") + ") { m2 = zr2 + zi2; done = true; break; }\n";
    s += FractalStepSrc(v.formula, "float");
    s += "n += 1.0;\n}\nif (done) break;\n}\n";
    if (smooth)
        s += "float r = n * 256.0;\nif (n < maxIter) { " + FractalFracSrc(v.formula) + "r += floor(f * 255.0 + 0.5); }\nreturn float4(r, 0, 0, 1);\n}\n";
    else s += "return float4(n, 0, 0, 1);\n}\n";
    return s;
}

struct Vtx { float x, y, z, rhw; };
constexpr DWORD kFvf = D3DFVF_XYZRHW;

template <class T> void Rel(T*& p) { if (p) { p->Release(); p = nullptr; } }

class D3D9Backend final : public ComputeBackend {
public:
    D3D9Backend() { ok_ = Init(); }
    ~D3D9Backend() override
    {
        if (busy_ && qEvent_) {
            // Let the GPU finish before tearing resources down.
            BOOL b = FALSE;
            for (int i = 0; i < 2000 && qEvent_->GetData(&b, sizeof(b), D3DGETDATA_FLUSH) == S_FALSE; ++i) Sleep(1);
        }
        ReleaseTargets();
        Rel(qEvent_); Rel(qDisjoint_); Rel(qStart_); Rel(qEnd_); Rel(qFreq_);
        for (auto& [key, vk] : variants_) Rel(vk.ps);
        Rel(ps_); Rel(dev_); Rel(d3d_);
        if (hwnd_) DestroyWindow(hwnd_);
    }

    bool Ok() const override { return ok_; }
    bool SupportsFp64() const override { return false; }
    const std::string& DeviceName() const override { return name_; }
    const std::string& Error() const override { return error_; }
    bool Busy() const override { return busy_; }

    bool Begin(double cx, double cy, double scale, int w, int h, int maxIter, bool fp64) override
    {
        if (fp64) return false;
        return Submit(ps_, {}, cx, cy, scale, w, h, maxIter);
    }

    bool SupportsVariant(const FractalVariant& v, GpuPrecision p) const override
    {
        if (p != GpuPrecision::FP32 || !ok_) return false;
        if (IsPlain(v)) return true;
        const auto it = variants_.find(FractalVariantKey(v, false));
        return it == variants_.end() || !it->second.failed;
    }

    bool BeginVariant(const FractalVariant& v, double cx, double cy, double scale, int w, int h, int maxIter, GpuPrecision p) override
    {
        if (p != GpuPrecision::FP32 || !ok_) return false;
        if (IsPlain(v)) return Submit(ps_, {}, cx, cy, scale, w, h, maxIter);
        Variant& vk = variants_[FractalVariantKey(v, false)];
        if (vk.failed) return false;
        if (!vk.ps) {
            const std::string src = VariantShader9(v);
            ID3DBlob* code = nullptr; ID3DBlob* err = nullptr;
            const HRESULT hr = ShaderCache::CompileHlsl(src.c_str(), src.size(), "fractal9.hlsl", "PSMain", "ps_3_0",
                                                        D3DCOMPILE_OPTIMIZATION_LEVEL3 | D3DCOMPILE_IEEE_STRICTNESS, &code, &err);
            if (err) { OutputDebugStringA((const char*)err->GetBufferPointer()); if (FAILED(hr)) error_ = (const char*)err->GetBufferPointer(); err->Release(); }
            if (FAILED(hr)) { if (error_.empty()) error_ = "D3D9 variant compile failed"; vk.failed = true; return false; }
            dev_->CreatePixelShader((const DWORD*)code->GetBufferPointer(), &vk.ps);
            code->Release();
            if (!vk.ps) { vk.failed = true; return Fail("CreatePixelShader (variant) failed"); }
        }
        return Submit(vk.ps, v, cx, cy, scale, w, h, maxIter);
    }

    bool Submit(IDirect3DPixelShader9* ps, const FractalVariant& v, double cx, double cy, double scale, int w, int h, int maxIter)
    {
        if (!ok_ || busy_ || w <= 0 || h <= 0) return false;
        if (maxIter > kMaxIterD3D9) { error_ = "maxIter exceeds D3D9 loop capacity"; return false; }
        if (!EnsureTargets(w, h)) return false;

        const float p0[4] = { (float)cx, (float)cy, (float)scale, (float)maxIter };
        const float p1[4] = { (float)w, (float)h, 0.0f, 0.0f };
        // The classic D3D9 half-pixel offset maps texel centres onto pixels.
        const float l = -0.5f, t = -0.5f, r = (float)w - 0.5f, b = (float)h - 0.5f;
        const Vtx quad[4] = { { l, t, 0, 1 }, { r, t, 0, 1 }, { l, b, 0, 1 }, { r, b, 0, 1 } };

        dev_->SetRenderTarget(0, rtSurf_);
        D3DVIEWPORT9 vp = { 0, 0, (DWORD)w, (DWORD)h, 0.0f, 1.0f };
        dev_->SetViewport(&vp);
        dev_->SetRenderState(D3DRS_ZENABLE, FALSE);
        dev_->SetRenderState(D3DRS_CULLMODE, D3DCULL_NONE);
        dev_->SetRenderState(D3DRS_ALPHABLENDENABLE, FALSE);
        dev_->SetRenderState(D3DRS_ALPHATESTENABLE, FALSE);
        dev_->SetRenderState(D3DRS_LIGHTING, FALSE);
        dev_->SetRenderState(D3DRS_SCISSORTESTENABLE, FALSE);
        dev_->SetVertexShader(nullptr);
        dev_->SetFVF(kFvf);
        dev_->SetPixelShader(ps);
        const float p2[4] = { (float)v.jx, (float)v.jy, 0.0f, 0.0f };
        dev_->SetPixelShaderConstantF(2, p2, 1);
        smoothJob_ = v.smooth != 0;
        dev_->SetPixelShaderConstantF(0, p0, 1);
        dev_->SetPixelShaderConstantF(1, p1, 1);

        cpuStart_ = std::chrono::steady_clock::now();
        if (FAILED(dev_->BeginScene())) { error_ = "BeginScene failed"; return false; }
        if (useTs_) {
            qDisjoint_->Issue(D3DISSUE_BEGIN);
            qStart_->Issue(D3DISSUE_END);
        }
        const HRESULT hr = dev_->DrawPrimitiveUP(D3DPT_TRIANGLESTRIP, 2, quad, sizeof(Vtx));
        if (useTs_) {
            qEnd_->Issue(D3DISSUE_END);
            qDisjoint_->Issue(D3DISSUE_END);
            qFreq_->Issue(D3DISSUE_END);
        }
        dev_->EndScene();
        if (FAILED(hr)) { error_ = "DrawPrimitiveUP failed"; return false; }
        qEvent_->Issue(D3DISSUE_END);

        busy_ = true;
        w_ = w; h_ = h;
        return true;
    }

    bool Poll(double& kernelMs, const uint32_t*& counts) override
    {
        if (!busy_) return false;
        BOOL evDone = FALSE;
        const HRESULT qhr = qEvent_->GetData(&evDone, sizeof(evDone), D3DGETDATA_FLUSH);
        if (qhr == S_FALSE) return false;
        // Without timestamp queries this is CPU time from Begin() to the first
        // Poll() that sees completion (includes the poll interval).
        const double cpuMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cpuStart_).count();
        busy_ = false;
        if (FAILED(qhr)) {
            error_ = "D3D9 device lost";
            counts = nullptr;
            return true;
        }

        kernelMs = cpuMs;
        if (useTs_) {
            BOOL disjoint = TRUE; UINT64 t0 = 0, t1 = 0, freq = 0;
            if (qDisjoint_->GetData(&disjoint, sizeof(disjoint), D3DGETDATA_FLUSH) == S_OK && !disjoint &&
                qStart_->GetData(&t0, sizeof(t0), D3DGETDATA_FLUSH) == S_OK &&
                qEnd_->GetData(&t1, sizeof(t1), D3DGETDATA_FLUSH) == S_OK &&
                qFreq_->GetData(&freq, sizeof(freq), D3DGETDATA_FLUSH) == S_OK && freq && t1 >= t0)
                kernelMs = double(t1 - t0) * 1000.0 / double(freq);
        }

        if (FAILED(dev_->GetRenderTargetData(rtSurf_, sysSurf_))) {
            error_ = "GetRenderTargetData failed";
            counts = nullptr;
            return true;
        }
        D3DLOCKED_RECT lr = {};
        if (FAILED(sysSurf_->LockRect(&lr, nullptr, D3DLOCK_READONLY))) {
            error_ = "LockRect failed";
            counts = nullptr;
            return true;
        }
        host_.resize((size_t)w_ * h_);
        for (int y = 0; y < h_; ++y) {
            const float* src = (const float*)((const uint8_t*)lr.pBits + (size_t)y * lr.Pitch);
            uint32_t* dst = host_.data() + (size_t)y * w_;
            for (int x = 0; x < w_; ++x) {
                const float v = src[x];
                const uint32_t n = (std::isfinite(v) && v > 0.0f) ? (uint32_t)(v + 0.5f) : 0u;
                dst[x] = smoothJob_ ? (n >> 8) | (((n & 255u) * 257u) << 16) : n;
            }
        }
        sysSurf_->UnlockRect();
        counts = host_.data();
        return true;
    }

private:
    bool Fail(const char* why) { error_ = why; return false; }

    bool Init()
    {
        if (FAILED(Direct3DCreate9Ex(D3D_SDK_VERSION, &d3d_)) || !d3d_) return Fail("Direct3D 9Ex not available");

        D3DADAPTER_IDENTIFIER9 id = {};
        if (SUCCEEDED(d3d_->GetAdapterIdentifier(D3DADAPTER_DEFAULT, 0, &id))) name_ = id.Description;

        D3DDISPLAYMODE dm = {};
        const D3DFORMAT adapterFmt = SUCCEEDED(d3d_->GetAdapterDisplayMode(D3DADAPTER_DEFAULT, &dm)) ? dm.Format : D3DFMT_X8R8G8B8;
        if (FAILED(d3d_->CheckDeviceFormat(D3DADAPTER_DEFAULT, D3DDEVTYPE_HAL, adapterFmt,
                                           D3DUSAGE_RENDERTARGET, D3DRTYPE_TEXTURE, D3DFMT_R32F)))
            return Fail("R32F render target not supported");

        // Windows die with the thread that made them, so on the startup worker thread this is a window the main thread pre-created.
        hwnd_ = Startup::AcquireHiddenWindow(L"STATIC", L"d3d9-hidden", WS_POPUP, 1, 1);
        if (!hwnd_) return Fail("CreateWindow failed");

        D3DPRESENT_PARAMETERS pp = {};
        pp.Windowed = TRUE;
        pp.SwapEffect = D3DSWAPEFFECT_DISCARD;
        pp.BackBufferFormat = D3DFMT_UNKNOWN;
        pp.BackBufferWidth = 1; pp.BackBufferHeight = 1;
        pp.hDeviceWindow = hwnd_;
        pp.PresentationInterval = D3DPRESENT_INTERVAL_IMMEDIATE;
        const HRESULT hr = d3d_->CreateDeviceEx(D3DADAPTER_DEFAULT, D3DDEVTYPE_HAL, hwnd_,
            D3DCREATE_HARDWARE_VERTEXPROCESSING | D3DCREATE_FPU_PRESERVE | D3DCREATE_MULTITHREADED,
            &pp, nullptr, &dev_);
        if (FAILED(hr) || !dev_) return Fail("CreateDeviceEx (HAL) failed");

        D3DCAPS9 caps = {};
        dev_->GetDeviceCaps(&caps);
        if (caps.PixelShaderVersion < D3DPS_VERSION(3, 0)) return Fail("Pixel shader 3.0 not supported");

        ID3DBlob* code = nullptr; ID3DBlob* err = nullptr;
        if (FAILED(ShaderCache::CompileHlsl(kShader9, std::strlen(kShader9), "mandel9.hlsl", "PSMain", "ps_3_0",
                              D3DCOMPILE_OPTIMIZATION_LEVEL3 | D3DCOMPILE_IEEE_STRICTNESS, &code, &err))) {
            if (err) { error_ = std::string("ps_3_0 compile: ") + (const char*)err->GetBufferPointer(); err->Release(); }
            else error_ = "ps_3_0 compile failed";
            return false;
        }
        if (err) err->Release();
        const HRESULT hp = dev_->CreatePixelShader((const DWORD*)code->GetBufferPointer(), &ps_);
        code->Release();
        if (FAILED(hp)) return Fail("CreatePixelShader failed");

        // Timestamp queries are optional; fall back to CPU time when absent.
        useTs_ = SUCCEEDED(dev_->CreateQuery(D3DQUERYTYPE_TIMESTAMPDISJOINT, &qDisjoint_)) &&
                 SUCCEEDED(dev_->CreateQuery(D3DQUERYTYPE_TIMESTAMP, &qStart_)) &&
                 SUCCEEDED(dev_->CreateQuery(D3DQUERYTYPE_TIMESTAMP, &qEnd_)) &&
                 SUCCEEDED(dev_->CreateQuery(D3DQUERYTYPE_TIMESTAMPFREQ, &qFreq_));
        if (!useTs_) { Rel(qDisjoint_); Rel(qStart_); Rel(qEnd_); Rel(qFreq_); }
        if (FAILED(dev_->CreateQuery(D3DQUERYTYPE_EVENT, &qEvent_))) return Fail("CreateQuery(EVENT) failed");
        return true;
    }

    void ReleaseTargets() { Rel(rtSurf_); Rel(rtTex_); Rel(sysSurf_); tw_ = th_ = 0; }

    bool EnsureTargets(int w, int h)
    {
        if (rtTex_ && tw_ == w && th_ == h) return true;
        ReleaseTargets();
        if (FAILED(dev_->CreateTexture(w, h, 1, D3DUSAGE_RENDERTARGET, D3DFMT_R32F, D3DPOOL_DEFAULT, &rtTex_, nullptr)))
            return Fail("Cannot create R32F render target");
        if (FAILED(rtTex_->GetSurfaceLevel(0, &rtSurf_))) { ReleaseTargets(); return Fail("GetSurfaceLevel failed"); }
        if (FAILED(dev_->CreateOffscreenPlainSurface(w, h, D3DFMT_R32F, D3DPOOL_SYSTEMMEM, &sysSurf_, nullptr))) {
            ReleaseTargets();
            return Fail("Cannot create system-memory surface");
        }
        tw_ = w; th_ = h;
        return true;
    }

    bool ok_ = false, busy_ = false, useTs_ = false;
    std::string name_, error_;
    HWND hwnd_ = nullptr;
    IDirect3D9Ex* d3d_ = nullptr;
    IDirect3DDevice9Ex* dev_ = nullptr;
    IDirect3DPixelShader9* ps_ = nullptr;
    struct Variant { IDirect3DPixelShader9* ps = nullptr; bool failed = false; };
    std::map<int, Variant> variants_;   // compiled on first use
    bool smoothJob_ = false;
    IDirect3DTexture9* rtTex_ = nullptr;
    IDirect3DSurface9* rtSurf_ = nullptr;
    IDirect3DSurface9* sysSurf_ = nullptr;
    IDirect3DQuery9* qEvent_ = nullptr;
    IDirect3DQuery9* qDisjoint_ = nullptr;
    IDirect3DQuery9* qStart_ = nullptr;
    IDirect3DQuery9* qEnd_ = nullptr;
    IDirect3DQuery9* qFreq_ = nullptr;
    std::chrono::steady_clock::time_point cpuStart_;
    int tw_ = 0, th_ = 0, w_ = 0, h_ = 0;
    std::vector<uint32_t> host_;
};

} // namespace

ComputeBackend* CreateD3D9Backend() { return new D3D9Backend(); }
