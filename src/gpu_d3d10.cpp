// Direct3D 10 backend: no compute shaders in D3D10, so the fractal runs in a
// ps_4_0 pixel shader over a full-screen triangle (SV_VertexID, no vertex
// buffer) into an R32_UINT render target, which is copied to a staging texture
// and read back as raw iteration counts. FP32 only (SM4 has no doubles).
#include "gpu_backend.h"
#include "shader_cache.h"
#include "fractal_shader.h"

#include <windows.h>
#include <d3d10.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#pragma comment(lib, "d3d10.lib")
#pragma comment(lib, "dxgi.lib")

namespace {

const char* kShader10 = R"(
cbuffer P : register(b0) {
    float cx; float cy; float sc; float pad0;
    int width; int height; int maxIter; int pad1;
    float jx; float jy; float2 pad2;
};

float4 VSMain(uint id : SV_VertexID) : SV_Position {
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}

uint PSMain(float4 pos : SV_Position) : SV_Target {
    // SV_Position is the pixel centre (x + 0.5): floor() recovers the integer index.
    float px = floor(pos.x), py = floor(pos.y);
    float cr = cx + (px - width * 0.5) * sc;
    float ci = cy - (py - height * 0.5) * sc;
    float zr = 0, zi = 0;
    int i = 0;
    [loop] for (; i < maxIter; ++i) {
        float zr2 = zr * zr, zi2 = zi * zi;
        if (zr2 + zi2 > 4.0) break;
        zi = 2.0 * zr * zi + ci;
        zr = zr2 - zi2 + cr;
    }
    return (uint)i;
}
)";

struct Consts {
    float cx, cy, sc, pad0;
    int width, height, maxIter, pad1;
    float jx, jy, pad2[2];
};

std::string VariantShader(const FractalVariant& v)
{
    return std::string("#define TOF(x) ((float)(x))\n#define TOU(x) ((uint)(x))\n"
                       "cbuffer P : register(b0) { float cx; float cy; float sc; float pad0; int width; int height; int maxIterI; int pad1;"
                       " float jx; float jy; float2 pad2; };\n"
                       "uint PSMain(float4 pos : SV_Position) : SV_Target {\n"
                       "float x = floor(pos.x), y = floor(pos.y);\n"
                       "float px = cx + (x - width * 0.5) * sc, py = cy - (y - height * 0.5) * sc;\n"
                       "uint maxIter = (uint)maxIterI;\n") +
           FractalLoopSrc(v.formula, v.smooth != 0, "float") + "return v;\n}\n";
}

template <class T> void Rel(T*& p) { if (p) { p->Release(); p = nullptr; } }

class D3D10Backend final : public ComputeBackend {
public:
    D3D10Backend() { ok_ = Init(); }
    ~D3D10Backend() override
    {
        if (ctx_) {
            ctx_->ClearState();
            ctx_->Flush();
        }
        ReleaseTargets();
        for (auto& [key, vk] : variants_) Rel(vk.ps);
        Rel(qDisjoint_); Rel(qStart_); Rel(qEnd_);
        Rel(cb_); Rel(rs_); Rel(ps_); Rel(vs_);
        Rel(ctx_);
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
            const std::string src = VariantShader(v);
            ID3DBlob* code = Compile("PSMain", "ps_4_0", src.c_str());
            if (!code) { vk.failed = true; return false; }
            ctx_->CreatePixelShader(code->GetBufferPointer(), code->GetBufferSize(), &vk.ps);
            code->Release();
            if (!vk.ps) { vk.failed = true; return Fail("CreatePixelShader (variant)"); }
        }
        return Submit(vk.ps, v, cx, cy, scale, w, h, maxIter);
    }

    bool Submit(ID3D10PixelShader* ps, const FractalVariant& v, double cx, double cy, double scale, int w, int h, int maxIter)
    {
        if (!ok_ || busy_ || w <= 0 || h <= 0) return false;
        if (!EnsureTargets(w, h)) return false;

        Consts c = {};
        c.jx = (float)v.jx; c.jy = (float)v.jy;
        c.cx = (float)cx; c.cy = (float)cy; c.sc = (float)scale;
        c.width = w; c.height = h; c.maxIter = maxIter;
        ctx_->UpdateSubresource(cb_, 0, nullptr, &c, 0, 0);

        ctx_->OMSetRenderTargets(1, &rtv_, nullptr);
        D3D10_VIEWPORT vp = { 0, 0, (UINT)w, (UINT)h, 0.0f, 1.0f };
        ctx_->RSSetViewports(1, &vp);
        ctx_->RSSetState(rs_);
        ctx_->IASetInputLayout(nullptr);
        ctx_->IASetPrimitiveTopology(D3D10_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_->VSSetShader(vs_);
        ctx_->PSSetShader(ps);
        ctx_->PSSetConstantBuffers(0, 1, &cb_);

        qDisjoint_->Begin();
        qStart_->End();
        ctx_->Draw(3, 0);
        qEnd_->End();
        ctx_->CopyResource(staging_, target_);
        qDisjoint_->End();
        ctx_->Flush();

        busy_ = true;
        w_ = w; h_ = h;
        return true;
    }

    bool Poll(double& kernelMs, const uint32_t*& counts) override
    {
        if (!busy_) return false;
        D3D10_QUERY_DATA_TIMESTAMP_DISJOINT dj = {};
        const HRESULT qhr = qDisjoint_->GetData(&dj, sizeof(dj), D3D10_ASYNC_GETDATA_DONOTFLUSH);
        if (qhr == S_FALSE) return false;
        if (FAILED(qhr)) {
            busy_ = false;
            error_ = "D3D10 device removed";
            counts = nullptr;
            return true;
        }

        D3D10_MAPPED_TEXTURE2D m = {};
        const HRESULT hr = staging_->Map(0, D3D10_MAP_READ, D3D10_MAP_FLAG_DO_NOT_WAIT, &m);
        if (hr == DXGI_ERROR_WAS_STILL_DRAWING) return false;
        busy_ = false;
        if (FAILED(hr)) {
            error_ = "Map staging failed";
            counts = nullptr;
            return true;
        }

        host_.resize((size_t)w_ * h_);
        for (int y = 0; y < h_; ++y)
            std::memcpy(host_.data() + (size_t)y * w_, (const uint8_t*)m.pData + (size_t)y * m.RowPitch, (size_t)w_ * 4);
        staging_->Unmap(0);

        UINT64 t0 = 0, t1 = 0;
        kernelMs = 0.0;
        if (!dj.Disjoint && dj.Frequency &&
            qStart_->GetData(&t0, sizeof(t0), D3D10_ASYNC_GETDATA_DONOTFLUSH) == S_OK &&
            qEnd_->GetData(&t1, sizeof(t1), D3D10_ASYNC_GETDATA_DONOTFLUSH) == S_OK &&
            t1 >= t0)
            kernelMs = double(t1 - t0) * 1000.0 / double(dj.Frequency);
        counts = host_.data();
        return true;
    }

private:
    bool Fail(const char* why) { error_ = why; return false; }

    bool Init()
    {
        IDXGIFactory6* factory = nullptr;
        if (SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)))) {
            IDXGIAdapter1* adapter = nullptr;
            for (UINT i = 0; factory->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter)) != DXGI_ERROR_NOT_FOUND; ++i) {
                DXGI_ADAPTER_DESC1 d = {};
                adapter->GetDesc1(&d);
                if (!(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) &&
                    SUCCEEDED(D3D10CreateDevice(adapter, D3D10_DRIVER_TYPE_HARDWARE, nullptr, 0, D3D10_SDK_VERSION, &ctx_))) {
                    adapter->Release();
                    break;
                }
                adapter->Release();
                adapter = nullptr;
            }
            factory->Release();
        }
        if (!ctx_) {
            const HRESULT hr = D3D10CreateDevice(nullptr, D3D10_DRIVER_TYPE_HARDWARE, nullptr, 0, D3D10_SDK_VERSION, &ctx_);
            if (FAILED(hr) || !ctx_) return Fail("No D3D10 hardware device");
        }

        IDXGIDevice* dxgi = nullptr;
        if (SUCCEEDED(ctx_->QueryInterface(__uuidof(IDXGIDevice), (void**)&dxgi))) {
            IDXGIAdapter* ad = nullptr;
            if (SUCCEEDED(dxgi->GetAdapter(&ad))) {
                DXGI_ADAPTER_DESC d = {};
                if (SUCCEEDED(ad->GetDesc(&d))) {
                    char buf[160] = {};
                    WideCharToMultiByte(CP_UTF8, 0, d.Description, -1, buf, sizeof(buf) - 1, nullptr, nullptr);
                    name_ = buf;
                }
                ad->Release();
            }
            dxgi->Release();
        }

        ID3DBlob* vsb = Compile("VSMain", "vs_4_0");
        ID3DBlob* psb = Compile("PSMain", "ps_4_0");
        if (!vsb || !psb) { Rel(vsb); Rel(psb); return Fail("Shader compile"); }
        const HRESULT h1 = ctx_->CreateVertexShader(vsb->GetBufferPointer(), vsb->GetBufferSize(), &vs_);
        const HRESULT h2 = ctx_->CreatePixelShader(psb->GetBufferPointer(), psb->GetBufferSize(), &ps_);
        vsb->Release(); psb->Release();
        if (FAILED(h1) || FAILED(h2)) return Fail("CreateShader");

        D3D10_BUFFER_DESC bd = {};
        bd.ByteWidth = sizeof(Consts);
        bd.Usage = D3D10_USAGE_DEFAULT;
        bd.BindFlags = D3D10_BIND_CONSTANT_BUFFER;
        if (FAILED(ctx_->CreateBuffer(&bd, nullptr, &cb_))) return Fail("CreateBuffer");

        D3D10_RASTERIZER_DESC rd = {};
        rd.FillMode = D3D10_FILL_SOLID;
        rd.CullMode = D3D10_CULL_NONE;
        rd.DepthClipEnable = TRUE;
        if (FAILED(ctx_->CreateRasterizerState(&rd, &rs_))) return Fail("CreateRasterizerState");

        D3D10_QUERY_DESC qd = {};
        qd.Query = D3D10_QUERY_TIMESTAMP_DISJOINT;
        if (FAILED(ctx_->CreateQuery(&qd, &qDisjoint_))) return Fail("CreateQuery");
        qd.Query = D3D10_QUERY_TIMESTAMP;
        if (FAILED(ctx_->CreateQuery(&qd, &qStart_)) || FAILED(ctx_->CreateQuery(&qd, &qEnd_))) return Fail("CreateQuery");
        return true;
    }

    ID3DBlob* Compile(const char* entry, const char* profile, const char* source = kShader10)
    {
        ID3DBlob* code = nullptr; ID3DBlob* err = nullptr;
        if (FAILED(ShaderCache::CompileHlsl(source, std::strlen(source), "mandel10.hlsl", entry, profile,
                              D3DCOMPILE_OPTIMIZATION_LEVEL3 | D3DCOMPILE_IEEE_STRICTNESS, &code, &err))) {
            if (err) { error_ = (const char*)err->GetBufferPointer(); OutputDebugStringA(error_.c_str()); err->Release(); }
            return nullptr;
        }
        if (err) err->Release();
        return code;
    }

    void ReleaseTargets() { Rel(rtv_); Rel(target_); Rel(staging_); tw_ = th_ = 0; }

    bool EnsureTargets(int w, int h)
    {
        if (target_ && tw_ == w && th_ == h) return true;
        ReleaseTargets();
        D3D10_TEXTURE2D_DESC td = {};
        td.Width = w; td.Height = h; td.MipLevels = 1; td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R32_UINT;
        td.SampleDesc.Count = 1;
        td.Usage = D3D10_USAGE_DEFAULT;
        td.BindFlags = D3D10_BIND_RENDER_TARGET;
        if (FAILED(ctx_->CreateTexture2D(&td, nullptr, &target_))) return Fail("CreateTexture2D (target)");
        if (FAILED(ctx_->CreateRenderTargetView(target_, nullptr, &rtv_))) { ReleaseTargets(); return Fail("CreateRenderTargetView"); }
        td.Usage = D3D10_USAGE_STAGING;
        td.BindFlags = 0;
        td.CPUAccessFlags = D3D10_CPU_ACCESS_READ;
        if (FAILED(ctx_->CreateTexture2D(&td, nullptr, &staging_))) { ReleaseTargets(); return Fail("CreateTexture2D (staging)"); }
        tw_ = w; th_ = h;
        return true;
    }

    bool ok_ = false, busy_ = false;
    std::string name_, error_;
    ID3D10Device* ctx_ = nullptr;
    ID3D10VertexShader* vs_ = nullptr;
    ID3D10PixelShader* ps_ = nullptr;
    struct Variant { ID3D10PixelShader* ps = nullptr; bool failed = false; };
    std::map<int, Variant> variants_;   // compiled on first use
    ID3D10Buffer* cb_ = nullptr;
    ID3D10RasterizerState* rs_ = nullptr;
    ID3D10Texture2D* target_ = nullptr;
    ID3D10Texture2D* staging_ = nullptr;
    ID3D10RenderTargetView* rtv_ = nullptr;
    ID3D10Query* qDisjoint_ = nullptr;
    ID3D10Query* qStart_ = nullptr;
    ID3D10Query* qEnd_ = nullptr;
    int tw_ = 0, th_ = 0, w_ = 0, h_ = 0;
    std::vector<uint32_t> host_;
};

} // namespace

ComputeBackend* CreateD3D10Backend() { return new D3D10Backend(); }
