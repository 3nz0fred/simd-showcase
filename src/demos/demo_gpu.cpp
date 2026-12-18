#include "demo_gpu.h"

#include <d3dcompiler.h>
#include <algorithm>

#include "../shader_cache.h"

namespace Demos {

ID3D11ComputeShader* CompileCS(ID3D11Device* dev, const std::string& src, const char* name, const char* entry, std::string* err)
{
    ID3DBlob* blob = nullptr; ID3DBlob* log = nullptr;
    const HRESULT hr = ShaderCache::CompileHlsl(src.data(), src.size(), name, entry, "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, &blob, &log);
    if (FAILED(hr) || !blob) {
        if (err) {
            *err += std::string(entry) + ": ";
            *err += log ? std::string((const char*)log->GetBufferPointer(), log->GetBufferSize()) : "compile failed";
            *err += "\n";
        }
        SafeRelease(log); SafeRelease(blob);
        return nullptr;
    }
    SafeRelease(log);
    ID3D11ComputeShader* cs = nullptr;
    if (FAILED(dev->CreateComputeShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, &cs))) {
        cs = nullptr;
        if (err) *err += std::string(entry) + ": CreateComputeShader failed\n";
    }
    blob->Release();
    return cs;
}

void AsyncShaders::Start(ID3D11Device* dev, std::string source, std::string name, std::vector<Entry> entries)
{
    Join();
    done_ = false; ok_ = false;
    th_ = std::thread([this, dev, source = std::move(source), name = std::move(name), entries = std::move(entries)] {
        std::string err;
        bool ok = true;
        for (const Entry& e : entries) {
            *e.out = CompileCS(dev, source, name.c_str(), e.entry, &err);
            if (!*e.out) ok = false;
        }
        { std::lock_guard<std::mutex> l(mu_); error_ = err; }
        ok_ = ok;
        done_.store(true, std::memory_order_release);
    });
}

bool Tex2D::Create(ID3D11Device* dev, int w_, int h_, DXGI_FORMAT fmt_, bool wantRtv, const void* init, UINT initPitch)
{
    Release();
    w = w_; h = h_; fmt = fmt_;
    D3D11_TEXTURE2D_DESC d = {};
    d.Width = (UINT)w; d.Height = (UINT)h; d.MipLevels = 1; d.ArraySize = 1; d.Format = fmt;
    d.SampleDesc.Count = 1; d.Usage = D3D11_USAGE_DEFAULT;
    d.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS | (wantRtv ? D3D11_BIND_RENDER_TARGET : 0);
    D3D11_SUBRESOURCE_DATA sd = {};
    sd.pSysMem = init; sd.SysMemPitch = initPitch;
    if (FAILED(dev->CreateTexture2D(&d, init ? &sd : nullptr, &tex))) { Release(); return false; }
    if (FAILED(dev->CreateShaderResourceView(tex, nullptr, &srv)) || FAILED(dev->CreateUnorderedAccessView(tex, nullptr, &uav))) { Release(); return false; }
    if (wantRtv && FAILED(dev->CreateRenderTargetView(tex, nullptr, &rtv))) { Release(); return false; }
    return true;
}

void Tex2D::Release() { SafeRelease(rtv); SafeRelease(uav); SafeRelease(srv); SafeRelease(tex); w = h = 0; }

void Tex2D::Clear(ID3D11DeviceContext* ctx, float r, float g, float b, float a)
{
    if (!uav) return;
    if (fmt == DXGI_FORMAT_R32_UINT || fmt == DXGI_FORMAT_R32G32B32A32_UINT || fmt == DXGI_FORMAT_R8_UINT) {
        const UINT v[4] = { (UINT)r, (UINT)g, (UINT)b, (UINT)a };
        ctx->ClearUnorderedAccessViewUint(uav, v);
    } else {
        const float v[4] = { r, g, b, a };
        ctx->ClearUnorderedAccessViewFloat(uav, v);
    }
}

bool Buffer::Create(ID3D11Device* dev, UINT stride_, UINT count_, const void* init, bool raw)
{
    Release();
    stride = stride_; count = count_;
    D3D11_BUFFER_DESC d = {};
    d.ByteWidth = stride * count; d.Usage = D3D11_USAGE_DEFAULT;
    d.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    d.MiscFlags = raw ? D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS : D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
    d.StructureByteStride = raw ? 0 : stride;
    D3D11_SUBRESOURCE_DATA sd = {}; sd.pSysMem = init;
    if (FAILED(dev->CreateBuffer(&d, init ? &sd : nullptr, &buf))) { Release(); return false; }
    D3D11_SHADER_RESOURCE_VIEW_DESC sv = {};
    D3D11_UNORDERED_ACCESS_VIEW_DESC uv = {};
    if (raw) {
        sv.Format = DXGI_FORMAT_R32_TYPELESS; sv.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
        sv.BufferEx.NumElements = d.ByteWidth / 4; sv.BufferEx.Flags = D3D11_BUFFEREX_SRV_FLAG_RAW;
        uv.Format = DXGI_FORMAT_R32_TYPELESS; uv.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
        uv.Buffer.NumElements = d.ByteWidth / 4; uv.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
    } else {
        sv.Format = DXGI_FORMAT_UNKNOWN; sv.ViewDimension = D3D11_SRV_DIMENSION_BUFFER; sv.Buffer.NumElements = count;
        uv.Format = DXGI_FORMAT_UNKNOWN; uv.ViewDimension = D3D11_UAV_DIMENSION_BUFFER; uv.Buffer.NumElements = count;
    }
    if (FAILED(dev->CreateShaderResourceView(buf, &sv, &srv)) || FAILED(dev->CreateUnorderedAccessView(buf, &uv, &uav))) { Release(); return false; }
    return true;
}

void Buffer::Release() { SafeRelease(uav); SafeRelease(srv); SafeRelease(buf); stride = count = 0; }

void Dispatch(ID3D11DeviceContext* ctx, ID3D11ComputeShader* cs, const Bind& b, UINT nx, UINT ny, UINT nz, UINT gx, UINT gy, UINT gz)
{
    if (!cs) return;
    ctx->CSSetShader(cs, nullptr, 0);
    if (!b.srv.empty()) ctx->CSSetShaderResources(0, (UINT)b.srv.size(), b.srv.data());
    if (!b.uav.empty()) ctx->CSSetUnorderedAccessViews(0, (UINT)b.uav.size(), b.uav.data(), nullptr);
    if (!b.cb.empty()) ctx->CSSetConstantBuffers(0, (UINT)b.cb.size(), b.cb.data());
    if (!b.samp.empty()) ctx->CSSetSamplers(0, (UINT)b.samp.size(), b.samp.data());
    ctx->Dispatch((nx + gx - 1) / gx, (ny + gy - 1) / gy, (nz + gz - 1) / gz);
    ID3D11ShaderResourceView* nullSrv[16] = {};
    ID3D11UnorderedAccessView* nullUav[8] = {};
    if (!b.srv.empty()) ctx->CSSetShaderResources(0, (UINT)std::min<size_t>(b.srv.size(), 16), nullSrv);
    if (!b.uav.empty()) ctx->CSSetUnorderedAccessViews(0, (UINT)std::min<size_t>(b.uav.size(), 8), nullUav, nullptr);
    ctx->CSSetShader(nullptr, nullptr, 0);
}

static ID3D11SamplerState* g_samp[3] = {};
static ID3D11SamplerState* MakeSampler(ID3D11Device* dev, D3D11_FILTER f, D3D11_TEXTURE_ADDRESS_MODE m, int slot)
{
    if (g_samp[slot]) return g_samp[slot];
    D3D11_SAMPLER_DESC d = {};
    d.Filter = f; d.AddressU = d.AddressV = d.AddressW = m; d.MaxLOD = D3D11_FLOAT32_MAX;
    dev->CreateSamplerState(&d, &g_samp[slot]);
    return g_samp[slot];
}
ID3D11SamplerState* LinearClamp(ID3D11Device* dev) { return MakeSampler(dev, D3D11_FILTER_MIN_MAG_MIP_LINEAR, D3D11_TEXTURE_ADDRESS_CLAMP, 0); }
ID3D11SamplerState* LinearWrap(ID3D11Device* dev) { return MakeSampler(dev, D3D11_FILTER_MIN_MAG_MIP_LINEAR, D3D11_TEXTURE_ADDRESS_WRAP, 1); }
ID3D11SamplerState* PointClamp(ID3D11Device* dev) { return MakeSampler(dev, D3D11_FILTER_MIN_MAG_MIP_POINT, D3D11_TEXTURE_ADDRESS_CLAMP, 2); }
void ReleaseSamplers() { for (auto*& s : g_samp) SafeRelease(s); }

bool GpuTimer::Create(ID3D11Device* dev)
{
    for (Q& q : q_) {
        D3D11_QUERY_DESC d = { D3D11_QUERY_TIMESTAMP_DISJOINT, 0 };
        if (FAILED(dev->CreateQuery(&d, &q.dj))) return false;
        d.Query = D3D11_QUERY_TIMESTAMP;
        if (FAILED(dev->CreateQuery(&d, &q.t0)) || FAILED(dev->CreateQuery(&d, &q.t1))) return false;
    }
    return true;
}
void GpuTimer::Release() { for (Q& q : q_) { SafeRelease(q.dj); SafeRelease(q.t0); SafeRelease(q.t1); q.pending = false; } }
void GpuTimer::Poll(ID3D11DeviceContext* ctx)
{
    for (Q& q : q_) {
        if (!q.pending) continue;
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj; UINT64 a = 0, b = 0;
        if (ctx->GetData(q.dj, &dj, sizeof(dj), D3D11_ASYNC_GETDATA_DONOTFLUSH) != S_OK) continue;
        if (ctx->GetData(q.t0, &a, sizeof(a), D3D11_ASYNC_GETDATA_DONOTFLUSH) != S_OK) continue;
        if (ctx->GetData(q.t1, &b, sizeof(b), D3D11_ASYNC_GETDATA_DONOTFLUSH) != S_OK) continue;
        q.pending = false;
        if (!dj.Disjoint && dj.Frequency && b > a) ms_ = (double)(b - a) * 1000.0 / (double)dj.Frequency;
    }
}
void GpuTimer::Begin(ID3D11DeviceContext* ctx)
{
    if (!q_[0].dj) return;
    Poll(ctx);
    Q& q = q_[idx_];
    if (q.pending) return;   // ring full: skip timing this frame rather than stall
    ctx->Begin(q.dj); ctx->End(q.t0);
}
void GpuTimer::End(ID3D11DeviceContext* ctx)
{
    if (!q_[0].dj) return;
    Q& q = q_[idx_];
    if (q.pending) return;
    ctx->End(q.t1); ctx->End(q.dj);
    q.pending = true;
    idx_ = (idx_ + 1) % 4;
}

} // namespace Demos
