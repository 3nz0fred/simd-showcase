#include "gpu_fractal.h"
#include "shader_cache.h"
#include "startup.h"
#include <d3dcompiler.h>
#include <cstring>

// The palette here must match Palette() in app.cpp so CPU and GPU images agree.
static const char* kShader = R"(
cbuffer Params : register(b0) {
    uint2 cxBits; uint2 cyBits; uint2 scaleBits; uint width; uint height;
    uint maxIter; uint groupsX; float scF; float cxF; float cyF; uint3 pad;
};
RWTexture2D<unorm float4> outTex : register(u0);
RWStructuredBuffer<uint> groupSums : register(u1);
groupshared uint gsum;

float3 Palette(uint i) {
    float t = i * 0.025;
    return 0.5 + 0.5 * cos(6.2831853 * (t + float3(0.0, 0.15, 0.30)));
}

void Finish(uint3 id, uint3 gid, uint gi, uint i, bool inside) {
    if (gi == 0) gsum = 0;
    GroupMemoryBarrierWithGroupSync();
    if (inside) {
        InterlockedAdd(gsum, i);
        outTex[id.xy] = float4(i >= maxIter ? float3(0, 0, 0) : Palette(i), 1);
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0) groupSums[gid.y * groupsX + gid.x] = gsum;
}

[numthreads(16, 16, 1)]
void CSMainF(uint3 id : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint gi : SV_GroupIndex) {
    bool inside = id.x < width && id.y < height;
    float cr = cxF + ((float)id.x - width * 0.5) * scF;
    float ci = cyF - ((float)id.y - height * 0.5) * scF;
    float zr = 0, zi = 0;
    uint i = 0;
    if (inside) {
        for (; i < maxIter; ++i) {
            float zr2 = zr * zr, zi2 = zi * zi;
            if (zr2 + zi2 > 4.0) break;
            zi = 2.0 * zr * zi + ci;
            zr = zr2 - zi2 + cr;
        }
    }
    Finish(id, gid, gi, i, inside);
}

[numthreads(16, 16, 1)]
void CSMainD(uint3 id : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint gi : SV_GroupIndex) {
    bool inside = id.x < width && id.y < height;
    double sc = asdouble(scaleBits.x, scaleBits.y);
    // float->double conversion only (base SM5 double support); integers < 2^24 are exact.
    double cr = asdouble(cxBits.x, cxBits.y) + (double)((float)id.x - width * 0.5) * sc;
    double ci = asdouble(cyBits.x, cyBits.y) - (double)((float)id.y - height * 0.5) * sc;
    double zr = 0, zi = 0;
    uint i = 0;
    if (inside) {
        for (; i < maxIter; ++i) {
            double zr2 = zr * zr, zi2 = zi * zi;
            if (zr2 + zi2 > 4.0) break;
            zi = 2.0 * zr * zi + ci;
            zr = zr2 - zi2 + cr;
        }
    }
    Finish(id, gid, gi, i, inside);
}
)";

struct GpuParams {
    uint32_t cx[2], cy[2], sc[2];
    uint32_t width, height, maxIter, groupsX;
    float scF, cxF, cyF;
    uint32_t pad[3];
};
static_assert(sizeof(GpuParams) == 64, "cbuffer layout");

template <class T> static void SafeRelease(T*& p) { if (p) { p->Release(); p = nullptr; } }

static ID3D11ComputeShader* Compile(ID3D11Device* dev, const char* entry)
{
    ID3DBlob* blob = nullptr; ID3DBlob* err = nullptr;
    // FXC's optimiser miscompiles the FP64 loop (see gpu_d3d12.cpp), so build it unoptimised.
    const UINT flags = std::strcmp(entry, "CSMainD") == 0 ? (D3DCOMPILE_IEEE_STRICTNESS | D3DCOMPILE_SKIP_OPTIMIZATION)
                                                          : D3DCOMPILE_OPTIMIZATION_LEVEL3;
    HRESULT hr = ShaderCache::CompileHlsl(kShader, std::strlen(kShader), "mandel.hlsl", entry, "cs_5_0",
                            flags, &blob, &err);
    if (err) { OutputDebugStringA((const char*)err->GetBufferPointer()); err->Release(); }
    if (FAILED(hr)) return nullptr;
    ID3D11ComputeShader* cs = nullptr;
    dev->CreateComputeShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, &cs);
    blob->Release();
    return cs;
}

bool GpuFractal::Init(ID3D11Device* dev, ID3D11DeviceContext* ctx)
{
    dev_ = dev; ctx_ = ctx;
    D3D11_FEATURE_DATA_DOUBLES d = {};
    if (SUCCEEDED(dev->CheckFeatureSupport(D3D11_FEATURE_DOUBLES, &d, sizeof(d))))
        doubles_ = d.DoublePrecisionFloatShaderOps != FALSE;

    // D3DCompile is thread-safe and CreateComputeShader is free-threaded: build both shaders off the main thread.
    // (They are only touched from the main thread again once done_ is set.)
    Startup::Async("D3D11", [this, dev] {
        csF_ = Compile(dev, "CSMainF");
        if (doubles_) csD_ = Compile(dev, "CSMainD");
        doubles_ = doubles_ && csD_;
        done_.store(true, std::memory_order_release);
        return csF_ != nullptr;
    });

    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = sizeof(GpuParams);
    bd.Usage = D3D11_USAGE_DYNAMIC;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    dev->CreateBuffer(&bd, nullptr, &cb_);

    D3D11_QUERY_DESC qd = { D3D11_QUERY_TIMESTAMP_DISJOINT, 0 };
    dev->CreateQuery(&qd, &disjoint_);
    qd.Query = D3D11_QUERY_TIMESTAMP;
    dev->CreateQuery(&qd, &tsBegin_);
    dev->CreateQuery(&qd, &tsEnd_);
    return true;
}

void GpuFractal::Shutdown()
{
    SafeRelease(csF_); SafeRelease(csD_); SafeRelease(cb_);
    SafeRelease(srv_); SafeRelease(uav_); SafeRelease(tex_);
    SafeRelease(oldSrv_); SafeRelease(oldTex_);
    SafeRelease(sumsUav_); SafeRelease(sums_); SafeRelease(sumsStaging_);
    SafeRelease(disjoint_); SafeRelease(tsBegin_); SafeRelease(tsEnd_);
}

bool GpuFractal::Resize(int w, int h)
{
    if (w == w_ && h == h_ && tex_) return true;
    // Keep the previous complete image on screen until the new texture has had its first full
    // dispatch; a brand-new texture holds undefined memory until then.
    SafeRelease(uav_);
    if (valid_) { SafeRelease(oldSrv_); SafeRelease(oldTex_); oldSrv_ = srv_; oldTex_ = tex_; srv_ = nullptr; tex_ = nullptr; }
    else { SafeRelease(srv_); SafeRelease(tex_); }
    valid_ = false;
    SafeRelease(sumsUav_); SafeRelease(sums_); SafeRelease(sumsStaging_);
    w_ = w; h_ = h;

    D3D11_TEXTURE2D_DESC td = {};
    td.Width = w; td.Height = h; td.MipLevels = 1; td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE;
    std::vector<uint32_t> poison;
    D3D11_SUBRESOURCE_DATA sd = {};
    if (g_poisonNewTextures) { poison.assign((size_t)w * h, 0xFFC8C800u); sd.pSysMem = poison.data(); sd.SysMemPitch = w * 4; }
    if (FAILED(dev_->CreateTexture2D(&td, g_poisonNewTextures ? &sd : nullptr, &tex_))) return false;
    dev_->CreateUnorderedAccessView(tex_, nullptr, &uav_);
    dev_->CreateShaderResourceView(tex_, nullptr, &srv_);
    const float black[4] = { 0, 0, 0, 1 };
    ctx_->ClearUnorderedAccessViewFloat(uav_, black);   // defined contents from the start

    const int gx = (w + 15) / 16, gy = (h + 15) / 16;
    groups_ = gx * gy;
    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = groups_ * 4;
    bd.Usage = D3D11_USAGE_DEFAULT;
    bd.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
    bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
    bd.StructureByteStride = 4;
    dev_->CreateBuffer(&bd, nullptr, &sums_);
    dev_->CreateUnorderedAccessView(sums_, nullptr, &sumsUav_);
    bd.Usage = D3D11_USAGE_STAGING;
    bd.BindFlags = 0;
    bd.MiscFlags = 0;
    bd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    dev_->CreateBuffer(&bd, nullptr, &sumsStaging_);
    return sumsStaging_ != nullptr;
}

bool GpuFractal::Begin(double cx, double cy, double scale, int width, int height, int maxIter, bool fp64)
{
    if (busy_ || !Ok() || (fp64 && !csD_)) return false;
    if (!Resize(width, height)) return false;

    GpuParams p = {};
    std::memcpy(p.cx, &cx, 8); std::memcpy(p.cy, &cy, 8); std::memcpy(p.sc, &scale, 8);
    p.width = width; p.height = height; p.maxIter = maxIter; p.groupsX = (width + 15) / 16;
    p.scF = (float)scale; p.cxF = (float)cx; p.cyF = (float)cy;
    D3D11_MAPPED_SUBRESOURCE m;
    if (FAILED(ctx_->Map(cb_, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) return false;
    std::memcpy(m.pData, &p, sizeof(p));
    ctx_->Unmap(cb_, 0);

    ctx_->Begin(disjoint_);
    ctx_->End(tsBegin_);
    ctx_->CSSetShader(fp64 ? csD_ : csF_, nullptr, 0);
    ctx_->CSSetConstantBuffers(0, 1, &cb_);
    ID3D11UnorderedAccessView* uavs[2] = { uav_, sumsUav_ };
    ctx_->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
    ctx_->Dispatch((width + 15) / 16, (height + 15) / 16, 1);
    ID3D11UnorderedAccessView* none[2] = {};
    ctx_->CSSetUnorderedAccessViews(0, 2, none, nullptr);
    ctx_->CSSetShader(nullptr, nullptr, 0);
    ctx_->End(tsEnd_);
    ctx_->End(disjoint_);
    ctx_->CopyResource(sumsStaging_, sums_);
    busy_ = true;
    return true;
}

bool GpuFractal::Poll(double& gpuMs, uint64_t& iterations)
{
    if (!busy_) return false;
    D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj;
    if (ctx_->GetData(disjoint_, &dj, sizeof(dj), D3D11_ASYNC_GETDATA_DONOTFLUSH) != S_OK) return false;
    UINT64 t0 = 0, t1 = 0;
    if (ctx_->GetData(tsBegin_, &t0, sizeof(t0), D3D11_ASYNC_GETDATA_DONOTFLUSH) != S_OK) return false;
    if (ctx_->GetData(tsEnd_, &t1, sizeof(t1), D3D11_ASYNC_GETDATA_DONOTFLUSH) != S_OK) return false;
    D3D11_MAPPED_SUBRESOURCE m;
    if (ctx_->Map(sumsStaging_, 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &m) != S_OK) return false;
    uint64_t sum = 0;
    const uint32_t* s = (const uint32_t*)m.pData;
    for (int i = 0; i < groups_; ++i) sum += s[i];
    ctx_->Unmap(sumsStaging_, 0);
    busy_ = false;
    valid_ = true;                       // the dispatch has finished: this texture is now a complete image
    SafeRelease(oldSrv_); SafeRelease(oldTex_);
    iterations = sum;
    gpuMs = dj.Disjoint || dj.Frequency == 0 ? 0.0 : double(t1 - t0) * 1000.0 / double(dj.Frequency);
    return true;
}
