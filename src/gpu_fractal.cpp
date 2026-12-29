#include "gpu_fractal.h"
#include "fractal_shader.h"
#include "shader_cache.h"
#include "startup.h"
#include <d3dcompiler.h>
#include <cstring>
#include <string>
#include <utility>

using Microsoft::WRL::ComPtr;

// Two outputs from one kernel: colours straight into the display texture (through the same per-count
// table the CPU tiers use), or, with OUTPUT_COUNTS, raw counts for the CPU to colour.
static const char* kShader = R"(
cbuffer Params : register(b0) {
    uint2 cxBits; uint2 cyBits; uint2 scaleBits; uint width; uint height;
    uint maxIter; uint groupsX; float scF; float cxF; float cyF; uint3 pad;
};
#ifdef OUTPUT_COUNTS
RWStructuredBuffer<uint> outCounts : register(u2);
void Finish(uint3 id, uint3 gid, uint gi, uint i, bool inside) {
    if (inside) outCounts[id.y * width + id.x] = i;
}
#else
RWTexture2D<unorm float4> outTex : register(u0);
RWStructuredBuffer<uint> groupSums : register(u1);
StructuredBuffer<uint> lut : register(t0);
groupshared uint ssum[256];

void Finish(uint3 id, uint3 gid, uint gi, uint i, bool inside) {
    ssum[gi] = inside ? i : 0;
    if (inside) {
        uint c = lut[min(i, maxIter)];
        outTex[id.xy] = float4((c & 255) / 255.0, ((c >> 8) & 255) / 255.0, ((c >> 16) & 255) / 255.0, 1);
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128; s > 0; s >>= 1) {
        if (gi < s) ssum[gi] += ssum[gi + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (gi == 0) groupSums[gid.y * groupsX + gid.x] = ssum[0];
}
#endif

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

static ComPtr<ID3D11ComputeShader> Compile(ID3D11Device* dev, const char* entry, bool counts)
{
    ComPtr<ID3DBlob> blob, err;
    const std::string src = std::string(counts ? "#define OUTPUT_COUNTS 1\n" : "") + kShader;
    // FXC's optimiser miscompiles the FP64 loop (see gpu_d3d12.cpp), so build it unoptimised.
    const UINT flags = std::strcmp(entry, "CSMainD") == 0 ? (D3DCOMPILE_IEEE_STRICTNESS | D3DCOMPILE_SKIP_OPTIMIZATION)
                                                          : D3DCOMPILE_OPTIMIZATION_LEVEL3;
    HRESULT hr = ShaderCache::CompileHlsl(src.c_str(), src.size(), "mandel.hlsl", entry, "cs_5_0",
                            flags, &blob, &err);
    if (err) OutputDebugStringA((const char*)err->GetBufferPointer());
    if (FAILED(hr) || !blob) return nullptr;
    ComPtr<ID3D11ComputeShader> cs;
    dev->CreateComputeShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, &cs);
    return cs;
}

static ComPtr<ID3D11ComputeShader> CompileVariant(ID3D11Device* dev, const FractalVariant& v, bool fp64, std::string& errOut)
{
    const std::string src = FractalHlsl(v.formula, v.smooth != 0, fp64);
    ComPtr<ID3DBlob> blob, err;
    const HRESULT hr = ShaderCache::CompileHlsl(src.c_str(), src.size(), "fractal.hlsl", "CSMain", "cs_5_0",
        fp64 ? (D3DCOMPILE_IEEE_STRICTNESS | D3DCOMPILE_SKIP_OPTIMIZATION) : D3DCOMPILE_OPTIMIZATION_LEVEL3, &blob, &err);
    if (err) {
        const char* msg = (const char*)err->GetBufferPointer();
        OutputDebugStringA(msg);
        if (FAILED(hr)) errOut = msg;
    }
    if (FAILED(hr) || !blob) {
        if (errOut.empty()) errOut = "D3D11 variant shader compile failed";
        return nullptr;
    }
    ComPtr<ID3D11ComputeShader> cs;
    dev->CreateComputeShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, &cs);
    if (!cs) errOut = "D3D11 CreateComputeShader (variant) failed";
    return cs;
}

bool GpuFractal::Init(ID3D11Device* dev, ID3D11DeviceContext* ctx)
{
    dev_ = dev; ctx_ = ctx;
    if (!dev_ || !ctx_) return false;
    done_.store(false, std::memory_order_relaxed);
    stopPrewarm_.store(false, std::memory_order_relaxed);
    D3D11_FEATURE_DATA_DOUBLES d = {};
    if (SUCCEEDED(dev->CheckFeatureSupport(D3D11_FEATURE_DOUBLES, &d, sizeof(d))))
        doubles_ = d.DoublePrecisionFloatShaderOps != FALSE;

    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = sizeof(FractalShaderParams);   // the larger of the two layouts
    bd.Usage = D3D11_USAGE_DYNAMIC;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(dev->CreateBuffer(&bd, nullptr, &cb_)) || !cb_) { Shutdown(); return false; }

    D3D11_QUERY_DESC qd = { D3D11_QUERY_TIMESTAMP_DISJOINT, 0 };
    if (FAILED(dev->CreateQuery(&qd, &disjoint_)) || !disjoint_) { Shutdown(); return false; }
    qd.Query = D3D11_QUERY_TIMESTAMP;
    if (FAILED(dev->CreateQuery(&qd, &tsBegin_)) || !tsBegin_ ||
        FAILED(dev->CreateQuery(&qd, &tsEnd_)) || !tsEnd_) { Shutdown(); return false; }

    // D3DCompile is thread-safe and CreateComputeShader is free-threaded: build both shaders off the main thread.
    // (They are only touched from the main thread again once done_ is set.)
    ComPtr<ID3D11Device> devRef = dev_;
    Startup::Async("D3D11", [this, devRef] {
        csF_ = Compile(devRef.Get(), "CSMainF", false);
        if (doubles_) csD_ = Compile(devRef.Get(), "CSMainD", false);
        doubles_ = doubles_ && csD_;
        done_.store(true, std::memory_order_release);
        if (csF_ && !stopPrewarm_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(prewarmMu_);
            if (!stopPrewarm_.load(std::memory_order_acquire) && !prewarmThread_.joinable()) {
                const bool hasDoubles = doubles_;
                prewarmThread_ = std::thread([this, devRef, hasDoubles] { PrewarmVariants(devRef, hasDoubles); });
            }
        }
        return csF_ != nullptr;
    });
    return true;
}

void GpuFractal::PrewarmVariants(ComPtr<ID3D11Device> dev, bool hasDoubles)
{
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    for (bool fp64 : { false, true }) {
        if (fp64 && !hasDoubles) continue;
        for (int f = 0; f < kFormulaCount; ++f) {
            for (int s = 0; s < 2; ++s) {
                if (stopPrewarm_.load(std::memory_order_acquire)) return;
                const FractalVariant v{ f, s, 0.0, 0.0 };
                if (IsPlain(v)) continue;
                const int key = FractalVariantKey(v, fp64);
                {
                    std::lock_guard<std::mutex> lk(variantsMu_);
                    const auto it = variants_.find(key);
                    if (it != variants_.end() && (it->second.cs || it->second.failed)) continue;
                }
                std::string errMsg;
                ComPtr<ID3D11ComputeShader> cs = CompileVariant(dev.Get(), v, fp64, errMsg);
                if (stopPrewarm_.load(std::memory_order_acquire)) return;
                std::lock_guard<std::mutex> lk(variantsMu_);
                Variant& vk = variants_[key];
                if (vk.cs || vk.failed) {
                    // Another path populated this variant; cs releases on scope exit.
                } else if (!cs) {
                    vk.failed = true;
                    vk.error = std::move(errMsg);
                } else {
                    vk.cs = std::move(cs);
                }
            }
        }
    }
}

void GpuFractal::Shutdown()
{
    stopPrewarm_.store(true, std::memory_order_release);
    std::thread th;
    {
        std::lock_guard<std::mutex> lk(prewarmMu_);
        th = std::move(prewarmThread_);
    }
    if (th.joinable()) th.join();

    csF_.Reset(); csD_.Reset(); cb_.Reset();
    countsF_.Reset(); countsD_.Reset(); lutBuf_.Reset(); lutSrv_.Reset();
    countsUav_.Reset(); countsBuf_.Reset(); countsStaging_.Reset(); countsCap_ = 0;
    {
        std::lock_guard<std::mutex> lk(variantsMu_);
        variants_.clear();
    }
    for (int i = 0; i < 2; ++i) { srv_[i].Reset(); uav_[i].Reset(); tex_[i].Reset(); }
    oldSrv_.Reset(); oldTex_.Reset();
    valid_ = false; front_ = 0; back_ = 1;
    sumsUav_.Reset(); sums_.Reset(); sumsStaging_.Reset();
    disjoint_.Reset(); tsBegin_.Reset(); tsEnd_.Reset();
    ctx_.Reset(); dev_.Reset();
}

bool GpuFractal::Resize(int w, int h)
{
    if (w <= 0 || h <= 0) return false;
    if (w == w_ && h == h_ && tex_[0] && tex_[1]) return true;
    // Keep the previous complete image on screen until the new double-buffered pair has had its first full
    // dispatch; a brand-new texture holds undefined memory until then.
    uav_[0].Reset(); uav_[1].Reset();
    if (valid_) {
        oldSrv_ = std::move(srv_[front_]);
        oldTex_ = std::move(tex_[front_]);
    }
    for (int i = 0; i < 2; ++i) { srv_[i].Reset(); tex_[i].Reset(); }
    valid_ = false;
    front_ = 0; back_ = 1;
    sumsUav_.Reset(); sums_.Reset(); sumsStaging_.Reset();
    w_ = 0; h_ = 0; groups_ = 0;

    auto failResize = [&] {
        for (int i = 0; i < 2; ++i) { uav_[i].Reset(); srv_[i].Reset(); tex_[i].Reset(); }
        sumsUav_.Reset(); sums_.Reset(); sumsStaging_.Reset();
        w_ = 0; h_ = 0; groups_ = 0;
        return false;
    };

    D3D11_TEXTURE2D_DESC td = {};
    td.Width = w; td.Height = h; td.MipLevels = 1; td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE;
    std::vector<uint32_t> poison;
    D3D11_SUBRESOURCE_DATA sd = {};
    if (g_poisonNewTextures) { poison.assign((size_t)w * h, 0xFFC8C800u); sd.pSysMem = poison.data(); sd.SysMemPitch = w * 4; }
    for (int i = 0; i < 2; ++i) {
        if (FAILED(dev_->CreateTexture2D(&td, g_poisonNewTextures ? &sd : nullptr, &tex_[i])) || !tex_[i]) return failResize();
        if (FAILED(dev_->CreateUnorderedAccessView(tex_[i].Get(), nullptr, &uav_[i])) || !uav_[i]) return failResize();
        if (FAILED(dev_->CreateShaderResourceView(tex_[i].Get(), nullptr, &srv_[i])) || !srv_[i]) return failResize();
        if (!g_poisonNewTextures) {
            const float black[4] = { 0, 0, 0, 1 };
            ctx_->ClearUnorderedAccessViewFloat(uav_[i].Get(), black);   // defined contents from the start
        }
    }

    const int gx = (w + 15) / 16, gy = (h + 15) / 16;
    const int groups = gx * gy;
    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = groups * 4;
    bd.Usage = D3D11_USAGE_DEFAULT;
    bd.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
    bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
    bd.StructureByteStride = 4;
    if (FAILED(dev_->CreateBuffer(&bd, nullptr, &sums_)) || !sums_) return failResize();
    if (FAILED(dev_->CreateUnorderedAccessView(sums_.Get(), nullptr, &sumsUav_)) || !sumsUav_) return failResize();
    bd.Usage = D3D11_USAGE_STAGING;
    bd.BindFlags = 0;
    bd.MiscFlags = 0;
    bd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    if (FAILED(dev_->CreateBuffer(&bd, nullptr, &sumsStaging_)) || !sumsStaging_) return failResize();
    w_ = w; h_ = h; groups_ = groups;
    return true;
}

bool GpuFractal::EnsureCounts(int width, int height)
{
    const size_t px = (size_t)width * height;
    if (px <= countsCap_) return true;
    countsUav_.Reset(); countsBuf_.Reset(); countsStaging_.Reset(); countsCap_ = 0;
    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = (UINT)(px * 4);
    bd.Usage = D3D11_USAGE_DEFAULT;
    bd.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
    bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
    bd.StructureByteStride = 4;
    if (FAILED(dev_->CreateBuffer(&bd, nullptr, &countsBuf_)) || FAILED(dev_->CreateUnorderedAccessView(countsBuf_.Get(), nullptr, &countsUav_))) return false;
    bd.Usage = D3D11_USAGE_STAGING; bd.BindFlags = 0; bd.MiscFlags = 0; bd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    if (FAILED(dev_->CreateBuffer(&bd, nullptr, &countsStaging_))) return false;
    countsCap_ = px;
    return true;
}

bool GpuFractal::EnsureLut()
{
    if (lutSrv_) return true;
    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = 65536 * 4;
    bd.Usage = D3D11_USAGE_DYNAMIC;
    bd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
    bd.StructureByteStride = 4;
    return SUCCEEDED(dev_->CreateBuffer(&bd, nullptr, &lutBuf_)) && SUCCEEDED(dev_->CreateShaderResourceView(lutBuf_.Get(), nullptr, &lutSrv_));
}

bool GpuFractal::Begin(double cx, double cy, double scale, int width, int height, int maxIter, bool fp64, const uint32_t* lut)
{
    if (busy_ || !Ok() || (fp64 && !csD_)) return false;
    ID3D11ComputeShader* cs = fp64 ? csD_.Get() : csF_.Get();
    if (!lut) {   // the counts build is only needed by some colouring options, so it is made on first use
        ComPtr<ID3D11ComputeShader>& counts = fp64 ? countsD_ : countsF_;
        if (!counts) counts = Compile(dev_.Get(), fp64 ? "CSMainD" : "CSMainF", true);
        cs = counts.Get();
    }
    GpuParams p = {};
    std::memcpy(p.cx, &cx, 8); std::memcpy(p.cy, &cy, 8); std::memcpy(p.sc, &scale, 8);
    p.width = width; p.height = height; p.maxIter = maxIter; p.groupsX = (width + 15) / 16;
    p.scF = (float)scale; p.cxF = (float)cx; p.cyF = (float)cy;
    return BeginImpl(cs, &p, sizeof(p), width, height, lut, maxIter);
}

bool GpuFractal::SupportsVariant(const FractalVariant& v, bool fp64) const
{
    if (!Ok() || (fp64 && !csD_)) return false;
    if (IsPlain(v)) return true;
    std::lock_guard<std::mutex> lk(variantsMu_);
    const auto it = variants_.find(FractalVariantKey(v, fp64));
    return it == variants_.end() || !it->second.failed;
}

bool GpuFractal::BeginVariant(const FractalVariant& v, double cx, double cy, double scale, int width, int height, int maxIter, bool fp64)
{
    if (busy_ || !Ok() || (fp64 && !csD_)) return false;
    const int key = FractalVariantKey(v, fp64);
    ID3D11ComputeShader* cs = nullptr;
    {
        std::lock_guard<std::mutex> lk(variantsMu_);
        const auto it = variants_.find(key);
        if (it != variants_.end()) {
            if (it->second.failed) {
                if (!it->second.error.empty()) error_ = it->second.error;
                return false;
            }
            cs = it->second.cs.Get();
        }
    }
    if (!cs) {
        std::string errMsg;
        ComPtr<ID3D11ComputeShader> compiled = CompileVariant(dev_.Get(), v, fp64, errMsg);
        std::lock_guard<std::mutex> lk(variantsMu_);
        Variant& vk = variants_[key];
        if (vk.cs) {
            cs = vk.cs.Get();
        } else if (vk.failed) {
            if (!vk.error.empty()) error_ = vk.error;
            return false;
        } else if (!compiled) {
            vk.failed = true;
            vk.error = errMsg;
            error_ = std::move(errMsg);
            return false;
        } else {
            vk.cs = std::move(compiled);
            cs = vk.cs.Get();
        }
    }
    const FractalShaderParams p = MakeFractalShaderParams(v, cx, cy, scale, width, height, maxIter);
    return BeginImpl(cs, &p, sizeof(p), width, height, nullptr, maxIter);
}

bool GpuFractal::BeginImpl(ID3D11ComputeShader* cs, const void* constants, size_t bytes, int width, int height, const uint32_t* lut, int maxIter)
{
    if (!cs || !cb_ || !disjoint_ || !tsBegin_ || !tsEnd_ || width <= 0 || height <= 0) return false;
    countsMode_ = lut == nullptr;
    if (countsMode_) { if (!EnsureCounts(width, height)) return false; }
    else {
        if (maxIter > 65535 || !Resize(width, height) || !EnsureLut()) return false;
        D3D11_MAPPED_SUBRESOURCE lm;
        if (FAILED(ctx_->Map(lutBuf_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &lm))) return false;
        std::memcpy(lm.pData, lut, (size_t)(maxIter + 1) * 4);
        ctx_->Unmap(lutBuf_.Get(), 0);
    }
    D3D11_MAPPED_SUBRESOURCE m;
    if (FAILED(ctx_->Map(cb_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) return false;
    std::memcpy(m.pData, constants, bytes);
    ctx_->Unmap(cb_.Get(), 0);

    ctx_->Begin(disjoint_.Get());
    ctx_->End(tsBegin_.Get());
    ctx_->CSSetShader(cs, nullptr, 0);
    ID3D11Buffer* cbs[] = { cb_.Get() };
    ctx_->CSSetConstantBuffers(0, 1, cbs);
    // Variant shaders write their counts to u0; the Mandelbrot shader's counts build uses u2.
    const bool variant = cs != csF_.Get() && cs != csD_.Get() && cs != countsF_.Get() && cs != countsD_.Get();
    ID3D11UnorderedAccessView* uavs[3] = { variant ? countsUav_.Get() : (countsMode_ ? nullptr : uav_[back_].Get()), countsMode_ ? nullptr : sumsUav_.Get(),
                                           countsMode_ && !variant ? countsUav_.Get() : nullptr };
    ctx_->CSSetUnorderedAccessViews(0, 3, uavs, nullptr);
    if (!countsMode_) {
        ID3D11ShaderResourceView* srvs[] = { lutSrv_.Get() };
        ctx_->CSSetShaderResources(0, 1, srvs);
    }
    ctx_->Dispatch((width + 15) / 16, (height + 15) / 16, 1);
    ID3D11UnorderedAccessView* none[3] = {};
    ctx_->CSSetUnorderedAccessViews(0, 3, none, nullptr);
    ID3D11ShaderResourceView* noSrv = nullptr;
    ctx_->CSSetShaderResources(0, 1, &noSrv);
    ctx_->CSSetShader(nullptr, nullptr, 0);
    ctx_->End(tsEnd_.Get());
    ctx_->End(disjoint_.Get());
    if (countsMode_) {
        const D3D11_BOX box = { 0, 0, 0, (UINT)((size_t)width * height * 4), 1, 1 };
        ctx_->CopySubresourceRegion(countsStaging_.Get(), 0, 0, 0, 0, countsBuf_.Get(), 0, &box);
        pixels_ = (size_t)width * height;
    } else ctx_->CopyResource(sumsStaging_.Get(), sums_.Get());
    ctx_->Flush();
    busy_ = true;
    return true;
}

bool GpuFractal::Poll(double& gpuMs, uint64_t& iterations, const uint32_t*& counts)
{
    counts = nullptr;
    if (!busy_) return false;
    auto failDevice = [&] {
        busy_ = false;
        gpuMs = 0.0;
        iterations = 0;
        return true;
    };
    D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj;
    HRESULT hr = ctx_->GetData(disjoint_.Get(), &dj, sizeof(dj), D3D11_ASYNC_GETDATA_DONOTFLUSH);
    if (hr == S_FALSE) return false;
    if (FAILED(hr)) return failDevice();
    UINT64 t0 = 0, t1 = 0;
    hr = ctx_->GetData(tsBegin_.Get(), &t0, sizeof(t0), D3D11_ASYNC_GETDATA_DONOTFLUSH);
    if (hr == S_FALSE) return false;
    if (FAILED(hr)) return failDevice();
    hr = ctx_->GetData(tsEnd_.Get(), &t1, sizeof(t1), D3D11_ASYNC_GETDATA_DONOTFLUSH);
    if (hr == S_FALSE) return false;
    if (FAILED(hr)) return failDevice();
    D3D11_MAPPED_SUBRESOURCE m;
    ID3D11Buffer* staging = countsMode_ ? countsStaging_.Get() : sumsStaging_.Get();
    hr = ctx_->Map(staging, 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &m);
    if (hr == DXGI_ERROR_WAS_STILL_DRAWING) return false;
    if (FAILED(hr)) return failDevice();
    uint64_t sum = 0;
    if (countsMode_) {
        const uint32_t* c = (const uint32_t*)m.pData;
        host_.assign(c, c + pixels_);
        counts = host_.data();
    } else {
        const uint32_t* s = (const uint32_t*)m.pData;
        for (int i = 0; i < groups_; ++i) sum += s[i];
    }
    ctx_->Unmap(staging, 0);
    busy_ = false;
    if (!countsMode_) {
        front_ = back_;
        back_ = front_ ^ 1;
        valid_ = true;                   // the dispatch has finished: srv_[front_] is now a complete image
        oldSrv_.Reset(); oldTex_.Reset();
    }
    iterations = sum;
    gpuMs = dj.Disjoint || dj.Frequency == 0 || t1 < t0 ? 0.0 : double(t1 - t0) * 1000.0 / double(dj.Frequency);
    return true;
}
