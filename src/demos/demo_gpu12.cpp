#include "demo_gpu12.h"

#include <d3d12sdklayers.h>
#include <dxgi1_6.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "../glass_ui.h"
#include "../shader_cache.h"
#include "demo_shaders.h"

namespace Demos {

using Microsoft::WRL::ComPtr;

namespace {

constexpr D3D12_RESOURCE_STATES kRead = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
constexpr D3D12_RESOURCE_STATES kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

D3D12_RESOURCE_DESC BufferDesc(uint64_t bytes, D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE)
{
    D3D12_RESOURCE_DESC d = {};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = bytes; d.Height = 1; d.DepthOrArraySize = 1; d.MipLevels = 1;
    d.SampleDesc.Count = 1; d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; d.Flags = flags;
    return d;
}

ComPtr<ID3D12Resource> NewBuffer(ID3D12Device* dev, D3D12_HEAP_TYPE type, uint64_t bytes, D3D12_RESOURCE_STATES state,
                                 D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE)
{
    D3D12_HEAP_PROPERTIES hp = {}; hp.Type = type;
    const D3D12_RESOURCE_DESC d = BufferDesc(std::max<uint64_t>(bytes, 4), flags);
    ComPtr<ID3D12Resource> r;
    if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_PPV_ARGS(&r)))) r.Reset();
    return r;
}

D3D12_STATIC_SAMPLER_DESC Sampler(UINT reg, D3D12_FILTER f, D3D12_TEXTURE_ADDRESS_MODE m, UINT aniso = 1)
{
    D3D12_STATIC_SAMPLER_DESC s = {};
    s.Filter = f; s.AddressU = s.AddressV = s.AddressW = m; s.MaxAnisotropy = aniso;
    s.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER; s.MaxLOD = D3D12_FLOAT32_MAX;
    s.ShaderRegister = reg; s.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    return s;
}

typedef HRESULT(WINAPI* SerializeFn)(const D3D12_ROOT_SIGNATURE_DESC*, D3D_ROOT_SIGNATURE_VERSION, ID3DBlob**, ID3DBlob**);
typedef HRESULT(WINAPI* DebugInterfaceFn)(REFIID, void**);

std::atomic<bool> g_debugLayer{ false };

bool IsDebugLayerEnabled()
{
    if (g_debugLayer.load(std::memory_order_relaxed)) return true;
    char buf[16] = {};
    const DWORD n = GetEnvironmentVariableA("SIMD_D3D12_DEBUG", buf, sizeof(buf));
    return n > 0 && std::strcmp(buf, "1") == 0;
}

void LogDebug(const char* msg)
{
    OutputDebugStringA(msg);
    OutputDebugStringA("\n");
    std::fprintf(stderr, "%s\n", msg);
}

} // namespace

// ------------------------------------------------------------------------------------------------ device

void Gpu12::SetDebugLayer(bool enable)
{
    g_debugLayer.store(enable, std::memory_order_relaxed);
}

std::unique_ptr<Gpu12> Gpu12::Create(ID3D11Device* dev, ID3D11DeviceContext* ctx, std::string* why)
{
    std::unique_ptr<Gpu12> g(new Gpu12());
    std::string reason;
    if (!g->Init(dev, ctx, &reason)) { if (why) *why = reason; return nullptr; }
    return g;
}

bool Gpu12::Init(ID3D11Device* dev, ID3D11DeviceContext* ctx, std::string* why)
{
    const auto fail = [&](const char* s) { *why = s; return false; };
    if (!Shaders::Dxil("gpu12", "CSTest").size) return fail("built without DXIL (dxc not found)");

    // The D3D12 device must sit on the adapter D3D11 renders with, or the textures cannot be shared.
    ComPtr<IDXGIDevice> dxgi;
    ComPtr<IDXGIAdapter> adapter;
    DXGI_ADAPTER_DESC ad = {};
    if (FAILED(dev->QueryInterface(IID_PPV_ARGS(&dxgi))) || FAILED(dxgi->GetAdapter(&adapter)) || FAILED(adapter->GetDesc(&ad)))
        return fail("no DXGI adapter");
    ComPtr<IDXGIAdapter1> a1;
    DXGI_ADAPTER_DESC1 d1 = {};
    if (FAILED(adapter.As(&a1)) || FAILED(a1->GetDesc1(&d1)) || (d1.Flags & DXGI_ADAPTER_FLAG_SOFTWARE))
        return fail("software adapter");

    bool debugActive = false;
    if (IsDebugLayerEnabled()) {
        HMODULE d3d12Mod = GetModuleHandleW(L"d3d12.dll");
        if (!d3d12Mod) d3d12Mod = LoadLibraryW(L"d3d12.dll");
        const auto getDebug = d3d12Mod ? reinterpret_cast<DebugInterfaceFn>(GetProcAddress(d3d12Mod, "D3D12GetDebugInterface")) : nullptr;
        ComPtr<ID3D12Debug> debug;
        if (getDebug && SUCCEEDED(getDebug(IID_PPV_ARGS(&debug))) && debug) {
            debug->EnableDebugLayer();
            debugActive = true;
            LogDebug("D3D12 debug layer enabled");
        } else {
            LogDebug("D3D12 debug layer unavailable (Graphics Tools optional feature not installed)");
        }
    }

    if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev_)))) return fail("no D3D12 device");
    if (dev_->GetDeviceRemovedReason() != S_OK) return fail("D3D12 device is removed");

    if (debugActive && SUCCEEDED(dev_.As(&infoQueue_)) && infoQueue_) {
        D3D12_MESSAGE_SEVERITY denySev[] = { D3D12_MESSAGE_SEVERITY_INFO };
        D3D12_INFO_QUEUE_FILTER filter = {};
        filter.DenyList.NumSeverities = _countof(denySev);
        filter.DenyList.pSeverityList = denySev;
        infoQueue_->PushStorageFilter(&filter);
        infoQueue_->SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_CORRUPTION, FALSE);
        infoQueue_->SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_ERROR, FALSE);
        LogDebug("D3D12 InfoQueue severity filter configured (INFO suppressed)");
    }

    char name[256] = {};
    WideCharToMultiByte(CP_UTF8, 0, ad.Description, -1, name, sizeof name - 1, nullptr, nullptr);
    caps_.adapter = name;

    D3D12_FEATURE_DATA_SHADER_MODEL sm = { D3D_SHADER_MODEL_6_7 };
    if (FAILED(dev_->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof sm))) sm.HighestShaderModel = D3D_SHADER_MODEL_5_1;
    caps_.shaderModel = (UINT)sm.HighestShaderModel;
    D3D12_FEATURE_DATA_D3D12_OPTIONS o0 = {};
    dev_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &o0, sizeof o0);
    if (sm.HighestShaderModel < D3D_SHADER_MODEL_6_6 || o0.ResourceBindingTier < D3D12_RESOURCE_BINDING_TIER_3)
        return fail("needs Shader Model 6.6 and resource binding tier 3");
    D3D12_FEATURE_DATA_D3D12_OPTIONS1 o1 = {};
    if (SUCCEEDED(dev_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &o1, sizeof o1))) { caps_.waveOps = o1.WaveOps; caps_.waveLanes = o1.WaveLaneCountMin; }
    D3D12_FEATURE_DATA_D3D12_OPTIONS4 o4 = {};
    if (SUCCEEDED(dev_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &o4, sizeof o4))) caps_.fp16 = o4.Native16BitShaderOpsSupported;
    const D3D_FEATURE_LEVEL reqLevels[] = {
        D3D_FEATURE_LEVEL_12_2, D3D_FEATURE_LEVEL_12_1, D3D_FEATURE_LEVEL_12_0,
        D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0
    };
    D3D12_FEATURE_DATA_FEATURE_LEVELS fl = { (UINT)_countof(reqLevels), reqLevels, D3D_FEATURE_LEVEL_11_0 };
    if (SUCCEEDED(dev_->CheckFeatureSupport(D3D12_FEATURE_FEATURE_LEVELS, &fl, sizeof fl)))
        caps_.fl12_2 = fl.MaxSupportedFeatureLevel >= D3D_FEATURE_LEVEL_12_2;
    D3D12_FEATURE_DATA_D3D12_OPTIONS5 o5 = {};
    if (SUCCEEDED(dev_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &o5, sizeof o5)))
        caps_.raytracingTier = (int)o5.RaytracingTier;
    D3D12_FEATURE_DATA_D3D12_OPTIONS6 o6 = {};
    if (SUCCEEDED(dev_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS6, &o6, sizeof o6)))
        caps_.vrsTier = (int)o6.VariableShadingRateTier;
    D3D12_FEATURE_DATA_D3D12_OPTIONS7 o7 = {};
    if (SUCCEEDED(dev_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS7, &o7, sizeof o7))) {
        caps_.meshShaderTier = (int)o7.MeshShaderTier;
        caps_.samplerFeedbackTier = (int)o7.SamplerFeedbackTier;
    }
#if defined(D3D12_WORK_GRAPHS_BACKING_MEMORY_ALIGNMENT_IN_BYTES) || defined(D3D12_WORK_GRAPHS_TIER_1_0)
    D3D12_FEATURE_DATA_D3D12_OPTIONS21 o21 = {};
    if (SUCCEEDED(dev_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS21, &o21, sizeof o21)))
        caps_.workGraphsTier = (int)o21.WorkGraphsTier;
#endif

    // A direct queue: the ocean rasterises, and a direct queue runs compute too.
    D3D12_COMMAND_QUEUE_DESC qd = {};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    if (FAILED(dev_->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue_))) || FAILED(queue_->GetTimestampFrequency(&tsFreq_)) || !tsFreq_)
        return fail("no command queue");
    for (Frame& f : frames_)
        if (FAILED(dev_->CreateCommandAllocator(qd.Type, IID_PPV_ARGS(&f.alloc)))) return fail("no command allocator");
    if (FAILED(dev_->CreateCommandList(0, qd.Type, frames_[0].alloc.Get(), nullptr, IID_PPV_ARGS(&list_))) || FAILED(list_->Close()))
        return fail("no command list");

    const auto heap = [&](D3D12_DESCRIPTOR_HEAP_TYPE t, UINT n, bool visible, ComPtr<ID3D12DescriptorHeap>& out) {
        D3D12_DESCRIPTOR_HEAP_DESC h = {};
        h.Type = t; h.NumDescriptors = n; h.Flags = visible ? D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE : D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
        return SUCCEEDED(dev_->CreateDescriptorHeap(&h, IID_PPV_ARGS(&out)));
    };
    if (!heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kHeapSize, true, heap_) || !heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kHeapSize, false, cpuHeap_) ||
        !heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 64, false, rtvHeap_) || !heap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 16, false, dsvHeap_))
        return fail("no descriptor heaps");
    viewStep_ = dev_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    rtvStep_ = dev_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    dsvStep_ = dev_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
    for (int i = (int)kHeapSize - 1; i >= 0; --i) freeViews_.push_back(i);
    for (int i = 63; i >= 0; --i) freeRtv_.push_back(i);
    for (int i = 15; i >= 0; --i) freeDsv_.push_back(i);

    // Root signature: 16 heap indices, two constant buffers, static samplers. Compute and graphics differ only
    // in s0 (linear clamp for the compute passes, anisotropic wrap for the raster passes).
    const HMODULE d3d12 = GetModuleHandleW(L"d3d12.dll");
    const SerializeFn serialize = d3d12 ? (SerializeFn)GetProcAddress(d3d12, "D3D12SerializeRootSignature") : nullptr;
    if (!serialize) return fail("no root signature serializer");
    D3D12_ROOT_PARAMETER rp[3] = {};
    rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[0].Constants = { 0, 1, 16 };
    rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; rp[1].Descriptor = { 0, 0 };
    rp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; rp[2].Descriptor = { 1, 0 };
    for (int gfx = 0; gfx < 2; ++gfx) {
        const D3D12_STATIC_SAMPLER_DESC samp[3] = {
            gfx ? Sampler(0, D3D12_FILTER_ANISOTROPIC, D3D12_TEXTURE_ADDRESS_MODE_WRAP, 8)
                : Sampler(0, D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_CLAMP),
            Sampler(1, D3D12_FILTER_MIN_MAG_MIP_POINT, D3D12_TEXTURE_ADDRESS_MODE_CLAMP),
            Sampler(2, D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_WRAP) };
        D3D12_ROOT_SIGNATURE_DESC rs = {};
        rs.NumParameters = 3; rs.pParameters = rp; rs.NumStaticSamplers = gfx ? 2 : 3; rs.pStaticSamplers = samp;
        rs.Flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED;
        ComPtr<ID3DBlob> blob, err;
        ComPtr<ID3D12RootSignature>& out = gfx ? rsGraphics_ : rsCompute_;
        if (FAILED(serialize(&rs, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err)) ||
            FAILED(dev_->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&out))))
            return fail("root signature rejected");
    }

    D3D12_QUERY_HEAP_DESC qh = {};
    qh.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP; qh.Count = kFrames * kTimers * 2;
    queryBuf_ = NewBuffer(dev_.Get(), D3D12_HEAP_TYPE_READBACK, qh.Count * 8ull, D3D12_RESOURCE_STATE_COPY_DEST);
    if (FAILED(dev_->CreateQueryHeap(&qh, IID_PPV_ARGS(&queries_))) || !queryBuf_) return fail("no timestamp queries");

    // Two shared fences: one signalled by D3D12 (D3D11 waits on it before sampling), one by D3D11
    // (D3D12 waits on it before overwriting a texture D3D11 may still be reading).
    ComPtr<ID3D11Device5> dev5;
    if (FAILED(dev->QueryInterface(IID_PPV_ARGS(&dev5))) || FAILED(ctx->QueryInterface(IID_PPV_ARGS(&ctx11_))) ||
        FAILED(dev->QueryInterface(IID_PPV_ARGS(&dev11_))))
        return fail("D3D11.4 fences unavailable");
    const auto sharedFence = [&](ComPtr<ID3D12Fence>& f12, ComPtr<ID3D11Fence>& f11) {
        HANDLE h = nullptr;
        if (FAILED(dev_->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&f12))) ||
            FAILED(dev_->CreateSharedHandle(f12.Get(), nullptr, GENERIC_ALL, nullptr, &h))) return false;
        const HRESULT hr = dev5->OpenSharedFence(h, IID_PPV_ARGS(&f11));
        CloseHandle(h);
        return SUCCEEDED(hr);
    };
    if (!sharedFence(fenceOut_, fenceOut11_) || !sharedFence(fenceIn_, fenceIn11_)) return fail("shared fence failed");
    event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!event_) return fail("no event");

    psoSeed_ = ShaderCache::Hash64(name);
    LARGE_INTEGER umd = {};
    if (SUCCEEDED(adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umd))) psoSeed_ = ShaderCache::Hash64(&umd, sizeof umd, psoSeed_);

    const Shaders::Blob mip = Shaders::Dxil("gpu12", "CSMip");
    mipPso_.Attach(ComputePso(mip.data, mip.size));
    if (!mipPso_) return fail("DXIL rejected by the driver");
    return true;
}

Gpu12::~Gpu12()
{
    if (!dev_) return;
    if (recording_) { list_->Close(); recording_ = false; }
    WaitIdle();
    DrainDebugMessages();
    infoQueue_.Reset();
    retired_.clear();
    if (event_) CloseHandle(event_);
}

void Gpu12::DrainDebugMessages()
{
    if (!infoQueue_) return;
    const UINT64 count = infoQueue_->GetNumStoredMessages();
    for (UINT64 i = 0; i < count; ++i) {
        SIZE_T len = 0;
        if (FAILED(infoQueue_->GetMessage(i, nullptr, &len)) || len == 0) continue;
        std::vector<uint8_t> buf(len);
        auto* msg = reinterpret_cast<D3D12_MESSAGE*>(buf.data());
        if (SUCCEEDED(infoQueue_->GetMessage(i, msg, &len)) && msg->pDescription) {
            const char* sev = msg->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION ? "CORRUPTION"
                            : msg->Severity == D3D12_MESSAGE_SEVERITY_ERROR      ? "ERROR"
                            : msg->Severity == D3D12_MESSAGE_SEVERITY_WARNING    ? "WARNING"
                                                                                 : "MSG";
            char line[1024];
            std::snprintf(line, sizeof(line), "D3D12 [%s #%d]: %s", sev, static_cast<int>(msg->ID), msg->pDescription);
            LogDebug(line);
        }
    }
    infoQueue_->ClearStoredMessages();
}

bool Gpu12::CheckLost()
{
    if (!lost_ && dev_->GetDeviceRemovedReason() != S_OK) {
        lost_ = true;
        DrainDebugMessages();
    }
    return lost_;
}

bool Gpu12::WaitFence(uint64_t value)
{
    if (!fenceOut_ || fenceOut_->GetCompletedValue() >= value) return true;   // a removed device reports UINT64_MAX
    if (FAILED(fenceOut_->SetEventOnCompletion(value, event_)) || WaitForSingleObject(event_, 5000) != WAIT_OBJECT_0) {
        lost_ = true;   // hung: stop using the path rather than freeze the app
        return false;
    }
    return true;
}

void Gpu12::WaitIdle()
{
    if (queue_ && !lost_) WaitFence(next_);
}

void Gpu12::Collect()
{
    const uint64_t done = fenceOut_->GetCompletedValue();
    size_t keep = 0;
    for (size_t i = 0; i < retired_.size(); ++i) {
        Retired& r = retired_[i];
        if (r.fence > done) { if (keep != i) retired_[keep] = std::move(r); ++keep; continue; }
        for (int v : r.srvUav) freeViews_.push_back(v);
        for (int v : r.rtv) freeRtv_.push_back(v);
        for (int v : r.dsv) freeDsv_.push_back(v);
    }
    retired_.resize(keep);
}

void Gpu12::Retire(ComPtr<ID3D12Resource> res, std::vector<int> srvUav, std::vector<int> rtv, std::vector<int> dsv)
{
    retired_.push_back({ recording_ ? next_ + 1 : next_, std::move(res), std::move(srvUav), std::move(rtv), std::move(dsv) });
}

int Gpu12::Alloc(std::vector<int>& freeList)
{
    if (freeList.empty()) Collect();
    if (freeList.empty()) return -1;
    const int i = freeList.back(); freeList.pop_back();
    return i;
}

D3D12_CPU_DESCRIPTOR_HANDLE Gpu12::CpuView(int i) const
{
    D3D12_CPU_DESCRIPTOR_HANDLE h = cpuHeap_->GetCPUDescriptorHandleForHeapStart();
    h.ptr += (SIZE_T)i * viewStep_;
    return h;
}
D3D12_GPU_DESCRIPTOR_HANDLE Gpu12::GpuView(int i) const
{
    D3D12_GPU_DESCRIPTOR_HANDLE h = heap_->GetGPUDescriptorHandleForHeapStart();
    h.ptr += (UINT64)i * viewStep_;
    return h;
}

// ------------------------------------------------------------------------------------------------ resources

void Gpu12::MakeViews(Res12& r, UINT stride, bool raw)
{
    const auto visible = [&](int i) { D3D12_CPU_DESCRIPTOR_HANDLE h = heap_->GetCPUDescriptorHandleForHeapStart(); h.ptr += (SIZE_T)i * viewStep_; return h; };
    const auto srv = [&](int& slot, UINT mip, UINT count) {
        slot = Alloc(freeViews_);
        if (slot < 0) return;
        D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        if (r.isBuffer) {
            d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            d.Format = raw ? DXGI_FORMAT_R32_TYPELESS : DXGI_FORMAT_UNKNOWN;
            d.Buffer.NumElements = (UINT)(raw ? r.bytes / 4 : r.bytes / stride);
            d.Buffer.StructureByteStride = raw ? 0 : stride;
            d.Buffer.Flags = raw ? D3D12_BUFFER_SRV_FLAG_RAW : D3D12_BUFFER_SRV_FLAG_NONE;
        } else {
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            d.Format = r.format == DXGI_FORMAT_D32_FLOAT ? DXGI_FORMAT_R32_FLOAT : r.format;
            d.Texture2D.MostDetailedMip = mip; d.Texture2D.MipLevels = count;
        }
        dev_->CreateShaderResourceView(r.res, &d, visible(slot));
    };
    const auto uav = [&](int& slot, UINT mip) {
        slot = Alloc(freeViews_);
        if (slot < 0) return;
        D3D12_UNORDERED_ACCESS_VIEW_DESC d = {};
        if (r.isBuffer) {
            d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
            d.Format = raw ? DXGI_FORMAT_R32_TYPELESS : DXGI_FORMAT_UNKNOWN;
            d.Buffer.NumElements = (UINT)(raw ? r.bytes / 4 : r.bytes / stride);
            d.Buffer.StructureByteStride = raw ? 0 : stride;
            d.Buffer.Flags = raw ? D3D12_BUFFER_UAV_FLAG_RAW : D3D12_BUFFER_UAV_FLAG_NONE;
        } else {
            d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            d.Format = r.format;
            d.Texture2D.MipSlice = mip;
        }
        dev_->CreateUnorderedAccessView(r.res, nullptr, &d, visible(slot));
        dev_->CreateUnorderedAccessView(r.res, nullptr, &d, CpuView(slot));
    };
    srv(r.srv, 0, r.mips);
    uav(r.uav, 0);
    if (r.mips > 1) {
        r.mipSrv.assign(r.mips, -1); r.mipUav.assign(r.mips, -1);
        for (UINT m = 0; m < r.mips; ++m) { srv(r.mipSrv[m], m, 1); uav(r.mipUav[m], m); }
    }
}

bool Gpu12::CreateBuffer(Res12& r, UINT stride, UINT count, const void* init, bool raw)
{
    Release(r);
    const uint64_t bytes = (uint64_t)stride * count;
    ComPtr<ID3D12Resource> res = NewBuffer(dev_.Get(), D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_STATE_COMMON,
                                           D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    if (!res) return false;
    r.res = res.Detach(); r.isBuffer = true; r.bytes = std::max<uint64_t>(bytes, 4); r.state = D3D12_RESOURCE_STATE_COMMON;
    MakeViews(r, stride, raw);
    if (r.srv < 0 || r.uav < 0) { Release(r); return false; }
    if (init) {
        const bool own = !recording_;
        if (own && !Begin()) { Release(r); return false; }
        Upload(r, init, bytes);
        if (own) Submit();
    }
    return true;
}

bool Gpu12::CreateTexture(Res12& r, UINT w, UINT h, DXGI_FORMAT fmt, UINT mips, bool renderTarget)
{
    Release(r);
    if (mips == 0) for (UINT s = std::max(w, h); s; s >>= 1) ++mips;
    D3D12_HEAP_PROPERTIES hp = {}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC d = {};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = w; d.Height = h; d.DepthOrArraySize = 1; d.MipLevels = (UINT16)mips; d.Format = fmt; d.SampleDesc.Count = 1;
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | (renderTarget ? D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET : D3D12_RESOURCE_FLAG_NONE);
    D3D12_CLEAR_VALUE cv = {}; cv.Format = fmt;
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COMMON, renderTarget ? &cv : nullptr,
                                             IID_PPV_ARGS(&r.res)))) { r.res = nullptr; return false; }
    r.width = w; r.height = h; r.mips = mips; r.format = fmt; r.state = D3D12_RESOURCE_STATE_COMMON;
    MakeViews(r, 0, false);
    if (r.srv < 0 || r.uav < 0) { Release(r); return false; }
    if (renderTarget) {
        r.rtv = Alloc(freeRtv_);
        if (r.rtv < 0) { Release(r); return false; }
        D3D12_CPU_DESCRIPTOR_HANDLE h0 = rtvHeap_->GetCPUDescriptorHandleForHeapStart(); h0.ptr += (SIZE_T)r.rtv * rtvStep_;
        dev_->CreateRenderTargetView(r.res, nullptr, h0);
    }
    return true;
}

bool Gpu12::CreateDepth(Res12& r, UINT w, UINT h)
{
    Release(r);
    D3D12_HEAP_PROPERTIES hp = {}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC d = {};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = w; d.Height = h; d.DepthOrArraySize = 1; d.MipLevels = 1; d.Format = DXGI_FORMAT_D32_FLOAT; d.SampleDesc.Count = 1;
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    D3D12_CLEAR_VALUE cv = {}; cv.Format = d.Format; cv.DepthStencil.Depth = 1.0f;
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_DEPTH_WRITE, &cv, IID_PPV_ARGS(&r.res)))) {
        r.res = nullptr; return false;
    }
    r.width = w; r.height = h; r.format = d.Format; r.state = D3D12_RESOURCE_STATE_DEPTH_WRITE;
    r.dsv = Alloc(freeDsv_);
    if (r.dsv < 0) { Release(r); return false; }
    D3D12_CPU_DESCRIPTOR_HANDLE h0 = dsvHeap_->GetCPUDescriptorHandleForHeapStart(); h0.ptr += (SIZE_T)r.dsv * dsvStep_;
    dev_->CreateDepthStencilView(r.res, nullptr, h0);
    return true;
}

bool Gpu12::CreateShared(Shared12& s, UINT w, UINT h, DXGI_FORMAT fmt)
{
    Release(s);
    D3D12_HEAP_PROPERTIES hp = {}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC d = {};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = w; d.Height = h; d.DepthOrArraySize = 1; d.MipLevels = 1; d.Format = fmt; d.SampleDesc.Count = 1;
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS;
    Res12& r = s.tex;
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_SHARED, &d, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&r.res)))) {
        r.res = nullptr; return false;
    }
    r.width = w; r.height = h; r.format = fmt; r.state = D3D12_RESOURCE_STATE_COMMON;
    HANDLE handle = nullptr;
    HRESULT hr = dev_->CreateSharedHandle(r.res, nullptr, GENERIC_ALL, nullptr, &handle);
    if (SUCCEEDED(hr)) {
        hr = dev11_->OpenSharedResource1(handle, IID_PPV_ARGS(&s.tex11));
        CloseHandle(handle);
    }
    ComPtr<ID3D11Device> d11;
    ctx11_->GetDevice(&d11);
    if (FAILED(hr) || FAILED(d11->CreateShaderResourceView(s.tex11, nullptr, &s.srv11))) { Release(s); return false; }
    MakeViews(r, 0, false);
    if (r.srv < 0 || r.uav < 0) { Release(s); return false; }
    return true;
}

void Gpu12::Release(Res12& r)
{
    if (!r.res) { r = Res12{}; return; }
    std::vector<int> views = r.mipSrv;
    views.insert(views.end(), r.mipUav.begin(), r.mipUav.end());
    views.push_back(r.srv); views.push_back(r.uav);
    views.erase(std::remove(views.begin(), views.end(), -1), views.end());
    std::vector<int> rtv, dsv;
    if (r.rtv >= 0) rtv.push_back(r.rtv);
    if (r.dsv >= 0) dsv.push_back(r.dsv);
    ComPtr<ID3D12Resource> res;
    res.Attach(r.res);
    Retire(std::move(res), std::move(views), std::move(rtv), std::move(dsv));
    touched_.erase(std::remove(touched_.begin(), touched_.end(), &r), touched_.end());
    r = Res12{};
}

// D3D11 draws a shared texture after the D3D12 work that filled it, so the D3D12 fence alone does not say
// the texture is finished with. Freeing it early hung the GPU (device removed, DXGI_ERROR_DEVICE_HUNG) when
// a demo with long command lists was resized, so wait for the D3D11 queue as well.
void Gpu12::DrainD3D11()
{
    if (lost_ || !fenceIn11_) return;
    ctx11_->Signal(fenceIn11_.Get(), ++inValue_);
    ctx11_->Flush();
    if (FAILED(fenceIn_->SetEventOnCompletion(inValue_, event_)) || WaitForSingleObject(event_, 5000) != WAIT_OBJECT_0) lost_ = true;
}

void Gpu12::Release(Shared12& s)
{
    if (s.tex) DrainD3D11();
    SafeRelease(s.srv11);
    SafeRelease(s.tex11);   // D3D11 keeps its own reference until its queued commands are done
    Release(s.tex);
}

// The GPU writes these, so they stay alive until the submissions that copy into them have finished.
void Gpu12::Release(Readback12& rb)
{
    for (auto& b : rb.buf) if (b) Retire(std::move(b));
    rb = Readback12{};
}

bool Gpu12::CreateReadback(Readback12& rb, uint64_t bytes)
{
    for (int i = 0; i < 3; ++i) {
        if (rb.buf[i]) Retire(std::move(rb.buf[i]));
        rb.buf[i] = NewBuffer(dev_.Get(), D3D12_HEAP_TYPE_READBACK, bytes, D3D12_RESOURCE_STATE_COPY_DEST);
        if (!rb.buf[i]) return false;
        rb.fence[i] = 0;
    }
    rb.bytes = bytes; rb.wr = rb.pending = 0;
    return true;
}

void Gpu12::Release(Accel12& a)
{
    if (a.tlas || a.blas || a.scratch || a.instances || a.srv >= 0) {
        std::vector<int> views;
        if (a.srv >= 0) views.push_back(a.srv);
        if (a.blas) Retire(std::move(a.blas));
        if (a.scratch) Retire(std::move(a.scratch));
        if (a.instances) Retire(std::move(a.instances));
        Retire(std::move(a.tlas), std::move(views));
    }
    a = Accel12{};
}

bool Gpu12::BuildTriangleAccel(Accel12& a, const float* verts3, UINT vertCount, const uint32_t* indices, UINT indexCount)
{
    Release(a);
    if (lost_ || caps_.raytracingTier < 11 || !verts3 || vertCount < 3 || !indices || indexCount < 3) return false;
    ComPtr<ID3D12Device5> d5;
    ComPtr<ID3D12GraphicsCommandList4> l4;
    if (FAILED(dev_.As(&d5)) || FAILED(list_.As(&l4))) return false;

    const uint64_t vbBytes = (uint64_t)vertCount * sizeof(float) * 3;
    const uint64_t ibBytes = (uint64_t)indexCount * sizeof(uint32_t);
    ComPtr<ID3D12Resource> vb = NewBuffer(dev_.Get(), D3D12_HEAP_TYPE_UPLOAD, vbBytes, D3D12_RESOURCE_STATE_GENERIC_READ);
    ComPtr<ID3D12Resource> ib = NewBuffer(dev_.Get(), D3D12_HEAP_TYPE_UPLOAD, ibBytes, D3D12_RESOURCE_STATE_GENERIC_READ);
    if (!vb || !ib) return false;
    const D3D12_RANGE none = {};
    void* p = nullptr;
    if (FAILED(vb->Map(0, &none, &p))) return false;
    std::memcpy(p, verts3, (size_t)vbBytes);
    vb->Unmap(0, nullptr);
    if (FAILED(ib->Map(0, &none, &p))) return false;
    std::memcpy(p, indices, (size_t)ibBytes);
    ib->Unmap(0, nullptr);

    D3D12_RAYTRACING_GEOMETRY_DESC geom = {};
    geom.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
    geom.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
    geom.Triangles.Transform3x4 = 0;
    geom.Triangles.IndexFormat = DXGI_FORMAT_R32_UINT;
    geom.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
    geom.Triangles.IndexCount = indexCount;
    geom.Triangles.VertexCount = vertCount;
    geom.Triangles.IndexBuffer = ib->GetGPUVirtualAddress();
    geom.Triangles.VertexBuffer.StartAddress = vb->GetGPUVirtualAddress();
    geom.Triangles.VertexBuffer.StrideInBytes = sizeof(float) * 3;

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS blasIn = {};
    blasIn.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
    blasIn.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
    blasIn.NumDescs = 1;
    blasIn.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    blasIn.pGeometryDescs = &geom;

    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO blasInfo = {};
    d5->GetRaytracingAccelerationStructurePrebuildInfo(&blasIn, &blasInfo);
    if (blasInfo.ResultDataMaxSizeInBytes == 0) return false;

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS tlasIn = {};
    tlasIn.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
    tlasIn.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
    tlasIn.NumDescs = 1;
    tlasIn.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;

    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO tlasInfo = {};
    d5->GetRaytracingAccelerationStructurePrebuildInfo(&tlasIn, &tlasInfo);
    if (tlasInfo.ResultDataMaxSizeInBytes == 0) return false;

    const auto align256 = [](uint64_t v) { return (std::max<uint64_t>(v, 256) + 255) & ~255ull; };
    const uint64_t scratchBytes = align256(std::max(blasInfo.ScratchDataSizeInBytes, tlasInfo.ScratchDataSizeInBytes));
    const uint64_t blasBytes = align256(blasInfo.ResultDataMaxSizeInBytes);
    const uint64_t tlasBytes = align256(tlasInfo.ResultDataMaxSizeInBytes);

    a.blas = NewBuffer(dev_.Get(), D3D12_HEAP_TYPE_DEFAULT, blasBytes,
                       D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    a.tlas = NewBuffer(dev_.Get(), D3D12_HEAP_TYPE_DEFAULT, tlasBytes,
                       D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    a.scratch = NewBuffer(dev_.Get(), D3D12_HEAP_TYPE_DEFAULT, scratchBytes,
                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    a.instances = NewBuffer(dev_.Get(), D3D12_HEAP_TYPE_UPLOAD, sizeof(D3D12_RAYTRACING_INSTANCE_DESC),
                            D3D12_RESOURCE_STATE_GENERIC_READ);
    if (!a.blas || !a.tlas || !a.scratch || !a.instances) { Release(a); return false; }

    D3D12_RAYTRACING_INSTANCE_DESC inst = {};
    inst.Transform[0][0] = inst.Transform[1][1] = inst.Transform[2][2] = 1.0f;
    inst.InstanceID = 0;
    inst.InstanceMask = 0xFF;
    inst.InstanceContributionToHitGroupIndex = 0;
    inst.Flags = D3D12_RAYTRACING_INSTANCE_FLAG_NONE;
    inst.AccelerationStructure = a.blas->GetGPUVirtualAddress();
    if (FAILED(a.instances->Map(0, &none, &p))) { Release(a); return false; }
    std::memcpy(p, &inst, sizeof inst);
    a.instances->Unmap(0, nullptr);

    tlasIn.InstanceDescs = a.instances->GetGPUVirtualAddress();

    a.srv = Alloc(freeViews_);
    if (a.srv < 0) { Release(a); return false; }
    D3D12_SHADER_RESOURCE_VIEW_DESC srvd = {};
    srvd.Format = DXGI_FORMAT_UNKNOWN;
    srvd.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
    srvd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srvd.RaytracingAccelerationStructure.Location = a.tlas->GetGPUVirtualAddress();
    D3D12_CPU_DESCRIPTOR_HANDLE h = heap_->GetCPUDescriptorHandleForHeapStart();
    h.ptr += (SIZE_T)a.srv * viewStep_;
    dev_->CreateShaderResourceView(nullptr, &srvd, h);

    const bool own = !recording_;
    if (own && !Begin()) { Release(a); return false; }

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC blasBuild = {};
    blasBuild.DestAccelerationStructureData = a.blas->GetGPUVirtualAddress();
    blasBuild.Inputs = blasIn;
    blasBuild.ScratchAccelerationStructureData = a.scratch->GetGPUVirtualAddress();
    l4->BuildRaytracingAccelerationStructure(&blasBuild, 0, nullptr);

    D3D12_RESOURCE_BARRIER uav[2] = {};
    uav[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    uav[0].UAV.pResource = a.blas.Get();
    uav[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    uav[1].UAV.pResource = a.scratch.Get();
    list_->ResourceBarrier(2, uav);

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC tlasBuild = {};
    tlasBuild.DestAccelerationStructureData = a.tlas->GetGPUVirtualAddress();
    tlasBuild.Inputs = tlasIn;
    tlasBuild.ScratchAccelerationStructureData = a.scratch->GetGPUVirtualAddress();
    l4->BuildRaytracingAccelerationStructure(&tlasBuild, 0, nullptr);

    D3D12_RESOURCE_BARRIER tlasBarrier = {};
    tlasBarrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    tlasBarrier.UAV.pResource = a.tlas.Get();
    list_->ResourceBarrier(1, &tlasBarrier);

    Retire(std::move(vb));
    Retire(std::move(ib));

    if (own) Submit();
    return !lost_;
}

// ------------------------------------------------------------------------------------------------ pipelines

ID3D12PipelineState* Gpu12::ComputePso(const void* dxil, size_t size)
{
    if (!dxil || !size) return nullptr;
    D3D12_COMPUTE_PIPELINE_STATE_DESC d = {};
    d.pRootSignature = rsCompute_.Get();
    d.CS = { dxil, size };
    const std::string key = ShaderCache::MakeKey({ std::string_view((const char*)dxil, size), std::to_string(psoSeed_) });
    std::vector<uint8_t> blob;
    ID3D12PipelineState* pso = nullptr;
    if (ShaderCache::Load("pso12", key, blob) && !blob.empty()) {
        d.CachedPSO = { blob.data(), blob.size() };
        if (SUCCEEDED(dev_->CreateComputePipelineState(&d, IID_PPV_ARGS(&pso)))) return pso;
        ShaderCache::Remove("pso12", key);   // stale (driver update)
        d.CachedPSO = {};
    }
    if (FAILED(dev_->CreateComputePipelineState(&d, IID_PPV_ARGS(&pso)))) return nullptr;
    ComPtr<ID3DBlob> cached;
    if (SUCCEEDED(pso->GetCachedBlob(&cached))) ShaderCache::Store("pso12", key, cached->GetBufferPointer(), cached->GetBufferSize());
    return pso;
}

ID3D12PipelineState* Gpu12::GraphicsPso(const void* vs, size_t vsSize, const void* ps, size_t psSize, DXGI_FORMAT rt, bool depthTest)
{
    if (!vsSize || !psSize) return nullptr;
    // The same fixed state the D3D11 path sets: solid, no culling, opaque, optional less-than depth test.
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d = {};
    d.pRootSignature = rsGraphics_.Get();
    d.VS = { vs, vsSize }; d.PS = { ps, psSize };
    d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    d.SampleMask = UINT_MAX;
    d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID; d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE; d.RasterizerState.DepthClipEnable = TRUE;
    d.DepthStencilState.DepthEnable = depthTest; d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
    d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
    d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    d.NumRenderTargets = 1; d.RTVFormats[0] = rt; d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
    d.SampleDesc.Count = 1;
    ID3D12PipelineState* pso = nullptr;
    if (FAILED(dev_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pso)))) return nullptr;
    return pso;
}

// ------------------------------------------------------------------------------------------------ recording

bool Gpu12::Begin()
{
    if (recording_) return true;
    if (CheckLost()) return false;
    Frame& f = frames_[cur_];
    if (!WaitFence(f.fence)) return false;
    // The slot's last submission has finished: harvest its timestamps.
    if (f.timersUsed) {
        const D3D12_RANGE range = { (SIZE_T)cur_ * kTimers * 16, (SIZE_T)(cur_ + 1) * kTimers * 16 };
        uint64_t* ts = nullptr;
        if (SUCCEEDED(queryBuf_->Map(0, &range, (void**)&ts))) {
            for (int i = 0; i < kTimers; ++i) {
                const uint64_t a = ts[(cur_ * kTimers + i) * 2], b = ts[(cur_ * kTimers + i) * 2 + 1];
                if ((f.timersUsed >> i & 1) && b > a) ms_[i] = (double)(b - a) * 1000.0 / (double)tsFreq_;
            }
            const D3D12_RANGE none = {};
            queryBuf_->Unmap(0, &none);
        }
        f.timersUsed = 0;
    }
    Collect();
    if (FAILED(f.alloc->Reset()) || FAILED(list_->Reset(f.alloc.Get(), nullptr))) { CheckLost(); lost_ = true; return false; }
    ID3D12DescriptorHeap* heaps[] = { heap_.Get() };
    list_->SetDescriptorHeaps(1, heaps);
    list_->SetComputeRootSignature(rsCompute_.Get());
    chunk_ = 0; used_ = 0;
    recording_ = true;
    return true;
}

D3D12_GPU_VIRTUAL_ADDRESS Gpu12::Constants(const void* data, size_t size)
{
    Frame& f = frames_[cur_];
    const uint64_t need = (std::max<size_t>(size, 4) + 255) & ~(size_t)255;
    if (used_ + need > kChunk) { ++chunk_; used_ = 0; }
    if (chunk_ >= f.chunks.size()) {
        ComPtr<ID3D12Resource> r = NewBuffer(dev_.Get(), D3D12_HEAP_TYPE_UPLOAD, kChunk, D3D12_RESOURCE_STATE_GENERIC_READ);
        uint8_t* p = nullptr;
        const D3D12_RANGE none = {};
        if (!r || FAILED(r->Map(0, &none, (void**)&p))) { lost_ = true; return 0; }
        f.chunks.push_back(r); f.mapped.push_back(p);
    }
    std::memcpy(f.mapped[chunk_] + used_, data, size);
    const D3D12_GPU_VIRTUAL_ADDRESS va = f.chunks[chunk_]->GetGPUVirtualAddress() + used_;
    used_ += need;
    return va;
}

void Gpu12::Touch(Res12& r)
{
    if (!r.touched) { r.touched = true; touched_.push_back(&r); }
}

void Gpu12::Transition(Res12& r, D3D12_RESOURCE_STATES to)
{
    Touch(r);
    if (r.state == to) return;
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = r.res;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = r.state;
    b.Transition.StateAfter = to;
    list_->ResourceBarrier(1, &b);
    r.state = to;
    r.written = false;
}

void Gpu12::UavBarrier(Res12& r)
{
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = r.res;
    list_->ResourceBarrier(1, &b);
    r.written = false;
}

void Gpu12::Dispatch(ID3D12PipelineState* pso, Res12* const* srv, UINT nsrv, Res12* const* uav, UINT nuav,
                     const void* cb, size_t cbSize, UINT cbSlot, UINT gx, UINT gy, UINT gz,
                     const int* rawSrvSlots)
{
    if (!recording_ || !pso) return;
    UINT slots[16] = {};
    for (UINT i = 0; i < nsrv && i < 8; ++i) {
        if (srv && srv[i] && *srv[i]) { Transition(*srv[i], kRead); slots[i] = (UINT)srv[i]->srv; }
        else if (rawSrvSlots && rawSrvSlots[i] >= 0) { slots[i] = (UINT)rawSrvSlots[i]; }
    }
    for (UINT i = 0; i < nuav && i < 8; ++i) if (uav[i] && *uav[i]) {
        if (uav[i]->state != kWrite) Transition(*uav[i], kWrite);
        else { Touch(*uav[i]); if (uav[i]->written) UavBarrier(*uav[i]); }
        slots[8 + i] = (UINT)uav[i]->uav;
    }
    list_->SetPipelineState(pso);
    list_->SetComputeRoot32BitConstants(0, 16, slots, 0);
    if (cb && cbSize) list_->SetComputeRootConstantBufferView(1 + cbSlot, Constants(cb, cbSize));
    list_->Dispatch(gx, gy, gz);
    for (UINT i = 0; i < nuav && i < 8; ++i) if (uav[i] && *uav[i]) uav[i]->written = true;
}

void Gpu12::Draw(ID3D12PipelineState* pso, Res12* const* srv, UINT nsrv, const void* cb, size_t cbSize,
                 Res12& rt, Res12& depth, bool clearDepth, UINT vertices)
{
    if (!recording_ || !pso || !rt || !depth) return;
    UINT slots[16] = {};
    for (UINT i = 0; i < nsrv && i < 8; ++i) if (srv[i] && *srv[i]) { Transition(*srv[i], kRead); slots[i] = (UINT)srv[i]->srv; }
    Transition(rt, D3D12_RESOURCE_STATE_RENDER_TARGET);
    D3D12_CPU_DESCRIPTOR_HANDLE rtv = rtvHeap_->GetCPUDescriptorHandleForHeapStart(); rtv.ptr += (SIZE_T)rt.rtv * rtvStep_;
    D3D12_CPU_DESCRIPTOR_HANDLE dsv = dsvHeap_->GetCPUDescriptorHandleForHeapStart(); dsv.ptr += (SIZE_T)depth.dsv * dsvStep_;
    list_->SetGraphicsRootSignature(rsGraphics_.Get());
    list_->SetPipelineState(pso);
    list_->SetGraphicsRoot32BitConstants(0, 16, slots, 0);
    if (cb && cbSize) list_->SetGraphicsRootConstantBufferView(1, Constants(cb, cbSize));
    const D3D12_VIEWPORT vp = { 0, 0, (float)rt.width, (float)rt.height, 0, 1 };
    const D3D12_RECT sc = { 0, 0, (LONG)rt.width, (LONG)rt.height };
    list_->RSSetViewports(1, &vp);
    list_->RSSetScissorRects(1, &sc);
    list_->OMSetRenderTargets(1, &rtv, FALSE, &dsv);
    if (clearDepth) list_->ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
    list_->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    list_->DrawInstanced(vertices, 1, 0, 0);
}

void Gpu12::GenerateMips(Res12& r)
{
    if (!recording_ || !r || r.mips < 2) return;
    Transition(r, kWrite);
    if (r.written) UavBarrier(r);
    Touch(r);
    // Level m-1 is read while level m is written, so this walks per-subresource states and restores them.
    const auto sub = [&](UINT m, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) {
        D3D12_RESOURCE_BARRIER b = {};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition = { r.res, m, from, to };
        list_->ResourceBarrier(1, &b);
    };
    list_->SetPipelineState(mipPso_.Get());
    for (UINT m = 1; m < r.mips; ++m) {
        sub(m - 1, kWrite, kRead);
        UINT slots[16] = {};
        slots[0] = (UINT)r.mipSrv[m - 1];
        slots[8] = (UINT)r.mipUav[m];
        const UINT cb[4] = { std::max(1u, r.width >> m), std::max(1u, r.height >> m), 0, 0 };
        list_->SetComputeRoot32BitConstants(0, 16, slots, 0);
        list_->SetComputeRootConstantBufferView(1, Constants(cb, sizeof cb));
        list_->Dispatch((cb[0] + 7) / 8, (cb[1] + 7) / 8, 1);
    }
    for (UINT m = 0; m + 1 < r.mips; ++m) sub(m, kRead, kWrite);
    r.written = true;
}

void Gpu12::ClearUint(Res12& r, const UINT v[4])
{
    if (!recording_ || !r || r.uav < 0) return;
    Transition(r, kWrite);
    if (r.written) UavBarrier(r);
    list_->ClearUnorderedAccessViewUint(GpuView(r.uav), CpuView(r.uav), r.res, v, 0, nullptr);
    r.written = true;
}

void Gpu12::Clear(Res12& r, const float v[4])
{
    if (!recording_ || !r || r.uav < 0) return;
    Transition(r, kWrite);
    if (r.written) UavBarrier(r);
    list_->ClearUnorderedAccessViewFloat(GpuView(r.uav), CpuView(r.uav), r.res, v, 0, nullptr);
    r.written = true;
}

void Gpu12::Upload(Res12& r, const void* data, uint64_t bytes)
{
    if (!recording_ || !r || !bytes) return;
    ComPtr<ID3D12Resource> up = NewBuffer(dev_.Get(), D3D12_HEAP_TYPE_UPLOAD, bytes, D3D12_RESOURCE_STATE_GENERIC_READ);
    void* p = nullptr;
    const D3D12_RANGE none = {};
    if (!up || FAILED(up->Map(0, &none, &p))) return;
    std::memcpy(p, data, (size_t)bytes);
    up->Unmap(0, nullptr);
    Transition(r, D3D12_RESOURCE_STATE_COPY_DEST);
    list_->CopyBufferRegion(r.res, 0, up.Get(), 0, bytes);
    Retire(std::move(up));
}

void Gpu12::UploadTexture(Res12& r, const void* data, UINT rowPitch)
{
    if (!recording_ || !r) return;
    const D3D12_RESOURCE_DESC d = r.res->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp = {};
    UINT rows = 0; UINT64 rowBytes = 0, total = 0;
    dev_->GetCopyableFootprints(&d, 0, 1, 0, &fp, &rows, &rowBytes, &total);
    ComPtr<ID3D12Resource> up = NewBuffer(dev_.Get(), D3D12_HEAP_TYPE_UPLOAD, total, D3D12_RESOURCE_STATE_GENERIC_READ);
    uint8_t* p = nullptr;
    const D3D12_RANGE none = {};
    if (!up || FAILED(up->Map(0, &none, (void**)&p))) return;
    for (UINT y = 0; y < rows; ++y) std::memcpy(p + (size_t)y * fp.Footprint.RowPitch, (const uint8_t*)data + (size_t)y * rowPitch, (size_t)rowBytes);
    up->Unmap(0, nullptr);
    Transition(r, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_TEXTURE_COPY_LOCATION dst = {}; dst.pResource = r.res; dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    D3D12_TEXTURE_COPY_LOCATION src = {}; src.pResource = up.Get(); src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; src.PlacedFootprint = fp;
    list_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    Retire(std::move(up));
}

void Gpu12::Copy(Readback12& rb, Res12& src, uint64_t srcOffset, uint64_t dstOffset, uint64_t bytes)
{
    if (!recording_ || !src || !rb.buf[rb.wr]) return;
    Transition(src, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list_->CopyBufferRegion(rb.buf[rb.wr].Get(), dstOffset, src.res, srcOffset, bytes);
}

void Gpu12::Issue(Readback12& rb)
{
    if (!recording_ || !rb.buf[0]) return;
    rb.fence[rb.wr] = next_ + 1;
    rb.wr = (rb.wr + 1) % 3;
    rb.pending = std::min(rb.pending + 1, 3);
}

bool Gpu12::Poll(Readback12& rb, void* out)
{
    if (lost_ || !rb.pending) return false;
    const uint64_t done = fenceOut_->GetCompletedValue();
    for (int age = 1; age <= rb.pending; ++age) {   // newest first
        const int i = (rb.wr + 3 - age) % 3;
        if (rb.fence[i] > done) continue;
        const D3D12_RANGE range = { 0, (SIZE_T)rb.bytes };
        void* p = nullptr;
        if (FAILED(rb.buf[i]->Map(0, &range, &p))) return false;
        std::memcpy(out, p, (size_t)rb.bytes);
        const D3D12_RANGE none = {};
        rb.buf[i]->Unmap(0, &none);
        rb.pending = age - 1;                       // this and everything older is consumed
        return true;
    }
    return false;
}

void Gpu12::TimerBegin(int slot)
{
    if (recording_) list_->EndQuery(queries_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, (cur_ * kTimers + slot) * 2);
}

void Gpu12::TimerEnd(int slot)
{
    if (!recording_) return;
    const UINT q = (cur_ * kTimers + slot) * 2;
    list_->EndQuery(queries_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q + 1);
    list_->ResolveQueryData(queries_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q, 2, queryBuf_.Get(), (UINT64)q * 8);
    frames_[cur_].timersUsed |= 1u << slot;
}

void Gpu12::Submit()
{
    if (!recording_) return;
    recording_ = false;
    // Shared and uploaded resources are left in COMMON; buffers decay there by themselves.
    for (Res12* r : touched_) {
        if (!r->isBuffer && r->state != D3D12_RESOURCE_STATE_COMMON && r->rtv < 0 && r->dsv < 0 && r->mips == 1) {
            D3D12_RESOURCE_BARRIER b = {};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition = { r->res, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, r->state, D3D12_RESOURCE_STATE_COMMON };
            list_->ResourceBarrier(1, &b);
            r->state = D3D12_RESOURCE_STATE_COMMON;
        }
        if (r->isBuffer) r->state = D3D12_RESOURCE_STATE_COMMON;
        r->written = false; r->touched = false;
    }
    touched_.clear();
    Frame& f = frames_[cur_];
    cur_ = (cur_ + 1) % kFrames;
    if (FAILED(list_->Close()) || lost_) { lost_ = true; return; }   // e.g. no memory for constants: never run a half-built list

    // Everything D3D11 queued so far (including last frame's draw of our texture) finishes first.
    ctx11_->Signal(fenceIn11_.Get(), ++inValue_);
    ctx11_->Flush();
    if (FAILED(queue_->Wait(fenceIn_.Get(), inValue_))) { CheckLost(); return; }
    ID3D12CommandList* lists[] = { list_.Get() };
    queue_->ExecuteCommandLists(1, lists);
    f.fence = ++next_;
    // Test hook: SIMD_D3D12_KILL=<n> removes the device after n submissions, to exercise the D3D11 fallback.
    static const int killAfter = [] { char b[16] = {}; return GetEnvironmentVariableA("SIMD_D3D12_KILL", b, sizeof b) ? std::atoi(b) : 0; }();
    if (killAfter > 0 && next_ == (uint64_t)killAfter) {
        ComPtr<ID3D12Device5> d5;
        if (SUCCEEDED(dev_.As(&d5))) d5->RemoveDevice();
    }
    if (FAILED(queue_->Signal(fenceOut_.Get(), next_)) || CheckLost()) { lost_ = true; return; }
    ctx11_->Wait(fenceOut11_.Get(), next_);   // GPU wait: the CPU does not block
    DrainDebugMessages();
}

bool Gpu12::ReadNow(Res12& src, void* out, uint64_t bytes)
{
    if (recording_ || !src) return false;
    ComPtr<ID3D12Resource> rb = NewBuffer(dev_.Get(), D3D12_HEAP_TYPE_READBACK, bytes, D3D12_RESOURCE_STATE_COPY_DEST);
    if (!rb || !Begin()) return false;
    Transition(src, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list_->CopyBufferRegion(rb.Get(), 0, src.res, 0, bytes);
    Submit();
    if (!WaitFence(next_) || CheckLost()) return false;
    void* p = nullptr;
    const D3D12_RANGE range = { 0, (SIZE_T)bytes };
    if (FAILED(rb->Map(0, &range, &p))) return false;
    std::memcpy(out, p, (size_t)bytes);
    const D3D12_RANGE none = {};
    rb->Unmap(0, &none);
    return true;
}

// ------------------------------------------------------------------------------------------------ facade

void XCompute::Shutdown()
{
    for (auto*& b : cb11_) SafeRelease(b);
    g_ = nullptr;
}

bool XCompute::Create(XBuf& x, UINT stride, UINT count, const void* init, bool raw)
{
    Release(x);
    x.stride = stride; x.count = count;
    return g_ ? g_->CreateBuffer(x.b, stride, count, init, raw) : x.a.Create(c_.dev, stride, count, init, raw);
}

bool XCompute::Create(XTex& x, int w, int h, DXGI_FORMAT fmt, int mips)
{
    Release(x);
    x.w = w; x.h = h;
    return g_ ? g_->CreateTexture(x.b, w, h, fmt, mips) : x.a.Create(c_.dev, w, h, fmt);
}

bool XCompute::Create(XOut& x, int w, int h, DXGI_FORMAT fmt)
{
    Release(x);
    x.w = w; x.h = h;
    return g_ ? g_->CreateShared(x.b, w, h, fmt) : x.a.Create(c_.dev, w, h, fmt);
}

// A resource is released on the API that made it, whatever is selected now.
void XCompute::Release(XBuf& x) { x.a.Release(); if (x.b && g_) g_->Release(x.b); x.stride = x.count = 0; }
void XCompute::Release(XTex& x) { x.a.Release(); if (x.b && g_) g_->Release(x.b); x.w = x.h = 0; }
void XCompute::Release(XOut& x) { x.a.Release(); if (x.b.tex && g_) g_->Release(x.b); x.w = x.h = 0; }

bool XCompute::Begin() { return g_ ? g_->Begin() : true; }
void XCompute::End() { if (g_) g_->Submit(); }

void XCompute::Run(const XKernel& k, std::initializer_list<XRef> srv, std::initializer_list<XRef> uav,
                   const void* cb, size_t cbSize, UINT gx, UINT gy, UINT gz,
                   std::initializer_list<ID3D11SamplerState*> samplers, UINT cbSlot)
{
    UINT ns = 0, nu = 0;
    if (g_) {
        Res12* s[8] = {}; Res12* u[8] = {};
        int rawS[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
        for (const XRef& x : srv) if (ns < 8) { s[ns] = x.r; rawS[ns] = x.srv12; ++ns; }
        for (const XRef& x : uav) if (nu < 8) u[nu++] = x.r;
        g_->Dispatch(k.pso, s, ns, u, nu, cb, cbSize, cbSlot, gx, gy, gz, rawS);
        return;
    }
    if (!k.cs) return;
    ID3D11DeviceContext* ctx = c_.ctx;
    ID3D11ShaderResourceView* s[8] = {}; ID3D11UnorderedAccessView* u[8] = {};
    for (const XRef& x : srv) if (ns < 8) s[ns++] = x.srv;
    for (const XRef& x : uav) if (nu < 8) u[nu++] = x.uav;
    ctx->CSSetShader(k.cs, nullptr, 0);
    if (cb && cbSize) {
        ID3D11Buffer*& buf = cb11_[cbSlot];
        if (!buf) {
            D3D11_BUFFER_DESC d = {};
            d.ByteWidth = 1024; d.Usage = D3D11_USAGE_DYNAMIC; d.BindFlags = D3D11_BIND_CONSTANT_BUFFER; d.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
            c_.dev->CreateBuffer(&d, nullptr, &buf);
        }
        D3D11_MAPPED_SUBRESOURCE m;
        if (buf && SUCCEEDED(ctx->Map(buf, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) { std::memcpy(m.pData, cb, std::min<size_t>(cbSize, 1024)); ctx->Unmap(buf, 0); }
        ctx->CSSetConstantBuffers(cbSlot, 1, &buf);
    }
    if (ns) ctx->CSSetShaderResources(0, ns, s);
    if (nu) ctx->CSSetUnorderedAccessViews(0, nu, u, nullptr);
    if (samplers.size()) ctx->CSSetSamplers(0, (UINT)samplers.size(), samplers.begin());
    ctx->Dispatch(gx, gy, gz);
    ID3D11ShaderResourceView* none[8] = {}; ID3D11UnorderedAccessView* noneU[8] = {};
    if (ns) ctx->CSSetShaderResources(0, ns, none);
    if (nu) ctx->CSSetUnorderedAccessViews(0, nu, noneU, nullptr);
    ctx->CSSetShader(nullptr, nullptr, 0);
}

void XCompute::Upload(XBuf& x, const void* data)
{
    if (g_) g_->Upload(x.b, data, (uint64_t)x.stride * x.count);
    else if (x.a.buf) c_.ctx->UpdateSubresource(x.a.buf, 0, nullptr, data, 0, 0);
}
void XCompute::UploadTexture(XTex& x, const void* data, UINT rowPitch)
{
    if (g_) g_->UploadTexture(x.b, data, rowPitch);
    else if (x.a.tex) c_.ctx->UpdateSubresource(x.a.tex, 0, nullptr, data, rowPitch, 0);
}
void XCompute::Clear(XTex& x)
{
    const float z[4] = {};
    if (g_) g_->Clear(x.b, z);
    else x.a.Clear(c_.ctx);
}
// The D3D11 path flushes on both sides of a timed region. Without that the driver can submit the closing
// timestamp with the next batch (at Present), and the "GPU time" then includes the wait for the frame limit:
// the Ocean read 4.0 ms at 240 Hz for about 0.35 ms of work.
void XCompute::TimerBegin(int slot, GpuTimer& d3d11)
{
    if (g_) { g_->TimerBegin(slot); return; }
    c_.ctx->Flush();
    d3d11.Begin(c_.ctx);
}
void XCompute::TimerEnd(int slot, GpuTimer& d3d11)
{
    if (g_) { g_->TimerEnd(slot); return; }
    d3d11.End(c_.ctx);
    c_.ctx->Flush();
}

void XShaders::Start(ID3D11Device* dev, Gpu12* gpu12, std::string program, std::vector<Entry> entries)
{
    Join();
    done11_ = false; done12_ = false; ok11_ = false; ok12_ = false;
    th_ = std::thread([this, dev, gpu12, program = std::move(program), entries = std::move(entries)] {
        // D3D12 first: when it works the demo can show a picture without waiting for FXC.
        bool ok12 = gpu12 != nullptr;
        for (const Entry& e : entries) {
            if (!gpu12) break;
            const Shaders::Blob b = Shaders::Dxil(program.c_str(), e.entry, e.variant);
            e.out->pso = gpu12->ComputePso(b.data, b.size);
            if (!e.out->pso) ok12 = false;
        }
        ok12_ = ok12;
        done12_.store(true, std::memory_order_release);
        bool ok11 = true;
        const std::string src = Shaders::Source(program.c_str());
        const std::string file = program + ".hlsl";
        for (const Entry& e : entries) {
            if (*e.variant) continue;
            e.out->cs = CompileCS(dev, src, file.c_str(), e.entry);
            if (!e.out->cs) ok11 = false;
        }
        ok11_ = ok11;
        done11_.store(true, std::memory_order_release);
    });
}

void XShaders::Release(XKernel& k) { SafeRelease(k.cs); SafeRelease(k.pso); }

void GpuLog::Flush(const char* name, const char* api)
{
    if (samples_.empty()) return;
    char path[MAX_PATH * 2] = {};
    FILE* f = nullptr;
    if (GetEnvironmentVariableA("SIMD_GPU_LOG", path, sizeof path) && fopen_s(&f, path, "a") == 0 && f) {
        // The first fifth is start-up (shader warm-up, clock ramp): leave it out.
        std::vector<double> v(samples_.begin() + samples_.size() / 5, samples_.end());
        std::sort(v.begin(), v.end());
        const auto q = [&](double p) { return v[(size_t)(p * (double)(v.size() - 1))]; };
        std::fprintf(f, "%s,%s,median=%.4f,p10=%.4f,p90=%.4f,n=%zu\n", name, api, q(0.5), q(0.1), q(0.9), v.size());
        std::fclose(f);
    }
    samples_.clear();
}

// Fallback notes wrap: the panel is narrow.
static void Note(const char* text)
{
    ImGui::PushTextWrapPos(0.0f);
    Glass::Secondary("%s", text);
    ImGui::PopTextWrapPos();
}

void ApiSelector(const Gpu12* gpu12, const Gpu12* active, int* api)
{
    if (!gpu12) { Note("Direct3D 12 compute is not available here: running on D3D11."); return; }
    const bool ult = gpu12->Caps().fl12_2;
    static const char* const names12[] = { "D3D11", "D3D12" };
    static const char* const names12_2[] = { "D3D11", "D3D12.2" };
    int v = gpu12->Lost() ? 0 : *api;
    ImGui::TextUnformatted("Compute API");
    if (Glass::Segmented("api", &v, ult ? names12_2 : names12, 2, 0,
            ult ? "D3D11: cs_5_0, compiled at run time. D3D12.2 compute, SM 6.6: Direct3D 12 Ultimate HLSL built ahead of time, on its own queue, sharing the finished image with D3D11."
                : "D3D11: cs_5_0, compiled at run time. D3D12: the same HLSL built ahead of time for Shader Model 6.6, on its own queue, sharing the finished image with D3D11.") && !gpu12->Lost())
        *api = v;
    if (gpu12->Lost()) Note("The Direct3D 12 device was lost: running on D3D11 until the app restarts.");
    else if (*api == 1 && !active) Note("Direct3D 12 could not be used for this demo: running on D3D11.");
}

const char* ApiName(const Gpu12* active)
{
    if (!active) return "D3D11";
    return active->Caps().fl12_2 ? "D3D12.2 compute, SM 6.6" : "D3D12 SM 6.6";
}

// ------------------------------------------------------------------------------------------------ self-test

int Gpu12SelfTest(void (*out)(const char*, ...))
{
    out("\nDemo D3D12 layer\n");
    if (!Shaders::Dxil("gpu12", "CSTest").size) { out("  skipped (built without DXIL: dxc not found)\n"); return 0; }
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &dev, nullptr, &ctx))) {
        out("  skipped (no hardware D3D11 device)\n");
        return 0;
    }
    std::string why;
    std::unique_ptr<Gpu12> g = Gpu12::Create(dev.Get(), ctx.Get(), &why);
    if (!g) { out("  skipped (%s)\n", why.c_str()); return 0; }
    const Caps12& caps = g->Caps();
    out("  %s, %sSM %u.%u, FP16 %s, wave ops %s (%u lanes)\n", caps.adapter.c_str(),
        caps.fl12_2 ? "FL 12.2, " : "",
        caps.shaderModel >> 4, caps.shaderModel & 15,
        caps.fp16 ? "yes" : "no", caps.waveOps ? "yes" : "no", caps.waveLanes);
    out("  DXR %s, Mesh %s, VRS %s, SamplerFeedback %s, WorkGraphs %s\n",
        caps.raytracingTier >= 12 ? "1.2" : caps.raytracingTier >= 11 ? "1.1" : caps.raytracingTier >= 10 ? "1.0" : "no",
        caps.meshShaderTier >= 10 ? "Tier 1" : "no",
        caps.vrsTier >= 2 ? "Tier 2" : caps.vrsTier == 1 ? "Tier 1" : "no",
        caps.samplerFeedbackTier >= 100 ? "1.0" : caps.samplerFeedbackTier >= 90 ? "0.9" : "no",
        caps.workGraphsTier >= 10 ? "1.0" : "no");

    constexpr UINT W = 64, H = 16, N = W * H;
    const Shaders::Blob cs = Shaders::Dxil("gpu12", "CSTest");
    ComPtr<ID3D12PipelineState> pso;
    pso.Attach(g->ComputePso(cs.data, cs.size));
    Res12 buf;
    Shared12 tex;
    D3D11_TEXTURE2D_DESC sd = {};
    sd.Width = W; sd.Height = H; sd.MipLevels = sd.ArraySize = 1; sd.Format = DXGI_FORMAT_R8G8B8A8_UNORM; sd.SampleDesc.Count = 1;
    sd.Usage = D3D11_USAGE_STAGING; sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Texture2D> staging;
    int failures = 0;
    if (!pso || !g->CreateBuffer(buf, 4, N) || !g->CreateShared(tex, W, H, sd.Format) || FAILED(dev->CreateTexture2D(&sd, nullptr, &staging))) {
        out("  dispatch + shared texture: setup FAIL\n");
        ++failures;
    } else {
        // Several submissions, so both fences go round and the command ring wraps.
        for (UINT round = 0; round < 8 && !failures; ++round) {
            const UINT cb[4] = { W, H, 1000 + round, 0 };
            Res12* uav[3] = { nullptr, &buf, &tex.tex };
            if (!g->Begin()) { ++failures; break; }
            g->TimerBegin(0);
            g->Dispatch(pso.Get(), nullptr, 0, uav, 3, cb, sizeof cb, 0, (N + 63) / 64, 1, 1);
            g->TimerEnd(0);
            g->Submit();
            std::vector<uint32_t> back(N);
            const bool read = g->ReadNow(buf, back.data(), N * 4ull);
            size_t badBuf = 0, badTex = 0;
            for (UINT i = 0; i < N; ++i) if (!read || back[i] != i * 3 + 1000 + round) ++badBuf;
            ctx->CopyResource(staging.Get(), tex.tex11);
            D3D11_MAPPED_SUBRESOURCE m;
            if (SUCCEEDED(ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &m))) {
                for (UINT y = 0; y < H; ++y) {
                    const uint8_t* row = (const uint8_t*)m.pData + (size_t)y * m.RowPitch;
                    for (UINT x = 0; x < W; ++x) if (row[x * 4] != x || row[x * 4 + 1] != y || row[x * 4 + 2] != 255) ++badTex;
                }
                ctx->Unmap(staging.Get(), 0);
            } else badTex = N;
            if (badBuf || badTex) { ++failures; out("  round %u: %zu buffer values and %zu texels wrong\n", round, badBuf, badTex); }
        }
        out("  DXIL dispatch + readback + shared texture to D3D11 (8 submissions)   %s\n", failures ? "FAIL" : "OK");
    }
    g->Release(tex);
    g->Release(buf);
    return failures;
}

} // namespace Demos
