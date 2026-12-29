// Direct3D 12 compute backend: its own device on the high-performance adapter,
// a root signature with 32-bit root constants + a root UAV, one command list,
// a fence, timestamp queries and a readback heap.
#include "gpu_backend.h"
#include "gpu_adapter.h"
#include "shader_cache.h"
#include "fractal_shader.h"

#include <d3d12.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

using Microsoft::WRL::ComPtr;

#ifdef SIMD_HAS_FRACTAL12_SM6
#include "dxil_fractal12_CSMainF.h"
#include "dxil_fractal12_CSMainD.h"
#endif

struct D3D12UltimateCaps {
    int meshShaderTier = 0;   // D3D12_MESH_SHADER_TIER (10 = Tier 1)
    int workGraphsTier = 0;   // D3D12_WORK_GRAPHS_TIER (10 = Tier 1.0)
};

const char* kShader12 = R"(
cbuffer P : register(b0) {
    uint2 cxBits; uint2 cyBits; uint2 scBits;
    uint width; uint height; uint maxIter;
    float cxF; float cyF; float scF;
};
RWStructuredBuffer<uint> outCounts : register(u0);

[numthreads(16, 16, 1)]
void CSMainF(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height) return;
    float cr = cxF + ((float)id.x - width * 0.5) * scF;
    float ci = cyF - ((float)id.y - height * 0.5) * scF;
    float zr = 0, zi = 0;
    uint i = 0;
    for (; i < maxIter; ++i) {
        float zr2 = zr * zr, zi2 = zi * zi;
        if (zr2 + zi2 > 4.0) break;
        zi = 2.0 * zr * zi + ci;
        zr = zr2 - zi2 + cr;
    }
    outCounts[id.y * width + id.x] = i;
}

[numthreads(16, 16, 1)]
void CSMainD(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height) return;
    double sc = asdouble(scBits.x, scBits.y);
    double cr = asdouble(cxBits.x, cxBits.y) + (double)((float)id.x - width * 0.5) * sc;
    double ci = asdouble(cyBits.x, cyBits.y) - (double)((float)id.y - height * 0.5) * sc;
    double zr = 0, zi = 0;
    uint i = 0;
    for (; i < maxIter; ++i) {
        double zr2 = zr * zr, zi2 = zi * zi;
        if (zr2 + zi2 > 4.0) break;
        zi = 2.0 * zr * zi + ci;
        zr = zr2 - zi2 + cr;
    }
    outCounts[id.y * width + id.x] = i;
}
)";

struct RootConsts {
    uint32_t cx[2], cy[2], sc[2];
    uint32_t width, height, maxIter;
    float cxF, cyF, scF;
};
constexpr UINT kNumConsts = sizeof(RootConsts) / 4;
constexpr UINT kRootConsts = sizeof(FractalShaderParams) / 4;   // room for the variants' larger block

class D3D12Backend final : public ComputeBackend {
public:
    D3D12Backend() { ok_ = Init(); }
    ~D3D12Backend() override
    {
        if (busy_) WaitIdle();
        out_.Reset(); readback_.Reset(); tsReadback_.Reset(); queryHeap_.Reset();
        variants_.clear();
        psoF_.Reset(); psoD_.Reset(); rootSig_.Reset(); lib_.Reset(); device1_.Reset();
        list_.Reset(); alloc_.Reset(); fence_.Reset(); queue_.Reset(); device_.Reset();
        if (event_) CloseHandle(event_);
    }

    bool Ok() const override { return ok_; }
    bool SupportsFp64() const override { return psoD_ != nullptr; }
    const std::string& DeviceName() const override { return name_; }
    const std::string& Error() const override { return error_; }
    bool Busy() const override { return busy_; }

    bool Begin(double cx, double cy, double scale, int w, int h, int maxIter, bool fp64) override
    {
        if (!ok_ || busy_ || w <= 0 || h <= 0 || (fp64 && !psoD_)) return false;
        if (!EnsureBuffers(w, h)) return false;

        RootConsts rc = {};
        std::memcpy(rc.cx, &cx, 8); std::memcpy(rc.cy, &cy, 8); std::memcpy(rc.sc, &scale, 8);
        rc.width = w; rc.height = h; rc.maxIter = maxIter;
        rc.cxF = (float)cx; rc.cyF = (float)cy; rc.scF = (float)scale;

        return Submit(fp64 ? psoD_.Get() : psoF_.Get(), &rc, kNumConsts, w, h);
    }

    bool SupportsVariant(const FractalVariant& v, GpuPrecision p) const override
    {
        if (!SupportsPrecision(p) || !ok_) return false;
        if (IsPlain(v)) return true;
        const auto it = variants_.find(FractalVariantKey(v, p == GpuPrecision::FP64));
        return it == variants_.end() || !it->second.failed;
    }

    bool BeginVariant(const FractalVariant& v, double cx, double cy, double scale, int w, int h, int maxIter, GpuPrecision p) override
    {
        const bool fp64 = p == GpuPrecision::FP64;
        if (IsPlain(v)) return Begin(cx, cy, scale, w, h, maxIter, fp64);
        if (!ok_ || busy_ || w <= 0 || h <= 0 || (fp64 && !psoD_) || !EnsureBuffers(w, h)) return false;
        Variant& vk = variants_[FractalVariantKey(v, fp64)];
        if (vk.failed) return false;
        if (!vk.pso) {
            const std::string src = FractalHlsl(v.formula, v.smooth != 0, fp64);
            ComPtr<ID3DBlob> cs, err;
            const HRESULT hr = ShaderCache::CompileHlsl(src.c_str(), src.size(), "fractal12.hlsl", "CSMain", "cs_5_0",
                fp64 ? (D3DCOMPILE_IEEE_STRICTNESS | D3DCOMPILE_SKIP_OPTIMIZATION) : D3DCOMPILE_OPTIMIZATION_LEVEL3, &cs, &err);
            if (err) OutputDebugStringA((const char*)err->GetBufferPointer());
            if (FAILED(hr) || !cs) { vk.failed = true; return Fail("Fractal variant shader compile failed"); }
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
            pd.pRootSignature = rootSig_.Get();
            pd.CS = { cs->GetBufferPointer(), cs->GetBufferSize() };
            device_->CreateComputePipelineState(&pd, IID_PPV_ARGS(&vk.pso));
            if (!vk.pso) { vk.failed = true; return Fail("Fractal variant pipeline failed"); }
        }
        const FractalShaderParams fp = MakeFractalShaderParams(v, cx, cy, scale, w, h, maxIter);
        return Submit(vk.pso.Get(), &fp, kRootConsts, w, h);
    }

    bool Submit(ID3D12PipelineState* pso, const void* consts, UINT numConsts, int w, int h)
    {
        if (FAILED(alloc_->Reset())) { error_ = "CommandAllocator Reset failed"; return false; }
        if (FAILED(list_->Reset(alloc_.Get(), pso))) { error_ = "CommandList Reset failed"; return false; }
        list_->SetComputeRootSignature(rootSig_.Get());
        list_->SetComputeRoot32BitConstants(0, numConsts, consts, 0);
        list_->SetComputeRootUnorderedAccessView(1, out_->GetGPUVirtualAddress());
        list_->EndQuery(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
        list_->Dispatch((w + 15) / 16, (h + 15) / 16, 1);
        list_->EndQuery(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);

        D3D12_RESOURCE_BARRIER b = {};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = out_.Get();
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        list_->ResourceBarrier(1, &b);
        list_->CopyBufferRegion(readback_.Get(), 0, out_.Get(), 0, (UINT64)w * h * 4);
        std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
        list_->ResourceBarrier(1, &b);
        list_->ResolveQueryData(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, tsReadback_.Get(), 0);
        if (FAILED(list_->Close())) { error_ = "Close failed"; return false; }

        ID3D12CommandList* lists[] = { list_.Get() };
        queue_->ExecuteCommandLists(1, lists);
        const UINT64 nextFence = fenceValue_ + 1;
        if (FAILED(queue_->Signal(fence_.Get(), nextFence))) { error_ = "Signal failed"; return false; }
        fenceValue_ = nextFence;
        busy_ = true;
        pixels_ = (size_t)w * h;
        return true;
    }

    bool Poll(double& kernelMs, const uint32_t*& counts) override
    {
        if (!busy_) return false;
        const UINT64 done = fence_->GetCompletedValue();
        if (done == UINT64_MAX) {
            busy_ = false;
            error_ = "D3D12 device removed";
            counts = nullptr;
            return true;
        }
        if (done < fenceValue_) return false;
        busy_ = false;
        const D3D12_RANGE readRange = { 0, pixels_ * 4 };
        void* p = nullptr;
        if (FAILED(readback_->Map(0, &readRange, &p))) {
            error_ = "D3D12 readback Map failed";
            counts = nullptr;
            return true;
        }
        host_.resize(pixels_);
        std::memcpy(host_.data(), p, pixels_ * 4);
        const D3D12_RANGE none = { 0, 0 };
        readback_->Unmap(0, &none);

        uint64_t ts[2] = {};
        const D3D12_RANGE tsRange = { 0, 16 };
        if (SUCCEEDED(tsReadback_->Map(0, &tsRange, &p))) { std::memcpy(ts, p, 16); tsReadback_->Unmap(0, &none); }
        kernelMs = (tsFreq_ && ts[1] >= ts[0]) ? double(ts[1] - ts[0]) * 1000.0 / double(tsFreq_) : 0.0;
        counts = host_.data();
        return true;
    }

private:
    bool Fail(const char* why) { error_ = why; return false; }

    bool Init()
    {
        ComPtr<IDXGIFactory6> factory;
        if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)))) return Fail("No DXGI 1.6 factory");
        const GpuAdapterTarget target = GpuAdapter::Get();
        auto tryAdapter = [&](IDXGIAdapter1* adapter) -> bool {
            if (!adapter) return false;
            DXGI_ADAPTER_DESC1 d = {};
            if (FAILED(adapter->GetDesc1(&d))) return false;
            if ((d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) ||
                FAILED(D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device_)))) {
                return false;
            }
            char buf[256] = {};
            WideCharToMultiByte(CP_UTF8, 0, d.Description, -1, buf, sizeof(buf) - 1, nullptr, nullptr);
            name_ = buf;
            LARGE_INTEGER umd = {};
            adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umd);   // user-mode driver version
            char id[160];
            std::snprintf(id, sizeof(id), "%04x:%04x:%04x:%02x:%llx", d.VendorId, d.DeviceId, d.SubSysId, d.Revision,
                          (unsigned long long)umd.QuadPart);   // no LUID: it changes every boot
            adapterId_ = id;
            return true;
        };

        if (target.valid) {
            LUID luid = {};
            std::memcpy(&luid, target.luid, sizeof(luid));
            ComPtr<IDXGIAdapter1> adapter;
            if (SUCCEEDED(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter))))
                tryAdapter(adapter.Get());
        }
        if (!device_) {
            for (UINT i = 0; ; ++i) {
                ComPtr<IDXGIAdapter1> adapter;
                if (factory->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter)) == DXGI_ERROR_NOT_FOUND)
                    break;
                if (tryAdapter(adapter.Get())) break;
            }
        }
        factory.Reset();
        if (!device_) return Fail("No D3D12 hardware device");

        D3D12_COMMAND_QUEUE_DESC qd = {};
        qd.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        if (FAILED(device_->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue_))) || !queue_) return Fail("CreateCommandQueue");
        queue_->GetTimestampFrequency(&tsFreq_);
        if (FAILED(device_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&alloc_))) || !alloc_)
            return Fail("CreateCommandAllocator");
        if (FAILED(device_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, alloc_.Get(), nullptr, IID_PPV_ARGS(&list_))) || !list_)
            return Fail("CreateCommandList");
        if (FAILED(list_->Close())) return Fail("CommandList Close");
        if (FAILED(device_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_))) || !fence_) return Fail("CreateFence");
        event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!event_) return Fail("CreateEventW");

        // Root signature: b0 = root constants, u0 = root UAV
        D3D12_ROOT_PARAMETER params[2] = {};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[0].Constants.Num32BitValues = kRootConsts;
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_ROOT_SIGNATURE_DESC rsd = {};
        rsd.NumParameters = 2;
        rsd.pParameters = params;
        ComPtr<ID3DBlob> sig, err;
        const HRESULT hrs = D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &err);
        err.Reset();
        if (FAILED(hrs) || !sig) return Fail("Root signature");
        const HRESULT hrr = device_->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&rootSig_));
        rootSigHash_ = ShaderCache::Hash64(sig->GetBufferPointer(), sig->GetBufferSize());
        sig.Reset();
        if (FAILED(hrr) || !rootSig_) return Fail("CreateRootSignature");

        D3D12_FEATURE_DATA_D3D12_OPTIONS opts = {};
        device_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &opts, sizeof(opts));
        D3D12_FEATURE_DATA_SHADER_MODEL sm = { D3D_SHADER_MODEL_6_6 };
        if (FAILED(device_->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))))
            sm.HighestShaderModel = D3D_SHADER_MODEL_5_1;
        D3D12_FEATURE_DATA_D3D12_OPTIONS1 opts1 = {};
        if (FAILED(device_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &opts1, sizeof(opts1))))
            opts1.WaveOps = FALSE;
        const bool sm66Wave = sm.HighestShaderModel >= D3D_SHADER_MODEL_6_6 && opts1.WaveOps == TRUE;
        D3D12_FEATURE_DATA_D3D12_OPTIONS7 opts7 = {};
        if (SUCCEEDED(device_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS7, &opts7, sizeof(opts7))))
            caps_.meshShaderTier = static_cast<int>(opts7.MeshShaderTier);
#if defined(D3D12_FEATURE_D3D12_OPTIONS21) || defined(D3D12_WORK_GRAPHS_BACKING_MEMORY_ALIGNMENT_IN_BYTES)
        D3D12_FEATURE_DATA_D3D12_OPTIONS21 opts21 = {};
        if (SUCCEEDED(device_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS21, &opts21, sizeof(opts21))))
            caps_.workGraphsTier = static_cast<int>(opts21.WorkGraphsTier);
#endif
        bool usingSm66 = false;
#ifdef SIMD_HAS_FRACTAL12_SM6
        if (sm66Wave) {
            const D3D12_SHADER_BYTECODE dxilF = { dxil_fractal12_CSMainF, sizeof(dxil_fractal12_CSMainF) };
            const D3D12_SHADER_BYTECODE dxilD = opts.DoublePrecisionFloatShaderOps
                ? D3D12_SHADER_BYTECODE{ dxil_fractal12_CSMainD, sizeof(dxil_fractal12_CSMainD) }
                : D3D12_SHADER_BYTECODE{};
            OpenLibrary(dxilF, dxilD);
            psoF_ = MakePso(dxilF, L"CSMainF_SM6");
            if (psoF_) {
                if (dxilD.pShaderBytecode) psoD_ = MakePso(dxilD, L"CSMainD_SM6");
                SaveLibrary();
                usingSm66 = true;
            }
            lib_.Reset();
            device1_.Reset();
            libBlob_.clear();
            libBlob_.shrink_to_fit();
            libDirty_ = false;
        }
#endif
        if (!usingSm66) {
            ComPtr<ID3DBlob> csF = CompileEntry("CSMainF");
            ComPtr<ID3DBlob> csD = opts.DoublePrecisionFloatShaderOps ? CompileEntry("CSMainD") : nullptr;
            if (csF) {
                const D3D12_SHADER_BYTECODE bcF = { csF->GetBufferPointer(), csF->GetBufferSize() };
                const D3D12_SHADER_BYTECODE bcD = csD
                    ? D3D12_SHADER_BYTECODE{ csD->GetBufferPointer(), csD->GetBufferSize() }
                    : D3D12_SHADER_BYTECODE{};
                OpenLibrary(bcF, bcD);
                psoF_ = MakePso(bcF, L"CSMainF");
                if (csD) psoD_ = MakePso(bcD, L"CSMainD");
                SaveLibrary();
                lib_.Reset();
                device1_.Reset();
                libBlob_.clear();
                libBlob_.shrink_to_fit();
            }
        }
        if (!psoF_) return Fail("Shader compile");

        capsSummary_ = std::string("Mesh ") + (caps_.meshShaderTier >= 10 ? "Tier 1" : "no") +
                       ", WorkGraphs " + (caps_.workGraphsTier >= 10 ? "1.0" : "no") +
                       (usingSm66 ? ", SM 6.6" : "");
        name_ += " (" + capsSummary_ + ")";

        D3D12_QUERY_HEAP_DESC qh = {};
        qh.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        qh.Count = 2;
        if (FAILED(device_->CreateQueryHeap(&qh, IID_PPV_ARGS(&queryHeap_))) || !queryHeap_) return Fail("CreateQueryHeap");
        tsReadback_ = MakeBuffer(16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
        if (!tsReadback_) return Fail("tsReadback allocation");
        return true;
    }

    ComPtr<ID3DBlob> CompileEntry(const char* entry)
    {
        ComPtr<ID3DBlob> cs, err;
        const HRESULT hr = ShaderCache::CompileHlsl(kShader12, std::strlen(kShader12), "mandel12.hlsl", entry, "cs_5_0",
                              // FXC's optimiser miscompiles the FP64 loop (verified by --selftest:
                              // ~55% of pixels wrong), so the double entry point is built unoptimised.
                              std::strcmp(entry, "CSMainD") == 0 ? (D3DCOMPILE_IEEE_STRICTNESS | D3DCOMPILE_SKIP_OPTIMIZATION)
                                                                 : D3DCOMPILE_OPTIMIZATION_LEVEL3, &cs, &err);
        if (err) OutputDebugStringA((const char*)err->GetBufferPointer());
        if (FAILED(hr)) return nullptr;
        return cs;
    }

    // Persistent pipeline library (ID3D12Device1), keyed by adapter + driver + the shader blobs + root signature.
    // Every failure path degrades to plain CreateComputePipelineState.
    void OpenLibrary(const D3D12_SHADER_BYTECODE& csF, const D3D12_SHADER_BYTECODE& csD)
    {
        if (!ShaderCache::Enabled() || !csF.pShaderBytecode || FAILED(device_.As(&device1_))) return;
        uint64_t h = ShaderCache::Hash64(csF.pShaderBytecode, csF.BytecodeLength);
        if (csD.pShaderBytecode) h = ShaderCache::Hash64(csD.pShaderBytecode, csD.BytecodeLength, h);
        char hs[40];
        std::snprintf(hs, sizeof(hs), "%016llx:%016llx", (unsigned long long)h, (unsigned long long)rootSigHash_);
        libKey_ = ShaderCache::MakeKey({ "d3d12lib", adapterId_, hs });
        if (ShaderCache::Load("d3d12lib", libKey_, libBlob_) && !libBlob_.empty()) {
            const HRESULT hr = device1_->CreatePipelineLibrary(libBlob_.data(), libBlob_.size(), IID_PPV_ARGS(&lib_));
            if (FAILED(hr)) {   // E_INVALIDARG, DRIVER_VERSION_MISMATCH, ADAPTER_NOT_FOUND ...: discard and rebuild
                lib_.Reset();
                DiscardLibrary();
            }
        }
        if (!lib_) {
            libBlob_.clear();
            if (FAILED(device1_->CreatePipelineLibrary(nullptr, 0, IID_PPV_ARGS(&lib_)))) lib_.Reset();
        }
    }

    void DiscardLibrary()
    {
        ShaderCache::Remove("d3d12lib", libKey_);
        libBlob_.clear();
    }

    void SaveLibrary()
    {
        if (!lib_ || !libDirty_) return;
        const SIZE_T n = lib_->GetSerializedSize();
        if (!n) return;
        std::vector<uint8_t> buf(n);
        if (SUCCEEDED(lib_->Serialize(buf.data(), n))) ShaderCache::Store("d3d12lib", libKey_, buf.data(), n);
    }

    ComPtr<ID3D12PipelineState> MakePso(const D3D12_SHADER_BYTECODE& cs, const wchar_t* name)
    {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = rootSig_.Get();
        pd.CS = cs;
        ComPtr<ID3D12PipelineState> pso;
        if (lib_) {
            const HRESULT hr = lib_->LoadComputePipeline(name, &pd, IID_PPV_ARGS(&pso));
            if (SUCCEEDED(hr) && pso) return pso;
            pso.Reset();
            if (hr != E_INVALIDARG) {   // not "name not found": the library itself is unusable (driver/adapter mismatch)
                lib_.Reset();
                DiscardLibrary();
                if (FAILED(device1_->CreatePipelineLibrary(nullptr, 0, IID_PPV_ARGS(&lib_)))) lib_.Reset();
                libDirty_ = true;
            }
        }
        device_->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso));
        if (pso && lib_ && SUCCEEDED(lib_->StorePipeline(name, pso.Get()))) libDirty_ = true;
        return pso;
    }

    ComPtr<ID3D12Resource> MakeBuffer(UINT64 size, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_STATES state, D3D12_RESOURCE_FLAGS flags)
    {
        D3D12_HEAP_PROPERTIES hp = {};
        hp.Type = heap;
        D3D12_RESOURCE_DESC rd = {};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = size; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        rd.Flags = flags;
        ComPtr<ID3D12Resource> r;
        device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&r));
        return r;
    }

    bool EnsureBuffers(int w, int h)
    {
        const UINT64 bytes = (UINT64)w * h * 4;
        if (bytes <= capacity_ && out_ && readback_) return true;
        out_.Reset(); readback_.Reset();
        capacity_ = 0;
        out_ = MakeBuffer(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        readback_ = MakeBuffer(bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
        if (!out_ || !readback_) {
            out_.Reset(); readback_.Reset();
            return Fail("D3D12 buffer allocation failed");
        }
        capacity_ = bytes;
        return true;
    }

    void WaitIdle()
    {
        if (!fence_ || !event_) return;
        const UINT64 done = fence_->GetCompletedValue();
        if (done != UINT64_MAX && done < fenceValue_) {
            if (SUCCEEDED(fence_->SetEventOnCompletion(fenceValue_, event_)))
                WaitForSingleObject(event_, 5000);
        }
    }

    bool ok_ = false, busy_ = false;
    std::string name_, error_, capsSummary_;
    D3D12UltimateCaps caps_;
    ComPtr<ID3D12Device> device_;
    ComPtr<ID3D12CommandQueue> queue_;
    ComPtr<ID3D12CommandAllocator> alloc_;
    ComPtr<ID3D12GraphicsCommandList> list_;
    ComPtr<ID3D12Fence> fence_;
    HANDLE event_ = nullptr;
    UINT64 fenceValue_ = 0, tsFreq_ = 0;
    ComPtr<ID3D12RootSignature> rootSig_;
    ComPtr<ID3D12Device1> device1_;
    ComPtr<ID3D12PipelineLibrary> lib_;
    std::vector<uint8_t> libBlob_;   // must outlive lib_
    std::string adapterId_, libKey_;
    uint64_t rootSigHash_ = 0;
    bool libDirty_ = false;
    ComPtr<ID3D12PipelineState> psoF_;
    ComPtr<ID3D12PipelineState> psoD_;
    struct Variant { ComPtr<ID3D12PipelineState> pso; bool failed = false; };
    std::map<int, Variant> variants_;   // compiled on first use
    ComPtr<ID3D12QueryHeap> queryHeap_;
    ComPtr<ID3D12Resource> tsReadback_;
    ComPtr<ID3D12Resource> out_;
    ComPtr<ID3D12Resource> readback_;
    UINT64 capacity_ = 0;
    size_t pixels_ = 0;
    std::vector<uint32_t> host_;
};

} // namespace

ComputeBackend* CreateD3D12Backend() { return new D3D12Backend(); }
