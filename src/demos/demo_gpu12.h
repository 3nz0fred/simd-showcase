#pragma once
// Optional Direct3D 12 / Shader Model 6.6 compute path for the demos, beside the D3D11 one.
//
// The app shell stays D3D11 + ImGui. Gpu12 is a second device on the same adapter; its output textures and
// two fences are shared with D3D11 (no copies, no D3D11On12), so Demo::Frame() still returns a D3D11 SRV.
// Shaders are DXIL built by dxc at compile time and read every resource bindlessly from one descriptor heap
// (bind.hlsli); constants go to b0/b1 exactly as in the D3D11 build of the same HLSL. Resource states and
// UAV barriers are tracked here, so porting a D3D11 pass is: same bindings, same constants, same group counts.
//
// Porting a demo (see ocean.cpp / neural.cpp / galaxy.cpp):
//   1. put its HLSL in src/demos/shaders/ and list the entry points in CMakeLists.txt (simd_shader)
//   2. override WantsGpu12() and keep Context::gpu12 (null = not available: stay on D3D11)
//   3. hold XBuf / XTex / XOut / XKernel instead of Buffer / Tex2D / ID3D11ComputeShader*, and call
//      XCompute::Run() instead of Demos::Dispatch(); Begin() / End() around a frame's work.
#include <d3d11_4.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <atomic>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "demo.h"
#include "demo_gpu.h"

namespace Demos {

struct Caps12 {
    bool fp16 = false;          // native 16-bit ops (-enable-16bit-types shaders)
    bool waveOps = false;
    bool fl12_2 = false;        // D3D_FEATURE_LEVEL_12_2 (Direct3D 12 Ultimate)
    UINT waveLanes = 0;         // minimum wave size
    UINT shaderModel = 0;       // 0x66, 0x67, ...
    int raytracingTier = 0;     // 10 = DXR 1.0, 11 = DXR 1.1 (inline RayQuery)
    int meshShaderTier = 0;     // 10 = Tier 1
    int vrsTier = 0;            // 1 = Tier 1, 2 = Tier 2
    int samplerFeedbackTier = 0;// 90 = Tier 0.9, 100 = Tier 1.0
    int workGraphsTier = 0;     // 10 = Tier 1.0
    std::string adapter;
};

// One D3D12 resource with its bindless descriptors. Created and released through Gpu12.
struct Res12 {
    ID3D12Resource* res = nullptr;
    D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
    int srv = -1, uav = -1, rtv = -1, dsv = -1;
    std::vector<int> mipSrv, mipUav;     // per-level views of mipped textures
    UINT width = 0, height = 0, mips = 1;
    uint64_t bytes = 0;                  // buffers
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    bool isBuffer = false;
    bool written = false;                // UAV writes not yet followed by a barrier
    bool touched = false;                // used in the list being recorded
    explicit operator bool() const { return res != nullptr; }
};

// A texture D3D12 writes and D3D11 samples.
struct Shared12 {
    Res12 tex;
    ID3D11Texture2D* tex11 = nullptr;
    ID3D11ShaderResourceView* srv11 = nullptr;
};

// Non-blocking GPU -> CPU copies: the result of a Copy arrives a few frames later.
struct Readback12 {
    Microsoft::WRL::ComPtr<ID3D12Resource> buf[3];
    uint64_t fence[3] = {};
    uint64_t bytes = 0;
    int wr = 0, pending = 0;   // copies issued and not yet consumed
};

// DXR 1.1 inline RayQuery acceleration structure (BLAS + TLAS + bindless SRV). Created and released via Gpu12.
struct Accel12 {
    Microsoft::WRL::ComPtr<ID3D12Resource> blas, tlas, scratch, instances;
    int srv = -1;
    explicit operator bool() const { return tlas != nullptr && srv >= 0; }
};

class Gpu12 {
public:
    // Enables the D3D12 SDK debug layer on future Gpu12::Create() calls (also honored via SIMD_D3D12_DEBUG=1).
    static void SetDebugLayer(bool enable);

    // Null (with the reason in *why) when the build has no DXIL or this machine cannot run it.
    static std::unique_ptr<Gpu12> Create(ID3D11Device* dev, ID3D11DeviceContext* ctx, std::string* why = nullptr);
    ~Gpu12();                                   // waits for the GPU first

    const Caps12& Caps() const { return caps_; }
    bool Lost() const { return lost_; }          // device removed or hung: fall back to D3D11
    ID3D12Device* Device() const { return dev_.Get(); }

    // ---- resources (main thread). Release() may be called while the GPU still uses the resource.
    bool CreateBuffer(Res12& r, UINT stride, UINT count, const void* init = nullptr, bool raw = false);
    bool CreateTexture(Res12& r, UINT w, UINT h, DXGI_FORMAT fmt, UINT mips = 1, bool renderTarget = false);
    bool CreateDepth(Res12& r, UINT w, UINT h);                                     // D32_FLOAT
    bool CreateShared(Shared12& s, UINT w, UINT h, DXGI_FORMAT fmt);
    void Release(Res12& r);
    void Release(Shared12& s);
    bool CreateReadback(Readback12& rb, uint64_t bytes);
    void Release(Readback12& rb);               // never just drop one: a copy into it may still be in flight
    bool BuildTriangleAccel(Accel12& a, const float* verts3, UINT vertCount, const uint32_t* indices, UINT indexCount);
    void Release(Accel12& a);

    // ---- pipelines (thread-safe). Cached on disk through ShaderCache.
    ID3D12PipelineState* ComputePso(const void* dxil, size_t size);
    ID3D12PipelineState* GraphicsPso(const void* vs, size_t vsSize, const void* ps, size_t psSize, DXGI_FORMAT rt, bool depthTest);

    // ---- recording. Begin() blocks only when the GPU is three submissions behind.
    bool Begin();
    bool Recording() const { return recording_; }
    void Dispatch(ID3D12PipelineState* pso, Res12* const* srv, UINT nsrv, Res12* const* uav, UINT nuav,
                  const void* cb, size_t cbSize, UINT cbSlot, UINT gx, UINT gy, UINT gz,
                  const int* rawSrvSlots = nullptr);
    // Draws into rt (and depth, cleared here when clearDepth) with the graphics root signature.
    void Draw(ID3D12PipelineState* pso, Res12* const* srv, UINT nsrv, const void* cb, size_t cbSize,
              Res12& rt, Res12& depth, bool clearDepth, UINT vertices);
    void GenerateMips(Res12& r);                                 // 2x2 box filter per level
    void Clear(Res12& r, const float v[4]);                      // textures and typed views via ClearUnorderedAccessView
    void ClearUint(Res12& r, const UINT v[4]);
    void Upload(Res12& r, const void* data, uint64_t bytes);     // buffer
    void UploadTexture(Res12& r, const void* data, UINT rowPitch);
    void Copy(Readback12& rb, Res12& src, uint64_t srcOffset, uint64_t dstOffset, uint64_t bytes);
    void Issue(Readback12& rb);                                  // call once after the Copy()s of one snapshot
    void TimerBegin(int slot);
    void TimerEnd(int slot);
    void Submit();                                               // execute; D3D11 work queued afterwards waits for it

    bool Poll(Readback12& rb, void* out);                        // newest finished snapshot, false if none
    double TimerMs(int slot) const { return ms_[slot & (kTimers - 1)]; }
    // Blocking read of a buffer (verification and tests only). Must not be called while recording.
    bool ReadNow(Res12& src, void* out, uint64_t bytes);
    void WaitIdle();

    static constexpr int kTimers = 4;

private:
    static constexpr int kFrames = 3;
    static constexpr UINT kHeapSize = 4096;
    static constexpr uint64_t kChunk = 1u << 20;
    struct Frame {
        Microsoft::WRL::ComPtr<ID3D12CommandAllocator> alloc;
        std::vector<Microsoft::WRL::ComPtr<ID3D12Resource>> chunks;    // constant upload, linear
        std::vector<uint8_t*> mapped;
        uint64_t fence = 0;
        UINT timersUsed = 0;
    };
    struct Retired { uint64_t fence; Microsoft::WRL::ComPtr<ID3D12Resource> res; std::vector<int> srvUav, rtv, dsv; };

    Gpu12() = default;
    bool Init(ID3D11Device* dev, ID3D11DeviceContext* ctx, std::string* why);
    bool CheckLost();
    bool WaitFence(uint64_t value);
    void DrainD3D11();   // CPU wait for everything D3D11 has queued (and the D3D12 work it waits for)
    void Collect();
    int Alloc(std::vector<int>& freeList);
    void Retire(Microsoft::WRL::ComPtr<ID3D12Resource> res, std::vector<int> srvUav = {}, std::vector<int> rtv = {}, std::vector<int> dsv = {});
    D3D12_GPU_VIRTUAL_ADDRESS Constants(const void* data, size_t size);
    void Transition(Res12& r, D3D12_RESOURCE_STATES to);
    void UavBarrier(Res12& r);
    void Touch(Res12& r);
    void DrainDebugMessages();
    D3D12_CPU_DESCRIPTOR_HANDLE CpuView(int i) const;    // mirror heap for UAV clears
    D3D12_GPU_DESCRIPTOR_HANDLE GpuView(int i) const;
    void MakeViews(Res12& r, UINT stride, bool raw);

    Microsoft::WRL::ComPtr<ID3D12Device> dev_;
    Microsoft::WRL::ComPtr<ID3D12InfoQueue> infoQueue_;
    Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue_;
    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> list_;
    Microsoft::WRL::ComPtr<ID3D12RootSignature> rsCompute_, rsGraphics_;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> heap_, cpuHeap_, rtvHeap_, dsvHeap_;
    Microsoft::WRL::ComPtr<ID3D12QueryHeap> queries_;
    Microsoft::WRL::ComPtr<ID3D12Resource> queryBuf_;
    Microsoft::WRL::ComPtr<ID3D12Fence> fenceOut_, fenceIn_;            // 12 -> 11, 11 -> 12
    Microsoft::WRL::ComPtr<ID3D11Fence> fenceOut11_, fenceIn11_;
    Microsoft::WRL::ComPtr<ID3D11Device1> dev11_;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext4> ctx11_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> mipPso_;
    HANDLE event_ = nullptr;
    Frame frames_[kFrames];
    int cur_ = 0;
    size_t chunk_ = 0;
    uint64_t used_ = 0;
    uint64_t next_ = 0, inValue_ = 0, tsFreq_ = 0;
    std::vector<int> freeViews_, freeRtv_, freeDsv_;
    std::vector<Retired> retired_;
    std::vector<Res12*> touched_;
    UINT viewStep_ = 0, rtvStep_ = 0, dsvStep_ = 0;
    bool recording_ = false, lost_ = false;
    double ms_[kTimers] = {};
    Caps12 caps_;
    uint64_t psoSeed_ = 0;
    std::mutex psoMu_;
};

// ------------------------------------------------------------------------------------------------
// One set of demo code for both APIs.

struct XBuf { Buffer a; Res12 b; UINT stride = 0, count = 0; };
struct XTex { Tex2D a; Res12 b; int w = 0, h = 0; };
struct XOut {                                       // the image Frame() returns
    Tex2D a; Shared12 b; int w = 0, h = 0;
    ID3D11ShaderResourceView* Srv() const { return b.srv11 ? b.srv11 : a.srv; }
};
struct XKernel { ID3D11ComputeShader* cs = nullptr; ID3D12PipelineState* pso = nullptr; };

// A binding: built implicitly from any of the above (or a plain D3D11 SRV in a D3D11-only pass).
struct XRef {
    ID3D11ShaderResourceView* srv = nullptr;
    ID3D11UnorderedAccessView* uav = nullptr;
    Res12* r = nullptr;
    int srv12 = -1;
    XRef() = default;
    XRef(std::nullptr_t) {}
    XRef(const XBuf& x) : srv(x.a.srv), uav(x.a.uav), r(const_cast<Res12*>(&x.b)) {}
    XRef(const XTex& x) : srv(x.a.srv), uav(x.a.uav), r(const_cast<Res12*>(&x.b)) {}
    XRef(const XOut& x) : srv(x.a.srv), uav(x.a.uav), r(const_cast<Res12*>(&x.b.tex)) {}
    XRef(const Accel12& a) : srv12(a.srv) {}
};

class XCompute {
public:
    // gpu12 == nullptr selects D3D11. Resources made with one selection must be released before switching.
    void Init(const Context& c) { c_ = c; }
    void Use(Gpu12* gpu12) { g_ = gpu12; }
    Gpu12* G() const { return g_; }
    bool D3D12() const { return g_ != nullptr; }
    void Shutdown();

    bool Create(XBuf& x, UINT stride, UINT count, const void* init = nullptr, bool raw = false);
    bool Create(XTex& x, int w, int h, DXGI_FORMAT fmt, int mips = 1);
    bool Create(XOut& x, int w, int h, DXGI_FORMAT fmt);
    void Release(XBuf& x);
    void Release(XTex& x);
    void Release(XOut& x);

    bool Begin();                                   // D3D12: opens a command list; D3D11: nothing
    void End();                                     // D3D12: submits
    void Run(const XKernel& k, std::initializer_list<XRef> srv, std::initializer_list<XRef> uav,
             const void* cb, size_t cbSize, UINT gx, UINT gy = 1, UINT gz = 1,
             std::initializer_list<ID3D11SamplerState*> samplers = {}, UINT cbSlot = 0);
    void Upload(XBuf& x, const void* data);
    void UploadTexture(XTex& x, const void* data, UINT rowPitch);
    void Clear(XTex& x);
    void TimerBegin(int slot, GpuTimer& d3d11);
    void TimerEnd(int slot, GpuTimer& d3d11);
    double TimerMs(int slot, const GpuTimer& d3d11) const { return g_ ? g_->TimerMs(slot) : d3d11.Ms(); }

private:
    Context c_;
    Gpu12* g_ = nullptr;
    ID3D11Buffer* cb11_[2] = {};                    // b0, b1
};

// Compiles one program's kernels on a background thread: cs_5_0 for D3D11 always, and DXIL pipelines
// when gpu12 is given. A D3D12 failure only disables the D3D12 path.
class XShaders {
public:
    struct Entry { const char* entry; XKernel* out; const char* variant = ""; };   // a variant is D3D12 only
    ~XShaders() { Join(); }
    void Start(ID3D11Device* dev, Gpu12* gpu12, std::string program, std::vector<Entry> entries);
    bool Ready11() const { return done11_.load(std::memory_order_acquire) && ok11_; }
    bool Ready12() const { return done12_.load(std::memory_order_acquire) && ok12_; }
    bool Failed11() const { return done11_.load(std::memory_order_acquire) && !ok11_; }
    bool Done12() const { return done12_.load(std::memory_order_acquire); }
    void Join() { if (th_.joinable()) th_.join(); }
    static void Release(XKernel& k);

private:
    std::thread th_;
    std::atomic<bool> done11_{ false }, done12_{ false };
    bool ok11_ = false, ok12_ = false;
};

// Appends "name,api,ms..." to the file named by the SIMD_GPU_LOG environment variable (measurements).
class GpuLog {
public:
    void Add(double ms) { if (on_ && ms > 0 && ms != last_) { samples_.push_back(ms); last_ = ms; } }
    void Flush(const char* name, const char* api);
private:
    std::vector<double> samples_;
    double last_ = 0;
    bool on_ = GetEnvironmentVariableA("SIMD_GPU_LOG", nullptr, 0) > 0;
};

// The one "API: D3D11 / D3D12" row of a ported demo's Engine tab, with a note whenever D3D11 is running
// although D3D12 was wanted or does not exist. `active` is the layer the demo is running on (null = D3D11).
void ApiSelector(const Gpu12* gpu12, const Gpu12* active, int* api);
// "D3D11 compute" or "D3D12 compute, SM 6.6" for a demo's subtitle.
const char* ApiName(const Gpu12* active);

// --selftest: load DXIL, dispatch, read back, and round-trip a shared texture to D3D11. Returns failures.
int Gpu12SelfTest(void (*out)(const char*, ...));

} // namespace Demos
