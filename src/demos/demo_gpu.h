#pragma once
// Small D3D11 helpers shared by the demos: async shader compilation (through the app's shader cache),
// float textures with SRV/UAV, ping-pong pairs, dynamic constant buffers, compute dispatch and GPU timers.
#include <d3d11.h>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace Demos {

template <class T> inline void SafeRelease(T*& p) { if (p) { p->Release(); p = nullptr; } }

// Compiles one compute shader (cs_5_0, optimised) through ShaderCache. Thread-safe. On failure returns
// nullptr and appends the compiler log to *err if given.
ID3D11ComputeShader* CompileCS(ID3D11Device* dev, const std::string& src, const char* name, const char* entry,
                               std::string* err = nullptr);

// Compiles a set of compute shaders from one HLSL source on a background thread.
//   shaders_.Start(dev, kSource, "windtunnel.hlsl", { {"CSAdvect", &csAdvect_}, {"CSJacobi", &csJacobi_} });
//   if (!shaders_.Ready()) return nullptr;   // in Frame()
// The output pointers are written before Ready() turns true; the destructor joins the thread.
class AsyncShaders {
public:
    struct Entry { const char* entry; ID3D11ComputeShader** out; };
    ~AsyncShaders() { Join(); }
    void Start(ID3D11Device* dev, std::string source, std::string name, std::vector<Entry> entries);
    bool Ready() const { return done_.load(std::memory_order_acquire) && ok_; }
    bool Done() const { return done_.load(std::memory_order_acquire); }
    bool Failed() const { return Done() && !ok_; }
    std::string Error() const { std::lock_guard<std::mutex> l(mu_); return error_; }
    void Join() { if (th_.joinable()) th_.join(); }
private:
    std::thread th_;
    std::atomic<bool> done_{ false };
    bool ok_ = false;
    mutable std::mutex mu_;
    std::string error_;
};

// A 2D texture with SRV + UAV (and optional RTV). Formats: DXGI_FORMAT_R32G32B32A32_FLOAT,
// R16G16B16A16_FLOAT, R32_FLOAT, R8G8B8A8_UNORM, R32_UINT, ...
struct Tex2D {
    ID3D11Texture2D* tex = nullptr;
    ID3D11ShaderResourceView* srv = nullptr;
    ID3D11UnorderedAccessView* uav = nullptr;
    ID3D11RenderTargetView* rtv = nullptr;
    int w = 0, h = 0;
    DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
    bool Create(ID3D11Device* dev, int w, int h, DXGI_FORMAT fmt, bool rtv = false, const void* init = nullptr, UINT initPitch = 0);
    void Release();
    void Clear(ID3D11DeviceContext* ctx, float r = 0, float g = 0, float b = 0, float a = 0);   // via UAV
};

struct PingPong {
    Tex2D t[2];
    int cur = 0;
    bool Create(ID3D11Device* dev, int w, int h, DXGI_FORMAT fmt) { cur = 0; return t[0].Create(dev, w, h, fmt) && t[1].Create(dev, w, h, fmt); }
    void Release() { t[0].Release(); t[1].Release(); }
    Tex2D& Src() { return t[cur]; }
    Tex2D& Dst() { return t[cur ^ 1]; }
    void Swap() { cur ^= 1; }
    int W() const { return t[0].w; }
    int H() const { return t[0].h; }
};

// Structured buffer with SRV + UAV (particles, agents, bodies...).
struct Buffer {
    ID3D11Buffer* buf = nullptr;
    ID3D11ShaderResourceView* srv = nullptr;
    ID3D11UnorderedAccessView* uav = nullptr;
    UINT stride = 0, count = 0;
    bool Create(ID3D11Device* dev, UINT stride, UINT count, const void* init = nullptr, bool raw = false);
    void Release();
};

// Dynamic constant buffer of a POD struct (size rounded up to 16 bytes).
template <class T>
struct ConstBuf {
    ID3D11Buffer* buf = nullptr;
    bool Create(ID3D11Device* dev) {
        D3D11_BUFFER_DESC d = {};
        d.ByteWidth = (UINT)((sizeof(T) + 15) & ~15u);
        d.Usage = D3D11_USAGE_DYNAMIC; d.BindFlags = D3D11_BIND_CONSTANT_BUFFER; d.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        return SUCCEEDED(dev->CreateBuffer(&d, nullptr, &buf));
    }
    void Update(ID3D11DeviceContext* ctx, const T& v) {
        D3D11_MAPPED_SUBRESOURCE m;
        if (SUCCEEDED(ctx->Map(buf, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) { std::memcpy(m.pData, &v, sizeof(T)); ctx->Unmap(buf, 0); }
    }
    void Release() { SafeRelease(buf); }
};

// Binds the given resources, dispatches ceil(nx/gx) x ceil(ny/gy) x ceil(nz/gz) groups, then unbinds
// everything it bound (so the next pass can read what this one wrote).
struct Bind {
    std::vector<ID3D11ShaderResourceView*> srv;
    std::vector<ID3D11UnorderedAccessView*> uav;
    std::vector<ID3D11Buffer*> cb;
    std::vector<ID3D11SamplerState*> samp;
};
void Dispatch(ID3D11DeviceContext* ctx, ID3D11ComputeShader* cs, const Bind& b,
              UINT nx, UINT ny, UINT nz = 1, UINT gx = 8, UINT gy = 8, UINT gz = 1);

// Linear-clamp and linear-wrap samplers (created once per device).
ID3D11SamplerState* LinearClamp(ID3D11Device* dev);
ID3D11SamplerState* LinearWrap(ID3D11Device* dev);
ID3D11SamplerState* PointClamp(ID3D11Device* dev);
void ReleaseSamplers();

// Non-blocking GPU timer: Begin()/End() around the work each frame; Ms() returns the latest result
// (a few frames old). Keeps a small ring of queries so it never stalls.
class GpuTimer {
public:
    bool Create(ID3D11Device* dev);
    void Release();
    void Begin(ID3D11DeviceContext* ctx);
    void End(ID3D11DeviceContext* ctx);
    double Ms() const { return ms_; }
private:
    struct Q { ID3D11Query* dj = nullptr; ID3D11Query* t0 = nullptr; ID3D11Query* t1 = nullptr; bool pending = false; };
    Q q_[4];
    int idx_ = 0;
    double ms_ = 0;
    void Poll(ID3D11DeviceContext* ctx);
};

// Copies a small rect of a texture back to the CPU without stalling (result arrives a few frames later).
// Handy for picking (e.g. "velocity under the cursor") - optional.

} // namespace Demos
