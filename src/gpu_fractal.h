#pragma once
#include <d3d11.h>
#include <wrl/client.h>
#include <vector>
#include <cstdint>
#include <atomic>
#include <map>
#include <mutex>
#include <string>
#include <thread>

#include "kernels/kernels.h"

// D3D11 compute-shader Mandelbrot. One GPU thread per pixel; asynchronous like
// the CPU path: Begin() dispatches, Poll() returns true once timings and the
// per-group iteration sums are back.
class GpuFractal {
public:
    GpuFractal() = default;
    ~GpuFractal() { Shutdown(); }
    GpuFractal(const GpuFractal&) = delete;
    GpuFractal& operator=(const GpuFractal&) = delete;

    // Creates the cheap objects now and compiles the shaders on a startup worker thread (Startup::Async);
    // Ok() / SupportsDoubles() are false until Finished() turns true.
    bool Init(ID3D11Device* dev, ID3D11DeviceContext* ctx);
    bool Finished() const { return done_.load(std::memory_order_acquire); }
    void Shutdown();
    bool SupportsDoubles() const { return Finished() && doubles_; }
    bool Ok() const { return Finished() && csF_ != nullptr; }
    bool SupportsVariant(const FractalVariant& v, bool fp64) const;
    const std::string& Error() const { return error_; }

    // lut (maxIter + 1 RGBA entries): colour straight into Srv(). lut == nullptr: return raw counts.
    bool Begin(double cx, double cy, double scale, int width, int height, int maxIter, bool fp64, const uint32_t* lut);
    // Another formula, Julia or smooth colouring: always a counts job.
    bool BeginVariant(const FractalVariant& v, double cx, double cy, double scale, int width, int height, int maxIter, bool fp64);
    // counts is non-null only for a counts job (then iterations is 0 and Srv() is unchanged).
    bool Poll(double& gpuMs, uint64_t& iterations, const uint32_t*& counts);
    bool Busy() const { return busy_; }

    // The last COMPLETE image (nullptr until the first dispatch has finished). While a resized
    // texture is being rendered for the first time the previous one stays here.
    ID3D11ShaderResourceView* Srv() const { return valid_ ? srv_[front_].Get() : oldSrv_.Get(); }
    int Width() const { return w_; }
    int Height() const { return h_; }

private:
    void PrewarmVariants(Microsoft::WRL::ComPtr<ID3D11Device> dev, bool hasDoubles);
    bool Resize(int w, int h);
    bool EnsureCounts(int width, int height);
    bool BeginImpl(ID3D11ComputeShader* cs, const void* constants, size_t bytes, int width, int height, const uint32_t* lut, int maxIter);
    bool EnsureLut();

    Microsoft::WRL::ComPtr<ID3D11Device> dev_;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> ctx_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csF_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csD_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> countsF_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> countsD_;
    Microsoft::WRL::ComPtr<ID3D11Buffer> lutBuf_;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> lutSrv_;
    Microsoft::WRL::ComPtr<ID3D11Buffer> countsBuf_;
    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> countsUav_;
    Microsoft::WRL::ComPtr<ID3D11Buffer> countsStaging_;
    struct Variant { Microsoft::WRL::ComPtr<ID3D11ComputeShader> cs; bool failed = false; std::string error; };
    mutable std::mutex variantsMu_;
    std::map<int, Variant> variants_;   // prewarmed in background or compiled on first use
    std::mutex prewarmMu_;
    std::thread prewarmThread_;
    std::atomic<bool> stopPrewarm_{ false };
    std::string error_;
    size_t countsCap_ = 0, pixels_ = 0;
    bool countsMode_ = false;
    std::vector<uint32_t> host_;
    Microsoft::WRL::ComPtr<ID3D11Buffer> cb_;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> tex_[2];
    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> uav_[2];
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> srv_[2];
    int front_ = 0;                                // last completed frame (returned by Srv() when valid_)
    int back_ = 1;                                 // next dispatch writes here (front_ ^ 1); swapped in Poll()
    Microsoft::WRL::ComPtr<ID3D11Texture2D> oldTex_;            // previous image, kept until srv_[front_] holds a complete frame
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> oldSrv_;
    bool valid_ = false;                           // srv_[front_] holds a complete image
    Microsoft::WRL::ComPtr<ID3D11Buffer> sums_;
    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> sumsUav_;
    Microsoft::WRL::ComPtr<ID3D11Buffer> sumsStaging_;
    Microsoft::WRL::ComPtr<ID3D11Query> disjoint_;
    Microsoft::WRL::ComPtr<ID3D11Query> tsBegin_;
    Microsoft::WRL::ComPtr<ID3D11Query> tsEnd_;
    bool doubles_ = false;
    std::atomic<bool> done_{ false };              // the compile worker has finished (csF_ / csD_ are final)
    bool busy_ = false;
    int w_ = 0, h_ = 0, groups_ = 0;
};

// --modeflip debugging: freshly created display textures are filled with solid turquoise so a
// frame that shows a texture before its first complete write is plainly detectable.
inline bool g_poisonNewTextures = false;
