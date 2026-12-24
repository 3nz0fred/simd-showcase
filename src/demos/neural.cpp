// Neural Paint: a network learns an image, live. The GPU trains a coordinate MLP (Fourier features) or an
// Instant-NGP style multi-resolution hash grid + small MLP with hand-written forward/backward compute shaders
// (tiled GEMMs, split-K weight gradients, atomic hash-table gradients, Adam). Precision (FP32/FP16/BF16/FP8 E4M3)
// is emulated by rounding weights, activations and gradients, and a Race mode trains two precisions side by side
// from the same init and data. A multithreaded AVX2+FMA CPU trainer (neural_avx2.cpp) runs the same Fourier MLP
// for comparison, and a startup check compares one step's GPU gradients against a scalar CPU reference.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <wincodec.h>
#include <DirectXPackedVector.h>

#include "demo.h"
#include "demo_gpu.h"
#include "demo_gpu12.h"
#include "demo_ui.h"
#include "neural_cpu.h"
#include "demo_shaders.h"
#include "../glass_ui.h"
#include "../thread_pool.h"

namespace {

using Clock = std::chrono::steady_clock;
inline double MsSince(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

constexpr int kSplits = 16;          // split-K partitions of the weight-gradient reduction
constexpr uint32_t kBcap = 16384;    // max batch and evaluation chunk
constexpr int kHashBase = 16;        // coarsest hash-grid resolution

// ---------------------------------------------------------------------------------------------- params
struct GParams {
    uint32_t B = 0, K = 0, N = 0, flags = 0;
    uint32_t pOff = 0, splits = kSplits, qmode = 0, seed = 0;
    uint32_t res = 0, chunk0 = 0, model = 0, NF = 0;
    uint32_t L = 0, log2T = 0, F0 = 0, gridW = 1024;
    float lr = 0, invB = 1, lossScale = 1, ghScale = 131072.0f;
    uint32_t NPmlp = 0, NPtot = 0, hashOff = 0, slot = 0;
    uint32_t lvl[16] = {};
    float vv[4] = {};
};
enum : uint32_t { F_RELU = 1, F_QA = 2, F_QG = 4, F_QW = 8, F_MASTER = 16, F_MASK = 32, F_EVAL = 64, F_OUT32 = 128 };

struct CompP {
    float win[2]; float exposure, errScale;
    uint32_t npanel, pointF; float splitX, time;
    float rect[16];
    uint32_t src[4];
    float glow[4];
};

struct NetCfg {
    int model = 0;          // 0 Fourier MLP, 1 hash grid
    int width = 64, depth = 2, bands = 6;
    int hashL = 16, log2T = 16;
    int res = 256;
};

struct Prec {
    int mode = 0;           // 0 FP32, 1 FP16, 2 BF16, 3 FP8 E4M3
    bool qw = true, qa = true, qg = false, master = false;
    float lossScale = 1.0f;
};

struct Layout {
    int nl = 0;
    int K[8] = {}, N[8] = {};
    uint32_t off[8] = {};
    uint32_t npMlp = 0, npHash = 0, npTot = 0, F0 = 0;
    uint32_t lvl[16] = {};
};

Layout MakeLayout(const NetCfg& c)
{
    Layout l;
    l.F0 = c.model == 0 ? 2 + 4 * c.bands : 2 * c.hashL;
    l.nl = c.depth + 1;
    uint32_t o = 0;
    for (int i = 0; i < l.nl; ++i) {
        l.K[i] = i == 0 ? (int)l.F0 : c.width;
        l.N[i] = i == c.depth ? 3 : c.width;
        l.off[i] = o;
        o += (uint32_t)(l.K[i] + 1) * l.N[i];
    }
    l.npMlp = o;
    if (c.model == 1) {
        l.npHash = (uint32_t)c.hashL * (1u << c.log2T) * 2u;
        const double maxRes = std::max(32, c.res);
        const double g = c.hashL > 1 ? std::exp((std::log(maxRes) - std::log((double)kHashBase)) / (c.hashL - 1)) : 1.0;
        for (int i = 0; i < c.hashL && i < 16; ++i) l.lvl[i] = (uint32_t)std::floor(kHashBase * std::pow(g, (double)i));
    }
    l.npTot = l.npMlp + l.npHash;
    return l;
}

uint32_t Hash32(uint32_t x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }

float QuantCpu(float x, int m)
{
    if (m == 0) return x;
    uint32_t u; std::memcpy(&u, &x, 4);
    const float a = std::fabs(x);
    if (!(a < 3.0e38f)) return 0.0f;
    if (m == 2) { u += 0x7FFFu + ((u >> 16) & 1u); u &= 0xFFFF0000u; float r; std::memcpy(&r, &u, 4); return r; }
    float minN, sub, mx; uint32_t sh;
    if (m == 1) { minN = 6.103515625e-5f; sub = 5.9604644775390625e-8f; mx = 65504.0f; sh = 13; }
    else { minN = 0.015625f; sub = 0.001953125f; mx = 448.0f; sh = 20; }
    if (a < minN) return std::nearbyint(x / sub) * sub;
    u += ((1u << (sh - 1)) - 1u) + ((u >> sh) & 1u);
    u &= ~((1u << sh) - 1u);
    float r; std::memcpy(&r, &u, 4);
    return std::clamp(r, -mx, mx);
}

std::vector<float> MakeInit(const NetCfg& c, const Layout& l, uint32_t seed)
{
    std::vector<float> p(l.npTot, 0.0f);
    uint32_t s = seed * 2654435761u + 7;
    auto rnd = [&]() { s = Hash32(s + 0x9E3779B9u); return (s >> 8) * (1.0f / 16777216.0f); };
    for (int i = 0; i < l.nl; ++i) {
        const float lim = std::sqrt(6.0f / (float)l.K[i]) * (i == l.nl - 1 ? 0.4f : 1.0f);
        float* w = p.data() + l.off[i];
        for (int k = 0; k < l.K[i] * l.N[i]; ++k) w[k] = (rnd() * 2 - 1) * lim;
        if (i == l.nl - 1) for (int j = 0; j < 3; ++j) w[(size_t)l.K[i] * 3 + j] = 0.5f;
    }
    if (c.model == 1) for (uint32_t k = 0; k < l.npHash; ++k) p[l.npMlp + k] = (rnd() * 2 - 1) * 1e-2f;
    return p;
}

// ------------------------------------------------------------------------------------- GPU plumbing
struct Kernels {
    Demos::XKernel gen, fwd, bwd, wgrad, loss, eval, reduce, hash, adam, wvis, target, compose;
    Demos::XKernel gen16, fwd16, bwd16, wgrad16, adam16, wvis16;   // D3D12 native FP16 builds
    void Release() {
        for (Demos::XKernel* k : { &gen, &fwd, &bwd, &wgrad, &loss, &eval, &reduce, &hash, &adam, &wvis, &target, &compose,
                                   &gen16, &fwd16, &bwd16, &wgrad16, &adam16, &wvis16 }) Demos::XShaders::Release(*k);
    }
};

struct Env {
    ID3D11Device* dev = nullptr;
    ID3D11DeviceContext* ctx = nullptr;
    Demos::XCompute* x = nullptr;
    const Kernels* k = nullptr;
    Demos::XRef tgt;
};

void Run(Env& e, const Demos::XKernel& k, const GParams& p, std::initializer_list<Demos::XRef> srv,
         std::initializer_list<Demos::XRef> uav, UINT gx, UINT gy = 1, UINT gz = 1)
{
    e.x->Run(k, srv, uav, &p, sizeof p, gx, gy, gz);
}

UINT Div(UINT a, UINT b) { return (a + b - 1) / b; }

// Blocking read of a GPU buffer (verification and format changes only). D3D12: not while recording.
bool ReadBuffer(Env& e, const Demos::XBuf& src, size_t bytes, void* dst)
{
    if (e.x->D3D12()) return e.x->G()->ReadNow(*const_cast<Demos::Res12*>(&src.b), dst, bytes);
    D3D11_BUFFER_DESC d = {};
    src.a.buf->GetDesc(&d);
    D3D11_BUFFER_DESC sd = d;
    sd.Usage = D3D11_USAGE_STAGING; sd.BindFlags = 0; sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ID3D11Buffer* st = nullptr;
    if (FAILED(e.dev->CreateBuffer(&sd, nullptr, &st))) return false;
    e.ctx->CopyResource(st, src.a.buf);
    D3D11_MAPPED_SUBRESOURCE m;
    bool ok = false;
    if (SUCCEEDED(e.ctx->Map(st, 0, D3D11_MAP_READ, 0, &m))) { std::memcpy(dst, m.pData, std::min<size_t>(bytes, d.ByteWidth)); e.ctx->Unmap(st, 0); ok = true; }
    st->Release();
    return ok;
}

// Small ring of staging buffers: results arrive two or three frames later and never stall the frame.
struct Readback {
    ID3D11Buffer* st[3] = {};
    Demos::Readback12 r12;
    Demos::Gpu12* g12 = nullptr;   // the layer that owns r12
    int wr = 0, issued = 0;
    UINT bytes = 0;
    bool Create(Demos::XCompute& x, ID3D11Device* dev, const Demos::XBuf& like)
    {
        bytes = like.stride * like.count;
        if (x.D3D12()) { g12 = x.G(); return g12->CreateReadback(r12, bytes); }
        D3D11_BUFFER_DESC d; like.a.buf->GetDesc(&d);
        d.Usage = D3D11_USAGE_STAGING; d.BindFlags = 0; d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        for (auto& s : st) if (FAILED(dev->CreateBuffer(&d, nullptr, &s))) return false;
        return true;
    }
    void Release()
    {
        for (auto& s : st) Demos::SafeRelease(s);
        if (g12) g12->Release(r12);
        g12 = nullptr; wr = issued = 0;
    }
    bool Poll(Demos::XCompute& x, ID3D11DeviceContext* ctx, void* out)
    {
        if (x.D3D12()) return x.G()->Poll(r12, out);
        if (issued < 3 || !st[wr]) return false;
        D3D11_MAPPED_SUBRESOURCE m;
        if (ctx->Map(st[wr], 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &m) != S_OK) return false;
        std::memcpy(out, m.pData, bytes);
        ctx->Unmap(st[wr], 0);
        return true;
    }
    void Issue(Demos::XCompute& x, ID3D11DeviceContext* ctx, Demos::XBuf& src)
    {
        if (x.D3D12()) { x.G()->Copy(r12, src.b, 0, 0, bytes); x.G()->Issue(r12); return; }
        if (!st[wr]) return;
        ctx->CopyResource(st[wr], src.a.buf); wr = (wr + 1) % 3; ++issued;
    }
};

// ----------------------------------------------------------------------------------------- the network
class GpuNet {
public:
    NetCfg cfg;
    Layout lay;
    Demos::XBuf P, Pq, M, V, Gp, GH, X0, O, DZ[2], IDX, E, St;
    Demos::XBuf A[6];
    Demos::XTex recon;
    Readback rb;
    float stats[8] = {};
    int64_t step = 0;
    bool ok = false;
    bool half = false;   // Pq, X0 and A[] hold real 16-bit floats (D3D12 only)

    bool Create(Demos::XCompute& x, ID3D11Device* dev, const NetCfg& c, uint32_t bcap, bool fp16)
    {
        Release();
        x_ = &x;
        cfg = c; lay = MakeLayout(c); bcap_ = bcap; half = fp16;
        const UINT w = (UINT)c.width, f0 = lay.F0;
        bool g = x.Create(P, 4, lay.npTot) && x.Create(M, 4, lay.npTot) && x.Create(V, 4, lay.npTot) &&
                 x.Create(Gp, 4, lay.npMlp * kSplits) && x.Create(GH, 4, std::max(1u, lay.npHash)) &&
                 x.Create(O, 4, bcap * 3) && x.Create(IDX, 4, bcap) &&
                 x.Create(E, 4, std::max<UINT>(bcap, (UINT)(c.res * c.res))) && x.Create(St, 4, 8) &&
                 x.Create(DZ[0], 4, bcap * std::max<UINT>(3, std::max(w, f0))) && x.Create(DZ[1], 4, bcap * std::max<UINT>(3, std::max(w, f0)));
        if (g) g = CreateNumbers();
        if (g) g = x.Create(recon, c.res, c.res, DXGI_FORMAT_R16G16B16A16_FLOAT);
        if (g) g = rb.Create(x, dev, St);
        ok = g;
        if (!ok) Release();
        return ok;
    }
    // Everything whose element size follows the number format.
    bool CreateNumbers()
    {
        const UINT sz = half ? 2 : 4;
        bool g = x_->Create(Pq, sz, lay.npTot) && x_->Create(X0, sz, bcap_ * lay.F0);
        for (int l = 0; g && l < cfg.depth; ++l) g = x_->Create(A[l], sz, bcap_ * (UINT)cfg.width);
        return g;
    }
    void UploadPq(const std::vector<float>& pq)
    {
        if (!half) { x_->Upload(Pq, pq.data()); return; }
        std::vector<uint16_t> h(pq.size());
        for (size_t i = 0; i < pq.size(); ++i) h[i] = DirectX::PackedVector::XMConvertFloatToHalf(pq[i]);
        x_->Upload(Pq, h.data());
    }
    // Switches a trained network between 16-bit and 32-bit storage, keeping its weights and optimiser state.
    bool Reformat(Env& e, bool fp16, const Prec& pr)
    {
        std::vector<float> p(lay.npTot);
        if (!ReadBuffer(e, P, p.size() * 4, p.data())) return false;
        half = fp16;
        if (!CreateNumbers()) return false;
        if (pr.mode && pr.qw) for (float& v : p) v = QuantCpu(v, pr.mode);
        if (!x_->Begin()) return false;
        UploadPq(p);
        x_->End();
        return true;
    }
    void Release()
    {
        if (x_) {
            for (Demos::XBuf* b : { &P, &Pq, &M, &V, &Gp, &GH, &X0, &O, &DZ[0], &DZ[1], &IDX, &E, &St }) x_->Release(*b);
            for (auto& a : A) x_->Release(a);
            x_->Release(recon);
        }
        rb.Release(); ok = false; step = 0;
    }

    void Upload(const std::vector<float>& init, const Prec& pr)   // D3D12: inside Begin() / End()
    {
        std::vector<float> p = init, pq = init;
        if (pr.mode && pr.qw) { for (size_t i = 0; i < init.size(); ++i) pq[i] = QuantCpu(init[i], pr.mode); if (!pr.master) p = pq; }
        x_->Upload(P, p.data());
        UploadPq(pq);
        std::vector<float> z(std::max<size_t>(init.size(), GH.count), 0.0f);
        x_->Upload(M, z.data());
        x_->Upload(V, z.data());
        x_->Upload(GH, z.data());
        step = 0;
    }

    GParams Base(const Prec& pr, uint32_t batch) const
    {
        GParams p;
        p.B = batch; p.res = (uint32_t)cfg.res; p.model = (uint32_t)cfg.model; p.NF = (uint32_t)cfg.bands;
        p.L = (uint32_t)cfg.hashL; p.log2T = (uint32_t)cfg.log2T; p.F0 = lay.F0;
        p.NPmlp = lay.npMlp; p.NPtot = lay.npTot; p.hashOff = lay.npMlp;
        std::memcpy(p.lvl, lay.lvl, sizeof p.lvl);
        p.qmode = (uint32_t)pr.mode; p.lossScale = pr.lossScale; p.ghScale = 131072.0f / pr.lossScale;
        if (pr.mode) p.flags = (pr.qa ? F_QA : 0) | (pr.qg ? F_QG : 0) | (pr.qw ? F_QW : 0) | (pr.master ? F_MASTER : 0);
        return p;
    }

    // Gen + all forward layers for `B` rows (training batch or an evaluation chunk).
    void Forward(Env& e, GParams p, uint32_t B)
    {
        p.B = B;
        Run(e, half ? e.k->gen16 : e.k->gen, p, { nullptr, Pq }, { X0, IDX }, Div(B, 64));
        for (int l = 0; l < lay.nl; ++l) {
            GParams q = p;
            q.K = (uint32_t)lay.K[l]; q.N = (uint32_t)lay.N[l]; q.pOff = lay.off[l];
            q.flags = (p.flags & (F_QA)) | (l < cfg.depth ? F_RELU : 0);
            const Demos::XBuf& in = l == 0 ? X0 : A[l - 1];
            if (half && l == cfg.depth) { q.flags |= F_OUT32; Run(e, e.k->fwd16, q, { in, Pq }, { nullptr, O }, Div(B, 64), Div(q.N, 16)); }
            else Run(e, half ? e.k->fwd16 : e.k->fwd, q, { in, Pq }, { l == cfg.depth ? O : A[l] }, Div(B, 64), Div(q.N, 16));
        }
    }

    // Forward + backward (no optimiser step): fills Gp / GH. Returns nothing.
    void Backward(Env& e, GParams p, uint32_t B, bool wantLoss)
    {
        p.B = B;
        Run(e, e.k->loss, p, { O, IDX, e.tgt }, { DZ[0], E }, Div(B, 64));
        if (wantLoss) { GParams r = p; r.slot = 0; Run(e, e.k->reduce, r, { E }, { St }, 1); }
        int cur = 0;
        for (int l = lay.nl - 1; l >= 0; --l) {
            GParams q = p;
            q.K = (uint32_t)lay.K[l]; q.N = (uint32_t)lay.N[l]; q.pOff = lay.off[l];
            Run(e, half ? e.k->wgrad16 : e.k->wgrad, q, { l == 0 ? X0 : A[l - 1], DZ[cur] }, { Gp }, Div(q.N, 16), Div(q.K + 1, 16), kSplits);
            if (l > 0) {
                q.flags = (p.flags & F_QG) | F_MASK;
                Run(e, half ? e.k->bwd16 : e.k->bwd, q, { DZ[cur], Pq, A[l - 1] }, { DZ[cur ^ 1] }, Div(B, 64), Div(q.K, 16));
                cur ^= 1;
            } else if (cfg.model == 1) {
                q.flags = (p.flags & F_QG);
                Run(e, half ? e.k->bwd16 : e.k->bwd, q, { DZ[cur], Pq, X0 }, { DZ[cur ^ 1] }, Div(B, 64), Div(q.K, 16));
                Run(e, e.k->hash, p, { DZ[cur ^ 1], IDX }, { GH }, Div(B * (uint32_t)cfg.hashL, 64));
            }
        }
    }

    void Train(Env& e, const Prec& pr, uint32_t batch, float lr, uint32_t seed, bool wantLoss)
    {
        GParams p = Base(pr, batch);
        p.seed = seed;
        Forward(e, p, batch);
        Backward(e, p, batch, wantLoss);
        ++step;
        const float c1 = 1.0f - std::pow(0.9f, (float)step), c2 = 1.0f - std::pow(0.999f, (float)step);
        p.lr = lr * std::sqrt(c2) / c1;
        p.invB = 1.0f / (float)batch;
        const UINT groups = Div(lay.npTot, 256);
        Run(e, half ? e.k->adam16 : e.k->adam, p, { Gp }, { P, Pq, M, V, GH }, std::min<UINT>(groups, 1024), Div(groups, 1024));
    }

    // Renders the full image into `recon` and the MSE into stats[1].
    void Eval(Env& e, const Prec& pr)
    {
        GParams p = Base(pr, 0);
        p.flags |= F_EVAL;
        const uint32_t npx = (uint32_t)cfg.res * cfg.res;
        for (uint32_t c0 = 0; c0 < npx; c0 += bcap_) {
            p.chunk0 = c0;
            const uint32_t B = std::min(bcap_, npx - c0);
            Forward(e, p, B);
            GParams q = p; q.B = B;
            Run(e, e.k->eval, q, { O, IDX, e.tgt }, { recon, E }, Div(B, 64));
        }
        GParams r = p; r.B = npx; r.slot = 1;
        Run(e, e.k->reduce, r, { E }, { St }, 1);
        rb.Issue(*e.x, e.ctx, St);
    }

    void PollStats(ID3D11DeviceContext* ctx) { float s[8]; if (ok && rb.Poll(*x_, ctx, s)) std::memcpy(stats, s, sizeof s); }

private:
    Demos::XCompute* x_ = nullptr;
    uint32_t bcap_ = kBcap;
};

// -------------------------------------------------------------------------- scalar CPU reference (verify)
// Gradient of sum_b mean_c (o - t)^2 with respect to every parameter, in double precision.
void RefGradient(const NetCfg& c, const Layout& l, const std::vector<float>& P, const std::vector<uint32_t>& idx,
                 const std::vector<float>& tgt, std::vector<double>& g)
{
    g.assign(l.npTot, 0.0);
    const uint32_t T = 1u << c.log2T;
    std::vector<double> x(l.F0), act[8], dz[8];
    for (uint32_t pix : idx) {
        const double px = ((double)(pix % c.res) + 0.5) / c.res, py = ((double)(pix / c.res) + 0.5) / c.res;
        struct Tap { uint32_t base; double w; int f; };
        std::vector<Tap> taps;
        if (c.model == 0) {
            const double X = px * 2 - 1, Y = py * 2 - 1;
            x[0] = X; x[1] = Y;
            for (int k = 0; k < c.bands; ++k) {
                const double f = 3.14159265358979323846 * (double)(1 << k);
                x[2 + 4 * k] = std::sin(f * X); x[3 + 4 * k] = std::cos(f * X); x[4 + 4 * k] = std::sin(f * Y); x[5 + 4 * k] = std::cos(f * Y);
            }
        } else {
            for (int lv = 0; lv < c.hashL; ++lv) {
                const uint32_t r = l.lvl[lv];
                const double sx = px * r, sy = py * r;
                const uint32_t cx = (uint32_t)std::floor(sx), cy = (uint32_t)std::floor(sy);
                const double fx = sx - cx, fy = sy - cy;
                double f0 = 0, f1 = 0;
                for (int q = 0; q < 4; ++q) {
                    const uint32_t dx = q & 1, dy = q >> 1;
                    const double w = (dx ? fx : 1 - fx) * (dy ? fy : 1 - fy);
                    const uint32_t s = r + 1;
                    const uint32_t i = (s * s <= T) ? (cx + dx) + (cy + dy) * s : ((cx + dx) ^ ((cy + dy) * 2654435761u)) & (T - 1);
                    const uint32_t base = l.npMlp + ((uint32_t)lv * T + i) * 2;
                    f0 += w * P[base]; f1 += w * P[base + 1];
                    taps.push_back({ base, w, lv });
                }
                x[2 * lv] = f0; x[2 * lv + 1] = f1;
            }
        }
        // forward
        act[0] = x;
        for (int i = 0; i < l.nl; ++i) {
            act[i + 1].assign(l.N[i], 0.0);
            for (int j = 0; j < l.N[i]; ++j) {
                double z = P[l.off[i] + (size_t)l.K[i] * l.N[i] + j];
                for (int k = 0; k < l.K[i]; ++k) z += act[i][k] * P[l.off[i] + (size_t)k * l.N[i] + j];
                act[i + 1][j] = i < l.nl - 1 ? std::max(z, 0.0) : z;
            }
        }
        // backward
        const std::vector<double>& o = act[l.nl];
        dz[l.nl - 1].assign(3, 0.0);
        for (int cch = 0; cch < 3; ++cch) dz[l.nl - 1][cch] = (o[cch] - tgt[(size_t)pix * 3 + cch]) * (2.0 / 3.0);
        for (int i = l.nl - 1; i >= 0; --i) {
            for (int j = 0; j < l.N[i]; ++j) {
                g[l.off[i] + (size_t)l.K[i] * l.N[i] + j] += dz[i][j];
                for (int k = 0; k < l.K[i]; ++k) g[l.off[i] + (size_t)k * l.N[i] + j] += act[i][k] * dz[i][j];
            }
            std::vector<double> da(l.K[i], 0.0);
            for (int k = 0; k < l.K[i]; ++k) for (int j = 0; j < l.N[i]; ++j) da[k] += P[l.off[i] + (size_t)k * l.N[i] + j] * dz[i][j];
            if (i > 0) { dz[i - 1].assign(l.K[i], 0.0); for (int k = 0; k < l.K[i]; ++k) dz[i - 1][k] = act[i][k] > 0 ? da[k] : 0.0; }
            else if (c.model == 1) {
                for (const Tap& t : taps) { g[t.base] += t.w * da[2 * t.f]; g[t.base + 1] += t.w * da[2 * t.f + 1]; }
            }
        }
    }
}

// --------------------------------------------------------------------------------------- image loading
bool LoadImageWic(const std::string& utf8, int res, std::vector<uint8_t>& rgba)
{
    if (utf8.empty()) return false;
    const int n = MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), -1, nullptr, 0);
    if (n <= 1) return false;
    std::wstring path((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), -1, path.data(), n);
    const HRESULT hrCom = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool uninit = SUCCEEDED(hrCom);
    bool ok = false;
    IWICImagingFactory* f = nullptr;
    if (SUCCEEDED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&f))) && f) {
        IWICBitmapDecoder* dec = nullptr; IWICBitmapFrameDecode* fr = nullptr; IWICBitmapScaler* sc = nullptr; IWICFormatConverter* cv = nullptr;
        UINT w = 0, h = 0;
        if (SUCCEEDED(f->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnDemand, &dec)) && dec &&
            SUCCEEDED(dec->GetFrame(0, &fr)) && fr && SUCCEEDED(fr->GetSize(&w, &h)) && w > 0 && h > 0) {
            const double s = std::max(res / (double)w, res / (double)h);
            const UINT sw = std::max<UINT>((UINT)res, (UINT)std::ceil(w * s)), sh = std::max<UINT>((UINT)res, (UINT)std::ceil(h * s));
            if (SUCCEEDED(f->CreateBitmapScaler(&sc)) && SUCCEEDED(sc->Initialize(fr, sw, sh, WICBitmapInterpolationModeFant)) &&
                SUCCEEDED(f->CreateFormatConverter(&cv)) &&
                SUCCEEDED(cv->Initialize(sc, GUID_WICPixelFormat32bppRGBA, WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom))) {
                rgba.assign((size_t)res * res * 4, 255);
                WICRect rc = { (INT)((sw - res) / 2), (INT)((sh - res) / 2), res, res };
                ok = SUCCEEDED(cv->CopyPixels(&rc, (UINT)res * 4, (UINT)rgba.size(), rgba.data()));
            }
        }
        if (cv) cv->Release();
        if (sc) sc->Release();
        if (fr) fr->Release();
        if (dec) dec->Release();
        f->Release();
    }
    if (uninit) CoUninitialize();
    return ok;
}

bool IEq(const std::string& a, const char* b)
{
    size_t i = 0;
    for (; i < a.size() && b[i]; ++i) if (std::tolower((unsigned char)a[i]) != std::tolower((unsigned char)b[i])) return false;
    return i == a.size() && !b[i];
}

const char* kPrecName[] = { "FP32", "FP16", "BF16", "FP8 E4M3" };

enum View { kRecon = 0, kSide, kSplit, kError };

// ------------------------------------------------------------------------------------------------ demo
class NeuralDemo : public Demos::Demo {
public:
    const Demos::Info& GetInfo() const override
    {
        static const Demos::Info i{ "neural", "Neural Paint", "NP", "A neural network learns a picture live on the GPU: Fourier MLP or hash grid, FP32 to FP8, race mode, GPU vs AVX2 CPU.", IM_COL32(138, 125, 255, 255) };
        return i;
    }

    bool WantsGpu12() const override { return true; }

    void Init(const Demos::Context& c) override
    {
        c_ = c;
        xc_.Init(c);
        timer_.Create(c.dev);
        const bool fp16 = c.gpu12 && c.gpu12->Caps().fp16;
        struct Src { const char* name; const char* entry; Demos::XKernel* out; Demos::XKernel* half; };
        const Src srcs[] = {
            { "target", "CSTarget", &k_.target, nullptr },   // first: both APIs take the picture from D3D11
            { "gen", "CSGen", &k_.gen, &k_.gen16 }, { "fwd", "CSFwd", &k_.fwd, &k_.fwd16 }, { "bwddata", "CSBwdData", &k_.bwd, &k_.bwd16 },
            { "wgrad", "CSWGrad", &k_.wgrad, &k_.wgrad16 }, { "loss", "CSLoss", &k_.loss, nullptr }, { "eval", "CSEval", &k_.eval, nullptr },
            { "reduce", "CSReduce", &k_.reduce, nullptr }, { "hashbwd", "CSHashBwd", &k_.hash, nullptr },
            { "adam", "CSAdam", &k_.adam, &k_.adam16 }, { "wvis", "CSWVis", &k_.wvis, &k_.wvis16 }, { "compose", "CSCompose", &k_.compose, nullptr },
        };
        for (const Src& s : srcs) {
            auto a = std::make_unique<Demos::XShaders>();
            std::vector<Demos::XShaders::Entry> entries{ { s.entry, s.out } };
            if (s.half && fp16) entries.push_back({ s.entry, s.half, "fp16" });
            a->Start(c.dev, c.gpu12, std::string("neural_") + s.name, std::move(entries));
            shaders_.push_back(std::move(a));
        }
        cpuOk_ = NeuralCpu::CpuHasAvx2Fma();
    }
    void Shutdown() override
    {
        for (auto& s : shaders_) s->Join();
        log_.Flush("neural", Demos::ApiName(xc_.G()));
        ReleaseResources(); k_.Release();
        userTex_.Release(); cpuImg_.Release(); target_.Release(); pal_.Release();
        xc_.Shutdown();
        timer_.Release();
    }
    bool Ready() const override
    {
        if (shaders_.empty()) return false;
        if (Want12()) {
            bool done = true, ok = true;
            for (const auto& s : shaders_) { done = done && s->Done12(); ok = ok && s->Ready12(); }
            if (!done) return false;
            if (ok) return shaders_[0]->Ready11() && !gpuFail_;
        }
        for (const auto& s : shaders_) if (!s->Ready11()) return false;
        return !gpuFail_;
    }
    const char* Status() const override
    {
        for (const auto& s : shaders_) if (s->Failed11()) return "Shader compile failed";
        return gpuFail_ ? fail_.c_str() : "Compiling shaders...";
    }

    bool Want12() const { return api_ == 1 && engine_ == 0 && c_.gpu12 && !c_.gpu12->Lost(); }
    void ReleaseResources()
    {
        netA_.Release(); netB_.Release();
        xc_.Release(out_); xc_.Release(wvis_); xc_.Release(tgt12_); xc_.Release(pal12_);
    }
    void SwitchApi(Demos::Gpu12* g)
    {
        log_.Flush("neural", Demos::ApiName(xc_.G()));
        ReleaseResources();          // on the API that made them
        xc_.Use(g);
        needTarget_ = needNet_ = palDirty_ = redraw_ = true;
        verifyPending_ = true;       // the capsule reports the kernels that are running
    }
    // Native FP16 needs the D3D12 build and rounded weights and activations; everything else is emulated in FP32.
    bool HalfFor(const Prec& p) const { return xc_.D3D12() && xc_.G()->Caps().fp16 && p.mode == 1 && p.qw && p.qa; }

    // ------------------------------------------------------------------------------------- frame
    ID3D11ShaderResourceView* Frame(const Demos::FrameArgs& a) override
    {
        if (!Ready()) return nullptr;
        bool want12 = Want12();
        for (const auto& s : shaders_) want12 = want12 && s->Ready12();
        if ((want12 ? c_.gpu12 : nullptr) != xc_.G()) SwitchApi(want12 ? c_.gpu12 : nullptr);

        winW_ = std::max(64, std::min(a.width, 3840)); winH_ = std::max(64, std::min(a.height, 2160));
        const auto failed = [&](const char* what) -> ID3D11ShaderResourceView* {
            if (xc_.D3D12()) { api_ = 0; return nullptr; }   // fall back to D3D11 on the next frame
            fail_ = what; gpuFail_ = true; return nullptr;
        };
        if (out_.w != winW_ || out_.h != winH_) {
            if (!xc_.Create(out_, winW_, winH_, DXGI_FORMAT_R16G16B16A16_FLOAT)) return failed("output texture");
            redraw_ = true;
        }
        // Paused: no GPU work unless a setting or the canvas just changed.
        if (a.paused && !a.refresh && !redraw_ && !needTarget_ && !needNet_ && !palDirty_) {
            if (netA_.ok) netA_.PollStats(c_.ctx);
            if (netB_.ok) netB_.PollStats(c_.ctx);
            return out_.Srv();
        }
        if (palDirty_) { MakePalette(); palDirty_ = false; }
        if (!wvis_.w && !xc_.Create(wvis_, 128, 40, DXGI_FORMAT_R8G8B8A8_UNORM)) return failed("weights texture");

        Env e; e.dev = c_.dev; e.ctx = c_.ctx; e.x = &xc_; e.k = &k_;
        e.tgt.srv = target_.srv; e.tgt.r = &tgt12_.b;
        if (needTarget_ && !MakeTarget(e)) return failed("target picture");
        e.tgt.srv = target_.srv;
        const bool newNet = needNet_;
        if (needNet_ && !MakeNets(e)) return failed("network buffers");
        if (engine_ == 0) {   // the number format can change under a trained network
            if (netA_.ok && netA_.half != HalfFor(PrecFor(0)) && !netA_.Reformat(e, HalfFor(PrecFor(0)), PrecFor(0))) return failed("weights");
            if (netB_.ok && netB_.half != HalfFor(PrecFor(1)) && !netB_.Reformat(e, HalfFor(PrecFor(1)), PrecFor(1))) return failed("weights");
        }
        if (verifyPending_ && !a.paused) RunVerify(e);
        if (!xc_.Begin()) return out_.Srv();   // device lost: the next frame runs on D3D11

        const double dt = std::max(1e-4, (double)a.dt);
        if (!a.paused) {
            if (engine_ == 1 && cpuOk_ && c_.pool) StepCpu(e, dt);
            else if (engine_ == 0) StepGpu(e, dt);
            histT_ += dt;
            if (histT_ > 0.12) { histT_ = 0; PushHist(); }
        }
        if (a.paused && newNet && engine_ == 0 && netA_.ok) {   // show the fresh network although no step runs
            netA_.Eval(e, PrecFor(0));
            if (RaceOn() && netB_.ok) netB_.Eval(e, PrecFor(1));
        }
        if (benchReq_) { RunBench(e); benchReq_ = false; }
        if (netA_.ok) netA_.PollStats(c_.ctx);
        if (netB_.ok) netB_.PollStats(c_.ctx);
        UpdateSplit(a);
        Compose(a);
        xc_.End();
        redraw_ = false;
        return out_.Srv();
    }

    void MakePalette()
    {
        if (!xc_.D3D12()) { Demos::PaletteTexture(c_.dev, c_.ctx, pal_, palette_, reversed_); return; }
        uint32_t px[256];
        for (int x = 0; x < 256; ++x) {
            float c[3]; Demos::PaletteColor(palette_, (reversed_ ? 255 - x : x) / 255.0f, c);
            const auto u8 = [](float v) { return (uint32_t)std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f); };
            px[x] = u8(c[0]) | (u8(c[1]) << 8) | (u8(c[2]) << 16) | 0xFF000000u;
        }
        if (!pal12_.w && !xc_.Create(pal12_, 256, 1, DXGI_FORMAT_R8G8B8A8_UNORM)) return;
        if (xc_.Begin()) { xc_.UploadTexture(pal12_, px, sizeof(px)); xc_.End(); }
    }

    // ---------------------------------------------------------------------------------- targets
    bool MakeTarget(Env& e)
    {
        needTarget_ = false;
        if (!target_.tex || target_.w != res_) {
            if (!target_.Create(c_.dev, res_, res_, DXGI_FORMAT_R32G32B32A32_FLOAT)) {
                D3D11_TEXTURE2D_DESC d = {}; d.Width = d.Height = (UINT)res_; d.MipLevels = d.ArraySize = 1; d.Format = DXGI_FORMAT_R32G32B32A32_FLOAT; d.SampleDesc.Count = 1; d.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
                ID3D11Texture2D* t = nullptr; const HRESULT hr = c_.dev->CreateTexture2D(&d, nullptr, &t);
                char b[96]; std::snprintf(b, sizeof b, "target texture hr=%08x res=%d", (unsigned)hr, res_); fail_ = b; if (t) t->Release();
                return false;
            }
        }
        int mode = target_i_;
        if (mode == 3) {
            if (userPix_.size() != (size_t)res_ * res_ * 4) {
                if (!userPath_[0] || !LoadImageWic(userPath_, res_, userPix_)) { mode = 0; target_i_ = 0; userMsg_ = userPath_[0] ? "Could not load that image (WIC)." : "Type or paste an image path first."; }
            }
            if (mode == 3) {
                if (!userTex_.tex || userTex_.w != res_) userTex_.Create(c_.dev, res_, res_, DXGI_FORMAT_R8G8B8A8_UNORM);
                if (userTex_.tex) c_.ctx->UpdateSubresource(userTex_.tex, 0, nullptr, userPix_.data(), (UINT)res_ * 4, 0);
                else mode = 0;
                if (mode == 3) userMsg_ = "Loaded.";
            }
        }
        GParams p; p.res = (uint32_t)res_; p.model = (uint32_t)mode;
        {
            Demos::XCompute x11; x11.Init(c_);   // always D3D11, so both APIs train on identical texels
            Demos::XRef src, dst; src.srv = mode == 3 ? userTex_.srv : nullptr; dst.uav = target_.uav;
            x11.Run(k_.target, { src }, { dst }, &p, sizeof p, Div((UINT)res_, 8), Div((UINT)res_, 8));
            x11.Shutdown();
        }
        tgtCpuValid_ = false;
        if (xc_.D3D12()) {
            if (!FetchTarget(e)) return false;
            std::vector<float> rgba((size_t)res_ * res_ * 4, 1.0f);
            for (size_t i = 0; i < (size_t)res_ * res_; ++i) for (int k = 0; k < 3; ++k) rgba[i * 4 + k] = tgtCpu_[i * 3 + k];
            if (!xc_.Create(tgt12_, res_, res_, DXGI_FORMAT_R32G32B32A32_FLOAT) || !xc_.Begin()) return false;
            xc_.UploadTexture(tgt12_, rgba.data(), (UINT)res_ * 16);
            xc_.End();
        }
        needNet_ = true; cpuSetup_ = false;
        if (firstTarget_) { firstTarget_ = false; verifyPending_ = true; }
        return true;
    }

    bool FetchTarget(Env& e)
    {
        if (tgtCpuValid_) return true;
        D3D11_TEXTURE2D_DESC d = {};
        target_.tex->GetDesc(&d);
        d.Usage = D3D11_USAGE_STAGING; d.BindFlags = 0; d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        ID3D11Texture2D* st = nullptr;
        if (FAILED(e.dev->CreateTexture2D(&d, nullptr, &st))) return false;
        e.ctx->CopyResource(st, target_.tex);
        D3D11_MAPPED_SUBRESOURCE m;
        if (FAILED(e.ctx->Map(st, 0, D3D11_MAP_READ, 0, &m))) { st->Release(); return false; }
        tgtCpu_.resize((size_t)res_ * res_ * 3);
        for (int y = 0; y < res_; ++y) {
            const float* row = (const float*)((const uint8_t*)m.pData + (size_t)y * m.RowPitch);
            for (int x = 0; x < res_; ++x) for (int c = 0; c < 3; ++c) tgtCpu_[((size_t)y * res_ + x) * 3 + c] = row[x * 4 + c];
        }
        e.ctx->Unmap(st, 0);
        st->Release();
        tgtCpuValid_ = true;
        return true;
    }

    // -------------------------------------------------------------------------------------- nets
    NetCfg Cfg() const
    {
        NetCfg c; c.model = model_; c.width = width_; c.depth = depth_; c.bands = bands_; c.hashL = hashL_; c.log2T = log2T_; c.res = res_;
        return c;
    }
    Prec PrecFor(int net) const
    {
        Prec p; p.mode = precSel_[net]; p.qw = qw_; p.qa = qa_; p.qg = qg_; p.master = master_;
        p.lossScale = std::exp2(lossScaleLog2_);
        return p;
    }
    bool RaceOn() const { return race_ && engine_ == 0; }

    bool MakeNets(Env& e)
    {
        needNet_ = false;
        const NetCfg c = Cfg();
        const Layout lay = MakeLayout(c);
        initVec_ = MakeInit(c, lay, seed_);
        if (engine_ == 0) {
            if (!netA_.Create(xc_, c_.dev, c, kBcap, HalfFor(PrecFor(0)))) return false;
            if (RaceOn()) {
                if (!netB_.Create(xc_, c_.dev, c, kBcap, HalfFor(PrecFor(1)))) return false;
            } else netB_.Release();
            if (!xc_.Begin()) return false;
            netA_.Upload(initVec_, PrecFor(0));
            if (netB_.ok) netB_.Upload(initVec_, PrecFor(1));
            xc_.End();
        } else { netA_.Release(); netB_.Release(); }
        cpuSetup_ = false;
        step_ = 0; histA_.clear(); histB_.clear();
        lossEma_ = 0; psnr_[0] = psnr_[1] = 0;
        cpuPsnr_ = 0;
        return true;
    }

    float LrAt(int64_t s) const
    {
        float f = 1.0f;
        const float horizon = std::max(1.0f, decayK_ * 1000.0f);
        const float t = std::min(1.0f, (float)s / horizon);
        if (sched_ == 1) f = 0.03f + 0.97f * 0.5f * (1.0f + std::cos(3.14159265f * t));
        else if (sched_ == 2) f = std::pow(0.03f, t);
        const float warm = std::min(1.0f, (float)(s + 1) / 50.0f);
        return lr_ * f * warm;
    }

    void StepGpu(Env& e, double dt)
    {
        if (!netA_.ok) return;
        int n = 0;
        if (pretrain_ >= 0) {
            if (training_) n = (int)std::min<int64_t>(pretrain_ - step_, 128);
            if (pretrain_ - step_ <= 0) { training_ = false; pretrain_ = -1; }
        } else if (training_) {
            n = autoSpf_ ? (int)autoVal_ : stepsPF_;
        }
        n = std::max(0, n);
        const uint32_t batch = (uint32_t)batch_;
        const auto subT0 = Clock::now();
        xc_.TimerBegin(0, timer_);
        for (int i = 0; i < n; ++i) {
            const uint32_t seed = Hash32((uint32_t)step_ * 2654435761u + runSeed_);
            const float lr = LrAt(step_);
            const bool last = i == n - 1;
            netA_.Train(e, PrecFor(0), batch, lr, seed, last);
            if (RaceOn() && netB_.ok) netB_.Train(e, PrecFor(1), batch, lr, seed, last);
            ++step_;
        }
        netA_.Eval(e, PrecFor(0));
        if (RaceOn() && netB_.ok) netB_.Eval(e, PrecFor(1));
        xc_.TimerEnd(0, timer_);
        const double gpuMs = xc_.TimerMs(0, timer_);
        if (n > 0) log_.Add(gpuMs / n);   // per optimiser step (includes this frame's share of the evaluation)
        if (pretrain_ >= 0 && pretrain_ - step_ <= 0) { training_ = false; pretrain_ = -1; }
        // adapt steps/frame so the frame stays smooth: aim for ~9 ms of GPU work
        const double subMs = MsSince(subT0);
        if (autoSpf_ && n > 0 && pretrain_ < 0 && gpuMs > 0.01) {
            const double ms = std::max(gpuMs, subMs);
            const double ratio = std::clamp(9.0 / ms, 0.7, 1.35);
            autoVal_ = std::clamp(autoVal_ * (1.0 + (ratio - 1.0) * 0.25), 1.0, 512.0);
        }
        // metrics
        if (n > 0) { spsAcc_ += n; spsT_ += dt; }
        if (spsT_ > 0.5) { sps_ = spsAcc_ / spsT_; spsAcc_ = 0; spsT_ = 0; }
        if (netA_.stats[1] > 0) psnr_[0] = Psnr(netA_.stats[1]);
        if (netB_.ok && netB_.stats[1] > 0) psnr_[1] = Psnr(netB_.stats[1]);
        const float tl = netA_.stats[0];
        if (tl > 0) lossEma_ = lossEma_ == 0 ? tl : lossEma_ * 0.9f + tl * 0.1f;
        gpuMs_ = gpuMs;
    }

    static float Psnr(float mse) { return 10.0f * std::log10(1.0f / std::max(mse, 1e-10f)); }

    void StepCpu(Env& e, double dt)
    {
        if (!cpuSetup_) {
            if (!FetchTarget(e)) return;
            cpuEng_.Setup(*c_.pool, res_, tgtCpu_.data(), bands_, width_, depth_, seed_);
            cpuSetup_ = true; step_ = 0; histA_.clear(); cpuLast_ = -1.0; cpuSps_ = 0;
            if (!cpuImg_.tex || cpuImg_.w != res_) cpuImg_.Create(c_.dev, res_, res_, DXGI_FORMAT_R8G8B8A8_UNORM);
            cpuRgba_.assign((size_t)res_ * res_ * 4, 0);
            lastEvalMs_ = 0; evalClock_ = Clock::now();
        }
        const double budget = pretrain_ >= 0 ? 90.0 : 7.0;
        int n = 0;
        const auto t0 = Clock::now();
        double stepMs = 0;
        if (training_) {
            do {
                const auto s0 = Clock::now();
                const uint32_t seed = Hash32((uint32_t)step_ * 2654435761u + runSeed_);
                cpuLoss_ = (float)cpuEng_.Step(*c_.pool, batch_, LrAt(step_), seed);
                ++step_; ++n;
                stepMs = MsSince(s0);
                if (pretrain_ >= 0 && step_ >= pretrain_) break;
            } while (MsSince(t0) + stepMs < budget);
            if (pretrain_ >= 0 && step_ >= pretrain_) { training_ = false; pretrain_ = -1; }
            cpuStepMs_ = cpuStepMs_ == 0 ? stepMs : cpuStepMs_ * 0.8 + stepMs * 0.2;
            cpuSps_ = cpuStepMs_ > 0 ? 1000.0 / cpuStepMs_ : 0;
        }
        const double since = std::chrono::duration<double, std::milli>(Clock::now() - evalClock_).count();
        if (cpuImg_.tex && (since > std::max(100.0, lastEvalMs_ * 4.0) || cpuLast_ < 0 || (!training_ && step_ != cpuLast_))) {
            const auto s0 = Clock::now();
            const double mse = cpuEng_.Eval(*c_.pool, cpuRgba_.data());
            lastEvalMs_ = MsSince(s0);
            c_.ctx->UpdateSubresource(cpuImg_.tex, 0, nullptr, cpuRgba_.data(), (UINT)res_ * 4, 0);
            cpuPsnr_ = Psnr((float)mse); psnr_[0] = cpuPsnr_;
            cpuLast_ = (double)step_; evalClock_ = Clock::now();
        }
        if (n > 0) { spsAcc_ += n; spsT_ += dt; }
        if (spsT_ > 0.5) { sps_ = spsAcc_ / spsT_; spsAcc_ = 0; spsT_ = 0; }
        lossEma_ = cpuLoss_;
        gpuMs_ = 0;
    }

    void RunBench(Env& e)
    {
        if (!cpuOk_ || !c_.pool || !FetchTarget(e)) return;
        NeuralCpu::Engine eng;
        eng.Setup(*c_.pool, res_, tgtCpu_.data(), bands_, width_, depth_, seed_);
        eng.Step(*c_.pool, batch_, lr_, 1); eng.Step(*c_.pool, batch_, lr_, 2);
        const auto t0 = Clock::now();
        int n = 0;
        do { eng.Step(*c_.pool, batch_, lr_, (uint32_t)(10 + n)); ++n; } while (n < 3 || MsSince(t0) < 250.0);
        benchSps_ = n * 1000.0 / MsSince(t0);
        benchThreads_ = c_.pool->Threads();
    }

    // ----------------------------------------------------------------------------------- verify
    struct VerifyOut { bool ran = false, ok = false; double rel = 0; };

    // Largest gradient error of one 64-sample step against the CPU reference, relative to the largest gradient.
    // Negative when it could not run. mode 0 = FP32, 1 = FP16 weights and activations.
    double GradientError(Env& e, int m, int mode)
    {
        NetCfg c; c.model = m; c.width = 16; c.depth = 2; c.bands = 4; c.hashL = 4; c.log2T = 10; c.res = res_;
        Prec pr; pr.mode = mode; pr.qw = pr.qa = true; pr.qg = false;
        GpuNet n;
        if (!n.Create(xc_, c_.dev, c, 64, HalfFor(pr))) return -1;
        std::vector<float> P = MakeInit(c, n.lay, 4242);
        // random-looking non-zero weights everywhere in the hash table so its gradient path is exercised
        if (m == 1) { uint32_t s = 99; for (uint32_t i = n.lay.npMlp; i < n.lay.npTot; ++i) { s = Hash32(s + i); P[i] = ((s >> 8) * (1.0f / 16777216.0f) * 2 - 1) * 0.5f; } }
        if (mode) for (float& v : P) v = QuantCpu(v, mode);
        if (!xc_.Begin()) { n.Release(); return -1; }
        n.Upload(P, pr);
        GParams p = n.Base(pr, 64);
        p.seed = 777;
        n.Forward(e, p, 64);
        n.Backward(e, p, 64, false);
        xc_.End();
        std::vector<uint32_t> idx(64);
        std::vector<float> gp((size_t)n.lay.npMlp * kSplits);
        std::vector<int32_t> gh(std::max(1u, n.lay.npHash));
        bool okr = ReadBuffer(e, n.IDX, 64 * 4, idx.data()) && ReadBuffer(e, n.Gp, gp.size() * 4, gp.data());
        if (m == 1) okr = okr && ReadBuffer(e, n.GH, gh.size() * 4, gh.data());
        double rel = -1;
        if (okr) {
            std::vector<double> ref;
            RefGradient(c, n.lay, P, idx, tgtCpu_, ref);
            double maxRef = 1e-12, maxErr = 0;
            for (double r : ref) maxRef = std::max(maxRef, std::fabs(r));
            for (uint32_t k = 0; k < n.lay.npTot; ++k) {
                double g;
                if (k < n.lay.npMlp) { g = 0; for (int s = 0; s < kSplits; ++s) g += gp[(size_t)s * n.lay.npMlp + k]; }
                else g = (double)gh[k - n.lay.npMlp] / 131072.0;
                maxErr = std::max(maxErr, std::fabs(g - ref[k]));
            }
            rel = maxErr / maxRef;
        }
        n.Release();
        return rel;
    }

    void RunVerify(Env& e)
    {
        verifyPending_ = false;
        if (!FetchTarget(e)) return;
        for (int m = 0; m < 2; ++m) {
            const double rel = GradientError(e, m, 0);
            verify_[m] = VerifyOut{};
            if (rel >= 0) { verify_[m].ran = true; verify_[m].rel = rel; verify_[m].ok = rel < 4e-3; }
        }
        // Measurement log only: the same check with FP16 weights and activations (native on D3D12, emulated on D3D11).
        char path[MAX_PATH] = {};
        if (GetEnvironmentVariableA("SIMD_GPU_LOG", path, MAX_PATH)) {
            const double h0 = GradientError(e, 0, 1), h1 = GradientError(e, 1, 1);
            FILE* f = nullptr;
            if (!fopen_s(&f, path, "a") && f) {
                std::fprintf(f, "gradients,%s,fp32=%.2e/%.2e,fp16=%.2e/%.2e,native16=%d\n", Demos::ApiName(xc_.G()),
                             verify_[0].rel, verify_[1].rel, h0, h1, (int)HalfFor(Prec{ 1 }));
                std::fclose(f);
            }
        }
    }

    // ------------------------------------------------------------------------------------ compose
    struct PanelInfo { float x0, y0, x1, y1; int src; std::string label; ImU32 col; };

    void PushHist()
    {
        histA_.push_back(psnr_[0]);
        if (histA_.size() > 300) histA_.erase(histA_.begin());
        if (RaceOn()) { histB_.push_back(psnr_[1]); if (histB_.size() > 300) histB_.erase(histB_.begin()); }
    }

    std::string NetLabel(int net) const
    {
        char b[96];
        if (engine_ == 1) { std::snprintf(b, sizeof b, "CPU AVX2 FP32  %.1f dB", psnr_[0]); return b; }
        const Prec p = PrecFor(net);
        std::snprintf(b, sizeof b, "%s %s  %.1f dB", model_ == 0 ? "Fourier" : "Hash", kPrecName[p.mode], psnr_[net]);
        return b;
    }

    void UpdateSplit(const Demos::FrameArgs& a)
    {
        if (view_ == kSplit && a.input.hover && a.input.down[0] && !panels_.empty()) {
            const PanelInfo& p = panels_[0];
            splitX_ = std::clamp((a.input.u * winW_ - p.x0) / std::max(1.0f, p.x1 - p.x0), 0.02f, 0.98f);
        }
    }

    void Compose(const Demos::FrameArgs& a)
    {
        // which panels
        std::vector<std::pair<int, std::string>> list;
        const bool race = RaceOn() && netB_.ok;
        const std::string la = NetLabel(0), lb = race ? NetLabel(1) : "";
        if (view_ == kRecon) { list.push_back({ 0, la }); if (race) list.push_back({ 1, lb }); }
        else if (view_ == kSide || (view_ == kSplit && race)) { list.push_back({ 0, la }); if (race) list.push_back({ 1, lb }); list.push_back({ 2, "Target" }); }
        else if (view_ == kSplit) list.push_back({ 5, "Target | " + la });
        else { list.push_back({ 0, la }); if (race) list.push_back({ 1, lb }); list.push_back({ 3, "Error  " + std::string(race ? "A" : "") }); if (race) list.push_back({ 4, "Error  B" }); }
        const int n = (int)list.size();
        const float left = std::min(winW_ * 0.45f, std::max(18.0f, a.safe.x0)), right = 0.0f, top = 18.0f, bot = std::max(18.0f, winH_ - a.safe.y1);
        const float availW = std::max(64.0f, winW_ - left - right - 36.0f), availH = std::max(64.0f, winH_ - top - bot - 18.0f);
        const float gap = 22.0f;
        float bestS = 0; int bestRows = 1, bestCols = n;
        for (int rows = 1; rows <= 2; ++rows) {
            const int cols = (n + rows - 1) / rows;
            if (rows == 2 && n < 3) continue;
            const float s = std::min((availW - gap * (cols - 1)) / cols, (availH - gap * (rows - 1)) / rows);
            if (s > bestS) { bestS = s; bestRows = rows; bestCols = cols; }
        }
        bestS = std::floor(std::max(48.0f, bestS));
        const float totW = bestCols * bestS + (bestCols - 1) * gap, totH = bestRows * bestS + (bestRows - 1) * gap;
        const float ox = left + 18.0f + (availW - totW) * 0.5f, oy = top + (availH - totH) * 0.5f + 9.0f;
        panels_.clear();
        CompP cp = {};
        cp.win[0] = (float)winW_; cp.win[1] = (float)winH_;
        cp.exposure = exposure_; cp.errScale = errGain_; cp.pointF = point_ ? 1 : 0; cp.splitX = splitX_; cp.time = (float)a.time;
        cp.npanel = (uint32_t)n; cp.glow[0] = 0.28f;
        for (int i = 0; i < n; ++i) {
            const int r = i / bestCols, c = i % bestCols;
            PanelInfo p;
            p.x0 = std::floor(ox + c * (bestS + gap)); p.y0 = std::floor(oy + r * (bestS + gap)); p.x1 = p.x0 + bestS; p.y1 = p.y0 + bestS;
            p.src = list[i].first; p.label = list[i].second;
            p.col = (p.src == 1 || p.src == 4) ? IM_COL32(255, 62, 157, 255) : (p.src == 2 ? IM_COL32(138, 125, 255, 255) : IM_COL32(62, 224, 255, 255));
            panels_.push_back(p);
            cp.rect[i * 4] = p.x0; cp.rect[i * 4 + 1] = p.y0; cp.rect[i * 4 + 2] = p.x1; cp.rect[i * 4 + 3] = p.y1;
            cp.src[i] = (uint32_t)p.src;
        }
        Demos::XRef tgt; tgt.srv = target_.srv; tgt.r = &tgt12_.b;
        Demos::XRef ra = tgt;
        if (engine_ == 1) { if (cpuImg_.srv) ra.srv = cpuImg_.srv; }
        else if (netA_.ok) ra = netA_.recon;
        const Demos::XRef rbv = netB_.ok ? Demos::XRef(netB_.recon) : ra;
        Demos::XRef pal; pal.srv = pal_.srv; pal.r = &pal12_.b;
        xc_.Run(k_.compose, { ra, rbv, tgt, pal }, { out_ }, &cp, sizeof cp, Div((UINT)winW_, 8), Div((UINT)winH_, 8), 1,
                { Demos::LinearClamp(c_.dev), Demos::PointClamp(c_.dev) }, 1);
        // weights picture (first layer) of net A
        if (engine_ == 0 && showW_ && netA_.ok) {
            GParams p = netA_.Base(PrecFor(0), 0);
            p.K = (uint32_t)netA_.lay.K[0]; p.N = (uint32_t)netA_.lay.N[0]; p.pOff = netA_.lay.off[0];
            p.vv[0] = 1.5f / std::sqrt(6.0f / (float)std::max<uint32_t>(1, netA_.lay.F0));
            Env e; e.dev = c_.dev; e.ctx = c_.ctx; e.x = &xc_; e.k = &k_;
            Run(e, netA_.half ? k_.wvis16 : k_.wvis, p, { netA_.Pq }, { wvis_ }, Div(128, 8), Div(40, 8));
        }
    }

    // -------------------------------------------------------------------------------------- UI
    static void Pill(ImDrawList* dl, ImVec2 p, const char* text, ImU32 col)
    {
        const ImVec2 ts = ImGui::CalcTextSize(text);
        const float padX = 9, padY = 4;
        dl->AddRectFilled(p, ImVec2(p.x + ts.x + padX * 2, p.y + ts.y + padY * 2), IM_COL32(11, 13, 26, 190), 999.0f);
        dl->AddRect(p, ImVec2(p.x + ts.x + padX * 2, p.y + ts.y + padY * 2), (col & 0x00FFFFFF) | 0x80000000, 999.0f);
        dl->AddText(ImVec2(p.x + padX, p.y + padY), IM_COL32(233, 236, 255, 255), text);
    }

    void Ui(Demos::Pane pane) override
    {
        const float em = Glass::Em();
        if (race_ != raceApplied_) { raceApplied_ = race_; needNet_ = true; }
        // Commit a released Resolution slider whichever tab is showing.
        if (resPending_ == 0) resPending_ = res_;
        if (resPending_ != res_ && !ImGui::IsMouseDown(0)) { res_ = resPending_; userPix_.clear(); needTarget_ = true; }
        if (pane != Glass::kQuick) {
            if (scrollY_ >= 0 && scrollFrames_-- > 0) ImGui::SetScrollY(scrollY_);
        }
        if (pane == Glass::kQuick) {
            {
                static const char* names[] = { "Mandel", "Poster", "Scene", "Image" };
                int t = target_i_;
                if (Glass::Segmented("target", &t, names, 4, 0, "The picture the network must learn. Mandelbrot: dense fractal detail. Poster: sharp neon text and bars. Scene: smooth gradients. Image: your own file.")) {
                    if (t == 3) {
                        if (userPath_[0]) { target_i_ = 3; userPix_.clear(); needTarget_ = true; }
                        else userMsg_ = "Paste an image path below, then press Load.";
                    } else { target_i_ = t; needTarget_ = true; }
                }
            }
            {
                static const char* mn[] = { "Fourier MLP", "Hash grid" };
                int m = model_;
                if (Glass::Segmented("model", &m, mn, 2, 0, "Fourier MLP: a plain network fed sin/cos position features; smooth, slow to reach fine detail. Hash grid: Instant-NGP style multi-resolution tables of learned features plus a tiny MLP; far sharper and faster.")) {
                    model_ = m; lr_ = m == 1 ? 0.01f : 0.004f; needNet_ = true;
                }
            }
            Glass::ToggleRow("Training", &training_, true, "run");
            Glass::Tip("Run or freeze the optimiser. Frozen, you can still change the view and precision to inspect the current network.");
            {
                static const char* pn[] = { "FP32", "FP16", "BF16", "FP8" };
                Glass::Segmented("prec", &precSel_[0], pn, 4, 0, "Number format the network is rounded to. FP16: 10-bit mantissa. BF16: 7-bit mantissa, FP32 range. FP8 E4M3: 3-bit mantissa, max 448. FP32 is the reference.");
            }
            {
                static const char* vn[] = { "Network", "Side", "Wipe", "Error" };
                Glass::Segmented("view", &view_, vn, 4, 0, "Network: just the reconstruction. Side: next to the target. Wipe: drag on the image to slide between target and network. Error: heat-map of the difference.");
            }
            if (RaceOn() && netB_.ok) {
                Demos::Readout("PSNR A | B", "%.2f | %.2f dB", psnr_[0], psnr_[1]);
            } else Demos::Readout("PSNR", "%.2f dB", psnr_[0]);
        } else if (pane == Glass::kMain) {
            if (Glass::Section("TARGET", true)) {
                ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - em * 3.6f);
                ImGui::InputTextWithHint("##path", "C:\\path\\to\\picture.png", userPath_, sizeof userPath_);
                Glass::Tip("Paste the path of a PNG, JPG, BMP or other image Windows can decode, then press Load. It is cropped to a square and resized to the training resolution.");
                ImGui::SameLine();
                if (Glass::Button("Load", false, ImGui::GetContentRegionAvail().x)) { userPix_.clear(); target_i_ = 3; needTarget_ = true; }
                Glass::Tip("Load the image from the path on the left and train on it.");
                if (!userMsg_.empty()) Glass::Secondary("%s", userMsg_.c_str());
                int r = resPending_;
                if (Glass::SliderInt("Resolution", &r, 128, 512, "%d px")) resPending_ = std::clamp((r + 32) / 64 * 64, 128, 512);
                Glass::Tip("Image size the network is trained on, in pixels per side (snaps to multiples of 64). More pixels means more detail to learn and a longer evaluation each frame.");
            }
            if (Glass::Section("MODEL", true)) {
                int w = width_;
                if (Glass::SliderInt("Width", &w, 16, 128, "%d")) { width_ = std::clamp((w + 4) / 8 * 8, 16, 128); needNet_ = true; }
                Glass::Tip("Neurons per hidden layer. Wider networks fit more detail per step but cost quadratically more compute.");
                if (Glass::SliderInt("Hidden layers", &depth_, 1, 4, "%d")) needNet_ = true;
                Glass::Tip("Number of hidden layers (the output layer is extra). Deeper networks can model more complex pictures.");
                const NetCfg c = Cfg(); const Layout l = MakeLayout(c);
                Demos::Readout("Parameters", "%.1fk (%.1fk MLP)", l.npTot / 1000.0, l.npMlp / 1000.0);
                if (Glass::More(model_ == 0 ? 1 : 2)) {
                    if (model_ == 0) {
                        if (Glass::SliderInt("Fourier bands", &bands_, 3, 7, "%d")) needNet_ = true;
                        Glass::Tip("How many octaves of sin/cos position features the network sees. More bands let it represent finer detail.");
                    } else {
                        if (Glass::SliderInt("Grid levels", &hashL_, 4, 16, "%d")) needNet_ = true;
                        Glass::Tip("Resolution levels in the hash grid, from a coarse 16x16 mesh up to the image resolution.");
                        if (Glass::SliderInt("Table size", &log2T_, 12, 18, "2^%d")) needNet_ = true;
                        Glass::Tip("Entries per level (as a power of two). Small tables force hash collisions that blur fine detail; big tables use more memory.");
                    }
                }
            }
            if (Glass::Section("TRAINING", true)) {
                int lb = (int)std::lround(std::log2((double)batch_));
                if (Glass::SliderInt("Batch size", &lb, 8, 14, "2^%d")) batch_ = std::clamp(1 << lb, 256, (int)kBcap);
                Demos::Readout("Pixels per step", "%d", batch_);
                Glass::Tip("Random pixels per optimiser step (256 to 16384). Bigger batches give smoother gradients; smaller ones give more steps per second.");
                Glass::SliderFloat("Learning rate", &lr_, 1e-4f, 3e-2f, "%.4f", true);
                Glass::Tip("Adam step size. Too low learns slowly; too high is noisy. Hash grids like about 0.01, Fourier MLPs about 0.004. FP8 often needs more.");
                if (Glass::More(4)) {
                    static const char* sn[] = { "Constant", "Cosine", "Decay" };
                    Glass::Segmented("sched", &sched_, sn, 3, 0, "Learning-rate schedule after a short warm-up: constant, cosine anneal to 3%, or exponential decay to 3%.");
                    if (sched_ > 0) { Glass::SliderFloat("Decay over", &decayK_, 0.5f, 60.0f, "%.1fk steps"); Glass::Tip("Number of steps (thousands) over which the schedule reaches its minimum."); }
                    Glass::ToggleRow("Auto speed", &autoSpf_, engine_ == 0, "adapt");
                    Glass::Tip("Pick the number of optimiser steps per frame automatically to keep the interface smooth (about 9 ms of GPU work).");
                    if (!autoSpf_) { Glass::SliderInt("Steps per frame", &stepsPF_, 1, 256, "%d", true); Glass::Tip("Optimiser steps run each frame. More steps learn faster but cost frame time."); }
                }
            }
            if (Glass::Section("PROGRESS", true)) {
                Demos::Readout("Step", "%lld", (long long)step_);
                if (RaceOn() && netB_.ok) {
                    Demos::Readout("PSNR A", "%.2f dB", psnr_[0]);
                    Demos::Readout("PSNR B", "%.2f dB", psnr_[1]);
                } else Demos::Readout("PSNR", "%.2f dB", psnr_[0]);
                Demos::Readout("Loss", "%.2e", lossEma_);
                DrawSpark(em);
            }
        } else if (pane == Glass::kLook) {
            if (Glass::Section("VIEW", true)) {
                Glass::SliderFloat("Exposure", &exposure_, -2.0f, 2.0f, "%+.1f EV");
                Glass::Tip("Brightness of the reconstruction and target, in stops. Useful for judging detail in the shadows.");
                if (Glass::More(view_ == kError ? 4 : 2)) {
                    if (view_ == kError) { Glass::SliderFloat("Error gain", &errGain_, 1.0f, 30.0f, "%.0fx", true); Glass::Tip("Amplifies the per-pixel error before colouring it, to reveal small mistakes."); }
                    if (view_ == kError) { if (Demos::PalettePicker("pal", &palette_, &reversed_, "Colours of the error heat-map.")) palDirty_ = true; }
                    Glass::ToggleRow("Pixel sampling", &point_, true, "sharp");
                    Glass::Tip("Show individual pixels instead of smooth interpolation.");
                    if (engine_ == 0) {
                        Glass::ToggleRow("First-layer weights", &showW_, true, "picture");
                        Glass::Tip("Shows the first layer weights as a picture: one column per neuron, one row per input feature, cyan positive and pink negative.");
                        if (showW_ && wvis_.Srv()) {
                            const float w = ImGui::GetContentRegionAvail().x;
                            const NetCfg c = Cfg();
                            const float cw = (float)(c.width) / 128.0f, rh = (float)MakeLayout(c).F0 / 40.0f;
                            ImGui::Image((ImTextureID)(intptr_t)wvis_.Srv(), ImVec2(w, std::max(8.0f, w * (float)MakeLayout(c).F0 / (float)c.width)), ImVec2(0, 0), ImVec2(std::min(1.0f, cw), std::min(1.0f, rh)));
                        }
                    }
                }
            }
        } else if (pane == Glass::kEngine) {
            if (Glass::Section("PRECISION", true)) {
                if (precSel_[0] > 0) {
                    Glass::ToggleRow("Weights", &qw_, true, "round");
                    Glass::Tip("Round the stored weights to the chosen format after every update. Tiny updates then round away and learning stalls (unless FP32 masters are kept).");
                    Glass::ToggleRow("Activations", &qa_, true, "round");
                    Glass::Tip("Round every layer output (the forward pass) to the chosen format.");
                    Glass::ToggleRow("Gradients", &qg_, true, "round");
                    Glass::Tip("Round the back-propagated gradients. FP8 gradients underflow to zero unless you add loss scaling.");
                    Glass::ToggleRow("FP32 master weights", &master_, qw_, "mixed");
                    Glass::Tip("Keep a full-precision copy of the weights and round only the copy used for compute. This is how real mixed-precision training avoids stalling.");
                    if (qg_) { Glass::SliderFloat("Loss scale", &lossScaleLog2_, 0.0f, 14.0f, "2^%.0f"); Glass::Tip("Multiplies the loss gradient before rounding and divides it out in the optimiser, lifting small gradients above the FP8/FP16 underflow limit."); }
                }
                Glass::ToggleRow("Race mode", &race_, engine_ == 0, "A vs B");
                Glass::Tip("Train two identical networks side by side from the same initialisation and the same random pixels, at two different precisions, each with its own PSNR.");
                if (race_ && engine_ == 0) {
                    static const char* rn[] = { "FP32", "FP16", "BF16", "FP8" };
                    Glass::Secondary("Network B precision");
                    if (Glass::Segmented("precb", &precSel_[1], rn, 4, 0, "Precision of the second (pink) network in the race. Network A uses the setting above.")) {}
                    if (precSel_[0] == 0) Glass::Secondary("Network A: FP32 reference");
                }
            }
            if (Glass::Section("ENGINE", true)) {
                if (engine_ == 0) Demos::ApiSelector(c_.gpu12, xc_.G(), &api_);
                static const char* en[] = { "GPU", "CPU AVX2" };
                int e = engine_;
                if (Glass::Segmented("engine", &e, en, 2, 0, "Where the network trains. GPU: compute shaders on Direct3D 11 or 12. CPU AVX2: the same Fourier MLP in FP32, multithreaded with 8-wide FMA on the app's thread pool.")) {
                    if (e == 1 && !cpuOk_) userMsg_ = "This CPU has no AVX2+FMA.";
                    else { engine_ = e; needNet_ = true; }
                }
                if (engine_ == 1 && model_ == 1) Glass::Secondary("CPU engine trains the Fourier MLP only.");
                if (!cpuOk_) Glass::Secondary("No AVX2+FMA on this CPU.");
                else if (Glass::Button("Benchmark CPU", false, ImGui::GetContentRegionAvail().x)) benchReq_ = true;
                Glass::Tip("Time the multithreaded AVX2 trainer on the current settings for a quarter of a second (the app pauses for that moment) and compare it with the GPU.");
                if (benchSps_ > 0) Demos::Readout("CPU", "%.0f steps/s (%d thr)", benchSps_, benchThreads_);
                const double gs = engine_ == 0 ? sps_ : 0;
                if (benchSps_ > 0 && gs > 0) Demos::Readout("GPU speedup", "%.1fx", gs / benchSps_);
                if (verify_[0].ran || verify_[1].ran) {
                    const bool ok0 = verify_[0].ok, ok1 = verify_[1].ok;
                    char b[128];
                    std::snprintf(b, sizeof b, "Gradients %s  (%.0e, %.0e)", ok0 && ok1 ? "verified" : "MISMATCH", verify_[0].rel, verify_[1].rel);
                    Glass::Capsule(b, ok0 && ok1 ? Glass::kGreen : Glass::kOrange);
                    Glass::Tip("At startup one training step's gradients from the GPU kernels were compared with a scalar double-precision CPU back-propagation of a small network, for both the Fourier and the hash-grid models.");
                }
            }
        }
    }

// Labels on the picture: drawn every frame, on the background so sheets stay above them.
void Overlay(const Demos::Rect&) override
{
    ImDrawList* bg = ImGui::GetBackgroundDrawList();
    for (const PanelInfo& p : panels_) Pill(bg, ImVec2(p.x0 + 10, p.y0 + 10), p.label.c_str(), p.col);
}

    void DrawSpark(float em)
    {
        const ImVec2 size(ImGui::GetContentRegionAvail().x, em * 4.2f);
        const ImVec2 p0 = ImGui::GetCursorScreenPos();
        ImGui::Dummy(size);
        ImDrawList* dl = ImGui::GetWindowDrawList();
        dl->AddRectFilled(p0, ImVec2(p0.x + size.x, p0.y + size.y), IM_COL32(11, 13, 26, 150), 8.0f);
        dl->AddRect(p0, ImVec2(p0.x + size.x, p0.y + size.y), IM_COL32(255, 255, 255, 30), 8.0f);
        float lo = 1e9f, hi = -1e9f;
        for (float v : histA_) { lo = std::min(lo, v); hi = std::max(hi, v); }
        for (float v : histB_) { lo = std::min(lo, v); hi = std::max(hi, v); }
        if (lo > hi) { Glass::Tip("PSNR over time (higher is better): every 6 dB halves the error."); return; }
        lo = std::floor(std::min(lo, hi - 6.0f)); hi = std::ceil(hi + 1.0f);
        auto draw = [&](const std::vector<float>& h, ImU32 col) {
            if (h.size() < 2) return;
            const float span = (float)std::max<size_t>(h.size() - 1, 60);
            std::vector<ImVec2> pts;
            for (size_t i = 0; i < h.size(); ++i)
                pts.push_back(ImVec2(p0.x + 6 + (float)i / span * (size.x - 12), p0.y + size.y - 6 - (h[i] - lo) / (hi - lo) * (size.y - 12)));
            dl->AddPolyline(pts.data(), (int)pts.size(), col, 0, 2.0f);
        };
        draw(histA_, IM_COL32(62, 224, 255, 255));
        draw(histB_, IM_COL32(255, 62, 157, 255));
        char b[32];
        std::snprintf(b, sizeof b, "%.0f dB", hi); dl->AddText(ImVec2(p0.x + size.x - ImGui::CalcTextSize(b).x - 8, p0.y + 3), IM_COL32(154, 163, 199, 255), b);
        std::snprintf(b, sizeof b, "%.0f dB", lo); dl->AddText(ImVec2(p0.x + size.x - ImGui::CalcTextSize(b).x - 8, p0.y + size.y - ImGui::GetFontSize() - 3), IM_COL32(154, 163, 199, 255), b);
        Glass::Tip("PSNR over time (higher is better): every 6 dB halves the error. Cyan is network A, pink is network B in a race.");
    }

    // ---------------------------------------------------------------------------------- settings
    void Settings(Demos::SettingsIO& io) override
    {
        io.Int("api", api_); io.Int("target", target_i_); io.Int("res", res_); io.Int("model", model_); io.Int("width", width_); io.Int("depth", depth_);
        io.Int("bands", bands_); io.Int("hashl", hashL_); io.Int("log2t", log2T_); io.Int("batch", batch_);
        io.Float("lr", lr_); io.Int("sched", sched_); io.Float("decayk", decayK_); io.Bool("auto", autoSpf_); io.Int("spf", stepsPF_);
        io.Int("prec", precSel_[0]); io.Int("precb", precSel_[1]); io.Bool("qw", qw_); io.Bool("qa", qa_); io.Bool("qg", qg_);
        io.Bool("master", master_); io.Float("lossscale", lossScaleLog2_); io.Bool("race", race_); io.Int("engine", engine_);
        io.Int("view", view_); io.Float("exposure", exposure_); io.Float("errgain", errGain_); io.Bool("point", point_); io.Bool("showw", showW_);
        io.Int("palette", palette_); io.Bool("reversed", reversed_); io.Bool("training", training_);
        if (io.Loading()) {
            api_ = std::clamp(api_, 0, 1);
            target_i_ = std::clamp(target_i_, 0, 2);   // a user image cannot be restored without its path
            res_ = std::clamp((res_ + 32) / 64 * 64, 128, 512); resPending_ = res_;
            model_ = std::clamp(model_, 0, 1); width_ = std::clamp((width_ + 4) / 8 * 8, 16, 128); depth_ = std::clamp(depth_, 1, 4);
            bands_ = std::clamp(bands_, 3, 7); hashL_ = std::clamp(hashL_, 4, 16); log2T_ = std::clamp(log2T_, 12, 18);
            batch_ = std::clamp(batch_, 256, (int)kBcap); lr_ = std::clamp(lr_, 1e-4f, 3e-2f); sched_ = std::clamp(sched_, 0, 2);
            decayK_ = std::clamp(decayK_, 0.5f, 60.0f); stepsPF_ = std::clamp(stepsPF_, 1, 256);
            precSel_[0] = std::clamp(precSel_[0], 0, 3); precSel_[1] = std::clamp(precSel_[1], 0, 3);
            lossScaleLog2_ = std::clamp(lossScaleLog2_, 0.0f, 14.0f); engine_ = std::clamp(engine_, 0, 1);
            view_ = std::clamp(view_, 0, 3); exposure_ = std::clamp(exposure_, -2.0f, 2.0f); errGain_ = std::clamp(errGain_, 1.0f, 30.0f);
            palette_ = std::clamp(palette_, 0, Demos::kPaletteCount - 1); palDirty_ = true;
            raceApplied_ = race_; needNet_ = true; needTarget_ = true;
            if (engine_ == 1 && !cpuOk_) engine_ = 0;
        }
    }

    void GetStats(Demos::Stats& s) const override
    {
        char b[48];
        const double sps = sps_;
        std::snprintf(b, sizeof b, "%.0f", sps); s.cards[0] = { "STEPS/S", b, "", "Optimiser steps per second." };
        std::snprintf(b, sizeof b, "%.1f", psnr_[0]); s.cards[1] = { "PSNR", b, "dB", "Peak signal to noise ratio of the reconstruction against the target (network A)." };
        const Layout l = MakeLayout(Cfg());
        double macs = 0;
        for (int i = 0; i < l.nl; ++i) macs += (double)(l.K[i] + 1) * l.N[i];
        const double gflops = sps * 6.0 * macs * batch_ * (RaceOn() ? 2 : 1) / 1e9;
        if (engine_ == 0) { std::snprintf(b, sizeof b, "%.2f", gpuMs_); s.cards[2] = { "GPU TIME", b, "ms", "GPU time per frame for training steps plus the evaluation." }; }
        else { std::snprintf(b, sizeof b, "%.1f", cpuStepMs_); s.cards[2] = { "CPU STEP", b, "ms", "CPU time per optimiser step." }; }
        if (gflops >= 1000) std::snprintf(b, sizeof b, "%.2f", gflops / 1000.0); else std::snprintf(b, sizeof b, "%.0f", gflops);
        s.cards[3] = { "COMPUTE", b, gflops >= 1000 ? "TFLOP/s" : "GFLOP/s", "Estimated training throughput: 6 FLOPs per multiply-accumulate (forward plus backward) per sample." };
        s.history = (float)psnr_[0];
        char c[128];
        std::snprintf(c, sizeof c, "%s  -  %s  -  %.1f dB", model_ == 0 ? "Fourier MLP" : "Hash grid", engine_ == 1 ? "CPU AVX2" : kPrecName[precSel_[0]], psnr_[0]);
        s.capsule = c;
        s.subtitle = std::string("Neural Paint  \xC2\xB7  ") + (engine_ == 1 ? std::string("AVX2 + FMA") : std::string(Demos::ApiName(xc_.G())) + (netA_.half ? ", native FP16" : " compute")) + "  \xC2\xB7  " + std::to_string(res_) + " px";
    }

    void Reset() override { ++seed_; runSeed_ = Hash32(runSeed_ + 1); needNet_ = true; }

    void Arg(const std::string& kv) override
    {
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) return;
        const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
        auto is = [&](const char* s) { return IEq(k, s); };
        if (is("api")) { api_ = v == "12" || IEq(v, "d3d12") ? 1 : 0; return; }
        if (is("target")) {
            if (IEq(v, "mandel") || IEq(v, "mandelbrot")) target_i_ = 0; else if (IEq(v, "poster")) target_i_ = 1;
            else if (IEq(v, "scene")) target_i_ = 2; else if (IEq(v, "user") || IEq(v, "image")) target_i_ = 3;
            needTarget_ = true;
        } else if (is("image")) { std::snprintf(userPath_, sizeof userPath_, "%s", v.c_str()); target_i_ = 3; needTarget_ = true; }
        else if (is("model")) { model_ = IEq(v, "hash") ? 1 : 0; lr_ = model_ ? 0.01f : 0.004f; needNet_ = true; }
        else if (is("width")) { width_ = std::clamp((std::atoi(v.c_str()) + 4) / 8 * 8, 16, 128); needNet_ = true; }
        else if (is("depth")) { depth_ = std::clamp(std::atoi(v.c_str()), 1, 4); needNet_ = true; }
        else if (is("bands")) { bands_ = std::clamp(std::atoi(v.c_str()), 3, 7); needNet_ = true; }
        else if (is("levels")) { hashL_ = std::clamp(std::atoi(v.c_str()), 4, 16); needNet_ = true; }
        else if (is("tsize")) { log2T_ = std::clamp(std::atoi(v.c_str()), 12, 18); needNet_ = true; }
        else if (is("res")) { res_ = std::clamp((std::atoi(v.c_str()) + 32) / 64 * 64, 128, 512); resPending_ = res_; needTarget_ = true; }
        else if (is("batch")) batch_ = std::clamp(std::atoi(v.c_str()), 256, (int)kBcap);
        else if (is("lr")) lr_ = std::clamp((float)std::atof(v.c_str()), 1e-4f, 3e-2f);
        else if (is("precision")) {
            precSel_[0] = IEq(v, "fp16") ? 1 : IEq(v, "bf16") ? 2 : IEq(v, "fp8") ? 3 : 0;
        } else if (is("precisionb")) { precSel_[1] = IEq(v, "fp16") ? 1 : IEq(v, "bf16") ? 2 : IEq(v, "fp8") ? 3 : 0; }
        else if (is("race")) { race_ = std::atoi(v.c_str()) != 0; raceApplied_ = race_; needNet_ = true; }
        else if (is("steps")) { pretrain_ = std::max(0, std::atoi(v.c_str())); training_ = true; needNet_ = true; }
        else if (is("engine")) { engine_ = IEq(v, "cpu") ? 1 : 0; if (engine_ == 1 && !cpuOk_) engine_ = 0; needNet_ = true; }
        else if (is("view")) view_ = IEq(v, "side") ? kSide : IEq(v, "wipe") || IEq(v, "split") ? kSplit : IEq(v, "error") ? kError : kRecon;
        else if (is("exposure")) exposure_ = std::clamp((float)std::atof(v.c_str()), -2.0f, 2.0f);
        else if (is("master")) master_ = std::atoi(v.c_str()) != 0;
        else if (is("qg")) qg_ = std::atoi(v.c_str()) != 0;
        else if (is("qw")) qw_ = std::atoi(v.c_str()) != 0;
        else if (is("lossscale")) lossScaleLog2_ = std::clamp((float)std::atof(v.c_str()), 0.0f, 14.0f);
        else if (is("seed")) { seed_ = (uint32_t)std::atoi(v.c_str()); needNet_ = true; }
        else if (is("weights")) showW_ = std::atoi(v.c_str()) != 0;
        else if (is("palette")) { palette_ = std::clamp(std::atoi(v.c_str()), 0, Demos::kPaletteCount - 1); palDirty_ = true; }
        else if (is("sched")) sched_ = std::clamp(std::atoi(v.c_str()), 0, 2);
        else if (is("scroll")) { scrollY_ = (float)std::atof(v.c_str()); scrollFrames_ = 40; }
        else if (is("bench")) benchReq_ = std::atoi(v.c_str()) != 0;
    }

private:
    Demos::Context c_;
    Demos::XCompute xc_;
    std::vector<std::unique_ptr<Demos::XShaders>> shaders_;
    Kernels k_;
    Demos::GpuTimer timer_;
    Demos::GpuLog log_;
    int api_ = 1;   // D3D12 where it works
    bool redraw_ = true;
    Demos::Tex2D target_, userTex_, cpuImg_, pal_;   // D3D11: target picture, uploads, CPU engine image
    Demos::XTex tgt12_, pal12_;                      // D3D12 copies
    Demos::XOut out_, wvis_;
    GpuNet netA_, netB_;
    NeuralCpu::Engine cpuEng_;
    std::vector<float> tgtCpu_, initVec_;
    std::vector<uint8_t> cpuRgba_, userPix_;
    bool tgtCpuValid_ = false, cpuSetup_ = false, cpuOk_ = false;
    bool gpuFail_ = false; std::string fail_ = "GPU resource creation failed";
    bool needTarget_ = true, needNet_ = true, verifyPending_ = false, firstTarget_ = true, benchReq_ = false;
    VerifyOut verify_[2];
    std::vector<PanelInfo> panels_;
    int winW_ = 1280, winH_ = 720;

    // settings
    int target_i_ = 0, res_ = 256, model_ = 0, width_ = 64, depth_ = 2, bands_ = 6, hashL_ = 16, log2T_ = 16, batch_ = 4096;
    float lr_ = 0.004f; int sched_ = 0; float decayK_ = 10.0f; bool autoSpf_ = true; int stepsPF_ = 16;
    int precSel_[2] = { 0, 3 }; bool qw_ = true, qa_ = true, qg_ = false, master_ = false; float lossScaleLog2_ = 0; bool race_ = false;
    int engine_ = 0, view_ = kSide; float exposure_ = 0, errGain_ = 4; bool point_ = false, showW_ = false;
    int palette_ = 0; bool reversed_ = false, palDirty_ = true, training_ = true;
    // transient
    int resPending_ = 0; bool raceApplied_ = false;
    char userPath_[512] = {}; std::string userMsg_;
    uint32_t seed_ = 1, runSeed_ = 0x1234567u;
    int64_t step_ = 0, pretrain_ = -1;
    float splitX_ = 0.5f, scrollY_ = -1; int scrollFrames_ = 0;
    double autoVal_ = 8, sps_ = 0, spsAcc_ = 0, spsT_ = 0, gpuMs_ = 0, histT_ = 0;
    float psnr_[2] = {}, lossEma_ = 0, cpuLoss_ = 0, cpuPsnr_ = 0;
    std::vector<float> histA_, histB_;
    double cpuStepMs_ = 0, cpuSps_ = 0, cpuLast_ = -1, lastEvalMs_ = 0, benchSps_ = 0;
    int benchThreads_ = 0;
    Clock::time_point evalClock_ = Clock::now();
};

} // namespace

REGISTER_DEMO(6, "neural", NeuralDemo);
