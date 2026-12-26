// Shared CPU kernel interface and SIMD kernel template for Neural Physics Surrogate.
// Included by surrogate.cpp as well as the per-ISA translation units (scalar, AVX2, AVX-512),
// so this header intentionally includes NO STL headers (ODR safety across /arch flags).
#ifndef SURROGATE_H_DECLS
#define SURROGATE_H_DECLS
#include <stdint.h>

namespace SurrogateK {

constexpr int kInDim  = 16;
constexpr int kHidden = 48;
constexpr int kOutDim = 2;

constexpr int kW1Size      = kHidden * kInDim;   // 768
constexpr int kB1Size      = kHidden;            // 48
constexpr int kW2Size      = kOutDim * kHidden;  // 96
constexpr int kB2Size      = kOutDim;            // 2
constexpr int kTotalParams = kW1Size + kB1Size + kW2Size + kB2Size; // 914

constexpr int kOffW1 = 0;
constexpr int kOffB1 = kW1Size;
constexpr int kOffW2 = kOffB1 + kB1Size;
constexpr int kOffB2 = kOffW2 + kW2Size;

enum QuantMode {
    kQuantFp32 = 0,
    kQuantFp16 = 1,
    kQuantFp8  = 2,
    kQuantFp4  = 3
};

struct InferView {
    int w = 0;
    int h = 0;
    const float* uIn = nullptr;
    const float* vIn = nullptr;
    const float* mask = nullptr;
    const float* srcField = nullptr;
    const float* uRef = nullptr;     // optional ground-truth uPde for MSE computation
    const float* sinX = nullptr;     // length w
    const float* cosX = nullptr;     // length w
    const float* sinY = nullptr;     // length h
    const float* cosY = nullptr;     // length h
    const float* paramsQ = nullptr;  // kTotalParams quantized floats
    float* uOut = nullptr;
    float* vOut = nullptr;
    int quantMode = kQuantFp32;
    float actScale = 0.25f;
    bool quantActs = true;
    double* outSse = nullptr;        // accumulated SSE across rows [y0, y1)
    int* outCount = nullptr;         // accumulated fluid cell count across rows [y0, y1)
};

using InferRowsFn = void (*)(const InferView& v, int y0, int y1);

void InferRowsScalar(const InferView& v, int y0, int y1);
void InferRowsAvx2(const InferView& v, int y0, int y1);
void InferRowsAvx512(const InferView& v, int y0, int y1);

} // namespace SurrogateK

#endif // SURROGATE_H_DECLS

#ifdef SURROGATE_SIMD_KERNEL
// Included inside anonymous namespace after `struct T` is defined in each per-ISA TU.
// Vectorizes the 16 -> 48 (SiLU + optional quantization) -> 2 residual MLP forward pass
// across T::N horizontal grid cells simultaneously.

static void infer_rows(const SurrogateK::InferView& v, int y0, int y1)
{
    using F = typename T::F;
    const int W = v.w;
    const int H = v.h;
    if (y0 < 1) y0 = 1;
    if (y1 > H - 1) y1 = H - 1;
    const int xMax = W - 1;

    const float* w1   = v.paramsQ + SurrogateK::kOffW1;
    const float* b1   = v.paramsQ + SurrogateK::kOffB1;
    const float* w2_0 = v.paramsQ + SurrogateK::kOffW2;
    const float* w2_1 = v.paramsQ + SurrogateK::kOffW2 + SurrogateK::kHidden;
    const float* b2   = v.paramsQ + SurrogateK::kOffB2;

    const bool doQuant = (v.quantMode != SurrogateK::kQuantFp32) && v.quantActs;
    const int qMode = v.quantMode;
    const float actScale = v.actScale;
    const bool doErr = (v.uRef != nullptr && v.outSse != nullptr && v.outCount != nullptr);

    const F one  = T::set1(1.0f);
    const F cLo  = T::set1(-2.5f);
    const F cHi  = T::set1(2.5f);
    const F half = T::set1(0.5f);

    double sseAcc = 0.0;
    int cntAcc = 0;

    for (int y = y0; y < y1; ++y) {
        const int row = y * W;
        const float* uPrev = v.uIn + row - W;
        const float* uCurr = v.uIn + row;
        const float* uNext = v.uIn + row + W;
        const float* vCurr = v.vIn + row;
        const float* mCurr = v.mask + row;
        const float* sCurr = v.srcField + row;
        const float* refRow = doErr ? (v.uRef + row) : nullptr;
        float* uDst = v.uOut + row;
        float* vDst = v.vOut + row;

        const F syV = T::set1(v.sinY[y]);
        const F cyV = T::set1(v.cosY[y]);

        int x = 1;
        for (; x + T::N <= xMax; x += T::N) {
            F xFeat[16];
            xFeat[0]  = T::load(uPrev + x - 1);
            xFeat[1]  = T::load(uPrev + x);
            xFeat[2]  = T::load(uPrev + x + 1);
            xFeat[3]  = T::load(uCurr + x - 1);
            xFeat[4]  = T::load(uCurr + x);
            xFeat[5]  = T::load(uCurr + x + 1);
            xFeat[6]  = T::load(uNext + x - 1);
            xFeat[7]  = T::load(uNext + x);
            xFeat[8]  = T::load(uNext + x + 1);
            xFeat[9]  = T::load(vCurr + x);
            xFeat[10] = T::load(mCurr + x);
            xFeat[11] = T::load(v.sinX + x);
            xFeat[12] = T::load(v.cosX + x);
            xFeat[13] = syV;
            xFeat[14] = cyV;
            xFeat[15] = T::load(sCurr + x);

            const F uCenterOrig = xFeat[4];
            const F vCenterOrig = xFeat[9];
            const F mOrig = xFeat[10];
            if (doQuant) {
                for (int k = 0; k < SurrogateK::kInDim; ++k) {
                    xFeat[k] = T::quant(xFeat[k], qMode, actScale);
                }
            }

            F out0 = T::set1(b2[0]);
            F out1 = T::set1(b2[1]);

            for (int j = 0; j < SurrogateK::kHidden; ++j) {
                const float* wj = w1 + j * SurrogateK::kInDim;
                F z = T::set1(b1[j]);
                for (int k = 0; k < SurrogateK::kInDim; ++k) {
                    z = T::fmadd(T::set1(wj[k]), xFeat[k], z);
                }
                F a = T::silu(z);
                if (doQuant) a = T::quant(a, qMode, actScale);
                out0 = T::fmadd(T::set1(w2_0[j]), a, out0);
                out1 = T::fmadd(T::set1(w2_1[j]), a, out1);
            }

            const F keep = T::sub(one, mOrig);
            F uP = T::mul(T::add(uCenterOrig, out0), keep);
            F vP = T::mul(T::add(vCenterOrig, out1), keep);
            uP = T::clamp(uP, cLo, cHi);
            vP = T::clamp(vP, cLo, cHi);
            if (doQuant && qMode == SurrogateK::kQuantFp4) {
                uP = T::quant(uP, SurrogateK::kQuantFp4, 0.20f);
            }

            T::store(uDst + x, uP);
            T::store(vDst + x, vP);

            if (doErr) {
                const F refV = T::load(refRow + x);
                const F diff = T::mul(T::sub(uP, refV), keep);
                sseAcc += (double)T::hsum(T::mul(diff, diff));
                // Count active fluid cells (keep > 0.5)
                cntAcc += (int)(T::hsum(T::step_half(keep, half)) + 0.5f);
            }
        }

        // Scalar tail for remaining columns < T::N
        for (; x < xMax; ++x) {
            float xf[16];
            xf[0]  = uPrev[x - 1]; xf[1] = uPrev[x]; xf[2] = uPrev[x + 1];
            xf[3]  = uCurr[x - 1]; xf[4] = uCurr[x]; xf[5] = uCurr[x + 1];
            xf[6]  = uNext[x - 1]; xf[7] = uNext[x]; xf[8] = uNext[x + 1];
            xf[9]  = vCurr[x];
            xf[10] = mCurr[x];
            xf[11] = v.sinX[x];
            xf[12] = v.cosX[x];
            xf[13] = v.sinY[y];
            xf[14] = v.cosY[y];
            xf[15] = sCurr[x];

            const float uCenterOrig = xf[4];
            const float vCenterOrig = xf[9];
            const float mOrig = xf[10];
            if (doQuant) {
                for (int k = 0; k < SurrogateK::kInDim; ++k) {
                    xf[k] = T::quant_scalar(xf[k], qMode, actScale);
                }
            }

            float out0 = b2[0];
            float out1 = b2[1];
            for (int j = 0; j < SurrogateK::kHidden; ++j) {
                const float* wj = w1 + j * SurrogateK::kInDim;
                float z = b1[j];
                for (int k = 0; k < SurrogateK::kInDim; ++k) z += wj[k] * xf[k];
                float a = T::silu_scalar(z);
                if (doQuant) a = T::quant_scalar(a, qMode, actScale);
                out0 += w2_0[j] * a;
                out1 += w2_1[j] * a;
            }
            const float keep = 1.0f - mOrig;
            float uP = (uCenterOrig + out0) * keep;
            float vP = (vCenterOrig + out1) * keep;
            if (uP < -2.5f) uP = -2.5f; else if (uP > 2.5f) uP = 2.5f;
            if (vP < -2.5f) vP = -2.5f; else if (vP > 2.5f) vP = 2.5f;
            if (doQuant && qMode == SurrogateK::kQuantFp4) {
                uP = T::quant_scalar(uP, SurrogateK::kQuantFp4, 0.20f);
            }
            uDst[x] = uP;
            vDst[x] = vP;

            if (doErr && keep > 0.5f) {
                const float d = uP - refRow[x];
                sseAcc += (double)(d * d);
                ++cntAcc;
            }
        }
    }

    if (doErr) {
        *v.outSse = sseAcc;
        *v.outCount = cntAcc;
    }
}

#endif // SURROGATE_SIMD_KERNEL
