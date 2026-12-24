#pragma once
// Fractal mode settings and the colouring of iteration counts. Every tier hands back counts (optionally
// with a smooth fraction), so everything here works the same on CPU and GPU tiers.
#include <cstdint>
#include <string>
#include <vector>

#include "kernels/kernels.h"

struct FractalLook {
    int palette = 0;              // 0 = Classic (the original cosine), then the demo palettes
    float offset = 0.0f;          // palette position shift, in palette periods
    float density = 1.0f;         // palette repeats relative to the default (one per 40 iterations)
    bool reverse = false;
    bool cycle = false;
    float cycleSpeed = 0.15f;     // palette periods per second
    bool histogram = false;       // histogram equalisation: colour by rank instead of iteration count
    float interior[3] = { 0.0f, 0.0f, 0.0f };
    bool supersample = false;     // 2x2 samples per pixel
    bool smooth = false;          // continuous colouring (needs a tier that outputs it)
};

struct FractalSettings {
    int formula = kMandelbrot;
    double jx = -0.8, jy = 0.156;  // Julia constant
    FractalLook look;
};

constexpr int kFractalPalettes = 11;
const char* FractalPaletteName(int i);
// Colour of palette `i` at position u (period 1). Non-cyclic gradients are mirrored so there is no seam.
uint32_t FractalPaletteRgba(int i, float u, bool reverse);

// Colour tables for one job, built on the main thread and read by the workers.
class FractalColorizer {
public:
    // `phase` = offset plus the cycling position.
    void Build(const FractalLook& look, float phase, int maxIter);
    // histogram[n] = pixels that escaped after n iterations (size maxIter + 1); only for look.histogram.
    void Equalise(const std::vector<uint64_t>& histogram);
    // `packed` = iteration count in the low 16 bits, smooth fraction (0..65535) in the high 16.
    uint32_t Color(uint32_t packed) const
    {
        uint32_t n = packed & 0xFFFFu;
        if (n >= (uint32_t)maxIter_) return lut_[(size_t)maxIter_];
        if (!smooth_) return lut_[n];
        const float f = (packed >> 16) * (1.0f / 65535.0f);
        const float u = look_.histogram ? pos_[n] + (pos_[n + 1] - pos_[n]) * f
                                        : (n + f) * perIter_;
        return fine_[(uint32_t)(int)((u * dir_ + phase_) * kFine + kBias) & (kFine - 1)];
    }
    // One entry per iteration count (maxIter + 1); the D3D11 shader reads this directly.
    const uint32_t* Lut() const { return lut_.data(); }

private:
    static constexpr int kFine = 4096;
    static constexpr float kBias = 64.0f * kFine;   // keeps the index positive when reversed
    FractalLook look_;
    float phase_ = 0, perIter_ = 0.025f, dir_ = 1;
    int maxIter_ = 1;
    bool smooth_ = false;
    std::vector<uint32_t> lut_, fine_;
    std::vector<float> pos_;
};
