#include "fractal_state.h"

#include <algorithm>
#include <cmath>

#include "demos/demo_ui.h"

static_assert(kFractalPalettes == Demos::kPaletteCount + 1, "Classic plus the demo palettes");

const char* FractalPaletteName(int i)
{
    return i <= 0 ? "Classic" : Demos::PaletteName(i - 1);
}

uint32_t FractalPaletteRgba(int i, float u, bool reverse)
{
    if (i <= 0) {   // the original cosine palette; already cyclic. u = iteration * 0.025 by default.
        const float t = reverse ? -u : u;
        auto ch = [&](float ph) { return (uint32_t)std::lround(255.0f * (0.5f + 0.5f * std::cos(6.2831853f * (t + ph)))); };
        return ch(0.0f) | (ch(0.15f) << 8) | (ch(0.30f) << 16) | 0xFF000000u;
    }
    float t = 1.0f - std::fabs(2.0f * (u - std::floor(u)) - 1.0f);   // there and back: no seam
    if (reverse) t = 1.0f - t;
    float c[3];
    Demos::PaletteColor(i - 1, t, c);
    const auto u8 = [](float v) { return (uint32_t)std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f); };
    return u8(c[0]) | (u8(c[1]) << 8) | (u8(c[2]) << 16) | 0xFF000000u;
}

void FractalColorizer::Build(const FractalLook& look, float phase, int maxIter)
{
    look_ = look;
    maxIter_ = maxIter;
    smooth_ = look.smooth;
    phase_ = phase;
    perIter_ = 0.025f * look.density;
    // Classic reverses by running backwards; the mirrored gradients by flipping their ends (in the table).
    dir_ = (look.reverse && look.palette == 0) ? -1.0f : 1.0f;

    const auto u8 = [](float v) { return (uint32_t)std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f); };
    const uint32_t inside = u8(look.interior[0]) | (u8(look.interior[1]) << 8) | (u8(look.interior[2]) << 16) | 0xFF000000u;

    lut_.resize((size_t)maxIter + 1);
    if (!look.histogram && !smooth_)
        for (int i = 0; i < maxIter; ++i) lut_[i] = FractalPaletteRgba(look.palette, i * 0.025f * look.density + phase, look.reverse);
    lut_[maxIter] = inside;

    if (smooth_) {
        fine_.resize(kFine);
        const bool flip = look.reverse && look.palette != 0;
        for (int i = 0; i < kFine; ++i) fine_[i] = FractalPaletteRgba(look.palette, (i + 0.5f) / kFine, flip);
    }
}

void FractalColorizer::Equalise(const std::vector<uint64_t>& histogram)
{
    uint64_t total = 0;
    for (int i = 0; i < maxIter_; ++i) total += histogram[i];
    // pos_[n] = share of escaped pixels below n, stretched by density. A mirrored gradient runs
    // dark-to-light over half a period, so density 1 uses each colour once.
    const float span = look_.density * (look_.palette == 0 ? 1.0f : 0.5f);
    const double inv = total ? 1.0 / (double)total : 0.0;
    pos_.resize((size_t)maxIter_ + 1);
    uint64_t below = 0;
    for (int i = 0; i < maxIter_; ++i) {
        pos_[i] = (float)(below * inv) * span;
        below += histogram[i];
    }
    pos_[maxIter_] = span;
    if (!smooth_)
        for (int i = 0; i < maxIter_; ++i)
            lut_[i] = FractalPaletteRgba(look_.palette, pos_[i] + phase_, look_.reverse);
}
