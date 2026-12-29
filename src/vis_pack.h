#pragma once
// Shared ABI for modular audio-reactive visualizer packs (Classic 10 + Modern 10).
// Each pack owns its D3D11 compute shaders and persistent GPU buffers via ComPtr.
#include <d3d11.h>
#include <cstdint>
#include <memory>

enum class VisCategory : int { Original = 0, Classic = 1, Modern = 2 };

struct VisPackFrame {
    float bass = 0, mid = 0, treble = 0, level = 0, beat = 0;
    float flux = 0;         // positive spectral flux (snare / hi-hat transients), 0..1
    float centroid = 0.5f;  // spectral centroid (0 = sub-bass, 1 = bright treble)
    float time = 0;         // elapsed seconds
    float dt = 0.016f;      // frame delta seconds
    float quality = 0.7f;   // 0..1
    float intensity = 0.7f; // 0..1
    int   frame = 0;        // monotonic frame counter
    bool  synthetic = true; // true when synthetic audio is driving the visualizer
    float spectrum[64] = {};
    float peakHold[64] = {};
    float waveL[256] = {};
    float waveR[256] = {};
};

struct VisPackSceneDesc {
    const char* name;
    const char* blurb;
    const char* metric;
    const char* glyph;      // 2-char badge glyph
    uint32_t    color;      // ImU32 ABGR tint (matches Glass::k* constants)
    VisCategory category;
};

class ClassicVisPack {
public:
    static constexpr int kCount = 10;
    static const VisPackSceneDesc& Desc(int idx);

    ClassicVisPack();
    ~ClassicVisPack();
    ClassicVisPack(const ClassicVisPack&) = delete;
    ClassicVisPack& operator=(const ClassicVisPack&) = delete;

    bool Init(ID3D11Device* dev, ID3D11DeviceContext* ctx);
    void Shutdown();
    // Renders scene idx (0..9) into dstUav (width x height, R8G8B8A8_UNORM).
    // prevSrv is the previous frame's R8G8B8A8_UNORM texture (may be null).
    // Returns estimated compute work counter for the HUD.
    double Render(int idx, const VisPackFrame& f, int width, int height,
                  ID3D11UnorderedAccessView* dstUav, ID3D11ShaderResourceView* prevSrv);
    bool Ok() const;
    const char* Error() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class ModernVisPack {
public:
    static constexpr int kCount = 10;
    static const VisPackSceneDesc& Desc(int idx);

    ModernVisPack();
    ~ModernVisPack();
    ModernVisPack(const ModernVisPack&) = delete;
    ModernVisPack& operator=(const ModernVisPack&) = delete;

    bool Init(ID3D11Device* dev, ID3D11DeviceContext* ctx);
    void Shutdown();
    double Render(int idx, const VisPackFrame& f, int width, int height,
                  ID3D11UnorderedAccessView* dstUav, ID3D11ShaderResourceView* prevSrv);
    bool Ok() const;
    const char* Error() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
