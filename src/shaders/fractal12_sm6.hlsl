// Shader Model 6.6 Mandelbrot compute shaders (FP32 and native FP64) with
// wave-active early exit: once every lane in a wave has escaped, the entire
// wave exits the loop together without waiting for maxIter.
// Compiled at build time by dxc.exe -T cs_6_6 -O3 into shadergen/.

cbuffer P : register(b0) {
    uint2 cxBits; uint2 cyBits; uint2 scBits;
    uint width; uint height; uint maxIter;
    float cxF; float cyF; float scF;
};
RWStructuredBuffer<uint> outCounts : register(u0);

[numthreads(16, 16, 1)]
void CSMainF(uint3 id : SV_DispatchThreadID) {
    const bool inBounds = id.x < width && id.y < height;
    const float cr = cxF + ((float)id.x - width * 0.5f) * scF;
    const float ci = cyF - ((float)id.y - height * 0.5f) * scF;
    float zr = 0.0f, zi = 0.0f;
    uint i = 0;
    bool escaped = !inBounds;
    [loop]
    for (uint iter = 0; iter < maxIter; ++iter) {
        if (!escaped) {
            const float zr2 = zr * zr;
            const float zi2 = zi * zi;
            if (zr2 + zi2 > 4.0f) {
                escaped = true;
            } else {
                zi = 2.0f * zr * zi + ci;
                zr = zr2 - zi2 + cr;
                ++i;
            }
        }
        if (WaveActiveAllTrue(escaped)) break;
    }
    if (inBounds) outCounts[id.y * width + id.x] = i;
}

[numthreads(16, 16, 1)]
void CSMainD(uint3 id : SV_DispatchThreadID) {
    const bool inBounds = id.x < width && id.y < height;
    const double sc = asdouble(scBits.x, scBits.y);
    const double cr = asdouble(cxBits.x, cxBits.y) + (double)((float)id.x - width * 0.5f) * sc;
    const double ci = asdouble(cyBits.x, cyBits.y) - (double)((float)id.y - height * 0.5f) * sc;
    double zr = 0.0, zi = 0.0;
    uint i = 0;
    bool escaped = !inBounds;
    [loop]
    for (uint iter = 0; iter < maxIter; ++iter) {
        if (!escaped) {
            const double zr2 = zr * zr;
            const double zi2 = zi * zi;
            if (zr2 + zi2 > (double)4.0) {
                escaped = true;
            } else {
                zi = (double)2.0 * zr * zi + ci;
                zr = zr2 - zi2 + cr;
                ++i;
            }
        }
        if (WaveActiveAllTrue(escaped)) break;
    }
    if (inBounds) outCounts[id.y * width + id.x] = i;
}
