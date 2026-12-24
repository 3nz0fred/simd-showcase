// Small kernels the D3D12 demo layer itself needs: one mip step (box filter, what GenerateMips does for
// power-of-two textures) and the self-test kernel.
cbuffer C : register(b0) { uint w; uint h; uint base; uint pad0; };
SRV(Texture2D<float4>, mipSrc, 0);
UAV(RWTexture2D<float4>, mipDst, 0);

[numthreads(8, 8, 1)]
void CSMip(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= w || id.y >= h) return;
    int2 p = int2(id.xy) * 2;
    mipDst[id.xy] = (mipSrc.Load(int3(p, 0)) + mipSrc.Load(int3(p + int2(1, 0), 0))
                   + mipSrc.Load(int3(p + int2(0, 1), 0)) + mipSrc.Load(int3(p + int2(1, 1), 0))) * 0.25;
}

UAV(RWStructuredBuffer<uint>, testOut, 1);
UAV(RWTexture2D<float4>, testTex, 2);

[numthreads(64, 1, 1)]
void CSTest(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= w * h) return;
    testOut[id.x] = id.x * 3u + base;
    testTex[uint2(id.x % w, id.x / w)] = float4((id.x % w) / 255.0, (id.x / w) / 255.0, 1, 1);
}
