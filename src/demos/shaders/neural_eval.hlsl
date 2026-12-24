SRV(StructuredBuffer<float>, O, 0);
SRV(StructuredBuffer<uint>, IDX, 1);
SRV(Texture2D<float4>, Tgt, 2);
UAV(RWTexture2D<float4>, recon, 0);
UAV(RWStructuredBuffer<float>, E, 1);

[numthreads(64, 1, 1)]
void CSEval(uint3 id : SV_DispatchThreadID)
{
    uint b = id.x; if (b >= B) return;
    uint pix = IDX[b];
    if (chunk0 + b >= res * res) return;
    uint2 xy = uint2(pix % res, pix / res);
    float3 o = saturate(float3(O[b * 3u], O[b * 3u + 1u], O[b * 3u + 2u]));
    float3 e = o - Tgt.Load(int3(xy, 0)).rgb;
    recon[xy] = float4(o, 1);
    E[pix] = dot(e, e) * (1.0 / 3.0);
}
