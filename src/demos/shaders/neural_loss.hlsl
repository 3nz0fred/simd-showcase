SRV(StructuredBuffer<float>, O, 0);
SRV(StructuredBuffer<uint>, IDX, 1);
SRV(Texture2D<float4>, Tgt, 2);
UAV(RWStructuredBuffer<float>, DZ, 0);
UAV(RWStructuredBuffer<float>, E, 1);

[numthreads(64, 1, 1)]
void CSLoss(uint3 id : SV_DispatchThreadID)
{
    uint b = id.x; if (b >= B) return;
    uint pix = IDX[b];
    float3 t = Tgt.Load(int3(pix % res, pix / res, 0)).rgb;
    float3 o = float3(O[b * 3u], O[b * 3u + 1u], O[b * 3u + 2u]);
    float3 e = o - t;
    E[b] = dot(e, e) * (1.0 / 3.0);
    float3 d = e * (2.0 / 3.0) * lossScale;
    if (flags & F_QG) d = float3(Qf(d.x, qmode), Qf(d.y, qmode), Qf(d.z, qmode));
    DZ[b * 3u] = d.x; DZ[b * 3u + 1u] = d.y; DZ[b * 3u + 2u] = d.z;
}
