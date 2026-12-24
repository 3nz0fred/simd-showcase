SRV(StructuredBuffer<real_t>, Wp, 0);
UAV(RWTexture2D<float4>, tex, 0);

[numthreads(8, 8, 1)]
void CSWVis(uint3 id : SV_DispatchThreadID)
{
    uint j = id.x, i = id.y;
    float3 col = float3(0.02, 0.025, 0.05);
    if (j < N && i < K) {
        float w = tanh(Wp[pOff + i * N + j] * vv.x);
        col = lerp(col, w > 0 ? float3(0.24, 0.88, 1.0) : float3(1.0, 0.24, 0.62), abs(w));
    }
    tex[id.xy] = float4(col, 1);
}
