cbuffer StatCB : register(b0) { uint M; uint N; uint S; uint stride; };
SRV(StructuredBuffer<float4>, A, 0);
SRV(StructuredBuffer<float4>, B, 1);
UAV(RWStructuredBuffer<float4>, outp, 0);
groupshared float4 shA[256];
groupshared float shD[256];
groupshared float shR[256];
[numthreads(256, 1, 1)]
void CSStat(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint i = gid.x * 256 + gi;
    float4 c = 0; float d = 0; float rr = 0;
    if (i < M) { float4 p = A[i]; c = float4(p.xyz * p.w, p.w); rr = dot(p.xyz, p.xyz); }
    if (i < M + S) {
        uint j = i < M ? i : M + (i - M) * stride;
        float3 dd = A[j].xyz - B[j].xyz; d = dot(dd, dd);
    }
    shA[gi] = c; shD[gi] = d; shR[gi] = rr;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint s = 128; s > 0; s >>= 1) {
        if (gi < s) { shA[gi] += shA[gi + s]; shD[gi] += shD[gi + s]; shR[gi] += shR[gi + s]; }
        GroupMemoryBarrierWithGroupSync();
    }
    if (gi == 0) { outp[gid.x * 2] = shA[0]; outp[gid.x * 2 + 1] = float4(shD[0], shR[0], 0, 0); }
}
