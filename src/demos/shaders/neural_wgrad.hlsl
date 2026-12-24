SRV(StructuredBuffer<real_t>, Ain, 0);
SRV(StructuredBuffer<float>, dZ, 1);
UAV(RWStructuredBuffer<float>, Gp, 0);
groupshared real_t sA[16][17];
groupshared float sD[16][17];

[numthreads(16, 16, 1)]
void CSWGrad(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint j = gid.x * 16u + tid.x;
    uint i = gid.y * 16u + tid.y;
    uint chunk = (((B + splits - 1u) / splits) + 15u) & ~15u;
    uint bs = gid.z * chunk, be = min(B, bs + chunk);
    float acc = 0;
    for (uint b0 = bs; b0 < be; b0 += 16u) {
        {
            uint b = b0 + tid.y, k = gid.y * 16u + tid.x;
            float v = 0;
            if (b < be) { if (k < K) v = Ain[b * K + k]; else if (k == K) v = 1.0; }
            sA[tid.y][tid.x] = (real_t)v;
            uint jj = gid.x * 16u + tid.x;
            sD[tid.y][tid.x] = (b < be && jj < N) ? dZ[b * N + jj] : 0.0;
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint bb = 0; bb < 16u; bb++) acc += sA[bb][tid.y] * sD[bb][tid.x];
        GroupMemoryBarrierWithGroupSync();
    }
    if (i <= K && j < N) Gp[gid.z * NPmlp + pOff + i * N + j] = acc;
}
