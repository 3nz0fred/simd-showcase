SRV(StructuredBuffer<float>, E, 0);
UAV(RWStructuredBuffer<float>, St, 0);
groupshared float red[1024];

[numthreads(1024, 1, 1)]
void CSReduce(uint3 tid : SV_GroupThreadID)
{
    float s = 0;
    for (uint i = tid.x; i < B; i += 1024u) s += E[i];
    red[tid.x] = s;
    GroupMemoryBarrierWithGroupSync();
    for (uint st = 512u; st > 0u; st >>= 1) {
        if (tid.x < st) red[tid.x] += red[tid.x + st];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid.x == 0u) St[slot] = red[0] / (float)max(B, 1u);
}
