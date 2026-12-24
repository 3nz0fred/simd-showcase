SRV(StructuredBuffer<float>, dZ, 0);
SRV(StructuredBuffer<real_t>, Wp, 1);
SRV(StructuredBuffer<real_t>, Aprev, 2);
UAV(RWStructuredBuffer<float>, dOut, 0);
groupshared float sA[64][17];
groupshared real_t sW[16][17];

[numthreads(16, 16, 1)]
void CSBwdData(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint i = gid.y * 16u + tid.x;
    uint b0 = gid.x * 64u;
    uint tf = tid.y * 16u + tid.x;
    float acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    for (uint j0 = 0; j0 < N; j0 += 16u) {
        for (uint q = 0; q < 4u; q++) {
            uint e = tf + q * 256u; uint r = e >> 4, c = e & 15u;
            uint b = b0 + r, j = j0 + c;
            sA[r][c] = (b < B && j < N) ? dZ[b * N + j] : 0.0;
        }
        {
            uint jj = j0 + tid.y, ii = gid.y * 16u + tid.x;
            sW[tid.y][tid.x] = (jj < N && ii < K) ? Wp[pOff + ii * N + jj] : (real_t)0.0;
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint kk = 0; kk < 16u; kk++) {
            float w = sW[kk][tid.x];
            acc0 += sA[tid.y][kk] * w; acc1 += sA[tid.y + 16u][kk] * w;
            acc2 += sA[tid.y + 32u][kk] * w; acc3 += sA[tid.y + 48u][kk] * w;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (i < K) {
        float a[4] = { acc0, acc1, acc2, acc3 };
        for (uint q = 0; q < 4u; q++) {
            uint b = b0 + tid.y + 16u * q;
            if (b < B) {
                float v = a[q];
                if (flags & F_MASK) v = Aprev[b * K + i] > 0.0 ? v : 0.0;
                if (flags & F_QG) v = Qf(v, qmode);
                dOut[b * K + i] = v;
            }
        }
    }
}
