SRV(StructuredBuffer<float>, Ain, 0);
SRV(StructuredBuffer<float>, Wp, 1);
UAV(RWStructuredBuffer<float>, Zout, 0);
groupshared float sA[64][17];
groupshared float sW[16][17];

[numthreads(16, 16, 1)]
void CSFwd(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint j = gid.y * 16u + tid.x;
    uint b0 = gid.x * 64u;
    uint tf = tid.y * 16u + tid.x;
    float acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    for (uint k0 = 0; k0 < K; k0 += 16u) {
        for (uint q = 0; q < 4u; q++) {
            uint e = tf + q * 256u; uint r = e >> 4, c = e & 15u;
            uint b = b0 + r, k = k0 + c;
            sA[r][c] = (b < B && k < K) ? Ain[b * K + k] : 0.0;
        }
        {
            uint k = k0 + tid.y, jj = gid.y * 16u + tid.x;
            sW[tid.y][tid.x] = (k < K && jj < N) ? Wp[pOff + k * N + jj] : 0.0;
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint kk = 0; kk < 16u; kk++) {
            float w = sW[kk][tid.x];
            acc0 += sA[tid.y][kk] * w; acc1 += sA[tid.y + 16u][kk] * w;
            acc2 += sA[tid.y + 32u][kk] * w; acc3 += sA[tid.y + 48u][kk] * w;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (j < N) {
        float bias = Wp[pOff + K * N + j];
        float a[4] = { acc0, acc1, acc2, acc3 };
        for (uint q = 0; q < 4u; q++) {
            uint b = b0 + tid.y + 16u * q;
            if (b < B) {
                float z = a[q] + bias;
                if (flags & F_RELU) z = max(z, 0.0);
                if (flags & F_QA) z = Qf(z, qmode);
                Zout[b * N + j] = z;
            }
        }
    }
}
