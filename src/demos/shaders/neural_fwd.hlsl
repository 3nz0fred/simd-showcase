SRV(StructuredBuffer<real_t>, Ain, 0);
SRV(StructuredBuffer<real_t>, Wp, 1);
UAV(RWStructuredBuffer<real_t>, Zout, 0);
#ifdef REAL16
UAV(RWStructuredBuffer<float>, Zout32, 1);
#endif
groupshared real_t sA[64][17];
groupshared real_t sW[16][17];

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
            sA[r][c] = (b < B && k < K) ? Ain[b * K + k] : (real_t)0.0;
        }
        {
            uint k = k0 + tid.y, jj = gid.y * 16u + tid.x;
            sW[tid.y][tid.x] = (k < K && jj < N) ? Wp[pOff + k * N + jj] : (real_t)0.0;
        }
        GroupMemoryBarrierWithGroupSync();
#ifdef REAL16
        for (uint kk = 0; kk < 16u; kk += 2u) {   // two FP16 products per instruction, accumulated in FP32
            float16_t2 w = float16_t2(sW[kk][tid.x], sW[kk + 1u][tid.x]);
            acc0 = dot2add(float16_t2(sA[tid.y][kk], sA[tid.y][kk + 1u]), w, acc0);
            acc1 = dot2add(float16_t2(sA[tid.y + 16u][kk], sA[tid.y + 16u][kk + 1u]), w, acc1);
            acc2 = dot2add(float16_t2(sA[tid.y + 32u][kk], sA[tid.y + 32u][kk + 1u]), w, acc2);
            acc3 = dot2add(float16_t2(sA[tid.y + 48u][kk], sA[tid.y + 48u][kk + 1u]), w, acc3);
        }
#else
        for (uint kk = 0; kk < 16u; kk++) {
            float w = sW[kk][tid.x];
            acc0 += sA[tid.y][kk] * w; acc1 += sA[tid.y + 16u][kk] * w;
            acc2 += sA[tid.y + 32u][kk] * w; acc3 += sA[tid.y + 48u][kk] * w;
        }
#endif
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
#ifdef REAL16
                if (flags & F_OUT32) Zout32[b * N + j] = z;
                else Zout[b * N + j] = (real_t)z;
#else
                Zout[b * N + j] = z;
#endif
            }
        }
    }
}
