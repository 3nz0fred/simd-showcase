SRV(StructuredBuffer<float>, Gp, 0);
UAV(RWStructuredBuffer<float>, P, 0);
UAV(RWStructuredBuffer<real_t>, Pq, 1);
UAV(RWStructuredBuffer<float>, M, 2);
UAV(RWStructuredBuffer<float>, V, 3);
UAV(RWStructuredBuffer<int>, GH, 4);

[numthreads(256, 1, 1)]
void CSAdam(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint idx = (gid.y * gridW + gid.x) * 256u + tid.x;
    if (idx >= NPtot) return;
    float g;
    if (idx < NPmlp) { g = 0; for (uint s = 0; s < splits; s++) g += Gp[s * NPmlp + idx]; }
    else { int q = GH[idx - NPmlp]; GH[idx - NPmlp] = 0; g = (float)q / ghScale; }
    g = g * invB / lossScale;
    if (flags & F_QG) g = Qf(g, qmode);
    float m = 0.9 * M[idx] + 0.1 * g;
    float v = 0.999 * V[idx] + 0.001 * g * g;
    M[idx] = m; V[idx] = v;
    float p = P[idx] - lr * m / (sqrt(v) + 1e-8);
    if ((flags & F_QW) && !(flags & F_MASTER)) p = Qf(p, qmode);
    P[idx] = p;
    Pq[idx] = (real_t)((flags & F_QW) ? Qf(p, qmode) : p);
}
