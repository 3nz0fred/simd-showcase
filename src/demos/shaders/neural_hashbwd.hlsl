SRV(StructuredBuffer<float>, DX, 0);
SRV(StructuredBuffer<uint>, IDX, 1);
UAV(RWStructuredBuffer<int>, GH, 0);

[numthreads(64, 1, 1)]
void CSHashBwd(uint3 id : SV_DispatchThreadID)
{
    uint t = id.x; if (t >= B * L) return;
    uint b = t / L, l = t % L;
    uint pix = IDX[b];
    float2 p = (float2(pix % res, pix / res) + 0.5) / (float)res;
    uint r = LevelRes(l);
    float2 sp = p * (float)r;
    uint2 c = (uint2)floor(sp);
    float2 f = sp - (float2)c;
    float2 d = float2(DX[b * F0 + 2u * l], DX[b * F0 + 2u * l + 1u]);
    for (uint q = 0; q < 4u; q++) {
        uint dx = q & 1u, dy = q >> 1;
        float w = (dx ? f.x : 1.0 - f.x) * (dy ? f.y : 1.0 - f.y);
        uint i = CellIndex(c.x + dx, c.y + dy, r);
        uint bse = ((l << log2T) + i) * 2u;
        InterlockedAdd(GH[bse], (int)round(clamp(w * d.x * ghScale, -1.0e9, 1.0e9)));
        InterlockedAdd(GH[bse + 1u], (int)round(clamp(w * d.y * ghScale, -1.0e9, 1.0e9)));
    }
}
