SRV(StructuredBuffer<real_t>, Wp, 1);
UAV(RWStructuredBuffer<real_t>, X0, 0);
UAV(RWStructuredBuffer<uint>, IDX, 1);

[numthreads(64, 1, 1)]
void CSGen(uint3 id : SV_DispatchThreadID)
{
    uint b = id.x; if (b >= B) return;
    uint npx = res * res; uint pix;
    if (flags & F_EVAL) pix = min(chunk0 + b, npx - 1u);
    else pix = Hash(b * 0x85EBCA6Bu + seed) % npx;
    IDX[b] = pix;
    float2 p = (float2(pix % res, pix / res) + 0.5) / (float)res;
    uint o = b * F0;
    if (model == 0u) {
        float x = p.x * 2.0 - 1.0, y = p.y * 2.0 - 1.0;
        X0[o] = (real_t)x; X0[o + 1u] = (real_t)y;
        for (uint k = 0; k < NF; k++) {
            float f = 3.14159265358979 * (float)(1u << k);
            X0[o + 2u + 4u * k] = (real_t)sin(f * x); X0[o + 3u + 4u * k] = (real_t)cos(f * x);
            X0[o + 4u + 4u * k] = (real_t)sin(f * y); X0[o + 5u + 4u * k] = (real_t)cos(f * y);
        }
    } else {
        for (uint l = 0; l < L; l++) {
            uint r = LevelRes(l);
            float2 sp = p * (float)r;
            uint2 c = (uint2)floor(sp);
            float2 f = sp - (float2)c;
            float f0 = 0, f1 = 0;
            for (uint q = 0; q < 4u; q++) {
                uint dx = q & 1u, dy = q >> 1;
                float w = (dx ? f.x : 1.0 - f.x) * (dy ? f.y : 1.0 - f.y);
                uint i = CellIndex(c.x + dx, c.y + dy, r);
                uint bse = hashOff + ((l << log2T) + i) * 2u;
                f0 += w * Wp[bse]; f1 += w * Wp[bse + 1u];
            }
            X0[o + 2u * l] = (real_t)f0; X0[o + 2u * l + 1u] = (real_t)f1;
        }
    }
}
