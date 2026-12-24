#define F_RELU 1u
#define F_QA 2u
#define F_QG 4u
#define F_QW 8u
#define F_MASTER 16u
#define F_MASK 32u
#define F_EVAL 64u
#define F_OUT32 128u     // FP16 build of the forward pass: the last layer writes the FP32 output buffer
#ifdef REAL16
typedef float16_t real_t;   // D3D12 FP16: weights, inputs and activations really are 16-bit
#else
typedef float real_t;
#endif
cbuffer C : register(b0)
{
    uint B, K, N, flags;
    uint pOff, splits, qmode, seed;
    uint res, chunk0, model, NF;
    uint L, log2T, F0, gridW;
    float lr, invB, lossScale, ghScale;
    uint NPmlp, NPtot, hashOff, slot;
    uint4 lvl[4];
    float4 vv;
};

uint Hash(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }

// Emulated low precision rounding: m = 1 FP16, 2 BF16, 3 FP8 E4M3 (round to nearest even, saturating).
float Qf(float x, uint m)
{
    if (m == 0u) return x;
    float a = abs(x);
    if (!(a < 3.0e38)) return 0.0;
    if (m == 2u) { uint u = asuint(x); u += 0x7FFFu + ((u >> 16) & 1u); u &= 0xFFFF0000u; return asfloat(u); }
    float minN, sub, mx; uint sh;
    if (m == 1u) { minN = 6.103515625e-5; sub = 5.9604644775390625e-8; mx = 65504.0; sh = 13u; }
    else { minN = 0.015625; sub = 0.001953125; mx = 448.0; sh = 20u; }
    if (a < minN) return round(x / sub) * sub;
    uint u = asuint(x);
    u += ((1u << (sh - 1u)) - 1u) + ((u >> sh) & 1u);
    u &= ~((1u << sh) - 1u);
    return clamp(asfloat(u), -mx, mx);
}

uint LevelRes(uint l) { return lvl[l >> 2][l & 3u]; }
uint CellIndex(uint cx, uint cy, uint r)
{
    uint T = 1u << log2T; uint s = r + 1u;
    if (s * s <= T) return cx + cy * s;
    return (cx ^ (cy * 2654435761u)) & (T - 1u);
}
