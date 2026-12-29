// Shared constants, samplers, common SRVs and grid helpers for the Wind Tunnel shaders.
cbuffer S : register(b0)
{
    int gridW, gridH, dyeW, dyeH;
    int outW, outH, periodic, sharp;
    float dt, inflow, wobble, time;
    float vort, viscK, velKeep, dyeKeep;
    float buoy, vmax; int lanes; int colorMode;
    float laneDuty, omega, fanX, fanY;
    float fanVX, fanVY, fanR, fanK;
    float smokeX, smokeY, smokeR, smokeAmt;
    float dyeR, dyeG, dyeB, lanePhase;
    float smokeIn, partDt; int sharpV; float avgAlpha;
    int probeCellX, probeCellY; float cpScale, frontal;
    float spongeCells, spongeRate, pad5, pad6;

    // Display / particle fields (combined into b0 so every pass binds a single constant buffer).
    int view, partOverlay, partCount, partColorMode;
    float expo, glow, trailDecay, partGain;
    float bgR, bgG, bgB, rimGlow;
    float pressScale, vortScale, licLen, licWave;
    float cpRange; int cpAvg; float partLife, frameNo;
    float partSigma, partSeed, dispPad3, dispPad4;
};

SRV(Texture2D<float2>, velT,  0);
SRV(Texture2D<float>,  maskT, 4);
SRV(Texture2D<float>,  presT, 5);
SRV(Texture2D<float>,  auxT,  6);
SRV(Texture2D<float4>, palT,  7);

SamplerState sC : register(s0);   // linear, clamp
SamplerState sP : register(s1);   // point, clamp
SamplerState sW : register(s2);   // linear, wrap

int WrapY(int y) { return (y % gridH + gridH) % gridH; }

// 1 where the cell is solid (obstacle, or a wall above/below when not periodic); x is clamped.
float M(int2 q)
{
    if (q.y < 0 || q.y >= gridH) { if (!periodic) return 1.0; q.y = WrapY(q.y); }
    q.x = clamp(q.x, 0, gridW - 1);
    return maskT[q];
}

// Velocity is staggered (MAC): texel (i, j) holds u on the left face of cell (i, j), at (i, j + 0.5), and
// v on its top face, at (i + 0.5, j). The textures are one column and one row larger than the grid.
int Row(int j) { return periodic ? WrapY(j) : clamp(j, 0, gridH - 1); }
float Uf(int i, int j) { return velT[int2(clamp(i, 0, gridW), Row(j))].x; }
float Vf(int i, int j) { return velT[int2(clamp(i, 0, gridW - 1), periodic ? WrapY(j) : clamp(j, 0, gridH))].y; }
bool SolidU(int i, int j) { return M(int2(i - 1, j)) > 0.5 || M(int2(i, j)) > 0.5; }
bool SolidV(int i, int j) { return M(int2(i, j - 1)) > 0.5 || M(int2(i, j)) > 0.5; }

// Velocity at any point, in cell units, interpolating each component from its own faces.
float2 Vel(Texture2D<float2> t, float2 p)
{
    float2 size = float2(gridW + 1, gridH + 1);
    float yu = p.y, yv = p.y;
    if (periodic) { yv = p.y - floor(p.y / gridH) * gridH; yu = yv < 0.5 ? yv + gridH : yv; }
    return float2(t.SampleLevel(sC, float2(p.x + 0.5, yu) / size, 0).x,
                  t.SampleLevel(sC, float2(p.x, yv + 0.5) / size, 0).y);
}

// Cell-centre velocity, zero inside solids.
float2 V(int2 q)
{
    if (M(q) > 0.5) return float2(0, 0);
    return 0.5 * float2(Uf(q.x, q.y) + Uf(q.x + 1, q.y), Vf(q.x, q.y) + Vf(q.x, q.y + 1));
}

float4 PalS(float t) { return palT.SampleLevel(sC, float2(saturate(t), 0.5), 0); }
float Tri(float x) { return 1.0 - abs(2.0 * frac(x * 0.5) - 1.0); }

uint Hash(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }
float Rnd(uint h) { return (h & 0xFFFFFFu) * (1.0 / 16777216.0); }
