// Wind Tunnel: velocity advection, forces, multigrid / SOR pressure projection, and dye advection.
SRV(Texture2D<float2>, velT2, 1);
SRV(Texture2D<float4>, dyeT,  2);      // also coefT in multigrid passes
SRV(Texture2D<float4>, dyeT2, 3);      // also coefC in CSProlong
#define coefT dyeT
#define coefC dyeT2

UAV(RWTexture2D<float2>, outVel, 0);
UAV(RWTexture2D<float4>, outDye, 1);
UAV(RWTexture2D<float>,  outF,   2);
UAV(RWTexture2D<float>,  presRW, 3);

cbuffer MG : register(b1)
{
    int lw, lh, cw, ch;                // this pressure level and the next coarser one
    float smoothW, outFine, outCoarse;
    int mgPeriodic;
};

float Cv(int2 q)
{
    if (M(q) > 0.5) return 0;
    if (periodic) q.y = WrapY(q.y);
    q.x = clamp(q.x, 0, gridW - 1);
    return auxT[q];
}

float4 SD4(Texture2D<float4> t, float2 uv)
{
    if (!periodic) return t.SampleLevel(sC, uv, 0);
    // Clamp in x so sW (linear wrap) only wraps in y.
    float2 c = float2(clamp(uv.x, 0.5 / dyeW, 1.0 - 0.5 / dyeW), uv.y);
    return t.SampleLevel(sW, c, 0);
}

float2 InflowVec(int y)
{
    float yn = (y + 0.5) / gridH;
    float n = sin(time * 1.7 + yn * 9.0) * 0.5 + sin(time * 3.1 - yn * 23.0) * 0.3 + sin(time * 0.7 + yn * 41.0) * 0.2;
    float m = sin(time * 2.3 + yn * 17.0) * 0.6 + sin(time * 5.7 - yn * 5.0) * 0.4;
    float wall = periodic ? 1.0 : smoothstep(0.0, 0.07, min(yn, 1.0 - yn));
    return float2(inflow * (1.0 + 0.12 * wobble * n) * wall, inflow * 0.05 * wobble * m * wall);
}

// Dye injected at the inflow: rgb = colour, a = smoke density.  y01: 0 = top, 1 = bottom.
float4 InflowDye(float y01)
{
    float3 col; float band = 1.0;
    if (colorMode == 1) {
        col = PalS(Tri(y01 + lanePhase)).rgb;
    } else {
        float s = y01 * lanes; float f = frac(s);
        float hw = laneDuty * 0.5;
        band = 1.0 - smoothstep(hw * 0.55, hw, abs(f - 0.5));
        if (colorMode == 2) col = float3(dyeR, dyeG, dyeB);
        else col = PalS(Tri((floor(s) + 0.5) / lanes + lanePhase)).rgb;
    }
    return float4(col * band * 1.6, band * smokeIn);
}

// ---------------------------------------------------------------- initialisation
[numthreads(8, 8, 1)] void CSInitVel(uint3 id : SV_DispatchThreadID)
{
    if (id.x > (uint)gridW || id.y > (uint)gridH) return;
    int2 q = id.xy;
    outVel[q] = float2(SolidU(q.x, Row(q.y)) ? 0.0 : inflow, 0);
}
[numthreads(8, 8, 1)] void CSInitDye(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)dyeW || id.y >= (uint)dyeH) return;
    float2 uv = (id.xy + 0.5) / float2(dyeW, dyeH);
    float4 d = InflowDye(uv.y);
    if (maskT.SampleLevel(sC, uv, 0) > 0.5) d = float4(0, 0, 0, 0);
    outDye[id.xy] = d;
}

// ---------------------------------------------------------------- velocity advection
// The two faces stored in a texel sit at different points; each is traced back on its own.
float2 FaceU(int2 q) { return float2(q.x, Row(q.y) + 0.5); }
float2 FaceV(int2 q) { return float2(min(q.x, gridW - 1) + 0.5, q.y); }
[numthreads(8, 8, 1)] void CSAdvVel(uint3 id : SV_DispatchThreadID)
{
    if (id.x > (uint)gridW || id.y > (uint)gridH) return;
    int2 q = id.xy;
    float2 pu = FaceU(q), pv = FaceV(q);
    float u = SolidU(q.x, Row(q.y)) ? 0.0 : Vel(velT, pu - Vel(velT, pu) * dt).x;
    float v = SolidV(min(q.x, gridW - 1), q.y) ? 0.0 : Vel(velT, pv - Vel(velT, pv) * dt).y;
    outVel[q] = float2(u, v);
}
// One component of the MacCormack correction, limited to the values around the departure point.
float McFace(int2 q, float2 p, int comp)
{
    float2 v = Vel(velT, p);
    float orig = v[comp], fwd = Vel(velT2, p)[comp], back = Vel(velT2, p + v * dt)[comp];
    float2 g = p - v * dt - (comp == 0 ? float2(0.0, 0.5) : float2(0.5, 0.0));
    int2 i0 = (int2)floor(g);
    float mn = 1e9, mx = -1e9;
    [unroll] for (int j = 0; j < 2; ++j) [unroll] for (int i = 0; i < 2; ++i) {
        int2 a = i0 + int2(i, j);
        float s = comp == 0 ? Uf(a.x, a.y) : Vf(a.x, a.y);
        mn = min(mn, s); mx = max(mx, s);
    }
    return clamp(fwd + 0.5 * (orig - back), mn, mx);
}
// MacCormack correction: velT = source, velT2 = forward-advected estimate.
[numthreads(8, 8, 1)] void CSMcVel(uint3 id : SV_DispatchThreadID)
{
    if (id.x > (uint)gridW || id.y > (uint)gridH) return;
    int2 q = id.xy;
    float u = SolidU(q.x, Row(q.y)) ? 0.0 : McFace(q, FaceU(q), 0);
    float v = SolidV(min(q.x, gridW - 1), q.y) ? 0.0 : McFace(q, FaceV(q), 1);
    outVel[q] = float2(u, v);
}

// ---------------------------------------------------------------- vorticity, forces
[numthreads(8, 8, 1)] void CSCurl(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)gridW || id.y >= (uint)gridH) return;
    int2 q = id.xy;
    if (maskT[q] > 0.5) { outF[q] = 0; return; }
    outF[q] = 0.5 * ((V(q + int2(1, 0)).y - V(q - int2(1, 0)).y) - (V(q + int2(0, 1)).x - V(q - int2(0, 1)).x));
}
// vorticity confinement, at a cell centre
float2 Confine(int2 q)
{
    if (M(q) > 0.5) return float2(0, 0);
    float c = Cv(q);
    float cL = abs(Cv(q - int2(1, 0))), cR = abs(Cv(q + int2(1, 0))), cB = abs(Cv(q - int2(0, 1))), cT = abs(Cv(q + int2(0, 1)));
    float2 eta = 0.5 * float2(cR - cL, cT - cB);
    eta /= (length(eta) + 1e-5);
    return (dt * 60.0) * vort * c * float2(eta.y, -eta.x);
}
// forces that act on one component at one face: fan drag, inflow, sponge
float Drive(float val, float2 p, int comp, int column, int row)
{
    val *= velKeep;
    if (fanR > 0.0) {
        float2 d = p - float2(fanX, fanY);
        float w = exp(-dot(d, d) / (fanR * fanR));
        val = lerp(val, comp == 0 ? fanVX : fanVY, saturate(w * fanK));
    }
    float target = comp == 0 ? inflow : 0.0;
    // outflow sponge: ease the last strip back to the free stream so vortices die out instead of bouncing
    if (spongeRate > 0.0) {
        float s = saturate((p.x - (gridW - spongeCells)) / spongeCells);
        val = lerp(val, target, 1.0 - exp(-spongeRate * s * s * dt));
        if (comp == 0 && column == gridW) val = max(val, 0.0);   // nothing flows back in through the outlet
    }
    if (column == 0) val = InflowVec(row)[comp];                 // the inflow boundary
    return clamp(val, -vmax, vmax);
}
[numthreads(8, 8, 1)] void CSForce(uint3 id : SV_DispatchThreadID)
{
    if (id.x > (uint)gridW || id.y > (uint)gridH) return;
    int2 q = id.xy;
    int ju = Row(q.y), iv = min(q.x, gridW - 1);
    float u = 0, v = 0;
    if (!SolidU(q.x, ju)) {
        float c = Uf(q.x, ju);
        u = c + viscK * (Uf(q.x + 1, ju) + Uf(q.x - 1, ju) + Uf(q.x, ju + 1) + Uf(q.x, ju - 1) - 4.0 * c);
        u += 0.5 * (Confine(int2(q.x - 1, ju)).x + Confine(int2(q.x, ju)).x);
        u = Drive(u, FaceU(q), 0, q.x, ju);
    }
    if (!SolidV(iv, q.y)) {
        float c = Vf(iv, q.y);
        v = c + viscK * (Vf(iv + 1, q.y) + Vf(iv - 1, q.y) + Vf(iv, q.y + 1) + Vf(iv, q.y - 1) - 4.0 * c);
        v += 0.5 * (Confine(int2(iv, q.y - 1)).y + Confine(int2(iv, q.y)).y);
        // buoyancy from smoke density (screen y points down, so "up" is -y)
        if (buoy != 0.0) v -= buoy * min(dyeT.SampleLevel(sC, FaceV(q) / float2(gridW, gridH), 0).a, 2.0) * dt;
        v = Drive(v, FaceV(q), 1, iv, q.y);
    }
    outVel[q] = float2(u, v);
}

// ---------------------------------------------------------------- pressure projection
[numthreads(8, 8, 1)] void CSDiv(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)gridW || id.y >= (uint)gridH) return;
    int2 q = id.xy;
    if (maskT[q] > 0.5) { outF[q] = 0; return; }
    outF[q] = Uf(q.x + 1, q.y) - Uf(q.x, q.y) + Vf(q.x, q.y + 1) - Vf(q.x, q.y);
}
// The stencil, from the obstacle mask: a face is open unless a solid, a wall or the inflow is behind it.
// The outlet face is open onto p = 0.
[numthreads(8, 8, 1)] void CSCoef(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)gridW || id.y >= (uint)gridH) return;
    int2 q = id.xy;
    float4 a = 0;
    if (maskT[q] <= 0.5) {
        a.x = (q.x > 0 && M(q - int2(1, 0)) <= 0.5) ? 1.0 : 0.0;
        a.y = (q.x == gridW - 1 || M(q + int2(1, 0)) <= 0.5) ? 1.0 : 0.0;
        a.z = M(q - int2(0, 1)) <= 0.5 ? 1.0 : 0.0;
        a.w = M(q + int2(0, 1)) <= 0.5 ? 1.0 : 0.0;
    }
    outDye[q] = a;
}
// ---- pressure solve: red-black Gauss-Seidel on one level, and the multigrid transfers between levels.
// The equation at every level is sum(a * (p_neighbour - p)) = rhs; a = 0 closes a face, and a solid
// cell has none. Beyond the right edge p = 0 (the outlet).
int LRow(int y) { return mgPeriodic ? (y + lh) % lh : clamp(y, 0, lh - 1); }
// sum(a * p_neighbour) over the open faces
float Neighbours(int2 q, float4 a)
{
    float s = 0;
    if (a.x > 0.0) s += a.x * presRW[int2(q.x - 1, q.y)];
    if (a.y > 0.0 && q.x + 1 < lw) s += a.y * presRW[int2(q.x + 1, q.y)];
    if (a.z > 0.0) s += a.z * presRW[int2(q.x, LRow(q.y - 1))];
    if (a.w > 0.0) s += a.w * presRW[int2(q.x, LRow(q.y + 1))];
    return s;
}
// One thread per cell of one colour, in place.
void PressPass(uint3 id, int color)
{
    int y = id.y;
    int x = id.x * 2 + ((y + color) & 1);
    if (x >= lw || y >= lh) return;
    int2 q = int2(x, y);
    float4 a = coefT[q];
    float diag = a.x + a.y + a.z + a.w;
    if (diag <= 0.0) { presRW[q] = 0; return; }
    float c = presRW[q];
    presRW[q] = c + smoothW * ((Neighbours(q, a) - auxT[q]) / diag - c);
}
[numthreads(8, 8, 1)] void CSPressR(uint3 id : SV_DispatchThreadID) { PressPass(id, 0); }
[numthreads(8, 8, 1)] void CSPressB(uint3 id : SV_DispatchThreadID) { PressPass(id, 1); }

[numthreads(8, 8, 1)] void CSResidual(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)lw || id.y >= (uint)lh) return;
    int2 q = id.xy;
    float4 a = coefT[q];
    float diag = a.x + a.y + a.z + a.w;
    float s = 0;
    if (diag > 0.0) {
        if (a.x > 0.0) s += a.x * presT[int2(q.x - 1, q.y)];
        if (a.y > 0.0 && q.x + 1 < lw) s += a.y * presT[int2(q.x + 1, q.y)];
        if (a.z > 0.0) s += a.z * presT[int2(q.x, LRow(q.y - 1))];
        if (a.w > 0.0) s += a.w * presT[int2(q.x, LRow(q.y + 1))];
        s = auxT[q] - (s - diag * presT[q]);
    }
    outF[q] = s;
}
// Coarse right-hand side: the residuals of the (up to four) cells it covers, added up.
[numthreads(8, 8, 1)] void CSRestrict(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)cw || id.y >= (uint)ch) return;
    int2 f = id.xy * 2;
    float s = 0;
    [unroll] for (int j = 0; j < 2; ++j) [unroll] for (int i = 0; i < 2; ++i) {
        int2 p = f + int2(i, j);
        if (p.x < lw && p.y < lh) s += auxT[p];
    }
    outF[id.xy] = s;
}
// Coarse stencil: each face is the mean of the two fine faces it is made of, so thin walls stay partly closed.
[numthreads(8, 8, 1)] void CSCoarsen(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)cw || id.y >= (uint)ch) return;
    int2 f0 = id.xy * 2;
    int2 f1 = min(f0 + 1, int2(lw - 1, lh - 1));
    float4 a00 = coefT[f0], a10 = coefT[int2(f1.x, f0.y)], a01 = coefT[int2(f0.x, f1.y)], a11 = coefT[f1];
    float4 a = 0.5 * float4(a00.x + a01.x, a10.y + a11.y, a00.z + a10.z, a01.w + a11.w);
    if ((int)id.x == cw - 1) a.y *= outCoarse / outFine;   // the outlet stays where it is as the cells grow
    outDye[id.xy] = a;
}
// Add the coarse correction back, bilinearly between the coarse cells that hold fluid. Dispatched on the fine grid.
[numthreads(8, 8, 1)] void CSProlong(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)lw || id.y >= (uint)lh) return;
    int2 q = id.xy;
    if (dot(coefT[q], 1.0) <= 0.0) return;
    int2 base = q >> 1;
    int2 dir = int2((q.x & 1) ? 1 : -1, (q.y & 1) ? 1 : -1);
    float s = 0, ws = 0;
    [unroll] for (int j = 0; j < 2; ++j) [unroll] for (int i = 0; i < 2; ++i) {
        int2 p = base + int2(i, j) * dir;
        p.x = clamp(p.x, 0, cw - 1);
        p.y = mgPeriodic ? (p.y + ch) % ch : clamp(p.y, 0, ch - 1);
        float w = (i ? 0.25 : 0.75) * (j ? 0.25 : 0.75);
        if (dot(coefC[p], 1.0) <= 0.0) continue;
        s += w * presT[p]; ws += w;
    }
    if (ws > 0.0) presRW[q] += s / ws;
}

[numthreads(8, 8, 1)] void CSProj(uint3 id : SV_DispatchThreadID)
{
    if (id.x > (uint)gridW || id.y > (uint)gridH) return;
    int2 q = id.xy;
    int ju = Row(q.y), iv = min(q.x, gridW - 1);
    float u = 0, v = 0;
    if (!SolidU(q.x, ju)) {
        u = Uf(q.x, ju);
        if (q.x > 0) u -= (q.x < gridW ? presT[int2(q.x, ju)] : 0.0) - presT[int2(q.x - 1, ju)];
    }
    if (!SolidV(iv, q.y)) v = Vf(iv, q.y) - (presT[int2(iv, Row(q.y))] - presT[int2(iv, Row(q.y - 1))]);
    outVel[q] = float2(u, v);
}

// ---------------------------------------------------------------- dye advection
float4 PostDye(float2 uv, float4 d)
{
    d *= dyeKeep;
    if (maskT.SampleLevel(sC, uv, 0) > 0.5) return float4(0, 0, 0, 0);
    if (uv.x * gridW < 3.0) return InflowDye(uv.y);
    if (smokeR > 0.0) {
        float2 dd = uv * float2(gridW, gridH) - float2(smokeX, smokeY);
        float w = exp(-dot(dd, dd) / (smokeR * smokeR));
        float3 sc = (colorMode == 2) ? float3(dyeR, dyeG, dyeB) : PalS(Tri(time * 0.15)).rgb;
        d.rgb += sc * (w * smokeAmt * dt * 1.5);
        d.a += w * smokeAmt * dt;
    }
    return float4(max(d.rgb, 0), clamp(d.a, 0, 4));
}
[numthreads(8, 8, 1)] void CSAdvDye(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)dyeW || id.y >= (uint)dyeH) return;
    float2 uv = (id.xy + 0.5) / float2(dyeW, dyeH);
    float2 v = Vel(velT, uv * float2(gridW, gridH));
    float2 buv = uv - v * dt / float2(gridW, gridH);
    float4 d = SD4(dyeT, buv);
    if (!sharp) d = PostDye(uv, d);
    outDye[id.xy] = d;
}
// dyeT = source, dyeT2 = forward-advected estimate
[numthreads(8, 8, 1)] void CSMcDye(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)dyeW || id.y >= (uint)dyeH) return;
    int2 q = id.xy;
    float2 uv = (q + 0.5) / float2(dyeW, dyeH);
    float2 v = Vel(velT, uv * float2(gridW, gridH));
    float2 duv = v * dt / float2(gridW, gridH);
    float4 s0 = dyeT[q];
    float4 fwd = dyeT2[q];
    float4 back = SD4(dyeT2, uv + duv);
    float4 corr = fwd + 0.5 * (s0 - back);
    float2 g = (uv - duv) * float2(dyeW, dyeH) - 0.5;
    int2 i0 = (int2)floor(g);
    float4 mn = 1e9, mx = -1e9;
    [unroll] for (int j = 0; j < 2; ++j) [unroll] for (int i = 0; i < 2; ++i) {
        int2 p = i0 + int2(i, j);
        if (periodic) p.y = (p.y % dyeH + dyeH) % dyeH; else p.y = clamp(p.y, 0, dyeH - 1);
        p.x = clamp(p.x, 0, dyeW - 1);
        float4 s = dyeT[p]; mn = min(mn, s); mx = max(mx, s);
    }
    corr = clamp(corr, mn, mx);
    outDye[q] = PostDye(uv, corr);
}
