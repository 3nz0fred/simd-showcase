// Galaxy Collider initial conditions. Units: G = 1, length 1 = 5 kpc, time 1 = 30 Myr (see galaxy.cpp).
#include "galaxy_ic.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>

namespace GalaxyIC {

namespace {

constexpr float kTau = 6.2831853f;

struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed) {}
    float u()   // mulberry32, [0,1)
    {
        s += 0x6D2B79F5u;
        uint32_t t = (s ^ (s >> 15)) * (1u | s);
        t = (t + ((t ^ (t >> 7)) * (61u | t))) ^ t;
        return ((t ^ (t >> 14)) >> 8) * (1.0f / 16777216.0f);
    }
    float gauss()
    {
        float a = u(); if (a < 1e-7f) a = 1e-7f;
        return std::sqrt(-2.0f * std::log(a)) * std::cos(kTau * u());
    }
};

enum Type { Bulge = 0, Disc = 1, Sun = 3, Hidden = 4, Planet = 5 };

struct Gal {
    int kind = 0;                  // 0 disc galaxy, 1 Plummer cluster, 2 Keplerian disc (star + planets)
    float coreM = 1, starM = 0.5f; // central dark core mass, total mass of the massive stars
    float hD = 0.32f, aB = 0.14f, rMax = 1.9f, bulgeFrac = 0.22f, armAmp = 0.55f, armWind = 2.4f;
    float wM = 1, wT = 1;          // share of massive bodies / tracers
    float p[3] = {}, v[3] = {};    // bulk position and velocity
    float R[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    float v0sq = 0, rc2 = 1.44f;   // dark halo
    float galT = 0.25f;
    float disp = 0.06f;            // radial velocity dispersion fraction of disc stars
};

void Orient(float* R, float tilt, float az, float spin, int flip)
{
    const float ct = std::cos(tilt), st = std::sin(tilt), ca = std::cos(az), sa = std::sin(az), cs = std::cos(spin), ss = std::sin(spin);
    const float Rs[9] = { cs, -ss, 0, ss, cs, 0, 0, 0, 1 };
    const float Ry[9] = { ct, 0, st, 0, 1, 0, -st, 0, ct };
    const float Rz[9] = { ca, -sa, 0, sa, ca, 0, 0, 0, 1 };
    auto m3 = [](const float* A, const float* B, float* o) {
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) o[i * 3 + j] = A[i * 3] * B[j] + A[i * 3 + 1] * B[3 + j] + A[i * 3 + 2] * B[6 + j];
    };
    float t[9];
    m3(Ry, Rs, t); m3(Rz, t, R);
    if (flip < 0) { const float F[9] = { 1, 0, 0, 0, -1, 0, 0, 0, -1 }; float o[9]; m3(F, R, o); std::memcpy(R, o, sizeof o); }
}

// ----------------------------------------------------------------- scenarios
const Preset kPresets[kScenarioCount] = {
    { "collision", "Galaxy collision", "Two spiral galaxies, each with a dark core, bulge and disc, fall into each other and throw out tidal tails.", 0.06f, 1.0f, 2, 8.5f, 0.75f, true },
    { "minor", "Minor merger", "A small satellite galaxy plunges through the middle of a big one: it is shredded into a stream while the big disc rings and warps.", 0.05f, 1.0f, 2, 7.0f, 0.8f, true },
    { "triple", "Triple collision", "Three galaxies on a collapsing triangular orbit: a chaotic dance that ends in a single merged remnant.", 0.06f, 1.0f, 2, 10.0f, 0.8f, true },
    { "spiral", "Grand-design spiral", "One thick-hearted disc galaxy with a small companion whose tides drive two clean spiral arms. A stable disc: watch the arms wind.", 0.05f, 1.0f, 2, 6.0f, 1.0f, true },
    { "cluster", "Globular cluster", "A Plummer sphere of stars with a mass spectrum. Heavy stars sink to the centre (mass segregation) and the core contracts.", 0.02f, 0.6f, 3, 2.8f, 0.5f, false },
    { "solar", "Solar-system disc", "A protoplanetary disc of dust around a star with eight planets: the planets carve gaps and spiral wakes in real time.", 0.01f, 0.7f, 3, 3.6f, 0.85f, false },
};

void Build(int scenario, Rng& r, float halo, std::vector<Gal>& gals, float& viewRadius)
{
    gals.clear();
    auto addHalo = [&](Gal& g) { g.v0sq = halo * 0.9f * (g.coreM + g.starM); g.rc2 = std::pow(3.2f * g.hD, 2.0f); };
    switch (scenario) {
    default:
    case Collision: {
        Gal a, b;
        const float r0 = 3.4f; const float sgn = r.u() < 0.5f ? -1.0f : 1.0f;
        const float vr = 0.22f + 0.16f * r.u(), vt = (0.42f + 0.13f * r.u()) * sgn;
        a.p[0] = r0 / 2; a.v[0] = -vr / 2; a.v[1] = vt / 2;
        b.p[0] = -r0 / 2; b.v[0] = vr / 2; b.v[1] = -vt / 2;
        { const float tilt = 0.25f + 0.5f * r.u(), az = r.u() * kTau, spin = r.u() * kTau; Orient(a.R, tilt, az, spin, (int)sgn); }
        { const float tilt = 0.4f + 2.0f * r.u(), az = r.u() * kTau, spin = r.u() * kTau; Orient(b.R, tilt, az, spin, 1); }
        a.galT = 0.25f; b.galT = 0.95f; a.starM = b.starM = 0.55f;
        addHalo(a); addHalo(b);
        gals = { a, b }; viewRadius = 4.0f;
        break; }
    case Minor: {
        Gal a, s;
        a.coreM = 1.0f; a.starM = 0.7f; a.hD = 0.36f; a.aB = 0.15f; a.rMax = 2.0f; a.wM = a.wT = 0.78f; a.galT = 0.25f;
        s.coreM = 0.2f; s.starM = 0.12f; s.hD = 0.13f; s.aB = 0.06f; s.rMax = 0.7f; s.wM = s.wT = 0.22f; s.galT = 0.95f; s.bulgeFrac = 0.3f; s.armAmp = 0.3f;
        const float ph = r.u() * kTau, d = 4.6f;
        s.p[0] = d * std::cos(ph); s.p[1] = d * std::sin(ph); s.p[2] = 0.8f + r.u() * 0.8f;
        const float sp = 0.36f, ofs = 0.07f + 0.05f * r.u();
        s.v[0] = -sp * std::cos(ph) - ofs * std::sin(ph); s.v[1] = -sp * std::sin(ph) + ofs * std::cos(ph); s.v[2] = -0.04f;
        Orient(a.R, 0.15f + 0.25f * r.u(), r.u() * kTau, r.u() * kTau, 1);
        Orient(s.R, 0.8f + 1.2f * r.u(), r.u() * kTau, r.u() * kTau, 1);
        addHalo(a); addHalo(s);
        gals = { a, s }; viewRadius = 4.5f;
        break; }
    case Triple: {
        Gal g[3];
        const float coreM[3] = { 0.8f, 0.65f, 0.5f }, starM[3] = { 0.45f, 0.36f, 0.3f }, hD[3] = { 0.3f, 0.26f, 0.22f }, w[3] = { 0.4f, 0.33f, 0.27f }, gt[3] = { 0.2f, 0.55f, 0.95f };
        const float ph0 = r.u() * kTau, R0 = 3.0f, v0 = 0.30f;
        for (int i = 0; i < 3; ++i) {
            g[i].coreM = coreM[i]; g[i].starM = starM[i]; g[i].hD = hD[i]; g[i].aB = hD[i] * 0.44f; g[i].rMax = 1.6f; g[i].wM = g[i].wT = w[i]; g[i].galT = gt[i];
            const float a = ph0 + i * kTau / 3.0f;
            g[i].p[0] = R0 * std::cos(a); g[i].p[1] = R0 * std::sin(a); g[i].p[2] = (r.u() - 0.5f) * 0.8f;
            g[i].v[0] = -v0 * std::sin(a) - 0.05f * std::cos(a); g[i].v[1] = v0 * std::cos(a) - 0.05f * std::sin(a);
            Orient(g[i].R, 0.2f + 1.6f * r.u(), r.u() * kTau, r.u() * kTau, r.u() < 0.5f ? 1 : -1);
            addHalo(g[i]);
            gals.push_back(g[i]);
        }
        viewRadius = 5.0f;
        break; }
    case Spiral: {
        Gal a, c;
        a.coreM = 0.8f; a.starM = 1.0f; a.hD = 0.38f; a.aB = 0.12f; a.rMax = 2.3f; a.bulgeFrac = 0.12f; a.armAmp = 0.9f; a.armWind = 2.2f; a.wM = a.wT = 0.97f; a.galT = 0.25f; a.disp = 0.045f;
        c.coreM = 0.1f; c.starM = 0.03f; c.hD = 0.07f; c.aB = 0.03f; c.rMax = 0.35f; c.wM = c.wT = 0.03f; c.galT = 0.95f; c.armAmp = 0.0f; c.disp = 0.1f;
        const float ph = r.u() * kTau, d = 4.4f, vc = std::sqrt((a.coreM + a.starM) / d) * 0.85f;
        c.p[0] = d * std::cos(ph); c.p[1] = d * std::sin(ph); c.p[2] = 0.2f;
        c.v[0] = -vc * std::sin(ph); c.v[1] = vc * std::cos(ph);
        Orient(a.R, 0.0f, 0.0f, r.u() * kTau, 1);
        Orient(c.R, 0.0f, 0.0f, r.u() * kTau, 1);
        addHalo(a); addHalo(c);
        gals = { a, c }; viewRadius = 3.2f;
        break; }
    case Cluster: {
        Gal g; g.kind = 1; g.coreM = 0; g.starM = 1.0f; g.hD = 0.5f; g.rMax = 3.0f; g.galT = 0.35f;
        gals = { g }; viewRadius = 1.5f;
        break; }
    case Solar: {
        Gal g; g.kind = 2; g.coreM = 1.0f; g.starM = 0.0002f; g.aB = 0.14f; g.rMax = 2.4f; g.galT = 0.5f;
        gals = { g }; viewRadius = 2.0f;
        break; }
    }
}

const float kPlanetR[8] = { 0.42f, 0.65f, 0.9f, 1.2f, 1.55f, 1.9f, 2.25f, 2.55f };
const float kPlanetM[8] = { 2e-5f, 6e-5f, 8e-5f, 3e-5f, 1.2e-3f, 5e-4f, 2e-4f, 2e-4f };

// One star in the galaxy's local frame. Returns the type and fills local[6] = x,y,z,vx,vy,vz, and mass for massive ones.
int MakeStar(const Gal& g, float eps2, bool massive, int k, int massiveCount, Rng& r, float* l, float& mass)
{
    int type = Disc;
    mass = 0;
    if (g.kind == 0) {
        auto vc2 = [&](float rr) {
            const float r2 = rr * rr;
            const float Fd = 1 - (1 + rr / g.hD) * std::exp(-rr / g.hD);
            const float Fb = r2 * rr / std::pow(r2 + g.aB * g.aB, 1.5f);
            return (g.coreM + g.starM * (0.78f * Fd + 0.22f * Fb)) * r2 / std::pow(r2 + eps2, 1.5f) + g.v0sq * r2 / (r2 + g.rc2);
        };
        if (massive && k == 0) { std::memset(l, 0, 6 * sizeof(float)); mass = g.coreM; return Hidden; }
        if (massive) mass = g.starM / std::max(1, massiveCount - 1);
        if (r.u() < g.bulgeFrac) {
            type = Bulge;
            float rr; do { rr = g.aB / std::sqrt(std::pow(r.u() + 1e-6f, -2.0f / 3.0f) - 1.0f); } while (rr > 7.0f * g.aB);
            const float cz = 2 * r.u() - 1, ph = r.u() * kTau, sz = std::sqrt(std::max(0.0f, 1 - cz * cz));
            const float x = rr * sz * std::cos(ph), y = rr * sz * std::sin(ph), z = rr * cz;
            const float v = std::sqrt(vc2(rr)), s = 0.42f * v, rxy = std::max(rr * sz, 1e-3f);
            l[0] = x; l[1] = y; l[2] = z;
            l[3] = s * r.gauss() - 0.35f * v * y / rxy * sz; l[4] = s * r.gauss() + 0.35f * v * x / rxy * sz; l[5] = s * r.gauss();
        } else {
            float rr, th;
            const float rmin = std::min(0.05f, g.hD * 0.2f);
            do { rr = -g.hD * (std::log(r.u() + 1e-9f) + std::log(r.u() + 1e-9f)); } while (rr > g.rMax || rr < rmin);
            const float phi = -g.armWind * std::log(1 + rr / (0.56f * g.hD));
            const float amp = std::min(g.armAmp, 0.97f);
            do { th = r.u() * kTau; } while (r.u() > (1 + amp * std::cos(2 * (th - phi))) / (1 + amp));
            const float v = std::sqrt(vc2(rr)), vrad = r.gauss() * g.disp * v, vtan = v * (1 + r.gauss() * 0.04f);
            l[0] = rr * std::cos(th); l[1] = rr * std::sin(th); l[2] = r.gauss() * 0.02f * (1 + 1.5f * rr) * (g.hD / 0.32f);
            l[3] = vrad * std::cos(th) - vtan * std::sin(th); l[4] = vrad * std::sin(th) + vtan * std::cos(th); l[5] = r.gauss() * 0.03f * v;
        }
        return type;
    }
    if (g.kind == 1) {   // Plummer sphere, isotropic velocities (Aarseth rejection)
        if (massive) {
            const float al = 2.35f, mmax = 30.0f;
            const float u = r.u();
            const float m = std::pow(1 - u * (1 - std::pow(mmax, 1 - al)), 1.0f / (1 - al));   // inverse CDF of m^-al on [1, mmax]
            const float mean = (1 - al) / (2 - al) * (std::pow(mmax, 2 - al) - 1) / (std::pow(mmax, 1 - al) - 1);
            mass = g.starM * m / (mean * std::max(1, massiveCount));
        }
        const float a = g.hD;
        float rr; do { rr = a / std::sqrt(std::pow(r.u() + 1e-6f, -2.0f / 3.0f) - 1.0f); } while (rr > g.rMax);
        float cz = 2 * r.u() - 1, ph = r.u() * kTau, sz = std::sqrt(std::max(0.0f, 1 - cz * cz));
        l[0] = rr * sz * std::cos(ph); l[1] = rr * sz * std::sin(ph); l[2] = rr * cz;
        float q, gq; do { q = r.u(); gq = r.u() * 0.1f; } while (gq > q * q * std::pow(1 - q * q, 3.5f));
        const float ve = std::sqrt(2 * g.starM / std::sqrt(rr * rr + a * a)), sp = q * ve * 0.95f;
        cz = 2 * r.u() - 1; ph = r.u() * kTau; sz = std::sqrt(std::max(0.0f, 1 - cz * cz));
        l[3] = sp * sz * std::cos(ph); l[4] = sp * sz * std::sin(ph); l[5] = sp * cz;
        return Disc;
    }
    // kind 2: Keplerian disc around a sun
    if (massive && k == 0) { std::memset(l, 0, 6 * sizeof(float)); mass = g.coreM; return Sun; }
    if (massive && k <= 8) {
        const int pi = k - 1; mass = kPlanetM[pi];
        const float rr = kPlanetR[pi] * (1 + 0.02f * r.gauss()), th = r.u() * kTau, v = std::sqrt(g.coreM * rr * rr / std::pow(rr * rr + eps2, 1.5f));
        l[0] = rr * std::cos(th); l[1] = rr * std::sin(th); l[2] = 0;
        l[3] = -v * std::sin(th); l[4] = v * std::cos(th); l[5] = 0;
        return Planet;
    }
    if (massive) mass = g.starM / std::max(1, massiveCount - 9);
    const float rin = g.aB, rout = g.rMax;
    const float rr = rin + r.u() * (rout - rin), th = r.u() * kTau;
    const float vc = std::sqrt(g.coreM * rr * rr / std::pow(rr * rr + eps2, 1.5f));
    const float vrad = r.gauss() * 0.015f * vc, vtan = vc * (1 + r.gauss() * 0.015f);
    l[0] = rr * std::cos(th); l[1] = rr * std::sin(th); l[2] = r.gauss() * 0.012f * rr;
    l[3] = vrad * std::cos(th) - vtan * std::sin(th); l[4] = vrad * std::sin(th) + vtan * std::cos(th); l[5] = r.gauss() * 0.008f * vc;
    return Disc;
}

} // namespace

const Preset& GetPreset(int i) { return kPresets[std::clamp(i, 0, (int)kScenarioCount - 1)]; }
int FindPreset(const char* key)
{
    for (int i = 0; i < kScenarioCount; ++i) if (std::strcmp(key, kPresets[i].key) == 0) return i;
    return -1;
}

void Generate(const Params& P, Result& out)
{
    Rng r0(P.seed * 2654435761u + 12345u);
    std::vector<Gal> gals;
    float viewR = 4.0f;
    Build(std::clamp(P.scenario, 0, (int)kScenarioCount - 1), r0, P.halo, gals, viewR);
    const int nG = (int)gals.size();
    const int M = std::max(256, P.massive & ~255), N = std::max(M, P.total);
    const float eps2 = P.eps * P.eps;

    // How many massive bodies / tracers each galaxy gets.
    int mc[4] = {}, ms[4] = {}, tc[4] = {}, ts[4] = {};
    float wm = 0, wt = 0;
    for (const Gal& g : gals) { wm += g.wM; wt += g.wT; }
    int usedM = 0, usedT = 0;
    for (int g = 1; g < nG; ++g) {
        mc[g] = std::max(g == 0 ? 1 : 24, (int)(M * gals[g].wM / wm));
        tc[g] = (int)((int64_t)(N - M) * gals[g].wT / wt);
        usedM += mc[g]; usedT += tc[g];
    }
    mc[0] = M - usedM; tc[0] = (N - M) - usedT;
    for (int g = 0, a = 0, b = 0; g < nG; ++g) { ms[g] = a; ts[g] = b; a += mc[g]; b += tc[g]; }

    out.N = N; out.M = M; out.nGal = nG;
    out.pos.assign(N, F4{}); out.vel.assign(N, F4{});
    out.viewRadius = viewR;
    out.brightMul = P.scenario == Cluster ? 0.7f : (P.scenario == Solar ? 3.0f : 1.0f);

    const unsigned hw = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    const int block = 1 << 14, nBlocks = (N + block - 1) / block;
    std::atomic<int> next{ 0 };
    auto work = [&]() {
        for (;;) {
            const int b = next.fetch_add(1);
            if (b >= nBlocks) return;
            Rng r(P.seed * 0x9E3779B1u + (uint32_t)(b + 1) * 0x85EBCA6Bu);
            const int i1 = std::min(N, (b + 1) * block);
            for (int i = b * block; i < i1; ++i) {
                int g = 0, k;
                const bool massive = i < M;
                if (massive) { while (g + 1 < nG && i >= ms[g + 1]) ++g; k = i - ms[g]; }
                else { while (g + 1 < nG && (i - M) >= ts[g + 1]) ++g; k = i - M - ts[g]; }
                const Gal& G = gals[g];
                float l[6], mass;
                const int type = MakeStar(G, eps2, massive, k, mc[g], r, l, mass);
                const float* R = G.R;
                F4& p = out.pos[i]; F4& v = out.vel[i];
                p.x = R[0] * l[0] + R[1] * l[1] + R[2] * l[2] + G.p[0];
                p.y = R[3] * l[0] + R[4] * l[1] + R[5] * l[2] + G.p[1];
                p.z = R[6] * l[0] + R[7] * l[1] + R[8] * l[2] + G.p[2];
                p.w = mass;
                v.x = R[0] * l[3] + R[1] * l[4] + R[2] * l[5] + G.v[0];
                v.y = R[3] * l[3] + R[4] * l[4] + R[5] * l[5] + G.v[1];
                v.z = R[6] * l[3] + R[7] * l[4] + R[8] * l[5] + G.v[2];
                v.w = (float)(g * 8 + type) + r.u() * 0.999f;
            }
        }
    };
    std::vector<std::thread> th;
    for (unsigned t = 1; t < hw; ++t) th.emplace_back(work);
    work();
    for (auto& t : th) t.join();

    // Centre of mass frame (massive bodies only), so the system doesn't drift off screen.
    double cm[3] = {}, cv[3] = {}, mt = 0, mStarSum = 0; int mStars = 0;
    for (int i = 0; i < M; ++i) {
        const F4 &p = out.pos[i], &v = out.vel[i];
        cm[0] += p.w * p.x; cm[1] += p.w * p.y; cm[2] += p.w * p.z;
        cv[0] += p.w * v.x; cv[1] += p.w * v.y; cv[2] += p.w * v.z; mt += p.w;
        const int ty = (int)v.w & 7;
        if (ty == Bulge || ty == Disc) { mStarSum += p.w; ++mStars; }
    }
    if (mt > 0) for (int c = 0; c < 3; ++c) { cm[c] /= mt; cv[c] /= mt; }
    for (int i = 0; i < N; ++i) {
        out.pos[i].x -= (float)cm[0]; out.pos[i].y -= (float)cm[1]; out.pos[i].z -= (float)cm[2];
        out.vel[i].x -= (float)cv[0]; out.vel[i].y -= (float)cv[1]; out.vel[i].z -= (float)cv[2];
    }
    out.massRef = mStarSum > 0 ? (float)(mStars / mStarSum) : 1.0f;

    out.nCores = 0;
    for (int g = 0; g < nG; ++g) {
        out.galT[g] = gals[g].galT;
        out.haloV2[g] = gals[g].kind == 0 ? gals[g].v0sq : 0.0f;
        out.haloRc2[g] = gals[g].rc2;
        out.cores[g] = (uint32_t)ms[g];
        if (gals[g].kind == 0) out.nCores = g + 1;
    }
    if (P.halo <= 0.0f) out.nCores = 0;
}

} // namespace GalaxyIC
