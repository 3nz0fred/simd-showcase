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
    float hD = 0.32f, aB = 0.14f, rMax = 1.9f, bulgeFrac = 0.12f, armAmp = 0.55f, armWind = 2.4f;
    float wM = 1, wT = 1;          // share of massive bodies / tracers
    float p[3] = {}, v[3] = {};    // bulk position and velocity
    float R[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    float v0sq = 0, rc2 = 1.44f;   // dark halo ...
    float rt2 = 1e12f;             // ... truncated at sqrt(rt2): beyond it the halo pulls like a point mass
    float galT = 0.25f;
    float Q = 1.2f;                // Toomre Q of the massive disc stars (how warm the disc is)
    float rInner = 0.25f;          // inner edge of the stellar disc, in scale lengths (the bulge fills the hole)
};

// Rotation curve of one disc galaxy, measured from the softened forces its own bodies will actually feel.
struct Curve {
    static constexpr int kN = 64;
    float dr = 0;
    float vc[kN] = {}, omega[kN] = {}, kappa[kN] = {}, sigma[kN] = {};   // circular speed, frequencies, surface density
    static float At(const float* t, float x)
    {
        if (!(x >= 0.0f)) x = 0.0f;
        x = std::clamp(x, 0.0f, (float)(kN - 1));
        const int i = std::clamp((int)x, 0, kN - 2);
        return t[i] + (t[i + 1] - t[i]) * (x - (float)i);
    }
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
    { "collision", "Galaxy collision", "Two spiral galaxies, each with a dark core, bulge and disc, fall into each other and throw out tidal tails.", 0.07f, 1.0f, 2, 8.5f, 0.75f, true },
    { "minor", "Minor merger", "A small satellite galaxy plunges through the middle of a big one: it is shredded into a stream while the big disc rings and warps.", 0.06f, 1.0f, 2, 7.0f, 0.8f, true },
    { "triple", "Triple collision", "Three galaxies on a collapsing triangular orbit: a chaotic dance that ends in a single merged remnant.", 0.07f, 1.0f, 2, 10.0f, 0.8f, true },
    { "spiral", "Grand-design spiral", "One thick-hearted disc galaxy with a small companion whose tides drive two clean spiral arms. A stable disc: watch the arms wind.", 0.07f, 1.0f, 2, 6.0f, 1.0f, true },
    { "cluster", "Globular cluster", "A Plummer sphere of stars with a mass spectrum. Heavy stars sink to the centre (mass segregation) and the core contracts.", 0.02f, 0.6f, 3, 2.8f, 0.5f, false },
    { "solar", "Solar-system disc", "A protoplanetary disc of dust around a star with eight planets: the planets carve gaps and spiral wakes in real time.", 0.01f, 0.7f, 3, 3.6f, 0.85f, false },
    { "antennae", "The Antennae", "Toomre & Toomre's 1972 model of NGC 4038/39: two equal discs tilted 60 degrees pass each other (e = 0.5) and fling out two long, crossing tails. No dark halo.", 0.08f, 1.0f, 1, 10.0f, 1.2f, false },
    { "mice", "The Mice", "Toomre & Toomre's 1972 model of NGC 4676: discs tilted 15 and 60 degrees on an e = 0.6 orbit grow a straight narrow tail and a curved one. No dark halo.", 0.08f, 1.0f, 1, 11.0f, 1.25f, false },
};

// Two equal galaxies set up the way Toomre & Toomre (1972) did: a bound orbit of eccentricity e and pericentre
// distance rp in the xy plane, and for each disc its inclination to that plane and the argument of pericentre
// (angle in the orbit, along the direction of motion, from the disc's ascending node to the closest approach).
void Encounter(Gal& a, Gal& b, float e, float rp, float start, float incA, float omA, float incB, float omB)
{
    constexpr float kDeg = kTau / 360.0f;
    const float mA = a.coreM + a.starM, mB = b.coreM + b.starM, M = mA + mB;
    const float p = rp * (1 + e), nu = -std::acos(std::clamp((p / start - 1) / e, -1.0f, 1.0f));   // inbound
    const float x = start * std::cos(nu), y = start * std::sin(nu), k = std::sqrt(M / p);
    const float vx = -k * std::sin(nu), vy = k * (e + std::cos(nu));
    a.p[0] = -x * mB / M; a.p[1] = -y * mB / M; a.v[0] = -vx * mB / M; a.v[1] = -vy * mB / M;
    b.p[0] = x * mA / M;  b.p[1] = y * mA / M;  b.v[0] = vx * mA / M;  b.v[1] = vy * mA / M;
    auto disc = [&](Gal& g, float inc, float om, float periAngle) {   // periAngle: where this disc's companion is closest
        const float node = periAngle - om * kDeg, i = inc * kDeg;
        const float N[3] = { std::cos(node), std::sin(node), 0 }, T[2] = { -std::sin(node), std::cos(node) };
        const float n[3] = { T[0] * std::sin(i), T[1] * std::sin(i), std::cos(i) };   // spin axis
        const float m[3] = { n[1] * N[2] - n[2] * N[1], n[2] * N[0] - n[0] * N[2], n[0] * N[1] - n[1] * N[0] };
        for (int c = 0; c < 3; ++c) { g.R[c * 3] = N[c]; g.R[c * 3 + 1] = m[c]; g.R[c * 3 + 2] = n[c]; }
    };
    disc(a, incA, omA, 0.0f);
    disc(b, incB, omB, kTau * 0.5f);
}

void Build(int scenario, Rng& r, float halo, std::vector<Gal>& gals, float& viewRadius)
{
    gals.clear();
    auto addHalo = [&](Gal& g) {
        g.v0sq = halo * 0.9f * (g.coreM + g.starM); g.rc2 = std::pow(3.2f * g.hD, 2.0f);
        g.rt2 = std::pow(1.15f * g.rMax, 2.0f);   // truncated just outside the disc, so tides can still pull tails out
    };
    switch (scenario) {
    default:
    case Collision: {
        Gal a, b;
        const float r0 = 3.4f; const float sgn = r.u() < 0.5f ? -1.0f : 1.0f;
        // A wider pass than a head-on plunge, so the discs survive the first encounter long enough to grow tails.
        const float vr = 0.22f + 0.14f * r.u(), vt = (0.66f + 0.16f * r.u()) * sgn;
        a.p[0] = r0 / 2; a.v[0] = -vr / 2; a.v[1] = vt / 2;
        b.p[0] = -r0 / 2; b.v[0] = vr / 2; b.v[1] = -vt / 2;
        { const float tilt = 0.25f + 0.5f * r.u(), az = r.u() * kTau, spin = r.u() * kTau; Orient(a.R, tilt, az, spin, (int)sgn); }
        { const float tilt = 0.4f + 2.0f * r.u(), az = r.u() * kTau, spin = r.u() * kTau; Orient(b.R, tilt, az, spin, 1); }
        a.galT = 0.25f; b.galT = 0.95f; a.coreM = b.coreM = 1.2f; a.starM = b.starM = 0.35f;   // light discs heat less
        addHalo(a); addHalo(b);
        gals = { a, b }; viewRadius = 4.0f;
        break; }
    case Minor: {
        Gal a, s;
        a.coreM = 1.3f; a.starM = 0.4f; a.hD = 0.36f; a.aB = 0.15f; a.rMax = 2.0f; a.wM = a.wT = 0.78f; a.galT = 0.25f;
        s.coreM = 0.24f; s.starM = 0.08f; s.hD = 0.13f; s.aB = 0.06f; s.rMax = 0.7f; s.wM = s.wT = 0.22f; s.galT = 0.95f; s.bulgeFrac = 0.3f; s.armAmp = 0.3f;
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
        const float coreM[3] = { 0.98f, 0.79f, 0.62f }, starM[3] = { 0.27f, 0.22f, 0.18f }, hD[3] = { 0.3f, 0.26f, 0.22f }, w[3] = { 0.4f, 0.33f, 0.27f }, gt[3] = { 0.2f, 0.55f, 0.95f };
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
        a.coreM = 1.2f; a.starM = 0.6f; a.hD = 0.38f; a.aB = 0.12f; a.rMax = 2.3f; a.bulgeFrac = 0.12f; a.armAmp = 0.9f; a.armWind = 2.2f; a.wM = a.wT = 0.97f; a.galT = 0.25f;
        c.coreM = 0.1f; c.starM = 0.03f; c.hD = 0.07f; c.aB = 0.03f; c.rMax = 0.35f; c.wM = c.wT = 0.03f; c.galT = 0.95f; c.armAmp = 0.0f; c.Q = 1.5f;
        const float ph = r.u() * kTau, d = 4.4f, vc = std::sqrt((a.coreM + a.starM) / d) * 0.85f;
        c.p[0] = d * std::cos(ph); c.p[1] = d * std::sin(ph); c.p[2] = 0.2f;
        c.v[0] = -vc * std::sin(ph); c.v[1] = vc * std::cos(ph);
        Orient(a.R, 0.0f, 0.0f, r.u() * kTau, 1);
        Orient(c.R, 0.0f, 0.0f, r.u() * kTau, 1);
        addHalo(a); addHalo(c);
        gals = { a, c }; viewRadius = 3.2f;
        break; }
    case Antennae:
    case Mice: {
        // Nearly all the mass sits in the core, as in the restricted three-body runs; the disc is a light,
        // cold sheet that reaches 0.75 (Antennae) or 0.7 (Mice) of the pericentre distance.
        Gal a;
        a.coreM = 1.35f; a.starM = 0.15f; a.hD = 1.3f; a.aB = 0.14f; a.rMax = 1.9f; a.bulgeFrac = 0.1f;
        a.armAmp = 0.25f; a.rInner = 0.08f;
        Gal b = a;
        a.galT = 0.25f; b.galT = 0.95f;
        if (scenario == Antennae) Encounter(a, b, 0.5f, a.rMax / 0.75f, 5.5f, 60, -30, 60, -30);
        else Encounter(a, b, 0.6f, a.rMax / 0.7f, 6.0f, 15, -90, 60, -90);
        gals = { a, b }; viewRadius = 4.0f;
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

// Radius and angle of one disc star: exponential surface density between the inner edge and rMax, with a
// two-armed logarithmic spiral modulation.
void DiscPoint(const Gal& g, Rng& r, float& rr, float& th)
{
    const float rmin = g.hD * g.rInner;
    do { rr = -g.hD * (std::log(r.u() + 1e-9f) + std::log(r.u() + 1e-9f)); } while (rr > g.rMax || rr < rmin);
    const float phi = -g.armWind * std::log(1 + rr / (0.56f * g.hD));
    const float amp = std::min(g.armAmp, 0.97f);
    do { th = r.u() * kTau; } while (r.u() > (1 + amp * std::cos(2 * (th - phi))) / (1 + amp));
}

void BulgePoint(const Gal& g, Rng& r, float& rr, float* x)
{
    do {
        const float u = std::clamp(r.u(), 1e-6f, 1.0f - 1e-6f);
        rr = g.aB / std::sqrt(std::max(1e-12f, std::pow(u, -2.0f / 3.0f) - 1.0f));
    } while (!(rr <= 7.0f * g.aB));
    const float cz = 2 * r.u() - 1, ph = r.u() * kTau, sz = std::sqrt(std::max(0.0f, 1 - cz * cz));
    x[0] = rr * sz * std::cos(ph); x[1] = rr * sz * std::sin(ph); x[2] = rr * cz;
}

// Circular speed against radius from the softened pull of the core, a sample of the stars and the halo.
Curve MakeCurve(const Gal& g, float eps2)
{
    constexpr int kS = 4096, kAz = 12;
    std::vector<float> s((size_t)kS * 3);
    Rng r(0x51A7u);   // fixed: the curve describes the galaxy, not one draw of it
    for (int i = 0; i < kS; ++i) {
        float rr, th, *x = &s[(size_t)i * 3];
        if (r.u() < g.bulgeFrac) BulgePoint(g, r, rr, x);
        else { DiscPoint(g, r, rr, th); x[0] = rr * std::cos(th); x[1] = rr * std::sin(th); x[2] = 0; }
    }
    Curve c;
    c.dr = g.rMax * 1.1f / (Curve::kN - 1);
    const float ms = g.starM / kS;
    float v2[Curve::kN] = {};
    for (int j = 1; j < Curve::kN; ++j) {
        const float R = c.dr * j;
        float sum = 0;
        for (int k = 0; k < kAz; ++k) {
            const float a = kTau * (k + 0.5f) / kAz, ux = std::cos(a), uy = std::sin(a);
            float in = 0;
            for (int i = 0; i < kS; ++i) {
                const float dx = s[(size_t)i * 3] - R * ux, dy = s[(size_t)i * 3 + 1] - R * uy, dz = s[(size_t)i * 3 + 2];
                const float d2 = dx * dx + dy * dy + dz * dz + eps2;
                in -= (dx * ux + dy * uy) / (d2 * std::sqrt(d2));
            }
            sum += in;
        }
        const float r2 = R * R, rt = std::min(r2, g.rt2);
        float halo = g.v0sq * r2 / (rt + g.rc2);
        if (r2 > g.rt2) halo *= std::sqrt(g.rt2) / R;
        v2[j] = std::max(0.0f, g.coreM * r2 / std::pow(r2 + eps2, 1.5f) + R * ms * sum / kAz + halo);
        c.vc[j] = std::sqrt(v2[j]);
        c.omega[j] = c.vc[j] / R;
    }
    c.omega[0] = c.omega[1];
    // Exponential surface density of the disc stars (the truncation is ignored).
    for (int j = 0; j < Curve::kN; ++j)
        c.sigma[j] = g.starM * (1 - g.bulgeFrac) / (kTau * g.hD * g.hD) * std::exp(-c.dr * j / g.hD);
    for (int j = 1; j < Curve::kN; ++j) {
        const int lo = std::max(1, j - 1), hi = std::min(Curve::kN - 1, j + 1);
        const float dO2 = (c.omega[hi] * c.omega[hi] - c.omega[lo] * c.omega[lo]) / ((hi - lo) * c.dr);
        c.kappa[j] = std::sqrt(std::max(c.omega[j] * c.omega[j], c.dr * j * dO2 + 4 * c.omega[j] * c.omega[j]));
    }
    c.kappa[0] = c.kappa[1];
    return c;
}

// One star in the galaxy's local frame. Returns the type and fills local[6] = x,y,z,vx,vy,vz, and mass for massive ones.
int MakeStar(const Gal& g, const Curve& curve, float eps2, bool massive, int k, int massiveCount, Rng& r, float* l, float& mass)
{
    int type = Disc;
    mass = 0;
    if (g.kind == 0) {
        if (massive && k == 0) { std::memset(l, 0, 6 * sizeof(float)); mass = g.coreM; return Hidden; }
        if (massive) mass = g.starM / std::max(1, massiveCount - 1);
        if (r.u() < g.bulgeFrac) {
            type = Bulge;
            float rr, x[3];
            BulgePoint(g, r, rr, x);
            const float v = Curve::At(curve.vc, rr / curve.dr), s = 0.42f * v;
            const float rxy = std::max(std::sqrt(x[0] * x[0] + x[1] * x[1]), 1e-3f), sz = rxy / std::max(rr, 1e-3f);
            l[0] = x[0]; l[1] = x[1]; l[2] = x[2];
            l[3] = s * r.gauss() - 0.35f * v * x[1] / rxy * sz; l[4] = s * r.gauss() + 0.35f * v * x[0] / rxy * sz; l[5] = s * r.gauss();
        } else {
            float rr, th;
            DiscPoint(g, r, rr, th);
            const float x = rr / curve.dr;
            const float v = Curve::At(curve.vc, x), om = Curve::At(curve.omega, x), kap = Curve::At(curve.kappa, x), sd = Curve::At(curve.sigma, x);
            // Radial dispersion for the wanted Toomre Q; the tracers (young stars, gas) are colder still,
            // which is what keeps the arms and tails sharp.
            float sr = std::min(g.Q * 3.36f * sd / std::max(kap, 1e-3f), 0.15f * v);
            if (!massive) sr *= 0.4f;
            const float st = sr * kap / std::max(2 * om, 1e-3f);
            const float z0 = 0.012f * (1 + rr) * (g.hD / 0.32f < 1 ? g.hD / 0.32f : 1.0f);
            const float nu = std::sqrt(om * om + kTau * sd / std::max(z0, std::sqrt(eps2)));
            const float vrad = r.gauss() * sr, vtan = v + r.gauss() * st;
            l[0] = rr * std::cos(th); l[1] = rr * std::sin(th); l[2] = r.gauss() * z0;
            l[3] = vrad * std::cos(th) - vtan * std::sin(th); l[4] = vrad * std::sin(th) + vtan * std::cos(th); l[5] = r.gauss() * z0 * nu;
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
        float rr;
        do {
            const float u = std::clamp(r.u(), 1e-6f, 1.0f - 1e-6f);
            rr = a / std::sqrt(std::max(1e-12f, std::pow(u, -2.0f / 3.0f) - 1.0f));
        } while (!(rr <= g.rMax));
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

    std::vector<Curve> curves((size_t)nG);
    for (int g = 0; g < nG; ++g) if (gals[g].kind == 0) curves[g] = MakeCurve(gals[g], eps2);

    out.N = N; out.M = M; out.nGal = nG;
    out.pos.assign(N, F4{}); out.vel.assign(N, F4{});
    out.viewRadius = viewR;
    out.brightMul = P.scenario == Cluster ? 5.0f : (P.scenario == Solar ? 3.0f : 1.0f);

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
                const int type = MakeStar(G, curves[g], eps2, massive, k, mc[g], r, l, mass);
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
        out.haloRt2[g] = gals[g].rt2;
        out.cores[g] = (uint32_t)ms[g];
        if (gals[g].kind == 0) out.nCores = g + 1;
    }
    if (P.halo <= 0.0f) out.nCores = 0;
}

} // namespace GalaxyIC
