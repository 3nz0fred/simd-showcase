#pragma once
// Shared CPU kernel interface for the Black Hole relativistic geodesic ray tracer.
// Included by blackhole.cpp as well as the per-ISA translation units (scalar, AVX2, AVX-512),
// so this header intentionally includes NO STL headers (ODR safety across /arch flags).
#include <stdint.h>

namespace BlackHoleK {

struct Job {
    uint32_t* outRgba = nullptr;   // W x H RGBA8 output (R in low byte)
    int w = 0, h = 0;
    int tileSize = 16;             // pixels per tile side (16 keeps AVX-512 width aligned cleanly)
    int tilesX = 0, tilesY = 0;

    // Camera basis (world coordinates, G = c = M = 1)
    float camPos[3] = {};
    float camRight[3] = {};
    float camUp[3] = {};
    float camForward[3] = {};
    float safeCx = 0.5f, safeCy = 0.5f;   // unobscured canvas center in [0..1] UV
    float tanHalfFov = 0.5f;
    float aspect = 1.7777f;

    // Black hole & disc physics
    float spin = 0.96f;            // Kerr a/M in [-0.99, +0.99]
    float rHorizon = 1.28f;        // M + sqrt(M^2 - a^2)
    float rCapture = 1.32f;        // horizon capture radius (tiny margin)
    float rIsco = 1.84f;           // Kerr equatorial ISCO
    float rOut = 16.0f;            // accretion disc outer radius
    float rEscape = 50.0f;         // sky escape radius
    int maxSteps = 128;

    // Look & animation
    float time = 0.0f;
    float orbitSpeed = 1.0f;
    float discDensity = 1.0f;
    float turbStrength = 1.0f;
    float dopplerStrength = 1.0f;
    float glowStrength = 0.95f;
    float starStrength = 1.0f;
    float exposure = 1.15f;
    int useBlackbody = 1;          // 1 = Planckian blackbody, 0 = palette LUT

    // Palette LUT (256 entries, linear-ish RGB)
    float palR[256] = {};
    float palG[256] = {};
    float palB[256] = {};
};

using TraceTileFn = void (*)(const Job& job, int tileX, int tileY);

void TraceTileScalar(const Job& job, int tileX, int tileY);
void TraceTileAvx2(const Job& job, int tileX, int tileY);
void TraceTileAvx512(const Job& job, int tileX, int tileY);

} // namespace BlackHoleK
