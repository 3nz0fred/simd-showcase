#pragma once
// Galaxy Collider: initial-condition generator (CPU, multi-threaded). Pure data in, pure data out; no GPU.
#include <cstdint>
#include <vector>

namespace GalaxyIC {

struct F4 { float x, y, z, w; };

enum Scenario { Collision, Minor, Triple, Spiral, Cluster, Solar, Antennae, Mice, kScenarioCount };

struct Preset {
    const char* key;      // --demoarg=scenario=<key>
    const char* name;     // button label
    const char* blurb;    // tooltip
    float eps;            // suggested softening
    float speed;          // suggested time-step scale
    int subs;             // suggested steps per frame
    float camDist, camPitch;
    bool halo;            // dark halo makes sense here
};
const Preset& GetPreset(int i);
int FindPreset(const char* key);     // -1 when unknown

struct Params {
    int scenario = Collision;
    int massive = 4096;               // multiple of 256
    int total = 4096 + 150000;        // massive + tracers
    float halo = 0.4f;                // dark-matter halo strength 0..1.5 (0 = off)
    uint32_t seed = 1;
    float eps = 0.06f;                // softening used to compute circular speeds
};

struct Result {
    std::vector<F4> pos;              // xyz, mass (0 for tracers)
    std::vector<F4> vel;              // xyz, tag = galaxy*8 + type + random fraction
    int N = 0, M = 0;
    int nGal = 1;
    int nCores = 0;                   // galaxies with a halo-carrying core body
    uint32_t cores[4] = {};           // index of each galaxy's core body
    float haloV2[4] = {};             // halo v0^2 per galaxy
    float haloRc2[4] = {};            // halo core radius^2 per galaxy
    float haloRt2[4] = {};            // halo truncation radius^2 per galaxy
    float galT[4] = {};               // palette position per galaxy for "population" colouring
    float massRef = 1.0f;             // 1 / mean star mass (massive stars), for brightness scaling
    float viewRadius = 4.0f;
    float brightMul = 1.0f;           // per-scenario star brightness trim          // suggested camera distance scale
};

// Generates one complete initial state. Blocks until done (uses several threads); call from a worker.
void Generate(const Params& p, Result& out);

} // namespace GalaxyIC
