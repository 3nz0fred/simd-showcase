#include "vis_pack.h"

namespace {
const VisPackSceneDesc kModernDescs[ModernVisPack::kCount] = {
    { "Audio Ferrofluid Core",    "Metallic magnetic liquid sphere erupting in PBR spikes.", "rays",      "FF", 0xFFCCCCDD, VisCategory::Modern },
    { "Chladni Cymatics Plate",   "Resonant nodal sand geometry driven by dominant FFT modes.", "particles", "CH", 0xFF66DDFF, VisCategory::Modern },
    { "Navier-Stokes Neon Ink",   "Real-time 2D incompressible fluid with iridescent dye jets.", "cells",    "NS", 0xFFFF88CC, VisCategory::Modern },
    { "Curl-Noise Galaxy Swarm",  "3D divergence-free curl-noise particle filaments.", "particles", "CN", 0xFFFFAA66, VisCategory::Modern },
    { "Volumetric Aurora",        "Raymarched northern lights curtains & bass god rays.", "rays",      "AU", 0xFF88FFAA, VisCategory::Modern },
    { "Synthwave Cyber Horizon",  "Infinite neon wireframe canyon extruded by live spectrum.", "rays", "SW", 0xFFFF66CC, VisCategory::Modern },
    { "Reaction-Diffusion Coral", "Live Gray-Scott Turing morphogenesis embossed in 3D.", "cells",    "RD", 0xFF88EEFF, VisCategory::Modern },
    { "Liquid-Glass Metaballs",   "Refractive chromatic-dispersion 3D SDF glass droplets.", "rays",   "LG", 0xFFEECCFF, VisCategory::Modern },
    { "Bioluminescent Jellyfish", "Glowing abyssal jellyfish pulsing with silk tentacles.", "rays",   "BJ", 0xFFFFBB88, VisCategory::Modern },
    { "Crystal Audio Cathedral",  "Mirrored glass prisms & neon ribs dancing to spectrum.", "rays",   "CC", 0xFFAAEEFF, VisCategory::Modern },
};
} // namespace

struct ModernVisPack::Impl {};
const VisPackSceneDesc& ModernVisPack::Desc(int idx) { return kModernDescs[idx < 0 ? 0 : (idx >= kCount ? kCount - 1 : idx)]; }
ModernVisPack::ModernVisPack() = default;
ModernVisPack::~ModernVisPack() = default;
bool ModernVisPack::Init(ID3D11Device*, ID3D11DeviceContext*) { return true; }
void ModernVisPack::Shutdown() {}
double ModernVisPack::Render(int, const VisPackFrame&, int, int, ID3D11UnorderedAccessView*, ID3D11ShaderResourceView*) { return 0.0; }
bool ModernVisPack::Ok() const { return true; }
const char* ModernVisPack::Error() const { return ""; }
