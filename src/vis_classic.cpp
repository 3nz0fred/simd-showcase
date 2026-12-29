#include "vis_pack.h"

namespace {
const VisPackSceneDesc kClassicDescs[ClassicVisPack::kCount] = {
    { "Phosphor XY Lissajous", "CRT stereo XY oscilloscope with phosphor persistence.", "samples", "XY", 0xFF88FF66, VisCategory::Classic },
    { "MilkDrop Warp Deck",    "Per-pixel feedback warp field with neon waveform ribbons.", "pixels",  "MD", 0xFFFF88DD, VisCategory::Classic },
    { "Geiss Liquid Fire",     "Spreading plasma fire radiating from a central waveform.", "pixels",  "GF", 0xFF44AAFF, VisCategory::Classic },
    { "G-Force FlowField",     "Mathematical vector-field advection with morphing wavescapes.", "pixels", "FL", 0xFFFFCC44, VisCategory::Classic },
    { "Alchemy Ribbon Prism",  "Kaleidoscopic silk ribbons pulsing in mirrored radial bursts.", "pixels", "AL", 0xFFFF77AA, VisCategory::Classic },
    { "Magnetosphere",         "Magnetic dust swarming along 3D dipole field lines.", "particles", "MG", 0xFFFFBB66, VisCategory::Classic },
    { "Rack 64-Band LED",      "Studio 64-band segmented LED analyzer with peak-hold caps.", "bands", "EQ", 0xFF66EE88, VisCategory::Classic },
    { "Amiga Copper & Sine",   "Classic demoscene copper bars, plasma grids and starfield.", "pixels", "AM", 0xFF66DDFF, VisCategory::Classic },
    { "Spectrogram Waterfall", "Scrolling 3D isometric sonogram ridge terrain.", "rays", "WF", 0xFFDDAAFF, VisCategory::Classic },
    { "Psykedelia Mandala",    "Concentric kaleidoscopic oil-film rings expanding on beat.", "pixels", "PM", 0xFF88CCFF, VisCategory::Classic },
};
} // namespace

struct ClassicVisPack::Impl {};
const VisPackSceneDesc& ClassicVisPack::Desc(int idx) { return kClassicDescs[idx < 0 ? 0 : (idx >= kCount ? kCount - 1 : idx)]; }
ClassicVisPack::ClassicVisPack() = default;
ClassicVisPack::~ClassicVisPack() = default;
bool ClassicVisPack::Init(ID3D11Device*, ID3D11DeviceContext*) { return true; }
void ClassicVisPack::Shutdown() {}
double ClassicVisPack::Render(int, const VisPackFrame&, int, int, ID3D11UnorderedAccessView*, ID3D11ShaderResourceView*) { return 0.0; }
bool ClassicVisPack::Ok() const { return true; }
const char* ClassicVisPack::Error() const { return ""; }
