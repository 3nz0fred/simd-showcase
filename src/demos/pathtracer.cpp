// Path Tracer demo: a progressive D3D11 compute path tracer over analytic scenes (spheres, planes, boxes,
// quads/discs as area lights, plus raymarched SDF fractals). Next-event estimation + MIS, GGX metals,
// dielectrics with Beer absorption and spectral dispersion, clearcoat, a physically-flavoured sun/sky,
// thin-lens depth of field, a-trous denoise, bloom and several tone mappers.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "demo.h"
#include "demo_gpu.h"
#include "demo_gpu12.h"
#include "demo_shaders.h"
#include "demo_ui.h"
#include "../glass_ui.h"

namespace {

constexpr float kPi = 3.14159265359f;

// ----------------------------------------------------------------------------------------- small math
struct V3 {
    float x = 0, y = 0, z = 0;
    V3() = default;
    V3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    V3 operator+(V3 o) const { return { x + o.x, y + o.y, z + o.z }; }
    V3 operator-(V3 o) const { return { x - o.x, y - o.y, z - o.z }; }
    V3 operator*(float s) const { return { x * s, y * s, z * s }; }
};
float Dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 Cross(V3 a, V3 b) { return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x }; }
float Len(V3 a) { return std::sqrt(Dot(a, a)); }
V3 Norm(V3 a) { const float l = Len(a); return l > 0 ? a * (1.0f / l) : a; }

// ----------------------------------------------------------------------------------------- scene objects
enum ObjType { kSphere = 0, kPlane, kBox, kQuad, kDisc, kSdf };

struct Obj {
    std::string name;
    int type = kSphere;
    V3 pos, a, b;          // sphere/box/sdf: centre; plane: point + normal in a; quad: corner + edges a, b; disc: centre + normal in a
    float w1 = 0;          // sphere radius, box rotation about Y, sdf scale
    float w2 = 0;          // disc radius, sdf kind (0 mandelbulb, 1 menger)
    float alb[3] = { 0.8f, 0.8f, 0.8f };
    float rough = 0.5f, metal = 0, ior = 1.5f, trans = 0, coat = 0, dens = 1, checker = 0;
    float emit[3] = { 1, 1, 1 };
    float estr = 0;
};

void SetMat(Obj& o, float r, float g, float b, float rough, float metal = 0, float coat = 0)
{
    o.alb[0] = r; o.alb[1] = g; o.alb[2] = b; o.rough = rough; o.metal = metal; o.coat = coat; o.trans = 0; o.estr = 0;
}
void SetGlass(Obj& o, float ior, float r, float g, float b, float dens, float rough = 0)
{
    o.alb[0] = r; o.alb[1] = g; o.alb[2] = b; o.ior = ior; o.dens = dens; o.rough = rough; o.trans = 1; o.metal = 0; o.coat = 0; o.estr = 0;
}
void SetEmit(Obj& o, float r, float g, float b, float s)
{
    o.emit[0] = r; o.emit[1] = g; o.emit[2] = b; o.estr = s; o.alb[0] = o.alb[1] = o.alb[2] = 0.05f; o.rough = 1; o.metal = 0; o.trans = 0; o.coat = 0;
}

struct Preset { const char* key; const char* glyph; const char* tip; };
constexpr int kPresetCount = 10;
const Preset kPresets[kPresetCount] = {
    { "matte", "Ma", "Matte: pure Lambertian diffuse." },
    { "chrome", "Ch", "Chrome: a polished mirror metal." },
    { "gold", "Au", "Gold: a slightly rough yellow metal." },
    { "copper", "Cu", "Copper: a warm, softly blurred metal." },
    { "glass", "Gl", "Glass: clear dielectric (IOR 1.5) with a faint tint." },
    { "diamond", "Di", "Diamond: IOR 2.42. Turn Dispersion up for rainbow fire." },
    { "plastic", "Pl", "Glossy red plastic: diffuse base with a clearcoat layer." },
    { "glow", "Lt", "Glow: turns the object into an area light." },
    { "frosted", "Fr", "Frosted glass: a rough dielectric that scatters transmitted light." },
    { "brushed", "Br", "Brushed metal: a rough aluminium-like conductor." },
};
void ApplyPreset(Obj& o, int p)
{
    switch (p) {
    case 0: SetMat(o, 0.82f, 0.82f, 0.88f, 0.9f); break;
    case 1: SetMat(o, 0.93f, 0.94f, 1.0f, 0.02f, 1); break;
    case 2: SetMat(o, 1.0f, 0.78f, 0.34f, 0.12f, 1); break;
    case 3: SetMat(o, 0.96f, 0.56f, 0.42f, 0.22f, 1); break;
    case 4: SetGlass(o, 1.5f, 0.90f, 0.96f, 0.98f, 1.0f); break;
    case 5: SetGlass(o, 2.42f, 1, 1, 1, 0.0f); break;
    case 6: SetMat(o, 0.9f, 0.1f, 0.16f, 0.35f, 0, 1); break;
    case 7: SetEmit(o, 0.3f, 0.9f, 1.0f, 8); break;
    case 8: SetGlass(o, 1.5f, 0.85f, 0.95f, 1.0f, 0.5f, 0.35f); break;
    default: SetMat(o, 0.8f, 0.82f, 0.85f, 0.45f, 1); break;
    }
}
int PresetByName(const std::string& s)
{
    std::string l = s; for (char& c : l) c = (char)std::tolower((unsigned char)c);
    if (l == "metal") l = "chrome";
    if (l == "coat" || l == "clearcoat") l = "plastic";
    for (int i = 0; i < kPresetCount; ++i) if (l == kPresets[i].key) return i;
    return -1;
}

// ----------------------------------------------------------------------------------------- scene builders
struct SceneDef {
    const char* key; const char* name; const char* desc;
    float yaw, pitch, dist, target[3], fov;
    int bounces, envMode; float envInt; float zen[3], hor[3];
    bool sun; float sunInt, sunAz, sunEl, sunSize;
    float disp, expo; int centre;
};

struct Builder {
    std::vector<Obj>& v;
    Obj& Add(const char* name, int type) { v.emplace_back(); Obj& o = v.back(); o.name = name; o.type = type; return o; }
    Obj& Sphere(const char* n, float x, float y, float z, float r) { Obj& o = Add(n, kSphere); o.pos = { x, y, z }; o.w1 = r; return o; }
    Obj& Plane(const char* n, float y) { Obj& o = Add(n, kPlane); o.pos = { 0, y, 0 }; o.a = { 0, 1, 0 }; return o; }
    Obj& Box(const char* n, float x, float y, float z, float hx, float hy, float hz, float rot) { Obj& o = Add(n, kBox); o.pos = { x, y, z }; o.a = { hx, hy, hz }; o.w1 = rot; return o; }
    Obj& Quad(const char* n, V3 c, V3 ex, V3 ey) { Obj& o = Add(n, kQuad); o.pos = c; o.a = ex; o.b = ey; return o; }
    Obj& Disc(const char* n, V3 c, V3 nrm, float r) { Obj& o = Add(n, kDisc); o.pos = c; o.a = Norm(nrm); o.w2 = r; return o; }
    Obj& Sdf(const char* n, float x, float y, float z, float s, int kind) { Obj& o = Add(n, kSdf); o.pos = { x, y, z }; o.w1 = s; o.w2 = (float)kind; return o; }
};

const SceneDef kScenes[] = {
    { "studio", "Studio", "Neon softboxes behind a glass, gold, pink and cyan still life on a glossy floor.",
      0.42f, 0.30f, 8.4f, { 0, 0.9f, 0 }, 36, 6, 1, 1.0f, { 0.02f, 0.02f, 0.05f }, { 0.004f, 0.005f, 0.014f }, true, 4.5f, 42, 38, 1.5f, 0.0f, -0.23f, 0 },
    { "cornell", "Cornell box", "The classic: coloured walls, a ceiling area light, a tall box and a glass sphere.",
      0.0f, 0.0f, 11.5f, { 0, 2.5f, 0 }, 40, 8, 0, 1.0f, { 0, 0, 0 }, { 0, 0, 0 }, true, 4.0f, 25, 22, 2.0f, 0.0f, 0.0f, 7 },
    { "glass", "Glass menagerie", "Dielectric spheres and a prism-like block with dispersion, tinted absorption and caustics.",
      0.55f, 0.33f, 13.5f, { 0, 1.0f, 0.3f }, 36, 12, 1, 1.0f, { 0.05f, 0.06f, 0.09f }, { 0.01f, 0.012f, 0.02f }, true, 5.0f, 45, 35, 1.5f, 0.7f, 0.0f, 1 },
    { "swatch", "Material swatch", "Roughness across, metalness down: a lookbook of the BRDF under a procedural sky.",
      0.0f, 0.10f, 15.5f, { 0, 2.3f, 0 }, 34, 6, 2, 0.8f, { 0.08f, 0.18f, 0.50f }, { 0.42f, 0.52f, 0.68f }, true, 4, 35, 28, 2.5f, 0.0f, -1.0f, 13 },
    { "mirror", "Mirror room", "An infinite kaleidoscope: mirrored walls, neon strips and a glass sphere. Use many bounces.",
      0.6f, 0.08f, 2.6f, { 0, 1.4f, 0 }, 72, 24, 0, 1.0f, { 0, 0, 0 }, { 0, 0, 0 }, true, 4.0f, 40, 38, 1.5f, 0.0f, 0.0f, 11 },
    { "mandelbulb", "Mandelbulb", "A raymarched power-8 Mandelbulb lit by coloured disc lights over a glossy floor.",
      0.5f, 0.22f, 5.6f, { 0, 1.1f, 0 }, 36, 4, 1, 1.0f, { 0.03f, 0.03f, 0.07f }, { 0.006f, 0.006f, 0.014f }, true, 4.5f, 45, 35, 1.8f, 0.0f, 0.2f, 1 },
    { "menger", "Menger sponge", "A fractal sponge, raymarched, under a pink and a cyan area light.",
      0.62f, 0.28f, 6.0f, { 0, 1.1f, 0 }, 36, 4, 1, 1.0f, { 0.03f, 0.03f, 0.07f }, { 0.006f, 0.006f, 0.014f }, true, 4.5f, 42, 36, 1.8f, 0.0f, 0.2f, 1 },
};
constexpr int kSceneCount = (int)(sizeof(kScenes) / sizeof(kScenes[0]));

void BuildScene(int idx, std::vector<Obj>& out)
{
    out.clear();
    Builder b{ out };
    switch (idx) {
    case 0: { // studio, after the browser prototype
        Obj& c = b.Sphere("Centre sphere", 0, 1, 0, 1); ApplyPreset(c, 4);
        SetMat(b.Sphere("Gold sphere", -2.4f, 0.7f, 0.9f, 0.7f), 0.95f, 0.9f, 0.82f, 0.02f, 1);
        SetMat(b.Sphere("Pink sphere", 2.3f, 0.6f, 0.7f, 0.6f), 1.0f, 0.22f, 0.52f, 0.85f);
        SetMat(b.Sphere("Cyan sphere", 0.9f, 0.4f, 2.1f, 0.4f), 0.2f, 0.82f, 1.0f, 0.28f, 1);
        SetMat(b.Sphere("Violet sphere", -1.3f, 0.35f, -1.9f, 0.35f), 0.5f, 0.42f, 1.0f, 0.85f);
        SetMat(b.Plane("Floor", 0), 0.17f, 0.18f, 0.25f, 0.08f, 0, 1.0f);
        SetEmit(b.Quad("Cyan panel", { -4.4f, 0, -4.2f }, { 2.88f, 0, 0 }, { 0, 3.4f, 0 }), 0.24f, 0.88f, 1.0f, 2.6f);
        SetEmit(b.Quad("Violet panel", { -1.38f, 0, -4.2f }, { 2.76f, 0, 0 }, { 0, 3.4f, 0 }), 0.54f, 0.49f, 1.0f, 2.6f);
        SetEmit(b.Quad("Pink panel", { 1.52f, 0, -4.2f }, { 2.88f, 0, 0 }, { 0, 3.4f, 0 }), 1.0f, 0.24f, 0.62f, 2.6f);
        SetEmit(b.Quad("Ceiling light", { -2.6f, 5, -2.6f }, { 5.2f, 0, 0 }, { 0, 0, 5.2f }), 1.0f, 0.92f, 0.96f, 1.3f);
        break; }
    case 1: { // cornell box
        const float s = 2.5f;
        SetMat(b.Quad("Floor", { -s, 0, -s }, { 2 * s, 0, 0 }, { 0, 0, 2 * s }), 0.73f, 0.73f, 0.73f, 1);
        SetMat(b.Quad("Ceiling", { -s, 5, -s }, { 2 * s, 0, 0 }, { 0, 0, 2 * s }), 0.73f, 0.73f, 0.73f, 1);
        SetMat(b.Quad("Back wall", { -s, 0, -s }, { 2 * s, 0, 0 }, { 0, 5, 0 }), 0.73f, 0.73f, 0.73f, 1);
        SetMat(b.Quad("Red wall", { -s, 0, -s }, { 0, 0, 2 * s }, { 0, 5, 0 }), 0.65f, 0.06f, 0.05f, 1);
        SetMat(b.Quad("Green wall", { s, 0, -s }, { 0, 0, 2 * s }, { 0, 5, 0 }), 0.12f, 0.45f, 0.15f, 1);
        SetEmit(b.Quad("Ceiling light", { -0.75f, 4.98f, -0.75f }, { 1.5f, 0, 0 }, { 0, 0, 1.5f }), 1.0f, 0.88f, 0.7f, 28);
        SetMat(b.Box("Tall box", -0.95f, 1.5f, -0.8f, 0.8f, 1.5f, 0.8f, 0.35f), 0.73f, 0.73f, 0.73f, 1);
        Obj& g = b.Sphere("Glass sphere", 1.0f, 0.85f, 0.7f, 0.85f); ApplyPreset(g, 4);
        break; }
    case 2: { // glass menagerie
        Obj& f = b.Plane("Floor", 0); SetMat(f, 0.82f, 0.82f, 0.85f, 0.7f); f.checker = 1.0f;
        Obj& big = b.Sphere("Big glass sphere", 0, 1.2f, 0, 1.2f); SetGlass(big, 1.5f, 1, 1, 1, 0);
        Obj& amber = b.Box("Amber block", -2.8f, 0.9f, 0.5f, 0.8f, 0.9f, 0.8f, 0.5f); SetGlass(amber, 1.55f, 1.0f, 0.62f, 0.25f, 1.6f);
        Obj& blue = b.Sphere("Blue sphere", 2.6f, 0.75f, 0.9f, 0.75f); SetGlass(blue, 1.9f, 0.45f, 0.78f, 1.0f, 1.4f);
        Obj& dia = b.Sphere("Diamond", 0.9f, 0.45f, 2.5f, 0.45f); SetGlass(dia, 2.42f, 1, 1, 1, 0);
        Obj& grn = b.Sphere("Green ball", -1.1f, 0.4f, 2.2f, 0.4f); SetGlass(grn, 1.45f, 0.35f, 1.0f, 0.55f, 2.0f);
        SetMat(b.Sphere("Chrome sphere", 0.2f, 1.0f, -3.2f, 1.0f), 0.93f, 0.94f, 1.0f, 0.02f, 1);
        SetMat(b.Sphere("Gold sphere", -3.4f, 0.5f, -1.6f, 0.5f), 1.0f, 0.78f, 0.34f, 0.15f, 1);
        SetEmit(b.Quad("Softbox", { -2.5f, 6, -2.0f }, { 5, 0, 0 }, { 0, 0, 5 }), 1.0f, 0.97f, 0.92f, 2.4f);
        SetEmit(b.Sphere("Warm light", -4.5f, 2.6f, 1.5f, 0.35f), 1.0f, 0.55f, 0.2f, 35);
        SetEmit(b.Sphere("Cool light", 4.0f, 2.2f, -2.5f, 0.3f), 0.3f, 0.65f, 1.0f, 40);
        break; }
    case 3: { // material swatch grid
        Obj& f = b.Plane("Floor", 0); SetMat(f, 0.07f, 0.075f, 0.09f, 0.15f, 0, 1.0f);
        const float rough[6] = { 0.02f, 0.12f, 0.28f, 0.46f, 0.68f, 0.92f };
        const float metal[4] = { 1.0f, 0.66f, 0.33f, 0.0f };
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 6; ++c) {
                char nm[40]; std::snprintf(nm, sizeof nm, "Swatch m%.2f r%.2f", metal[r], rough[c]);
                Obj& o = b.Sphere(nm, (c - 2.5f) * 1.12f, 0.6f + r * 1.15f, 0, 0.5f);
                SetMat(o, 0.95f, 0.52f, 0.36f, rough[c], metal[r]);
            }
        SetEmit(b.Quad("Top softbox", { -4, 7, -3 }, { 8, 0, 0 }, { 0, 0, 6 }), 1.0f, 0.97f, 0.92f, 3.0f);
        SetEmit(b.Quad("Cyan strip", { -6.0f, 0, -3 }, { 0, 6, 0 }, { 0, 0, 6 }), 0.24f, 0.88f, 1.0f, 5);
        SetEmit(b.Quad("Pink strip", { 6.0f, 0, -3 }, { 0, 0, 6 }, { 0, 6, 0 }), 1.0f, 0.24f, 0.62f, 5);
        break; }
    case 4: { // mirror room
        const float h = 3.0f;
        SetMat(b.Quad("-X mirror", { -h, 0, -h }, { 0, 0, 2 * h }, { 0, 4, 0 }), 0.96f, 0.96f, 0.98f, 0.0f, 1);
        SetMat(b.Quad("+X mirror", { h, 0, -h }, { 0, 0, 2 * h }, { 0, 4, 0 }), 0.96f, 0.96f, 0.98f, 0.0f, 1);
        SetMat(b.Quad("-Z mirror", { -h, 0, -h }, { 2 * h, 0, 0 }, { 0, 4, 0 }), 0.96f, 0.96f, 0.98f, 0.0f, 1);
        SetMat(b.Quad("+Z mirror", { -h, 0, h }, { 2 * h, 0, 0 }, { 0, 4, 0 }), 0.96f, 0.96f, 0.98f, 0.0f, 1);
        Obj& fl = b.Plane("Floor", 0); SetMat(fl, 0.5f, 0.5f, 0.55f, 0.12f, 0, 1.0f); fl.checker = 0.9f;
        SetMat(b.Quad("Ceiling", { -h, 4, -h }, { 2 * h, 0, 0 }, { 0, 0, 2 * h }), 0.03f, 0.03f, 0.04f, 0.8f);
        SetEmit(b.Quad("Ceiling panel", { -1.8f, 3.99f, -1.8f }, { 3.6f, 0, 0 }, { 0, 0, 3.6f }), 1.0f, 0.95f, 0.9f, 1.4f);
        SetEmit(b.Quad("Cyan strip", { -0.2f, 0.2f, -h + 0.01f }, { 0.4f, 0, 0 }, { 0, 3.6f, 0 }), 0.24f, 0.88f, 1.0f, 5);
        SetEmit(b.Quad("Pink strip", { -0.2f, 0.2f, h - 0.01f }, { 0, 3.6f, 0 }, { 0.4f, 0, 0 }), 1.0f, 0.24f, 0.62f, 5);
        SetEmit(b.Quad("Amber strip", { -h + 0.01f, 0.2f, -0.2f }, { 0, 3.6f, 0 }, { 0, 0, 0.4f }), 1.0f, 0.65f, 0.15f, 5);
        SetEmit(b.Quad("Violet strip", { h - 0.01f, 0.2f, -0.2f }, { 0, 0, 0.4f }, { 0, 3.6f, 0 }), 0.54f, 0.49f, 1.0f, 5);
        Obj& g = b.Sphere("Glass sphere", 0, 0.9f, 0, 0.9f); ApplyPreset(g, 4);
        SetMat(b.Sphere("Gold sphere", -1.6f, 0.45f, -1.0f, 0.45f), 1.0f, 0.78f, 0.34f, 0.1f, 1);
        SetMat(b.Box("Pink box", 1.3f, 0.45f, 1.1f, 0.45f, 0.45f, 0.45f, 0.5f), 0.95f, 0.2f, 0.5f, 0.3f, 0, 1.0f);
        SetEmit(b.Sphere("Orb light", -1.3f, 2.2f, 1.2f, 0.18f), 0.5f, 0.95f, 1.0f, 25);
        break; }
    default: { // 5 mandelbulb, 6 menger
        const bool bulb = idx == 5;
        Obj& f = b.Plane("Floor", 0); SetMat(f, 0.12f, 0.12f, 0.15f, 0.1f, 0, 1.0f);
        Obj& s = b.Sdf(bulb ? "Mandelbulb" : "Menger sponge", 0, bulb ? 1.25f : 1.1f, 0, bulb ? 1.15f : 1.0f, bulb ? 0 : 1);
        if (bulb) SetMat(s, 0.95f, 0.78f, 0.52f, 0.3f, 0, 0.5f); else SetMat(s, 0.85f, 0.82f, 0.78f, 0.6f);
        const V3 tgt(0, 1.1f, 0);
        const V3 p1(-4.2f, 3.8f, 3.2f), p2(4.4f, 3.0f, -3.0f), p3(0.5f, 5.0f, -4.5f);
        if (bulb) {
            SetEmit(b.Disc("Warm light", p1, tgt - p1, 1.2f), 1.0f, 0.72f, 0.45f, 20);
            SetEmit(b.Disc("Cool light", p2, tgt - p2, 1.0f), 0.35f, 0.68f, 1.0f, 18);
            SetEmit(b.Disc("Magenta rim", p3, tgt - p3, 0.8f), 1.0f, 0.2f, 0.6f, 20);
        } else {
            SetEmit(b.Quad("Pink light", { -4.5f, 2.0f, 0.5f }, { 0, 3, 0 }, { 0, 0, 3 }), 1.0f, 0.24f, 0.62f, 9);
            SetEmit(b.Quad("Cyan light", { 4.5f, 2.0f, -3.5f }, { 0, 0, 3 }, { 0, 3, 0 }), 0.24f, 0.88f, 1.0f, 9);
            SetEmit(b.Disc("Top light", { 0, 6, 1 }, { 0, -1, 0 }, 1.6f), 1.0f, 0.95f, 0.9f, 7);
        }
        break; }
    }
}

// ----------------------------------------------------------------------------------------- CPU ray cast (picking)
float SdMandel(V3 p0)
{
    const V3 p(p0.x, p0.z, p0.y);
    V3 z = p; float dr = 1, r = 0;
    for (int i = 0; i < 7; ++i) {
        const float r2 = Dot(z, z);
        if (r2 > 4.0f) { r = std::sqrt(r2); break; }
        r = std::sqrt(r2);
        const float rho2 = z.x * z.x + z.y * z.y;
        const float r4 = r2 * r2, r7 = r4 * r2 * r, r8 = r4 * r4;
        dr = r7 * 8 * dr + 1;
        if (rho2 < 1e-12f) { z = V3(0, 0, r8) + p; continue; }
        const float invR = 1.0f / r, invRho = 1.0f / std::sqrt(rho2);
        const float ct = z.z * invR, st = rho2 * invRho * invR;
        const float ct2 = ct * ct - st * st, st2 = 2 * ct * st;
        const float ct4 = ct2 * ct2 - st2 * st2, st4 = 2 * ct2 * st2;
        const float ct8 = ct4 * ct4 - st4 * st4, st8 = 2 * ct4 * st4;
        const float cp = z.x * invRho, sp = z.y * invRho;
        const float cp2 = cp * cp - sp * sp, sp2 = 2 * cp * sp;
        const float cp4 = cp2 * cp2 - sp2 * sp2, sp4 = 2 * cp2 * sp2;
        const float cp8 = cp4 * cp4 - sp4 * sp4, sp8 = 2 * cp4 * sp4;
        z = V3(st8 * cp8, st8 * sp8, ct8) * r8 + p;
    }
    return 0.5f * std::log(r) * r / dr;
}
float SdBox(V3 p, float b)
{
    const V3 d(std::fabs(p.x) - b, std::fabs(p.y) - b, std::fabs(p.z) - b);
    return std::min(std::max(d.x, std::max(d.y, d.z)), 0.0f) + Len(V3(std::max(d.x, 0.0f), std::max(d.y, 0.0f), std::max(d.z, 0.0f)));
}
float SdMenger(V3 p)
{
    float d = SdBox(p, 1), s = 1;
    for (int m = 0; m < 4; ++m) {
        const V3 q = p * s;
        const V3 a(q.x - 2 * std::floor(q.x * 0.5f) - 1, q.y - 2 * std::floor(q.y * 0.5f) - 1, q.z - 2 * std::floor(q.z * 0.5f) - 1);
        s *= 3;
        const V3 r(std::fabs(1 - 3 * std::fabs(a.x)), std::fabs(1 - 3 * std::fabs(a.y)), std::fabs(1 - 3 * std::fabs(a.z)));
        const float da = std::max(r.x, r.y), db = std::max(r.y, r.z), dc = std::max(r.z, r.x);
        d = std::max(d, (std::min(da, std::min(db, dc)) - 1) / s);
    }
    return d;
}

bool HitObj(const Obj& o, V3 ro, V3 rd, float tmax, float& tOut)
{
    constexpr float kTMin = 1e-4f;
    switch (o.type) {
    case kSphere: {
        const V3 oc = ro - o.pos;
        const float b = Dot(oc, rd), c = Dot(oc, oc) - o.w1 * o.w1, d = b * b - c;
        if (d < 0) return false;
        const float sq = std::sqrt(d), t0 = -b - sq, t1 = -b + sq, t = t0 > kTMin ? t0 : t1;
        if (t <= kTMin || t >= tmax) return false;
        tOut = t; return true; }
    case kPlane: {
        const float dn = Dot(rd, o.a);
        if (std::fabs(dn) < 1e-6f) return false;
        const float t = Dot(o.pos - ro, o.a) / dn;
        if (t <= kTMin || t >= tmax) return false;
        tOut = t; return true; }
    case kBox: {
        const float ca = std::cos(o.w1), sa = std::sin(o.w1);
        const V3 q = ro - o.pos;
        const V3 rol(ca * q.x - sa * q.z, q.y, sa * q.x + ca * q.z), rdl(ca * rd.x - sa * rd.z, rd.y, sa * rd.x + ca * rd.z);
        float tn = -1e30f, tf = 1e30f;
        const float ro_[3] = { rol.x, rol.y, rol.z }, rd_[3] = { rdl.x, rdl.y, rdl.z }, h[3] = { o.a.x, o.a.y, o.a.z };
        for (int i = 0; i < 3; ++i) {
            if (std::fabs(rd_[i]) < 1e-9f) { if (std::fabs(ro_[i]) > h[i]) return false; continue; }
            float t1 = (-h[i] - ro_[i]) / rd_[i], t2 = (h[i] - ro_[i]) / rd_[i];
            if (t1 > t2) std::swap(t1, t2);
            tn = std::max(tn, t1); tf = std::min(tf, t2);
        }
        if (tn > tf || tf < kTMin) return false;
        const float t = tn > kTMin ? tn : tf;
        if (t >= tmax) return false;
        tOut = t; return true; }
    case kQuad: {
        const V3 nn = Norm(Cross(o.a, o.b));
        const float dn = Dot(rd, nn);
        if (std::fabs(dn) < 1e-6f) return false;
        const float t = Dot(o.pos - ro, nn) / dn;
        if (t <= kTMin || t >= tmax) return false;
        const V3 p = ro + rd * t - o.pos;
        const float u = Dot(p, o.a) / Dot(o.a, o.a), v = Dot(p, o.b) / Dot(o.b, o.b);
        if (u < 0 || u > 1 || v < 0 || v > 1) return false;
        tOut = t; return true; }
    case kDisc: {
        const float dn = Dot(rd, o.a);
        if (std::fabs(dn) < 1e-6f) return false;
        const float t = Dot(o.pos - ro, o.a) / dn;
        if (t <= kTMin || t >= tmax) return false;
        const V3 p = ro + rd * t - o.pos;
        if (Dot(p, p) > o.w2 * o.w2) return false;
        tOut = t; return true; }
    default: {
        const float s = o.w1; const int kind = (int)o.w2;
        const float R = s * (kind == 0 ? 1.22f : 1.75f);
        const V3 oc = ro - o.pos;
        const float b = Dot(oc, rd), c = Dot(oc, oc) - R * R, d = b * b - c;
        if (d < 0) return false;
        const float sq = std::sqrt(d), tin = std::max(-b - sq, kTMin), tout = std::min(-b + sq, tmax);
        if (tin >= tout) return false;
        const float invS = 1.0f / s;
        const V3 roS = oc * invS;
        float tS = tin * invS;
        const float toutS = tout * invS;
        for (int i = 0; i < 128; ++i) {
            const float dd = kind == 0 ? SdMandel(roS + rd * tS) : SdMenger(roS + rd * tS);
            if (dd < 3e-4f + 1.5e-4f * tS) { tOut = tS * s; return true; }
            const float stepK = kind == 0 ? (dd > 0.15f ? 0.9f : 0.72f) : 0.95f;
            tS += dd * stepK;
            if (tS > toutS) break;
        }
        return false; }
    }
}

// ----------------------------------------------------------------------------------------- spectral helpers (match the shader)
float Gg(float x, float mu, float s1, float s2) { const float t = (x - mu) / (x < mu ? s1 : s2); return std::exp(-0.5f * t * t); }
void SpecRGB(float l, float rgb[3])
{
    const float x = 1.056f * Gg(l, 599.8f, 37.9f, 31.0f) + 0.362f * Gg(l, 442.0f, 16.0f, 26.7f) - 0.065f * Gg(l, 501.1f, 20.4f, 26.2f);
    const float y = 0.821f * Gg(l, 568.8f, 46.9f, 40.5f) + 0.286f * Gg(l, 530.9f, 16.3f, 31.1f);
    const float z = 1.217f * Gg(l, 437.0f, 11.8f, 36.0f) + 0.681f * Gg(l, 459.0f, 26.0f, 13.8f);
    rgb[0] = std::max(0.0f, 3.2406f * x - 1.5372f * y - 0.4986f * z);
    rgb[1] = std::max(0.0f, -0.9689f * x + 1.8758f * y + 0.0415f * z);
    rgb[2] = std::max(0.0f, 0.0557f * x - 0.2040f * y + 1.0570f * z);
}

// ----------------------------------------------------------------------------------------- GPU constant buffers
struct GpuObj { float p0[4], p1[4], p2[4], m0[4], m1[4], m2[4], m3[4]; };
static_assert(sizeof(GpuObj) == 112, "GpuObj layout");

struct TraceCB {
    float camPos[4], camF[4], camR[4], camU[4], res[4];
    float sunDirCos[4], sunRad[4], envA[4], envB[4], spec[4];
    int i0[4], i1[4];
    float prm[4];
    int lt0[4], lt1[4];
};
struct PostCB {
    float res[2]; float expo; float sat;
    float bloom; float vig; int tone; int sel;
    float step; float phi; int denoise; int cnt;
    float bloomRad; float thr; float invSrc[2];
    float shoulder; float pad0; float pad1; float pad2;
};

constexpr int kMaxObjs = 40;
constexpr float kViewShift = 0.2f;   // shifts the image right so the scene centre sits in the area not covered by the left panel

struct XPingPong {
    Demos::XTex t[2];
    int cur = 0;
    bool Create(Demos::XCompute& xc, int w, int h, DXGI_FORMAT fmt) { cur = 0; return xc.Create(t[0], w, h, fmt) && xc.Create(t[1], w, h, fmt); }
    void Release(Demos::XCompute& xc) { xc.Release(t[0]); xc.Release(t[1]); }
    Demos::XTex& Src() { return t[cur]; }
    Demos::XTex& Dst() { return t[cur ^ 1]; }
    void Swap() { cur ^= 1; }
    int W() const { return t[0].w; }
    int H() const { return t[0].h; }
};

class PathTracerDemo : public Demos::Demo {
public:
    PathTracerDemo() { SelectScene(0, true); }

    const Demos::Info& GetInfo() const override
    {
        static const Demos::Info i{ "pathtracer", "Path Tracer", "PT",
            "A progressive GPU path tracer: area lights with MIS, glass with dispersion, GGX metals, depth of field, fractals. Click objects to edit their material.",
            IM_COL32(138, 125, 255, 255) };
        return i;
    }

    bool WantsGpu12() const override { return true; }

    void Init(const Demos::Context& c) override
    {
        c_ = c;
        xc_.Init(c);
        timer_.Create(c.dev);
        // spectral normalisation so dispersion stays unbiased
        double m[3] = {}; int n = 0;
        for (float l = 380; l <= 700; l += 1.0f) { float r[3]; SpecRGB(l, r); for (int i = 0; i < 3; ++i) m[i] += r[i]; ++n; }
        for (int i = 0; i < 3; ++i) specNorm_[i] = (float)(n / std::max(m[i], 1e-6));
        trace_.Start(c.dev, c.gpu12, "pathtracer_trace", { { "CSTrace", &kTrace_ } });
        post_.Start(c.dev, c.gpu12, "pathtracer_post",
                    { { "CSPost", &kPost_ }, { "CSBloomDown", &kDown_ }, { "CSBlurH", &kBlurH_ }, { "CSBlurV", &kBlurV_ }, { "CSAtrous", &kAtrous_ } });
        logEnabled_ = GetEnvironmentVariableA("SIMD_GPU_LOG", nullptr, 0) > 0;
        logMsPerSpp_.clear();
    }
    void Shutdown() override
    {
        trace_.Join(); post_.Join();
        FlushLog();
        for (Demos::XKernel* k : { &kTrace_, &kPost_, &kDown_, &kBlurH_, &kBlurV_, &kAtrous_ })
            Demos::XShaders::Release(*k);
        ReleaseTargets();
        xc_.Release(objBuf_);
        xc_.Shutdown();
        timer_.Release();
    }
    bool Ready() const override
    {
        if (!ok_) return false;
        if (Want12()) {
            if (!(trace_.Done12() && post_.Done12())) return false;
            if (Ready12()) return true;
        }
        return trace_.Ready11() && post_.Ready11();
    }
    const char* Status() const override
    {
        if (!ok_) return "GPU resource creation failed";
        if (trace_.Failed11() || post_.Failed11()) return "Shader compile failed";
        return "Compiling the path tracer (a few seconds the first time)...";
    }

    // ------------------------------------------------------------------------------------- frame
    ID3D11ShaderResourceView* Frame(const Demos::FrameArgs& a) override
    {
        if (!Ready()) return nullptr;
        Demos::Gpu12* want = Want12() && Ready12() ? c_.gpu12 : nullptr;
        if (want != xc_.G()) SwitchApi(want);
        const float rs = std::clamp(resScale_, 0.25f, 1.0f) * dynRes_;
        const int w = std::clamp((int)(a.width * rs), 64, 4096), h = std::clamp((int)(a.height * rs), 64, 4096);
        if (acc_.W() != w || acc_.H() != h || !out_.w || !objBuf_.count) {
            if (!EnsureResources(w, h)) {
                if (!xc_.D3D12()) { ok_ = false; return nullptr; }
                api_ = 0; SwitchApi(nullptr);
                if (!EnsureResources(w, h)) { ok_ = false; return nullptr; }
            }
        }
        time_ += a.dt;
        HandleInput(a);
        const bool atTarget = stopAtTarget_ && count_ >= targetSpp_;
        const bool paused = a.paused && !a.refresh;
        if (!targetsClear_ && !objDirty_ && !postDirty_ && (paused || atTarget)) return out_.Srv();

        if (!xc_.Begin()) return out_.Srv();
        struct Submit { Demos::XCompute& x; ~Submit() { x.End(); } } submit{ xc_ };
        if (targetsClear_) {
            xc_.Clear(acc_.Src()); xc_.Clear(acc_.Dst());
            xc_.Clear(aovN_); xc_.Clear(aovA_); xc_.Clear(bloomT_[0]);
            targetsClear_ = false;
        }
        if (objDirty_) { UploadObjects(); count_ = 0; lastReset_ = time_; postDirty_ = true; objDirty_ = false; }
        // Paused: stop tracing, except for a short burst after a change so the new view is recognisable.
        if (paused) { if (postDirty_) RunPost(w, h); return out_.Srv(); }

        bool traced = false;
        if (!atTarget && objBuf_.count) {
            const double lastMs = xc_.TimerMs(0, timer_);
            if (logEnabled_ && framesOnApi_ > 12 && lastMs > 0.0 && lastSppFrame_ > 0)
                logMsPerSpp_.push_back(lastMs / (double)lastSppFrame_);
            int spp = AutoSpp(w, h);
            if (stopAtTarget_) spp = std::min(spp, std::max(1, targetSpp_ - count_));
            TraceCB cb = MakeTraceCB(w, h, spp);
            const UINT gx = (UINT)(w + 7) / 8, gy = (UINT)(h + 7) / 8;
            xc_.TimerBegin(0, timer_);
            xc_.Run(kTrace_, { objBuf_, acc_.Src() }, { acc_.Dst(), aovN_, aovA_ }, &cb, sizeof cb, gx, gy, 1);
            xc_.TimerEnd(0, timer_);
            acc_.Swap();
            count_ += spp; frameSeed_++; framesOnApi_++;
            lastSppFrame_ = spp; traced = true;
        }
        if (traced || postDirty_) RunPost(w, h);
        return out_.Srv();
    }

    // ------------------------------------------------------------------------------------- UI
    void Ui(Demos::Pane pane) override
    {
        bool ch = false, pd = false, od = false;   // restart the render, redo the post pass, object edited
        if (pane != Glass::kQuick) {
            if (scrollY_ >= 0) ImGui::SetScrollY(scrollY_);   // dev: --demoarg=scroll=<px> to screenshot lower parts of the panel
        }
        const bool picked = sel_ >= 0 && sel_ < (int)objs_.size();
        if (pane == Glass::kQuick) {
            const float gap = ImGui::GetStyle().ItemSpacing.x;
            const float bw = (ImGui::GetContentRegionAvail().x - gap) * 0.5f;
            for (int i = 0; i < kSceneCount; ++i) {
                if (i % 2) ImGui::SameLine(0, gap);
                ImGui::PushID(i);
                if (Glass::Button(kScenes[i].name, scene_ == i, bw)) SelectScene(i, true);
                Glass::Tip(kScenes[i].desc);
                ImGui::PopID();
            }
            ImGui::PushTextWrapPos(0);
            Glass::Secondary("%s", kScenes[scene_].desc);
            ImGui::PopTextWrapPos();
            static const char* cl[] = { "Default", "Glass", "Chrome", "Matte", "Gold" };
            if (Glass::Segmented("centre", &centreSeg_, cl, 5, 0, "Quickly swap the material of the scene's hero object. 'Default' keeps the scene's own material.")) ApplyCentre();
            pd |= Glass::SliderFloat("Exposure", &expo_, -4, 4, "%+.2f EV");
            Glass::Tip("Brightness in photographic stops. Does not restart the render.");
            ch |= Glass::SliderFloat("Aperture", &aperture_, 0, 0.6f, "%.3f");
            Glass::Tip("Thin-lens aperture radius for depth of field. 0 = pinhole (everything sharp); larger = more bokeh.");
            pd |= Glass::ToggleRow("Denoise", &denoise_, true, "Edge-aware a-trous filter");
            Glass::Tip("Smooths the noisy early samples using normals, depth and albedo from the first hit. Fades out as samples accumulate. Mirrors, glass and lights are left untouched.");
            Demos::Readout("Samples", "%d spp", count_);
            if (picked) {
                Obj& o = objs_[sel_];
                Glass::Section("SELECTED OBJECT");
                ImGui::PushTextWrapPos(0);
                Glass::Capsule(o.name.c_str(), IM_COL32(100, 210, 255, 255));
                ImGui::PopTextWrapPos();
                Glass::Tip("The object you clicked. Edits apply instantly and restart the accumulation.");
                int ps = -1;
                const char* gl[kPresetCount]; const char* tp[kPresetCount];
                for (int i = 0; i < kPresetCount; ++i) { gl[i] = kPresets[i].glyph; tp[i] = kPresets[i].tip; }
                if (Demos::ToolPalette("presets", &ps, gl, tp, kPresetCount, 5)) { ApplyPreset(o, ps); objDirty_ = true; }
                bool ob = false;
                ob |= Demos::ColorRow("Albedo", o.alb, "Surface colour. For glass it is the tint the medium absorbs (Beer's law).");
                ob |= Glass::SliderFloat("Roughness", &o.rough, 0, 1, "%.2f");
                Glass::Tip("0 is a perfect mirror/clear glass, 1 is fully diffuse-looking. Drives the GGX microfacet lobe.");
                ob |= Glass::SliderFloat("Metalness", &o.metal, 0, 1, "%.2f");
                Glass::Tip("0 = dielectric (diffuse base with a faint reflection), 1 = metal (coloured reflection, no diffuse).");
                ob |= Glass::SliderFloat("Transmission", &o.trans, 0, 1, "%.2f");
                Glass::Tip("How much of the surface is a transparent dielectric (glass). Best on spheres and boxes.");
                if (Glass::More(5)) {
                    ob |= Glass::SliderFloat("IOR", &o.ior, 1.0f, 3.0f, "%.2f", false, o.trans > 0);
                    Glass::Tip("Index of refraction: water 1.33, glass 1.5, sapphire 1.77, diamond 2.42. Higher bends light more.");
                    ob |= Glass::SliderFloat("Absorption", &o.dens, 0, 6, "%.2f", false, o.trans > 0);
                    Glass::Tip("How strongly the albedo tint is absorbed per metre inside the glass (deeper colour in thicker parts).");
                    ob |= Glass::SliderFloat("Clearcoat", &o.coat, 0, 1, "%.2f");
                    Glass::Tip("A thin glossy varnish layer over the base material, like car paint.");
                    ob |= Demos::ColorRow("Emission colour", o.emit, "Light colour emitted by the object (spheres, quads and discs sample it as an area light).");
                    ob |= Glass::SliderFloat("Emission", &o.estr, 0, 60, "%.1f", false);
                    Glass::Tip("Emitted radiance. Above 0 the object becomes a light that illuminates the scene.");
                }
                od |= ob;
                if (Glass::Button("Deselect", false, ImGui::GetContentRegionAvail().x)) sel_ = -1;
                Glass::Tip("Clear the selection (also: click empty space).");
            } else {
                ImGui::PushTextWrapPos(0);
                Glass::Secondary("Click an object in the view to edit its material. Alt+click sets the focus distance.");
                ImGui::PopTextWrapPos();
            }
        } else if (pane == Glass::kMain) {
            if (Glass::Section("CAMERA", true)) {
                ch |= Glass::SliderFloat("Field of view", &fov_, 15, 110, "%.0f deg");
                Glass::Tip("Vertical field of view. Small = telephoto, large = wide angle.");
                ch |= Glass::SliderFloat("Focus distance", &focus_, 0.5f, 40, "%.2f", true);
                Glass::Tip("Distance to the plane that stays sharp. Alt+click an object in the view to focus on it.");
                if (Glass::Button("Reset camera", false, ImGui::GetContentRegionAvail().x)) { ResetCamera(); ch = true; }
                Glass::Tip("Return to the scene's default camera. Drag = orbit, right-drag = pan, wheel = zoom.");
            }
            if (Glass::Section("LIGHTING", true)) {
                ch |= Glass::SliderFloat("Light intensity", &lightScale_, 0, 4, "%.2fx");
                Glass::Tip("Multiplies every emissive object in the scene.");
                static const char* em_[] = { "Black", "Studio", "Sky" };
                ch |= Glass::Segmented("env", &envMode_, em_, 3, 0, "Background lighting: nothing, a soft studio gradient, or a procedural sky.");
                ch |= Glass::ToggleRow("Sun", &sunOn_, true, "A distant disc light with soft shadows");
                Glass::Tip("A directional sun with adjustable size; sampled directly (next-event estimation) so it stays clean.");
                if (Glass::More(envMode_ != 0 ? (sunOn_ ? 9 : 4) : (sunOn_ ? 6 : 1))) {
                    ch |= Demos::ColorRow("Light tint", lightTint_, "Colour multiplier applied to all area lights.");
                    if (envMode_ != 0) {
                        ch |= Glass::SliderFloat("Env intensity", &envInt_, 0, 6, "%.2f");
                        Glass::Tip("Brightness of the environment light.");
                        ch |= Demos::ColorRow(envMode_ == 2 ? "Sky zenith" : "Top colour", envZen_, "Colour straight up.");
                        ch |= Demos::ColorRow(envMode_ == 2 ? "Horizon" : "Bottom colour", envHor_, "Colour at and below the horizon.");
                    }
                    if (sunOn_) {
                        ch |= Glass::SliderFloat("Sun intensity", &sunInt_, 0, 30, "%.1f");
                        Glass::Tip("Sun irradiance on a surface facing it (the disc radiance is derived from this and its size).");
                        ch |= Glass::SliderFloat("Sun azimuth", &sunAz_, -180, 180, "%.0f deg");
                        Glass::Tip("Compass direction of the sun.");
                        ch |= Glass::SliderFloat("Sun elevation", &sunEl_, -5, 90, "%.0f deg");
                        Glass::Tip("Height of the sun above the horizon.");
                        ch |= Glass::SliderFloat("Sun size", &sunSize_, 0.2f, 12, "%.1f deg");
                        Glass::Tip("Angular radius of the sun. Larger = softer shadow edges.");
                        ch |= Demos::ColorRow("Sun colour", sunCol_, "Tint of the sunlight.");
                    }
                }
            }
        } else if (pane == Glass::kLook) {
            if (Glass::Section("POST", true)) {
                static const char* const kToneNames[3] = { "ACES", "AgX", "HDR" };
                pd |= Glass::Segmented("tonemap", &tonemap_, kToneNames, 3, 0,
                    "ACES: punchy filmic curve. AgX: preserves saturated hues in bright caustics & neon emitters. HDR: extended highlight shoulder for wider specular headroom.");
                pd |= Glass::SliderFloat("Highlight shoulder", &shoulder_, 0.5f, 2.5f, "%.2fx");
                Glass::Tip("Highlight compression knee / headroom. Higher values retain more detail and colour in bright caustics and emitters.");
                pd |= Glass::SliderFloat("Saturation", &sat_, 0, 2, "%.2f");
                Glass::Tip("Colour intensity. 1 = unchanged.");
                pd |= Glass::SliderFloat("Bloom", &bloom_, 0, 1.5f, "%.2f");
                Glass::Tip("Glow around bright lights.");
                pd |= Glass::SliderFloat("Vignette", &vig_, 0, 1, "%.2f");
                Glass::Tip("Darkens the corners.");
                if (bloom_ > 0 && Glass::More(1)) {
                    pd |= Glass::SliderFloat("Bloom radius", &bloomRad_, 0.5f, 4, "%.1f"); Glass::Tip("How far the glow spreads.");
                }
            }
            if (denoise_ && Glass::Section("DENOISE", true)) {
                pd |= Glass::SliderFloat("Denoise strength", &denoiseStr_, 0, 1, "%.2f");
                Glass::Tip("Higher removes more noise but can blur fine shading.");
                pd |= Glass::SliderInt("Denoise passes", &denoiseIter_, 1, 5, "%d");
                Glass::Tip("Number of a-trous iterations; each doubles the filter footprint.");
            }
        } else if (pane == Glass::kEngine) {
            if (Glass::Section("RENDER", true)) {
                Demos::ApiSelector(c_.gpu12, xc_.G(), &api_);
                ch |= Glass::SliderInt("Max bounces", &bounces_, 1, 32, "%d");
                Glass::Tip("Maximum number of light bounces per path. Glass and mirror rooms need more; diffuse scenes converge by ~6.");
                Glass::SliderFloat("Resolution", &resScale_, 0.25f, 1.0f, "%.2fx");
                Glass::Tip("Render resolution relative to the window. Lower is much faster on modest GPUs.");
                Glass::ToggleRow("Stop at target", &stopAtTarget_, true, "Idle the GPU once converged");
                Glass::Tip("Stops tracing once the target sample count is reached, so the GPU idles.");
                if (stopAtTarget_) {
                    Glass::SliderInt("Target samples", &targetSpp_, 16, 16384, "%d spp", true);
                    Glass::Tip("Samples per pixel to accumulate before stopping. 1024 is clean for most scenes.");
                }
                if (Glass::More(5)) {
                    ch |= Glass::ToggleRow("Russian roulette", &rr_, true, "Randomly end dim paths early");
                    Glass::Tip("Terminates low-throughput paths probabilistically (unbiased) to save time on deep bounces.");
                    ch |= Glass::SliderFloat("Dispersion", &disp_, 0, 2, "%.2f");
                    Glass::Tip("Wavelength-dependent refraction (rainbow fire in glass). 0 = off. Each glass path samples one wavelength, so it needs more samples.");
                    ch |= Glass::SliderFloat("Firefly clamp", &clamp_, 2, 1000, "%.0f", true);
                    Glass::Tip("Limits the brightness of a single sample to suppress fireflies. Lower is cleaner but slightly darkens caustics. 1000 = effectively off.");
                    Glass::ToggleRow("Auto samples/frame", &autoSpp_, true, "Adapts to keep the UI responsive");
                    Glass::Tip("Adapts the samples traced per frame to your GPU so the app stays smooth. Turn off to pick a fixed number.");
                    if (!autoSpp_) {
                        Glass::SliderInt("Samples/frame", &sppSetting_, 1, 64, "%d", true);
                        Glass::Tip("Samples per pixel traced each frame. More converges faster but lowers the frame rate.");
                    }
                    Glass::ToggleRow("Dynamic resolution", &dynOn_, true, "Shrinks the image if the GPU is too slow");
                    Glass::Tip("When even one sample per pixel takes too long (heavy fractals on a modest GPU), lowers the internal resolution automatically to keep the app responsive. Turn off for always-full-resolution rendering.");
                }
            }
        }
        if (ch) Dirty();
        if (pd) postDirty_ = true;
        if (od) objDirty_ = true;
    }

    void Settings(Demos::SettingsIO& io) override
    {
        int scene = scene_;
        io.Int("api", api_);
        io.Int("scene", scene); io.Int("centre", centreSeg_);
        io.Float("yaw", yaw_); io.Float("pitch", pitch_); io.Float("dist", dist_);
        io.Float("tx", target_[0]); io.Float("ty", target_[1]); io.Float("tz", target_[2]);
        io.Float("fov", fov_); io.Float("aperture", aperture_); io.Float("focus", focus_);
        io.Float("lightscale", lightScale_); io.Color("lighttint", lightTint_);
        io.Int("envmode", envMode_); io.Float("envint", envInt_); io.Color("envzen", envZen_); io.Color("envhor", envHor_);
        io.Bool("sun", sunOn_); io.Float("sunint", sunInt_); io.Float("sunaz", sunAz_); io.Float("sunel", sunEl_);
        io.Float("sunsize", sunSize_); io.Color("suncol", sunCol_);
        io.Int("bounces", bounces_); io.Bool("rr", rr_); io.Float("disp", disp_); io.Float("clamp", clamp_);
        io.Bool("autospp", autoSpp_); io.Bool("dynres", dynOn_); io.Int("spp", sppSetting_); io.Float("res", resScale_);
        io.Bool("stop", stopAtTarget_); io.Int("target", targetSpp_);
        io.Int("tonemap", tonemap_); io.Float("shoulder", shoulder_); io.Float("expo", expo_); io.Float("sat", sat_); io.Float("bloom", bloom_);
        io.Float("bloomrad", bloomRad_); io.Float("vig", vig_); io.Bool("denoise", denoise_);
        io.Float("dnstr", denoiseStr_); io.Int("dniter", denoiseIter_);
        if (io.Loading()) {
            api_ = std::clamp(api_, 0, 1);
            scene = std::clamp(scene, 0, kSceneCount - 1);
            centreSeg_ = std::clamp(centreSeg_, 0, 4);
            bounces_ = std::clamp(bounces_, 1, 32); sppSetting_ = std::clamp(sppSetting_, 1, 64);
            targetSpp_ = std::clamp(targetSpp_, 16, 16384);
            tonemap_ = std::clamp(tonemap_, 0, 2); shoulder_ = std::clamp(shoulder_, 0.5f, 2.5f); envMode_ = std::clamp(envMode_, 0, 2);
            denoiseIter_ = std::clamp(denoiseIter_, 1, 5);
            scene_ = scene; BuildScene(scene_, objs_); ApplyCentre(); sel_ = -1;
            pitch_ = std::clamp(pitch_, 0.02f, 1.5f); dist_ = std::clamp(dist_, 0.5f, 60.0f);
            Dirty(); postDirty_ = true;
        }
    }

    void GetStats(Demos::Stats& s) const override
    {
        const double ms = xc_.TimerMs(0, timer_);
        const double px = (double)acc_.W() * acc_.H();
        const double msps = ms > 0 ? px * lastSppFrame_ / (ms * 1e3) : 0.0;
        char b[48];
        const bool done = stopAtTarget_ && count_ >= targetSpp_;
        std::snprintf(b, sizeof b, "%d", count_); s.cards[0] = { "SAMPLES", b, "spp", "Samples per pixel accumulated so far. Noise falls with the square root of this." };
        std::snprintf(b, sizeof b, "%.0f", done ? 0.0 : msps); s.cards[1] = { "THROUGHPUT", b, "Msamples/s", "Path samples (camera paths, any number of bounces) traced per second." };
        std::snprintf(b, sizeof b, "%.2f", ms); s.cards[2] = { "GPU TIME", b, "ms", "GPU time of the last trace dispatch." };
        s.cards[3] = { "RESOLUTION", std::to_string(acc_.W()) + "x" + std::to_string(acc_.H()), "", "Internal render resolution (the Resolution slider scales it)." };
        s.history = (float)(done ? 0.0 : msps);
        std::snprintf(b, sizeof b, "%d bounces  -  %d spp/frame", bounces_, lastSppFrame_);
        s.capsule = std::string(kScenes[scene_].name) + (done ? "  -  converged" : "  -  tracing") + "  -  " + b;
        s.subtitle = std::string("Path Tracer  \xC2\xB7  ") + (xc_.D3D12() ? Demos::ApiName(xc_.G()) : "D3D11 compute") + "  \xC2\xB7  " + kScenes[scene_].name;
    }

    void Reset() override { count_ = 0; lastReset_ = time_; postDirty_ = true; }

    // --demoarg keys: scene=<name|n> spp=<target> cam=yaw,pitch,dist (degrees, degrees, metres) material=<name>
    //                 bounces=<n> dof=<aperture> tonemap=<name> fov=<deg> select=<object index> denoise=<0|1> sun=<0|1>
    void Arg(const std::string& kv) override
    {
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) return;
        std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
        for (char& c : k) c = (char)std::tolower((unsigned char)c);
        std::string lv = v; for (char& c : lv) c = (char)std::tolower((unsigned char)c);
        if (k == "scene") {
            int s = -1;
            for (int i = 0; i < kSceneCount; ++i) if (lv == kScenes[i].key) s = i;
            if (s < 0 && !lv.empty() && std::isdigit((unsigned char)lv[0])) s = std::atoi(lv.c_str());
            if (s >= 0 && s < kSceneCount) SelectScene(s, true);
        } else if (k == "spp") {
            targetSpp_ = std::clamp(std::atoi(v.c_str()), 1, 1 << 20); stopAtTarget_ = true; burst_ = true; Dirty();
        } else if (k == "cam") {
            float y, p, d;
            if (sscanf_s(v.c_str(), "%f,%f,%f", &y, &p, &d) == 3) { yaw_ = y * kPi / 180; pitch_ = std::clamp(p * kPi / 180, 0.02f, 1.5f); dist_ = d; Dirty(); }
        } else if (k == "material") {
            const int p = PresetByName(lv);
            const int c = kScenes[scene_].centre;
            if (p >= 0 && c >= 0 && c < (int)objs_.size()) { ApplyPreset(objs_[c], p); objDirty_ = true; }
        } else if (k == "bounces") { bounces_ = std::clamp(std::atoi(v.c_str()), 1, 32); Dirty(); }
        else if (k == "dof") { aperture_ = (float)std::atof(v.c_str()); Dirty(); }
        else if (k == "fov") { fov_ = (float)std::atof(v.c_str()); Dirty(); }
        else if (k == "focus") { focus_ = (float)std::atof(v.c_str()); Dirty(); }
        else if (k == "tonemap") {
            if (lv == "aces") tonemap_ = 0;
            else if (lv == "agx") tonemap_ = 1;
            else if (lv == "hdr") tonemap_ = 2;
            else tonemap_ = std::clamp(std::atoi(v.c_str()), 0, 2);
            postDirty_ = true;
        } else if (k == "shoulder") {
            shoulder_ = std::clamp((float)std::atof(v.c_str()), 0.5f, 2.5f); postDirty_ = true;
        } else if (k == "select") { sel_ = std::clamp(std::atoi(v.c_str()), -1, (int)objs_.size() - 1); postDirty_ = true; }
        else if (k == "denoise") { denoise_ = std::atoi(v.c_str()) != 0; postDirty_ = true; }
        else if (k == "sun") { sunOn_ = std::atoi(v.c_str()) != 0; Dirty(); }
        else if (k == "env") { envMode_ = std::clamp(std::atoi(v.c_str()), 0, 2); Dirty(); }
        else if (k == "disp") { disp_ = (float)std::atof(v.c_str()); Dirty(); }
        else if (k == "expo") { expo_ = (float)std::atof(v.c_str()); postDirty_ = true; }
        else if (k == "click") { float u, v2; if (sscanf_s(v.c_str(), "%f,%f", &u, &v2) == 2) { clickU_ = u; clickV_ = v2; pendingClick_ = true; } }
        else if (k == "scroll") { scrollY_ = (float)std::atof(v.c_str()); }
        else if (k == "res") { resScale_ = std::clamp((float)std::atof(v.c_str()), 0.25f, 1.0f); }
        else if (k == "autospp") { autoSpp_ = std::atoi(v.c_str()) != 0; }
        else if (k == "sppf") { sppSetting_ = std::clamp(std::atoi(v.c_str()), 1, 64); autoSpp_ = false; }
        else if (k == "dynres") { dynOn_ = std::atoi(v.c_str()) != 0; if (!dynOn_) dynRes_ = 1.0f; }
        else if (k == "api") { api_ = (lv == "12" || lv == "d3d12") ? 1 : 0; }
    }

private:
    bool Want12() const { return api_ == 1 && c_.gpu12 && !c_.gpu12->Lost(); }
    bool Ready12() const { return trace_.Ready12() && post_.Ready12(); }

    void FlushLog()
    {
        if (!logEnabled_ || logMsPerSpp_.empty()) return;
        char path[MAX_PATH] = {};
        if (GetEnvironmentVariableA("SIMD_GPU_LOG", path, MAX_PATH)) {
            std::sort(logMsPerSpp_.begin(), logMsPerSpp_.end());
            const double med = logMsPerSpp_[logMsPerSpp_.size() / 2];
            double sum = 0; for (double v : logMsPerSpp_) sum += v;
            const double mean = sum / logMsPerSpp_.size();
            const double px = (double)acc_.W() * acc_.H();
            FILE* f = nullptr;
            if (!fopen_s(&f, path, "a") && f) {
                std::fprintf(f, "pathtracer,%s,scene=%s,res=%dx%d,spp=%d,samples=%zu,median_ms_per_spp=%.3f,mean_ms_per_spp=%.3f,median_msps=%.1f\n",
                             Demos::ApiName(xc_.G()), kScenes[scene_].key, acc_.W(), acc_.H(), count_, logMsPerSpp_.size(), med, mean, med > 0 ? px / (med * 1e3) : 0.0);
                std::fclose(f);
            }
        }
        logMsPerSpp_.clear();
    }

    void SwitchApi(Demos::Gpu12* g)
    {
        FlushLog();
        ReleaseTargets();
        xc_.Release(objBuf_);
        xc_.Use(g);
        objDirty_ = true; count_ = 0; postDirty_ = true; framesOnApi_ = 0;
    }

    bool EnsureResources(int w, int h)
    {
        if (acc_.W() != w || acc_.H() != h || !out_.w) {
            if (!CreateTargets(w, h)) return false;
            count_ = 0; postDirty_ = true; targetsClear_ = true;
        }
        if (!objBuf_.count) {
            if (!xc_.Create(objBuf_, sizeof(GpuObj), kMaxObjs)) return false;
            objDirty_ = true;
        }
        return true;
    }

    void Dirty() { count_ = 0; lastReset_ = time_; postDirty_ = true; }

    void ResetCamera()
    {
        const SceneDef& d = kScenes[scene_];
        yaw_ = d.yaw; pitch_ = d.pitch; dist_ = d.dist;
        target_[0] = d.target[0]; target_[1] = d.target[1]; target_[2] = d.target[2];
        fov_ = d.fov;
        focus_ = std::max(0.5f, dist_);
    }

    void SelectScene(int i, bool applyDefaults)
    {
        scene_ = std::clamp(i, 0, kSceneCount - 1);
        BuildScene(scene_, objs_);
        sel_ = -1; centreSeg_ = 0;
        if (applyDefaults) {
            const SceneDef& d = kScenes[scene_];
            ResetCamera();
            aperture_ = 0;
            bounces_ = d.bounces; envMode_ = d.envMode; envInt_ = d.envInt;
            for (int k = 0; k < 3; ++k) { envZen_[k] = d.zen[k]; envHor_[k] = d.hor[k]; }
            sunOn_ = d.sun; sunInt_ = d.sunInt; sunAz_ = d.sunAz; sunEl_ = d.sunEl; sunSize_ = d.sunSize;
            disp_ = d.disp; expo_ = d.expo;
        }
        objDirty_ = true; Dirty();
    }

    void ApplyCentre()
    {
        static const int map[5] = { -1, 4, 1, 0, 2 };
        const int c = kScenes[scene_].centre;
        if (c < 0 || c >= (int)objs_.size() || centreSeg_ <= 0) return;
        ApplyPreset(objs_[c], map[centreSeg_]); objDirty_ = true;
    }

    bool CreateTargets(int w, int h)
    {
        ReleaseTargets();
        const int bw = std::max(16, w / 4), bh = std::max(16, h / 4);
        const bool ok = acc_.Create(xc_, w, h, DXGI_FORMAT_R32G32B32A32_FLOAT) && xc_.Create(aovN_, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT) &&
                        xc_.Create(aovA_, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT) && xc_.Create(dn_[0], w, h, DXGI_FORMAT_R16G16B16A16_FLOAT) &&
                        xc_.Create(dn_[1], w, h, DXGI_FORMAT_R16G16B16A16_FLOAT) && xc_.Create(bloomT_[0], bw, bh, DXGI_FORMAT_R16G16B16A16_FLOAT) &&
                        xc_.Create(bloomT_[1], bw, bh, DXGI_FORMAT_R16G16B16A16_FLOAT) && xc_.Create(out_, w, h, DXGI_FORMAT_R8G8B8A8_UNORM);
        if (!ok) { ReleaseTargets(); return false; }
        return true;
    }
    void ReleaseTargets()
    {
        acc_.Release(xc_); xc_.Release(aovN_); xc_.Release(aovA_); xc_.Release(dn_[0]); xc_.Release(dn_[1]);
        xc_.Release(bloomT_[0]); xc_.Release(bloomT_[1]); xc_.Release(out_);
    }

    // camera ---------------------------------------------------------------------------------
    struct Cam { V3 pos, f, r, u; float tanHalf; };
    Cam MakeCam() const
    {
        Cam c;
        const V3 tg(target_[0], target_[1], target_[2]);
        c.pos = tg + V3(std::sin(yaw_) * std::cos(pitch_), std::sin(pitch_), std::cos(yaw_) * std::cos(pitch_)) * dist_;
        c.f = Norm(tg - c.pos);
        c.r = Norm(Cross(c.f, V3(0, 1, 0)));
        c.u = Cross(c.r, c.f);
        c.tanHalf = std::tan(fov_ * kPi / 360.0f);
        return c;
    }
    // Returns the nearest object under a window-space point (u,v in 0..1); -1 for none. t = distance along the ray.
    int PickRay(float u, float v, float aspect, float* t, float* fwdDist) const
    {
        const Cam c = MakeCam();
        const float nx = (u * 2 - 1 - kViewShift) * aspect * c.tanHalf, ny = -(v * 2 - 1) * c.tanHalf;
        const V3 rd = Norm(c.f + c.r * nx + c.u * ny);
        float best = 1e30f; int id = -1;
        for (int i = 0; i < (int)objs_.size(); ++i) {
            float tt;
            if (HitObj(objs_[i], c.pos, rd, best, tt)) { best = tt; id = i; }
        }
        if (t) *t = best;
        if (fwdDist) *fwdDist = best * Dot(rd, c.f);
        return id;
    }

    void HandleInput(const Demos::FrameArgs& a)
    {
        const Demos::Input& in = a.input;
        bool moved = false;
        if (pendingClick_) { pendingClick_ = false; sel_ = PickRay(clickU_, clickV_, (float)acc_.W() / std::max(1, acc_.H()), nullptr, nullptr); postDirty_ = true; }
        if (in.pressed[0]) { travel_ = 0; }
        if (in.down[0]) {
            travel_ += std::fabs(in.du) + std::fabs(in.dv);
            if (!in.alt && (in.du != 0 || in.dv != 0)) {
                yaw_ -= in.du * in.aspect * 2.6f; pitch_ = std::clamp(pitch_ + in.dv * 2.6f, 0.02f, 1.5f); moved = true;
            }
        }
        if (in.down[1] || in.down[2]) {
            const Cam c = MakeCam();
            const float wy = 2 * c.tanHalf * dist_, wx = wy * in.aspect;
            const V3 d = c.r * (-in.du * wx) + c.u * (in.dv * wy);
            target_[0] += d.x; target_[1] += d.y; target_[2] += d.z;
            if (in.du != 0 || in.dv != 0) moved = true;
        }
        if (in.wheel != 0) { dist_ = std::clamp(dist_ * std::pow(0.9f, in.wheel), 0.5f, 60.0f); moved = true; }
        if (in.released[0] && travel_ < 0.006f) {
            float t, fd;
            const int id = PickRay(in.u, in.v, (float)acc_.W() / std::max(1, acc_.H()), &t, &fd);
            if (in.alt) { if (id >= 0) { focus_ = std::clamp(fd, 0.5f, 40.0f); moved = true; } }
            else { sel_ = id; postDirty_ = true; }
        }
        if (moved) Dirty();
    }

    int AutoSpp(int w, int h)
    {
        if (!autoSpp_) { sppF_ = (float)sppSetting_; return sppSetting_; }
        const double ms = xc_.TimerMs(0, timer_);
        const bool interacting = (time_ - lastReset_) < 0.35;
        const float budget = burst_ ? 45.0f : (interacting ? 5.5f : 11.0f);
        if (ms > 0.01) {
            const float f = std::clamp((float)(budget / ms), 0.5f, 1.6f);
            sppF_ = std::clamp(sppF_ * (1.0f + (f - 1.0f) * 0.25f), 1.0f, 256.0f);
        }
        // Dynamic resolution: when even one sample per pixel is too slow, shrink the internal resolution (and grow it
        // back when there is headroom). Not used for scripted captures.
        if (dynOn_ && !burst_ && ms > 0.01) {
            if (sppF_ < 1.1f && ms > 13.0) { if (++dynBad_ > 6) { dynRes_ = std::max(0.35f, dynRes_ * std::clamp(std::sqrt(10.5f / (float)ms), 0.6f, 0.95f)); dynBad_ = 0; dynGood_ = 0; } }
            else if (dynRes_ < 1.0f && ms < 5.0 && sppF_ > 1.5f) { if (++dynGood_ > 90) { dynRes_ = std::min(1.0f, dynRes_ / 0.85f); dynBad_ = 0; dynGood_ = 0; } }
            else { dynBad_ = std::max(0, dynBad_ - 1); }
        } else if (!dynOn_) dynRes_ = 1.0f;
        (void)w; (void)h;
        return std::max(1, (int)(sppF_ + 0.5f));
    }

    // GPU uploads ----------------------------------------------------------------------------
    void UploadObjects()
    {
        const int n = std::min((int)objs_.size(), kMaxObjs);
        std::vector<GpuObj> g(kMaxObjs);
        std::memset(g.data(), 0, sizeof(GpuObj) * g.size());
        struct L { int idx; float pw; };
        std::vector<L> lights;
        for (int i = 0; i < n; ++i) {
            const Obj& o = objs_[i];
            GpuObj& d = g[i];
            d.p0[0] = o.pos.x; d.p0[1] = o.pos.y; d.p0[2] = o.pos.z; d.p0[3] = (float)o.type;
            V3 a = o.a;
            if (o.type == kPlane || o.type == kDisc) a = Norm(a);
            d.p1[0] = a.x; d.p1[1] = a.y; d.p1[2] = a.z; d.p1[3] = o.w1;
            d.p2[0] = o.b.x; d.p2[1] = o.b.y; d.p2[2] = o.b.z; d.p2[3] = o.w2;
            d.m0[0] = o.alb[0]; d.m0[1] = o.alb[1]; d.m0[2] = o.alb[2]; d.m0[3] = o.rough;
            const float es = o.estr * lightScale_;
            d.m1[0] = o.emit[0] * lightTint_[0]; d.m1[1] = o.emit[1] * lightTint_[1]; d.m1[2] = o.emit[2] * lightTint_[2]; d.m1[3] = es;
            d.m2[0] = o.metal; d.m2[1] = o.ior; d.m2[2] = o.trans; d.m2[3] = o.coat;
            float area = 1;
            if (o.type == kSphere) area = 2 * kPi * o.w1 * o.w1;
            else if (o.type == kQuad) area = Len(Cross(o.a, o.b));
            else if (o.type == kDisc) area = kPi * o.w2 * o.w2;
            d.m3[0] = o.dens; d.m3[1] = o.checker; d.m3[2] = std::max(area, 1e-6f); d.m3[3] = 0;
            if (es > 0 && (o.type == kSphere || o.type == kQuad || o.type == kDisc)) {
                const float lm = 0.2126f * d.m1[0] + 0.7152f * d.m1[1] + 0.0722f * d.m1[2];
                lights.push_back({ i, std::max(lm * es * area, 1e-6f) });
            }
        }
        std::sort(lights.begin(), lights.end(), [](const L& x, const L& y) { return x.pw > y.pw; });
        if (lights.size() > 8) lights.resize(8);
        float sum = 0; for (const L& l : lights) sum += l.pw;
        std::memset(lightIdx_, 0, sizeof lightIdx_);
        for (size_t k = 0; k < lights.size(); ++k) { lightIdx_[k] = lights[k].idx; g[lights[k].idx].m3[3] = lights[k].pw / sum; }
        lightCount_ = (int)lights.size();
        objCount_ = n;
        xc_.Upload(objBuf_, g.data());
    }

    TraceCB MakeTraceCB(int w, int h, int spp) const
    {
        TraceCB cb = {};
        const Cam c = MakeCam();
        const float aspect = (float)w / (float)h;
        cb.camPos[0] = c.pos.x; cb.camPos[1] = c.pos.y; cb.camPos[2] = c.pos.z; cb.camPos[3] = aperture_;
        cb.camF[0] = c.f.x; cb.camF[1] = c.f.y; cb.camF[2] = c.f.z; cb.camF[3] = focus_;
        const V3 r = c.r * (c.tanHalf * aspect), u = c.u * c.tanHalf;
        cb.camR[0] = r.x; cb.camR[1] = r.y; cb.camR[2] = r.z;
        cb.camU[0] = u.x; cb.camU[1] = u.y; cb.camU[2] = u.z;
        cb.res[0] = (float)w; cb.res[1] = (float)h; cb.res[2] = 1.0f / w; cb.res[3] = 1.0f / h;
        const float az = sunAz_ * kPi / 180, el = sunEl_ * kPi / 180;
        const V3 sd(std::cos(el) * std::sin(az), std::sin(el), std::cos(el) * std::cos(az));
        const float ang = std::clamp(sunSize_, 0.1f, 20.0f) * kPi / 180;
        const float cosA = std::cos(ang), omega = 2 * kPi * (1 - cosA);
        cb.sunDirCos[0] = sd.x; cb.sunDirCos[1] = sd.y; cb.sunDirCos[2] = sd.z; cb.sunDirCos[3] = cosA;
        for (int k = 0; k < 3; ++k) cb.sunRad[k] = sunCol_[k] * sunInt_ / omega;
        for (int k = 0; k < 3; ++k) { cb.envA[k] = envZen_[k]; cb.envB[k] = envHor_[k]; }
        cb.envA[3] = envInt_; cb.envB[3] = (float)envMode_;
        for (int k = 0; k < 3; ++k) cb.spec[k] = specNorm_[k];
        cb.spec[3] = disp_;
        cb.i0[0] = (int)frameSeed_; cb.i0[1] = spp; cb.i0[2] = bounces_; cb.i0[3] = objCount_;
        const bool sun = sunOn_ && sunInt_ > 0;
        cb.i1[0] = count_; cb.i1[1] = rr_ ? 1 : 0; cb.i1[2] = lightCount_; cb.i1[3] = sun ? 1 : 0;
        cb.prm[0] = clamp_; cb.prm[1] = sun ? (lightCount_ > 0 ? 0.5f : 1.0f) : 0.0f; cb.prm[2] = omega; cb.prm[3] = kViewShift;
        for (int k = 0; k < 4; ++k) { cb.lt0[k] = lightIdx_[k]; cb.lt1[k] = lightIdx_[4 + k]; }
        return cb;
    }

    void RunPost(int w, int h)
    {
        postDirty_ = false;
        ID3D11SamplerState* lin = Demos::LinearClamp(c_.dev);
        Demos::XTex* src = &acc_.Src();
        const UINT gx = (UINT)(w + 7) / 8, gy = (UINT)(h + 7) / 8;
        PostCB p = {};
        p.res[0] = (float)w; p.res[1] = (float)h; p.expo = expo_; p.sat = sat_; p.bloom = bloom_; p.vig = vig_; p.tone = tonemap_;
        p.sel = sel_; p.cnt = count_; p.bloomRad = bloomRad_; p.thr = 0.9f;
        p.invSrc[0] = 1.0f / w; p.invSrc[1] = 1.0f / h;
        p.shoulder = shoulder_;

        // denoise (fades out with the sample count)
        if (denoise_ && count_ < 4096 && (kAtrous_.cs || kAtrous_.pso)) {
            const float fade = std::clamp(1.0f / std::sqrt(1.0f + count_ * 0.04f), 0.15f, 1.0f);
            for (int it = 0; it < denoiseIter_; ++it) {
                p.step = (float)(1 << it);
                p.phi = (0.35f + 2.2f * denoiseStr_) * std::pow(0.7f, (float)it) * fade * 2.0f;
                Demos::XTex& dst = dn_[it & 1];
                xc_.Run(kAtrous_, { *src, aovN_, aovA_ }, { dst }, &p, sizeof p, gx, gy, 1, { lin });
                src = &dst;
            }
        }
        // bloom
        if (bloom_ > 0.001f) {
            const int bw = bloomT_[0].w, bh = bloomT_[0].h;
            const UINT bgx = (UINT)(bw + 7) / 8, bgy = (UINT)(bh + 7) / 8;
            PostCB q = p; q.res[0] = (float)bw; q.res[1] = (float)bh;
            xc_.Run(kDown_, { acc_.Src() }, { bloomT_[0] }, &q, sizeof q, bgx, bgy, 1, { lin });
            xc_.Run(kBlurH_, { bloomT_[0] }, { bloomT_[1] }, &q, sizeof q, bgx, bgy, 1, { lin });
            xc_.Run(kBlurV_, { bloomT_[1] }, { bloomT_[0] }, &q, sizeof q, bgx, bgy, 1, { lin });
        }
        xc_.Run(kPost_, { *src, aovN_, aovA_, bloomT_[0] }, { out_ }, &p, sizeof p, gx, gy, 1, { lin });
    }

    // ----------------------------------------------------------------------------------------
    Demos::Context c_;
    Demos::XCompute xc_;
    Demos::XShaders trace_, post_;
    Demos::XKernel kTrace_, kPost_, kDown_, kBlurH_, kBlurV_, kAtrous_;
    int api_ = 1;
    XPingPong acc_;
    Demos::XTex aovN_, aovA_, dn_[2], bloomT_[2];
    Demos::XOut out_;
    Demos::XBuf objBuf_;
    Demos::GpuTimer timer_;
    bool ok_ = true, targetsClear_ = true;

    std::vector<Obj> objs_;
    int scene_ = 0, sel_ = -1, centreSeg_ = 0; float scrollY_ = -1;
    bool pendingClick_ = false; float clickU_ = 0, clickV_ = 0;
    int lightIdx_[8] = {}, lightCount_ = 0, objCount_ = 0;
    bool objDirty_ = true, postDirty_ = true, burst_ = false;
    int count_ = 0, lastSppFrame_ = 1, framesOnApi_ = 0; unsigned frameSeed_ = 1;
    float sppF_ = 1.0f, travel_ = 0; double time_ = 0, lastReset_ = 0;
    float specNorm_[3] = { 1, 1, 1 };

    // camera
    float yaw_ = 0.42f, pitch_ = 0.3f, dist_ = 8.4f, target_[3] = { 0, 0.9f, 0 }, fov_ = 36, aperture_ = 0, focus_ = 8;
    // lighting
    float lightScale_ = 1, lightTint_[3] = { 1, 1, 1 };
    int envMode_ = 1; float envInt_ = 1, envZen_[3] = { 0.02f, 0.02f, 0.05f }, envHor_[3] = { 0.004f, 0.005f, 0.014f };
    bool sunOn_ = true; float sunInt_ = 4.5f, sunAz_ = 42, sunEl_ = 38, sunSize_ = 1.5f, sunCol_[3] = { 1.0f, 0.95f, 0.85f };
    // render
    int bounces_ = 6; bool rr_ = true; float disp_ = 0, clamp_ = 40;
    bool dynOn_ = true; float dynRes_ = 1.0f; int dynBad_ = 0, dynGood_ = 0;
    bool autoSpp_ = true; int sppSetting_ = 4; float resScale_ = 1.0f;
    bool stopAtTarget_ = true; int targetSpp_ = 2048;
    bool logEnabled_ = false; std::vector<double> logMsPerSpp_;
    // post
    int tonemap_ = 0; float shoulder_ = 1.0f, expo_ = 0, sat_ = 1.0f, bloom_ = 0.25f;
    float bloomRad_ = 1.5f, vig_ = 0.35f; bool denoise_ = true; float denoiseStr_ = 0.5f; int denoiseIter_ = 3;
};

} // namespace

REGISTER_DEMO(2, "pathtracer", PathTracerDemo);
