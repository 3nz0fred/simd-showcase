// Shared SIMD/Scalar geodesic ray-tracing kernel for Black Hole.
// Included inside an anonymous namespace after defining struct T (traits for N=1, 8, or 16 lanes).
// No STL headers allowed here.

struct Vec3 {
    typename T::F x, y, z;
};

static inline Vec3 v3(typename T::F x, typename T::F y, typename T::F z) { return { x, y, z }; }
static inline Vec3 v3_set(const float p[3]) { return { T::set1(p[0]), T::set1(p[1]), T::set1(p[2]) }; }
static inline Vec3 v3_add(Vec3 a, Vec3 b) { return { T::add(a.x, b.x), T::add(a.y, b.y), T::add(a.z, b.z) }; }
static inline Vec3 v3_sub(Vec3 a, Vec3 b) { return { T::sub(a.x, b.x), T::sub(a.y, b.y), T::sub(a.z, b.z) }; }
static inline Vec3 v3_scale(Vec3 a, typename T::F s) { return { T::mul(a.x, s), T::mul(a.y, s), T::mul(a.z, s) }; }
static inline Vec3 v3_fmadd(Vec3 a, typename T::F s, Vec3 b) {
    return { T::fmadd(a.x, s, b.x), T::fmadd(a.y, s, b.y), T::fmadd(a.z, s, b.z) };
}
static inline typename T::F v3_dot(Vec3 a, Vec3 b) {
    return T::fmadd(a.x, b.x, T::fmadd(a.y, b.y, T::mul(a.z, b.z)));
}
static inline Vec3 v3_cross(Vec3 a, Vec3 b) {
    return {
        T::sub(T::mul(a.y, b.z), T::mul(a.z, b.y)),
        T::sub(T::mul(a.z, b.x), T::mul(a.x, b.z)),
        T::sub(T::mul(a.x, b.y), T::mul(a.y, b.x))
    };
}
static inline Vec3 v3_norm(Vec3 a) {
    typename T::F inv = T::inv_sqrt(T::max(v3_dot(a, a), T::set1(1e-20f)));
    return v3_scale(a, inv);
}

static inline typename T::F clampf(typename T::F x, float lo, float hi) {
    return T::min(T::max(x, T::set1(lo)), T::set1(hi));
}
static inline typename T::F lerpf(typename T::F a, typename T::F b, typename T::F t) {
    return T::fmadd(T::sub(b, a), t, a);
}
static inline typename T::F smoothstepf(typename T::F e0, typename T::F e1, typename T::F x) {
    typename T::F diff = T::sub(e1, e0);
    typename T::F safeD = T::select(T::cmp_gt(T::abs(diff), T::set1(1e-6f)), diff, T::set1(1e-6f));
    typename T::F u = clampf(T::div(T::sub(x, e0), safeD), 0.0f, 1.0f);
    return T::mul(T::mul(u, u), T::fnmadd(T::set1(2.0f), u, T::set1(3.0f)));
}

// Fast branchless SIMD trig, exp2, log2, pow, atan2
static inline typename T::F fast_sin(typename T::F x) {
    // Reduce to [-pi, pi]
    typename T::F t = T::mul(x, T::set1(0.15915494309f));
    t = T::sub(t, T::floor(T::add(t, T::set1(0.5f))));
    typename T::F xr = T::mul(t, T::set1(6.28318530718f));
    // Fold into [-pi/2, pi/2]
    typename T::F ax = T::abs(xr);
    typename T::M fold = T::cmp_gt(ax, T::set1(1.57079632679f));
    typename T::F sgn = T::select(T::cmp_lt(xr, T::set1(0.0f)), T::set1(-3.14159265359f), T::set1(3.14159265359f));
    typename T::F xs = T::select(fold, T::sub(sgn, xr), xr);
    typename T::F x2 = T::mul(xs, xs);
    typename T::F p = T::fmadd(x2, T::set1(2.6019e-6f), T::set1(-1.9807418e-4f));
    p = T::fmadd(x2, p, T::set1(8.33302514e-3f));
    p = T::fmadd(x2, p, T::set1(-0.1666665668f));
    return T::fmadd(T::mul(xs, x2), p, xs);
}
static inline typename T::F fast_cos(typename T::F x) {
    return fast_sin(T::add(x, T::set1(1.57079632679f)));
}

static inline typename T::F fast_exp2(typename T::F x) {
    x = clampf(x, -126.0f, 126.0f);
    typename T::F fi = T::floor(x);
    typename T::F f = T::sub(x, fi);
    typename T::F p = T::fmadd(f, T::set1(0.0013333558f), T::set1(0.0096181291f));
    p = T::fmadd(f, p, T::set1(0.0555041087f));
    p = T::fmadd(f, p, T::set1(0.240226507f));
    p = T::fmadd(f, p, T::set1(0.693147181f));
    p = T::fmadd(f, p, T::set1(1.0f));
    typename T::I ei = T::shl_i(T::add_i(T::to_int(fi), T::set1_i(127)), 23);
    return T::mul(p, T::bitcast_f(ei));
}
static inline typename T::F fast_exp(typename T::F x) {
    return fast_exp2(T::mul(x, T::set1(1.44269504089f)));
}
static inline typename T::F fast_log2(typename T::F x) {
    x = T::max(x, T::set1(1e-20f));
    typename T::I xi = T::bitcast_i(x);
    typename T::F e = T::to_float(T::sub_i(T::shr_i(xi, 23), T::set1_i(127)));
    typename T::I mi = T::or_i(T::and_i(xi, T::set1_i(0x007FFFFF)), T::set1_i(0x3F800000));
    typename T::F m = T::bitcast_f(mi);
    typename T::F u = T::div(T::sub(m, T::set1(1.0f)), T::add(m, T::set1(1.0f)));
    typename T::F u2 = T::mul(u, u);
    typename T::F lnm = T::fmadd(u2, T::set1(0.14285714f), T::set1(0.2f));
    lnm = T::fmadd(u2, lnm, T::set1(0.33333333f));
    lnm = T::fmadd(u2, lnm, T::set1(1.0f));
    lnm = T::mul(T::mul(T::set1(2.0f), u), lnm);
    return T::fmadd(lnm, T::set1(1.44269504089f), e);
}
static inline typename T::F fast_log(typename T::F x) {
    return T::mul(fast_log2(x), T::set1(0.69314718056f));
}
static inline typename T::F fast_pow(typename T::F x, float p) {
    return fast_exp2(T::mul(fast_log2(T::max(x, T::set1(1e-20f))), T::set1(p)));
}

static inline typename T::F fast_atan2(typename T::F y, typename T::F x) {
    typename T::F ax = T::abs(x);
    typename T::F ay = T::abs(y);
    typename T::F mn = T::min(ax, ay);
    typename T::F mx = T::max(ax, ay);
    typename T::F a = T::div(mn, T::max(mx, T::set1(1e-12f)));
    typename T::F s = T::mul(a, a);
    typename T::F r = T::fmadd(s, T::set1(-0.0464964749f), T::set1(0.15931422f));
    r = T::fmadd(s, r, T::set1(-0.327622764f));
    r = T::fmadd(T::mul(s, a), r, a);
    r = T::select(T::cmp_gt(ay, ax), T::sub(T::set1(1.57079637f), r), r);
    r = T::select(T::cmp_lt(x, T::set1(0.0f)), T::sub(T::set1(3.14159274f), r), r);
    r = T::select(T::cmp_lt(y, T::set1(0.0f)), T::sub(T::set1(0.0f), r), r);
    return r;
}

static inline typename T::I hash32(typename T::I x) {
    x = T::xor_i(x, T::shr_i(x, 16));
    x = T::mul_i(x, T::set1_i(0x7feb352d));
    x = T::xor_i(x, T::shr_i(x, 15));
    x = T::mul_i(x, T::set1_i((int32_t)0x846ca68b));
    x = T::xor_i(x, T::shr_i(x, 16));
    return x;
}
static inline typename T::F hash_to_f01(typename T::I h) {
    return T::mul(T::to_float(T::and_i(h, T::set1_i(0x00FFFFFF))), T::set1(1.0f / 16777216.0f));
}

// Physical Planckian blackbody RGB (linear-space approximation from Kelvin temperature)
static inline Vec3 blackbody_rgb(typename T::F tempK) {
    typename T::F t = clampf(T::mul(tempK, T::set1(0.01f)), 10.0f, 300.0f);
    typename T::M low = T::cmp_le(t, T::set1(66.0f));

    typename T::F r_hi = clampf(T::mul(T::set1(1.292936f), fast_pow(T::max(T::sub(t, T::set1(60.0f)), T::set1(1.0f)), -0.1332047f)), 0.0f, 1.0f);
    typename T::F r = T::select(low, T::set1(1.0f), r_hi);

    typename T::F g_lo = clampf(T::sub(T::mul(T::set1(0.3900816f), fast_log(T::max(t, T::set1(1.0f)))), T::set1(0.6318414f)), 0.0f, 1.0f);
    typename T::F g_hi = clampf(T::mul(T::set1(1.129891f), fast_pow(T::max(T::sub(t, T::set1(60.0f)), T::set1(1.0f)), -0.0755148f)), 0.0f, 1.0f);
    typename T::F g = T::select(low, g_lo, g_hi);

    typename T::F b_mid = clampf(T::sub(T::mul(T::set1(0.5432068f), fast_log(T::max(T::sub(t, T::set1(10.0f)), T::set1(1.0f)))), T::set1(1.1962541f)), 0.0f, 1.0f);
    typename T::F b = T::select(T::cmp_ge(t, T::set1(66.0f)), T::set1(1.0f),
                        T::select(T::cmp_le(t, T::set1(19.0f)), T::set1(0.0f), b_mid));

    // Convert sRGB curve to linear light
    return v3(T::mul(r, r), T::mul(g, g), T::mul(b, b));
}

// 3D smooth hash value noise for procedural galactic dust / corona wisps
static inline typename T::F value_noise3(Vec3 p) {
    typename T::F fx = T::floor(p.x), fy = T::floor(p.y), fz = T::floor(p.z);
    typename T::F ux = T::sub(p.x, fx), uy = T::sub(p.y, fy), uz = T::sub(p.z, fz);
    ux = T::mul(T::mul(ux, ux), T::fnmadd(T::set1(2.0f), ux, T::set1(3.0f)));
    uy = T::mul(T::mul(uy, uy), T::fnmadd(T::set1(2.0f), uy, T::set1(3.0f)));
    uz = T::mul(T::mul(uz, uz), T::fnmadd(T::set1(2.0f), uz, T::set1(3.0f)));

    typename T::I ix = T::to_int(fx), iy = T::to_int(fy), iz = T::to_int(fz);
    auto h3 = [&](typename T::I x, typename T::I y, typename T::I z) {
        typename T::I h = T::xor_i(T::mul_i(x, T::set1_i(73856093)),
                          T::xor_i(T::mul_i(y, T::set1_i(19349663)),
                                   T::mul_i(z, T::set1_i(83492791))));
        return hash_to_f01(hash32(h));
    };
    typename T::I ix1 = T::add_i(ix, T::set1_i(1));
    typename T::I iy1 = T::add_i(iy, T::set1_i(1));
    typename T::I iz1 = T::add_i(iz, T::set1_i(1));

    typename T::F c000 = h3(ix, iy, iz),   c100 = h3(ix1, iy, iz);
    typename T::F c010 = h3(ix, iy1, iz),  c110 = h3(ix1, iy1, iz);
    typename T::F c001 = h3(ix, iy, iz1),  c101 = h3(ix1, iy, iz1);
    typename T::F c011 = h3(ix, iy1, iz1), c111 = h3(ix1, iy1, iz1);

    typename T::F x00 = lerpf(c000, c100, ux), x10 = lerpf(c010, c110, ux);
    typename T::F x01 = lerpf(c001, c101, ux), x11 = lerpf(c011, c111, ux);
    return lerpf(lerpf(x00, x10, uy), lerpf(x01, x11, uy), uz);
}

// Star layer on a cubed sphere (zero pole distortion)
static inline Vec3 star_layer(Vec3 d, float scale, int seed, typename T::F densityThresh) {
    typename T::F ax = T::abs(d.x), ay = T::abs(d.y), az = T::abs(d.z);
    typename T::M mx = T::and_m(T::cmp_ge(ax, ay), T::cmp_ge(ax, az));
    typename T::M my = T::andnot_m(mx, T::cmp_ge(ay, az));

    typename T::F dom = T::select(mx, ax, T::select(my, ay, az));
    typename T::F invD = T::div(T::set1(1.0f), T::max(dom, T::set1(1e-5f)));

    typename T::F u = T::mul(T::select(mx, d.z, T::select(my, d.x, d.x)), invD);
    typename T::F v = T::mul(T::select(mx, d.y, T::select(my, d.z, d.y)), invD);

    typename T::I face = T::select_i(mx,
        T::select_i(T::cmp_gt(d.x, T::set1(0.0f)), T::set1_i(0), T::set1_i(1)),
        T::select_i(my,
            T::select_i(T::cmp_gt(d.y, T::set1(0.0f)), T::set1_i(2), T::set1_i(3)),
            T::select_i(T::cmp_gt(d.z, T::set1(0.0f)), T::set1_i(4), T::set1_i(5))));

    typename T::F su = T::mul(T::add(u, T::set1(1.0f)), T::set1(0.5f * scale));
    typename T::F sv = T::mul(T::add(v, T::set1(1.0f)), T::set1(0.5f * scale));
    typename T::F fu = T::floor(su), fv = T::floor(sv);
    typename T::F lu = T::sub(su, fu), lv = T::sub(sv, fv);
    typename T::I iu = T::to_int(fu), iv = T::to_int(fv);

    typename T::I h = hash32(T::xor_i(T::mul_i(iu, T::set1_i(374761393)),
                             T::xor_i(T::mul_i(iv, T::set1_i(668265263)),
                                      T::add_i(T::mul_i(face, T::set1_i(214748364)), T::set1_i(seed)))));
    typename T::F rnd0 = hash_to_f01(h);
    typename T::F rnd1 = hash_to_f01(hash32(T::add_i(h, T::set1_i(17))));
    typename T::F rnd2 = hash_to_f01(hash32(T::add_i(h, T::set1_i(53))));
    typename T::F rnd3 = hash_to_f01(hash32(T::add_i(h, T::set1_i(97))));

    typename T::F cx = T::fmadd(rnd1, T::set1(0.54f), T::set1(0.23f));
    typename T::F cy = T::fmadd(rnd2, T::set1(0.54f), T::set1(0.23f));
    typename T::F dx = T::sub(lu, cx), dy = T::sub(lv, cy);
    typename T::F d2 = T::fmadd(dx, dx, T::mul(dy, dy));

    typename T::F bright = T::mul(fast_exp(T::mul(d2, T::set1(-76.0f))),
                                  T::mul(rnd3, rnd3));
    typename T::M hasStar = T::cmp_gt(rnd0, densityThresh);
    bright = T::select(hasStar, bright, T::set1(0.0f));

    // Star colour temperature: warm orange to blue-white
    typename T::F temp = T::fmadd(rnd3, T::set1(7500.0f), T::set1(3200.0f));
    Vec3 col = blackbody_rgb(temp);
    return v3_scale(col, bright);
}

static inline Vec3 eval_sky(Vec3 d, typename T::F starStrength) {
    d = v3_norm(d);
    // Galactic plane tilted ~28 deg with core behind the black hole (-Z)
    Vec3 galN = v3(T::set1(0.28f), T::set1(0.88f), T::set1(-0.38f));
    galN = v3_norm(galN);
    typename T::F gy = v3_dot(d, galN);
    typename T::F band = fast_exp(T::mul(T::mul(gy, gy), T::set1(-20.0f)));

    typename T::F n1 = value_noise3(v3_scale(d, T::set1(4.2f)));
    typename T::F n2 = value_noise3(v3_scale(d, T::set1(9.5f)));
    typename T::F dust = clampf(T::fmadd(n1, T::set1(0.65f), T::mul(n2, T::set1(0.35f))), 0.0f, 1.0f);
    typename T::F lane = smoothstepf(T::set1(0.38f), T::set1(0.85f), dust);

    // Subtle core glow along -Z (creates crisp lensed Einstein arc without washing out deep space)
    typename T::F coreDot = T::max(T::sub(T::set1(0.0f), d.z), T::set1(0.0f));
    typename T::F core = fast_pow(coreDot, 12.0f);

    Vec3 mwCol = v3(
        T::fmadd(core, T::set1(0.065f), T::mul(T::mul(band, lane), T::set1(0.055f))),
        T::fmadd(core, T::set1(0.042f), T::mul(T::mul(band, lane), T::set1(0.045f))),
        T::fmadd(core, T::set1(0.055f), T::mul(T::mul(band, lane), T::set1(0.085f)))
    );
    // Deep obsidian-indigo space ambient tint
    mwCol = v3_add(mwCol, v3(T::set1(0.002f), T::set1(0.003f), T::set1(0.008f)));

    Vec3 s0 = star_layer(d, 72.0f, 101, T::set1(0.955f));
    Vec3 s1 = star_layer(d, 150.0f, 202, T::set1(0.920f));
    Vec3 s2 = star_layer(d, 280.0f, 303, T::set1(0.895f));
    Vec3 stars = v3_add(v3_scale(s0, T::set1(2.8f)),
                 v3_add(v3_scale(s1, T::set1(1.5f)), v3_scale(s2, T::set1(0.75f))));

    return v3_scale(v3_add(mwCol, stars), starStrength);
}

static inline Vec3 sample_palette(const BlackHoleK::Job& job, typename T::F t) {
    t = clampf(t, 0.0f, 1.0f);
    typename T::F ft = T::mul(t, T::set1(255.0f));
    typename T::F fi = T::floor(ft);
    typename T::F frac = T::sub(ft, fi);
    typename T::I i0 = T::clamp_i(T::to_int(fi), 0, 255);
    typename T::I i1 = T::clamp_i(T::add_i(i0, T::set1_i(1)), 0, 255);
    return v3(
        lerpf(T::gather_pal(job.palR, i0), T::gather_pal(job.palR, i1), frac),
        lerpf(T::gather_pal(job.palG, i0), T::gather_pal(job.palG, i1), frac),
        lerpf(T::gather_pal(job.palB, i0), T::gather_pal(job.palB, i1), frac)
    );
}

static inline Vec3 geodesic_accel(Vec3 pos, Vec3 vel, typename T::F spin) {
    typename T::F r2 = T::max(v3_dot(pos, pos), T::set1(0.04f));
    typename T::F r = T::sqrt(r2);
    typename T::F r5 = T::mul(T::mul(r2, r2), r);
    Vec3 L = v3_cross(pos, vel);
    typename T::F L2 = v3_dot(L, L);
    // Schwarzschild -1.5 * r_s * L^2 / r^5  (r_s = 2 -> -3.0 * L2)
    // Kerr spin-orbit term: physical L_photon.y = -L_ray.y, so prograde (a>0, L_ray.y<0) weakens pull
    typename T::F coeff = T::div(T::fnmadd(T::set1(3.0f), L2, T::mul(T::set1(-2.0f), T::mul(spin, L.y))),
                                 T::max(r5, T::set1(1e-4f)));
    return v3_scale(pos, coeff);
}

static inline void eval_disc(const BlackHoleK::Job& job, Vec3 hitPos, Vec3 hitVel,
                             Vec3& outEmit, typename T::F& outAlpha)
{
    typename T::F r2 = T::add(T::mul(hitPos.x, hitPos.x), T::mul(hitPos.z, hitPos.z));
    typename T::F r = T::sqrt(T::max(r2, T::set1(1e-5f)));

    typename T::F rIsco = T::set1(job.rIsco);
    typename T::F rOut = T::set1(job.rOut);
    typename T::F spin = T::set1(job.spin);

    // Smooth radial envelope
    typename T::F inFade = smoothstepf(T::mul(rIsco, T::set1(0.94f)), T::mul(rIsco, T::set1(1.18f)), r);
    typename T::F outFade = smoothstepf(rOut, T::mul(rOut, T::set1(0.50f)), r);
    typename T::F env = T::mul(inFade, outFade);

    // Novikov-Thorne flux profile: ((r_isco / r)^3 * (1 - sqrt(r_isco / r)))^0.25
    typename T::F u = clampf(T::div(rIsco, T::max(r, rIsco)), 0.0f, 1.0f);
    typename T::F u3 = T::mul(T::mul(u, u), u);
    typename T::F flux = T::mul(u3, T::max(T::sub(T::set1(1.0f), T::sqrt(u)), T::set1(0.0f)));
    typename T::F tNorm = fast_pow(T::mul(flux, T::set1(17.64f)), 0.25f);

    // Keplerian differential shear + logarithmic spiral MRI turbulence
    typename T::F phi = fast_atan2(hitPos.z, hitPos.x);
    typename T::F r15 = T::mul(r, T::sqrt(r));
    typename T::F omega = T::div(T::set1(1.0f), T::max(T::add(r15, spin), T::set1(0.35f)));
    typename T::F rotPhi = T::fmadd(T::set1(job.time * job.orbitSpeed), T::fmadd(omega, T::set1(4.5f), T::set1(0.25f)), phi);
    typename T::F logR = fast_log(T::max(r, T::set1(0.5f)));

    typename T::F w1 = fast_sin(T::fmadd(T::set1(2.0f), rotPhi, T::mul(T::set1(-6.5f), logR)));
    typename T::F w2 = fast_sin(T::fmadd(T::set1(5.0f), rotPhi, T::mul(T::set1(-14.0f), logR)));
    typename T::F w3 = fast_sin(T::fmadd(T::set1(9.0f), rotPhi, T::fmadd(T::set1(-22.0f), logR, T::mul(T::set1(1.2f), w1))));
    typename T::F ring = fast_sin(T::fmadd(T::set1(2.6f), r, T::fmadd(T::set1(1.4f), w1, T::mul(T::set1(0.7f), w2))));

    typename T::F rawTurb = T::fmadd(w1, T::set1(0.36f),
                            T::fmadd(w2, T::set1(0.30f),
                            T::fmadd(w3, T::set1(0.22f), T::mul(ring, T::set1(0.20f)))));
    typename T::F turb = clampf(T::fmadd(rawTurb, T::set1(0.48f), T::set1(0.52f)), 0.06f, 1.0f);
    turb = lerpf(T::set1(0.78f), turb, clampf(T::set1(job.turbStrength), 0.0f, 1.5f));

    // Relativistic Doppler beaming & Kerr gravitational redshift
    typename T::F invR = T::div(T::set1(1.0f), r);
    Vec3 vDir = v3(T::mul(hitPos.z, invR), T::set1(0.0f), T::mul(T::sub(T::set1(0.0f), hitPos.x), invR));
    Vec3 kPhot = v3_norm(v3_scale(hitVel, T::set1(-1.0f)));
    typename T::F cosTh = v3_dot(kPhot, vDir);

    typename T::F vOrb = clampf(T::div(T::set1(1.0f), T::max(T::add(T::sqrt(r), spin), T::set1(0.5f))), 0.0f, 0.88f);
    typename T::F gamma = T::inv_sqrt(T::max(T::fnmadd(vOrb, vOrb, T::set1(1.0f)), T::set1(0.05f)));
    typename T::F lapseSq = T::max(T::sub(T::set1(1.0f), T::div(T::mul(T::set1(2.0f), r),
                                          T::add(r2, T::mul(spin, spin)))), T::set1(0.05f));
    typename T::F lapse = T::sqrt(lapseSq);
    typename T::F dopp = T::div(T::set1(1.0f), T::mul(gamma, T::max(T::fnmadd(vOrb, cosTh, T::set1(1.0f)), T::set1(0.12f))));
    typename T::F g = lerpf(T::set1(1.0f), T::mul(lapse, dopp), T::set1(job.dopplerStrength));

    typename T::F beam = fast_pow(clampf(g, 0.18f, 2.6f), 3.2f);
    typename T::F tApp = T::mul(tNorm, clampf(g, 0.35f, 2.1f));

    Vec3 col;
    if (job.useBlackbody) {
        typename T::F tempK = T::fmadd(tApp, T::set1(4200.0f), T::set1(1150.0f));
        col = blackbody_rgb(tempK);
    } else {
        col = sample_palette(job, clampf(T::mul(tApp, T::set1(0.85f)), 0.0f, 1.0f));
    }

    typename T::F intensity = T::mul(T::mul(T::mul(env, turb), beam),
                                     T::fmadd(T::set1(2.6f), tNorm, T::set1(0.35f)));
    outEmit = v3_scale(col, intensity);
    outAlpha = clampf(T::mul(T::mul(env, turb), T::set1(job.discDensity * 0.92f)), 0.0f, 0.96f);
}

static inline void trace_bundle(const BlackHoleK::Job& job, int x0, int y) {
    typename T::I px = T::add_i(T::set1_i(x0), T::iota());
    typename T::M active = T::lane_lt_i(px, job.w);
    if (!T::any(active)) return;

    typename T::F u = T::div(T::add(T::to_float(px), T::set1(0.5f)), T::set1((float)job.w));
    typename T::F v = T::set1(((float)y + 0.5f) / (float)job.h);

    typename T::F sx = T::mul(T::sub(u, T::set1(job.safeCx)), T::set1(2.0f * job.aspect * job.tanHalfFov));
    typename T::F sy = T::mul(T::sub(T::set1(job.safeCy), v), T::set1(2.0f * job.tanHalfFov));

    Vec3 pos = v3_set(job.camPos);
    Vec3 camR = v3_set(job.camRight);
    Vec3 camU = v3_set(job.camUp);
    Vec3 camF = v3_set(job.camForward);
    Vec3 vel = v3_norm(v3_add(camF, v3_add(v3_scale(camR, sx), v3_scale(camU, sy))));

    typename T::F spin = T::set1(job.spin);
    typename T::F spin2 = T::mul(spin, spin);
    Vec3 acc = geodesic_accel(pos, vel, spin);

    Vec3 accum = v3(T::set1(0.0f), T::set1(0.0f), T::set1(0.0f));
    typename T::F transp = T::set1(1.0f);
    typename T::F minR = T::set1(1e6f);
    Vec3 escDir = vel;
    typename T::M hitSky = T::mask_none();

    const int maxSteps = job.maxSteps;
    for (int step = 0; step < maxSteps; ++step) {
        if (!T::any(active)) break;

        typename T::F r2 = v3_dot(pos, pos);
        typename T::F r = T::sqrt(T::max(r2, T::set1(1e-4f)));
        minR = T::select(active, T::min(minR, r), minR);

        typename T::F dt = clampf(T::mul(T::set1(0.055f), T::sub(r, T::set1(0.60f * job.rHorizon))), 0.016f, 0.85f);
        typename T::F dt2 = T::mul(T::set1(0.5f), T::mul(dt, dt));

        // Velocity Verlet step
        Vec3 pos1 = v3_add(pos, v3_fmadd(vel, dt, v3_scale(acc, dt2)));
        Vec3 velHalf = v3_fmadd(acc, dt, vel);
        Vec3 acc1 = geodesic_accel(pos1, velHalf, spin);
        Vec3 vel1 = v3_fmadd(v3_add(acc, acc1), T::mul(T::set1(0.5f), dt), vel);

        // Kerr frame-dragging twist around +Y spin axis (backward ray: -omega_drag * dt)
        if (job.spin != 0.0f) {
            typename T::F r3 = T::mul(r2, r);
            typename T::F denom = T::add(r3, T::fmadd(spin2, r, T::mul(T::set1(2.0f), spin2)));
            typename T::F dphi = T::div(T::mul(T::set1(-2.0f), T::mul(spin, dt)), T::max(denom, T::set1(0.4f)));
            typename T::F cd = fast_cos(dphi), sd = fast_sin(dphi);
            typename T::F pxn = T::fmadd(pos1.x, cd, T::mul(pos1.z, sd));
            typename T::F pzn = T::sub(T::mul(pos1.z, cd), T::mul(pos1.x, sd));
            typename T::F vxn = T::fmadd(vel1.x, cd, T::mul(vel1.z, sd));
            typename T::F vzn = T::sub(T::mul(vel1.z, cd), T::mul(vel1.x, sd));
            pos1.x = pxn; pos1.z = pzn;
            vel1.x = vxn; vel1.z = vzn;
        }

        // Equatorial plane (y = 0) crossing detection
        typename T::M crossUp = T::and_m(T::cmp_lt(pos.y, T::set1(0.0f)), T::cmp_ge(pos1.y, T::set1(0.0f)));
        typename T::M crossDn = T::and_m(T::cmp_gt(pos.y, T::set1(0.0f)), T::cmp_le(pos1.y, T::set1(0.0f)));
        typename T::M crossed = T::and_m(active, T::or_m(crossUp, crossDn));

        if (T::any(crossed)) {
            typename T::F dy = T::sub(pos.y, pos1.y);
            typename T::F safeDy = T::select(T::cmp_gt(T::abs(dy), T::set1(1e-6f)), dy, T::set1(1e-6f));
            typename T::F frac = clampf(T::div(pos.y, safeDy), 0.0f, 1.0f);
            Vec3 hitPos = v3(lerpf(pos.x, pos1.x, frac), T::set1(0.0f), lerpf(pos.z, pos1.z, frac));
            Vec3 hitVel = v3(lerpf(vel.x, vel1.x, frac), lerpf(vel.y, vel1.y, frac), lerpf(vel.z, vel1.z, frac));

            typename T::F rDisc2 = T::add(T::mul(hitPos.x, hitPos.x), T::mul(hitPos.z, hitPos.z));
            typename T::M inRing = T::and_m(crossed,
                T::and_m(T::cmp_ge(rDisc2, T::set1(job.rIsco * job.rIsco * 0.84f)),
                         T::cmp_le(rDisc2, T::set1(job.rOut * job.rOut))));
            if (T::any(inRing)) {
                Vec3 emit;
                typename T::F alpha;
                eval_disc(job, hitPos, hitVel, emit, alpha);
                alpha = T::select(inRing, alpha, T::set1(0.0f));
                typename T::F w = T::mul(transp, alpha);
                accum = v3_add(accum, v3_scale(emit, w));
                transp = T::mul(transp, T::sub(T::set1(1.0f), alpha));
            }
        }

        typename T::F r1_2 = v3_dot(pos1, pos1);
        typename T::M captured = T::cmp_lt(r1_2, T::set1(job.rCapture * job.rCapture));
        typename T::M escaped  = T::cmp_gt(r1_2, T::set1(job.rEscape * job.rEscape));
        typename T::M opaque   = T::cmp_lt(transp, T::set1(0.004f));

        typename T::M newlyEsc = T::and_m(active, T::andnot_m(captured, escaped));
        hitSky = T::or_m(hitSky, newlyEsc);
        escDir.x = T::select(newlyEsc, vel1.x, escDir.x);
        escDir.y = T::select(newlyEsc, vel1.y, escDir.y);
        escDir.z = T::select(newlyEsc, vel1.z, escDir.z);

        active = T::andnot_m(T::or_m(T::or_m(captured, escaped), opaque), active);
        pos = pos1;
        vel = vel1;
        acc = acc1;
    }

    // Any remaining active rays that neither captured nor crossed rEscape still escaped far enough
    typename T::M remEsc = T::and_m(active, T::cmp_gt(v3_dot(pos, pos), T::set1(job.rCapture * job.rCapture * 1.4f)));
    hitSky = T::or_m(hitSky, remEsc);
    escDir.x = T::select(remEsc, vel.x, escDir.x);
    escDir.y = T::select(remEsc, vel.y, escDir.y);
    escDir.z = T::select(remEsc, vel.z, escDir.z);

    if (T::any(hitSky)) {
        Vec3 sky = eval_sky(escDir, T::set1(job.starStrength));
        typename T::F w = T::select(hitSky, transp, T::set1(0.0f));
        accum = v3_add(accum, v3_scale(sky, w));
    }

    // Razor-sharp photon-ring & soft corona glow for rays grazing the photon sphere
    if (job.glowStrength > 0.0f) {
        typename T::F rPh = T::set1(1.5f * job.rHorizon);
        typename T::F dPh = T::sub(minR, rPh);
        typename T::F dPh2 = T::mul(dPh, dPh);
        typename T::F sharpRing = T::mul(fast_exp(T::mul(dPh2, T::set1(-26.0f))), T::set1(0.32f));
        typename T::F softHalo  = T::mul(fast_exp(T::mul(dPh2, T::set1(-2.8f))), T::set1(0.11f));
        typename T::F ringGlow = T::mul(T::add(sharpRing, softHalo), T::set1(job.glowStrength));
        ringGlow = T::select(hitSky, ringGlow, T::mul(ringGlow, T::set1(0.18f)));
        Vec3 glowCol = job.useBlackbody
            ? v3(T::set1(1.0f), T::set1(0.70f), T::set1(0.38f))
            : sample_palette(job, T::set1(0.84f));
        accum = v3_add(accum, v3_scale(glowCol, ringGlow));
    }

    // Exposure + ACES filmic tonemapping + sRGB gamma
    accum = v3_scale(accum, T::set1(job.exposure));
    auto aces = [&](typename T::F c) {
        c = T::max(c, T::set1(0.0f));
        typename T::F num = T::mul(c, T::fmadd(c, T::set1(2.51f), T::set1(0.03f)));
        typename T::F den = T::fmadd(c, T::fmadd(c, T::set1(2.43f), T::set1(0.59f)), T::set1(0.14f));
        return clampf(T::div(num, den), 0.0f, 1.0f);
    };
    typename T::F rOut = fast_pow(aces(accum.x), 1.0f / 2.2f);
    typename T::F gOut = fast_pow(aces(accum.y), 1.0f / 2.2f);
    typename T::F bOut = fast_pow(aces(accum.z), 1.0f / 2.2f);

    typename T::M valid = T::lane_lt_i(px, job.w);
    T::pack_store_rgba(job.outRgba + (size_t)y * job.w + x0, valid, rOut, gOut, bOut);
}

static inline void trace_tile(const BlackHoleK::Job& job, int tileX, int tileY) {
    const int xStart = tileX * job.tileSize;
    const int yStart = tileY * job.tileSize;
    const int xEnd = xStart + job.tileSize < job.w ? xStart + job.tileSize : job.w;
    const int yEnd = yStart + job.tileSize < job.h ? yStart + job.tileSize : job.h;
    for (int y = yStart; y < yEnd; ++y) {
        for (int x = xStart; x < xEnd; x += T::N) {
            trace_bundle(job, x, y);
        }
    }
}
