// Generic Mandelbrot loop, instantiated once per ISA with a traits struct `V`.
// Include this INSIDE an anonymous namespace so every instantiation has internal
// linkage and is compiled only with that translation unit's /arch flags.
//
// V must provide:
//   N                       lanes per vector
//   Real, Mask, Count       vector types
//   set1(double), ramp(base, step)  -> base + lane*step
//   add, sub, mul, fma(a,b,c) = a*b + c
//   le(a, b) -> Mask, any(Mask) -> bool
//   czero() -> Count, inc(Count, Mask) -> Count (adds 1 where mask set)
//   store(Count, uint16_t* out)  writes N counts

// Optional hook: V::keep(mask, newValue, oldValue) lets a tier freeze escaped
// lanes (e.g. SSE4.1 BLENDVPD). Tiers without it just take the new value.
template <class V>
static auto mandel_keep(int, typename V::Mask m, typename V::Real n, typename V::Real o) -> decltype(V::keep(m, n, o))
{ return V::keep(m, n, o); }
template <class V>
static typename V::Real mandel_keep(long, typename V::Mask, typename V::Real n, typename V::Real) { return n; }

template <class V, int U>
static void mandel_run(const FractalParams& p, int x0, int y0, int w, int h, uint16_t* iters)
{
    constexpr int STEP = V::N * U;
    const typename V::Real four = V::set1(4.0);
    const double halfW = p.width * 0.5, halfH = p.height * 0.5;

    for (int y = y0; y < y0 + h; ++y) {
        const typename V::Real ci = V::set1(p.cy - (y - halfH) * p.scale);
        uint16_t* row = iters + (size_t)y * (size_t)p.width;

        for (int x = x0; x < x0 + w; x += STEP) {
            typename V::Real cr[U], zr[U], zi[U];
            typename V::Count cnt[U];
            for (int u = 0; u < U; ++u) {
                cr[u]  = V::ramp(p.cx + (x + u * V::N - halfW) * p.scale, p.scale);
                zr[u]  = V::set1(0.0);
                zi[u]  = V::set1(0.0);
                cnt[u] = V::czero();
            }

            for (int i = 0; i < p.maxIter; ++i) {
                bool active = false;
                for (int u = 0; u < U; ++u) {      // U independent dependency chains
                    const typename V::Real zr2 = V::mul(zr[u], zr[u]);
                    const typename V::Real zi2 = V::mul(zi[u], zi[u]);
                    const typename V::Mask m   = V::le(V::add(zr2, zi2), four);
                    cnt[u] = V::inc(cnt[u], m);
                    active |= V::any(m);
                    const typename V::Real nzi = V::fma(V::add(zr[u], zr[u]), zi[u], ci);   // 2*zr*zi + ci
                    const typename V::Real nzr = V::add(V::sub(zr2, zi2), cr[u]);           // zr^2 - zi^2 + cr
                    zi[u] = mandel_keep<V>(0, m, nzi, zi[u]);
                    zr[u] = mandel_keep<V>(0, m, nzr, zr[u]);
                }
                if (!active) break;
            }

            if (x + STEP <= x0 + w) {
                for (int u = 0; u < U; ++u) V::store(cnt[u], row + x + u * V::N);
            } else {
                alignas(64) uint16_t tmp[STEP];
                for (int u = 0; u < U; ++u) V::store(cnt[u], tmp + u * V::N);
                const int n = x0 + w - x;
                for (int k = 0; k < n; ++k) row[x + k] = tmp[k];
            }
        }
    }
}

template <class V>
static void mandel_dispatch(const FractalParams& p, int x0, int y0, int w, int h, uint16_t* iters)
{
    switch (p.unroll) {
    case 4:  mandel_run<V, 4>(p, x0, y0, w, h, iters); break;
    case 2:  mandel_run<V, 2>(p, x0, y0, w, h, iters); break;
    default: mandel_run<V, 1>(p, x0, y0, w, h, iters); break;
    }
}

// ---------------------------------------------------------------------------
// Other formulas, Julia sets and smooth colouring. A separate loop, so the benchmarked one above
// keeps exactly the code it had. Escaped lanes are frozen here (V::sel), which both preserves the
// escaping z for smooth colouring and makes the escape test sticky (needed for Julia sets with |c| > 2).
// V additionally provides: sel(mask, a, b) -> mask ? a : b, abs(Real), storeReal(Real, double*).
// ---------------------------------------------------------------------------
template <class V, int U, int F, bool Smooth>
static void fractal_run(const FractalParams& p, const FractalVariant& fv, int x0, int y0, int w, int h, uint32_t* out)
{
    constexpr int STEP = V::N * U;
    using Real = typename V::Real;
    const Real bail = V::set1(Smooth ? 65536.0 : 4.0);
    const double halfW = p.width * 0.5, halfH = p.height * 0.5;
    const bool julia = fv.formula == kJulia;

    for (int y = y0; y < y0 + h; ++y) {
        const Real py = V::set1(p.cy - (y - halfH) * p.scale);
        uint32_t* row = out + (size_t)y * (size_t)p.width;

        for (int x = x0; x < x0 + w; x += STEP) {
            Real cr[U], ci[U], zr[U], zi[U];
            typename V::Count cnt[U];
            for (int u = 0; u < U; ++u) {
                const Real px = V::ramp(p.cx + (x + u * V::N - halfW) * p.scale, p.scale);
                zr[u] = julia ? px : V::set1(0.0);
                zi[u] = julia ? py : V::set1(0.0);
                cr[u] = julia ? V::set1(fv.jx) : px;
                ci[u] = julia ? V::set1(fv.jy) : py;
                cnt[u] = V::czero();
            }

            for (int i = 0; i < p.maxIter; ++i) {
                bool active = false;
                for (int u = 0; u < U; ++u) {
                    const Real zr2 = V::mul(zr[u], zr[u]);
                    const Real zi2 = V::mul(zi[u], zi[u]);
                    const typename V::Mask m = V::le(V::add(zr2, zi2), bail);
                    cnt[u] = V::inc(cnt[u], m);
                    active |= V::any(m);
                    Real nr, ni;
                    if constexpr (F == kMultibrot3) {          // z^3
                        const Real zr23 = V::add(V::add(zr2, zr2), zr2), zi23 = V::add(V::add(zi2, zi2), zi2);
                        nr = V::fma(zr[u], V::sub(zr2, zi23), cr[u]);
                        ni = V::fma(zi[u], V::sub(zr23, zi2), ci[u]);
                    } else if constexpr (F == kMultibrot4) {   // (z^2)^2
                        const Real a = V::sub(zr2, zi2), b = V::mul(V::add(zr[u], zr[u]), zi[u]);
                        nr = V::add(V::sub(V::mul(a, a), V::mul(b, b)), cr[u]);
                        ni = V::fma(V::add(a, a), b, ci[u]);
                    } else {
                        nr = V::add(V::sub(zr2, zi2), cr[u]);
                        if constexpr (F == kBurningShip) {     // drawn with the imaginary axis down, as is usual
                            const Real t = V::abs(V::mul(zr[u], zi[u]));
                            ni = V::sub(ci[u], V::add(t, t));
                        } else if constexpr (F == kTricorn) {  // conj(z)^2
                            ni = V::sub(ci[u], V::mul(V::add(zr[u], zr[u]), zi[u]));
                        } else {
                            ni = V::fma(V::add(zr[u], zr[u]), zi[u], ci[u]);
                        }
                    }
                    zr[u] = V::sel(m, nr, zr[u]);
                    zi[u] = V::sel(m, ni, zi[u]);
                }
                if (!active) break;
            }

            uint16_t n16[STEP];
            double mag[STEP];
            for (int u = 0; u < U; ++u) {
                V::store(cnt[u], n16 + u * V::N);
                if constexpr (Smooth) V::storeReal(V::add(V::mul(zr[u], zr[u]), V::mul(zi[u], zi[u])), mag + u * V::N);
            }
            const int n = x0 + w - x < STEP ? x0 + w - x : STEP;
            for (int k = 0; k < n; ++k) {
                if constexpr (Smooth) row[x + k] = n16[k] >= p.maxIter ? n16[k] : fractal_pack_smooth(n16[k], mag[k], fv.formula);
                else row[x + k] = n16[k];
            }
        }
    }
}

template <class V, int F, bool Smooth>
static void fractal_unroll(const FractalParams& p, const FractalVariant& v, int x0, int y0, int w, int h, uint32_t* out)
{
    switch (p.unroll) {
    case 4:  fractal_run<V, 4, F, Smooth>(p, v, x0, y0, w, h, out); break;
    case 2:  fractal_run<V, 2, F, Smooth>(p, v, x0, y0, w, h, out); break;
    default: fractal_run<V, 1, F, Smooth>(p, v, x0, y0, w, h, out); break;
    }
}

template <class V, int F>
static void fractal_smooth(const FractalParams& p, const FractalVariant& v, int x0, int y0, int w, int h, uint32_t* out)
{
    if (v.smooth) fractal_unroll<V, F, true>(p, v, x0, y0, w, h, out);
    else fractal_unroll<V, F, false>(p, v, x0, y0, w, h, out);
}

template <class V>
static void fractal_dispatch(const FractalParams& p, const FractalVariant& v, int x0, int y0, int w, int h, uint32_t* out)
{
    switch (v.formula) {
    case kBurningShip: fractal_smooth<V, kBurningShip>(p, v, x0, y0, w, h, out); break;
    case kTricorn:     fractal_smooth<V, kTricorn>(p, v, x0, y0, w, h, out); break;
    case kMultibrot3:  fractal_smooth<V, kMultibrot3>(p, v, x0, y0, w, h, out); break;
    case kMultibrot4:  fractal_smooth<V, kMultibrot4>(p, v, x0, y0, w, h, out); break;
    default:           fractal_smooth<V, kMandelbrot>(p, v, x0, y0, w, h, out); break;   // Mandelbrot and Julia
    }
}
