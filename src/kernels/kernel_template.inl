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
