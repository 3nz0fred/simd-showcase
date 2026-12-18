// The bit-sliced adder tree, written once over an "Ops" type O (scalar, AVX2 or AVX-512). Include it
// inside an anonymous namespace after defining O and including <cstring> + life_kernels.h.
//
// O provides: using V; static constexpr int N (64-bit words per vector); load/store (unaligned),
// and_/or_/xor_, andn(a,b) = ~a & b, zero/ones, shl1/shr1/shl63/shr63 (per 64-bit lane shifts),
// xor3(a,b,c), maj(a,b,c), lifeA(u0,k1,u1) = (u0 ^ k1) & ~u1, lifeB(t,s0,alive) = t & (s0 | alive).
//
// Per row: horizontal carry-save sums of the west/middle/east neighbours (full adder on the three, half
// adder on west+east for the centre row). Vertically the three row-sums are combined with two more full
// adders giving the neighbour count as four bit-planes s0..s3 on every cell of the vector at once.
template <class O, bool kLife>
inline void StepBandT(const LifeK::Job& j, int y0, int y1, uint64_t* scr)
{
    using V = typename O::V;
    constexpr int N = O::N;
    const int wpr = j.wpr, h = j.h;
    const size_t S = (size_t)wpr;
    uint64_t* pad = scr;                       // wpr + 2 words, plus slack for the last vector's loads
    uint64_t* base = scr + S + 32;
    struct Row { uint64_t *rs, *rc, *hs, *hc; };
    Row slot[3];
    for (int i = 0; i < 3; ++i) {
        uint64_t* b = base + (size_t)i * 4 * S;
        slot[i] = { b, b + S, b + 2 * S, b + 3 * S };
    }
    auto hrow = [&](int y, const Row& r) {
        y = ((y % h) + h) % h;
        const uint64_t* src = j.cur + (size_t)y * S;
        pad[0] = src[wpr - 1];
        std::memcpy(pad + 1, src, S * sizeof(uint64_t));
        pad[wpr + 1] = src[0];
        for (int k = 0; k < wpr; k += N) {
            const V m = O::load(pad + 1 + k), p = O::load(pad + k), q = O::load(pad + 2 + k);
            const V w = O::or_(O::shl1(m), O::shr63(p));   // west neighbour of every bit
            const V e = O::or_(O::shr1(m), O::shl63(q));   // east neighbour of every bit
            O::store(r.rs + k, O::xor3(w, m, e));          // ones of w+m+e
            O::store(r.rc + k, O::maj(w, m, e));           // twos of w+m+e
            O::store(r.hs + k, O::xor_(w, e));             // ones of w+e   (centre row: no middle)
            O::store(r.hc + k, O::and_(w, e));
        }
    };
    Row a = slot[0], b = slot[1], c = slot[2];
    hrow(y0 - 1, a);
    hrow(y0, b);
    for (int y = y0; y < y1; ++y) {
        hrow(y + 1, c);
        uint64_t* dst = j.next + (size_t)y * S;
        const uint64_t* cur = j.cur + (size_t)y * S;
        for (int k = 0; k < wpr; k += N) {
            const V as = O::load(a.rs + k), ac = O::load(a.rc + k);
            const V cs = O::load(c.rs + k), cc = O::load(c.rc + k);
            const V bs = O::load(b.hs + k), bc = O::load(b.hc + k);
            const V alive = O::load(cur + k);
            const V s0 = O::xor3(as, cs, bs), k1 = O::maj(as, cs, bs);   // ones column
            const V u0 = O::xor3(ac, cc, bc), u1 = O::maj(ac, cc, bc);   // twos column
            V res;
            if constexpr (kLife) {
                // count = s0 + 2*(u0+k1) + 4*u1.  Count 2 or 3  <=>  (u0^k1) & ~u1 ; survive needs s0|alive.
                res = O::lifeB(O::lifeA(u0, k1, u1), s0, alive);
            } else {
                const V s1 = O::xor_(u0, k1), cr = O::and_(u0, k1);
                const V s2 = O::xor_(u1, cr), s3 = O::and_(u1, cr);
                const V ones = O::ones();
                const V L[4] = { O::andn(O::or_(s0, s1), ones), O::andn(s1, s0), O::andn(s0, s1), O::and_(s0, s1) };
                const V H[3] = { O::andn(O::or_(s2, s3), ones), O::andn(s3, s2), O::andn(s2, s3) };
                V born = O::zero(), stay = O::zero();
                for (int n = 0; n <= 8; ++n) {
                    if (!(((j.birth | j.survive) >> n) & 1)) continue;
                    const V eq = O::and_(H[n >> 2], L[n & 3]);
                    if ((j.birth >> n) & 1) born = O::or_(born, eq);
                    if ((j.survive >> n) & 1) stay = O::or_(stay, eq);
                }
                res = O::or_(O::andn(alive, born), O::and_(alive, stay));
            }
            O::store(dst + k, res);
        }
        const Row t = a; a = b; b = c; c = t;
    }
}
