// AVX-512 traits shared by the AVX-512 and AVX10.1 tiers (AVX10.1 at 512 bits
// is the same instruction set; only the CPUID enumeration differs).
// Highlights: 8 x FP64 lanes, dedicated opmask registers (k0-k7) for the
// escape test, masked adds for the counters, and VPMOVQW down-conversion.
struct VAvx512 {
    static constexpr int N = 8;
    using Real = __m512d; using Mask = __mmask8; using Count = __m512i;
    static Real set1(double v) { return _mm512_set1_pd(v); }
    static Real ramp(double base, double step) {
        return _mm512_fmadd_pd(_mm512_set1_pd(step), _mm512_set_pd(7, 6, 5, 4, 3, 2, 1, 0), _mm512_set1_pd(base));
    }
    static Real add(Real a, Real b) { return _mm512_add_pd(a, b); }
    static Real sub(Real a, Real b) { return _mm512_sub_pd(a, b); }
    static Real mul(Real a, Real b) { return _mm512_mul_pd(a, b); }
    static Real fma(Real a, Real b, Real c) { return _mm512_fmadd_pd(a, b, c); }
    static Mask le(Real a, Real b) { return _mm512_cmp_pd_mask(a, b, _CMP_LE_OQ); }
    static bool any(Mask m) { return m != 0; }
    static Real sel(Mask m, Real a, Real b) { return _mm512_mask_mov_pd(b, m, a); }
    static Real abs(Real a) { return _mm512_abs_pd(a); }
    static void storeReal(Real a, double* out) { _mm512_storeu_pd(out, a); }
    static Count czero() { return _mm512_setzero_si512(); }
    static Count inc(Count c, Mask m) { return _mm512_mask_add_epi64(c, m, c, _mm512_set1_epi64(1)); }
    static void store(Count c, uint16_t* out) {
        _mm_storeu_si128((__m128i*)out, _mm512_cvtepi64_epi16(c));   // VPMOVQW: 8 x i64 -> 8 x i16
    }
};
