#include "perturb.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <vector>

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

namespace {

constexpr uint64_t kMsbBit = 1ULL << 63;

inline void MulU64(uint64_t a, uint64_t b, uint64_t& lo, uint64_t& hi)
{
#if defined(_MSC_VER) && defined(_M_X64)
    lo = _umul128(a, b, &hi);
#else
    const uint64_t a0 = (uint32_t)a, a1 = a >> 32;
    const uint64_t b0 = (uint32_t)b, b1 = b >> 32;
    const uint64_t p00 = a0 * b0;
    const uint64_t p01 = a0 * b1;
    const uint64_t p10 = a1 * b0;
    const uint64_t p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (uint32_t)p01 + (uint32_t)p10;
    lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
    hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
#endif
}

inline unsigned char AddCarryU64(unsigned char c, uint64_t a, uint64_t b, uint64_t& out)
{
#if defined(_MSC_VER) && defined(_M_X64)
    return _addcarry_u64(c, a, b, &out);
#else
    const uint64_t s1 = a + b;
    const unsigned char c1 = s1 < a ? 1 : 0;
    const uint64_t s2 = s1 + c;
    const unsigned char c2 = s2 < s1 ? 1 : 0;
    out = s2;
    return (unsigned char)(c1 | c2);
#endif
}

inline unsigned char SubBorrowU64(unsigned char b_in, uint64_t a, uint64_t b, uint64_t& out)
{
#if defined(_MSC_VER) && defined(_M_X64)
    return _subborrow_u64(b_in, a, b, &out);
#else
    const uint64_t d1 = a - b;
    const unsigned char b1 = a < b ? 1 : 0;
    const uint64_t d2 = d1 - b_in;
    const unsigned char b2 = d1 < b_in ? 1 : 0;
    out = d2;
    return (unsigned char)(b1 | b2);
#endif
}

int CmpAbs(const BigReal& a, const BigReal& b)
{
    const bool az = a.IsZero();
    const bool bz = b.IsZero();
    if (az && bz) return 0;
    if (az) return -1;
    if (bz) return 1;
    if (a.exp != b.exp) return a.exp < b.exp ? -1 : 1;
    for (int i = 3; i >= 0; --i) {
        if (a.limb[i] != b.limb[i]) return a.limb[i] < b.limb[i] ? -1 : 1;
    }
    return 0;
}

// Rounds a 5-limb normalized value (acc[4] has bit 63 set) + sticky bit to 4 limbs.
BigReal RoundNormalized5(uint64_t acc[5], bool sticky, int64_t exp, bool neg)
{
    const bool roundBit = (acc[0] & kMsbBit) != 0;
    const bool stickyLow = sticky || ((acc[0] & (kMsbBit - 1)) != 0);
    if (roundBit && (stickyLow || (acc[1] & 1ULL))) {
        unsigned char c = 1;
        for (int i = 1; i <= 4 && c; ++i) {
            c = AddCarryU64(0, acc[i], c, acc[i]);
        }
        if (c) {
            acc[4] = kMsbBit;
            acc[3] = acc[2] = acc[1] = 0;
            ++exp;
        }
    }
    BigReal r;
    r.limb[0] = acc[1];
    r.limb[1] = acc[2];
    r.limb[2] = acc[3];
    r.limb[3] = acc[4];
    r.exp = (int32_t)exp;
    r.neg = neg;
    return r;
}

// Shifts a 4-limb mantissa (placed in [0, L0, L1, L2, L3]) right by `shift` bits (0 <= shift < 320).
void ShiftRight5(const BigReal& v, int shift, uint64_t out[5], bool& sticky)
{
    const uint64_t src[5] = { 0, v.limb[0], v.limb[1], v.limb[2], v.limb[3] };
    const int wordShift = shift / 64;
    const int bitShift = shift % 64;
    sticky = false;
    for (int i = 0; i < wordShift && i < 5; ++i) {
        if (src[i] != 0) sticky = true;
    }
    if (bitShift > 0 && wordShift < 5) {
        if ((src[wordShift] & ((1ULL << bitShift) - 1ULL)) != 0) sticky = true;
    }
    for (int i = 0; i < 5; ++i) {
        const int s = i + wordShift;
        if (s >= 5) {
            out[i] = 0;
        } else {
            uint64_t lo = src[s] >> bitShift;
            uint64_t hi = (bitShift > 0 && s + 1 < 5) ? (src[s + 1] << (64 - bitShift)) : 0;
            out[i] = lo | hi;
        }
    }
}

// Assumes |a| >= |b|, neither zero.
BigReal AddAbsOrdered(const BigReal& a, const BigReal& b, bool neg)
{
    const int64_t diff64 = (int64_t)a.exp - (int64_t)b.exp;
    if (diff64 >= 260) {
        BigReal r = a;
        r.neg = neg;
        return r;
    }
    uint64_t bb[5];
    bool sticky = false;
    ShiftRight5(b, (int)diff64, bb, sticky);

    uint64_t acc[5] = { bb[0], a.limb[0], a.limb[1], a.limb[2], a.limb[3] };
    unsigned char carry = 0;
    for (int i = 1; i < 5; ++i) {
        carry = AddCarryU64(carry, acc[i], bb[i], acc[i]);
    }
    int64_t exp = a.exp;
    if (carry) {
        if ((acc[0] & 1ULL) != 0) sticky = true;
        for (int i = 0; i < 4; ++i) {
            acc[i] = (acc[i] >> 1) | (acc[i + 1] << 63);
        }
        acc[4] = (acc[4] >> 1) | kMsbBit;
        ++exp;
    }
    return RoundNormalized5(acc, sticky, exp, neg);
}

// Assumes |a| >= |b|, neither zero.
BigReal SubAbsOrdered(const BigReal& a, const BigReal& b, bool neg)
{
    const int64_t diff64 = (int64_t)a.exp - (int64_t)b.exp;
    if (diff64 >= 260) {
        BigReal r = a;
        r.neg = neg;
        return r;
    }
    uint64_t bb[5];
    bool sticky = false;
    ShiftRight5(b, (int)diff64, bb, sticky);

    uint64_t acc[5] = { 0, a.limb[0], a.limb[1], a.limb[2], a.limb[3] };
    // If non-zero bits were discarded below acc[0], subtracting them borrows 1 from acc[0],
    // leaving a positive fractional remainder (sticky stays true).
    unsigned char borrow = sticky ? 1 : 0;
    for (int i = 0; i < 5; ++i) {
        borrow = SubBorrowU64(borrow, acc[i], bb[i], acc[i]);
    }

    int top = 4;
    while (top >= 0 && acc[top] == 0) --top;
    if (top < 0) return BigReal{};

    int64_t exp = a.exp;
    const int wordShift = 4 - top;
    if (wordShift > 0) {
        for (int i = 4; i >= wordShift; --i) acc[i] = acc[i - wordShift];
        for (int i = wordShift - 1; i >= 0; --i) acc[i] = 0;
        exp -= (int64_t)wordShift * 64;
    }
    const int bitShift = std::countl_zero(acc[4]);
    if (bitShift > 0) {
        for (int i = 4; i > 0; --i) {
            acc[i] = (acc[i] << bitShift) | (acc[i - 1] >> (64 - bitShift));
        }
        acc[0] <<= bitShift;
        exp -= bitShift;
    }
    return RoundNormalized5(acc, sticky, exp, neg);
}

BigReal AddSigned(const BigReal& a, const BigReal& b, bool bNeg)
{
    if (a.IsZero()) {
        if (b.IsZero()) return BigReal{};
        BigReal r = b;
        r.neg = bNeg;
        return r;
    }
    if (b.IsZero()) return a;

    const int cmp = CmpAbs(a, b);
    if (a.neg == bNeg) {
        return cmp >= 0 ? AddAbsOrdered(a, b, a.neg) : AddAbsOrdered(b, a, a.neg);
    }
    if (cmp == 0) return BigReal{};
    return cmp > 0 ? SubAbsOrdered(a, b, a.neg) : SubAbsOrdered(b, a, bNeg);
}

BigReal Pow10(uint32_t exp10)
{
    BigReal base = BigReal::FromUInt64(10);
    BigReal res = BigReal::FromUInt64(1);
    while (exp10 > 0) {
        if (exp10 & 1U) res *= base;
        exp10 >>= 1;
        if (exp10 > 0) base *= base;
    }
    return res;
}

} // namespace

BigReal BigReal::FromUInt64(uint64_t v)
{
    if (v == 0) return BigReal{};
    const int lz = std::countl_zero(v);
    BigReal r;
    r.limb[3] = v << lz;
    r.exp = 63 - lz;
    r.neg = false;
    return r;
}

BigReal BigReal::FromDouble(double v)
{
    if (v == 0.0 || !std::isfinite(v)) return BigReal{};
    const uint64_t bits = std::bit_cast<uint64_t>(v);
    const bool sign = (bits >> 63) != 0;
    const int rawExp = (int)((bits >> 52) & 0x7FFULL);
    const uint64_t frac = bits & ((1ULL << 52) - 1ULL);

    BigReal r;
    r.neg = sign;
    if (rawExp > 0) {
        r.limb[3] = ((1ULL << 52) | frac) << 11;
        r.exp = rawExp - 1023;
    } else {
        const int lz = std::countl_zero(frac);
        r.limb[3] = frac << lz;
        r.exp = -1011 - lz;
    }
    return r;
}

double BigReal::ToDouble() const
{
    if (IsZero()) return 0.0;
    uint64_t top53 = limb[3] >> 11;
    const bool roundBit = ((limb[3] >> 10) & 1ULL) != 0;
    const bool sticky = ((limb[3] & 0x3FFULL) != 0) || limb[2] || limb[1] || limb[0];
    int32_t e = exp;
    if (roundBit && (sticky || (top53 & 1ULL))) {
        ++top53;
        if (top53 == (1ULL << 53)) {
            top53 >>= 1;
            ++e;
        }
    }
    const double val = std::ldexp((double)top53, e - 52);
    return neg ? -val : val;
}

BigReal BigReal::FromString(const char* s)
{
    if (!s) return BigReal{};
    while (*s && std::isspace((unsigned char)*s)) ++s;

    bool neg = false;
    if (*s == '-') { neg = true; ++s; }
    else if (*s == '+') { ++s; }

    bool seenDot = false;
    bool seenNonZero = false;
    int64_t exp10 = 0;
    BigReal val;

    // Accumulate in 18-digit chunks (10^18 < 2^60, exact in uint64_t) up to 78 significant digits.
    uint64_t chunk = 0;
    uint64_t chunkPow = 1;
    int sigDigits = 0;
    constexpr int kMaxSigDigits = 78;

    auto flushChunk = [&]() {
        if (chunkPow > 1) {
            val = val * FromUInt64(chunkPow) + FromUInt64(chunk);
            chunk = 0;
            chunkPow = 1;
        }
    };

    for (; *s; ++s) {
        const char ch = *s;
        if (ch == '.') {
            if (seenDot) break;
            seenDot = true;
            continue;
        }
        if (ch < '0' || ch > '9') break;
        const uint64_t d = (uint64_t)(ch - '0');
        if (!seenNonZero) {
            if (d == 0) {
                if (seenDot) --exp10;
                continue;
            }
            seenNonZero = true;
        }
        if (sigDigits < kMaxSigDigits) {
            chunk = chunk * 10ULL + d;
            chunkPow *= 10ULL;
            ++sigDigits;
            if (seenDot) --exp10;
            if (chunkPow == 1000000000000000000ULL) flushChunk();
        } else {
            if (!seenDot) ++exp10;
        }
    }
    flushChunk();

    if (*s == 'e' || *s == 'E') {
        ++s;
        bool eNeg = false;
        if (*s == '-') { eNeg = true; ++s; }
        else if (*s == '+') { ++s; }
        int64_t eVal = 0;
        while (*s >= '0' && *s <= '9') {
            if (eVal < 100000000LL) eVal = eVal * 10 + (*s - '0');
            ++s;
        }
        exp10 += eNeg ? -eVal : eVal;
    }

    if (val.IsZero()) return BigReal{};

    if (exp10 > 0) {
        val *= Pow10((uint32_t)exp10);
    } else if (exp10 < 0) {
        val /= Pow10((uint32_t)(-exp10));
    }
    val.neg = neg;
    return val;
}

std::string BigReal::ToString(int digits) const
{
    if (IsZero()) return "0";
    if (digits < 1) digits = 1;
    if (digits > 75) digits = 75;

    BigReal v = Abs();
    // Estimate base-10 exponent from binary exponent (log10(2) ~ 0.3010299956639812).
    int32_t e10 = (int32_t)std::floor(v.exp * 0.3010299956639812);
    const BigReal ten = FromUInt64(10);
    if (e10 > 0) v /= Pow10((uint32_t)e10);
    else if (e10 < 0) v *= Pow10((uint32_t)(-e10));

    const BigReal one = FromUInt64(1);
    while (v >= ten) { v /= ten; ++e10; }
    while (v < one)  { v *= ten; --e10; }

    std::string out;
    if (neg) out.push_back('-');
    for (int i = 0; i < digits; ++i) {
        int d = (int)v.ToDouble();
        if (d < 0) d = 0;
        if (d > 9) d = 9;
        BigReal db = FromUInt64((uint64_t)d);
        while (db > v && d > 0) { --d; db = FromUInt64((uint64_t)d); }
        while (v - db >= one && d < 9) { ++d; db = FromUInt64((uint64_t)d); }
        out.push_back((char)('0' + d));
        if (i == 0 && digits > 1) out.push_back('.');
        v = (v - db) * ten;
    }
    if (e10 != 0) {
        out.push_back('e');
        if (e10 > 0) out.push_back('+');
        out += std::to_string(e10);
    }
    return out;
}

int BigRealCmp(const BigReal& a, const BigReal& b)
{
    const bool az = a.IsZero();
    const bool bz = b.IsZero();
    if (az && bz) return 0;
    if (az) return b.neg ? 1 : -1;
    if (bz) return a.neg ? -1 : 1;
    if (a.neg != b.neg) return a.neg ? -1 : 1;
    const int c = CmpAbs(a, b);
    return a.neg ? -c : c;
}

BigReal operator+(const BigReal& a, const BigReal& b)
{
    return AddSigned(a, b, b.neg);
}

BigReal operator-(const BigReal& a, const BigReal& b)
{
    return AddSigned(a, b, !b.neg);
}

BigReal operator*(const BigReal& a, const BigReal& b)
{
    if (a.IsZero() || b.IsZero()) return BigReal{};

    uint64_t prod[8] = {};
    for (int i = 0; i < 4; ++i) {
        uint64_t carry = 0;
        for (int j = 0; j < 4; ++j) {
            uint64_t hi = 0;
            uint64_t lo = 0;
            MulU64(a.limb[i], b.limb[j], lo, hi);
            const unsigned char c1 = AddCarryU64(0, prod[i + j], lo, lo);
            const unsigned char c2 = AddCarryU64(0, lo, carry, prod[i + j]);
            carry = hi + c1 + c2;
        }
        prod[i + 4] = carry;
    }

    int64_t exp = (int64_t)a.exp + (int64_t)b.exp;
    uint64_t acc[5];
    bool sticky = false;
    if ((prod[7] & kMsbBit) != 0) {
        acc[4] = prod[7];
        acc[3] = prod[6];
        acc[2] = prod[5];
        acc[1] = prod[4];
        acc[0] = prod[3];
        sticky = (prod[2] | prod[1] | prod[0]) != 0;
        ++exp;
    } else {
        acc[4] = (prod[7] << 1) | (prod[6] >> 63);
        acc[3] = (prod[6] << 1) | (prod[5] >> 63);
        acc[2] = (prod[5] << 1) | (prod[4] >> 63);
        acc[1] = (prod[4] << 1) | (prod[3] >> 63);
        acc[0] = (prod[3] << 1) | (prod[2] >> 63);
        sticky = ((prod[2] & ((1ULL << 63) - 1ULL)) | prod[1] | prod[0]) != 0;
    }
    return RoundNormalized5(acc, sticky, exp, a.neg != b.neg);
}

BigReal operator/(const BigReal& a, const BigReal& b)
{
    if (a.IsZero() || b.IsZero()) return BigReal{};

    int64_t exp = (int64_t)a.exp - (int64_t)b.exp;
    uint64_t rem[5] = { a.limb[0], a.limb[1], a.limb[2], a.limb[3], 0 };

    auto geDivisor = [&](const uint64_t r[5]) -> bool {
        if (r[4] != 0) return true;
        for (int i = 3; i >= 0; --i) {
            if (r[i] != b.limb[i]) return r[i] > b.limb[i];
        }
        return true;
    };

    if (!geDivisor(rem)) {
        for (int i = 4; i > 0; --i) rem[i] = (rem[i] << 1) | (rem[i - 1] >> 63);
        rem[0] <<= 1;
        --exp;
    }

    uint64_t q[5] = {};
    // Produce 257 quotient bits: bits 255..0 into q[4..1] and round bit into bit 63 of q[0].
    for (int bit = 319; bit >= 63; --bit) {
        if (geDivisor(rem)) {
            unsigned char borrow = 0;
            for (int i = 0; i < 4; ++i) {
                borrow = SubBorrowU64(borrow, rem[i], b.limb[i], rem[i]);
            }
            rem[4] -= borrow;
            q[bit / 64] |= (1ULL << (bit % 64));
        }
        if (bit > 63) {
            for (int i = 4; i > 0; --i) rem[i] = (rem[i] << 1) | (rem[i - 1] >> 63);
            rem[0] <<= 1;
        }
    }

    const bool sticky = (rem[4] | rem[3] | rem[2] | rem[1] | rem[0]) != 0;
    return RoundNormalized5(q, sticky, exp, a.neg != b.neg);
}

// ===========================================================================
// Perturbation Mandelbrot + Zhuoran single-reference rebasing + shared cache
// ===========================================================================
namespace {

struct RefOrbit {
    BigReal cx;
    BigReal cy;
    int maxIter = 0;
    double bailout = 4.0;
    int len = 0;
    std::vector<double> zr;
    std::vector<double> zi;

    bool Matches(const BigReal& x, const BigReal& y, int mi, double b) const {
        return maxIter == mi && bailout == b && cx == x && cy == y;
    }
};

struct OrbitCache {
    static constexpr int kSlots = 4;
    std::shared_mutex mtx;
    std::array<std::shared_ptr<const RefOrbit>, kSlots> slots;
    int nextSlot = 0;
};

OrbitCache& GetOrbitCache()
{
    static OrbitCache cache;
    return cache;
}

std::shared_ptr<const RefOrbit> BuildOrbit(const BigReal& cx, const BigReal& cy, int maxIter, double bailout)
{
    auto orb = std::make_shared<RefOrbit>();
    orb->cx = cx;
    orb->cy = cy;
    orb->maxIter = maxIter;
    orb->bailout = bailout;
    orb->zr.reserve((size_t)maxIter + 1);
    orb->zi.reserve((size_t)maxIter + 1);

    BigReal zr_b;
    BigReal zi_b;
    orb->zr.push_back(0.0);
    orb->zi.push_back(0.0);

    int len = 0;
    for (int k = 0; k < maxIter; ++k) {
        const BigReal zr2 = zr_b * zr_b;
        const BigReal zi2 = zi_b * zi_b;
        const BigReal twoZrZi = (zr_b * zi_b);
        // Multiply by 2 via exponent increment when non-zero (exact, free).
        BigReal twoZrZi2 = twoZrZi;
        if (!twoZrZi2.IsZero()) ++twoZrZi2.exp;

        zr_b = zr2 - zi2 + cx;
        zi_b = twoZrZi2 + cy;

        const double zr_d = zr_b.ToDouble();
        const double zi_d = zi_b.ToDouble();
        orb->zr.push_back(zr_d);
        orb->zi.push_back(zi_d);
        len = k + 1;

        const double mag2 = zr_d * zr_d + zi_d * zi_d;
        if (!(mag2 <= bailout)) break;
    }
    orb->len = len;
    return orb;
}

std::shared_ptr<const RefOrbit> GetOrBuildOrbit(const BigReal& cx, const BigReal& cy, int maxIter, double bailout)
{
    OrbitCache& cache = GetOrbitCache();
    {
        std::shared_lock lock(cache.mtx);
        for (const auto& s : cache.slots) {
            if (s && s->Matches(cx, cy, maxIter, bailout)) return s;
        }
    }

    std::unique_lock lock(cache.mtx);
    for (const auto& s : cache.slots) {
        if (s && s->Matches(cx, cy, maxIter, bailout)) return s;
    }

    auto built = BuildOrbit(cx, cy, maxIter, bailout);
    cache.slots[cache.nextSlot] = built;
    cache.nextSlot = (cache.nextSlot + 1) % OrbitCache::kSlots;
    return built;
}

struct ViewCenterHook {
    std::mutex mtx;
    bool active = false;
    double approxCx = 0.0;
    double approxCy = 0.0;
    BigReal exactCx;
    BigReal exactCy;
};

ViewCenterHook& GetViewCenterHook()
{
    static ViewCenterHook hook;
    return hook;
}

void ResolveViewCenter(const FractalParams& p, BigReal& cxOut, BigReal& cyOut)
{
    ViewCenterHook& hook = GetViewCenterHook();
    std::lock_guard lock(hook.mtx);
    if (hook.active && p.cx == hook.approxCx && p.cy == hook.approxCy) {
        cxOut = hook.exactCx;
        cyOut = hook.exactCy;
        return;
    }
    cxOut = BigReal::FromDouble(p.cx);
    cyOut = BigReal::FromDouble(p.cy);
}

template <bool Ex, bool Smooth>
void PerturbRenderTile(const FractalParams& p, const BigReal& cx, const BigReal& cy,
                       int x0, int y0, int w, int h, void* outPtr)
{
    const double bailout = Smooth ? 65536.0 : 4.0;
    const auto orb = GetOrBuildOrbit(cx, cy, p.maxIter, bailout);
    const double* Zr = orb->zr.data();
    const double* Zi = orb->zi.data();
    const int refLen = orb->len;
    const int maxIter = p.maxIter;

    const double halfW = p.width * 0.5;
    const double halfH = p.height * 0.5;

    for (int y = y0; y < y0 + h; ++y) {
        const double dci = -(y - halfH) * p.scale;
        const size_t rowOff = (size_t)y * (size_t)p.width;
        uint16_t* row16 = Ex ? nullptr : (uint16_t*)outPtr + rowOff;
        uint32_t* row32 = Ex ? (uint32_t*)outPtr + rowOff : nullptr;

        for (int x = x0; x < x0 + w; ++x) {
            const double dcr = (x - halfW) * p.scale;
            double dzr = 0.0;
            double dzi = 0.0;
            int ref = 0;
            uint32_t cnt = 0;
            double mag2 = 0.0;

            for (int i = 0; i < maxIter; ++i) {
                const double zr = Zr[ref] + dzr;
                const double zi = Zi[ref] + dzi;
                mag2 = zr * zr + zi * zi;
                if (!(mag2 <= bailout)) break;
                ++cnt;

                const double dz2 = dzr * dzr + dzi * dzi;
                if (mag2 < dz2 || ref >= refLen) {
                    dzr = zr;
                    dzi = zi;
                    ref = 0;
                }

                const double Zr_cur = Zr[ref];
                const double Zi_cur = Zi[ref];
                const double ndzr = (2.0 * Zr_cur + dzr) * dzr - (2.0 * Zi_cur + dzi) * dzi + dcr;
                const double ndzi = 2.0 * (Zr_cur * dzi + Zi_cur * dzr + dzr * dzi) + dci;
                dzr = ndzr;
                dzi = ndzi;
                ++ref;
            }

            if constexpr (!Ex) {
                row16[x] = (uint16_t)cnt;
            } else if constexpr (Smooth) {
                row32[x] = cnt >= (uint32_t)maxIter ? cnt : fractal_pack_smooth(cnt, mag2, kMandelbrot);
            } else {
                row32[x] = cnt;
            }
        }
    }
}

} // namespace

void Perturb_SetViewCenter(double approxCx, double approxCy, const BigReal& exactCx, const BigReal& exactCy)
{
    ViewCenterHook& hook = GetViewCenterHook();
    std::lock_guard lock(hook.mtx);
    hook.active = true;
    hook.approxCx = approxCx;
    hook.approxCy = approxCy;
    hook.exactCx = exactCx;
    hook.exactCy = exactCy;
}

void Perturb_ClearViewCenter()
{
    ViewCenterHook& hook = GetViewCenterHook();
    std::lock_guard lock(hook.mtx);
    hook.active = false;
}

void kernel_perturb_big(const FractalParams& p, const BigReal& cx, const BigReal& cy,
                        int x0, int y0, int w, int h, uint16_t* iters)
{
    PerturbRenderTile<false, false>(p, cx, cy, x0, y0, w, h, iters);
}

void kernel_perturb_big_ex(const FractalParams& p, const FractalVariant& v,
                           const BigReal& cx, const BigReal& cy,
                           int x0, int y0, int w, int h, uint32_t* out)
{
    if (v.formula != kMandelbrot) {
        kernel_scalar_ex(p, v, x0, y0, w, h, out);
        return;
    }
    if (v.smooth) PerturbRenderTile<true, true>(p, cx, cy, x0, y0, w, h, out);
    else PerturbRenderTile<true, false>(p, cx, cy, x0, y0, w, h, out);
}

void kernel_perturb(const FractalParams& p, int x0, int y0, int w, int h, uint16_t* iters)
{
    BigReal cx, cy;
    ResolveViewCenter(p, cx, cy);
    kernel_perturb_big(p, cx, cy, x0, y0, w, h, iters);
}

void kernel_perturb_ex(const FractalParams& p, const FractalVariant& v, int x0, int y0, int w, int h, uint32_t* out)
{
    if (v.formula != kMandelbrot) {
        kernel_scalar_ex(p, v, x0, y0, w, h, out);
        return;
    }
    BigReal cx, cy;
    ResolveViewCenter(p, cx, cy);
    kernel_perturb_big_ex(p, v, cx, cy, x0, y0, w, h, out);
}
