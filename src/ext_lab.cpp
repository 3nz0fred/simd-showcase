// Extensions Lab: micro-benchmarks for the "little" and oddball x86 extensions.
// MSVC lets us use any intrinsic without a matching /arch flag; each test only
// runs when CPUID says the extension is present. Functions that touch YMM/ZMM
// end with VZEROUPPER to avoid SSE/AVX transition penalties.
#include "ext_lab.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <intrin.h>
#include <immintrin.h>
#include <ammintrin.h>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <utility>

#if defined(_M_AMD64)
extern "C" void bigmul_adx_asm(const uint64_t* a, const uint64_t* b, uint64_t* r);
#endif

namespace {

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
volatile uint64_t g_sink;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
};

std::vector<uint64_t> RandomU64(size_t n, uint64_t seed)
{
    std::vector<uint64_t> v(n);
    Rng r(seed);
    for (auto& x : v) x = r.next();
    return v;
}

std::vector<uint8_t> RandomBytes(size_t n, uint64_t seed)
{
    std::vector<uint8_t> v(n);
    Rng r(seed);
    for (size_t i = 0; i < n; i += 8) { const uint64_t x = r.next(); std::memcpy(v.data() + i, &x, std::min<size_t>(8, n - i)); }
    return v;
}

// Best-of-3 milliseconds per call, each sample running for at least ~15 ms.
template <class F>
double TimeMs(F&& f)
{
    using clk = std::chrono::steady_clock;
    int batch = 1;
    for (;;) {
        uint64_t sink = 0;
        const auto t0 = clk::now();
        for (int i = 0; i < batch; ++i) sink ^= f();
        const auto t1 = clk::now();
        g_sink = sink;
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (ms >= 15.0 || batch >= 100000) break;
        batch = std::min(100000, batch * 2);
    }
    double best = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
        uint64_t sink = 0;
        const auto t0 = clk::now();
        for (int i = 0; i < batch; ++i) sink ^= f();
        const auto t1 = clk::now();
        g_sink = sink;
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        best = std::min(best, ms / batch);
    }
    return best;
}

LabResult Result(bool ok, double s, double e, std::string note)
{
    LabResult r;
    r.ran = true; r.verified = ok; r.scalarMs = s; r.extMs = e; r.note = std::move(note);
    return r;
}

// ---------------------------------------------------------------------------
// POPCNT
// ---------------------------------------------------------------------------
uint64_t PopSwar(uint64_t x)
{
    x = x - ((x >> 1) & 0x5555555555555555ull);
    x = (x & 0x3333333333333333ull) + ((x >> 2) & 0x3333333333333333ull);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0Full;
    return (x * 0x0101010101010101ull) >> 56;
}

LabResult TestPopcnt()
{
    const auto v = RandomU64(1 << 18, 1);
    auto ref = [&] {
        uint64_t s = 0;
#pragma loop(no_vector)
        for (size_t i = 0; i < v.size(); ++i) s += PopSwar(v[i]);
        return s;
    };
    auto ext = [&] { uint64_t s = 0; for (uint64_t x : v) s += _mm_popcnt_u64(x); return s; };
    return Result(ref() == ext(), TimeMs(ref), TimeMs(ext), "Population count of 2 MB");
}

// ---------------------------------------------------------------------------
// LZCNT vs portable binary search
// ---------------------------------------------------------------------------
uint64_t ClzPortable(uint64_t x)
{
    if (!x) return 64;
    uint64_t n = 0;
    if (!(x & 0xFFFFFFFF00000000ull)) { n += 32; x <<= 32; }
    if (!(x & 0xFFFF000000000000ull)) { n += 16; x <<= 16; }
    if (!(x & 0xFF00000000000000ull)) { n += 8; x <<= 8; }
    if (!(x & 0xF000000000000000ull)) { n += 4; x <<= 4; }
    if (!(x & 0xC000000000000000ull)) { n += 2; x <<= 2; }
    if (!(x & 0x8000000000000000ull)) { n += 1; }
    return n;
}

LabResult TestLzcnt()
{
    auto v = RandomU64(1 << 18, 2);
    for (size_t i = 0; i < v.size(); ++i) v[i] >>= (v[i] % 65 == 64 ? 63 : v[i] % 64);   // spread of leading zeros
    v[7] = 0;
    auto ref = [&] {
        uint64_t s = 0;
#pragma loop(no_vector)
        for (size_t i = 0; i < v.size(); ++i) s += ClzPortable(v[i]);
        return s;
    };
    auto ext = [&] { uint64_t s = 0; for (uint64_t x : v) s += _lzcnt_u64(x); return s; };
    return Result(ref() == ext(), TimeMs(ref), TimeMs(ext), "Leading-zero count, including zero inputs");
}

// ---------------------------------------------------------------------------
// BMI1: walk the set bits (TZCNT + BLSR) vs testing all 64 bits
// ---------------------------------------------------------------------------
LabResult TestBmi1()
{
    auto v = RandomU64(1 << 16, 3);
    for (size_t i = 0; i < v.size(); i += 2) v[i] &= v[i + 1] & (v[i] >> 3);   // sparse-ish bitsets
    auto ref = [&] {
        uint64_t s = 0;
#pragma loop(no_vector)
        for (size_t i = 0; i < v.size(); ++i) {
            const uint64_t x = v[i];
#pragma loop(no_vector)
            for (uint64_t b = 0; b < 64; ++b) if ((x >> b) & 1) s += b;
        }
        return s;
    };
    auto ext = [&] {
        uint64_t s = 0;
        for (uint64_t x : v) while (x) { s += _tzcnt_u64(x); x = _blsr_u64(x); }
        return s;
    };
    return Result(ref() == ext(), TimeMs(ref), TimeMs(ext), "Sum of set-bit positions across 64K bitsets");
}

// ---------------------------------------------------------------------------
// BMI2: Morton (Z-order) encode/decode with PDEP/PEXT
// ---------------------------------------------------------------------------
uint64_t Part1By1(uint64_t x)
{
    x &= 0xFFFFFFFFull;
    x = (x | (x << 16)) & 0x0000FFFF0000FFFFull;
    x = (x | (x << 8)) & 0x00FF00FF00FF00FFull;
    x = (x | (x << 4)) & 0x0F0F0F0F0F0F0F0Full;
    x = (x | (x << 2)) & 0x3333333333333333ull;
    x = (x | (x << 1)) & 0x5555555555555555ull;
    return x;
}
uint64_t Compact1By1(uint64_t x)
{
    x &= 0x5555555555555555ull;
    x = (x | (x >> 1)) & 0x3333333333333333ull;
    x = (x | (x >> 2)) & 0x0F0F0F0F0F0F0F0Full;
    x = (x | (x >> 4)) & 0x00FF00FF00FF00FFull;
    x = (x | (x >> 8)) & 0x0000FFFF0000FFFFull;
    x = (x | (x >> 16)) & 0x00000000FFFFFFFFull;
    return x;
}

LabResult TestBmi2()
{
    const auto v = RandomU64(1 << 17, 4);
    constexpr uint64_t EVEN = 0x5555555555555555ull, ODD = 0xAAAAAAAAAAAAAAAAull;
    auto ref = [&] {
        uint64_t s = 0;
#pragma loop(no_vector)
        for (size_t i = 0; i < v.size(); ++i) {
            const uint64_t xy = v[i];
            const uint64_t m = Part1By1(xy) | (Part1By1(xy >> 32) << 1);
            s += m ^ (Compact1By1(m) + (Compact1By1(m >> 1) << 7));
        }
        return s;
    };
    auto ext = [&] {
        uint64_t s = 0;
        for (uint64_t xy : v) {
            const uint64_t m = _pdep_u64(xy, EVEN) | _pdep_u64(xy >> 32, ODD);
            s += m ^ (_pext_u64(m, EVEN) + (_pext_u64(m, ODD) << 7));
        }
        return s;
    };
    return Result(ref() == ext(), TimeMs(ref), TimeMs(ext),
                  "Morton encode + decode of 128K points. (Zen 1/2 run PDEP/PEXT in microcode - slow!)");
}

// ---------------------------------------------------------------------------
// SSE4.2 CRC32C
// ---------------------------------------------------------------------------
uint32_t g_crcTable[256];
void InitCrcTable()
{
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0x82F63B78u & (0u - (c & 1)));
        g_crcTable[i] = c;
    }
}
uint32_t Crc32cRef(const uint8_t* p, size_t n)
{
    uint32_t c = ~0u;
    for (size_t i = 0; i < n; ++i) c = g_crcTable[(c ^ p[i]) & 0xFF] ^ (c >> 8);
    return ~c;
}
uint32_t Crc32cHw(const uint8_t* p, size_t n)
{
    uint64_t c = ~0u;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) { uint64_t q; std::memcpy(&q, p + i, 8); c = _mm_crc32_u64(c, q); }
    uint32_t c32 = (uint32_t)c;
    for (; i < n; ++i) c32 = _mm_crc32_u8(c32, p[i]);
    return ~c32;
}

LabResult TestCrc32()
{
    InitCrcTable();
    const auto buf = RandomBytes(1 << 20, 5);
    const char* check = "123456789";
    const bool vec = Crc32cRef((const uint8_t*)check, 9) == 0xE3069283u && Crc32cHw((const uint8_t*)check, 9) == 0xE3069283u;
    auto ref = [&] { return (uint64_t)Crc32cRef(buf.data(), buf.size()); };
    auto ext = [&] { return (uint64_t)Crc32cHw(buf.data(), buf.size()); };
    return Result(vec && ref() == ext(), TimeMs(ref), TimeMs(ext), "CRC-32C of 1 MB + the standard \"123456789\" check value");
}

// ---------------------------------------------------------------------------
// PCLMULQDQ / VPCLMULQDQ: carry-less multiply
// ---------------------------------------------------------------------------
void ClmulRef(uint64_t a, uint64_t b, uint64_t& lo, uint64_t& hi)
{
    lo = hi = 0;
    for (int i = 0; i < 64; ++i)
        if ((b >> i) & 1) { lo ^= a << i; if (i) hi ^= a >> (64 - i); }
}

LabResult TestPclmul()
{
    const auto a = RandomU64(1 << 14, 6), b = RandomU64(1 << 14, 7);
    auto ref = [&] {
        uint64_t x = 0;
        for (size_t i = 0; i < a.size(); ++i) { uint64_t lo, hi; ClmulRef(a[i], b[i], lo, hi); x ^= lo * 3 ^ hi; }
        return x;
    };
    auto ext = [&] {
        uint64_t x = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            const __m128i r = _mm_clmulepi64_si128(_mm_cvtsi64_si128((long long)a[i]), _mm_cvtsi64_si128((long long)b[i]), 0x00);
            x ^= (uint64_t)_mm_cvtsi128_si64(r) * 3 ^ (uint64_t)_mm_extract_epi64(r, 1);
        }
        return x;
    };
    return Result(ref() == ext(), TimeMs(ref), TimeMs(ext), "16K 64x64->128-bit GF(2) products (the core of GCM and fast CRC)");
}

LabResult TestVpclmul()
{
    const auto a = RandomU64(1 << 14, 6), b = RandomU64(1 << 14, 7);
    auto ref = [&] {
        uint64_t x = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            const __m128i r = _mm_clmulepi64_si128(_mm_cvtsi64_si128((long long)a[i]), _mm_cvtsi64_si128((long long)b[i]), 0x00);
            x ^= (uint64_t)_mm_cvtsi128_si64(r) * 3 ^ (uint64_t)_mm_extract_epi64(r, 1);
        }
        return x;
    };
    auto ext = [&] {
        uint64_t x = 0;
        alignas(32) uint64_t o[4];
        for (size_t i = 0; i < a.size(); i += 2) {
            // lanes: [a0 a1] x [b0 b1] -> two independent 128-bit products in one instruction
            const __m256i va = _mm256_set_epi64x(0, (long long)a[i + 1], 0, (long long)a[i]);
            const __m256i vb = _mm256_set_epi64x(0, (long long)b[i + 1], 0, (long long)b[i]);
            _mm256_store_si256((__m256i*)o, _mm256_clmulepi64_epi128(va, vb, 0x00));
            x ^= o[0] * 3 ^ o[1];
            x ^= o[2] * 3 ^ o[3];
        }
        _mm256_zeroupper();
        return x;
    };
    return Result(ref() == ext(), TimeMs(ref), TimeMs(ext), "Same products, two per VPCLMULQDQ ymm (vs one per PCLMULQDQ)");
}

// ---------------------------------------------------------------------------
// AES: software AES-128 vs AES-NI vs VAES
// ---------------------------------------------------------------------------
uint8_t g_sbox[256];
uint8_t GMul(uint8_t a, uint8_t b)
{
    uint8_t p = 0;
    for (int i = 0; i < 8; ++i) { if (b & 1) p ^= a; const bool hi = a & 0x80; a <<= 1; if (hi) a ^= 0x1B; b >>= 1; }
    return p;
}
void InitSbox()
{
    for (int x = 0; x < 256; ++x) {
        uint8_t inv = 0;
        if (x) { uint8_t r = 1, base = (uint8_t)x; int e = 254; while (e) { if (e & 1) r = GMul(r, base); base = GMul(base, base); e >>= 1; } inv = r; }
        auto rotl = [](uint8_t v, int k) { return (uint8_t)((v << k) | (v >> (8 - k))); };
        g_sbox[x] = inv ^ rotl(inv, 1) ^ rotl(inv, 2) ^ rotl(inv, 3) ^ rotl(inv, 4) ^ 0x63;
    }
}
void AesExpandKey(const uint8_t key[16], uint8_t rk[176])
{
    static const uint8_t rcon[10] = { 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36 };
    std::memcpy(rk, key, 16);
    for (int i = 4; i < 44; ++i) {
        uint8_t t[4] = { rk[(i - 1) * 4], rk[(i - 1) * 4 + 1], rk[(i - 1) * 4 + 2], rk[(i - 1) * 4 + 3] };
        if (i % 4 == 0) {
            const uint8_t t0 = t[0];
            t[0] = g_sbox[t[1]] ^ rcon[i / 4 - 1]; t[1] = g_sbox[t[2]]; t[2] = g_sbox[t[3]]; t[3] = g_sbox[t0];
        }
        for (int k = 0; k < 4; ++k) rk[i * 4 + k] = rk[(i - 4) * 4 + k] ^ t[k];
    }
}
void AesEncryptRef(const uint8_t rk[176], const uint8_t in[16], uint8_t out[16])
{
    uint8_t s[16];
    for (int i = 0; i < 16; ++i) s[i] = in[i] ^ rk[i];
    for (int round = 1; round <= 10; ++round) {
        uint8_t t[16];
        for (int c = 0; c < 4; ++c)                       // SubBytes + ShiftRows
            for (int r = 0; r < 4; ++r) t[r + 4 * c] = g_sbox[s[r + 4 * ((c + r) & 3)]];
        if (round < 10)
            for (int c = 0; c < 4; ++c) {                 // MixColumns
                const uint8_t a0 = t[4 * c], a1 = t[4 * c + 1], a2 = t[4 * c + 2], a3 = t[4 * c + 3];
                auto x2 = [](uint8_t v) { return (uint8_t)((v << 1) ^ ((v & 0x80) ? 0x1B : 0)); };
                t[4 * c]     = x2(a0) ^ (x2(a1) ^ a1) ^ a2 ^ a3;
                t[4 * c + 1] = a0 ^ x2(a1) ^ (x2(a2) ^ a2) ^ a3;
                t[4 * c + 2] = a0 ^ a1 ^ x2(a2) ^ (x2(a3) ^ a3);
                t[4 * c + 3] = (x2(a0) ^ a0) ^ a1 ^ a2 ^ x2(a3);
            }
        for (int i = 0; i < 16; ++i) s[i] = t[i] ^ rk[round * 16 + i];
    }
    std::memcpy(out, s, 16);
}

__m128i AesKeyStep(__m128i key, __m128i gen)
{
    gen = _mm_shuffle_epi32(gen, 0xFF);
    key = _mm_xor_si128(key, _mm_slli_si128(key, 4));
    key = _mm_xor_si128(key, _mm_slli_si128(key, 4));
    key = _mm_xor_si128(key, _mm_slli_si128(key, 4));
    return _mm_xor_si128(key, gen);
}
void AesNiExpandKey(const uint8_t key[16], __m128i rk[11])
{
    rk[0] = _mm_loadu_si128((const __m128i*)key);
    rk[1] = AesKeyStep(rk[0], _mm_aeskeygenassist_si128(rk[0], 0x01));
    rk[2] = AesKeyStep(rk[1], _mm_aeskeygenassist_si128(rk[1], 0x02));
    rk[3] = AesKeyStep(rk[2], _mm_aeskeygenassist_si128(rk[2], 0x04));
    rk[4] = AesKeyStep(rk[3], _mm_aeskeygenassist_si128(rk[3], 0x08));
    rk[5] = AesKeyStep(rk[4], _mm_aeskeygenassist_si128(rk[4], 0x10));
    rk[6] = AesKeyStep(rk[5], _mm_aeskeygenassist_si128(rk[5], 0x20));
    rk[7] = AesKeyStep(rk[6], _mm_aeskeygenassist_si128(rk[6], 0x40));
    rk[8] = AesKeyStep(rk[7], _mm_aeskeygenassist_si128(rk[7], 0x80));
    rk[9] = AesKeyStep(rk[8], _mm_aeskeygenassist_si128(rk[8], 0x1B));
    rk[10] = AesKeyStep(rk[9], _mm_aeskeygenassist_si128(rk[9], 0x36));
}
// 8 independent blocks per loop so the AES units stay busy.
void AesNiEcb(const __m128i rk[11], const uint8_t* in, uint8_t* out, size_t blocks)
{
    for (size_t b = 0; b < blocks; b += 8) {
        __m128i x[8];
        for (int k = 0; k < 8; ++k) x[k] = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(in + (b + k) * 16)), rk[0]);
        for (int r = 1; r < 10; ++r) for (int k = 0; k < 8; ++k) x[k] = _mm_aesenc_si128(x[k], rk[r]);
        for (int k = 0; k < 8; ++k) _mm_storeu_si128((__m128i*)(out + (b + k) * 16), _mm_aesenclast_si128(x[k], rk[10]));
    }
}
void VaesEcb(const __m128i rk128[11], const uint8_t* in, uint8_t* out, size_t blocks)
{
    __m256i rk[11];
    for (int r = 0; r < 11; ++r) rk[r] = _mm256_broadcastsi128_si256(rk128[r]);
    for (size_t b = 0; b < blocks; b += 8) {
        __m256i x[4];   // 4 x 2 blocks
        for (int k = 0; k < 4; ++k) x[k] = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(in + (b + 2 * k) * 16)), rk[0]);
        for (int r = 1; r < 10; ++r) for (int k = 0; k < 4; ++k) x[k] = _mm256_aesenc_epi128(x[k], rk[r]);
        for (int k = 0; k < 4; ++k) _mm256_storeu_si256((__m256i*)(out + (b + 2 * k) * 16), _mm256_aesenclast_epi128(x[k], rk[10]));
    }
    _mm256_zeroupper();
}

bool AesFips197(bool& keysMatch)
{
    InitSbox();
    uint8_t key[16], pt[16], ct[16], rk[176];
#pragma loop(no_vector)
    for (int i = 0; i < 16; ++i) { key[i] = (uint8_t)i; pt[i] = (uint8_t)(i * 0x11); }
    static const uint8_t expect[16] = { 0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30, 0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4, 0xc5, 0x5a };
    AesExpandKey(key, rk);
    AesEncryptRef(rk, pt, ct);
    __m128i rkni[11];
    AesNiExpandKey(key, rkni);
    keysMatch = std::memcmp(rkni, rk, 176) == 0;
    return std::memcmp(ct, expect, 16) == 0;
}

LabResult TestAesNi()
{
    bool keysMatch = false;
    const bool fips = AesFips197(keysMatch);
    uint8_t key[16];
#pragma loop(no_vector)
    for (int i = 0; i < 16; ++i) key[i] = (uint8_t)(i * 7 + 1);
    uint8_t rk[176]; AesExpandKey(key, rk);
    __m128i rkni[11]; AesNiExpandKey(key, rkni);
    const size_t blocks = 1 << 13;   // 128 KB
    const auto in = RandomBytes(blocks * 16, 8);
    std::vector<uint8_t> o1(blocks * 16), o2(blocks * 16);
    auto ref = [&] { for (size_t b = 0; b < blocks; ++b) AesEncryptRef(rk, &in[b * 16], &o1[b * 16]); return (uint64_t)o1[5]; };
    auto ext = [&] { AesNiEcb(rkni, in.data(), o2.data(), blocks); return (uint64_t)o2[5]; };
    ref(); ext();
    const bool same = o1 == o2;
    return Result(fips && keysMatch && same, TimeMs(ref), TimeMs(ext),
                  std::string("AES-128 of 128 KB vs table-free software AES; FIPS-197 vector ") + (fips ? "OK" : "FAILED") +
                  (keysMatch ? ", AESKEYGENASSIST schedule matches" : ", key schedule MISMATCH"));
}

LabResult TestVaes()
{
    uint8_t key[16];
#pragma loop(no_vector)
    for (int i = 0; i < 16; ++i) key[i] = (uint8_t)(i * 7 + 1);
    __m128i rkni[11]; AesNiExpandKey(key, rkni);
    const size_t blocks = 1 << 14;
    const auto in = RandomBytes(blocks * 16, 9);
    std::vector<uint8_t> o1(blocks * 16), o2(blocks * 16);
    auto ref = [&] { AesNiEcb(rkni, in.data(), o1.data(), blocks); return (uint64_t)o1[3]; };
    auto ext = [&] { VaesEcb(rkni, in.data(), o2.data(), blocks); return (uint64_t)o2[3]; };
    ref(); ext();
    return Result(o1 == o2, TimeMs(ref), TimeMs(ext), "AES-128 of 256 KB: two blocks per VAESENC ymm vs AES-NI xmm (baseline here is AES-NI)");
}

// ---------------------------------------------------------------------------
// SHA-NI: SHA-256
// ---------------------------------------------------------------------------
uint32_t g_k256[64];
uint32_t g_h256[8];
void InitSha256Constants()
{
    // First 32 bits of the fractional parts of the cube roots of the first 64
    // primes (K) and square roots of the first 8 (H). Doubles hold enough bits.
    int primes[64], n = 0;
    for (int c = 2; n < 64; ++c) { bool p = true; for (int d = 2; d * d <= c; ++d) if (c % d == 0) { p = false; break; } if (p) primes[n++] = c; }
    for (int i = 0; i < 64; ++i) { const double r = std::cbrt((double)primes[i]); g_k256[i] = (uint32_t)((r - std::floor(r)) * 4294967296.0); }
    for (int i = 0; i < 8; ++i) { const double r = std::sqrt((double)primes[i]); g_h256[i] = (uint32_t)((r - std::floor(r)) * 4294967296.0); }
}

void Sha256BlocksRef(uint32_t st[8], const uint8_t* p, size_t blocks)
{
    auto ror = [](uint32_t x, int k) { return (x >> k) | (x << (32 - k)); };
    for (size_t b = 0; b < blocks; ++b, p += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = ror(w[i - 15], 7) ^ ror(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = ror(w[i - 2], 17) ^ ror(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = st[0], bb = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = h + (ror(e, 6) ^ ror(e, 11) ^ ror(e, 25)) + ((e & f) ^ (~e & g)) + g_k256[i] + w[i];
            const uint32_t t2 = (ror(a, 2) ^ ror(a, 13) ^ ror(a, 22)) + ((a & bb) ^ (a & c) ^ (bb & c));
            h = g; g = f; f = e; e = d + t1; d = c; c = bb; bb = a; a = t1 + t2;
        }
        st[0] += a; st[1] += bb; st[2] += c; st[3] += d; st[4] += e; st[5] += f; st[6] += g; st[7] += h;
    }
}

void Sha256BlocksNi(uint32_t st[8], const uint8_t* p, size_t blocks)
{
    const __m128i MASK = _mm_set_epi64x(0x0c0d0e0f08090a0bull, 0x0405060700010203ull);
    __m128i tmp = _mm_loadu_si128((const __m128i*)&st[0]);
    __m128i s1 = _mm_loadu_si128((const __m128i*)&st[4]);
    tmp = _mm_shuffle_epi32(tmp, 0xB1);                 // CDAB
    s1 = _mm_shuffle_epi32(s1, 0x1B);                   // EFGH
    __m128i s0 = _mm_alignr_epi8(tmp, s1, 8);           // ABEF
    s1 = _mm_blend_epi16(s1, tmp, 0xF0);                // CDGH

    for (size_t b = 0; b < blocks; ++b, p += 64) {
        const __m128i abefSave = s0, cdghSave = s1;
        __m128i w[4];
        for (int g = 0; g < 16; ++g) {                  // 16 groups of 4 rounds
            if (g < 4) w[g] = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(p + 16 * g)), MASK);
            __m128i msg = _mm_add_epi32(w[g & 3], _mm_set_epi32((int)g_k256[4 * g + 3], (int)g_k256[4 * g + 2],
                                                                 (int)g_k256[4 * g + 1], (int)g_k256[4 * g]));
            s1 = _mm_sha256rnds2_epu32(s1, s0, msg);
            if (g >= 3 && g <= 14) {
                const __m128i t = _mm_alignr_epi8(w[g & 3], w[(g + 3) & 3], 4);
                w[(g + 1) & 3] = _mm_sha256msg2_epu32(_mm_add_epi32(w[(g + 1) & 3], t), w[g & 3]);
            }
            msg = _mm_shuffle_epi32(msg, 0x0E);
            s0 = _mm_sha256rnds2_epu32(s0, s1, msg);
            if (g >= 1 && g <= 12) w[(g + 3) & 3] = _mm_sha256msg1_epu32(w[(g + 3) & 3], w[g & 3]);
        }
        s0 = _mm_add_epi32(s0, abefSave);
        s1 = _mm_add_epi32(s1, cdghSave);
    }

    tmp = _mm_shuffle_epi32(s0, 0x1B);                  // FEBA
    s1 = _mm_shuffle_epi32(s1, 0xB1);                   // DCHG
    s0 = _mm_blend_epi16(tmp, s1, 0xF0);                // DCBA
    s1 = _mm_alignr_epi8(s1, tmp, 8);                   // HGFE
    _mm_storeu_si128((__m128i*)&st[0], s0);
    _mm_storeu_si128((__m128i*)&st[4], s1);
}

template <class Blocks>
void Sha256(const uint8_t* msg, size_t len, uint32_t out[8], Blocks blocksFn)
{
    std::memcpy(out, g_h256, 32);
    const size_t full = len / 64;
    blocksFn(out, msg, full);
    uint8_t tail[128] = {};
    const size_t rem = len - full * 64;
    std::memcpy(tail, msg + full * 64, rem);
    tail[rem] = 0x80;
    const size_t tailLen = rem + 9 <= 64 ? 64 : 128;
    const uint64_t bits = (uint64_t)len * 8;
    for (int i = 0; i < 8; ++i) tail[tailLen - 1 - i] = (uint8_t)(bits >> (8 * i));
    blocksFn(out, tail, tailLen / 64);
}

LabResult TestShaNi()
{
    InitSha256Constants();
    static const uint32_t abc[8] = { 0xba7816bf, 0x8f01cfea, 0x414140de, 0x5dae2223, 0xb00361a3, 0x96177a9c, 0xb410ff61, 0xf20015ad };
    uint32_t h1[8], h2[8];
    Sha256((const uint8_t*)"abc", 3, h1, Sha256BlocksRef);
    Sha256((const uint8_t*)"abc", 3, h2, Sha256BlocksNi);
    const bool vecOk = std::memcmp(h1, abc, 32) == 0 && std::memcmp(h2, abc, 32) == 0;
    const auto buf = RandomBytes((1 << 18) + 13, 10);
    Sha256(buf.data(), buf.size(), h1, Sha256BlocksRef);
    Sha256(buf.data(), buf.size(), h2, Sha256BlocksNi);
    const bool bufOk = std::memcmp(h1, h2, 32) == 0;
    auto ref = [&] { uint32_t h[8]; Sha256(buf.data(), buf.size(), h, Sha256BlocksRef); return (uint64_t)h[0]; };
    auto ext = [&] { uint32_t h[8]; Sha256(buf.data(), buf.size(), h, Sha256BlocksNi); return (uint64_t)h[0]; };
    return Result(vecOk && bufOk, TimeMs(ref), TimeMs(ext),
                  std::string("SHA-256 of 256 KB; \"abc\" test vector ") + (vecOk ? "OK" : "FAILED"));
}

// ---------------------------------------------------------------------------
// F16C: float <-> half conversion
// ---------------------------------------------------------------------------
uint16_t FloatToHalf(float f)
{
    uint32_t x; std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000;
    const int e = (int)((x >> 23) & 0xFF) - 127 + 15;
    uint32_t m = x & 0x7FFFFF;
    if (((x >> 23) & 0xFF) == 0xFF) return (uint16_t)(sign | 0x7C00 | (m ? 0x200 | (m >> 13) : 0));
    if (e >= 31) return (uint16_t)(sign | 0x7C00);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        m |= 0x800000;
        const int shift = 14 - e;
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1))) ++h;
        return (uint16_t)(sign | h);
    }
    uint32_t h = ((uint32_t)e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1FFF;
    if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) ++h;
    return (uint16_t)(sign | h);
}
float HalfToFloat(uint16_t h)
{
    const uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    int e = (h >> 10) & 0x1F;
    uint32_t m = h & 0x3FF, bits;
    if (e == 0) {
        if (!m) bits = sign;
        else { e = 1; while (!(m & 0x400)) { m <<= 1; --e; } m &= 0x3FF; bits = sign | ((uint32_t)(e + 112) << 23) | (m << 13); }
    } else if (e == 31) bits = sign | 0x7F800000 | (m << 13);
    else bits = sign | ((uint32_t)(e + 112) << 23) | (m << 13);
    float f; std::memcpy(&f, &bits, 4);
    return f;
}

LabResult TestF16c()
{
    const size_t n = 1 << 18;
    std::vector<float> src(n);
    Rng r(11);
    for (size_t i = 0; i < n; ++i) {
        const double u = (double)(r.next() >> 11) / 9007199254740992.0;   // [0,1)
        const double mag = (i % 4 == 0) ? u * 1e-5 : (i % 4 == 1 ? u * 80000.0 : u * 3.0);
        src[i] = (float)((r.next() & 1) ? -mag : mag);
    }
    std::vector<uint16_t> h1(n), h2(n);
    std::vector<float> f1(n), f2(n);
    auto ref = [&] {
        for (size_t i = 0; i < n; ++i) h1[i] = FloatToHalf(src[i]);
        for (size_t i = 0; i < n; ++i) f1[i] = HalfToFloat(h1[i]);
        return (uint64_t)h1[1];
    };
    auto ext = [&] {
        for (size_t i = 0; i < n; i += 8) _mm_storeu_si128((__m128i*)&h2[i], _mm256_cvtps_ph(_mm256_loadu_ps(&src[i]), 0));
        for (size_t i = 0; i < n; i += 8) _mm256_storeu_ps(&f2[i], _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)&h2[i])));
        _mm256_zeroupper();
        return (uint64_t)h2[1];
    };
    ref(); ext();
    const bool ok = h1 == h2 && std::memcmp(f1.data(), f2.data(), n * 4) == 0;
    return Result(ok, TimeMs(ref), TimeMs(ext), "256K floats -> FP16 -> float, bit-exact incl. subnormals and overflow");
}

// ---------------------------------------------------------------------------
// SSE4a EXTRQ (AMD only): bit-field extract in an XMM register
// ---------------------------------------------------------------------------
LabResult TestSse4a()
{
    const auto v = RandomU64(1 << 17, 12);
    auto ref = [&] {
        uint64_t s = 0;
#pragma loop(no_vector)
        for (size_t i = 0; i < v.size(); ++i) s += (v[i] >> 13) & ((1ull << 21) - 1);
        return s;
    };
    auto ext = [&] {
        uint64_t s = 0;
        for (uint64_t x : v) s += (uint64_t)_mm_cvtsi128_si64(_mm_extracti_si64(_mm_cvtsi64_si128((long long)x), 21, 13));
        return s;
    };
    return Result(ref() == ext(), TimeMs(ref), TimeMs(ext), "Extract bits 13..33 of 128K words. A curiosity: shift+mask is usually just as fast");
}

// ---------------------------------------------------------------------------
// RDRAND / RDSEED: hardware entropy (compared with a software xorshift)
// ---------------------------------------------------------------------------
template <bool Seed>
LabResult TestHwRandom()
{
    const size_t n = Seed ? 4096 : 32768;
    std::vector<uint64_t> buf(n);
    bool allOk = true;
    auto ref = [&] { Rng r(13); uint64_t s = 0; for (size_t i = 0; i < n; ++i) s += (buf[i] = r.next()); return s; };
    auto ext = [&] {
        uint64_t s = 0;
        for (size_t i = 0; i < n; ++i) {
            unsigned long long v = 0;
            int tries = 0;
            const int maxTries = Seed ? 4096 : 1000;
            while (!(Seed ? _rdseed64_step(&v) : _rdrand64_step(&v))) {
                _mm_pause();
                if (++tries >= maxTries) { allOk = false; break; }
                if (Seed && (tries & 63) == 0) SwitchToThread();
            }
            s += (buf[i] = v);
        }
        return s;
    };
    const double e = TimeMs(ext);
    uint64_t ones = 0, same = 0;
    for (size_t i = 0; i < n; ++i) { ones += PopSwar(buf[i]); if (i && buf[i] == buf[i - 1]) ++same; }
    const double ratio = (double)ones / (n * 64.0);
    const bool ok = allOk && ratio > 0.49 && ratio < 0.51 && same == 0;
    char note[160];
    std::snprintf(note, sizeof(note), "%.0f MB/s of %s; %.2f%% ones. Baseline is a software PRNG - this is about entropy, not speed",
                  n * 8 / (std::max(e, 1e-9) * 1000.0), Seed ? "seed-grade entropy" : "DRBG output", ratio * 100.0);
    return Result(ok, TimeMs(ref), e, note);
}

// ---------------------------------------------------------------------------
// ADX + MULX: 1024-bit multiply with two interleaved carry chains
// ---------------------------------------------------------------------------
constexpr int kLimbs = 16;
void BigMulRef(const uint64_t* a, const uint64_t* b, uint64_t* r)
{
    std::memset(r, 0, 2 * kLimbs * 8);
    for (int i = 0; i < kLimbs; ++i) {
        uint64_t carry = 0;
        for (int j = 0; j < kLimbs; ++j) {
            uint64_t hi, t;
            const uint64_t lo = _umul128(a[j], b[i], &hi);
            unsigned char c = _addcarry_u64(0, lo, r[i + j], &t);
            hi += c;
            c = _addcarry_u64(0, t, carry, &r[i + j]);
            hi += c;
            carry = hi;
        }
        r[i + kLimbs] = carry;
    }
}
void BigMulAdx(const uint64_t* a, const uint64_t* b, uint64_t* r)
{
#if defined(_M_AMD64)
    bigmul_adx_asm(a, b, r);
#else
    std::memset(r, 0, 2 * kLimbs * 8);
    for (int i = 0; i < kLimbs; ++i) {
        unsigned char c1 = 0, c2 = 0;    // ADCX chain (CF) and ADOX chain (OF)
        for (int j = 0; j < kLimbs; ++j) {
            unsigned long long hi, s;
            const unsigned long long lo = _mulx_u64(a[j], b[i], &hi);
            c1 = _addcarryx_u64(c1, r[i + j], lo, &s); r[i + j] = s;
            c2 = _addcarryx_u64(c2, r[i + j + 1], hi, &s); r[i + j + 1] = s;
        }
        unsigned long long s;
        c1 = _addcarryx_u64(c1, r[i + kLimbs], 0, &s); r[i + kLimbs] = s;
        if (i + kLimbs + 1 < 2 * kLimbs) r[i + kLimbs + 1] += (uint64_t)c1 + c2;
    }
#endif
}

LabResult TestAdx()
{
    const int count = 512;
    const auto a = RandomU64(count * kLimbs, 14), b = RandomU64(count * kLimbs, 15);
    std::vector<uint64_t> r1(count * 2 * kLimbs), r2(count * 2 * kLimbs);
    auto ref = [&] { for (int k = 0; k < count; ++k) BigMulRef(&a[k * kLimbs], &b[k * kLimbs], &r1[k * 2 * kLimbs]); return r1[3]; };
    auto ext = [&] { for (int k = 0; k < count; ++k) BigMulAdx(&a[k * kLimbs], &b[k * kLimbs], &r2[k * 2 * kLimbs]); return r2[3]; };
    ref(); ext();
#if defined(_M_AMD64)
    return Result(r1 == r2, TimeMs(ref), TimeMs(ext), "512 x 1024-bit multiplies (MASM64 MULX + dual-chain ADCX/ADOX)");
#else
    return Result(r1 == r2, TimeMs(ref), TimeMs(ext), "512 x 1024-bit multiplies (RSA-style bignum). MSVC may not fully dual-chain ADCX/ADOX");
#endif
}

// ---------------------------------------------------------------------------
// MOVBE: big-endian loads
// ---------------------------------------------------------------------------
LabResult TestMovbe()
{
    const auto buf = RandomBytes(1 << 20, 16);
    const uint8_t* p = buf.data();
    const size_t n = buf.size() / 8;
    auto ref = [&] {
        uint64_t s = 0;
        for (size_t i = 0; i < n; ++i) {
            const uint8_t* q = p + i * 8;
            s += (uint64_t)q[0] << 56 | (uint64_t)q[1] << 48 | (uint64_t)q[2] << 40 | (uint64_t)q[3] << 32 |
                 (uint64_t)q[4] << 24 | (uint64_t)q[5] << 16 | (uint64_t)q[6] << 8 | q[7];
        }
        return s;
    };
    auto ext = [&] { uint64_t s = 0; for (size_t i = 0; i < n; ++i) s += _load_be_u64(p + i * 8); return s; };
    return Result(ref() == ext(), TimeMs(ref), TimeMs(ext), "Big-endian 64-bit loads over 1 MB (network byte order)");
}

// ---------------------------------------------------------------------------
// GFNI: bit-reverse every byte with one affine transform
// ---------------------------------------------------------------------------
LabResult TestGfni()
{
    uint8_t rev[256];
    for (int i = 0; i < 256; ++i) { int r = 0; for (int b = 0; b < 8; ++b) if (i & (1 << b)) r |= 0x80 >> b; rev[i] = (uint8_t)r; }
    const auto buf = RandomBytes(1 << 20, 17);
    std::vector<uint8_t> o1(buf.size()), o2(buf.size());
    auto ref = [&] { for (size_t i = 0; i < buf.size(); ++i) o1[i] = rev[buf[i]]; return (uint64_t)o1[9]; };
    auto ext = [&] {
        const __m128i m = _mm_set1_epi64x(0x8040201008040201ll);
        for (size_t i = 0; i < buf.size(); i += 16)
            _mm_storeu_si128((__m128i*)&o2[i], _mm_gf2p8affine_epi64_epi8(_mm_loadu_si128((const __m128i*)&buf[i]), m, 0));
        return (uint64_t)o2[9];
    };
    ref(); ext();
    return Result(o1 == o2, TimeMs(ref), TimeMs(ext), "Bit-reverse 1 MB of bytes with GF2P8AFFINEQB vs a lookup table");
}

// ---------------------------------------------------------------------------
// VNNI: u8 x s8 dot products (the int8 inference instruction)
// ---------------------------------------------------------------------------
int64_t DotU8S8Ref(const uint8_t* a, const int8_t* b, size_t n)
{
    int64_t s = 0;
    for (size_t i = 0; i < n; ++i) s += (int)a[i] * (int)b[i];
    return s;
}

LabResult TestAvxVnni()
{
    const size_t n = 1 << 18;
    const auto a = RandomBytes(n, 18), braw = RandomBytes(n, 19);
    const int8_t* b = (const int8_t*)braw.data();
    auto ref = [&] { return (uint64_t)DotU8S8Ref(a.data(), b, n); };
    auto ext = [&] {
        __m256i acc = _mm256_setzero_si256();
        for (size_t i = 0; i < n; i += 32)
            acc = _mm256_dpbusd_avx_epi32(acc, _mm256_loadu_si256((const __m256i*)&a[i]), _mm256_loadu_si256((const __m256i*)&b[i]));
        alignas(32) int32_t v[8]; _mm256_store_si256((__m256i*)v, acc);
        int64_t s = 0; for (int k = 0; k < 8; ++k) s += v[k];
        _mm256_zeroupper();
        return (uint64_t)s;
    };
    return Result(ref() == ext(), TimeMs(ref), TimeMs(ext), "256K-element uint8 x int8 dot product (VPDPBUSD ymm, VEX)");
}

// ---------------------------------------------------------------------------
// AVX-VNNI-INT8: signed x signed int8 dot product (VPDPBSSD)
// ---------------------------------------------------------------------------
int64_t DotS8S8Ref(const int8_t* a, const int8_t* b, size_t n)
{
    int64_t s = 0;
#pragma loop(no_vector)
    for (size_t i = 0; i < n; ++i) s += (int)a[i] * (int)b[i];
    return s;
}

LabResult TestAvxVnniInt8()
{
    const size_t n = 1 << 18;
    const auto araw = RandomBytes(n, 34), braw = RandomBytes(n, 35);
    const int8_t* a = (const int8_t*)araw.data();
    const int8_t* b = (const int8_t*)braw.data();
    auto ref = [&] { return (uint64_t)DotS8S8Ref(a, b, n); };
    auto ext = [&] {
        __m256i acc = _mm256_setzero_si256();
        for (size_t i = 0; i < n; i += 32)
            acc = _mm256_dpbssd_epi32(acc, _mm256_loadu_si256((const __m256i*)&a[i]), _mm256_loadu_si256((const __m256i*)&b[i]));
        alignas(32) int32_t v[8];
        _mm256_store_si256((__m256i*)v, acc);
        int64_t s = 0;
        for (int k = 0; k < 8; ++k) s += v[k];
        _mm256_zeroupper();
        return (uint64_t)s;
    };
    return Result(ref() == ext(), TimeMs(ref), TimeMs(ext), "256K-element int8 x int8 dot product (VPDPBSSD ymm, VEX)");
}

// ---------------------------------------------------------------------------
// AVX-VNNI-INT16: signed x unsigned int16 dot product (VPDPWSUD)
// ---------------------------------------------------------------------------
int64_t DotS16U16Ref(const int16_t* a, const uint16_t* b, size_t n)
{
    int64_t s = 0;
#pragma loop(no_vector)
    for (size_t i = 0; i < n; ++i) s += (int64_t)a[i] * (int64_t)b[i];
    return s;
}

LabResult TestAvxVnniInt16()
{
    // Edge-case verification across full signed/unsigned 16-bit range (including bit 15).
    alignas(32) int16_t ea[16];
    alignas(32) uint16_t eb[16];
    for (int i = 0; i < 16; ++i) {
        ea[i] = (i & 1) ? (int16_t)(-32768 + i * 111) : (int16_t)(32767 - i * 111);
        eb[i] = (uint16_t)(32768u + i * 2048u + 17u);
    }
    const __m256i edgeAcc = _mm256_dpwsud_epi32(_mm256_setzero_si256(), _mm256_load_si256((const __m256i*)ea),
                                                 _mm256_load_si256((const __m256i*)eb));
    alignas(32) int32_t ev[8];
    _mm256_store_si256((__m256i*)ev, edgeAcc);
    int64_t edgeSum = 0;
    for (int k = 0; k < 8; ++k) edgeSum += ev[k];
    const bool edgeOk = edgeSum == DotS16U16Ref(ea, eb, 16);

    // Timed pass: keep per-1024-element chunk within int32 range while exercising unsigned bit 15.
    const size_t n = 1 << 17;
    std::vector<int16_t> a(n);
    std::vector<uint16_t> b(n);
    Rng rng(36);
    for (size_t i = 0; i < n; ++i) {
        const uint64_t q = rng.next();
        a[i] = (int16_t)((int)(q & 0x1FFu) - 256);
        b[i] = (uint16_t)(0x8000u | ((q >> 16) & 0xFFu));
    }
    auto ref = [&] { return (uint64_t)DotS16U16Ref(a.data(), b.data(), n); };
    auto ext = [&] {
        int64_t total = 0;
        for (size_t base = 0; base < n; base += 1024) {
            __m256i acc = _mm256_setzero_si256();
            for (size_t i = base; i < base + 1024; i += 16)
                acc = _mm256_dpwsud_epi32(acc, _mm256_loadu_si256((const __m256i*)&a[i]),
                                            _mm256_loadu_si256((const __m256i*)&b[i]));
            alignas(32) int32_t v[8];
            _mm256_store_si256((__m256i*)v, acc);
            for (int k = 0; k < 8; ++k) total += v[k];
        }
        _mm256_zeroupper();
        return (uint64_t)total;
    };
    return Result(edgeOk && ref() == ext(), TimeMs(ref), TimeMs(ext),
                  "128K-element int16 x uint16 dot product (VPDPWSUD ymm, VEX)");
}

// ---------------------------------------------------------------------------
// SHA-512: VSHA512RNDS2 / VSHA512MSG1 / VSHA512MSG2
// ---------------------------------------------------------------------------
constexpr uint64_t kSha512H[8] = {
    0x6a09e667f3bcc908ull, 0xbb67ae8584caa73bull, 0x3c6ef372fe94f82bull, 0xa54ff53a5f1d36f1ull,
    0x510e527fade682d1ull, 0x9b05688c2b3e6c1full, 0x1f83d9abfb41bd6bull, 0x5be0cd19137e2179ull,
};

constexpr uint64_t kSha512K[80] = {
    0x428a2f98d728ae22ull, 0x7137449123ef65cdull, 0xb5c0fbcfec4d3b2full, 0xe9b5dba58189dbbcull,
    0x3956c25bf348b538ull, 0x59f111f1b605d019ull, 0x923f82a4af194f9bull, 0xab1c5ed5da6d8118ull,
    0xd807aa98a3030242ull, 0x12835b0145706fbeull, 0x243185be4ee4b28cull, 0x550c7dc3d5ffb4e2ull,
    0x72be5d74f27b896full, 0x80deb1fe3b1696b1ull, 0x9bdc06a725c71235ull, 0xc19bf174cf692694ull,
    0xe49b69c19ef14ad2ull, 0xefbe4786384f25e3ull, 0x0fc19dc68b8cd5b5ull, 0x240ca1cc77ac9c65ull,
    0x2de92c6f592b0275ull, 0x4a7484aa6ea6e483ull, 0x5cb0a9dcbd41fbd4ull, 0x76f988da831153b5ull,
    0x983e5152ee66dfabull, 0xa831c66d2db43210ull, 0xb00327c898fb213full, 0xbf597fc7beef0ee4ull,
    0xc6e00bf33da88fc2ull, 0xd5a79147930aa725ull, 0x06ca6351e003826full, 0x142929670a0e6e70ull,
    0x27b70a8546d22ffcull, 0x2e1b21385c26c926ull, 0x4d2c6dfc5ac42aedull, 0x53380d139d95b3dfull,
    0x650a73548baf63deull, 0x766a0abb3c77b2a8ull, 0x81c2c92e47edaee6ull, 0x92722c851482353bull,
    0xa2bfe8a14cf10364ull, 0xa81a664bbc423001ull, 0xc24b8b70d0f89791ull, 0xc76c51a30654be30ull,
    0xd192e819d6ef5218ull, 0xd69906245565a910ull, 0xf40e35855771202aull, 0x106aa07032bbd1b8ull,
    0x19a4c116b8d2d0c8ull, 0x1e376c085141ab53ull, 0x2748774cdf8eeb99ull, 0x34b0bcb5e19b48a8ull,
    0x391c0cb3c5c95a63ull, 0x4ed8aa4ae3418acbull, 0x5b9cca4f7763e373ull, 0x682e6ff3d6b2b8a3ull,
    0x748f82ee5defb2fcull, 0x78a5636f43172f60ull, 0x84c87814a1f0ab72ull, 0x8cc702081a6439ecull,
    0x90befffa23631e28ull, 0xa4506cebde82bde9ull, 0xbef9a3f7b2c67915ull, 0xc67178f2e372532bull,
    0xca273eceea26619cull, 0xd186b8c721c0c207ull, 0xeada7dd6cde0eb1eull, 0xf57d4f7fee6ed178ull,
    0x06f067aa72176fbaull, 0x0a637dc5a2c898a6ull, 0x113f9804bef90daeull, 0x1b710b35131c471bull,
    0x28db77f523047d84ull, 0x32caab7b40c72493ull, 0x3c9ebe0a15c9bebcull, 0x431d67c49c100d4cull,
    0x4cc5d4becb3e42b6ull, 0x597f299cfc657e2aull, 0x5fcb6fab3ad6faecull, 0x6c44198c4a475817ull,
};

void Sha512BlocksRef(uint64_t st[8], const uint8_t* p, size_t blocks)
{
    for (size_t b = 0; b < blocks; ++b, p += 128) {
        uint64_t w[80];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint64_t)p[8 * i] << 56) | ((uint64_t)p[8 * i + 1] << 48) |
                   ((uint64_t)p[8 * i + 2] << 40) | ((uint64_t)p[8 * i + 3] << 32) |
                   ((uint64_t)p[8 * i + 4] << 24) | ((uint64_t)p[8 * i + 5] << 16) |
                   ((uint64_t)p[8 * i + 6] << 8) | (uint64_t)p[8 * i + 7];
        }
#pragma loop(no_vector)
        for (int i = 16; i < 80; ++i) {
            const uint64_t s0 = std::rotr(w[i - 15], 1) ^ std::rotr(w[i - 15], 8) ^ (w[i - 15] >> 7);
            const uint64_t s1 = std::rotr(w[i - 2], 19) ^ std::rotr(w[i - 2], 61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint64_t a = st[0], bb = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
#pragma loop(no_vector)
        for (int i = 0; i < 80; ++i) {
            const uint64_t S1 = std::rotr(e, 14) ^ std::rotr(e, 18) ^ std::rotr(e, 41);
            const uint64_t ch = (e & f) ^ (~e & g);
            const uint64_t t1 = h + S1 + ch + kSha512K[i] + w[i];
            const uint64_t S0 = std::rotr(a, 28) ^ std::rotr(a, 34) ^ std::rotr(a, 39);
            const uint64_t maj = (a & bb) ^ (a & c) ^ (bb & c);
            const uint64_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1; d = c; c = bb; bb = a; a = t1 + t2;
        }
        st[0] += a; st[1] += bb; st[2] += c; st[3] += d; st[4] += e; st[5] += f; st[6] += g; st[7] += h;
    }
}

void Sha512BlocksNi(uint64_t st[8], const uint8_t* p, size_t blocks)
{
    const __m256i SWAP64 = _mm256_set_epi64x(0x08090a0b0c0d0e0full, 0x0001020304050607ull,
                                             0x08090a0b0c0d0e0full, 0x0001020304050607ull);
    __m256i abef = _mm256_set_epi64x((long long)st[0], (long long)st[1], (long long)st[4], (long long)st[5]);
    __m256i cdgh = _mm256_set_epi64x((long long)st[2], (long long)st[3], (long long)st[6], (long long)st[7]);

    for (size_t b = 0; b < blocks; ++b, p += 128) {
        const __m256i abefSave = abef, cdghSave = cdgh;
        __m256i w[4];
        for (int k = 0; k < 4; ++k)
            w[k] = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(p + 32 * k)), SWAP64);

        for (int g = 0; g < 20; ++g) {
            const __m256i wk = _mm256_add_epi64(w[g & 3], _mm256_loadu_si256((const __m256i*)&kSha512K[4 * g]));
            cdgh = _mm256_sha512rnds2_epi64(cdgh, abef, _mm256_castsi256_si128(wk));
            abef = _mm256_sha512rnds2_epi64(abef, cdgh, _mm256_extracti128_si256(wk, 1));
            if (g < 16) {
                const __m256i m1 = _mm256_sha512msg1_epi64(w[g & 3], _mm256_castsi256_si128(w[(g + 1) & 3]));
                const __m256i w23 = _mm256_permute2x128_si256(w[(g + 2) & 3], w[(g + 3) & 3], 0x21);
                const __m256i w9_12 = _mm256_alignr_epi8(w23, w[(g + 2) & 3], 8);
                w[g & 3] = _mm256_sha512msg2_epi64(_mm256_add_epi64(m1, w9_12), w[(g + 3) & 3]);
            }
        }
        abef = _mm256_add_epi64(abef, abefSave);
        cdgh = _mm256_add_epi64(cdgh, cdghSave);
    }

    alignas(32) uint64_t r0[4], r1[4];
    _mm256_store_si256((__m256i*)r0, abef);
    _mm256_store_si256((__m256i*)r1, cdgh);
    st[0] = r0[3]; st[1] = r0[2]; st[2] = r1[3]; st[3] = r1[2];
    st[4] = r0[1]; st[5] = r0[0]; st[6] = r1[1]; st[7] = r1[0];
    _mm256_zeroupper();
}

template <class Blocks>
void Sha512(const uint8_t* msg, size_t len, uint64_t out[8], Blocks blocksFn)
{
    std::memcpy(out, kSha512H, 64);
    const size_t full = len / 128;
    blocksFn(out, msg, full);
    uint8_t tail[256] = {};
    const size_t rem = len - full * 128;
    std::memcpy(tail, msg + full * 128, rem);
    tail[rem] = 0x80;
    const size_t tailLen = rem + 17 <= 128 ? 128 : 256;
    const uint64_t bits = (uint64_t)len * 8;
    for (int i = 0; i < 8; ++i) tail[tailLen - 1 - i] = (uint8_t)(bits >> (8 * i));
    blocksFn(out, tail, tailLen / 128);
}

LabResult TestSha512()
{
    static const uint64_t abc[8] = {
        0xddaf35a193617abaull, 0xcc417349ae204131ull, 0x12e6fa4e89a97ea2ull, 0x0a9eeee64b55d39aull,
        0x2192992a274fc1a8ull, 0x36ba3c23a3feebbdull, 0x454d4423643ce80eull, 0x2a9ac94fa54ca49full,
    };
    uint64_t h1[8], h2[8];
    Sha512((const uint8_t*)"abc", 3, h1, Sha512BlocksRef);
    Sha512((const uint8_t*)"abc", 3, h2, Sha512BlocksNi);
    const bool vecOk = std::memcmp(h1, abc, 64) == 0 && std::memcmp(h2, abc, 64) == 0;
    const auto buf = RandomBytes((1 << 18) + 29, 37);
    Sha512(buf.data(), buf.size(), h1, Sha512BlocksRef);
    Sha512(buf.data(), buf.size(), h2, Sha512BlocksNi);
    const bool bufOk = std::memcmp(h1, h2, 64) == 0;
    auto ref = [&] { uint64_t h[8]; Sha512(buf.data(), buf.size(), h, Sha512BlocksRef); return h[0]; };
    auto ext = [&] { uint64_t h[8]; Sha512(buf.data(), buf.size(), h, Sha512BlocksNi); return h[0]; };
    return Result(vecOk && bufOk, TimeMs(ref), TimeMs(ext),
                  std::string("SHA-512 of 256 KB; \"abc\" test vector ") + (vecOk ? "OK" : "FAILED"));
}

// ---------------------------------------------------------------------------
// SM3: VSM3MSG1 / VSM3MSG2 / VSM3RNDS2
// ---------------------------------------------------------------------------
constexpr uint32_t kSm3Iv[8] = {
    0x7380166fu, 0x4914b2b9u, 0x172442d7u, 0xda8a0600u,
    0xa96f30bcu, 0x163138aau, 0xe38dee4du, 0xb0fb0e4eu,
};

void Sm3BlocksRef(uint32_t st[8], const uint8_t* p, size_t blocks)
{
    auto p0 = [](uint32_t x) { return x ^ std::rotl(x, 9) ^ std::rotl(x, 17); };
    auto p1 = [](uint32_t x) { return x ^ std::rotl(x, 15) ^ std::rotl(x, 23); };
    for (size_t b = 0; b < blocks; ++b, p += 64) {
        uint32_t w[68];
        for (int i = 0; i < 16; ++i)
            w[i] = ((uint32_t)p[4 * i] << 24) | ((uint32_t)p[4 * i + 1] << 16) | ((uint32_t)p[4 * i + 2] << 8) | p[4 * i + 3];
#pragma loop(no_vector)
        for (int j = 16; j < 68; ++j)
            w[j] = p1(w[j - 16] ^ w[j - 9] ^ std::rotl(w[j - 3], 15)) ^ std::rotl(w[j - 13], 7) ^ w[j - 6];

        uint32_t a = st[0], bb = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
#pragma loop(no_vector)
        for (int j = 0; j < 64; ++j) {
            const uint32_t tj = j < 16 ? 0x79cc4519u : 0x7a879d8au;
            const uint32_t a12 = std::rotl(a, 12);
            const uint32_t ss1 = std::rotl(a12 + e + std::rotl(tj, j), 7);
            const uint32_t ss2 = ss1 ^ a12;
            const uint32_t ff = j < 16 ? (a ^ bb ^ c) : ((a & bb) | (a & c) | (bb & c));
            const uint32_t gg = j < 16 ? (e ^ f ^ g) : ((e & f) | (~e & g));
            const uint32_t tt1 = ff + d + ss2 + (w[j] ^ w[j + 4]);
            const uint32_t tt2 = gg + h + ss1 + w[j];
            d = c; c = std::rotl(bb, 9); bb = a; a = tt1;
            h = g; g = std::rotl(f, 19); f = e; e = p0(tt2);
        }
        st[0] ^= a; st[1] ^= bb; st[2] ^= c; st[3] ^= d;
        st[4] ^= e; st[5] ^= f; st[6] ^= g; st[7] ^= h;
    }
}

void Sm3BlocksNi(uint32_t st[8], const uint8_t* p, size_t blocks)
{
    const __m128i BSWAP32 = _mm_set_epi8(12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);
    auto rotlVec = [](__m128i v, int loRot, int hiRot) {
        const __m128i lo = _mm_or_si128(_mm_slli_epi32(v, loRot), _mm_srli_epi32(v, 32 - loRot));
        const __m128i hi = _mm_or_si128(_mm_slli_epi32(v, hiRot), _mm_srli_epi32(v, 32 - hiRot));
        return _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(lo), _mm_castsi128_ps(hi), 0xE4));
    };

    __m128i abef = _mm_set_epi32((int)st[0], (int)st[1], (int)st[4], (int)st[5]);
    __m128i cdgh = _mm_set_epi32((int)st[2], (int)st[3], (int)st[6], (int)st[7]);

    for (size_t b = 0; b < blocks; ++b, p += 64) {
        const __m128i abefSave = abef, cdghSave = cdgh;
        __m128i w[17];
        for (int k = 0; k < 4; ++k)
            w[k] = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(p + 16 * k)), BSWAP32);
        for (int k = 4; k < 17; ++k) {
            const __m128i w7_10 = _mm_alignr_epi8(w[k - 2], w[k - 3], 12);
            const __m128i w13_15 = _mm_srli_si128(w[k - 1], 4);
            const __m128i w3_6 = _mm_alignr_epi8(w[k - 3], w[k - 4], 12);
            const __m128i w10_13 = _mm_alignr_epi8(w[k - 1], w[k - 2], 8);
            w[k] = _mm_sm3msg2_epi32(_mm_sm3msg1_epi32(w7_10, w13_15, w[k - 4]), w3_6, w10_13);
        }

        // VSM3RNDS2 rotates cdgh on entry by (9, 9, 19, 19), so pre-rotate right for round 0.
        cdgh = rotlVec(cdgh, 13, 23);
        auto step4 = [&]<int G>() {
            cdgh = _mm_sm3rnds2_epi32(cdgh, abef, _mm_unpacklo_epi64(w[G], w[G + 1]), G * 4);
            abef = _mm_sm3rnds2_epi32(abef, cdgh, _mm_unpackhi_epi64(w[G], w[G + 1]), G * 4 + 2);
        };
        [&]<size_t... Gs>(std::index_sequence<Gs...>) {
            (step4.template operator()<(int)Gs>(), ...);
        }(std::make_index_sequence<16>{});

        cdgh = _mm_xor_si128(rotlVec(cdgh, 19, 9), cdghSave);
        abef = _mm_xor_si128(abef, abefSave);
    }

    alignas(16) uint32_t r0[4], r1[4];
    _mm_store_si128((__m128i*)r0, abef);
    _mm_store_si128((__m128i*)r1, cdgh);
    st[0] = r0[3]; st[1] = r0[2]; st[2] = r1[3]; st[3] = r1[2];
    st[4] = r0[1]; st[5] = r0[0]; st[6] = r1[1]; st[7] = r1[0];
}

template <class Blocks>
void Sm3(const uint8_t* msg, size_t len, uint32_t out[8], Blocks blocksFn)
{
    std::memcpy(out, kSm3Iv, 32);
    const size_t full = len / 64;
    blocksFn(out, msg, full);
    uint8_t tail[128] = {};
    const size_t rem = len - full * 64;
    std::memcpy(tail, msg + full * 64, rem);
    tail[rem] = 0x80;
    const size_t tailLen = rem + 9 <= 64 ? 64 : 128;
    const uint64_t bits = (uint64_t)len * 8;
    for (int i = 0; i < 8; ++i) tail[tailLen - 1 - i] = (uint8_t)(bits >> (8 * i));
    blocksFn(out, tail, tailLen / 64);
}

LabResult TestSm3()
{
    static const uint32_t abc[8] = {
        0x66c7f0f4u, 0x62eeedd9u, 0xd1f2d46bu, 0xdc10e4e2u, 0x4167c487u, 0x5cf2f7a2u, 0x297da02bu, 0x8f4ba8e0u,
    };
    uint32_t h1[8], h2[8];
    Sm3((const uint8_t*)"abc", 3, h1, Sm3BlocksRef);
    Sm3((const uint8_t*)"abc", 3, h2, Sm3BlocksNi);
    const bool vecOk = std::memcmp(h1, abc, 32) == 0 && std::memcmp(h2, abc, 32) == 0;
    const auto buf = RandomBytes((1 << 18) + 17, 38);
    Sm3(buf.data(), buf.size(), h1, Sm3BlocksRef);
    Sm3(buf.data(), buf.size(), h2, Sm3BlocksNi);
    const bool bufOk = std::memcmp(h1, h2, 32) == 0;
    auto ref = [&] { uint32_t h[8]; Sm3(buf.data(), buf.size(), h, Sm3BlocksRef); return (uint64_t)h[0]; };
    auto ext = [&] { uint32_t h[8]; Sm3(buf.data(), buf.size(), h, Sm3BlocksNi); return (uint64_t)h[0]; };
    return Result(vecOk && bufOk, TimeMs(ref), TimeMs(ext),
                  std::string("SM3 of 256 KB; \"abc\" test vector ") + (vecOk ? "OK" : "FAILED"));
}

// ---------------------------------------------------------------------------
// SM4: VSM4KEY4 / VSM4RNDS4
// ---------------------------------------------------------------------------
uint8_t g_sm4Sbox[256];
uint32_t g_sm4Ck[32];
constexpr uint32_t kSm4Fk[4] = { 0xa3b1bac6u, 0x56aa3350u, 0x677d9197u, 0xb27022dcu };

void InitSm4Constants()
{
    auto gfMul = [](uint8_t a, uint8_t b) {
        uint8_t p = 0;
        for (int i = 0; i < 8; ++i) {
            if (b & 1) p ^= a;
            const bool hi = (a & 0x80) != 0;
            a <<= 1;
            if (hi) a ^= 0xF5; // x^8 + x^7 + x^6 + x^5 + x^4 + x^2 + 1
            b >>= 1;
        }
        return p;
    };
    auto gfInv = [&](uint8_t x) -> uint8_t {
        if (!x) return 0;
        uint8_t r = 1, base = x;
        for (int e = 254; e; e >>= 1) {
            if (e & 1) r = gfMul(r, base);
            base = gfMul(base, base);
        }
        return r;
    };
    auto affine = [](uint8_t v) -> uint8_t {
        uint8_t y = 0xD3;
        for (int i = 0; i < 8; ++i)
            if (std::popcount((unsigned)(v & std::rotl<uint8_t>(0xA7u, i))) & 1) y ^= (uint8_t)(1u << i);
        return y;
    };
    for (int x = 0; x < 256; ++x) g_sm4Sbox[x] = affine(gfInv(affine((uint8_t)x)));
    for (int i = 0; i < 32; ++i) {
        uint32_t ck = 0;
        for (int j = 0; j < 4; ++j) ck = (ck << 8) | (((4u * i + j) * 7u) & 0xFFu);
        g_sm4Ck[i] = ck;
    }
}

uint32_t Sm4Tau(uint32_t x)
{
    return ((uint32_t)g_sm4Sbox[(x >> 24) & 0xFF] << 24) |
           ((uint32_t)g_sm4Sbox[(x >> 16) & 0xFF] << 16) |
           ((uint32_t)g_sm4Sbox[(x >> 8) & 0xFF] << 8) |
           (uint32_t)g_sm4Sbox[x & 0xFF];
}

void Sm4ExpandKeyRef(const uint8_t key[16], uint32_t rk[32])
{
    uint32_t k[36];
    for (int i = 0; i < 4; ++i) {
        const uint32_t mk = ((uint32_t)key[4 * i] << 24) | ((uint32_t)key[4 * i + 1] << 16) |
                            ((uint32_t)key[4 * i + 2] << 8) | key[4 * i + 3];
        k[i] = mk ^ kSm4Fk[i];
    }
    for (int i = 0; i < 32; ++i) {
        const uint32_t b = Sm4Tau(k[i + 1] ^ k[i + 2] ^ k[i + 3] ^ g_sm4Ck[i]);
        k[i + 4] = k[i] ^ b ^ std::rotl(b, 13) ^ std::rotl(b, 23);
        rk[i] = k[i + 4];
    }
}

void Sm4EncryptRef(const uint32_t rk[32], const uint8_t in[16], uint8_t out[16])
{
    uint32_t x[36];
    for (int i = 0; i < 4; ++i)
        x[i] = ((uint32_t)in[4 * i] << 24) | ((uint32_t)in[4 * i + 1] << 16) |
               ((uint32_t)in[4 * i + 2] << 8) | in[4 * i + 3];
    for (int i = 0; i < 32; ++i) {
        const uint32_t b = Sm4Tau(x[i + 1] ^ x[i + 2] ^ x[i + 3] ^ rk[i]);
        x[i + 4] = x[i] ^ b ^ std::rotl(b, 2) ^ std::rotl(b, 10) ^ std::rotl(b, 18) ^ std::rotl(b, 24);
    }
    for (int i = 0; i < 4; ++i) {
        const uint32_t w = x[35 - i];
        out[4 * i]     = (uint8_t)(w >> 24);
        out[4 * i + 1] = (uint8_t)(w >> 16);
        out[4 * i + 2] = (uint8_t)(w >> 8);
        out[4 * i + 3] = (uint8_t)w;
    }
}

void Sm4ExpandKeyNi(const uint8_t key[16], __m128i rk[8])
{
    const __m128i bswap32 = _mm_set_epi8(12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);
    const __m128i fk = _mm_loadu_si128((const __m128i*)kSm4Fk);
    __m128i k = _mm_xor_si128(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)key), bswap32), fk);
    for (int g = 0; g < 8; ++g) {
        k = _mm_sm4key4_epi32(k, _mm_loadu_si128((const __m128i*)&g_sm4Ck[4 * g]));
        rk[g] = k;
    }
}

void Sm4EcbNi(const __m128i rk128[8], const uint8_t* in, uint8_t* out, size_t blocks)
{
    const __m128i bswap32 = _mm_set_epi8(12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);
    const __m128i rev128 = _mm_set_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    auto shuffle256 = [](__m256i v, __m128i mask) {
        return _mm256_set_m128i(_mm_shuffle_epi8(_mm256_extractf128_si256(v, 1), mask),
                                _mm_shuffle_epi8(_mm256_castsi256_si128(v), mask));
    };
    __m256i rk[8];
    for (int r = 0; r < 8; ++r) rk[r] = _mm256_set_m128i(rk128[r], rk128[r]);

    for (size_t b = 0; b < blocks; b += 8) {
        __m256i x[4];
        for (int k = 0; k < 4; ++k)
            x[k] = shuffle256(_mm256_loadu_si256((const __m256i*)(in + (b + 2 * k) * 16)), bswap32);
        for (int r = 0; r < 8; ++r)
            for (int k = 0; k < 4; ++k)
                x[k] = _mm256_sm4rnds4_epi32(x[k], rk[r]);
        for (int k = 0; k < 4; ++k)
            _mm256_storeu_si256((__m256i*)(out + (b + 2 * k) * 16), shuffle256(x[k], rev128));
    }
    _mm256_zeroupper();
}

LabResult TestSm4()
{
    InitSm4Constants();
    static const uint8_t tvKey[16] = {
        0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10
    };
    static const uint8_t tvExpect[16] = {
        0x68, 0x1e, 0xdf, 0x34, 0xd2, 0x06, 0x96, 0x5e, 0x86, 0xb3, 0xe9, 0x4f, 0x53, 0x6e, 0x42, 0x46
    };
    uint32_t tvRk[32];
    uint8_t tvOut[16];
    Sm4ExpandKeyRef(tvKey, tvRk);
    Sm4EncryptRef(tvRk, tvKey, tvOut);
    __m128i tvRkNi[8];
    Sm4ExpandKeyNi(tvKey, tvRkNi);
    const bool tvOk = std::memcmp(tvOut, tvExpect, 16) == 0 && std::memcmp(tvRkNi, tvRk, 128) == 0;

    uint8_t key[16];
#pragma loop(no_vector)
    for (int i = 0; i < 16; ++i) key[i] = (uint8_t)(i * 11 + 3);
    uint32_t rk[32]; Sm4ExpandKeyRef(key, rk);
    __m128i rkni[8]; Sm4ExpandKeyNi(key, rkni);
    const size_t blocks = 1 << 13;   // 128 KB
    const auto in = RandomBytes(blocks * 16, 39);
    std::vector<uint8_t> o1(blocks * 16), o2(blocks * 16);
    auto ref = [&] { for (size_t b = 0; b < blocks; ++b) Sm4EncryptRef(rk, &in[b * 16], &o1[b * 16]); return (uint64_t)o1[5]; };
    auto ext = [&] { Sm4EcbNi(rkni, in.data(), o2.data(), blocks); return (uint64_t)o2[5]; };
    ref(); ext();
    return Result(tvOk && o1 == o2, TimeMs(ref), TimeMs(ext),
                  std::string("SM4-ECB of 128 KB; GB/T 32907 vector ") + (tvOk ? "OK" : "FAILED"));
}

LabResult TestAvx512Vnni()
{
    const size_t n = 1 << 18;
    const auto a = RandomBytes(n, 18), braw = RandomBytes(n, 19);
    const int8_t* b = (const int8_t*)braw.data();
    auto ref = [&] { return (uint64_t)DotU8S8Ref(a.data(), b, n); };
    auto ext = [&] {
        __m512i acc = _mm512_setzero_si512();
        for (size_t i = 0; i < n; i += 64)
            acc = _mm512_dpbusd_epi32(acc, _mm512_loadu_si512(&a[i]), _mm512_loadu_si512(&b[i]));
        alignas(64) int32_t v[16]; _mm512_store_si512(v, acc);
        int64_t s = 0; for (int k = 0; k < 16; ++k) s += v[k];
        _mm256_zeroupper();
        return (uint64_t)s;
    };
    return Result(ref() == ext(), TimeMs(ref), TimeMs(ext), "256K-element uint8 x int8 dot product (VPDPBUSD zmm)");
}

// ---------------------------------------------------------------------------
// AVX-512 BF16 dot product
// ---------------------------------------------------------------------------
float RoundBf16(float f)
{
    uint32_t x; std::memcpy(&x, &f, 4);
    x = (x + 0x7FFF + ((x >> 16) & 1)) & 0xFFFF0000u;
    std::memcpy(&f, &x, 4);
    return f;
}

LabResult TestBf16()
{
    const size_t n = 1 << 16;
    std::vector<float> a(n), b(n);
    Rng r(20);
    for (size_t i = 0; i < n; ++i) { a[i] = (float)((int)(r.next() % 2001) - 1000) / 1000.0f; b[i] = (float)((int)(r.next() % 2001) - 1000) / 1000.0f; }
    std::vector<float> ar(n), br(n);
    for (size_t i = 0; i < n; ++i) { ar[i] = RoundBf16(a[i]); br[i] = RoundBf16(b[i]); }
    std::vector<__m512bh> abh(n / 32), bbh(n / 32);
    for (size_t i = 0; i < n; i += 32) {
        abh[i / 32] = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(&a[i + 16]), _mm512_loadu_ps(&a[i]));
        bbh[i / 32] = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(&b[i + 16]), _mm512_loadu_ps(&b[i]));
    }
    _mm256_zeroupper();
    double refVal = 0, extVal = 0;
    auto ref = [&] { double s = 0; for (size_t i = 0; i < n; ++i) s += ar[i] * br[i]; refVal = s; return std::bit_cast<uint64_t>(s); };
    auto ext = [&] {
        __m512 acc = _mm512_setzero_ps();
        for (size_t k = 0; k < n / 32; ++k) acc = _mm512_dpbf16_ps(acc, abh[k], bbh[k]);
        alignas(64) float lanes[16];
        _mm512_store_ps(lanes, acc);
        double s = 0;
        for (float lane : lanes) s += lane;
        extVal = s;
        _mm256_zeroupper();
        return std::bit_cast<uint64_t>(extVal);
    };
    ref(); ext();
    const double err = std::fabs(refVal - extVal) / std::max(1.0, std::fabs(refVal));
    char note[128];
    std::snprintf(note, sizeof(note), "64K-element bfloat16 dot product, relative error %.1e vs float reference", err);
    return Result(err < 1e-3, TimeMs(ref), TimeMs(ext), note);
}

// ---------------------------------------------------------------------------
// AVX-512 FP16: native half-precision FMA (Sapphire Rapids+)
// ---------------------------------------------------------------------------
LabResult TestFp16()
{
    const size_t n = 1 << 12;
    std::vector<uint16_t> ah(n), bh(n);
    std::vector<float> af(n), bf(n);
    Rng r(21);
    for (size_t i = 0; i < n; ++i) {
        ah[i] = FloatToHalf((float)(r.next() % 1000) / 1000.0f); bh[i] = FloatToHalf((float)(r.next() % 1000) / 1000.0f);
        af[i] = HalfToFloat(ah[i]); bf[i] = HalfToFloat(bh[i]);
    }
    double refVal = 0, extVal = 0;
    auto ref = [&] { double s = 0; for (size_t i = 0; i < n; ++i) s += af[i] * bf[i]; refVal = s; return (uint64_t)s; };
    auto ext = [&] {
        __m512h acc[4] = { _mm512_setzero_ph(), _mm512_setzero_ph(), _mm512_setzero_ph(), _mm512_setzero_ph() };
        for (size_t i = 0; i < n; i += 128)
            for (int k = 0; k < 4; ++k)
                acc[k] = _mm512_fmadd_ph(_mm512_loadu_ph(&ah[i + 32 * k]), _mm512_loadu_ph(&bh[i + 32 * k]), acc[k]);
        const __m512h sumh = _mm512_add_ph(_mm512_add_ph(acc[0], acc[1]), _mm512_add_ph(acc[2], acc[3]));
        const __m512i sumi = _mm512_castph_si512(sumh);
        const __m512 fsum = _mm512_add_ps(
            _mm512_cvtph_ps(_mm512_extracti64x4_epi64(sumi, 0)),
            _mm512_cvtph_ps(_mm512_extracti64x4_epi64(sumi, 1)));
        alignas(64) float lanes[16];
        _mm512_store_ps(lanes, fsum);
        float s = 0;
        for (float lane : lanes) s += lane;
        extVal = s;
        _mm256_zeroupper();
        return (uint64_t)std::bit_cast<uint32_t>(s);
    };
    ref(); ext();
    const double err = std::fabs(refVal - extVal) / std::max(1.0, std::fabs(refVal));
    char note[128];
    std::snprintf(note, sizeof(note), "4K-element dot product accumulated in FP16 (32 lanes/zmm), relative error %.1e", err);
    return Result(err < 2e-2, TimeMs(ref), TimeMs(ext), note);
}

// ---------------------------------------------------------------------------
// AVX-512 VPOPCNTDQ and BITALG
// ---------------------------------------------------------------------------
LabResult TestVpopcnt()
{
    const auto v = RandomU64(1 << 18, 22);
    auto ref = [&] { uint64_t s = 0; for (uint64_t x : v) s += _mm_popcnt_u64(x); return s; };
    auto ext = [&] {
        __m512i acc = _mm512_setzero_si512();
        for (size_t i = 0; i < v.size(); i += 8) acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_loadu_si512(&v[i])));
        alignas(64) uint64_t lanes[8];
        _mm512_store_si512(lanes, acc);
        uint64_t s = 0;
        for (uint64_t lane : lanes) s += lane;
        _mm256_zeroupper();
        return s;
    };
    return Result(ref() == ext(), TimeMs(ref), TimeMs(ext), "Popcount of 2 MB: 8 lanes per VPOPCNTQ (baseline is scalar POPCNT)");
}

LabResult TestBitalg()
{
    const auto buf = RandomBytes(1 << 20, 23);
    std::vector<uint8_t> o1(buf.size()), o2(buf.size());
    auto ref = [&] { for (size_t i = 0; i < buf.size(); ++i) o1[i] = (uint8_t)PopSwar(buf[i]); return (uint64_t)o1[1]; };
    auto ext = [&] {
        for (size_t i = 0; i < buf.size(); i += 64) _mm512_storeu_si512(&o2[i], _mm512_popcnt_epi8(_mm512_loadu_si512(&buf[i])));
        _mm256_zeroupper();
        return (uint64_t)o2[1];
    };
    ref(); ext();
    return Result(o1 == o2, TimeMs(ref), TimeMs(ext), "Per-byte popcount of 1 MB (64 bytes per VPOPCNTB)");
}

// ---------------------------------------------------------------------------
// AVX-512F compress-store: stream compaction
// ---------------------------------------------------------------------------
LabResult TestCompress()
{
    const size_t n = 1 << 18;
    std::vector<int32_t> in(n), o1(n + 16), o2(n + 16);
    Rng r(24);
    for (auto& x : in) x = (int32_t)(r.next() % 1000);
    size_t n1 = 0, n2 = 0;
    auto ref = [&] { size_t k = 0; for (size_t i = 0; i < n; ++i) { o1[k] = in[i]; k += in[i] > 500; } n1 = k; return (uint64_t)k; };
    auto ext = [&] {
        size_t k = 0;
        const __m512i t = _mm512_set1_epi32(500);
        for (size_t i = 0; i < n; i += 16) {
            const __m512i v = _mm512_loadu_si512(&in[i]);
            const __mmask16 m = _mm512_cmpgt_epi32_mask(v, t);
            _mm512_mask_compressstoreu_epi32(&o2[k], m, v);
            k += _mm_popcnt_u32(m);
        }
        n2 = k;
        _mm256_zeroupper();
        return (uint64_t)k;
    };
    ref(); ext();
    const bool ok = n1 == n2 && std::equal(o1.begin(), o1.begin() + n1, o2.begin());
    return Result(ok, TimeMs(ref), TimeMs(ext), "Keep values > 500 from 256K ints with VPCOMPRESSD-to-memory (notoriously slow on Zen 4)");
}

// ---------------------------------------------------------------------------
// AVX-512CD conflict detection
// ---------------------------------------------------------------------------
LabResult TestConflict()
{
    const size_t n = 1 << 16;
    std::vector<int32_t> in(n);
    Rng r(25);
    for (auto& x : in) x = (int32_t)(r.next() % 24);
    std::vector<uint32_t> o1(n), o2(n);
    auto ref = [&] {
        for (size_t i = 0; i < n; i += 16)
            for (int a = 0; a < 16; ++a) {
                uint32_t m = 0;
                for (int b = 0; b < a; ++b) if (in[i + b] == in[i + a]) m |= 1u << b;
                o1[i + a] = m;
            }
        return (uint64_t)o1[5];
    };
    auto ext = [&] {
        for (size_t i = 0; i < n; i += 16) _mm512_storeu_si512(&o2[i], _mm512_conflict_epi32(_mm512_loadu_si512(&in[i])));
        _mm256_zeroupper();
        return (uint64_t)o2[5];
    };
    ref(); ext();
    return Result(o1 == o2, TimeMs(ref), TimeMs(ext), "Which earlier lanes hold the same key? (used to vectorise histograms/scatters)");
}

// ---------------------------------------------------------------------------
// AVX-512 IFMA52
// ---------------------------------------------------------------------------
LabResult TestIfma()
{
    const size_t n = 1 << 15;
    const auto a = RandomU64(n, 26), b = RandomU64(n, 27), c = RandomU64(n, 28);
    constexpr uint64_t M52 = (1ull << 52) - 1;
    std::vector<uint64_t> o1(2 * n), o2(2 * n);
    auto ref = [&] {
        for (size_t i = 0; i < n; ++i) {
            uint64_t hi;
            const uint64_t lo = _umul128(a[i] & M52, b[i] & M52, &hi);
            o1[2 * i] = c[i] + (lo & M52);
            o1[2 * i + 1] = c[i] + ((hi << 12) | (lo >> 52));
        }
        return o1[0];
    };
    auto ext = [&] {
        for (size_t i = 0; i < n; i += 8) {
            const __m512i va = _mm512_loadu_si512(&a[i]), vb = _mm512_loadu_si512(&b[i]), vc = _mm512_loadu_si512(&c[i]);
            const __m512i lo = _mm512_madd52lo_epu64(vc, va, vb), hi = _mm512_madd52hi_epu64(vc, va, vb);
            _mm512_storeu_si512(&o2[2 * i], _mm512_unpacklo_epi64(lo, hi));
            _mm512_storeu_si512(&o2[2 * i + 8], _mm512_unpackhi_epi64(lo, hi));
        }
        _mm256_zeroupper();
        return o2[0];
    };
    ref(); ext();
    // unpacklo/hi interleave within 128-bit lanes, so compare as sets per 8-element group
    bool ok = true;
    for (size_t i = 0; i < n && ok; i += 8) {
        std::vector<uint64_t> x(o1.begin() + 2 * i, o1.begin() + 2 * i + 16), y(o2.begin() + 2 * i, o2.begin() + 2 * i + 16);
        std::sort(x.begin(), x.end()); std::sort(y.begin(), y.end());
        ok = x == y;
    }
    return Result(ok, TimeMs(ref), TimeMs(ext), "52-bit multiply-add, low and high halves (big-number and crypto math)");
}

// ---------------------------------------------------------------------------
// AVX-512 VBMI: 64-entry byte table lookup in one instruction
// ---------------------------------------------------------------------------
LabResult TestVbmi()
{
    uint8_t table[64];
    for (int i = 0; i < 64; ++i) table[i] = (uint8_t)("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"[i]);
    const auto buf = RandomBytes(1 << 20, 29);
    std::vector<uint8_t> o1(buf.size()), o2(buf.size());
    auto ref = [&] { for (size_t i = 0; i < buf.size(); ++i) o1[i] = table[buf[i] & 63]; return (uint64_t)o1[2]; };
    auto ext = [&] {
        const __m512i t = _mm512_loadu_si512(table);
        for (size_t i = 0; i < buf.size(); i += 64)
            _mm512_storeu_si512(&o2[i], _mm512_permutexvar_epi8(_mm512_loadu_si512(&buf[i]), t));   // uses low 6 bits
        _mm256_zeroupper();
        return (uint64_t)o2[2];
    };
    ref(); ext();
    return Result(o1 == o2, TimeMs(ref), TimeMs(ext), "Base64-style alphabet lookup on 1 MB with VPERMB");
}

// ---------------------------------------------------------------------------
// XOP (AMD Bulldozer): vector rotate
// ---------------------------------------------------------------------------
LabResult TestXop()
{
    const size_t n = 1 << 18;
    std::vector<uint32_t> w(n);
    Rng rng(30);
    for (size_t i = 0; i < n; i += 2) {
        const uint64_t q = rng.next();
        w[i] = (uint32_t)q;
        w[i + 1] = (uint32_t)(q >> 32);
    }
    auto ref = [&] {
        uint64_t s = 0;
#pragma loop(no_vector)
        for (size_t i = 0; i < n; ++i) s += _rotl(w[i], 7);
        return s;
    };
    auto ext = [&] {
        __m128i acc = _mm_setzero_si128();
        for (size_t i = 0; i < n; i += 4) {
            const __m128i r = _mm_roti_epi32(_mm_loadu_si128((const __m128i*)&w[i]), 7);
            acc = _mm_add_epi64(acc, _mm_cvtepu32_epi64(r));
            acc = _mm_add_epi64(acc, _mm_cvtepu32_epi64(_mm_srli_si128(r, 8)));
        }
        return (uint64_t)_mm_cvtsi128_si64(acc) + (uint64_t)_mm_extract_epi64(acc, 1);
    };
    return Result(ref() == ext(), TimeMs(ref), TimeMs(ext), "32-bit rotates with VPROTD - SSE/AVX2 never got a vector rotate");
}

// ---------------------------------------------------------------------------
// AMX: tile matrix multiply (Sapphire Rapids and later)
// Tiles are up to 16 rows x 64 bytes. tmm0 = C accumulator (16x16 int32 or
// fp32), tmm1 = A block, tmm2 = B block in "VNNI" layout (K grouped in 4s for
// int8, pairs for bf16, interleaved along each row).
// ---------------------------------------------------------------------------
struct alignas(64) TileConfig {
    uint8_t palette = 1;
    uint8_t startRow = 0;
    uint8_t reserved[14] = {};
    uint16_t colsb[16] = {};
    uint8_t rows[16] = {};
};
static_assert(sizeof(TileConfig) == 64);

struct TileScope {
    TileScope() {
        TileConfig cfg;
        for (int t = 0; t < 3; ++t) { cfg.colsb[t] = 64; cfg.rows[t] = 16; }
        _tile_loadconfig(&cfg);
    }
    ~TileScope() { _tile_release(); }
    TileScope(const TileScope&) = delete;
    TileScope& operator=(const TileScope&) = delete;
};

LabResult TestAmxInt8()
{
    constexpr int M = 64, N = 64, K = 256;
    const auto ar = RandomBytes(M * K, 31), br = RandomBytes(K * N, 32);
    const int8_t* A = (const int8_t*)ar.data();
    const int8_t* B = (const int8_t*)br.data();   // row-major K x N
    // Pack B into per-(kb, nb) 16x64-byte tiles: row r holds k = 4r..4r+3 for 16 columns.
    std::vector<int8_t> bp((size_t)K * N);
    for (int kb = 0; kb < K / 64; ++kb)
        for (int nb = 0; nb < N / 16; ++nb)
            for (int r = 0; r < 16; ++r)
                for (int n = 0; n < 16; ++n)
                    for (int j = 0; j < 4; ++j)
                        bp[(((size_t)kb * (N / 16) + nb) * 16 + r) * 64 + n * 4 + j] = B[(size_t)(kb * 64 + r * 4 + j) * N + nb * 16 + n];
    std::vector<int32_t> c1(M * N), c2(M * N);
    auto ref = [&] {
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                int32_t s = 0;
                for (int k = 0; k < K; ++k) s += (int32_t)A[m * K + k] * B[k * N + n];
                c1[m * N + n] = s;
            }
        return (uint64_t)c1[7];
    };
    auto ext = [&] {
        TileScope tiles;
        for (int mb = 0; mb < M / 16; ++mb)
            for (int nb = 0; nb < N / 16; ++nb) {
                _tile_zero(0);
                for (int kb = 0; kb < K / 64; ++kb) {
                    _tile_loadd(1, A + (size_t)mb * 16 * K + kb * 64, K);
                    _tile_loadd(2, bp.data() + ((size_t)kb * (N / 16) + nb) * 16 * 64, 64);
                    _tile_dpbssd(0, 1, 2);                                   // TDPBSSD: int8 x int8 -> int32
                }
                _tile_stored(0, c2.data() + (size_t)mb * 16 * N + nb * 16, N * 4);
            }
        return (uint64_t)c2[7];
    };
    ref(); ext();
    return Result(c1 == c2, TimeMs(ref), TimeMs(ext), "64x256 * 256x64 int8 GEMM with TDPBSSD (a 16x16x64 block per instruction)");
}

LabResult TestAmxBf16()
{
    constexpr int M = 64, N = 64, K = 128;
    std::vector<float> af(M * K), bf(K * N);
    Rng r(33);
    for (auto& x : af) x = RoundBf16((float)((int)(r.next() % 2001) - 1000) / 1000.0f);
    for (auto& x : bf) x = RoundBf16((float)((int)(r.next() % 2001) - 1000) / 1000.0f);
    auto toBf = [](float f) { uint32_t x; std::memcpy(&x, &f, 4); return (uint16_t)(x >> 16); };   // already rounded
    std::vector<uint16_t> A(M * K), bp((size_t)K * N);
    for (int i = 0; i < M * K; ++i) A[i] = toBf(af[i]);
    for (int kb = 0; kb < K / 32; ++kb)
        for (int nb = 0; nb < N / 16; ++nb)
            for (int rr = 0; rr < 16; ++rr)
                for (int n = 0; n < 16; ++n)
                    for (int j = 0; j < 2; ++j)
                        bp[(((size_t)kb * (N / 16) + nb) * 16 + rr) * 32 + n * 2 + j] = toBf(bf[(size_t)(kb * 32 + rr * 2 + j) * N + nb * 16 + n]);
    std::vector<float> c1(M * N), c2(M * N);
    auto ref = [&] {
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                float s = 0;
                for (int k = 0; k < K; ++k) s += af[m * K + k] * bf[k * N + n];
                c1[m * N + n] = s;
            }
        return (uint64_t)std::bit_cast<uint32_t>(c1[3]);
    };
    auto ext = [&] {
        TileScope tiles;
        for (int mb = 0; mb < M / 16; ++mb)
            for (int nb = 0; nb < N / 16; ++nb) {
                _tile_zero(0);
                for (int kb = 0; kb < K / 32; ++kb) {
                    _tile_loadd(1, A.data() + (size_t)mb * 16 * K + kb * 32, K * 2);
                    _tile_loadd(2, bp.data() + ((size_t)kb * (N / 16) + nb) * 16 * 32, 64);
                    _tile_dpbf16ps(0, 1, 2);                                 // TDPBF16PS: bf16 pairs -> fp32
                }
                _tile_stored(0, c2.data() + (size_t)mb * 16 * N + nb * 16, N * 4);
            }
        return (uint64_t)std::bit_cast<uint32_t>(c2[3]);
    };
    ref(); ext();
    double worst = 0;
    for (int i = 0; i < M * N; ++i) worst = std::max(worst, (double)std::fabs(c1[i] - c2[i]));
    char note[128];
    std::snprintf(note, sizeof(note), "64x128 * 128x64 bfloat16 GEMM with TDPBF16PS, max abs error %.1e", worst);
    return Result(worst < 1e-3, TimeMs(ref), TimeMs(ext), note);
}

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------
const std::vector<LabTest> kTests = {
    { "Popcount",        "POPCNT",     "2007", "Counts set bits in one instruction.", "SWAR bit-twiddling",
      [](const CpuFeatures& f) { return f.popcnt; }, TestPopcnt },
    { "Leading zeros",   "LZCNT",      "2007", "Leading-zero count that is defined for 0 (unlike BSR).", "Binary search",
      [](const CpuFeatures& f) { return f.lzcnt; }, TestLzcnt },
    { "Bit iteration",   "BMI1",       "2013", "TZCNT + BLSR walk only the set bits.", "Test all 64 bits",
      [](const CpuFeatures& f) { return f.bmi1; }, TestBmi1 },
    { "Morton codes",    "BMI2",       "2013", "PDEP/PEXT scatter and gather bits by mask.", "Magic-number bit spreading",
      [](const CpuFeatures& f) { return f.bmi2; }, TestBmi2 },
    { "Bignum multiply", "ADX + MULX", "2014", "Two independent carry chains (CF and OF) for multi-precision maths.", "_umul128 + ADC",
      [](const CpuFeatures& f) { return f.adx && f.bmi2; }, TestAdx },
    { "Big-endian load", "MOVBE",      "2013", "Load with byte swap in one instruction.", "Byte shifts",
      [](const CpuFeatures& f) { return f.movbe; }, TestMovbe },
    { "CRC-32C",         "SSE4.2",     "2008", "Hardware Castagnoli CRC (iSCSI, ext4, Btrfs).", "Table lookup",
      [](const CpuFeatures& f) { return f.sse42; }, TestCrc32 },
    { "Bit-field extract", "SSE4a",    "2007", "AMD-only EXTRQ/INSERTQ on XMM registers.", "Shift + mask",
      [](const CpuFeatures& f) { return f.sse4a; }, TestSse4a },
    { "Vector rotate",   "XOP",        "2011", "AMD Bulldozer's rich integer extension (rotates, shuffles, MACs).", "Scalar rotate",
      [](const CpuFeatures& f) { return f.xop && f.sse41; }, TestXop },
    { "Carry-less multiply", "PCLMULQDQ", "2010", "GF(2) multiply for GCM and CRC folding.", "Shift-XOR loop",
      [](const CpuFeatures& f) { return f.pclmul && f.sse41; }, TestPclmul },
    { "AES-128",         "AES-NI",     "2010", "One AES round per instruction.", "Software AES",
      [](const CpuFeatures& f) { return f.aes && f.sse41; }, TestAesNi },
    { "SHA-256",         "SHA",        "2017", "SHA-256 rounds and message schedule in hardware.", "Portable SHA-256",
      [](const CpuFeatures& f) { return f.sha && f.sse41 && f.ssse3; }, TestShaNi },
    { "SHA-512",         "SHA-512",    "2024", "VEX-encoded SHA-512 rounds and message schedule in YMM.", "Portable SHA-512",
      [](const CpuFeatures& f) { return f.osAvx && f.sha512; }, TestSha512 },
    { "SM3 hash",        "SM3",        "2024", "Hardware SM3 message schedule and compression rounds.", "Portable SM3",
      [](const CpuFeatures& f) { return f.osAvx && f.sm3; }, TestSm3 },
    { "SM4 cipher",      "SM4",        "2024", "Four SM4 key-schedule or cipher rounds per instruction.", "Software SM4",
      [](const CpuFeatures& f) { return f.osAvx && f.sm4; }, TestSm4 },
    { "Half floats",     "F16C",       "2012", "Convert FP32 <-> FP16, 8 at a time.", "Bit-exact software conversion",
      [](const CpuFeatures& f) { return f.f16c && f.avx; }, TestF16c },
    { "Hardware RNG",    "RDRAND",     "2012", "On-chip DRBG random numbers.", "xorshift64",
      [](const CpuFeatures& f) { return f.rdrand; }, TestHwRandom<false> },
    { "Entropy source",  "RDSEED",     "2014", "Raw conditioned entropy for seeding.", "xorshift64",
      [](const CpuFeatures& f) { return f.rdseed; }, TestHwRandom<true> },
    { "Wide AES",        "VAES",       "2019", "AES rounds on 2 (ymm) or 4 (zmm) blocks per instruction.", "AES-NI",
      [](const CpuFeatures& f) { return f.vaes && f.aes && f.avx2; }, TestVaes },
    { "Wide CLMUL",      "VPCLMULQDQ", "2019", "Carry-less multiply on ymm/zmm.", "PCLMULQDQ",
      [](const CpuFeatures& f) { return f.vpclmul && f.pclmul && f.avx2 && f.sse41; }, TestVpclmul },
    { "Bit reverse",     "GFNI",       "2019", "Galois-field affine transforms: any 8x8 bit matrix per byte.", "Lookup table",
      [](const CpuFeatures& f) { return f.gfni && f.sse41; }, TestGfni },
    { "Int8 dot product", "AVX-VNNI",  "2021", "VEX-encoded VPDPBUSD for CPUs without AVX-512 (Alder/Raptor Lake, Zen 5).", "Scalar loop",
      [](const CpuFeatures& f) { return f.avxVnni && f.avx2; }, TestAvxVnni },
    { "Signed int8 dot", "AVX-VNNI-INT8", "2024", "VEX-encoded VPDPBSSD: signed x signed int8 dot product into int32.", "Scalar loop",
      [](const CpuFeatures& f) { return f.osAvx && f.avxVnniInt8; }, TestAvxVnniInt8 },
    { "Int16 dot product", "AVX-VNNI-INT16", "2024", "VEX-encoded VPDPWSUD: signed x unsigned int16 pairs into int32.", "Scalar loop",
      [](const CpuFeatures& f) { return f.osAvx && f.avxVnniInt16; }, TestAvxVnniInt16 },
    { "Int8 dot product", "AVX512-VNNI", "2019", "uint8 x int8 multiply-accumulate for inference.", "Scalar loop",
      [](const CpuFeatures& f) { return f.avx512vnni && f.avx512bw && f.avx512f; }, TestAvx512Vnni },
    { "BF16 dot product", "AVX512-BF16", "2020", "bfloat16 pair dot products into FP32.", "FP32 on rounded inputs",
      [](const CpuFeatures& f) { return f.avx512bf16 && f.avx512f; }, TestBf16 },
    { "FP16 arithmetic", "AVX512-FP16", "2023", "Native half-precision maths, 32 lanes per zmm.", "FP32/FP64 loop",
      [](const CpuFeatures& f) { return f.avx512fp16 && f.avx512bw && f.avx512f; }, TestFp16 },
    { "Vector popcount", "VPOPCNTDQ",  "2017", "Popcount on every 32/64-bit lane.", "Scalar POPCNT",
      [](const CpuFeatures& f) { return f.avx512vpopcntdq && f.avx512f && f.popcnt; }, TestVpopcnt },
    { "Byte popcount",   "BITALG",     "2019", "Popcount on every byte/word lane.", "SWAR per byte",
      [](const CpuFeatures& f) { return f.avx512bitalg && f.avx512bw && f.avx512f; }, TestBitalg },
    { "Stream compaction", "AVX-512F", "2017", "VPCOMPRESSD packs selected lanes together.", "Branchless scalar",
      [](const CpuFeatures& f) { return f.avx512f && f.popcnt; }, TestCompress },
    { "Conflict detection", "AVX-512CD", "2017", "Finds duplicate keys within a vector.", "Nested compare loop",
      [](const CpuFeatures& f) { return f.avx512cd && f.avx512f; }, TestConflict },
    { "52-bit MAC",      "AVX512-IFMA", "2018", "52-bit integer multiply-add using the FP multipliers.", "_umul128",
      [](const CpuFeatures& f) { return f.avx512ifma && f.avx512f; }, TestIfma },
    { "Byte permute",    "AVX512-VBMI", "2018", "Any-to-any byte shuffle across 64 bytes.", "Table lookup",
      [](const CpuFeatures& f) { return f.avx512vbmi && f.avx512bw && f.avx512f; }, TestVbmi },
    { "Int8 tile GEMM",  "AMX-INT8",   "2023", "Tile registers + a matrix-multiply unit: 16x16x64 int8 MACs per instruction.", "Triple loop",
      [](const CpuFeatures& f) { return f.amxTile && f.amxInt8; }, TestAmxInt8 },
    { "BF16 tile GEMM",  "AMX-BF16",   "2023", "Tile matrix multiply on bfloat16 pairs into FP32.", "Triple loop (FP32)",
      [](const CpuFeatures& f) { return f.amxTile && f.amxBf16; }, TestAmxBf16 },
};

} // namespace

const std::vector<LabTest>& LabTests() { return kTests; }
