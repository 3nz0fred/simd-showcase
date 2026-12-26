#pragma once
#include <cstdint>
#include <string>
#include "kernels/kernels.h"

// 256-bit mantissa normalized binary floating-point real (~77 decimal digits, eps ~ 1.7e-77).
// Value = (-1)^neg * (mantissa / 2^255) * 2^exp, where limb[3] is MSB and bit 63 of limb[3]
// is always 1 for non-zero values. Zero has all limbs == 0, exp == 0, neg == false.
// Zero heap allocations per arithmetic operation.
struct BigReal {
    uint64_t limb[4] = { 0, 0, 0, 0 };
    int32_t  exp = 0;
    bool     neg = false;

    constexpr BigReal() = default;
    static BigReal FromDouble(double v);
    static BigReal FromUInt64(uint64_t v);
    static BigReal FromString(const char* s);
    static BigReal FromString(const std::string& s) { return FromString(s.c_str()); }

    bool IsZero() const { return (limb[0] | limb[1] | limb[2] | limb[3]) == 0; }
    double ToDouble() const;
    double to_double() const { return ToDouble(); }
    std::string ToString(int digits = 40) const;

    BigReal operator-() const {
        BigReal r = *this;
        if (!r.IsZero()) r.neg = !r.neg;
        return r;
    }
    BigReal Abs() const {
        BigReal r = *this;
        r.neg = false;
        return r;
    }
};

BigReal operator+(const BigReal& a, const BigReal& b);
BigReal operator-(const BigReal& a, const BigReal& b);
BigReal operator*(const BigReal& a, const BigReal& b);
BigReal operator/(const BigReal& a, const BigReal& b);

inline BigReal& operator+=(BigReal& a, const BigReal& b) { a = a + b; return a; }
inline BigReal& operator-=(BigReal& a, const BigReal& b) { a = a - b; return a; }
inline BigReal& operator*=(BigReal& a, const BigReal& b) { a = a * b; return a; }
inline BigReal& operator/=(BigReal& a, const BigReal& b) { a = a / b; return a; }

int BigRealCmp(const BigReal& a, const BigReal& b);
inline bool operator==(const BigReal& a, const BigReal& b) { return BigRealCmp(a, b) == 0; }
inline bool operator!=(const BigReal& a, const BigReal& b) { return BigRealCmp(a, b) != 0; }
inline bool operator< (const BigReal& a, const BigReal& b) { return BigRealCmp(a, b) <  0; }
inline bool operator<=(const BigReal& a, const BigReal& b) { return BigRealCmp(a, b) <= 0; }
inline bool operator> (const BigReal& a, const BigReal& b) { return BigRealCmp(a, b) >  0; }
inline bool operator>=(const BigReal& a, const BigReal& b) { return BigRealCmp(a, b) >= 0; }

// Perturbation Mandelbrot kernels with explicit 256-bit center coordinates.
// `p.scale` is complex units per pixel (supports down to ~1e-300).
void kernel_perturb_big(const FractalParams& p, const BigReal& cx, const BigReal& cy,
                        int x0, int y0, int w, int h, uint16_t* iters);
void kernel_perturb_big_ex(const FractalParams& p, const FractalVariant& v,
                           const BigReal& cx, const BigReal& cy,
                           int x0, int y0, int w, int h, uint32_t* out);

// Optional high-precision view center hook for callers invoking kernel_perturb / kernel_perturb_ex
// through the standard KernelFn / KernelExFn function pointers.
void Perturb_SetViewCenter(double approxCx, double approxCy, const BigReal& exactCx, const BigReal& exactCy);
void Perturb_ClearViewCenter();
