#pragma once
// Bit-sliced Game of Life kernels (CPU). One bit per cell, 64 cells per uint64 word, torus wrap.
// The same adder-tree algorithm is instantiated three times, each in its own translation unit so the
// compiler flags (/arch:AVX2, /arch:AVX512) can never leak into the others:
//   life_scalar.cpp  - uint64_t words
//   life_avx2.cpp    - 256-bit vectors (4 words), VPAND/VPXOR/VPOR
//   life_avx512.cpp  - 512-bit vectors (8 words), VPTERNLOGQ folds 3-input logic into one instruction
// These headers include no STL on purpose (ODR safety between differently-compiled TUs).
#include <cstddef>
#include <cstdint>

namespace LifeK {

// Outer-totalistic rule: bit c of birth/survive set = a dead/live cell with c neighbours is alive next
// generation. `life` selects the cheaper hand-folded B3/S23 path.
struct Job {
    const uint64_t* cur = nullptr;
    uint64_t* next = nullptr;
    int wpr = 0;          // words per row; a multiple of 8
    int h = 0;            // rows
    uint32_t birth = 0, survive = 0;
    bool life = true;
};

// uint64 words of per-worker scratch needed by the Step* functions.
inline size_t ScratchWords(int wpr) { return (size_t)wpr * 12 + (size_t)wpr + 32; }

// Compute rows [y0, y1) of the next generation. Safe to call from several threads on disjoint row
// ranges (each with its own scratch).
using StepFn = void (*)(const Job&, int y0, int y1, uint64_t* scratch);
void StepScalar(const Job& j, int y0, int y1, uint64_t* scratch);
void StepAvx2(const Job& j, int y0, int y1, uint64_t* scratch);
void StepAvx512(const Job& j, int y0, int y1, uint64_t* scratch);

} // namespace LifeK
