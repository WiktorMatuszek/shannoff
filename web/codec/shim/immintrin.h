// Emscripten has AVX2 in terms of WebAssembly SIMD, but not the two bit moves of BMI2.
#pragma once
#include_next <immintrin.h>

#include <cstdint>

inline uint64_t _pdep_u64(uint64_t bits, uint64_t mask) {
  uint64_t out = 0;
  for (; mask; mask &= mask - 1, bits >>= 1)
    out |= bits & 1 ? mask & -mask : 0;
  return out;
}

inline uint64_t _pext_u64(uint64_t bits, uint64_t mask) {
  uint64_t out = 0;
  for (int at = 0; mask; mask &= mask - 1, ++at)
    out |= uint64_t((bits & mask & -mask) != 0) << at;
  return out;
}
