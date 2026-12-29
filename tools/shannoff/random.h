// The random numbers of NumPy's default_rng: PCG64, seeded through a SeedSequence. The grain of
// a page is drawn from them, and so are the pixels that a kernel is fitted to.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

extern "C" {
struct bitgen_t {
  void *state;
  uint64_t (*next_uint64)(void *);
  uint32_t (*next_uint32)(void *);
  double (*next_double)(void *);
  uint64_t (*next_raw)(void *);
};
// From the static library that NumPy ships for C programs.
void random_standard_normal_fill_f(bitgen_t *, std::ptrdiff_t, float *);
void random_bounded_uint64_fill(bitgen_t *, uint64_t offset, uint64_t range, std::ptrdiff_t count, bool masked, uint64_t *out);
}

class Random {
public:
  explicit Random(uint32_t seed) {
    std::array<uint32_t, 4> pool{};
    uint32_t hash = 0x43b0d7e5;
    const auto mixed = [&](uint32_t value) {
      value ^= hash, hash *= 0x931e8875, value *= hash;
      return value ^ value >> 16;
    };
    for (int i = 0; i < 4; ++i)
      pool[i] = mixed(i ? 0 : seed);
    for (int from = 0; from < 4; ++from)
      for (int to = 0; to < 4; ++to)
        if (from != to) {
          const uint32_t value = 0xca01f9ddu * pool[to] - 0x4973f715u * mixed(pool[from]);
          pool[to] = value ^ value >> 16;
        }
    std::array<uint64_t, 4> words{};
    hash = 0x8b51f9dd;
    for (int i = 0; i < 8; ++i) {
      uint32_t value = pool[i % 4] ^ hash;
      hash *= 0x58f38ded, value *= hash;
      words[i / 2] |= uint64_t(value ^ value >> 16) << 32 * (i % 2);
    }
    step_ = (Wide(words[2]) << 64 | words[3]) << 1 | 1;
    state_ = step_ + (Wide(words[0]) << 64 | words[1]);
    advance();
    source_ = {this, [](void *r) { return static_cast<Random *>(r)->next(); }, [](void *r) { return static_cast<Random *>(r)->half(); },
               [](void *r) { return double(static_cast<Random *>(r)->next() >> 11) * 0x1p-53; }, [](void *r) { return static_cast<Random *>(r)->next(); }};
  }
  Random(const Random &) = delete;

  void normal(float *out, size_t count) { random_standard_normal_fill_f(&source_, std::ptrdiff_t(count), out); }

  // Whole numbers below <end>, which is at least 1.
  void below(uint64_t end, int64_t *out, size_t count) {
    random_bounded_uint64_fill(&source_, 0, end - 1, std::ptrdiff_t(count), false, reinterpret_cast<uint64_t *>(out));
  }

private:
  using Wide = unsigned __int128;
  Wide state_, step_;
  uint32_t kept_ = 0;
  bool has_ = false;
  bitgen_t source_;

  void advance() { state_ = state_ * (Wide(2549297995355413924ull) << 64 | 4865540595714422341ull) + step_; }
  uint64_t next() {
    advance();
    const uint64_t value = uint64_t(state_ >> 64) ^ uint64_t(state_);
    const int turn = int(state_ >> 122);
    return value >> turn | value << (-turn & 63);
  }
  uint32_t half() {
    if (has_)
      return has_ = false, kept_;
    const uint64_t value = next();
    has_ = true, kept_ = uint32_t(value >> 32);
    return uint32_t(value);
  }
};
