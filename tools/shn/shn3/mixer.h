// Frozen: this reads files that begin with SHN3, as written until 27 December 2026. Only ../mixer.h changes.
// Binary context mixing on integers.
//
// Every binary decision is predicted by one adaptive probability per context. The
// predictions are combined by two small online-trained mixers and coded
// arithmetically. Encoder and decoder run the same code. There is no floating
// point in the coding path, so files decode the same on every machine.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <new>
#include <stdexcept>
#include <sys/mman.h>
#include <vector>

namespace shn3 {

// 65536 / (1 + exp(-x / 256)) for x in [-2048, 2047], interpolated from a table.
inline int squash(int x) {
  static constexpr int T[33] = {22,    36,    60,    98,    162,   267,   440,   724,   1179,  1921,  3108,
                                4972,  7812,  11955, 17625, 24743, 32768, 40793, 47911, 53581, 57724, 60564,
                                62428, 63615, 64357, 64812, 65096, 65269, 65374, 65438, 65476, 65500, 65514};
  x = std::clamp(x, -2048, 2047) + 2048;
  const int i = x >> 7, w = x & 127;
  return (T[i] * (128 - w) + T[i + 1] * w + 64) >> 7;
}

// The lowest x that squash takes to a probability of at least p / 4096, or 2047 if none does.
inline int stretch(int p) {
  static const std::array<int16_t, 4096> table = [] {
    std::array<int16_t, 4096> t{};
    for (int i = 0; i < 4096; ++i) {
      int low = -2048, high = 2047;
      while (low < high) {
        const int middle = (low + high + 4096) / 2 - 2048;
        if (squash(middle) >= i * 16)
          high = middle;
        else
          low = middle + 1;
      }
      t[size_t(i)] = int16_t(low);
    }
    return t;
  }();
  return table[size_t(p)];
}

class ArithmeticCoder {
public:
  ArithmeticCoder() : encoding_(true) {}
  ArithmeticCoder(const uint8_t *begin, const uint8_t *end) : encoding_(false), in_(begin), end_(end) {
    for (int i = 0; i < 4; ++i)
      code_ = code_ << 8 | next();
  }

  bool encoding() const { return encoding_; }

  // Codes a bit whose probability of being 1 is p / 65536. Decoding ignores the
  // argument and returns the bit.
  int code(int bit, int p) {
    const uint32_t middle = low_ + uint32_t(uint64_t(high_ - low_) * uint32_t(p) >> 16);
    if (!encoding_)
      bit = code_ <= middle;
    if (bit)
      high_ = middle;
    else
      low_ = middle + 1;
    while (!((low_ ^ high_) >> 24)) {
      if (encoding_)
        out_.push_back(uint8_t(high_ >> 24));
      else
        code_ = code_ << 8 | next();
      low_ <<= 8;
      high_ = high_ << 8 | 255;
    }
    return bit;
  }

  std::vector<uint8_t> finish() {
    // Enough of a value inside the interval. Missing bytes are read as zero.
    out_.push_back(uint8_t((low_ >> 24) + 1));
    return std::move(out_);
  }

private:
  // The decoder reads a few bytes ahead of what was written, and those are zero. Far past
  // the end every decision comes out as 1, so a file that was cut would never end.
  uint32_t next() {
    if (in_ < end_)
      return *in_++;
    if (++missing_ > 8)
      throw std::runtime_error("damaged file");
    return 0;
  }

  bool encoding_;
  uint32_t low_ = 0, high_ = 0xffffffff, code_ = 0;
  const uint8_t *in_ = nullptr, *end_ = nullptr;
  int missing_ = 0;
  std::vector<uint8_t> out_;
};

// Codes integers as sequences of binary decisions under a set of contexts.
class Mixer {
public:
  static constexpr int MAX_CONTEXTS = 12;
  static constexpr int KINDS = 20; // different sorts of symbols
  using Contexts = std::initializer_list<uint32_t>;

  explicit Mixer(ArithmeticCoder coder) : coder_(std::move(coder)), slots_(all_slots()) {
    chance_.fill(1);
    for (int visits = 0; visits < 256; ++visits)
      share_[visits] = (uint64_t(1) << 41) / uint64_t(2 * visits + 3) + 1;
    by_node_.assign(size_t(KINDS) * NODES, Weights());
    by_order_.assign(size_t(KINDS) * (MAX_CONTEXTS + 1), Weights());
  }

  // Codes nothing: every value comes back as an encoder would return it.
  static Mixer idle() {
    Mixer out;
    return out;
  }

  bool encoding() const { return coder_.encoding(); }
  std::vector<uint8_t> finish() { return coder_.finish(); }
  double bits(int kind) const { return spent_[kind] - std::log2(chance_[kind]); } // statistics only

  int flag(int kind, int bit, Contexts contexts) { return decide(kind, bit, 1, contexts); }

  // A pixel. Pictures are steadier than text, so probabilities settle further.
  int pixel(int kind, int bit, Contexts contexts) { return decide(kind, bit, 1, contexts, 250); }

  // What pixel() would do in the contexts of the last decision, if there was one. Its slots are at
  // hand, and if it left everything as it was the prediction is too. Most pixels lie in blank
  // paper and are of this sort.
  int again(int bit) {
    if (idle_)
      return bit;
    if (!last_.steady)
      return weigh(bit);
    bit = coder_.code(bit, last_.p);
    count(bit);
    if (bit == last_.bit)
      for (Weights *set : last_.sets)
        set->visits += set->visits < MOST_VISITS;
    else
      learn_from(bit);
    return bit;
  }

  // A value below 2^width, most significant bit first.
  int symbol(int kind, int value, int width, Contexts contexts) {
    if (idle_)
      return value;
    int node = 1;
    for (int i = width - 1; i >= 0; --i)
      node = node << 1 | decide(kind, value >> i & 1, node, contexts);
    return node - (1 << width);
  }

  // Any integer, cheapest near zero: sign, length of the magnitude, its bits.
  int number(int kind, int value, Contexts contexts) {
    if (idle_)
      return value;
    if (decide(kind, value == 0, 1, contexts))
      return 0;
    const int negative = decide(kind, value < 0, 2, contexts);
    const int magnitude = std::abs(value), side = negative << 8;
    int length = 0;
    while (length < 24 && decide(kind, magnitude >> (length + 1) != 0, side | (4 + length), contexts))
      ++length;
    int out = 1;
    for (int i = length - 1; i >= 0; --i) {
      // Low bits of long numbers are noise. They share one node per position.
      const int node = length - i <= 6 ? 1 << 10 | length << 7 | out : 1 << 16 | length << 5 | i;
      out = out << 1 | decide(kind, magnitude >> i & 1, side << 10 | node, contexts);
    }
    return negative ? -out : out;
  }

private:
  Mixer() : idle_(true) { chance_.fill(1); }

  static constexpr int SLOT_BITS = 23;
  static constexpr int INPUTS = 2 * MAX_CONTEXTS + 8; // one constant, and zeros up to a full vector
  static constexpr int NODES = 32;   // mixer sets per kind
  static constexpr int LIMIT = 60;   // visits after which a probability stops slowing down

  struct Slot {
    uint16_t p = 32768;
    uint8_t visits = 0, check = 0;
  };

  struct Free {
    void operator()(Slot *slots) const { std::free(slots); }
  };
  // In large pages of memory if the system has some: every bit reads slots all over the table.
  static std::unique_ptr<Slot[], Free> all_slots() {
    constexpr size_t COUNT = size_t(1) << SLOT_BITS, SIZE = COUNT * sizeof(Slot);
    std::unique_ptr<Slot[], Free> out(static_cast<Slot *>(std::aligned_alloc(size_t(1) << 21, SIZE)));
    if (!out)
      throw std::bad_alloc();
    madvise(out.get(), SIZE, MADV_HUGEPAGE);
    std::uninitialized_fill_n(out.get(), COUNT, Slot());
    return out;
  }

  struct alignas(32) Weights {
    std::array<int32_t, INPUTS> w;
    int visits = 0;
    Weights() {
      for (int i = 0; i < INPUTS; ++i)
        w[i] = i % 2 ? 0 : 65536 * 3 / 10; // start from the stretched inputs
    }
  };

  static_assert(INPUTS % 8 == 0);

  // The sum of all products, exact.
  static int64_t dot(const int32_t *a, const int32_t *b, int count) {
    __m256i sum = _mm256_setzero_si256();
    for (int i = 0; i < count; i += 8) {
      const __m256i x = _mm256_load_si256(reinterpret_cast<const __m256i *>(a + i)), y = _mm256_load_si256(reinterpret_cast<const __m256i *>(b + i));
      sum = _mm256_add_epi64(sum, _mm256_add_epi64(_mm256_mul_epi32(x, y), _mm256_mul_epi32(_mm256_srli_epi64(x, 32), _mm256_srli_epi64(y, 32))));
    }
    alignas(32) int64_t part[4];
    _mm256_store_si256(reinterpret_cast<__m256i *>(part), sum);
    return part[0] + part[1] + part[2] + part[3];
  }

  // w += (input * step + 2^17) >> 18, with products of 64 bits. The results fit 32. Says if any changed.
  static bool learn(int32_t *w, const int32_t *input, int32_t step, int count) {
    const __m256i by = _mm256_set1_epi64x(step), half = _mm256_set1_epi64x(1 << 17);
    __m256i changed = _mm256_setzero_si256();
    for (int i = 0; i < count; i += 8) {
      const __m256i x = _mm256_load_si256(reinterpret_cast<const __m256i *>(input + i));
      const __m256i even = _mm256_srli_epi64(_mm256_add_epi64(_mm256_mul_epi32(x, by), half), 18);
      const __m256i odd = _mm256_slli_epi64(_mm256_add_epi64(_mm256_mul_epi32(_mm256_srli_epi64(x, 32), by), half), 14);
      const __m256i by_now = _mm256_blend_epi32(even, odd, 0xAA);
      __m256i *at = reinterpret_cast<__m256i *>(w + i);
      _mm256_store_si256(at, _mm256_add_epi32(_mm256_load_si256(at), by_now));
      changed = _mm256_or_si256(changed, by_now);
    }
    return !_mm256_testz_si256(changed, changed);
  }

  int decide(int kind, int bit, uint32_t node, Contexts contexts, int limit = LIMIT) {
    if (idle_)
      return bit;
    auto &[slot, check, input, sets, guess, n, inputs, p, last_kind, last_depth, last_limit, last_bit, steady] = last_;
    last_kind = kind, last_limit = limit;
    last_depth = node < 16 ? int(node) : 16 + std::min(15, 32 - __builtin_clz(node) - 5);
    n = 0;
    for (uint32_t context : contexts) {
      uint64_t h = (uint64_t(context) << 32 | uint32_t(node * 0x9E3779B1u)) + uint64_t(kind * MAX_CONTEXTS + n + 1) * 0xD6E8FEB86659FD93u;
      h = (h ^ h >> 32) * 0xD6E8FEB86659FD93u;
      h = (h ^ h >> 32) * 0xD6E8FEB86659FD93u;
      slot[n] = &slots_[h >> (64 - SLOT_BITS)];
      _mm_prefetch(reinterpret_cast<const char *>(slot[n]), _MM_HINT_T0);
      check[n++] = uint8_t(h);
    }
    return weigh(bit);
  }

  // Predicts, codes and learns, once the slots are known.
  int weigh(int bit) {
    auto &[slot, check, input, sets, guess, n, inputs, p, kind, depth, limit, last_bit, steady] = last_;
    int order = 0;
    for (int i = 0; i < n; ++i) {
      Slot &s = *slot[i];
      if (s.check != check[i] || !s.visits) {
        s = Slot();
        s.check = check[i];
        input[2 * i] = input[2 * i + 1] = 0;
      } else {
        input[2 * i] = stretch(s.p >> 4);
        input[2 * i + 1] = (s.p - 32768) >> 4;
        order = i + 1;
      }
    }
    inputs = (2 * n + 8) & ~7;
    input[2 * n] = 256;
    std::fill(input.begin() + 2 * n + 1, input.begin() + inputs, 0);

    sets = {&by_node_[size_t(kind) * NODES + depth], &by_order_[size_t(kind) * (MAX_CONTEXTS + 1) + order]};
    for (int k = 0; k < 2; ++k)
      guess[k] = int(std::clamp<int64_t>(dot(sets[k]->w.data(), input.data(), inputs) >> 16, -2047, 2047));
    p = std::clamp(squash((guess[0] + guess[1]) / 2), 24, 65512);
    bit = coder_.code(bit, p);
    count(bit);
    learn_from(bit);
    return bit;
  }

  void count(int bit) { // statistics only
    double &chance = chance_[last_.kind];
    if (encoding() && (chance *= (bit ? last_.p : 65536 - last_.p) / 65536.0) < 1e-200)
      spent_[last_.kind] -= std::log2(chance), chance = 1;
  }

  // The last decision came out as <bit>.
  void learn_from(int bit) {
    Last &l = last_;
    l.bit = bit;
    bool changed = false;
    for (int k = 0; k < 2; ++k) {
      Weights &set = *l.sets[k];
      const int error = (bit << 16) - squash(l.guess[k]);
      const int slow = 1 + set.visits / 32;
      const int rate = 2 + 24 / slow; // fast first, then steady
      set.visits += set.visits < MOST_VISITS;
      changed |= learn(set.w.data(), l.input.data(), error * rate, l.inputs);
      changed |= slow <= 24;
    }
    for (int i = 0; i < l.n; ++i) {
      Slot &s = *l.slot[i];
      const Slot before = s;
      if (bit)
        s.p = uint16_t(s.p + ((65535 - s.p) * share_[s.visits] >> 40));
      else
        s.p = uint16_t(s.p - (s.p * share_[s.visits] >> 40));
      s.visits += s.visits < l.limit;
      changed |= s.p != before.p || s.visits != before.visits;
    }
    for (int i = 0; i < l.n; ++i) // another context of the same decision may have taken the slot
      changed |= l.slot[i]->check != l.check[i];
    l.steady = !changed;
  }

  static constexpr int MOST_VISITS = 1 << 20;
  struct Last { // what the last decision was made of
    std::array<Slot *, MAX_CONTEXTS> slot;
    std::array<uint8_t, MAX_CONTEXTS> check;
    alignas(32) std::array<int32_t, INPUTS> input;
    std::array<Weights *, 2> sets;
    std::array<int, 2> guess;
    int n = 0, inputs = 0, p = 0, kind = 0, depth = 0, limit = 0, bit = 0;
    bool steady = false;
  } last_;
  ArithmeticCoder coder_;
  std::unique_ptr<Slot[], Free> slots_;
  std::vector<Weights> by_node_, by_order_;
  std::array<uint64_t, 256> share_; // 2^40 times the part of the way that a probability goes, by visits
  std::array<double, KINDS> spent_{}, chance_; // bits, and the product of what is not in them yet
  bool idle_ = false;
};

} // namespace shn3
