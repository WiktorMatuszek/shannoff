// Binary context mixing on integers. The idea, to add up predictions as logarithms of odds and to
// learn their weights, is that of Matt Mahoney's PAQ.
//
// Every context of a binary decision has a slot with a probability and the latest bits seen
// there. A second probability belongs to those bits. Both, for all contexts, go into a few
// small mixers that learn as they go, each chosen by something else. One more mixer weighs
// their results, and a last table corrects what comes out. Encoder and decoder run the same
// code. There is no floating point in the coding path, so files decode the same on every machine.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <new>
#include <stdexcept>
#include <sys/mman.h>
#include <vector>

namespace shn {

// 65536 / (1 + exp(-x / 256)) for x in [-2048, 2047], interpolated from a table.
constexpr int squash(int x) {
  constexpr int T[33] = {22,    36,    60,    98,    162,   267,   440,   724,   1179,  1921,  3108,
                                4972,  7812,  11955, 17625, 24743, 32768, 40793, 47911, 53581, 57724, 60564,
                                62428, 63615, 64357, 64812, 65096, 65269, 65374, 65438, 65476, 65500, 65514};
  x = std::clamp(x, -2048, 2047) + 2048;
  const int i = x >> 7, w = x & 127;
  return (T[i] * (128 - w) + T[i + 1] * w + 64) >> 7;
}

// The lowest x that squash takes to a probability of at least p / 4096, or 2047 if none does.
constexpr int stretch(int p) {
  int low = -2048, high = 2047;
  while (low < high) {
    const int middle = (low + high + 4096) / 2 - 2048;
    if (squash(middle) >= p * 16)
      high = middle;
    else
      low = middle + 1;
  }
  return low;
}
inline constexpr std::array<int16_t, 4096> STRETCHED = [] {
  std::array<int16_t, 4096> t{};
  for (int p = 0; p < 4096; ++p)
    t[size_t(p)] = int16_t(stretch(p));
  return t;
}();

inline constexpr std::array<uint16_t, 4096> SQUASHED = [] {
  std::array<uint16_t, 4096> t{};
  for (int x = -2048; x < 2048; ++x)
    t[size_t(x + 2048)] = uint16_t(squash(x));
  return t;
}();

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
  static constexpr int MAX_CONTEXTS = 16;
  static constexpr int SELECTS = 1024; // mixer sets a caller can choose between
  static constexpr int MOST_SETS = 7;
  static constexpr int KINDS = 20; // different sorts of symbols
  using Contexts = std::initializer_list<uint32_t>;

  explicit Mixer(ArithmeticCoder coder) : coder_(std::move(coder)), slots_(all_slots()) {
    chance_.fill(1);
    for (int visits = 0; visits < 256; ++visits)
      share_[visits] = uint16_t((1 << 17) / (2 * visits + 3));
    for (int visits = 0; visits < SLOW; ++visits)
      rate_[visits] = uint8_t(R0 + R1 / (1 + visits / R2)); // fast first, then steady
    by_node_.assign(size_t(KINDS) * NODES, Weights());
    by_order_.assign(size_t(KINDS) * (MAX_CONTEXTS + 1), Weights());
    by_known_.assign(size_t(KINDS) * 256, Weights());
    by_first_.assign(size_t(KINDS) * 256, Weights());
    by_select_.assign(size_t(KINDS) * SELECTS, Weights());
    top_.assign(size_t(KINDS) * NODES, Top());
  }

  // Codes nothing: every value comes back as an encoder would return it.
  static Mixer idle() {
    Mixer out;
    return out;
  }

  bool encoding() const { return coder_.encoding(); }
  std::vector<uint8_t> finish() { return coder_.finish(); }
  double bits(int kind) const { return spent_[kind] - std::log2(chance_[kind]); } // statistics only

  using Selects = std::initializer_list<uint32_t>;

  int flag(int kind, int bit, Contexts contexts) { return decide(kind, bit, 1, contexts); }

  // symbol() with the extra sets of weights that pixel() below can take.
  int symbol(int kind, int value, int width, Contexts contexts, Selects select) {
    select_ = select.begin(), selects_ = int(select.size()); // for every bit of the symbol
    value = symbol(kind, value, width, contexts);
    selects_ = 0;
    return value;
  }

  // A pixel. Pictures are steadier than text, so probabilities settle further. With up to three
  // more sets of weights, chosen by numbers below SELECTS / 4.
  int pixel(int kind, int bit, Contexts contexts, std::initializer_list<uint32_t> select) {
    select_ = select.begin(), selects_ = int(select.size());
    bit = decide(kind, bit, 1, contexts, 250);
    selects_ = 0;
    return bit;
  }

  // Most pixels are as good as certain from what is next to them. One table with a slot for each
  // surrounding knows them, and they never see the mixer.
  struct Sure {
    uint32_t state = 1u << 31; // 22 bits of probability, 10 of visits
    bool sure() const { return (state & 1023) >= 60 && (state < 1u << 25 || state > ~(1u << 25)); } // 1 in 128, or less
    void learn(int bit) {
      const uint32_t visits = state & 1023, p = state >> 10, part = PARTS[visits];
      const uint32_t now = bit ? p + uint32_t(uint64_t(0x3FFFFF - p) * part >> 16) : p - uint32_t(uint64_t(p) * part >> 16);
      state = now << 10 | (visits + (visits < 1023));
    }
  };
  static constexpr auto PARTS = [] {
    std::array<uint32_t, 1024> t{};
    for (uint32_t i = 0; i < 1024; ++i)
      t[i] = (2u << 16) / (2 * i + 3);
    return t;
  }();
  Sure &sure(int table, uint32_t context) { return sure_[size_t(table) << 20 | (context & 0xFFFFF)]; }
  int code_sure(int kind, Sure &s, int bit) {
    if (idle_)
      return bit;
    const int p = std::clamp<int>(int(s.state >> 16), 3, 65533);
    bit = coder_.code(bit, p);
    count(bit, kind, p);
    s.learn(bit);
    return bit;
  }

  // What pixel() would do in the contexts of the last decision, if there was one. Its slots are at
  // hand, and if it left everything as it was the prediction is too. Most pixels lie in blank
  // paper and are of this sort.
  int again(int bit) {
    if (idle_)
      return bit;
    learn_owed();
    if (!last_->steady)
      return weigh(bit);
    bit = coder_.code(bit, last_->p_all);
    count(bit, last_->kind, last_->p_all);
    if (bit != last_->bit)
      learn_from(bit);
    return bit;
  }

  // A value below 2^width, most significant bit first.
  int symbol(int kind, int value, int width, Contexts contexts) {
    if (idle_)
      return value;
    int node = 1;
    for (int i = width - 1, place = 0; i >= 0; --i) {
      if ((width - 1 - i) % 3 == 0)
        aim(kind, uint32_t(node), contexts), place = 1;
      const int bit = decide_at(kind, value >> i & 1, uint32_t(node), uint32_t(place));
      node = node << 1 | bit, place = place << 1 | bit;
    }
    return node - (1 << width);
  }

  // Any integer, cheapest near zero: sign, length of the magnitude, its bits.
  int number(int kind, int value, Contexts contexts) {
    if (idle_)
      return value;
    aim(kind, 0, contexts);
    if (decide_at(kind, value == 0, 1, 0))
      return 0;
    const int negative = decide_at(kind, value < 0, 2, 1);
    const int magnitude = std::abs(value), side = negative << 8;
    int length = 0;
    for (; length < 24; ++length) {
      if (length == 0 || length % 8 == 3)
        length ? aim(kind, uint32_t(side | (4 + length)), contexts) : void();
      const uint32_t node = uint32_t(side | (4 + length));
      if (!decide_at(kind, magnitude >> (length + 1) != 0, node, length < 3 ? uint32_t(2 + length + 3 * negative) : uint32_t((length - 3) & 7)))
        break;
    }
    int out = 1;
    for (int i = length - 1, place = 0, at = 0; i >= 0; --i, ++at) {
      // Low bits of long numbers are noise. They share one node per position.
      const uint32_t node = uint32_t(side << 10 | (length - i <= 6 ? 1 << 10 | length << 7 | out : 1 << 16 | length << 5 | i));
      if (at % 3 == 0 || at >= 6)
        aim(kind, node, contexts), place = 1;
      const int bit = decide_at(kind, magnitude >> i & 1, node, uint32_t(place));
      out = out << 1 | bit, place = place << 1 | bit;
    }
    return negative ? -out : out;
  }

private:
  Mixer() : idle_(true) { chance_.fill(1); }

  static constexpr int SLOT_BITS = 23;
  static constexpr int INPUTS = (3 * MAX_CONTEXTS + 1 + 15) & ~15; // one constant, and zeros up to a full vector
  static constexpr int PASTS = 128;       // different pasts of a slot
  static constexpr int R0 = 2, R1 = 12, R2 = 32, SLOW = R1 * R2; // weights learn fast at first
  static constexpr int TOP_RATE = 6, FIX_RATE = 6, GUIDE_RATE = 6;
  static constexpr int UNIT = 15; // bits of a weight behind the point
  static constexpr int NODES = 32;   // mixer sets per kind
  static constexpr int LIMIT = 60;   // visits after which a probability stops slowing down

  struct alignas(8) Slot {
    uint16_t p = 32768, visits = 0;
    uint16_t past = 1; // the latest bits seen here, under a leading 1
    uint16_t check = 0;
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
    std::array<int16_t, INPUTS> w;
    int visits = 0;
    Weights() {
      for (int i = 0; i < INPUTS; ++i)
        w[i] = i % 3 == 0 ? 6000 : i % 3 == 2 ? 3500 : 0;
    }
  };

  static_assert(INPUTS % 16 == 0);
  std::vector<uint16_t> guide_ = std::vector<uint16_t>(size_t(KINDS) * MAX_CONTEXTS * PASTS * 2, 32768);

  // The sum of all products.
  static int dot(const int16_t *a, const int16_t *b, int count) {
    __m256i sum = _mm256_setzero_si256();
    for (int i = 0; i < count; i += 16)
      sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_load_si256(reinterpret_cast<const __m256i *>(a + i)), _mm256_load_si256(reinterpret_cast<const __m256i *>(b + i))));
    __m128i half = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    half = _mm_add_epi32(half, _mm_shuffle_epi32(half, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(half, _mm_shuffle_epi32(half, 0xB1)));
  }

  // w += input * step / 2^15, rounded. Says if any changed.
  static bool learn(int16_t *w, const int16_t *input, int step, int count) {
    const __m256i by = _mm256_set1_epi16(int16_t(std::clamp(step, -32767, 32767)));
    __m256i changed = _mm256_setzero_si256();
    for (int i = 0; i < count; i += 16) {
      const __m256i by_now = _mm256_mulhrs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i *>(input + i)), by);
      __m256i *at = reinterpret_cast<__m256i *>(w + i);
      _mm256_store_si256(at, _mm256_adds_epi16(_mm256_load_si256(at), by_now));
      changed = _mm256_or_si256(changed, by_now);
    }
    return !_mm256_testz_si256(changed, changed);
  }

  // Finds the slots for a group of decisions: a line of memory for each context, eight slots long.
  // While they are on their way from memory, the decision before is learned from.
  void aim(int kind, uint32_t group, Contexts contexts) {
    Last &l = lasts_[last_ == lasts_];
    int n = 0;
    uint64_t salt = (uint64_t(group) << 9 | uint64_t(kind) << 4) * 0xD6E8FEB86659FD93u;
    for (uint32_t context : contexts) {
      uint64_t h = (context + salt) * 0x9E3779B97F4A7C15u;
      h = (h ^ h >> 32) * 0xD6E8FEB86659FD93u;
      salt += 0xA0761D6478BD642Fu;
      l.first[n] = &slots_[h >> (64 - SLOT_BITS)];
      _mm_prefetch(reinterpret_cast<const char *>(l.first[n]), _MM_HINT_T0);
      l.check[n++] = uint16_t(h >> 8);
    }
    l.n = n;
    learn_owed();
    last_ = &l;
  }

  void learn_owed() {
    if (owed_)
      learn_from(last_->bit);
    owed_ = false;
  }

  // One decision of the group, number <place> below 8.
  int decide_at(int kind, int bit, uint32_t node, uint32_t place, int limit = LIMIT) {
    learn_owed();
    Last &l = *last_;
    l.kind = kind, l.limit = limit, l.selects = selects_;
    for (int k = 0; k < selects_; ++k)
      l.chosen[k] = &by_select_[size_t(kind) * SELECTS + size_t(k) * (SELECTS / 4) + select_[k] % (SELECTS / 4)];
    l.depth = node < 16 ? int(node) : 16 + std::min(15, 32 - __builtin_clz(node) - 5);
    for (int i = 0; i < l.n; ++i)
      l.slot[i] = reinterpret_cast<Slot *>(reinterpret_cast<uintptr_t>(l.first[i]) ^ place * sizeof(Slot));
    return weigh(bit);
  }

  int decide(int kind, int bit, uint32_t node, Contexts contexts, int limit = LIMIT) {
    if (idle_)
      return bit;
    aim(kind, node >> 3, contexts);
    return decide_at(kind, bit, node, node & 7, limit);
  }

  // Predicts, codes and learns, once the slots are known.
  int weigh(int bit) {
    Last &l = *last_;
    const int n = l.n, kind = l.kind;
    uint32_t seen = 0;
    uint16_t *guide = &guide_[size_t(kind) * MAX_CONTEXTS * PASTS * 2];
    for (int i = 0; i < n; ++i, guide += PASTS * 2) {
      const Slot s = *l.slot[i];
      const bool mine = s.check == l.check[i];
      seen |= uint32_t(mine) << i;
      l.p[i] = mine ? s.p : 32768, l.visits[i] = mine ? s.visits : 0, l.past[i] = mine ? s.past : 1;
      l.guide[i] = guide + l.past[i] * 2 + (l.visits[i] > 20);
      l.input[3 * i] = stretch_(l.p[i]), l.input[3 * i + 1] = int16_t((l.p[i] - 32768) >> 4);
      l.input[3 * i + 2] = stretch_(*l.guide[i]);
    }
    l.inputs = (3 * n + 16) & ~15;
    l.input[3 * n] = 256;
    std::fill(l.input.begin() + 3 * n + 1, l.input.begin() + l.inputs, int16_t(0));

    static constexpr auto KNOWN = [] {
      std::array<uint8_t, 256> t{};
      for (int v = 0; v < 256; ++v)
        t[size_t(v)] = uint8_t((v > 0) + (v > 3) + (v > 20));
      return t;
    }();
    int known = 0, sign = 0;
    for (int i = 0, most = std::min(n, 4); i < most; ++i) {
      known |= KNOWN[l.visits[n - most + i]] << 2 * i;
      sign |= (seen >> i & 1 ? 3 - 2 * (l.p[i] < 8192) - (l.p[i] > 57344) : 0) << 2 * i;
    }
    const int order = seen ? 32 - __builtin_clz(seen) : 0;
    l.sets[0] = &by_known_[size_t(kind) * 256 + known], l.sets[1] = &by_first_[size_t(kind) * 256 + sign], l.nsets = 2;
    if (l.selects < 2) // where only one node is ever used
      l.sets[2] = &by_node_[size_t(kind) * NODES + l.depth], l.sets[3] = &by_order_[size_t(kind) * (MAX_CONTEXTS + 1) + order], l.nsets = 4;
    for (int k = 0; k < l.selects; ++k)
      l.sets[l.nsets++] = l.chosen[k];
    l.top = &top_[size_t(kind) * NODES + l.depth];
    int64_t sum = 0;
    for (int k = 0; k < l.nsets; ++k) {
      l.guess[k] = std::clamp(dot(l.sets[k]->w.data(), l.input.data(), l.inputs) >> UNIT, -2047, 2047);
      sum += int64_t(l.top->w[k]) * l.guess[k];
    }
    static constexpr int PART[MOST_SETS + 1] = {0, 1024, 512, 341, 256, 205, 171, 146}; // of 1024
    l.mix = int(std::clamp<int64_t>(sum * PART[l.nsets] >> 24, -2047, 2047));
    // What came out so far where the mix said this, by kind, and by the closest context.
    const int place = (l.mix + 2048) * 32, at = place >> 12, w = place & 4095;
    uint16_t *row[2] = {&fix_[(size_t(kind) * NODES + l.depth) * 33 + at], &fix_[(size_t(KINDS) * NODES + (l.check[n > 1 ? 1 : 0] & 255) + 256 * kind) * 33 + at]};
    int fixed = 0;
    for (int k = 0; k < 2; ++k)
      fixed += (row[k][0] * (4096 - w) + row[k][1] * w) >> 12, l.fix[k] = row[k] + (w > 2047);
    l.p_all = std::clamp((SQUASHED[size_t(l.mix + 2048)] + fixed / 2) / 2, 24, 65512);
    bit = coder_.code(bit, l.p_all);
    count(bit, last_->kind, last_->p_all);
    l.bit = bit, owed_ = true;
    return bit;
  }

  void count(int bit, int kind, int p) { // statistics only
    double &chance = chance_[kind];
    if (encoding() && (chance *= (bit ? p : 65536 - p) / 65536.0) < 1e-200)
      spent_[kind] -= std::log2(chance), chance = 1;
  }

  // The last decision came out as <bit>.
  void learn_from(int bit) {
    Last &l = *last_;
    const int goal = bit ? 65535 : 0;
    l.bit = bit;
    for (uint16_t *f : l.fix)
      *f = uint16_t(*f + ((goal - *f) >> FIX_RATE));
    bool changed = false;
    const int error = (bit << 16) - SQUASHED[size_t(l.mix + 2048)];
    for (int k = 0; k < l.nsets; ++k) {
      l.top->w[k] = std::clamp(l.top->w[k] + int(int64_t(l.guess[k]) * error * TOP_RATE >> 20), -(1 << 20), 1 << 20);
      Weights &set = *l.sets[k];
      const int rate = set.visits < SLOW ? rate_[set.visits] : R0;
      changed |= set.visits < SLOW;
      set.visits += set.visits < SLOW;
      changed |= learn(set.w.data(), l.input.data(), (((bit << 16) - SQUASHED[size_t(l.guess[k] + 2048)]) * rate) >> (19 - UNIT), l.inputs);
    }
    alignas(32) std::array<uint16_t, MAX_CONTEXTS> share{};
    for (int i = 0; i < l.n; ++i) {
      share[i] = share_[l.visits[i]];
      *l.guide[i] = uint16_t(*l.guide[i] + ((goal - *l.guide[i]) >> GUIDE_RATE));
    }
    // All slots at once: the probability goes a part of the way, the past gets one bit longer.
    const auto load = [](const std::array<uint16_t, MAX_CONTEXTS> &a) { return _mm256_load_si256(reinterpret_cast<const __m256i *>(a.data())); };
    const __m256i flip = _mm256_set1_epi16(bit ? -1 : 0), one = _mm256_set1_epi16(1), p = load(l.p), visits = load(l.visits), past = load(l.past);
    const __m256i miss = _mm256_xor_si256(p, flip), left = _mm256_sub_epi16(miss, _mm256_mulhi_epu16(miss, load(share)));
    const __m256i longer = _mm256_or_si256(_mm256_slli_epi16(past, 1), _mm256_and_si256(flip, one));
    const __m256i full = _mm256_cmpgt_epi16(longer, _mm256_set1_epi16(PASTS - 1));
    const __m256i cut = _mm256_or_si256(_mm256_and_si256(longer, _mm256_set1_epi16(PASTS / 2 - 1)), _mm256_set1_epi16(PASTS / 2));
    const __m256i new_p = _mm256_xor_si256(left, flip), new_past = _mm256_blendv_epi8(longer, cut, full);
    const __m256i new_visits = _mm256_sub_epi16(visits, _mm256_cmpgt_epi16(_mm256_set1_epi16(int16_t(l.limit)), visits));
    const __m256i same = _mm256_and_si256(_mm256_cmpeq_epi16(p, new_p), _mm256_and_si256(_mm256_cmpeq_epi16(visits, new_visits), _mm256_cmpeq_epi16(past, new_past)));
    const uint32_t used = l.n < 16 ? (1u << 2 * l.n) - 1 : ~0u;
    changed |= (~uint32_t(_mm256_movemask_epi8(same)) & used) != 0;
    // From four rows of numbers to slots of four numbers each.
    const __m256i check = load(l.check), pv0 = _mm256_unpacklo_epi16(new_p, new_visits), pv1 = _mm256_unpackhi_epi16(new_p, new_visits), hc0 = _mm256_unpacklo_epi16(new_past, check), hc1 = _mm256_unpackhi_epi16(new_past, check);
    const __m256i four[4] = {_mm256_unpacklo_epi32(pv0, hc0), _mm256_unpackhi_epi32(pv0, hc0), _mm256_unpacklo_epi32(pv1, hc1), _mm256_unpackhi_epi32(pv1, hc1)};
    alignas(32) uint64_t out[16];
    for (int i = 0; i < 4; ++i) {
      _mm_store_si128(reinterpret_cast<__m128i *>(out + 2 * i), _mm256_castsi256_si128(four[i]));
      _mm_store_si128(reinterpret_cast<__m128i *>(out + 8 + 2 * i), _mm256_extracti128_si256(four[i], 1));
    }
    for (int i = 0; i < l.n; ++i)
      std::memcpy(static_cast<void *>(l.slot[i]), out + i, 8);
    for (int i = 0; changed == false && i < l.n; ++i) // another context of the same decision may have taken the slot
      changed |= l.slot[i]->check != l.check[i];
    l.steady = !changed;
  }

  static int16_t stretch_(uint16_t p) { return STRETCHED[p >> 4]; }

  std::vector<uint16_t> fix_ = [] {
    std::vector<uint16_t> t((size_t(KINDS) * NODES + 256 * (KINDS + 1)) * 33);
    for (size_t i = 0; i < t.size(); ++i)
      t[i] = uint16_t(std::min(65535, squash((int(i % 33) - 16) * 128)));
    return t;
  }();
  struct Top { std::array<int32_t, MOST_SETS> w{16384, 16384, 16384, 16384, 16384, 16384, 16384}; };
  struct Last { // what the last decision was made of
    alignas(32) std::array<int16_t, INPUTS> input{};
    alignas(32) std::array<uint16_t, MAX_CONTEXTS> p{}, visits{}, past{}; // of the slots, before
    std::array<Slot *, MAX_CONTEXTS> slot{}, first{};
    std::array<uint16_t *, MAX_CONTEXTS> guide{};
    alignas(32) std::array<uint16_t, MAX_CONTEXTS> check{};
    std::array<Weights *, MOST_SETS> sets{}, chosen{};
    std::array<int, MOST_SETS> guess{};
    std::array<uint16_t *, 2> fix{};
    Top *top = nullptr;
    int n = 0, inputs = 0, nsets = 0, selects = 0, mix = 0, p_all = 0, kind = 0, depth = 0, limit = 0, bit = 0;
    bool steady = false;
  } lasts_[2], *last_ = lasts_;
  bool owed_ = false; // the last decision was not learned from yet
  ArithmeticCoder coder_;
  std::unique_ptr<Slot[], Free> slots_;
  std::vector<Weights> by_node_, by_order_, by_known_, by_first_, by_select_;
  const uint32_t *select_ = nullptr;
  int selects_ = 0;
  std::vector<Top> top_;
  std::array<uint8_t, SLOW> rate_{};
  std::array<uint16_t, 256> share_{}; // 2^16 times the part of the way that a probability goes, by visits
  std::array<double, KINDS> spent_{}, chance_; // bits, and the product of what is not in them yet
  bool idle_ = false;
  std::vector<Sure> sure_ = std::vector<Sure>(size_t(3) << 20);
};

} // namespace shn
