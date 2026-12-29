// JPEG 2000 for the layers of scanned pages, row by row.
//
// Such a layer is as large as the page and has 15 kB: nearly all of it is zero. OpenJPEG
// unpacks it into arrays of 100 MB and goes through them many times. Here every level of the
// transform hands its rows to the next one, so that all work stays in the cache, and empty
// blocks cost nothing. The sums are those of OpenJPEG 2.5 in the same order, so the pixels
// are the same to the bit.
//
// Only one kind of file is read, the one the Internet Archive writes: one tile, three
// components of 8 bits, the 9/7 transform, blocks of 64 x 64, one layer, no extras. For all
// others the constructor throws Unsupported.
//
// Compile without fused multiply-add (-ffp-contract=off): OpenJPEG has none.
#pragma once

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace jp2 {

struct Unsupported {};
inline void need(bool so) {
  if (!so)
    throw Unsupported();
}

// ---- the arithmetic decoder of blocks ----

struct State {
  uint16_t odds;
  uint8_t next_likely, next_other, turn;
};
inline constexpr State STATES[47] = {
    {0x5601, 1, 1, 1},   {0x3401, 2, 6, 0},   {0x1801, 3, 9, 0},   {0x0AC1, 4, 12, 0},  {0x0521, 5, 29, 0},  {0x0221, 38, 33, 0}, {0x5601, 7, 6, 1},   {0x5401, 8, 14, 0},
    {0x4801, 9, 14, 0},  {0x3801, 10, 14, 0}, {0x3001, 11, 17, 0}, {0x2401, 12, 18, 0}, {0x1C01, 13, 20, 0}, {0x1601, 29, 21, 0}, {0x5601, 15, 14, 1}, {0x5401, 16, 14, 0},
    {0x5101, 17, 15, 0}, {0x4801, 18, 16, 0}, {0x3801, 19, 17, 0}, {0x3401, 20, 18, 0}, {0x3001, 21, 19, 0}, {0x2801, 22, 19, 0}, {0x2401, 23, 20, 0}, {0x2201, 24, 21, 0},
    {0x1C01, 25, 22, 0}, {0x1801, 26, 23, 0}, {0x1601, 27, 24, 0}, {0x1401, 28, 25, 0}, {0x1201, 29, 26, 0}, {0x1101, 30, 27, 0}, {0x0AC1, 31, 28, 0}, {0x09C1, 32, 29, 0},
    {0x08A1, 33, 30, 0}, {0x0521, 34, 31, 0}, {0x0441, 35, 32, 0}, {0x02A1, 36, 33, 0}, {0x0221, 37, 34, 0}, {0x0141, 38, 35, 0}, {0x0111, 39, 36, 0}, {0x0085, 40, 37, 0},
    {0x0049, 41, 38, 0}, {0x0025, 42, 39, 0}, {0x0015, 43, 40, 0}, {0x0009, 44, 41, 0}, {0x0005, 45, 42, 0}, {0x0001, 45, 43, 0}, {0x5601, 46, 46, 0}};

class Coder {
public:
  // The data must be followed by two bytes 0xFF.
  explicit Coder(const uint8_t *data) : at_(data) {
    state_[0] = 4, state_[RUN] = 3, state_[EVEN] = 46;
    c_ = uint32_t(*at_) << 16;
    more();
    c_ <<= 7, left_ -= 7;
  }
  static constexpr int SIGN = 9, REFINE = 14, RUN = 17, EVEN = 18;

  int bit(int context) {
    uint8_t &state = state_[context], &likely = likely_[context];
    const State &s = STATES[state];
    int out = likely;
    a_ -= s.odds;
    if ((c_ >> 16) < s.odds) {
      const bool swapped = a_ < s.odds;
      a_ = s.odds;
      if (swapped)
        state = s.next_likely;
      else
        out ^= 1, likely ^= s.turn, state = s.next_other;
    } else {
      c_ -= uint32_t(s.odds) << 16;
      if (a_ & 0x8000)
        return out;
      if (a_ < s.odds)
        out ^= 1, likely ^= s.turn, state = s.next_other;
      else
        state = s.next_likely;
    }
    do {
      if (!left_)
        more();
      a_ <<= 1, c_ <<= 1, --left_;
    } while (a_ < 0x8000);
    return out;
  }

private:
  void more() {
    if (*at_ != 0xFF) {
      c_ += uint32_t(*++at_) << 8, left_ = 8;
    } else if (at_[1] > 0x8F) {
      c_ += 0xFF00, left_ = 8;
    } else {
      c_ += uint32_t(*++at_) << 9, left_ = 7;
    }
  }
  const uint8_t *at_;
  uint32_t c_ = 0, a_ = 0x8000;
  int left_ = 0;
  std::array<uint8_t, 19> state_{}, likely_{};
};

// ---- a block of 64 x 64 numbers ----

enum Band { LL, HL, LH, HH };

// Contexts by the 3 x 3 pixels around a number: which of them are not zero.
struct Contexts {
  uint8_t zero[4][512];
  Contexts() {
    for (int band = 0; band < 4; ++band)
      for (int n = 0; n < 512; ++n) {
        const auto on = [&](int i) { return n >> i & 1; };
        int h = on(3) + on(5), v = on(1) + on(7);
        const int d = on(0) + on(2) + on(6) + on(8);
        if (band == HL)
          std::swap(h, v);
        if (band == HH)
          zero[band][n] = d >= 3 ? 8 : d == 2 ? (h + v ? 7 : 6) : d == 1 ? 3 + std::min(h + v, 2) : std::min(h + v, 2);
        else
          zero[band][n] = h == 2 ? 8 : h == 1 ? (v ? 7 : d ? 6 : 5) : v ? 2 + v : std::min(d, 2);
      }
  }
};

// Decodes into doubled whole numbers with the half that stands for the bits left out.
class Block {
public:
  Block(int width, int height, Band band) : width_(width), height_(height) {
    static const Contexts contexts;
    zero_ = contexts.zero[band];
  }

  void decode(const uint8_t *data, int planes, int passes, int32_t *out) {
    out_ = out;
    Coder coder(data);
    for (int kind = 2; passes-- && planes >= 1; kind = (kind + 1) % 3) {
      one_ = 1 << planes;
      if (kind == 0)
        spread(coder);
      else if (kind == 1)
        refine(coder);
      else
        rest(coder), done_ = {}, --planes;
    }
  }

private:
  static uint64_t around(uint64_t row) { return row | row << 1 | row >> 1; }
  static unsigned three(uint64_t row, int x) { return unsigned(x ? row >> (x - 1) : row << 1) & 7; }
  unsigned near(int x, int y) const { return three(on_[y], x) | three(on_[y + 1], x) << 3 | three(on_[y + 2], x) << 6; }

  void sign(Coder &coder, int x, int y) { // the number has just been found not to be zero
    const auto part = [&](int u, int v) { return u < 0 || u > 63 || !(on_[v + 1] >> u & 1) ? 0 : below_[v + 1] >> u & 1 ? -1 : 1; };
    int h = std::clamp(part(x - 1, y) + part(x + 1, y), -1, 1), v = std::clamp(part(x, y - 1) + part(x, y + 1), -1, 1);
    const bool turn = h < 0 || (!h && v < 0);
    if (turn)
      h = -h, v = -v;
    const bool minus = coder.bit(Coder::SIGN + (h ? 3 + v : v)) ^ turn;
    on_[y + 1] |= uint64_t(1) << x;
    below_[y + 1] |= uint64_t(minus) << x;
    const int value = one_ | one_ >> 1;
    out_[y * width_ + x] = minus ? -value : value;
  }

  uint64_t beside(int y) const { return around(on_[y]) | around(on_[y + 1]) | around(on_[y + 2]); }
  uint64_t full() const { return width_ == 64 ? ~uint64_t(0) : (uint64_t(1) << width_) - 1; }

  // Numbers next to one that is not zero.
  void spread(Coder &coder) {
    for (int top = 0; top < height_; top += 4) {
      const int rows = std::min(4, height_ - top);
      uint64_t ahead = full(); // columns still to come
      for (;;) {
        uint64_t some = 0;
        for (int k = 0; k < rows; ++k)
          some |= beside(top + k) & ~on_[top + k + 1];
        if (!(some &= ahead))
          break;
        // Columns without a new number leave the others as they are.
        bool found = false;
        while (some && !found) {
          const int x = __builtin_ctzll(some);
          some &= some - 1;
          ahead = x == 63 ? 0 : ~uint64_t(0) << (x + 1) & full();
          for (int k = 0; k < rows; ++k) {
            const int y = top + k;
            const unsigned n = near(x, y);
            if (n >> 4 & 1 || !n)
              continue;
            done_[y] |= uint64_t(1) << x;
            if (coder.bit(zero_[n]))
              sign(coder, x, y), found = true;
          }
        }
      }
    }
  }

  // One more bit of the numbers known before this plane.
  void refine(Coder &coder) {
    for (int top = 0; top < height_; top += 4) {
      const int rows = std::min(4, height_ - top);
      uint64_t row[4], some = 0;
      for (int k = 0; k < rows; ++k)
        some |= row[k] = on_[top + k + 1] & ~done_[top + k];
      for (; some; some &= some - 1) {
        const int x = __builtin_ctzll(some);
        for (int k = 0; k < rows; ++k)
          if (row[k] >> x & 1) {
            const int y = top + k;
            const bool again = refined_[y] >> x & 1;
            const int bit = coder.bit(again ? Coder::REFINE + 2 : Coder::REFINE + ((near(x, y) & 0x1EF) != 0));
            refined_[y] |= uint64_t(1) << x;
            int32_t &value = out_[y * width_ + x];
            value += bit ^ (value < 0) ? one_ >> 1 : -(one_ >> 1);
          }
      }
    }
  }

  // All that is left.
  void rest(Coder &coder) {
    for (int top = 0; top < height_; top += 4) {
      const int rows = std::min(4, height_ - top);
      for (int x = 0; x < width_; ++x) {
        int k = 0;
        bool known = false; // that the next one is not zero
        if (rows == 4) {
          uint64_t close = 0;
          for (int y = top; y < top + 6; ++y)
            close |= on_[y];
          if (!three(close, x)) {
            if (!coder.bit(Coder::RUN))
              continue;
            k = coder.bit(Coder::EVEN) << 1;
            k |= coder.bit(Coder::EVEN);
            known = true;
          }
        }
        for (; k < rows; ++k, known = false) {
          const int y = top + k;
          if (!known && ((on_[y + 1] | done_[y]) >> x & 1))
            continue;
          if (known || coder.bit(zero_[near(x, y)]))
            sign(coder, x, y);
        }
      }
    }
  }

  const int width_, height_;
  const uint8_t *zero_;
  int32_t *out_ = nullptr;
  int one_ = 0;
  std::array<uint64_t, 66> on_{}, below_{}; // from row -1 on: not zero, and less than zero
  std::array<uint64_t, 64> done_{}, refined_{};
};

// ---- bands of blocks ----

struct Subband {
  static constexpr int SIDE = 64;
  int width = 0, height = 0, across = 0, down = 0, planes = 0;
  Band kind = LL;
  float step = 0;
  std::vector<std::unique_ptr<float[]>> blocks; // none where all is zero

  // The numbers of a row, or false if they are all zero.
  bool row(int y, float *out) const {
    const auto *b = &blocks[size_t(y / SIDE) * across];
    if (std::all_of(b, b + across, [](const auto &p) { return !p; }))
      return false;
    for (int i = 0; i < across; ++i) {
      const int count = std::min(SIDE, width - i * SIDE);
      if (b[i])
        std::memcpy(out + i * SIDE, &b[i][size_t(y % SIDE) * count], count * sizeof(float));
      else
        std::memset(out + i * SIDE, 0, count * sizeof(float));
    }
    return true;
  }
};

// ---- the transform ----

inline constexpr float ALPHA = 1.586134342f, BETA = 0.052980118f, GAMMA = -0.882911075f, DELTA = -0.443506852f;
inline constexpr float LOW = 1.230174105f, HIGH = 1.625732422f; // the second one is that of OpenJPEG

inline void lift(float *__restrict to, const float *a, const float *b, float c, int n) {
#pragma omp simd
  for (int i = 0; i < n; ++i)
    to[i] = to[i] + (a[i] + b[i]) * c;
}

// One level: makes rows of twice the width from those of the level below.
class Level {
public:
  Level(const Subband *bands, Level *below) : hl_(bands[0]), lh_(bands[1]), hh_(bands[2]), ll_(bands[-1]), below_(below), low_(lh_.width), high_(hl_.width), width_(low_ + high_), n_(hl_.height), m_(lh_.height) {
    stride_ = (width_ + 31) & ~15;
    store_.resize(size_t(stride_) * (2 * RING + 3) + 16);
    float *at = store_.data();
    at += (64 - reinterpret_cast<uintptr_t>(at) % 64) % 64 / sizeof(float);
    for (auto *ring : {&l_, &h_})
      for (float *&row : *ring)
        row = at, at += stride_;
    a_ = at + 8, b_ = at + stride_ + 8, in_ = at + 2 * stride_;
  }
  int width() const { return width_; }

  // The next row, valid until the one after the next is asked for.
  const float *next() {
    while (ready_ == 0)
      step();
    return rows_[--ready_];
  }

private:
  static constexpr int RING = 4;
  float *l(int k) { return l_[k & (RING - 1)]; }
  float *h(int k) { return h_[k & (RING - 1)]; }

  // Joins the low and the high half of a row. No high half means zeros.
  void join(const float *low, bool some, float *out) {
    float *__restrict a = a_, *__restrict b = b_;
    const int n = low_, m = high_;
#pragma omp simd
    for (int i = 0; i < n; ++i)
      a[i] = low[i] * LOW;
    if (some) {
#pragma omp simd
      for (int i = 0; i < m; ++i)
        b[i] = b[i] * HIGH;
      b[-1] = b[0], b[m] = b[m - 1];
      lift(a, b - 1, b, DELTA, n);
      a[n] = a[n - 1];
      lift(b, a, a + 1, GAMMA, m);
    } else {
      a[n] = a[n - 1];
#pragma omp simd
      for (int i = 0; i < m; ++i)
        b[i] = (a[i] + a[i + 1]) * GAMMA;
    }
    b[-1] = b[0], b[m] = b[m - 1];
    lift(a, b - 1, b, BETA, n);
    a[n] = a[n - 1];
    lift(b, a, a + 1, ALPHA, m);
    int i = 0;
    for (; i + 8 <= m; i += 8) {
      const __m256 x = _mm256_loadu_ps(a + i), y = _mm256_loadu_ps(b + i), p = _mm256_unpacklo_ps(x, y), q = _mm256_unpackhi_ps(x, y);
      _mm256_storeu_ps(out + 2 * i, _mm256_permute2f128_ps(p, q, 0x20));
      _mm256_storeu_ps(out + 2 * i + 8, _mm256_permute2f128_ps(p, q, 0x31));
    }
    for (; i < n; ++i) {
      out[2 * i] = a[i];
      if (i < m)
        out[2 * i + 1] = b[i];
    }
  }

  void load(int k) {
    const float *low = in_;
    if (below_)
      low = below_->next();
    else if (!ll_.row(k, in_))
      std::memset(in_, 0, low_ * sizeof(float));
    float *to = l(k);
    join(low, hl_.row(k, b_), to);
    scale(to, LOW);
    if (k >= m_)
      return;
    to = h(k);
    const bool left = lh_.row(k, in_), right = hh_.row(k, b_);
    if (!left && !right) {
      std::memset(to, 0, width_ * sizeof(float));
      return;
    }
    if (!left)
      std::memset(in_, 0, low_ * sizeof(float));
    join(in_, right, to);
    scale(to, HIGH);
  }
  void scale(float *row, float by) const {
#pragma omp simd
    for (int i = 0; i < width_; ++i)
      row[i] = row[i] * by;
  }

  // Takes in one low and one high row and finishes the ones two before.
  void step() {
    const int k = k_++, n = n_, m = m_, w = width_;
    if (k < n)
      load(k);
    if (k >= 2 && k < m) {
      float *__restrict l0 = l(k), *__restrict l1 = l(k - 1), *__restrict h0 = h(k - 1), *__restrict h1 = h(k - 2);
      const float *__restrict high = h(k), *__restrict l2 = l(k - 2);
#pragma omp simd
      for (int i = 0; i < w; ++i) {
        const float a = l0[i] + (h0[i] + high[i]) * DELTA, b = h0[i] + (l1[i] + a) * GAMMA, c = l1[i] + (h1[i] + b) * BETA;
        l0[i] = a, h0[i] = b, l1[i] = c, h1[i] = h1[i] + (l2[i] + c) * ALPHA;
      }
    } else {
      if (k < n)
        lift(l(k), h(k ? k - 1 : 0), h(std::min(k, m - 1)), DELTA, w);
      if (k >= 1 && k - 1 < m)
        lift(h(k - 1), l(k - 1), l(std::min(k, n - 1)), GAMMA, w);
      if (k >= 1 && k - 1 < n)
        lift(l(k - 1), h(k >= 2 ? k - 2 : 0), h(std::min(k - 1, m - 1)), BETA, w);
      if (k >= 2 && k - 2 < m)
        lift(h(k - 2), l(k - 2), l(std::min(k - 1, n - 1)), ALPHA, w);
    }
    if (k >= 1 && k - 1 < n)
      rows_[ready_++] = l(k - 1);
    if (k >= 2 && k - 2 < m)
      rows_[ready_++] = h(k - 2); // comes first
  }

  const Subband &hl_, &lh_, &hh_, &ll_;
  Level *below_;
  const int low_, high_, width_, n_, m_;
  int stride_, k_ = 0, ready_ = 0;
  std::vector<float> store_;
  std::array<float *, RING> l_, h_;
  float *a_, *b_, *in_;
  const float *rows_[2];
};

// ---- the file ----

class Bits { // of a packet header
public:
  Bits(const uint8_t *at, const uint8_t *end) : at_(at), end_(end) {}
  int read() {
    if (!left_) {
      need(at_ < end_);
      left_ = byte_ == 0xFF ? 7 : 8, byte_ = *at_++;
    }
    return byte_ >> --left_ & 1;
  }
  int read(int n) {
    int out = 0;
    while (n--)
      out = out << 1 | read();
    return out;
  }
  const uint8_t *finish() {
    if (byte_ == 0xFF)
      need(at_++ < end_);
    return at_;
  }

private:
  const uint8_t *at_, *end_;
  int left_ = 0, byte_ = 0;
};

class TagTree {
public:
  TagTree(int width, int height) {
    for (int size = 0;; width = (width + 1) / 2, height = (height + 1) / 2) {
      levels_.push_back({size, width});
      size += width * height;
      nodes_.resize(size);
      if (width * height == 1)
        break;
    }
  }
  // Whether the value is below the limit.
  bool below(Bits &bits, int x, int y, int limit) {
    int low = 0;
    for (int i = int(levels_.size()) - 1; i >= 0; --i) {
      Node &node = nodes_[levels_[i].first + (y >> i) * levels_[i].second + (x >> i)];
      low = node.low = std::max(low, node.low);
      while (low < limit && !node.found)
        bits.read() ? void(node.found = true) : void(++low);
      node.low = low;
      if (!i)
        return node.found && low < limit;
    }
    return false;
  }

private:
  struct Node {
    int low = 0;
    bool found = false;
  };
  std::vector<std::pair<int, int>> levels_; // first node, width
  std::vector<Node> nodes_;
};

class Image {
public:
  int width = 0, height = 0;

  Image(const uint8_t *file, size_t size) {
    const auto [at, end] = codestream(file, size);
    read(at, end);
  }

  // The next row as RGB.
  void next(uint8_t *out) {
    const float *y = levels_[0].back()->next(), *u = levels_[1].back()->next(), *v = levels_[2].back()->next();
    const auto bytes = [](__m256 a, __m256 b) { // 16 numbers, rounded, in order
      const __m256i half = _mm256_set1_epi32(128);
      const __m256i words = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(a), half), _mm256_add_epi32(_mm256_cvtps_epi32(b), half)), 0xD8);
      return _mm_packus_epi16(_mm256_castsi256_si128(words), _mm256_extracti128_si256(words, 1));
    };
    uint8_t last[48];
    for (int x = 0; x < width; x += 16) { // rows have room for 16 more
      __m256 r[2], g[2], b[2];
      for (int i = 0; i < 2; ++i) {
        const __m256 luma = _mm256_loadu_ps(y + x + 8 * i), blue = _mm256_loadu_ps(u + x + 8 * i), red = _mm256_loadu_ps(v + x + 8 * i);
        r[i] = _mm256_add_ps(luma, _mm256_mul_ps(red, _mm256_set1_ps(1.402f)));
        g[i] = _mm256_sub_ps(_mm256_sub_ps(luma, _mm256_mul_ps(blue, _mm256_set1_ps(0.34413f))), _mm256_mul_ps(red, _mm256_set1_ps(0.71414f)));
        b[i] = _mm256_add_ps(luma, _mm256_mul_ps(blue, _mm256_set1_ps(1.772f)));
      }
      const bool whole = x + 16 <= width;
      weave(bytes(r[0], r[1]), bytes(g[0], g[1]), bytes(b[0], b[1]), whole ? out + 3 * x : last);
      if (!whole)
        std::memcpy(out + 3 * x, last, size_t(3) * (width - x));
    }
  }

private:
  static void weave(__m128i r, __m128i g, __m128i b, uint8_t *out) {
    const auto pick = [&](__m128i p, __m128i q, __m128i s) {
      return _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(r, p), _mm_shuffle_epi8(g, q)), _mm_shuffle_epi8(b, s));
    };
    const char o = -1;
    _mm_storeu_si128(reinterpret_cast<__m128i *>(out), pick(_mm_setr_epi8(0, o, o, 1, o, o, 2, o, o, 3, o, o, 4, o, o, 5), _mm_setr_epi8(o, 0, o, o, 1, o, o, 2, o, o, 3, o, o, 4, o, o), _mm_setr_epi8(o, o, 0, o, o, 1, o, o, 2, o, o, 3, o, o, 4, o)));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(out + 16), pick(_mm_setr_epi8(o, o, 6, o, o, 7, o, o, 8, o, o, 9, o, o, 10, o), _mm_setr_epi8(5, o, o, 6, o, o, 7, o, o, 8, o, o, 9, o, o, 10), _mm_setr_epi8(o, 5, o, o, 6, o, o, 7, o, o, 8, o, o, 9, o, o)));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(out + 32), pick(_mm_setr_epi8(o, 11, o, o, 12, o, o, 13, o, o, 14, o, o, 15, o, o), _mm_setr_epi8(o, o, 11, o, o, 12, o, o, 13, o, o, 14, o, o, 15, o), _mm_setr_epi8(10, o, o, 11, o, o, 12, o, o, 13, o, o, 14, o, o, 15)));
  }

  static uint32_t number(const uint8_t *at, int bytes) {
    uint32_t out = 0;
    while (bytes--)
      out = out << 8 | *at++;
    return out;
  }

  // Finds the codestream among the boxes. A palette or other channels are not for here. What
  // colours the numbers stand for is left to the caller.
  static std::pair<const uint8_t *, const uint8_t *> codestream(const uint8_t *at, size_t size) {
    const uint8_t *const end = at + size;
    const auto boxes = [&](auto &&self, const uint8_t *p, const uint8_t *stop, bool inner) -> std::pair<const uint8_t *, const uint8_t *> {
      while (stop - p >= 8) {
        size_t length = number(p, 4);
        const uint32_t kind = number(p + 4, 4);
        if (!length)
          length = stop - p;
        need(length >= 8 && length <= size_t(stop - p));
        if (kind == 0x6A703268) { // jp2h
          need(!inner);
          self(self, p + 8, p + length, true);
        } else if (kind == 0x6A703263) { // jp2c
          need(p + length == end); // OpenJPEG reads on behind it, and may refuse what it finds
          return {p + 8, p + length};
        } else // signature, ftyp, rreq, ihdr, colr, res
          need(kind == 0x6A502020 || kind == 0x66747970 || kind == 0x72726571 || kind == 0x69686472 || kind == 0x636F6C72 || kind == 0x72657320);
        p += length;
      }
      return {nullptr, nullptr};
    };
    const auto found = boxes(boxes, at, end, false);
    need(found.first);
    return found;
  }

  struct Steps { // of the quantiser, by band
    int guard = 0;
    std::vector<int> steps;
    void read(const uint8_t *p, int length) {
      need(steps.empty() && length % 2 == 1 && (p[0] & 31) == 2);
      guard = p[0] >> 5;
      for (int i = 1; i < length; i += 2)
        steps.push_back(int(number(p + i, 2)));
    }
  };

  void read(const uint8_t *at, const uint8_t *end) {
    need(end - at > 4 && number(at, 2) == 0xFF4F);
    at += 2;
    int levels = -1;
    std::array<Steps, 3> own; // of a component
    Steps all;
    for (;;) {
      need(end - at >= 4);
      const int marker = int(number(at, 2)), length = int(number(at + 2, 2));
      need(length >= 2 && end - at >= 2 + length);
      const uint8_t *p = at + 4;
      if (marker == 0xFF51) { // SIZ
        need(length == 47 && !width);
        const uint32_t w = number(p + 2, 4), h = number(p + 6, 4);
        need(w >= 64 && h >= 64 && w <= 30000 && h <= 30000 && !number(p + 10, 4) && !number(p + 14, 4));
        need(number(p + 18, 4) >= w && number(p + 22, 4) >= h && !number(p + 26, 4) && !number(p + 30, 4) && number(p + 34, 2) == 3);
        for (int c = 0; c < 3; ++c)
          need(p[36 + 3 * c] == 7 && p[37 + 3 * c] == 1 && p[38 + 3 * c] == 1);
        width = int(w), height = int(h);
      } else if (marker == 0xFF52) { // COD
        need(length == 12 && levels < 0 && p[0] == 0 && p[1] <= 2 && number(p + 2, 2) == 1 && p[4] == 1);
        levels = p[5]; // p[1] is the order: by layer, by level or by place in a level
        need(levels >= 1 && levels <= 6 && p[6] == 4 && p[7] == 4 && p[8] == 0 && p[9] == 0);
      } else if (marker == 0xFF5C) { // QCD
        all.read(p, length - 2);
      } else if (marker == 0xFF5D) { // QCC
        need(length > 3 && p[0] < 3);
        own[p[0]].read(p + 1, length - 3);
      } else if (marker == 0xFF90) { // SOT
        need(length == 10 && number(p, 2) == 0 && p[6] == 0 && p[7] == 1 && width && levels > 0);
        const size_t part = number(p + 2, 4);
        need(end - at >= 16 && number(end - 2, 2) == 0xFFD9);
        const uint8_t *stop = end - 2;
        need(!part || at + part == stop);
        need(stop - at >= 14 && number(at + 12, 2) == 0xFF93); // SOD
        for (int c = 0; c < 3; ++c)
          layout(bands_[c], levels, own[c].steps.empty() ? all : own[c]);
        packets(at + 14, stop, levels);
        for (int c = 0; c < 3; ++c)
          for (int r = 1; r <= levels; ++r)
            levels_[c].emplace_back(new Level(&bands_[c][3 * r - 2], r > 1 ? levels_[c].back().get() : nullptr));
        return;
      } else {
        need(marker == 0xFF64); // a comment
      }
      at += 2 + length;
    }
  }

  void layout(std::vector<Subband> &bands, int levels, const Steps &quant) const {
    bands.resize(3 * levels + 1);
    need(quant.steps.size() == bands.size());
    const auto up = [](int size, int n) { return (size + (1 << n) - 1) >> n; };
    for (int i = 0; i < int(bands.size()); ++i) {
      Subband &b = bands[i];
      b.kind = i ? Band((i - 1) % 3 + 1) : LL;
      const int n = i ? levels - (i - 1) / 3 : levels; // times halved
      const auto side = [&](int size, bool high) { return high ? up(size, n - 1) / 2 : up(size, n); };
      b.width = side(width, b.kind == HL || b.kind == HH), b.height = side(height, b.kind == LH || b.kind == HH);
      need(b.width > 0 && b.height > 0);
      b.across = up(b.width, 6), b.down = up(b.height, 6);
      b.blocks.resize(size_t(b.across) * b.down);
      const int exponent = quant.steps[i] >> 11, mantissa = quant.steps[i] & 0x7FF;
      b.planes = exponent + quant.guard - 1;
      b.step = 0.5f * float((1.0 + mantissa / 2048.0) * std::pow(2.0, 8 - exponent));
    }
  }

  void packets(const uint8_t *at, const uint8_t *end, int levels) {
    // With one layer and one precinct a packet is a level of a component. All orders that
    // are read here come to the same then.
    for (int r = 0; r <= levels; ++r)
      for (auto &bands : bands_)
        at = packet(at, end, r ? &bands[3 * r - 2] : &bands[0], r ? 3 : 1);
    need(at == end); // OpenJPEG warns of bytes left over
  }

  const uint8_t *packet(const uint8_t *at, const uint8_t *end, Subband *bands, int count) {
    struct Piece {
      Subband *band;
      int x, y, planes, passes, size;
    };
    std::vector<Piece> pieces;
    Bits bits(at, end);
    if (bits.read())
      for (Subband *b = bands; b != bands + count; ++b) {
        TagTree there(b->across, b->down), empty(b->across, b->down);
        for (int y = 0; y < b->down; ++y)
          for (int x = 0; x < b->across; ++x) {
            if (!there.below(bits, x, y, 1))
              continue;
            int missing = 0;
            while (!empty.below(bits, x, y, missing + 1))
              need(++missing < 40);
            int passes = 1;
            if (bits.read())
              passes = 2 + bits.read();
            if (passes == 3 && (passes += bits.read(2)) == 6 && (passes += bits.read(5)) == 37)
              passes += bits.read(7);
            need(passes <= 109); // more come in a second piece with a length of its own
            int wide = 3;
            while (bits.read())
              need(++wide < 24);
            const int planes = b->planes - missing;
            need(planes >= 1 && planes <= 28);
            pieces.push_back({b, x, y, planes, passes, bits.read(wide + 31 - __builtin_clz(passes))});
          }
      }
    at = bits.finish();
    std::vector<uint8_t> data;
    alignas(32) int32_t values[Subband::SIDE * Subband::SIDE];
    for (const Piece &p : pieces) {
      need(p.size > 0 && p.size <= end - at);
      data.assign(at, at + p.size);
      data.insert(data.end(), 4, 0xFF);
      at += p.size;
      constexpr int SIDE = Subband::SIDE;
      const int w = std::min(SIDE, p.band->width - p.x * SIDE), h = std::min(SIDE, p.band->height - p.y * SIDE);
      std::memset(values, 0, sizeof values);
      Block(w, h, p.band->kind).decode(data.data(), p.planes, p.passes, values);
      auto &block = p.band->blocks[size_t(p.y) * p.band->across + p.x];
      block.reset(new float[size_t(w) * h]);
      const float step = p.band->step;
      for (int i = 0; i < w * h; ++i)
        block[i] = float(values[i]) * step;
    }
    return at;
  }

  std::array<std::vector<Subband>, 3> bands_;
  std::array<std::vector<std::unique_ptr<Level>>, 3> levels_;
};

} // namespace jp2
