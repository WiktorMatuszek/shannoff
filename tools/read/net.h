// The small network that reads a strip of print: layers over patches of 3 pixels, one recurrent layer
// in both directions, and a score for each letter at every fourth column (CTC). Written for AVX2.
//
// The file of weights, made by bench/reader/export.py: "SHNN", six numbers of channels, the size of the recurrent layer
// and the number of signs (each 16 bits), the signs in UTF-8 behind the number of their bytes, then each layer:
// weights as signed bytes, a scale for each output, and the offsets, both as floats.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace net {

struct Free {
  void operator()(float *p) const { _mm_free(p); }
};

// Floats at addresses that suit the vectors. Grows and is used again.
class Buffer {
public:
  Buffer() = default;
  explicit Buffer(size_t n) { need(n); }
  Buffer(Buffer &&other) noexcept : at_(std::exchange(other.at_, nullptr)), size_(std::exchange(other.size_, 0)) {}
  Buffer &operator=(Buffer &&other) noexcept { return std::swap(at_, other.at_), std::swap(size_, other.size_), *this; }
  ~Buffer() { _mm_free(at_); }
  float *need(size_t n) {
    if (n > size_) {
      _mm_free(at_);
      size_ = n + n / 4 + 64;
      at_ = static_cast<float *>(_mm_malloc(size_ * sizeof(float), 32));
      if (!at_)
        throw std::bad_alloc();
      std::memset(at_, 0, size_ * sizeof(float));
    }
    return at_;
  }
  float *data() const { return at_; }

private:
  float *at_ = nullptr;
  size_t size_ = 0;
};

inline int padded(int n) { return (n + 7) & ~7; }

inline __m256 exp8(__m256 x) { // good to about 2 in 10 million
  x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.f)), _mm256_set1_ps(87.f));
  const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  x = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693145752f), x);
  x = _mm256_fnmadd_ps(n, _mm256_set1_ps(1.42860677e-6f), x);
  __m256 y = _mm256_set1_ps(1.f / 720);
  for (const float c : {1.f / 120, 1.f / 24, 1.f / 6, .5f, 1.f, 1.f})
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(c));
  return _mm256_mul_ps(y, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23)));
}
inline __m256 sigmoid8(__m256 x) {
  const __m256 one = _mm256_set1_ps(1.f);
  return _mm256_div_ps(one, _mm256_add_ps(one, exp8(_mm256_sub_ps(_mm256_setzero_ps(), x))));
}
inline __m256 tanh8(__m256 x) { return _mm256_fmsub_ps(_mm256_set1_ps(2.f), sigmoid8(_mm256_add_ps(x, x)), _mm256_set1_ps(1.f)); }

// Every row of <in> times a matrix, plus an offset. Outputs lie in blocks of 16.
class Dense {
public:
  int from = 0, to = 0;

  Dense() = default;
  Dense(const std::vector<float> &w, const std::vector<float> &offset, int in, int out) : from(in), to(out), blocks_((out + 15) / 16), w_(size_t(blocks_) * 16 * in), offset_(size_t(blocks_) * 16) {
    for (int o = 0; o < out; ++o) {
      offset_.data()[o] = offset[size_t(o)];
      for (int i = 0; i < in; ++i)
        w_.data()[size_t(o / 16) * 16 * in + size_t(i) * 16 + o % 16] = w[size_t(o) * in + i];
    }
  }
  int stride() const { return blocks_ * 16; }

  template <bool Relu> void run(const float *in, int in_stride, float *out, int count) const {
    int r = 0;
    for (; r + 6 <= count; r += 6)
      rows<6, Relu>(in + size_t(r) * in_stride, in_stride, out + size_t(r) * stride());
    for (; r < count; ++r)
      rows<1, Relu>(in + size_t(r) * in_stride, in_stride, out + size_t(r) * stride());
  }

private:
  template <int N, bool Relu> void rows(const float *in, int in_stride, float *out) const {
    for (int b = 0; b < blocks_; ++b) {
      const float *w = w_.data() + size_t(b) * 16 * from;
      __m256 low[N], high[N];
      for (int n = 0; n < N; ++n)
        low[n] = _mm256_load_ps(offset_.data() + b * 16), high[n] = _mm256_load_ps(offset_.data() + b * 16 + 8);
      for (int i = 0; i < from; ++i, w += 16) {
        const __m256 a = _mm256_load_ps(w), c = _mm256_load_ps(w + 8);
#pragma GCC unroll 6
        for (int n = 0; n < N; ++n) {
          const __m256 x = _mm256_broadcast_ss(in + n * in_stride + i);
          low[n] = _mm256_fmadd_ps(x, a, low[n]), high[n] = _mm256_fmadd_ps(x, c, high[n]);
        }
      }
      for (int n = 0; n < N; ++n) {
        if (Relu)
          low[n] = _mm256_max_ps(low[n], _mm256_setzero_ps()), high[n] = _mm256_max_ps(high[n], _mm256_setzero_ps());
        _mm256_store_ps(out + n * stride() + b * 16, low[n]), _mm256_store_ps(out + n * stride() + b * 16 + 8, high[n]);
      }
    }
  }

  int blocks_ = 0;
  Buffer w_, offset_;
};

// A filter of its own for each channel.
class Filter {
public:
  Filter() = default;
  Filter(const std::vector<float> &w, const std::vector<float> &offset, int channels, int rows, int down, int across, int pad)
      : channels_(channels), rows_(rows), down_(down), across_(across), pad_(pad), stride_((channels + 15) & ~15), w_(size_t(rows) * 3 * stride_), offset_(size_t(stride_)) {
    for (int c = 0; c < channels; ++c) {
      offset_.data()[c] = offset[size_t(c)];
      for (int k = 0; k < rows * 3; ++k)
        w_.data()[size_t(k) * stride_ + c] = w[size_t(c) * rows * 3 + k];
    }
  }
  int height(int h) const { return (h + 2 * pad_ - rows_) / down_ + 1; }
  int width(int w) const { return (w - 1) / across_ + 1; }

  // <in> has a blank column on both sides, <out> gets them too.
  void run(const float *in, int h, int w, float *out) const {
    const int H = height(h), W = width(w), in_row = (w + 2) * stride_, out_row = (W + 2) * stride_;
    for (int y = 0; y < H; ++y) {
      const int top = y * down_ - pad_, k0 = std::max(0, -top), k1 = std::min(rows_, h - top);
      float *to = out + size_t(y) * out_row + stride_;
      const float *from = in + ptrdiff_t(top) * in_row;
      for (int x = 0; x < W; ++x, to += stride_) {
        const float *at = from + size_t(x) * across_ * stride_; // the column to the left
        for (int c = 0; c < stride_; c += 16) {
          __m256 a = _mm256_load_ps(offset_.data() + c), b = _mm256_load_ps(offset_.data() + c + 8);
          for (int k = k0; k < k1; ++k)
#pragma GCC unroll 3
            for (int j = 0; j < 3; ++j) {
              const float *p = at + size_t(k) * in_row + size_t(j) * stride_ + c, *q = w_.data() + size_t(k * 3 + j) * stride_ + c;
              a = _mm256_fmadd_ps(_mm256_load_ps(p), _mm256_load_ps(q), a), b = _mm256_fmadd_ps(_mm256_load_ps(p + 8), _mm256_load_ps(q + 8), b);
            }
          _mm256_store_ps(to + c, _mm256_max_ps(a, _mm256_setzero_ps())), _mm256_store_ps(to + c + 8, _mm256_max_ps(b, _mm256_setzero_ps()));
        }
      }
    }
  }

private:
  int channels_ = 0, rows_ = 0, down_ = 1, across_ = 1, pad_ = 0, stride_ = 0;
  Buffer w_, offset_;
};

// A sign, how sure it is, and the column of the strip where the network says it.
struct Sign {
  int sign;
  float sure, column;
};

class Net {
public:
  static constexpr int ROWS = 40, STEP = 4;

  // Only the signs that <use> wants can come out.
  template <class Use> Net(const char *data, size_t size, const Use &use) {
    size_t at = 0;
    const auto take = [&](void *to, size_t n) {
      if (n > size - at)
        throw std::runtime_error("the weights are too short");
      std::memcpy(to, data + at, n), at += n;
    };
    char magic[4];
    uint16_t c[6], hidden, signs, bytes;
    take(magic, 4);
    if (std::memcmp(magic, "SHNN", 4))
      throw std::runtime_error("no weights");
    take(c, 12), take(&hidden, 2), take(&signs, 2), take(&bytes, 2);
    std::string text(bytes, '\0');
    take(text.data(), bytes);
    std::vector<std::string> all;
    for (const char ch : text)
      if ((ch & 0xc0) != 0x80)
        all.emplace_back(1, ch);
      else
        all.back() += ch;
    if (all.size() != signs)
      throw std::runtime_error("the signs do not fit the weights");
    std::vector<float> w, b;
    const auto layer = [&](int out, int each) {
      std::vector<int8_t> raw(size_t(out) * each);
      std::vector<float> scale(out);
      take(raw.data(), raw.size()), take(scale.data(), size_t(out) * 4);
      b.resize(size_t(out)), take(b.data(), size_t(out) * 4);
      w.resize(raw.size());
      for (size_t i = 0; i < raw.size(); ++i)
        w[i] = float(raw[i]) * scale[i / size_t(each)];
    };
    layer(c[0], 9);
    first_ = Dense(w, b, 9, c[0]);
    static constexpr int DOWN[5] = {2, 1, 2, 1, 1}, ACROSS[5] = {2, 1, 1, 1, 1};
    for (int i = 0; i < 5; ++i) {
      const int rows = i < 4 ? 3 : 5;
      layer(c[i], rows * 3), filter_[i] = Filter(w, b, c[i], rows, DOWN[i], ACROSS[i], i < 4 ? 1 : 0);
      layer(c[i + 1], c[i]), mix_[i] = Dense(w, b, c[i], c[i + 1]);
    }
    hidden_ = hidden;
    for (int d = 0; d < 2; ++d) {
      layer(3 * hidden, c[5]), input_[d] = Dense(w, b, c[5], 3 * hidden);
      layer(3 * hidden, hidden), again_[d] = Dense(w, b, hidden, 3 * hidden);
    }
    layer(signs, 2 * hidden);
    std::vector<float> some, offsets;
    for (int i = 0; i < signs; ++i)
      if (!i || use(all[size_t(i)])) {
        some.insert(some.end(), w.begin() + long(i) * 2 * hidden, w.begin() + long(i + 1) * 2 * hidden);
        offsets.push_back(b[size_t(i)]), names.push_back(all[size_t(i)]);
      }
    last_ = Dense(some, offsets, 2 * hidden, int(names.size()));
    if (at != size)
      throw std::runtime_error("too many weights");
  }

  std::vector<std::string> names; // of the signs, the first is none

  struct Work { // memory of one thread
    Buffer strip, a, b, in[2], h, out;
  };

  // <strip> holds ROWS rows of <width> floats between 0 and 1. The width is a multiple of STEP.
  void read(const float *strip, int width, Work &work, std::vector<Sign> &signs) const {
    int h = ROWS / 2, w = width / 2, stride = first_.stride();
    float *a = work.a.need(size_t(h) * (w + 2) * stride);
    blank(a, h, w, stride);
    for (int y = 0; y < h; ++y) {
      alignas(32) float part[6][16];
      for (int x = 0; x < w; x += 6) {
        const int n = std::min(6, w - x);
        for (int i = 0; i < n; ++i)
          for (int k = 0; k < 3; ++k)
            for (int j = 0; j < 3; ++j) {
              const int v = 2 * y - 1 + k, u = 2 * (x + i) - 1 + j;
              part[i][k * 3 + j] = v < 0 || u < 0 ? 0 : strip[size_t(v) * width + u];
            }
        first_.run<true>(part[0], 16, a + size_t(y) * (w + 2) * stride + size_t(x + 1) * stride, n);
      }
    }
    for (int i = 0; i < 5; ++i) {
      const int H = filter_[i].height(h), W = filter_[i].width(w), to = mix_[i].stride();
      float *b = work.b.need(size_t(H) * (W + 2) * stride);
      filter_[i].run(a, h, w, b);
      a = work.a.need(size_t(H) * (W + 2) * to);
      blank(a, H, W, to);
      for (int y = 0; y < H; ++y)
        mix_[i].run<true>(b + (size_t(y) * (W + 2) + 1) * stride, stride, a + (size_t(y) * (W + 2) + 1) * to, W);
      h = H, w = W, stride = to;
    }
    const int both = 2 * hidden_;
    float *states = work.h.need(size_t(w) * both);
    for (int d = 0; d < 2; ++d) {
      float *in = work.in[d].need(size_t(w) * input_[d].stride());
      input_[d].run<false>(a + stride, stride, in, w);
      recur(again_[d], in, input_[d].stride(), states + d * hidden_, w, d);
    }
    const int all = last_.stride(), n = int(names.size());
    float *out = work.out.need(size_t(w) * all);
    last_.run<false>(states, both, out, w);
    signs.clear();
    int before = 0;
    for (int t = 0; t < w; ++t) {
      float *row = out + size_t(t) * all;
      for (int i = n; i < all; ++i)
        row[i] = -1e9f;
      __m256 top = _mm256_load_ps(row);
      for (int i = 8; i < all; i += 8)
        top = _mm256_max_ps(top, _mm256_load_ps(row + i));
      alignas(32) float eight[8];
      _mm256_store_ps(eight, top);
      const float most = *std::max_element(eight, eight + 8);
      if (row[0] == most) {
        before = 0;
        continue;
      }
      const int best = int(std::find(row, row + n, most) - row);
      __m256 sum = _mm256_setzero_ps();
      for (int i = 0; i < all; i += 8)
        sum = _mm256_add_ps(sum, exp8(_mm256_sub_ps(_mm256_load_ps(row + i), _mm256_set1_ps(most))));
      _mm256_store_ps(eight, sum);
      const float sure = 1 / (eight[0] + eight[1] + eight[2] + eight[3] + eight[4] + eight[5] + eight[6] + eight[7]);
      if (best != before)
        signs.push_back({best, sure, float(t * STEP + STEP / 2)});
      else if (sure > signs.back().sure)
        signs.back().sure = sure, signs.back().column = float(t * STEP + STEP / 2);
      before = best;
    }
  }

private:
  static void blank(float *a, int h, int w, int stride) { // the columns on both sides
    for (int y = 0; y < h; ++y)
      for (const int x : {0, w + 1})
        std::memset(a + (size_t(y) * (w + 2) + x) * stride, 0, size_t(stride) * sizeof(float));
  }

  void recur(const Dense &again, const float *in, int in_stride, float *states, int count, bool back) const {
    alignas(32) float h[256] = {}, gate[3 * 256];
    const int n = hidden_, both = 2 * n;
    for (int step = 0; step < count; ++step) {
      const int t = back ? count - 1 - step : step;
      const float *x = in + size_t(t) * in_stride;
      again.run<false>(h, n, gate, 1);
      float *out = states + size_t(t) * both;
      for (int i = 0; i < n; i += 8) {
        const __m256 r = sigmoid8(_mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(gate + i)));
        const __m256 z = sigmoid8(_mm256_add_ps(_mm256_loadu_ps(x + n + i), _mm256_loadu_ps(gate + n + i)));
        const __m256 c = tanh8(_mm256_fmadd_ps(r, _mm256_loadu_ps(gate + 2 * n + i), _mm256_loadu_ps(x + 2 * n + i)));
        const __m256 next = _mm256_fmadd_ps(z, _mm256_sub_ps(_mm256_load_ps(h + i), c), c);
        _mm256_store_ps(h + i, next), _mm256_storeu_ps(out + i, next);
      }
    }
  }

  Dense first_, mix_[5], input_[2], again_[2], last_;
  Filter filter_[5];
  int hidden_ = 0;
};

} // namespace net
