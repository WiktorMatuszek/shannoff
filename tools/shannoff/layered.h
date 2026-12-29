// The ink of a page that comes in layers, see archive.h.
//
// The mask is the ink, at the resolution of the scan. Its maker was not always right: in the
// log tables of Jones some digits are solid boxes in the mask, and only the colour of the ink
// shows what they are. So the page is put together in gray, and wherever the ink is about as
// light as the paper, or the paper is dark, the usual threshold decides. Everywhere else the
// mask is better: the threshold hollows out large black areas.
#pragma once

#include "archive.h"
#include "ink.h"

#include <immintrin.h>

#include <cstring>
#include <optional>

constexpr int TILE = 16;         // px, a side of what is looked at together
constexpr double LIGHT = 0.75;   // of the paper: lighter ink may be none
constexpr double SHADED = 0.75;  // of the lightest paper near by: darker paper may hold ink

struct Doubts { // how many tiles, for the record
  int light = 0, shaded = 0, decided = 0, all = 0;
};

// A layer as large as the page, row by row, bilinear.
class Enlarged {
public:
  Enlarged(const Layer &layer, int width, int height)
      : layer_(layer), height_(height), source_(size_t(layer.width) + 32), steps_((size_t(width) + 7) / 8), blocks_{std::vector<int16_t>(steps_.size() * 8), std::vector<int16_t>(steps_.size() * 8)} {
    for (int x = 0; x < int(steps_.size()) * 8; ++x) {
      const double at = std::clamp((x + 0.5) * layer.width / width - 0.5, 0.0, layer.width - 1.0);
      Step &step = steps_[x / 8];
      if (x % 8 == 0)
        step.from = int(at);
      const int part = std::clamp(int(std::lround((at - int(at)) * 128)), 1, 127); // a weight of 128 would not fit
      step.pick[x % 8 * 2] = uint8_t(int(at) - step.from), step.pick[x % 8 * 2 + 1] = uint8_t(int(at) - step.from + 1);
      step.weigh[x % 8 * 2] = int8_t(128 - part), step.weigh[x % 8 * 2 + 1] = int8_t(part);
    }
  }

  // Row y, which has room for whole blocks of 16. Rows come in order.
  void row(int y, uint8_t *to) {
    const double at = std::clamp((y + 0.5) * layer_.height / height_ - 0.5, 0.0, layer_.height - 1.0);
    const int above = int(at);
    if (above != above_) {
      if (above == above_ + 1)
        std::swap(blocks_[0], blocks_[1]);
      else
        widen(above, blocks_[0]);
      widen(std::min(above + 1, layer_.height - 1), blocks_[1]);
      above_ = above;
    }
    const __m256i part = _mm256_set1_epi16(int16_t(std::min(std::lround((at - above) * 32768), 32767L))), half = _mm256_set1_epi16(64);
    const size_t end = blocks_[0].size();
    const auto blend = [&](size_t x) {
      const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(&blocks_[0][x])), b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(&blocks_[1][x]));
      return _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(a, _mm256_mulhrs_epi16(_mm256_sub_epi16(b, a), part)), half), 7);
    };
    size_t x = 0;
    for (; x + 16 <= end; x += 16) {
      const __m256i v = blend(x);
      _mm_storeu_si128(reinterpret_cast<__m128i *>(to + x), _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)));
    }
    for (; x < end; ++x)
      to[x] = uint8_t((blocks_[0][x] + (blocks_[1][x] - blocks_[0][x]) * (at - above) + 64) / 128);
  }

private:
  struct Step { // to 8 pixels from no more than 9 of the layer
    int from;
    uint8_t pick[16];
    int8_t weigh[16];
  };
  void widen(int y, std::vector<int16_t> &to) {
    std::memcpy(source_.data(), &layer_.at[size_t(y) * layer_.width], layer_.width);
    std::memset(source_.data() + layer_.width, source_[layer_.width - 1], 32);
    for (size_t i = 0; i < steps_.size(); ++i) {
      const Step &step = steps_[i];
      const __m128i near = _mm_loadu_si128(reinterpret_cast<const __m128i *>(&source_[step.from]));
      const __m128i pairs = _mm_shuffle_epi8(near, _mm_loadu_si128(reinterpret_cast<const __m128i *>(step.pick)));
      _mm_storeu_si128(reinterpret_cast<__m128i *>(&to[i * 8]), _mm_maddubs_epi16(pairs, _mm_loadu_si128(reinterpret_cast<const __m128i *>(step.weigh))));
    }
  }

  const Layer &layer_;
  int height_, above_ = -2;
  std::vector<uint8_t> source_;
  std::vector<Step> steps_;
  std::vector<int16_t> blocks_[2]; // the rows above and below, times 128
};

// The page in gray, and its ink.
inline cv::Mat layered_ink(const ArchivePage &page, int ppi, cv::Mat &gray, Doubts *told = nullptr) {
  Doubts doubts;
  const int width = page.width, height = page.height, across = (width + TILE - 1) / TILE, down = (height + TILE - 1) / TILE;
  Enlarged ink(page.ink, width, height);
  std::optional<Enlarged> paper;
  if (!page.paper.at.empty())
    paper.emplace(page.paper, width, height);
  gray.create(height, width, CV_8U);
  cv::Mat out(height, width, CV_8U);
  struct Range {
    uint8_t low = 255, high = 0;
    void add(const Range &o) { low = std::min(low, o.low), high = std::max(high, o.high); }
  };
  std::vector<Range> inks(size_t(across) * down), papers(inks.size());
  const size_t padded = size_t(across) * TILE;
  std::vector<uint8_t> line(padded * 5, 255); // a row each of mask, ink and paper with room at the end, and two for the results
  uint8_t *const m = line.data(), *const i = m + padded, *const p = i + padded, *const g = p + padded, *const o = g + padded;
  struct alignas(16) Ranges {
    __m128i a, b, c, d; // of 16 columns: lowest and highest ink, lowest and highest paper
  };
  std::vector<Ranges> ranges(across);
  const auto lowest = [](__m128i v) {
    v = _mm_min_epu8(v, _mm_srli_si128(v, 8)), v = _mm_min_epu8(v, _mm_srli_si128(v, 4)), v = _mm_min_epu8(v, _mm_srli_si128(v, 2));
    return uint8_t(_mm_cvtsi128_si32(_mm_min_epu8(v, _mm_srli_si128(v, 1))));
  };
  const __m128i all = _mm_set1_epi8(-1), none = _mm_setzero_si128(), one = _mm_set1_epi8(1);
  for (int y = 0; y < height; ++y) {
    std::memcpy(m, &page.mask[size_t(y) * width], width);
    ink.row(y, i);
    if (paper)
      paper->row(y, p);
    for (size_t x = width; x < padded; ++x) // the last pixel again, which changes no range
      m[x] = m[width - 1], i[x] = i[width - 1], p[x] = p[width - 1];
    if (y % TILE == 0)
      std::fill(ranges.begin(), ranges.end(), Ranges{all, none, all, none});
    for (int t = 0; t < across; ++t) {
      const auto load = [&](const uint8_t *from) { return _mm_loadu_si128(reinterpret_cast<const __m128i *>(from + t * TILE)); };
      const __m128i in = load(m), dark = load(i), blank = load(p);
      Ranges &r = ranges[t];
      const __m128i inked = _mm_and_si128(in, dark), bare = _mm_andnot_si128(in, blank);
      r.a = _mm_min_epu8(r.a, _mm_or_si128(dark, _mm_andnot_si128(in, all))), r.b = _mm_max_epu8(r.b, inked);
      r.c = _mm_min_epu8(r.c, _mm_or_si128(blank, in)), r.d = _mm_max_epu8(r.d, bare);
      _mm_storeu_si128(reinterpret_cast<__m128i *>(g + t * TILE), _mm_or_si128(inked, bare));
      _mm_storeu_si128(reinterpret_cast<__m128i *>(o + t * TILE), _mm_and_si128(in, one));
    }
    std::memcpy(gray.ptr(y), g, width), std::memcpy(out.ptr(y), o, width);
    if (y % TILE == TILE - 1 || y == height - 1)
      for (int t = 0; t < across; ++t) {
        const Ranges &r = ranges[t];
        const size_t k = size_t(y / TILE) * across + t;
        inks[k] = {lowest(r.a), uint8_t(~lowest(_mm_xor_si128(r.b, all)))}, papers[k] = {lowest(r.c), uint8_t(~lowest(_mm_xor_si128(r.d, all)))};
      }
  }
  const auto near = [&](const std::vector<Range> &of, int t, int u) {
    Range out;
    for (int v = std::max(u - 1, 0); v <= std::min(u + 1, down - 1); ++v)
      for (int s = std::max(t - 1, 0); s <= std::min(t + 1, across - 1); ++s)
        out.add(of[size_t(v) * across + s]);
    return out;
  };
  cv::Mat doubt = cv::Mat::zeros(down, across, CV_8U);
  for (int u = 0; u < down; ++u)
    for (int t = 0; t < across; ++t) {
      const size_t k = size_t(u) * across + t;
      const Range p = near(papers, t, u);
      const bool inked = inks[k].high >= inks[k].low, blank = papers[k].high >= papers[k].low;
      const bool light = inked && inks[k].high > LIGHT * (p.high ? p.high : 255), shaded = blank && papers[k].low < SHADED * p.high;
      doubts.light += light, doubts.shaded += shaded;
      doubt.at<uint8_t>(u, t) = light || shaded;
    }
  cv::dilate(doubt, doubt, cv::Mat::ones(3, 3, CV_8U));
  doubts.all = across * down, doubts.decided = cv::countNonZero(doubt);
  if (told)
    *told = doubts;
  // Rectangles of tiles, each with room around it so that its edge changes little.
  const int room = ppi / 8;
  const Box page_box(0, 0, width, height);
  std::vector<std::pair<Box, Box>> parts; // what is wanted, and what the threshold sees
  int64_t seen = 0;
  for (int u = 0; u < down; ++u)
    for (int t = 0; t < across; ++t) {
      if (!doubt.at<uint8_t>(u, t))
        continue;
      int right = t, bottom = u;
      while (right + 1 < across && doubt.at<uint8_t>(u, right + 1))
        ++right;
      const auto full = [&](int v) { return cv::countNonZero(doubt(cv::Rect(t, v, right - t + 1, 1))) == right - t + 1; };
      while (bottom + 1 < down && full(bottom + 1))
        ++bottom;
      doubt(cv::Rect(t, u, right - t + 1, bottom - u + 1)).setTo(0);
      const Box own = Box(t * TILE, u * TILE, (right - t + 1) * TILE, (bottom - u + 1) * TILE) & page_box;
      parts.emplace_back(own, Box(own.x - room, own.y - room, own.width + 2 * room, own.height + 2 * room) & page_box);
      seen += parts.back().second.area();
    }
  if (parts.empty())
    return out;
  // The whole page once is less work, and pale letters are judged by the page around them.
  if (seen > int64_t(width) * height || levels_of(gray, out, ppi).data()) {
    int ignored = 0;
    const cv::Mat found = mask_of(gray, ppi, ignored);
    for (const auto &part : parts)
      found(part.first).copyTo(out(part.first));
    return out;
  }
  for (const auto &[own, wide] : parts) {
    const cv::Mat part = gray(wide).clone();
    cv::Mat found = binarise(part, ppi);
    open_loops(found, part, ppi);
    found(own - wide.tl()).copyTo(out(own));
  }
  return out;
}
