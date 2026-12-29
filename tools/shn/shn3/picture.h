// Frozen: this reads files that begin with SHN3, as written until 27 December 2026. Only ../picture.h changes.
// Codes the bitmaps of all shapes, each from its own pixels or from a similar shape.
//
// Every pixel is predicted from pixels coded before it, near and far, and from the
// pixels around the same place in the similar shape. The mixer weighs them.
#pragma once

#include "../picture.h"
#include "mixer.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace shn3 {

using shn::Picture;

class PictureCoder {
public:
  PictureCoder(Mixer &mixer, int size_kind, int plain_kind, int like_kind)
      : mixer_(mixer), size_(size_kind), plain_(plain_kind), like_(like_kind) {}

  void code(std::vector<Picture> &all) {
    const int count = mixer_.number(size_, int(all.size()), {1});
    if (count < 0 || count > shn::PictureCoder::MOST)
      throw std::runtime_error(count < 0 ? "damaged file" : "beyond the limits of the format");
    all.resize(size_t(count));
    for (size_t i = 0; i < all.size(); ++i) {
      cost.push_back(spent());
      Picture &p = all[i];
      const int similar = i ? mixer_.flag(size_, p.like >= 0, {2, 3u + (i < 200)}) : 0;
      if (similar) {
        int bits = 0;
        while (size_t(1) << bits < i)
          ++bits;
        p.like = bits ? mixer_.symbol(size_, p.like, bits, {5}) : 0;
        if (p.like >= int(i))
          throw std::runtime_error("damaged file");
        const Picture &old = all[p.like];
        p.width = old.width + mixer_.number(size_, p.width - old.width, {6});
        p.height = old.height + mixer_.number(size_, p.height - old.height, {7});
        size(p);
        pixels(p, &old);
      } else {
        p.like = -1;
        p.width = 1 + mixer_.number(size_, p.width - 1, {8});
        p.height = 1 + mixer_.number(size_, p.height - 1, {9, 100u + uint32_t(std::min(p.width / 8, 40))});
        size(p);
        pixels(p, nullptr);
      }
    }
  }

  std::vector<double> cost; // bits spent before each picture, statistics only

  double spent() const { return mixer_.bits(size_) + mixer_.bits(plain_) + mixer_.bits(like_); }

private:
  static constexpr int64_t MOST_PIXELS = int64_t(1) << 31; // of all pictures, so that no file can ask for all memory
  static constexpr int64_t MOST_ROWS = int64_t(1) << 28; // each takes a word of memory, however narrow
  int64_t total_ = 0, rows_ = 0;
  static constexpr int EDGE = 6; // blank margin, so that contexts need no checks

  void size(Picture &p) {
    if (p.width < 1 || p.height < 1 || p.width > 65535 || p.height > 65535)
      throw std::runtime_error("damaged file");
    if ((total_ += int64_t(p.width) * p.height) > MOST_PIXELS || (rows_ += p.height) > MOST_ROWS)
      throw std::runtime_error("beyond the limits of the format");
    p.pixels.resize(size_t(p.width) * p.height);
  }

  static uint32_t mix(uint32_t salt, uint32_t a, uint32_t b = 0) {
    uint32_t h = (a ^ salt * 0x9E3779B1u) * 0x85EBCA6Bu;
    h = (h ^ h >> 15 ^ b) * 0xC2B2AE35u;
    return h ^ h >> 13;
  }

  // The pixels of a row around column x as bits, the last one lowest. Moves on with x.
  struct Around {
    static constexpr int AHEAD = 5;
    const uint8_t *row;
    uint32_t bits = 0;
    explicit Around(const uint8_t *r) : row(r) { // before column 0
      for (int x = -EDGE; x < AHEAD; ++x)
        bits = bits << 1 | row[x];
    }
    void to(int x) { bits = bits << 1 | row[x + AHEAD]; }
    uint32_t span(int from, int last) const { return bits >> (AHEAD - last) & ((1u << (last - from + 1)) - 1); }
  };

  void pixels(Picture &p, const Picture *old) {
    const int w = p.width, h = p.height, stride = w + 2 * EDGE;
    std::vector<uint8_t> grid(size_t(stride) * (h + EDGE));
    // The similar picture, centred on this one.
    std::vector<uint8_t> other;
    if (old) {
      other.resize(size_t(stride) * (h + 2 * EDGE));
      const int sx = (old->width - old->width / 2) - (w - w / 2), sy = (old->height - old->height / 2) - (h - h / 2);
      for (int y = -EDGE; y < h + EDGE; ++y)
        for (int x = -EDGE; x < w + EDGE; ++x) {
          const int u = x + sx, v = y + sy;
          if (u >= 0 && v >= 0 && u < old->width && v < old->height)
            other[size_t(y + EDGE) * stride + x + EDGE] = old->pixels[size_t(v) * old->width + u];
        }
    }
    std::vector<int> column(w); // rows since the pixel above changed
    for (int y = 0; y < h; ++y) {
      uint8_t *r0 = &grid[size_t(y + EDGE) * stride + EDGE];
      Around b(r0 - stride), c(r0 - 2 * stride), d(r0 - 3 * stride), e(r0 - 4 * stride), f(r0 - 5 * stride);
      const uint8_t *o = old ? &other[size_t(y + EDGE) * stride + EDGE] : r0; // or anything
      Around q0(o), q1(old ? o - stride : o), q2(old ? o - 2 * stride : o), p1(old ? o + stride : o), p2(old ? o + 2 * stride : o);
      uint32_t behind = 0; // this row up to the pixel, the last one lowest
      int run = 0;
      std::array<uint32_t, 5> before{}, now{}; // all that the contexts are made of
      for (int x = 0; x < w; ++x) {
        b.to(x), c.to(x), d.to(x), e.to(x), f.to(x);
        const uint32_t west = behind & 15, last = behind & 1, above = b.span(0, 0), right = b.span(1, 1);
        const uint32_t north = b.span(-3, 3), second = c.span(-2, 2), third = d.span(-1, 1);
        const uint32_t ten = (west & 3) << 8 | b.span(-2, 2) << 3 | c.span(-1, 1);
        const uint32_t sixteen = west << 12 | north << 5 | second;
        const uint32_t wide = (behind & 63) << 16 | b.span(-5, 5) << 5 | second;
        const uint32_t far = third << 16 | e.span(-1, 1) << 10 | f.span(-1, 1) << 4 | last << 1 | above;
        const uint32_t runs = uint32_t(std::min(run, 63)) << 8 | uint32_t(std::min(column[x], 31)) << 2 | right << 1 | last;
        uint8_t &on = p.pixels[size_t(y) * w + x];
        if (!old) {
          now = {sixteen, wide, far, runs, d.span(-3, 3)};
          if (x && now == before)
            on = uint8_t(mixer_.again(on));
          else
          on = uint8_t(mixer_.pixel(plain_, on, {mix(1, ten), mix(2, sixteen), mix(3, wide), mix(4, sixteen, third << 8 | d.span(-3, 3)), mix(5, far),
                                                 mix(6, runs, above), mix(7, sixteen, runs), mix(8, west & 1, north >> 2 & 7)}));
        } else {
          q2.to(x), q1.to(x), q0.to(x), p1.to(x), p2.to(x);
          const uint32_t cross = q0.span(0, 0) << 4 | q0.span(1, 1) << 3 | q0.span(-1, -1) << 2 | p1.span(0, 0) << 1 | q1.span(0, 0);
          const uint32_t square = q1.span(-1, 1) << 6 | q0.span(-1, 1) << 3 | p1.span(-1, 1);
          const uint32_t block = q2.span(-1, 1) << 19 | q1.span(-2, 2) << 14 | q0.span(-2, 2) << 9 | p1.span(-2, 2) << 4 | p2.span(-1, 1);
          const uint32_t near = last << 3 | b.span(-1, 1);
          // How well the two agreed so far, here.
          const uint32_t agree = (last ^ q0.span(-1, -1)) << 3 | (above ^ q1.span(0, 0)) << 2 | (right ^ q1.span(1, 1)) << 1 | (b.span(-1, -1) ^ q1.span(-1, -1));
          now = {sixteen, block, agree};
          if (x && now == before)
            on = uint8_t(mixer_.again(on));
          else
          on = uint8_t(mixer_.pixel(like_, on, {mix(1, cross, near), mix(2, square, near), mix(3, block), mix(4, block, near), mix(5, square, ten),
                                                mix(6, cross, agree), mix(7, square, agree << 4 | near), mix(8, ten), mix(9, sixteen)}));
        }
        before = now;
        r0[x] = on;
        behind = behind << 1 | on;
        run = x && on == last ? run + 1 : 0;
        column[x] = y && on == above ? column[x] + 1 : 0;
      }
    }
  }

  Mixer &mixer_;
  const int size_, plain_, like_;
};

} // namespace shn3
