// Codes the bitmaps of all shapes, each from its own pixels or from a similar shape.
//
// Every pixel is predicted from pixels coded before it, near and far, and from the
// pixels around the same place in the similar shape. The mixer weighs them.
#pragma once

#include "glyphs.h"
#include "mixer.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <vector>

namespace shn {

struct Picture {
  int width = 0, height = 0;
  int like = -1; // earlier picture of nearly the same size, or none
  std::vector<uint8_t> pixels;
};

class PictureCoder {
public:
  static constexpr int MOST = 1 << 23; // pictures

  PictureCoder(Mixer &mixer, int size_kind, int plain_kind, int like_kind)
      : mixer_(mixer), size_(size_kind), plain_(plain_kind), like_(like_kind) {}

  void code(std::vector<Picture> &all) {
    const int count = mixer_.number(size_, int(all.size()), {1});
    if (count < 0 || count > MOST)
      throw std::runtime_error(count < 0 ? "damaged file" : "beyond the limits of the format");
    all.resize(size_t(count));
    std::vector<std::array<int, 2>> shift(all.size());
    if (mixer_.encoding())
      choose(all, shift);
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
        int off[2];
        for (int k = 0; k < 2; ++k) {
          off[k] = mixer_.number(size_, shift[i][k], {10u + uint32_t(k)});
          if (std::abs(off[k]) > SHIFT)
            throw std::runtime_error("damaged file");
        }
        pixels(p, &old, off[0], off[1]);
      } else {
        p.like = -1;
        p.width = 1 + mixer_.number(size_, p.width - 1, {8});
        p.height = 1 + mixer_.number(size_, p.height - 1, {9, 100u + uint32_t(std::min(p.width / 8, 40))});
        size(p);
        pixels(p, nullptr, 0, 0);
      }
    }
  }

  std::vector<double> cost; // bits spent before each picture, statistics only

  double spent() const { return mixer_.bits(size_) + mixer_.bits(plain_) + mixer_.bits(like_); }

private:
  static constexpr int SHIFT = 2, APART = 3, MARGIN = 8, PERINK = 34, FAR = 2; // how a similar picture is looked for
  static constexpr int64_t MOST_PIXELS = int64_t(1) << 31; // of all pictures, so that no file can ask for all memory
  static constexpr int64_t MOST_ROWS = int64_t(1) << 28; // each takes a word of memory, however narrow
  int64_t total_ = 0, rows_ = 0;
  static constexpr int EDGE = 10; // blank margin, so that contexts need no checks

  static int centred(int old, int now) { return (old - old / 2) - (now - now / 2); }

  // Rows of bits, <right> columns in from the edge, to count the pixels two pictures share.
  struct Packed {
    int rows = 0, words = 0, ink = 0;
    std::vector<uint64_t> bits;
    std::vector<uint16_t> inks; // of each row
    Packed() = default;
    Packed(const Picture &from, int right) : rows(from.height), words((from.width + MARGIN * 2) / 64 + 1), bits(size_t(rows) * words), inks(size_t(rows)) {
      for (int y = 0; y < rows; ++y) {
        uint64_t *row = &bits[size_t(y) * words];
        glyphs::pack(&from.pixels[size_t(y) * from.width], from.width, row, right);
        int here = 0;
        for (int i = 0; i < words; ++i)
          here += __builtin_popcountll(row[i]);
        inks[y] = uint16_t(std::min(here, 65535)), ink += here;
      }
    }
    // No shift to the side can make them share more than the lesser ink of each two rows.
    int most(const Packed &other, int up) const {
      const int from = std::max(0, -up), end = std::min(rows, other.rows - up);
      const uint16_t *a = inks.data(), *b = other.inks.data() + up;
      uint32_t out = 0;
      for (int y = from; y < end; ++y)
        out += std::min(a[y], b[y]);
      return int(out);
    }
    int shared(const Packed &other, int up) const {
      const int both = std::min(words, other.words);
      int out = 0;
      for (int y = std::max(0, -up), end = std::min(rows, other.rows - up); y < end; ++y)
        for (int i = 0; i < both; ++i)
          out += __builtin_popcountll(bits[size_t(y) * words + i] & other.bits[size_t(y + up) * other.words + i]);
      return out;
    }
  };

  // For the encoder: the earlier picture, and the place of it, with the fewest pixels that differ.
  void choose(std::vector<Picture> &all, std::vector<std::array<int, 2>> &shift) {
    std::vector<Packed> known(all.size());
    std::map<std::pair<int, int>, std::vector<int>> sizes; // by height and width
    for (size_t i = 0; i < all.size(); ++i) {
      Picture &p = all[i];
      known[i] = Packed(p, MARGIN);
      // Past this many the picture is better coded on its own.
      int64_t least = std::max<int64_t>(2, (int64_t(PERINK) * known[i].ink + 50) / 100);
      const int ink = known[i].ink;
      p.like = -1;
      Packed moved[2 * MARGIN + 1];
      for (int height = p.height - APART; height <= p.height + APART; ++height)
        for (int width = p.width - APART; width <= p.width + APART; ++width) {
          const auto same = sizes.find({height, width});
          if (same == sizes.end())
            continue;
          const int sx = centred(width, p.width), sy = centred(height, p.height);
          for (const int j : same->second) {
            if (std::abs(known[j].ink - ink) >= least)
              continue;
            for (int dy = -SHIFT; dy <= SHIFT; ++dy) {
              if (int64_t(known[j].ink) + ink - 2 * known[i].most(known[j], sy + dy) + FAR * std::abs(dy) >= least)
                continue;
              for (int dx = -SHIFT; dx <= SHIFT; ++dx) {
                const int right = MARGIN + sx + dx;
                Packed &mine = moved[right];
                if (!mine.words)
                  mine = Packed(p, right);
                const int64_t differ = int64_t(known[j].ink) + ink - 2 * mine.shared(known[j], sy + dy) + FAR * (std::abs(dx) + std::abs(dy));
                if (differ < least)
                  least = differ, p.like = j, shift[i] = {dx, dy};
              }
            }
          }
        }
      sizes[{p.height, p.width}].push_back(int(i));
    }
  }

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
    static constexpr int AHEAD = 7;
    const uint8_t *row;
    uint32_t bits = 0;
    explicit Around(const uint8_t *r) : row(r) { // before column 0
      for (int x = -EDGE; x < AHEAD; ++x)
        bits = bits << 1 | row[x];
    }
    void to(int x) { bits = bits << 1 | row[x + AHEAD]; }
    uint32_t span(int from, int last) const { return bits >> (AHEAD - last) & ((1u << (last - from + 1)) - 1); }
  };

  void pixels(Picture &p, const Picture *old, int dx, int dy) {
    const int w = p.width, h = p.height, stride = w + 2 * EDGE;
    std::vector<uint8_t> grid(size_t(stride) * (h + EDGE));
    // The similar picture, centred on this one.
    std::vector<uint8_t> other;
    if (old) {
      other.resize(size_t(stride) * (h + 2 * EDGE));
      const int sx = centred(old->width, w) + dx, sy = centred(old->height, h) + dy;
      for (int y = -EDGE; y < h + EDGE; ++y)
        for (int x = -EDGE; x < w + EDGE; ++x) {
          const int u = x + sx, v = y + sy;
          if (u >= 0 && v >= 0 && u < old->width && v < old->height)
            other[size_t(y + EDGE) * stride + x + EDGE] = old->pixels[size_t(v) * old->width + u];
        }
    }
    std::vector<int> column(w + 6, 0); // rows since the pixel above changed, one column of margin
    std::vector<uint8_t> edge1(w, 31); // columns to the next change of colour in the row above
    for (int y = 0; y < h; ++y) {
      uint8_t *r0 = &grid[size_t(y + EDGE) * stride + EDGE];
      Around b(r0 - stride), c(r0 - 2 * stride), d(r0 - 3 * stride);
      const uint8_t *e = r0 - 4 * stride, *g = r0 - 6 * stride, *i7 = r0 - 7 * stride;
      const auto at = [](const uint8_t *row, int u) { return uint32_t(row[u]); };
      const uint8_t *o = old ? &other[size_t(y + EDGE) * stride + EDGE] : r0; // or anything
      Around q0(o), q1(old ? o - stride : o), p1(old ? o + stride : o);
      const uint8_t *q2 = old ? o - 2 * stride : o, *p2 = old ? o + 2 * stride : o;
      uint32_t behind = 0; // this row up to the pixel, the last one lowest
      int run = 0;
      const uint32_t top = uint32_t(std::min(y, 7)), bottom = uint32_t(std::min(h - 1 - y, 7));
      std::array<uint32_t, 12> before{}, now{}; // all that the contexts are made of
      bool fresh = false; // <before> is set
      for (int x = 0; x < w; ++x) {
        b.to(x), c.to(x), d.to(x);
        const uint32_t west = behind & 15, last = behind & 1, above = b.span(0, 0), right = b.span(1, 1);
        const uint32_t north = b.span(-3, 3), second = c.span(-2, 2), third = d.span(-1, 1);
        const uint32_t ten = (west & 3) << 8 | b.span(-2, 2) << 3 | c.span(-1, 1);
        const uint32_t sixteen = west << 12 | north << 5 | second;
        uint8_t &on = p.pixels[size_t(y) * w + x];
        if (old)
          q1.to(x), q0.to(x), p1.to(x);
        const uint32_t key = old ? ten << 10 | (q1.span(-1, 1) << 6 | q0.span(-1, 1) << 3 | p1.span(-1, 1)) << 1 | (west >> 2 & 1) : (third << 12 | (sixteen & 4095)) << 4 | west;
        Mixer::Sure &sure = mixer_.sure(old != nullptr, key);
        const bool sured = sure.sure();
        if (sured) {
          on = uint8_t(mixer_.code_sure(old ? like_ : plain_, sure, on));
        } else if (!old) {
          const uint32_t columns = uint32_t(std::min(column[x], 15)) << 12 | uint32_t(std::min(column[x + 1], 15)) << 8 | uint32_t(std::min(column[x + 2], 15)) << 4 | last << 3 | b.span(-1, 1);
          const uint32_t box = uint32_t(std::min(x, 7)) << 19 | uint32_t(std::min(w - 1 - x, 7)) << 16 | top << 13 | bottom << 10 | ten;
          const uint32_t tall = (west & 3) << 27 | b.span(-1, 1) << 24 | c.span(-4, 4) << 15 | d.span(-3, 3) << 8 | at(e, x - 2) << 7 | at(e, x - 1) << 6 | at(e, x) << 5 | at(e, x + 1) << 4 | at(g, x - 1) << 3 | at(g, x) << 2 | at(i7, x) << 1 | at(i7, x + 1);
          now = {ten, columns, box, sixteen << 8 ^ third << 4 ^ d.span(-3, 3) << 24, (b.bits & 0x5555u) << 16 | (c.bits >> 1 & 0x5555u) | (west & 3) << 30, tall,
                 b.span(-1, 1) << 12 | c.span(0, 0) << 11 | uint32_t(edge1[x]) << 6 | uint32_t(std::min(column[x + 3], 7)) << 3 | uint32_t(std::min(column[std::min(x + 5, w + 1)], 7)) |
                     (west & 3) << 16 | uint32_t(std::min(column[std::max(x - 1, 0)], 7)) << 20,
                 (b.bits & 0x9249u) << 16 | (d.bits & 0x9249u) | (behind & 0x49u) << 8,
                 0, (west & 3) << 6 | b.span(-2, 3), west % 4 << 2 | above << 1 | right, uint32_t(std::min(run, 7)) << 3 | uint32_t(std::min(column[x + 1], 7))};
          if (fresh && now == before)
            on = uint8_t(mixer_.again(on));
          else
            on = uint8_t(mixer_.pixel(plain_, on, {mix(1, now[0]), mix(2, now[1]), mix(3, now[2]), mix(4, now[3]), mix(5, now[4]), mix(6, now[5]), mix(7, now[6]), mix(8, now[7])},
                                      {now[9], now[10], now[11]}));
        } else {
          const uint32_t cross = q0.span(0, 0) << 4 | q0.span(1, 1) << 3 | q0.span(-1, -1) << 2 | p1.span(0, 0) << 1 | q1.span(0, 0);
          const uint32_t square = q1.span(-1, 1) << 6 | q0.span(-1, 1) << 3 | p1.span(-1, 1);
          const uint32_t block = (at(q2, x - 1) << 2 | at(q2, x) << 1 | at(q2, x + 1)) << 19 | q1.span(-2, 2) << 14 | q0.span(-2, 2) << 9 | p1.span(-2, 2) << 4 | at(p2, x - 1) << 2 | at(p2, x) << 1 | at(p2, x + 1);
          const uint32_t near = last << 3 | b.span(-1, 1);
          // How well the two agreed so far, here.
          const uint32_t agree = (last ^ q0.span(-1, -1)) << 3 | (above ^ q1.span(0, 0)) << 2 | (right ^ q1.span(1, 1)) << 1 | (b.span(-1, -1) ^ q1.span(-1, -1));
          now = {cross << 4 | near, square << 4 | near, block, block << 4 ^ near, square << 10 ^ ten, cross << 4 | agree, square << 8 | agree << 4 | near, ten, sixteen,
                 agree << 2 | q0.span(0, 0) << 1 | last, cross, near << 1 | p1.span(0, 0)};
          if (fresh && now == before)
            on = uint8_t(mixer_.again(on));
          else
            on = uint8_t(mixer_.pixel(like_, on, {mix(1, now[0]), mix(2, now[1]), mix(3, now[2]), mix(4, now[3]), mix(5, now[4]), mix(6, now[5]), mix(7, now[6]), mix(8, ten), mix(9, sixteen)},
                                      {now[9], now[10], now[11]}));
        }
        if (!sured)
          sure.learn(on), before = now, fresh = true;
        r0[x] = on;
        behind = behind << 1 | on;
        run = x && on == last ? run + 1 : 0;
        column[x + 1] = y && on == above ? column[x + 1] + 1 : 0;
      }
      for (int x = w - 1, next = 31; x >= 0; --x) {
        next = r0[x] != r0[x - 1] ? 0 : std::min(next + 1, 31);
        edge1[x] = uint8_t(next);
      }
    }
  }

  Mixer &mixer_;
  const int size_, plain_, like_;
};

} // namespace shn
