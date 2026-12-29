// Explains a mark as one or more letters plus patches.
//
// Which letters are chosen only decides what the mark costs, not what it shows:
// every connected difference that is larger than the limit and does not hug an edge
// becomes a patch, which restores the pixels of the scan. A broken b set as an h
// gets a patch that turns it back into the broken b. What is left are differences
// within <reach> pixels of an edge and specks up to the limit. Paper counts like ink:
// a narrow gap may move, but not close, because that is all that tells a small 6 from
// a 0. The result must also have the holes of the original and may not fall into
// more pieces, or smaller specks are patched as well. A 3 whose hairlines are gone keeps
// all its thick strokes, but nobody can read it. For the same reason even a few pixels are
// put back if they lie further than <reach> + 1 from the letter: they end a thin stroke.
//
// Among letters that need the same patches, the one with the fewest differing pixels
// wins.
//
// A mark may also be a run of touching letters, and is then set from several. A slanting
// stroke of a Chinese character can be built like that too, from slivers of other letters:
// each of its teeth is only a speck, but together they look torn. So a run must be made of
// parts as wide as letters, and differ no more than letters do.
//
// Some differences are not excused, though each is small: ink that is gone in one place of a
// mark and there in another (ink_moved), and too many wrong pixels in a mark or in a stretch
// of it that is clogged with ink (too_many, clogged_and_changed).
//
// Rows run bottom up.
#pragma once

#include "gpu.h"
#include "parallel.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <immintrin.h>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

namespace compose {

using Window = unsigned __int128;
constexpr int MAX_LETTER = 118; // widest letter that fits a window with its margin

struct Grid {
  int width = 0, height = 0;
  std::vector<uint8_t> at; // row by row

  Grid() = default;
  Grid(int w, int h) : width(w), height(h), at(size_t(w) * h) {}
  bool inside(int x, int y) const { return x >= 0 && y >= 0 && x < width && y < height; }
  bool get(int x, int y) const { return inside(x, y) && at[size_t(y) * width + x]; }
  uint8_t &operator()(int x, int y) { return at[size_t(y) * width + x]; }
};

// The same with every pixel grown to a disc.
inline Grid grown(const Grid &g, int reach) {
  Grid out(g.width, g.height);
  for (int y = 0; y < g.height; ++y)
    for (int x = 0; x < g.width; ++x)
      if (g.at[size_t(y) * g.width + x])
        for (int dy = -reach; dy <= reach; ++dy) {
          const int half = int(std::lround(std::sqrt(double(reach * reach - dy * dy))));
          for (int dx = -half; dx <= half; ++dx)
            if (g.inside(x + dx, y + dy))
              out(x + dx, y + dy) = 1;
        }
  return out;
}

// Pixels of paper right beside the ink.
inline int outline(const Grid &g) {
  int count = 0;
  for (int y = -1; y <= g.height; ++y)
    for (int x = -1; x <= g.width; ++x)
      count += !g.get(x, y) && (g.get(x - 1, y) || g.get(x + 1, y) || g.get(x, y - 1) || g.get(x, y + 1));
  return count;
}

// Up to 64 pixels, zeros and ones, as a word. The first is the lowest bit.
inline uint64_t packed(const uint8_t *from, int count) {
  uint64_t out = 0;
  int x = 0;
  for (; x + 8 <= count; x += 8) {
    uint64_t eight;
    std::memcpy(&eight, from + x, 8);
    out |= _pext_u64(eight, 0x0101010101010101) << x;
  }
  for (; x < count; ++x)
    out |= uint64_t(from[x] != 0) << x;
  return out;
}

// A grid with 64 pixels to a word. Bits past the width are always 0.
struct Bits {
  int width = 0, height = 0, words = 0;
  std::vector<uint64_t> at;
  Bits() = default;
  Bits(int w, int h) : width(w), height(h), words((w + 63) / 64), at(size_t(words) * h) {}
  // The grid with a margin of blank paper.
  explicit Bits(const Grid &g, int pad = 0) : Bits(g.width + 2 * pad, g.height + 2 * pad) {
    for (int y = 0; y < g.height; ++y) {
      uint64_t *to = row(y + pad);
      const uint8_t *from = g.at.data() + size_t(y) * g.width;
      for (int x = 0; x < g.width; x += 64) {
        const uint64_t word = packed(from + x, std::min(64, g.width - x));
        const int i = (x + pad) >> 6, shift = (x + pad) & 63;
        to[i] |= word << shift;
        if (shift && i + 1 < words)
          to[i + 1] |= word >> (64 - shift);
      }
    }
  }
  uint64_t *row(int y) { return at.data() + size_t(y) * words; }
  const uint64_t *row(int y) const { return at.data() + size_t(y) * words; }
  uint64_t tail() const { return width & 63 ? (uint64_t(1) << (width & 63)) - 1 : ~uint64_t(0); } // of the last word
  bool inside(int x, int y) const { return x >= 0 && y >= 0 && x < width && y < height; }
  bool get(int x, int y) const { return inside(x, y) && row(y)[x >> 6] >> (x & 63) & 1; }
  void set(int x, int y, bool on) {
    const uint64_t bit = uint64_t(1) << (x & 63);
    uint64_t &word = row(y)[x >> 6];
    word = on ? word | bit : word & ~bit;
  }
  Bits inverted() const {
    Bits out = *this;
    for (int y = 0; y < height; ++y)
      for (int i = 0; i < words; ++i)
        out.row(y)[i] = ~row(y)[i] & (i == words - 1 ? tail() : ~uint64_t(0));
    return out;
  }
  // 128 pixels of a row from column x on. Nothing lies outside of the grid.
  Window window(int y, int x) const {
    if (y < 0 || y >= height)
      return 0;
    const int first = x >> 6, shift = x & 63;
    const uint64_t *r = row(y);
    const auto word = [&](int i) { return i >= 0 && i < words ? r[i] : 0; };
    const uint64_t a = word(first), b = word(first + 1), c = word(first + 2);
    const uint64_t low = shift ? a >> shift | b << (64 - shift) : a, high = shift ? b >> shift | c << (64 - shift) : b;
    return Window(high) << 64 | low;
  }
  // First column from x on whose pixel is <on>, or the width.
  int next(int y, int x, bool on) const {
    const uint64_t *r = row(y);
    for (int i = x >> 6; i < words; ++i) {
      uint64_t word = on ? r[i] : ~r[i];
      if (i == x >> 6)
        word &= ~uint64_t(0) << (x & 63);
      if (word)
        return std::min(width, i * 64 + __builtin_ctzll(word));
    }
    return width;
  }
};

// As grown() for grids.
inline Bits grown(const Bits &g, int reach) {
  Bits out(g.width, g.height), wide(g.width, g.height);
  int done = 0; // <wide> holds the rows grown by this much to either side
  wide.at = g.at;
  // From the narrowest rows of the disc to the widest.
  for (int dy = reach; dy >= 0; --dy) {
    const int half = int(std::lround(std::sqrt(double(reach * reach - dy * dy))));
    for (; done < half; ++done)
      for (int y = 0; y < g.height; ++y) {
        uint64_t *r = wide.row(y), before = 0;
        for (int i = 0; i < g.words; ++i) {
          const uint64_t word = r[i], after = i + 1 < g.words ? r[i + 1] : 0;
          r[i] = word | word << 1 | before >> 63 | word >> 1 | after << 63;
          before = word;
        }
        r[g.words - 1] &= g.tail();
      }
    for (int side = dy ? -1 : 1; side <= 1; side += 2)
      for (int y = std::max(0, -side * dy); y < std::min(g.height, g.height - side * dy); ++y) {
        const uint64_t *from = wide.row(y);
        uint64_t *to = out.row(y + side * dy);
        for (int i = 0; i < g.words; ++i)
          to[i] |= from[i];
      }
  }
  return out;
}

// Regions of ink, or of paper, of at least min_area pixels. Ink connects diagonally, so
// paper does not. Paper that reaches the border does not count.
inline int count_regions(const Bits &g, bool ink, int min_area) {
  struct Run {
    int left, right, region; // [left, right)
  };
  struct Region {
    int parent, area;
    bool open;
  };
  thread_local std::vector<Run> runs;
  thread_local std::vector<Region> regions;
  runs.clear(), regions.clear();
  const auto find = [&](int i) {
    while (regions[i].parent != i)
      i = regions[i].parent = regions[regions[i].parent].parent;
    return i;
  };
  size_t above = 0, row = 0; // where the runs of the row above and of this row begin
  for (int y = 0; y < g.height; ++y) {
    above = row, row = runs.size();
    size_t k = above;
    for (int left = g.next(y, 0, ink); left < g.width;) {
      const int right = g.next(y, left, !ink);
      int region = -1;
      while (k < row && runs[k].right + ink <= left)
        ++k;
      for (size_t j = k; j < row && runs[j].left < right + ink; ++j) {
        const int other = find(runs[j].region);
        if (region < 0) {
          region = other;
        } else if (other != region) {
          regions[other].parent = region;
          regions[region].area += regions[other].area;
          regions[region].open |= regions[other].open;
        }
      }
      if (region < 0) {
        region = int(regions.size());
        regions.push_back({region, 0, false});
      }
      regions[region].area += right - left;
      regions[region].open |= !ink && (y == 0 || y == g.height - 1 || left == 0 || right == g.width);
      runs.push_back({left, right, region});
      left = right < g.width ? g.next(y, right, ink) : g.width;
    }
  }
  int count = 0;
  for (size_t i = 0; i < regions.size(); ++i)
    count += regions[i].parent == int(i) && !regions[i].open && regions[i].area >= min_area;
  return count;
}

inline int count_holes(const Bits &g, int min_area) { return count_regions(g, false, min_area); }
inline int count_pieces(const Bits &g, int min_area) { return count_regions(g, true, min_area); }

inline int count(Window w) { return __builtin_popcountll(uint64_t(w)) + __builtin_popcountll(uint64_t(w >> 64)); }

// Grown by one pixel, diagonals too.
inline Bits widened(const Bits &g) {
  Bits out(g.width, g.height);
  for (int y = 0; y < g.height; ++y) {
    uint64_t *to = out.row(y);
    for (int v = std::max(y - 1, 0); v <= std::min(y + 1, g.height - 1); ++v) {
      const uint64_t *from = g.row(v);
      for (int i = 0; i < g.words; ++i)
        to[i] |= from[i] | from[i] << 1 | from[i] >> 1 | (i ? from[i - 1] >> 63 : 0) | (i + 1 < g.words ? from[i + 1] << 63 : 0);
    }
    to[g.words - 1] &= out.tail();
  }
  return out;
}

// Three bitmaps of windows, for four rows at a time: the low words of all rows, then the high
// ones. The core is the ink grown by the reach, the wide core that by one more pixel.
struct Rows {
  static constexpr int SPARE = 4; // rows past the end that may be read
  int count = 0;
  std::vector<uint64_t> at; // body low, core low, body high, core high, wide core low, wide core high

  Rows() = default;
  explicit Rows(int n) : count(n), at(size_t(6) * (n + SPARE)) {}
  uint64_t *column(int i) { return at.data() + size_t(i) * (count + SPARE); }
  const uint64_t *column(int i) const { return at.data() + size_t(i) * (count + SPARE); }
  void set(int y, Window body, Window core, Window wide) {
    column(0)[y] = uint64_t(body), column(1)[y] = uint64_t(core);
    column(2)[y] = uint64_t(body >> 64), column(3)[y] = uint64_t(core >> 64);
    column(4)[y] = uint64_t(wide), column(5)[y] = uint64_t(wide >> 64);
  }
};

struct Letter {
  int id = 0;
  Grid grid;
  Bits bits;
  Rows rows; // with a margin of reach
  std::array<int, 3> ink{}; // without its first 0, 1 or 2 columns
};

struct Part {
  int letter, dx, dy; // index into the alphabet, place in the box of the mark
};

// Pixels to add to, or to take away from, the letters of a mark.
struct Patch {
  bool add = false;
  int owner = 0; // part that the patch moves with
  int x = 0, y = 0;
  Grid pixels;
};

struct Solution {
  double bits = std::numeric_limits<double>::infinity();
  double score = std::numeric_limits<double>::infinity(); // bits, and a price for every differing pixel
  int differing = 0;                                      // pixels
  std::vector<Part> parts;
  std::vector<Patch> patches;
  bool moved = false; // ink is gone in one place and there in another, and no patch mends it
};

class Composer {
public:
  // A stretch of a mark, as wide as a broad letter. With less than <paper> white pixels in a column
  // on average it is clogged with ink, and no more than <most> pixels may differ in it, for each of
  // its width and height. Width 0: do not look.
  struct Stretch {
    int width = 0;
    double paper = 0, most = 0;
  };

  // <most>: the same for a whole mark, clogged or not.
  Composer(int reach, int limit, int hole, double most, Stretch stretch, bool on_card = false)
      : reach_(reach), limit_(limit), hole_(hole), most_(most), stretch_(stretch), setter_(on_card ? new gpu::Setter(reach) : nullptr) {}

  static constexpr int MOVED = 3; // pixels of ink that are missing in a letter while as many stand elsewhere
  static constexpr double LETTER_BITS = 9, JOIN_BITS = 4, PATCH_BITS = 16, PIXEL_BITS = 0.8, DOUBT = 0.3, STRAY = 1.5;

  // Price of a mark that keeps its own bitmap.
  static double own_bits(int width, int height) { return 3.2 * (width + height); }

  void add(int id, const Grid &grid) {
    if (grid.width > MAX_LETTER)
      return;
    Letter l;
    l.id = id;
    l.grid = grid;
    l.bits = Bits(grid);
    const Bits body(grid, reach_), core = grown(body, reach_), wide = widened(core);
    for (int cut = 0; cut < int(l.ink.size()); ++cut)
      for (int y = 0; y < grid.height; ++y)
        for (int x = cut; x < grid.width; ++x)
          l.ink[cut] += grid.get(x, y);
    std::vector<Window> bodies, cores;
    l.rows = Rows(body.height);
    for (int y = 0; y < body.height; ++y) {
      bodies.push_back(body.window(y, 0)), cores.push_back(core.window(y, 0));
      l.rows.set(y, bodies.back(), cores.back(), wide.window(y, 0));
    }
    for (int y = body.height; y < body.height + Rows::SPARE; ++y)
      l.rows.set(y, 0, ~Window(0), ~Window(0)); // ink there is not the business of the letter
    if (setter_)
      setter_->add_letter({grid.width, grid.height, bodies.data(), cores.data()});
    const int k = int(letters_.size());
    std::vector<int> &same = by_width_[grid.width];
    same.insert(std::upper_bound(same.begin(), same.end(), grid.height, [&](int h, int other) { return h < letters_[other].grid.height; }), k);
    by_size_[{grid.width, grid.height}].push_back(k);
    letters_.push_back(std::move(l));
    widths_.push_back(grid.width);
    std::vector<int> sorted = widths_;
    std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end());
    usual_width_ = sorted[sorted.size() / 2];
  }

  // What is a speck on a letter is a good part of a comma.
  int limit_for(const Grid &mark) const {
    return std::min(limit_, int(std::count(mark.at.begin(), mark.at.end(), 1)) / 16);
  }

  int id(int letter) const { return letters_[letter].id; }
  size_t size() const { return letters_.size(); }

  // The cheapest way to set the mark from the alphabet.
  Solution solve(const Grid &mark) const { return solve(mark, limit_for(mark)); }
  Solution solve(const Grid &mark, int limit) const {
    const Source source(mark, reach_);
    const Target target(mark, *this);
    Solution best;
    for (const Part &p : singles(source))
      improve(best, target, {p}, limit);
    if (may_split(mark, best)) {
      std::vector<gpu::Hit> hits;
      // A trip to the card costs about as much as a small search.
      const bool on_card = setter_ && size_t(mark.width) * size() > CARD_TRIP;
      if (on_card)
        setter_->splits({source.mark()}, hits), sort_steps(hits);
      improve_run(best, target, on_card ? split(source, hits.data(), hits.data() + hits.size()) : split(source), limit);
    }
    // Then no speck is excused, whatever the letter: were it only for this one, a worse letter would win.
    return best.moved ? solve(mark, 0) : best;
  }

  // The same for many marks at once.
  std::vector<Solution> solve(const std::vector<Grid> &marks) const {
    std::vector<int> limits(marks.size());
    for (size_t i = 0; i < marks.size(); ++i)
      limits[i] = limit_for(marks[i]);
    return solve(marks, limits);
  }
  std::vector<Solution> solve(const std::vector<Grid> &marks, const std::vector<int> &limits) const {
    std::vector<Solution> best(marks.size());
    if (!setter_) {
      parallel(marks.size(), [&](size_t i) { best[i] = solve(marks[i], limits[i]); });
      return best;
    }
    std::vector<std::unique_ptr<Source>> sources(marks.size());
    std::vector<std::unique_ptr<Target>> targets(marks.size());
    std::vector<int> wide;
    parallel(marks.size(), [&](size_t i) {
      sources[i].reset(new Source(marks[i], reach_));
      targets[i].reset(new Target(marks[i], *this));
    });
    std::vector<gpu::Mark> ask;
    std::vector<gpu::Hit> hits;
    for (const auto &source : sources)
      ask.push_back(source->mark());
    setter_->singles(ask, hits);
    std::vector<size_t> first = by_mark(hits, marks.size());
    parallel(marks.size(), [&](size_t i) {
      gpu::Hit *begin = hits.data() + first[i], *end = hits.data() + first[i + 1];
      std::sort(begin, end, [](const gpu::Hit &a, const gpu::Hit &b) { return std::tie(a.letter, a.dy, a.dx) < std::tie(b.letter, b.dy, b.dx); });
      for (const Part &p : singles(begin, end))
        improve(best[i], *targets[i], {p}, limits[i]);
    });
    ask.clear();
    for (size_t i = 0; i < marks.size(); ++i)
      if (may_split(marks[i], best[i]))
        wide.push_back(int(i)), ask.push_back(sources[i]->mark());
    setter_->splits(ask, hits);
    first = by_mark(hits, wide.size());
    parallel(wide.size(), [&](size_t k) {
      const int i = wide[k];
      std::vector<gpu::Hit> own(hits.begin() + first[k], hits.begin() + first[k + 1]);
      sort_steps(own);
      improve_run(best[i], *targets[i], split(*sources[i], own.data(), own.data() + own.size()), limits[i]);
    });
    std::vector<size_t> again;
    std::vector<Grid> moved;
    for (size_t i = 0; i < marks.size(); ++i)
      if (best[i].moved)
        again.push_back(i), moved.push_back(marks[i]);
    if (!again.empty()) {
      std::vector<Solution> other = solve(moved, std::vector<int>(again.size()));
      for (size_t k = 0; k < again.size(); ++k)
        best[again[k]] = std::move(other[k]);
    }
    return best;
  }

  // Patches and price of given parts.
  Solution check(const Grid &mark, std::vector<Part> parts) const { return check(mark, std::move(parts), limit_for(mark)); }
  Solution check(const Grid &mark, std::vector<Part> parts, int limit) const {
    if (parts.empty())
      return {};
    const Target target(mark, *this);
    Solution s = check(target, parts, limit);
    return s.moved ? check(target, std::move(parts), 0) : s;
  }

private:
#ifdef __EMSCRIPTEN__
  static constexpr size_t CARD_TRIP = SIZE_MAX; // columns times letters. A trip takes milliseconds there.
#else
  static constexpr size_t CARD_TRIP = 4000;
#endif

  bool may_split(const Grid &mark, const Solution &best) const { return mark.width > usual_width_ * 6 / 5 && best.bits > LETTER_BITS + PATCH_BITS; }

  // Groups hits by mark. Those of mark i then start at the i-th number.
  static std::vector<size_t> by_mark(std::vector<gpu::Hit> &hits, size_t marks) {
    std::vector<size_t> first(marks + 1);
    for (const gpu::Hit &h : hits)
      ++first[h.mark + 1];
    for (size_t i = 0; i < marks; ++i)
      first[i + 1] += first[i];
    std::vector<size_t> next = first;
    std::vector<gpu::Hit> sorted(hits.size());
    for (const gpu::Hit &h : hits)
      sorted[next[h.mark]++] = h;
    hits.swap(sorted);
    return first;
  }

  // The order in which split() looks at them.
  static void sort_steps(std::vector<gpu::Hit> &hits) {
    std::sort(hits.begin(), hits.end(), [](const gpu::Hit &a, const gpu::Hit &b) { return std::tie(a.x, a.letter, a.dx, a.dy) < std::tie(b.x, b.letter, b.dx, b.dy); });
  }

  // A mark on a margin of paper, with what every check of it needs.
  struct Target {
    Target(const Grid &mark, const Composer &c)
        : ink(mark, c.pad()), near_ink(grown(ink, c.reach_)), near_paper(grown(ink.inverted(), c.reach_)), holes(count_holes(ink, c.hole_)), pieces(count_pieces(ink, c.hole_)) {}
    Bits ink, near_ink, near_paper;
    int holes, pieces;
  };

  int pad() const { return 2 * reach_ + 4; }

  Solution check(const Target &target, std::vector<Part> parts, int limit) const {
    Solution s;
    if (parts.empty())
      return s;
    const int pad = this->pad();
    const Bits &a = target.ink;
    Bits c(a.width, a.height);
    for (const Part &p : parts)
      if (!draw(letters_[p.letter].bits, p.dx + pad, p.dy + pad, c))
        return s;
    const Bits lost = away(a, c, grown(c, reach_), target.near_paper), extra = away(c, a, target.near_ink, grown(c.inverted(), reach_));
    const int holes = target.holes, pieces = target.pieces;
    for (;; limit /= 2) {
      Bits result = c;
      std::vector<Patch> patches;
      collect(a, c, lost, true, limit, patches, result);
      collect(c, a, extra, false, limit, patches, result);
      if (count_holes(result, hole_) == holes && count_pieces(result, hole_) <= pieces) {
        s.bits = parts.size() * (LETTER_BITS + JOIN_BITS) - JOIN_BITS;
        for (Patch &p : patches) {
          p.x -= pad, p.y -= pad;
          if (p.add) {
            p.owner = nearest(parts, p);
            p.x -= parts[p.owner].dx, p.y -= parts[p.owner].dy;
            s.patches.push_back(std::move(p));
          } else {
            take_away(parts, p, s.patches);
          }
        }
        for (const Patch &p : s.patches)
          s.bits += std::fma(PIXEL_BITS, double(std::count(p.pixels.at.begin(), p.pixels.at.end(), 1)), PATCH_BITS);
        const int differing = distance(a, result);
        if (too_many(differing, a) || clogged_and_changed(a, result))
          return Solution{};
        s.moved = limit && ink_moved(target, result, lost, extra);
        s.differing = differing;
        s.score = std::fma(DOUBT, differing, s.bits);
        s.parts = std::move(parts);
        return s;
      }
      if (!limit)
        return s;
    }
  }

public:
  // Whether another bitmap can stand for the mark without any patch.
  bool same(const Grid &mark, const Grid &other, int dx, int dy) const {
    const Target target(mark, *this);
    const Bits &a = target.ink;
    Bits c(a.width, a.height);
    if (!draw(Bits(other), dx + pad(), dy + pad(), c) || target.holes != count_holes(c, hole_) || count_pieces(c, hole_) > target.pieces)
      return false;
    std::vector<Patch> patches;
    Bits result = c;
    const Bits lost = away(a, c, grown(c, reach_), target.near_paper), extra = away(c, a, target.near_ink, grown(c.inverted(), reach_));
    collect(a, c, lost, true, limit_for(mark), patches, result);
    collect(c, a, extra, false, limit_for(mark), patches, result);
    return patches.empty() && !ink_moved(target, c, lost, extra) && !too_many(distance(a, c), a) && !clogged_and_changed(a, c);
  }

private:
  static int count(const Bits &a) {
    int ink = 0;
    for (const uint64_t word : a.at)
      ink += __builtin_popcountll(word);
    return ink;
  }

  // Where the thin strokes of the scan are pale, a u is two stems with a spur below, and an n the same with
  // a spur above. Each spur is a speck so small that it would be excused. But ink that is gone in one place and
  // there in another, of the same mark, is no noise. <lost> and <extra> are the specks before any patch.
  bool ink_moved(const Target &target, const Bits &result, const Bits &lost, const Bits &extra) const {
    return limit_ && count(lost) >= MOVED && count(extra) >= MOVED && count(away(target.ink, result, grown(result, reach_), target.near_paper)) >= MOVED &&
           count(away(result, target.ink, target.near_ink, grown(result.inverted(), reach_))) >= MOVED;
  }

  static int distance(const Bits &a, const Bits &b) {
    int count = 0;
    for (size_t i = 0; i < a.at.size(); ++i)
      count += __builtin_popcountll(a.at[i] ^ b.at[i]);
    return count;
  }

  // Each within a pixel of the edge, and yet another letter: a 3 whose gaps are clogged is an a then.
  bool too_many(int differing, const Bits &mark) const { return differing > most_ * (mark.width + mark.height - 4 * pad()); }

  // The same for letters that touch: in a whole word the few wrong pixels of an s that became an a do not
  // count for much, so each stretch is looked at. Paper above and below its ink does not count.
  bool clogged_and_changed(const Bits &mark, const Bits &result) const {
    const int left = pad(), width = mark.width - 2 * left, wide = std::min(stretch_.width, width);
    if (wide <= 0)
      return false;
    struct Column {
      int ink = 0, differing = 0, low = std::numeric_limits<int>::max(), high = -1;
    };
    static thread_local std::vector<Column> columns;
    columns.assign(mark.width, Column{});
    for (int y = 0; y < mark.height; ++y)
      for (int i = 0; i < mark.words; ++i) {
        const uint64_t ink = mark.row(y)[i];
        for (uint64_t rest = ink ^ result.row(y)[i]; rest; rest &= rest - 1)
          ++columns[i * 64 + __builtin_ctzll(rest)].differing;
        for (uint64_t rest = ink; rest; rest &= rest - 1) {
          Column &c = columns[i * 64 + __builtin_ctzll(rest)];
          ++c.ink, c.low = std::min(c.low, y), c.high = y;
        }
      }
    for (int x = left; x + wide <= left + width; ++x) {
      Column all;
      for (int i = x; i < x + wide; ++i) {
        const Column &c = columns[i];
        all.ink += c.ink, all.differing += c.differing, all.low = std::min(all.low, c.low), all.high = std::max(all.high, c.high);
      }
      const int height = all.high - all.low + 1; // a rule or a dash is lower than letters are
      if (all.ink && height * 5 >= wide * 3 && all.differing > stretch_.most * (wide + height) && height - double(all.ink) / wide < stretch_.paper)
        return true;
    }
    return false;
  }

  // Sets the ink of g in out. False if some of it lies outside.
  static bool draw(const Bits &g, int dx, int dy, Bits &out) {
    if (dx < 0 || dy < 0 || dx + g.width > out.width || dy + g.height > out.height) {
      for (int y = 0; y < g.height; ++y)
        for (int x = g.next(y, 0, true); x < g.width; x = x + 1 < g.width ? g.next(y, x + 1, true) : g.width) {
          if (!out.inside(x + dx, y + dy))
            return false;
          out.set(x + dx, y + dy, true);
        }
      return true;
    }
    const int skip = dx >> 6, shift = dx & 63;
    for (int y = 0; y < g.height; ++y) {
      const uint64_t *from = g.row(y);
      uint64_t *to = out.row(y + dy) + skip;
      for (int i = 0; i < g.words; ++i) {
        to[i] |= from[i] << shift;
        if (shift && from[i] >> (64 - shift))
          to[i + 1] |= from[i] >> (64 - shift);
      }
    }
    return true;
  }

  void improve(Solution &best, const Target &target, const std::vector<Part> &parts, int limit) const {
    Solution s = check(target, parts, limit);
    if (s.score < best.score)
      best = std::move(s);
  }

  // The same for a run of letters, unless it is a stroke made of slivers.
  void improve_run(Solution &best, const Target &target, const std::vector<Part> &parts, int limit) const {
    const int count = int(parts.size()), width = target.ink.width - 2 * pad(), height = target.ink.height - 2 * pad();
    if (count > 1 && width * 4 < count * height)
      return;
    Solution s = check(target, parts, limit);
    if (s.score >= best.score)
      return;
    int ink = 0;
    for (const uint64_t word : target.ink.at)
      ink += __builtin_popcountll(word);
    if (count == 1 || s.differing * 5 <= ink)
      best = std::move(s);
  }

  // Ink of a that b lacks, and that lies away from the ink of b, or deep inside a, where
  // b has a gap that a closed.
  static Bits away(const Bits &a, const Bits &b, const Bits &near_b, const Bits &near_paper) {
    Bits out(a.width, a.height);
    for (size_t i = 0; i < out.at.size(); ++i)
      out.at[i] = a.at[i] & ~b.at[i] & ~(near_b.at[i] & near_paper.at[i]);
    return out;
  }

  // Ink of a that lies away from b, in patches of more than <limit> pixels. Each takes
  // the edge pixels next to it along, so that it joins the ink it belongs to.
  void collect(const Bits &a, const Bits &b, Bits away, bool add, int limit, std::vector<Patch> &out, Bits &result) const {
    std::vector<std::pair<int, int>> blob;
    Bits close; // b grown by one more, once it is needed
    for (int y0 = 0; y0 < a.height; ++y0)
      for (int x0 = away.next(y0, 0, true); x0 < a.width; x0 = away.next(y0, x0, true)) {
        blob.assign(1, {x0, y0});
        away.set(x0, y0, false);
        for (size_t i = 0; i < blob.size(); ++i)
          for (int y = blob[i].second - 1; y <= blob[i].second + 1; ++y)
            for (int x = blob[i].first - 1; x <= blob[i].first + 1; ++x)
              if (away.get(x, y))
                away.set(x, y, false), blob.push_back({x, y});
        if (add && !close.words)
          close = grown(b, reach_ + 1);
        const bool stroke = add && std::any_of(blob.begin(), blob.end(), [&](const auto &p) { return !close.get(p.first, p.second); });
        if (int(blob.size()) <= limit && !stroke)
          continue;
        int left = a.width, right = 0, low = a.height, high = 0;
        for (const auto &[x, y] : blob)
          left = std::min(left, x), right = std::max(right, x), low = std::min(low, y), high = std::max(high, y);
        left = std::max(left - reach_, 0), low = std::max(low - reach_, 0);
        right = std::min(right + reach_, a.width - 1), high = std::min(high + reach_, a.height - 1);
        Grid seed(right - left + 1, high - low + 1);
        for (const auto &[x, y] : blob)
          seed(x - left, y - low) = 1;
        Patch p;
        p.add = add, p.x = left, p.y = low;
        p.pixels = grown(seed, reach_);
        for (int y = low; y <= high; ++y)
          for (int x = left; x <= right; ++x) {
            uint8_t &on = p.pixels(x - left, y - low);
            on = on && a.get(x, y) && !b.get(x, y);
            if (on)
              result.set(x, y, add);
          }
        out.push_back(std::move(p));
      }
  }

  // A patch only touches its own letter, or it would wipe out a neighbour. Where
  // letters overlap, each loses its share.
  void take_away(const std::vector<Part> &parts, const Patch &p, std::vector<Patch> &out) const {
    for (size_t k = 0; k < parts.size(); ++k) {
      const Grid &g = letters_[parts[k].letter].grid;
      const int ox = p.x - parts[k].dx, oy = p.y - parts[k].dy;
      int left = p.pixels.width, right = -1, low = p.pixels.height, high = -1;
      const auto shared = [&](int x, int y) { return p.pixels.get(x, y) && g.get(x + ox, y + oy); };
      for (int y = 0; y < p.pixels.height; ++y)
        for (int x = 0; x < p.pixels.width; ++x)
          if (shared(x, y))
            left = std::min(left, x), right = std::max(right, x), low = std::min(low, y), high = std::max(high, y);
      if (right < 0)
        continue;
      Patch part;
      part.owner = int(k), part.x = ox + left, part.y = oy + low;
      part.pixels = Grid(right - left + 1, high - low + 1);
      for (int y = low; y <= high; ++y)
        for (int x = left; x <= right; ++x)
          part.pixels(x - left, y - low) = shared(x, y);
      out.push_back(std::move(part));
    }
  }

  int nearest(const std::vector<Part> &parts, const Patch &p) const {
    int best = 0;
    double distance = 1e9;
    for (size_t i = 0; i < parts.size(); ++i) {
      const Grid &g = letters_[parts[i].letter].grid;
      const double d = std::abs(parts[i].dx + g.width / 2.0 - p.x - p.pixels.width / 2.0) - g.width / 2.0;
      if (d < distance)
        distance = d, best = int(i);
    }
    return best;
  }

  // A mark with what the search needs to know about it.
  struct Source {
    Source(const Grid &g, int reach) : grid(g), body(g), core(grown(Bits(g, reach), reach)), wide(widened(grown(Bits(g, reach + 1), reach))), sums(size_t(g.width + 1) * (g.height + 1)), windows(g.width + 2 * BEFORE) {
      for (int y = 0; y < g.height; ++y)
        for (int x = 0; x < g.width; ++x)
          sum(x + 1, y + 1) = sum(x, y + 1) + sum(x + 1, y) - sum(x, y) + g.at[size_t(y) * g.width + x];
    }
    int &sum(int x, int y) { return sums[size_t(y) * (grid.width + 1) + x]; }
    // Ink in the columns [x0, x1) and rows [y0, y1).
    int ink(int x0, int x1, int y0, int y1) const {
      x0 = std::clamp(x0, 0, grid.width), x1 = std::clamp(x1, x0, grid.width);
      y0 = std::clamp(y0, 0, grid.height), y1 = std::clamp(y1, y0, grid.height);
      const auto at = [&](int x, int y) { return sums[size_t(y) * (grid.width + 1) + x]; };
      return at(x1, y1) - at(x0, y1) - at(x1, y0) + at(x0, y0);
    }
    const Grid &grid;
    // For a search on the card.
    gpu::Mark mark() const { return {grid.width, grid.height, body.words, core.words, body.at.data(), core.at.data(), sums.data()}; }
    Bits body, core, wide;
    std::vector<int> sums;

    // What a letter at column dx is compared with. Row 0 is <ABOVE> rows below the mark.
    static constexpr int ABOVE = 24, BEFORE = 12;
    const Rows &rows_at(int dx, int reach) const {
      Rows &r = windows[dx + BEFORE];
      if (!r.count) {
        r = Rows(grid.height + 2 * ABOVE);
        for (int y = -reach - 1; y <= grid.height + reach; ++y)
          r.set(y + ABOVE, body.window(y, dx - reach), core.window(y + reach, dx), wide.window(y + reach + 1, dx + 1));
      }
      return r;
    }
    mutable std::vector<Rows> windows; // by dx, made when first asked for. A mark is searched by one thread.
  };

  // A letter in some column of a mark, to be tried at several heights. As a <BLOCK> it stands
  // for the nine places around it, and apart() is no more than the least of them.
  template <bool BLOCK> class Trial {
  public:
    // Ink of the mark counts in the letter's own columns, from <from> on.
    Trial(const Letter &l, const Source &m, int dx, int from, int reach)
        : letter_(l), mark_(m), rows_(m.rows_at(dx, reach)), reach_(reach), narrow_(l.grid.width + 2 * reach <= 64) {
      // Of a block those columns count that do so in all of its places.
      const int end = std::max(dx + l.grid.width - BLOCK, dx);
      from = std::min(std::max(from, dx + BLOCK), end);
      const Window columns = ((Window(1) << (end - from)) - 1) << (from - dx + reach);
      low_ = uint64_t(columns), high_ = uint64_t(columns >> 64);
      left_ = std::clamp(from, 0, m.grid.width), right_ = std::clamp(end, left_, m.grid.width);
      all_ = below(m.grid.height);
    }

    // Ink of either away from the other's if the letter stands at dy. Gives up above the
    // bound, and returns more than the bound then.
    int apart(int dy, int bound) const {
      int sum = outside(dy);
      const int rows = letter_.rows.count;
      for (int start : {4, 0, 8}) // rows far apart first
        for (int k = start; k < rows && sum <= bound; k += 12)
          sum += narrow_ ? stray<1>(k, dy) : stray<2>(k, dy);
      return sum;
    }

    // All pixels that differ, in the columns that count.
    int differing(int dy) const {
      int sum = outside(dy);
      const int y = first(dy);
      const uint64_t *a = rows_.column(0) + y, *b = letter_.rows.column(0), *c = rows_.column(2) + y, *d = letter_.rows.column(2);
      for (int k = 0; k < letter_.rows.count; ++k)
        sum += __builtin_popcountll((a[k] ^ b[k]) & low_) + __builtin_popcountll((c[k] ^ d[k]) & high_);
      return sum;
    }

  private:
    int first(int dy) const { return Source::ABOVE + dy - reach_; }
    // Ink below row y, in the columns that count.
    int below(int y) const {
      const int *row = mark_.sums.data() + size_t(std::clamp(y, 0, mark_.grid.height)) * (mark_.grid.width + 1);
      return row[right_] - row[left_];
    }
    // Ink under and over the letter.
    int outside(int dy) const { return below(dy - reach_ - BLOCK) + all_ - below(dy + letter_.grid.height + reach_ + BLOCK); }

    static __m256i load(const uint64_t *at) { return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(at)); }

    // Four rows from the k-th on. The two kinds of stray ink have no pixel in common.
    template <int WIDE> int stray(int k, int dy) const {
      const int y = first(dy) + k;
      int sum = 0;
      for (int i = 0; i < 2 * WIDE; i += 2) {
        const __m256i columns = _mm256_set1_epi64x(int64_t(i ? high_ : low_));
        const int core = BLOCK ? 4 + i / 2 : i + 1;
        const __m256i lost = _mm256_andnot_si256(load(letter_.rows.column(core) + k), _mm256_and_si256(load(rows_.column(i) + y), columns));
        const __m256i out = _mm256_or_si256(lost, _mm256_andnot_si256(load(rows_.column(core) + y), load(letter_.rows.column(i) + k)));
        if (_mm256_testz_si256(out, out))
          continue;
        alignas(32) uint64_t word[4];
        _mm256_store_si256(reinterpret_cast<__m256i *>(word), out);
        sum += __builtin_popcountll(word[0]) + __builtin_popcountll(word[1]) + __builtin_popcountll(word[2]) + __builtin_popcountll(word[3]);
      }
      return sum;
    }

    const Letter &letter_;
    const Source &mark_;
    const Rows &rows_;
    const int reach_;
    const bool narrow_;
    uint64_t low_, high_;
    int left_, right_, all_;
  };

  // How far a letter may stand from the bottom and the top of a mark: how much ink the
  // columns [from, to) hold below each height, turned around. For no more ink than <most>.
  struct Heights {
    static constexpr int MOST = 128;
    std::array<short, MOST> under, over; // highest row with at most so much ink below it, lowest with so much above
    Heights(const Source &m, int from, int to, int most) {
      const int high = m.grid.height, step = m.grid.width + 1;
      const int *left = m.sums.data() + from, *right = m.sums.data() + to;
      const int all = right[size_t(high) * step] - left[size_t(high) * step];
      const auto below = [&](int y) { return right[size_t(y) * step] - left[size_t(y) * step]; };
      int y = 0, z = high;
      for (int ink = 0; ink <= std::min(most, MOST - 1); ++ink) {
        while (y < high && below(y + 1) <= ink)
          ++y;
        while (z > 0 && all - below(z - 1) <= ink)
          --z;
        under[ink] = short(y < high ? y : FAR), over[ink] = short(z > 0 ? z : -FAR);
      }
    }
    static constexpr int FAR = 10000;
  };

  // Most stray ink with which a price can still be below <limit>. All of it differs as
  // well, unless the letter begins before the columns that count.
  static int affordable(double limit, bool whole) {
    return int(std::clamp(std::floor(limit / (whole ? STRAY + DOUBT : STRAY) + 1e-6), -1.0, 1e6));
  }
  // The same if at least so many pixels differ anyway.
  static int affordable(double limit, bool whole, int differing) {
    return std::min(affordable(limit, whole), affordable(limit - DOUBT * differing, false));
  }

  // The best place of each of the few best letters. Of equal letters the first ones count,
  // whatever the order in which they are tried. Those of a similar size go first: once good
  // ones are found, the others fail early.
  std::vector<Part> singles(const Source &m) const {
    constexpr int SLACK = 8;
    static const std::vector<std::pair<int, int>> sizes = [] {
      std::vector<std::pair<int, int>> out;
      for (int w = -SLACK; w <= SLACK; ++w)
        for (int h = -SLACK; h <= SLACK; ++h)
          out.push_back({w, h});
      std::stable_sort(out.begin(), out.end(), [](const auto &a, const auto &b) { return std::abs(a.first) + std::abs(a.second) < std::abs(b.first) + std::abs(b.second); });
      return out;
    }();
    std::vector<std::pair<double, Part>> best;
    for (const auto &[w, h] : sizes) {
      const auto letters = by_size_.find({m.grid.width + w, m.grid.height + h});
      if (letters == by_size_.end())
        continue;
      for (int k : letters->second)
        try_single(m, k, best);
    }
    return parts_of(best);
  }

  void try_single(const Source &m, int k, std::vector<std::pair<double, Part>> &best) const {
    const Letter &l = letters_[k];
    const int dw = m.grid.width - l.grid.width, dh = m.grid.height - l.grid.height;
    const int bound = m.grid.width + m.grid.height;
    std::pair<double, Part> own{worst(best), {k, 0, 0}};
    const bool first = best.size() == KEEP && k < best.back().second.letter; // than the one it would push out
    bool placed = false;
    // Three columns by three heights at a time.
    const int last_dx = std::max(dw, 0) + 1, last_dy = std::max(dh, 0) + 1;
    for (int left = std::min(dw, 0) - 1; left <= last_dx; left += 3) {
      std::array<int, 3> beside, differing, most;
      const auto spare = [&] { // stray ink that the letter may have in the best of the columns
        int out = -1;
        for (int i = 0; i < 3 && left + i <= last_dx; ++i) {
          most[i] = std::min(bound, affordable(own.first, left + i >= 0, differing[i]));
          out = std::max(out, most[i] - beside[i]);
        }
        return out;
      };
      for (int i = 0; i < 3; ++i) {
        const int dx = left + i;
        beside[i] = m.ink(0, dx - reach_, 0, m.grid.height) + m.ink(dx + l.grid.width + reach_, m.grid.width, 0, m.grid.height);
        // Wherever it stands, the pixels that differ are no fewer than what one has more ink.
        differing[i] = dx >= -2 ? beside[i] + std::abs(m.ink(dx, dx + l.grid.width, 0, m.grid.height) - l.ink[std::max(-dx, 0)]) : 0;
      }
      int room = spare();
      if (room < 0)
        continue;
      const Trial<true> block(l, m, left + 1, 0, reach_);
      std::array<std::optional<Trial<false>>, 3> trials;
      for (int low = std::min(dh, 0) - 1; low <= last_dy; low += 3) {
        if (block.apart(low + 1, room) > room)
          continue;
        for (int i = 0; i < 3 && left + i <= last_dx; ++i) {
          const int dx = left + i;
          if (beside[i] > most[i])
            continue;
          if (!trials[i])
            trials[i].emplace(l, m, dx, 0, reach_);
          for (int dy = low; dy <= std::min(low + 2, last_dy); ++dy) {
            const int sum = beside[i] + trials[i]->apart(dy, most[i] - beside[i]);
            if (sum > most[i])
              continue;
            const double score = price(sum, beside[i] + trials[i]->differing(dy));
            // Of equal places the lowest counts, then the leftmost.
            if (score < own.first || (score == own.first && (placed ? std::tie(dy, dx) < std::tie(own.second.dy, own.second.dx) : first)))
              own = {score, {k, dx, dy}}, placed = true, room = spare();
          }
        }
      }
    }
    if (placed)
      keep(best, own);
  }

  // The same from the places that the card found, by letter, dy and dx.
  static std::vector<Part> singles(const gpu::Hit *hit, const gpu::Hit *end) {
    std::vector<std::pair<double, Part>> best;
    while (hit != end) {
      const int k = hit->letter;
      std::pair<double, Part> own{worst(best), {k, 0, 0}};
      for (; hit != end && hit->letter == k; ++hit) {
        const double score = price(hit->sum, hit->differing);
        if (score < own.first)
          own = {score, {k, hit->dx, hit->dy}};
      }
      keep(best, own);
    }
    return parts_of(best);
  }

  // Prices that tie on paper differ in their last bit, and that bit picks the letter. The
  // rounding is spelled out, or the compiler would choose it. STRAY * sum is exact.
  static double price(int sum, int differing, double before = 0) { return std::fma(DOUBT, differing, before + STRAY * sum); }

  static constexpr size_t KEEP = 3;
  static double worst(const std::vector<std::pair<double, Part>> &best) { return best.size() < KEEP ? 1e9 : best.back().first; }
  static void keep(std::vector<std::pair<double, Part>> &best, const std::pair<double, Part> &own) {
    if (own.first >= 1e9)
      return;
    best.insert(std::upper_bound(best.begin(), best.end(), own, [](const auto &a, const auto &b) { return std::tie(a.first, a.second.letter) < std::tie(b.first, b.second.letter); }), own);
    if (best.size() > KEEP)
      best.pop_back();
  }
  static std::vector<Part> parts_of(const std::vector<std::pair<double, Part>> &best) {
    std::vector<Part> out;
    for (const auto &b : best)
      out.push_back(b.second);
    return out;
  }

  // Cuts a run of touching letters: the cheapest path through its columns.
  // <hit> to <end> are the places that the card found, in the order of the loops below.
  std::vector<Part> split(const Source &m) const { return split(m, nullptr, nullptr); }
  std::vector<Part> split(const Source &m, const gpu::Hit *hit, const gpu::Hit *end) const {
    const bool found = hit;
    const Grid &mark = m.grid;
    constexpr double SKIP = 0.4;
    const double never = std::numeric_limits<double>::infinity();
    struct Step {
      double bits;
      int from;
      Part part; // letter < 0: an empty column
    };
    std::vector<Step> path(mark.width + 1, {never, 0, {-1, 0, 0}});
    path[0].bits = 0;
    // The price of leaving all ink from a column on as it is, which is always possible. So
    // <reachable> is the price of a whole path, and what must end above it can be dropped.
    std::vector<double> bare_from(mark.width + 1);
    for (int x = 0; x <= mark.width; ++x)
      bare_from[x] = SKIP * (mark.width - x) + STRAY * m.ink(x, mark.width, 0, mark.height);
    double reachable = bare_from[0];
    const auto at_least = [&](int x) { return std::min(bare_from[x], LETTER_BITS + JOIN_BITS) - 1e-6; }; // from column x on
    std::vector<std::unique_ptr<Heights>> heights(mark.width + 1); // of the columns from x to this one
    for (int x = 0; x < mark.width; ++x) {
      if (path[x].bits == never)
        continue;
      const auto offer = [&](int to, double bits, const Part &part) {
        to = std::min(to, mark.width);
        if (bits < path[to].bits)
          path[to] = {bits, x, part}, reachable = std::min(reachable, bits + bare_from[to]);
      };
      offer(x + 1, path[x].bits + SKIP + STRAY * m.ink(x, x + 1, 0, mark.height), {-1, 0, 0});
      // A path that is far behind will not win.
      double lowest = never;
      for (int k = x; k <= mark.width; ++k)
        lowest = std::min(lowest, path[k].bits);
      if (path[x].bits > lowest + 120 || path[x].bits + at_least(x) > reachable)
        continue;
      // Of equal offers the first one counts: from the lowest column, then by letter, dx and dy.
      const auto place = [&](int k, int dx, int dy, int sum, int differing) {
        const double bits = price(sum, differing, path[x].bits + LETTER_BITS + JOIN_BITS);
        Step &step = path[std::min(dx + letters_[k].grid.width, mark.width)];
        if (bits < step.bits || (bits == step.bits && step.from == x && step.part.letter >= 0 && std::tie(k, dx, dy) < std::tie(step.part.letter, step.part.dx, step.part.dy)))
          step = {bits, x, {k, dx, dy}}, reachable = std::min(reachable, bits + bare_from[&step - path.data()]);
      };
      while (hit != end && hit->x < x)
        ++hit;
      for (; hit != end && hit->x == x; ++hit)
        place(hit->letter, hit->dx, hit->dy, hit->sum, hit->differing);
      for (auto &h : heights)
        h.reset();
      // The widest first, as they may end the path.
      for (int width = std::min(int(MAX_LETTER), mark.width + 3 - x); !found && width >= 3; --width) {
        const std::vector<int> &letters = by_width_[width];
        if (letters.empty())
          continue;
        // The letter begins in one of three columns: x - 2, x - 1 or x.
        std::array<int, 3> to, ink;
        std::array<double, 3> bare;
        std::array<const Heights *, 3> room;
        // It must beat what reaches the same column already, and also its ink left as it is.
        // That path comes to be in the end, so that a letter above it never counts.
        const auto spare = [&](int i) { return std::min({path[to[i]].bits, bare[i], reachable - at_least(to[i])}) - path[x].bits - LETTER_BITS - JOIN_BITS; };
        int lowest = std::numeric_limits<int>::max(); // letter that can fit
        for (int i = 0; i < 3; ++i) {
          to[i] = std::min(x - 2 + i + width, mark.width);
          ink[i] = m.ink(x, to[i], 0, mark.height);
          bare[i] = path[x].bits + SKIP * (to[i] - x) + STRAY * ink[i];
          const int cap = affordable(spare(i), i == 2);
          if (cap < 0)
            continue;
          if (!heights[to[i]]) // what can be spared only gets less
            heights[to[i]].reset(new Heights(m, x, to[i], affordable(spare(i), false)));
          room[i] = heights[to[i]].get();
          // Nearly all letters leave too much ink under or over them, wherever they stand.
          const int row = std::min(cap, Heights::MOST - 1);
          lowest = std::min(lowest, room[i]->over[row] - room[i]->under[row] - 2 * reach_);
        }
        auto letter = std::partition_point(letters.begin(), letters.end(), [&](int k) { return letters_[k].grid.height < lowest; });
        for (; letter != letters.end() && letters_[*letter].grid.height <= mark.height + 2; ++letter) {
          const Letter &l = letters_[*letter];
          const int bound = (l.grid.width + l.grid.height) * 2 / 5;
          // The pixels that differ are no fewer than what one has more ink.
          const auto most = [&](int i) { return std::min(bound, affordable(spare(i), i == 2, std::abs(ink[i] - l.ink[2 - i]))); };
          std::array<int, 3> allowed, first, last;
          int low = std::numeric_limits<int>::max(), high = std::numeric_limits<int>::min();
          for (int i = 0; i < 3; ++i) {
            allowed[i] = most(i), first[i] = 0, last[i] = -1;
            if (allowed[i] < 0)
              continue;
            const int row = std::min(allowed[i], Heights::MOST - 1);
            first[i] = std::max(-1, room[i]->over[row] - l.grid.height - reach_);
            last[i] = std::min(mark.height - l.grid.height + 1, room[i]->under[row] + reach_);
            if (first[i] <= last[i])
              low = std::min(low, first[i]), high = std::max(high, last[i]);
          }
          if (low > high)
            continue;
          const Trial<true> block(l, m, x - 1, x, reach_);
          std::array<std::optional<Trial<false>>, 3> trials;
          for (; low <= high; low += 3) {
            const int widest = *std::max_element(allowed.begin(), allowed.end());
            if (block.apart(low + 1, widest) > widest)
              continue;
            for (int i = 0; i < 3; ++i)
              for (int dy = std::max(low, first[i]); dy <= std::min(low + 2, last[i]); ++dy) {
                if (!trials[i])
                  trials[i].emplace(l, m, x - 2 + i, x, reach_);
                const int sum = trials[i]->apart(dy, allowed[i]);
                if (sum <= allowed[i]) {
                  place(*letter, x - 2 + i, dy, sum, trials[i]->differing(dy));
                  for (int j = 0; j < 3; ++j)
                    allowed[j] = std::min(allowed[j], most(j));
                }
              }
          }
        }
      }
    }
    std::vector<Part> parts;
    if (path[mark.width].bits < never)
      for (int x = mark.width; x > 0; x = path[x].from)
        if (path[x].part.letter >= 0)
          parts.push_back(path[x].part);
    std::reverse(parts.begin(), parts.end());
    return parts;
  }

  const int reach_, limit_, hole_;
  const double most_;
  const Stretch stretch_;
  const std::unique_ptr<gpu::Setter> setter_;
  int usual_width_ = 0;
  std::vector<int> widths_;
  std::vector<Letter> letters_;
  std::array<std::vector<int>, MAX_LETTER + 1> by_width_; // letters, the lowest first
  std::map<std::pair<int, int>, std::vector<int>> by_size_;
};

} // namespace compose
