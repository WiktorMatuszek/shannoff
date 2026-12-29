// jb2merge <in> <out> <tolerance> <slack> <join> <fuse> <hole> [<patch> <gap>]
//
// Reads a list of 1-bit pages (see cut.h) or a file of marks (see glyphs.h), merges
// near-duplicate marks and writes a file of marks with one set of shapes for the book.
//
// A mark may be replaced by a prototype only if, after alignment,
//
// * every ink pixel of either one lies within the tolerance of ink in the other,
//   so no ink appears or vanishes away from an edge, and
// * at most slack * (width + height) ink pixels lie further than tolerance - 1.
//
// The first rule alone lets small print through: at 7 pt and 400 ppi an 8 and a B
// are 2 px apart everywhere. Scanner noise reaches the limit in a few scattered
// pixels, another character reaches it along whole strokes.
//
// Clustering runs in three steps. Marks first form tight groups under both rules.
// Groups of three or more are averaged, which removes most scanner noise, and
// averages that pass the same rules against each other are fused. The remaining
// marks, which are noisy, then join the averaged prototype that is nearest to
// them, not the most used one, if it passes with the wider slack <join> and is no
// further away than the group's own marks usually are. Tolerance 0 merges
// identical marks only.
//
// With <hole> above 0, a mark and its prototype must also have the same number of
// enclosed holes of at least that many pixels.
//
// With <patch> above 0, the largest speck that may be wrong, marks are then set from an alphabet: one prototype per letter,
// whatever the weight of its strokes, and runs of touching letters cut into letters. From
// the start, no prototype may then fall into more pieces than its marks.
// compose.h says what keeps this from changing characters. With a tolerance of one pixel
// strokes are 3 px thick, and one or two pixels tell a u from an n and an 8 from a 3. Then no
// speck at all may be wrong. The same goes for small print at any resolution: letters lower
// than 11 times the tolerance, and those clogged with ink, get the rules of a smaller one,
// and an alphabet of their own. The patches go to <out>.patches, one per line: "patch", page, mark on the
// page, 1 to add or 0 to remove ink, place relative to the mark, size, and rows bottom
// up. "group", page, mark and number tell which marks must keep their distances, because
// they were cut from one. Group 0 must stay where it is.
//
// Encoders cut large shapes into tiles, and letters inside a frame with them. Marks that
// touch are therefore joined first. What touches a large shape is kept as it is.
// Long thin strokes become straight rules.

#include "compose.h"
#include "cut.h"
#include "glyphs.h"
#include "parallel.h"
#include "rule.h"

#include <malloc.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

// Whether to search on a CUDA card. If it is asked for but fails, so does the program.
bool on_card() {
  static const bool wanted = [] {
    const char *text = std::getenv("JB2_GPU");
    return text && std::atoi(text);
  }();
  return wanted;
}

// Seconds per phase, on the clock and of all threads, on stderr if JB2_TIMES is set.
void lap(const char *phase) {
  static const bool wanted = std::getenv("JB2_TIMES");
  static auto last = std::chrono::steady_clock::now();
  static std::clock_t spent = std::clock(); // by all threads
  const auto now = std::chrono::steady_clock::now();
  const std::clock_t cpu = std::clock();
  if (wanted && phase)
    std::fprintf(stderr, "%-9s wall %8.3f  cpu %8.3f\n", phase, std::chrono::duration<double>(now - last).count(), double(cpu - spent) / CLOCKS_PER_SEC);
  last = now, spent = cpu;
}

constexpr int WORDS = 3;           // canvas width in 64-bit words
constexpr int MAX_SIDE = 160;      // larger marks are never merged
constexpr int ROUNDS = 2;          // times tight groups are averaged and formed again
constexpr size_t MIN_CLEAN = 3;    // marks needed to trust an average
constexpr size_t BATCH = 1024;     // bitmaps searched at once
constexpr int SMALL = 11;          // times the tolerance: letters lower than that are small print
constexpr double CLOGGED = 4.5;    // the same for the paper in a column of a letter, clogged below that. In good print it is 6 or more.
constexpr int STRETCH = 14;        // the same: how wide a stretch of touching letters is looked at for that
constexpr double CHANGED = 0.9;    // pixels that may differ in a clogged stretch, for each of width and height
constexpr double FIT = 0.25;       // of the outline: how much of an average another letter may miss
constexpr double OUTLIER = 3;      // standard deviations from a group's own marks

using Row = std::array<uint64_t, WORDS>;

Row shifted(const Row &row, int dx) {
  Row out{};
  if (dx >= 0) {
    for (int i = WORDS - 1; i >= 0; --i)
      out[i] = row[i] << dx | (dx && i ? row[i - 1] >> (64 - dx) : 0);
  } else {
    dx = -dx;
    for (int i = 0; i < WORDS; ++i)
      out[i] = row[i] >> dx | (i + 1 < WORDS ? row[i + 1] << (64 - dx) : 0);
  }
  return out;
}

// Half-widths per row of the disc that OpenCV uses for the same tolerance.
int half_width(int tolerance, int dy) {
  return int(std::lround(std::sqrt(double(tolerance * tolerance - dy * dy))));
}

// The bitmaps of a glyph, word column by word column, so that four rows fit
// an instruction. A canvas of one word, enough for most letters, takes a third of the work.
struct Planes {
  // Ink, ink grown by the tolerance, by one pixel less, and the halo grown by one more pixel, diagonals too.
  enum Kind { BODY, HALO, CORE, NEAR, KINDS };
  int words = 0, rows = 0;                     // with SPARE blank rows
  std::vector<uint64_t> at;
  static constexpr int SPARE = 4;

  Planes() = default;
  Planes(int words, int rows) : words(words), rows(rows + SPARE), at(size_t(KINDS) * words * this->rows) {}
  uint64_t *column(Kind kind, int word) { return at.data() + size_t(kind * words + word) * rows; }
  const uint64_t *column(Kind kind, int word) const { return at.data() + size_t(kind * words + word) * rows; }
};

// A small bitmap on a padded canvas, with its dilations. Rows run bottom up.
struct Glyph {
  int width = 0, height = 0, pad = 0, ink = 0, holes = 0, pieces = 0;
  double cx = 0, cy = 0; // centroid in pixel units of the unpadded bitmap
  Planes planes;

  int rows() const { return planes.rows - Planes::SPARE; }
  bool at(int x, int y) const { return planes.column(Planes::BODY, (x + pad) >> 6)[y + pad] >> ((x + pad) & 63) & 1; }
};

struct Rule {
  int tolerance;
  double slack, join, fuse;
  int hole;
  int patch;
  int gap; // blank pixels between marks that move together
};

Glyph make_glyph(const std::vector<uint8_t> &pixels, int width, int height, const Rule &rule) {
  const int tolerance = rule.tolerance;
  Glyph g;
  g.width = width;
  g.height = height;
  g.pad = 2 * tolerance + 3;
  if (width + 2 * g.pad > 64 * WORDS)
    throw std::runtime_error("a mark is too wide for this tolerance");
  if (rule.hole) {
    compose::Grid grid(width, height);
    grid.at = pixels;
    const compose::Bits bits(grid);
    g.holes = compose::count_holes(bits, rule.hole);
    if (rule.patch) // plain merging is frozen without this rule
      g.pieces = compose::count_pieces(bits, rule.hole);
  }
  const int rows = height + 2 * g.pad;
  thread_local std::vector<Row> body, halo, core;
  body.assign(rows, Row{});
  double sx = 0, sy = 0;
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; x += 64) {
      const uint64_t word = compose::packed(&pixels[size_t(y) * width + x], std::min(64, width - x));
      const int i = (x + g.pad) >> 6, shift = (x + g.pad) & 63;
      body[y + g.pad][i] |= word << shift;
      if (shift && i + 1 < WORDS)
        body[y + g.pad][i + 1] |= word >> (64 - shift);
      const int count = __builtin_popcountll(word);
      g.ink += count;
      sy += double(count) * y; // whole numbers, so that the order does not matter
      int64_t sum = int64_t(count) * x;
      for (uint64_t left = word; left; left &= left - 1)
        sum += __builtin_ctzll(left);
      sx += double(sum);
    }
  g.cx = sx / std::max(g.ink, 1);
  g.cy = sy / std::max(g.ink, 1);
  const auto grow = [&](int reach, std::vector<Row> &out) {
    out.assign(rows, Row{});
    for (int dy = -reach; dy <= reach; ++dy) {
      const int half = half_width(reach, dy);
      for (int y = g.pad; y < g.pad + height; ++y)
        for (int dx = -half; dx <= half; ++dx) {
          const Row row = shifted(body[y], dx);
          for (int i = 0; i < WORDS; ++i)
            out[y + dy][i] |= row[i];
        }
    }
  };
  grow(tolerance, halo);
  grow(std::max(tolerance - 1, 0), core);
  g.planes = Planes((width + 2 * g.pad + 63) / 64, rows);
  for (int i = 0; i < g.planes.words; ++i)
    for (int y = 0; y < rows; ++y) {
      g.planes.column(Planes::BODY, i)[y] = body[y][i];
      g.planes.column(Planes::HALO, i)[y] = halo[y][i];
      g.planes.column(Planes::CORE, i)[y] = core[y][i];
      for (int v = std::max(y - 1, 0); v <= std::min(y + 1, rows - 1); ++v)
        g.planes.column(Planes::NEAR, i)[y] |= halo[v][i] | shifted(halo[v], 1)[i] | shifted(halo[v], -1)[i];
    }
  return g;
}

// Compares two glyphs, the second moved into the frame of the first, over the rows that
// hold ink of either. matches() makes sure that all ink stays on both canvases.
template <int WIDE> class Pair {
public:
  Pair(const Glyph &a, const Glyph &b) : a_(a), b_(b) {
    static const std::array<uint64_t, 64 * WORDS + Planes::SPARE> blank{};
    for (int kind = 0; kind < Planes::KINDS; ++kind)
      for (int i = 0; i < WIDE; ++i) {
        x_[kind][i] = i < a.planes.words ? a.planes.column(Planes::Kind(kind), i) : blank.data();
        y_[kind][i] = i < b.planes.words ? b.planes.column(Planes::Kind(kind), i) : blank.data();
      }
  }

  // Whether all ink of each lies in the <kind> of the other.
  bool inside(Planes::Kind kind, int dx, int dy) const {
    const int low = first(dy), high = last(dy), middle = low + (high - low) / 8 * 4;
    // The middle of a letter differs more often than its top and bottom.
    for (int y = middle; y < high; y += 4)
      if (!four_inside(kind, y, dx, dy))
        return false;
    for (int y = low; y < middle; y += 4)
      if (!four_inside(kind, y, dx, dy))
        return false;
    return true;
  }

  // Ink of either that lies outside the core of the other. Gives up above the limit.
  int strain(int dx, int dy, double limit) const {
    int count = 0;
    for (int y = first(dy); y < last(dy) && count <= limit; ++y)
      for (int i = 0; i < WIDE; ++i)
        count += __builtin_popcountll(x_[Planes::BODY][i][y] & ~moved(Planes::CORE, i, y - dy, dx)) +
                 __builtin_popcountll(moved(Planes::BODY, i, y - dy, dx) & ~x_[Planes::CORE][i][y]);
    return count;
  }

  // Pixels that differ.
  int distance(int dx, int dy) const {
    int count = 0;
    for (int y = first(dy); y < last(dy); ++y)
      for (int i = 0; i < WIDE; ++i)
        count += __builtin_popcountll(x_[Planes::BODY][i][y] ^ moved(Planes::BODY, i, y - dy, dx));
    return count;
  }

private:
  int first(int dy) const { return std::min(a_.pad, b_.pad + dy); }
  int last(int dy) const { return std::max(a_.pad + a_.height, b_.pad + dy + b_.height); }

  // Word i of a row of the second glyph after the move.
  uint64_t moved(Planes::Kind kind, int i, int v, int dx) const {
    const auto &from = y_[kind];
    if (dx > 0)
      return from[i][v] << dx | (i ? from[i - 1][v] >> (64 - dx) : 0);
    if (dx < 0)
      return from[i][v] >> -dx | (i + 1 < WIDE ? from[i + 1][v] << (64 + dx) : 0);
    return from[i][v];
  }

  static __m256i load(const uint64_t *at) { return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(at)); }

  // The same for four rows from v on.
  __m256i four_moved(Planes::Kind kind, int i, int v, int dx) const {
    const auto &from = y_[kind];
    const __m256i own = load(from[i] + v);
    if (dx > 0) {
      const __m256i out = _mm256_sll_epi64(own, _mm_cvtsi32_si128(dx));
      return i ? _mm256_or_si256(out, _mm256_srl_epi64(load(from[i - 1] + v), _mm_cvtsi32_si128(64 - dx))) : out;
    }
    if (dx < 0) {
      const __m256i out = _mm256_srl_epi64(own, _mm_cvtsi32_si128(-dx));
      return i + 1 < WIDE ? _mm256_or_si256(out, _mm256_sll_epi64(load(from[i + 1] + v), _mm_cvtsi32_si128(64 + dx))) : out;
    }
    return own;
  }

  bool four_inside(Planes::Kind kind, int y, int dx, int dy) const {
    __m256i out = _mm256_setzero_si256();
    for (int i = 0; i < WIDE; ++i)
      out = _mm256_or_si256(out, _mm256_or_si256(_mm256_andnot_si256(four_moved(kind, i, y - dy, dx), load(x_[Planes::BODY][i] + y)),
                                                 _mm256_andnot_si256(load(x_[kind][i] + y), four_moved(Planes::BODY, i, y - dy, dx))));
    return _mm256_testz_si256(out, out);
  }

  const Glyph &a_, &b_;
  const uint64_t *x_[Planes::KINDS][WIDE], *y_[Planes::KINDS][WIDE];
};

// std::lround, without the call.
int rounded(double x) { return int(x + std::copysign(0.49999999999999994, x)); }

struct Offset {
  int dx = 0, dy = 0;
  double distance = 0; // differing pixels per width + height
};


// Whether the prototype can stand for the mark: at one place at least,
//
// * all ink of either one lies within the tolerance of the other, and
// * at most slack * (width + height) of it lies further than tolerance - 1.
//
// Finds the place with the fewest differing pixels, unless they are too many to be
// below <bound>, which is in the unit of Offset::distance.
template <int WIDE>
bool matches_on(const Glyph &mark, const Glyph &proto, int tolerance, double allowed, Offset &found, double bound) {
  const Pair<WIDE> pair(mark, proto);
  const int dx = rounded(mark.cx - proto.cx), dy = rounded(mark.cy - proto.cy);
  const int reach = tolerance ? 1 : 0;
  const auto on_canvas = [&](int x, int y, int room) { // both boxes on the canvas of the mark
    return std::abs(x) < room && std::abs(y) < room && std::abs(x + proto.width - mark.width) < room && std::abs(y + proto.height - mark.height) < room;
  };
  // Nearly all pairs fail here, with one look for all nine places.
  if (!on_canvas(dx, dy, mark.pad + 1) || !pair.inside(Planes::NEAR, dx, dy))
    return false;
  int best = -1;
  for (int y = dy - reach; y <= dy + reach; ++y)
    for (int x = dx - reach; x <= dx + reach; ++x) {
      // Few places pass this, and most fail on the first rows.
      if (!on_canvas(x, y, mark.pad) || !pair.inside(Planes::HALO, x, y))
        continue;
      const int d = pair.distance(x, y);
      const double distance = double(d) / (mark.width + mark.height);
      if (distance >= bound || (best >= 0 && d >= best) || pair.strain(x, y, allowed) > allowed)
        continue;
      best = d, found = {x, y, distance};
    }
  return best >= 0;
}

bool matches(const Glyph &mark, const Glyph &proto, int tolerance, double slack, Offset &found, double bound = std::numeric_limits<double>::infinity()) {
  if (mark.holes != proto.holes || mark.pieces < proto.pieces)
    return false;
  const double allowed = slack * (mark.width + mark.height);
  if (std::abs(mark.width - proto.width) > 2 * tolerance || std::abs(mark.height - proto.height) > 2 * tolerance)
    return false;
  const int ink = std::abs(mark.ink - proto.ink); // no place has fewer differing pixels
  // At one pixel the strain counts every differing pixel.
  if ((tolerance == 1 && ink > allowed) || double(ink) / (mark.width + mark.height) >= bound)
    return false;
  switch (std::max(mark.planes.words, proto.planes.words)) {
  case 1: return matches_on<1>(mark, proto, tolerance, allowed, found, bound);
  case 2: return matches_on<2>(mark, proto, tolerance, allowed, found, bound);
  default: return matches_on<3>(mark, proto, tolerance, allowed, found, bound);
  }
}

struct Prototype {
  Glyph glyph;
  size_t uses = 0;
  bool clean = false;            // an average of enough marks
  double reach = 0;              // largest usual distance of its marks, per width + height
};

// Prototypes, to find those that pass the first look of matches() without a look at each.
//
// Prototypes of similar size are laid with their centroids on top of each other and asked
// at a grid of points around it: is there ink, is there ink nearby? The answers of 256
// prototypes to one question are one word of the machine. Where a mark has ink the prototype
// must have some nearby, and the other way round, so a few dozen ANDs leave the few that
// may match. None that matches is lost.
class Index {
public:
  struct Entry {
    int number, width, height, ink, pieces;
  };

  // Sorts marks by the cells that they ask.
  static std::tuple<int, int, int, int> place(const Glyph &g, int i) { return {g.holes, g.width / GROUP, g.height / GROUP, i}; }

  void clear() { cells_.assign(size_t(SIDE) * SIDE * 4, {}); }

  // Numbers must come in rising order.
  void add(int number, const Glyph &g) {
    const int x = int(std::floor(g.cx)), y = int(std::floor(g.cy));
    auto &cell = cells_[at(g.width / GROUP, g.height / GROUP, g.cx - x >= 0.5, g.cy - y >= 0.5)];
    auto list = std::find_if(cell.begin(), cell.end(), [&](const List &l) { return l.holes == g.holes; });
    if (list == cell.end())
      list = cell.insert(cell.end(), {g.holes, {}, {}});
    const size_t slot = list->entries.size() % LANES;
    if (!slot)
      list->blocks.emplace_back();
    list->entries.push_back({number, g.width, g.height, g.ink, g.pieces});
    Block &block = list->blocks.back();
    const uint64_t bit = uint64_t(1) << (slot & 63);
    for (int k = 0; k < ROWS; ++k) {
      uint32_t near = points(g, Planes::NEAR, x, y, row_at(k)), clear = ~points(g, Planes::BODY, x, y, row_at(k)) & ALL;
      for (; near; near &= near - 1)
        block[question(0, k, __builtin_ctz(near))][slot >> 6] |= bit;
      for (; clear; clear &= clear - 1)
        block[question(1, k, __builtin_ctz(clear))][slot >> 6] |= bit;
    }
  }

  // Calls visit(entry) for all from number <first> on that may match a mark, and for some that do not.
  template <class Visit> void each(const Glyph &mark, int span, int first, const Visit &visit) const {
    const int x = int(std::floor(mark.cx)), y = int(std::floor(mark.cy));
    const double fx = mark.cx - x, fy = mark.cy - y;
    Questions asked[3][3];
    for (int w = std::max(mark.width - span, 0) / GROUP; w <= (mark.width + span) / GROUP && w < SIDE; ++w)
      for (int h = std::max(mark.height - span, 0) / GROUP; h <= (mark.height + span) / GROUP && h < SIDE; ++h)
        for (int half = 0; half < 4; ++half)
          for (const List &list : cells_[at(w, h, half & 1, half >> 1)]) {
            if (list.holes != mark.holes || list.entries.back().number < first)
              continue;
            const size_t from = first ? std::partition_point(list.entries.begin(), list.entries.end(), [&](const Entry &e) { return e.number < first; }) - list.entries.begin() : 0;
            // The centroids are up to a pixel apart, by which matches() moves the prototype or not.
            const Range across(fx, half & 1), down(fy, half >> 1);
            for (size_t b = from / LANES; b < list.blocks.size(); ++b) {
              alignas(32) uint64_t alive[4] = {};
              for (int v = down.low; v <= down.high; ++v)
                for (int u = across.low; u <= across.high; ++u) {
                  Questions &q = asked[v + 1][u + 1];
                  if (!q.known)
                    q.fill(mark, x + u, y + v);
                  q.ask(list.blocks[b], alive);
                }
              const size_t begin = b * LANES;
              for (size_t i = 0; i < 4; ++i)
                for (uint64_t left = alive[i]; left; left &= left - 1) {
                  const size_t e = begin + i * 64 + __builtin_ctzll(left);
                  if (e >= from && e < list.entries.size())
                    visit(list.entries[e]);
                }
            }
          }
  }

private:
  static constexpr int LANES = 256, GROUP = 16, SIDE = 64 * WORDS / GROUP + 1;
  static constexpr int ROWS = 15, ROW_STEP = 3, COLUMNS = 24, PASSES = 4; // every other column
  static constexpr uint32_t ALL = (uint32_t(1) << COLUMNS) - 1;
  static constexpr int FEW = 16;
  using Block = std::array<std::array<uint64_t, 4>, 2 * ROWS * COLUMNS>; // the answers to each question

  static size_t at(int w, int h, bool right, bool upper) { return (size_t(w) * SIDE + h) * 4 + 2 * upper + right; }
  // Questions lie in the order in which they are asked, as reading in order is much faster.
  // <k> is the place of a row in it, see row_at().
  static int question(int kind, int k, int column) { return ((column % PASSES * ROWS + k) * 2 + kind) * (COLUMNS / PASSES) + column / PASSES; }
  static int row_at(int k) { return (k * 4 + ROWS / 2) % ROWS; }

  // The points of a row around (x, y).
  static uint32_t points(const Glyph &g, Planes::Kind kind, int x, int y, int row) {
    const int v = y + g.pad + (row - ROWS / 2) * ROW_STEP, u = x + g.pad - COLUMNS;
    if (v < 0 || v >= g.rows())
      return 0;
    const int word = u >> 6, shift = u & 63;
    const auto get = [&](int i) { return i >= 0 && i < g.planes.words ? g.planes.column(kind, i)[v] : 0; };
    const uint64_t bits = shift ? get(word) >> shift | get(word + 1) << (64 - shift) : get(word);
    return uint32_t(_pext_u64(bits, 0x5555555555555555)) & ALL;
  }

  // By how much rounding the distance of two centroids can differ from that of their whole
  // parts, if the fraction of one is known and that of the other lies in one half.
  struct Range {
    int low, high;
    Range(double fraction, bool upper) : low(rounded(fraction - 0.5 * upper - 0.5 - 1e-9)), high(rounded(fraction - 0.5 * upper + 1e-9)) {}
  };

  // What a prototype must answer with yes.
  struct Questions {
    bool known = false;
    std::array<uint32_t, ROWS> ink, blank;

    void fill(const Glyph &mark, int x, int y) {
      for (int k = 0; k < ROWS; ++k)
        ink[k] = points(mark, Planes::BODY, x, y, row_at(k)), blank[k] = ~points(mark, Planes::NEAR, x, y, row_at(k)) & ALL;
      known = true;
    }

    // Adds those of a block that answer yes to all. Points far apart come first. Once only a
    // few are left, a look at each is cheaper than more questions.
    void ask(const Block &block, uint64_t *alive) const {
      __m256i yes = _mm256_set1_epi64x(-1);
      const auto all = [&](int kind, int k, uint32_t left) {
        for (; left; left &= left - 1)
          yes = _mm256_and_si256(yes, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(block[question(kind, k, __builtin_ctz(left))].data())));
      };
      __m256i *to = reinterpret_cast<__m256i *>(alive);
      for (int pass = 0; pass < PASSES; ++pass) {
        for (int k = 0; k < ROWS; ++k) {
          all(0, k, ink[k] & 0x11111111u << pass);
          all(1, k, blank[k] & 0x11111111u << pass);
          if (_mm256_testz_si256(yes, yes))
            return;
        }
        alignas(32) uint64_t left[4];
        _mm256_store_si256(reinterpret_cast<__m256i *>(left), yes);
        if (__builtin_popcountll(left[0]) + __builtin_popcountll(left[1]) + __builtin_popcountll(left[2]) + __builtin_popcountll(left[3]) <= FEW)
          break;
      }
      _mm256_store_si256(to, _mm256_or_si256(_mm256_load_si256(to), yes));
    }
  };

  struct List {
    int holes;
    std::vector<Entry> entries;
    std::vector<Block> blocks;
  };
  std::vector<std::vector<List>> cells_;
};

// Average of aligned marks on a grid, in the frame of the first centroid.
struct Field {
  int width, height;
  double cx, cy;
  std::vector<double> grey;
};

class Merger {
public:
  explicit Merger(const Rule &rule) : rule_(rule), matcher_(gpu::MATCHES && on_card() ? new gpu::Matcher(rule.tolerance) : nullptr) {}

  std::vector<Glyph> bitmaps;   // distinct bitmaps
  std::vector<size_t> weight;   // marks per distinct bitmap
  std::vector<Prototype> protos;
  std::vector<int> choice;      // prototype of each distinct bitmap
  std::vector<Offset> offset;

  void cluster() {
    choice.assign(bitmaps.size(), -1);
    offset.assign(bitmaps.size(), Offset{});
    order_.resize(bitmaps.size());
    std::iota(order_.begin(), order_.end(), 0);
    std::stable_sort(order_.begin(), order_.end(), [&](int a, int b) { return weight[a] > weight[b]; });
    if (matcher_) {
      std::vector<gpu::Shape> shapes;
      for (const Glyph &g : bitmaps)
        shapes.push_back(shape_of(g));
      matcher_->set_marks(shapes);
      lap("upload");
    }
    assign();
    lap("assign");
    if (!rule_.tolerance)
      return;
    for (int round = 0; round < ROUNDS; ++round) {
      average();
      lap("average");
      assign();
      lap("assign");
    }
    average();
    fuse();
    lap("average");
    join();
    lap("join");
  }

  // A prototype for one bitmap alone.
  int keep(int bitmap) {
    protos.push_back({bitmaps[bitmap], weight[bitmap]});
    return int(protos.size()) - 1;
  }

private:
  void add(const Glyph &glyph) {
    index_.add(int(protos.size()), glyph);
    protos.push_back({glyph});
  }

  void reindex(bool only_clean) {
    index_.clear(), moved_index_.clear();
    for (size_t p = 0; p < protos.size(); ++p) {
      if (!only_clean || protos[p].clean)
        index_.add(int(p), protos[p].glyph);
      if (p < moved_.size() && moved_[p])
        moved_index_.add(int(p), protos[p].glyph);
    }
  }

  // The nearest prototype for a mark so far.
  struct Nearest {
    int pick = -1;
    Offset at;
    double bound = std::numeric_limits<double>::infinity(); // the next must be nearer than this
    void take(int p, const Offset &o) { pick = p, at = o, bound = std::nextafter(o.distance, std::numeric_limits<double>::infinity()); }
  };

  template <class Filter> void look(const Glyph &mark, double slack, const Filter &accept, int p, Nearest &best) const {
    Offset o;
    if (p != best.pick && matches(mark, protos[p].glyph, rule_.tolerance, slack, o, best.bound) && accept(protos[p], o) && (best.pick < 0 || ahead(p, o, best.pick, best.at)))
      best.take(p, o);
  }

  // Goes through the prototypes of an index numbered <first> or higher that pass the rules
  // and the filter. Equally near ones rank by width, height and number, so that they can be
  // searched in parts and in any order. A good <best> to begin with saves time.
  template <class Filter> void search(const Index &index, const Glyph &mark, double slack, const Filter &accept, int first, Nearest &best) const {
    const int span = 2 * rule_.tolerance;
    index.each(mark, span, first, [&](const Index::Entry &e) {
      if (std::abs(e.width - mark.width) <= span && std::abs(e.height - mark.height) <= span && mark.pieces >= e.pieces &&
          double(std::abs(mark.ink - e.ink)) / (mark.width + mark.height) < best.bound)
        look(mark, slack, accept, e.number, best);
    });
  }

  // The nearest of all prototypes for bitmap <i>.
  template <class Filter> Nearest nearest(int i, double slack, const Filter &accept, bool again) const {
    const Glyph &mark = bitmaps[i];
    Nearest best;
    if (!again) {
      if (choice[i] >= 0)
        look(mark, slack, accept, choice[i], best);
      search(index_, mark, slack, accept, 0, best);
      return best;
    }
    // The last search by the same rules found choice[i], and no other of the first seen_[i]
    // was nearer. Those that did not move since are no nearer now.
    const bool moved = moved_[choice[i]];
    if (moved)
      look(mark, slack, accept, choice[i], best);
    else
      best.take(choice[i], offset[i]);
    search(moved_index_, mark, slack, accept, 0, best);
    search(index_, mark, slack, accept, seen_[i], best);
    if (moved && !(best.pick >= 0 && best.at.distance < offset[i].distance))
      search(index_, mark, slack, accept, 0, best);
    return best;
  }

  bool ahead(int a, const Offset &at_a, int b, const Offset &at_b) const {
    const Glyph &x = protos[a].glyph, &y = protos[b].glyph;
    return std::tie(at_a.distance, x.width, x.height, a) < std::tie(at_b.distance, y.width, y.height, b);
  }

  static gpu::Shape shape_of(const Glyph &g) {
    return {g.width, g.height, g.pad, g.rows(), g.ink, g.holes, g.pieces, g.planes.words, g.planes.rows, g.cx, g.cy,
            g.planes.column(Planes::BODY, 0), g.planes.column(Planes::HALO, 0), g.planes.column(Planes::CORE, 0), g.planes.column(Planes::NEAR, 0)};
  }

  // The same as nearest() for a batch of order_, searched on the card.
  template <class Filter>
  void nearest_on_card(size_t begin, size_t size, const Filter &accept, std::vector<int> &picks, std::vector<Offset> &at) {
    std::vector<gpu::Shape> fresh;
    for (; on_card_ < protos.size(); ++on_card_)
      fresh.push_back(shape_of(protos[on_card_].glyph));
    matcher_->add_protos(fresh);
    matcher_->find(&order_[begin], size, found_);
    slot_.resize(bitmaps.size());
    for (size_t k = 0; k < size; ++k)
      picks[k] = -1, slot_[order_[begin + k]] = int(k);
    for (const gpu::Match &m : found_) {
      const Glyph &mark = bitmaps[m.mark];
      const Offset o{m.dx, m.dy, double(m.distance) / (mark.width + mark.height)};
      const int k = slot_[m.mark];
      if (accept(protos[m.proto], o) && (picks[k] < 0 || ahead(m.proto, o, picks[k], at[k])))
        picks[k] = m.proto, at[k] = o;
    }
  }

  // Gives each bitmap in turn the nearest prototype, else what <fallback> finds, else a
  // new one. Bitmaps are searched in parallel in batches, against the prototypes there
  // are when a batch begins. Those that the batch adds itself are searched in turn.
  //
  // <joining>: only averaged prototypes are accepted, which no new one is.
  template <class Filter, class Fallback>
  void place(double slack, const Filter &accept, const Fallback &fallback, bool joining) {
    const bool again = !joining && !moved_.empty();
    reindex(joining);
    seen_.resize(bitmaps.size());
    std::vector<size_t> uses(protos.size(), 0);
    std::vector<int> picks, turn;
    std::vector<Offset> at;
    if (matcher_) {
      std::vector<int> allowed; // strain is a whole number
      for (const Glyph &g : bitmaps)
        allowed.push_back(int(std::min(std::floor(slack * (g.width + g.height)), 1e9)));
      matcher_->set_allowed(allowed);
      matcher_->clear_protos();
      on_card_ = 0;
    }
    // Later rounds add few prototypes, so that a batch can be larger. So can it be once there are many.
    const bool fresh = protos.empty();
    for (size_t begin = 0, size; begin < order_.size(); begin += size) {
      size = std::min(fresh ? std::clamp(begin / 32, BATCH, 8 * BATCH) : (matcher_ ? 8 : 32) * BATCH, order_.size() - begin);
      picks.resize(size), at.resize(size);
      const int known = int(protos.size());
      if (matcher_)
        nearest_on_card(begin, size, accept, picks, at);
      else {
        // Marks of similar size ask the same part of the index, which then is at hand.
        turn.resize(size);
        std::iota(turn.begin(), turn.end(), 0);
        std::sort(turn.begin(), turn.end(), [&](int a, int b) { return Index::place(bitmaps[order_[begin + a]], a) < Index::place(bitmaps[order_[begin + b]], b); });
        parallel(size, [&](size_t t) {
          const int k = turn[t];
          const Nearest best = nearest(order_[begin + k], slack, accept, again);
          picks[k] = best.pick, at[k] = best.at;
        });
      }
      for (size_t k = 0; k < size; ++k) {
        const int i = order_[begin + k];
        Nearest best;
        if (picks[k] >= 0)
          best.take(picks[k], at[k]);
        if (int(protos.size()) > known && !joining)
          search(index_, bitmaps[i], slack, accept, known, best);
        int pick = best.pick;
        Offset o = best.at;
        seen_[i] = int(protos.size());
        if (pick < 0)
          pick = fallback(i, o);
        if (pick < 0) {
          pick = int(protos.size());
          add(bitmaps[i]);
          uses.push_back(0);
          o = Offset{};
        }
        choice[i] = pick;
        offset[i] = o;
        uses[pick] += weight[i];
      }
    }
    compact(uses);
  }

  // Gives each bitmap the nearest prototype that covers it, or a new one. The
  // nearest matters: a 2 may be within tolerance of a 9 as well.
  void assign() {
    place(rule_.slack, [](const Prototype &, const Offset &) { return true; }, [](int, Offset &) { return -1; }, false);
  }

  // Drops prototypes nobody uses.
  void compact(const std::vector<size_t> &uses) {
    std::vector<int> renumber(protos.size(), -1);
    std::vector<Prototype> kept;
    std::vector<int> before; // how many of the prototypes up to each one are kept
    for (size_t p = 0; p < protos.size(); ++p) {
      before.push_back(int(kept.size()));
      if (uses[p]) {
        renumber[p] = int(kept.size());
        protos[p].uses = uses[p];
        kept.push_back(std::move(protos[p]));
      }
    }
    before.push_back(int(kept.size()));
    for (int &n : seen_)
      n = before[n];
    protos = std::move(kept);
    for (int &c : choice)
      c = renumber[c];
  }

  // Replaces each prototype by the average of its marks when that covers at
  // least as many of them.
  void average() {
    std::vector<std::vector<int>> members(protos.size());
    for (size_t i = 0; i < bitmaps.size(); ++i)
      members[choice[i]].push_back(int(i));
    moved_.assign(protos.size(), 0);
    parallel(protos.size(), [&](size_t p) {
      Prototype &proto = protos[p];
      proto.clean = false;
      if (members[p].size() < MIN_CLEAN)
        return;
      const Field field = stack(proto.glyph, members[p]);
      const Glyph mean = render(field);
      if (mean.ink && covered(mean, members[p]) >= covered(proto.glyph, members[p]))
        moved_[p] = mean.width != proto.glyph.width || mean.height != proto.glyph.height || mean.planes.at != proto.glyph.planes.at, proto.glyph = mean;
      measure(proto, members[p]);
    });
  }

  // Folds an averaged prototype into a more used one that it cannot be told from.
  void fuse() {
    std::vector<int> order(protos.size()), target(protos.size());
    std::iota(order.begin(), order.end(), 0);
    std::iota(target.begin(), target.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return protos[a].uses > protos[b].uses; });
    Index bigger; // those that stay, by their place in the order
    bigger.clear();
    for (size_t j = 0; j < order.size(); ++j) {
      const Prototype &small = protos[order[j]];
      if (!small.clean)
        continue;
      int first = int(j); // of all that fit the most used one counts
      bigger.each(small.glyph, 2 * rule_.tolerance, 0, [&](const Index::Entry &e) {
        Offset o;
        if (e.number < first && matches(small.glyph, protos[order[e.number]].glyph, rule_.tolerance, rule_.slack, o) && o.distance <= rule_.fuse)
          first = e.number;
      });
      if (first < int(j))
        target[order[j]] = order[first];
      else
        bigger.add(int(j), small.glyph);
    }
    for (size_t p = 0; p < protos.size(); ++p)
      if (target[p] != int(p))
        protos[p].clean = false;
  }

  // Moves marks to the nearest averaged prototype within the join rule. Marks
  // that fit none stay with the tight group they had.
  void join() {
    place(
        rule_.join, [](const Prototype &proto, const Offset &at) { return proto.clean && at.distance <= proto.reach; },
        // The group's prototype may have changed since the mark was assigned.
        [&](int i, Offset &o) { return matches(bitmaps[i], protos[choice[i]].glyph, rule_.tolerance, rule_.slack, o) ? choice[i] : -1; }, true);
  }

  size_t covered(const Glyph &glyph, const std::vector<int> &members) const {
    size_t count = 0;
    Offset unused;
    for (int i : members)
      if (matches(bitmaps[i], glyph, rule_.tolerance, rule_.slack, unused))
        count += weight[i];
    return count;
  }

  void measure(Prototype &proto, const std::vector<int> &members) const {
    double n = 0, sum = 0, squares = 0;
    for (int i : members) {
      Offset o;
      if (!matches(bitmaps[i], proto.glyph, rule_.tolerance, rule_.slack, o))
        continue;
      ++n, sum += o.distance, squares += o.distance * o.distance;
    }
    proto.clean = n >= MIN_CLEAN;
    if (proto.clean)
      proto.reach = sum / n + OUTLIER * std::sqrt(std::max(squares / n - sum * sum / (n * n), 0.0));
  }

  // Marks land on the field with their centroids on top of each other.
  Field stack(const Glyph &frame, const std::vector<int> &members) const {
    const int margin = rule_.tolerance + 2;
    Field f{frame.width + 2 * margin, frame.height + 2 * margin, frame.cx + margin, frame.cy + margin, {}};
    f.grey.assign(size_t(f.width) * f.height, 0);
    double total = 0;
    for (int i : members) {
      const Glyph &m = bitmaps[i];
      total += double(weight[i]);
      const double dx = f.cx - m.cx, dy = f.cy - m.cy;
      const int ix = int(std::floor(dx)), iy = int(std::floor(dy));
      const double fx = dx - ix, fy = dy - iy;
      const double w = double(weight[i]);
      const double across[2] = {w * (1 - fx), w * fx}, up[2] = {1 - fy, fy};
      for (int y = 0; y < m.height; ++y)
        for (int word = 0; word < m.planes.words; ++word)
          for (uint64_t left = m.planes.column(Planes::BODY, word)[y + m.pad]; left; left &= left - 1) {
            const int x = word * 64 + __builtin_ctzll(left) - m.pad;
            for (int j = 0; j < 2; ++j)
              for (int k = 0; k < 2; ++k) {
                const int u = x + ix + k, v = y + iy + j;
                if (u >= 0 && u < f.width && v >= 0 && v < f.height)
                  f.grey[size_t(v) * f.width + u] += across[k] * up[j];
              }
          }
    }
    for (double &g : f.grey)
      g /= total;
    return f;
  }

  Glyph render(const Field &f) const {
    std::vector<uint8_t> on(f.grey.size());
    int x0 = f.width, x1 = -1, y0 = f.height, y1 = -1;
    for (int y = 0; y < f.height; ++y)
      for (int x = 0; x < f.width; ++x)
        if ((on[size_t(y) * f.width + x] = f.grey[size_t(y) * f.width + x] >= 0.5)) {
          x0 = std::min(x0, x), x1 = std::max(x1, x);
          y0 = std::min(y0, y), y1 = std::max(y1, y);
        }
    if (x1 < 0)
      return make_glyph({}, 0, 0, rule_);
    std::vector<uint8_t> box;
    for (int y = y0; y <= y1; ++y)
      box.insert(box.end(), on.begin() + y * f.width + x0, on.begin() + y * f.width + x1 + 1);
    return make_glyph(box, x1 - x0 + 1, y1 - y0 + 1, rule_);
  }

  Rule rule_;
  std::unique_ptr<gpu::Matcher> matcher_;
  Index index_, moved_index_;
  std::vector<char> moved_; // prototypes that the last average() changed
  std::vector<int> seen_;   // how many prototypes there were when each bitmap was placed
  std::vector<int> order_, slot_;                         // slot in the batch of each bitmap
  size_t on_card_ = 0;                                    // prototypes
  std::vector<gpu::Match> found_;
};

// ---- setting marks from an alphabet ----

compose::Grid grid_of(const Glyph &g) {
  compose::Grid out(g.width, g.height);
  for (int y = 0; y < g.height; ++y)
    for (int word = 0; word < g.planes.words; ++word)
      for (uint64_t left = g.planes.column(Planes::BODY, word)[y + g.pad]; left; left &= left - 1)
        out(word * 64 + __builtin_ctzll(left) - g.pad, y) = 1;
  return out;
}

class Typesetter {
public:
  Typesetter(Merger &merger, const Rule &rule)
      : settings(merger.bitmaps.size()), composer_(1, rule.tolerance > 1 ? rule.patch : 0, rule.hole, rule.tolerance > 1 ? std::numeric_limits<double>::infinity() : rule.slack,
                  rule.tolerance > 1 ? compose::Composer::Stretch{STRETCH * rule.tolerance, CLOGGED * rule.tolerance, CHANGED} : compose::Composer::Stretch{}, on_card()) {
    using compose::Composer;
    std::vector<int> order(merger.protos.size()), letter(merger.protos.size(), -1);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return merger.protos[a].uses > merger.protos[b].uses; });
    // An average joins the alphabet if the letters so far do not explain it well. It is
    // free of noise, so the comparison is strict: a rare 3 must not vanish in the 8.
    for (int p : order) {
      const Prototype &proto = merger.protos[p];
      const Glyph &g = proto.glyph;
      if (!proto.clean || g.width > compose::MAX_LETTER)
        continue;
      const compose::Grid grid = grid_of(g);
      const double own = Composer::own_bits(g.width, g.height), uses = double(proto.uses);
      const compose::Solution by = composer_.solve(grid, 1);
      // In small print the bar of a t is a few pixels. An average has no noise to excuse them.
      const bool close = rule.tolerance > 1 || by.differing <= FIT * compose::outline(grid);
      if (close && by.bits * uses <= own + Composer::LETTER_BITS * uses)
        continue;
      letter[p] = int(composer_.size());
      composer_.add(p, grid);
      heights_.push_back(g.height);
    }
    std::vector<std::vector<int>> members(merger.protos.size());
    for (size_t i = 0; i < merger.bitmaps.size(); ++i)
      members[merger.choice[i]].push_back(int(i));
    lap("alphabet");
    std::vector<compose::Solution> solved(merger.bitmaps.size());
    constexpr size_t SLICE = 8192;
    for (size_t begin = 0; begin < solved.size(); begin += SLICE) {
      const size_t size = std::min(SLICE, solved.size() - begin);
      std::vector<compose::Grid> marks(size), hard;
      std::vector<int> which;
      parallel(size, [&](size_t k) {
        const size_t i = begin + k;
        const int own = letter[merger.choice[i]];
        marks[k] = grid_of(merger.bitmaps[i]);
        if (own >= 0)
          solved[i] = composer_.check(marks[k], {{own, merger.offset[i].dx, merger.offset[i].dy}});
      });
      for (size_t k = 0; k < size; ++k)
        if (solved[begin + k].parts.empty() || !solved[begin + k].patches.empty())
          which.push_back(int(begin + k)), hard.push_back(std::move(marks[k]));
      std::vector<compose::Solution> other = composer_.solve(hard);
      for (size_t k = 0; k < which.size(); ++k)
        if (other[k].score < solved[which[k]].score)
          solved[which[k]] = std::move(other[k]);
    }
    lap("set");
    const size_t protos = merger.protos.size();
    for (size_t p = 0; p < protos; ++p) {
      const Glyph g = merger.protos[p].glyph; // a copy: the list grows below
      const double kept = Composer::own_bits(g.width, g.height);
      double set = 0, stay = kept;
      std::vector<compose::Solution> found;
      for (int i : members[p]) {
        compose::Solution &s = solved[i];
        set += s.bits * double(merger.weight[i]);
        stay += Composer::LETTER_BITS * double(merger.weight[i]);
        found.push_back(std::move(s));
      }
      const bool keep = letter[p] < 0 && set >= stay;
      const compose::Grid common = grid_of(g);
      for (size_t k = 0; k < found.size(); ++k) {
        const int i = members[p][k];
        // The first rules let more through than a patch would.
        if (keep && composer_.same(grid_of(merger.bitmaps[i]), common, merger.offset[i].dx, merger.offset[i].dy))
          continue;
        const double uses = double(merger.weight[i]);
        if (found[k].bits * uses < Composer::own_bits(merger.bitmaps[i].width, merger.bitmaps[i].height) + Composer::LETTER_BITS * uses) {
          settings[i] = std::move(found[k]);
        } else {
          merger.choice[i] = merger.keep(i);
          merger.offset[i] = Offset{};
        }
      }
    }
  }

  // Lines of touching letters that were too long to be marks. Empty for what is not one.
  std::vector<compose::Solution> runs(const std::vector<glyphs::Shape> &bitmaps) const {
    std::vector<compose::Solution> out(bitmaps.size());
    std::vector<int> heights = heights_, which;
    if (heights.empty())
      return out;
    std::nth_element(heights.begin(), heights.begin() + heights.size() / 2, heights.end());
    std::vector<compose::Grid> marks;
    for (size_t i = 0; i < bitmaps.size(); ++i) {
      const int w = bitmaps[i]->width, h = bitmaps[i]->height;
      if (h > 3 * heights[heights.size() / 2] || w < 2 * h)
        continue;
      which.push_back(int(i));
      marks.emplace_back(w, h);
      marks.back().at = bitmaps[i]->pixels();
    }
    std::vector<compose::Solution> found = composer_.solve(marks);
    for (size_t k = 0; k < which.size(); ++k)
      if (found[k].bits < compose::Composer::own_bits(marks[k].width, marks[k].height))
        out[which[k]] = std::move(found[k]);
    return out;
  }

  size_t size() const { return composer_.size(); }
  int prototype(int letter) const { return composer_.id(letter); }

  std::vector<compose::Solution> settings; // of each bitmap, empty if it keeps its prototype

private:
  compose::Composer composer_;
  std::vector<int> heights_;
};

// ---- marks as they come ----

struct Mark {
  int left, bottom, width, height;
  std::vector<uint8_t> pixels;
  bool exact = false; // a piece of something larger, not to be changed
  int cluster = -1;   // marks that almost touch, often parts of one broken letter
};

// Calls visit(x, y) for the ink of a mark that has blank pixels beside it, across, down or
// diagonally. Where two marks come closest, both have such pixels.
template <class Visit> void each_edge(const Mark &m, Visit visit) {
  constexpr int STEP = 32; // pixels at once
  const int stride = m.width + 2 + STEP;
  thread_local std::vector<uint8_t> wide, whole;
  wide.assign(size_t(stride) * (m.height + 2), 0), whole.assign(stride + STEP, 0);
  for (int y = 0; y < m.height; ++y)
    std::copy_n(m.pixels.data() + size_t(y) * m.width, m.width, wide.data() + size_t(y + 1) * stride + 1);
  for (int y = 0; y < m.height; ++y) {
    const uint8_t *row = wide.data() + size_t(y + 1) * stride, *low = row - stride, *high = row + stride;
    for (int x = 0; x < stride; ++x)
      whole[x] = low[x] & row[x] & high[x];
    const auto load = [](const uint8_t *at) { return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(at)); };
    for (int x = 1; x <= m.width; x += STEP) {
      const __m256i inside = _mm256_and_si256(_mm256_and_si256(load(&whole[x - 1]), load(&whole[x])), load(&whole[x + 1]));
      const __m256i edge = _mm256_andnot_si256(inside, load(row + x)); // of zeros and ones
      for (unsigned left = _mm256_movemask_epi8(_mm256_slli_epi16(edge, 7)); left; left &= left - 1)
        visit(x - 1 + __builtin_ctz(left), y);
    }
  }
}

// Which marks have another one's box within <reach> pixels, diagonally too. Boxes are looked up
// by the squares of the page that they cover.
std::vector<char> crowded(const std::vector<Mark> &marks, int reach) {
  constexpr int SQUARE = 64;
  if (reach < 0 || reach > SQUARE) // no use in looking
    return std::vector<char>(marks.size(), 1);
  std::vector<char> out(marks.size());
  int left = 0, low = 0, right = 1, high = 1;
  for (const Mark &m : marks)
    left = std::min(left, m.left), low = std::min(low, m.bottom), right = std::max(right, m.left + m.width), high = std::max(high, m.bottom + m.height);
  left -= reach, low -= reach;
  const int across = (right + reach - left) / SQUARE + 1, down = (high + reach - low) / SQUARE + 1;
  std::vector<std::vector<int>> squares(size_t(across) * down);
  for (size_t i = 0; i < marks.size(); ++i) {
    const Mark &m = marks[i];
    for (int v = (m.bottom - reach - low) / SQUARE; v <= (m.bottom + m.height - 1 + reach - low) / SQUARE; ++v)
      for (int u = (m.left - reach - left) / SQUARE; u <= (m.left + m.width - 1 + reach - left) / SQUARE; ++u) {
        std::vector<int> &square = squares[size_t(v) * across + u];
        for (const int k : square) {
          const Mark &o = marks[k];
          if (!(out[i] && out[k]) && m.left - reach < o.left + o.width && o.left - reach < m.left + m.width && m.bottom - reach < o.bottom + o.height && o.bottom - reach < m.bottom + m.height)
            out[i] = out[k] = 1;
        }
        square.push_back(int(i));
      }
  }
  return out;
}

// Joins small marks that touch each other. What then touches a large mark is a piece of
// it and stays as it is, but for noise: pieces one pixel thick that only roughen the edge
// of one large mark are dropped. Marks at most <gap> pixels apart form a cluster.
std::vector<Mark> joined(std::vector<Mark> marks, int page_width, int page_height, int limit, int gap) {
  const int stride = page_width + 2;
  // Mark at each pixel, or -1. Kept from page to page, and only what was used is cleared:
  // a page has far more pixels than edges.
  thread_local std::vector<int> owner;
  thread_local std::vector<size_t> used;
  const auto clear = [&] {
    for (const size_t at : used)
      owner[at] = -1;
    used.clear();
  };
  if (owner.size() < size_t(stride) * (page_height + 3) + 8)
    owner.resize(size_t(stride) * (page_height + 3) + 8, -1);
  // Whether one of <count> pixels in a row, up to 8, may belong to another mark than <i>. Few do, and
  // only then it matters which.
  const auto others = [&](size_t from, int i, int count) {
    const __m256i row = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(&owner[from]));
    const __m256i mine = _mm256_or_si256(_mm256_cmpeq_epi32(row, _mm256_set1_epi32(i)), _mm256_cmpeq_epi32(row, _mm256_set1_epi32(-1)));
    return (~_mm256_movemask_ps(_mm256_castsi256_ps(mine)) & ((1 << count) - 1)) != 0;
  };
  std::vector<int> root(marks.size());
  std::iota(root.begin(), root.end(), 0);
  std::vector<char> large(marks.size()), beside_large(marks.size());
  for (size_t i = 0; i < marks.size(); ++i)
    large[i] = std::max(marks[i].width, marks[i].height) > MAX_SIDE;
  const auto on_page = [&](int x, int y) { return x >= 0 && x < page_width && y >= 0 && y < page_height; };
  const auto find = [&](int i) {
    while (root[i] != i)
      i = root[i] = root[root[i]];
    return i;
  };
  const std::vector<char> close = crowded(marks, 1);
  for (size_t i = 0; i < marks.size(); ++i) {
    const Mark &m = marks[i];
    if (!close[i]) // no other can touch it
      continue;
    each_edge(m, [&](int x, int y) {
      if (!on_page(x + m.left, y + m.bottom))
        return;
      int *at = &owner[size_t(y + m.bottom + 1) * stride + x + m.left + 1];
      const size_t here = at - owner.data();
      if (others(here - stride - 1, int(i), 3) || others(here - 1, int(i), 3) || others(here + stride - 1, int(i), 3))
        for (const int step : {-stride - 1, -stride, -stride + 1, -1, 0, 1, stride - 1, stride, stride + 1})
        if (at[step] >= 0 && at[step] != int(i)) {
          if (large[i] || large[at[step]])
            beside_large[large[i] ? at[step] : int(i)] = 1;
          else
            root[find(at[step])] = find(int(i));
        }
      *at = int(i);
      used.push_back(at - owner.data());
    });
  }
  struct Box {
    int left = 1 << 30, right = 0, low = 1 << 30, high = 0, count = 0;
    bool piece = false; // of a large mark
  };
  std::vector<Box> boxes(marks.size());
  for (size_t i = 0; i < marks.size(); ++i) {
    const Mark &m = marks[i];
    Box &b = boxes[find(int(i))];
    b.left = std::min(b.left, m.left), b.right = std::max(b.right, m.left + m.width);
    b.low = std::min(b.low, m.bottom), b.high = std::max(b.high, m.bottom + m.height);
    ++b.count;
    b.piece |= !large[i] && beside_large[i];
  }
  const auto noise = [&](size_t i) {
    const Mark &m = marks[i];
    int host = -1;
    for (int y = std::max(0, -m.bottom); y < m.height && y + m.bottom < page_height; ++y)
      for (int x = std::max(0, -m.left); x < m.width && x + m.left < page_width; ++x) {
        if (!m.pixels[size_t(y) * m.width + x])
          continue;
        const int *at = &owner[size_t(y + m.bottom + 1) * stride + x + m.left + 1];
        bool beside = false;
        for (const int step : {-stride - 1, -stride, -stride + 1, -1, 1, stride - 1, stride, stride + 1}) {
          const int other = at[step];
          if (other < 0 || other == int(i))
            continue;
          if ((host >= 0 && other != host) || !large[other])
            return false; // it may be a bridge
          host = other;
          beside = true;
        }
        if (!beside)
          return false;
      }
    return host >= 0;
  };
  std::vector<char> dropped(marks.size());
  for (size_t i = 0; i < marks.size(); ++i)
    dropped[i] = !large[i] && close[i] && noise(i);
  std::vector<Mark> out;
  std::vector<int> place(marks.size(), -1);
  for (size_t i = 0; i < marks.size(); ++i) {
    Mark &m = marks[i];
    const int top = find(int(i));
    const Box &b = boxes[top];
    const int w = b.right - b.left, h = b.high - b.low;
    if (dropped[i])
      continue;
    if (b.count == 1) { // as it is
      out.push_back({m.left, m.bottom, m.width, m.height, std::move(m.pixels), b.piece && std::max(w, h) <= MAX_SIDE});
      continue;
    }
    if (place[top] < 0) {
      place[top] = int(out.size());
      out.push_back({b.left, b.low, w, h, std::vector<uint8_t>(size_t(w) * h), b.piece && std::max(w, h) <= MAX_SIDE});
    }
    std::vector<uint8_t> &to = out[place[top]].pixels;
    for (int y = 0; y < m.height; ++y) {
      const uint8_t *from = m.pixels.data() + size_t(y) * m.width;
      uint8_t *row = to.data() + size_t(y + m.bottom - b.low) * w + m.left - b.left;
      for (int x = 0; x < m.width; ++x)
        row[x] |= from[x];
    }
  }
  std::vector<int> &cluster = root; // reused, now over the joined marks
  cluster.resize(out.size());
  std::iota(cluster.begin(), cluster.end(), 0);
  clear();
  const auto small = [&](int i) { return std::max(out[i].width, out[i].height) <= MAX_SIDE; };
  const auto each = [&](const Mark &m, auto &&visit) {
    each_edge(m, [&](int x, int y) {
      if (on_page(x + m.left, y + m.bottom))
        visit(x + m.left, y + m.bottom);
    });
  };
  const std::vector<char> beside = crowded(out, gap + 1);
  for (size_t i = 0; i < out.size(); ++i)
    if (beside[i] && small(int(i)))
      each(out[i], [&](int x, int y) {
        used.push_back(size_t(y + 1) * stride + x + 1);
        owner[used.back()] = int(i);
      });
  std::vector<char> near(out.size());
  for (size_t i = 0; i < out.size(); ++i)
    if (beside[i] && small(int(i)))
      each(out[i], [&](int x, int y) {
        if (gap == 1) { // two rows on and two pixels to each side
          const size_t here = size_t(y + 1) * stride + x + 1;
          if (!others(here - 2, int(i), 5) && !others(here + stride - 2, int(i), 5) && !others(here + 2 * stride - 2, int(i), 5))
            return;
        }
        for (int v = y; v <= std::min(y + gap + 1, page_height - 1); ++v)
          for (int u = std::max(x - gap - 1, 0); u <= std::min(x + gap + 1, page_width - 1); ++u) {
            const int other = owner[size_t(v + 1) * stride + u + 1];
            if (other >= 0 && other != int(i))
              near[i] = near[other] = 1, cluster[find(other)] = find(int(i));
          }
      });
  clear();
  for (size_t i = 0; i < out.size(); ++i)
    if (near[i])
      out[i].cluster = find(int(i));
  for (Mark &m : out) // specks carry no meaning
    m.exact = m.exact && std::count(m.pixels.begin(), m.pixels.end(), 1) > 2 * limit;
  return out;
}

// ---- output ----

glyphs::Shape shape_of(const Glyph &g) {
  std::vector<uint8_t> pixels(size_t(g.width) * g.height);
  for (int y = 0; y < g.height; ++y)
    for (int x = 0; x < g.width; ++x)
      pixels[size_t(y) * g.width + x] = g.at(x, y);
  return glyphs::shape_from(pixels, g.width, g.height);
}

// Redraws a long thin stroke as a straight rule of constant thickness. Returns null
// if its ink is not all near such a rule, or if the rule would cover blank paper, as
// between the two lines of a double rule.
glyphs::Shape straighten(const glyphs::Bitmap &source, int tolerance) {
  const int w = source.width, h = source.height;
  const bool upright = h >= w;
  const int length = upright ? h : w, across = upright ? w : h;
  if (length < 8 * across && across > 6 * tolerance + 12)
    return nullptr;
  const std::vector<uint8_t> pixels = source.pixels();
  const auto ink = [&](int along, int side) { return pixels[upright ? size_t(along) * w + side : size_t(side) * w + along] != 0; };
  // Centre and thickness of the ink in every slice, then a robust line through them.
  std::vector<int> at, thickness;
  std::vector<double> centre;
  for (int i = 0; i < length; ++i) {
    int first = -1, last = -1;
    for (int j = 0; j < across; ++j)
      if (ink(i, j))
        first = first < 0 ? j : first, last = j;
    if (first >= 0)
      at.push_back(i), centre.push_back((first + last) / 2.0), thickness.push_back(last - first + 1);
  }
  if (int(at.size()) < length * 9 / 10)
    return nullptr;
  const size_t third = std::max<size_t>(at.size() / 3, 1);
  const auto middle = [](std::vector<double> v) {
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
  };
  const double c0 = middle({centre.begin(), centre.begin() + third}), c1 = middle({centre.end() - third, centre.end()});
  const double slope = (c1 - c0) / std::max<double>(1, at.back() - at.front() - double(third));
  const double base = c0 - slope * (at.front() + third / 2.0);
  std::nth_element(thickness.begin(), thickness.begin() + thickness.size() / 2, thickness.end());
  const int thick = thickness[thickness.size() / 2];
  const auto edge = [&](int i) { return std::clamp(int(std::lround(base + slope * i - (thick - 1) / 2.0)), 0, across - thick); };
  const Rule2D rule{upright, length, across, thick, edge(0), edge(length - 1)};
  const std::vector<uint8_t> drawn = draw_rule(rule);
  int bad = 0;
  for (int i = 0; i < length; ++i) {
    const int low = rule.low + (rule.end - rule.low) * i / std::max(length - 1, 1);
    int last = -1; // latest ink in this slice
    for (int j = 0; j < across; ++j) {
      if (!ink(i, j))
        continue;
      bad += j < low - tolerance - 1 || j > low + thick + tolerance;
      if (last >= 0)
        bad += std::max(0, j - last - 1 - 2 * tolerance);
      last = j;
    }
  }
  if (bad > length / 20)
    return nullptr;
  return glyphs::shape_from(drawn, w, h);
}

// The rules for each size of print: those asked for, then for smaller letters those of a
// smaller tolerance, down to one pixel. See shannoff.cpp for the numbers.
std::vector<Rule> rules_by_size(const Rule &rule) {
  std::vector<Rule> out{rule};
  if (rule.patch > 0)
    for (int t = rule.tolerance - 1; t > 0; --t)
      out.push_back(t > 1 ? Rule{t, 0.1, 0.3, 0.1, 3, int(std::lround(1.28 * t * t)), 1} : Rule{1, 0.9, 0.9, 0.1, 1, 1, 1});
  return out;
}

// Which of these rules each mark gets. Where a tolerance is too large for the print, it hides the
// difference between two letters. The height of the letters around decides, or that of the
// mark itself: a raised 2 stands among large letters. Dots and commas there are lower still.
// In a letter that is clogged with ink the gaps are as narrow as in small print, so the paper
// left in it counts too. An i or a comma has little in any print.
std::vector<uint8_t> sizes_of(const std::vector<Mark> &marks, const std::vector<Rule> &rules) {
  std::vector<uint8_t> out(marks.size());
  if (rules.size() < 2)
    return out;
  const int largest = SMALL * rules[0].tolerance, tile = 5 * largest;
  const auto place = [&](const Mark &m) { return std::pair{(m.left + m.width / 2) / tile, (m.bottom + m.height / 2) / tile}; };
  std::map<std::pair<int, int>, std::vector<int>> heights;
  for (const Mark &m : marks)
    if (m.height > largest / 2 && m.height < 4 * largest && m.width < 4 * largest)
      heights[place(m)].push_back(m.height);
  std::map<std::pair<int, int>, int> usual; // height of the letters around
  for (size_t i = 0; i < marks.size(); ++i) {
    const Mark &m = marks[i];
    const auto at = place(m);
    const auto [around, fresh] = usual.try_emplace(at, 4 * largest);
    if (fresh) {
      std::vector<int> near;
      for (int y = at.second - 1; y <= at.second + 1; ++y)
        for (int x = at.first - 1; x <= at.first + 1; ++x)
          if (const auto h = heights.find({x, y}); h != heights.end())
            near.insert(near.end(), h->second.begin(), h->second.end());
      if (near.size() >= 8) {
        std::nth_element(near.begin(), near.begin() + near.size() / 2, near.end());
        around->second = near[near.size() / 2];
      }
    }
    const bool broad = m.height < 4 * largest && m.width * 5 >= m.height * 3 && m.width < 3 * m.height;
    const double paper = broad ? double(std::count(m.pixels.begin(), m.pixels.end(), 0)) / m.width : m.height;
    for (size_t k = 1; k < rules.size(); ++k)
      if (const int limit = SMALL * rules[k - 1].tolerance; around->second < limit || (m.height < limit && m.height * 5 >= limit * 3) || (m.height >= limit && paper < CLOGGED * rules[k - 1].tolerance))
        out[i] = uint8_t(k);
  }
  return out;
}

int merge(const char *source, const char *target, const Rule &rule) {
  lap(nullptr);
  std::ifstream stream(source, std::ios::binary);
  const std::string file((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
  glyphs::Book in;
  cut::Book book;
  if (cut::is_book(file)) {
    book = cut::book_from(file);
    in.pages.resize(book.pages.size());
  } else if (glyphs::is_book(file)) {
    in = glyphs::book_from(file);
  } else {
    throw std::runtime_error("neither a list of pages nor a file of marks");
  }

  // Collect marks and their distinct bitmaps. Large ones keep their own bitmap.
  // Smaller print gets stricter rules, and an alphabet of its own.
  const std::vector<Rule> rules_of = rules_by_size(rule);
  const size_t kinds = rules_of.size();
  std::vector<Merger> mergers;
  for (const Rule &r : rules_of)
    mergers.emplace_back(r);
  struct Placed {
    int page, left, bottom, bitmap; // bitmap < 0: ~index into large
    uint8_t kind;                   // which merger
    bool exact;                     // a piece of something larger
    int cluster;                    // on its page
  };
  std::vector<Placed> placed;
  std::vector<glyphs::Shape> large;
  std::vector<std::map<std::pair<std::pair<int, int>, std::vector<uint8_t>>, int>> seen(kinds);
  std::vector<std::vector<const std::pair<std::pair<int, int>, std::vector<uint8_t>> *>> sources(kinds); // keys of <seen>
  std::vector<std::vector<Mark>> page_marks(in.pages.size());
  std::vector<std::vector<uint8_t>> kind(in.pages.size());
  parallel(book.pages.size(), [&](size_t page) {
    cut::Canvas canvas = cut::read_pbm(book.pages[page]);
    in.pages[page].width = canvas.width, in.pages[page].height = canvas.height;
    for (cut::Piece &p : cut::pieces_of(std::move(canvas), book.ppi)) {
      for (int low = 0, high = p.height - 1; low < high; ++low, --high) // rows run bottom up from here on
        std::swap_ranges(p.pixels.begin() + size_t(low) * p.width, p.pixels.begin() + size_t(low + 1) * p.width, p.pixels.begin() + size_t(high) * p.width);
      page_marks[page].push_back({p.left, in.pages[page].height - p.top - p.height, p.width, p.height, std::move(p.pixels)});
    }
  });
  for (size_t page = 0; book.pages.empty() && page < in.pages.size(); ++page)
    for (const glyphs::Mark &m : in.pages[page].marks) {
      const glyphs::Bitmap &shape = *in.shapes[m.shape];
      page_marks[page].push_back({m.left, m.bottom, shape.width, shape.height, shape.pixels()});
    }
  if (rule.patch > 0)
    parallel(page_marks.size(), [&](size_t page) {
      page_marks[page] = joined(std::move(page_marks[page]), in.pages[page].width, in.pages[page].height, rule.patch, rule.gap);
    });
  parallel(page_marks.size(), [&](size_t page) {
    kind[page] = sizes_of(page_marks[page], rules_of);
  });
  for (size_t page = 0; page < in.pages.size(); ++page) {
    for (size_t k = 0; k < page_marks[page].size(); ++k) {
      Mark &m = page_marks[page][k];
      const uint8_t which = kind[page][k];
      int id;
      if (m.exact || m.width > MAX_SIDE || m.height > MAX_SIDE) {
        id = ~int(large.size());
        large.push_back(glyphs::shape_from(m.pixels, m.width, m.height));
      } else {
        const auto entry = seen[which].emplace(std::make_pair(std::make_pair(m.width, m.height), m.pixels), int(sources[which].size()));
        if (entry.second) {
          mergers[which].weight.push_back(0);
          sources[which].push_back(&entry.first->first);
        }
        id = entry.first->second;
        ++mergers[which].weight[id];
      }
      placed.push_back({int(page), m.left, m.bottom, id, which, m.exact, m.cluster});
    }
  }
  for (size_t which = 0; which < kinds; ++which) {
    mergers[which].bitmaps.resize(sources[which].size());
    parallel(sources[which].size(), [&](size_t i) {
      const auto &[size, pixels] = *sources[which][i];
      mergers[which].bitmaps[i] = make_glyph(pixels, size.first, size.second, rules_of[which]);
    });
    seen[which].clear();
  }
  page_marks.clear();
  lap("read");
  for (Merger &merger : mergers)
    if (!merger.bitmaps.empty())
      merger.cluster();

  // From here on a mark is a prototype at a place, or a large bitmap.
  struct Item {
    int page, left, bottom, proto, bitmap;        // proto < 0: ~index into large
    uint8_t kind;
    std::vector<const compose::Patch *> patches; // that move with it
    int group = -1;                              // marks that must keep their distances
  };
  std::vector<Item> items;
  std::vector<std::unique_ptr<Typesetter>> types(kinds);
  std::vector<compose::Solution> runs(large.size());
  size_t cut = 0, rules = 0, patched = 0;
  if (rule.patch > 0) {
    std::vector<char> exact(large.size()), among(large.size());
    for (const Placed &m : placed)
      if (m.bitmap < 0)
        exact[~m.bitmap] = m.exact, among[~m.bitmap] = m.kind;
    std::vector<std::vector<size_t>> lines(kinds);
    std::vector<std::vector<glyphs::Shape>> line_bitmaps(kinds);
    for (size_t i = 0; i < large.size(); ++i)
      if (exact[i])
        continue;
      else if (const glyphs::Shape straight = straighten(*large[i], rule.tolerance))
        large[i] = straight, ++rules;
      else
        lines[size_t(among[i])].push_back(i), line_bitmaps[size_t(among[i])].push_back(large[i]);
    for (size_t which = 0; which < kinds; ++which) {
      types[which] = std::make_unique<Typesetter>(mergers[which], rules_of[which]);
      std::vector<compose::Solution> set = types[which]->runs(line_bitmaps[which]);
      for (size_t k = 0; k < lines[which].size(); ++k)
        runs[lines[which][k]] = std::move(set[k]);
    }
    lap("runs");
  }
  int groups = 0;
  std::map<std::pair<int, int>, int> group_of; // page and cluster
  for (const Placed &m : placed) {
    int group = m.exact ? 0 : -1;
    if (!m.exact && m.cluster >= 0) {
      const auto [at, fresh] = group_of.try_emplace({m.page, m.cluster}, groups + 1);
      groups += fresh;
      group = at->second;
    }
    static const compose::Solution none;
    Merger &merger = mergers[m.kind];
    const Typesetter *type = types[m.kind].get();
    const compose::Solution &set = !type ? none : m.bitmap < 0 ? runs[~m.bitmap] : type->settings[m.bitmap];
    // Positions have no sign. A letter that would start outside the page is not
    // worth a special case, so the mark keeps its own bitmap.
    const bool fits = std::all_of(set.parts.begin(), set.parts.end(), [&](const compose::Part &p) { return m.left + p.dx >= 0 && m.bottom + p.dy >= 0; });
    if (!set.parts.empty() && fits) {
      cut += set.parts.size() > 1;
      const size_t first = items.size();
      if (group < 0 && set.parts.size() > 1)
        group = ++groups;
      for (const compose::Part &p : set.parts)
        items.push_back({m.page, m.left + p.dx, m.bottom + p.dy, type->prototype(p.letter), -1, m.kind, {}, group});
      for (const compose::Patch &p : set.patches)
        items[first + p.owner].patches.push_back(&p), ++patched;
    } else if (m.bitmap < 0) {
      items.push_back({m.page, m.left, m.bottom, m.bitmap, -1, m.kind, {}, group});
    } else if (!set.parts.empty()) {
      items.push_back({m.page, m.left, m.bottom, merger.keep(m.bitmap), -1, m.kind, {}, group});
    } else {
      const Offset &o = merger.offset[m.bitmap];
      items.push_back({m.page, m.left + o.dx, m.bottom + o.dy, merger.choice[m.bitmap], m.bitmap, m.kind, {}, group});
    }
  }

  // Prototypes come first, in their order, if they are seen on two pages or more. The rest follows as it is used.
  std::vector<std::vector<int>> first_page(kinds);
  std::vector<std::vector<char>> shared(kinds);
  for (size_t which = 0; which < kinds; ++which)
    first_page[which].assign(mergers[which].protos.size(), -1), shared[which].assign(mergers[which].protos.size(), 0);
  for (const Item &m : items)
    if (m.proto >= 0) {
      int &first = first_page[m.kind][m.proto];
      if (first < 0)
        first = m.page;
      else if (first != m.page)
        shared[m.kind][m.proto] = 1;
    }

  glyphs::Book out;
  std::vector<std::vector<int>> number_of(kinds);
  const auto add_shape = [&](glyphs::Shape shape) {
    out.shapes.push_back(std::move(shape));
    return int(out.shapes.size()) - 1;
  };
  for (size_t which = 0; which < kinds; ++which) {
    number_of[which].assign(mergers[which].protos.size(), -1);
    for (size_t p = 0; p < mergers[which].protos.size(); ++p)
      if (shared[which][p])
        number_of[which][p] = add_shape(shape_of(mergers[which].protos[p].glyph));
  }
  const size_t common = out.shapes.size();

  size_t next = 0;
  std::ofstream patches;
  if (rule.patch > 0)
    patches.open(std::string(target) + ".patches");
  for (size_t page = 0; page < in.pages.size(); ++page) {
    out.pages.push_back({in.pages[page].width, in.pages[page].height, {}});
    std::vector<glyphs::Mark> &marks = out.pages.back().marks;
    for (; next < items.size() && items[next].page == int(page); ++next) {
      const Item &m = items[next];
      const Merger &merger = mergers[m.kind];
      glyphs::Mark mark{0, m.left, m.bottom};
      if (m.proto < 0) {
        mark.shape = add_shape(large[~m.proto]);
      } else if (m.left < 0 || m.bottom < 0) {
        // As above.
        mark.left -= merger.offset[m.bitmap].dx;
        mark.bottom -= merger.offset[m.bitmap].dy;
        mark.shape = add_shape(shape_of(merger.bitmaps[m.bitmap]));
      } else {
        int &number = number_of[m.kind][m.proto];
        if (number < 0)
          number = add_shape(shape_of(merger.protos[m.proto].glyph));
        mark.shape = number;
      }
      const size_t number = marks.size();
      marks.push_back(mark);
      if (m.group >= 0 && patches.is_open())
        patches << "group " << page << ' ' << number << ' ' << m.group << '\n';
      for (const compose::Patch *p : m.patches) {
        patches << "patch " << page << ' ' << number << ' ' << p->add << ' ' << p->x << ' ' << p->y << ' ' << p->pixels.width << ' ' << p->pixels.height << ' ';
        for (uint8_t on : p->pixels.at)
          patches << char('0' + on);
        patches << '\n';
      }
    }
  }
  glyphs::write(out, target);
  lap("output");

  size_t distinct = 0, protos = 0, letters = 0;
  for (size_t which = 0; which < kinds; ++which)
    distinct += mergers[which].bitmaps.size(), protos += mergers[which].protos.size(), letters += types[which] ? types[which]->size() : 0;
  std::printf("{\"marks\": %zu, \"distinct\": %zu, \"prototypes\": %zu, \"shared\": %zu, \"local\": %zu, "
              "\"large\": %zu, \"letters\": %zu, \"cut\": %zu, \"patches\": %zu, \"rules\": %zu}\n",
              placed.size(), distinct, protos, common,
              out.shapes.size() - common, large.size(), letters, cut, patched, rules);
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  mallopt(M_MMAP_THRESHOLD, 32 << 20), mallopt(M_TRIM_THRESHOLD, 1 << 30); // pages come one after the other: keep their memory
  if (argc != 8 && argc != 10) {
    std::cerr << "usage: jb2merge <in> <out> <tolerance> <slack> <join> <fuse> <hole> [<patch> <gap>]\n";
    return 2;
  }
  try {
    return merge(argv[1], argv[2], {std::stoi(argv[3]), std::stod(argv[4]), std::stod(argv[5]), std::stod(argv[6]),
                                   std::stoi(argv[7]), argc == 10 ? std::stoi(argv[8]) : 0, argc == 10 ? std::stoi(argv[9]) : 0});
  } catch (const std::exception &error) {
    std::cerr << argv[1] << ": " << error.what() << '\n';
  }
  return 1;
}
