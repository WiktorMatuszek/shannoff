// The two bitmap searches of jb2merge on a CUDA card. The card only shifts, masks and
// counts bits. It returns integers, and more candidates than needed where they tie, so
// that every price in floating point and every tie is settled by the same code as
// without a card. The result is the same to the bit.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace gpu {

// In the browser only letters are placed on the card. Finding prototypes is quick for a few pages.
#ifdef __EMSCRIPTEN__
constexpr bool MATCHES = false;
#else
constexpr bool MATCHES = true;
#endif

// A glyph of the merger. Body, halo, core and near are columns of <words> words a row, <stride> words apart.
struct Shape {
  int width, height, pad, rows, ink, holes, pieces, words, stride;
  double cx, cy;
  const uint64_t *body, *halo, *core, *near;
};

struct Match {
  int mark, proto, distance;
  int16_t dx, dy;
};

// Finds all prototypes that match a mark, each at its best offset.
class Matcher {
public:
  explicit Matcher(int tolerance);
  ~Matcher();
  void set_marks(const std::vector<Shape> &marks);
  void set_allowed(const std::vector<int> &allowed); // of each mark
  void clear_protos();
  void add_protos(const std::vector<Shape> &protos);
  // Match::mark is an index into <marks>.
  void find(const int *marks, size_t count, std::vector<Match> &out);

private:
  struct State;
  State *s_;
};

struct Letter {
  int width, height;
  const unsigned __int128 *body, *core; // height + 2 * reach rows
};

// A mark, and its ink grown by reach on a margin of reach.
struct Mark {
  int width, height, words, core_words;
  const uint64_t *body, *core;
  const int *sums; // ink left of each column in the rows before each, (width + 1) * (height + 1) numbers
};

struct Hit {
  int mark, differing, letter, x, dx, dy, sum; // a whole book can have more than 32767 letters
};

// Places letters on marks.
class Setter {
public:
  explicit Setter(int reach);
  ~Setter();
  void add_letter(const Letter &letter);
  // All places that can be among the best of the three best letters.
  void singles(const std::vector<Mark> &marks, std::vector<Hit> &out);
  // All places that can be the cheapest step of a path from column x to another one.
  void splits(const std::vector<Mark> &marks, std::vector<Hit> &out);

private:
  struct State;
  State *s_;
};

} // namespace gpu
