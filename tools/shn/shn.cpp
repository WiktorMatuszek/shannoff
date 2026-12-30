// shn encode <marks> <out.shn> [<snap x> <snap y> [<patches>]]
// shn draw <marks> <directory> [<snap x> <snap y> [<patches>]]
// shn decode <in.shn> <directory> [<alphabet>]
//
// A container for pages made of glyphs. It holds exactly the marks
// that jb2merge writes (see glyphs.h), and codes them like this:
//
// * All shapes of the book sit in one dictionary, in order of first use. A new shape
//   needs no index, only a flag. picture.h codes their pixels.
// * Shapes are grouped into letters by similarity. The next letter is predicted from
//   the letters before it, then the variant from the variants used lately. No OCR is
//   involved, a letter is only a number.
// * Positions follow a model of the line: gap to the previous mark, height above the
//   baseline, columns shared with the line above, distance to the next line.
//
// With a snap distance, the encoder puts a mark where the model expects it if that is
// at most so many pixels away. The error does not add up: every mark is compared with
// its own place on the page. The file says whether marks were snapped, because the
// model then learns the bend of a line from fewer corrections.
//
// Patches from jb2merge add ink to one mark or take it away from it, and move with it. The file
// holds them as one small picture for each mark, of the pixels that differ from its shape.
// Marks of a group keep their distances: an M set as N and I with patches is only an M
// while the parts stay together. Group 0 is not moved at all.
//
// The alphabet is for looking at: "SHNA", the numbers of shapes and marks, for each shape width,
// height and letter, for each mark page, shape, left and top, all numbers as in the file itself, then the
// shapes with a byte for each pixel, from the top.
//
// "draw" gives the pages of "encode" and then "decode" without coding anything.
//
// The encoder and the decoder run the same function (Model::mark), so they cannot
// disagree about the state. The price is random access: a book decodes in order.
//
// Files that begin with SHN3 are from before 27 December 2026. shn3/ reads them.

#include "glyphs.h"
#include "mixer.h"
#include "picture.h"
#include "rule.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <tuple>

using shn::ArithmeticCoder;
using shn::Mixer;
using shn::Picture;

namespace {

constexpr char MAGIC[] = "SHN5";
constexpr int UNIT = 256;      // baselines are in 1/256 pixel
constexpr int BASE_STEP = 64;   // and transmitted in quarters
constexpr int LIFT_STEP = 32;
constexpr int SLOPE_STEP = 16;
constexpr int LETTER_PERCENT = 18; // bitmaps closer than this are variants of a letter

struct Mark {
  int shape = 0, left = 0, bottom = 0;
  int patches = -1; // index into a list of lists, or none
  int group = -1;   // marks that keep their distances, known to the encoder only
};

struct Patch {
  int add = 0, x = 0, y = 0, width = 0, height = 0; // place relative to the mark
  std::vector<uint8_t> pixels;
};

using Patches = std::vector<std::vector<Patch>>;

struct Shape {
  int width = 0, height = 0, ink = 0, letter = 0, variant = 0;
};

uint32_t hash(std::initializer_list<int> values) {
  uint32_t h = 0;
  for (int v : values)
    h = (h ^ uint32_t(v)) * 0x9E3779B1u, h ^= h >> 15;
  return h;
}

constexpr int DRAWING = 160; // px, longer shapes count as drawings in the statistics

int width_of(int count) {
  int bits = 0;
  while (1 << bits < count)
    ++bits;
  return bits;
}

// Both sides derive this from the dictionary, so it is not transmitted.
std::vector<Shape> describe(const std::vector<Picture> &pictures) {
  std::vector<Shape> shapes(pictures.size());
  std::vector<int> variants;
  glyphs::ParentFinder known;
  for (int i = 0; i < int(shapes.size()); ++i) {
    const Picture &p = pictures[i];
    const glyphs::Shape shape = glyphs::shape_from(p.pixels, p.width, p.height);
    Shape &s = shapes[i];
    s.width = shape->width;
    s.height = shape->height;
    s.ink = shape->ink;
    const int like = known.find(*shape, LETTER_PERCENT);
    if (like < 0) {
      s.letter = int(variants.size());
      variants.push_back(0);
    } else {
      s.letter = shapes[like].letter;
    }
    s.variant = variants[s.letter]++;
    known.add(i, shape);
  }
  return shapes;
}

struct RuleMark {
  Rule2D rule;
  int left = 0, bottom = 0;
};

struct Line {
  int base = 0; // baseline at the left edge of the first mark, 1/256 pixel
  std::vector<Mark> marks;
};

// What the encoder found out about the typography. Each number is coded once, when
// its shape first appears.
struct Metrics {
  int lift = 0;           // bottom above the baseline, in LIFT_STEP
  int before = 0, after = 0; // space on both sides, in half pixels
};

struct Sheet {
  int width = 0, height = 0;
  int slope = 0; // rise of the lines per 1024 pixels, in SLOPE_STEP
  std::vector<RuleMark> rules;
  std::vector<Line> lines;
  std::vector<Mark> loose; // drawings and other marks that sit on no line
};

int floor_div(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }

int median(std::vector<int> v) {
  if (v.empty())
    return 0;
  std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
  return v[v.size() / 2];
}

// Codes pages. When decoding, the sheet is filled in.
class Model {
public:
  enum Kind { GAP, NEW, LETTER, VARIANT, KERN, SPACE, ALIGNED, LIFT, LINE_X, LINE_Y, METRICS, RULES, LOOSE, COUNTS, PATCH, INK, SIZES, PLAIN, SIMILAR, KINDS };

  Model(Mixer &mixer, const std::vector<Shape> &shapes, const std::vector<Picture> &pictures, Patches &patches,
        std::vector<Metrics> metrics, bool snapped, int snap_x = 0, int snap_y = 0)
      : mixer_(mixer), shapes_(shapes), pictures_(pictures), patches_(patches), snapped_(snapped), snap_x_(snap_x), snap_y_(snap_y), metrics_(std::move(metrics)) {
    for (const Shape &s : shapes)
      letters_ = std::max(letters_, s.letter + 1);
    letter_bits_ = width_of(letters_);
    members_.resize(letters_);
    last_variant_.assign(letters_, {0, 0});
    letter_ink_.resize(letters_);
    metrics_.resize(shapes.size());
    std::vector<int> heights, widths;
    for (const Shape &s : shapes)
      heights.push_back(s.height), widths.push_back(s.width);
    height_ = std::max(8, median(heights));
    width_ = std::max(6, median(widths));
  }

  void page(Sheet &sheet) {
    slope_ = sheet.slope = slope_ + mixer_.number(COUNTS, sheet.slope - slope_, {1});
    resize(sheet.rules, 2);
    for (RuleMark &r : sheet.rules)
      rule(r);
    resize(sheet.lines, 3);
    above_.clear();
    pitch_ = 0;
    line_left_ = top_left_;
    line_base_ = top_base_;
    for (size_t i = 0; i < sheet.lines.size(); ++i)
      line(sheet.lines[i], i == 0);
    resize(sheet.loose, 4);
    for (Mark &m : sheet.loose) {
      follow(m);
      shape(m, 3, -1);
      m.left = loose_.left += mixer_.number(LOOSE, m.left - loose_.left, {1});
      m.bottom = loose_.bottom += mixer_.number(LOOSE, m.bottom - loose_.bottom, {2});
      patch(m);
    }
  }

private:
  enum Gap { KERNED, SPACED, END };
  static constexpr int BREAK = 1 << 20; // history tokens that are not letters

  struct Average {
    int value = 0, count = 0;
    void add(int x) {
      count += count < 24;
      value += (x - value) / count;
    }
  };

  struct Column {
    int left, right, letter;
    bool starts; // follows a space
  };

  // Repeated decisions cost next to nothing, so a small file could ask for any number of things.
  // These limits hold for a whole file: 16 million lines, loose marks, rules and patches, and 2^30 pixels
  // of rules and of patches, cut to their ink.
  static constexpr int64_t MOST_ITEMS = 1 << 24, MOST_PIXELS = int64_t(1) << 30;
  static constexpr int64_t MOST_BOXES = int64_t(1) << 32; // pixels around marks with patches: they take time, only what is kept takes memory
  static constexpr int64_t MOST_MARKS = 1 << 25; // in lines of text
  static constexpr int64_t MOST_STEPS = int64_t(1) << 38; // through the line above
  int64_t marks_ = 0, steps_ = 0;
  int64_t items_ = 0, pixels_ = 0, boxes_ = 0;
  static void spend(int64_t &spent, int64_t more, int64_t most) {
    if ((spent += more) > most)
      throw std::runtime_error("beyond the limits of the format");
  }

  template <class T> void resize(std::vector<T> &list, uint32_t which) {
    const int count = mixer_.number(COUNTS, int(list.size()), {which});
    if (count < 0)
      throw std::runtime_error("damaged file");
    spend(items_, count, MOST_ITEMS);
    list.resize(size_t(count));
  }

  // The distance to code: nothing if the expected place is close enough.
  static int snap(int off, int limit) { return std::abs(off) <= limit ? 0 : off; }

  int field(int value, int &last, uint32_t which) {
    return last += mixer_.number(RULES, value - last, {hash({int(which)}), hash({int(which), rule_same_, 1})});
  }

  void rule(RuleMark &r) {
    Rule2D &v = r.rule;
    v.upright = mixer_.flag(RULES, v.upright, {hash({100}), hash({101, last_rule_.rule.upright})});
    RuleMark &last = v.upright == last_rule_.rule.upright ? last_rule_ : other_rule_;
    if (&last == &other_rule_)
      std::swap(last_rule_, other_rule_);
    Rule2D &o = last_rule_.rule;
    const int bend = v.end - v.low;
    v.length = field(v.length, o.length, 1 + 10 * v.upright);
    rule_same_ = v.length == previous_length_;
    previous_length_ = v.length;
    v.thick = field(v.thick, o.thick, 2 + 10 * v.upright);
    const int slant = field(bend, o.end, 3 + 10 * v.upright); // o.end holds the slant
    // The box fits the stroke, up to a margin.
    v.low = mixer_.number(RULES, v.low, {hash({4, slant < 0 ? -slant : 0}), hash({4})});
    v.end = v.low + slant;
    v.across = std::max(v.low, v.end) + v.thick + mixer_.number(RULES, v.across - std::max(v.low, v.end) - v.thick, {5});
    if (v.length < 1 || v.across < 1)
      throw std::runtime_error("damaged file");
    spend(pixels_, int64_t(v.length) * v.across, MOST_PIXELS);
    r.left = field(r.left, last_rule_.left, 6 + 10 * v.upright);
    r.bottom = field(r.bottom, last_rule_.bottom, 7 + 10 * v.upright);
    o.upright = v.upright;
  }

  void line(Line &l, bool first) {
    const auto *moved = l.marks.empty() ? nullptr : shift(l.marks[0]);
    const int start = l.marks.empty() ? 0 : l.marks[0].left + (moved ? moved->first : 0);
    const int left = mixer_.number(LINE_X, snap(start - line_left_, moved ? 0 : snap_x_), {hash({1}), hash({line_x_error_, 2}), hash({first, 3})});
    line_x_error_ = std::clamp(left, -5, 5);
    // The next line is one pitch below, or level with this one after a wide gap.
    const int place = line_left_ + left, drift = int(int64_t(slope_) * (place - line_left_) * SLOPE_STEP / 1024);
    const int level = mixer_.flag(LINE_Y, std::abs(l.base - line_base_ - drift) < UNIT * height_ / 2, {hash({level_ & 7}), hash({level_ & 1, left > 0, 1})});
    level_ = level_ << 1 | level;
    const int usual = line_base_ + drift - (level ? 0 : pitch_);
    const int off = mixer_.number(LINE_Y, floor_div(l.base - usual + BASE_STEP / 2, BASE_STEP), {hash({level, 2}), hash({level, line_y_error_, 3}), hash({first, level, 4})});
    line_y_error_ = std::clamp(off, -8, 8);
    const int base = usual + off * BASE_STEP;
    if (!first && !level)
      pitch_ = line_base_ + drift - base;
    if (first)
      top_left_ = place, top_base_ = base;
    if (!level && !line_.empty()) {
      above_ = std::move(line_);
      line_.clear();
    }
    l.base = line_base_ = base_ = base;
    line_left_ = place;
    right_ = place;
    spaces_ = 0;

    push(BREAK + END), word_ = 0;
    since_break_ = 0;
    for (size_t i = 0;; ++i) {
      if (i == l.marks.size())
        l.marks.emplace_back(); // decoding
      spend(marks_, 1, MOST_MARKS), spend(steps_, int64_t(above_.size()), MOST_STEPS);
      Mark &m = l.marks[i];
      mark(m, i == 0);
      if (!mixer_.encoding() ? next_gap(0) == END : next_gap(i + 1 == l.marks.size() ? int(END) : gap_before(l.marks[i + 1])) == END)
        break;
    }
  }

  int gap_before(const Mark &m) const {
    const auto *moved = shift(m);
    return (m.left + (moved ? moved->first : 0) - right_) * 100 > 45 * width_ ? SPACED : KERNED;
  }

  int next_gap(int gap) {
    const Column column = next_column();
    const int ahead = std::clamp((column.left - right_) * 4 / width_, -4, 40), *h = history_;
    if (!mixer_.flag(GAP, gap != KERNED, {hash({since_break_}), hash({h[0], ahead}), hash({h[0], h[1], 1}), hash({ahead, gap_history_, 2}), hash({owner_, ahead, 8}), hash({int(word_), since_break_, 3}), hash({h[0], h[1], h[2], 4}), hash({int(word_), h[5], h[6], 5}), hash({h[0], std::clamp((line_end() - right_) / width_, -2, 12), 6}), hash({h[0], owner_, 7})}))
      gap = KERNED;
    else
      gap = mixer_.flag(GAP, gap == END, {hash({7}), hash({(line_end() - right_) / width_, 1}), hash({ahead, 2}), hash({h[0], 3}), hash({gap_history_, ahead, 4})}) ? END : SPACED;
    gap_ = gap;
    since_break_ = gap == KERNED ? std::min(since_break_ + 1, 20) : 0;
    gap_history_ = (gap_history_ << 2 | gap) & 255;
    if (gap == SPACED)
      push(BREAK + gap), word_ = 0;
    return gap;
  }

  int line_end() const { return above_.empty() ? 0 : above_.back().right; }

  // The first mark of a group may be snapped. The others then move as far as it did.
  const std::pair<int, int> *shift(const Mark &m) const {
    const auto moved = m.group < 0 ? moved_.end() : moved_.find(m.group);
    return moved == moved_.end() ? nullptr : &moved->second;
  }

  bool follow(Mark &m) const {
    const auto *moved = shift(m);
    if (moved)
      m.left += moved->first, m.bottom += moved->second;
    return moved;
  }

  void mark(Mark &m, bool first) {
    const bool follows = follow(m);
    const int left = m.left, bottom = m.bottom;
    limit_x_ = follows ? 0 : snap_x_, limit_y_ = follows ? 0 : snap_y_;
    const int gap = first ? int(END) : gap_;
    const Column column = next_column();
    shape(m, gap, letter_above(gap));
    const Shape &s = shapes_[m.shape];
    const Metrics &metrics = metrics_[m.shape];
    if (first)
      m.left = line_left_;
    else
      step(m, s, gap, column);

    // Where the expected height falls between two pixels says which way it rounds.
    const int exact = base_ + int(int64_t(slope_) * (m.left - line_left_) * SLOPE_STEP / 1024) + metrics.lift * LIFT_STEP + UNIT / 2;
    const int usual = floor_div(exact, UNIT), part = (exact - usual * UNIT) / (UNIT / 8), b = m.shape;
    const int off = mixer_.number(LIFT, snap(m.bottom - usual, limit_y_), {hash({1}), hash({part, 1}), hash({lift_error_, part, 2}), hash({s.letter, 3}), hash({b, part, 4}), hash({lift_error_, lift_error2_, part, 5}), hash({b, lift_error_, 6}), hash({shapes_[prev_].letter, s.letter, lift_error_, part, 11}), hash({prev_, b, part, 12}), hash({gap, gap == KERNED ? kern_error_ : space_error_, part, lift_error_, 9}), hash({(exact - usual * UNIT) / (UNIT / 32), lift_error_, 10})});
    if (std::abs(off) > 1 << 20 || std::abs(base_) > 1 << 29) // far from any page
      throw std::runtime_error("damaged file");
    m.bottom = usual + off;
    if (m.group >= 0 && !follows)
      moved_[m.group] = {m.left - left, m.bottom - bottom};
    // Two errors to the same side mean that the line bends.
    if (!snapped_ || off * lift_error_ > 0)
      base_ += off * UNIT / (snapped_ ? 2 : 6);
    lift_error2_ = lift_error_;
    lift_error_ = std::clamp(off, -4, 4);

    push(s.letter);
    prev_ = m.shape;
    word_ = (word_ + uint32_t(s.letter) + 1) * 0x2F0B4C47u;
    if (m.left + s.width > right_ || gap != KERNED)
      right_ = m.left + s.width, owner_ = m.shape;
    line_.push_back({m.left, m.left + s.width, s.letter, gap != KERNED});
    patch(m);
  }

  void patch(Mark &m) {
    const Shape &s = shapes_[m.shape];
    const bool any = mixer_.flag(PATCH, m.patches >= 0, {hash({1}), hash({patched_ & 7, 2}), hash({patched_, 3}), hash({m.shape, 4}), hash({s.letter, patched_ & 3, 5})});
    patched_ = (patched_ << 1 | int(any)) & 255;
    if (any)
      difference(m);
  }

  // What the patches of a mark do to its shape is coded as one picture: the pixels in which
  // the mark as drawn differs from the shape. Its box is the shape with a margin of MARGIN
  // pixels, or more where ink was added further out. The decoder makes two patches of it,
  // one that adds and one that takes away, which draw the same page.
  void difference(Mark &m) {
    constexpr int MARGIN = 4;  // of the box around the shape
    constexpr int RIM = 4;     // blank paper around the box, as far as contexts look
    constexpr int FURTHEST = 4096;
    constexpr int64_t MOST_BOX = 1 << 26; // pixels
    const Shape &s = shapes_[m.shape];
    const std::vector<uint8_t> &letter = pictures_[m.shape].pixels;
    const int width = s.width, height = s.height;
    const bool encoding = mixer_.encoding();

    // The box, and how far it goes beyond the margin: left, below, right, above.
    int far[4] = {};
    if (encoding)
      for (const Patch &p : patches_[m.patches])
        if (p.add)
          for (int y = 0; y < p.height; ++y)
            for (int x = 0; x < p.width; ++x)
              if (p.pixels[size_t(y) * p.width + x]) {
                const int u = x + p.x, v = y + p.y;
                const int beyond[4] = {-u, -v, u - width + 1, v - height + 1};
                for (int i = 0; i < 4; ++i)
                  far[i] = std::max(far[i], beyond[i] - MARGIN);
              }
    const bool big = mixer_.flag(PATCH, far[0] || far[1] || far[2] || far[3], {hash({40}), hash({41, m.shape})});
    for (int i = 0; i < 4; ++i) {
      if (big)
        far[i] = mixer_.number(PATCH, far[i], {hash({42 + i}), hash({42 + i, m.shape})});
      if (far[i] < 0 || far[i] > FURTHEST)
        throw std::runtime_error("damaged file");
    }
    const int left = MARGIN + far[0], below = MARGIN + far[1];
    const int box_width = width + left + MARGIN + far[2], box_height = height + below + MARGIN + far[3];
    spend(items_, 1, MOST_ITEMS);
    if (int64_t(box_width) * box_height > MOST_BOX)
      throw std::runtime_error("beyond the limits of the format");
    spend(boxes_, int64_t(box_width) * box_height, MOST_BOXES);

    // In a frame with a blank rim: the shape and what differs.
    const int stride = box_width + 2 * RIM;
    const size_t area = size_t(stride) * (box_height + 2 * RIM);
    const auto at = [&](int u, int v) { return size_t(v + below + RIM) * stride + u + left + RIM; }; // by place in the shape
    std::vector<uint8_t> shape(area), diff(area);
    for (int v = 0; v < height; ++v)
      for (int u = 0; u < width; ++u)
        shape[at(u, v)] = letter[size_t(v) * width + u] != 0;
    if (encoding) {
      std::vector<uint8_t> drawn = shape;
      const auto apply = [&](int add) {
        for (const Patch &p : patches_[m.patches])
          if (p.add == add)
            for (int y = 0; y < p.height; ++y)
              for (int x = 0; x < p.width; ++x) {
                const int u = x + p.x, v = y + p.y;
                if (p.pixels[size_t(y) * p.width + x] && (add || (u >= 0 && v >= 0 && u < width && v < height)))
                  drawn[at(u, v)] = uint8_t(add);
              }
      };
      apply(0);
      apply(1);
      for (size_t i = 0; i < area; ++i)
        diff[i] = drawn[i] ^ shape[i];
    }
    bool seen = false; // in this row
    for (int y = 0; y < box_height; ++y) {
      seen = false;
      for (int x = 0; x < box_width; ++x) {
        const size_t i = size_t(y + RIM) * stride + x + RIM;
        const auto L = [&](int dx, int dy) { return int(shape[i + dy * stride + dx]); };
        const auto D = [&](int dx, int dy) { return int(diff[i + dy * stride + dx]); };
        const auto T = [&](int dx, int dy) { return L(dx, dy) ^ D(dx, dy); };
        const int c = L(0, 0);
        const int near = c | L(-1, 0) << 1 | L(1, 0) << 2 | L(0, -1) << 3 | L(0, 1) << 4 | L(-1, -1) << 5 | L(1, -1) << 6 | L(-1, 1) << 7 | L(1, 1) << 8;
        const int close = D(-1, 0) | D(0, -1) << 1 | D(1, -1) << 2 | D(-1, -1) << 3;
        const int around = close | D(-2, 0) << 4 | D(0, -2) << 5 | D(2, -1) << 6 | D(-3, 0) << 7;
        Mixer::Sure &sure = mixer_.sure(2, uint32_t(around << 9 | near));
        if (sure.sure()) {
          diff[i] = uint8_t(mixer_.code_sure(INK, sure, diff[i]));
          seen |= diff[i] != 0;
          continue;
        }
        const int wide = L(-2, 0) | L(2, 0) << 1 | L(0, -2) << 2 | L(0, 2) << 3 | L(-2, -2) << 4 | L(2, 2) << 5 | L(-2, 2) << 6 | L(2, -2) << 7;
        const int further = L(-1, 2) | L(1, 2) << 1 | L(-2, 1) << 2 | L(2, 1) << 3 | L(-1, -2) << 4 | L(1, -2) << 5 | L(-2, -1) << 6 | L(2, -1) << 7;
        const int drawn = T(-1, 0) | T(0, -1) << 1 | T(1, -1) << 2 | T(-1, -1) << 3 | T(-2, 0) << 4 | T(0, -2) << 5;
        // How far the colour of the shape goes on, in the four directions.
        const auto run = [&](int step, int most) {
          int n = 0;
          while (n < most && int(shape[i + (n + 1) * step]) == c)
            ++n;
          return n;
        };
        const int up = run(stride, 3), down = run(-stride, 3), back = run(-1, 4), on = run(1, 4);
        diff[i] = uint8_t(mixer_.pixel(INK, diff[i], {hash({60, near, close}), hash({61, c, drawn, L(1, 0), L(0, 1), L(-1, 1), L(1, 1)}), 
                                                      hash({74, near, around}), hash({67, m.shape, x - left, y - below}),
                                                      hash({68, c, close, std::min(x, 7), std::min(box_width - 1 - x, 7), std::min(y, 7), std::min(box_height - 1 - y, 7), seen}),
                                                      hash({70, near, wide, close, further}), hash({71, c, up, down, back, on, close})},
                                        {uint32_t(c << 7 | (around & 127))}));
        seen |= diff[i] != 0;
        sure.learn(diff[i]);
      }
    }
    if (!encoding) {
      m.patches = int(patches_.size());
      patches_.emplace_back();
    }
    // Each is cut to its ink, to keep the pages of a book in little memory.
    for (int add = 0; add < 2; ++add) {
      const auto ink = [&](int x, int y) {
        const size_t i = size_t(y + RIM) * stride + x + RIM;
        return diff[i] && shape[i] != add;
      };
      int x0 = box_width, y0 = box_height, x1 = 0, y1 = 0;
      for (int y = 0; y < box_height; ++y)
        for (int x = 0; x < box_width; ++x)
          if (ink(x, y))
            x0 = std::min(x0, x), y0 = std::min(y0, y), x1 = std::max(x1, x + 1), y1 = std::max(y1, y + 1);
      if (x1 <= x0)
        continue;
      spend(pixels_, int64_t(x1 - x0) * (y1 - y0), MOST_PIXELS); // on both sides, so that what is written can be read
      if (encoding)
        continue;
      Patch p{add, x0 - left, y0 - below, x1 - x0, y1 - y0, std::vector<uint8_t>(size_t(x1 - x0) * (y1 - y0))};
      for (int y = 0; y < p.height; ++y)
        for (int x = 0; x < p.width; ++x)
          p.pixels[size_t(y) * p.width + x] = ink(x0 + x, y0 + y);
      patches_[m.patches].push_back(std::move(p));
    }
  }

  void step(Mark &m, const Shape &s, int gap, const Column &column) {
    const int a = owner_, b = m.shape, la = shapes_[a].letter, lb = s.letter;
    int step = m.left - right_;
    if (gap == KERNED) {
      const int usual = floor_div(metrics_[a].after + metrics_[b].before + 1, 2);
      const int off = mixer_.number(KERN, snap(step - usual, limit_x_), {hash({1}), hash({lb, 2}), hash({la, 3}), hash({la, lb, 4}), hash({a, b, 5}), hash({la, lb, kern_error_, 6})});
      kern_error_ = std::clamp(off, -4, 4);
      m.left = right_ + usual + off;
      return;
    }
    const int distance = std::min((column.left - right_) * 2 / width_, 30);
    const bool close = std::abs(m.left - column.left) <= width_ / 2;
    if (column.letter >= 0 && mixer_.flag(ALIGNED, close, {hash({1}), hash({aligned_ & 3, 2}), hash({aligned_ & 15, 3}), hash({distance, 4}), hash({distance, aligned_ & 3, 5})})) {
      aligned_ = aligned_ << 1 | 1;
      const int off = mixer_.number(SPACE, snap(m.left - column.left, limit_x_), {hash({11}), hash({lb, 12}), hash({column_error_, 13}), hash({column.letter, lb, 14}), hash({column_error_, lb, 15})});
      column_error_ = std::clamp(off, -6, 6);
      m.left = column.left + off;
      return;
    }
    if (column.letter >= 0)
      aligned_ <<= 1;
    const int usual = space_.count ? space_.value : width_;
    const int off = mixer_.number(SPACE, snap(step - usual, limit_x_), {hash({1}), hash({lb, 2}), hash({la, 3}), hash({la, lb, 4}), hash({space_error_, 5}), hash({spaces_ ? space_error_ : 99, la, lb, 6})});
    space_error_ = std::clamp(off, -8, 8);
    step = usual + off;
    if (step < 3 * width_)
      space_.count = 1, space_.value = step; // lines are justified: spaces repeat
    ++spaces_;
    m.left = right_ + step;
  }

  // The first place after the current one where the line above starts a word.
  Column next_column() const {
    for (const Column &c : above_)
      if (c.starts && c.left > right_ + width_ / 4)
        return c;
    return {right_ + 100 * width_, right_ + 100 * width_, -1, true};
  }

  int letter_above(int gap) const {
    const int x = right_ + (gap == SPACED ? width_ : width_ / 2);
    int best = -1, distance = 2 * width_;
    for (const Column &c : above_) {
      const int d = std::abs((c.left + c.right) / 2 - x);
      if (d < distance)
        distance = d, best = c.letter;
    }
    return best;
  }

  void shape(Mark &m, int gap, int near) {
    const int *h = history_;
    const bool fresh = m.shape == seen_;
    if (seen_ < int(shapes_.size()) &&
        (seen_ == 0 || mixer_.flag(NEW, fresh, {hash({gap}), hash({news_ & 7, gap == 3}), hash({news_ & 255, 1}), hash({h[0], 2}), hash({h[0], h[1], 3}), hash({seen_ < 200, gap, 4})}))) {
      m.shape = seen_++;
      const Shape &s = shapes_[m.shape];
      members_[s.letter].push_back(m.shape);
      news_ = news_ << 1 | 1;
      if (gap != 3) {
        Metrics &own = metrics_[m.shape];
        const int size = std::min(s.height * 4 / height_, 12);
        own.lift = mixer_.number(METRICS, own.lift, {hash({1}), hash({size, 1})});
        own.before = mixer_.number(METRICS, own.before, {hash({2}), hash({size, 2})});
        own.after = mixer_.number(METRICS, own.after, {hash({3}), hash({size, 3})});
      }
      return;
    }
    news_ <<= 1;
    const int wanted = mixer_.encoding() ? shapes_[m.shape].letter : 0;
    const uint32_t chooser = uint32_t((h[0] == BREAK + SPACED ? (h[1] & 127) + 128 : h[0] & 127) & 255);
    const int letter = mixer_.symbol(LETTER, wanted, letter_bits_,
                                     {hash({gap}), hash({near, 1}), hash({h[0], 2}), hash({h[0], near, 3}),
                                      hash({h[0], h[1], 4}), hash({h[0], h[1], h[2], 5}), hash({int(word_), 6}),
                                      hash({h[0], h[1], h[2], h[3], 7}), hash({h[0], h[1], h[2], h[3], h[4], h[5], 8}), hash({owner_, gap, 9}), hash({since_break_, h[0], near, 10}), hash({std::clamp((right_ - line_left_) / (width_ * 3), 0, 30), gap == SPACED, gap == END, 11})},
                                     {chooser});
    if (letter >= letters_ || members_[letter].empty())
      throw std::runtime_error("damaged file");
    const std::vector<int> &members = members_[letter];
    const int width = width_of(int(members.size()));
    int variant = mixer_.encoding() ? shapes_[m.shape].variant : 0;
    auto &last = last_variant_[letter];
    if (width)
      variant = mixer_.symbol(VARIANT, variant, width,
                              {hash({letter, width}), hash({letter, last[0], 1}), hash({letter, weight_, 2}),
                               hash({letter, last[0], last[1], 3}), hash({letter, h[0], last[0], 4})});
    if (variant >= int(members.size()))
      throw std::runtime_error("damaged file");
    m.shape = members[variant];
    last[1] = last[0];
    last[0] = variant;
    // Heavy or light printing carries over to the next letters.
    const int ink = shapes_[m.shape].ink * 16;
    Average &mean = letter_ink_[letter];
    if (mean.count) {
      const int relative = std::clamp((ink - mean.value) * 64 / std::max(mean.value, 1), -16, 16);
      darkness_ += (relative * 16 - darkness_) / 8;
      weight_ = (darkness_ + 256) / 24;
    }
    mean.add(ink);
  }

  void push(int token) {
    std::copy_backward(history_, history_ + 7, history_ + 8);
    history_[0] = token;
  }

  Mixer &mixer_;
  const std::vector<Shape> &shapes_;
  const std::vector<Picture> &pictures_;
  Patches &patches_;
  const bool snapped_;
  const int snap_x_, snap_y_; // encoder only, like the next two lines
  int limit_x_ = 0, limit_y_ = 0;
  std::map<int, std::pair<int, int>> moved_{{0, {0, 0}}};
  std::vector<Metrics> metrics_;
  int letters_ = 0, letter_bits_ = 0, height_, width_;

  int seen_ = 0;                          // shapes introduced so far
  std::vector<std::vector<int>> members_; // introduced shapes of each letter
  std::vector<std::array<int, 2>> last_variant_;
  std::vector<Average> letter_ink_;
  int darkness_ = 0, weight_ = 10;

  int history_[8] = {-1, -1, -1, -1, -1, -1, -1, -1}; // latest first
  uint32_t word_ = 0;
  int since_break_ = 0, gap_history_ = 0, news_ = 0, gap_ = 0;

  int slope_ = 0, base_ = 0, right_ = 0, owner_ = 0;
  int line_base_ = 0, line_left_ = 0, pitch_ = 0, top_left_ = 0, top_base_ = 0, level_ = 0;
  Average space_;
  std::vector<Column> above_, line_;
  int kern_error_ = 0, space_error_ = 0, column_error_ = 0, lift_error_ = 0, lift_error2_ = 0;
  int line_x_error_ = 0, line_y_error_ = 0, aligned_ = 0, spaces_ = 0;

  int prev_ = 0;
  int patched_ = 0; // which of the latest marks had patches
  RuleMark last_rule_, other_rule_;
  int rule_same_ = 0, previous_length_ = 0;
  Mark loose_;
};

} // namespace

#include "shn3/model.h"

namespace {

// ---- layout analysis, encoder only ----

// Sorts the marks of a page into lines and estimates the slope of the page. Floating
// point is fine here: the result is coded, not derived again.
class Layout {
public:
  Layout(const std::vector<Shape> &shapes, const std::vector<std::vector<Mark>> &pages) : shapes_(shapes) {
    std::vector<int> heights, widths;
    for (const auto &marks : pages)
      for (const Mark &m : marks)
        if (shapes[m.shape].height > 7)
          heights.push_back(shapes[m.shape].height), widths.push_back(shapes[m.shape].width);
    height_ = std::max(8, median(heights));
    width_ = std::max(6, median(widths));
  }

  void arrange(std::vector<Mark> marks, Sheet &sheet) {
    std::vector<Mark> text;
    for (const Mark &m : marks)
      (shapes_[m.shape].height > 4 * height_ || shapes_[m.shape].width > 14 * width_ ? sheet.loose : text).push_back(m);
    if (text.empty())
      return;
    const double slope = page_slope(text);
    sheet.slope = int(std::lround(slope * 1024 * UNIT / SLOPE_STEP));
    // Lines are peaks in the density of mark centres, once the page is level.
    const auto centre = [&](const Mark &m) { return m.bottom + shapes_[m.shape].height / 2.0 - slope * m.left; };
    double low = 1e9, high = -1e9;
    for (const Mark &m : text)
      low = std::min(low, centre(m)), high = std::max(high, centre(m));
    const int size = int(high - low) + 2;
    std::vector<double> density(size);
    const int spread = height_ / 2;
    for (const Mark &m : text) {
      const double weight = std::min(shapes_[m.shape].width, 3 * width_);
      const int at = int(centre(m) - low);
      for (int d = -spread; d <= spread; ++d)
        if (at + d >= 0 && at + d < size)
          density[at + d] += weight * (1 + spread - std::abs(d));
    }
    std::vector<int> peaks;
    for (int y = 0; y < size; ++y) {
      bool top = density[y] > 0;
      for (int d = 1; top && d <= height_ * 3 / 4; ++d)
        top = (y - d < 0 || density[y - d] < density[y]) && (y + d >= size || density[y + d] <= density[y]);
      if (top)
        peaks.push_back(y);
    }
    std::vector<std::vector<Mark>> rows(peaks.size());
    for (const Mark &m : text) {
      const double y = centre(m) - low;
      size_t best = 0;
      for (size_t p = 1; p < peaks.size(); ++p)
        if (std::abs(peaks[p] - y) < std::abs(peaks[best] - y))
          best = p;
      rows[best].push_back(m);
    }
    for (size_t r = rows.size(); r-- > 0;) {
      std::sort(rows[r].begin(), rows[r].end(), [](const Mark &a, const Mark &b) { return a.left != b.left ? a.left < b.left : a.bottom < b.bottom; });
      if (!rows[r].empty())
        sheet.lines.push_back({0, rows[r]});
    }
  }

  // Fits baselines and the metrics of each shape in turns.
  std::vector<Metrics> measure(std::vector<Sheet> &sheets) {
    const size_t n = shapes_.size();
    std::vector<double> lift(n), before(n), after(n);
    for (int round = 0; round < 6; ++round) {
      std::vector<std::vector<double>> lifts(n);
      for (Sheet &sheet : sheets)
        for (Line &l : sheet.lines) {
          std::vector<double> bases;
          for (const Mark &m : l.marks)
            if (round || shapes_[m.shape].height > height_ / 2)
              bases.push_back(level(sheet, l, m) - lift[m.shape]);
          if (bases.empty())
            for (const Mark &m : l.marks)
              bases.push_back(level(sheet, l, m) - lift[m.shape]);
          const double base = middle(bases);
          l.base = int(std::lround(base * UNIT));
          for (const Mark &m : l.marks)
            lifts[m.shape].push_back(level(sheet, l, m) - base);
        }
      for (size_t i = 0; i < n; ++i)
        if (!lifts[i].empty())
          lift[i] = middle(lifts[i]);
    }
    for (int round = 0; round < 6; ++round) {
      std::vector<std::vector<double>> left(n), right(n);
      for (const Sheet &sheet : sheets)
        for (const Line &l : sheet.lines) {
          int edge = 0, owner = -1;
          for (const Mark &m : l.marks) {
            const int step = m.left - edge;
            if (owner >= 0 && step * 100 <= 45 * width_)
              left[m.shape].push_back(step - after[owner]), right[owner].push_back(step - before[m.shape]);
            if (owner < 0 || m.left + shapes_[m.shape].width > edge)
              edge = m.left + shapes_[m.shape].width, owner = m.shape;
          }
        }
      std::vector<double> &out = round % 2 ? after : before;
      const auto &in = round % 2 ? right : left;
      for (size_t i = 0; i < n; ++i)
        if (!in[i].empty())
          out[i] = middle(in[i]);
    }
    std::vector<Metrics> metrics(n);
    for (size_t i = 0; i < n; ++i)
      metrics[i] = {int(std::lround(lift[i] * UNIT / LIFT_STEP)), int(std::lround(before[i] * 2)), int(std::lround(after[i] * 2))};
    return metrics;
  }

private:
  static double middle(std::vector<double> v) {
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
  }

  // Height of a mark once the slope since the start of its line is taken out.
  static double level(const Sheet &sheet, const Line &l, const Mark &m) {
    return m.bottom - double(sheet.slope) * SLOPE_STEP / UNIT / 1024 * (m.left - l.marks[0].left);
  }

  // The slope that makes the bottoms of the marks line up best.
  double page_slope(const std::vector<Mark> &text) const {
    double best = 0, score = -1;
    std::vector<std::pair<double, double>> at; // bottom and left
    for (const Mark &m : text)
      if (shapes_[m.shape].height > height_ / 2)
        at.emplace_back(m.bottom, m.left);
    std::vector<int> bin(at.size()), count;
    for (int step = -60; step <= 60; ++step) {
      const double slope = step * 0.0005;
      int low = 0, high = 0;
      for (size_t i = 0; i < at.size(); ++i) {
        bin[i] = int(std::floor((at[i].first - slope * at[i].second) / 2));
        low = std::min(low, bin[i]), high = std::max(high, bin[i]);
      }
      count.assign(size_t(high) - low + 1, 0);
      double sum = 0; // of the squares of the counts
      for (const int b : bin)
        sum += 2 * count[size_t(b - low)]++ + 1;
      sum *= 1 - 0.0005 * std::abs(step);
      if (sum > score)
        score = sum, best = slope;
    }
    return best;
  }

  const std::vector<Shape> &shapes_;
  int height_, width_;
};

// ---- files ----

std::string slurp(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("cannot read " + path);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void spill(const std::string &path, const std::string &data) {
  std::ofstream out(path, std::ios::binary);
  if (!out.write(data.data(), std::streamsize(data.size())))
    throw std::runtime_error("cannot write " + path);
}

void put(std::string &out, uint32_t value) { // LEB128
  for (; value > 127; value >>= 7)
    out.push_back(char(value | 128));
  out.push_back(char(value));
}

uint32_t get(const std::string &in, size_t &pos) {
  uint32_t value = 0;
  for (int shift = 0; shift < 32; shift += 7) {
    if (pos >= in.size())
      break;
    const uint8_t byte = uint8_t(in[pos++]);
    value |= uint32_t(byte & 127) << shift;
    if (byte < 128)
      return value;
  }
  throw std::runtime_error("damaged file");
}

// Patches and groups by page and mark.
Patches read_patches(const std::string &path, std::map<std::pair<int, int>, int> &of, std::map<std::pair<int, int>, int> &group_of) {
  Patches out;
  std::ifstream in(path);
  if (!in)
    throw std::runtime_error("cannot read " + path);
  int page, mark;
  Patch p;
  for (std::string kind, ink; in >> kind >> page >> mark;) {
    if (kind == "group") {
      in >> group_of[{page, mark}];
      continue;
    }
    if (kind != "patch" || !(in >> p.add >> p.x >> p.y >> p.width >> p.height >> ink) || int64_t(ink.size()) != int64_t(p.width) * p.height)
      throw std::runtime_error("damaged patches");
    p.pixels.clear();
    for (char c : ink)
      p.pixels.push_back(c == '1');
    const auto [entry, fresh] = of.emplace(std::make_pair(page, mark), int(out.size()));
    if (fresh)
      out.emplace_back();
    out[entry->second].push_back(p);
  }
  return out;
}

bool fits(const Sheet &sheet) {
  return sheet.width > 0 && sheet.height > 0 && sheet.width <= 65535 && sheet.height <= 65535 && int64_t(sheet.width) * sheet.height <= int64_t(1) << 30;
}

// A page being drawn. Ink outside of it is dropped.
class Canvas {
public:
  Canvas(int width, int height) : width_(width), height_(height), stride_((width + 7) / 8), body_(size_t(stride_) * height, '\0') {}

  void draw(const std::vector<uint8_t> &pixels, int width, int height, int left, int bottom) {
    for (int y = 0; y < height; ++y) {
      const int64_t row = int64_t(height_) - 1 - bottom - y;
      if (row < 0 || row >= height_)
        continue;
      const uint8_t *ink = &pixels[size_t(y) * width];
      uint8_t *to = reinterpret_cast<uint8_t *>(&body_[size_t(row) * stride_]);
      // A damaged file can put a mark anywhere, also where an int ends.
      int64_t x = std::max<int64_t>(0, -int64_t(left));
      const int64_t end = std::min<int64_t>(width, int64_t(width_) - left);
      for (; x + 8 <= end; x += 8) { // eight pixels, each a byte of 0 or 1, make one byte
        uint64_t eight;
        std::memcpy(&eight, ink + x, 8);
        if (!eight)
          continue;
        const uint32_t bits = uint32_t(eight * 0x8040201008040201u >> 56) << 8 >> ((left + x) & 7);
        to[(left + x) >> 3] |= uint8_t(bits >> 8);
        if (bits & 255)
          to[((left + x) >> 3) + 1] |= uint8_t(bits);
      }
      for (; x < end; ++x)
        to[(left + x) >> 3] |= uint8_t(ink[x] << (7 - ((left + x) & 7)));
    }
  }

  void save(const std::string &path) const {
    spill(path, "P4\n" + std::to_string(width_) + " " + std::to_string(height_) + "\n" + body_);
  }

private:
  int width_, height_, stride_;
  std::string body_;
};

void draw(const Sheet &sheet, const std::vector<Picture> &pictures, const Patches &patches, const std::string &directory, size_t p) {
  Canvas canvas(sheet.width, sheet.height);
  for (const RuleMark &r : sheet.rules)
    canvas.draw(draw_rule(r.rule), r.rule.width(), r.rule.height(), r.left, r.bottom);
  const auto mark = [&](const Mark &m) {
    const Picture &letter = pictures[m.shape];
    if (m.patches < 0)
      return canvas.draw(letter.pixels, letter.width, letter.height, m.left, m.bottom);
    std::vector<uint8_t> ink = letter.pixels;
    for (const Patch &patch : patches[m.patches])
      if (patch.add)
        canvas.draw(patch.pixels, patch.width, patch.height, m.left + patch.x, m.bottom + patch.y);
      else
        for (int y = 0; y < patch.height; ++y)
          for (int x = 0; x < patch.width; ++x) {
            const int u = x + patch.x, v = y + patch.y;
            if (patch.pixels[size_t(y) * patch.width + x] && u >= 0 && v >= 0 && u < letter.width && v < letter.height)
              ink[size_t(v) * letter.width + u] = 0;
          }
    canvas.draw(ink, letter.width, letter.height, m.left, m.bottom);
  };
  for (const Line &l : sheet.lines)
    std::for_each(l.marks.begin(), l.marks.end(), mark);
  std::for_each(sheet.loose.begin(), sheet.loose.end(), mark);
  char name[32];
  std::snprintf(name, sizeof name, "/p%04zu.pbm", p + 1);
  canvas.save(directory + name);
}

// With <only_draw>, writes the pages that the file would decode to into the directory <target>.
void encode(const std::string &source, const std::string &target, int snap_x, int snap_y, const std::string &patch_file, bool only_draw) {
  const glyphs::Book in = glyphs::read(source);

  // Number the shapes, book-wide. Rules leave for a layer of their own.
  std::vector<glyphs::Shape> bitmaps;
  std::vector<std::vector<Mark>> pages;
  std::vector<Sheet> sheets;
  std::vector<int> number_of(in.shapes.size(), -1);
  size_t marks = 0;
  std::map<std::pair<int, int>, int> patched, group_of;
  Patches patches;
  if (!patch_file.empty())
    patches = read_patches(patch_file, patched, group_of);
  for (const glyphs::Page &page : in.pages) {
    pages.emplace_back();
    sheets.emplace_back();
    sheets.back().width = page.width;
    sheets.back().height = page.height;
    marks += page.marks.size();
    for (int i = 0; i < int(page.marks.size()); ++i) {
      const glyphs::Mark &mark = page.marks[i];
      int &shape = number_of[mark.shape];
      const auto found = patched.find({int(pages.size()) - 1, i});
      const int patch = found == patched.end() ? -1 : found->second;
      const auto member = group_of.find({int(pages.size()) - 1, i});
      const int group = member == group_of.end() ? -1 : member->second;
      if (shape < 0) {
        const glyphs::Shape &bitmap = in.shapes[mark.shape];
        RuleMark r;
        if (patch < 0 && group < 0 && is_rule(bitmap->pixels(), bitmap->width, bitmap->height, r.rule)) {
          r.left = mark.left;
          r.bottom = mark.bottom;
          sheets.back().rules.push_back(r);
          continue;
        }
        shape = int(bitmaps.size());
        bitmaps.push_back(bitmap);
      }
      pages.back().push_back({shape, mark.left, mark.bottom, patch, group});
    }
    std::sort(sheets.back().rules.begin(), sheets.back().rules.end(), [](const RuleMark &a, const RuleMark &b) {
      return std::make_tuple(a.rule.upright, a.rule.upright ? a.bottom / 40 : a.left / 40, a.left, a.bottom) <
             std::make_tuple(b.rule.upright, b.rule.upright ? b.bottom / 40 : b.left / 40, b.left, b.bottom);
    });
  }

  // Lines first, then shapes in the order in which the lines use them.
  std::vector<Shape> sizes(bitmaps.size());
  for (size_t i = 0; i < bitmaps.size(); ++i)
    sizes[i].width = bitmaps[i]->width, sizes[i].height = bitmaps[i]->height;
  Layout layout(sizes, pages);
  for (size_t p = 0; p < pages.size(); ++p)
    layout.arrange(std::move(pages[p]), sheets[p]);
  const std::vector<Metrics> measured = layout.measure(sheets);

  std::vector<Picture> pictures;
  glyphs::ParentFinder parents;
  std::vector<int> number(bitmaps.size(), -1);
  std::vector<Metrics> metrics;
  std::vector<int> used;
  const auto use = [&](Mark &m) {
    int &id = number[m.shape];
    if (id < 0) {
      const glyphs::Shape &bitmap = bitmaps[m.shape];
      id = int(pictures.size());
      pictures.push_back({bitmap->width, bitmap->height, -1, bitmap->pixels()});
      if (!only_draw)
        parents.add(id, bitmap);
      metrics.push_back(measured[m.shape]);
      used.push_back(0);
    }
    ++used[id];
    m.shape = id;
  };
  for (Sheet &sheet : sheets) {
    for (Line &l : sheet.lines)
      for (Mark &m : l.marks)
        use(m);
    for (Mark &m : sheet.loose)
      use(m);
  }
  const std::vector<Shape> shapes = describe(pictures);
  const bool snapped = snap_x || snap_y;
  if (only_draw) {
    Mixer idle = Mixer::idle();
    Model model(idle, shapes, pictures, patches, metrics, snapped, snap_x, snap_y);
    for (size_t p = 0; p < sheets.size(); ++p) {
      model.page(sheets[p]);
      draw(sheets[p], pictures, patches, target, p);
    }
    return;
  }
  Mixer mixer{ArithmeticCoder()};
  shn::PictureCoder coder(mixer, Model::SIZES, Model::PLAIN, Model::SIMILAR);
  coder.code(pictures);
  coder.cost.push_back(coder.spent());
  double kinds[3] = {}; // drawings, shapes used again, shapes used once
  for (size_t i = 0; i < pictures.size(); ++i)
    kinds[std::max(pictures[i].width, pictures[i].height) > DRAWING ? 0 : used[i] > 1 ? 1 : 2] += coder.cost[i + 1] - coder.cost[i];
  Model model(mixer, shapes, pictures, patches, metrics, snapped, snap_x, snap_y);
  size_t rules = 0, lines = 0, count = 0;
  for (const auto &list : patches)
    count += list.size();
  for (Sheet &sheet : sheets) {
    rules += sheet.rules.size();
    lines += sheet.lines.size();
    model.page(sheet);
  }
  const std::vector<uint8_t> data = mixer.finish();
  const size_t shape_bytes = size_t((mixer.bits(Model::SIZES) + mixer.bits(Model::PLAIN) + mixer.bits(Model::SIMILAR)) / 8);

  if (!std::all_of(sheets.begin(), sheets.end(), fits))
    throw std::runtime_error("a page is beyond the limits of the format: 65535 pixels a side, 2^30 in all");
  std::string out = MAGIC;
  put(out, snapped);
  put(out, uint32_t(sheets.size()));
  for (const Sheet &sheet : sheets) {
    put(out, uint32_t(sheet.width));
    put(out, uint32_t(sheet.height));
  }
  out.append(data.begin(), data.end());
  spill(target, out);

  int letters = 0;
  for (const Shape &s : shapes)
    letters = std::max(letters, s.letter + 1);
  std::printf("{\"bytes\": %zu, \"pages\": %zu, \"marks\": %zu, \"patches\": %zu, \"rules\": %zu, \"lines\": %zu, \"shapes\": %zu, \"letters\": %d, \"shape_bytes\": %zu, "
              "\"mark_bytes\": %zu, \"drawing_bits\": %.0f, \"repeated_bits\": %.0f, \"single_bits\": %.0f, \"mark_bits\": {",
              out.size(), sheets.size(), marks, count, rules, lines, shapes.size(), letters, shape_bytes, data.size() - shape_bytes, kinds[0], kinds[1], kinds[2]);
  static const char *const names[Model::KINDS] = {"gap",  "new",    "letter", "variant", "kern",  "space", "aligned",
                                                  "lift", "line_x", "line_y", "metrics", "rules", "loose", "counts", "patches", "patch_ink", "sizes", "plain", "similar"};
  for (int k = 0; k < Model::KINDS; ++k)
    std::printf("%s\"%s\": %.0f", k ? ", " : "", names[k], mixer.bits(k));
  std::printf("}}\n");
}

void write_alphabet(const std::vector<Sheet> &sheets, const std::vector<Picture> &pictures, const std::vector<Shape> &shapes, const std::string &path) {
  std::string marks, out = "SHNA";
  uint32_t count = 0;
  for (size_t p = 0; p < sheets.size(); ++p) {
    const auto add = [&](const Mark &m) {
      for (const int value : {int(p), m.shape, m.left, sheets[p].height - m.bottom - shapes[m.shape].height})
        put(marks, uint32_t(value));
      ++count;
    };
    for (const Line &l : sheets[p].lines)
      std::for_each(l.marks.begin(), l.marks.end(), add);
    std::for_each(sheets[p].loose.begin(), sheets[p].loose.end(), add);
  }
  put(out, uint32_t(shapes.size())), put(out, count);
  for (const Shape &s : shapes)
    put(out, uint32_t(s.width)), put(out, uint32_t(s.height)), put(out, uint32_t(s.letter));
  out += marks;
  for (const Picture &p : pictures)
    for (int y = p.height - 1; y >= 0; --y)
      out.append(reinterpret_cast<const char *>(p.pixels.data()) + size_t(y) * p.width, size_t(p.width));
  spill(path, out);
}

// The rest of a file, by the version it was written with.
template <class Mixer, class Coder, class PictureCoder, class Model>
std::vector<Picture> decode_pages(const std::string &file, size_t pos, bool snapped, std::vector<Sheet> &sheets, const std::string &directory) {
  Patches patches;
  const uint8_t *data = reinterpret_cast<const uint8_t *>(file.data());
  Mixer mixer{Coder(data + pos, data + file.size())};
  std::vector<Picture> pictures;
  PictureCoder(mixer, Model::SIZES, Model::PLAIN, Model::SIMILAR).code(pictures);
  const std::vector<Shape> shapes = describe(pictures);
  Model model(mixer, shapes, pictures, patches, {}, snapped);
  for (size_t p = 0; p < sheets.size(); ++p) {
    model.page(sheets[p]);
    draw(sheets[p], pictures, patches, directory, p);
  }
  return pictures;
}

void decode(const std::string &source, const std::string &directory, const std::string &alphabet) {
  const std::string file = slurp(source);
  const bool old = file.compare(0, 4, "SHN3") == 0;
  if (!old && file.compare(0, 4, MAGIC) != 0)
    throw std::runtime_error("not an shn file");
  size_t pos = 4;
  const bool snapped = get(file, pos) != 0;
  const uint32_t count = get(file, pos);
  if (count > file.size())
    throw std::runtime_error("damaged file"); // each page takes at least two bytes here
  std::vector<Sheet> sheets(count);
  for (Sheet &sheet : sheets) {
    sheet.width = int(get(file, pos));
    sheet.height = int(get(file, pos));
    if (!fits(sheet))
      throw std::runtime_error("damaged file");
  }
  const std::vector<Picture> pictures = old ? decode_pages<shn3::Mixer, shn3::ArithmeticCoder, shn3::PictureCoder, shn3::Model>(file, pos, snapped, sheets, directory)
                                            : decode_pages<Mixer, ArithmeticCoder, shn::PictureCoder, Model>(file, pos, snapped, sheets, directory);
  if (!alphabet.empty())
    write_alphabet(sheets, pictures, describe(pictures), alphabet);
}

} // namespace

#ifndef SHN_AS_PART // tools/read reads the marks without drawing them
int main(int argc, char **argv) {
  const std::string command = argc > 1 ? argv[1] : "";
  if (!((command == "encode" || command == "draw") && (argc == 4 || argc == 6 || argc == 7)) && !(command == "decode" && (argc == 4 || argc == 5))) {
    std::cerr << "usage: shn encode <marks> <out.shn> [<snap x> <snap y> [<patches>]]\n       shn draw <marks> <directory> [<snap x> <snap y> [<patches>]]\n       shn decode <in.shn> <directory> [<alphabet>]\n";
    return 2;
  }
  try {
    const auto option = [&](int i) { return i < argc ? std::stoi(argv[i]) : 0; };
    command != "decode" ? encode(argv[2], argv[3], option(4), option(5), argc == 7 ? argv[6] : "", command == "draw") : decode(argv[2], argv[3], argc == 5 ? argv[4] : "");
    return 0;
  } catch (const std::exception &error) {
    std::cerr << argv[2] << ": " << error.what() << '\n';
  }
  return 1;
}
#endif
