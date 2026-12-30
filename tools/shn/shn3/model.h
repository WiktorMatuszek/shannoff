// Frozen: this reads files that begin with SHN3, as written until 27 December 2026. Only ../shn.cpp changes.
// Included by it, for the marks, sheets and shapes that both share.
#pragma once

#include "mixer.h"
#include "picture.h"

namespace shn3 {
namespace {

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
  // of patches and of rules.
  static constexpr int64_t MOST_ITEMS = 1 << 24, MOST_PIXELS = int64_t(1) << 30;
  static constexpr int64_t MOST_MARKS = 1 << 25; // in lines of text
  static constexpr int64_t MOST_STEPS = int64_t(1) << 38; // through the line above
  int64_t marks_ = 0, steps_ = 0;
  int64_t items_ = 0, pixels_ = 0;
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
    const int place = line_left_ + left, drift = slope_ * (place - line_left_) * SLOPE_STEP / 1024;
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
    if (!mixer_.flag(GAP, gap != KERNED, {hash({since_break_}), hash({h[0], ahead}), hash({h[0], h[1], 1}), hash({ahead, gap_history_, 2}), hash({int(word_), since_break_, 3}), hash({h[0], h[1], h[2], 4}), hash({int(word_), h[5], h[6], 5})}))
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
    const int exact = base_ + slope_ * (m.left - line_left_) * SLOPE_STEP / 1024 + metrics.lift * LIFT_STEP + UNIT / 2;
    const int usual = floor_div(exact, UNIT), part = (exact - usual * UNIT) / (UNIT / 8), b = m.shape;
    const int off = mixer_.number(LIFT, snap(m.bottom - usual, limit_y_), {hash({1}), hash({part, 1}), hash({lift_error_, part, 2}), hash({s.letter, 3}), hash({b, part, 4}), hash({lift_error_, lift_error2_, part, 5}), hash({b, lift_error_, 6})});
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
    if (!any)
      return;
    if (!mixer_.encoding()) {
      m.patches = int(patches_.size());
      patches_.emplace_back();
    }
    std::vector<Patch> &list = patches_[m.patches];
    for (size_t i = 0;; ++i) {
      if (i == list.size())
        list.emplace_back(); // decoding
      Patch &p = list[i];
      const int add = p.add = mixer_.flag(PATCH, p.add, {hash({10}), hash({m.shape, 11}), hash({patched_ & 7, 12})});
      p.width = 1 + mixer_.number(PATCH, p.width - 1, {hash({13}), hash({add, 14})});
      p.height = 1 + mixer_.number(PATCH, p.height - 1, {hash({15}), hash({add, 16}), hash({p.width, 17})});
      // Most patches lie at the sides of the letter.
      p.x = mixer_.number(PATCH, p.x + p.width - s.width, {hash({18}), hash({add, 19}), hash({m.shape, 20})}) + s.width - p.width;
      p.y = mixer_.number(PATCH, p.y, {hash({21}), hash({add, 22}), hash({m.shape, 23}), hash({p.x + p.width > s.width / 2, add, 24})});
      if (p.width < 1 || p.height < 1 || p.width > 4096 || p.height > 4096)
        throw std::runtime_error("damaged file");
      spend(items_, 1, MOST_ITEMS);
      spend(pixels_, int64_t(p.width) * p.height, MOST_PIXELS);
      p.pixels.resize(size_t(p.width) * p.height);
      const std::vector<uint8_t> &letter = pictures_[m.shape].pixels;
      const auto under = [&](int x, int y) { return x >= 0 && y >= 0 && x < s.width && y < s.height && letter[size_t(y) * s.width + x]; };
      for (int y = 0; y < p.height; ++y)
        for (int x = 0; x < p.width; ++x) {
          const auto at = [&](int dx, int dy) {
            const int u = x + dx, v = y + dy;
            return u < 0 || v < 0 || u >= p.width || v >= p.height ? 0 : int(p.pixels[size_t(v) * p.width + u]);
          };
          const int u = x + p.x, v = y + p.y;
          const int below = under(u, v), near = below | under(u - 1, v) << 1 | under(u + 1, v) << 2 | under(u, v - 1) << 3 | under(u, v + 1) << 4;
          const int seen = at(-1, 0) | at(0, -1) << 1 | at(1, -1) << 2 | at(-1, -1) << 3, more = seen | at(-2, 0) << 4 | at(0, -2) << 5;
          const int edge = (x == 0) | (y == 0) << 1 | (x == p.width - 1) << 2 | (y == p.height - 1) << 3;
          uint8_t &on = p.pixels[size_t(y) * p.width + x];
          on = uint8_t(mixer_.flag(INK, on, {hash({add, below, 1}), hash({add, below, seen, 2}), hash({add, near, 3}), hash({add, near, seen, 4}), hash({add, below, more, edge, 5}), hash({add, near, edge, 6})}));
        }
      if (!mixer_.flag(PATCH, i + 1 < list.size(), {hash({25}), hash({int(i), 26})}))
        break;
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
    const int letter = mixer_.symbol(LETTER, wanted, letter_bits_,
                                     {hash({gap}), hash({near, 1}), hash({h[0], 2}), hash({h[0], near, 3}),
                                      hash({h[0], h[1], 4}), hash({h[0], h[1], h[2], 5}), hash({int(word_), 6}),
                                      hash({h[0], h[1], h[2], h[3], 7}), hash({h[0], h[1], h[2], h[3], h[4], h[5], 8})});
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

  int patched_ = 0; // which of the latest marks had patches
  RuleMark last_rule_, other_rule_;
  int rule_same_ = 0, previous_length_ = 0;
  Mark loose_;
};

} // namespace
} // namespace shn3
