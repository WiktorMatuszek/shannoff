// digitguard <pages> <marks> <patches in> <patches out> <decoded> <maxshift> <scans>
//
// Exact ink for small marks that sit in the wrong place, for example a piece of a broken digit
// that is set one pixel off. It does not know what a digit is and changes no identity: a mark
// that the scan would rather have a pixel away gets patches with the exact ink of the page.
//
// <pages> is the list of 1-bit pages that jb2merge has read, <marks> and <patches in> are
// what it wrote, <decoded> has the pages that `shn draw` made of them, and <scans>
// lists the gray pages, files as in scan.h. <patches out> is a copy with other patches for the marks that are guarded.
// Pages are done on JB2_THREADS threads, the result does not depend on it.

#include "cut.h"
#include "glyphs.h"
#include "parallel.h"
#include "scan.h"

#include <malloc.h>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <set>
#include <sstream>
#include <tuple>
#include <unordered_map>

namespace {

constexpr double THRESHOLD = 0.02; // darkness, of 1, that another place must gain
constexpr int SHORT = 12, LONG = 34, NARROW = 4, INK = 10; // sizes of digits and their pieces, px
// What patches cost in the coder, about: few large ones are cheaper than many tight ones.
constexpr double OVERHEAD = 256, PIXEL = 0.25;
constexpr int MOST_PATCHES = 10;

struct Box { // right and top, or bottom, are outside
  int x0, y0, x1, y1;
  auto key() const { return std::tie(x0, y0, x1, y1); }
  bool operator<(const Box &o) const { return key() < o.key(); }
  bool operator==(const Box &o) const { return key() == o.key(); }
  int width() const { return x1 - x0; }
  int height() const { return y1 - y0; }
  int64_t area() const { return int64_t(width()) * height(); }
};

int64_t common(const Box &a, const Box &b) {
  return int64_t(std::max(0, std::min(a.x1, b.x1) - std::max(a.x0, b.x0))) * std::max(0, std::min(a.y1, b.y1) - std::max(a.y0, b.y0));
}

struct Bits { // rows bottom up
  int width = 0, height = 0;
  std::vector<uint8_t> at;
  Bits() = default;
  Bits(int w, int h) : width(w), height(h), at(size_t(w) * h) {}
  uint8_t &operator()(int x, int y) { return at[size_t(y) * width + x]; }
  uint8_t operator()(int x, int y) const { return at[size_t(y) * width + x]; }
  int ink() const { return int(std::count(at.begin(), at.end(), 1)); }
};

struct Shape {
  Bits bits; // empty when it is too large to matter
  int width = 0, height = 0, ink = 0, uses = 0;
  bool digit_sized() const { return width >= NARROW && width <= LONG && height >= SHORT && height <= LONG && ink >= INK; }
};

struct Mark {
  int shape, left, bottom;
};

struct Sheet {
  int width, height;
  std::vector<Mark> marks;
};

struct Book {
  std::vector<Shape> shapes;
  std::vector<Sheet> pages;
  Box box(const Mark &m) const { return {m.left, m.bottom, m.left + shapes[m.shape].width, m.bottom + shapes[m.shape].height}; }
};

std::string slurp(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("cannot read " + path);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

Book marks_of(const std::string &path) {
  const glyphs::Book in = glyphs::read(path);
  Book out;
  std::vector<int> number_of(in.shapes.size(), -1);
  for (const glyphs::Page &page : in.pages) {
    Sheet sheet{page.width, page.height, {}};
    for (const glyphs::Mark &m : page.marks) {
      int &number = number_of[m.shape];
      if (number < 0) {
        const glyphs::Bitmap &bitmap = *in.shapes[m.shape];
        Shape s;
        s.width = bitmap.width, s.height = bitmap.height;
        if (int64_t(s.width) * s.height <= LONG * LONG) { // guarded marks, and smaller ones next to them
          s.bits.width = s.width, s.bits.height = s.height, s.bits.at = bitmap.pixels();
          s.ink = bitmap.ink;
        }
        number = int(out.shapes.size());
        out.shapes.push_back(std::move(s));
      }
      ++out.shapes[number].uses;
      sheet.marks.push_back({number, m.left, m.bottom});
    }
    out.pages.push_back(std::move(sheet));
  }
  return out;
}

// ---- which marks ----

// By how much another place, one pixel away, is darker under the ink of a shape and lighter
// around it than its own. 0 if that is where the mark leaves the page.
double gain(const scan::Gray &gray, const Shape &shape, const Mark &m) {
  const int paper = shape.width * shape.height - shape.ink;
  if (!shape.ink || !paper)
    return 0;
  double own = -1, best = -1;
  for (int dy = -1; dy <= 1; ++dy)
    for (int dx = -1; dx <= 1; ++dx) {
      const int left = m.left + dx, top = gray.height - m.bottom - dy - shape.height;
      double response = -1;
      if (left >= 0 && top >= 0 && left + shape.width <= gray.width && top + shape.height <= gray.height) {
        int64_t all = 0, ink = 0;
        for (int y = 0; y < shape.height; ++y) {
          const uint8_t *row = gray.row(top + y) + left, *bits = &shape.bits.at[size_t(shape.height - 1 - y) * shape.width];
          int a = 0, b = 0;
          for (int x = 0; x < shape.width; ++x)
            a += row[x], b += row[x] * bits[x];
          all += a, ink += b;
        }
        response = (double(all - ink) / paper - double(ink) / shape.ink) / 255;
      }
      best = std::max(best, response);
      if (!dx && !dy)
        own = response;
    }
  return own >= 0 ? best - own : 0;
}

using Groups = std::map<std::pair<int, int>, std::vector<int>>; // marks that move together, by page and number

// A small piece that touches a guarded mark and moves with it needs its exact ink too. Never a
// larger one: that could be a whole drawing.
bool small_and_touching(const Box &leader, const Box &other) {
  if (double(std::max<int64_t>(1, other.area())) > 0.5 * double(std::max<int64_t>(1, leader.area())))
    return false;
  if (!common({leader.x0 - 2, leader.y0 - 2, leader.x1 + 2, leader.y1 + 2}, other))
    return false;
  return std::max(0, std::min(other.y1, leader.y1) - std::max(other.y0, leader.y0)) >= std::max(2, other.height() / 2);
}

// ---- what they should look like ----

// Where a mark went in the decoded page: the place with the most ink in common, and of equal
// ones the nearest.
std::pair<int, int> shift_of(cut::Canvas &page, const Shape &shape, const Mark &m, int most) {
  std::tuple<double, int, int, int> best(-1.0, 0, 0, 0);
  for (int dy = -most; dy <= most; ++dy)
    for (int dx = -most; dx <= most; ++dx) {
      const int left = m.left + dx, top = page.height - m.bottom - dy - shape.height;
      if (left < 0 || top < 0 || left + shape.width > page.width || top + shape.height > page.height)
        continue;
      int both = 0, there = 0;
      for (int y = 0; y < shape.height; ++y) {
        const uint8_t *row = page.row(top + y) + left, *bits = &shape.bits.at[size_t(shape.height - 1 - y) * shape.width];
        for (int x = 0; x < shape.width; ++x)
          both += row[x] & bits[x], there += row[x];
      }
      best = std::max(best, std::tuple(2.0 * both / std::max(shape.ink + there, 1), -std::abs(dx) - std::abs(dy), -dy, -dx));
    }
  return {-std::get<3>(best), -std::get<2>(best)};
}

struct Exact { // the marks of the page itself
  std::vector<cut::Piece> pieces;
  int height;
  Box box(int i) const {
    const cut::Piece &p = pieces[i];
    const int bottom = height - p.top - p.height;
    return {p.left, bottom, p.left + p.width, bottom + p.height};
  }
  bool ink(int i, int x, int y) const { // from the lower left corner
    const cut::Piece &p = pieces[i];
    return p.pixels[size_t(p.height - 1 - y) * p.width + x];
  }
};

// Marks of the page that a merged mark stands for. Digits that touch can be one mark of the
// page, whose ink must not go into a small one, so they have to lie within its box.
std::vector<int> matches(const Exact &exact, const Shape &shape, const Box &own) {
  constexpr int MARGIN = 2;
  const Box wide{own.x0 - MARGIN, own.y0 - MARGIN, own.x1 + MARGIN, own.y1 + MARGIN};
  const int64_t size = std::max<int64_t>(1, own.area());
  const double middle_x = (own.x0 + own.x1 - 1) / 2.0, middle_y = (own.y0 + own.y1 - 1) / 2.0;
  std::vector<std::tuple<double, int, int>> found; // worst first when negated
  for (int i = 0; i < int(exact.pieces.size()); ++i) {
    const Box box = exact.box(i);
    const int64_t shared = common(wide, box);
    if (!shared)
      continue;
    const int64_t area = std::max<int64_t>(1, box.area());
    const double contained = double(shared) / double(area);
    int ink = 0, both = 0;
    for (const uint8_t p : exact.pieces[i].pixels)
      ink += p != 0;
    for (int y = std::max(box.y0, own.y0); y < std::min(box.y1, own.y1); ++y)
      for (int x = std::max(box.x0, own.x0); x < std::min(box.x1, own.x1); ++x)
        both += exact.ink(i, x - box.x0, y - box.y0) && shape.bits(x - own.x0, y - own.y0);
    const bool tiny = area <= std::max<int64_t>(16, size / 4) || ink <= 8;
    if (tiny && contained >= 0.8) { // dots and serifs need not touch the shape
      found.emplace_back(-0.05, -both, i);
      continue;
    }
    if (!both)
      continue;
    const double covered = double(both) / std::max(1, ink);
    const bool around = tiny && box.x0 - MARGIN <= middle_x && middle_x < box.x1 + MARGIN && box.y0 - MARGIN <= middle_y && middle_y < box.y1 + MARGIN;
    if ((contained >= 0.72 || around) && covered >= 0.2)
      found.emplace_back(-std::min(covered, double(both) / std::max(1, shape.ink)), -both, i);
  }
  std::sort(found.begin(), found.end());
  std::vector<int> out;
  for (const auto &f : found)
    out.push_back(std::get<2>(f));
  return out;
}

// ---- patches ----

double cost(const Box &b) { return OVERHEAD + PIXEL * b.width() * b.height(); }

struct Cut {
  double saving;
  Box before, behind;
};

// The cut of a box after which two boxes around the ink cost least. Of equal ones the first.
std::optional<Cut> best_cut(const Bits &mask, const Box &box, bool rows) {
  const int length = rows ? box.height() : box.width(), across = rows ? box.width() : box.height();
  struct Span {
    int first, last, low, high; // along the cuts and across, relative to the box
    void add(const Span &o) { first = std::min(first, o.first), last = std::max(last, o.last), low = std::min(low, o.low), high = std::max(high, o.high); }
  };
  std::vector<Span> line(length, {length, 0, across, 0});
  for (int i = 0; i < length; ++i)
    for (int k = 0; k < across; ++k)
      if (rows ? mask(box.x0 + k, box.y0 + i) : mask(box.x0 + i, box.y0 + k))
        line[i].add({i, i + 1, k, k + 1});
  std::vector<Span> behind = line;
  for (int i = length - 2; i >= 0; --i)
    behind[i].add(behind[i + 1]);
  const auto as_box = [&](const Span &s) {
    return rows ? Box{box.x0 + s.low, box.y0 + s.first, box.x0 + s.high, box.y0 + s.last} : Box{box.x0 + s.first, box.y0 + s.low, box.x0 + s.last, box.y0 + s.high};
  };
  std::optional<Cut> best;
  Span before = line[0];
  for (int i = 1; i < length; ++i) {
    if (before.last && behind[i].last) {
      const Box a = as_box(before), b = as_box(behind[i]);
      const double saving = cost(box) - cost(a) - cost(b);
      if (!best || saving > best->saving)
        best = Cut{saving, a, b};
    }
    before.add(line[i]);
  }
  return best;
}

// Rectangles over all the ink of a mask.
std::vector<Box> rectangles(const Bits &mask) {
  Box all{mask.width, mask.height, 0, 0};
  for (int y = 0; y < mask.height; ++y)
    for (int x = 0; x < mask.width; ++x)
      if (mask(x, y))
        all = {std::min(all.x0, x), std::min(all.y0, y), std::max(all.x1, x + 1), std::max(all.y1, y + 1)};
  if (!all.x1)
    return {};
  const auto split = [&](const Box &box) -> std::optional<Cut> {
    if (PIXEL * double(box.area()) - OVERHEAD <= 1)
      return {}; // even two empty boxes would cost as much
    const auto columns = best_cut(mask, box, false), rows = best_cut(mask, box, true);
    return rows && (!columns || rows->saving > columns->saving) ? rows : columns;
  };
  std::vector<Box> out{all};
  std::vector<std::optional<Cut>> cuts{split(all)};
  while (int(out.size()) < MOST_PATCHES) {
    size_t best = 0;
    const auto saving = [&](size_t i) { return cuts[i] ? cuts[i]->saving : 0.0; };
    for (size_t i = 1; i < cuts.size(); ++i)
      if (saving(i) > saving(best))
        best = i;
    if (saving(best) <= 1)
      break;
    const Cut cut = *cuts[best];
    out[best] = cut.before, cuts[best] = split(cut.before);
    out.insert(out.begin() + best + 1, cut.behind), cuts.insert(cuts.begin() + best + 1, split(cut.behind));
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

// Lines for the patch file that give a mark its exact ink, or none if it has it.
std::string patches(const Exact &exact, const Shape &shape, const Mark &m, const std::vector<int> &found, std::pair<int, int> shift, const std::string &name) {
  const int left = m.left + shift.first, bottom = m.bottom + shift.second;
  Box frame{0, 0, shape.width, shape.height}; // from where the mark is in the end
  for (const int i : found) {
    const Box b = exact.box(i);
    frame = {std::min(frame.x0, b.x0 - left), std::min(frame.y0, b.y0 - bottom), std::max(frame.x1, b.x1 - left), std::max(frame.y1, b.y1 - bottom)};
  }
  Bits current(frame.width(), frame.height()), wanted = current;
  for (int y = 0; y < shape.height; ++y)
    for (int x = 0; x < shape.width; ++x)
      current(x - frame.x0, y - frame.y0) = shape.bits(x, y);
  for (const int i : found) {
    const Box b = exact.box(i);
    for (int y = 0; y < b.height(); ++y)
      for (int x = 0; x < b.width(); ++x)
        wanted(b.x0 - left - frame.x0 + x, b.y0 - bottom - frame.y0 + y) |= exact.ink(i, x, y);
  }
  // Where the mark touches its neighbour the page has one piece for both, which does not match, and
  // a speck next to it may be all that does. Ink that is in such a piece must not go.
  int others = 0;
  for (int i = 0; i < int(exact.pieces.size()); ++i) {
    const Box b = exact.box(i);
    if (std::find(found.begin(), found.end(), i) != found.end())
      continue;
    for (int y = std::max(b.y0, bottom); y < std::min(b.y1, bottom + shape.height); ++y)
      for (int x = std::max(b.x0, left); x < std::min(b.x1, left + shape.width); ++x)
        others += exact.ink(i, x - b.x0, y - b.y0) && shape.bits(x - left, y - bottom) && !wanted(x - left - frame.x0, y - bottom - frame.y0);
  }
  if (others * 4 > current.ink())
    return {};
  std::ostringstream out;
  for (const int add : {1, 0}) {
    Bits change = current;
    for (size_t i = 0; i < change.at.size(); ++i)
      change.at[i] = add ? wanted.at[i] & ~current.at[i] : current.at[i] & ~wanted.at[i];
    for (const Box &b : rectangles(change)) {
      out << "patch " << name << ' ' << add << ' ' << b.x0 + frame.x0 << ' ' << b.y0 + frame.y0 << ' ' << b.width() << ' ' << b.height() << ' ';
      for (int y = b.y0; y < b.y1; ++y)
        for (int x = b.x0; x < b.x1; ++x)
          out << char('0' + change(x, y));
      out << '\n';
    }
  }
  return out.str();
}

// ---- a book ----

struct Guarded {
  std::string first, then; // lines for the marks found, and for the pieces that touch them
  std::set<int> marks;
  int found = 0;
};

Guarded guard(const Book &book, size_t number, const std::string &source, const std::string &scan_file, const std::string &decoded, int ppi, int most, const Groups &groups) {
  Guarded out;
  const Sheet &page = book.pages[number];
  const auto small = [&](const Mark &m) { return book.shapes[m.shape].digit_sized() && book.shapes[m.shape].uses > 1; };
  if (std::none_of(page.marks.begin(), page.marks.end(), small))
    return out;
  std::vector<int> found;
  {
    const scan::Gray gray = scan::read(scan_file);
    for (int i = 0; i < int(page.marks.size()); ++i)
      if (small(page.marks[i]) && gain(gray, book.shapes[page.marks[i].shape], page.marks[i]) >= THRESHOLD)
        found.push_back(i);
  }
  if (found.empty())
    return out;
  const size_t own = found.size();
  std::map<int, const std::vector<int> *> group_of;
  for (auto g = groups.lower_bound({int(number), std::numeric_limits<int>::min()}); g != groups.end() && g->first.first == int(number); ++g)
    for (const int i : g->second)
      group_of[i] = &g->second;
  std::set<int> known(found.begin(), found.end());
  for (size_t k = 0; k < own; ++k)
    if (const auto group = group_of.find(found[k]); group != group_of.end())
      for (const int i : *group->second)
        if (i >= 0 && i < int(page.marks.size()) && small_and_touching(book.box(page.marks[found[k]]), book.box(page.marks[i])) && known.insert(i).second)
          found.push_back(i);
  out.found = int(found.size());

  cut::Canvas drawn = cut::read_pbm(decoded);
  cut::Canvas canvas = cut::read_pbm(source);
  Exact exact{{}, canvas.height};
  exact.pieces = cut::pieces_of(std::move(canvas), ppi);
  for (size_t k = 0; k < found.size(); ++k) {
    const Mark &m = page.marks[found[k]];
    const Shape &shape = book.shapes[m.shape];
    // Where a mark at the edge went cannot be told for sure.
    if (m.left < most || m.bottom < most || m.left + shape.width + most > page.width || m.bottom + shape.height + most > page.height)
      continue;
    const std::vector<int> same = matches(exact, shape, book.box(m));
    if (same.empty())
      continue;
    const std::string lines = patches(exact, shape, m, same, shift_of(drawn, shape, m, most), std::to_string(number) + ' ' + std::to_string(found[k]));
    if (!lines.empty())
      out.marks.insert(found[k]), (k < own ? out.first : out.then) += lines;
  }
  return out;
}

void run(char **argv) {
  const cut::Book pages = cut::book_from(slurp(argv[1]));
  const Book book = marks_of(argv[2]);
  const int most = std::stoi(argv[6]);
  std::vector<std::string> scans;
  std::istringstream list(slurp(argv[7]));
  for (std::string line; std::getline(list, line);)
    scans.push_back(line);
  if (book.pages.size() != pages.pages.size() || scans.size() != pages.pages.size())
    throw std::runtime_error("the numbers of pages differ");
  std::vector<std::string> lines;
  Groups groups;
  std::ifstream in(argv[3]); // there is none when nothing was patched
  for (std::string line, word; std::getline(in, line);) {
    std::istringstream words(line);
    int page, mark, group;
    if (words >> word && word == "group" && words >> page >> mark >> group)
      groups[{page, group}].push_back(mark);
    lines.push_back(std::move(line));
  }
  std::vector<Guarded> done(book.pages.size());
  parallel(done.size(), [&](size_t i) {
    char name[32];
    std::snprintf(name, sizeof name, "/p%04zu.pbm", i + 1); // as shn writes them
    done[i] = guard(book, i, pages.pages[i], scans[i], argv[5] + std::string(name), pages.ppi, most, groups);
  });
  std::ofstream out(argv[4]);
  for (const std::string &line : lines) {
    std::istringstream words(line);
    std::string word;
    int page, mark;
    if (words >> word && word == "patch" && words >> page >> mark && page >= 0 && page < int(done.size()) && done[page].marks.count(mark))
      continue;
    out << line << '\n';
  }
  size_t found = 0, guarded = 0;
  for (const Guarded &g : done)
    out << g.first, found += g.found, guarded += g.marks.size();
  for (const Guarded &g : done)
    out << g.then;
  if (!out.flush())
    throw std::runtime_error(std::string("cannot write ") + argv[4]);
  std::cout << "{\"triggers\": " << found << ", \"protected\": " << guarded << "}\n";
}

} // namespace

int main(int argc, char **argv) {
  mallopt(M_MMAP_THRESHOLD, 32 << 20), mallopt(M_TRIM_THRESHOLD, 1 << 30); // pages come one after the other: keep their memory
  if (argc != 8) {
    std::cerr << "usage: digitguard <pages> <marks> <patches in> <patches out> <decoded> <maxshift> <scans>\n";
    return 2;
  }
  try {
    run(argv);
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "digitguard: " << error.what() << "\n";
    return 1;
  }
}
