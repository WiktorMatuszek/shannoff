// Cuts a 1-bit page into marks: pieces of ink that hang together, also at corners.
// The lines of a table, which would make one piece of all of it, are marks of their own.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <immintrin.h>

namespace cut {

struct Piece {
  int left, top, width, height;
  std::vector<uint8_t> pixels; // row by row from the top
};

struct Canvas {
  int width, height;
  std::vector<uint8_t> at; // with a margin of one pixel
  Canvas(int w, int h) : width(w), height(h), at(size_t(w + 2) * (h + 2)) {}
  uint8_t *row(int y) { return at.data() + size_t(y + 1) * (width + 2) + 1; }
};

inline Canvas read_pbm(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  const std::string file((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  size_t at = 2;
  const auto number = [&] {
    while (at < file.size() && (std::isspace(uint8_t(file[at])) || file[at] == '#'))
      at = file[at] == '#' ? std::min(file.find('\n', at), file.size()) : at + 1;
    long out = 0;
    const size_t start = at;
    for (; at < file.size() && std::isdigit(uint8_t(file[at])) && out < 1000000; ++at)
      out = 10 * out + (file[at] - '0');
    if (at == start)
      throw std::runtime_error("cannot read " + path);
    return int(out);
  };
  if (file.compare(0, 2, "P4"))
    throw std::runtime_error(path + " is not a raw PBM file");
  const int width = number(), height = number();
  if (!width || !height)
    throw std::runtime_error(path + " has no pixels");
  const size_t stride = (size_t(width) + 7) / 8;
  if (++at + stride * height > file.size())
    throw std::runtime_error(path + " is too short");
  Canvas page(width, height);
  for (int y = 0; y < height; ++y) {
    const uint8_t *from = reinterpret_cast<const uint8_t *>(file.data()) + at + stride * y;
    uint8_t *to = page.row(y);
    for (int x = 0; x < width; x += 8)
      if (const int byte = from[x >> 3]) {
        const uint64_t eight = __builtin_bswap64(_pdep_u64(byte, 0x0101010101010101)); // the first pixel is the highest bit
        std::memcpy(to + x, &eight, std::min(8, width - x));
      }
  }
  return page;
}

// The pieces of ink on a page, from the top and then from the left by where they begin.
inline std::vector<Piece> connected(Canvas &page) {
  struct Run {
    int y, begin, end, piece; // the piece is the number of an earlier run of it, or its own
  };
  std::vector<Run> runs;
  const auto root = [&](int i) {
    while (runs[i].piece != i)
      i = runs[i].piece = runs[runs[i].piece].piece;
    return i;
  };
  size_t above = 0, above_end = 0;
  for (int y = 0; y < page.height; ++y) {
    const uint8_t *row = page.row(y), *end = row + page.width;
    const size_t first = runs.size();
    size_t k = above;
    for (const uint8_t *x = row; (x = static_cast<const uint8_t *>(std::memchr(x, 1, end - x)));) {
      const uint8_t *stop = static_cast<const uint8_t *>(std::memchr(x, 0, end - x + 1)); // the margin is blank
      const int number = int(runs.size());
      runs.push_back({y, int(x - row), int(stop - row), number});
      // Every run above that it touches, also at a corner. The last one may reach the next run too.
      while (k < above_end && runs[k].end < runs[number].begin)
        ++k;
      for (size_t i = k; i < above_end && runs[i].begin <= runs[number].end; ++i) {
        const int a = root(int(i)), b = root(number);
        runs[std::max(a, b)].piece = std::min(a, b);
      }
      x = stop;
    }
    above = first, above_end = runs.size();
  }
  std::vector<Piece> out;
  std::vector<int> number(runs.size());
  for (size_t i = 0; i < runs.size(); ++i) {
    const Run &r = runs[i];
    const int top = root(int(i));
    if (top == int(i))
      number[i] = int(out.size()), out.push_back({r.begin, r.y, r.end, r.y, {}}); // right and bottom, until all is seen
    Piece &p = out[number[top]];
    p.left = std::min(p.left, r.begin), p.width = std::max(p.width, r.end), p.height = r.y + 1;
  }
  for (Piece &p : out) {
    p.width -= p.left, p.height -= p.top;
    p.pixels.resize(size_t(p.width) * p.height);
  }
  for (size_t i = 0; i < runs.size(); ++i) {
    const Run &r = runs[i];
    Piece &p = out[number[root(int(i))]];
    std::memset(p.pixels.data() + size_t(r.y - p.top) * p.width + r.begin - p.left, 1, r.end - r.begin);
  }
  return out;
}

// Tables hang together by their lines. Takes such a piece apart: long strokes across, long strokes
// down, and what touches them.
inline std::vector<Piece> taken_apart(const Piece &whole, int length) {
  const int w = whole.width, h = whole.height;
  Canvas across(w, h), down(w, h), rest(w, h);
  const uint8_t *ink = whole.pixels.data();
  for (int y = 0; y < h; ++y)
    for (int x = 0, end; x < w; x = end + 1) {
      for (end = x; end < w && ink[size_t(y) * w + end]; ++end)
        ;
      std::memset((end - x >= length ? across : rest).row(y) + x, 1, end - x);
    }
  for (int x = 0; x < w; ++x)
    for (int y = 0, end; y < h; y = end + 1) {
      for (end = y; end < h && ink[size_t(end) * w + x]; ++end)
        ;
      if (end - y >= length)
        for (int k = y; k < end; ++k)
          if (rest.row(k)[x])
            rest.row(k)[x] = 0, down.row(k)[x] = 1;
    }
  std::vector<Piece> out;
  for (Canvas *layer : {&across, &down, &rest})
    for (Piece &p : connected(*layer)) {
      p.left += whole.left, p.top += whole.top;
      out.push_back(std::move(p));
    }
  return out;
}

// Line by line, as one reads: what comes later chooses among equals by what came before. From the left, a
// piece goes to the line whose last one it shares most rows with, at least half of the lower one's.
inline std::vector<Piece> in_lines(std::vector<Piece> pieces, int ppi) {
  struct Line {
    int top, bottom, first; // rows of its last piece, and the first row of all
  };
  std::vector<Line> lines;
  std::set<std::pair<int, int>> open; // the top of the last piece and the number of each line that goes on
  std::vector<int> order(pieces.size()), line_of(pieces.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return pieces[a].left < pieces[b].left; });
  for (const int i : order) {
    const Piece &p = pieces[i];
    const int bottom = p.top + p.height;
    int best = -1, most = 0;
    const bool tall = p.height > ppi / 2; // a drawing or a rule, a line of its own
    if (!tall)
      for (auto at = open.lower_bound({p.top - ppi / 2, 0}); at != open.end() && at->first < bottom; ++at) {
        const int k = at->second, both = std::min(bottom, lines[k].bottom) - std::max(p.top, lines[k].top);
        if ((both > most || (both == most && k < best)) && 2 * both >= std::min(p.height, lines[k].bottom - lines[k].top))
          best = k, most = both;
      }
    if (best < 0)
      best = int(lines.size()), lines.push_back({p.top, bottom, p.top});
    Line &line = lines[best];
    if (!tall) {
      open.erase({line.top, best});
      open.insert({p.top, best});
      line.top = p.top, line.bottom = bottom;
    }
    line.first = std::min(line.first, p.top), line_of[i] = best;
  }
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return std::pair(lines[line_of[a]].first, line_of[a]) < std::pair(lines[line_of[b]].first, line_of[b]); });
  std::vector<Piece> out;
  for (const int i : order)
    out.push_back(std::move(pieces[i]));
  return out;
}

inline std::vector<Piece> pieces_of(Canvas page, int ppi) {
  std::vector<Piece> out;
  for (Piece &p : connected(page)) {
    const size_t ink = std::count(p.pixels.begin(), p.pixels.end(), 1);
    if (std::max(p.width, p.height) <= ppi || ink > p.pixels.size() / 10) { // more ink than that is a drawing
      out.push_back(std::move(p));
      continue;
    }
    std::vector<Piece> parts = taken_apart(p, std::max(ppi / 10, 1));
    std::move(parts.begin(), parts.end(), std::back_inserter(out));
  }
  return in_lines(std::move(out), ppi);
}

// A book as a list: "pages", the resolution, and one PBM file per line.
struct Book {
  int ppi = 0;
  std::vector<std::string> pages;
};

inline bool is_book(const std::string &file) { return file.compare(0, 6, "pages ") == 0; }

inline Book book_from(const std::string &file) {
  Book book;
  size_t at = file.find('\n');
  book.ppi = std::atoi(file.c_str() + 6);
  if (at == std::string::npos || book.ppi < 1 || book.ppi > 10000)
    throw std::runtime_error("bad list of pages");
  for (size_t end; ++at < file.size(); at = end) {
    end = std::min(file.find('\n', at), file.size());
    book.pages.push_back(file.substr(at, end - at));
  }
  return book;
}

} // namespace cut
