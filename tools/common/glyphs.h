// Shapes and the marks that use them: the file between jb2merge, shn, digitguard and
// jb2dump. Also finds shapes to refine from.
//
// The file holds 32-bit numbers, lowest byte first: "JB2D", how many pages, shapes and
// marks, then for each page width and height, for each shape width, height and ink, for
// each mark page, index on the page, shape, left and bottom. The bitmaps follow, each
// from a new byte on: rows bottom up without a gap, the first pixel in the highest bit.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <immintrin.h>

namespace glyphs {

// Sets a bit for each byte of a row that is 1, the first at bit <at>, lowest bit first.
inline void pack(const uint8_t *row, int width, uint64_t *to, int at) {
  int x = 0;
#ifdef __AVX2__
  for (; x + 32 <= width; x += 32) {
    const uint64_t bits = uint32_t(_mm256_movemask_epi8(_mm256_slli_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(row + x)), 7)));
    const int word = (x + at) >> 6, shift = (x + at) & 63;
    to[word] |= bits << shift;
    if (shift > 32)
      to[word + 1] |= bits >> (64 - shift);
  }
#endif
  for (; x < width; ++x)
    to[(x + at) >> 6] |= uint64_t(row[x]) << ((x + at) & 63);
}

// One byte for each pixel, rows bottom up.
class Bitmap {
public:
  Bitmap(const std::vector<uint8_t> &pixels, int w, int h) : width(w), height(h), at_(pixels) {
    for (uint8_t &p : at_)
      p = p != 0, ink += p;
  }
  const uint8_t *row(int y) const { return at_.data() + size_t(y) * width; }
  const std::vector<uint8_t> &pixels() const { return at_; }

  const int width, height;
  int ink = 0;

private:
  std::vector<uint8_t> at_;
};

using Shape = std::shared_ptr<const Bitmap>;

inline Shape shape_from(const std::vector<uint8_t> &pixels, int width, int height) { return std::make_shared<const Bitmap>(pixels, width, height); }

struct Mark {
  int shape, left, bottom;
};

struct Page {
  int width, height;
  std::vector<Mark> marks;
};

struct Book {
  std::vector<Page> pages;
  std::vector<Shape> shapes;
};

inline bool is_book(const std::string &file) { return !file.compare(0, 4, "JB2D"); }

inline Book book_from(const std::string &file) {
  size_t at = 4;
  const auto need = [&](uint64_t bytes) {
    if (bytes > file.size() - at)
      throw std::runtime_error("the file of marks is too short");
  };
  constexpr int SIDE = 1 << 16, AREA = 1 << 30; // px, more than any page
  const auto number = [&](int most, int least = 0) {
    int32_t out;
    std::memcpy(&out, file.data() + at, sizeof out);
    at += sizeof out;
    if (out < least || out > most)
      throw std::runtime_error("the file of marks is damaged");
    return int(out);
  };
  if (!is_book(file))
    throw std::runtime_error("not a file of marks");
  need(12);
  Book out;
  const int pages = number(INT32_MAX), shapes = number(INT32_MAX), marks = number(INT32_MAX);
  need(8 * uint64_t(pages) + 12 * uint64_t(shapes) + 20 * uint64_t(marks));
  for (int i = 0; i < pages; ++i) {
    const int width = number(SIDE, 1), height = number(SIDE, 1);
    if (int64_t(width) * height > AREA)
      throw std::runtime_error("the file of marks is damaged");
    out.pages.push_back({width, height, {}});
  }
  std::vector<std::pair<int, int>> sizes;
  for (int i = 0; i < shapes; ++i) {
    const int width = number(SIDE, 1), height = number(SIDE, 1);
    sizes.push_back({width, height}), number(INT32_MAX);
  }
  for (int i = 0; i < marks; ++i) {
    Page &page = out.pages.at(size_t(number(pages - 1)));
    number(INT32_MAX);
    const int shape = number(shapes - 1), left = number(SIDE), bottom = number(SIDE);
    page.marks.push_back({shape, left, bottom});
  }
  std::vector<uint8_t> pixels;
  for (const auto &[width, height] : sizes) {
    const size_t count = size_t(width) * height;
    need((count + 7) / 8);
    pixels.resize(count);
    for (size_t i = 0; i < count; ++i)
      pixels[i] = uint8_t(file[at + i / 8]) >> (7 - i % 8) & 1;
    at += (count + 7) / 8;
    out.shapes.push_back(shape_from(pixels, width, height));
  }
  return out;
}

inline Book read(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("cannot read " + path);
  return book_from(std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()));
}

inline void write(const Book &book, const std::string &path) {
  std::vector<int32_t> numbers(3);
  std::string bits;
  for (const Page &p : book.pages)
    numbers.insert(numbers.end(), {p.width, p.height});
  for (const Shape &s : book.shapes) {
    numbers.insert(numbers.end(), {s->width, s->height, s->ink});
    const size_t start = bits.size();
    bits.resize(start + (size_t(s->width) * s->height + 7) / 8);
    size_t i = 0;
    for (int y = 0; y < s->height; ++y)
      for (const uint8_t *p = s->row(y), *end = p + s->width; p < end; ++p, ++i)
        if (*p)
          bits[start + i / 8] |= char(128 >> i % 8);
  }
  int marks = 0;
  for (size_t p = 0; p < book.pages.size(); ++p)
    for (size_t i = 0; i < book.pages[p].marks.size(); ++i, ++marks) {
      const Mark &m = book.pages[p].marks[i];
      numbers.insert(numbers.end(), {int32_t(p), int32_t(i), m.shape, m.left, m.bottom});
    }
  numbers[0] = int32_t(book.pages.size()), numbers[1] = int32_t(book.shapes.size()), numbers[2] = marks;
  std::ofstream out(path, std::ios::binary);
  out << "JB2D";
  out.write(reinterpret_cast<const char *>(numbers.data()), std::streamsize(numbers.size() * sizeof(int32_t)));
  out << bits;
  if (!out.flush())
    throw std::runtime_error("cannot write " + path);
}

// Finds the known bitmap most like another one: at most two pixels wider, narrower, higher or
// lower, and with the fewest pixels that differ once both are centred, below a percentage of the
// box. Of equal ones the lowest and then the narrowest wins, and then the first.
//
// The decoder of .shnf has to find the same one, so this is a part of the format.
class ParentFinder {
public:
  ParentFinder() = default;
  // Knows what <before> does as well, which has to outlive it and may not change.
  explicit ParentFinder(const ParentFinder *before) : before_(before) {}

  void add(int number, const Shape &shape) { sizes_[key(shape->height, shape->width)].push_back({number, shape->ink, Packed(*shape, 0)}); }

  int find(const Bitmap &bitmap, int percent = 21) const {
    const int64_t box = int64_t(bitmap.width) * bitmap.height;
    int64_t least = std::max<int64_t>(2, (percent * box + 50) / 100);
    int number = -1;
    std::unique_ptr<Packed> moved[3]; // the bitmap one pixel to the left, in place, and to the right
    for (int height = bitmap.height - 2; height <= bitmap.height + 2; ++height)
      for (int width = bitmap.width - 2; width <= bitmap.width + 2; ++width)
        for (const ParentFinder *from : {before_, this}) {
          if (!from)
            continue;
          const auto same_size = from->sizes_.find(key(height, width));
          if (same_size == from->sizes_.end())
            continue;
          const int right = centre(width) - centre(bitmap.width), up = centre(height) - centre(bitmap.height);
          std::unique_ptr<Packed> &mine = moved[right + 1];
          if (!mine)
            mine = std::make_unique<Packed>(bitmap, right);
          for (const Known &k : same_size->second) {
            if (std::abs(k.ink - bitmap.ink) >= least)
              continue;
            // What differs is all ink of both but what they share.
            const int64_t differ = int64_t(k.ink) + bitmap.ink - 2 * mine->shared(k.bits, up);
            if (differ < least)
              least = differ, number = k.number;
            if (!least)
              return number; // none can be nearer
          }
        }
    return number;
  }

private:
  // One bit for each pixel, with two blank columns on the left to move into.
  struct Packed {
    int rows, words;
    std::vector<uint64_t> bits;

    Packed(const Bitmap &from, int right) : rows(from.height), words((from.width + 4) / 64 + 1), bits(size_t(rows) * words) {
      for (int y = 0; y < rows; ++y) {
        const uint8_t *row = from.row(y);
        uint64_t *to = &bits[size_t(y) * words];
        pack(row, from.width, to, right + 2);
      }
    }
    // Pixels of ink in common with another one, if this one lies <up> rows further up.
    int64_t shared(const Packed &other, int up) const {
      const int both = std::min(words, other.words);
      int64_t out = 0;
      for (int y = std::max(0, -up), end = std::min(rows, other.rows - up); y < end; ++y) {
        const uint64_t *a = &bits[size_t(y) * words], *b = &other.bits[size_t(y + up) * other.words];
        for (int i = 0; i < both; ++i)
          out += __builtin_popcountll(a[i] & b[i]);
      }
      return out;
    }
  };
  struct Known {
    int number, ink;
    Packed bits;
  };
  static int centre(int length) { return (length + 1) / 2; }
  static std::pair<int, int> key(int height, int width) { return {height, width}; }

  const ParentFinder *before_ = nullptr;
  std::map<std::pair<int, int>, std::vector<Known>> sizes_;
};

} // namespace glyphs
