// jb2dump <in> <out>
//
// The input is a list of 1-bit pages, see cut.h, or a file of marks, see glyphs.h.
//
// Writes the marks as shn takes them, as a file of marks, for bench/digitguard_guard.py. Shapes are
// numbered in first-use order, exactly as shn's encoder numbers its bitmaps, so the mark
// index in this file is the same page/mark index addressed by a line of patches.

#include "cut.h"
#include "glyphs.h"

#include <iostream>

namespace {

// Every piece of a page is a shape of its own.
glyphs::Book pieces_of(const cut::Book &book) {
  glyphs::Book out;
  std::vector<uint8_t> pixels;
  for (const auto &page : book.pages) {
    cut::Canvas canvas = cut::read_pbm(page);
    const int height = canvas.height;
    out.pages.push_back({canvas.width, height, {}});
    for (const cut::Piece &p : cut::pieces_of(std::move(canvas), book.ppi)) {
      pixels.clear();
      for (int y = p.height - 1; y >= 0; --y)
        pixels.insert(pixels.end(), p.pixels.begin() + size_t(y) * p.width, p.pixels.begin() + size_t(y + 1) * p.width);
      out.pages.back().marks.push_back({int(out.shapes.size()), p.left, height - p.top - p.height});
      out.shapes.push_back(glyphs::shape_from(pixels, p.width, p.height));
    }
  }
  return out;
}

glyphs::Book renumbered(glyphs::Book in) {
  std::vector<int> number_of(in.shapes.size(), -1);
  std::vector<glyphs::Shape> shapes;
  for (glyphs::Page &page : in.pages)
    for (glyphs::Mark &m : page.marks) {
      int &number = number_of[m.shape];
      if (number < 0)
        number = int(shapes.size()), shapes.push_back(in.shapes[m.shape]);
      m.shape = number;
    }
  in.shapes = std::move(shapes);
  return in;
}

void dump(const std::string &source, const std::string &target) {
  std::ifstream stream(source, std::ios::binary);
  if (!stream)
    throw std::runtime_error("cannot read " + source);
  const std::string file((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
  const glyphs::Book book = cut::is_book(file) ? pieces_of(cut::book_from(file)) : renumbered(glyphs::book_from(file));
  glyphs::write(book, target);
  size_t marks = 0;
  for (const glyphs::Page &p : book.pages)
    marks += p.marks.size();
  std::cout << "{\"pages\":" << book.pages.size() << ",\"marks\":" << marks << ",\"shapes\":" << book.shapes.size() << "}\n";
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 3) {
    std::cerr << "usage: jb2dump <in> <out>\n";
    return 2;
  }
  try {
    dump(argv[1], argv[2]);
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "jb2dump: " << error.what() << "\n";
    return 1;
  }
}
