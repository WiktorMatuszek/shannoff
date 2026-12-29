// Pages of the Internet Archive without a renderer.
//
// Such a page is two pictures as large as the page: the paper, and the colour of the ink with
// a 1-bit mask of its shape at the full resolution. Whatever else a page draws, or draws in
// another way, is a reason to leave it to the renderer.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

struct Layer { // gray, row by row
  int width = 0, height = 0;
  std::vector<uint8_t> at;
};

struct ArchivePage {
  int width = 0, height = 0;
  std::vector<uint8_t> mask; // 255 where the ink is painted, else 0
  Layer ink, paper;          // paper is empty for a white page
};

class Archive {
public:
  explicit Archive(const std::string &path);
  ~Archive();
  int count() const;
  // Pixels per inch of the mask, 0 if the page is of another kind. Quick, but the pictures may still turn out bad.
  double ppi(int index);
  // Width and height of the mask, 0 if there is none.
  std::pair<int, int> size(int index);
  // Whether it worked. Pages may be read by one thread at a time.
  bool read(int index, ArchivePage &out);

private:
  struct Inside;
  std::unique_ptr<Inside> in_;
};
