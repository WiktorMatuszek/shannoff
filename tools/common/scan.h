// Gray pages on disk between two steps. Without loss, and far quicker than PNG.
//
// "SCAN", width and height as 32-bit numbers, then the rows from the top. Each pixel is
// its difference from the one above, folded to 0, 1, 2 ... for 0, -1, 1 ... Of every 32 a byte
// says how many bits the largest takes, 0 to 8, and then come the bits, plane by plane.
#pragma once

#include <immintrin.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace scan {

struct Gray {
  int width = 0, height = 0;
  std::vector<uint8_t> at; // row by row from the top
  const uint8_t *row(int y) const { return at.data() + size_t(y) * width; }
};

inline void write(const std::string &path, const uint8_t *pixels, int width, int height) {
  const size_t padded = (size_t(width) + 31) & ~size_t(31);
  std::vector<uint8_t> above(padded, 0), row(padded, 0);
  std::string out = "SCAN";
  out.append(reinterpret_cast<const char *>(&width), 4).append(reinterpret_cast<const char *>(&height), 4);
  for (int y = 0; y < height; ++y) {
    std::memcpy(row.data(), pixels + size_t(y) * width, width);
    for (size_t x = 0; x < padded; x += 32) {
      const __m256i d = _mm256_sub_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(&row[x])), _mm256_loadu_si256(reinterpret_cast<const __m256i *>(&above[x])));
      __m256i folded = _mm256_xor_si256(_mm256_add_epi8(d, d), _mm256_cmpgt_epi8(_mm256_setzero_si256(), d));
      uint32_t planes[8];
      int bits = 0;
      for (int k = 7; k >= 0; --k) {
        planes[k] = uint32_t(_mm256_movemask_epi8(folded));
        folded = _mm256_add_epi8(folded, folded);
        if (!bits && planes[k])
          bits = k + 1;
      }
      out.push_back(char(bits));
      out.append(reinterpret_cast<const char *>(planes), size_t(bits) * 4);
    }
    above.swap(row);
  }
  std::ofstream file(path, std::ios::binary);
  if (!file.write(out.data(), std::streamsize(out.size())).flush())
    throw std::runtime_error("cannot write " + path);
}

inline Gray read(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  const std::string file((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  const auto need = [&](bool so) {
    if (!so)
      throw std::runtime_error("damaged scan " + path);
  };
  need(file.size() >= 12 && !file.compare(0, 4, "SCAN"));
  Gray page;
  std::memcpy(&page.width, &file[4], 4), std::memcpy(&page.height, &file[8], 4);
  need(page.width > 0 && page.height > 0 && size_t(page.height) <= file.size() / ((size_t(page.width) + 31) / 32));
  const size_t padded = (size_t(page.width) + 31) & ~size_t(31);
  page.at.resize(size_t(page.width) * page.height);
  std::vector<uint8_t> row(padded, 0);
  const __m256i spread = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
  const __m256i each = _mm256_set1_epi64x(int64_t(0x8040201008040201ull)), one = _mm256_set1_epi8(1);
  size_t at = 12;
  for (int y = 0; y < page.height; ++y) {
    for (size_t x = 0; x < padded; x += 32) {
      need(at < file.size());
      const int bits = uint8_t(file[at++]);
      need(bits <= 8 && file.size() - at >= size_t(bits) * 4);
      __m256i folded = _mm256_setzero_si256();
      for (int k = bits - 1; k >= 0; --k) {
        int plane;
        std::memcpy(&plane, &file[at + size_t(k) * 4], 4);
        const __m256i set = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(plane), spread), each), each);
        folded = _mm256_sub_epi8(_mm256_add_epi8(folded, folded), set);
      }
      at += size_t(bits) * 4;
      const __m256i half = _mm256_and_si256(_mm256_srli_epi16(folded, 1), _mm256_set1_epi8(127));
      const __m256i d = _mm256_xor_si256(half, _mm256_sub_epi8(_mm256_setzero_si256(), _mm256_and_si256(folded, one)));
      __m256i *to = reinterpret_cast<__m256i *>(&row[x]);
      _mm256_storeu_si256(to, _mm256_add_epi8(_mm256_loadu_si256(to), d));
    }
    std::memcpy(&page.at[size_t(y) * page.width], row.data(), page.width);
  }
  return page;
}

} // namespace scan
