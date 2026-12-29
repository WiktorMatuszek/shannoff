// Pages out to PDF and PNG.
//
// One picture of each whole colour page made the PDF 130 times as large as the .shnf file. In
// layers a page is its paper, the ink on top in one colour, and its pictures. Type stays
// sharp, but its edges are hard and there is no paper grain.
#pragma once

#include "press.h"

#include <png.h>
#include <tiffio.h>

#include <array>

constexpr int PAPER = 8; // paper has one pixel for this many of the page, in both directions

inline std::vector<uint8_t> packed(const uint8_t *mask, int width, uint8_t flip) {
  std::vector<uint8_t> out((size_t(width) + 7) / 8);
  for (int x = 0; x < width; ++x)
    out[size_t(x) / 8] |= uint8_t((mask[x] ^ flip) << (7 - x % 8));
  return out;
}

// CCITT G4 of a mask, with ink as white: a stencil paints where a sample is 0.
inline std::string group4(const cv::Mat &mask) {
  std::string file; // only the strip is used of it
  struct Memory {
    std::string &data;
    size_t at;
  } memory{file, 0};
  TIFF *out = TIFFClientOpen(
      "g4", "w", &memory, [](thandle_t, void *, tmsize_t) -> tmsize_t { return 0; },
      [](thandle_t h, void *data, tmsize_t size) -> tmsize_t {
        Memory &m = *static_cast<Memory *>(h);
        m.data.resize(std::max(m.data.size(), m.at + size_t(size)));
        std::memcpy(&m.data[m.at], data, size_t(size));
        m.at += size_t(size);
        return size;
      },
      [](thandle_t h, toff_t to, int from) -> toff_t {
        Memory &m = *static_cast<Memory *>(h);
        return m.at = (from == SEEK_SET ? 0 : from == SEEK_CUR ? m.at : m.data.size()) + size_t(to);
      },
      [](thandle_t) { return 0; }, [](thandle_t h) -> toff_t { return static_cast<Memory *>(h)->data.size(); }, nullptr, nullptr);
  if (!out)
    throw Failure("cannot code a mask");
  TIFFSetField(out, TIFFTAG_IMAGEWIDTH, mask.cols);
  TIFFSetField(out, TIFFTAG_IMAGELENGTH, mask.rows);
  TIFFSetField(out, TIFFTAG_BITSPERSAMPLE, 1);
  TIFFSetField(out, TIFFTAG_SAMPLESPERPIXEL, 1);
  TIFFSetField(out, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
  TIFFSetField(out, TIFFTAG_COMPRESSION, COMPRESSION_CCITTFAX4);
  TIFFSetField(out, TIFFTAG_ROWSPERSTRIP, mask.rows); // all rows in one strip
  bool fine = true;
  for (int y = 0; y < mask.rows; ++y)
    fine &= TIFFWriteScanline(out, packed(mask.ptr(y), mask.cols, 1).data(), uint32_t(y), 0) == 1;
  fine &= TIFFFlushData(out) == 1;
  uint64_t *start = nullptr, *size = nullptr;
  std::string strip;
  if (fine && TIFFGetField(out, TIFFTAG_STRIPOFFSETS, &start) && TIFFGetField(out, TIFFTAG_STRIPBYTECOUNTS, &size))
    strip = file.substr(size_t(start[0]), size_t(size[0]));
  TIFFClose(out);
  if (strip.empty())
    throw Failure("cannot code a mask");
  return strip;
}

class Pdf {
public:
  explicit Pdf(std::ostream &out) : out_(out) { write("%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"); }

  void page(const Layers &page, int ppi) {
    const int width = page.mask.cols, height = page.mask.rows;
    std::vector<std::pair<int, Box>> layers; // from the bottom up
    std::array<double, 3> ink{};
    if (page.colour()) {
      cv::Mat paper = paper_field(page.grid, std::max(1, height / PAPER), std::max(1, width / PAPER)), bytes(paper.size(), CV_8UC3);
      std::transform(paper.ptr<float>(), paper.ptr<float>() + paper.total() * 3, bytes.data, byte_of);
      layers.push_back({picture(bytes), {0, 0, width, height}});
      const std::array<double, 3> colour = page.ink();
      for (int c = 0; c < 3; ++c)
        ink[c] = std::clamp(colour[2 - c] / 255, 0.0, 1.0);
    }
    const std::string size = format("/Width %d/Height %d", width, height);
    layers.push_back({put("/Type/XObject/Subtype/Image/ImageMask true" + size + "/BitsPerComponent 1/Filter/CCITTFaxDecode/DecodeParms<<" +
                              format("/K -1/Columns %d/Rows %d", width, height) + ">>/Decode[1 0]", group4(page.mask)), {0, 0, width, height}});
    for (const auto &[box, image] : page.pictures)
      layers.push_back({picture(image), box});
    const double scale = 72.0 / ppi;
    std::string drawing = format("%.8f 0 0 %.8f 0 0 cm\n%.3f %.3f %.3f rg", scale, scale, ink[0], ink[1], ink[2]), names;
    for (const auto &[image, b] : layers) {
      drawing += format("\nq %d 0 0 %d %d %d cm /I%d Do Q", b.width, b.height, b.x, height - b.y - b.height, image);
      names += format("/I%d %d 0 R", image, image);
    }
    const int content = put("", drawing);
    pages_.push_back(put(format("/Type/Page/Parent %d 0 R/MediaBox[0 0 %.4f %.4f]/Resources<</XObject<<", TREE, width * scale, height * scale) + names +
                         format(">>>>/Contents %d 0 R", content)));
  }

  int finish() {
    std::string kids;
    for (const int page : pages_)
      kids += format(kids.empty() ? "%d 0 R" : " %d 0 R", page);
    begin(TREE), write(format("<</Type/Pages/Count %zu/Kids[", pages_.size()) + kids + "]>>\nendobj\n");
    begin(CATALOG), write(format("<</Type/Catalog/Pages %d 0 R>>\nendobj\n", TREE));
    const size_t table = at_;
    write(format("xref\n0 %zu\n0000000000 65535 f \n", starts_.size()));
    for (size_t i = 1; i < starts_.size(); ++i)
      write(format("%010zu 00000 n \n", starts_[i]));
    write(format("trailer\n<</Size %zu/Root %d 0 R>>\nstartxref\n%zu\n%%%%EOF\n", starts_.size(), CATALOG, table));
    return int(pages_.size());
  }

private:
  static constexpr int CATALOG = 1, TREE = 2; // object numbers
  std::ostream &out_;
  size_t at_ = 0;
  std::vector<size_t> starts_ = std::vector<size_t>(3);
  std::vector<int> pages_;

  void write(const std::string &text) { out_ << text, at_ += text.size(); }
  void begin(int number) { starts_[number] = at_, write(format("%d 0 obj\n", number)); }
  int next() { return starts_.push_back(0), int(starts_.size()) - 1; }

  int put(const std::string &entries) {
    const int number = next();
    begin(number), write("<<" + entries + ">>\nendobj\n");
    return number;
  }
  int put(const std::string &entries, const std::string &stream) {
    const int number = next();
    begin(number), write("<<" + entries + format("/Length %zu>>\nstream\n", stream.size())), write(stream), write("\nendstream\nendobj\n");
    return number;
  }
  int picture(const cv::Mat &image) {
    std::vector<uint8_t> data;
    cv::imencode(".jpg", image, data, {cv::IMWRITE_JPEG_QUALITY, 90});
    return put(format("/Type/XObject/Subtype/Image/Width %d/Height %d/ColorSpace/DeviceRGB/BitsPerComponent 8/Interpolate true/Filter/DCTDecode", image.cols, image.rows),
               std::string(data.begin(), data.end()));
  }
};

// Apart, because longjmp skips what C++ cleans up.
inline bool write_rows(std::FILE *file, uint32_t width, uint32_t height, bool mask, uint32_t per_metre, uint8_t **rows) {
  png_structp out = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  png_infop info = png_create_info_struct(out);
  if (setjmp(png_jmpbuf(out))) {
    png_destroy_write_struct(&out, &info);
    return false;
  }
  png_init_io(out, file);
  png_set_IHDR(out, info, width, height, mask ? 1 : 8, mask ? PNG_COLOR_TYPE_GRAY : PNG_COLOR_TYPE_RGB, PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
  png_set_pHYs(out, info, per_metre, per_metre, PNG_RESOLUTION_METER);
  png_write_info(out, info);
  png_write_image(out, rows);
  png_write_end(out, info);
  png_destroy_write_struct(&out, &info);
  return true;
}

// A mask with 1 for ink, or a BGR page.
inline void write_png(const cv::Mat &page, int ppi, const fs::path &target) {
  const bool mask = page.channels() == 1;
  std::vector<std::vector<uint8_t>> rows;
  std::vector<uint8_t *> starts;
  for (int y = 0; y < page.rows; ++y) {
    const uint8_t *from = page.ptr(y);
    if (mask) {
      rows.push_back(packed(from, page.cols, 1));
    } else {
      rows.emplace_back(from, from + size_t(page.cols) * 3);
      for (size_t x = 0; x < rows.back().size(); x += 3)
        std::swap(rows.back()[x], rows.back()[x + 2]);
    }
  }
  for (auto &row : rows)
    starts.push_back(row.data());
  std::FILE *file = std::fopen(target.c_str(), "wb");
  const bool fine = file && write_rows(file, uint32_t(page.cols), uint32_t(page.rows), mask, uint32_t(ppi / 0.0254 + 0.5), starts.data());
  if ((file && std::fclose(file)) || !fine)
    throw Failure("cannot write " + target.string());
}
