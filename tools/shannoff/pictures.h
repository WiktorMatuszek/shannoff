// Pages that come as pictures: files, a directory of them, or an archive such as ZIP, CBZ or TAR.
#pragma once

#include "image.h"
#include "process.h"

#include <archive.h>
#include <archive_entry.h>
#include <openjpeg.h>
#include <tiffio.h>

#include <map>
#include <memory>
#include <optional>

constexpr double SEEMS = 9;              // inches, the height of a book page. For pictures that do not say their resolution.
constexpr int SCREEN = 100;              // ppi. Up to here a file states a default and not the resolution of a scan.
constexpr int64_t UNPACKED = 200ll << 30; // bytes that an archive may unpack to
constexpr int64_t SWELL = 50;            // times its own size, above the first GiB
constexpr uintmax_t SPARE = 1ull << 30;  // bytes that stay free on the disk

enum class Kind { none, jpeg, png, jp2, j2k, tiff, webp, bmp, pnm, archive, foreign };

struct Picture {
  fs::path path;
  std::string name; // as the user knows it
  Kind kind = Kind::none;
  int part = 0; // of a TIFF file
  double width = 0, height = 0, across = 0, down = 0; // px, and px to the inch or 0
};

// What a file is, by its first bytes. Names are often wrong.
inline Kind kind_of(const std::string &head) {
  const auto at = [&](size_t from, std::string_view what) { return head.size() >= from + what.size() && head.compare(from, what.size(), what) == 0; };
  using namespace std::string_view_literals;
  if (at(0, "\xFF\xD8\xFF"sv))
    return Kind::jpeg;
  if (at(0, "\x89PNG\r\n\x1A\n"sv))
    return Kind::png;
  if (at(0, "\0\0\0\x0CjP  \r\n\x87\n"sv))
    return at(20, "jp2 "sv) || at(20, "jpx "sv) || at(20, "jph "sv) ? Kind::jp2 : Kind::foreign;
  if (at(0, "\xFF\x4F\xFF\x51"sv))
    return Kind::j2k;
  if (at(0, "II*\0"sv) || at(0, "MM\0*"sv) || at(0, "II+\0"sv) || at(0, "MM\0+"sv))
    return Kind::tiff;
  if (at(0, "RIFF"sv) && at(8, "WEBP"sv))
    return Kind::webp;
  if (at(0, "BM"sv) && at(6, "\0\0\0\0"sv))
    return Kind::bmp;
  if (head.size() > 2 && head[0] == 'P' && head[1] >= '1' && head[1] <= '6' && std::isspace(uint8_t(head[2])))
    return Kind::pnm;
  if (at(0, "PK\3\4"sv) || at(0, "PK\5\6"sv) || at(0, "Rar!\x1A\7"sv) || at(0, "7z\xBC\xAF\x27\x1C"sv) || at(257, "ustar"sv) || at(0, "\x1F\x8B"sv) || at(0, "BZh"sv) || at(0, "\xFD\x37zXZ\0"sv) || at(0, "\x28\xB5\x2F\xFD"sv))
    return Kind::archive;
  if (at(0, "GIF8"sv) || at(4, "ftyp"sv) || at(0, "\xFF\x0A"sv) || at(0, "\0\0\0\x0CJXL "sv))
    return Kind::foreign; // a picture, but not one that is read here
  return Kind::none;
}

inline std::string head_of(const fs::path &path, size_t most = 1024) {
  std::ifstream in(path, std::ios::binary);
  std::string head(most, '\0');
  in.read(head.data(), std::streamsize(most));
  head.resize(size_t(in.gcount()));
  return head;
}

// What systems leave behind, and nobody sees.
inline bool hidden(const std::string &name) {
  const std::string last = fs::path(name).filename().string();
  return last.empty() || last[0] == '.' || name.starts_with("__MACOSX/");
}

// page2 before page10. web/site/pictures.js has the same order.
inline bool natural(const std::string &a, const std::string &b) {
  const auto digit = [](char c) { return c >= '0' && c <= '9'; };
  size_t i = 0, k = 0;
  while (i < a.size() && k < b.size()) {
    if (digit(a[i]) && digit(b[k])) {
      const auto number = [&](const std::string &of, size_t &from) {
        while (from < of.size() && of[from] == '0')
          ++from;
        const size_t start = from;
        while (from < of.size() && digit(of[from]))
          ++from;
        return std::string_view(of).substr(start, from - start);
      };
      const std::string_view left = number(a, i), right = number(b, k);
      if (left.size() != right.size())
        return left.size() < right.size();
      if (left != right)
        return left < right;
      continue;
    }
    const int left = std::tolower(uint8_t(a[i])), right = std::tolower(uint8_t(b[k]));
    if (left != right)
      return left < right;
    ++i, ++k;
  }
  return a.size() - i != b.size() - k ? a.size() - i < b.size() - k : a < b;
}

namespace header { // size and resolution, without the pixels

inline uint32_t big(const std::string &d, size_t at, int bytes) {
  uint32_t out = 0;
  for (int i = 0; i < bytes; ++i)
    out = out << 8 | (at + size_t(i) < d.size() ? uint8_t(d[at + size_t(i)]) : 0);
  return out;
}

inline void resolution(Picture &p, double across, double down) {
  if (across > SCREEN && down > SCREEN && across < 10000 && down < 10000)
    p.across = across, p.down = down;
}

inline void png(const std::string &d, Picture &p) {
  p.width = big(d, 16, 4), p.height = big(d, 20, 4);
  for (size_t at = 8; at + 12 <= d.size(); at += 12 + size_t(big(d, at, 4))) {
    if (d.compare(at + 4, 4, "pHYs") == 0 && at + 17 <= d.size() && uint8_t(d[at + 16]) == 1)
      resolution(p, big(d, at + 8, 4) * 0.0254, big(d, at + 12, 4) * 0.0254);
    if (d.compare(at + 4, 4, "IDAT") == 0)
      break;
  }
}

// Resolution and turn in the Exif data of a JPEG, which is a small TIFF file.
inline void exif(const std::string &d, Picture &p, bool &turned) {
  if (d.size() < 14)
    return;
  const bool little = d[0] == 'I';
  const auto number = [&](size_t at, int bytes) {
    uint32_t out = 0;
    for (int i = 0; i < bytes; ++i) {
      const size_t from = at + size_t(little ? bytes - 1 - i : i);
      out = out << 8 | (from < d.size() ? uint8_t(d[from]) : 0);
    }
    return out;
  };
  const size_t start = number(4, 4);
  double across = 0, down = 0, unit = 1;
  for (uint32_t i = 0, n = number(start, 2); i < n && start + 14 + 12 * i <= d.size(); ++i) {
    const size_t at = start + 2 + 12 * i;
    const uint32_t tag = number(at, 2), value = number(at + 8, 4);
    if (tag == 0x112)
      turned = number(at + 8, 2) >= 5 && number(at + 8, 2) <= 8;
    if (tag == 0x11A || tag == 0x11B)
      (tag == 0x11A ? across : down) = number(value + 4, 4) ? double(number(value, 4)) / number(value + 4, 4) : 0;
    if (tag == 0x128 && number(at + 8, 2) == 3)
      unit = 2.54;
  }
  resolution(p, across * unit, down * unit);
}

inline void jpeg(const std::string &d, Picture &p) {
  bool turned = false;
  for (size_t at = 2; at + 9 < d.size() && uint8_t(d[at]) == 0xFF;) {
    const int marker = uint8_t(d[at + 1]);
    if (marker == 0xFF) { // filler
      ++at;
      continue;
    }
    const size_t size = big(d, at + 2, 2);
    if (marker == 0xE0 && at + 16 <= d.size() && d.compare(at + 4, 4, "JFIF") == 0 && d[at + 11]) {
      const double unit = d[at + 11] == 2 ? 2.54 : 1;
      resolution(p, big(d, at + 12, 2) * unit, big(d, at + 14, 2) * unit);
    }
    if (marker == 0xE1 && d.compare(at + 4, 4, "Exif") == 0)
      exif(d.substr(at + 10, size - 8), p, turned);
    if (marker >= 0xC0 && marker <= 0xCF && marker != 0xC4 && marker != 0xC8 && marker != 0xCC) {
      p.height = big(d, at + 5, 2), p.width = big(d, at + 7, 2);
      break;
    }
    if (marker == 0xDA || size < 2)
      break;
    at += 2 + size;
  }
  if (turned)
    std::swap(p.width, p.height), std::swap(p.across, p.down);
}

inline void jp2(const std::string &d, size_t from, size_t to, Picture &p) {
  double captured[2] = {}, shown[2] = {};
  const auto boxes = [&](const auto &self, size_t at, size_t end, int depth) -> void {
    while (at + 8 <= end) {
      uint64_t size = big(d, at, 4);
      const std::string type = d.substr(at + 4, 4);
      if (size == 1 || type == "jp2c") // of 8 bytes, or the picture itself
        return;
      if (size < 8 || at + size > end)
        size = end - at;
      if (depth < 2 && (type == "jp2h" || type == "res ")) // the deepest there is
        self(self, at + 8, at + size, depth + 1);
      if (type == "ihdr")
        p.height = big(d, at + 8, 4), p.width = big(d, at + 12, 4);
      if (type == "resc" || type == "resd") { // down, then across, in pixels to the metre
        const auto value = [&](size_t n, size_t e) { return big(d, at + n + 2, 2) ? double(big(d, at + n, 2)) / big(d, at + n + 2, 2) * std::pow(10, int8_t(d[at + e])) * 0.0254 : 0; };
        double *to = type == "resc" ? captured : shown;
        if (size >= 18)
          to[0] = value(12, 17), to[1] = value(8, 16);
      }
      at += size;
    }
  };
  boxes(boxes, from, to, 0);
  resolution(p, shown[0], shown[1]), resolution(p, captured[0], captured[1]);
}

inline uint32_t small(const std::string &d, size_t at, int bytes) {
  uint32_t out = 0;
  for (int i = bytes; i--;)
    out = out << 8 | (at + size_t(i) < d.size() ? uint8_t(d[at + size_t(i)]) : 0);
  return out;
}

inline void bmp(const std::string &d, Picture &p) {
  if (small(d, 14, 4) == 12) // the first version
    p.width = small(d, 18, 2), p.height = small(d, 20, 2);
  else
    p.width = std::abs(double(int32_t(small(d, 18, 4)))), p.height = std::abs(double(int32_t(small(d, 22, 4)))); // below 0: rows run downwards
}

inline void webp(const std::string &d, Picture &p) {
  const std::string_view kind = std::string_view(d).substr(std::min<size_t>(12, d.size()), 4);
  if (kind == "VP8X")
    p.width = small(d, 24, 3) + 1, p.height = small(d, 27, 3) + 1;
  else if (kind == "VP8L")
    p.width = (small(d, 21, 4) & 0x3FFF) + 1, p.height = (small(d, 21, 4) >> 14 & 0x3FFF) + 1;
  else if (kind == "VP8 ")
    p.width = small(d, 26, 2) & 0x3FFF, p.height = small(d, 28, 2) & 0x3FFF;
}

// Two numbers after the first two letters, with space and comments between.
inline void pnm(const std::string &d, Picture &p) {
  size_t at = 2;
  for (double *to : {&p.width, &p.height}) {
    for (; at < d.size() && (std::isspace(uint8_t(d[at])) || d[at] == '#'); ++at)
      if (d[at] == '#')
        while (at + 1 < d.size() && d[at] != '\n')
          ++at;
    for (*to = 0; at < d.size() && std::isdigit(uint8_t(d[at])) && *to < 1e9; ++at)
      *to = *to * 10 + (d[at] - '0');
  }
}

} // namespace header

// Errors of libtiff are ours to tell.
inline void quiet_tiff() { TIFFSetErrorHandler(nullptr), TIFFSetWarningHandler(nullptr); }

using Tiff = std::unique_ptr<TIFF, decltype(&TIFFClose)>;

// The pages that a file holds. One, but for TIFF.
inline std::vector<Picture> look(const fs::path &path, const std::string &name) {
  const std::string head = head_of(path, 1 << 20);
  Picture p{path, name, kind_of(head)};
  std::vector<Picture> out;
  switch (p.kind) {
  case Kind::jpeg:
    header::jpeg(head, p);
    break;
  case Kind::png:
    header::png(head, p);
    break;
  case Kind::bmp:
    header::bmp(head, p);
    break;
  case Kind::webp:
    header::webp(head, p);
    break;
  case Kind::pnm:
    header::pnm(head, p);
    break;
  case Kind::jp2:
    header::jp2(head, 0, head.size(), p);
    break;
  case Kind::j2k:
    p.width = double(header::big(head, 8, 4)) - header::big(head, 16, 4), p.height = double(header::big(head, 12, 4)) - header::big(head, 20, 4);
    break;
  case Kind::tiff: {
    quiet_tiff();
    const Tiff file(TIFFOpen(path.c_str(), "r"), TIFFClose);
    if (!file)
      throw Failure("cannot read " + name);
    int n = 0;
    do {
      uint32_t kept = 0, width = 0, height = 0;
      uint16_t unit = RESUNIT_INCH, turn = ORIENTATION_TOPLEFT;
      float across = 0, down = 0;
      TIFFGetField(file.get(), TIFFTAG_SUBFILETYPE, &kept);
      TIFFGetField(file.get(), TIFFTAG_IMAGEWIDTH, &width), TIFFGetField(file.get(), TIFFTAG_IMAGELENGTH, &height);
      TIFFGetFieldDefaulted(file.get(), TIFFTAG_RESOLUTIONUNIT, &unit), TIFFGetFieldDefaulted(file.get(), TIFFTAG_ORIENTATION, &turn);
      TIFFGetField(file.get(), TIFFTAG_XRESOLUTION, &across), TIFFGetField(file.get(), TIFFTAG_YRESOLUTION, &down);
      Picture one = p;
      one.part = n, one.width = width, one.height = height;
      if (unit != RESUNIT_NONE)
        header::resolution(one, across * (unit == RESUNIT_CENTIMETER ? 2.54 : 1), down * (unit == RESUNIT_CENTIMETER ? 2.54 : 1));
      if (turn >= ORIENTATION_LEFTTOP)
        std::swap(one.width, one.height), std::swap(one.across, one.down);
      if (!(kept & (FILETYPE_REDUCEDIMAGE | FILETYPE_MASK))) // a preview is no page
        out.push_back(one);
      ++n;
    } while (TIFFReadDirectory(file.get()));
    return out;
  }
  default:
    break;
  }
  out.push_back(p);
  return out;
}

// Unpacks the files of an archive that are pictures, one after the other into <to>, and returns them by name.
inline std::vector<std::pair<std::string, fs::path>> unpack(const fs::path &path, const fs::path &to, std::string &foreign, std::vector<std::string> &skipped) {
  const std::unique_ptr<archive, decltype(&archive_read_free)> in(archive_read_new(), archive_read_free);
  archive_read_support_filter_all(in.get());
  archive_read_support_format_zip(in.get()), archive_read_support_format_tar(in.get()), archive_read_support_format_7zip(in.get());
  archive_read_support_format_rar(in.get()), archive_read_support_format_rar5(in.get());
  const auto bad = [&](int code) {
    if (code == ARCHIVE_OK || code == ARCHIVE_EOF || code == ARCHIVE_WARN)
      return;
    const char *why = archive_error_string(in.get());
    throw Failure("cannot unpack " + path.string() + ": " + (why ? why : "unknown format"));
  };
  if (archive_read_open_filename(in.get(), path.c_str(), 1 << 20) != ARCHIVE_OK)
    bad(ARCHIVE_FATAL);
  const int64_t most = std::min<int64_t>(UNPACKED, (1ll << 30) + SWELL * int64_t(fs::file_size(path)));
  int64_t total = 0;
  std::vector<std::pair<std::string, fs::path>> out;
  archive_entry *entry = nullptr;
  for (int code; (code = archive_read_next_header(in.get(), &entry)) != ARCHIVE_EOF;) {
    bad(code), check_stopped();
    const char *said = archive_entry_pathname_utf8(entry);
    if (!said)
      said = archive_entry_pathname(entry);
    const std::string name = said ? said : "";
    if (name == "META-INF/container.xml" || name == "[Content_Types].xml" || name == "META-INF/manifest.xml")
      throw Failure(path.string() + " is an e-book or an office file, not a scan");
    if (archive_entry_filetype(entry) != AE_IFREG)
      continue;
    if (hidden(name))
      continue;
    // Whole pieces, whatever the parts in which the archive holds them.
    const auto more = [&](std::string &piece) {
      piece.resize(1 << 20);
      const la_ssize_t got = archive_read_data(in.get(), piece.data(), piece.size());
      if (got < 0)
        bad(int(got));
      piece.resize(size_t(std::max<la_ssize_t>(0, got)));
      check_stopped();
      return !piece.empty();
    };
    std::string piece;
    const Kind kind = more(piece) ? kind_of(piece.substr(0, 1024)) : Kind::none;
    if (kind == Kind::foreign && foreign.empty())
      foreign = name;
    if (kind == Kind::none || kind == Kind::archive || kind == Kind::foreign) {
      skipped.push_back(name);
      continue;
    }
    const fs::path target = to / format("picture%06d", int(out.size())); // never the name in the archive, it may lead elsewhere
    std::ofstream file(target, std::ios::binary);
    do {
      if ((total += int64_t(piece.size())) > most)
        throw Failure(path.string() + " unpacks to more than " + std::to_string(most >> 30) + " GiB");
      std::error_code unknown;
      if (const fs::space_info room = fs::space(to, unknown); !unknown && room.available < SPARE)
        throw Failure("no room to unpack " + path.string() + " in " + to.string() + ". TMPDIR names another directory");
      file.write(piece.data(), std::streamsize(piece.size()));
    } while (more(piece));
    if (!file.flush())
      throw Failure("cannot write " + target.string());
    out.emplace_back(name, target);
  }
  return out;
}

// All pages of a source in order: a picture, a directory or an archive. Nothing if it is none of them.
class Pictures {
public:
  std::vector<Picture> pages;
  std::vector<std::string> skipped; // files that are no pictures

  static bool known(const fs::path &source) { return fs::is_directory(source) || kind_of(head_of(source)) != Kind::none; }

  explicit Pictures(const fs::path &source) {
    std::vector<std::pair<std::string, fs::path>> files;
    std::string foreign;
    if (fs::is_directory(source)) {
      for (const auto &entry : fs::directory_iterator(source)) {
        const std::string name = entry.path().filename().string();
        if (!entry.is_regular_file() || hidden(name))
          continue;
        const Kind kind = kind_of(head_of(entry.path()));
        if (kind == Kind::foreign && foreign.empty())
          foreign = name;
        if (kind != Kind::none && kind != Kind::archive && kind != Kind::foreign)
          files.emplace_back(name, entry.path());
        else
          skipped.push_back(name);
      }
    } else if (const Kind kind = kind_of(head_of(source)); kind == Kind::archive) {
      work_.emplace();
      files = unpack(source, work_->path, foreign, skipped);
    } else if (kind == Kind::foreign) {
      foreign = source.string();
    } else {
      files.emplace_back(source.string(), source);
    }
    if (!foreign.empty()) // a book with a hole is worse than none
      throw Failure("cannot read " + foreign + ". JPEG 2000, TIFF, PNG, JPEG, WebP, BMP and PNM are read, convert it to one of them");
    if (files.empty())
      throw Failure(source.string() + " holds no pictures");
    std::sort(files.begin(), files.end(), [](const auto &a, const auto &b) { return natural(a.first, b.first); });
    for (const auto &[name, path] : files)
      for (const Picture &p : look(path, name))
        pages.push_back(p);
    if (pages.empty())
      throw Failure(source.string() + " holds no pages");
  }

  // Colour pixels, turned as the file says, on white where it is transparent.
  static cv::Mat read(const Picture &p, std::string &complaint) {
    const cv::Mat image = p.kind == Kind::tiff ? read_tiff(p) : decoded(p);
    if (image.empty())
      throw Failure("cannot read " + p.name);
    // These decoders fill what is missing at the end of a file with gray, and say nothing.
    if ((p.kind == Kind::jpeg || p.kind == Kind::jp2 || p.kind == Kind::j2k) && !ended(p.path))
      complaint = "the file ends too early";
    return image;
  }

private:
  std::optional<Workplace> work_; // for what was in an archive

  static cv::Mat decoded(const Picture &p) {
    const auto attempt = [&](int how) {
      try {
        return cv::imread(p.path, how);
      } catch (const cv::Exception &) {
        return cv::Mat();
      }
    };
    const cv::Mat image = attempt(cv::IMREAD_COLOR);
    if (!image.empty() && p.kind != Kind::png && p.kind != Kind::webp)
      return image;
    cv::Mat whole = attempt(cv::IMREAD_UNCHANGED); // with what makes it transparent, or gray that has no colours
    if (whole.channels() == 4)
      return on_white(whole);
    if (image.empty() && (p.kind == Kind::jp2 || p.kind == Kind::j2k)) // OpenCV takes 8 and 16 bits only
      return read_jp2(p);
    if (!image.empty() || whole.empty() || whole.channels() == 2)
      return image;
    whole.convertTo(whole, CV_8U, whole.depth() == CV_16U ? 1 / 257.0 : 1);
    if (whole.channels() == 1)
      cv::cvtColor(whole, whole, cv::COLOR_GRAY2BGR);
    return whole;
  }

  static cv::Mat on_white(const cv::Mat &image) {
    cv::Mat out(image.size(), CV_8UC3), deep;
    image.convertTo(deep, CV_32F, image.depth() == CV_16U ? 1 / 257.0 : image.depth() == CV_8U ? 1 : 255);
    for (int y = 0; y < out.rows; ++y)
      for (int x = 0; x < out.cols; ++x) {
        const cv::Vec4f &from = deep.at<cv::Vec4f>(y, x);
        for (int c = 0; c < 3; ++c)
          out.at<cv::Vec3b>(y, x)[c] = byte_of(255 + (from[c] - 255) * from[3] / 255);
      }
    return out;
  }

  // JPEG 2000 of any depth, also with a palette: scans in black and white are often kept so.
  static cv::Mat read_jp2(const Picture &p) {
    const std::unique_ptr<opj_stream_t, decltype(&opj_stream_destroy)> in(opj_stream_create_default_file_stream(p.path.c_str(), OPJ_TRUE), opj_stream_destroy);
    const std::unique_ptr<opj_codec_t, decltype(&opj_destroy_codec)> codec(opj_create_decompress(p.kind == Kind::jp2 ? OPJ_CODEC_JP2 : OPJ_CODEC_J2K), opj_destroy_codec);
    opj_dparameters_t how;
    opj_set_default_decoder_parameters(&how);
    opj_image_t *found = nullptr;
    const bool started = in && codec && opj_setup_decoder(codec.get(), &how) && opj_decoder_set_strict_mode(codec.get(), OPJ_FALSE) && opj_read_header(in.get(), codec.get(), &found);
    const std::unique_ptr<opj_image_t, decltype(&opj_image_destroy)> image(found, opj_image_destroy);
    if (!started || !opj_decode(codec.get(), in.get(), image.get()))
      return {};
    std::vector<const opj_image_comp_t *> colours;
    const opj_image_comp_t *clear = nullptr;
    for (uint32_t i = 0; i < image->numcomps; ++i) {
      const opj_image_comp_t &c = image->comps[i];
      if (!c.data || !c.w || !c.h || c.prec < 1 || c.prec > 31)
        return {};
      if (c.alpha)
        clear = &c;
      else
        colours.push_back(&c);
    }
    if (colours.size() != 1 && colours.size() != 3)
      return {};
    const int width = int(colours[0]->w), height = int(colours[0]->h);
    const bool ycc = colours.size() == 3 && (image->color_space == OPJ_CLRSPC_SYCC || image->color_space == OPJ_CLRSPC_EYCC || colours[1]->w < colours[0]->w);
    cv::Mat out(height, width, CV_8UC3);
    for (int y = 0; y < height; ++y)
      for (int x = 0; x < width; ++x) {
        const auto at = [&](const opj_image_comp_t &c) { // 0 to 255. Colours can have fewer pixels than the light.
          const size_t row = size_t(y) * c.h / size_t(height), column = size_t(x) * c.w / size_t(width);
          const double v = c.data[row * c.w + column] + (c.sgnd ? double(1u << (c.prec - 1)) : 0);
          return v * 255 / double((1u << c.prec) - 1);
        };
        double r = at(*colours[0]), g = r, b = r;
        if (colours.size() == 3) {
          g = at(*colours[1]), b = at(*colours[2]);
          if (ycc) {
            const double light = r, blue = g - 128, red = b - 128;
            r = light + 1.402 * red, g = light - 0.344136 * blue - 0.714136 * red, b = light + 1.772 * blue;
          }
        }
        const double part = clear ? at(*clear) / 255 : 1;
        const auto on = [&](double v) { return cv::saturate_cast<uint8_t>(255 + (std::clamp(v, 0., 255.) - 255) * part); };
        out.at<cv::Vec3b>(y, x) = {on(b), on(g), on(r)};
      }
    return out;
  }

  static bool ended(const fs::path &path) {
    std::ifstream in(path, std::ios::binary);
    const int64_t size = int64_t(fs::file_size(path)), from = std::max<int64_t>(0, size - (1 << 16));
    in.seekg(from);
    std::string tail(size_t(size - from), '\0');
    in.read(tail.data(), std::streamsize(tail.size()));
    return tail.rfind("\xFF\xD9") != std::string::npos;
  }

  static cv::Mat read_tiff(const Picture &p) {
    quiet_tiff();
    const Tiff file(TIFFOpen(p.path.c_str(), "r"), TIFFClose);
    char why[1024] = "";
    if (!file || !TIFFSetDirectory(file.get(), tdir_t(p.part)))
      throw Failure("cannot read " + p.name);
    if (!TIFFRGBAImageOK(file.get(), why))
      throw Failure("cannot read " + p.name + ": " + why);
    TIFFRGBAImage image;
    if (!TIFFRGBAImageBegin(&image, file.get(), 1, why))
      throw Failure("cannot read " + p.name + ": " + why);
    const uint32_t width = image.width, height = image.height;
    const int turn = image.orientation;
    image.orientation = image.req_orientation = ORIENTATION_TOPLEFT; // libtiff cannot turn by a quarter, so this does all of it
    std::vector<uint32_t> pixels(size_t(width) * height, 0xFFFFFFFF);
    const bool whole = TIFFRGBAImageGet(&image, pixels.data(), width, height);
    TIFFRGBAImageEnd(&image);
    if (!whole)
      throw Failure("cannot read " + p.name + ": it is damaged");
    cv::Mat out(int(height), int(width), CV_8UC3);
    for (uint32_t y = 0; y < height; ++y)
      for (uint32_t x = 0; x < width; ++x) { // colours are multiplied with the alpha channel already
        const uint32_t from = pixels[size_t(y) * width + x], rest = 255 - TIFFGetA(from);
        const auto on = [&](uint32_t v) { return uint8_t(std::min(v + rest, 255u)); };
        out.at<cv::Vec3b>(int(y), int(x)) = {on(TIFFGetB(from)), on(TIFFGetG(from)), on(TIFFGetR(from))};
      }
    if (turn >= ORIENTATION_LEFTTOP && turn <= ORIENTATION_LEFTBOT)
      cv::transpose(out, out);
    // Where the first row and the first column of the file belong.
    const bool right = turn == ORIENTATION_TOPRIGHT || turn == ORIENTATION_BOTRIGHT || turn == ORIENTATION_RIGHTTOP || turn == ORIENTATION_RIGHTBOT;
    const bool bottom = turn == ORIENTATION_BOTRIGHT || turn == ORIENTATION_BOTLEFT || turn == ORIENTATION_RIGHTBOT || turn == ORIENTATION_LEFTBOT;
    if (right || bottom)
      cv::flip(out, out, right && bottom ? -1 : right ? 1 : 0);
    return out;
  }
};
