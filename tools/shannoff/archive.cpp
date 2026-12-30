#include "archive.h"

#include "../page/jbig2.h"
#include "../page/jp2.h"
#include "../page/pdf.h"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <string_view>

namespace {

constexpr int LARGEST = 20000; // px a side

using Matrix = std::array<double, 6>;

using pdf::Value;

struct Rectangle {
  double x1 = 0, y1 = 0, x2 = 0, y2 = 0;
};

struct Found { // on a page
  Value paper, ink, mask;
  std::string shared; // letters of many masks
  Matrix paper_at{}, ink_at{}; // where they are drawn, in points
  Rectangle shown;             // the part of the page that readers show
  double ppi = 0;
  bool black = false; // whether the black pixels of the mask are the ink
};

int whole(const Value &dict, const char *key) { // of a picture: these are never references in files of the archive
  const auto found = dict.dict.find(key);
  return found != dict.dict.end() && found->second.kind == Value::WHOLE && std::abs(found->second.number) < 1e9 ? int(found->second.number) : -1;
}

bool named(const Value &value, const char *name) { return value.is_name(name) || (value.kind == Value::LIST && value.list.size() == 1 && value.list[0].is_name(name)); }

bool has(const pdf::File &file, const Value &dict, const char *key) { return file.in(dict, key).kind != Value::NOTHING; }

bool plain_picture(const pdf::File &file, const Value &image, const char *filter, const char *colours, int bits) {
  if (image.kind != Value::STREAM)
    return false;
  for (const char *key : {"Mask", "ImageMask", "OC", "F", "SMaskInData", "Matte"})
    if (has(file, image, key))
      return false;
  return file.in(image, "Subtype").is_name("Image") && named(file.in(image, "Filter"), filter) && file.in(image, "ColorSpace").is_name(colours) && whole(image, "BitsPerComponent") == bits &&
         whole(image, "Width") > 0 && whole(image, "Height") > 0 && whole(image, "Width") <= LARGEST && whole(image, "Height") <= LARGEST;
}

// A number as pdftoppm has it: its digits added one by one, so that 438.48 is a hair less. Many pictures end
// exactly where a pixel does, and then the last bit decides whether they touch the next one.
double summed(const Value &value) {
  double out = 0, place = 0;
  for (const char c : value.text)
    if (c == '.')
      place = 1;
    else if (c >= '0' && c <= '9')
      place ? out += (place *= 0.1) * (c - '0') : out = out * 10 + (c - '0');
  return value.text.starts_with('-') ? -out : out;
}

std::optional<Rectangle> rectangle(const pdf::File &file, const Value &from) {
  if (from.kind != Value::LIST || from.list.size() != 4)
    return {};
  double at[4];
  for (int i = 0; i < 4; ++i) {
    const Value v = file.follow(from.list[size_t(i)]);
    if (!v.is_number())
      return {};
    at[i] = summed(v);
  }
  return Rectangle{std::min(at[0], at[2]), std::min(at[1], at[3]), std::max(at[0], at[2]), std::max(at[1], at[3])};
}

// What a page draws, if that is only invisible text and one or two such pictures over all of it.
std::optional<Found> look(const pdf::File &file, int index) {
  const pdf::File::Page &page = file.page(index);
  const Value resources = file.meaning(page.resources), rotate = file.meaning(page.rotate), media = file.meaning(page.media), crop = file.meaning(page.crop), dict = file.meaning(page.dict);
  if (!resources.has_dict() || (rotate.kind != Value::NOTHING && !(rotate.is_number() && rotate.number == 0)))
    return {};
  if (const Value notes = file.in(dict, "Annots"); notes.kind != Value::NOTHING && !(notes.kind == Value::LIST && notes.list.empty()))
    return {};
  const std::optional<Rectangle> box = rectangle(file, media), shown = crop.kind == Value::NOTHING ? box : rectangle(file, crop);
  if (!box || !shown)
    return {};
  const double width = box->x2 - box->x1, height = box->y2 - box->y1;
  if (!(width > 0) || !(height > 0))
    return {};
  // The archive rounds the part that is shown, to 428.00 of 428.04 points.
  for (const double off : {shown->x1 - box->x1, shown->y1 - box->y1, shown->x2 - box->x2, shown->y2 - box->y2})
    if (!(std::abs(off) < 0.1))
      return {};
  const Value pictures = file.in(resources, "XObject"), contents = file.in(dict, "Contents");
  if (!pictures.has_dict() || (contents.kind != Value::STREAM && contents.kind != Value::LIST))
    return {};
  constexpr size_t LONGEST = 1 << 26;
  std::string script;
  if (contents.kind == Value::STREAM)
    script = file.bytes(contents, LONGEST);
  else
    for (const Value &part : contents.list) // the same stream may be named again and again
      if (script += file.bytes(file.follow(part), LONGEST) + "\n"; script.size() > LONGEST)
        return {};

  struct State {
    Matrix matrix{1, 0, 0, 1, 0, 0};
    int mode = 0; // of text, 3 is invisible
  } state;
  std::vector<State> saved;
  std::vector<Value> words;
  std::vector<std::pair<Value, Matrix>> drawn;
  pdf::Lexer lexer(script);
  const auto number = [&](size_t i) { return words[i].is_number() ? summed(words[i]) : NAN; };
  for (int steps = 0;; ++steps) {
    Value word = lexer.next(false);
    if (word.kind == Value::END)
      break;
    if (steps == 1000000) // what comes after so much may draw
      return {};
    if (word.kind != Value::COMMAND) {
      if (words.size() > 32)
        return {};
      words.push_back(std::move(word));
      continue;
    }
    const std::string_view name = word.text;
    if (name == "q") {
      if (saved.size() > 100)
        return {};
      saved.push_back(state);
    } else if (name == "Q") {
      if (saved.empty())
        return {};
      state = saved.back(), saved.pop_back();
    } else if (name == "cm") {
      if (words.size() != 6)
        return {};
      Matrix m, o = state.matrix;
      for (int i = 0; i < 6; ++i)
        m[i] = number(i);
      state.matrix = {m[0] * o[0] + m[1] * o[2], m[0] * o[1] + m[1] * o[3], m[2] * o[0] + m[3] * o[2], m[2] * o[1] + m[3] * o[3], m[4] * o[0] + m[5] * o[2] + o[4], m[4] * o[1] + m[5] * o[3] + o[5]};
    } else if (name == "Tr") {
      if (words.size() != 1 || words[0].kind != Value::WHOLE)
        return {};
      state.mode = int(std::clamp(words[0].number, -1.0, 9.0));
    } else if (name == "Tj" || name == "TJ" || name == "'" || name == "\"") {
      if (state.mode != 3)
        return {};
    } else if (name == "Do") {
      if (words.size() != 1 || words[0].kind != Value::NAME || drawn.size() == 2)
        return {};
      drawn.emplace_back(file.in(pictures, words[0].text), state.matrix);
    } else if (name == "BDC") {
      if (words.size() != 2 || words[0].is_name("OC"))
        return {};
    } else {
      bool harmless = false;
      for (const char *known : {"BT", "ET", "Tf", "Td", "TD", "Tm", "T*", "Tz", "Tc", "Tw", "TL", "Ts", "BMC", "EMC"})
        harmless |= name == known;
      if (!harmless)
        return {};
    }
    words.clear();
  }
  if (drawn.empty())
    return {};

  Found out;
  out.ink = std::move(drawn.back().first), out.ink_at = drawn.back().second, out.paper_at = drawn.front().second;
  out.shown = {std::max(shown->x1, box->x1), std::max(shown->y1, box->y1), std::min(shown->x2, box->x2), std::min(shown->y2, box->y2)};
  if (!plain_picture(file, out.ink, "JPXDecode", "DeviceRGB", 8) || has(file, out.ink, "Decode"))
    return {};
  out.mask = file.in(out.ink, "SMask");
  if (!plain_picture(file, out.mask, "JBIG2Decode", "DeviceGray", 1) || has(file, out.mask, "SMask"))
    return {};
  if (const Value decode = file.in(out.mask, "Decode"); decode.kind != Value::NOTHING) {
    if (decode.kind != Value::LIST || decode.list.size() != 2 || !decode.list[0].is_number() || !decode.list[1].is_number())
      return {};
    const double none = decode.list[0].number, all = decode.list[1].number;
    if (!((none == 0 && all == 1) || (none == 1 && all == 0)))
      return {};
    out.black = none == 1; // a black pixel of JBIG2 is a 0 in PDF
  }
  if (Value more = file.in(out.mask, "DecodeParms"); more.kind != Value::NOTHING) {
    if (more.kind == Value::LIST)
      more = more.list.size() == 1 ? file.follow(more.list[0]) : Value();
    if (const Value shared = file.in(more, "JBIG2Globals"); shared.kind != Value::NOTHING)
      out.shared = file.bytes(shared);
  }
  if (drawn.size() == 2) {
    out.paper = std::move(drawn.front().first);
    if (!plain_picture(file, out.paper, "JPXDecode", "DeviceRGB", 8) || has(file, out.paper, "SMask") || has(file, out.paper, "Decode"))
      return {};
  }
  const int across = whole(out.mask, "Width"), down = whole(out.mask, "Height");
  const double px = width / across, py = height / down; // points
  for (const auto &[image, m] : drawn) {
    const Matrix want = {width, 0, 0, height, box->x1, box->y1};
    for (int i = 0; i < 6; ++i)
      if (!(std::abs(m[i] - want[i]) <= std::min(px, py) * 1.001)) // a pixel, and it often is one exactly
        return {};
  }
  if (std::abs(px / py - 1) > 0.005)
    return {};
  out.ppi = 72 * across / width;
  return out;
}

const uint8_t *start_of(const Value &image) { return reinterpret_cast<const uint8_t *>(image.data.data()); }

bool read_layer(const Value &image, Layer &out) {
  try {
    jp2::Image rows(start_of(image), image.data.size());
    if (rows.width != whole(image, "Width") || rows.height != whole(image, "Height"))
      return false;
    out.width = rows.width, out.height = rows.height;
    out.at.resize(size_t(out.width) * out.height);
    std::vector<uint8_t> row(size_t(out.width) * 3 + 64);
    for (int y = 0; y < out.height; ++y) {
      rows.next(row.data());
      uint8_t *to = &out.at[size_t(y) * out.width];
      for (int x = 0; x < out.width; ++x) // as OpenCV weighs them
        to[x] = uint8_t((row[3 * x] * 4899 + row[3 * x + 1] * 9617 + row[3 * x + 2] * 1868 + 8192) >> 14);
    }
    return true;
  } catch (const jp2::Unsupported &) {
    return false;
  }
}

bool read_mask(const Found &found, ArchivePage &out) {
  const std::vector<uint8_t> file(start_of(found.mask), start_of(found.mask) + found.mask.data.size());
  out.width = whole(found.mask, "Width"), out.height = whole(found.mask, "Height");
  const uint8_t black = found.black ? 255 : 0, white = found.black ? 0 : 255;
  jbig2::Found kind = found.shared.empty() ? jbig2::page(file, out.width, out.height, black, white, out.mask) : jbig2::Found::OTHER;
  if (kind == jbig2::Found::OTHER)
    kind = jbig2::any_page(found.shared, file, out.width, out.height, black, white, out.mask);
  return kind == jbig2::Found::PAGE;
}

// Rows or columns of the page, and between which two of a picture each one lies.
struct Steps {
  int from = 0, to = 0; // the first of the page that the picture covers, and the one after the last
  std::vector<int> first, second;
  std::vector<double> part; // of the way from the first to the second
};

// A picture of <count> pixels that is drawn from <start> to <end> on a page of <size> pixels. A pixel
// that is only touched belongs to the picture, so that it is stretched a little.
// The numbers add up step by step as they do in pdftoppm: products would give another last bit.
bool steps(int count, double start, double end, int size, double most, Steps &out) {
  if (!(start > -4) || !(end < size + 4.0) || !(end > start))
    return false;
  const int first = int(std::floor(start)), wide = int(std::floor(end)) + 1 - first;
  if (wide < count || wide > most * count) // smaller, or larger with hard edges: not seen in the archive
    return false;
  out.from = std::max(first, 0), out.to = std::min(first + wide, size);
  out.first.assign(size_t(size), 0), out.second.assign(size_t(size), 0), out.part.assign(size_t(size), 0);
  const double step = double(count) / wide;
  double at = 0;
  for (int i = first; i < first + wide; ++i, at += step)
    if (i >= 0 && i < size) {
      const int below = std::min(int(at), count - 1);
      out.first[size_t(i)] = below, out.second[size_t(i)] = std::min(below + 1, count - 1), out.part[size_t(i)] = at - std::floor(at);
    }
  return true;
}

inline uint8_t between(uint8_t a, uint8_t b, double part) { return uint8_t(int(a * (1 - part) + b * part)); }

// The same for <count> values, eight at a time.
void between(const uint8_t *a, const uint8_t *b, double part, uint8_t *to, int count) {
  const __m256d second = _mm256_set1_pd(part), first = _mm256_set1_pd(1 - part);
  const auto four = [&](__m128i x, __m128i y) { return _mm256_cvttpd_epi32(_mm256_add_pd(_mm256_mul_pd(_mm256_cvtepi32_pd(x), first), _mm256_mul_pd(_mm256_cvtepi32_pd(y), second))); };
  int i = 0;
  for (; i + 8 <= count; i += 8) {
    const __m128i x = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(a + i)), y = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(b + i));
    const __m128i low = four(_mm_cvtepu8_epi32(x), _mm_cvtepu8_epi32(y)), high = four(_mm_cvtepu8_epi32(_mm_srli_si128(x, 4)), _mm_cvtepu8_epi32(_mm_srli_si128(y, 4)));
    const __m128i words = _mm_packus_epi32(low, high);
    _mm_storel_epi64(reinterpret_cast<__m128i *>(to + i), _mm_packus_epi16(words, words));
  }
  for (; i < count; ++i)
    to[i] = between(a[i], b[i], part);
}

// The two rows of a picture that a row of the page lies between. They are asked for in order.
template <class Next> class Pairs {
public:
  Pairs(const Steps &down, size_t size, Next next) : down_(down), next_(std::move(next)) {
    for (auto &row : rows_)
      row.resize(size);
  }
  void at(int y, const uint8_t *&a, const uint8_t *&b) {
    for (; have_ < down_.second[size_t(y)]; ++have_) {
      std::swap(rows_[0], rows_[1]);
      next_(rows_[1].data());
    }
    b = rows_[1].data(), a = down_.first[size_t(y)] == have_ ? b : rows_[0].data();
  }

private:
  const Steps &down_;
  int have_ = -1;
  Next next_;
  std::vector<uint8_t> rows_[2];
};

} // namespace

struct Archive::Inside {
  std::unique_ptr<pdf::File> file;
  std::vector<std::optional<std::optional<Found>>> pages; // looked at, and of this kind
  std::optional<Found> none;
  std::optional<Found> &page(int index) {
    if (index < 0 || size_t(index) >= pages.size())
      return none;
    auto &known = pages[size_t(index)];
    if (!known)
      try {
        known.emplace(look(*file, index));
      } catch (const pdf::Unsupported &) {
        known.emplace();
      }
    return *known;
  }
};

Archive::Archive(const std::string &path) : in_(new Inside) {
  try {
    in_->file = std::make_unique<pdf::File>(path);
    in_->pages.resize(size_t(in_->file->count()));
  } catch (const pdf::Unsupported &) { // all pages go to the renderer
  }
}
Archive::~Archive() = default;
int Archive::count() const { return int(in_->pages.size()); }

double Archive::ppi(int index) {
  const auto &page = in_->page(index);
  return page ? page->ppi : 0;
}

int Archive::listed_ppi(int index) {
  const auto &page = in_->page(index);
  if (!page)
    return 0;
  std::pair<int64_t, int> most{0, 0}; // pixels, and those to the inch
  const auto add = [&](const Value &image, const Matrix &m) {
    most = std::max(most, {int64_t(whole(image, "Width")) * whole(image, "Height"), int(whole(image, "Width") * 72 / m[0] + 0.5)});
  };
  add(page->ink, page->ink_at), add(page->mask, page->ink_at);
  if (page->paper.kind != Value::NOTHING)
    add(page->paper, page->paper_at);
  return most.second;
}

std::pair<int, int> Archive::size(int index) {
  const auto &page = in_->page(index);
  return page ? std::pair(whole(page->mask, "Width"), whole(page->mask, "Height")) : std::pair(0, 0);
}

bool Archive::read(int index, ArchivePage &out) {
  const auto &page = in_->page(index);
  out = {};
  const auto fits = [&](const Layer &layer) { return layer.width <= out.width && layer.height <= out.height; };
  return page && read_mask(*page, out) && read_layer(page->ink, out.ink) && fits(out.ink) && (page->paper.kind == Value::NOTHING || (read_layer(page->paper, out.paper) && fits(out.paper)));
}

bool Archive::draw(int index, int ppi, DrawnPage &out) {
  const auto &page = in_->page(index);
  if (!page)
    return false;
  const double scale = ppi / 72.0;
  const Rectangle &shown = page->shown;
  const double width = std::ceil((shown.x2 - shown.x1) * ppi / 72), height = std::ceil((shown.y2 - shown.y1) * ppi / 72);
  if (!(width >= 1) || !(height >= 1) || width > LARGEST || height > LARGEST)
    return false;
  out.width = int(width), out.height = int(height);
  const auto place = [&](const Value &image, const Matrix &m, double most, Steps &across, Steps &down) {
    const double left = m[4] * scale - shown.x1 * scale, bottom = shown.y2 * scale - m[5] * scale;
    return !m[1] && !m[2] && steps(whole(image, "Width"), left, m[0] * scale + left, out.width, most, across) && steps(whole(image, "Height"), bottom - m[3] * scale, bottom, out.height, most, down);
  };
  const int columns = whole(page->mask, "Width"), rows = whole(page->mask, "Height");
  Steps across, down, paper_across, paper_down;
  if (whole(page->ink, "Width") != columns || whole(page->ink, "Height") != rows || !place(page->ink, page->ink_at, 1.5, across, down))
    return false;
  // Ink on bare white, beside the paper, comes out one lighter or darker there, so such pages are left to it.
  if (page->paper.kind == Value::NOTHING || !place(page->paper, page->paper_at, 3.9, paper_across, paper_down) || paper_across.from || paper_across.to < out.width || paper_down.from || paper_down.to < out.height)
    return false;
  ArchivePage shape;
  if (!read_mask(*page, shape))
    return false;
  try {
    const auto open = [](const Value &image) {
      auto rows = std::make_unique<jp2::Image>(start_of(image), image.data.size());
      if (rows->width != whole(image, "Width") || rows->height != whole(image, "Height"))
        throw jp2::Unsupported();
      return rows;
    };
    const size_t line = size_t(out.width) * 3;
    out.at.resize(line * size_t(out.height));
    {
      const auto sheet = open(page->paper);
      std::vector<uint8_t> row(size_t(sheet->width) * 3 + 64);
      const Steps &x = paper_across;
      Pairs pairs(paper_down, line, [&](uint8_t *to) {
        sheet->next(row.data());
        for (int i = x.from; i < x.to; ++i)
          for (int c = 0; c < 3; ++c)
            to[3 * i + c] = between(row[size_t(3 * x.first[size_t(i)] + c)], row[size_t(3 * x.second[size_t(i)] + c)], x.part[size_t(i)]);
      });
      for (int y = paper_down.from; y < paper_down.to; ++y) {
        const uint8_t *a, *b;
        pairs.at(y, a, b);
        between(a + 3 * x.from, b + 3 * x.from, paper_down.part[size_t(y)], &out.at[size_t(y) * line + size_t(3 * x.from)], 3 * (x.to - x.from));
      }
    }
    // The ink is worked out only where its mask is not empty, which is a small part of a page.
    const auto colours = open(page->ink);
    Pairs inks(down, size_t(columns) * 3 + 64, [&](uint8_t *to) { colours->next(to); });
    for (int y = down.from; y < down.to; ++y) {
      const uint8_t *a, *b;
      inks.at(y, a, b);
      const uint8_t *c = &shape.mask[size_t(down.first[size_t(y)]) * size_t(columns)], *d = &shape.mask[size_t(down.second[size_t(y)]) * size_t(columns)];
      const double part = down.part[size_t(y)];
      uint8_t *to = &out.at[size_t(y) * line];
      for (int start = across.from, end; start < across.to; start = end) {
        end = std::min(start + 32, across.to);
        const int first = across.first[size_t(start)], last = across.second[size_t(end - 1)];
        uint8_t some = 0;
        for (int x = first; x <= last; ++x)
          some |= c[x] | d[x];
        if (!some)
          continue;
        for (int x = start; x < end; ++x) {
          const int l = across.first[size_t(x)], r = across.second[size_t(x)];
          if (!(c[l] | c[r] | d[l] | d[r]))
            continue;
          const double way = across.part[size_t(x)];
          const int full = between(between(c[l], c[r], way), between(d[l], d[r], way), part);
          if (full)
            for (int i = 0; i < 3; ++i) {
              uint8_t &at = to[3 * x + i];
              at = uint8_t((full * between(between(a[3 * l + i], a[3 * r + i], way), between(b[3 * l + i], b[3 * r + i], way), part) + (255 - full) * at) / 255);
            }
        }
      }
    }
    return true;
  } catch (const jp2::Unsupported &) {
    return false;
  }
}
