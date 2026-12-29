#include "archive.h"

#include "../page/jbig2.h"
#include "../page/jp2.h"

#include <Array.h>
#include <Dict.h>
#include <Error.h>
#include <Gfx.h>
#include <GlobalParams.h>
#include <Lexer.h>
#include <PDFDoc.h>
#include <Page.h>
#include <Parser.h>
#include <Stream.h>

extern "C" {
#include <jbig2.h>
}

#include <array>
#include <cmath>
#include <mutex>
#include <optional>
#include <string_view>

namespace {

constexpr int LARGEST = 20000; // px a side

using Matrix = std::array<double, 6>;

struct Found { // on a page
  Object paper, ink, mask;
  double ppi = 0;
  bool black = false; // whether the black pixels of the mask are the ink
};

int whole(const Dict *dict, const char *key) {
  const Object value = dict->lookup(key);
  return value.isInt() ? value.getInt() : -1;
}

bool named(const Object &value, const char *name) {
  if (value.isArray())
    return value.arrayGetLength() == 1 && value.arrayGet(0).isName(name);
  return value.isName(name);
}

bool has(const Dict *dict, const char *key) { return !dict->lookup(key).isNull(); }

bool plain_picture(const Object &image, const char *filter, const char *colours, int bits) {
  if (!image.isStream())
    return false;
  const Dict *dict = image.getStream()->getDict();
  return dict->lookup("Subtype").isName("Image") && named(dict->lookup("Filter"), filter) && dict->lookup("ColorSpace").isName(colours) && whole(dict, "BitsPerComponent") == bits &&
         !has(dict, "Mask") && !has(dict, "ImageMask") && !has(dict, "OC") && !has(dict, "F") && !has(dict, "SMaskInData") && !has(dict, "Matte") && whole(dict, "Width") > 0 &&
         whole(dict, "Height") > 0 && whole(dict, "Width") <= LARGEST && whole(dict, "Height") <= LARGEST;
}

// What a page draws, if that is only invisible text and one or two such pictures over all of it.
std::optional<Found> look(PDFDoc &doc, int index) {
  Page *page = doc.getPage(index + 1);
  if (!page || !page->isOk() || page->getRotate() || !page->getResourceDict())
    return {};
  if (const Object notes = page->getAnnotsObject(); !notes.isNull() && !(notes.isArray() && !notes.arrayGetLength()))
    return {};
  const PDFRectangle *box = page->getMediaBox();
  const double width = box->x2 - box->x1, height = box->y2 - box->y1;
  if (!(width > 0) || !(height > 0))
    return {};
  // The archive rounds the part that is shown, to 428.00 of 428.04 points.
  const PDFRectangle *shown = page->getCropBox();
  for (const double off : {shown->x1 - box->x1, shown->y1 - box->y1, shown->x2 - box->x2, shown->y2 - box->y2})
    if (!(std::abs(off) < 0.1))
      return {};
  const Object pictures = page->getResourceDict()->lookup("XObject");
  Object contents = page->getContents();
  if (!pictures.isDict() || !(contents.isStream() || contents.isArray()))
    return {};

  struct State {
    Matrix matrix{1, 0, 0, 1, 0, 0};
    int mode = 0; // of text, 3 is invisible
  } state;
  std::vector<State> saved;
  std::vector<Object> words;
  std::vector<std::pair<Object, Matrix>> drawn;
  Parser parser(doc.getXRef(), &contents, false);
  const auto number = [&](size_t i) { return words[i].isNum() ? words[i].getNum() : NAN; };
  for (int steps = 0;; ++steps) {
    Object word = parser.getObj();
    if (word.isEOF())
      break;
    if (word.isError() || steps == 1000000) // what comes after so much may draw
      return {};
    if (!word.isCmd()) {
      if (words.size() > 32)
        return {};
      words.push_back(std::move(word));
      continue;
    }
    const std::string_view name = word.getCmd();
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
      if (words.size() != 1 || !words[0].isInt())
        return {};
      state.mode = words[0].getInt();
    } else if (name == "Tj" || name == "TJ" || name == "'" || name == "\"") {
      if (state.mode != 3)
        return {};
    } else if (name == "Do") {
      if (words.size() != 1 || !words[0].isName() || drawn.size() == 2)
        return {};
      drawn.emplace_back(pictures.dictLookup(words[0].getName()), state.matrix);
    } else if (name == "BDC") {
      if (words.size() != 2 || words[0].isName("OC"))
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
  out.ink = std::move(drawn.back().first);
  if (!plain_picture(out.ink, "JPXDecode", "DeviceRGB", 8))
    return {};
  const Dict *ink = out.ink.getStream()->getDict();
  if (has(ink, "Decode"))
    return {};
  out.mask = ink->lookup("SMask");
  if (!plain_picture(out.mask, "JBIG2Decode", "DeviceGray", 1))
    return {};
  const Dict *mask = out.mask.getStream()->getDict();
  if (has(mask, "SMask"))
    return {};
  if (const Object decode = mask->lookup("Decode"); !decode.isNull()) {
    if (!decode.isArray() || decode.arrayGetLength() != 2 || !decode.arrayGet(0).isNum() || !decode.arrayGet(1).isNum())
      return {};
    const double none = decode.arrayGet(0).getNum(), all = decode.arrayGet(1).getNum();
    if (!((none == 0 && all == 1) || (none == 1 && all == 0)))
      return {};
    out.black = none == 1; // a black pixel of JBIG2 is a 0 in PDF
  }
  if (drawn.size() == 2) {
    out.paper = std::move(drawn.front().first);
    if (!plain_picture(out.paper, "JPXDecode", "DeviceRGB", 8) || has(out.paper.getStream()->getDict(), "SMask") || has(out.paper.getStream()->getDict(), "Decode"))
      return {};
  }
  const int across = whole(mask, "Width"), down = whole(mask, "Height");
  const double px = width / across, py = height / down; // points
  for (const auto &[image, m] : drawn) {
    const Matrix want = {width, 0, 0, height, box->x1, box->y1};
    for (int i = 0; i < 6; ++i)
      if (!(std::abs(m[i] - want[i]) <= std::min(px, py)))
        return {};
  }
  if (std::abs(px / py - 1) > 0.005)
    return {};
  out.ppi = 72 * across / width;
  return out;
}

std::vector<unsigned char> bytes_of(const Object &image) { return image.getStream()->getUndecodedStream()->toUnsignedChars(1 << 16, 1 << 20); }

bool read_layer(const Object &image, Layer &out) {
  const std::vector<unsigned char> file = bytes_of(image);
  try {
    jp2::Image rows(file.data(), file.size());
    const Dict *dict = image.getStream()->getDict();
    if (rows.width != whole(dict, "Width") || rows.height != whole(dict, "Height"))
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
  const Dict *dict = found.mask.getStream()->getDict();
  Object more = dict->lookup("DecodeParms");
  if (more.isArray())
    more = more.arrayGetLength() == 1 ? more.arrayGet(0) : Object();
  std::vector<unsigned char> shared;
  if (more.isDict())
    if (const Object globals = more.dictLookup("JBIG2Globals"); globals.isStream())
      shared = globals.getStream()->toUnsignedChars();
  const std::vector<unsigned char> file = bytes_of(found.mask);
  out.width = whole(dict, "Width"), out.height = whole(dict, "Height");
  const jbig2::Found kind = jbig2::page(file, out.width, out.height, found.black ? 255 : 0, found.black ? 0 : 255, out.mask);
  if (kind == jbig2::Found::DAMAGED || (kind == jbig2::Found::PAGE && shared.empty())) // jbig2dec takes a cut file for a blank page
    return kind == jbig2::Found::PAGE;
  bool sound = true;
  const auto complain = [](void *data, const char *, Jbig2Severity severity, uint32_t) {
    if (severity >= JBIG2_SEVERITY_WARNING)
      *static_cast<bool *>(data) = false;
  };
  Jbig2GlobalCtx *globals = nullptr;
  if (!shared.empty()) {
    Jbig2Ctx *context = jbig2_ctx_new(nullptr, JBIG2_OPTIONS_EMBEDDED, nullptr, complain, &sound);
    if (!context)
      return false;
    sound &= jbig2_data_in(context, shared.data(), shared.size()) >= 0;
    globals = jbig2_make_global_ctx(context);
  }
  Jbig2Ctx *context = jbig2_ctx_new(nullptr, JBIG2_OPTIONS_EMBEDDED, globals, complain, &sound);
  if (context) {
    sound &= jbig2_data_in(context, file.data(), file.size()) >= 0;
    sound &= jbig2_complete_page(context) >= 0;
    Jbig2Image *image = sound ? jbig2_page_out(context) : nullptr;
    sound &= image && int(image->width) == whole(dict, "Width") && int(image->height) == whole(dict, "Height");
    if (sound) {
      out.width = int(image->width), out.height = int(image->height);
      out.mask.resize(size_t(out.width) * out.height);
      const uint8_t flip = found.black ? 0 : 255;
      for (int y = 0; y < out.height; ++y) {
        const uint8_t *from = image->data + size_t(y) * image->stride;
        uint8_t *to = &out.mask[size_t(y) * out.width];
        for (int x = 0; x < out.width; ++x)
          to[x] = uint8_t(-(from[x >> 3] >> (7 - (x & 7)) & 1)) ^ flip;
      }
    }
    if (image)
      jbig2_release_page(context, image);
    jbig2_ctx_free(context);
  } else {
    sound = false;
  }
  if (globals)
    jbig2_global_ctx_free(globals);
  return sound;
}

} // namespace

struct Archive::Inside {
  std::unique_ptr<PDFDoc> doc;
  std::vector<std::optional<std::optional<Found>>> pages; // looked at, and of this kind
  std::optional<Found> &page(int index) {
    auto &known = pages[index];
    if (!known)
      known.emplace(look(*doc, index));
    return *known;
  }
};

Archive::Archive(const std::string &path) : in_(new Inside) {
  static std::once_flag once;
  std::call_once(once, [] {
    globalParams = std::make_unique<GlobalParams>();
    globalParams->setErrQuiet(true);
  });
  in_->doc = std::make_unique<PDFDoc>(std::make_unique<GooString>(path));
  if (in_->doc->isOk() && !in_->doc->isEncrypted())
    in_->pages.resize(size_t(std::max(in_->doc->getNumPages(), 0)));
}
Archive::~Archive() = default;
int Archive::count() const { return int(in_->pages.size()); }

double Archive::ppi(int index) {
  const auto &page = in_->page(index);
  return page ? page->ppi : 0;
}

std::pair<int, int> Archive::size(int index) {
  const auto &page = in_->page(index);
  if (!page)
    return {0, 0};
  const Dict *mask = page->mask.getStream()->getDict();
  return {whole(mask, "Width"), whole(mask, "Height")};
}

bool Archive::read(int index, ArchivePage &out) {
  const auto &page = in_->page(index);
  out = {};
  const auto fits = [&](const Layer &layer) { return layer.width <= out.width && layer.height <= out.height; };
  return page && read_mask(*page, out) && read_layer(page->ink, out.ink) && fits(out.ink) && (page->paper.isNull() || (read_layer(page->paper, out.paper) && fits(out.paper)));
}
