// Reads the kinds of JBIG2 pages (ITU-T T.88) that are common in PDF files: arithmetic coded pictures (6.2), and
// dictionaries of letters (6.5) with the places where they stand (6.4). A page that is one picture with the first
// template goes a way of its own, several times as fast, as paper is not decoded pixel by pixel (in these files it
// often is what is black). Huffman codes and halftones are left to the renderer.
#pragma once

#include "jp2.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string_view>
#include <vector>

namespace jbig2 {

// The arithmetic decoder. One table entry holds the state and the likelier pixel.
class Decoder {
public:
  Decoder(const uint8_t *at, const uint8_t *end) : at_(at), end_(end) {
    c_ = uint32_t(byte(0)) << 16;
    fill();
    c_ <<= 7, count_ -= 7, a_ = 0x8000;
    sound_ = c_ >> 16 < a_;
  }
  int bit(uint8_t &state) {
    const jp2::State &s = jp2::STATES[state >> 1];
    const uint32_t q = s.odds;
    int out = state & 1;
    a_ -= q;
    if (c_ >> 16 < q) {
      const bool likely = a_ < q;
      a_ = q;
      out = turn(state, s, likely);
    } else {
      c_ -= q << 16;
      if (a_ & 0x8000)
        return out;
      out = turn(state, s, a_ >= q);
    }
    renew();
    return out;
  }
  // How many of the next <most> pixels of one context are <pixel> for sure, and takes these.
  int run(uint8_t state, int pixel, int most) {
    if ((state & 1) != pixel)
      return 0;
    const uint32_t q = jp2::STATES[state >> 1].odds;
    const int n = int(std::min({uint32_t(most), (a_ - 0x8000) / q, (c_ >> 16) / q}));
    a_ -= n * q, c_ -= (n * q) << 16;
    return n;
  }
  // Whether it stands at the marker that ends the data. Damaged data ends elsewhere.
  bool finished() const { return sound_ && end_ - at_ >= 1 && end_ - at_ <= 3 && end_[-2] == 0xFF && end_[-1] == 0xAC; }

private:
  static int turn(uint8_t &state, const jp2::State &s, bool likely) {
    const int more = state & 1;
    if (likely) {
      state = uint8_t(s.next_likely << 1 | more);
      return more;
    }
    state = uint8_t(s.next_other << 1 | (more ^ s.turn));
    return 1 - more;
  }
  void renew() {
    do {
      if (!count_)
        fill();
      a_ <<= 1, c_ <<= 1, --count_;
    } while (!(a_ & 0x8000));
  }
  uint8_t byte(int i) const { return end_ - at_ > i ? at_[i] : 0xFF; }
  void fill() {
    if (byte(0) == 0xFF) {
      if (byte(1) > 0x8F)
        c_ += 0xFF00, count_ = 8;
      else
        ++at_, c_ += uint32_t(byte(0)) << 9, count_ = 7;
    } else {
      ++at_, c_ += uint32_t(byte(0)) << 8, count_ = 8;
    }
    sound_ &= c_ >> 16 < a_;
  }
  const uint8_t *at_, *end_;
  uint32_t c_ = 0, a_ = 0;
  int count_ = 0;
  bool sound_ = true; // no coder writes a number beyond its interval, and readers differ in what they make of it
};

inline constexpr int8_t USUAL[8] = {3, -1, -3, -1, 2, -2, -2, -2}; // where the four movable pixels of the first template are

enum class Found { OTHER, DAMAGED, PAGE };

// Reads a page of that kind, one byte for each pixel, <black> or <white>. Damage shows in
// pages of other kinds too, as far as it is one of segments that are cut or do not add up.
// A picture with the first template and its movable pixels where they usually are. The states are all 0 before.
inline void usual_picture(Decoder &decoder, std::vector<uint8_t> &states, bool typical, int width, int height, uint8_t black, uint8_t white, std::vector<uint8_t> &out) {
  if (width <= 0 || height <= 0)
    return;
  constexpr int LEFT = 8, ROOM = LEFT + 8;
  std::vector<uint8_t> lines(size_t(width + ROOM) * 3); // of zeros and ones, with blank margins
  uint8_t *two = lines.data() + LEFT, *one = two + width + ROOM, *row = one + width + ROOM;
  out.resize(size_t(width) * height);
  bool same = false;
  for (int y = 0; y < height; ++y) {
    if (typical)
      same ^= bool(decoder.bit(states[0x9B25]));
    if (same) {
      std::memcpy(row, one, width);
    } else {
      std::memset(row, 0, width);
      // The first pixels from <from> on in a row above that are not <pixel>. Margins are 0.
      const auto other = [&](const uint8_t *line, int from, int pixel) {
        const void *found = from < width ? std::memchr(line + from, !pixel, width - from) : nullptr;
        return found ? int(static_cast<const uint8_t *>(found) - line) : pixel ? std::max(from, width) : width + ROOM;
      };
      int end_two[2] = {0, 0}, end_one[2] = {0, 0}; // for each pixel
      uint32_t a = two[0] << 1 | two[1], b = one[0] << 2 | one[1] << 1 | one[2], c = 0; // the pixels around x, less the last of each row
      for (int x = 0; x < width; ++x) {
        a = (a << 1 | two[x + 2]) & 31, b = (b << 1 | one[x + 3]) & 127;
        const uint32_t context = a << 11 | b << 4 | c;
        if (!context || context == 0xFFFF) { // paper, or inside of ink
          const int same_as = context & 1;
          if (end_two[same_as] < x + 3)
            end_two[same_as] = other(two, x + 3, same_as);
          if (end_one[same_as] < x + 4)
            end_one[same_as] = other(one, x + 4, same_as);
          // Up to there the context stays the same as long as the pixels do.
          const int run = decoder.run(states[context], same_as, std::min({end_two[same_as] - 2, end_one[same_as] - 3, width}) - x);
          if (run) {
            if (same_as)
              std::memset(row + x, 1, run);
            x += run - 1; // a, b and c stay as they are
            continue;
          }
        }
        const int pixel = decoder.bit(states[context]);
        row[x] = uint8_t(pixel), c = (c << 1 | pixel) & 15;
      }
    }
    uint8_t *to = &out[size_t(y) * width];
    const uint8_t change = black ^ white;
    for (int x = 0; x < width; ++x)
      to[x] = (uint8_t(-row[x]) & change) ^ white;
    uint8_t *const oldest = two;
    two = one, one = row, row = oldest;
  }
}

// ---- letters and their places ----

struct Glyph { // a byte for each pixel, from the top
  int width = 0, height = 0;
  std::vector<uint8_t> at;
};

struct Refused {}; // a kind that is not known here
struct Damaged {};

// Integers of Annex A. Each kind has contexts of its own.
class Numbers {
public:
  // False for the value that stands for an end.
  bool next(Decoder &from, int &out) {
    uint32_t before = 1;
    const auto bit = [&] {
      const int b = from.bit(states_[before]);
      before = before < 256 ? before << 1 | uint32_t(b) : ((before << 1 | uint32_t(b)) & 511) | 256;
      return b;
    };
    const int minus = bit();
    static constexpr struct {
      int bits, base;
    } RANGES[6] = {{2, 0}, {4, 4}, {6, 20}, {8, 84}, {12, 340}, {32, 4436}};
    int range = 0;
    while (range < 5 && bit())
      ++range;
    int64_t value = 0;
    for (int i = 0; i < RANGES[range].bits; ++i)
      value = value << 1 | bit();
    value += RANGES[range].base;
    if (minus && !value)
      return false;
    if (value > 1 << 24)
      throw Damaged();
    out = int(minus ? -value : value);
    return true;
  }
  int must(Decoder &from) {
    int out = 0;
    if (!next(from, out))
      throw Damaged();
    return out;
  }

private:
  std::array<uint8_t, 512> states_{};
};

// A letter that is another one with some pixels changed (6.3), with the first template.
struct Refinement {
  int8_t moved[4] = {-1, -1, -1, -1};
  std::vector<uint8_t> states = std::vector<uint8_t>(1 << 13);

  void read(Decoder &from, const Glyph &old, int dx, int dy, Glyph &out) {
    const int w = out.width, h = out.height;
    out.at.assign(size_t(w) * h, 0);
    const auto now = [&](int x, int y) { return x < 0 || y < 0 || x >= w || y >= h ? 0u : uint32_t(out.at[size_t(y) * w + x]); };
    const auto was = [&](int x, int y) { return x < 0 || y < 0 || x >= old.width || y >= old.height ? 0u : uint32_t(old.at[size_t(y) * old.width + x]); };
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        const int u = x - dx, v = y - dy;
        const uint32_t c = now(x - 1, y) | now(x + 1, y - 1) << 1 | now(x, y - 1) << 2 | was(u, v - 1) << 3 | was(u - 1, v) << 4 | was(u, v) << 5 | was(u + 1, v) << 6 | was(u, v + 1) << 7 | was(u + 1, v + 1) << 8 |
                           now(x + moved[0], y + moved[1]) << 9 | was(u + 1, v - 1) << 10 | was(u - 1, v + 1) << 11 | was(u + moved[2], v + moved[3]) << 12;
        out.at[size_t(y) * w + x] = uint8_t(from.bit(states[c]));
      }
  }
};

using Letter = std::shared_ptr<const Glyph>;

// Letters set side by side (6.4). Without Huffman codes and columns.
struct Setting {
  bool refined = false;
  int strips = 1, corner = 1, how = 0; // 0 adds ink, 2 turns it over; corners: 0 left below, 1 left above, 2 right below, 3 right above
  int bits = 0;                                  // of the number of a letter
  Refinement refinement;
  std::vector<uint8_t> names;
  Numbers tops, firsts, steps, within, whether, wider, higher, across, down;

  uint32_t name(Decoder &from) {
    uint32_t out = 1;
    for (int i = 0; i < bits; ++i)
      out = out << 1 | uint32_t(from.bit(names[out]));
    return out - (1u << bits);
  }

  template <class Spend> void read(Decoder &from, uint32_t count, const std::vector<Letter> &all, Glyph &out, const Spend &spend) {
    out.at.assign(size_t(out.width) * out.height, 0);
    int64_t top = -int64_t(tops.must(from)) * strips, first = 0;
    for (uint32_t done = 0; done < count;) {
      top += int64_t(tops.must(from)) * strips;
      first += firsts.must(from);
      int64_t x = first;
      for (int step = 0;; x += step) {
        const int64_t y = top + (strips > 1 ? within.must(from) : 0);
        const uint32_t which = name(from);
        if (which >= all.size() || done == count || std::abs(x) > 1 << 20 || std::abs(y) > 1 << 20)
          throw Damaged();
        ++done;
        const Glyph *glyph = all[which].get();
        Glyph changed;
        if (refined && whether.must(from)) {
          const int rw = wider.must(from), rh = higher.must(from), rx = across.must(from), ry = down.must(from);
          changed.width = glyph->width + rw, changed.height = glyph->height + rh;
          if (changed.width < 0 || changed.height < 0 || changed.width > 65535 || changed.height > 65535)
            throw Damaged();
          spend(int64_t(changed.width) * changed.height + 64);
          refinement.read(from, *glyph, (rw >> 1) + rx, (rh >> 1) + ry, changed);
          glyph = &changed;
        }
        spend(int64_t(glyph->width) * glyph->height + 64);
        if (corner > 1)
          x += glyph->width - 1;
        put(*glyph, out, int(x) - (corner > 1 ? glyph->width - 1 : 0), int(y) - (corner & 1 ? 0 : glyph->height - 1), how);
        if (corner < 2)
          x += glyph->width - 1;
        if (!steps.next(from, step))
          break;
      }
    }
  }

  static void put(const Glyph &glyph, Glyph &out, int left, int top, int how) {
    const int a = std::max(0, -left), b = std::min(glyph.width, out.width - left);
    for (int y = std::max(0, -top); y < std::min(glyph.height, out.height - top); ++y) {
      const uint8_t *from = glyph.at.data() + size_t(y) * glyph.width;
      uint8_t *to = out.at.data() + size_t(top + y) * out.width + left;
      if (how == 2)
        for (int x = a; x < b; ++x)
          to[x] ^= from[x];
      else
        for (int x = a; x < b; ++x)
          to[x] |= from[x];
    }
  }
};

class Pages {
public:
  Glyph page;

  // Everything in <file>. The dictionaries that many pages share come first.
  void read(const uint8_t *file, size_t size) {
    for (size_t at = 0; at < size;) {
      Input in{file, at, size};
      const uint32_t name = in.number(4);
      const int flags = int(in.number(1));
      uint32_t refers = in.number(1);
      if (refers >> 5 == 7)
        --in.at, refers = in.number(4) & 0x1FFFFFFF, in.skip((size_t(refers) + 8) / 8);
      else
        refers >>= 5;
      if (refers > 4096)
        throw Damaged();
      std::vector<uint32_t> others(refers);
      for (uint32_t &other : others)
        other = in.number(name <= 256 ? 1 : name <= 65536 ? 2 : 4);
      in.number(flags & 64 ? 4 : 1);
      const size_t length = in.number(4);
      if (length == 0xFFFFFFFF)
        throw Refused();
      if (length > size - in.at)
        throw Damaged();
      in.end = at = in.at + length;
      switch (flags & 63) {
      case 0:
        dictionary(in, name, others);
        break;
      case 6:
      case 7:
        text(in, others);
        break;
      case 38:
      case 39:
        picture(in);
        break;
      case 48: {
        if (page.width)
          throw Refused();
        const uint32_t w = in.number(4), h = in.number(4);
        in.skip(8);
        if (!w || !h || w > 20000 || h > 20000 || in.number(1) & 4)
          throw Refused();
        page = {int(w), int(h), std::vector<uint8_t>(size_t(w) * h)};
      } break;
      case 49:
      case 51:
      case 52:
      case 62:
        break;
      default:
        throw Refused();
      }
    }
  }

private:
  struct Input {
    const uint8_t *file;
    size_t at, end;
    void skip(size_t n) {
      if (n > end - at)
        throw Damaged();
      at += n;
    }
    uint32_t number(int bytes) {
      const size_t from = at;
      skip(size_t(bytes));
      uint32_t out = 0;
      for (int i = 0; i < bytes; ++i)
        out = out << 8 | file[from + i];
      return out;
    }
    Decoder rest() const { return Decoder(file + at, file + end); }
  };

  static constexpr int64_t MOST = int64_t(1) << 28; // pixels to decode or to draw, so that a small file cannot take for ever
  int64_t spent_ = 0;
  void spend(int64_t pixels) {
    if ((spent_ += pixels) > MOST)
      throw Refused();
  }

  // Where the movable pixels of a picture are.
  static void usual(Input &in) {
    for (const int8_t at : USUAL)
      if (int8_t(in.number(1)) != at)
        throw Refused();
  }

  static void check(const Decoder &from) {
    if (!from.finished())
      throw Damaged();
  }

  static int bits_for(size_t count) {
    int bits = 0;
    while (size_t(1) << bits < count)
      ++bits;
    return bits;
  }

  static void movable(Input &in, Refinement &how) {
    for (int8_t &at : how.moved)
      at = int8_t(in.number(1));
    if (how.moved[1] > 0 || (how.moved[1] == 0 && how.moved[0] >= 0))
      throw Damaged();
  }

  void dictionary(Input &in, uint32_t name, const std::vector<uint32_t> &others) {
    const uint32_t flags = in.number(2);
    if (flags & ~2u) // Huffman, contexts of another dictionary, or another template
      throw Refused();
    usual(in);
    std::vector<uint8_t> states(1 << 16);
    const bool refined = flags & 2;
    Setting parts; // for letters made of another one
    if (refined)
      movable(in, parts.refinement);
    const uint32_t exported = in.number(4), fresh = in.number(4);
    std::vector<Letter> all = letters(others);
    const size_t old = all.size();
    if (fresh > 1 << 20 || exported > old + fresh)
      throw Damaged();
    parts.bits = bits_for(old + fresh), parts.names.resize(size_t(1) << parts.bits);
    Decoder from = in.rest();
    Numbers heights, widths, runs, counts;
    for (int height = 0; all.size() < old + fresh;) {
      height += heights.must(from);
      for (int width = 0, step; widths.next(from, step);) {
        width += step;
        if (all.size() == old + fresh || width < 0 || height < 0 || width > 65535 || height > 65535)
          throw Damaged();
        spend(int64_t(width) * height + 64);
        Glyph glyph{width, height, {}};
        if (!refined)
          usual_picture(from, states, false, width, height, 1, 0, glyph.at);
        else if (counts.must(from) == 1) {
          const uint32_t which = parts.name(from);
          const int dx = parts.across.must(from), dy = parts.down.must(from);
          if (which >= all.size())
            throw Damaged();
          parts.refinement.read(from, *all[which], dx, dy, glyph);
        } else { // made of several
          throw Refused();
        }
        all.push_back(std::make_shared<const Glyph>(std::move(glyph)));
      }
      spend(64);
    }
    std::vector<Letter> out;
    bool taken = false;
    for (size_t i = 0; i < all.size(); taken = !taken) {
      const int run = runs.must(from);
      if (run < 0 || size_t(run) > all.size() - i)
        throw Damaged();
      spend(64 * int64_t(run) + (1 << 10));
      if (taken)
        out.insert(out.end(), all.begin() + long(i), all.begin() + long(i) + run);
      i += size_t(run);
    }
    if (out.size() != exported)
      throw Damaged();
    check(from);
    known_[name] = std::move(out);
  }

  std::vector<Letter> letters(const std::vector<uint32_t> &others) {
    std::vector<Letter> out;
    for (const uint32_t other : others)
      if (const auto found = known_.find(other); found != known_.end())
        spend(64 * int64_t(found->second.size())), out.insert(out.end(), found->second.begin(), found->second.end()); // a dictionary may be named many times
      else
        throw Refused();
    return out;
  }

  struct Region {
    int width, height, left, top, how;
  };
  Region region(Input &in) {
    const uint32_t w = in.number(4), h = in.number(4), x = in.number(4), y = in.number(4), how = in.number(1) & 7;
    if (how != 0 && how != 2) // put onto the page in a rarer way
      throw Refused();
    if (!page.width || w > 65535 || h > 65535 || x > 65535 || y > 65535)
      throw Damaged();
    spend(int64_t(w) * h);
    return {int(w), int(h), int(x), int(y), int(how)};
  }

  void picture(Input &in) {
    const Region r = region(in);
    const uint32_t flags = in.number(1);
    if (flags & ~8u)
      throw Refused();
    usual(in);
    Decoder from = in.rest();
    Glyph out{r.width, r.height, {}};
    std::vector<uint8_t> states(1 << 16);
    usual_picture(from, states, flags & 8, r.width, r.height, 1, 0, out.at);
    check(from);
    Setting::put(out, page, r.left, r.top, r.how);
  }

  void text(Input &in, const std::vector<uint32_t> &others) {
    const Region r = region(in);
    const uint32_t flags = in.number(2);
    Setting how;
    how.refined = flags & 2, how.strips = 1 << (flags >> 2 & 3), how.corner = flags >> 4 & 3, how.how = flags >> 7 & 3;
    if (flags & 0xFE41 & ~0x100u || (how.how != 0 && how.how != 2)) // Huffman, columns, black to begin with, letters set apart, or another template
      throw Refused();
    if (how.refined)
      movable(in, how.refinement);
    const uint32_t count = in.number(4);
    const std::vector<Letter> all = letters(others);
    how.bits = bits_for(all.size()), how.names.resize(size_t(1) << how.bits);
    Decoder from = in.rest();
    Glyph out{r.width, r.height, {}};
    how.read(from, count, all, out, [&](int64_t pixels) { spend(pixels); });
    check(from);
    Setting::put(out, page, r.left, r.top, r.how);
  }

  std::map<uint32_t, std::vector<Letter>> known_;
};

// A page of any of these kinds. <shared> holds what comes before the page, or nothing.
inline Found any_page(const std::string_view shared, const std::vector<uint8_t> &file, int width, int height, uint8_t black, uint8_t white, std::vector<uint8_t> &out) {
  Pages pages;
  try {
    pages.read(reinterpret_cast<const uint8_t *>(shared.data()), shared.size());
    pages.read(file.data(), file.size());
  } catch (const Refused &) {
    return Found::OTHER;
  } catch (const Damaged &) {
    return Found::DAMAGED;
  }
  if (pages.page.width != width || pages.page.height != height)
    return Found::DAMAGED;
  out = std::move(pages.page.at);
  for (uint8_t &pixel : out)
    pixel = pixel ? black : white;
  return Found::PAGE;
}

inline Found page(const std::vector<uint8_t> &file, int width, int height, uint8_t black, uint8_t white, std::vector<uint8_t> &out) {
  const auto number = [&](size_t from, int bytes) {
    uint32_t n = 0;
    for (int i = 0; i < bytes; ++i)
      n = n << 8 | file[from + i];
    return n;
  };
  const uint8_t *data = nullptr, *end = nullptr;
  bool sized = false, typical = false, other = false;
  for (size_t at = 0; at < file.size();) {
    if (file.size() - at < 11)
      return Found::DAMAGED;
    const uint32_t name = number(at, 4);
    const int type = file[at + 4] & 63, refers = file[at + 5] >> 5;
    if (refers > 4) // to many others, in a longer form
      return Found::OTHER;
    const size_t head = 6 + refers * (name <= 256 ? 1 : name <= 65536 ? 2 : 4) + (file[at + 4] & 64 ? 4 : 1);
    if (file.size() - at < head + 4)
      return Found::DAMAGED;
    const size_t length = number(at + head, 4), body = at + head + 4;
    if (length == 0xFFFFFFFF) // not known in advance
      return Found::OTHER;
    if (length > file.size() - body)
      return Found::DAMAGED;
    at = body + length;
    if (type == 48 && !sized && length == 19) { // the page
      if (number(body, 4) != uint32_t(width) || number(body + 4, 4) != uint32_t(height))
        return Found::DAMAGED;
      sized = true, other |= bool(file[body + 16] & 4); // black to begin with
    } else if ((type == 38 || type == 39) && sized && !data && length > 28) { // the picture
            other |= refers || number(body, 4) != uint32_t(width) || number(body + 4, 4) != uint32_t(height) || number(body + 8, 4) || number(body + 12, 4) || file[body + 16] ||
               file[body + 17] & ~8 || std::memcmp(&file[body + 18], USUAL, sizeof USUAL);
      typical = file[body + 17] & 8;
      data = &file[body + 26], end = file.data() + at;
    } else if (type != 49 && type != 51) { // not an end either
      other = true;
    }
  }
  if (!sized)
    return Found::DAMAGED;
  if (other || !data)
    return Found::OTHER;

  Decoder decoder(data, end);
  std::vector<uint8_t> states(1 << 16);
  usual_picture(decoder, states, typical, width, height, black, white, out);
  return decoder.finished() ? Found::PAGE : Found::DAMAGED;
}

} // namespace jbig2
