// Reads the commonest kind of JBIG2 page: one arithmetic coded picture (ITU-T T.88, 6.2)
// with the first template. Several times as fast as a general decoder, as paper is not
// decoded pixel by pixel (in these files it often is what is black). Anything else is left to such a decoder.
#pragma once

#include "jp2.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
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

enum class Found { OTHER, DAMAGED, PAGE };

// Reads a page of that kind, one byte for each pixel, <black> or <white>. Damage shows in
// pages of other kinds too, as far as it is one of segments that are cut or do not add up.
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
      const uint8_t usual[] = {3, 0xFF, 0xFD, 0xFF, 2, 0xFE, 0xFE, 0xFE}; // where the four movable pixels are
      other |= refers || number(body, 4) != uint32_t(width) || number(body + 4, 4) != uint32_t(height) || number(body + 8, 4) || number(body + 12, 4) || file[body + 16] ||
               file[body + 17] & ~8 || std::memcmp(&file[body + 18], usual, sizeof usual);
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
  return decoder.finished() ? Found::PAGE : Found::DAMAGED;
}

} // namespace jbig2
