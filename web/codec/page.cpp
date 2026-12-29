// One page in the browser: its ink, as tools/shannoff/ink.h finds it, but without OpenCV.
// And what the same ink takes in the two standards for black and white pages.
#include "scan.h"

#include <emscripten.h>

#include "../../tools/page/ink.cpp"

#include <array>
#include <fstream>
#include <string>

namespace {

using Bytes = std::vector<uint8_t>;

constexpr double K = 0.2, PALE = 0.62, LEAST = 0.08, BLUR = 1.5, CROWDED = 600; // see tools/shannoff/ink.h
constexpr float AMOUNT = 5;
constexpr int SPECK = 3, AROUND = 5, DUST = 6;

int width, height, smoothed;
Bytes ink; // a byte for each pixel, 1 for ink

std::vector<float> bell(int taps, double sigma) {
  std::vector<double> at(taps);
  double sum = 0;
  for (int i = 0; i < taps; ++i) {
    const double x = i - (taps - 1) * 0.5;
    sum += at[i] = std::exp(-0.5 / (sigma * sigma) * x * x);
  }
  std::vector<float> out(taps);
  for (int i = 0; i < taps; ++i)
    out[i] = float(at[i] / sum);
  return out;
}

int nearest(double value) { return int(std::nearbyint(value)); }

bool crowded(int ppi) { return ink_marks(ink.data(), height, width) > CROWDED * double(ink.size()) / (double(ppi) * ppi); }

void dust() {
  Areas areas(ink.data(), height, width, 1, true);
  for (int y = 0; y < height; ++y)
    for (size_t i = areas.rows[y]; i < areas.rows[y + 1]; ++i)
      if (const Run &r = areas.runs[i]; areas.boxes[areas.root(r.label)].area <= DUST)
        std::fill(&ink[size_t(y) * width + r.start], &ink[size_t(y) * width] + r.end, 0);
}

void calm(const Bytes &gray, int ppi) { // of texture, such as the cloth of a cover
  smoothed = crowded(ppi);
  for (const int blur : {0, 1, 2, 4, 8}) {
    if (!smoothed || (blur && !crowded(ppi)))
      return;
    if (blur) {
      const double sigma = double(blur * ppi) / 400;
      const std::vector<float> kernel = bell(nearest(6 * sigma + 1) | 1, sigma);
      std::vector<float> soft(gray.size());
      ink_blur(gray.data(), height, width, kernel.data(), int(kernel.size()), soft.data());
      Bytes round(gray.size());
      std::transform(soft.begin(), soft.end(), round.begin(), [](float v) { return uint8_t(std::clamp(std::nearbyint(v), 0.f, 255.f)); });
      ink_threshold(round.data(), height, width, (ppi / 8) | 1, K, nullptr, 0, ink.data());
    }
    dust();
  }
}

// ---- CCITT Group 4, the fax standard T.6 ----

class Bits {
public:
  Bytes out;
  void put(const char *bits) {
    for (; *bits; ++bits)
      put(*bits == '1');
  }
  void put(bool bit) {
    if (!(count_ & 7))
      out.push_back(0);
    out.back() |= bit << (7 - (count_++ & 7));
  }

private:
  size_t count_ = 0;
};

// clang-format off
constexpr const char *WHITE[] = {"00110101","000111","0111","1000","1011","1100","1110","1111","10011","10100","00111","01000","001000","000011","110100","110101","101010","101011","0100111","0001100","0001000","0010111","0000011","0000100","0101000","0101011","0010011","0100100","0011000","00000010","00000011","00011010","00011011","00010010","00010011","00010100","00010101","00010110","00010111","00101000","00101001","00101010","00101011","00101100","00101101","00000100","00000101","00001010","00001011","01010010","01010011","01010100","01010101","00100100","00100101","01011000","01011001","01011010","01011011","01001010","01001011","00110010","00110011","00110100"};
constexpr const char *BLACK[] = {"0000110111","010","11","10","011","0011","0010","00011","000101","000100","0000100","0000101","0000111","00000100","00000111","000011000","0000010111","0000011000","0000001000","00001100111","00001101000","00001101100","00000110111","00000101000","00000010111","00000011000","000011001010","000011001011","000011001100","000011001101","000001101000","000001101001","000001101010","000001101011","000011010010","000011010011","000011010100","000011010101","000011010110","000011010111","000001101100","000001101101","000011011010","000011011011","000001010100","000001010101","000001010110","000001010111","000001100100","000001100101","000001010010","000001010011","000000100100","000000110111","000000111000","000000100111","000000101000","000001011000","000001011001","000000101011","000000101100","000001011010","000001100110","000001100111"};
constexpr const char *LONG_WHITE[] = {"11011","10010","010111","0110111","00110110","00110111","01100100","01100101","01101000","01100111","011001100","011001101","011010010","011010011","011010100","011010101","011010110","011010111","011011000","011011001","011011010","011011011","010011000","010011001","010011010","011000","010011011"};
constexpr const char *LONG_BLACK[] = {"0000001111","000011001000","000011001001","000001011011","000000110011","000000110100","000000110101","0000001101100","0000001101101","0000001001010","0000001001011","0000001001100","0000001001101","0000001110010","0000001110011","0000001110100","0000001110101","0000001110110","0000001110111","0000001010010","0000001010011","0000001010100","0000001010101","0000001011010","0000001011011","0000001100100","0000001100101"};
constexpr const char *LONGER[] = {"00000001000","00000001100","00000001101","000000010010","000000010011","000000010100","000000010101","000000010110","000000010111","000000011100","000000011101","000000011110","000000011111"};
// clang-format on

void put_run(Bits &out, int length, bool black) {
  for (; length >= 2560; length -= 2560)
    out.put(LONGER[12]);
  if (length >= 1792)
    out.put(LONGER[(length - 1792) / 64]);
  else if (length >= 64)
    out.put((black ? LONG_BLACK : LONG_WHITE)[length / 64 - 1]);
  out.put((black ? BLACK : WHITE)[length % 64]);
}

Bytes fax() {
  Bits out;
  const Bytes blank(width, 0);
  const auto next = [](const uint8_t *row, int x, uint8_t colour) { // the first pixel from x on that is not <colour>
    while (x < width && row[x] == colour)
      ++x;
    return x;
  };
  for (int y = 0; y < height; ++y) {
    const uint8_t *row = &ink[size_t(y) * width], *above = y ? row - width : blank.data();
    int a0 = -1;
    uint8_t colour = 0;
    while (a0 < width) {
      const int from = std::max(a0, 0), a1 = next(row, from, colour);
      int b1 = a0 + 1; // the first change above, right of a0, to the other colour
      while (b1 < width && !(above[b1] != colour && (b1 ? above[b1 - 1] : 0) == colour))
        ++b1;
      const int b2 = b1 < width ? next(above, b1, !colour) : width;
      if (b2 < a1) {
        out.put("0001"), a0 = b2;
      } else if (std::abs(a1 - b1) <= 3) {
        static constexpr const char *BY[] = {"0000010", "000010", "010", "1", "011", "000011", "0000011"};
        out.put(BY[a1 - b1 + 3]), a0 = a1, colour ^= 1;
      } else {
        const int a2 = next(row, a1, !colour);
        out.put("001"), put_run(out, a1 - from, colour), put_run(out, a2 - a1, !colour), a0 = a2;
      }
    }
  }
  out.put("000000000001000000000001");
  return out.out;
}

// ---- JBIG2, a generic region without loss (ITU T.88, template 0) ----

class Arithmetic { // annex E
public:
  Arithmetic() { out_.push_back(0); }
  void code(uint8_t &state, bool bit) { // index * 2 + the likely bit
    const Step &q = STEPS[state >> 1];
    a_ -= q.estimate;
    if (bit == (state & 1)) {
      if (a_ & 0x8000) {
        c_ += q.estimate;
        return;
      }
      if (a_ < q.estimate)
        a_ = q.estimate;
      else
        c_ += q.estimate;
      state = uint8_t(q.likely << 1 | (state & 1));
    } else {
      if (a_ < q.estimate)
        c_ += q.estimate;
      else
        a_ = q.estimate;
      state = uint8_t(q.unlikely << 1 | ((state & 1) ^ q.turns));
    }
    do {
      a_ <<= 1, c_ <<= 1;
      if (!--left_)
        byte_out();
    } while (!(a_ & 0x8000));
  }
  Bytes finish() {
    const uint32_t most = c_ + a_;
    c_ |= 0xFFFF;
    if (c_ >= most)
      c_ -= 0x8000;
    c_ <<= left_, byte_out(), c_ <<= left_, byte_out();
    if (out_.back() != 0xFF)
      out_.push_back(0xFF);
    out_.push_back(0xAC);
    return {out_.begin() + 1, out_.end()};
  }

private:
  struct Step {
    uint16_t estimate;
    uint8_t likely, unlikely, turns;
  };
  static constexpr Step STEPS[47] = {{0x5601, 1, 1, 1},    {0x3401, 2, 6, 0},    {0x1801, 3, 9, 0},    {0x0AC1, 4, 12, 0},   {0x0521, 5, 29, 0},   {0x0221, 38, 33, 0},  {0x5601, 7, 6, 1},    {0x5401, 8, 14, 0},
                                     {0x4801, 9, 14, 0},   {0x3801, 10, 14, 0},  {0x3001, 11, 17, 0},  {0x2401, 12, 18, 0},  {0x1C01, 13, 20, 0},  {0x1601, 29, 21, 0},  {0x5601, 15, 14, 1},  {0x5401, 16, 14, 0},
                                     {0x5101, 17, 15, 0},  {0x4801, 18, 16, 0},  {0x3801, 19, 17, 0},  {0x3401, 20, 18, 0},  {0x3001, 21, 19, 0},  {0x2801, 22, 19, 0},  {0x2401, 23, 20, 0},  {0x2201, 24, 21, 0},
                                     {0x1C01, 25, 22, 0},  {0x1801, 26, 23, 0},  {0x1601, 27, 24, 0},  {0x1401, 28, 25, 0},  {0x1201, 29, 26, 0},  {0x1101, 30, 27, 0},  {0x0AC1, 31, 28, 0},  {0x09C1, 32, 29, 0},
                                     {0x08A1, 33, 30, 0},  {0x0521, 34, 31, 0},  {0x0441, 35, 32, 0},  {0x02A1, 36, 33, 0},  {0x0221, 37, 34, 0},  {0x0141, 38, 35, 0},  {0x0111, 39, 36, 0},  {0x0085, 40, 37, 0},
                                     {0x0049, 41, 38, 0},  {0x0025, 42, 39, 0},  {0x0015, 43, 40, 0},  {0x0009, 44, 41, 0},  {0x0005, 45, 42, 0},  {0x0001, 45, 43, 0},  {0x5601, 46, 46, 0}};
  uint32_t a_ = 0x8000, c_ = 0;
  int left_ = 12;
  Bytes out_;

  void byte_out() {
    if (out_.back() != 0xFF && c_ >= 0x8000000) {
      ++out_.back(), c_ &= 0x7FFFFFF;
    }
    if (out_.back() == 0xFF)
      out_.push_back(uint8_t(c_ >> 20)), c_ &= 0xFFFFF, left_ = 7;
    else
      out_.push_back(uint8_t(c_ >> 19)), c_ &= 0x7FFFF, left_ = 8;
  }
};

void number(Bytes &out, uint32_t value, int bytes) {
  while (bytes--)
    out.push_back(uint8_t(value >> 8 * bytes));
}

Bytes jbig2(int ppi) { // a whole file
  Arithmetic coder;
  std::vector<uint8_t> states(1 << 16, 0);
  const Bytes blank(width + 8, 0);
  std::vector<Bytes> rows(3, blank); // with 4 columns of paper on either side
  for (int y = 0; y < height; ++y) {
    std::rotate(rows.begin(), rows.begin() + 1, rows.end());
    std::copy_n(&ink[size_t(y) * width], width, rows[2].begin() + 4);
    const uint8_t *far = rows[0].data() + 4, *near = rows[1].data() + 4, *here = rows[2].data() + 4;
    // The usual places of the four free pixels: (3,-1), (-3,-1), (2,-2) and (-2,-2)
    uint32_t top = far[0] << 1 | far[1], middle = near[0] << 2 | near[1] << 1 | near[2], left = 0;
    for (int x = 0; x < width; ++x) {
      top = (top << 1 | far[x + 2]) & 31, middle = (middle << 1 | near[x + 3]) & 127;
      // Bits as the standard numbers them: the row itself, then those above, the free ones in between.
      const uint32_t context = left | (middle & 1) << 4 | (middle >> 1 & 31) << 5 | (middle >> 6) << 10 | (top & 1) << 11 | (top >> 1 & 7) << 12 | (top >> 4) << 15;
      coder.code(states[context], here[x]);
      left = (left << 1 | here[x]) & 15;
    }
  }
  const Bytes data = coder.finish();
  Bytes out = {0x97, 'J', 'B', '2', 0x0D, 0x0A, 0x1A, 0x0A, 1};
  const auto segment = [&](uint32_t index, uint8_t type, uint32_t size) { number(out, index, 4), out.push_back(type), out.push_back(0), out.push_back(type != 51), number(out, size, 4); };
  number(out, 1, 4);
  segment(0, 48, 19), number(out, width, 4), number(out, height, 4), number(out, nearest(ppi / 0.0254), 4), number(out, nearest(ppi / 0.0254), 4), out.push_back(0), number(out, 0, 2);
  segment(1, 38, uint32_t(26 + data.size())), number(out, width, 4), number(out, height, 4), number(out, 0, 4), number(out, 0, 4), out.push_back(0), out.push_back(0);
  for (const int at : {3, -1, -3, -1, 2, -2, -2, -2})
    out.push_back(uint8_t(at));
  out.insert(out.end(), data.begin(), data.end());
  segment(2, 49, 0), segment(3, 51, 0);
  return out;
}

void spill(const char *path, const std::string &head, const Bytes &body) {
  std::ofstream out(path, std::ios::binary);
  out << head;
  out.write(reinterpret_cast<const char *>(body.data()), std::streamsize(body.size()));
}

} // namespace

extern "C" {

// Reads w * h pixels of red, green, blue and one unused byte. Writes /ink.pbm, /page.scan, /page.g4
// and /page.jb2. Returns how many closed loops were opened.
EMSCRIPTEN_KEEPALIVE int page(const uint8_t *rgba, int w, int h, int ppi) {
  width = w, height = h;
  const size_t size = size_t(w) * h;
  Bytes gray(size);
  for (size_t i = 0; i < size; ++i) // as cv::cvtColor
    gray[i] = uint8_t((rgba[4 * i] * 9798 + rgba[4 * i + 1] * 19235 + rgba[4 * i + 2] * 3735 + (1 << 14)) >> 15);
  ink.assign(size, 0);
  int opened = 0;
  if (std::all_of(gray.begin(), gray.end(), [](uint8_t v) { return !v || v == 255; })) {
    std::transform(gray.begin(), gray.end(), ink.begin(), [](uint8_t v) { return v < 128; });
  } else {
    const int window = (ppi / 8) | 1;
    const double sigma = BLUR * ppi / 400;
    const std::vector<float> kernel = bell(nearest(8 * sigma + 1) | 1, sigma);
    Bytes sharp(size);
    ink_threshold(gray.data(), h, w, window, K, nullptr, 0, ink.data());
    const int tile = std::max(ppi / 4, 1);
    std::vector<float> levels(size_t(h / tile + 1) * (w / tile + 1));
    const float *lower = ink_levels(gray.data(), ink.data(), h, w, ppi, K, PALE, LEAST, tile, levels.data()) ? levels.data() : nullptr;
    if (lower)
      ink_threshold(gray.data(), h, w, window, K, lower, tile, ink.data());
    ink_sharpened(gray.data(), h, w, kernel.data(), int(kernel.size()), AMOUNT, window, K, lower, tile, sharp.data());
    opened = ink_open_loops(ink.data(), sharp.data(), h, w, SPECK, ppi / 4, AROUND);
  }
  calm(gray, ppi);
  Bytes packed(size_t((w + 7) / 8) * h, 0);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
      packed[size_t(y) * ((w + 7) / 8) + x / 8] |= ink[size_t(y) * w + x] << (7 - x % 8);
  spill("/ink.pbm", "P4\n" + std::to_string(w) + " " + std::to_string(h) + "\n", packed);
  scan::write("/page.scan", gray.data(), w, h);
  spill("/page.g4", "", fax());
  spill("/page.jb2", "", jbig2(ppi));
  return opened;
}

EMSCRIPTEN_KEEPALIVE int was_smoothed() { return smoothed; }

// Fax data of a page that was decoded, one byte for each pixel, for a PDF.
EMSCRIPTEN_KEEPALIVE void fax_of(const uint8_t *pixels, int w, int h) {
  width = w, height = h;
  ink.assign(pixels, pixels + size_t(w) * h);
  spill("/page.g4", "", fax());
}
}
