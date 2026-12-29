// What bench/press.py measures on a scanned page: how the press spreads ink, how dark it
// prints, and how strong the grain of the paper is.
//
// Part of the library of ink.cpp. A page in float colours takes a hundred megabytes, so all
// steps go through it together, row by row. Scans are rows of BGR bytes, masks have one byte
// for each pixel, 1 for ink. Inside, the colours of a row follow each other.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <utility>
#include <vector>

namespace {

// Where the <taps> pixels of a row lie that make up each pixel of a resized one, as in cv2.resize.
struct Taps {
  std::vector<int> at; // of the first one
  std::vector<float> weight[4];

  static Taps cubic(int from, int to) {
    Taps out(to);
    const double scale = 1 / (double(to) / from);
    for (int i = 0; i < to; ++i) {
      float x = float((i + 0.5) * scale - 0.5);
      out.at[i] = int(std::floor(x));
      x -= out.at[i]--;
      const float A = -0.75f;
      out.weight[0][i] = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
      out.weight[1][i] = ((A + 2) * x - (A + 3)) * x * x + 1;
      out.weight[2][i] = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
      out.weight[3][i] = 1.f - out.weight[0][i] - out.weight[1][i] - out.weight[2][i];
    }
    return out;
  }

  // To more pixels, two taps.
  static Taps linear(int from, int to) {
    Taps out(to);
    const double scale = 1 / (double(to) / from);
    for (int i = 0; i < to; ++i) {
      const float x = float((i + 0.5) * scale - 0.5);
      out.at[i] = std::clamp(int(std::floor(x)), 0, std::max(from - 2, 0));
      out.weight[1][i] = std::clamp(x - out.at[i], 0.f, 1.f);
      out.weight[0][i] = 1 - out.weight[1][i];
    }
    return out;
  }

  // To half as many, rounded up. Each is the mean of its share of the row, three taps.
  static Taps halves(int from, int to) {
    Taps out(to);
    const double share = double(from) / to;
    for (int i = 0; i < to; ++i) {
      const double begin = i * share, end = std::min(begin + share, double(from));
      out.at[i] = std::clamp(int(begin + 1e-6), 0, std::max(from - 3, 0));
      for (int k = 0; k < 3; ++k)
        out.weight[k][i] = float(std::max(std::min(end, out.at[i] + k + 1.0) - std::max(begin, double(out.at[i] + k)), 0.0) / (end - begin));
    }
    return out;
  }

private:
  explicit Taps(int size) : at(size) {
    for (auto &w : weight)
      w.resize(size);
  }
};

// The colours of the paper, from the grid. The same floats as cv2.resize with INTER_CUBIC.
class Paper {
public:
  Paper(const uint8_t *grid, int rows, int columns, int height, int width) : rows_(rows), width_(width), down_(Taps::cubic(rows, height)), wide_(size_t(rows) * 3 * width) {
    const Taps along = Taps::cubic(columns, width);
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < 3; ++c)
        for (int x = 0; x < width; ++x) {
          float sum = 0;
          for (int k = 0; k < 4; ++k)
            sum += grid[(size_t(r) * columns + std::clamp(along.at[x] + k, 0, columns - 1)) * 3 + c] * along.weight[k][x];
          wide_[(size_t(r) * 3 + c) * width + x] = sum;
        }
  }

  void row(int y, float *out) const {
    const float *in[4], w[4] = {down_.weight[0][y], down_.weight[1][y], down_.weight[2][y], down_.weight[3][y]};
    for (int k = 0; k < 4; ++k)
      in[k] = wide_.data() + size_t(std::clamp(down_.at[y] + k, 0, rows_ - 1)) * 3 * width_;
    for (int i = 0; i < 3 * width_; ++i)
      out[i] = in[0][i] * w[0] + (in[1][i] * w[1] + (in[2][i] * w[2] + in[3][i] * w[3]));
  }

private:
  int rows_, width_;
  Taps down_;
  std::vector<float> wide_;
};

void split(const uint8_t *bgr, int width, float *out) {
  for (int c = 0; c < 3; ++c)
    for (int x = 0; x < width; ++x)
      out[size_t(c) * width + x] = bgr[3 * x + c];
}

// Rows that are made when they are asked for. The last few are kept.
class Rows {
public:
  Rows(size_t size, int kept, std::function<void(int, float *)> make) : make_(std::move(make)), rows_(kept, std::vector<float>(size)), held_(kept, -1) {}
  const float *operator[](int y) {
    std::vector<float> &out = rows_[y % rows_.size()];
    if (std::exchange(held_[y % rows_.size()], y) != y)
      make_(y, out.data());
    return out.data();
  }

private:
  std::function<void(int, float *)> make_;
  std::vector<std::vector<float>> rows_;
  std::vector<int> held_;
};

// Standard deviation of the grey of some noise, and of its colours around that grey.
class Spread {
public:
  void add(const float *noise, const float *free, int width) {
    double count = 0, sum = 0, squares = 0, rest = 0;
    const float *blue = noise, *green = noise + width, *red = green + width;
#pragma omp simd reduction(+ : count, sum, squares, rest)
    for (int x = 0; x < width; ++x) {
      const double on = free[x] > 0.99f ? 1 : 0, b = blue[x], g = green[x], r = red[x], grey = (b + g + r) / 3;
      count += on, sum += on * grey, squares += on * grey * grey;
      rest += on * ((b - grey) * (b - grey) + (g - grey) * (g - grey) + (r - grey) * (r - grey)); // their mean is 0
    }
    count_ += count, sum_ += sum, squares_ += squares, rest_ += rest;
  }
  void write(double *out) const {
    out[0] = count_ > 100 ? std::sqrt(std::max(squares_ / count_ - sum_ * sum_ / (count_ * count_), 0.0)) : 0;
    out[1] = count_ > 100 ? std::sqrt(rest_ / (3 * count_)) : 0;
  }

private:
  double count_ = 0, sum_ = 0, squares_ = 0, rest_ = 0;
};

// The strength of the noise in each band. A row of <fine> has three colours, and then 1 where the paper is free.
void grain(int height, int width, int bands, const std::function<const float *(int)> &fine, double *out) {
  Spread spread;
  if (bands == 1) {
    for (int y = 0; y < height; ++y) {
      const float *row = fine(y);
      spread.add(row, row + size_t(3) * width, width);
    }
    return spread.write(out);
  }
  const int lines = std::max((height + 1) / 2, 1), columns = std::max((width + 1) / 2, 1);
  const Taps in_x = Taps::halves(width, columns), in_y = Taps::halves(height, lines), out_x = Taps::linear(columns, width), out_y = Taps::linear(lines, height);
  std::vector<float> coarse(size_t(lines) * 4 * columns), sum(size_t(4) * width), detail(size_t(3) * width);
  int made = 0;
  const auto line = [&](int y) -> const float * {
    for (; made <= y; ++made) {
      std::fill(sum.begin(), sum.end(), 0.f);
      for (int k = 0; k < 3; ++k)
        if (const float w = in_y.weight[k][made]; w > 0) {
          const float *row = fine(in_y.at[made] + k);
          for (int i = 0; i < 4 * width; ++i)
            sum[i] += w * row[i];
        }
      for (int c = 0; c < 4; ++c) {
        const float *from = sum.data() + size_t(c) * width;
        float *to = coarse.data() + (size_t(made) * 4 + c) * columns;
        for (int x = 0; x < columns; ++x) {
          float total = 0;
          for (int k = 0; k < std::min(3, width); ++k)
            total += from[in_x.at[x] + k] * in_x.weight[k][x];
          to[x] = total;
        }
      }
    }
    return coarse.data() + size_t(y) * 4 * columns;
  };
  Rows wide(size_t(3) * width, 2, [&](int y, float *to) {
    const float *from = line(y);
    const int next = columns > 1;
    for (int c = 0; c < 3; ++c)
      for (int x = 0; x < width; ++x)
        to[size_t(c) * width + x] = from[size_t(c) * columns + out_x.at[x]] * out_x.weight[0][x] + from[size_t(c) * columns + out_x.at[x] + next] * out_x.weight[1][x];
  });
  for (int y = 0; y < height; ++y) {
    const float *above = wide[out_y.at[y]], *below = wide[std::min(out_y.at[y] + 1, lines - 1)], *row = fine(y), a = out_y.weight[0][y], b = out_y.weight[1][y];
    for (int i = 0; i < 3 * width; ++i)
      detail[i] = row[i] - (above[i] * a + below[i] * b);
    spread.add(detail.data(), row + size_t(3) * width, width);
  }
  spread.write(out);
  line(lines - 1);
  grain(lines, columns, bands - 1, [&](int y) { return coarse.data() + size_t(y) * 4 * columns; }, out + 2);
}

} // namespace

extern "C" {

// Pixels no farther than <radius> from ink, across and down, and no closer to the edge. Returns how many.
int64_t press_near(const uint8_t *ink, int height, int width, int radius, uint8_t *out) {
  int64_t count = 0;
  std::vector<uint8_t> column(width);
  std::memset(out, 0, size_t(height) * width);
  for (int y = radius; y < height - radius; ++y) {
    std::fill(column.begin(), column.end(), 0);
    for (int v = y - radius; v <= y + radius; ++v)
      for (int x = 0; x < width; ++x)
        column[x] |= ink[size_t(v) * width + x];
    uint8_t *row = out + size_t(y) * width;
    for (int k = 0; k <= 2 * radius; ++k)
      for (int x = radius; x < width - radius; ++x)
        row[x] |= column[x - radius + k];
    int found = 0;
    for (int x = 0; x < width; ++x)
      found += row[x];
    count += found;
  }
  return count;
}

// Adds up, for some of the pixels that press_near found, what least squares need: <picks> are
// their numbers in reading order, in rising order here. The ink around a pixel is 0 or 1, so
// <gram> comes from counting bits. The darkness is a multiple of 2^-24, so its sums are exact.
void press_sums(const uint8_t *image, const uint8_t *ink, const uint8_t *near, int height, int width, const uint8_t *grid, int rows, int columns, int radius,
                const int64_t *picks, int64_t count, double *gram, double *right) {
  const int side = 2 * radius + 1, terms = side * side;
  const Paper paper(grid, rows, columns, height, width);
  const size_t words = (count + 63) / 64;
  std::vector<uint64_t> bits(words * terms);
  std::vector<float> field(size_t(3) * width);
  std::vector<int> found(width);
  int64_t before = 0, next = 0;
  for (int y = 0; y < height && next < count; ++y) {
    const uint8_t *row = near + size_t(y) * width;
    int here = 0;
    for (int x = 0; x < width; ++x)
      found[here] = x, here += row[x];
    if (picks[next] < before + here)
      paper.row(y, field.data());
    for (; next < count && picks[next] < before + here; ++next) {
      const int x = found[picks[next] - before];
      float dark[3];
      for (int c = 0; c < 3; ++c)
        dark[c] = 1 - float(image[(size_t(y) * width + x) * 3 + c]) / std::max(field[size_t(c) * width + x], 1.f);
      for (int v = 0, term = 0; v < side; ++v) {
        const uint8_t *from = ink + size_t(y - radius + v) * width + x - radius;
        for (int u = 0; u < side; ++u, ++term)
          if (from[u]) {
            bits[words * term + next / 64] |= uint64_t(1) << next % 64;
            for (int c = 0; c < 3; ++c)
              right[3 * term + c] += dark[c];
          }
      }
    }
    before += here;
  }
  for (int a = 0; a < terms; ++a)
    for (int b = 0; b <= a; ++b) {
      int64_t both = 0;
      for (size_t i = 0; i < words; ++i)
        both += __builtin_popcountll(bits[words * a + i] & bits[words * b + i]);
      gram[a * terms + b] += both;
      if (a != b)
        gram[b * terms + a] += both;
    }
}

// Prints the page with <kernel>, three squares of side 2 * radius + 1, and compares it with the
// scan. <tones>: how dark the inside of the ink is there and here, 1 each without any.
// <strength>: grey and colour noise in each band, away from what <cover> hides, which is at
// least the ink and <radius> pixels around it.
void press_page(const uint8_t *image, const uint8_t *ink, const uint8_t *cover, int height, int width, const uint8_t *grid, int rows, int columns, const float *kernel, int radius,
                int bands, double *tones, double *strength) {
  constexpr int BLOCK = 16;
  const int side = 2 * radius + 1, padded = width + 2 * radius + BLOCK;
  const Paper paper(grid, rows, columns, height, width);
  Rows inks(padded, side, [&](int y, float *out) {
    std::fill_n(out, padded, 0.f);
    std::copy_n(ink + size_t(y) * width, width, out + radius);
  });
  std::vector<float> field(size_t(3) * width), printed(size_t(3) * (width + BLOCK));
  std::vector<uint8_t> inside(width);
  double inner = 0, want = 0, have = 0;
  int counted = 0;
  Rows rest(size_t(4) * width, 8, [&](int y, float *out) {
    paper.row(y, field.data());
    split(image + size_t(y) * width * 3, width, out);
    const uint8_t *hidden = cover + size_t(y) * width;
    std::vector<const float *> around(side, nullptr);
    for (int v = 0; v < side; ++v)
      if (const int from = y - radius + v; from >= 0 && from < height)
        around[v] = inks[from];
    for (int x = 0; x < width; x += BLOCK) {
      const int size = std::min(BLOCK, width - x);
      float dark[3][BLOCK] = {};
      if (std::any_of(hidden + x, hidden + x + size, [](uint8_t h) { return h; }))
        for (int v = 0; v < side; ++v) {
          if (!around[v] || std::all_of(around[v] + x, around[v] + x + size + 2 * radius, [](float i) { return i == 0; }))
            continue;
          for (int u = 0; u < side; ++u)
            for (int c = 0; c < 3; ++c) {
              const float *from = around[v] + x + u, k = kernel[(c * side + v) * side + u];
              for (int i = 0; i < BLOCK; ++i)
                dark[c][i] += k * from[i];
            }
        }
      for (int c = 0; c < 3; ++c)
        for (int i = 0; i < size; ++i)
          printed[size_t(c) * width + x + i] = field[size_t(c) * width + x + i] * (1 - std::min(std::max(dark[c][i], 0.f), 1.f));
    }
    if (y >= counted) { // not again, should a row be asked for once more
      counted = y + 1;
      const uint8_t *middle = ink + size_t(y) * width, *above = y ? middle - width : middle, *below = y + 1 < height ? middle + width : middle;
      const auto all = [&](int x) { return above[x] & middle[x] & below[x]; };
      for (int x = 0; x < width; ++x)
        inside[x] = all(x) & all(std::max(x - 1, 0)) & all(std::min(x + 1, width - 1));
      for (int c = 0; c < 3; ++c) {
        const float *scan = out + size_t(c) * width, *print = printed.data() + size_t(c) * width, *blank = field.data() + size_t(c) * width;
        double n = 0, there = 0, here = 0;
#pragma omp simd reduction(+ : n, there, here)
        for (int x = 0; x < width; ++x) {
          const double on = inside[x], full = std::max(blank[x], 1.f);
          n += on, there += on * (1 - scan[x] / full), here += on * (1 - print[x] / full);
        }
        inner += n, want += there, have += here;
      }
    }
    for (int i = 0; i < 3 * width; ++i)
      out[i] -= printed[i];
    for (int x = 0; x < width; ++x)
      out[size_t(3) * width + x] = !hidden[x];
  });
  grain(height, width, bands, [&](int y) { return rest[y]; }, strength);
  tones[0] = inner ? want / inner : 1, tones[1] = inner ? have / inner : 1;
}
}
