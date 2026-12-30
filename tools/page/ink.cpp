// The ink of a scanned page: threshold, loops that the threshold closed, number of marks.
//
// A shared library for bench/ink.py. Pages are rows of bytes without padding, masks have
// one byte for each pixel, 1 for ink. The meaning of every step is explained there.
#ifdef __AVX2__
#include <immintrin.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace {

struct Run {
  int start, end; // px, the end is not part of it
  int label;
};

struct Box {
  int left, top, right, bottom; // right and bottom are not part of it
  int64_t area;
};

// The connected areas of pixels that equal <value>. With <corners>, touching corners connect.
class Areas {
public:
  std::vector<Run> runs;
  std::vector<size_t> rows; // index of the first run of each row, and the end
  std::vector<Box> boxes;   // by label, only valid for labels that are their own root
  int count = 0;

  Areas(const uint8_t *mask, int height, int width, uint8_t value, bool corners) {
    rows.push_back(0);
    for (int y = 0; y < height; ++y) {
      const size_t above = y ? rows[y - 1] : 0, here = runs.size();
      find_runs(mask + size_t(y) * width, width, value);
      rows.push_back(runs.size());
      join(above, here, corners);
      for (size_t i = here; i < runs.size(); ++i)
        add(runs[i], y);
    }
    for (size_t i = 0; i < parents_.size(); ++i)
      if (parents_[i] == int(i)) {
        ++count;
      } else {
        const Box &from = boxes[i];
        Box &to = boxes[root(int(i))];
        to = {std::min(to.left, from.left), std::min(to.top, from.top), std::max(to.right, from.right), std::max(to.bottom, from.bottom), to.area + from.area};
      }
  }

  int root(int label) {
    while (parents_[label] != label)
      label = parents_[label] = parents_[parents_[label]];
    return label;
  }

  // The area that a pixel belongs to. It must belong to one.
  const Box &at(int x, int y) {
    auto run = std::upper_bound(runs.begin() + rows[y], runs.begin() + rows[y + 1], x, [](int value, const Run &r) { return value < r.start; });
    return boxes[root((run - 1)->label)];
  }

private:
  std::vector<int> parents_;

  void find_runs(const uint8_t *row, int width, uint8_t value) {
    const uint64_t same = value * 0x0101010101010101ull, other = same ^ 0x0101010101010101ull;
    int x = 0;
    auto skip = [&](uint8_t wanted, uint64_t eight) { // to the first pixel that is not <wanted>
      for (uint64_t word; x + 8 <= width; x += 8) {
        std::memcpy(&word, row + x, 8);
        if (word != eight) {
          x += __builtin_ctzll(word ^ eight) / 8;
          return;
        }
      }
      while (x < width && row[x] == wanted)
        ++x;
    };
    while (true) {
      skip(value ^ 1, other);
      if (x >= width)
        return;
      const int start = x;
      skip(value, same);
      runs.push_back({start, x, -1});
    }
  }

  void join(size_t above, size_t here, bool corners) {
    const size_t end = runs.size();
    for (size_t a = above, b = here; b < end; ++b) {
      Run &run = runs[b];
      while (a < here && runs[a].end + corners <= run.start)
        ++a;
      for (size_t c = a; c < here && runs[c].start < run.end + corners; ++c) {
        const int label = root(runs[c].label);
        if (run.label < 0)
          run.label = label;
        else if (const int own = root(run.label); own != label)
          parents_[std::max(own, label)] = std::min(own, label);
      }
      if (run.label < 0) {
        run.label = int(parents_.size());
        parents_.push_back(run.label);
        boxes.push_back({INT32_MAX, INT32_MAX, 0, 0, 0});
      }
    }
  }

  void add(const Run &run, int y) {
    Box &box = boxes[run.label];
    box = {std::min(box.left, run.start), std::min(box.top, y), std::max(box.right, run.end), y + 1, box.area + run.end - run.start};
  }
};

// x * y + z. WebAssembly has no such instruction, and a library call for every pixel takes long.
// In double the product is exact, so the results differ once in many millions, by the last bit.
inline float fused(float x, float y, float z) {
#ifdef __EMSCRIPTEN__
  return float(double(x) * y + z);
#else
  return std::fma(x, y, z);
#endif
}

int mirrored(int i, int size) { // as BORDER_REFLECT_101 of OpenCV
  if (size == 1)
    return 0;
  while (i < 0 || i >= size)
    i = i < 0 ? -i : 2 * size - 2 - i;
  return i;
}

// K of the threshold along a row: one for the page, or between those of the tiles around, see ink_levels().
class Levels {
public:
  Levels(int height, int width, double k, const float *tiles, int tile)
      : tiles_(tiles), tile_(tile), across_(tiles ? width / tile + 1 : 0), down_(tiles ? height / tile + 1 : 0), row_(width, k), upper_(tiles ? width : 0), step_(tiles ? width : 0) {}

  const double *row(int y) {
    if (!tiles_)
      return row_.data();
    const double at = (y + 0.5) / tile_ - 0.5;
    const int above = int(std::floor(at));
    if (above != above_) {
      above_ = above;
      along(above, upper_), along(above + 1, step_);
      for (size_t x = 0; x < step_.size(); ++x)
        step_[x] -= upper_[x];
    }
    const double part = at - above;
    for (size_t x = 0; x < row_.size(); ++x)
      row_[x] = upper_[x] + part * step_[x];
    return row_.data();
  }

private:
  const float *tiles_;
  int tile_, across_, down_, above_ = -2;
  std::vector<double> row_, upper_, step_;

  void along(int t, std::vector<double> &out) const {
    const float *from = tiles_ + size_t(std::clamp(t, 0, down_ - 1)) * across_;
    for (size_t x = 0; x < out.size(); ++x) {
      const double at = (double(x) + 0.5) / tile_ - 0.5;
      const int left = int(std::floor(at));
      const double a = from[std::clamp(left, 0, across_ - 1)], b = from[std::clamp(left + 1, 0, across_ - 1)];
      out[x] = a + (at - left) * (b - a);
    }
  }
};

// Threshold of Sauvola. <read> writes a row of the page as double.
template <class Read>
void threshold(int height, int width, int window, Levels levels, uint8_t *out, Read read) {
  const int half = window / 2;
  const double scale = 1.0 / (double(window) * window);
  std::vector<double> values(width), squares(width), in(width), gone(width), wide(width + window), square_wide(width + window), sums(width), square_sums(width);
  for (int y = -half; y <= half; ++y) {
    read(mirrored(y, height), in.data());
    for (int x = 0; x < width; ++x)
      values[x] += in[x], squares[x] += in[x] * in[x];
  }
  auto widened = [&](const std::vector<double> &columns, std::vector<double> &wide) {
    for (int x = 0; x < half; ++x) {
      wide[x] = columns[mirrored(x - half, width)];
      wide[width + half + x] = columns[mirrored(width + x, width)];
    }
    std::copy(columns.begin(), columns.end(), wide.begin() + half);
  };
  // Both sums in one loop: each step waits for the one before, and so two take the time of one.
  auto along = [&] {
    widened(values, wide), widened(squares, square_wide);
    double sum = 0, square_sum = 0;
    for (int x = 0; x < window; ++x)
      sum += wide[x], square_sum += square_wide[x];
    sums[0] = sum, square_sums[0] = square_sum;
    for (int x = 1; x < width; ++x) {
      sums[x] = sum += wide[x + window - 1] - wide[x - 1];
      square_sums[x] = square_sum += square_wide[x + window - 1] - square_wide[x - 1];
    }
  };
  for (int y = 0; y < height; ++y) {
    along();
    read(y, in.data());
    uint8_t *row = out + size_t(y) * width;
    const double *k = levels.row(y);
    int x = 0;
#ifdef __AVX2__ // compilers before GCC 14 do one pixel at a time
    const __m256d scales = _mm256_set1_pd(scale), half_range = _mm256_set1_pd(127.5), one = _mm256_set1_pd(1), calm = _mm256_set1_pd(32 * 32), margin = _mm256_set1_pd(0.74);
    for (; x + 4 <= width; x += 4) {
      const __m256d middle = _mm256_mul_pd(_mm256_loadu_pd(&sums[x]), scales), here = _mm256_loadu_pd(&in[x]), much = _mm256_loadu_pd(k + x);
      const __m256d variance = _mm256_sub_pd(_mm256_mul_pd(_mm256_loadu_pd(&square_sums[x]), scales), _mm256_mul_pd(middle, middle));
      // Bare paper, which is most of a page: with a spread of up to 32 the limit is below 1 - 0.749 k of the middle, so there is no need to know it.
      const __m256d above = _mm256_cmp_pd(here, _mm256_mul_pd(middle, _mm256_sub_pd(one, _mm256_mul_pd(much, margin))), _CMP_GE_OQ);
      uint32_t bytes = 0;
      if (_mm256_movemask_pd(_mm256_and_pd(above, _mm256_cmp_pd(variance, calm, _CMP_LE_OQ))) != 15) {
        const __m256d spread = _mm256_sqrt_pd(_mm256_max_pd(variance, _mm256_setzero_pd()));
        const __m256d factor = _mm256_add_pd(one, _mm256_mul_pd(much, _mm256_sub_pd(_mm256_div_pd(spread, half_range), one)));
        const unsigned ink = unsigned(_mm256_movemask_pd(_mm256_cmp_pd(here, _mm256_mul_pd(middle, factor), _CMP_LT_OQ)));
        bytes = (ink & 1) | (ink & 2) << 7 | (ink & 4) << 14 | (ink & 8) << 21;
      }
      std::memcpy(row + x, &bytes, 4);
    }
#endif
    for (; x < width; ++x) {
      const double middle = sums[x] * scale, spread = std::sqrt(std::max(square_sums[x] * scale - middle * middle, 0.0));
      row[x] = in[x] < middle * (1 + k[x] * (spread / 127.5 - 1));
    }
    if (y + 1 == height)
      break;
    read(mirrored(y + half + 1, height), in.data());
    read(mirrored(y - half, height), gone.data());
    for (int x = 0; x < width; ++x) {
      values[x] += in[x] - gone[x];
      squares[x] += in[x] * in[x] - gone[x] * gone[x];
    }
  }
}

// Rows of a page after a blur, in the order and with the rounding of cv2.GaussianBlur.
class Blurred {
public:
  Blurred(const uint8_t *gray, int height, int width, const float *kernel, int taps)
      : gray_(gray), height_(height), width_(width), half_(taps / 2), kernel_(kernel), lines_(taps, std::vector<float>(width)), held_(taps, -1), wide_(width + taps) {}

  void row(int y, float *out) {
    const float *middle = line(y);
    for (int x = 0; x < width_; ++x)
      out[x] = kernel_[half_] * middle[x];
    for (int k = 1; k <= half_; ++k) {
      const float *above = line(mirrored(y - k, height_)), *below = line(mirrored(y + k, height_)), weight = kernel_[half_ + k];
      for (int x = 0; x < width_; ++x)
        out[x] = fused(below[x] + above[x], weight, out[x]);
    }
  }

private:
  const uint8_t *gray_;
  int height_, width_, half_;
  const float *kernel_;
  std::vector<std::vector<float>> lines_; // blurred along the row only, row y is in place y % taps
  std::vector<int> held_;
  std::vector<float> wide_;

  const float *line(int y) {
    const size_t place = y % lines_.size();
    float *out = lines_[place].data();
    if (std::exchange(held_[place], y) == y)
      return out;
    const uint8_t *row = gray_ + size_t(y) * width_;
    for (int x = 0; x < half_; ++x) {
      wide_[x] = row[mirrored(x - half_, width_)];
      wide_[half_ + width_ + x] = row[mirrored(width_ + x, width_)];
    }
    std::copy_n(row, width_, wide_.begin() + half_);
    for (int x = 0; x < width_; ++x)
      out[x] = wide_[x] * kernel_[0];
    for (int k = 1; k <= 2 * half_; ++k)
      for (int x = 0; x < width_; ++x)
        out[x] = fused(wide_[x + k], kernel_[k], out[x]);
    return out;
  }
};

// Where <sharp> has paper deep inside the ink: a gap that is filled all through, so that not even
// a loop is left of it. An edge that is only rougher in <sharp> does not reach that deep.
std::vector<Box> filled_gaps(const uint8_t *ink, const uint8_t *sharp, int height, int width, int speck, int largest) {
  std::vector<uint8_t> deep(size_t(height) * width);
  for (int y = 1; y + 1 < height; ++y) {
    const uint8_t *in = ink + size_t(y) * width, *up = in - width, *down = in + width, *s = sharp + size_t(y) * width;
    uint8_t *out = &deep[size_t(y) * width];
    for (int x = 1; x + 1 < width; ++x)
      out[x] = (s[x] ^ 1) & up[x - 1] & up[x] & up[x + 1] & in[x - 1] & in[x] & in[x + 1] & down[x - 1] & down[x] & down[x + 1];
  }
  Areas areas(deep.data(), height, width, 1, true);
  std::vector<Box> out;
  std::vector<uint8_t> seen(areas.boxes.size());
  for (const Run &run : areas.runs) {
    const int label = areas.root(run.label);
    if (std::exchange(seen[label], 1))
      continue;
    const Box &box = areas.boxes[label];
    if (box.area > speck && box.right - box.left < largest && box.bottom - box.top < largest)
      out.push_back(box);
  }
  return out;
}

} // namespace

extern "C" {

// <levels> may be null, then <k> holds for the whole page.
void ink_threshold(const uint8_t *gray, int height, int width, int window, double k, const float *levels, int tile, uint8_t *out) {
  threshold(height, width, window, Levels(height, width, k, levels, tile), out, [&](int y, double *row) {
    std::copy_n(gray + size_t(y) * width, width, row);
  });
}

void ink_blur(const uint8_t *gray, int height, int width, const float *kernel, int taps, float *out) {
  Blurred blurred(gray, height, width, kernel, taps);
  for (int y = 0; y < height; ++y)
    blurred.row(y, out + size_t(y) * width);
}

void ink_sharpened(const uint8_t *gray, int height, int width, const float *kernel, int taps, float amount, int window, double k, const float *levels, int tile, uint8_t *out) {
  Blurred blurred(gray, height, width, kernel, taps);
  const int places = window + 1; // the row that comes in must not push out the one that goes
  std::vector<std::vector<float>> rows(places, std::vector<float>(width)); // row y is in place y % places
  std::vector<int> held(places, -1);
  threshold(height, width, window, Levels(height, width, k, levels, tile), out, [&](int y, double *row) {
    std::vector<float> &sharp = rows[y % places];
    if (std::exchange(held[y % places], y) != y) {
      blurred.row(y, sharp.data());
      const uint8_t *g = gray + size_t(y) * width;
      for (int x = 0; x < width; ++x)
        sharp[x] = std::min(std::max(float(g[x]) + amount * (float(g[x]) - sharp[x]), 0.f), 255.f);
    }
    std::copy(sharp.begin(), sharp.end(), row);
  });
}

// K of the threshold for each tile of a page: lower where the letters are pale. Returns how many are.
//
// The threshold asks for ink that is a fifth darker than what is around it. In pale print thin
// strokes are not, and letters fall to pieces. So this looks how dark the letters near a tile are
// next to their paper. Of each letter only the middle of its strokes counts, as the edges are
// blurred, and each has one vote. Print as dark as usual keeps <k>. A page may have pale notes
// beside dark text, so the page as a whole decides only where there are few letters near.
// <out> has (height / tile + 1) * (width / tile + 1) places.
int ink_levels(const uint8_t *gray, const uint8_t *ink, int height, int width, int ppi, double k, double pale, double least, int tile, float *out) {
  const int across = width / tile + 1, down = height / tile + 1;
  Areas marks(ink, height, width, 1, true);
  const int edge = std::max(1, (ppi + 200) / 400), small = ppi / 40, large = ppi / 2;
  std::vector<int64_t> sums(marks.boxes.size()), counts(marks.boxes.size());
  for (int y = edge; y + edge < height; ++y) {
    const uint8_t *g = gray + size_t(y) * width, *in = ink + size_t(y) * width;
    for (size_t i = marks.rows[y]; i < marks.rows[y + 1]; ++i) {
      const Run &run = marks.runs[i];
      if (run.end - run.start <= 2 * edge)
        continue;
      const int label = marks.root(run.label);
      const Box &box = marks.boxes[label];
      const int side = std::max(box.right - box.left, box.bottom - box.top);
      if (side < small || side > large)
        continue;
      for (int x = run.start + edge; x < run.end - edge; ++x) {
        bool inside = true;
        for (int v = -edge; v <= edge && inside; ++v)
          for (int u = -edge; u <= edge; ++u)
            inside &= in[ptrdiff_t(v) * width + x + u] != 0;
        if (inside)
          sums[label] += g[x], ++counts[label];
      }
    }
  }
  std::vector<int> paper(size_t(across) * down, 255); // the lightest tenth of a tile begins here
  for (int t = 0; t < down; ++t)
    for (int s = 0; s < across; ++s) {
      const int left = s * tile, right = std::min(left + tile, width), top = t * tile, bottom = std::min(top + tile, height);
      int seen[256] = {}, rest = (right - left) * (bottom - top) / 10, value = 255;
      if (right <= left || bottom <= top)
        continue;
      for (int y = top; y < bottom; ++y)
        for (int x = left; x < right; ++x)
          ++seen[gray[size_t(y) * width + x]];
      while (value > 1 && (rest -= seen[value]) >= 0)
        --value;
      paper[size_t(t) * across + s] = value;
    }
  std::vector<std::vector<double>> letters(size_t(across) * down);
  std::vector<double> all, near;
  for (size_t i = 0; i < sums.size(); ++i)
    if (counts[i] >= 4) {
      const Box &box = marks.boxes[i];
      const size_t at = size_t((box.top + box.bottom) / 2 / tile) * across + (box.left + box.right) / 2 / tile;
      all.push_back(1 - double(sums[i]) / double(counts[i]) / paper[at]);
      letters[at].push_back(all.back());
    }
  const auto middle = [](std::vector<double> &of) {
    std::nth_element(of.begin(), of.begin() + of.size() / 2, of.end());
    return of[of.size() / 2];
  };
  const double whole = all.size() < 20 ? 1 : middle(all);
  int lower = 0;
  for (int t = 0; t < down; ++t)
    for (int s = 0; s < across; ++s) {
      near.clear();
      for (int v = std::max(t - 1, 0); v <= std::min(t + 1, down - 1); ++v)
        for (int u = std::max(s - 1, 0); u <= std::min(s + 1, across - 1); ++u)
          near.insert(near.end(), letters[size_t(v) * across + u].begin(), letters[size_t(v) * across + u].end());
      const double dark = std::clamp((near.size() < 6 ? whole : middle(near)) / pale, 0.0, 1.0);
      out[size_t(t) * across + s] = float(std::max(k * dark * dark, least));
      lower += dark < 1;
    }
  return lower;
}

// Changes <ink>. <sharp> becomes the ink that both have. Returns how many loops were opened.
int ink_open_loops(uint8_t *ink, uint8_t *sharp, int height, int width, int speck, int largest, int around) {
  const size_t size = size_t(height) * width;
  for (size_t i = 0; i < size; ++i)
    sharp[i] &= ink[i];
  const std::vector<Box> filled = filled_gaps(ink, sharp, height, width, speck, largest);
  Areas before(ink, height, width, 0, false), after(sharp, height, width, 0, false);
  std::vector<uint8_t> seen(before.boxes.size());
  int opened = 0;
  for (int y = 0; y < height; ++y)
    for (size_t i = before.rows[y]; i < before.rows[y + 1]; ++i) {
      const int label = before.root(before.runs[i].label);
      if (std::exchange(seen[label], 1))
        continue;
      const Box &hole = before.boxes[label];
      if (hole.area < speck || hole.right - hole.left >= largest || hole.bottom - hole.top >= largest)
        continue;
      const Box &now = after.at(before.runs[i].start, y);
      if (now.right - now.left < largest && now.bottom - now.top < largest)
        continue; // still a loop
      const int left = std::max(hole.left - around, 0), right = std::min(hole.right + around, width);
      for (int v = std::max(hole.top - around, 0); v < std::min(hole.bottom + around, height); ++v)
        std::copy(sharp + size_t(v) * width + left, sharp + size_t(v) * width + right, ink + size_t(v) * width + left);
      ++opened;
    }
  for (const Box &gap : filled) {
    const int left = std::max(gap.left - around, 0), right = std::min(gap.right + around, width);
    for (int v = std::max(gap.top - around, 0); v < std::min(gap.bottom + around, height); ++v)
      std::copy(sharp + size_t(v) * width + left, sharp + size_t(v) * width + right, ink + size_t(v) * width + left);
  }
  return opened;
}

int ink_marks(const uint8_t *ink, int height, int width) { return Areas(ink, height, width, 1, true).count; }
}
