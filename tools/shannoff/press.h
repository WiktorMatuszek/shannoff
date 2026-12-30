// A colour page as printed matter instead of a picture.
//
// DjVu codes the paper of every page, and three quarters of that is grain. Here a book
// file holds only what a reader could point at:
//
// * the ink mask, a .shn file,
// * the paper: a coarse grid of colours per page,
// * the press and the scanner: one small kernel per colour channel and book that turns
//   the hard mask into soft, tinted edges, and a gain per page,
// * the grain, if wanted: its strength in three bands per book. The decoder makes grain of
//   the same look from a fixed seed. It is not the grain of the scan,
// * pictures: rectangles with an ordinary image codec, coarser than the text.
//
// Everything is quantised and written to one file, and the decoder reads nothing else.
#pragma once

#include "document.h"
#include "image.h"
#include "process.h"
#include "random.h"

#include <lzma.h>

#include <chrono>
#include <condition_variable>
#include <functional>
#include <regex>

extern "C" {
int64_t press_near(const uint8_t *ink, int height, int width, int radius, uint8_t *out);
void press_sums(const uint8_t *image, const uint8_t *ink, const uint8_t *near, int height, int width, const uint8_t *grid, int rows, int columns, int radius,
                const int64_t *picks, int64_t count, double *gram, double *right);
void press_page(const uint8_t *image, const uint8_t *ink, const uint8_t *cover, int height, int width, const uint8_t *grid, int rows, int columns, const float *kernel, int radius,
                int bands, double *tones, double *strength);
// LAPACK: least squares, and a set of linear equations
void dgelsd_(const int *m, const int *n, const int *nrhs, double *a, const int *lda, double *b, const int *ldb, double *s, const double *rcond, int *rank, double *work, const int *lwork, int *iwork, int *info);
void dgesv_(const int *n, const int *nrhs, double *a, const int *lda, int *ipiv, double *b, const int *ldb, int *info);
}

constexpr int RADIUS = 4;             // of the kernel, in pixels
constexpr int SIDE = 2 * RADIUS + 1, TERMS = SIDE * SIDE;
constexpr int64_t SAMPLES = 60000;    // pixels of a page that the kernel is fitted to
constexpr float KERNEL_STEP = 1.f / 512;
constexpr double GAIN_STEP = 1.0 / 64;
constexpr double CELL = 0.75;         // inches per cell of the paper grid
constexpr int BANDS = 3;              // of grain, each half as fine as the last
constexpr double GRAIN_STEP = 1.0 / 16;
constexpr size_t MOST_PICTURES = 255; // of a page, their number is one byte in the file
// Pictures and grain that look as good as DjVu by LPIPS (0.080 to 0.086), not by SSIM (0.90 to 0.95)
constexpr double PICTURE_PPI = 200;
constexpr const char *DISTANCE = "2.5";
constexpr double NOISE = 0.5; // share of the grain to keep

// ---- finding pictures ----

// Colour of blank paper all over a page that is lit unevenly: a robust quadratic. The page is float BGR.
inline cv::Mat lit_paper(const cv::Mat &small) {
  const int width = small.cols, height = small.rows, count = width * height;
  std::vector<std::array<double, 6>> terms(count);
  const auto place = [](int i, int n) { return n > 1 ? i * (2.0 / (n - 1)) - 1 : -1; };
  for (int i = 0; i < count; ++i) {
    const double x = place(i % width, width), y = place(i / width, height);
    terms[i] = {1, x, y, x * x, x * y, y * y};
  }
  const float *flat = small.ptr<float>();
  std::vector<float> greens(count);
  for (int i = 0; i < count; ++i)
    greens[i] = flat[3 * i + 1];
  std::sort(greens.begin(), greens.end());
  const double at = 0.6 * (count - 1);
  const int under = int(at);
  const double low = greens[under], high = greens[std::min(under + 1, count - 1)], part = at - under;
  const double limit = part < 0.5 ? low + (high - low) * part : high - (high - low) * (1 - part);
  std::vector<uint8_t> keep(count);
  for (int i = 0; i < count; ++i)
    keep[i] = flat[3 * i + 1] >= limit;
  std::vector<double> fit(size_t(count) * 3);
  for (int round = 0; round < 6; ++round) {
    const int rows = int(std::count(keep.begin(), keep.end(), 1)), columns = 6, sides = 3, longer = std::max(rows, 6);
    std::vector<double> a(size_t(rows) * 6), b(size_t(longer) * 3);
    for (int i = 0, r = 0; i < count; ++i)
      if (keep[i]) {
        for (int k = 0; k < 6; ++k)
          a[size_t(k) * rows + r] = terms[i][k];
        for (int c = 0; c < 3; ++c)
          b[size_t(c) * longer + r] = flat[3 * i + c];
        ++r;
      }
    double values[6], size = 0;
    const double least = std::numeric_limits<double>::epsilon() * longer;
    if (!std::all_of(b.begin(), b.end(), [](double v) { return std::isfinite(v); }))
      throw Failure("the light of a page cannot be fitted");
    int whole[512], rank = 0, info = 0, query = -1;
    dgelsd_(&rows, &columns, &sides, a.data(), &rows, b.data(), &longer, values, &least, &rank, &size, &query, whole, &info);
    std::vector<double> work(size_t(std::max(size, 1.0)));
    query = int(work.size());
    dgelsd_(&rows, &columns, &sides, a.data(), &rows, b.data(), &longer, values, &least, &rank, work.data(), &query, whole, &info);
    if (info)
      throw Failure("the light of a page cannot be fitted");
    int kept = 0;
    for (int i = 0; i < count; ++i) {
      for (int c = 0; c < 3; ++c) {
        double sum = 0;
        for (int k = 0; k < 6; ++k)
          sum += terms[i][k] * b[size_t(c) * longer + k];
        fit[size_t(i) * 3 + c] = sum;
      }
      const double off = flat[3 * i + 1] - fit[size_t(i) * 3 + 1];
      kept += keep[i] = off > -8 && off < 16;
    }
    if (kept < 500)
      break;
  }
  cv::Mat out(small.size(), CV_32FC3);
  std::copy(fit.begin(), fit.end(), out.ptr<float>());
  return out;
}

// Boxes that overlap become one.
inline std::vector<Box> joined(std::vector<Box> boxes) {
  for (bool merged = true; merged;) {
    merged = false;
    for (size_t i = 0; i < boxes.size() && !merged; ++i)
      for (size_t k = 0; k < boxes.size(); ++k)
        if (k != i && (boxes[i] & boxes[k]).area() > 0) {
          const Box both = boxes[i] | boxes[k];
          boxes.erase(boxes.begin() + long(std::max(i, k))), boxes.erase(boxes.begin() + long(std::min(i, k)));
          boxes.push_back(both);
          merged = true;
          break;
        }
  }
  return boxes;
}

// Boxes of photographs and tinted plates.
//
// Between lines of type or strokes of a drawing the paper shows through within a sixth
// of an inch. In a photograph it does not, and in a coloured drawing it has a tint.
inline std::vector<Box> pictures(const cv::Mat &image, int ppi) {
  const double scale = ppi / 50.0;
  const auto square = [](int side) { return cv::Mat::ones(side, side, CV_8U); };
  cv::Mat small, wide, relative, mean;
  cv::resize(image, small, {nearest(image.cols / scale), nearest(image.rows / scale)}, 0, 0, cv::INTER_AREA);
  small.convertTo(small, CV_32F);
  const cv::Mat paper = cv::max(lit_paper(small), cv::Scalar::all(1));
  cv::dilate(small, wide, square(9));
  cv::divide(wide, paper, wide);
  cv::divide(small, paper, relative);
  cv::blur(relative, mean, {5, 5});
  cv::Mat dark(small.size(), CV_8U), tint(small.size(), CV_8U);
  for (int i = 0; i < int(small.total()); ++i) {
    const float *w = wide.ptr<float>() + 3 * i, *m = mean.ptr<float>() + 3 * i;
    dark.data[i] = std::min({w[0], w[1], w[2]}) < 0.86f;
    tint.data[i] = std::max({m[0], m[1], m[2]}) - std::min({m[0], m[1], m[2]}) > 0.12f;
  }
  cv::morphologyEx(dark, dark, cv::MORPH_OPEN, square(9));
  cv::morphologyEx(tint, tint, cv::MORPH_OPEN, square(5));
  cv::Mat solid = dark | tint;
  const int across = std::min(8, solid.cols), down = std::min(8, solid.rows); // shadows of the scan
  solid.rowRange(0, down).setTo(0), solid.rowRange(solid.rows - down, solid.rows).setTo(0);
  solid.colRange(0, across).setTo(0), solid.colRange(solid.cols - across, solid.cols).setTo(0);
  cv::morphologyEx(solid, solid, cv::MORPH_CLOSE, square(15));
  cv::dilate(solid, solid, square(9));
  cv::Mat marks, stats, centres;
  std::vector<Box> boxes, out;
  for (int i = 1, count = cv::connectedComponentsWithStats(solid, marks, stats, centres); i < count; ++i)
    if (const int *s = stats.ptr<int>(i); s[2] >= 18 && s[3] >= 18 && s[4] >= 400)
      boxes.push_back({s[0], s[1], s[2], s[3]});
  for (const Box &b : joined(boxes)) {
    const int x = int(b.x * scale), y = int(b.y * scale);
    out.push_back({x, y, std::min(int((b.x + b.width) * scale), image.cols) - x, std::min(int((b.y + b.height) * scale), image.rows) - y});
  }
  std::stable_sort(out.begin(), out.end(), [](const Box &a, const Box &b) { return int64_t(a.width) * a.height > int64_t(b.width) * b.height; });
  out.resize(std::min(out.size(), MOST_PICTURES)); // the others stay in the mask
  return out;
}

// ---- the model, shared by both sides ----

inline cv::Size grid_size(int height, int width, int ppi) { return {std::max(2, nearest(width / double(ppi) / CELL)), std::max(2, nearest(height / double(ppi) / CELL))}; }

inline cv::Mat paper_field(const cv::Mat &grid, int height, int width) {
  cv::Mat colours, out;
  grid.convertTo(colours, CV_32F);
  cv::resize(colours, out, {width, height}, 0, 0, cv::INTER_CUBIC);
  return out;
}

struct Kernel {
  std::array<cv::Mat, 3> of; // float, for blue, green and red
};

struct Layers {
  cv::Mat mask;
  cv::Mat grid; // of paper colours, empty for a page of ink only
  Kernel kernel;
  double gain = 0;
  std::array<std::array<float, 2>, BANDS> strength{}; // of the grain
  std::vector<std::pair<Box, cv::Mat>> pictures;      // each at its own resolution

  bool colour() const { return !grid.empty(); }

  // The colour of a large area of ink, BGR.
  std::array<double, 3> ink() const {
    std::array<double, 3> out{};
    for (int c = 0; c < 3; ++c) {
      int64_t sum = 0;
      for (size_t i = 0; i < grid.total(); ++i)
        sum += grid.data[3 * i + c];
      float cover = 0;
      for (int i = 0; i < TERMS; ++i)
        cover += kernel.of[c].ptr<float>()[i];
      out[c] = double(sum) / double(grid.total()) * double(1 - std::clamp(cover * float(gain), 0.f, 1.f));
    }
    return out;
  }

  // The whole page as BGR.
  cv::Mat drawn(bool with_grain, uint32_t seed) const {
    const int width = mask.cols, height = mask.rows;
    cv::Mat page = paper_field(grid, height, width), ink, cover;
    mask.convertTo(ink, CV_32F);
    for (int c = 0; c < 3; ++c) {
      cv::filter2D(ink, cover, CV_32F, kernel.of[c], {-1, -1}, 0, cv::BORDER_CONSTANT);
      for (int y = 0; y < height; ++y) {
        float *to = page.ptr<float>(y);
        const float *dark = cover.ptr<float>(y);
        for (int x = 0; x < width; ++x)
          to[3 * x + c] *= 1 - std::clamp(dark[x] * float(gain), 0.f, 1.f);
      }
    }
    if (with_grain && std::any_of(strength.begin(), strength.end(), [](const auto &s) { return s[0] || s[1]; }))
      page += grain(height, width, seed);
    for (const auto &[box, picture] : pictures) {
      cv::Mat large;
      cv::resize(picture, large, box.size(), 0, 0, cv::INTER_CUBIC);
      large.convertTo(page(box), CV_32F);
    }
    cv::Mat out(height, width, CV_8UC3);
    for (int y = 0; y < height; ++y)
      std::transform(page.ptr<float>(y), page.ptr<float>(y) + 3 * width, out.ptr(y), byte_of);
    return out;
  }

private:
  // Noise with the given standard deviation (band, grey or colour) in each band.
  cv::Mat grain(int height, int width, uint32_t seed) const {
    Random random(seed);
    cv::Mat out = cv::Mat::zeros(height, width, CV_32FC3);
    for (int band = 0; band < BANDS; ++band) {
      cv::Mat grey((height + (1 << band) - 1) >> band, (width + (1 << band) - 1) >> band, CV_32F), noise(grey.size(), CV_32FC3);
      random.normal(grey.ptr<float>(), grey.total());
      const auto [plain, tinted] = strength[band];
      float *to = noise.ptr<float>();
      if (tinted)
        random.normal(to, noise.total() * 3);
      for (size_t i = 0; i < grey.total(); ++i)
        for (int c = 0; c < 3; ++c)
          to[3 * i + c] = tinted ? grey.ptr<float>()[i] * plain + to[3 * i + c] * tinted : grey.ptr<float>()[i] * plain;
      if (band)
        cv::resize(noise, noise, {width, height}, 0, 0, cv::INTER_LINEAR);
      out += noise;
    }
    return out;
  }
};

// ---- encoder ----

// Median paper colour in each cell. Cells without paper take their neighbours'.
inline cv::Mat fit_paper(const cv::Mat &image, const cv::Mat &hidden, int ppi) {
  constexpr int FINE = 24, OVER = 6;
  const cv::Size size = grid_size(hidden.rows, hidden.cols, ppi), fine(size.width * FINE, size.height * FINE);
  cv::Mat small, open, free;
  cv::resize(image, small, fine, 0, 0, cv::INTER_AREA);
  hidden.convertTo(open, CV_32F, -1, 1);
  cv::resize(open, free, fine, 0, 0, cv::INTER_AREA);
  cv::Mat grid = cv::Mat::zeros(size, CV_32FC3), known = cv::Mat::zeros(size, CV_32F);
  std::array<std::vector<uint8_t>, 3> found;
  for (int r = 0; r < size.height; ++r)
    for (int c = 0; c < size.width; ++c) {
      for (auto &f : found)
        f.clear();
      for (int y = std::max(0, r * FINE - OVER); y < std::min(fine.height, (r + 1) * FINE + OVER); ++y)
        for (int x = std::max(0, c * FINE - OVER); x < std::min(fine.width, (c + 1) * FINE + OVER); ++x)
          if (free.at<float>(y, x) > 0.98f)
            for (int k = 0; k < 3; ++k)
              found[k].push_back(small.at<cv::Vec3b>(y, x)[k]);
      const size_t n = found[0].size();
      if (n < 30)
        continue;
      for (int k = 0; k < 3; ++k) {
        std::sort(found[k].begin(), found[k].end());
        grid.at<cv::Vec3f>(r, c)[k] = float(found[k][(n - 1) / 2] + found[k][n / 2]) / 2;
      }
      known.at<float>(r, c) = 1;
    }
  cv::Mat out(size, CV_8UC3, cv::Scalar::all(255));
  if (!cv::countNonZero(known))
    return out;
  cv::Mat weight = known.clone(), total = grid.clone();
  for (double sigma = 1; cv::countNonZero(weight < 1e-3f); sigma *= 1.5) {
    cv::Mat a, b;
    cv::GaussianBlur(known, a, {}, sigma), cv::GaussianBlur(grid, b, {}, sigma);
    weight = known + a, total = grid + b;
  }
  for (int i = 0; i < int(size.area()); ++i)
    for (int k = 0; k < 3; ++k)
      out.data[3 * i + k] = byte_of(known.ptr<float>()[i] > 0 ? grid.ptr<float>()[3 * i + k] : total.ptr<float>()[3 * i + k] / std::max(weight.ptr<float>()[i], 1e-6f));
  return out;
}

inline cv::Mat covered(const cv::Mat &ink, const std::vector<Box> &boxes) {
  cv::Mat cover;
  cv::dilate(ink, cover, cv::Mat::ones(9, 9, CV_8U));
  for (const Box &box : boxes)
    cover(box).setTo(1);
  return cover;
}

inline lzma_filter *paper_filter() { // that of all packed parts
  static lzma_options_lzma options;
  static lzma_filter filters[2] = {{LZMA_FILTER_LZMA2, &options}, {LZMA_VLI_UNKNOWN, nullptr}};
  static const bool ready = [] {
    lzma_lzma_preset(&options, 9 | LZMA_PRESET_EXTREME);
    options.lc = options.lp = options.pb = 0;
    return true;
  }();
  (void)ready;
  return filters;
}

inline std::string pack(const void *data, size_t size) {
  std::string out(size + size / 2 + 4096, '\0');
  size_t used = 0;
  if (lzma_raw_buffer_encode(paper_filter(), nullptr, static_cast<const uint8_t *>(data), size, reinterpret_cast<uint8_t *>(out.data()), &used, out.size()) != LZMA_OK)
    throw Failure("cannot pack a part of the file");
  out.resize(used);
  return out;
}

// <size> bytes, no more and no less.
inline std::string unpack(const std::string &data, size_t size) {
  std::string out(size + 1, '\0');
  size_t from = 0, used = 0;
  if (lzma_raw_buffer_decode(paper_filter(), nullptr, reinterpret_cast<const uint8_t *>(data.data()), &from, data.size(), reinterpret_cast<uint8_t *>(out.data()), &used, out.size()) != LZMA_OK || used != size)
    throw Failure("damaged .shnf file");
  out.resize(size);
  return out;
}

template <class T> void append(std::string &to, T value) { to.append(reinterpret_cast<const char *>(&value), sizeof value); } // lowest byte first

inline std::string encode_picture(const cv::Mat &crop, int ppi) {
  const double scale = std::min(1.0, PICTURE_PPI / ppi);
  cv::Mat small;
  cv::resize(crop, small, {std::max(8, nearest(crop.cols * scale)), std::max(8, nearest(crop.rows * scale))}, 0, 0, cv::INTER_AREA);
  const Workplace work;
  const std::string from = work.path / "a.png", to = work.path / "a.jxl";
  if (!cv::imwrite(from, small))
    throw Failure("cannot write " + from);
  run({"cjxl", "-d", DISTANCE, "-e", "9", "--num_threads=1", from, to});
  return slurp(to);
}

struct Colour { // a page that waits on disk
  std::function<cv::Mat()> image, ink; // the scan, and its mask without pictures
  std::vector<Box> boxes;
  cv::Size size;
};

// Writes a book. Up to <jobs> pages are in work at once, the file does not depend on it.
inline std::string encode_press(const std::vector<Colour> &pages, const std::string &masks, int ppi, int jobs) {
  const int count = int(pages.size());
  if (count > 65535)
    throw Failure("a colour file holds at most 65535 pages");
  double largest = 0;
  for (const Colour &p : pages)
    largest = std::max(largest, double(p.size.area()));
  const int threads = at_once(jobs, largest);
  std::vector<cv::Mat> grids(count);
  std::vector<std::vector<double>> grams(count), rights(count);
  std::vector<uint8_t> printed(count);
  // Pages draw their samples from one source, each after the page before it.
  Random random(0);
  std::mutex lock;
  std::condition_variable changed;
  int turn = 0;
  bool broken = false;
  each(threads, count, [&](int i) {
    try {
      const cv::Mat image = pages[i].image(), ink = pages[i].ink();
      grids[i] = fit_paper(image, covered(ink, pages[i].boxes), ppi);
      cv::Mat near(ink.size(), CV_8U);
      const int64_t found = press_near(ink.data, ink.rows, ink.cols, RADIUS, near.data);
      std::vector<int64_t> picks(size_t(std::min(found, SAMPLES)));
      {
        std::unique_lock<std::mutex> hold(lock);
        while (turn != i && !broken && !stopped) // a page that a signal kept from starting takes no turn
          changed.wait_for(hold, std::chrono::milliseconds(200));
        check_stopped();
        if (broken)
          return;
        if (found)
          random.below(uint64_t(found), picks.data(), picks.size());
        ++turn;
      }
      changed.notify_all();
      std::sort(picks.begin(), picks.end());
      grams[i].assign(size_t(TERMS) * TERMS, 0), rights[i].assign(size_t(TERMS) * 3, 0);
      press_sums(image.data, ink.data, near.data, ink.rows, ink.cols, grids[i].data, grids[i].rows, grids[i].cols, RADIUS, picks.data(), int64_t(picks.size()), grams[i].data(), rights[i].data());
      printed[i] = cv::countNonZero(ink) > 0;
    } catch (...) {
      const std::lock_guard<std::mutex> hold(lock);
      broken = true;
      changed.notify_all();
      throw;
    }
  });

  std::vector<double> gram(size_t(TERMS) * TERMS), right(size_t(TERMS) * 3), solved(right.size());
  for (int i = 0; i < count; ++i) {
    std::transform(gram.begin(), gram.end(), grams[i].begin(), gram.begin(), std::plus<>());
    std::transform(right.begin(), right.end(), rights[i].begin(), right.begin(), std::plus<>());
  }
  double trace = 0;
  for (int i = 0; i < TERMS; ++i)
    trace += gram[size_t(i) * TERMS + i];
  if (!std::all_of(gram.begin(), gram.end(), [](double v) { return std::isfinite(v); }) || (!trace && std::count(printed.begin(), printed.end(), 1)))
    throw Failure("no ink was sampled");
  for (int i = 0; i < TERMS; ++i) {
    gram[size_t(i) * TERMS + i] += std::max(trace * 1e-5, 1e-3);
    for (int c = 0; c < 3; ++c)
      solved[size_t(c) * TERMS + i] = right[size_t(i) * 3 + c];
  }
  int terms = TERMS, sides = 3, info = 0, pivots[TERMS];
  dgesv_(&terms, &sides, gram.data(), &terms, pivots, solved.data(), &terms, &info); // <gram> is symmetric
  if (info)
    throw Failure("no ink was sampled");
  std::vector<int16_t> coded(solved.size());
  std::vector<float> kernel(solved.size());
  for (size_t i = 0; i < solved.size(); ++i) {
    coded[i] = int16_t(std::clamp(std::nearbyintf(float(solved[i]) / KERNEL_STEP), -32768.f, 32767.f));
    kernel[i] = coded[i] * KERNEL_STEP;
  }

  std::vector<uint8_t> gains(count);
  std::vector<std::array<double, BANDS * 2>> strengths(count);
  each(threads, count, [&](int i) {
    const cv::Mat image = pages[i].image(), ink = pages[i].ink(), cover = covered(ink, pages[i].boxes);
    double tones[2];
    press_page(image.data, ink.data, cover.data, ink.rows, ink.cols, grids[i].data, grids[i].rows, grids[i].cols, kernel.data(), RADIUS, BANDS, tones, strengths[i].data());
    const double gain = tones[0] / std::max(tones[1], 1e-3) / GAIN_STEP;
    if (!std::isfinite(gain))
      throw Failure("the ink of page " + std::to_string(i + 1) + " cannot be measured");
    gains[i] = uint8_t(std::clamp(std::nearbyint(gain), 1.0, 255.0));
  });
  std::string grain;
  for (int k = 0; k < BANDS * 2; ++k) {
    std::vector<double> all;
    for (const auto &s : strengths)
      all.push_back(s[k]);
    std::sort(all.begin(), all.end());
    const double middle = count % 2 ? all[count / 2] : (all[count / 2 - 1] + all[count / 2]) / 2;
    grain += char(uint8_t(std::clamp(std::nearbyint(middle * NOISE / GRAIN_STEP), 0.0, 255.0)));
  }

  std::array<int64_t, 3> sums{};
  int64_t cells = 0;
  for (const cv::Mat &grid : grids) {
    for (size_t i = 0; i < grid.total() * 3; ++i)
      sums[i % 3] += grid.data[i];
    cells += int64_t(grid.total());
  }
  std::string paper, steps;
  std::array<int, 3> mean;
  for (int c = 0; c < 3; ++c)
    mean[c] = nearest(double(sums[c]) / double(cells)), paper += char(uint8_t(mean[c]));
  for (const cv::Mat &grid : grids)
    for (int c = 0; c < 3; ++c)
      for (size_t i = 0; i < grid.total(); ++i)
        steps += char(grid.data[3 * i + c] - (i ? grid.data[3 * (i - 1) + c] : mean[c])); // wraps round
  paper += pack(steps.data(), steps.size());
  std::string press = pack(coded.data(), coded.size() * sizeof coded[0]);
  press.append(gains.begin(), gains.end());

  std::vector<std::string> chunks(count);
  each(threads, count, [&](int i) {
    std::string &chunk = chunks[i];
    chunk += char(uint8_t(pages[i].boxes.size()));
    const cv::Mat image = pages[i].boxes.empty() ? cv::Mat() : pages[i].image();
    for (const Box &box : pages[i].boxes) {
      const std::string data = encode_picture(image(box), ppi);
      for (const int number : {box.x, box.y, box.width, box.height})
        append(chunk, uint16_t(number));
      append(chunk, uint32_t(data.size()));
      chunk += data;
    }
  });
  std::string plates;
  for (const std::string &chunk : chunks)
    plates += chunk;

  std::string out = "PRS1";
  append(out, uint16_t(count)), append(out, uint16_t(ppi));
  for (const Colour &p : pages)
    append(out, uint16_t(p.size.height)), append(out, uint16_t(p.size.width));
  const std::array<const std::string *, 5> parts = {&masks, &paper, &press, &grain, &plates};
  for (const std::string *part : parts) {
    if (part->size() > UINT32_MAX)
      throw Failure("a part of the file is over 4 GB");
    append(out, uint32_t(part->size()));
  }
  for (const std::string *part : parts)
    out += *part;
  return out;
}

// ---- decoder ----

// Bytes of a file, and never those behind its end.
class Reader {
public:
  explicit Reader(std::string data) : data_(std::move(data)) {}
  std::string take(size_t size) {
    if (size > data_.size() - at_)
      throw Failure("damaged .shnf file");
    at_ += size;
    return data_.substr(at_ - size, size);
  }
  template <class T> T number() {
    T value;
    std::memcpy(&value, take(sizeof value).data(), sizeof value);
    return value;
  }
  size_t left() const { return data_.size() - at_; }

private:
  std::string data_;
  size_t at_ = 0;
};

inline cv::Mat read_mask(const fs::path &path) {
  const cv::Mat image = cv::imread(path, cv::IMREAD_GRAYSCALE);
  if (image.empty())
    throw Failure("cannot read " + path.string());
  const cv::Mat ink = image < 128;
  return ink & 1;
}

inline fs::path page_file(const fs::path &work, int index) {
  char name[32];
  std::snprintf(name, sizeof name, "p%04d.pbm", index + 1); // as shn writes them
  return work / name;
}

// The part with the ink alone.
inline std::string shapes_of(const std::string &file) {
  Reader in(file);
  if (in.take(4) != "PRS1")
    throw Failure("not a press file");
  const int count = in.number<uint16_t>();
  in.take(2 + size_t(count) * 4);
  const uint32_t length = in.number<uint32_t>();
  in.take(4 * 4);
  return in.take(length);
}

// What the file holds, page by page. <use> gets each page and its number.
template <class Use> int press_layers(const std::string &file, const fs::path &work, const Use &use) {
  Reader in(file);
  if (in.take(4) != "PRS1")
    throw Failure("not a press file");
  const int count = in.number<uint16_t>(), ppi = in.number<uint16_t>();
  if (ppi < 100 || ppi > 1200) // as the command allows. A tiny number would ask for a grid as large as the page
    throw Failure("damaged .shnf file");
  std::vector<cv::Size> sizes;
  size_t cells = 0;
  for (int i = 0; i < count; ++i) {
    const int height = in.number<uint16_t>(), width = in.number<uint16_t>();
    if (!height || !width || std::max(height, width) > LONGEST || double(height) * width > MOST)
      throw Failure("damaged .shnf file");
    sizes.push_back({width, height}), cells += size_t(grid_size(height, width, ppi).area());
  }
  std::array<uint32_t, 5> lengths;
  for (uint32_t &length : lengths)
    length = in.number<uint32_t>();
  spill(work / "mask.shn", in.take(lengths[0]));
  const std::string paper = in.take(lengths[1]), press = in.take(lengths[2]), noise = in.take(lengths[3]);
  Reader plates(in.take(lengths[4]));
  if (paper.size() < 3 || press.size() < size_t(count) || noise.size() != BANDS * 2)
    throw Failure("damaged .shnf file");
  const std::string coded = unpack(press.substr(0, press.size() - count), size_t(TERMS) * 3 * 2), steps = unpack(paper.substr(3), cells * 3);
  Kernel kernel;
  for (int c = 0; c < 3; ++c) {
    kernel.of[c].create(SIDE, SIDE, CV_32F);
    for (int i = 0; i < TERMS; ++i) {
      int16_t value;
      std::memcpy(&value, &coded[size_t(c * TERMS + i) * 2], 2);
      kernel.of[c].ptr<float>()[i] = value * KERNEL_STEP;
    }
  }
  run({"shn", "decode", work / "mask.shn", work});
  size_t used = 0;
  for (int i = 0; i < count; ++i) {
    Layers page;
    page.kernel = kernel;
    page.gain = uint8_t(press[press.size() - count + i]) * GAIN_STEP;
    for (int k = 0; k < BANDS * 2; ++k)
      page.strength[k / 2][k % 2] = uint8_t(noise[k]) * float(GRAIN_STEP);
    page.grid.create(grid_size(sizes[i].height, sizes[i].width, ppi), CV_8UC3);
    for (int c = 0; c < 3; ++c) {
      uint8_t value = uint8_t(paper[c]);
      for (size_t k = 0; k < page.grid.total(); ++k)
        page.grid.data[3 * k + c] = value = uint8_t(value + uint8_t(steps[used++])); // wraps round
    }
    page.mask = read_mask(page_file(work, i));
    std::error_code ignored;
    fs::remove(page_file(work, i), ignored);
    if (page.mask.size() != sizes[i])
      throw Failure("damaged .shnf file");
    int64_t room = 2 * int64_t(sizes[i].area()); // pictures do not overlap, so this is plenty
    for (int k = plates.number<uint8_t>(); k > 0; --k) {
      const int x = plates.number<uint16_t>(), y = plates.number<uint16_t>(), w = plates.number<uint16_t>(), h = plates.number<uint16_t>();
      spill(work / "a.jxl", plates.take(plates.number<uint32_t>()));
      if (w < 1 || h < 1 || x + w > sizes[i].width || y + h > sizes[i].height || (room -= int64_t(w) * h) < 0)
        throw Failure("damaged .shnf file");
      const std::string about = run({"jxlinfo", work / "a.jxl"}); // asked first, as a small file can hold a huge picture
      std::smatch size;
      if (!std::regex_search(about, size, std::regex(R"((\d{1,6})x(\d{1,6}))")) || std::stoi(size[1]) > std::max(8, w) || std::stoi(size[2]) > std::max(8, h))
        throw Failure("damaged .shnf file");
      run({"djxl", work / "a.jxl", work / "a.png"});
      const cv::Mat picture = cv::imread(work / "a.png");
      if (picture.empty())
        throw Failure("damaged .shnf file");
      page.pictures.push_back({{x, y, w, h}, picture});
    }
    use(page, i);
  }
  return count;
}
