// The ink of a scanned page. The work on pixels is done by tools/page/ink.cpp.
#pragma once

#include "image.h"

extern "C" {
void ink_threshold(const uint8_t *gray, int height, int width, int window, double k, const float *levels, int tile, uint8_t *out);
void ink_sharpened(const uint8_t *gray, int height, int width, const float *kernel, int taps, float amount, int window, double k, const float *levels, int tile, uint8_t *out);
int ink_levels(const uint8_t *gray, const uint8_t *ink, int height, int width, int ppi, double k, double pale, double least, int tile, float *out);
int ink_open_loops(uint8_t *ink, uint8_t *sharp, int height, int width, int speck, int largest, int around);
int ink_marks(const uint8_t *ink, int height, int width);
}

constexpr double K = 0.2;      // of the threshold
constexpr double PALE = 0.62;  // letters lighter than this next to the paper get a lower threshold
constexpr double LEAST = 0.08; // K for the palest. Below it the grain of the paper comes through.
constexpr float AMOUNT = 5;    // of sharpening. Chosen on pages 0076 to 0080 of the Jones tables, checked on others.
constexpr double BLUR = 1.5;   // px at 400 ppi, about the blur of a scanner
constexpr int SPECK = 3;       // px. A smaller hole is noise.
constexpr int AROUND = 5;      // px from a loop that may change
constexpr double CROWDED = 600; // marks per square inch. Type of 5 points has at most 400, the cloth of a cover 2000.
constexpr int DUST = 6;        // px

inline cv::Mat gray_of(const cv::Mat &image) {
  if (image.channels() == 1)
    return image;
  cv::Mat gray;
  cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
  return gray;
}

// K of the threshold for each tile of a page, or nothing where it is K everywhere.
struct Levels {
  int tile = 0;
  std::vector<float> k;
  const float *data() const { return k.empty() ? nullptr : k.data(); }
};

// Lower where the letters are pale, see ink.cpp. <ink> is what the threshold finds with K.
inline Levels levels_of(const cv::Mat &gray, const cv::Mat &ink, int ppi) {
  Levels out{std::max(ppi / 4, 1), {}};
  out.k.resize(size_t(gray.rows / out.tile + 1) * (gray.cols / out.tile + 1));
  if (!ink_levels(gray.data, ink.data, gray.rows, gray.cols, ppi, K, PALE, LEAST, out.tile, out.k.data()))
    out.k.clear();
  return out;
}

// Sauvola threshold with a window of about 1/8 inch. 1 for ink.
inline cv::Mat binarise(const cv::Mat &gray, int ppi, const Levels &levels = {}) {
  cv::Mat ink(gray.size(), CV_8U);
  ink_threshold(gray.data, gray.rows, gray.cols, (ppi / 8) | 1, K, levels.data(), levels.tile, ink.data);
  return ink;
}

// Opens the loops of a mask that the threshold closed, and returns how many there were.
//
// In small print the gap of a 3 is only a little lighter than its strokes. The threshold
// fills it, and the mask shows an 8 before any codec has touched it. Sharpening the whole
// page would bring the gaps back, but it also roughens every edge and doubles the file.
// So the sharpened scan has one right only: where it opens a loop of the mask, or has paper
// where the mask is solid, it may take ink away around that place. It never adds ink, and it
// knows nothing about letters.
inline int open_loops(cv::Mat &ink, const cv::Mat &gray, int ppi, const Levels &levels = {}) {
  const double sigma = BLUR * ppi / 400;
  const cv::Mat kernel = cv::getGaussianKernel(nearest(8 * sigma + 1) | 1, sigma, CV_32F);
  cv::Mat sharp(gray.size(), CV_8U);
  ink_sharpened(gray.data, gray.rows, gray.cols, kernel.ptr<float>(), kernel.rows, AMOUNT, (ppi / 8) | 1, K, levels.data(), levels.tile, sharp.data);
  return ink_open_loops(ink.data, sharp.data, ink.rows, ink.cols, SPECK, ppi / 4, AROUND);
}

// The ink of a page, and how many loops were opened.
inline cv::Mat mask_of(const cv::Mat &gray, int ppi, int &opened) {
  opened = 0;
  if (std::all_of(gray.begin<uint8_t>(), gray.end<uint8_t>(), [](uint8_t v) { return !v || v == 255; })) {
    cv::Mat ink = gray < 128; // already 1-bit. A threshold would hollow out large black areas.
    return ink & 1;
  }
  cv::Mat ink = binarise(gray, ppi);
  const Levels levels = levels_of(gray, ink, ppi);
  if (levels.data())
    ink = binarise(gray, ppi, levels);
  opened = open_loops(ink, gray, ppi, levels);
  return ink;
}

// <area> in pixels
inline bool crowded(const cv::Mat &ink, int ppi, double area) { return ink_marks(ink.data, ink.rows, ink.cols) > CROWDED * area / (double(ppi) * ppi); }

// The ink without its specks.
inline cv::Mat dusted(const cv::Mat &ink) {
  cv::Mat marks, stats, centres;
  const int count = cv::connectedComponentsWithStats(ink, marks, stats, centres);
  std::vector<uint8_t> keep(count);
  for (int i = 1; i < count; ++i)
    keep[i] = stats.at<int>(i, cv::CC_STAT_AREA) > DUST;
  cv::Mat out(ink.size(), CV_8U);
  for (int y = 0; y < ink.rows; ++y)
    for (int x = 0; x < ink.cols; ++x)
      out.at<uint8_t>(y, x) = keep[marks.at<int>(y, x)];
  return out;
}

// Smooths a page that is texture and not type, such as the cloth of a cover. Says whether it did.
//
// Its mask is a hundred thousand specks. They say nothing, and comparing them all takes
// hours. Specks go first: they are often enough, and the blur that takes small type with
// it is not needed.
inline bool calm(const cv::Mat &image, cv::Mat &ink, int ppi) {
  const double area = double(ink.total());
  if (!crowded(ink, ppi, area))
    return false;
  for (const int blur : {0, 1, 2, 4, 8}) {
    if (blur) {
      cv::Mat soft;
      cv::GaussianBlur(image, soft, {}, double(blur * ppi) / 400);
      ink = binarise(gray_of(soft), ppi);
    }
    ink = dusted(ink);
    if (!crowded(ink, ppi, area))
      break;
  }
  return true;
}

// Whether a colour page is no page of type, but the cloth of a cover or a print in tones.
//
// Outside its pictures it has more marks than type could have, dust not counted, or more ink.
// Next to pictures type covers up to 14% of a page in the corpus, and the cloth of covers 28 to 35%.
inline bool texture(const cv::Mat &ink, const std::vector<Box> &boxes, int ppi) {
  double free = double(ink.total());
  for (const Box &box : boxes)
    free -= double(box.width) * box.height;
  if (free <= 0)
    return false;
  const cv::Mat clean = dusted(ink);
  return crowded(clean, ppi, free) || (free < 0.7 * double(ink.total()) && cv::countNonZero(clean) > 0.25 * free);
}
