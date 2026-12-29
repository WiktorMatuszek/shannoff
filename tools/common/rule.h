// Straight rules: a stroke of constant thickness between two ends.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

struct Rule2D {
  bool upright = false;
  int length = 0, across = 0;      // box, along and across the stroke
  int thick = 0, low = 0, end = 0; // thickness, and lower edge at both ends

  int width() const { return upright ? across : length; }
  int height() const { return upright ? length : across; }
};

// Pixels row by row, bottom up. Integer arithmetic, so it is the same everywhere.
inline std::vector<uint8_t> draw_rule(const Rule2D &r) {
  const int w = r.width(), h = r.height(), steps = std::max(r.length - 1, 1);
  std::vector<uint8_t> out(size_t(w) * h);
  for (int i = 0; i < r.length; ++i) {
    const int rise = (r.end - r.low) * i * 2 + steps;
    const int low = r.low + (rise >= 0 ? rise / (2 * steps) : -((-rise + 2 * steps - 1) / (2 * steps)));
    for (int j = std::max(low, 0); j < std::min(low + r.thick, r.across); ++j)
      out[r.upright ? size_t(i) * w + j : size_t(j) * w + i] = 1;
  }
  return out;
}

// Recognises a bitmap that draw_rule made.
inline bool is_rule(const std::vector<uint8_t> &pixels, int w, int h, Rule2D &r) {
  for (const bool upright : {h >= w, h < w}) {
    r.upright = upright;
    r.length = upright ? h : w;
    r.across = upright ? w : h;
    if (r.length < 4 * r.across && r.length < 100)
      continue;
    const auto slice = [&](int i, int &low, int &count) {
      low = -1, count = 0;
      for (int j = 0; j < r.across; ++j)
        if (pixels[upright ? size_t(i) * w + j : size_t(j) * w + i])
          low = low < 0 ? j : low, ++count;
    };
    int count;
    slice(0, r.low, r.thick);
    slice(r.length - 1, r.end, count);
    if (r.low >= 0 && r.end >= 0 && draw_rule(r) == pixels)
      return true;
  }
  return false;
}
