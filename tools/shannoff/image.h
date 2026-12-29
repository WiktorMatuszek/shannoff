// What pages are made of here, and their rounding.
#pragma once

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <vector>

using Box = cv::Rect;

// To the nearest whole number, halves to the even one.
inline int nearest(double value) { return int(std::nearbyint(value)); }

inline uint8_t byte_of(float value) { return uint8_t(std::clamp(std::nearbyintf(value), 0.0f, 255.0f)); }

// Boxes of a mask made blank.
inline cv::Mat without(const cv::Mat &ink, const std::vector<Box> &boxes) {
  cv::Mat out = ink.clone();
  for (const Box &box : boxes)
    out(box).setTo(0);
  return out;
}
