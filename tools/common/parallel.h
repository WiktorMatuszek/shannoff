// Runs fn(i) for i in [0, n) on JB2_THREADS threads, 1 by default. The calls must not
// depend on each other: every caller writes to its own slot i only, so the result does
// not depend on the number of threads.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

inline int thread_count() {
  static const int count = [] {
    const char *text = std::getenv("JB2_THREADS");
    return std::clamp(text ? std::atoi(text) : 1, 1, 256);
  }();
  return count;
}

template <class Fn> void parallel(size_t n, const Fn &fn) {
  const size_t threads = std::min<size_t>(thread_count(), n);
  if (threads < 2) {
    for (size_t i = 0; i < n; ++i)
      fn(i);
    return;
  }
  const size_t chunk = std::max<size_t>(1, n / (threads * 32));
  std::atomic<size_t> next{0};
  std::exception_ptr error;
  std::mutex lock;
  const auto work = [&] {
    try {
      for (size_t first; (first = next.fetch_add(chunk)) < n;)
        for (size_t i = first; i < std::min(first + chunk, n); ++i)
          fn(i);
    } catch (...) {
      const std::lock_guard<std::mutex> guard(lock);
      if (!error)
        error = std::current_exception();
      next = n;
    }
  };
  std::vector<std::thread> pool;
  for (size_t t = 1; t < threads; ++t)
    pool.emplace_back(work);
  work();
  for (std::thread &t : pool)
    t.join();
  if (error)
    std::rethrow_exception(error);
}
