// The parallel() of tools/common for the browser.
//
// A thread that ends there is only given back once the page's own thread gets a turn, and that
// waits for the result. So the threads stay, and wait for the next call.
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <functional>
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

class Crew {
public:
  static Crew &get() {
    static Crew *crew = new Crew; // never torn down, the page drops the whole program
    return *crew;
  }

  // Runs work on all threads, this one included.
  void run(const std::function<void()> &work) {
    {
      const std::lock_guard<std::mutex> guard(lock_);
      work_ = &work, busy_ = hands_, ++round_;
    }
    start_.notify_all();
    work();
    std::unique_lock<std::mutex> guard(lock_);
    done_.wait(guard, [&] { return !busy_; });
  }

private:
  Crew() : hands_(thread_count() - 1) {
    for (int i = 0; i < hands_; ++i)
      std::thread([this] { wait_for_work(); }).detach();
  }

  void wait_for_work() {
    for (size_t seen = 0;;) {
      const std::function<void()> *work;
      {
        std::unique_lock<std::mutex> guard(lock_);
        start_.wait(guard, [&] { return round_ != seen; });
        seen = round_, work = work_;
      }
      (*work)();
      const std::lock_guard<std::mutex> guard(lock_);
      if (!--busy_)
        done_.notify_one();
    }
  }

  const int hands_;
  std::mutex lock_;
  std::condition_variable start_, done_;
  const std::function<void()> *work_ = nullptr;
  int busy_ = 0;
  size_t round_ = 0;
};

inline thread_local bool in_crew = false; // a call from inside a call does all itself

template <class Fn> void parallel(size_t n, const Fn &fn) {
  const size_t threads = std::min<size_t>(thread_count(), n);
  if (threads < 2 || in_crew) {
    for (size_t i = 0; i < n; ++i)
      fn(i);
    return;
  }
  const size_t chunk = std::max<size_t>(1, n / (threads * 32));
  std::atomic<size_t> next{0};
  std::exception_ptr error;
  std::mutex lock;
  Crew::get().run([&] {
    in_crew = true;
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
    in_crew = false;
  });
  if (error)
    std::rethrow_exception(error);
}
