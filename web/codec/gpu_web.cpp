// The Setter of tools/jb2merge/gpu.h on WebGPU. The kernels are in web/site/gpu-worker.js.
//
// WebGPU only answers to code that lets go of its thread, and the merger never does. So
// another worker does the asking: it reads this memory, and this thread sleeps until then.
#include "../../tools/jb2merge/gpu.h"

#include <algorithm>
#include <cerrno>
#include <emscripten.h>
#include <emscripten/threading.h>
#include <stdexcept>

// clang-format off
EM_JS(void, send_to_card, (const char *job, const void *data, int size, int32_t *signal), {
  Module.gpu.postMessage({ job: UTF8ToString(job), memory: wasmMemory, data, size, signal });
});
// clang-format on

namespace gpu {
namespace {

using Words = std::vector<uint32_t>;

int ask(const char *job, const void *data, size_t size) {
  alignas(8) int32_t signal[2] = {0, 0}; // whether it is done, and a number
  send_to_card(job, data, int(size), signal);
  while (!__atomic_load_n(&signal[0], __ATOMIC_ACQUIRE)) // it may wake for no reason
    if (emscripten_futex_wait(&signal[0], 0, 20000) == -ETIMEDOUT)
      throw std::runtime_error("the graphics card took too long");
  if (signal[1] < 0)
    throw std::runtime_error("the graphics card gave no answer");
  return signal[1];
}

void put(Words &to, const uint64_t *from, size_t count) {
  for (size_t i = 0; i < count; ++i)
    to.push_back(uint32_t(from[i])), to.push_back(uint32_t(from[i] >> 32));
}

void put(Words &to, unsigned __int128 row) {
  for (int i = 0; i < 4; ++i)
    to.push_back(uint32_t(row >> 32 * i));
}

[[noreturn]] void none() { throw std::runtime_error("prototypes are not matched on the card here"); }

} // namespace

struct Matcher::State {};
Matcher::Matcher(int) { none(); }
Matcher::~Matcher() {}
void Matcher::set_marks(const std::vector<Shape> &) { none(); }
void Matcher::set_allowed(const std::vector<int> &) { none(); }
void Matcher::clear_protos() { none(); }
void Matcher::add_protos(const std::vector<Shape> &) { none(); }
void Matcher::find(const int *, size_t, std::vector<Match> &) { none(); }

struct Setter::State {
  int reach;
  size_t count = 0;
  Words letters, rows;

  size_t views_of(const Mark &m) const { return size_t(m.width + 2) * (m.height + 2 * reach); }

  // Everything the kernels read, in one buffer. They know the places from the first numbers.
  void run(const char *job, const std::vector<Mark> &marks, size_t begin, size_t end, bool split, std::vector<Hit> &out) const {
    constexpr size_t HEAD = 12, INFO = 10;
    Words data(HEAD), info, owner;
    data.insert(data.end(), letters.begin(), letters.end());
    const size_t rows_at = data.size();
    data.insert(data.end(), rows.begin(), rows.end());
    const size_t info_at = data.size();
    data.resize(info_at + (end - begin) * INFO);
    size_t column = 0, view = 0;
    for (size_t i = begin; i < end; ++i) {
      const Mark &m = marks[i];
      const size_t line = m.width + 1, body = data.size();
      put(data, m.body, size_t(m.words) * m.height);
      const size_t core = data.size();
      put(data, m.core, size_t(m.core_words) * (m.height + 2 * reach));
      const size_t sums = data.size();
      data.insert(data.end(), m.sums + (split ? 0 : line * m.height), m.sums + line * (m.height + 1));
      for (const size_t value : {size_t(m.width), size_t(m.height), size_t(m.words), size_t(m.core_words), body, core, sums, column, view, size_t(0)})
        info.push_back(uint32_t(value));
      column += m.width, view += views_of(m);
      owner.insert(owner.end(), split ? m.width : 0, uint32_t(i - begin));
    }
    std::copy(info.begin(), info.end(), data.begin() + info_at);
    const size_t owner_at = data.size();
    data.insert(data.end(), owner.begin(), owner.end());
    const size_t head[] = {count, end - begin, size_t(reach), HEAD, rows_at, info_at, owner_at, column, view};
    std::copy(std::begin(head), std::end(head), data.begin());

    const int found = ask(job, data.data(), data.size());
    static_assert(sizeof(Hit) == 28);
    const size_t old = out.size();
    out.resize(old + found);
    if (found)
      ask("take", &out[old], size_t(found) * 7);
    for (size_t i = old; i < out.size(); ++i)
      out[i].mark += int(begin);
  }
};

Setter::Setter(int reach) : s_(new State) { s_->reach = reach; }
Setter::~Setter() { delete s_; }

void Setter::add_letter(const Letter &l) {
  State &s = *s_;
  uint32_t ink[3] = {}; // without its first 0, 1 or 2 columns
  const size_t first = s.rows.size() / 8;
  for (int y = 0; y < l.height + 2 * s.reach; ++y) {
    put(s.rows, l.body[y]), put(s.rows, l.core[y]);
    for (int cut = 0; cut < 3; ++cut) {
      const unsigned __int128 left = l.body[y] >> (s.reach + cut);
      ink[cut] += __builtin_popcountll(uint64_t(left)) + __builtin_popcountll(uint64_t(left >> 64));
    }
  }
  s.letters.insert(s.letters.end(), {uint32_t(l.width), uint32_t(l.height), uint32_t(first), ink[0], ink[1], ink[2]});
  ++s.count;
}

void Setter::singles(const std::vector<Mark> &marks, std::vector<Hit> &out) {
  out.clear();
  if (!s_->count)
    return;
  const size_t step = std::max<size_t>(1, (size_t(1) << 22) / s_->count);
  for (size_t begin = 0; begin < marks.size(); begin += step)
    s_->run("singles", marks, begin, std::min(begin + step, marks.size()), false, out);
}

void Setter::splits(const std::vector<Mark> &marks, std::vector<Hit> &out) {
  out.clear();
  if (!s_->count)
    return;
  for (size_t begin = 0, end; begin < marks.size(); begin = end) { // buffers of a card may have no more than 128 MB
    size_t width = 0, views = 0;
    for (end = begin; end < marks.size() && (end == begin || (width + marks[end].width <= (1 << 16) && views + s_->views_of(marks[end]) <= (1 << 21))); ++end)
      width += marks[end].width, views += s_->views_of(marks[end]);
    s_->run("splits", marks, begin, end, true, out);
  }
}

} // namespace gpu
