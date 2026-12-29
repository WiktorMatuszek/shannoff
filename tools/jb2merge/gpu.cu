#include "gpu.h"

#include <algorithm>
#include <climits>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <tuple>

namespace gpu {
namespace {

using Window = unsigned __int128;
using Word = unsigned long long;

void ok(cudaError_t error) {
  if (error != cudaSuccess)
    throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(error));
}

template <class T> struct Buffer {
  T *at = nullptr;
  size_t size = 0, room = 0;
  ~Buffer() { cudaFree(at); }
  void reserve(size_t n) {
    if (n <= room)
      return;
    n = std::max(n, room * 2);
    T *to;
    ok(cudaMalloc(&to, n * sizeof(T)));
    if (size)
      ok(cudaMemcpy(to, at, size * sizeof(T), cudaMemcpyDeviceToDevice));
    cudaFree(at);
    at = to, room = n;
  }
  void append(const std::vector<T> &from) {
    if (from.empty())
      return;
    reserve(size + from.size());
    ok(cudaMemcpy(at + size, from.data(), from.size() * sizeof(T), cudaMemcpyHostToDevice));
    size += from.size();
  }
  void assign(const std::vector<T> &from) { size = 0, append(from); }
};

constexpr int BLOCK = 256;

template <class Kernel, class... Args> void launch(Kernel kernel, size_t threads, Args... args) {
  if (threads)
    kernel<<<unsigned((threads + BLOCK - 1) / BLOCK), BLOCK>>>(threads, args...), ok(cudaGetLastError());
}

__device__ size_t thread_id() { return size_t(blockIdx.x) * BLOCK + threadIdx.x; }

// Counts what kernels append to a list, also past its end.
struct Counter {
  unsigned *at;
  Counter() { ok(cudaMalloc(&at, sizeof *at)); }
  ~Counter() { cudaFree(at); }
  void reset() { ok(cudaMemset(at, 0, sizeof *at)); }
  size_t read() const {
    unsigned n;
    ok(cudaMemcpy(&n, at, sizeof n, cudaMemcpyDeviceToHost));
    return n;
  }
};

template <class T> void fetch(const Buffer<T> &from, size_t count, std::vector<T> &out) {
  const size_t before = out.size();
  out.resize(before + count);
  if (count)
    ok(cudaMemcpy(out.data() + before, from.at, count * sizeof(T), cudaMemcpyDeviceToHost));
}

// ---- matching ----

struct ShapeInfo {
  int width, height, pad, rows, ink, holes, pieces, first; // first row
  double cx, cy;
};

// A row of a shape by words of 64 columns. Most shapes have one, and then one read gets it all.
struct Lines {
  struct alignas(32) {
    Word body, halo, core, near;
  } at[3];
};

// A shape in its padding fits in one word.
__device__ bool narrow(const ShapeInfo &s) { return s.width + 2 * s.pad <= 64; }

__device__ Word shifted(Word row, int dx) { return dx >= 0 ? row << dx : row >> -dx; }

struct Pair {
  int slot, other;
};

__device__ void shift(Word a, Word b, Word c, int dx, Word *out) {
  const Word row[3] = {a, b, c};
  if (dx > 0) {
    out[2] = row[2] << dx | row[1] >> (64 - dx);
    out[1] = row[1] << dx | row[0] >> (64 - dx);
    out[0] = row[0] << dx;
  } else if (dx < 0) {
    dx = -dx;
    out[0] = row[0] >> dx | row[1] << (64 - dx);
    out[1] = row[1] >> dx | row[2] << (64 - dx);
    out[2] = row[2] >> dx;
  } else {
    out[0] = row[0], out[1] = row[1], out[2] = row[2];
  }
}

// Prototypes of one width and of heights that a mark may match: a range of a list sorted by size.
struct Span {
  int slot, first;
  Word before; // pairs of the spans before it
};

__global__ void pair_marks(size_t threads, const Span *spans, const int *blocks, const int *sorted, const int *list, const ShapeInfo *marks,
                           const int *allowed, const Lines *mark_rows, const ShapeInfo *protos, const Lines *proto_rows, int tolerance, Pair *out,
                           unsigned *count) {
  const size_t t = thread_id();
  if (t >= threads)
    return;
  int low = blocks[blockIdx.x], high = blocks[blockIdx.x + 1] + 1; // the last span that begins at or before the thread
  while (high - low > 1) {
    const int middle = (low + high) / 2;
    (spans[middle].before <= t ? low : high) = middle;
  }
  const Span &s = spans[low];
  const int p = sorted[s.first + int(t - s.before)], i = list[s.slot];
  const ShapeInfo &m = marks[i], &o = protos[p];
  if (m.pieces < o.pieces || (tolerance == 1 && abs(m.ink - o.ink) > allowed[i]))
    return;
  // Nearly all pairs fail here, with one look for all nine places. Rows far apart come first.
  const Lines *a = mark_rows + m.first, *b = proto_rows + o.first;
  const int dx = int(lround(m.cx - o.cx)), dy = int(lround(m.cy - o.cy)), rows = m.rows, stride = rows > 7 && rows % 7 ? 7 : 1;
  if (abs(dx) > 63)
    return;
  const bool one = narrow(m) && narrow(o);
  int row = rows / 2;
  for (int n = 0; n < rows; ++n) {
    const Lines &l = a[row];
    const int v = row - dy;
    const bool inside = v >= 0 && v < o.rows;
    if (one) { // what leaves the word is caught by match_pairs
      const Word body = inside ? shifted(b[v].at[0].body, dx) : 0, near = inside ? shifted(b[v].at[0].near, dx) : 0;
      if ((l.at[0].body & ~near) | (body & ~l.at[0].near))
        return;
    } else if (inside) {
      const Lines &k = b[v];
      Word body[3], near[3];
      shift(k.at[0].body, k.at[1].body, k.at[2].body, dx, body), shift(k.at[0].near, k.at[1].near, k.at[2].near, dx, near);
      if ((l.at[0].body & ~near[0]) | (l.at[1].body & ~near[1]) | (l.at[2].body & ~near[2]) | (body[0] & ~l.at[0].near) | (body[1] & ~l.at[1].near) | (body[2] & ~l.at[2].near))
        return;
    } else if (l.at[0].body | l.at[1].body | l.at[2].body) {
      return;
    }
    row += stride;
    if (row >= rows)
      row -= rows;
  }
  out[atomicAdd(count, 1u)] = {s.slot, p};
}

__global__ void match_pairs(size_t threads, const Pair *pairs, const int *list, const ShapeInfo *marks, const int *allowed, const Lines *mark_rows,
                            const ShapeInfo *protos, const Lines *proto_rows, int tolerance, Match *out, unsigned *count) {
  const size_t t = thread_id();
  if (t >= threads)
    return;
  const int i = list[pairs[t].slot], p = pairs[t].other;
  const ShapeInfo &a = marks[i], &b = protos[p];
  const Lines *ra = mark_rows + a.first, *rb = proto_rows + b.first;
  const int dx = int(lround(a.cx - b.cx)), dy = int(lround(a.cy - b.cy)), reach = tolerance ? 1 : 0, stride = a.rows > 7 && a.rows % 7 ? 7 : 1; // rows far apart first
  const bool one = narrow(a) && narrow(b);
  // The middle first: it is often the best, and others give up once they are worse. Of equal ones
  // the first by row and column counts, so a place is ranked by its distance and then its number.
  constexpr int PLACES[] = {4, 1, 3, 5, 7, 0, 2, 6, 8};
  int best = INT_MAX;
  for (int n = 0; n < (reach ? 9 : 1); ++n) {
    const int place = PLACES[n], x = dx + place % 3 - 1, y = dy + place / 3 - 1;
    if (abs(x) >= a.pad || abs(y) >= a.pad || abs(x + b.width - a.width) >= a.pad || abs(y + b.height - a.height) >= a.pad)
      continue;
    int strain = 0, distance = 0, row = a.rows / 2;
    bool fits = true;
    for (int step = 0; step < a.rows && fits; ++step, row = row + stride < a.rows ? row + stride : row + stride - a.rows) {
      const int v = row - y;
      const Lines &l = ra[row];
      if (v < 0 || v >= b.rows) {
        fits = !(l.at[0].body | l.at[1].body | l.at[2].body);
        continue;
      }
      const Lines &k = rb[v];
      if (one) {
        const auto &p = l.at[0], &q = k.at[0];
        const Word body = shifted(q.body, x);
        fits = !((p.body & ~shifted(q.halo, x)) | (body & ~p.halo));
        strain += __popcll(p.body & ~shifted(q.core, x)) + __popcll(body & ~p.core);
        distance += __popcll(p.body ^ body);
      } else {
        Word body[3], halo[3], core[3];
        shift(k.at[0].body, k.at[1].body, k.at[2].body, x, body);
        shift(k.at[0].halo, k.at[1].halo, k.at[2].halo, x, halo);
        shift(k.at[0].core, k.at[1].core, k.at[2].core, x, core);
        for (int w = 0; w < 3; ++w) {
          if ((l.at[w].body & ~halo[w]) | (body[w] & ~l.at[w].halo))
            fits = false;
          strain += __popcll(l.at[w].body & ~core[w]) + __popcll(body[w] & ~l.at[w].core);
          distance += __popcll(l.at[w].body ^ body[w]);
        }
      }
      fits = fits && strain <= allowed[i] && 16 * distance + place < best;
    }
    if (fits)
      best = 16 * distance + place;
  }
  if (best != INT_MAX)
    out[atomicAdd(count, 1u)] = {i, p, best / 16, int16_t(dx + best % 16 % 3 - 1), int16_t(dy + best % 16 / 3 - 1)};
}

void pack(const std::vector<Shape> &shapes, size_t first, std::vector<ShapeInfo> &info, std::vector<Lines> &rows) {
  size_t total = 0;
  for (const Shape &s : shapes)
    total += s.rows;
  if (first + total > INT_MAX)
    throw std::runtime_error("too many glyph rows for the card");
  rows.resize(total);
  size_t at = 0;
  for (const Shape &s : shapes) {
    info.push_back({s.width, s.height, s.pad, s.rows, s.ink, s.holes, s.pieces, int(first + at), s.cx, s.cy});
    for (int y = 0; y < s.rows; ++y, ++at)
      for (int k = 0; k < s.words; ++k) // the others stay zero
        rows[at].at[k] = {s.body[k * s.stride + y], s.halo[k * s.stride + y], s.core[k * s.stride + y], s.near[k * s.stride + y]};
  }
}

} // namespace

struct Matcher::State {
  // Holes, width and height, in this order.
  using Size = std::tuple<int, int, int>;
  struct Key {
    Size size;
    int number;
    bool operator<(const Key &other) const { return std::tie(size, number) < std::tie(other.size, other.number); }
  };
  static Size size_of(const Shape &s) { return {s.holes, s.width, s.height}; }

  int tolerance;
  std::vector<Size> mark_sizes;
  std::vector<Key> keys; // of the prototypes, sorted
  Buffer<ShapeInfo> marks, protos;
  Buffer<Lines> mark_rows, proto_rows;
  Buffer<int> allowed, list, sorted;
  Buffer<Span> spans;
  Buffer<int> blocks; // the span that each block of threads begins in, and the last one
  Buffer<Pair> pairs;
  Buffer<Match> found;
  Counter count;
};

Matcher::Matcher(int tolerance) : s_(nullptr) {
  ok(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync)); // or a processor would run idle while the card works
  s_ = new State;
  s_->tolerance = tolerance;
}
Matcher::~Matcher() { delete s_; }

void Matcher::set_marks(const std::vector<Shape> &marks) {
  std::vector<ShapeInfo> info;
  std::vector<Lines> rows;
  pack(marks, 0, info, rows);
  s_->marks.assign(info), s_->mark_rows.assign(rows);
  s_->mark_sizes.clear();
  for (const Shape &m : marks)
    s_->mark_sizes.push_back(State::size_of(m));
}

void Matcher::set_allowed(const std::vector<int> &allowed) { s_->allowed.assign(allowed); }
void Matcher::clear_protos() { s_->protos.size = s_->proto_rows.size = 0, s_->keys.clear(); }

void Matcher::add_protos(const std::vector<Shape> &protos) {
  if (protos.empty())
    return;
  std::vector<ShapeInfo> info;
  std::vector<Lines> rows;
  pack(protos, s_->proto_rows.size, info, rows);
  std::vector<State::Key> &keys = s_->keys;
  const size_t old = keys.size();
  for (const Shape &p : protos)
    keys.push_back({State::size_of(p), int(keys.size())});
  std::sort(keys.begin() + old, keys.end());
  std::inplace_merge(keys.begin(), keys.begin() + old, keys.end());
  std::vector<int> sorted;
  for (const State::Key &k : keys)
    sorted.push_back(k.number);
  s_->protos.append(info), s_->proto_rows.append(rows), s_->sorted.assign(sorted);
}

void Matcher::find(const int *marks, size_t count, std::vector<Match> &out) {
  State &s = *s_;
  out.clear();
  if (s.keys.empty() || !count)
    return;
  constexpr size_t MOST = size_t(1) << 26; // pairs at once
  const int reach = 2 * s.tolerance;
  std::vector<Span> spans;
  size_t pairs = 0;
  s.list.assign(std::vector<int>(marks, marks + count));
  const auto run = [&] {
    if (!pairs)
      return;
    std::vector<int> blocks;
    for (size_t at = 0, i = 0; at < pairs; at += BLOCK) {
      while (i + 1 < spans.size() && spans[i + 1].before <= at)
        ++i;
      blocks.push_back(int(i));
    }
    blocks.push_back(int(spans.size()) - 1);
    s.spans.assign(spans), s.blocks.assign(blocks), s.pairs.reserve(pairs);
    s.count.reset();
    launch(pair_marks, pairs, s.spans.at, s.blocks.at, s.sorted.at, s.list.at, s.marks.at, s.allowed.at, s.mark_rows.at, s.protos.at, s.proto_rows.at, s.tolerance, s.pairs.at, s.count.at);
    const size_t left = s.count.read();
    s.found.reserve(left);
    s.count.reset();
    launch(match_pairs, left, s.pairs.at, s.list.at, s.marks.at, s.allowed.at, s.mark_rows.at, s.protos.at, s.proto_rows.at, s.tolerance, s.found.at, s.count.at);
    fetch(s.found, s.count.read(), out);
    spans.clear(), pairs = 0;
  };
  for (size_t k = 0; k < count; ++k) {
    const auto [holes, width, height] = s.mark_sizes[marks[k]];
    for (int w = width - reach; w <= width + reach; ++w) {
      const auto first = std::lower_bound(s.keys.begin(), s.keys.end(), State::Key{{holes, w, height - reach}, 0});
      const auto last = std::lower_bound(first, s.keys.end(), State::Key{{holes, w, height + reach + 1}, 0});
      if (first == last)
        continue;
      if (pairs + size_t(last - first) > MOST)
        run();
      spans.push_back({int(k), int(first - s.keys.begin()), pairs});
      pairs += size_t(last - first);
    }
  }
  run();
}

// ---- setting ----

namespace {

constexpr int STEPS = 119; // a step of a path spans fewer columns

struct LetterInfo {
  int width, height, first;
  int ink[3]; // without its first 0, 1 or 2 columns
};

struct LetterRow {
  Window body, core;
};

struct MarkInfo {
  int width, height, words, core_words;
  int body, core, sums; // where they start
  int steps;            // first of width * STEPS numbers
  int before;           // columns of the marks before it
  size_t views;         // first of (width + 2) * (height + 2 * reach)
};

struct Marks {
  const MarkInfo *info;
  const Word *bits;
  const int *sums; // for singles only the last row
  const int *owner; // the mark of each column
};

struct Letters {
  const LetterInfo *info;
  const LetterRow *rows;
  int count, reach;
};

// As many columns of a row as W has bits, from column x on.
template <class W = Window> __device__ W window(const Word *bits, int words, int height, int y, int x) {
  if (y < 0 || y >= height)
    return 0;
  const int first = x >> 6, shift = x & 63;
  const Word *row = bits + size_t(y) * words;
  const auto word = [&](int i) { return i >= 0 && i < words ? row[i] : 0; };
  const Word a = word(first), b = sizeof(W) > 8 || shift ? word(first + 1) : 0;
  const Word low = shift ? a >> shift | b << (64 - shift) : a;
  if constexpr (sizeof(W) == 8) {
    return low;
  } else {
    const Word c = shift ? word(first + 2) : 0;
    return Window(shift ? b >> shift | c << (64 - shift) : b) << 64 | low;
  }
}

__device__ int bits_in(Word w) { return __popcll(w); }
__device__ int bits_in(Window w) { return __popcll(Word(w)) + __popcll(Word(w >> 64)); }

// One differing pixel weighs 1 and one stray pixel 5, as 0.3 to 1.5 in compose.h.
__device__ int weigh(int sum, int differing) { return 5 * sum + differing; }

// Whether a letter with its margin fits in one word.
__device__ bool narrow(const LetterInfo &l, int reach) { return l.width + 2 * reach < 64; }

// As Composer::apart, in words W that the letter fits in. False once sum passes <bound> or the weight passes <most>. Both only grow.
template <class W> __device__ bool apart(const Letters &letters, const LetterInfo &l, const Marks &marks, const MarkInfo &m, int dx, int dy, int from, int bound,
                      int most, int &sum, int &differing) {
  const int reach = letters.reach, rows = l.height + 2 * reach, end = dx + l.width;
  from = max(from, dx);
  const W columns = ((W(1) << (end - from)) - 1) << (from - dx + reach);
  const Word *body = marks.bits + m.body, *core = marks.bits + m.core;
  const LetterRow *r = letters.rows + l.first;
  for (int y = 0; y < min(dy - reach, m.height); ++y) {
    const int n = bits_in(window<W>(body, m.words, m.height, y, dx - reach) & columns);
    sum += n, differing += n;
  }
  for (int y = max(0, dy + l.height + reach); y < m.height; ++y) {
    const int n = bits_in(window<W>(body, m.words, m.height, y, dx - reach) & columns);
    sum += n, differing += n;
  }
  for (int step = 0; step < rows; ++step) {
    if (sum > bound || weigh(sum, differing) > most)
      return false;
    const int k = rows % 7 ? (step * 7 + rows / 2) % rows : step; // rows far apart first
    const W ink = window<W>(body, m.words, m.height, k - reach + dy, dx - reach) & columns, letter = W(r[k].body);
    differing += bits_in((ink ^ letter) & columns);
    sum += bits_in(ink & ~W(r[k].core)) + bits_in(letter & ~window<W>(core, m.core_words, m.height + 2 * reach, k + dy, dx));
  }
  return sum <= bound && weigh(sum, differing) <= most;
}

// Letters that may stand for a mark: those that are more than <from> and up to <to> pixels wider, narrower, taller or lower.
__global__ void pair_letters(size_t threads, Marks marks, Letters letters, int from, int to, Pair *out, unsigned *count) {
  const size_t t = thread_id();
  if (t >= threads)
    return;
  const int i = int(t / letters.count), k = int(t % letters.count);
  const int apart = max(abs(marks.info[i].width - letters.info[k].width), abs(marks.info[i].height - letters.info[k].height));
  if (apart > from && apart <= to)
    out[atomicAdd(count, 1u)] = {i, k};
}

// The weight of the lightest place of a letter on a mark, if it is at most <most>. With <out> all places that are.
template <class W> __device__ int lightest_in(const Marks &marks, const Letters &letters, Pair pair, int most, Hit *out, unsigned *count, unsigned room) {
  const MarkInfo &m = marks.info[pair.slot];
  const LetterInfo &l = letters.info[pair.other];
  const int dw = m.width - l.width, dh = m.height - l.height, reach = letters.reach;
  const int *before = marks.sums + m.sums;
  int best = INT_MAX;
  const auto look = [&](int dx, int dy) {
    const int left = min(max(dx - reach, 0), m.width), right = min(max(dx + l.width + reach, 0), m.width);
    const int beside = before[left] + before[m.width] - before[right];
    // Ink that the letter cannot cover differs, and so does its own that the mark has no ink for.
    // Two strips of the mark beside the letter do not count, nor does what of the letter is left of the mark.
    const int from = min(max(dx, 0), m.width), to = min(max(dx + l.width, 0), m.width), facing = before[to] - before[from];
    if (beside + max(facing - l.ink[0], dx < 0 ? 0 : l.ink[0] - facing) + 5 * beside > most)
      return;
    int sum = beside, differing = beside;
    if (!apart<W>(letters, l, marks, m, dx, dy, 0, m.width + m.height, most, sum, differing))
      return;
    if (!out) {
      best = most = weigh(sum, differing);
    } else {
      const unsigned at = atomicAdd(count, 1u);
      if (at < room)
        out[at] = {pair.slot, differing, pair.other, 0, dx, dy, sum};
    }
  };
  if (!out) // most likely the best, and then the others give up early
    look(dw / 2, dh / 2);
  for (int dy = min(dh, 0) - 1; dy <= max(dh, 0) + 1; ++dy)
    for (int dx = min(dw, 0) - 1; dx <= max(dw, 0) + 1; ++dx)
      if (out || dx != dw / 2 || dy != dh / 2)
        look(dx, dy);
  return best;
}

__device__ int lightest(const Marks &marks, const Letters &letters, Pair pair, int most, Hit *out, unsigned *count, unsigned room) {
  return narrow(letters.info[pair.other], letters.reach) ? lightest_in<Word>(marks, letters, pair, most, out, count, room)
                                                         : lightest_in<Window>(marks, letters, pair, most, out, count, room);
}

// Weights above that of the third lightest letter so far are left out.
__global__ void weigh_pairs(size_t threads, Marks marks, Letters letters, const Pair *pairs, const int *third, int *weights) {
  const size_t t = thread_id();
  if (t < threads)
    weights[size_t(pairs[t].slot) * letters.count + pairs[t].other] = lightest(marks, letters, pairs[t], third[pairs[t].slot], nullptr, nullptr, 0);
}

// The weight of the third lightest letter of a mark.
__global__ void third_of(size_t threads, const int *weights, int letters, int *third) {
  const size_t t = thread_id();
  if (t >= threads)
    return;
  int a = INT_MAX, b = INT_MAX, c = INT_MAX;
  for (int k = 0; k < letters; ++k) {
    const int w = weights[t * letters + k];
    if (w < a)
      c = b, b = a, a = w;
    else if (w < b)
      c = b, b = w;
    else if (w < c)
      c = w;
  }
  third[t] = c;
}

__global__ void take_pairs(size_t threads, Marks marks, Letters letters, const Pair *pairs, const int *weights, const int *third, Hit *out,
                           unsigned *count, unsigned room) {
  const size_t t = thread_id();
  if (t >= threads)
    return;
  const int weight = weights[size_t(pairs[t].slot) * letters.count + pairs[t].other];
  if (weight != INT_MAX && weight <= third[pairs[t].slot])
    lightest(marks, letters, pairs[t], weight, out, count, room);
}

// What a letter at column dx meets in a row of a mark: its ink and its core.
struct View {
  Window body, core;
};

// The views of a mark lie by dx from -2 on, then by row from -reach on.
__global__ void view_marks(size_t threads, Marks marks, int mark_count, int reach, View *views) {
  const size_t t = thread_id();
  if (t >= threads)
    return;
  int low = 0, high = mark_count;
  while (high - low > 1) {
    const int middle = (low + high) / 2;
    (marks.info[middle].views <= t ? low : high) = middle;
  }
  const MarkInfo &m = marks.info[low];
  const int rows = m.height + 2 * reach, at = int(t - m.views), dx = at / rows - 2, row = at % rows;
  views[t] = {window(marks.bits + m.body, m.words, m.height, row - reach, dx - reach), window(marks.bits + m.core, m.core_words, rows, row, dx)};
}

// Every letter at every column x of every mark. Finds the weight of the lightest step
// from x to each later column, and lists all steps that were the lightest so far.
template <class W> __device__ void step(int column, int k, const Marks &marks, const Letters &letters, int low, const View *views, int *steps, Hit *out, unsigned *count, unsigned room) {
  const int reach = letters.reach;
  const MarkInfo m = marks.info[low];
  const LetterInfo l = letters.info[k];
  const int x = column - m.before;
  if (l.height > m.height + 2 || x + l.width > m.width + 3 || l.width < 3)
    return;
  const int bound = (l.width + l.height) * 2 / 5, rows = l.height + 2 * reach, stride = rows % 7 ? 7 % rows : 1;
  const LetterRow *letter = letters.rows + l.first;
  const int *sums = marks.sums + m.sums, line = m.width + 1;
  for (int dx = x - 2; dx <= x; ++dx) {
    const int end = dx + l.width, to = min(end, m.width);
    volatile int *place = steps + size_t(m.steps) + size_t(x) * STEPS + (to - x);
    const W columns = ((W(1) << (end - x)) - 1) << (x - dx + reach);
    const View *view = views + m.views + size_t(dx + 2) * (m.height + 2 * reach);
    const auto above = [&](int y) { return sums[y * line + to] - sums[y * line + x]; }; // ink in rows before y
    const int all = above(m.height), own = l.ink[x - dx];
    if (abs(all - own) > *place) // so many pixels differ wherever it stands
      continue;
    // The further on a letter stands, the more ink is left before it and the less behind it. So the
    // places that leave at most <bound> on either side are neighbours. Finds the first of them.
    const int past = m.height - l.height + 2;
    int start = -1, stop = past;
    while (start < stop) {
      const int dy = (start + stop) >> 1, last = min(max(dy + l.height + reach, 0), m.height);
      if (all - above(last) > bound)
        start = dy + 1;
      else
        stop = dy;
    }
    for (int dy = start; dy < past; ++dy) {
      const int first = min(max(dy - reach, 0), m.height), last = min(max(dy + l.height + reach, 0), m.height);
      const int over = first ? above(first) : 0;
      if (over > bound)
        break;
      int sum = over + (last < m.height ? all - above(last) : 0), differing = sum;
      const int most = *place;
      if (weigh(sum, sum + abs(all - sum - own)) > most)
        continue;
      int row = rows % 7 ? rows / 2 : 0; // rows far apart first
      for (int n = 0; n < rows && sum <= bound && weigh(sum, differing) <= most; ++n) {
        const W glyph = W(letter[row].body);
        if (row + dy >= 0 && row + dy < m.height + 2 * reach) {
          const View &v = view[row + dy];
          const W ink = W(v.body) & columns;
          differing += bits_in((ink ^ glyph) & columns);
          sum += bits_in(ink & ~W(letter[row].core)) + bits_in(glyph & ~W(v.core));
        } else {
          differing += bits_in(glyph & columns);
          sum += bits_in(glyph);
        }
        row += stride;
        if (row >= rows)
          row -= rows;
      }
      const int weight = weigh(sum, differing);
      if (sum > bound || weight > most || atomicMin((int *)place, weight) < weight)
        continue;
      const unsigned at = atomicAdd(count, 1u);
      if (at < room)
        out[at] = {low, differing, k, x, dx, dy, sum};
    }
  }
}

// Letter after letter over all columns, so that most of them meet a step that is light already.
__global__ void step_marks(size_t threads, Marks marks, Letters letters, int columns, const View *views, int *steps, Hit *out,
                           unsigned *count, unsigned room) {
  const size_t t = thread_id();
  if (t >= threads)
    return;
  const int column = int(t % columns), k = int(t / columns);
  const int low = marks.owner[column];
  if (narrow(letters.info[k], letters.reach))
    step<Word>(column, k, marks, letters, low, views, steps, out, count, room);
  else
    step<Window>(column, k, marks, letters, low, views, steps, out, count, room);
}

// Keeps the steps that are still the lightest.
__global__ void take_steps(size_t threads, Marks marks, Letters letters, const int *steps, const Hit *from, Hit *out, unsigned *count) {
  const size_t t = thread_id();
  if (t >= threads)
    return;
  const Hit hit = from[t];
  const MarkInfo &m = marks.info[hit.mark];
  const int to = min(hit.dx + letters.info[hit.letter].width, m.width);
  if (weigh(hit.sum, hit.differing) == steps[size_t(m.steps) + size_t(hit.x) * STEPS + (to - hit.x)])
    out[atomicAdd(count, 1u)] = hit;
}

__global__ void fill(size_t threads, int *at, int value) {
  const size_t t = thread_id();
  if (t < threads)
    at[t] = value;
}

} // namespace

struct Setter::State {
  int reach;
  std::vector<LetterInfo> new_letters;
  std::vector<LetterRow> new_rows;
  size_t row_count = 0;
  Buffer<LetterInfo> letters;
  Buffer<LetterRow> rows;
  Buffer<MarkInfo> marks;
  Buffer<Word> bits;
  Buffer<int> sums, owner, weights, third, steps;
  Buffer<View> views;
  Buffer<Pair> pairs;
  Buffer<Hit> hits, kept;
  Counter count;

  Letters all_letters() {
    letters.append(new_letters), rows.append(new_rows);
    new_letters.clear(), new_rows.clear();
    return {letters.at, rows.at, int(letters.size), reach};
  }

  // <all_sums>: also of the rows below the last.
  Marks load(const std::vector<Mark> &from, size_t begin, size_t end, bool all_sums) {
    std::vector<MarkInfo> info;
    std::vector<Word> words;
    std::vector<int> ink, owner;
    size_t step = 0, column = 0, view = 0;
    for (size_t i = begin; i < end; ++i) {
      const Mark &m = from[i];
      MarkInfo to{m.width, m.height, m.words, m.core_words, int(words.size()), 0, int(ink.size()), int(step), int(column), view};
      words.insert(words.end(), m.body, m.body + size_t(m.words) * m.height);
      to.core = int(words.size());
      words.insert(words.end(), m.core, m.core + size_t(m.core_words) * (m.height + 2 * reach));
      const size_t line = m.width + 1;
      ink.insert(ink.end(), m.sums + (all_sums ? 0 : line * m.height), m.sums + line * (m.height + 1));
      step += size_t(m.width) * STEPS, column += m.width, view += views_of(m);
      info.push_back(to);
      if (all_sums)
        owner.insert(owner.end(), m.width, int(i - begin));
    }
    marks.assign(info), bits.assign(words), sums.assign(ink), this->owner.assign(owner);
    return {marks.at, bits.at, sums.at, this->owner.at};
  }

  size_t views_of(const Mark &m) const { return size_t(m.width + 2) * (m.height + 2 * reach); }

  // Runs a kernel that appends hits, again if they did not fit.
  template <class Run> size_t append(const Run &run) {
    hits.reserve(1 << 20);
    for (;;) {
      count.reset();
      run(unsigned(std::min<size_t>(hits.room, UINT_MAX)));
      const size_t found = count.read();
      if (found <= hits.room)
        return found;
      hits.reserve(found);
    }
  }

  // Marks count from <begin> on the card.
  static void read(const Buffer<Hit> &from, size_t found, size_t begin, std::vector<Hit> &out) {
    const size_t old = out.size();
    fetch(from, found, out);
    for (size_t i = old; i < out.size(); ++i)
      out[i].mark += int(begin);
  }
};

Setter::Setter(int reach) : s_(new State) { s_->reach = reach; }
Setter::~Setter() { delete s_; }

void Setter::add_letter(const Letter &l) {
  LetterInfo info{l.width, l.height, int(s_->row_count), {}};
  for (int y = 0; y < l.height + 2 * s_->reach; ++y, ++s_->row_count) {
    s_->new_rows.push_back({l.body[y], l.core[y]});
    for (int cut = 0; cut < 3; ++cut) {
      const Window left = l.body[y] >> (s_->reach + cut);
      info.ink[cut] += __builtin_popcountll(Word(left)) + __builtin_popcountll(Word(left >> 64));
    }
  }
  s_->new_letters.push_back(info);
}

void Setter::singles(const std::vector<Mark> &marks, std::vector<Hit> &out) {
  State &s = *s_;
  out.clear();
  const Letters letters = s.all_letters();
  if (!letters.count)
    return;
  const size_t step = std::max<size_t>(1, (size_t(1) << 25) / letters.count);
  for (size_t begin = 0; begin < marks.size(); begin += step) {
    const size_t end = std::min(begin + step, marks.size()), all = (end - begin) * letters.count;
    const Marks on_card = s.load(marks, begin, end, false);
    s.pairs.reserve(all), s.weights.reserve(all), s.third.reserve(end - begin);
    launch(fill, all, s.weights.at, INT_MAX);
    launch(fill, end - begin, s.third.at, INT_MAX);
    // Letters of the size of the mark first: the third lightest so far bounds all that follow.
    s.count.reset();
    size_t pairs = 0;
    int from = -1;
    for (const int to : {0, 1, 3, 8}) {
      launch(pair_letters, all, on_card, letters, from, to, s.pairs.at, s.count.at); // after those before
      const size_t before = pairs;
      pairs = s.count.read();
      launch(weigh_pairs, pairs - before, on_card, letters, s.pairs.at + before, s.third.at, s.weights.at);
      launch(third_of, end - begin, s.weights.at, letters.count, s.third.at);
      from = to;
    }
    const size_t found = s.append([&](unsigned room) {
      launch(take_pairs, pairs, on_card, letters, s.pairs.at, s.weights.at, s.third.at, s.hits.at, s.count.at, room);
    });
    s.read(s.hits, found, begin, out);
  }
}

void Setter::splits(const std::vector<Mark> &marks, std::vector<Hit> &out) {
  State &s = *s_;
  out.clear();
  const Letters letters = s.all_letters();
  if (!letters.count)
    return;
  for (size_t begin = 0, end; begin < marks.size(); begin = end) {
    size_t width = 0, views = 0;
    for (end = begin; end < marks.size() && (end == begin || (width + marks[end].width <= (1 << 20) && views + s.views_of(marks[end]) <= (1 << 25))); ++end)
      width += marks[end].width, views += s.views_of(marks[end]);
    const Marks on_card = s.load(marks, begin, end, true);
    const int count = int(end - begin);
    s.views.reserve(views), s.steps.reserve(width * STEPS);
    launch(view_marks, views, on_card, count, letters.reach, s.views.at);
    const size_t listed = s.append([&](unsigned room) {
      launch(fill, width * STEPS, s.steps.at, INT_MAX);
      launch(step_marks, width * letters.count, on_card, letters, int(width), s.views.at, s.steps.at, s.hits.at, s.count.at, room);
    });
    s.kept.reserve(listed);
    s.count.reset();
    launch(take_steps, listed, on_card, letters, s.steps.at, s.hits.at, s.kept.at, s.count.at);
    s.read(s.kept, s.count.read(), begin, out);
  }
}

} // namespace gpu
