// shnread <in.shn> [<signs> [<cuttings> <below>]]
//
// Reads the text of a packed book from its shapes, without drawing the pages. <signs> is latin, cyrillic
// or all. With auto, or if it is not given, the first pages decide between the first two.
//
// <cuttings> is a file to write, for another reader: pictures (PBM, one after the other) of the lines with a word that this
// one is less than <below> of 100 sure of. They are drawn from the shapes too.
//
// A page is a list of marks already, each a shape of the dictionary at some place. So this is unlike other OCR:
//
// * Marks above each other are a cell, such as an i and its dot. A cell that holds the same shapes at the same
//   height looks the same wherever it stands. The network (net.h) reads the first pages, and what it says is
//   noted for each cell. A word made of known cells only is then looked up and not read again.
// * What the network has to read gets rarer from page to page, as a book has only so many shapes.
// * Cells with patches, digits, and cells that were not always read alike go to the network every time.
// * The width of a space is learned in the same way, from the gaps where the network saw one.
//
// The pages are read in rounds of 4, 4, 8, and then 16. A round uses what was learned before it, so the text does not
// depend on the number of threads (JB2_THREADS). With more than one, pages are read while the file is still unpacked.
//
// Output, a line for each thing, places in pixels from the top left as left, top, right, bottom:
//   page <width> <height>
//   table <box>
//   line <box> <size of the type> <paragraph>
//   cut           the next one of the cuttings shows this line
//   word <box> <sure, of 100> <text>
#define SHN_AS_PART
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function" // the packing
#include "../shn/shn.cpp"
#pragma GCC diagnostic pop

#include "../common/parallel.h"
#include "net.h"

#include <chrono>
#include <condition_variable>
#include <optional>
#include <unordered_map>

extern "C" const char weights_start[], weights_end[];
asm(".section .rodata\n.balign 32\n.global weights_start\nweights_start:\n.incbin \"" WEIGHTS "\"\n.global weights_end\nweights_end:\n.byte 0\n.previous\n");

namespace {

struct Box4 {
  int left, top, right, bottom;
  int width() const { return right - left; }
  int height() const { return bottom - top; }
  void add(const Box4 &o) { left = std::min(left, o.left), top = std::min(top, o.top), right = std::max(right, o.right), bottom = std::max(bottom, o.bottom); }
};

struct Item { // a mark, from the top
  Box4 box;
  const Mark *mark;
  int lift = 0; // of its lower edge above the baseline
};

struct Cell { // marks above each other
  Box4 box;
  std::vector<Item> items;
  uint64_t key = 0; // 0 if it cannot be known: patches
};

struct Text {
  Box4 box;
  std::string text;
  float sure = 1;
};

struct Piece { // of a line, without a wide gap
  Box4 box;
  std::vector<Cell> cells;
  double type = 0; // from the baseline to the top of the tall letters
  int base = 0;    // the baseline, from the top
  std::vector<Text> words;
  int paragraph = 0;
  std::string cutting = {}; // until it is written
  bool cut = false;
  bool found = false; // among marks that the file has in no line or in a wrong one, so perhaps part of a drawing
};

struct Leaf {
  int width = 0, height = 0;
  std::vector<Piece> pieces;
  std::vector<Box4> tables;
  int64_t compared = 0; // pieces, in the search for columns
};

// ---- what is known of the cells ----

struct Known {
  std::vector<std::pair<std::string, int>> said;
  int all = 0;

  const std::string *text() const { // what it was read as, nearly always
    if (all < 3)
      return nullptr;
    const auto &[text, count] = *std::max_element(said.begin(), said.end(), [](const auto &a, const auto &b) { return a.second < b.second; });
    if (count * 100 < all * (all < 20 ? 100 : 97) || text.empty())
      return nullptr;
    for (const char c : text)
      if (c >= '0' && c <= '9')
        return nullptr;
    return &text;
  }
  void add(const std::string &text, int count = 1) {
    all += count;
    for (auto &[old, n] : said)
      if (old == text)
        return void(n += count);
    said.emplace_back(text, count);
  }
};

struct Gaps { // how often a gap was a space, by its width in 1/40 of the height of the type
  static constexpr int WIDEST = 80, KINDS_OF = 4;
  std::array<std::array<std::array<int, 2>, WIDEST + 1>, KINDS_OF> seen{};

  // 1 a space, 0 none, -1 the network has to say.
  std::array<std::array<int8_t, WIDEST + 1>, KINDS_OF> verdict{};
  void decide() {
    for (int kind = 0; kind < KINDS_OF; ++kind)
      for (int w = 0; w <= WIDEST; ++w) {
        std::array<double, 2> near{};
        for (int d = -2; d <= 2; ++d)
          if (w + d >= 0 && w + d <= WIDEST)
            for (int s = 0; s < 2; ++s)
              near[size_t(s)] += seen[kind][w + d][s];
        const double all = near[0] + near[1];
        verdict[kind][w] = all < 12 ? -1 : near[1] > .985 * all ? 1 : near[0] > .985 * all ? 0 : -1;
      }
  }
};

struct Lesson { // what one page adds
  std::vector<std::pair<uint64_t, std::string>> cells;
  std::vector<std::array<int, 3>> gaps; // kind, width, space
  int read = 0, known = 0;              // columns that the network read, and those it did not have to
};

bool closes(const std::string &s) { return s.size() == 1 ? std::strchr(".,;:?!)-'\"]", s[0]) != nullptr : s == "”" || s == "’" || s == "»"; }
bool opens(const std::string &s) { return s.size() == 1 ? std::strchr("([\"'", s[0]) != nullptr : s == "“" || s == "„" || s == "‘" || s == "«"; }
int kind_of_gap(const std::string &left, const std::string &right) { return closes(right) || opens(right) ? 1 : closes(left) ? 2 : opens(left) ? 3 : 0; }

// ---- layout ----

struct Page {
  Sheet sheet;
  // The file has straight strokes as rules, also the l and the stem of the i of plain types, and dashes. Here they are
  // marks. Their shapes are numbered -1, -2, ... and their group says which strokes are alike.
  std::vector<Mark> strokes;
  std::vector<Picture> drawn;
  int first = 0; // of its patches
  Patches patches;
};

struct Book {
  std::vector<Picture> pictures;
  std::vector<Shape> shapes;
  std::vector<Page> pages;
};

void add_strokes(Page &page) {
  constexpr int MOST = 400; // pixels. Longer ones are no letters at any size of scan
  for (const RuleMark &r : page.sheet.rules)
    if (const Rule2D &v = r.rule; v.length <= MOST && v.across <= MOST) {
      page.drawn.push_back({v.width(), v.height(), -1, draw_rule(v)});
      page.strokes.push_back({-int(page.drawn.size()), r.left, r.bottom, -1, int(hash({v.upright, v.length, v.across, v.thick, v.low, v.end}))});
    }
}

// Reads the file. <ready> hears how many pages are there, first of none when all shapes are.
template <class Ready> void load(const std::string &path, Book &book, const Ready &ready) {
  const std::string file = slurp(path);
  const bool old = file.compare(0, 4, "SHN3") == 0;
  if (!old && file.compare(0, 4, MAGIC) != 0)
    throw std::runtime_error("not an shn file");
  size_t pos = 4;
  const bool snapped = get(file, pos) != 0;
  const uint32_t count = get(file, pos);
  if (count > file.size())
    throw std::runtime_error("damaged file");
  book.pages.resize(count);
  for (Page &page : book.pages) {
    Sheet &sheet = page.sheet;
    sheet.width = int(get(file, pos)), sheet.height = int(get(file, pos));
    if (!fits(sheet))
      throw std::runtime_error("damaged file");
  }
  const uint8_t *data = reinterpret_cast<const uint8_t *>(file.data());
  const auto pages = [&]<class M, class C, class P, class D>(std::type_identity<std::tuple<M, C, P, D>>) {
    M mixer{C(data + pos, data + file.size())};
    P(mixer, D::SIZES, D::PLAIN, D::SIMILAR).code(book.pictures);
    book.shapes = describe(book.pictures);
    ready(0);
    Patches patches;
    D model(mixer, book.shapes, book.pictures, patches, {}, snapped);
    for (size_t i = 0; i < count; ++i) {
      Page &page = book.pages[i];
      page.first = int(patches.size());
      model.page(page.sheet);
      // The list goes on growing, so the page takes its own out of it.
      page.patches.assign(std::make_move_iterator(patches.begin() + page.first), std::make_move_iterator(patches.end()));
      add_strokes(page);
      ready(i + 1);
    }
  };
  if (old)
    pages(std::type_identity<std::tuple<shn3::Mixer, shn3::ArithmeticCoder, shn3::PictureCoder, shn3::Model>>());
  else
    pages(std::type_identity<std::tuple<Mixer, ArithmeticCoder, shn::PictureCoder, Model>>());
}

uint64_t mixed(uint64_t h, uint64_t v) {
  h = (h ^ v) * 0x9E3779B97F4A7C15u;
  return h ^ h >> 29;
}

class Reader {
public:
  Reader(const Book &book, const net::Net &net) : book_(book), net_(net) {
    std::vector<int> heights;
    for (const Shape &shape : book.shapes)
      if (shape.height > 7)
        heights.push_back(shape.height);
    small_ = unit_ = std::max(8, median(heights));
  }

  Reader(const Reader &other, const net::Net &net) : book_(other.book_), net_(net), small_(other.small_), unit_(other.unit_) {}

  // The usual height of small letters: the middle one of all marks in lines so far, without dots.
  void measure(size_t from, size_t to) {
    for (; from < to; ++from)
      for (const Line &line : book_.pages[from].sheet.lines)
        for (const Mark &m : line.marks)
          if (book_.shapes[m.shape].height > 7)
            heights_.push_back(book_.shapes[m.shape].height);
    if (heights_.size() >= 500 || to == book_.pages.size())
      small_ = std::max(8, median(heights_));
  }

  Leaf layout(const Page &page) const {
    const Sheet &sheet = page.sheet;
    Leaf leaf{sheet.width, sheet.height, {}, {}};
    std::vector<std::vector<Item>> rows(sheet.lines.size());
    std::vector<Box4> spans(sheet.lines.size(), Box4{1 << 29, 1 << 29, -(1 << 29), -(1 << 29)});
    std::vector<double> bases(sheet.lines.size());
    const auto item = [&](const Mark &m) {
      const Shape &s = book_.shapes[m.shape];
      const int bottom = sheet.height - m.bottom;
      return Item{{m.left, bottom - s.height, m.left + s.width, bottom}, &m};
    };
    const double slope = double(sheet.slope) * SLOPE_STEP / UNIT / 1024;
    for (size_t i = 0; i < rows.size(); ++i) {
      const Line &line = sheet.lines[i];
      for (const Mark &m : line.marks) {
        Item it = item(m);
        const double base = sheet.height - (double(line.base) / UNIT + slope * (m.left - line.marks[0].left));
        it.lift = int(std::lround(base - it.box.bottom));
        rows[i].push_back(it), spans[i].add(it.box);
      }
    }
    // Beside a drawing the file may hold several lines of print as one. These are taken apart below.
    std::vector<Item> rest;
    for (size_t i = 0; i < rows.size(); ++i) {
      std::vector<int> lifts;
      for (const Item &it : rows[i])
        if (letter(it) && it.box.height() * 4 >= small_ * 3) // no quotes
          lifts.push_back(it.lift);
      if (lifts.size() < 2)
        continue;
      std::sort(lifts.begin(), lifts.end());
      if (lifts[lifts.size() * 19 / 20] - lifts[lifts.size() / 20] > small_ * 3 / 2)
        rest.insert(rest.end(), rows[i].begin(), rows[i].end()), rows[i].clear(), spans[i] = {0, 0, 0, 0};
    }
    // Marks that sit on no line of the file, such as a large initial or a dash that is a rule.
    for (const Mark &m : sheet.loose) {
      const Item it = item(m);
      if (it.box.height() > 6 * small_ || it.box.width() > 14 * small_)
        continue;
      const int y = (it.box.top + it.box.bottom) / 2;
      size_t i = 0;
      while (i < rows.size() && !(y >= spans[i].top && y <= spans[i].bottom && it.box.height() <= 2 * spans[i].height()))
        ++i;
      if (i < rows.size())
        rows[i].push_back(it);
      else if (!rest.empty())
        rest.push_back(it);
    }
    for (const Mark &m : page.strokes) {
      const Picture &s = page.drawn[size_t(-1 - m.shape)];
      Item it{{m.left, sheet.height - m.bottom - s.height, m.left + s.width, sheet.height - m.bottom}, &m};
      if (s.height > 3 * small_ || s.width > 6 * small_ || (s.width > small_ / 2 && s.height > small_ / 2))
        continue;
      const int y = (it.box.top + it.box.bottom) / 2;
      size_t i = 0;
      while (i < sheet.lines.size() && !(y >= spans[i].top && y <= spans[i].bottom && s.height * 2 <= 3 * spans[i].height()))
        ++i;
      if (i == sheet.lines.size()) {
        if (!rest.empty())
          rest.push_back(it);
        continue;
      }
      const Line &line = sheet.lines[i];
      it.lift = int(std::lround(sheet.height - (double(line.base) / UNIT + slope * (m.left - line.marks[0].left)) - it.box.bottom));
      // A long one with letters above or below it is no dash, but underlines or divides.
      const auto over = [&](const Item &o) { return o.mark->shape >= 0 && std::min(o.box.right, it.box.right) - std::max(o.box.left, it.box.left) > small_ / 4; };
      if (s.width <= small_ || std::none_of(rows[i].begin(), rows[i].end(), over))
        rows[i].push_back(it);
    }
    const size_t given = rows.size();
    take_apart(rest, slope, rows);
    for (size_t i = 0; i < rows.size(); ++i) {
      const size_t before = leaf.pieces.size();
      cut(rows[i], leaf.pieces);
      for (size_t k = before; k < leaf.pieces.size(); ++k)
        leaf.pieces[k].found = i >= given;
    }
    order(leaf);
    return leaf;
  }

  // Reads one page with what is known so far.
  void read(const Page &page, Leaf &leaf, const std::unordered_map<uint64_t, Known> &known, const Gaps &gaps, net::Net::Work &work, Lesson &lesson) const {
    for (Piece &piece : leaf.pieces) {
      read(page, piece, known, gaps, work, lesson);
      if ((piece.found || (piece.cells.size() < 3 && piece.box.height() > 2 * small_)) && !piece.words.empty()) {
        std::vector<int> sure;
        for (const Text &word : piece.words)
          sure.push_back(int(word.sure * 100));
        if (median(sure) < 80)
          piece.words.clear();
      }
    }
  }

  // Draws the lines that another reader is to be asked for. Without any words it was no print but part of a drawing.
  void cut_out(const Page &page, Leaf &leaf, int below, std::atomic<int64_t> &size) const {
    for (Piece &piece : leaf.pieces)
      if (std::any_of(piece.words.begin(), piece.words.end(), [&](const Text &word) { return int(word.sure * 100) < below; })) {
        const Box4 box = frame(piece, 0, piece.cells.size());
        const int64_t margins = 2 * margin();
        if ((size += (box.width() + margins + 7) / 8 * (box.height() + margins)) > MOST_CUT)
          throw std::runtime_error("too much print for another reader");
        piece.cutting = cutting(page, piece);
      }
  }

  static constexpr int64_t MOST_CUT = int64_t(1) << 31; // bytes. 360 pages at 500 ppi have an eighth of that

private:
  int margin() const { return std::max(4, small_ / 2); }

  // Black on white as PBM, with a margin.
  std::string cutting(const Page &page, const Piece &piece) const {
    const Box4 box = frame(piece, 0, piece.cells.size());
    const int w = box.width(), h = box.height(), margin = this->margin();
    if (h < 4 || w < 2 || h > 2000)
      return {};
    const std::vector<uint8_t> &ink = ink_of(page, piece.cells, 0, piece.cells.size(), box);
    const size_t bytes = size_t(w + 2 * margin + 7) / 8;
    std::string out = "P4\n" + std::to_string(w + 2 * margin) + ' ' + std::to_string(h + 2 * margin) + '\n';
    const size_t start = out.size() + bytes * size_t(margin);
    out.resize(out.size() + bytes * size_t(h + 2 * margin));
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x)
        if (ink[size_t(y) * w + x])
          out[start + size_t(y) * bytes + size_t(x + margin) / 8] |= char(128 >> (x + margin) % 8);
    return out;
  }

  static uint64_t name(const Mark &m) { return m.shape < 0 ? uint64_t(1) << 40 | uint32_t(m.group) : uint64_t(m.shape) + 1; }
  bool letter(const Item &it) const { return it.box.height() * 5 >= small_ * 3 && it.box.height() <= small_ * 3 && it.box.width() <= small_ * 4; }

  // Marks of several lines into rows, by the bands of paper between them.
  void take_apart(const std::vector<Item> &marks, double slope, std::vector<std::vector<Item>> &rows) const {
    const auto level = [&](const Item &it, int y) { return y + int(std::lround(slope * it.box.left)); };
    std::vector<const Item *> letters;
    for (const Item &it : marks)
      if (letter(it))
        letters.push_back(&it);
    std::sort(letters.begin(), letters.end(), [&](const Item *a, const Item *b) { return level(*a, a->box.bottom) < level(*b, b->box.bottom); });
    struct Band {
      std::vector<int> bottoms;
      int base = 0;
      std::vector<Item> items;
    };
    std::vector<Band> bands;
    for (const Item *it : letters) { // the lower edges of a line lie close together, but for letters like p
      const int y = level(*it, it->box.bottom);
      if (bands.empty() || y - bands.back().bottoms.back() > small_ / 4)
        bands.emplace_back();
      bands.back().bottoms.push_back(y);
    }
    for (Band &band : bands)
      band.base = median(band.bottoms);
    // What hangs less than a letter below a fuller band belongs to it.
    for (size_t i = 1; i < bands.size();)
      if (Band &above = bands[i - 1], &here = bands[i]; here.base - above.base < small_ * 4 / 5)
        (above.bottoms.size() < here.bottoms.size() ? above.base = here.base : 0), above.bottoms.insert(above.bottoms.end(), here.bottoms.begin(), here.bottoms.end()), bands.erase(bands.begin() + long(i));
      else
        ++i;
    std::erase_if(bands, [](const Band &band) { return band.bottoms.size() < 2; });
    for (Item it : marks) {
      Band *best = nullptr;
      const int y = level(it, (it.box.top + it.box.bottom) / 2) + small_ / 2; // of the line that a small letter here would stand on
      for (Band &band : bands)
        if (!best || std::abs(band.base - y) < std::abs(best->base - y))
          best = &band;
      if (!best || std::abs(best->base - y) > small_ * 3 / 2)
        continue;
      it.lift = best->base - level(it, it.box.bottom);
      best->items.push_back(it);
    }
    for (Band &band : bands)
      rows.push_back(std::move(band.items));
  }

  // A row of marks into pieces, where the gap is wider than any space.
  void cut(std::vector<Item> &row, std::vector<Piece> &out) const {
    std::sort(row.begin(), row.end(), [](const Item &a, const Item &b) { return std::pair(a.box.left, a.box.top) < std::pair(b.box.left, b.box.top); });
    std::vector<Piece> pieces;
    int edge = 0;
    for (const Item &it : row) {
      const int shape = it.mark->shape, ink = shape < 0 ? it.box.width() * it.box.height() : book_.shapes[shape].ink;
      if (ink < std::max(3, small_ * small_ / 120) || it.box.height() > 5 * small_) // dust, or part of a drawing
        continue;
      if (pieces.empty() || it.box.left - edge > 2.6 * small_)
        pieces.push_back({it.box, {}, 0, 0, {}, 0, {}, false, false}), edge = it.box.right;
      Piece &piece = pieces.back();
      piece.box.add(it.box), edge = std::max(edge, it.box.right);
      if (!piece.cells.empty()) {
        Cell &last = piece.cells.back();
        const int shared = std::min(last.box.right, it.box.right) - std::max(last.box.left, it.box.left);
        // The two halves of a quotation mark are one cell too.
        const auto tick = [&](const Item &i) { return i.lift * 5 > small_ * 2 && i.box.height() * 4 < small_ * 3 && i.box.width() * 2 < small_; };
        const bool quote = last.items.size() == 1 && tick(last.items[0]) && tick(it) && it.lift - last.items[0].lift < small_ / 4 && last.items[0].lift - it.lift < small_ / 4 && -shared * 5 < small_ * 2;
        if (quote || shared * 2 > std::min(last.box.width(), it.box.width())) {
          last.box.add(it.box), last.items.push_back(it);
          continue;
        }
      }
      piece.cells.push_back({it.box, {it}});
    }
    for (Piece &piece : pieces) {
      if (std::all_of(piece.cells.begin(), piece.cells.end(), [&](const Cell &c) { return c.box.height() < small_ * 2 / 5; })) // dots and dashes alone
        continue;
      std::vector<int> lifts, tops;
      for (Cell &cell : piece.cells) {
        uint64_t key = 1;
        bool sure = true;
        std::sort(cell.items.begin(), cell.items.end(), [](const Item &a, const Item &b) { return std::pair(a.lift, name(*a.mark)) < std::pair(b.lift, name(*b.mark)); });
        for (const Item &it : cell.items) {
          key = mixed(mixed(key, name(*it.mark)), uint64_t(int64_t(std::floor(double(it.lift) * 5 / unit_ + .5))));
          sure &= it.mark->patches < 0;
          if (it.box.height() > small_ * 2 / 3)
            lifts.push_back(it.lift), tops.push_back(it.lift + it.box.height());
        }
        cell.key = sure ? key | 1 : 0;
      }
      if (tops.empty())
        tops.push_back(small_);
      std::sort(tops.begin(), tops.end());
      piece.type = tops[size_t(double(tops.size() - 1) * .9)];
      piece.base = piece.cells[0].items[0].box.bottom + piece.cells[0].items[0].lift;
      out.push_back(std::move(piece));
    }
  }

  // Columns, the order of reading, and paragraphs.
  void order(Leaf &leaf) const {
    std::vector<Piece> &all = leaf.pieces;
    // Pieces side by side are a row.
    std::vector<int> at(all.size());
    for (size_t i = 0; i < at.size(); ++i)
      at[i] = int(i);
    const auto middle = [&](int i) { return (all[size_t(i)].base * 2 - int(all[size_t(i)].type)) / 2; };
    std::stable_sort(at.begin(), at.end(), [&](int a, int b) { return middle(a) < middle(b); });
    std::vector<std::vector<int>> rows;
    for (const int i : at) {
      if (rows.empty() || middle(i) - middle(rows.back()[0]) > small_ * 3 / 4)
        rows.emplace_back();
      rows.back().push_back(i);
    }
    for (std::vector<int> &row : rows)
      std::sort(row.begin(), row.end(), [&](int a, int b) { return all[size_t(a)].box.left < all[size_t(b)].box.left; });
    std::vector<Piece> out;
    int paragraph = 0;
    place(leaf, rows, out, paragraph, 0);
    all = std::move(out);
  }

  using Rows = std::vector<std::vector<int>>;

  // Looks for the longest run of rows with a gutter that goes through all of them.
  void place(Leaf &leaf, const Rows &rows, std::vector<Piece> &out, int &paragraph, int depth) const {
    const std::vector<Piece> &all = leaf.pieces;
    size_t from = 0, count = 0;
    std::pair<int, int> gutter;
    constexpr int64_t MOST = 200'000'000; // a real page needs a few millions
    for (size_t i = 0; i < rows.size() && depth < 8; ++i)
      for (size_t k = 0; k + 1 < rows[i].size() && leaf.compared < MOST; ++k) {
        int low = all[size_t(rows[i][k])].box.right, high = all[size_t(rows[i][k + 1])].box.left;
        size_t j = i + 1, both = 1;
        for (; j < rows.size(); ++j) { // rows may end before the gutter, or begin behind it
          int a = low, b = high;
          bool left = false, right = false, cross = false;
          leaf.compared += int64_t(rows[j].size());
          for (const int p : rows[j]) {
            const Box4 &box = all[size_t(p)].box;
            if (box.left >= high || (box.left > low && box.left + box.right > low + high))
              right = true, b = std::min(b, box.left);
            else if (box.right <= low || (box.right < high && box.left + box.right <= low + high))
              left = true, a = std::max(a, box.right);
            else
              cross = true;
          }
          if (cross || b - a < small_ * 7 / 10)
            break;
          low = a, high = b, both += left && right;
        }
        if (both >= 4 && both * 2 > j - i && j - i > count)
          from = i, count = j - i, gutter = {low, high};
      }
    if (!count) {
      paragraphs(leaf, rows, out, paragraph);
      return;
    }
    const Rows before(rows.begin(), rows.begin() + long(from)), after(rows.begin() + long(from + count), rows.end());
    if (!before.empty())
      place(leaf, before, out, paragraph, depth + 1);
    Rows sides[2];
    size_t cells = 0;
    Box4 whole = all[size_t(rows[from][0])].box;
    for (size_t i = from; i < from + count; ++i)
      for (int side = 0; side < 2; ++side) {
        std::vector<int> part;
        for (const int p : rows[i])
          if ((all[size_t(p)].box.left >= gutter.second - 1) == side)
            part.push_back(p), whole.add(all[size_t(p)].box);
        cells += part.size();
        if (!part.empty())
          sides[side].push_back(part);
      }
    if (cells > 3 * count) { // a table: its rows stay together
      leaf.tables.push_back(whole);
      ++paragraph;
      for (size_t i = from; i < from + count; ++i)
        for (const int p : rows[i])
          out.push_back(all[size_t(p)]), out.back().paragraph = paragraph;
    } else
      for (const Rows &side : sides)
        if (!side.empty())
          place(leaf, side, out, paragraph, depth + 1);
    if (!after.empty())
      place(leaf, after, out, paragraph, depth + 1);
  }

  void paragraphs(const Leaf &leaf, const Rows &rows, std::vector<Piece> &out, int &paragraph) const {
    if (rows.empty())
      return;
    const std::vector<Piece> &all = leaf.pieces;
    std::vector<int> lefts, rights, steps;
    for (size_t i = 0; i < rows.size(); ++i) {
      lefts.push_back(all[size_t(rows[i][0])].box.left), rights.push_back(all[size_t(rows[i].back())].box.right);
      if (i)
        steps.push_back(all[size_t(rows[i][0])].base - all[size_t(rows[i - 1][0])].base);
    }
    std::vector<int> sorted = rights;
    std::sort(sorted.begin(), sorted.end());
    const int right = sorted[sorted.size() * 3 / 4], step = median(steps);
    for (size_t i = 0; i < rows.size(); ++i) {
      // The margin of the rows around tells an indent. The page may lie askew.
      int margin = lefts[i];
      for (size_t j = i < 4 ? 0 : i - 4; j < std::min(rows.size(), i + 5); ++j)
        margin = std::min(margin, lefts[j]);
      const Piece &first = all[size_t(rows[i][0])];
      const auto indent = [&](size_t j) { return lefts[j] - margin > small_ * 9 / 10; };
      bool fresh = !i;
      if (i) {
        const Piece &above = all[size_t(rows[i - 1][0])];
        fresh = first.base - above.base > std::min(step * 3 / 2, 6 * small_) || std::max(first.type, above.type) > 1.3 * std::min(first.type, above.type) ||
                (indent(i) && !indent(i - 1)) || (right - rights[i - 1] > 4 * small_ && !(indent(i) && indent(i - 1)));
      }
      paragraph += fresh;
      for (const int p : rows[i])
        out.push_back(all[size_t(p)]), out.back().paragraph = paragraph;
    }
  }

  // ---- reading ----

  struct Glance { // a run of cells for the network
    size_t from, to;
  };

  void read(const Page &page, Piece &piece, const std::unordered_map<uint64_t, Known> &known, const Gaps &gaps, net::Net::Work &work, Lesson &lesson) const {
    std::vector<Cell> &cells = piece.cells;
    const size_t n = cells.size();
    const double unit = std::max(piece.type, double(small_));
    std::vector<const std::string *> text(n);
    for (size_t i = 0; i < n; ++i)
      if (const auto found = cells[i].key ? known.find(cells[i].key) : known.end(); found != known.end())
        text[i] = found->second.text();
    std::vector<int> space(n + 1, 1); // before each cell: 1 yes, 0 no, -1 the network has to say
    const auto width = [&](size_t i) { return std::clamp(int((cells[i].box.left - cells[i - 1].box.right) * 40 / unit), 0, Gaps::WIDEST); };
    for (size_t i = 1; i < n; ++i)
      if (text[i] && text[i - 1])
        space[i] = gaps.verdict[size_t(kind_of_gap(*text[i - 1], *text[i]))][size_t(width(i))];
      else // unknown letters: only what holds for all kinds
        space[i] = [&] {
          const int first = gaps.verdict[0][size_t(width(i))];
          for (const auto &kind : gaps.verdict)
            if (kind[size_t(width(i))] != first)
              return -1;
          return first;
        }();
    // The network gets whole words if anything in them is unknown. Parts of them are read worse, and it saves little.
    std::vector<uint8_t> look(n);
    const auto around = [&](size_t i) {
      look[i] = 1;
      for (size_t k = 1; i >= k && space[i - k + 1] != 1; ++k)
        look[i - k] = 1;
      for (size_t k = 1; i + k < n && space[i + k] != 1; ++k)
        look[i + k] = 1;
    };
    for (size_t i = 0; i < n; ++i)
      if (!text[i])
        around(i);
      else if (i && space[i] < 0)
        around(i), around(i - 1);
    std::vector<std::string> said(n);
    std::vector<float> sure(n, .97f);
    for (size_t i = 0; i < n; ++i)
      if (!look[i])
        said[i] = *text[i], lesson.known += cells[i].box.width();
    for (size_t i = 0; i < n;) {
      if (!look[i]) {
        ++i;
        continue;
      }
      size_t j = i + 1;
      while (j < n && look[j])
        ++j;
      glance(page, piece, i, j, space, said, sure, work, lesson);
      i = j;
    }
    for (size_t i = 0; i < n; ++i) {
      if (!i || space[i] == 1 || piece.words.empty())
        piece.words.push_back({cells[i].box, "", 1});
      Text &word = piece.words.back();
      word.box.add(cells[i].box), word.text += said[i], word.sure = std::min(word.sure, sure[i]);
    }
    std::erase_if(piece.words, [](const Text &word) { return word.text.empty(); });
    // A page number may be set wide, and a 1 in old style has a lot of paper around it.
    const auto figures = [](const Text &word) { return word.text.find_first_not_of("0123456789IlOo") == std::string::npos; };
    bool one = piece.words.size() > 1 && n <= 5 && std::all_of(piece.words.begin(), piece.words.end(), figures);
    for (size_t i = 1; one && i < piece.words.size(); ++i)
      one = (piece.words[i].box.left - piece.words[i - 1].box.right) * 5 <= small_ * 3;
    if (one) {
      Text &first = piece.words[0];
      for (size_t i = 1; i < piece.words.size(); ++i)
        first.box.add(piece.words[i].box), first.text += piece.words[i].text, first.sure = std::min(first.sure, piece.words[i].sure);
      piece.words.resize(1);
    }
    // Two things that the shape of a letter alone does not say.
    size_t cell = 0;
    for (Text &word : piece.words) {
      std::vector<const Cell *> own;
      for (; cell < n && cells[cell].box.left < word.box.right; ++cell)
        if (cells[cell].box.left >= word.box.left)
          own.push_back(&cells[cell]);
      capitals(word, own);
      number(word.text);
    }
  }

  // Letters of one height that all stand on the line are capitals, and small ones if the first is taller.
  void capitals(Text &word, const std::vector<const Cell *> &cells) const {
    int lower = 0, letters = 0, low = 0, tall = 0; // the last two without a first letter that is a capital, as they are in small letters
    bool inside = false;                           // a capital that is not the first
    for (const char c : word.text)
      if (std::isalpha(uint8_t(c)))
        lower += std::islower(uint8_t(c)) != 0, inside |= letters && std::isupper(uint8_t(c)), low += std::strchr("acemnorsuvwxz", c) && (letters || std::islower(uint8_t(c))),
        tall += std::strchr("bdfhkl", std::tolower(c)) && (letters || std::islower(uint8_t(c))), ++letters;
      else if (uint8_t(c) >= 128) // other alphabets, ligatures and accents
        return;
    if (!lower || !((low && tall) || inside))
      return;
    std::vector<int> heights;
    for (size_t i = 0; i < cells.size(); ++i)
      if (const Box4 &box = cells[i]->box; box.height() > small_ * 3 / 5 && (i || !std::isupper(uint8_t(word.text[0])))) {
        heights.push_back(box.height());
        if (std::abs(cells[i]->items[0].lift) > small_ / 6)
          return;
      }
    if (heights.size() + (std::isupper(uint8_t(word.text[0])) != 0) < size_t(letters) || heights.size() < 2) // or letters touch
      return;
    std::sort(heights.begin(), heights.end());
    if (heights.back() - heights.front() > std::max(3, heights.front() / (inside ? 5 : 8)))
      return;
    for (char &c : word.text)
      c = char(std::toupper(uint8_t(c)));
  }

  // Many types have a 1 that is an I, and a 0 that is an o.
  static void number(std::string &text) {
    int digits = 0, others = 0;
    for (const char c : text)
      digits += c >= '0' && c <= '9', others += !(c >= '0' && c <= '9') && !std::strchr("IlOo.,:;-()[]*$/'\"", c);
    others -= text.starts_with("£") ? 2 : 0; // its two bytes
    if (digits && !others)
      for (char &c : text)
        c = c == 'I' || c == 'l' ? '1' : c == 'O' || c == 'o' ? '0' : c;
  }

  // Around some cells, but as high as the whole line, so that a comma does not grow to a letter.
  static Box4 frame(const Piece &piece, size_t from, size_t to) {
    Box4 box = piece.cells[from].box;
    for (size_t i = from; i < to; ++i)
      box.add(piece.cells[i].box);
    box.top = std::min(box.top, std::max(piece.box.top, piece.base - int(1.25 * piece.type)));
    box.bottom = std::max(box.bottom, std::min(piece.box.bottom, piece.base + int(.45 * piece.type)));
    return box;
  }

  void glance(const Page &page, const Piece &piece, size_t from, size_t to, std::vector<int> &space, std::vector<std::string> &said, std::vector<float> &sure, net::Net::Work &work, Lesson &lesson) const {
    const std::vector<Cell> &cells = piece.cells;
    const Box4 box = frame(piece, from, to);
    const int h = box.height(), w = box.width();
    if (h < 4 || w < 2 || h > 2000)
      return;
    const double scale = 32.0 / h;
    const int wide = std::clamp(int(std::lround(w * scale)), 2, 8000), full = (wide + 8 + 3) & ~3;
    float *strip = work.strip.need(size_t(net::Net::ROWS) * full);
    std::memset(strip, 0, size_t(net::Net::ROWS) * full * sizeof(float));
    draw(page, cells, from, to, box, wide / double(w), scale, strip, full);
    thread_local std::vector<net::Sign> signs;
    net_.read(strip, full, work, signs);
    lesson.read += w;
    // Each sign belongs to the cell that it stands in.
    const double back = double(w) / wide, unit = std::max(piece.type, double(small_));
    std::vector<int> count(to - from);
    std::vector<float> least(to - from, 1);
    std::vector<uint8_t> gap(to - from + 1);
    size_t last = from;
    bool blank = false, any = false;
    for (const net::Sign &sign : signs) {
      const std::string &name = net_.names[size_t(sign.sign)];
      if (name == " ") {
        blank = true;
        continue;
      }
      const double x = box.left + (sign.column - 4) * back + SHIFT * h;
      size_t best = last;
      double least_off = 1e9;
      for (size_t i = last; i < to; ++i) {
        const Box4 &b = cells[i].box;
        const double off = std::max({0.0, b.left - x, x - b.right}) + .15 * std::abs(x - (b.left + b.right) / 2.0);
        if (off < least_off)
          least_off = off, best = i;
        if (b.left - x > least_off)
          break;
      }
      if (blank && any && best != last)
        gap[best - from] = 1;
      else if (blank && any) // a space inside of a cell: marks that lean over each other
        said[best] += " ";
      blank = false, any = true;
      said[best] += name, ++count[best - from], least[best - from] = std::min(least[best - from], sign.sure);
      last = best;
    }
    for (size_t i = from; i < to; ++i) {
      const bool clear = least[i - from] > .85f;
      sure[i] = least[i - from];
      if (cells[i].key && clear && (count[i - from] || cells[i].box.height() > small_ / 2))
        lesson.cells.emplace_back(cells[i].key, count[i - from] ? said[i] : "");
      if (i > from) {
        if (count[i - from] && count[i - 1 - from] && clear && least[i - 1 - from] > .85f)
          lesson.gaps.push_back({kind_of_gap(said[i - 1], said[i]), std::clamp(int((cells[i].box.left - cells[i - 1].box.right) * 40 / unit), 0, Gaps::WIDEST), gap[i - from]});
        space[i] = gap[i - from];
      }
    }
  }

  static constexpr size_t AROUND = 2; // cells on both sides
  static constexpr double SHIFT = .13; // the network speaks a little before the middle of a letter

  // The marks as they are, a byte for each pixel.
  const std::vector<uint8_t> &ink_of(const Page &page, const std::vector<Cell> &cells, size_t from, size_t to, const Box4 &box) const {
    const int w = box.width(), h = box.height();
    thread_local std::vector<uint8_t> ink;
    ink.assign(size_t(w) * h, 0);
    const auto put = [&](const std::vector<uint8_t> &pixels, int width, int height, int left, int bottom, bool add) {
      for (int y = 0; y < height; ++y) {
        const int v = bottom - 1 - y - box.top;
        if (v < 0 || v >= h)
          continue;
        const int a = std::max(0, box.left - left), b = std::min(width, box.right - left);
        const uint8_t *p = &pixels[size_t(y) * width];
        uint8_t *q = &ink[size_t(v) * w] + left - box.left;
        if (add)
          for (int x = a; x < b; ++x)
            q[x] |= p[x];
        else
          for (int x = a; x < b; ++x)
            q[x] &= uint8_t(!p[x]);
      }
    };
    for (size_t i = from; i < to; ++i)
      for (const Item &it : cells[i].items) {
        const Picture &letter = it.mark->shape < 0 ? page.drawn[size_t(-1 - it.mark->shape)] : book_.pictures[it.mark->shape];
        put(letter.pixels, letter.width, letter.height, it.box.left, it.box.bottom, true);
      }
    for (size_t i = from; i < to; ++i) // what patches take away may be ink of a neighbour too, which is rare and small
      for (const Item &it : cells[i].items)
        if (it.mark->patches >= 0)
          for (const Patch &patch : page.patches[size_t(it.mark->patches - page.first)])
            put(patch.pixels, patch.width, patch.height, it.box.left + patch.x, it.box.bottom - patch.y, patch.add);
    return ink;
  }

  // The marks at the scale of the network. Each pixel of the strip is the share of ink under it.
  void draw(const Page &page, const std::vector<Cell> &cells, size_t from, size_t to, const Box4 &box, double across, double down, float *strip, int full) const {
    const int w = box.width(), h = box.height();
    const std::vector<uint8_t> &ink = ink_of(page, cells, from, to, box);
    // First across, a row at a time, then down.
    const int wide = int(std::lround(w * across));
    thread_local std::vector<float> row;
    row.resize(size_t(wide));
    struct Share {
      int at;
      float first, second;
    };
    thread_local std::vector<Share> shares;
    shares.resize(size_t(w));
    const double cell = double(wide) / w;
    for (int x = 0; x < w; ++x) {
      const double a = x * cell, b = a + cell;
      const int at = std::min(int(a), wide - 1);
      const double cut = std::min(b, double(at + 1));
      shares[size_t(x)] = {at, float(cut - a), at + 1 < wide ? float(b - cut) : 0.f};
    }
    const int above = (net::Net::ROWS - 32) / 2;
    for (int y = 0; y < h; ++y) {
      const uint8_t *p = &ink[size_t(y) * w];
      std::fill(row.begin(), row.end(), 0.f);
      bool any = false;
      for (int x = 0; x < w;) {
        uint64_t eight;
        if (x + 8 <= w && (std::memcpy(&eight, p + x, 8), !eight)) {
          x += 8;
          continue;
        }
        if (p[x]) {
          const Share &s = shares[size_t(x)];
          any = true, row[size_t(s.at)] += s.first;
          if (s.second > 0)
            row[size_t(s.at) + 1] += s.second;
        }
        ++x;
      }
      if (!any)
        continue;
      const double a = y * down, b = a + down;
      for (int v = int(a); v < std::min(32, int(std::ceil(b))); ++v)
        if (const float share = float(std::min(b, v + 1.0) - std::max(a, double(v))); share > 0) {
          float *q = strip + size_t(above + v) * full + 4;
          for (int x = 0; x < wide; ++x)
            q[x] += share * row[size_t(x)];
        }
    }
  }

  const Book &book_;
  const net::Net &net_;
  int small_ = 0, unit_ = 0;
  std::vector<int> heights_;
};

int script_of(const std::string &sign) { // 1 Latin, 2 Cyrillic, 0 what both have
  const uint8_t first = uint8_t(sign[0]);
  if (sign.size() == 1)
    return std::isalpha(first) ? 1 : 0;
  return sign.size() == 2 && first >= 0xd0 && first <= 0xd3 ? 2 : sign.size() == 2 && first >= 0xc3 && first <= 0xc5 ? 1 : 0;
}

void read_book(const std::string &source, const std::string &signs, const std::string &cuttings, int below) {
  using Clock = std::chrono::steady_clock;
  const auto start = Clock::now();
  const auto since = [&] { return std::chrono::duration<double>(Clock::now() - start).count(); };
  const auto trained = [](const std::string &script) {
    return net::Net(weights_start, size_t(weights_end - weights_start), [&](const std::string &s) { return script == "all" || !script_of(s) || script_of(s) == (script == "cyrillic" ? 2 : 1); });
  };
  std::string script = signs == "auto" ? "latin" : signs;
  bool sure_of_it = signs != "auto";
  net::Net net = trained(script);
  Book book;
  std::optional<Reader> reader;
  std::vector<Leaf> pages;
  std::unordered_map<uint64_t, Known> known;
  Gaps gaps;
  gaps.decide();
  int64_t read = 0, looked_up = 0;
  const bool learn = !std::getenv("SHN_ALWAYS_READ"); // for tests
  std::ofstream cut;
  if (!cuttings.empty())
    cut.open(cuttings, std::ios::binary);
  std::atomic<int64_t> cut_size{0};
  size_t done = 0;
  const auto next = [&] { return std::min(done + (done < 8 ? 4 : done < 16 ? 8 : 16), book.pages.size()); }; // where the round ends
  const auto round = [&] {
    if (!done)
      reader.emplace(book, net), pages.resize(book.pages.size());
    const size_t from = done, size = next() - from;
    reader->measure(from, from + size);
    if (!sure_of_it) { // which alphabet it is, is asked of the first pages with enough letters
      const net::Net both = trained("all");
      const Reader look(*reader, both);
      std::array<int, 3> letters{};
      net::Net::Work work;
      for (size_t i = from; i < from + size; ++i) {
        Leaf leaf = look.layout(book.pages[i]);
        Lesson nothing;
        look.read(book.pages[i], leaf, {}, gaps, work, nothing);
        for (const Piece &piece : leaf.pieces)
          for (const Text &word : piece.words)
            if (word.sure > .8f)
              for (size_t k = 0, n; k < word.text.size(); k += n)
                n = uint8_t(word.text[k]) < 0x80 ? 1 : uint8_t(word.text[k]) < 0xe0 ? 2 : 3, ++letters[size_t(script_of(word.text.substr(k, n)))];
      }
      if (letters[1] + letters[2] > 300) {
        sure_of_it = true;
        if (letters[2] > letters[1])
          net = trained(script = "cyrillic");
      }
    }
    std::vector<Lesson> lessons(size);
    parallel(size, [&](size_t i) {
      thread_local net::Net::Work work;
      pages[from + i] = reader->layout(book.pages[from + i]);
      reader->read(book.pages[from + i], pages[from + i], known, gaps, work, lessons[i]);
      if (!cuttings.empty())
        reader->cut_out(book.pages[from + i], pages[from + i], below, cut_size);
      book.pages[from + i] = {}; // the marks were only needed here
    });
    for (size_t i = from; i < from + size; ++i)
      for (Piece &piece : pages[i].pieces)
        if (!piece.cutting.empty())
          cut << piece.cutting, piece.cutting = {}, piece.cut = true;
    for (const Lesson &lesson : lessons) {
      read += lesson.read, looked_up += lesson.known;
      if (!learn)
        continue;
      for (const auto &[key, text] : lesson.cells)
        known[key].add(text);
      for (const auto &[kind, width, space] : lesson.gaps)
        ++gaps.seen[size_t(kind)][size_t(width)][size_t(space)];
    }
    gaps.decide();
    done += size;
  };
  if (thread_count() < 2) {
    load(source, book, [&](size_t there) {
      if (there && there == next())
        round();
    });
  } else { // the pages are read while the file goes on
    std::mutex lock;
    std::condition_variable more;
    size_t there = 0;
    bool over = false;
    std::exception_ptr error;
    std::jthread file([&] {
      try {
        load(source, book, [&](size_t n) {
          const std::lock_guard guard(lock);
          there = n, more.notify_one();
        });
      } catch (...) {
        const std::lock_guard guard(lock);
        error = std::current_exception();
      }
      const std::lock_guard guard(lock);
      over = true, more.notify_one();
    });
    for (;;) {
      {
        std::unique_lock guard(lock);
        more.wait(guard, [&] { return over || (there && there >= next()); });
        if (error || (over && done == book.pages.size()))
          break;
      }
      round();
    }
    file.join();
    if (error)
      std::rethrow_exception(error);
  }
  std::string out;
  const auto box = [&](const Box4 &b) {
    for (const int v : {b.left, b.top, b.right, b.bottom})
      out += ' ' + std::to_string(v);
  };
  for (const Leaf &leaf : pages) {
    out += "page " + std::to_string(leaf.width) + ' ' + std::to_string(leaf.height) + '\n';
    for (const Box4 &table : leaf.tables)
      out += "table", box(table), out += '\n';
    for (const Piece &piece : leaf.pieces) {
      if (piece.words.empty())
        continue;
      out += "line", box(piece.box), out += ' ' + std::to_string(int(std::lround(piece.type * 1.35))) + ' ' + std::to_string(piece.paragraph) + '\n';
      if (piece.cut)
        out += "cut\n";
      for (const Text &word : piece.words)
        out += "word", box(word.box), out += ' ' + std::to_string(int(word.sure * 100)) + ' ' + word.text + '\n';
    }
  }
  if (!cuttings.empty() && !cut.flush())
    throw std::runtime_error("cannot write " + cuttings);
  std::cout << out;
  if (std::getenv("SHN_TIMES"))
    std::fprintf(stderr, "%zu pages: %.3f s, %.1f%% of the print looked up\n", pages.size(), since(), 100.0 * double(looked_up) / double(std::max<int64_t>(1, read + looked_up)));
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 2 || argc == 4 || argc > 5) {
    std::cerr << "usage: shnread <in.shn> [auto | latin | cyrillic | all [<cuttings> <below>]]\n";
    return 2;
  }
  try {
    read_book(argv[1], argc > 2 ? argv[2] : "auto", argc > 4 ? argv[3] : "", argc > 4 ? std::atoi(argv[4]) : 0);
    return 0;
  } catch (const std::exception &error) {
    std::cerr << argv[1] << ": " << error.what() << '\n';
    return 1;
  }
}
