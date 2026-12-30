// Pages as Markdown: the text, and what is drawn as pictures.
//
// The text comes from shnread (tools/read), which reads the shapes in the file and needs no page, or, for a
// language that is named, from Tesseract. That one gets each page in gray at 300 ppi. Both are programs of their own and
// give words, lines and paragraphs with their places. What is done here with them:
//
// * Ink that is large and not made of lines that were read well is a picture. So are most tables and
//   formulas: better a picture of the numbers than wrong numbers.
// * A line at the top or bottom that is a page number, or that comes back on pages near by, is not text.
// * Large type and short lines of capitals are headings.
// * Words broken at the end of a line are joined, as are paragraphs that go on over the page.
//
// Reading is a guess, unlike everything else here. A wrong digit in text cannot be seen.
#pragma once

#include "image.h"
#include "process.h"
#include "reader.h"

#include <cwctype>
#include <locale.h>
#include <map>
#include <numeric>
#include <optional>
#include <regex>
#include <set>
#include <sstream>

// ---- signs of all scripts ----

template <class Use> void each_sign(const std::string &text, const Use &use) { // UTF-8 taken apart: use(sign, its bytes)
  for (size_t i = 0; i < text.size();) {
    const size_t from = i;
    const unsigned char c = (unsigned char)text[i++];
    int more = c >= 0xf0 ? 3 : c >= 0xe0 ? 2 : c >= 0xc0 ? 1 : 0;
    char32_t sign = more ? c & (0x3f >> more) : c;
    for (; more && i < text.size() && ((unsigned char)text[i] & 0xc0) == 0x80; --more)
      sign = sign << 6 | ((unsigned char)text[i++] & 0x3f);
    use(sign, text.substr(from, i - from));
  }
}

inline std::u32string signs_of(const std::string &text) {
  std::u32string out;
  each_sign(text, [&](char32_t sign, const std::string &) { out += sign; });
  return out;
}

inline locale_t every_script() { // the tables of the C library, whatever language the machine is set to
  static const locale_t tables = newlocale(LC_CTYPE_MASK, "C.UTF-8", nullptr);
  if (!tables)
    throw Failure("this system lacks the locale C.UTF-8");
  return tables;
}
inline bool small(char32_t c) { return !(c >= 0x10d0 && c < 0x1100) && iswlower_l(wint_t(c), every_script()); }
// (Georgian has no small letters in use, though the tables say so)
inline bool capital(char32_t c) { return iswupper_l(wint_t(c), every_script()); }
inline bool letter(char32_t c) { return iswalpha_l(wint_t(c), every_script()); }

inline bool digit(char32_t c) { // also those of Arabic, Persian, the scripts of India, Thai, Lao, Burmese and Khmer
  return (c >= '0' && c <= '9') || (c >= 0x660 && c <= 0x669) || (c >= 0x6f0 && c <= 0x6f9) || (c >= 0x900 && c < 0xd80 && (c & 0x7f) >= 0x66 && (c & 0x7f) <= 0x6f) ||
         (c >= 0xe50 && c <= 0xe59) || (c >= 0xed0 && c <= 0xed9) || (c >= 0x1040 && c <= 0x1049) || (c >= 0x17e0 && c <= 0x17e9);
}

// Tesseract is less sure of these, also where it is right: thousands of Chinese signs, or vowels as points around the letters.
// All but Latin with its ligatures, Greek and Cyrillic, and signs like dashes. No digits: a table is to stay a picture.
inline bool rarer(char32_t c) { return c >= 0x530 && !(c >= 0x1e00 && c < 0x2e80) && !(c >= 0xfb00 && c < 0xfb07) && !digit(c); }

// Thai, Lao, Burmese and Khmer have spaces between sentences only, and old Korean in columns has few.
// Tesseract gives every sign as a word there, so the gap on the page has to tell.
inline bool by_gap(char32_t c) { return (c >= 0xe00 && c < 0xf00) || (c >= 0x1000 && c < 0x10a0) || (c >= 0x1780 && c < 0x1800); }
inline bool korean(char32_t c) { return (c >= 0x1100 && c < 0x1200) || (c >= 0x3130 && c < 0x3190) || (c >= 0xac00 && c < 0xd7b0); }

// Chinese and Japanese are written without spaces. Korean is not among them, it has spaces.
inline bool unspaced(char32_t c) { return (c >= 0x2e80 && c < 0xa4d0 && !korean(c)) || (c >= 0xf900 && c < 0xfb00) || (c >= 0xff00 && c < 0xfff0) || (c >= 0x20000 && c < 0x40000); }

inline const char *between(const std::string &a, const std::string &b) {
  const std::u32string left = signs_of(a.substr(a.size() - std::min<size_t>(a.size(), 4))), right = signs_of(b.substr(0, 4));
  return left.empty() || right.empty() || (unspaced(left.back()) && unspaced(right[0])) || (by_gap(left.back()) && by_gap(right[0])) ? "" : " ";
}

struct Word {
  Box box;
  std::string text;
  int sure = 0; // of 100
  int gap = 0;  // to the word before it in the line, for scripts where that decides: 1 a space, -1 none
};

inline const char *space(const std::string &before, const Word &word) { return before.empty() || word.gap < 0 ? "" : word.gap > 0 ? " " : between(before, word.text); }

struct Line {
  Box box;
  double size = 0; // height of the type in px
  int paragraph = 0;
  bool running = false; // a page number or the title at the top of each page
  int picture = -1;     // the picture that it is a part of
  std::vector<Word> words;
  bool fits = false; // is print for another reason: right below a line of the same size that was read well, or it was so before another reader

  int sure() const { // the middle one
    std::vector<int> all;
    for (const Word &word : words)
      all.push_back(word.sure);
    std::nth_element(all.begin(), all.begin() + long(all.size() / 2), all.end());
    return all[all.size() / 2];
  }

  // Read: hatching gives words too, but Tesseract is not sure of them.
  bool well() const {
    size_t signs = 0, rare = 0;
    for (const Word &word : words)
      for (const char32_t c : signs_of(word.text))
        ++signs, rare += rarer(c);
    return fits || sure() >= (rare * 2 > signs ? 50 : 70);
  }
};

struct ReadPage {
  int width = 0, height = 0;
  std::vector<Line> lines;
  std::vector<Box> pictures;
};

constexpr int READ_AT = 300; // ppi, what Tesseract is made for

inline std::string join(const std::vector<Word> &words) {
  std::string out;
  for (const Word &word : words)
    out += space(out, word) + word.text;
  return out;
}

// ---- what shnread says ----

// Without what two readers write in two ways: spaces, and the kind of quotes and dashes.
inline std::u32string bones(const std::string &text) {
  std::u32string out;
  for (const char32_t c : signs_of(text))
    if (c == 0x2018 || c == 0x2019 || c == 0x201a || c == '`')
      out += U'\'';
    else if (c == 0x201c || c == 0x201d || c == 0x201e || c == 0xab || c == 0xbb)
      out += U'"';
    else if (c >= 0x2010 && c <= 0x2015) {
      if (out.empty() || out.back() != '-')
        out += U'-';
    } else if (c != ' ' && !(c == '-' && !out.empty() && out.back() == '-'))
      out += c;
  return out;
}

inline size_t edits(const std::u32string &a, const std::u32string &b) {
  std::vector<size_t> row(b.size() + 1);
  std::iota(row.begin(), row.end(), size_t(0));
  for (size_t i = 0; i < a.size(); ++i) {
    size_t corner = std::exchange(row[0], i + 1);
    for (size_t k = 0; k < b.size(); ++k)
      corner = std::exchange(row[k + 1], std::min({row[k] + 1, row[k + 1] + 1, corner + (a[i] != b[k])}));
  }
  return row.back();
}

// Words that another reader found somewhere in <box>. Where each one is follows from their lengths.
inline std::vector<Word> spread(const std::vector<std::string> &texts, const Box &box, int sure) {
  std::vector<Word> out;
  double all = -1, at = 0;
  for (const std::string &text : texts)
    all += double(signs_of(text).size()) + 1;
  for (const std::string &text : texts) {
    const double size = double(signs_of(text).size());
    const int left = box.x + int(box.width * at / all), right = box.x + int(box.width * (at + size) / all);
    out.push_back({Box(left, box.y, std::max(1, right - left), box.height), text, sure, 1}), at += size + 1;
  }
  return out;
}

// I, V, X and so on, with a comma or the like. A single I is none, as it is a word, nor is what may be a word in small letters but for ii, iv, xii...
inline bool roman(const std::u32string &text) {
  size_t large = 0, small = 0;
  bool only_i = true;
  for (const char32_t c : text)
    if (std::u32string_view(U"IVXLCDM").find(c) != std::u32string_view::npos)
      ++large, only_i &= c == U'I';
    else if (std::u32string_view(U"ivxlc").find(c) != std::u32string_view::npos)
      ++small;
    else if (letter(c))
      return false;
  return (large > !!only_i && !small) || (small > 1 && !large);
}

// Whether <fresh> is another reading of all of <old>: each word has one much like it, or two were joined or one was split.
// These must have the same letters, but for one in long words, or "not her" would become "other".
// Words that we did not see may come in between.
inline bool all_there(const std::vector<std::u32string> &old, const std::vector<std::u32string> &fresh) {
  const auto speck = [](char32_t c) { return std::u32string_view(U".,:;'\"`´‘’‚“”„«»·•*-–—_~^|").find(c) != std::u32string_view::npos; };
  const auto plain = [&](std::u32string a) { return std::erase_if(a, speck), a; };
  const auto like = [&](const std::u32string &one, const std::u32string &two) { // quotes and commas make no word like another
    const std::u32string a = plain(one), b = plain(two);
    const size_t longer = std::max(a.size(), b.size()), apart = edits(a, b);
    return apart * 2 <= longer && apart < longer;
  };
  const auto joined = [&](const std::u32string &one, const std::u32string &two, const std::u32string &whole) {
    const std::u32string a = plain(one + two), b = plain(whole);
    return b.size() > std::max(plain(one).size(), plain(two).size()) && edits(a, b) <= (std::min(a.size(), b.size()) >= 8);
  };
  std::vector<std::vector<uint8_t>> can(old.size() + 1, std::vector<uint8_t>(fresh.size() + 1)); // the first i and k can be laid side by side
  can[0][0] = 1;
  for (size_t i = 0; i <= old.size(); ++i)
    for (size_t k = 0; k <= fresh.size(); ++k) {
      if (!can[i][k])
        continue;
      if (k < fresh.size())
        can[i][k + 1] = 1;
      if (i < old.size() && plain(old[i]).empty()) // a stray comma or dash
        can[i + 1][k] = 1;
      if (i < old.size() && k < fresh.size() && like(old[i], fresh[k]))
        can[i + 1][k + 1] = 1;
      if (i + 1 < old.size() && k < fresh.size() && joined(old[i], old[i + 1], fresh[k]))
        can[i + 2][k + 1] = 1;
      if (i < old.size() && k + 1 < fresh.size() && joined(fresh[k], fresh[k + 1], old[i]))
        can[i + 1][k + 2] = 1;
    }
  return can[old.size()][fresh.size()];
}

// Lays the line of the other reader beside ours. Between words that are the same its version counts, as it is better at
// commas and spaces, too. But numbers stay as they are, with the signs around them, and no word may go. What was changed
// stays as unsure as it was.
inline void weigh(Line &line, const std::vector<std::string> &theirs) {
  std::vector<std::u32string> a, b;
  std::u32string one, other;
  for (const Word &word : line.words)
    a.push_back(bones(word.text)), one += a.back();
  for (const std::string &text : theirs)
    b.push_back(bones(text)), other += b.back();
  if (one.size() * other.size() > 1 << 24) // no line of a book
    return;
  if (edits(one, other) * 4 > std::max({one.size(), other.size(), size_t(8)})) // made up, most likely
    return;
  std::vector<std::vector<int>> same(a.size() + 1, std::vector<int>(b.size() + 1)); // the most words in common from here on
  for (size_t i = a.size(); i-- > 0;)
    for (size_t k = b.size(); k-- > 0;)
      same[i][k] = a[i] == b[k] ? same[i + 1][k + 1] + 1 : std::max(same[i + 1][k], same[i][k + 1]);
  const auto digits = [](const std::u32string &text) { return std::any_of(text.begin(), text.end(), digit); };
  const auto number = [&](const std::u32string &text) { return digits(text) || roman(text); };
  const auto sign = [](const std::u32string &text) { return std::none_of(text.begin(), text.end(), letter); };
  std::vector<Word> out;
  for (size_t i = 0, k = 0; i < a.size() || k < b.size();) {
    if (i < a.size() && k < b.size() && a[i] == b[k]) {
      out.push_back(line.words[i++]), out.back().sure = 99, ++k;
      continue;
    }
    const size_t from = i, start = k;
    while ((i < a.size() || k < b.size()) && !(i < a.size() && k < b.size() && a[i] == b[k]))
      k == b.size() || (i < a.size() && same[i + 1][k] >= same[i][k + 1]) ? ++i : ++k;
    const std::vector<std::u32string> old(a.begin() + long(from), a.begin() + long(i)), fresh(b.begin() + long(start), b.begin() + long(k));
    const bool beside = (from && number(a[from - 1])) || (i < a.size() && number(a[i])); // a minus or a pound may stand alone
    const auto any = [&](const auto &kind) { return std::any_of(old.begin(), old.end(), kind) || std::any_of(fresh.begin(), fresh.end(), kind); };
    if (any(number) || (beside && any(sign)) || !all_there(old, fresh)) {
      out.insert(out.end(), line.words.begin() + long(from), line.words.begin() + long(i));
      continue;
    }
    int sure = 50;
    const int left = from ? line.words[from - 1].box.br().x : line.box.x, right = i < a.size() ? line.words[i].box.x : line.box.br().x;
    Box box(left, line.box.y, std::max(1, right - left), line.box.height);
    if (i > from) {
      box = line.words[from].box, sure = 100;
      for (size_t j = from; j < i; ++j)
        box |= line.words[j].box, sure = std::min(sure, line.words[j].sure);
    }
    for (Word &word : spread({theirs.begin() + long(start), theirs.begin() + long(k)}, box, sure))
      out.push_back(std::move(word));
  }
  line.fits |= line.well(); // split words must not make a line look like hatching, which is left out
  line.words = std::move(out);
}

inline void hear(Line &line, const std::string &answer, bool alone) {
  const std::u32string signs = signs_of(answer);
  std::vector<std::string> texts;
  std::istringstream in(answer);
  if (std::any_of(signs.begin(), signs.end(), [](char32_t c) { return letter(c) || digit(c); })) // or it is what models make of dirt
    for (std::string text; in >> text;)
      texts.push_back(text);
  if (alone && texts.size() == line.words.size())
    for (size_t i = 0; i < texts.size(); ++i)
      line.words[i].text = texts[i], line.words[i].sure = 90, line.words[i].gap = 1;
  else if (alone)
    line.words = spread(texts, line.box, 90);
  else if (!texts.empty())
    weigh(line, texts);
}

// In talk each line may be a paragraph. shnread sees that all of them are indented, but not what they say.
// It comes after give_labels, which keeps lines beside a drawing by the length of their paragraph.
inline void split_talk(ReadPage &page) {
  std::vector<Line> &lines = page.lines;
  const auto left = [&](size_t i) { return lines[i].box.x; };
  const auto right = [&](size_t i) { return lines[i].box.br().x; };
  std::vector<uint8_t> fresh(lines.size());
  for (size_t i = 1; i < lines.size(); ++i) {
    const Line &line = lines[i], &above = lines[i - 1];
    const double size = line.size;
    if (line.paragraph != above.paragraph || line.box.y < above.box.y + above.box.height / 2 || std::abs(left(i) - left(i - 1)) > size / 2)
      continue;
    int margin = left(i), end = right(i);
    for (size_t k = i < 8 ? 0 : i - 8; k < std::min(lines.size(), i + 9); ++k)
      if (lines[k].box.x < line.box.br().x && line.box.x < lines[k].box.br().x && lines[k].size < 1.3 * size && size < 1.3 * lines[k].size)
        margin = std::min(margin, left(k)), end = std::max(end, right(k));
    const double indent = left(i) - margin;
    if (above.words.back().text.empty() || line.words[0].text.empty())
      continue;
    if (indent < 0.7 * size || indent > 6 * size)
      continue;
    const std::u32string last = signs_of(above.words.back().text), first = signs_of(line.words[0].text);
    const auto any = [](std::u32string_view of, char32_t c) { return of.find(c) != std::u32string_view::npos; };
    const bool ended = any(U".!?”\"’—:", last.back()), talk = any(U"“\"‘", first[0]);
    const bool room = right(i - 1) + size / 2 + line.words[0].box.width < end - size; // the word would have fitted into the line above
    const bool said = last.size() > 1 && any(U"”\"", last.back()) && any(U".!?", last[last.size() - 2]) && capital(first[0]);
    fresh[i] = (ended && (room || talk)) || said;
  }
  int more = 0;
  for (size_t i = 0; i < lines.size(); ++i)
    lines[i].paragraph += more += fresh[i];
}

// All pages of a book. Tables of numbers become pictures of the page.
inline std::vector<ReadPage> read_shapes(const fs::path &shapes, int jobs, const Other &other) {
  std::vector<std::string> command{"shnread", shapes};
  const fs::path cuttings = shapes.parent_path() / "cuttings.pbm";
  if (!other.program.empty())
    command.insert(command.end(), {"auto", cuttings, std::to_string(other.alone ? 101 : DOUBT)});
  const Done done = start(command, {"JB2_THREADS=" + std::to_string(jobs)});
  if (done.code)
    throw Failure("shnread exited " + std::to_string(done.code) + ": " + done.err.substr(0, 500));
  std::vector<ReadPage> pages;
  std::vector<std::vector<Box>> tables;
  struct Place {
    size_t page, line;
  };
  std::vector<Place> asked;
  std::istringstream in(done.out);
  const auto box = [](std::istringstream &from, const ReadPage &page) {
    int a = 0, b = 0, c = 0, d = 0;
    if (!(from >> a >> b >> c >> d))
      throw Failure("cannot understand what shnread wrote");
    return Box(cv::Point(a, b), cv::Point(c, d)) & Box(0, 0, page.width, page.height);
  };
  for (std::string row; std::getline(in, row);) {
    std::istringstream from(row);
    std::string kind;
    from >> kind;
    if (kind == "page") {
      pages.emplace_back(), tables.emplace_back();
      from >> pages.back().width >> pages.back().height;
    } else if (pages.empty()) {
      throw Failure("cannot understand what shnread wrote");
    } else if (kind == "table") {
      tables.back().push_back(box(from, pages.back()));
    } else if (kind == "line") {
      Line line;
      line.box = box(from, pages.back());
      from >> line.size >> line.paragraph;
      pages.back().lines.push_back(std::move(line));
    } else if (kind == "word" && !pages.back().lines.empty()) {
      Word word;
      word.box = box(from, pages.back());
      from >> word.sure >> word.text;
      for (std::string more; from >> more;)
        word.text += " " + more;
      pages.back().lines.back().words.push_back(std::move(word));
    } else if (kind == "cut" && !pages.back().lines.empty()) {
      asked.push_back({pages.size() - 1, pages.back().lines.size() - 1});
    }
  }
  if (!asked.empty()) {
    const std::vector<std::string> answers = ask(other.program, cuttings, shapes.parent_path());
    if (answers.size() != asked.size())
      throw Failure("cannot understand what shnread cut out");
    for (size_t i = 0; i < asked.size(); ++i)
      hear(pages[asked[i].page].lines[asked[i].line], answers[i], other.alone);
  }
  for (size_t i = 0; i < pages.size(); ++i) {
    std::erase_if(pages[i].lines, [](const Line &line) { return line.words.empty(); });
    for (const Box &table : tables[i]) {
      size_t words = 0, numbers = 0;
      for (const Line &line : pages[i].lines)
        if ((line.box & table).area() * 2 > line.box.area())
          for (const Word &word : line.words)
            ++words, numbers += std::any_of(word.text.begin(), word.text.end(), [](char c) { return c >= '0' && c <= '9'; });
      if (numbers * 3 > words)
        pages[i].pictures.push_back(table);
    }
  }
  return pages;
}

// ---- what Tesseract says ----

// Before any page is written.
inline void check_language(const std::string &wanted) {
  const std::string known = "\n" + run({"tesseract", "--list-langs"}) + "\n";
  std::stringstream parts(wanted);
  int count = 0;
  for (std::string part; std::getline(parts, part, '+'); ++count)
    if (part.empty() || known.find("\n" + part + "\n") == std::string::npos)
      throw Failure("tesseract does not know the language " + part);
  if (!count)
    throw Failure("tesseract needs a language");
}

inline std::string plain(std::string text) {
  for (const auto &[from, to] : {std::pair{"&lt;", "<"}, {"&gt;", ">"}, {"&quot;", "\""}, {"&#39;", "'"}, {"&amp;", "&"}})
    for (size_t at = 0; (at = text.find(from, at)) != std::string::npos; ++at)
      text.replace(at, std::strlen(from), to);
  return text;
}

inline Box box_in(const std::string &tag, double scale, const cv::Size &page) {
  const size_t at = tag.find("bbox ");
  int a, b, c, d;
  if (at == std::string::npos || std::sscanf(&tag[at], "bbox %d %d %d %d", &a, &b, &c, &d) != 4)
    throw Failure("cannot understand what tesseract wrote");
  const cv::Point from(int(a * scale), int(b * scale)), to(int(std::ceil(c * scale)), int(std::ceil(d * scale)));
  return Box(from, to) & Box({}, page);
}

inline double value_in(const std::string &tag, const char *name) {
  const size_t at = tag.find(name);
  return at == std::string::npos ? 0 : std::atof(tag.c_str() + at + std::strlen(name));
}

inline void find_gaps(Line &line, bool columns) {
  const auto start = [&](const Box &box) { return columns ? box.y : box.x; };
  const auto end = [&](const Box &box) { return columns ? box.br().y : box.br().x; };
  const int thick = columns ? line.box.width : line.box.height;
  for (size_t i = 1; i < line.words.size(); ++i) {
    const std::u32string left = signs_of(line.words[i - 1].text), right = signs_of(line.words[i].text);
    const auto decides = [&](char32_t c) { return by_gap(c) || (columns && korean(c)); };
    if (decides(left.back()) && decides(right[0]))
      line.words[i].gap = start(line.words[i].box) - end(line.words[i - 1].box) > 0.3 * thick ? 1 : -1;
  }
}

inline std::vector<Line> lines_of(const std::string &hocr, double scale, const cv::Size &page, bool columns) {
  std::vector<Line> out;
  int paragraph = 0;
  for (size_t at = 0; (at = hocr.find('<', at)) != std::string::npos;) {
    const size_t end = hocr.find('>', at);
    if (end == std::string::npos)
      break;
    const std::string tag = hocr.substr(at, end - at);
    at = end;
    const auto is = [&](const char *kind) { return tag.find(std::string("class='") + kind + "'") != std::string::npos; };
    if (is("ocr_par"))
      ++paragraph;
    else if (is("ocr_line") || is("ocr_header") || is("ocr_caption") || is("ocr_textfloat"))
      out.push_back({box_in(tag, scale, page), value_in(tag, "x_size ") * scale, paragraph, false, -1, {}});
    else if (is("ocrx_word") && !out.empty()) {
      std::string text;
      for (size_t from = end + 1, to; from < hocr.size() && hocr.compare(from, 7, "</span>") != 0; from = to)
        if (hocr[from] == '<') // <strong> and <em>
          to = std::min(hocr.find('>', from), hocr.size() - 1) + 1;
        else
          to = std::min(hocr.find('<', from), hocr.size()), text += hocr.substr(from, to - from);
      if (text = plain(text); text.find_first_not_of(" \t\n") != std::string::npos)
        out.back().words.push_back({box_in(tag, scale, page), text, int(value_in(tag, "x_wconf "))});
    }
  }
  std::erase_if(out, [](const Line &line) { return line.words.empty(); });
  for (Line &line : out)
    find_gaps(line, columns);
  return out;
}

// ---- pictures ----

// Boxes of ink at least half an inch high and wide once the lines that were read well are gone.
// <strokes> gets the ink of those that hold a stroke longer than any letter, and what is close to it.
inline std::vector<Box> drawings(const cv::Mat &mask, const std::vector<Line> &lines, std::vector<Box> known, int ppi, cv::Mat *strokes = nullptr) {
  cv::Mat rest = mask > 0, small, near;
  for (const Line &line : lines)
    for (const Word &word : line.words)
      if (line.well() && word.box.height < ppi / 2)
        rest(word.box).setTo(0);
  const int step = std::max(1, ppi / 50); // 50 ppi are enough to see what belongs together
  cv::resize(rest, small, {(mask.cols + step - 1) / step, (mask.rows + step - 1) / step}, 0, 0, cv::INTER_AREA);
  near = small > 12;
  cv::Mat labels, stats, centres;
  cv::copyMakeBorder(near, near, 3, 3, 3, 3, cv::BORDER_CONSTANT); // room to grow
  cv::dilate(near, near, cv::getStructuringElement(cv::MORPH_RECT, {7, 7}));
  const int count = cv::connectedComponentsWithStats(near, labels, stats, centres, 8);
  std::vector<uint8_t> stroked(size_t(count), 0);
  if (strokes) {
    cv::Mat marks, sizes;
    const int all = cv::connectedComponentsWithStats(rest, marks, sizes, centres, 8);
    for (int i = 1; i < all; ++i)
      if (const int *s = sizes.ptr<int>(i); std::max(s[2], s[3]) > ppi / 2) {
        const int *row = marks.ptr<int>(s[1]);
        const int x = int(std::find(row + s[0], row + s[0] + s[2], i) - row);
        stroked[size_t(labels.at<int>(std::min(s[1] / step, small.rows - 1) + 3, std::min(x / step, small.cols - 1) + 3))] = 1;
      }
    stroked[0] = 0;
  }
  cv::Mat drawn = cv::Mat::zeros(near.size(), CV_8U);
  for (int i = 1; i < count; ++i) {
    const int *s = stats.ptr<int>(i);
    Box box(s[0], s[1], s[2] - 6, s[3] - 6); // without the border, and what dilate added
    if (box.width < 25 || box.height < 25)
      continue;
    box = Box(box.x * step, box.y * step, box.width * step, box.height * step) & Box({}, mask.size());
    if (cv::countNonZero(rest(box)) > 0.01 * box.area()) { // a frame, or two rules that meet, hold less
      known.push_back(box);
      if (stroked[size_t(i)])
        drawn.setTo(255, labels == i);
    }
  }
  if (strokes) {
    cv::Mat large;
    cv::resize(drawn(cv::Rect(3, 3, small.cols, small.rows)), large, {small.cols * step, small.rows * step}, 0, 0, cv::INTER_NEAREST);
    *strokes = rest & large(cv::Rect({}, mask.size()));
  }
  for (bool again = true; again;) { // boxes that meet are one picture, with the whole of each line that could not be read
    again = false;
    for (const Line &line : lines)
      for (Box &box : known)
        if (!line.well() && line.box.height < ppi / 2 && (line.box & box).area() * 4 > line.box.area() && (line.box | box) != box)
          box |= line.box, again = true;
    for (size_t i = 0; i < known.size() && !again; ++i)
      for (size_t j = i + 1; j < known.size() && !again; ++j)
        if ((known[i] & known[j]).area())
          known[i] |= known[j], known.erase(known.begin() + long(j)), again = true;
  }
  std::sort(known.begin(), known.end(), [](const Box &a, const Box &b) { return std::pair(a.y, a.x) < std::pair(b.y, b.x); });
  return known;
}

inline std::vector<Line> read_ink(const cv::Mat &mask, int ppi, const std::string &language, const fs::path &image) {
  cv::Mat gray, small;
  cv::subtract(cv::Scalar(255), mask * 255, gray);
  const double scale = std::max(1.0, double(ppi) / READ_AT);
  cv::resize(gray, small, {}, 1 / scale, 1 / scale, cv::INTER_AREA);
  if (!cv::imwrite(image, small))
    throw Failure("cannot write " + image.string());
  // Of columns that run down the page Tesseract has to be told.
  const bool columns = ("+" + language + "+").find("_vert+") != std::string::npos;
  const Done done = start({"tesseract", image, "-", "--dpi", std::to_string(int(std::lround(ppi / scale))), "-l", language, "--psm", columns ? "5" : "3", "hocr"}, {"OMP_THREAD_LIMIT=1"});
  fs::remove(image);
  if (done.code)
    throw Failure("tesseract exited " + std::to_string(done.code) + ": " + done.err.substr(0, 500));
  return lines_of(done.out, scale, mask.size(), columns);
}

// Adds the lines of <before> that <lines> has nothing for, if they were read well or fit in between.
inline void keep_lost(std::vector<Line> &lines, const std::vector<Line> &before) {
  int fresh = 0;
  for (const Line &line : lines)
    fresh = std::max(fresh, line.paragraph);
  for (const Line &old : before) {
    double found = 0;
    for (const Line &line : lines)
      for (const Word &word : line.words)
        found += (word.box & old.box).area();
    double ink = 0;
    for (const Word &word : old.words)
      ink += word.box.area();
    if (old.sure() < 50 || found * 2 > ink)
      continue;
    // It goes behind the closest line above it, and into its paragraph if there is no gap.
    long at = -1;
    for (size_t i = 0; i < lines.size(); ++i) {
      const Box &box = lines[i].box;
      const int shared = std::min(box.br().x, old.box.br().x) - std::max(box.x, old.box.x);
      if (box.y + box.height / 2 < old.box.y + old.box.height / 2 && shared * 2 > std::min(box.width, old.box.width) && (at < 0 || box.y > lines[size_t(at)].box.y))
        at = long(i);
    }
    Line line = old;
    const Line *above = at >= 0 ? &lines[size_t(at)] : nullptr;
    const bool next = above && old.box.y - above->box.br().y < old.box.height;
    line.fits = next && above->well() && old.words.size() > 1 && old.size < 1.3 * above->size && above->size < 1.3 * old.size;
    if (!line.well())
      continue;
    line.paragraph = next ? above->paragraph : ++fresh;
    lines.insert(lines.begin() + at + 1, std::move(line));
  }
}

// Paper under the words of the rarer scripts. In others a second reading without the drawings is always
// the one to take: what it no longer has is a table, and wrong digits are worse than a picture of them.
inline double rarer_words(const std::vector<Line> &lines) {
  double area = 0;
  for (const Line &line : lines)
    for (const Word &word : line.words)
      area += word.sure >= 50 && rarer(signs_of(word.text)[0]) ? word.box.area() : 0;
  return area;
}

// Takes out the lines that <other> has read and <lines> only guessed at, so that keep_lost puts in the better ones.
inline void drop_garbled(std::vector<Line> &lines, const std::vector<Line> &other) {
  std::erase_if(lines, [&](const Line &line) {
    double read = 0;
    for (const Line &better : other)
      if (better.well())
        for (const Word &word : better.words)
          read += (word.box & line.box).area();
    return line.sure() < 50 && read * 2 > line.box.area();
  });
}

// Labels belong to their picture. No sentence may get lost: lines of a paragraph of more than four
// words stay text if they were read well, such as a narrow column beside a drawing.
inline void give_labels(ReadPage &page) {
  std::map<int, size_t> read; // words of each paragraph
  for (const Line &line : page.lines)
    if (line.well())
      read[line.paragraph] += line.words.size();
  for (Line &line : page.lines)
    for (size_t i = 0; i < page.pictures.size(); ++i)
      if ((line.box & page.pictures[i]).area() * 2 > line.box.area() && !(line.well() && read[line.paragraph] > 4))
        line.picture = int(i);
}

// Reads a page. A drawing can make Tesseract lose the lines around it, so a page with
// pictures is read once more without them. <known> are pictures that the file itself tells of.
inline ReadPage read_page(const cv::Mat &mask, const std::vector<Box> &known, int ppi, const std::string &language, const fs::path &work, int index) {
  const fs::path image = work / format("read%05d.pgm", index);
  ReadPage page{mask.cols, mask.rows, read_ink(mask, ppi, language, image), {}};
  cv::Mat strokes;
  page.pictures = drawings(mask, page.lines, known, ppi, &strokes);
  if (cv::countNonZero(strokes)) {
    cv::Mat rest = mask.clone();
    rest.setTo(0, strokes);
    std::vector<Line> before = std::exchange(page.lines, read_ink(rest, ppi, language, image));
    if (rarer_words(before) > rarer_words(page.lines)) // a frame around text that it is unsure of looked like a drawing
      std::swap(before, page.lines), drop_garbled(page.lines, before);
    keep_lost(page.lines, before);
    page.pictures = drawings(mask, page.lines, known, ppi);
  }
  give_labels(page);
  return page;
}

// The same for a page that shnread has read. It loses no lines beside a drawing.
inline void find_pictures(ReadPage &page, const cv::Mat &mask, std::vector<Box> known, int ppi) {
  known.insert(known.end(), page.pictures.begin(), page.pictures.end());
  page.pictures = drawings(mask, page.lines, known, ppi);
  give_labels(page), split_talk(page);
}

// ---- the book ----

inline std::string letters_of(const std::string &text) { // small, without digits and signs
  std::string out;
  each_sign(text, [&](char32_t c, const std::string &bytes) {
    if (c > 127 ? !digit(c) : std::isalpha(int(c)))
      out += c > 127 ? bytes : std::string(1, char(std::tolower(int(c))));
  });
  return out;
}

inline bool all_digits(const std::string &text) {
  const std::u32string signs = signs_of(text);
  return std::all_of(signs.begin(), signs.end(), digit);
}

inline bool alike(const std::string &one, const std::string &other) { // but for a wrong letter in five
  const std::u32string a = signs_of(one), b = signs_of(other);
  if (std::min(a.size(), b.size()) < (a.empty() || !unspaced(a[0]) ? 4 : 2) || std::max(a.size(), b.size()) > 200) // a Chinese title can be two characters
    return false;
  return edits(a, b) * 5 <= std::max(a.size(), b.size());
}

inline void find_running(std::vector<ReadPage> &pages) {
  const auto number = [](const Line &line) { // 12, [12], - 12 -, xii. Not 1914. or ill., which end a sentence
    if (std::count_if(line.words.begin(), line.words.end(), [](const Word &word) { return std::any_of(word.text.begin(), word.text.end(), [](char c) { return c >= '0' && c <= '9'; }); }) > 1)
      return false; // 1 11 is a row of a table
    std::string text;
    for (const char c : join(line.words))
      if (!std::strchr("[]()- ", c))
        text += char(std::tolower((unsigned char)c));
    static const std::regex roman("c{0,2}(xc|xl|l?x{0,3})(ix|iv|v?i{0,3})");
    return !text.empty() && ((signs_of(text).size() <= 4 && all_digits(text)) || std::regex_match(text, roman));
  };
  // Titles come back on other pages. Chapters come back too, but with another number: CHAPTER VII is a
  // heading, and a title only where a page before it says the same. Gives the number, or nothing.
  const auto chapter = [](const std::string &text) -> std::optional<std::string> {
    static const std::regex begins("^[\\W\\d]*(chapter|chap|part|book|section|appendix|rozdzia|kapitel|chapitre|teil)\\b\\W*(\\w*)", std::regex::icase);
    std::smatch found;
    if (!std::regex_search(text, found, begins))
      return {};
    return letters_of(found[1]) + " " + found[2].str();
  };
  const auto beside = [](const Line &line, const Line &other) { return std::abs(line.box.y + line.box.height / 2 - other.box.y - other.box.height / 2) < other.box.height; };
  for (const bool top : {true, false}) {
    std::vector<Line *> ends(pages.size());
    for (size_t i = 0; i < pages.size(); ++i)
      for (Line &line : pages[i].lines)
        if (line.picture < 0 && !line.running && (!ends[i] || (top ? line.box.y < ends[i]->box.y : line.box.br().y > ends[i]->box.br().y)))
          ends[i] = &line;
    for (size_t i = 0; i < pages.size(); ++i) { // two numbers side by side and no title are a row of a table
      size_t counts = 0, titles = 0;
      for (const Line &line : pages[i].lines)
        if (ends[i] && line.picture < 0 && !line.running && beside(line, *ends[i])) {
          const std::u32string signs = signs_of(join(line.words));
          counts += std::all_of(signs.begin(), signs.end(), digit), titles += std::count_if(signs.begin(), signs.end(), letter) > 1;
        }
      if (counts > 1 && !titles)
        ends[i] = nullptr;
    }
    std::vector<std::string> said(pages.size());
    for (size_t i = 0; i < pages.size(); ++i)
      said[i] = ends[i] && ends[i]->words.size() <= 10 ? letters_of(join(ends[i]->words)) : ""; // a title is short
    for (size_t i = 0; i < pages.size(); ++i) {
      if (!ends[i])
        continue;
      const std::vector<Word> &words = ends[i]->words;
      const std::string text = join(words);
      const std::u32string signs = signs_of(text);
      bool again = number(*ends[i]) || (top && words.size() > 2 && (all_digits(words[0].text) || all_digits(words.back().text)) && !chapter(text) && std::any_of(signs.begin(), signs.end(), letter) && std::all_of(signs.begin(), signs.end(), [](char32_t c) { return capital(c) || digit(c) || !letter(c); }));
      for (size_t j = i < 4 ? 0 : i - 4; j < std::min(pages.size(), i + 5) && !again; ++j)
        again = j != i && alike(said[i], said[j]) && (!chapter(text) || (j < i && chapter(text) == chapter(join(ends[j]->words))));
      ends[i]->running = again;
    }
    // The number and the title can be two lines side by side.
    for (size_t i = 0; i < pages.size(); ++i)
      if (ends[i] && ends[i]->running)
        for (Line &line : pages[i].lines)
          if (number(line) && beside(line, *ends[i]))
            line.running = true;
  }
}

inline std::string escaped(const std::string &text) { // signs that Markdown would take for its own
  std::string out;
  for (size_t i = 0; i < text.size(); ++i) {
    if (std::strchr("\\`*_<|", text[i]) || (text[i] == ']' && i + 1 < text.size() && std::strchr("([:", text[i + 1])))
      out += '\\';
    out += text[i];
  }
  return out;
}

inline std::string start_escaped(std::string text) { // and those that count at the start of a line only
  const size_t digits = text.find_first_not_of("0123456789");
  if (!text.empty() && std::strchr("#>+-=~", text[0]))
    text.insert(0, "\\");
  else if (digits && digits != std::string::npos && std::strchr(".)", text[digits]))
    text.insert(digits, "\\");
  return text;
}

class Joiner { // of words that a line broke
public:
  explicit Joiner(const std::vector<ReadPage> &pages) {
    for (const ReadPage &page : pages)
      for (const Line &line : page.lines)
        for (size_t i = 0; i < line.words.size(); ++i)
          if (i + 1 < line.words.size() || !line.words[i].text.ends_with('-'))
            known_.insert(bare(line.words[i].text));
  }
  void add(std::string &text, const Word &word) const {
    const std::string next = escaped(word.text);
    const size_t from = text.find_last_of(' ') + 1; // 0 without one
    const std::string last = text.substr(from);
    const bool broken = last.size() > 1 && last.back() == '-' && last[last.size() - 2] != '-' && !std::isdigit((unsigned char)last[last.size() - 2]) && !next.empty() && (small(signs_of(next)[0]) || (signs_of(next)[0] > 127 && !capital(signs_of(next)[0])));
    if (!broken)
      text += space(text, word) + next;
    else if (known_.contains(bare(last + next)) && !known_.contains(bare(last.substr(0, last.size() - 1) + next)))
      text += next; // to-day keeps its hyphen if the book has it elsewhere
    else
      text.pop_back(), text += next;
  }

private:
  std::set<std::string> known_;
  static std::string bare(const std::string &word) {
    std::string out;
    for (const unsigned char c : word)
      if (std::isalpha(c) || c > 127 || c == '-')
        out += char(c > 127 ? c : std::tolower(c));
    return out;
  }
};

inline std::string picture_name(size_t page, size_t i) { return format("pictures/p%05d-%d.png", int(page + 1), int(i + 1)); }

// Whether these lines are rows of numbers, with hardly any words.
inline bool numbers(const std::vector<const Line *> &lines) {
  size_t words = 0, counts = 0, letters = 0;
  for (const Line *line : lines)
    for (const Word &word : line->words) {
      const std::u32string signs = signs_of(word.text);
      const bool has = std::any_of(signs.begin(), signs.end(), digit);
      ++words, counts += has, letters += !has && std::count_if(signs.begin(), signs.end(), letter) > 1;
    }
  return words >= 4 && counts * 2 > words && letters * 4 < words;
}

// A line that ends above the middle of the one before begins the next column, and one behind a dash does not. It stands below the first one, as rows of a slanted page may not match.
inline bool higher(const Line &before, const Line &line) { return line.box.y < before.box.y && line.box.br().y <= before.box.y + before.box.height / 2; }
inline bool new_row(const Line &before, const Line &line) { return line.box.y >= before.box.y + before.box.height / 2 || line.box.x < before.box.x || higher(before, line); }

// Rows of numbers as they stand on the page, each word at its place.
inline std::string set_out(const std::vector<const Line *> &lines) {
  int left = lines[0]->box.x;
  std::vector<double> widths;
  for (const Line *line : lines) {
    left = std::min(left, line->box.x);
    for (const Word &word : line->words)
      widths.push_back(double(word.box.width) / double(std::max<size_t>(1, signs_of(word.text).size())));
  }
  std::nth_element(widths.begin(), widths.begin() + long(widths.size() / 2), widths.end());
  const double wide = std::max(1.0, widths[widths.size() / 2]);
  std::string out, row;
  size_t at = 0; // signs in the row
  const Line *before = nullptr;
  for (const Line *line : lines) {
    if (before && new_row(*before, *line))
      out += row + (higher(*before, *line) ? "\n\n" : "\n"), row.clear(), at = 0;
    for (const Word &word : line->words) {
      const size_t place = size_t(std::clamp((word.box.x - left) / wide, 0.0, 400.0)), gap = at ? std::max<size_t>(1, place > at ? place - at : 0) : place;
      row.append(gap, ' ') += word.text, at += gap + signs_of(word.text).size();
    }
    before = line;
  }
  out += row + "\n";
  std::string fence = "```";
  while (out.find(fence) != std::string::npos)
    fence += '`';
  return fence + "\n" + out + fence;
}

// Without <drawn> there are no files of pictures, so it only says where one is.
inline std::string markdown(const std::vector<ReadPage> &pages, const std::string &title, bool drawn = true) {
  std::map<int, size_t> sizes; // of type, by the words set in it
  for (const ReadPage &page : pages)
    for (const Line &line : page.lines)
      sizes[int(std::lround(line.size))] += line.words.size();
  size_t all = 0, seen = 0;
  double body = 0;
  for (const auto &[size, count] : sizes)
    all += count;
  for (const auto &[size, count] : sizes)
    if ((seen += count) * 2 >= all && !body)
      body = size;

  const Joiner joiner(pages);
  std::string out = "# " + escaped(title) + "\n\n> Read by a machine from a packed scan. Expect mistakes, and do not trust digits: look at the page.\n";
  std::string open, waiting; // a paragraph that may go on, and pictures for behind it
  bool heading = false;
  const auto close = [&] {
    if (!open.empty())
      out += "\n" + (heading ? "## " + open : start_escaped(open)) + "\n";
    out += waiting;
    open.clear(), waiting.clear(), heading = false;
  };
  // A paragraph goes on, over a picture or the page, if no sentence ended and the next piece begins with a small letter.
  const auto goes_on = [&](const std::vector<const Line *> &next) {
    return !open.empty() && !heading && small(signs_of(next[0]->words[0].text)[0]) && !std::strchr(".!?:\"", open.back());
  };
  for (size_t i = 0; i < pages.size(); ++i) {
    const ReadPage &page = pages[i];
    const std::string mark = "<!-- page " + std::to_string(i + 1) + " -->";
    std::vector<std::vector<const Line *>> paragraphs;
    for (const Line &line : page.lines)
      if (!line.running && line.picture < 0) {
        if (paragraphs.empty() || paragraphs.back().back()->paragraph != line.paragraph)
          paragraphs.emplace_back();
        paragraphs.back().push_back(&line);
      }
    std::vector<uint8_t> tables; // which of them are rows of numbers. Such as follow each other are one, and two rows are none
    size_t kept = 0;
    for (size_t p = 0, next; p < paragraphs.size(); p = next) {
      size_t rows = 0;
      for (next = p; next < paragraphs.size() && numbers(paragraphs[next]); ++next)
        for (size_t k = 0; k < paragraphs[next].size(); ++k)
          rows += !k || new_row(*paragraphs[next][k - 1], *paragraphs[next][k]);
      const bool table = rows > 2;
      const size_t first = kept;
      for (next = std::max(next, p + 1); p < next; ++p)
        if (table && kept > first)
          paragraphs[first].insert(paragraphs[first].end(), paragraphs[p].begin(), paragraphs[p].end());
        else {
          if (kept != p)
            paragraphs[kept] = std::move(paragraphs[p]);
          ++kept, tables.push_back(table);
        }
    }
    paragraphs.resize(kept);
    // Each picture goes behind the last paragraph that is above its middle.
    std::vector<std::vector<size_t>> behind(paragraphs.size() + 1);
    for (size_t k = 0; k < page.pictures.size(); ++k) {
      const Box &box = page.pictures[k];
      size_t at = 0;
      for (size_t p = 0; p < paragraphs.size(); ++p)
        if (const Box &last = paragraphs[p].back()->box; last.y + last.height / 2 < box.y + box.height / 2 && last.x < box.br().x && box.x < last.br().x)
          at = p + 1;
      behind[at].push_back(k);
    }
    const auto show = [&](size_t at) {
      for (const size_t k : behind[at])
        waiting += drawn ? "\n![Picture on page " + std::to_string(i + 1) + "](" + picture_name(i, k) + ")\n" : "\n<!-- a table on page " + std::to_string(i + 1) + " is left out -->\n";
    };
    const bool over = !paragraphs.empty() && !tables[0] && goes_on(paragraphs[0]);
    if (!over)
      close(), out += "\n" + mark + "\n";
    show(0);
    for (size_t p = 0; p < paragraphs.size(); ++p) {
      const bool on = !tables[p] && goes_on(paragraphs[p]);
      if (!on)
        close();
      if (tables[p]) {
        out += "\n" + set_out(paragraphs[p]) + "\n", show(p + 1), close();
        continue;
      }
      double size = 0;
      size_t words = 0, letters = 0, lower = 0, caseless = 0, signs = 0;
      for (const Line *line : paragraphs[p]) {
        size += line->size / double(paragraphs[p].size()), words += line->words.size();
        each_sign(join(line->words), [&](char32_t c, const std::string &bytes) {
          const size_t weight = bytes.size(); // two Chinese signs are a title, two letters are not
          letters += c > 127 || std::isalpha(int(c)) ? weight : 0, caseless += c > 127 && !capital(c) ? weight : 0, lower += small(c), signs += c != ' ' ? weight : 0;
        });
      }
      heading = !on && paragraphs[p].size() <= 3 && words <= 15 && letters >= 4 && letters * 10 >= signs * 7 && (size > 1.35 * body || (!lower && !caseless && letters >= 6));
      bool marked = p || !over;
      for (const Line *line : paragraphs[p])
        for (const Word &word : line->words) {
          joiner.add(open, word);
          if (!marked)
            open += " " + mark, marked = true;
        }
      show(p + 1);
    }
  }
  close();
  return out;
}

// ---- for programs ----

inline std::string quoted(const std::string &text) {
  std::string out = "\"";
  for (const char c : text)
    if (c == '"' || c == '\\')
      out += '\\', out += c;
    else if ((unsigned char)c < 32)
      out += format("\\u%04x", c);
    else
      out += c;
  return out + '"';
}

inline std::string array_of(const Box &box) { return format("[%d,%d,%d,%d]", box.x, box.y, box.br().x, box.br().y); }

// A page as one line of JSON. Boxes are left, top, right, bottom in pixels of the page.
inline std::string json_line(const ReadPage &page, size_t index, int ppi) {
  std::string out = format("{\"page\":%d,\"image\":\"pages/p%05d.png\",\"width\":%d,\"height\":%d,\"ppi\":%d,\"pictures\":[", int(index + 1), int(index + 1), page.width, page.height, ppi);
  for (size_t i = 0; i < page.pictures.size(); ++i)
    out += (i ? "," : "") + ("{\"image\":\"" + picture_name(index, i)) + "\",\"box\":" + array_of(page.pictures[i]) + "}";
  out += "],\"lines\":[";
  for (size_t i = 0; i < page.lines.size(); ++i) {
    const Line &line = page.lines[i];
    out += (i ? "," : "") + ("{\"text\":" + quoted(join(line.words))) + ",\"box\":" + array_of(line.box) + ",\"paragraph\":" + std::to_string(line.paragraph);
    if (line.running)
      out += ",\"running\":true";
    if (line.picture >= 0)
      out += ",\"picture\":" + std::to_string(line.picture + 1);
    out += ",\"words\":[";
    for (size_t k = 0; k < line.words.size(); ++k)
      out += (k ? "," : "") + ("[" + quoted(line.words[k].text)) + "," + array_of(line.words[k].box) + "," + std::to_string(line.words[k].sure) + "]";
    out += "]}";
  }
  return out + "]}\n";
}
