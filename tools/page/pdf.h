// The objects of a PDF file: enough to find the pictures of a page and what it draws.
//
// Reads tables and streams of references, objects inside of streams, and Flate with its predictors. A file that is
// damaged, encrypted or uses anything else throws Unsupported, and the page goes to the renderer. Nothing is repaired:
// where readers might disagree about what a file says, this one does not guess.
#pragma once

#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace pdf {

struct Unsupported : std::runtime_error {
  using std::runtime_error::runtime_error;
};

class Value {
public:
  enum Kind { NOTHING, TRUTH, WHOLE, REAL, NAME, TEXT, LIST, DICT, STREAM, REFERENCE, COMMAND, END };
  Kind kind = NOTHING;
  double number = 0;            // also the number of the object that a reference means, and 1 for true
  int generation = 0;           // of a reference
  std::string text;             // of names, texts and commands
  std::vector<Value> list;      //
  std::map<std::string, Value> dict; // also that of a stream
  std::string_view data;        // of a stream, as it is in the file

  bool is_number() const { return kind == WHOLE || kind == REAL; }
  bool is_name(std::string_view name) const { return kind == NAME && text == name; }
  bool has_dict() const { return kind == DICT || kind == STREAM; }
};

class Lexer {
public:
  explicit Lexer(std::string_view from, size_t at = 0) : from_(from), at_(at) {}
  size_t at() const { return at_; }

  static bool blank(char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t' || c == '\f' || c == '\0'; }
  static bool divides(char c) { return c == '(' || c == ')' || c == '<' || c == '>' || c == '[' || c == ']' || c == '{' || c == '}' || c == '/' || c == '%'; }

  void skip() {
    for (; at_ < from_.size(); ++at_)
      if (from_[at_] == '%')
        while (at_ + 1 < from_.size() && from_[at_ + 1] != '\n' && from_[at_ + 1] != '\r')
          ++at_;
      else if (!blank(from_[at_]))
        return;
  }

  // The next value or command. <references>: whether "3 0 R" is one, which it is not in what a page draws.
  Value next(bool references, int depth = 0) {
    if (depth > 60)
      throw Unsupported("too deep");
    inside_ = depth ? inside_ + 1 : 0;
    if (inside_ > MOST_VALUES) // a few bytes of a packed stream can hold millions
      throw Unsupported("too long a list");
    skip();
    Value out;
    if (at_ >= from_.size()) {
      out.kind = Value::END;
      return out;
    }
    const char c = from_[at_];
    if (c == '/') {
      ++at_, out.kind = Value::NAME;
      for (; at_ < from_.size() && !blank(from_[at_]) && !divides(from_[at_]); ++at_)
        if (from_[at_] == '#' && at_ + 2 < from_.size() && hex(from_[at_ + 1]) >= 0 && hex(from_[at_ + 2]) >= 0)
          out.text += char(hex(from_[at_ + 1]) << 4 | hex(from_[at_ + 2])), at_ += 2;
        else
          out.text += from_[at_];
      return out;
    }
    if (c == '(')
      return string();
    if (c == '<' && peek(1) != '<')
      return hexadecimal();
    if (c == '[' || c == '<') {
      const bool dict = c == '<';
      at_ += dict ? 2 : 1, out.kind = dict ? Value::DICT : Value::LIST;
      for (;;) {
        Value value = next(references, depth + 1);
        if (value.kind == Value::END)
          throw Unsupported("a list without an end");
        if (value.kind == Value::COMMAND) {
          if (value.text == (dict ? ">>" : "]"))
            return out;
          throw Unsupported("a command in a list");
        }
        if (!dict) {
          out.list.push_back(std::move(value));
          continue;
        }
        if (value.kind != Value::NAME)
          throw Unsupported("a key that is no name");
        Value held = next(references, depth + 1);
        if (held.kind == Value::COMMAND || held.kind == Value::END)
          throw Unsupported("a key without a value");
        if (!out.dict.emplace(std::move(value.text), std::move(held)).second)
          throw Unsupported("a key twice");
      }
    }
    if (c == ']' || c == '>' || c == '{' || c == '}' || c == ')') {
      const size_t size = c == '>' && peek(1) == '>' ? 2 : 1;
      out.kind = Value::COMMAND, out.text = from_.substr(at_, size), at_ += size;
      return out;
    }
    const size_t start = at_;
    while (at_ < from_.size() && !blank(from_[at_]) && !divides(from_[at_]))
      ++at_;
    out.text = from_.substr(start, at_ - start);
    if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.') {
      number(out);
      if (references && out.kind == Value::WHOLE && out.number >= 0) {
        const size_t back = at_;
        int generation;
        if (digits(generation)) {
          skip();
          if (peek(0) == 'R' && (at_ + 1 >= from_.size() || blank(from_[at_ + 1]) || divides(from_[at_ + 1]))) {
            ++at_, out.kind = Value::REFERENCE, out.generation = generation;
            return out;
          }
        }
        at_ = back;
      }
      return out;
    }
    if (out.text == "true" || out.text == "false")
      out.kind = Value::TRUTH, out.number = out.text == "true";
    else if (out.text != "null")
      out.kind = Value::COMMAND;
    return out;
  }

private:
  char peek(size_t ahead) const { return at_ + ahead < from_.size() ? from_[at_ + ahead] : '\0'; }
  static int hex(char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1; }

  bool digits(int &out) {
    skip();
    const size_t start = at_;
    int64_t value = 0;
    for (; at_ < from_.size() && from_[at_] >= '0' && from_[at_] <= '9' && at_ - start < 9; ++at_)
      value = value * 10 + (from_[at_] - '0');
    out = int(value);
    return at_ > start && (at_ >= from_.size() || blank(from_[at_]));
  }

  static void number(Value &out) {
    const std::string &t = out.text;
    size_t i = t[0] == '-' || t[0] == '+', count = 0;
    double value = 0, unit = 0;
    for (; i < t.size(); ++i)
      if (t[i] == '.' && !unit)
        unit = 1;
      else if (t[i] >= '0' && t[i] <= '9')
        value = value * 10 + (t[i] - '0'), unit *= 10, ++count;
      else
        throw Unsupported("a number that is none");
    if (!count || count > (unit ? 60 : 15)) // 57.99999999999999 is common
      throw Unsupported("a number that is none");
    out.kind = unit ? Value::REAL : Value::WHOLE;
    out.number = (t[0] == '-' ? -value : value) / (unit ? unit : 1);
  }

  Value string() {
    Value out;
    out.kind = Value::TEXT;
    int open = 0;
    for (; at_ < from_.size(); ++at_) {
      const char c = from_[at_];
      if (c == '\\')
        ++at_; // what it says does not matter here
      else if (c == '(')
        ++open;
      else if (c == ')' && !--open) {
        ++at_;
        return out;
      }
    }
    throw Unsupported("a text without an end");
  }

  Value hexadecimal() {
    Value out;
    out.kind = Value::TEXT;
    const size_t end = from_.find('>', at_);
    if (end == std::string_view::npos)
      throw Unsupported("a text without an end");
    at_ = end + 1;
    return out;
  }

  static constexpr int MOST_VALUES = 1 << 20;

  std::string_view from_;
  size_t at_;
  int inside_ = 0; // values in the list or dictionary that is being read
};

class File {
public:
  explicit File(const std::string &path) {
    const int file = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    struct stat about;
    if (file < 0 || fstat(file, &about) || about.st_size <= 0) {
      if (file >= 0)
        close(file);
      throw Unsupported("cannot read the file");
    }
    size_ = size_t(about.st_size);
    void *at = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, file, 0);
    close(file);
    if (at == MAP_FAILED)
      throw Unsupported("cannot read the file");
    memory_ = at, all_ = {static_cast<const char *>(at), size_};
    try {
      open_file();
    } catch (...) {
      munmap(memory_, size_);
      throw;
    }
  }
  ~File() { munmap(memory_, size_); }
  File(const File &) = delete;
  File &operator=(const File &) = delete;

  int count() const { return int(pages_.size()); }

  struct Page { // pages share what they have from the nodes above them. Look into them with meaning()
    using Shared = std::shared_ptr<const Value>;
    Shared dict, resources, media, crop, rotate;
  };
  Value meaning(const Page::Shared &value) const {
    if (!value)
      return {};
    spend(8 * weight(*value));
    return follow(*value);
  }
  const Page &page(int index) const { return pages_.at(size_t(index)); }

  // What a value means, or what a dictionary holds under a key.
  Value follow(const Value &value) const {
    Value out = value;
    for (int steps = 0; out.kind == Value::REFERENCE; ++steps) {
      if (steps > 20)
        throw Unsupported("references in a circle");
      out = object(int(out.number), out.generation);
    }
    return out;
  }
  Value in(const Value &dict, const std::string &key) const {
    if (!dict.has_dict())
      return {};
    const auto found = dict.dict.find(key);
    return found == dict.dict.end() ? Value() : follow(found->second);
  }

  // The bytes of a stream once Flate is undone. Any other filter is Unsupported.
  std::string bytes(const Value &stream, size_t most = size_t(1) << 28) const {
    if (stream.kind != Value::STREAM)
      throw Unsupported("no stream");
    Value filter = in(stream, "Filter"), how = in(stream, "DecodeParms");
    if (in(stream, "F").kind != Value::NOTHING)
      throw Unsupported("a stream in another file");
    if (filter.kind == Value::LIST) {
      if (filter.list.size() > 1)
        throw Unsupported("two filters");
      filter = filter.list.empty() ? Value() : follow(filter.list[0]);
      if (how.kind == Value::LIST)
        how = how.list.empty() ? Value() : follow(how.list[0]);
    }
    if (filter.kind == Value::NOTHING)
      return std::string(stream.data.substr(0, most));
    if (!filter.is_name("FlateDecode"))
      throw Unsupported("a filter that is not known here");
    std::string out = inflated(stream.data, most);
    spend(out.size() / 8);
    return predicted(std::move(out), how);
  }

private:
  struct Place {
    int kind = 0; // 0 free, 1 in the file, 2 in a stream
    size_t at = 0; // or the number of the stream
    int second = 0; // generation, or place in the stream
  };

  void open_file() {
    const size_t mark = all_.rfind("startxref");
    if (all_.substr(0, 1024).find("%PDF-") != 0 || mark == std::string_view::npos || size_ - mark > 2048)
      throw Unsupported("no table of references");
    const Value start = Lexer(all_, mark + 9).next(false);
    std::set<size_t> seen;
    std::vector<size_t> next{offset(start)};
    Value trailer;
    while (!next.empty()) {
      const size_t at = next.back();
      next.pop_back();
      if (!seen.insert(at).second)
        continue;
      if (seen.size() > 1000)
        throw Unsupported("too many tables of references");
      Lexer lexer(all_, at);
      Value dict = table(lexer);
      if (dict.dict.contains("Encrypt"))
        throw Unsupported("encrypted");
      if (dict.dict.contains("Prev"))
        next.push_back(offset(dict.dict["Prev"]));
      if (dict.dict.contains("XRefStm")) // comes before the older ones
        next.push_back(offset(dict.dict["XRefStm"]));
      if (trailer.kind == Value::NOTHING)
        trailer = std::move(dict);
    }
    const Value root = in(trailer, "Root");
    std::set<int> visited;
    if (!root.has_dict() || !root.dict.contains("Pages"))
      throw Unsupported("no pages");
    walk(root.dict.at("Pages"), {}, visited, 0);
  }

  size_t offset(const Value &value) const {
    if (value.kind != Value::WHOLE || value.number < 0 || value.number >= double(size_))
      throw Unsupported("a place outside of the file");
    return size_t(value.number);
  }

  static constexpr int MOST_OBJECTS = 1 << 23;

  void place(int number, const Place &p) {
    if (number < 0 || number >= MOST_OBJECTS)
      throw Unsupported("too many objects");
    if (size_t(number) >= places_.size())
      places_.resize(size_t(number) + 1), known_.resize(size_t(number) + 1);
    if (!known_[size_t(number)]) // the newest table says it first
      known_[size_t(number)] = true, places_[size_t(number)] = p;
  }

  // Thousands of pages can name the same long object, and it is read again each time. A book needs some kB for a page.
  void spend(size_t bytes) const {
    if ((spent_ += bytes) > size_t(1) << 26)
      throw Unsupported("too much to read");
  }
  struct Reading { // counts what a lexer went over, also if it fails
    const File &file;
    const Lexer &lexer;
    const size_t from = lexer.at();
    ~Reading() { file.spent_ += lexer.at() - from; }
  };

  Value table(Lexer &lexer) {
    spend(0);
    const Reading reading{*this, lexer};
    Value first = lexer.next(false);
    if (first.kind == Value::COMMAND && first.text == "xref") {
      for (;;) {
        const Value from = lexer.next(false);
        if (from.kind == Value::COMMAND && from.text == "trailer")
          break;
        const Value count = lexer.next(false);
        if (from.kind != Value::WHOLE || count.kind != Value::WHOLE || from.number < 0 || count.number < 0 || from.number + count.number > MOST_OBJECTS)
          throw Unsupported("a damaged table of references");
        for (int i = 0; i < int(count.number); ++i) {
          const Value at = lexer.next(false), generation = lexer.next(false), kind = lexer.next(false);
          if (at.kind != Value::WHOLE || generation.kind != Value::WHOLE || kind.kind != Value::COMMAND || (kind.text != "n" && kind.text != "f"))
            throw Unsupported("a damaged table of references");
          if (kind.text == "n")
            place(int(from.number) + i, {1, offset(at), int(generation.number)});
          else
            place(int(from.number) + i, {});
        }
      }
      Value dict = lexer.next(true);
      if (dict.kind != Value::DICT)
        throw Unsupported("no trailer");
      return dict;
    }
    Value stream = body(lexer, first);
    if (stream.kind != Value::STREAM)
      throw Unsupported("no table of references");
    const auto plain = [&](const char *key) -> const Value * { // the table itself is not there yet, so no references
      const auto found = stream.dict.find(key);
      return found == stream.dict.end() ? nullptr : &found->second;
    };
    const Value *widths = plain("W"), *size = plain("Size"), *index = plain("Index");
    if (!widths || widths->kind != Value::LIST || widths->list.size() != 3 || !size || size->kind != Value::WHOLE)
      throw Unsupported("a damaged table of references");
    int w[3];
    for (int i = 0; i < 3; ++i) {
      const Value &v = widths->list[size_t(i)];
      if (v.kind != Value::WHOLE || v.number < 0 || v.number > 8)
        throw Unsupported("a damaged table of references");
      w[i] = int(v.number);
    }
    const std::string rows = bytes(stream);
    std::vector<double> parts{0, size->number};
    if (index) {
      parts.clear();
      if (index->kind != Value::LIST || index->list.size() % 2)
        throw Unsupported("a damaged table of references");
      for (const Value &v : index->list)
        parts.push_back(v.kind == Value::WHOLE ? v.number : -1);
    }
    size_t at = 0;
    const size_t each = size_t(w[0] + w[1] + w[2]);
    for (size_t k = 0; k < parts.size(); k += 2) {
      if (parts[k] < 0 || parts[k + 1] < 0 || parts[k] + parts[k + 1] > MOST_OBJECTS || !each || double(rows.size() - at) < parts[k + 1] * double(each))
        throw Unsupported("a damaged table of references");
      for (int i = 0; i < int(parts[k + 1]); ++i) {
        uint64_t field[3] = {1, 0, 0};
        for (int f = 0; f < 3; ++f) {
          if (w[f])
            field[f] = 0;
          for (int b = 0; b < w[f]; ++b)
            field[f] = field[f] << 8 | uint8_t(rows[at++]);
        }
        if (field[0] == 1 && field[1] >= size_)
          throw Unsupported("a place outside of the file");
        place(int(parts[k]) + i, field[0] == 1 || field[0] == 2 ? Place{int(field[0]), size_t(field[1]), int(std::min<uint64_t>(field[2], 1 << 30))} : Place{});
      }
    }
    stream.data = {};
    return stream;
  }

  // "12 0 obj" was begun with <first>: the rest of it and what it holds.
  Value body(Lexer &lexer, const Value &first, int number = -1, int wanted = -1) const {
    const Value generation = lexer.next(false), word = lexer.next(false);
    if (first.kind != Value::WHOLE || generation.kind != Value::WHOLE || word.kind != Value::COMMAND || word.text != "obj" || (number >= 0 && (first.number != number || generation.number != wanted)))
      throw Unsupported("no object where one should be");
    Value out = lexer.next(true);
    if (out.kind != Value::DICT) {
      if (out.kind == Value::COMMAND || out.kind == Value::END)
        throw Unsupported("an object without a value");
      return out;
    }
    const Value after = lexer.next(false);
    if (after.kind != Value::COMMAND || after.text != "stream")
      return out;
    size_t at = lexer.at();
    at += all_.substr(at, 2) == "\r\n" ? 2 : all_.substr(at, 1) == "\n" ? 1 : 0;
    const auto length = out.dict.find("Length");
    if (length == out.dict.end())
      throw Unsupported("a stream without its length");
    const Value size = follow(length->second);
    if (size.kind != Value::WHOLE || size.number < 0 || size.number > double(size_ - at))
      throw Unsupported("a stream that is longer than the file");
    const size_t end = at + size_t(size.number);
    Lexer rest(all_, end);
    if (const Value last = rest.next(false); last.kind != Value::COMMAND || last.text != "endstream")
      throw Unsupported("a stream of another length");
    out.kind = Value::STREAM, out.data = all_.substr(at, end - at);
    return out;
  }

  Value object(int number, int generation) const {
    spend(16);
    if (number < 0 || size_t(number) >= places_.size())
      return {};
    const Place &place = places_[size_t(number)];
    if (!place.kind)
      return {};
    if (place.kind == 1) {
      struct Deeper {
        int &depth;
        explicit Deeper(int &d) : depth(++d) {}
        ~Deeper() { --depth; }
      } const deeper(depth_);
      if (depth_ > 50)
        throw Unsupported("references in a circle");
      Lexer lexer(all_, place.at);
      const Reading reading{*this, lexer};
      const Value first = lexer.next(false);
      return body(lexer, first, number, generation);
    }
    if (generation)
      return {};
    auto found = streams_.find(int(place.at));
    if (found == streams_.end()) {
      if (place.at >= places_.size() || places_[place.at].kind != 1)
        throw Unsupported("objects in a stream that is not there");
      const Value stream = object(int(place.at), places_[place.at].second);
      const Value count = in(stream, "N"), first = in(stream, "First");
      Inside inside;
      inside.data = bytes(stream);
      if (count.kind != Value::WHOLE || first.kind != Value::WHOLE || count.number < 0 || count.number > 1e6 || first.number < 0 || first.number > double(inside.data.size()))
        throw Unsupported("a damaged stream of objects");
      Lexer lexer(inside.data);
      for (int i = 0; i < int(count.number); ++i) {
        const Value who = lexer.next(false), at = lexer.next(false);
        if (who.kind != Value::WHOLE || at.kind != Value::WHOLE || at.number < 0 || first.number + at.number > double(inside.data.size()))
          throw Unsupported("a damaged stream of objects");
        inside.at.emplace_back(int(who.number), size_t(first.number + at.number));
      }
      in_streams_ += inside.data.size();
      if (streams_.size() > 64 || in_streams_ > size_t(1) << 28) // a file has thousands of them
        streams_.clear(), in_streams_ = inside.data.size();
      found = streams_.emplace(int(place.at), std::move(inside)).first;
    }
    const Inside &inside = found->second;
    if (size_t(place.second) >= inside.at.size() || inside.at[size_t(place.second)].first != number)
      throw Unsupported("an object is not where it should be");
    Lexer lexer(inside.data, inside.at[size_t(place.second)].second);
    const Reading reading{*this, lexer};
    return lexer.next(true);
  }

  void walk(const Value &reference, Page from, std::set<int> &visited, int depth) {
    if (depth > 50 || pages_.size() > 200000 || (reference.kind == Value::REFERENCE && !visited.insert(int(reference.number)).second))
      throw Unsupported("a damaged tree of pages");
    const Value node = follow(reference);
    if (!node.has_dict())
      throw Unsupported("a page that is none");
    for (const auto &[key, to] : {std::pair{"Resources", &from.resources}, {"MediaBox", &from.media}, {"CropBox", &from.crop}, {"Rotate", &from.rotate}})
      if (in(node, key).kind != Value::NOTHING)
        *to = keep(node.dict.at(key)); // often only a reference
    if (const Value kids = in(node, "Kids"); kids.kind == Value::LIST) {
      for (const Value &kid : kids.list)
        walk(kid, from, visited, depth + 1);
      return;
    }
    if (!in(node, "Type").is_name("Page"))
      throw Unsupported("a page that is none");
    from.dict = keep(node);
    pages_.push_back(std::move(from));
  }

  // Thousands of objects can be the same few bytes of the file, so what stays in memory is counted.
  Page::Shared keep(const Value &value) {
    if ((kept_ += weight(value)) > size_t(1) << 21)
      throw Unsupported("too much to remember");
    return std::make_shared<const Value>(value);
  }
  static size_t weight(const Value &value) {
    size_t out = 1 + value.text.size() / 64;
    for (const Value &part : value.list)
      out += weight(part);
    for (const auto &[key, part] : value.dict)
      out += weight(part) + key.size() / 64;
    return out;
  }

  static std::string inflated(std::string_view from, size_t most) {
    z_stream z{};
    if (inflateInit(&z) != Z_OK)
      throw std::bad_alloc();
    const std::unique_ptr<z_stream, int (*)(z_stream *)> end(&z, inflateEnd);
    std::string out;
    z.next_in = reinterpret_cast<Bytef *>(const_cast<char *>(from.data()));
    z.avail_in = uInt(std::min<size_t>(from.size(), UINT32_MAX));
    for (int state = Z_OK; state != Z_STREAM_END;) {
      const size_t had = out.size();
      if (had >= most)
        throw Unsupported("too long a stream");
      out.resize(std::max<size_t>(had * 2, 1 << 14));
      z.next_out = reinterpret_cast<Bytef *>(&out[had]), z.avail_out = uInt(out.size() - had);
      state = inflate(&z, Z_NO_FLUSH);
      const size_t now = out.size() - z.avail_out;
      out.resize(now);
      if ((state != Z_OK && state != Z_STREAM_END) || (state == Z_OK && now == had))
        throw Unsupported("a damaged stream");
    }
    return out;
  }

  std::string predicted(std::string data, const Value &how) const {
    const auto number = [&](const char *key, int usual) {
      const Value v = in(how, key);
      if (v.kind == Value::NOTHING)
        return usual;
      if (v.kind != Value::WHOLE || v.number < 1 || v.number > 1 << 20)
        throw Unsupported("a filter that is not known here");
      return int(v.number);
    };
    const int kind = number("Predictor", 1);
    if (kind == 1)
      return data;
    if (kind < 10)
      throw Unsupported("a filter that is not known here");
    const size_t unit = std::max<size_t>(1, size_t(number("Colors", 1)) * size_t(number("BitsPerComponent", 8)) / 8), row = (size_t(number("Columns", 1)) * size_t(number("Colors", 1)) * size_t(number("BitsPerComponent", 8)) + 7) / 8;
    if (data.size() % (row + 1))
      throw Unsupported("a damaged stream");
    std::string out(data.size() / (row + 1) * row, '\0');
    const std::string none(row, '\0');
    for (size_t y = 0; y * (row + 1) < data.size(); ++y) {
      const uint8_t *from = reinterpret_cast<const uint8_t *>(&data[y * (row + 1)]), *up = reinterpret_cast<const uint8_t *>(y ? &out[(y - 1) * row] : none.data());
      uint8_t *to = reinterpret_cast<uint8_t *>(&out[y * row]);
      const int filter = *from++;
      if (filter > 4)
        throw Unsupported("a damaged stream");
      for (size_t x = 0; x < row; ++x) {
        const int a = x >= unit ? to[x - unit] : 0, b = up[x], c = x >= unit ? up[x - unit] : 0;
        const int pa = std::abs(b - c), pb = std::abs(a - c), pc = std::abs(a + b - 2 * c);
        const int guess = filter == 0 ? 0 : filter == 1 ? a : filter == 2 ? b : filter == 3 ? (a + b) / 2 : pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
        to[x] = uint8_t(from[x] + guess);
      }
    }
    return out;
  }

  struct Inside { // a stream of objects
    std::string data;
    std::vector<std::pair<int, size_t>> at;
  };

  std::string_view all_;
  void *memory_ = nullptr;
  size_t size_ = 0;
  std::vector<Place> places_;
  std::vector<bool> known_;
  std::vector<Page> pages_;
  size_t kept_ = 0;
  mutable std::map<int, Inside> streams_;
  mutable size_t in_streams_ = 0;
  mutable int depth_ = 0;
  mutable size_t spent_ = 0;
};

} // namespace pdf
