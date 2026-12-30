// shannoff-api <directory>
//
// A reader for shannoff decode --reader (reader.h) that asks a model behind an API like that of OpenAI, which vLLM, SGLang,
// llama.cpp, Ollama and most hosts have. The pictures of the print go there. It is set by the environment:
//
//   SHANNOFF_API_URL      such as http://localhost:8000/v1
//   SHANNOFF_API_MODEL    the name of the model there
//   SHANNOFF_API_KEY      if the server wants one
//   SHANNOFF_API_PROMPT   what to say with a picture, instead of PROMPT
//   SHANNOFF_API_FIELDS   more fields of the request as JSON, instead of "temperature":0
//   SHANNOFF_API_BATCH    pictures in one request, 1 if not given
//   SHANNOFF_API_JOBS     requests at once, 8 if not given
//   SHANNOFF_API_CACHE    a directory that keeps the answers, so that nothing is asked and paid for twice
//
// curl does the talking. The key goes to it in a file that only the user can read, as a list of processes shows arguments.
#include "process.h"

#include <chrono>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>

namespace {

constexpr const char *PROMPT = "Write down the text in the picture exactly as it is printed, also old spellings and mistakes. "
                               "It is a line of a scanned book, perhaps only one word or a few signs. Answer with the text and nothing else. If there is no text, answer with nothing.";
constexpr const char *BATCH_PROMPT = " There are several pictures, each after its number. Answer with a line for each: its number, a colon, a space, and the text.";

std::string setting(const char *name, const std::string &otherwise = "") {
  const char *value = std::getenv(name);
  return value && *value ? value : otherwise;
}

int number(const char *name, int otherwise, int most) {
  const std::string text = setting(name, std::to_string(otherwise));
  char *end = nullptr;
  const long value = std::strtol(text.c_str(), &end, 10);
  if (*end || value < 1 || value > most)
    throw Failure(std::string(name) + " must be a whole number from 1 to " + std::to_string(most));
  return int(value);
}

// ---- JSON ----

std::string quoted(const std::string &text) {
  std::string out = "\"";
  for (const char c : text)
    if (c == '"' || c == '\\')
      out += '\\', out += c;
    else if (uint8_t(c) < 0x20)
      out += format("\\u%04x", c);
    else
      out += c;
  return out + '"';
}

void add_sign(std::string &out, uint32_t c) {
  if (c < 0x80)
    out += char(c);
  else if (c < 0x800)
    out += char(0xc0 | c >> 6), out += char(0x80 | (c & 0x3f));
  else if (c < 0x10000)
    out += char(0xe0 | c >> 12), out += char(0x80 | (c >> 6 & 0x3f)), out += char(0x80 | (c & 0x3f));
  else
    out += char(0xf0 | c >> 18), out += char(0x80 | (c >> 12 & 0x3f)), out += char(0x80 | (c >> 6 & 0x3f)), out += char(0x80 | (c & 0x3f));
}

// Finds one string in a JSON text: <path> is its place, such as choices, 0, message, content. Nothing if it is not there or
// no string.
class Json {
public:
  Json(const std::string &text, std::vector<std::string> path) : text_(text), path_(std::move(path)) {}

  std::optional<std::string> find() {
    value(0, true);
    skip();
    if (at_ != text_.size())
      fail();
    return found_;
  }

private:
  [[noreturn]] static void fail() { throw Failure("the answer of the server is not JSON"); }
  void skip() {
    while (at_ < text_.size() && std::strchr(" \t\r\n", text_[at_]) && text_[at_])
      ++at_;
  }
  char peek() {
    skip();
    if (at_ >= text_.size())
      fail();
    return text_[at_];
  }
  void take(char c) {
    if (peek() != c)
      fail();
    ++at_;
  }
  uint32_t four() {
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i, ++at_) {
      const char c = at_ < text_.size() ? text_[at_] : ' ';
      out = out << 4 | uint32_t(c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : (fail(), 0));
    }
    return out;
  }
  std::string string() {
    std::string out;
    take('"');
    for (;;) {
      if (at_ >= text_.size())
        fail();
      const char c = text_[at_++];
      if (c == '"')
        return out;
      if (c != '\\') {
        out += c;
        continue;
      }
      if (at_ >= text_.size())
        fail();
      switch (const char e = text_[at_++]) {
      case 'n': out += '\n'; break;
      case 't': out += '\t'; break;
      case 'r': case 'b': case 'f': out += ' '; break;
      case '"': case '\\': case '/': out += e; break;
      case 'u': {
        uint32_t sign = four();
        if (sign >= 0xd800 && sign < 0xdc00 && text_.compare(at_, 2, "\\u") == 0) {
          at_ += 2;
          const uint32_t low = four();
          sign = low >= 0xdc00 && low < 0xe000 ? 0x10000 + ((sign - 0xd800) << 10) + (low - 0xdc00) : 0xfffd;
        }
        add_sign(out, sign >= 0xd800 && sign < 0xe000 ? 0xfffd : sign);
        break;
      }
      default: fail();
      }
    }
  }
  void value(size_t depth, bool on_path) {
    if (depth > 100)
      fail();
    const char c = peek();
    const auto below = [&](const std::string &name) { return on_path && depth < path_.size() && path_[depth] == name; };
    if (c == '"') {
      std::string text = string();
      if (on_path && depth == path_.size())
        found_ = std::move(text);
    } else if (c == '{' || c == '[') {
      const char end = c == '{' ? '}' : ']';
      ++at_;
      if (peek() == end)
        return void(++at_);
      for (int i = 0;; ++i) {
        std::string name = std::to_string(i);
        if (c == '{')
          name = string(), take(':');
        value(depth + 1, below(name));
        if (peek() == end)
          return void(++at_);
        take(',');
      }
    } else {
      const size_t from = at_;
      while (at_ < text_.size() && (std::isalnum(uint8_t(text_[at_])) || std::strchr("+-.", text_[at_])) && text_[at_])
        ++at_;
      if (at_ == from)
        fail();
    }
  }

  const std::string &text_;
  std::vector<std::string> path_;
  size_t at_ = 0;
  std::optional<std::string> found_;
};

std::string base64(const std::string &data) {
  constexpr const char *SIGNS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  for (size_t i = 0; i < data.size(); i += 3) {
    uint32_t three = 0;
    for (size_t k = 0; k < 3; ++k)
      three = three << 8 | (i + k < data.size() ? uint8_t(data[i + k]) : 0);
    for (size_t k = 0; k < 4; ++k)
      out += i + k <= data.size() ? SIGNS[three >> (18 - 6 * k) & 63] : '=';
  }
  return out;
}

// ---- asking ----

class Asker {
public:
  explicit Asker(const fs::path &work) : work_(work), url_(setting("SHANNOFF_API_URL")), model_(setting("SHANNOFF_API_MODEL")), prompt_(setting("SHANNOFF_API_PROMPT", PROMPT)), fields_(setting("SHANNOFF_API_FIELDS", "\"temperature\":0")), cache_(setting("SHANNOFF_API_CACHE")) {
    if (url_.empty() || model_.empty())
      throw Failure("set SHANNOFF_API_URL, such as http://localhost:8000/v1, and SHANNOFF_API_MODEL");
    if (!url_.starts_with("http://") && !url_.starts_with("https://"))
      throw Failure("SHANNOFF_API_URL must begin with http:// or https://");
    while (url_.ends_with('/'))
      url_.pop_back();
    if (!url_.ends_with("/chat/completions"))
      url_ += "/chat/completions";
    key_ = setting("SHANNOFF_API_KEY");
    for (const std::string &text : {url_, key_})
      if (std::any_of(text.begin(), text.end(), [](char c) { return uint8_t(c) < 0x20 || c == '"' || c == '\\'; }))
        throw Failure("SHANNOFF_API_URL or SHANNOFF_API_KEY has a sign that cannot be in it");
    settings_ = "url = \"" + url_ + "\"\nsilent\nshow-error\ngloboff\nproto = \"=http,https\"\nconnect-timeout = 20\nmax-time = 600\nheader = \"Content-Type: application/json\"\nmax-filesize = " + std::to_string(MOST) + "\nwrite-out = \"\\n%{http_code}\"\n";
    if (!key_.empty())
      settings_ += "header = \"Authorization: Bearer " + key_ + "\"\n";
    if (!cache_.empty())
      fs::create_directories(cache_);
  }

  // Pictures without an answer that can be used.
  size_t failed() const { return failed_; }

  // The text in each of some pictures.
  std::vector<std::string> read(const std::vector<fs::path> &pictures, size_t job) const {
    std::vector<std::string> out(pictures.size());
    std::vector<size_t> left;
    std::vector<std::string> data;
    std::vector<fs::path> kept;
    for (size_t i = 0; i < pictures.size(); ++i) {
      data.push_back(slurp(pictures[i])), kept.push_back(cache_.empty() ? "" : fs::path(cache_) / (name_of(data[i]) + ".txt"));
      if (!cache_.empty() && fs::exists(kept[i]))
        out[i] = slurp(kept[i]);
      else
        left.push_back(i);
    }
    const auto keep = [&](size_t i) {
      if (!cache_.empty()) { // as a whole or not at all
        const fs::path part = kept[i].string() + "." + std::to_string(getpid()) + "-" + std::to_string(job);
        spill(part, out[i]), fs::rename(part, kept[i]);
      }
    };
    if (left.size() > 1) {
      std::string content;
      for (size_t k = 0; k < left.size(); ++k)
        content += "{\"type\":\"text\",\"text\":\"" + std::to_string(k + 1) + ":\"}," + picture(data[left[k]]) + ",";
      std::map<size_t, std::string> said;
      std::istringstream in(ask(prompt_ + BATCH_PROMPT, content, job).value_or(""));
      for (std::string row; std::getline(in, row);) {
        char *end = nullptr;
        const unsigned long k = std::strtoul(row.c_str(), &end, 10);
        if (end != row.c_str() && *end == ':' && k >= 1 && k <= left.size() && !said.contains(k - 1))
          said[k - 1] = end + 1;
        else if (row.find_first_not_of(" \t\r`") != std::string::npos)
          said.clear(), in.setstate(std::ios::eofbit); // not to be trusted
      }
      if (said.size() == left.size()) { // if any is missing the others may be mixed up
        for (size_t k = 0; k < left.size(); ++k)
          out[left[k]] = said[k], keep(left[k]);
        return out;
      }
    }
    for (const size_t i : left) {
      const std::optional<std::string> answer = ask(prompt_, picture(data[i]) + ",", job);
      if (!answer) { // not kept, so that the next run asks again
        ++failed_;
        continue;
      }
      std::string text = *answer;
      if (text.starts_with("```")) // a block of code around it
        text = text.find('\n') == std::string::npos ? "" : text.substr(text.find('\n') + 1), text.resize(std::min(text.size(), text.rfind("```")));
      out[i] = text, keep(i);
    }
    return out;
  }

private:
  static std::string picture(const std::string &data) { return "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64," + base64(data) + "\"}}"; }

  // Two hashes of 64 bits of the picture and of all that decides the answer.
  std::string name_of(const std::string &data) const {
    std::string out;
    for (uint64_t h : {0xcbf29ce484222325u, 0x9e3779b97f4a7c15u}) {
      for (const std::string *part : {&url_, &model_, &prompt_, &fields_, &data}) {
        for (const char c : *part)
          h = (h ^ uint8_t(c)) * 0x100000001b3u;
        h = (h ^ part->size() ^ h >> 29) * 0x100000001b3u;
      }
      out += format("%016llx", (unsigned long long)h);
    }
    return out;
  }

  // Nothing if the model gave no text or was cut off.
  std::optional<std::string> ask(const std::string &prompt, const std::string &content, size_t job) const {
    const fs::path body = work_ / (std::to_string(job) + ".json"), settings = work_ / (std::to_string(job) + ".curl");
    spill(body, "{\"model\":" + quoted(model_) + "," + fields_ + (fields_.empty() ? "" : ",") + "\"messages\":[{\"role\":\"user\",\"content\":[" + content + "{\"type\":\"text\",\"text\":" + quoted(prompt) + "}]}]}"); // the picture first: GLM-OCR reads worse the other way round
    spill(settings, settings_ + "data-binary = \"@" + body.string() + "\"\n");
    for (int wait = 1;; wait *= 2) {
      const Done done = start({"curl", "--disable", "--config", settings}, {}, MOST + 1000);
      const size_t end = done.out.rfind('\n');
      const std::string code = end == std::string::npos ? "" : done.out.substr(end + 1), said = done.out.substr(0, end);
      if (!done.code && code == "200") {
        heard_ = true;
        const auto text = Json(said, {"choices", "0", "message", "content"}).find(), end = Json(said, {"choices", "0", "finish_reason"}).find();
        if (!text && !end)
          throw Failure("the server gave no answer: " + shown(said));
        return end == "length" ? std::nullopt : text;
      }
      const std::string why = done.code ? shown(done.err) : "the server said " + code + ": " + shown(said);
      const bool later = done.code ? done.code != 3 && (heard_ || done.code == 28) : code == "408" || code == "429" || code.starts_with("5");
      if (!later || wait > 32)
        throw Failure(why);
      for (int i = 0; i < wait * 10; ++i)
        check_stopped(), std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
  }

  // For people: without the key, that some servers repeat, and without signs that steer a terminal.
  std::string shown(const std::string &text) const {
    std::string out;
    size_t from = 0;
    for (size_t at; !key_.empty() && (at = text.find(key_, from)) != std::string::npos; from = at + key_.size())
      out.append(text, from, at - from) += "***";
    return tidy(out.append(text, from)).substr(0, 300);
  }

  static constexpr size_t MOST = 10'000'000; // bytes of an answer
  mutable std::atomic<size_t> failed_{0};
  mutable std::atomic<bool> heard_{false}; // the server is there. If it never was, its address is wrong
  fs::path work_;
  std::string key_, url_, model_, prompt_, fields_, cache_, settings_;
};

void read_all(const fs::path &directory) {
  std::vector<fs::path> pictures;
  for (const auto &entry : fs::directory_iterator(directory))
    if (entry.path().extension() == ".png")
      pictures.push_back(entry.path());
  std::sort(pictures.begin(), pictures.end());
  const Workplace work;
  const Asker asker(work.path);
  const size_t batch = size_t(number("SHANNOFF_API_BATCH", 1, 100)), jobs = size_t(number("SHANNOFF_API_JOBS", 8, 256));
  std::atomic<size_t> next{0};
  std::mutex lock;
  std::exception_ptr error;
  const auto worker = [&](size_t job) {
    try {
      for (size_t from; (from = next.fetch_add(batch)) < pictures.size();) {
        const std::vector<fs::path> some(pictures.begin() + long(from), pictures.begin() + long(std::min(from + batch, pictures.size())));
        std::vector<std::string> texts = asker.read(some, job);
        const std::lock_guard guard(lock);
        for (size_t i = 0; i < some.size(); ++i) {
          for (char &c : texts[i])
            c = c == '\n' || c == '\r' ? ' ' : c;
          const size_t from = texts[i].find_first_not_of(' '), to = texts[i].find_last_not_of(' ');
          std::cout << some[i].stem().string() << '\t' << (from == std::string::npos ? "" : texts[i].substr(from, to + 1 - from)) << '\n';
        }
      }
    } catch (...) {
      const std::lock_guard guard(lock);
      if (!error)
        error = std::current_exception();
      next = pictures.size();
    }
  };
  std::vector<std::jthread> pool;
  for (size_t job = 0; job < std::min(jobs, pictures.size()); ++job)
    pool.emplace_back(worker, job);
  pool.clear();
  if (error)
    std::rethrow_exception(error);
  if (asker.failed() && asker.failed() == pictures.size())
    throw Failure("the model gave no text for any picture, or was always cut off");
  if (asker.failed())
    std::cerr << "note: the model gave no usable answer for " << asker.failed() << " pictures\n";
  if (!std::cout.flush())
    throw Failure("cannot write the answers");
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2 || argv[1][0] == '-') {
    std::cerr << "usage: SHANNOFF_API_URL=http://localhost:8000/v1 SHANNOFF_API_MODEL=name shannoff decode book.shnf book.md --reader shannoff-api\n";
    return 2;
  }
  listen_for_stop();
  try {
    read_all(argv[1]);
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "shannoff-api: " << error.what() << '\n';
    return 1;
  }
}
