// Another program as the reader: --reader PROGRAM.
//
// It is started once for a book as
//
//   PROGRAM <directory>
//
// The directory has the pictures 00001.png, 00002.png and so on, 1 bit and black on white, each with a line of print.
// shnread makes them from the shapes in the file, and the same picture is there only once. The program writes a line for
// each to its standard output, in any order:
//
//   00001<tab>the text
//
// Nothing after the tab means that there is no text. A picture without an answer is an error, as is an exit code but 0.
// The program is one that the user names, but what it says comes from a model, perhaps on another machine, and is not
// trusted: it can only ever become the text of the lines that were asked for.
#pragma once

#include "pdf.h"
#include "process.h"

#include <charconv>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>

struct Other { // reader
  std::string program; // none if empty
  bool alone = false;  // reads every line. If not, only those with a word in doubt
};

constexpr int DOUBT = 90; // of 100. A third of the lines have a word that shnread is less sure of. More lines gained nothing

struct Cutting {
  int width = 0, height = 0;
  std::string_view rows; // a bit for each pixel, 1 is ink
  std::string_view whole;
};

// Takes the first one off <data>.
inline Cutting next_cutting(std::string_view &data) {
  Cutting out;
  const char *at = data.data() + 3, *end = data.data() + data.size();
  const auto number = [&](int &value) {
    const auto [after, error] = std::from_chars(at, end, value);
    if (error != std::errc() || after == end || value < 1 || value > 1 << 20)
      throw Failure("cannot understand what shnread cut out");
    at = after + 1;
  };
  if (!data.starts_with("P4\n"))
    throw Failure("cannot understand what shnread cut out");
  number(out.width), number(out.height);
  const size_t size = size_t(out.width + 7) / 8 * size_t(out.height);
  if (size > size_t(end - at))
    throw Failure("cannot understand what shnread cut out");
  out.rows = {at, size}, out.whole = data.substr(0, size_t(at - data.data()) + size), data.remove_prefix(out.whole.size());
  return out;
}

// What the program says to each of <cuttings>, that shnread has written into one file.
inline std::vector<std::string> ask(const std::string &program, const fs::path &cuttings, const fs::path &work) {
  const std::string data = slurp(cuttings);
  std::map<std::string_view, size_t> known; // the same picture is asked once
  std::vector<Cutting> all;
  std::vector<size_t> which;
  for (std::string_view left = data; !left.empty();) {
    const Cutting cutting = next_cutting(left);
    const auto [found, fresh] = known.try_emplace(cutting.whole, all.size());
    if (fresh)
      all.push_back(cutting);
    which.push_back(found->second);
  }
  if (all.empty())
    return {};
  const fs::path directory = work / "cuttings";
  fs::create_directory(directory);
  const auto name = [](size_t i) { return format("%05zu", i + 1); };
  for (size_t i = 0; i < all.size(); ++i) {
    const Cutting &cutting = all[i];
    cv::Mat page(cutting.height, cutting.width, CV_8UC1);
    for (int y = 0; y < page.rows; ++y)
      for (int x = 0; x < page.cols; ++x)
        page.at<uint8_t>(y, x) = uint8_t(cutting.rows[size_t(y) * (size_t(page.cols + 7) / 8) + size_t(x / 8)] >> (7 - x % 8) & 1);
    write_png(page, 300, directory / (name(i) + ".png"));
  }
  std::cerr << "asking " << program << " to read " << all.size() << " pictures" << std::endl;
  const Done done = start({program, directory});
  if (done.code)
    throw Failure(program + " exited " + std::to_string(done.code) + ": " + tidy(done.err.substr(done.err.size() - std::min<size_t>(done.err.size(), 1000))));
  if (const std::string notes = tidy(done.err.substr(0, 1000)); !notes.empty())
    std::cerr << notes << std::endl;
  fs::remove_all(directory);
  std::map<std::string, size_t> names;
  for (size_t i = 0; i < all.size(); ++i)
    names[name(i)] = i;
  std::vector<std::optional<std::string>> texts(all.size());
  std::istringstream in(done.out);
  for (std::string row; std::getline(in, row);) {
    const size_t tab = row.find('\t');
    const auto found = names.find(row.substr(0, tab));
    if (tab == std::string::npos || found == names.end())
      throw Failure(program + " wrote a line that is no answer: " + tidy(row.substr(0, 100)));
    texts[found->second] = tidy(row.substr(tab + 1));
  }
  size_t left = 0, endless = 0;
  for (size_t i = 0; i < texts.size(); ++i)
    if (!texts[i])
      ++left;
    else if (texts[i]->size() > 80 + 48 * size_t(all[i].width / all[i].height)) // more than fits, so the model ran on
      texts[i]->clear(), ++endless;
  if (left)
    throw Failure(program + format(" gave no answer to %zu of %zu pictures", left, texts.size()));
  if (endless)
    std::cerr << "note: " << endless << " answers were too long to be true and are left out" << std::endl;
  const auto blank = std::count_if(texts.begin(), texts.end(), [](const auto &text) { return text->empty(); });
  if (blank)
    std::cerr << "note: " << program << " found no text in " << blank << " of " << texts.size() << " pictures" << std::endl;
  std::vector<std::string> out;
  for (const size_t i : which)
    out.push_back(*texts[i]);
  return out;
}
