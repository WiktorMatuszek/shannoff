// Pages in from PDF, DjVu and pictures.
#pragma once

#include "archive.h"
#include "image.h"
#include "pictures.h"
#include "process.h"

#include <dlfcn.h>
#include <map>
#include <regex>
#include <set>
#include <sstream>

constexpr int LOWEST = 300, HIGHEST = 600; // ppi
constexpr int SAMPLED = 15;                // pages that are asked for their resolution
constexpr int DRAWN = 400;                 // ppi for pages that hold no scan
constexpr int LONGEST = 20000;             // px, a page of 33 inches at 600 ppi
constexpr double MEMORY = 8e9;             // bytes, for all pages in work
constexpr double PER_PIXEL = 85;           // bytes that fitting a colour page takes, measured on letter pages at 600 ppi
constexpr double MOST = double(int(MEMORY / PER_PIXEL)); // px of a page, so that one alone fits into memory

// Pages in work at once within that memory, but at least one.
inline int at_once(int jobs, double pixels) { return std::max(1, int(std::min(double(jobs), std::floor(MEMORY / (PER_PIXEL * pixels))))); }

inline std::vector<std::string> lines_of(const std::string &text) {
  std::vector<std::string> out;
  std::istringstream in(text);
  for (std::string line; std::getline(in, line);)
    out.push_back(line);
  return out;
}

class Document {
public:
  int count = 0, ppi = 0;
  double largest = 0; // px of a page

  // <direct>: pages of the Internet Archive give their ink from their own masks, see archive.h.
  Document(const fs::path &path, int wanted, bool direct = false) : path_(path.string().starts_with('-') ? "./" + path.string() : path.string()), direct_(direct) {
    if (std::ifstream in(path_, std::ios::binary); !in)
      throw Failure("cannot read " + path_);
    if (Pictures::known(path_)) {
      scanned(wanted);
      return;
    }
    std::ifstream in(path_, std::ios::binary);
    std::string head(1024, '\0');
    in.read(head.data(), std::streamsize(head.size()));
    head.resize(size_t(in.gcount()));
    pdf_ = head.find("%PDF-") != std::string::npos;
    std::vector<int> found; // ppi
    std::vector<std::array<double, 3>> sizes; // width, height, how many of those to the inch
    if (pdf_) {
      for (const std::string &line : lines_of(run({"pdfinfo", path_})))
        if (std::smatch m; std::regex_search(line, m, std::regex(R"(^Pages:\s+(\d+))")))
          count = std::stoi(m[1]);
      if (direct_)
        layered_.resize(size_t(count));
      {
        const Borrowed archive(*this);
        for (int i = 0; i < int(layered_.size()) && i < archive->count(); ++i)
          if ((layered_[i] = archive->ppi(i)))
            found.push_back(nearest(layered_[i]));
      }
      if (wanted)
        found.clear();
      else if (2 * int(found.size()) <= count)
        found = scans();
      faster_ = faster();
    } else if (head.compare(0, 8, "AT&TFORM") == 0) {
      count = std::atoi(run({"djvused", "-e", "n", path_}).c_str());
      const std::regex info(R"(INFO .*?(\d+)x(\d+), .*?(\d+) dpi)");
      for (int first = 1; first <= count; first += 1000) { // there is a limit to the length of an argument
        std::string script;
        for (int i = first; i <= count && i < first + 1000; ++i)
          script += (i > first ? "; select " : "select ") + std::to_string(i) + "; dump";
        for (const std::string &line : lines_of(run({"djvused", "-e", script, path_})))
          if (std::smatch m; std::regex_search(line, m, info)) {
            sizes.push_back({std::stod(m[1]), std::stod(m[2]), std::stod(m[3])});
            found.push_back(std::stoi(m[3]));
          }
      }
    } else {
      throw Failure(path_ + " is neither PDF nor DjVu, nor a picture, nor an archive of pictures");
    }
    if (!count)
      throw Failure(path_ + " has no pages");
    ppi = wanted ? wanted : found.empty() ? DRAWN : std::clamp(nearest(median(found)), LOWEST, HIGHEST);
    if (pdf_) {
      const std::regex size(R"(^Page +\d+ size: +([\d.]+) x ([\d.]+) pts)");
      for (const std::string &line : lines_of(run({"pdfinfo", "-f", "1", "-l", std::to_string(count), path_})))
        if (std::smatch m; std::regex_search(line, m, size))
          sizes.push_back({std::stod(m[1]), std::stod(m[2]), 72});
    }
    int index = 0;
    for (const auto &[w, h, d] : sizes)
      if (d) {
        largest = std::max(largest, std::nearbyint(w * ppi / d * (h * ppi / d)));
        check(index++, std::nearbyint(w * ppi / d), std::nearbyint(h * ppi / d));
      }
    {
      const Borrowed archive(*this);
      for (int i = 0; i < int(layered_.size()); ++i) // the size above may be that of a part of the page
        if (in_layers(i)) {
          const auto [width, height] = archive->size(i);
          check(i, width, height), largest = std::max(largest, double(width) * height);
        }
    }
    if (!largest)
      largest = MOST;
  }

  // One page as BGR. <target> is a file name without suffix for the renderer.
  cv::Mat page(int index, const fs::path &target, std::string &complaint) const {
    complaint.clear();
    if (pictures_)
      return picture(index, complaint);
    if (pdf_) {
      const Borrowed archive(*this);
      DrawnPage drawn;
      if (archive->count() == count && archive->draw(index, ppi, drawn)) { // else pdftoppm draws it, with the same pixels but later
        check(index, drawn.width, drawn.height);
        cv::Mat image;
        cv::cvtColor(cv::Mat(drawn.height, drawn.width, CV_8UC3, drawn.at.data()), image, cv::COLOR_RGB2BGR);
        return image;
      }
    }
    const std::string out = target.string() + ".ppm", number = std::to_string(index + 1);
    const Done done = pdf_ ? start({"pdftoppm", "-cropbox", "-r", std::to_string(ppi), "-f", number, "-l", number, "-singlefile", path_, target.string()}, faster_)
                           : start({"ddjvu", "-format=ppm", "-page=" + number, "-scale=" + std::to_string(ppi), path_, out});
    const cv::Mat image = cv::imread(out, cv::IMREAD_COLOR);
    std::error_code ignored;
    fs::remove(out, ignored);
    // Warnings are common in sound files, also about blank pages.
    for (const std::string &line : lines_of(done.err))
      if (line.find_first_not_of(" \t\r") != std::string::npos && line.find("Warning") == std::string::npos)
        complaint += (complaint.empty() ? "" : "\n") + line;
    complaint.erase(0, complaint.size() - std::min<size_t>(complaint.size(), 300));
    // A picture that cannot be decoded gives a white page, a message and success.
    if (done.code || image.empty() || (!complaint.empty() && plain(image)))
      throw Failure("cannot render page " + number + " of " + path_ + ": " + complaint);
    check(index, image.cols, image.rows);
    return image;
  }

  // The layers of a page, if it has them at the resolution of the document.
  bool layers(int index, ArchivePage &out) const {
    if (!in_layers(index))
      return false;
    const Borrowed archive(*this);
    return archive->read(index, out);
  }

  bool guessed() const { return guessed_; } // whether the resolution is
  std::vector<std::string> skipped() const { return pictures_ ? pictures_->skipped : std::vector<std::string>(); } // files that are no pictures

private:
  std::optional<Pictures> pictures_;
  bool guessed_ = false;

  // Pictures have the resolution that most of them state. With <wanted> they all have that one.
  void scanned(int wanted) {
    pictures_.emplace(path_);
    std::vector<Picture> &pages = pictures_->pages;
    count = int(pages.size());
    std::vector<int> found;
    for (Picture &p : pages) {
      if (wanted)
        p.across = p.down = wanted;
      if (p.across)
        found.push_back(nearest(std::max(p.across, p.down))); // a fax has fewer rows than columns
    }
    if (found.empty()) {
      guessed_ = true;
      for (const Picture &p : pages)
        found.push_back(std::max(50, 50 * nearest((p.width ? std::max(p.width, p.height) : SEEMS * DRAWN) / SEEMS / 50)));
    }
    const int usual = nearest(median(found));
    ppi = wanted ? wanted : std::clamp(usual, LOWEST, HIGHEST);
    for (size_t i = 0; i < pages.size(); ++i) {
      Picture &p = pages[i];
      if (!p.across)
        p.across = p.down = usual;
      const double width = std::nearbyint(p.width * ppi / p.across), height = std::nearbyint(p.height * ppi / p.down);
      check(int(i), std::max(width, p.width), std::max(height, p.height));
      largest = std::max(largest, p.width ? std::max(width * height, p.width * p.height) : MOST);
    }
  }

  cv::Mat picture(int index, std::string &complaint) const {
    const Picture &p = pictures_->pages[size_t(index)];
    cv::Mat image = Pictures::read(p, complaint);
    const cv::Size size(std::max(1, nearest(image.cols * ppi / p.across)), std::max(1, nearest(image.rows * ppi / p.down)));
    check(index, size.width, size.height);
    if (std::abs(ppi / p.across - 1) > 0.01 || std::abs(ppi / p.down - 1) > 0.01) {
      cv::Mat other;
      cv::resize(image, other, size, 0, 0, size.width < image.cols ? cv::INTER_AREA : cv::INTER_CUBIC);
      return other;
    }
    return image;
  }

  bool in_layers(int index) const { return size_t(index) < layered_.size() && std::abs(layered_[index] / ppi - 1) <= 0.01; }

  // A reader of the file that no other thread has.
  class Borrowed {
  public:
    explicit Borrowed(const Document &of) : of_(of) {
      {
        const std::lock_guard<std::mutex> hold(of_.lock_);
        if (!of_.readers_.empty())
          one_ = std::move(of_.readers_.back()), of_.readers_.pop_back();
      }
      if (!one_ && of_.pdf_)
        one_ = std::make_unique<Archive>(of_.path_);
    }
    ~Borrowed() {
      const std::lock_guard<std::mutex> hold(of_.lock_);
      if (one_)
        of_.readers_.push_back(std::move(one_));
    }
    Archive *operator->() const { return one_.get(); }

  private:
    const Document &of_;
    std::unique_ptr<Archive> one_;
  };

  std::string path_;
  bool direct_ = false;
  std::vector<double> layered_; // resolution of the pages that come in layers, 0 for others
  mutable std::mutex lock_;
  mutable std::vector<std::unique_ptr<Archive>> readers_;
  bool pdf_ = false;
  std::vector<std::string> faster_; // environment

  // Environment in which pdftoppm draws the same pages faster, see tools/page/fastpage.cpp.
  //
  // That library replaces functions inside Poppler, so it carries the version of Poppler it
  // was built for in its name. With any other version, or without it, pdftoppm runs as it is.
  static std::vector<std::string> faster() {
    const std::string text = start({"pdftoppm", "-v"}).err;
    std::smatch m;
    if (!std::regex_search(text, m, std::regex(R"(version (\S+))")))
      return {};
    const std::string library = "libshannoff_page-" + m[1].str() + ".so";
    void *handle = dlopen(library.c_str(), RTLD_LAZY | RTLD_LOCAL);
    if (!handle)
      return {};
    return {"LD_PRELOAD=" + library};
  }

  static double median(std::vector<int> values) {
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    return n % 2 ? values[n / 2] : (double(values[n / 2 - 1]) + values[n / 2]) / 2;
  }

  static bool plain(const cv::Mat &image) {
    const cv::Vec3b first = image.at<cv::Vec3b>(0, 0);
    for (int y = 0; y < image.rows; ++y)
      for (int x = 0; x < image.cols; ++x)
        if (image.at<cv::Vec3b>(y, x) != first)
          return false;
    return true;
  }

  static void check(int index, double width, double height) {
    if (std::max(width, height) <= LONGEST && width * height <= MOST)
      return;
    char text[256];
    std::snprintf(text, sizeof text, "page %d is %.0f x %.0f pixels, the limits are %d a side and %.0f million in all. Try a lower --ppi", index + 1, width, height, LONGEST, MOST / 1e6);
    throw Failure(text);
  }

  // Resolution of the largest image on some pages. Layered pages have a coarse and a fine one.
  //
  // pdfimages takes up to a second for a page of another kind, so it does not see all pages of a long book,
  // and none after more than half of them agree: that is the median, whatever the rest say.
  std::vector<int> scans() const {
    std::set<int> sample;
    for (int i = 0; i < SAMPLED; ++i)
      sample.insert(1 + i * (count - 1) / (SAMPLED - 1));
    std::vector<int> best;
    std::map<int, size_t> votes;
    const Borrowed archive(*this);
    for (const int page : sample) {
      if (std::any_of(votes.begin(), votes.end(), [&](const auto &v) { return 2 * v.second > sample.size(); }))
        break;
      if (const int known = archive->count() == count ? archive->listed_ppi(page - 1) : 0) {
        best.push_back(known), ++votes[known];
        continue;
      }
      const std::string number = std::to_string(page);
      const std::vector<std::string> rows = lines_of(run({"pdfimages", "-list", "-f", number, "-l", number, path_}));
      std::pair<int64_t, int> most{-1, 0};
      for (size_t i = 2; i < rows.size(); ++i) {
        std::istringstream in(rows[i]);
        const std::vector<std::string> words{std::istream_iterator<std::string>(in), {}};
        if (words.size() >= 14 && words[12].find_first_not_of("0123456789") == std::string::npos)
          most = std::max(most, {std::stoll(words[3]) * std::stoll(words[4]), std::stoi(words[12])});
      }
      if (most.first >= 0)
        best.push_back(most.second), ++votes[most.second];
    }
    return best;
  }
};
