// product_check <command> <arguments>: single steps of the shannoff command, for test_shannoff.py.
// Pictures come and go as PNG files, a mask has 255 for ink.
#include "../tools/common/scan.h"
#include "../tools/shannoff/document.h"
#include "../tools/shannoff/ink.h"
#include "../tools/shannoff/layered.h"
#include "../tools/shannoff/pdf.h"
#include "../tools/shannoff/text.h"
#include "../tools/jb2merge/compose.h"
#include "../tools/jb2merge/gpu_none.cpp"

#include <ctime>
#include <iostream>

int main(int argc, char **argv) {
  const std::vector<std::string> a(argv + 1, argv + argc);
  const auto ink = [&](size_t i) { return cv::Mat((cv::imread(a.at(i), cv::IMREAD_GRAYSCALE) >= 128) & 1); };
  const auto show = [&](size_t i, const cv::Mat &mask) { cv::imwrite(a.at(i), mask * 255); };
  const auto ppi = [&](size_t i) { return std::stoi(a.at(i)); };
  try {
    if (a.at(0) == "document") { // <file> <ppi or 0>
      const Document d(a.at(1), ppi(2));
      std::cout << d.count << " " << d.ppi << " " << int64_t(d.largest) << "\n";
    } else if (a[0] == "page") { // <file> <ppi or 0> <index> <out>
      std::string complaint;
      cv::imwrite(a.at(4), Document(a.at(1), ppi(2)).page(ppi(3), a.at(4) + "-look", complaint));
      std::cout << complaint;
    } else if (a[0] == "drawn") { // <file> <ppi> <out>: the first page without pdftoppm, and whether that is possible
      DrawnPage page;
      const bool fine = Archive(a.at(1)).draw(0, ppi(2), page);
      std::cout << fine << "\n";
      if (fine)
        std::ofstream(a.at(3), std::ios::binary) << "P6\n" << page.width << " " << page.height << "\n255\n" << std::string(page.at.begin(), page.at.end());
    } else if (a[0] == "mask") { // <page> <ppi> <out>
      int opened = 0;
      show(3, mask_of(gray_of(cv::imread(a.at(1))), ppi(2), opened));
      std::cout << opened << "\n";
    } else if (a[0] == "loops") { // <page> <ppi> <before> <after>
      const cv::Mat gray = gray_of(cv::imread(a.at(1)));
      cv::Mat mask = binarise(gray, ppi(2));
      show(3, mask);
      std::cout << open_loops(mask, gray, ppi(2)) << "\n";
      show(4, mask);
    } else if (a[0] == "layers") { // <file> <first> <end> <out directory>: ink and gray of its pages, and what was in doubt
      Archive archive(a.at(1));
      for (int i = ppi(2); i < std::min(ppi(3), archive.count()); ++i) {
        ArchivePage page;
        cv::Mat gray;
        Doubts d;
        const double per_inch = archive.ppi(i);
        const auto clock = [] { return double(std::clock()) / CLOCKS_PER_SEC; };
        const double start = clock();
        const bool fine = per_inch && archive.read(i, page);
        const double read = clock() - start;
        std::cout << i << " " << per_inch << " " << fine;
        if (fine) {
          const cv::Mat mask = layered_ink(page, nearest(per_inch), gray, &d);
          std::cout << " " << read << " " << clock() - start - read;
          if (a.at(4) == "-") {
            std::cout << " " << d.light << " " << d.shaded << " " << d.decided << " " << d.all << "\n";
            continue;
          }
          cv::imwrite(a.at(4) + "/ink" + std::to_string(i) + ".png", mask * 255), cv::imwrite(a[4] + "/gray" + std::to_string(i) + ".png", gray);
          cv::imwrite(a[4] + "/mask" + std::to_string(i) + ".png", cv::Mat(page.height, page.width, CV_8U, page.mask.data()));
        }
        std::cout << " " << d.light << " " << d.shaded << " " << d.decided << " " << d.all << "\n";
      }
    } else if (a[0] == "calm") { // <page> <mask> <ppi> <out>
      cv::Mat mask = ink(2);
      const bool before = crowded(mask, ppi(3), double(mask.total())), changed = calm(cv::imread(a.at(1)), mask, ppi(3));
      std::cout << before << " " << changed << " " << crowded(mask, ppi(3), double(mask.total())) << "\n";
      show(4, mask);
    } else if (a[0] == "weigh") { // <our line> <the line of another reader>
      Line line;
      line.box = Box(0, 0, 1000, 20);
      std::istringstream in(a.at(1));
      for (std::string word; in >> word;)
        line.words.push_back({Box(int(line.words.size()) * 20, 0, 18, 20), word, 80});
      hear(line, a.at(2), false);
      std::cout << join(line.words) << "\n";
      for (const Word &word : line.words)
        std::cout << word.sure << " ";
      std::cout << "\n";
    } else if (a[0] == "texture") { // <mask> <ppi>
      const cv::Mat mask = ink(1);
      std::cout << crowded(mask, ppi(2), double(mask.total())) << " " << texture(mask, {}, ppi(2)) << "\n";
    } else if (a[0] == "set") { // <mark> <letters>: the first letter chosen at 400 ppi for all of <mark>, its wrong pixels, and patches
      const auto grid = [&](size_t i) {
        const cv::Mat mask = ink(i);
        compose::Grid out(mask.cols, mask.rows);
        for (int y = 0; y < mask.rows; ++y)
          for (int x = 0; x < mask.cols; ++x)
            out(x, y) = mask.at<uint8_t>(y, x);
        return out;
      };
      compose::Composer composer(1, 5, 3, std::numeric_limits<double>::infinity(), {});
      for (size_t i = 2; i < a.size(); ++i)
        composer.add(int(i) - 2, grid(i));
      const compose::Solution s = composer.solve(grid(1));
      std::cout << composer.id(s.parts.at(0).letter) << " " << s.differing << " " << s.patches.size() << "\n";
    } else if (a[0] == "pdf") { // <mask> <ppi> <out>
      Layers page;
      page.mask = ink(1);
      std::ofstream out(a.at(3), std::ios::binary);
      Pdf pdf(out);
      pdf.page(page, ppi(2));
      std::cout << pdf.finish() << "\n";
    } else if (a[0] == "scan") { // <page> <out>: a gray page there and back
      const cv::Mat gray = cv::imread(a.at(1), cv::IMREAD_GRAYSCALE);
      scan::write(a.at(2), gray.data, gray.cols, gray.rows);
      const scan::Gray back = scan::read(a[2]);
      std::cout << (back.width == gray.cols && back.height == gray.rows && !std::memcmp(back.at.data(), gray.data, back.at.size()) ? "same" : "different") << "\n";
    } else if (a[0] == "read-scan") {
      scan::read(a.at(1));
    } else if (a[0] == "random") { // <seed> <count> <end>: normal numbers, and whole ones below <end>
      Random random(uint32_t(std::stoul(a.at(1))));
      std::vector<float> normal(std::stoul(a.at(2)));
      std::vector<int64_t> whole(normal.size());
      random.normal(normal.data(), normal.size()), random.below(std::stoull(a.at(3)), whole.data(), whole.size());
      std::cout << std::hexfloat;
      for (const float v : normal)
        std::cout << v << " ";
      for (const int64_t v : whole)
        std::cout << v << " ";
    } else {
      return 2;
    }
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << "\n";
    return 1;
  }
}
