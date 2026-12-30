#include "document.h"
#include "ink.h"
#include "layered.h"
#include "pdf.h"
#include "press.h"
#include "process.h"
#include "scan.h"
#include "text.h"

#include <opencv2/core/utils/logger.hpp>
#include <zlib.h>

#include <iostream>
#include <malloc.h>
#include <optional>

namespace {

constexpr const char *VERSION = "0.1.0"; // the tag of the release, with a v before it

constexpr const char *HELP = R"(usage: shannoff encode [--colour | --direct] [--ppi PPI] [--jobs JOBS] [--force] source target
       shannoff decode [--png | --markdown [--lang LANG]] [--reader PROGRAM [--alone]] [--no-grain] [--jobs JOBS] [--force] source target

Pack scanned books into .shnf and back. The source is a PDF or DjVu file, a picture (JPEG 2000, TIFF,
PNG, JPEG, WebP, BMP, PNM), a directory of pictures, or an archive of them (ZIP, CBZ, CBR, 7Z, TAR).

    shannoff encode book.pdf book.shnf            ink only, 1 bit per pixel
    shannoff encode book.djvu book.shnf --colour  with paper, ink colour and photographs
    shannoff encode book_jp2.zip book.shnf        the scans of the Internet Archive, better than its PDF
    shannoff decode book.shnf book.pdf
    shannoff decode book.shnf pages --png         a new directory with one picture per page
    shannoff decode book.shnf book.md             only the text, the quickest
    shannoff decode book.shnf book --markdown     a new directory with text, pictures and pages

The 1-bit mode does not guarantee digits in very small print. A 3 whose gap the scan
hardly shows can come out as an 8. Keep the original scan where every digit counts.
Text layers, links and bookmarks are not kept. The text of book.md and --markdown is read anew from the shapes
of the letters, which makes mistakes: do not trust its digits. It knows Latin and Cyrillic letters. For others name a language.
Pages wait in the directory for temporary files, up to 60 MB each in colour at 600 ppi. TMPDIR names another one.

  --colour     keep paper, ink colour and photographs
  --direct     take the ink of Internet Archive PDFs from their own masks, ink only. Quicker, not the same file
  --ppi PPI    render at this resolution instead of that of the scans. For pictures: the one they have
  --jobs JOBS  pages prepared at once, 1 to 1.5 GB of memory each, or pages read at once
  --png        write a directory of PNG files instead of a PDF
  --markdown   write book.md, pages.jsonl with the place of each word, pictures/ and pages/
  --lang LANG  let Tesseract read, in this language. pol+eng for two
  --reader PROGRAM  let another program read the lines that have a word in doubt, such as shannoff-api,
               which asks a model on a server
  --alone      with --reader: let it read every line and do not weigh it against our own reading
  --no-grain   leave out the made-up paper grain of colour pages in PNG files. A PDF has none
  --force      replace a target file that exists
  --version    say which version this is
)";

constexpr const char *WARNING = "note: 1-bit mode does not guarantee digits in very small print. Keep the original scan where every digit counts.";

// ---- the .shnf file: one container, two modes ----
//
//     4 bytes  SHN4
//     1 byte   mode: 0 is 1-bit, 1 is colour
//     2 bytes  pixels per inch
//     4 bytes  CRC-32 of the seven bytes before it and the payload
//     payload  1-bit: the ink mask as tools/shn writes it
//              colour: the same mask with paper, press, grain and pictures, see press.h
//
// Numbers have their lowest byte first. The checksum is there because an entropy coder turns
// a damaged byte into plausible wrong pages, not into an error.

constexpr size_t HEAD = 7, START = HEAD + 4;

uint32_t checksum(const std::string &data, size_t from, uint32_t sum) { return uint32_t(crc32_z(sum, reinterpret_cast<const Bytef *>(data.data()) + from, data.size() - from)); }

std::string packed_file(bool colour, int ppi, const std::string &payload) {
  std::string out = "SHN4";
  append(out, uint8_t(colour)), append(out, uint16_t(ppi));
  append(out, checksum(payload, 0, checksum(out, 0, 0)));
  return out + payload;
}

// ---- encode ----

struct Prepared {
  std::vector<Box> boxes; // pictures
  int opened = 0;
  bool smoothed = false, whole = false, direct = false;
  std::string complaint;
  cv::Size size;
};

struct Files { // of a page
  fs::path target, ink, scan, colour;
  Files(const fs::path &work, int i) {
    const auto named = [&](const char *name) { return work / format("%s%05d", name, i); };
    target = named("page"), ink = named("ink") += ".pbm", scan = named("scan") += ".scan", colour = named("colour") += ".scan";
  }
};

void write_pbm(const fs::path &path, const cv::Mat &ink) {
  std::string out = format("P4\n%d %d\n", ink.cols, ink.rows);
  for (int y = 0; y < ink.rows; ++y) {
    const std::vector<uint8_t> row = packed(ink.ptr(y), ink.cols, 0);
    out.append(row.begin(), row.end());
  }
  spill(path, out);
}

Prepared prepare(const Document &document, bool colour, const fs::path &work, int index) {
  const Files files(work, index);
  const int ppi = document.ppi;
  Prepared out;
  if (ArchivePage page; document.layers(index, page)) {
    out.direct = true, out.size = {page.width, page.height};
    cv::Mat gray, ink = layered_ink(page, ppi, gray);
    out.smoothed = calm(gray, ink, ppi);
    write_pbm(files.ink, ink);
    scan::write(files.scan, gray.data, gray.cols, gray.rows);
    return out;
  }
  const cv::Mat image = document.page(index, files.target, out.complaint), gray = gray_of(image);
  out.size = image.size();
  cv::Mat ink = mask_of(gray, ppi, out.opened);
  if (colour) {
    out.boxes = pictures(image, ppi);
    out.whole = texture(without(ink, out.boxes), out.boxes, ppi);
    if (out.whole)
      out.boxes = {{0, 0, image.cols, image.rows}};
    scan::write(files.colour, image.data, image.cols * 3, image.rows);
  }
  ink = without(ink, out.boxes);
  out.smoothed = calm(image, ink, ppi);
  write_pbm(files.ink, without(ink, out.boxes));
  scan::write(files.scan, gray.data, gray.cols, gray.rows);
  return out;
}

// Codes the inks into mask.shn. The pages that would be decoded are first audited against the
// scans, and marks that sit in the wrong place get patches with their exact ink.
void code_mask(const fs::path &work, int count, int ppi) {
  const std::string pages = work / "pages.txt", marks = work / "marks", patches = marks + ".patches", guarded = marks + ".digitguard.patches", drawn = work / "mask";
  std::string list = "pages " + std::to_string(ppi) + "\n";
  for (int i = 0; i < count; ++i)
    list += Files(fs::canonical(work), i).ink.string() + "\n";
  spill(pages, list);
  const int tolerance = std::max(1, ppi / 200); // px that an edge may move, taken for noise of the scanner
  // Rules of jb2merge: slack, join, fuse and hole. They were tuned for each tolerance.
  // Below 400 ppi strokes are 3 px thick, and one pixel can make another letter. So jb2merge lets no
  // speck be wrong there, every hole counts, and marks stay where they are.
  const bool coarse = ppi < 400;
  // The largest speck that may differ, a stroke is several times that.
  // A mark goes to where the line expects it, if that is one pixel away at most. With two, the parts of
  // a letter that pale print has broken drift apart, a b can look like an h, and undoing it costs more
  // than the step saves. Marks no more than a pixel apart move together.
  const std::string speck = std::to_string(coarse ? 1 : nearest(8 * (ppi / 500.0) * (ppi / 500.0))), move = coarse ? "0" : "1";
  const std::vector<std::string> merge = {"jb2merge", pages, marks, std::to_string(tolerance), coarse ? "0.9" : "0.1", coarse ? "0.9" : "0.3", "0.1", coarse ? "1" : "3", speck, "1"};
  const std::vector<std::string> draw = {"shn", "draw", marks, drawn, move, move, patches}, code = {"shn", "encode", marks, work / "mask.shn", move, move, guarded};
  run(merge);
  fs::create_directory(drawn);
  run(draw);
  std::string scans;
  for (int i = 0; i < count; ++i)
    scans += Files(work, i).scan.string() + "\n";
  spill(work / "scans.txt", scans);
  run({"digitguard", pages, marks, patches, guarded, drawn, std::to_string(coarse ? 0 : tolerance + 1), work / "scans.txt"});
  fs::remove_all(drawn);
  run(code);
}

uint64_t size_of(const fs::path &source) {
  if (!fs::is_directory(source))
    return fs::file_size(source);
  uint64_t out = 0;
  for (const auto &entry : fs::directory_iterator(source))
    out += entry.is_regular_file() ? entry.file_size() : 0;
  return out;
}

std::string with_commas(uint64_t number) {
  std::string out = std::to_string(number);
  for (int at = int(out.size()) - 3; at > 0; at -= 3)
    out.insert(size_t(at), ",");
  return out;
}

// Pages by number, from 1, that something is true for.
template <class Is> std::string listed(const std::vector<Prepared> &pages, const Is &is) {
  std::string out;
  for (size_t i = 0; i < pages.size(); ++i)
    if (is(pages[i]))
      out += (out.empty() ? "" : ", ") + std::to_string(i + 1);
  return out;
}

void encode(const fs::path &source, const fs::path &target, bool colour, bool direct, int wanted, int jobs) {
  const Document document(source, wanted, direct);
  const int count = document.count, ppi = document.ppi;
  const Workplace work;
  std::vector<Prepared> pages(count);
  each(at_once(jobs, document.largest), count, [&](int i) { pages[i] = prepare(document, colour, work.path, i); });
  setenv("JB2_THREADS", std::to_string(jobs).c_str(), 0); // the result does not depend on it
  code_mask(work.path, count, ppi);
  std::string payload = slurp(work.path / "mask.shn");
  if (colour) {
    std::vector<Colour> scans(count);
    for (int i = 0; i < count; ++i) {
      const Files files(work.path, i);
      scans[i] = {[files] {
                    const scan::Gray page = scan::read(files.colour);
                    return cv::Mat(page.height, page.width / 3, CV_8UC3, const_cast<uint8_t *>(page.at.data())).clone();
                  },
                  [files] { return read_mask(files.ink); }, pages[i].boxes, pages[i].size};
    }
    payload = encode_press(scans, payload, ppi, jobs);
  }
  const std::string data = packed_file(colour, ppi, payload);
  Whole out(target);
  out.out << data;
  out.finish();

  size_t loops = 0, pictures = 0;
  for (const Prepared &p : pages)
    loops += size_t(p.opened), pictures += p.boxes.size();
  std::cout << count << " pages at " << ppi << " ppi, " << with_commas(size_of(source)) << " -> " << with_commas(data.size()) << " bytes ("
            << format("%.1f", double(data.size()) / count / 1000) << " kB per page), " << loops << " closed loops opened, " << pictures << " pictures" << std::endl;
  if (document.guessed())
    std::cerr << "note: the pictures do not say their resolution, " << ppi << " ppi is a guess from their size. Give it with --ppi if you know it\n";
  if (const std::vector<std::string> skipped = document.skipped(); !skipped.empty()) {
    std::cerr << "note: left out, as no pictures: ";
    for (size_t i = 0; i < std::min<size_t>(3, skipped.size()); ++i)
      std::cerr << (i ? ", " : "") << skipped[i];
    std::cerr << (skipped.size() > 3 ? " and " + std::to_string(skipped.size() - 3) + " more" : "") << "\n";
  }
  if (direct)
    std::cout << std::count_if(pages.begin(), pages.end(), [](const Prepared &p) { return p.direct; }) << " pages direct, the others rendered" << std::endl;
  if (const std::string some = listed(pages, [](const Prepared &p) { return p.smoothed; }); !some.empty())
    std::cerr << "note: smoothed because they hold texture and not type, look at them: page " << some << "\n";
  if (const std::string some = listed(pages, [](const Prepared &p) { return p.whole; }); !some.empty())
    std::cerr << "note: kept as one picture because they hold texture and not type, look at them: page " << some << "\n";
  for (int i = 0; i < count; ++i)
    if (!pages[i].complaint.empty())
      std::cerr << "note: page " << i + 1 << " may be incomplete, look at it: " << pages[i].complaint << "\n";
  std::cerr << WARNING << "\n";
}

// ---- decode ----

void write_text(const fs::path &target, const fs::path &work, const std::vector<std::vector<Box>> &known, int ppi, const std::string &language, const Other &other, int jobs, const std::string &title) {
  std::vector<ReadPage> pages = language.empty() ? read_shapes(work / "mask.shn", jobs, other) : std::vector<ReadPage>(known.size());
  if (pages.size() != known.size())
    throw Failure("shnread found another number of pages");
  const auto named = [](size_t i) { return format("p%05d.png", int(i + 1)); };
  each(jobs, int(pages.size()), [&](int i) {
    const cv::Mat mask = read_mask(fs::exists(work / named(i)) ? work / named(i) : target / "pages" / named(i));
    if (language.empty())
      find_pictures(pages[i], mask, known[i], ppi);
    else
      pages[i] = read_page(mask, known[i], ppi, language, work, i);
    if (pages[i].pictures.empty())
      return;
    const cv::Mat drawn = cv::imread(target / "pages" / named(i), cv::IMREAD_UNCHANGED);
    for (size_t k = 0; k < pages[i].pictures.size(); ++k) {
      const cv::Mat part = drawn(pages[i].pictures[k]);
      write_png(part.channels() == 1 ? cv::Mat((part < 128) & 1) : part, ppi, target / picture_name(i, k));
    }
  });
  find_running(pages);
  std::string lines;
  for (size_t i = 0; i < pages.size(); ++i)
    lines += json_line(pages[i], i, ppi);
  spill(target / "pages.jsonl", lines);
  spill(target / "book.md", markdown(pages, title));
}

// Only the text, for which no page has to be drawn.
void write_only_text(const fs::path &target, const fs::path &shapes, const Other &other, int jobs, const std::string &title) {
  std::vector<ReadPage> pages = read_shapes(shapes, jobs, other);
  for (ReadPage &page : pages) {
    give_labels(page), split_talk(page);
    std::erase_if(page.lines, [](const Line &line) { return !line.well(); }); // most often hatching
  }
  find_running(pages);
  Whole file(target);
  file.out << markdown(pages, title, false);
  file.finish();
  std::cout << pages.size() << " pages, only the text" << std::endl;
}

struct Wanted {
  bool grain = true, png = false, text = false;
  std::string language; // for Tesseract, or none
  Other other;
  int jobs = 1;
};

bool only_text(const fs::path &target) { return target.extension() == ".md"; }

void decode(const fs::path &source, const fs::path &target, const Wanted &wanted) {
  const bool png = wanted.png || wanted.text;
  const std::string data = slurp(source);
  if (data.size() < START || data.compare(0, 4, "SHN4") != 0)
    throw Failure("not a .shnf file");
  uint16_t ppi;
  uint32_t sum;
  std::memcpy(&ppi, &data[5], 2), std::memcpy(&sum, &data[HEAD], 4);
  const int mode = uint8_t(data[4]);
  if (mode > 1 || !ppi || checksum(data, START, checksum(data.substr(0, HEAD), 0, 0)) != sum)
    throw Failure("damaged .shnf file");
  if (!wanted.language.empty())
    check_language(wanted.language);
  const Workplace work;
  if (only_text(target) && !wanted.png && !wanted.text) {
    spill(work.path / "mask.shn", mode ? shapes_of(data.substr(START)) : data.substr(START));
    write_only_text(target, work.path / "mask.shn", wanted.other, wanted.jobs, source.stem().string());
    return;
  }
  std::optional<Whole> file;
  std::optional<Pdf> pdf;
  if (!png)
    file.emplace(target), pdf.emplace(file->out);
  std::vector<std::vector<Box>> known; // pictures of each page
  const auto use = [&](const Layers &page, int i) {
    check_stopped();
    if (png && !i && !fs::create_directory(target)) // must be new, so that no other file is mixed in or replaced
      throw Failure(target.string() + " exists");
    if (wanted.text) {
      if (!i)
        fs::create_directory(target / "pages"), fs::create_directory(target / "pictures");
      known.emplace_back();
      for (const auto &picture : page.pictures)
        known.back().push_back(picture.first);
      if (page.colour()) // the ink alone is what gets read
        write_png(page.mask, ppi, work.path / format("p%05d.png", i + 1));
    }
    if (png)
      write_png(page.colour() ? page.drawn(wanted.grain, uint32_t(i)) : page.mask, ppi, (wanted.text ? target / "pages" : target) / format("p%05d.png", i + 1));
    else
      pdf->page(page, ppi);
  };
  int count = 0;
  if (mode) {
    count = press_layers(data.substr(START), work.path, use);
  } else {
    spill(work.path / "mask.shn", data.substr(START));
    run({"shn", "decode", work.path / "mask.shn", work.path});
    for (; fs::exists(page_file(work.path, count)); ++count) {
      Layers page;
      page.mask = read_mask(page_file(work.path, count));
      fs::remove(page_file(work.path, count));
      use(page, count);
    }
  }
  if (!png)
    pdf->finish(), file->finish();
  if (wanted.text)
    write_text(target, work.path, known, ppi, wanted.language, wanted.other, wanted.jobs, source.stem().string());
  std::cout << count << " pages, " << (mode ? "colour" : "1-bit") << ", " << ppi << " ppi" << std::endl;
}

// ---- the command ----

struct Usage : std::runtime_error {
  using std::runtime_error::runtime_error;
};

int number(const std::string &text, const std::string &option) {
  size_t end = 0;
  int value = 0;
  try {
    value = std::stoi(text, &end);
  } catch (const std::exception &) {
  }
  if (!end || end != text.size())
    throw Usage(option + " needs a whole number");
  return value;
}

void command(std::vector<std::string> words) {
  const std::string name = words.empty() ? "" : words[0];
  if (name != "encode" && name != "decode")
    throw Usage(name.empty() ? "say encode or decode" : "there is no command " + name);
  const bool packing = name == "encode";
  bool colour = false, direct = false, force = false, plain = false;
  Wanted wanted;
  int ppi = 0, jobs = int(std::clamp(std::thread::hardware_concurrency(), 1u, 8u));
  std::vector<fs::path> paths;
  for (size_t i = 1; i < words.size(); ++i) {
    std::string word = words[i], value;
    if (plain || word.size() < 2 || word[0] != '-') {
      paths.push_back(word);
      continue;
    }
    const size_t equal = word.find('=');
    const bool given = equal != std::string::npos;
    if (given)
      value = word.substr(equal + 1), word.resize(equal);
    const bool valued = word == "--jobs" || word == (packing ? "--ppi" : "--lang") || (!packing && word == "--reader");
    if (valued && !given) {
      if (++i == words.size())
        throw Usage(word + (word == "--lang" ? " needs a language" : word == "--reader" ? " needs a program" : " needs a whole number"));
      value = words[i];
    } else if (given && !valued) {
      throw Usage(word + " takes no value here");
    }
    if (word == "--")
      plain = true;
    else if (word == "--force")
      force = true;
    else if (packing && word == "--colour")
      colour = true;
    else if (packing && word == "--direct")
      direct = true;
    else if (packing && word == "--ppi")
      ppi = number(value, word);
    else if (word == "--jobs")
      jobs = number(value, word);
    else if (!packing && word == "--png")
      wanted.png = true;
    else if (!packing && word == "--markdown")
      wanted.text = true;
    else if (!packing && word == "--lang")
      wanted.language = value;
    else if (!packing && word == "--reader")
      wanted.other.program = value;
    else if (!packing && word == "--alone")
      wanted.other.alone = true;
    else if (!packing && word == "--no-grain")
      wanted.grain = false;
    else
      throw Usage("there is no option " + word + " for " + name);
    if (word == "--ppi" && (ppi < 100 || ppi > 1200))
      throw Usage("--ppi must be from 100 to 1200");
  }
  if (colour && direct)
    throw Usage("--direct keeps the ink only, so it does not go with --colour");
  if (wanted.png && wanted.text)
    throw Usage("--markdown writes the pages as PNG files too, so it does not go with --png");
  if (!wanted.text && !wanted.language.empty())
    throw Usage("--lang goes with --markdown");
  if (paths.size() != 2)
    throw Usage("name one source and one target");
  const fs::path &source = paths[0], &target = paths[1];
  if (wanted.other.alone && wanted.other.program.empty())
    throw Usage("--alone goes with --reader");
  if (!wanted.other.program.empty() && !wanted.language.empty())
    throw Usage("--lang is for Tesseract, so it does not go with --reader");
  if (!wanted.other.program.empty() && !wanted.text && (wanted.png || !only_text(target)))
    throw Usage("--reader is for text: name a target that ends in .md, or say --markdown");
  if (fs::weakly_canonical(source) == fs::weakly_canonical(target))
    throw Failure("source and target are the same file");
  if (fs::exists(target) && !(force && fs::is_regular_file(target) && !wanted.png && !wanted.text))
    throw Failure(target.string() + " exists" + (!fs::is_regular_file(target) ? "" : wanted.png || wanted.text ? ". Name a new directory" : ". Use --force to replace it"));
  wanted.jobs = std::max(jobs, 1);
  packing ? encode(source, target, colour, direct, ppi, wanted.jobs) : decode(source, target, wanted);
}

} // namespace

// LAPACK calls this when it is handed nonsense. Its own version ends the program as if all were well.
extern "C" void xerbla_(const char *name, const int *, size_t length) {
  std::cerr << "shannoff: a fit went wrong in " << std::string(name, length) << std::endl;
  std::_Exit(1);
}

// The only thing that LAPACK needs from the runtime of Fortran, most of which would be linked in with it: <a> and <b> into
// <out>, cut off or filled up with spaces.
extern "C" void _gfortran_concat_string(size_t size, char *out, size_t long_a, const char *a, size_t long_b, const char *b) {
  for (size_t i = 0; i < size; ++i)
    out[i] = i < long_a ? a[i] : i - long_a < long_b ? b[i - long_a] : ' ';
}

int main(int argc, char **argv) {
  const std::vector<std::string> words(argv + 1, argv + argc);
  if (std::any_of(words.begin(), words.end(), [](const std::string &w) { return w == "--help" || w == "-h"; })) {
    std::cout << HELP;
    return 0;
  }
  if (words.size() == 1 && words[0] == "--version") {
    std::cout << "shannoff " << VERSION << "\n";
    return 0;
  }
  listen_for_stop();
  mallopt(M_MMAP_THRESHOLD, 32 << 20), mallopt(M_TRIM_THRESHOLD, 1 << 30); // pages come one after the other: keep their memory
  cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_SILENT); // what matters is said by the command
  cv::setNumThreads(1); // work is shared out by page, more threads would only get in the way
  try {
    command(words);
    return 0;
  } catch (const Usage &error) {
    std::cerr << "shannoff: " << error.what() << "\nTry shannoff --help\n";
    return 2;
  } catch (const std::exception &error) {
    std::cerr << "shannoff: " << error.what() << "\n";
    return 1;
  }
}
