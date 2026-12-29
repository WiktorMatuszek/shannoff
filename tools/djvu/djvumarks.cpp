// djvumarks <in.djvu> <marks>
// djvumarks <marks> <out.djvu> <ppi>
//
// Marks from a DjVu file and back, see glyphs.h. For bench/ and the tests only: they start
// from the files of DjVu's encoders, and let its own decoder say what our marks look like.
// The one tool here that is linked with DjVuLibre. The command and the site do without it.
//
// Shapes seen on two pages or more go to the shared dictionary.

#include "ByteStream.h"
#include "DjVmDir.h"
#include "DjVmDoc.h"
#include "GBitmap.h"
#include "GException.h"
#include "GURL.h"
#include "IFFByteStream.h"
#include "JB2Image.h"
#include "glyphs.h"

#include <cstdio>
#include <iostream>

using namespace DJVU;

namespace {

constexpr int LARGE = 160; // px, no shape is refined from a longer one

uint32_t be32(const char *p) {
  const unsigned char *u = reinterpret_cast<const unsigned char *>(p);
  return uint32_t(u[0]) << 24 | uint32_t(u[1]) << 16 | uint32_t(u[2]) << 8 | u[3];
}

glyphs::Shape shape_of(GBitmap &bitmap) {
  bitmap.uncompress();
  const int w = bitmap.columns(), h = bitmap.rows();
  std::vector<uint8_t> pixels(size_t(w) * h);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
      pixels[size_t(y) * w + x] = bitmap[y][x] != 0;
  return glyphs::shape_from(pixels, w, h);
}

struct Reader {
  const std::string &file;
  GP<JB2Dict> dict;
  std::vector<int> shared; // number in the book of each shape of the dictionary
  glyphs::Book book;

  static GP<JB2Dict> dictionary(void *self) { return static_cast<Reader *>(self)->dict; }

  void chunks(size_t pos, size_t end) {
    while (pos + 8 <= end) {
      pos += pos & 1;
      if (pos + 8 > end)
        break;
      const char *id = file.data() + pos;
      const size_t size = be32(id + 4), body = pos + 8;
      if (size > end - body)
        throw std::runtime_error("truncated chunk");
      if (!std::memcmp(id, "FORM", 4)) {
        chunks(body + 4, body + size);
      } else if (!std::memcmp(id, "Djbz", 4)) {
        dict = JB2Dict::create();
        dict->decode(ByteStream::create_static(file.data() + body, size));
      } else if (!std::memcmp(id, "Sjbz", 4)) {
        page(body, size);
      }
      pos = body + size;
    }
  }

  void page(size_t body, size_t size) {
    GP<JB2Image> image = JB2Image::create();
    image->decode(ByteStream::create_static(file.data() + body, size), dictionary, this);
    const int inherited = image->get_inherited_shape_count();
    shared.resize(std::max<size_t>(shared.size(), inherited), -1);
    std::vector<int> local(image->get_shape_count() - inherited, -1);
    glyphs::Page out{image->get_width(), image->get_height(), {}};
    for (int i = 0; i < image->get_blit_count(); ++i) {
      const JB2Blit *blit = image->get_blit(i);
      int &number = int(blit->shapeno) < inherited ? shared[blit->shapeno] : local[blit->shapeno - inherited];
      if (number < 0) {
        number = int(book.shapes.size());
        book.shapes.push_back(shape_of(*image->get_shape(blit->shapeno).bits));
      }
      out.marks.push_back({number, int(blit->left), int(blit->bottom)});
    }
    book.pages.push_back(std::move(out));
  }
};

// ---- writing ----

// An IFF file of one FORM with the given chunks.
GP<ByteStream> form(const char *type, const std::vector<std::pair<std::string, GP<ByteStream>>> &chunks) {
  GP<ByteStream> out = ByteStream::create();
  {
    GP<IFFByteStream> iff = IFFByteStream::create(out);
    iff->put_chunk(type, 1);
    for (const auto &chunk : chunks) {
      iff->put_chunk(chunk.first.c_str());
      chunk.second->seek(0);
      iff->copy(*chunk.second);
      iff->close_chunk();
    }
    iff->close_chunk();
  }
  out->seek(0);
  return out;
}

GP<ByteStream> bytes(const std::string &data) {
  GP<ByteStream> out = ByteStream::create();
  out->writall(data.data(), data.size());
  return out;
}

int add_shape(JB2Dict &where, const glyphs::Bitmap &from, const glyphs::ParentFinder &parents) {
  JB2Shape shape;
  shape.bits = GBitmap::create(from.height, from.width, 4);
  for (int y = 0; y < from.height; ++y)
    std::copy(from.row(y), from.row(y) + from.width, (*shape.bits)[y]);
  shape.parent = parents.find(from);
  shape.userdata = 0;
  return where.add_shape(shape);
}

void write_djvu(const glyphs::Book &book, const char *target, int ppi) {
  std::vector<int> first(book.shapes.size(), -1), number(book.shapes.size(), -1);
  std::vector<char> shared(book.shapes.size());
  for (size_t p = 0; p < book.pages.size(); ++p)
    for (const glyphs::Mark &m : book.pages[p].marks)
      if (first[m.shape] < 0)
        first[m.shape] = int(p);
      else if (first[m.shape] != int(p))
        shared[m.shape] = 1;
  const auto known = [&](glyphs::ParentFinder &to, int shape) {
    if (std::max(book.shapes[shape]->width, book.shapes[shape]->height) <= LARGE)
      to.add(number[shape], book.shapes[shape]);
  };
  GP<JB2Dict> dict = JB2Dict::create();
  glyphs::ParentFinder dict_parents;
  for (size_t i = 0; i < book.shapes.size(); ++i)
    if (shared[i])
      number[i] = add_shape(*dict, *book.shapes[i], dict_parents), known(dict_parents, int(i));

  GP<DjVmDoc> document = DjVmDoc::create();
  const bool has_dict = dict->get_shape_count() > 0;
  if (has_dict) {
    GP<ByteStream> coded = ByteStream::create();
    dict->encode(coded);
    GP<ByteStream> component = form("FORM:DJVI", {{"Djbz", coded}});
    document->insert_file(*component, DjVmDir::File::INCLUDE, "dict.iff", "dict.iff");
  }
  for (size_t p = 0; p < book.pages.size(); ++p) {
    const glyphs::Page &page = book.pages[p];
    GP<JB2Image> image = JB2Image::create();
    image->set_dimension(page.width, page.height);
    if (has_dict)
      image->set_inherited_dict(dict);
    glyphs::ParentFinder parents(&dict_parents);
    for (const glyphs::Mark &m : page.marks) {
      if (number[m.shape] < 0)
        number[m.shape] = add_shape(*image, *book.shapes[m.shape], parents), known(parents, m.shape);
      JB2Blit blit;
      blit.shapeno = number[m.shape], blit.left = m.left, blit.bottom = m.bottom;
      image->add_blit(blit);
    }
    GP<ByteStream> coded = ByteStream::create();
    image->encode(coded);
    // Size, version 24, resolution, gamma 2.2, not turned.
    const char info[] = {char(page.width >> 8), char(page.width), char(page.height >> 8), char(page.height), 24, 0, char(ppi), char(ppi >> 8), 22, 1};
    std::vector<std::pair<std::string, GP<ByteStream>>> chunks = {{"INFO", bytes(std::string(info, sizeof info))}};
    if (has_dict)
      chunks.push_back({"INCL", bytes("dict.iff")});
    chunks.push_back({"Sjbz", coded});
    char name[32];
    std::snprintf(name, sizeof name, "p%04zu.djvu", p + 1);
    GP<ByteStream> component = form("FORM:DJVU", chunks);
    document->insert_file(*component, DjVmDir::File::PAGE, name, name);
  }
  GP<ByteStream> out = ByteStream::create(GURL::Filename::UTF8(target), "wb");
  document->write(out);
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 3 && argc != 4) {
    std::cerr << "usage: djvumarks <in.djvu> <marks>\n       djvumarks <marks> <out.djvu> <ppi>\n";
    return 2;
  }
  try {
    if (argc == 4) {
      write_djvu(glyphs::read(argv[1]), argv[2], std::stoi(argv[3]));
      return 0;
    }
    std::ifstream in(argv[1], std::ios::binary);
    const std::string file((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (file.size() < 16 || file.compare(0, 8, "AT&TFORM") != 0)
      throw std::runtime_error("not a DjVu file");
    Reader reader{file, {}, {}, {}};
    reader.chunks(4, file.size());
    glyphs::write(reader.book, argv[2]);
    return 0;
  } catch (const GException &error) {
    std::cerr << argv[1] << ": " << error.get_cause() << '\n';
  } catch (const std::exception &error) {
    std::cerr << argv[1] << ": " << error.what() << '\n';
  }
  return 1;
}
