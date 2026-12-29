// Faster ways through Poppler for pages that are scans.
//
// Preloaded into pdftoppm (see shannoff/document.h), it takes the place of OpenJPEG for the
// JPEG 2000 image of a page, see jp2.h, and hands its rows to libpoppler whole instead of
// pixel by pixel. The result is the same to the bit.
// Whatever is not the plain case goes to the function of the library.
#include "jp2.h"

#include <openjpeg.h>

#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <new>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Error.h>
#include <Gfx.h>
#include <JPEG2000Stream.h>

// What follows is private to the library. The build fails when it is not the version this was written for.
#include <poppler-config.h>
#include <string_view>
static_assert(std::string_view(POPPLER_VERSION) == "25.03.0", "check fastpage.cpp against the source of this Poppler");

struct JPXStreamPrivate {
  opj_image_t *image = nullptr;
  int counter = 0;
  int ccounter = 0;
  int npixels = 0;
  int ncomps = 0;
  bool inited = false;
};

// The way to a private member that the language leaves open.
template <class Tag, auto Member>
struct Open {
  friend auto private_part(Tag) { return Member; }
};
struct Tag {
  friend auto private_part(Tag);
};
template struct Open<Tag, &JPXStream::priv>;

namespace {

template <class Function>
Function original(const char *name) {
  void *found = dlsym(RTLD_NEXT, name);
  if (!found)
    abort();
  Function out;
  std::memset(&out, 0, sizeof out); // a pointer to a member that is not virtual: address and offset 0
  std::memcpy(&out, &found, sizeof found);
  return out;
}

// JPEG 2000 images that are decoded here, by the image that Poppler holds. It believes that
// they have no pixels, and gets the rows from ImageStream::getLine().
struct Layer {
  std::vector<uint8_t> file;
  std::unique_ptr<jp2::Image> rows;
  int width, height, at = 0; // the next row
};
std::unordered_map<const opj_image_t *, Layer> layers;

struct Input { // what Poppler hands to OpenJPEG as user data
  const unsigned char *data;
  int size;
  OPJ_OFF_T pos;
};
std::unordered_map<opj_stream_t *, Input *> inputs; // only of images that may be decoded here
// The image of the page itself is read next. It is the first thing that Gfx::doImage() does, and
// ImageStream is all that reads its pixels. Masks, and layers behind another filter, have
// readers that go past ImageStream, so they are left to the library.
bool image_of_page = false;
bool decoded_here = false; // the image asked for last

// For whoever wants pixels one by one: all of them, as Poppler keeps them.
void unpack(JPXStreamPrivate &jpeg) {
  const auto found = layers.find(jpeg.image);
  if (found == layers.end())
    return;
  const Layer layer = std::move(found->second);
  layers.erase(found);
  try {
    const size_t size = size_t(layer.width) * layer.height;
    jp2::Image image(layer.file.data(), layer.file.size());
    std::vector<uint8_t> row(size_t(layer.width) * 3);
    for (int c = 0; c < 3; ++c) {
      opj_image_comp_t &comp = jpeg.image->comps[c];
      opj_image_data_free(comp.data);
      comp.data = static_cast<OPJ_INT32 *>(opj_image_data_alloc(size));
      if (!comp.data)
        throw std::bad_alloc();
      comp.w = layer.width, comp.h = layer.height;
    }
    for (int y = 0; y < layer.height; ++y) {
      image.next(row.data());
      for (int c = 0; c < 3; ++c)
        for (int x = 0; x < layer.width; ++x)
          reinterpret_cast<uint8_t *>(jpeg.image->comps[c].data)[size_t(y) * layer.width + x] = row[size_t(x) * 3 + c];
    }
    jpeg.npixels = int(size);
  } catch (const std::bad_alloc &) { // no pixels then, as from the library
    error(errSyntaxError, -1, "Not enough memory for a JPEG 2000 image");
  }
}

} // namespace

extern "C" void opj_stream_set_user_data(opj_stream_t *stream, void *data, opj_stream_free_user_data_fn free) {
  static const auto rest = original<decltype(&opj_stream_set_user_data)>("opj_stream_set_user_data");
  if (std::exchange(image_of_page, false))
    inputs[stream] = static_cast<Input *>(data);
  rest(stream, data, free);
}

extern "C" void opj_stream_destroy(opj_stream_t *stream) {
  static const auto rest = original<decltype(&opj_stream_destroy)>("opj_stream_destroy");
  inputs.erase(stream);
  rest(stream);
}

extern "C" OPJ_BOOL opj_decode(opj_codec_t *codec, opj_stream_t *stream, opj_image_t *image) {
  const auto input = inputs.find(stream);
  if (input != inputs.end() && image && image->numcomps == 3) {
    try {
      Layer layer;
      layer.file.assign(input->second->data, input->second->data + input->second->size);
      layer.rows.reset(new jp2::Image(layer.file.data(), layer.file.size()));
      layer.width = layer.rows->width, layer.height = layer.rows->height;
      bool same = true;
      for (int c = 0; c < 3; ++c)
        same &= int(image->comps[c].w) == layer.width && int(image->comps[c].h) == layer.height && image->comps[c].prec == 8 && !image->comps[c].sgnd && !image->comps[c].data;
      if (same) {
        for (int c = 0; c < 3; ++c) {
          image->comps[c].data = static_cast<OPJ_INT32 *>(opj_image_data_alloc(64));
          image->comps[c].w = image->comps[c].h = 0;
        }
        layers[image] = std::move(layer);
        return decoded_here = true;
      }
    } catch (...) { // not for here, or no memory: the library says what is wrong
      layers.erase(image);
    }
  }
  decoded_here = false;
  static const auto rest = original<decltype(&opj_decode)>("opj_decode");
  return rest(codec, stream, image);
}

extern "C" OPJ_BOOL opj_end_decompress(opj_codec_t *codec, opj_stream_t *stream) {
  static const auto rest = original<decltype(&opj_end_decompress)>("opj_end_decompress");
  return decoded_here ? OPJ_TRUE : rest(codec, stream);
}

extern "C" void opj_image_destroy(opj_image_t *image) {
  static const auto rest = original<decltype(&opj_image_destroy)>("opj_image_destroy");
  layers.erase(image);
  rest(image);
}

void Gfx::doImage(Object *ref, Stream *str, bool inlined) {
  static const auto rest = original<decltype(&Gfx::doImage)>("_ZN3Gfx7doImageEP6ObjectP6Streamb");
  image_of_page = str->getKind() == strJPX && !(static_cast<JPXStream *>(str)->*private_part(Tag()))->inited;
  for (Stream *below = str->getNextStream(); below; below = below->getNextStream())
    image_of_page &= below->getKind() != strJPX; // that one would be read first
  (this->*rest)(ref, str, inlined);
  image_of_page = false;
}

void ImageStream::skipLine() {
  if (str->getKind() == strJPX)
    unpack(*(static_cast<JPXStream *>(str)->*private_part(Tag())));
  static const auto rest = original<decltype(&ImageStream::skipLine)>("_ZN11ImageStream8skipLineEv");
  (this->*rest)();
}

unsigned char *ImageStream::getLine() {
  JPXStreamPrivate *jpeg = inputLine && str->getKind() == strJPX ? static_cast<JPXStream *>(str)->*private_part(Tag()) : nullptr;
  const auto layer = jpeg && jpeg->image ? layers.find(jpeg->image) : layers.end();
  if (layer != layers.end()) {
    Layer &l = layer->second;
    if (nBits == 8 && inputLineSize == l.width * 3 && !jpeg->ccounter && jpeg->counter == l.at * l.width && l.at < l.height) {
      l.rows->next(inputLine);
      jpeg->counter = ++l.at * l.width;
      return imgLine;
    }
    unpack(*jpeg);
  }
  if (!jpeg || !jpeg->inited || !jpeg->image || jpeg->ccounter || jpeg->ncomps < 1 || nBits != 8 || inputLineSize % jpeg->ncomps
      || jpeg->npixels - jpeg->counter < inputLineSize / jpeg->ncomps) {
    static const auto rest = original<decltype(&ImageStream::getLine)>("_ZN11ImageStream7getLineEv");
    return (this->*rest)();
  }
  const int comps = jpeg->ncomps, count = inputLineSize / comps;
  for (int c = 0; c < comps; ++c) { // the library keeps the bytes in the place of the numbers
    const unsigned char *in = reinterpret_cast<const unsigned char *>(jpeg->image->comps[c].data) + jpeg->counter;
    for (int i = 0; i < count; ++i)
      inputLine[size_t(i) * comps + c] = in[i];
  }
  jpeg->counter += count;
  return imgLine;
}
