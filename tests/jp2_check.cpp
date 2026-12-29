// Usage: jp2_check FILE... Decodes each JP2 file with tools/page/jp2.h and with OpenJPEG. Prints for each whether the
// pixels are the same, or that the file is left to OpenJPEG.
#include "../tools/page/jp2.h"

#include <cstdio>
#include <openjpeg.h>

int main(int argc, char **argv) {
  for (int f = 1; f < argc; ++f) {
    std::vector<uint8_t> file;
    if (FILE *in = std::fopen(argv[f], "rb")) {
      uint8_t part[4096];
      for (size_t n; (n = std::fread(part, 1, sizeof part, in));)
        file.insert(file.end(), part, part + n);
      std::fclose(in);
    }
    opj_stream_t *stream = opj_stream_create_default_file_stream(argv[f], OPJ_TRUE);
    opj_codec_t *codec = opj_create_decompress(OPJ_CODEC_JP2);
    opj_dparameters_t settings;
    opj_set_default_decoder_parameters(&settings);
    opj_image_t *image = nullptr;
    const bool sound = opj_setup_decoder(codec, &settings) && opj_read_header(stream, codec, &image);
    if (!sound) { // Poppler does not get as far as decoding, but --direct does
      try {
        jp2::Image own(file.data(), file.size());
      } catch (const jp2::Unsupported &) {
      }
      std::puts("left");
      opj_image_destroy(image), opj_destroy_codec(codec), opj_stream_destroy(stream);
      continue;
    }
    const bool whole = opj_decode(codec, stream, image) && opj_end_decompress(codec, stream);
    try {
      jp2::Image own(file.data(), file.size());
      bool same = whole && int(image->comps[0].w) == own.width && int(image->comps[0].h) == own.height;
      std::vector<uint8_t> row(size_t(own.width) * 3);
      for (int y = 0; same && y < own.height; ++y) {
        own.next(row.data());
        for (int x = 0; x < own.width; ++x)
          for (int c = 0; c < 3; ++c)
            same &= row[size_t(x) * 3 + c] == image->comps[c].data[size_t(y) * own.width + x];
      }
      std::puts(same ? "same" : "different");
    } catch (const jp2::Unsupported &) {
      std::puts("left");
    }
    opj_image_destroy(image), opj_destroy_codec(codec), opj_stream_destroy(stream);
  }
}
