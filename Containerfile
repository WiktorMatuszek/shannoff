FROM docker.io/library/debian:trixie-slim
RUN sed -i 's/^Types: deb$/Types: deb deb-src/' /etc/apt/sources.list.d/debian.sources \
 && apt-get update -qq \
 && apt-get install -y --no-install-recommends \
      jbig2 jbig2dec djvulibre-bin minidjvu libjxl-tools libopenjp2-tools libtiff-tools \
      poppler-utils python3-numpy python3-opencv python3-skimage python3-pytest python3-pil python3-fonttools python3-brotli \
      libpoppler-private-dev libopenjp2-7-dev libopencv-imgcodecs-dev libopencv-imgproc-dev \
      libtiff-dev libpng-dev zlib1g-dev liblzma-dev libarchive-dev libarchive-tools \
      build-essential dpkg-dev autoconf automake libtool libjpeg-dev pkg-config \
      tesseract-ocr ca-certificates fonts-dejavu-core fonts-oldstandard fonts-texgyre

# Headers of DjVuLibre that Debian does not package, for tools/djvu.
WORKDIR /src
RUN apt-get source -qq djvulibre && mv djvulibre-*/ djvulibre && cd djvulibre \
 && NOCONFIGURE=1 ./autogen.sh >/dev/null 2>&1 && ./configure --disable-desktopfiles --disable-xmltools >/dev/null

COPY tools/common tools/jb2merge tools/shn /src/tools/
COPY tools/common /src/read/common
COPY tools/shn /src/read/shn
COPY tools/read /src/read/read
RUN cd read && sh read/build.sh /usr/local/bin/shnread
RUN for tool in jb2merge shn digitguard jb2dump; do \
      g++ -O3 -march=x86-64-v3 -Wall -Wextra -I/src/tools /src/tools/$tool.cpp $([ $tool != jb2merge ] || echo /src/tools/gpu_none.cpp) -o /usr/local/bin/$tool || exit 1; done

# Between DjVu and our marks, for bench/ and the tests. It uses the packaged library, only the headers are borrowed.
COPY tools/djvu /src/tools/
RUN cd djvulibre && g++ -O2 -w -DHAVE_CONFIG_H -I. -Ilibdjvu -I/src/tools /src/tools/djvumarks.cpp /usr/lib/x86_64-linux-gnu/libdjvulibre.so.21 -o /usr/local/bin/djvumarks

COPY tools/page/ink.cpp tools/page/press.cpp /src/tools/
RUN g++ -O3 -march=x86-64-v3 -ffp-contract=off -fno-math-errno -fopenmp-simd -shared -fPIC /src/tools/ink.cpp /src/tools/press.cpp -o /usr/local/lib/libshannoff_ink.so

# Only makes pdftoppm faster, and is no part of the command. Some headers of Poppler are only in its source. config.h is not needed for them.
COPY tools/page /src/tools/
RUN mkdir poppler && cd poppler && apt-get source -qq poppler && cd poppler-*/ && touch config.h \
 && g++ -std=c++20 -O3 -march=x86-64-v3 -ffp-contract=off -fopenmp-simd -shared -fPIC -I. -Igoo -Ipoppler -I/usr/include/poppler $(pkg-config --cflags libopenjp2) \
      /src/tools/fastpage.cpp -o /usr/local/lib/libshannoff_page-$(pkg-config --modversion poppler).so -lpoppler -ldl \
 && cd /src && rm -r poppler && ldconfig

# The command itself, and its single steps for the tests.
COPY tools/common /src/product/tools/common
COPY tools/page /src/product/tools/page
COPY tools/jb2merge /src/product/tools/jb2merge
COPY tools/shannoff /src/product/tools/shannoff
COPY tests/product_check.cpp /src/product/tests/
RUN cd product/tools && sh shannoff/build.sh shannoff/shannoff.cpp /usr/local/bin/shannoff && sh shannoff/build.sh ../tests/product_check.cpp /usr/local/bin/product_check \
 && g++ -std=c++20 -O2 -Wall -Wextra shannoff/api.cpp -o /usr/local/bin/shannoff-api -lpthread

# Languages for --markdown besides English: --build-arg LANGS="tesseract-ocr-pol tesseract-ocr-deu"
ARG LANGS=
RUN [ -z "$LANGS" ] || { apt-get update -qq && apt-get install -y --no-install-recommends $LANGS; }

WORKDIR /repo
