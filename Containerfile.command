# Only what the command needs to run. Built from the image of Containerfile, which has the compilers.
FROM localhost/shannoff-bench AS build

FROM docker.io/library/debian:trixie-slim
RUN apt-get update -qq \
 && apt-get install -y --no-install-recommends poppler-utils djvulibre-bin libjxl-tools tesseract-ocr curl ca-certificates libopenjp2-7 libarchive13t64 libopencv-imgcodecs410 liblapack3 libblas3 \
 && rm -rf /var/lib/apt/lists/*
# Languages for --markdown besides English: --build-arg LANGS="tesseract-ocr-pol tesseract-ocr-deu"
ARG LANGS=
RUN [ -z "$LANGS" ] || { apt-get update -qq && apt-get install -y --no-install-recommends $LANGS && rm -rf /var/lib/apt/lists/*; }
COPY --from=build /usr/local/bin/shannoff /usr/local/bin/shannoff-api /usr/local/bin/shn /usr/local/bin/shnread /usr/local/bin/jb2merge /usr/local/bin/digitguard /usr/local/bin/
COPY --from=build /usr/local/lib/ /usr/local/lib/
RUN rm -rf /usr/local/lib/python* && ldconfig && ! command -v python3
ENTRYPOINT ["shannoff"]
