# build.sh <source with main> <out> [<libraries>]: links it with the ink and press routines. Run in the directory of tools.
# <libraries> is a directory of static ones, as in Containerfile.release.
set -e
system=/usr/lib/x86_64-linux-gnu
flags="-O3 -march=x86-64-v3 -ffp-contract=off -Icommon"
random=$(find $system/python3-numpy /usr/lib/python3/dist-packages/numpy -name libnpyrandom.a 2>/dev/null | head -n 1) # numpy's random numbers, a static library in C
math=$(find $system/python3-numpy /usr/lib/python3/dist-packages/numpy -name libnpymath.a 2>/dev/null | head -n 1)
if [ -n "$3" ]; then
  headers="-isystem $3/include/opencv4 -isystem $3/include -isystem $(dirname "$(find "$3/include" -name openjpeg.h)")"
  parts=$(find "$3" -name libopencv_imgcodecs.a)
  libraries="-Wl,--start-group $parts $(dirname "$parts")/libopencv_imgproc.a $(dirname "$parts")/libopencv_core.a $(find "$3" -name libarchive.a -o -name libopenjp2.a -o -name libtiff.a -o -path '*3rdparty*' -name '*.a')
    -l:libpng.a -l:libjpeg.a -l:libwebp.a -l:libwebpmux.a -l:libwebpdemux.a -l:libz.a -l:liblzma.a -l:libbz2.a -l:libzstd.a -l:liblapack.a -l:libblas.a -Wl,--end-group
    -static-libstdc++ -static-libgcc -ldl -lpthread -lm"
else
  headers="-isystem /usr/include/opencv4 $(pkg-config --cflags libopenjp2)"
  libraries="-lopencv_imgcodecs -lopencv_imgproc -lopencv_core -larchive -lopenjp2 -ltiff -lpng -lz -llzma $system/liblapack.so.3 $system/libblas.so.3 -lpthread"
fi
objects=$(mktemp -d)
g++ $flags -fno-math-errno -fopenmp-simd -c page/ink.cpp -o $objects/ink.o &
ink=$!
g++ $flags -fno-math-errno -fopenmp-simd -c page/press.cpp -o $objects/press.o &
press=$!
g++ -std=c++20 $flags -fopenmp-simd -Wall -Wextra -c shannoff/archive.cpp -o $objects/archive.o &
archive=$!
g++ -std=c++20 $flags -Wall -Wextra -Wno-deprecated-enum-enum-conversion $headers -c "$1" -o $objects/main.o
wait $ink && wait $press && wait $archive
g++ $objects/*.o -o "$2" "$random" "$math" $libraries
rm -r $objects
