# build.sh <source with main> <out>: links it with the ink and press routines. Run in the directory of tools.
set -e
libraries=/usr/lib/x86_64-linux-gnu
numpy=$libraries/python3-numpy/numpy # for its random numbers, a static library in C
flags="-O3 -march=x86-64-v3 -ffp-contract=off -Icommon"
objects=$(mktemp -d)
for part in ink press; do
  g++ $flags -fno-math-errno -fopenmp-simd -c page/$part.cpp -o $objects/$part.o &
done
g++ -std=c++20 $flags -fopenmp-simd -Wall -Wextra -isystem /usr/include/poppler -c shannoff/archive.cpp -o $objects/archive.o &
g++ -std=c++20 $flags -Wall -Wextra -Wno-deprecated-enum-enum-conversion -isystem /usr/include/opencv4 $(pkg-config --cflags libopenjp2) -c "$1" -o $objects/main.o
wait
g++ $objects/*.o -o "$2" $numpy/random/lib/libnpyrandom.a $numpy/_core/lib/libnpymath.a \
  -lopencv_imgcodecs -lopencv_imgproc -lopencv_core -larchive -lopenjp2 -ltiff -lpng -lz -llzma -lpoppler -ljbig2dec $libraries/liblapack.so.3 $libraries/libblas.so.3 -lpthread
rm -r $objects
