# build.sh <out> [static]: the reader with its weights inside. Run in the directory of tools.
set -e
g++ -std=c++20 -O3 -march=x86-64-v3 -Wall -Wextra -Icommon -DWEIGHTS='"read/letters.shnn"' read/read.cpp -o "$1" ${2:+-static-libstdc++ -static-libgcc} -lpthread
