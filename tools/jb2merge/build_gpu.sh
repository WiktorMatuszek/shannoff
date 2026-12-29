#!/bin/sh
# Builds jb2merge for a CUDA card: tools/jb2merge/build_gpu.sh <out>
# Needs nvcc of CUDA 12 or later on the host, and podman with the shannoff-bench image.
#   JB2_GPU=1      search on the card; fails if there is none
#   JB2_THREADS=n  threads for the rest, 1 by default
#   JB2_TIMES=1    seconds per phase on stderr
# The output is the same to the byte with any of them.
set -e
cuda=${CUDA:-/usr/local/cuda} image=${IMAGE:-shannoff-bench} podman=${PODMAN:-podman}
tools=$(cd "$(dirname "$0")/.." && pwd) out=$(mkdir -p "$1" && cd "$1" && pwd)
"$cuda/bin/nvcc" -std=c++17 -O3 -Wno-deprecated-gpu-targets -c "$tools/jb2merge/gpu.cu" -o "$out/gpu.o"
cp "$cuda/lib64/libcudart_static.a" "$out/"
$podman run --rm -v "$tools:/tools:ro" -v "$out:/out" "$image" sh -c '
  g++ -O3 -march=x86-64-v3 -I/tools/common /tools/jb2merge/jb2merge.cpp /out/gpu.o /out/libcudart_static.a -lpthread -ldl -lrt -o /out/jb2merge'
rm "$out/gpu.o" "$out/libcudart_static.a"
