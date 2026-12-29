# build.sh <minidjvu> <out>: the tools as WebAssembly. Run in the root of the repo, inside emscripten/emsdk.
set -e
minidjvu=$1 out=$2
mkdir -p "$out"
common="-O3 -msimd128 -fwasm-exceptions"
module="-sALLOW_MEMORY_GROWTH -sMODULARIZE -sEXPORT_ES6 -sFORCE_FILESYSTEM"

# Many threads ask for memory at once. The usual allocator lets them wait for each other, and twelve
# were then slower than one.
tool() {
  name=$1
  shift
  em++ $common -std=c++20 -mavx2 -pthread -Iweb/codec/shim -Itools/common "$@" $module -sMALLOC=mimalloc -sMAXIMUM_MEMORY=4GB \
    -sINITIAL_MEMORY=64MB -sSTACK_SIZE=2MB -sPTHREAD_POOL_SIZE=Module.threads -Wno-pthreads-mem-growth -sINVOKE_RUN=0 -sEXPORTED_RUNTIME_METHODS=FS,callMain,ENV,HEAPU8 -o "$out/$name.mjs"
}
tool jb2merge tools/jb2merge/jb2merge.cpp web/codec/gpu_web.cpp &
tool shn tools/shn/shn.cpp &
tool digitguard tools/shn/digitguard.cpp &
em++ $common -std=c++20 -mavx2 -w -Iweb/codec/shim -Itools/common web/codec/page.cpp $module -sMAXIMUM_MEMORY=2GB -sEXPORTED_FUNCTIONS=_malloc,_free -sEXPORTED_RUNTIME_METHODS=FS,HEAPU8 -o "$out/page.mjs" &
em++ $common -std=gnu++14 -w -Wno-reserved-user-defined-literal -Dregister= -DHAVE_STDINT_H=1 -I"$minidjvu/include" -I"$minidjvu/src" -x c++ "$minidjvu/tools/minidjvu.c" \
  $(find "$minidjvu/src" -name '*.c*' | grep -v windows) $module -sINVOKE_RUN=0 -sEXPORTED_RUNTIME_METHODS=FS,callMain -o "$out/minidjvu.mjs" &
wait
for name in jb2merge shn digitguard page minidjvu; do [ -s "$out/$name.wasm" ] || { echo "$name was not built" >&2; exit 1; }; done
