// The settings of glibc's allocator have no meaning here.
#pragma once
#include <cstdlib>

constexpr int M_MMAP_THRESHOLD = 0, M_TRIM_THRESHOLD = 0;
inline int mallopt(int, int) { return 1; }
