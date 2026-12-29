// Stands in for gpu.cu in a build without CUDA.
#include "gpu.h"

#include <stdexcept>

namespace gpu {

[[noreturn]] void none() { throw std::runtime_error("JB2_GPU is set, but this build has no CUDA"); }

Matcher::Matcher(int) { none(); }
Matcher::~Matcher() {}
void Matcher::set_marks(const std::vector<Shape> &) { none(); }
void Matcher::set_allowed(const std::vector<int> &) { none(); }
void Matcher::clear_protos() { none(); }
void Matcher::add_protos(const std::vector<Shape> &) { none(); }
void Matcher::find(const int *, size_t, std::vector<Match> &) { none(); }

Setter::Setter(int) { none(); }
Setter::~Setter() {}
void Setter::add_letter(const Letter &) { none(); }
void Setter::singles(const std::vector<Mark> &, std::vector<Hit> &) { none(); }
void Setter::splits(const std::vector<Mark> &, std::vector<Hit> &) { none(); }

} // namespace gpu
