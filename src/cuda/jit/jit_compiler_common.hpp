#pragma once

#include <string>

namespace dmk::cuda::jit {

const char *jit_compiler_name();
void record_compile(const std::string &program_name, double elapsed_ms);

} // namespace dmk::cuda::jit
