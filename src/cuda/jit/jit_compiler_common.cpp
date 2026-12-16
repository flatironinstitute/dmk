#include "jit_compiler_common.hpp"

#include "jit_compiler.hpp"

#include <dmk/logger.h>

#include <algorithm>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

namespace dmk::cuda::jit {

namespace {

struct CompileStat {
    long long count = 0;
    double total_ms = 0;
    double max_ms = 0;
};

std::mutex &stats_mutex() {
    static std::mutex m;
    return m;
}

std::map<std::string, CompileStat> &compile_stats() {
    static std::map<std::string, CompileStat> s;
    return s;
}

} // namespace

void record_compile(const std::string &program_name, double elapsed_ms) {
    {
        std::lock_guard<std::mutex> lock(stats_mutex());
        CompileStat &s = compile_stats()[program_name];
        ++s.count;
        s.total_ms += elapsed_ms;
        s.max_ms = std::max(s.max_ms, elapsed_ms);
    }
    dmk::get_logger()->trace("jit: compiled {} in {:.1f} ms", program_name, elapsed_ms);
}

void report_jit_compiles() {
    std::vector<std::pair<std::string, CompileStat>> rows;
    {
        std::lock_guard<std::mutex> lock(stats_mutex());
        rows.assign(compile_stats().begin(), compile_stats().end());
    }
    if (rows.empty())
        return;

    std::sort(rows.begin(), rows.end(),
              [](const auto &a, const auto &b) { return a.second.total_ms > b.second.total_ms; });

    long long n = 0;
    double ms = 0;
    for (const auto &[name, s] : rows) {
        n += s.count;
        ms += s.total_ms;
    }

    auto log = dmk::get_logger();
    log->debug("jit: {} {} compiles, {:.2f} s total compile time", n, jit_compiler_name(), ms / 1000.0);
    for (const auto &[name, s] : rows)
        log->debug("jit:   {:<34} n={:<5} total={:8.0f} ms  mean={:6.1f}  max={:6.1f}", name, s.count, s.total_ms,
                   s.total_ms / s.count, s.max_ms);
}

} // namespace dmk::cuda::jit
