#include "jit_compiler.hpp"

#include "jit_compiler_common.hpp"
#include "jit_source_utils.hpp"

#include <hip/hiprtc.h>

#include <chrono>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace dmk::cuda::jit {

namespace {

void throw_hiprtc(hiprtcResult res, const std::string &where, const std::string &log = {}) {
    std::string msg = where + ": " + hiprtcGetErrorString(res);

    if (!log.empty()) {
        msg += "\nHIPRTC log:\n";
        msg += log;
    }

    throw std::runtime_error(msg);
}

std::string get_program_log(hiprtcProgram prog) {
    size_t log_size = 0;
    hiprtcGetProgramLogSize(prog, &log_size);

    std::string log(log_size, '\0');

    if (log_size > 1) {
        hiprtcGetProgramLog(prog, log.data());
    }

    return log;
}

} // namespace

const char *jit_compiler_name() {
    return "HIPRTC";
}

CompiledBinary JitCompiler::compile(const std::string &source, const std::string &program_name, const DeviceArchitecture &device_arch, const std::vector<std::string> &extra_options, const std::string &name_expression) const {
    const auto compile_start = std::chrono::steady_clock::now();

    hiprtcProgram prog = nullptr;

    std::vector<const char *> header_sources;
    std::vector<const char *> header_names;
    
    const int n = embedded_jit_header_count();

    for (int i = 0; i < n; ++i) {
        header_sources.push_back(embedded_jit_header_source(i));
        header_names.push_back(embedded_jit_header_name(i));
    }

    hiprtcResult res = hiprtcCreateProgram(
        &prog, source.c_str(), program_name.c_str(), static_cast<int>(header_sources.size()),
        header_sources.empty() ? nullptr : header_sources.data(), header_names.empty() ? nullptr : header_names.data());
    if (res != HIPRTC_SUCCESS) {
        throw_hiprtc(res, "hiprtcCreateProgram");
    }

    if (!name_expression.empty()) {
        res = hiprtcAddNameExpression(prog, name_expression.c_str());
        if (res != HIPRTC_SUCCESS) {
            throw_hiprtc(res, "hiprtcAddNameExpression");
        }
    }

    std::vector<std::string> options_storage;

    options_storage.push_back("--std=c++20");
    options_storage.push_back("--gpu-architecture=" + device_arch.target);

    for (const auto &opt : extra_options) {
        options_storage.push_back(opt);
    }

    // Space-separated hiprtc flags for precision/codegen experiments (e.g. "--use_fast_math")
    // without a rebuild. Not part of any cache key, so pair it with DMK_JIT_AUTOTUNE_FORCE=1
    // or a stale tuning entry will be reused for differently-compiled code.
    if (const char *flags = std::getenv("DMK_JIT_HIPRTC_FLAGS")) {
        std::istringstream flag_stream(flags);
        std::string flag;
        while (flag_stream >> flag)
            options_storage.push_back(flag);
    }

    std::vector<const char *> options;
    options.reserve(options_storage.size());

    for (const auto &opt : options_storage) {
        options.push_back(opt.c_str());
    }

    res = hiprtcCompileProgram(prog, static_cast<int>(options.size()), options.data());

    std::string log = get_program_log(prog);

    if (res != HIPRTC_SUCCESS) {
        hiprtcDestroyProgram(&prog);
        throw_hiprtc(res, "hiprtcCompileProgram", log);
    }

    CompiledBinary out;
    out.log = log;

    size_t bin_size = 0;
    res = hiprtcGetCodeSize(prog, &bin_size);

    if (res != HIPRTC_SUCCESS) {
        hiprtcDestroyProgram(&prog);
        throw_hiprtc(res, "hiprtcGetCodeSize", log);
    }

    out.image.resize(bin_size);
    res = hiprtcGetCode(prog, out.image.data());

    if (res != HIPRTC_SUCCESS) {
        hiprtcDestroyProgram(&prog);
        throw_hiprtc(res, "hiprtcGetCode", log);
    }

    out.format = BinaryFormat::AMD_CODE_OBJECT;

    if (!name_expression.empty()) {
        const char *lowered = nullptr;

        res = hiprtcGetLoweredName(prog, name_expression.c_str(), &lowered);
        if (res != HIPRTC_SUCCESS) {
            throw_hiprtc(res, "hiprtcGetLoweredName");
        }
        out.lowered_name = lowered;
    }

    hiprtcDestroyProgram(&prog);

    record_compile(program_name,
                   std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - compile_start).count());

    return out;

}


} // namespace dmk::cuda::jit