#include <dmk/gpu/helpers.hpp>
#include <dmk/testing.hpp>
#include <gpu/jit/autotune.hpp>
#include <gpu/jit/jit_cache.hpp>
#include <gpu/jit/jit_source_utils.hpp>

#include <atomic>
#include <stdexcept>
#include <string>
#include <thread>

TEST_CASE_GENERIC("[GPU] [JIT] launch cached kernels after threaded precompilation", 1) {
    using namespace dmk::gpu;
    using namespace dmk::gpu::jit;

    helpers::DeviceBuffer<int> device(1);
    device.zero_async();
    JitCache cache;
    const auto candidates = expand_grid({{"VALUE", {1, 2, 3, 4}}});
    const auto key_for = [&](const TuningParams &p) {
        return JitKey{.name = "write_value", .real = "int", .device_arch = cache.device_arch(), .params = p};
    };
    const auto caller = std::this_thread::get_id();
    std::atomic<std::size_t> worker_compiles{0};
    const auto precompile = [&](const TuningParams &p) {
        const auto key = key_for(p);
        cache.get_kernel_from_source(key, emit_params(key) + R"(
            extern "C" __global__ void write_value(int *out) { *out = VALUE; }
        )");
        if (std::this_thread::get_id() != caller)
            ++worker_compiles;
    };
    precompile_candidates("write_value", precompile, candidates);
    REQUIRE(worker_compiles.load() == candidates.size());

    // The tuner normally retries failed precompiles on the caller. Require a cache hit instead.
    int *output = device.data();
    for (const auto &p : candidates) {
        CAPTURE(p.at("VALUE"));
        const auto kernel = cache.get_kernel_from_source(
            key_for(p), []() -> std::string { throw std::runtime_error("worker did not cache the kernel"); });
        kernel->launch(dim3(1), dim3(1), 0, nullptr, output);
        int result = 0;
        REQUIRE(gpuMemcpy(&result, output, sizeof(result), gpuMemcpyDeviceToHost) == gpuSuccess);
        CHECK(result == p.at("VALUE"));
    }
}
