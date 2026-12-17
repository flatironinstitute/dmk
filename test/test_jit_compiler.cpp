#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "jit_test_utils.hpp"

#include <gpu/runtime.hpp>
#include <gpu/jit/autotune.hpp>
#include <gpu/jit/jit_cache.hpp>
#include <gpu/jit/jit_compiler.hpp>
#include <gpu/jit/jit_kernel.hpp>
#include <gpu/jit/jit_source_utils.hpp>
#include <gpu/launchers.hpp>
#include <dmk/gpu/direct_freespace_kernelargs.hpp>
#include <dmk/gpu/self_correction_kernelargs.hpp>

#include <cmath>
#include <string>
#include <type_traits>

namespace {
using namespace dmk::gpu;
using namespace dmk::gpu::jit;
using jit_test::no_device;
using jit_test::upload;

constexpr char kernel_name[] = "PtSelfCorrectionKernel";

template <typename Real>
CompiledBinary compile_self_correction(const DeviceArchitecture &arch) {
    const JitKey key{.name = kernel_name, .real = jit_real_name<Real>(), .device_arch = arch};
    const auto source = make_stage_source("pt/self_correction.cu", key, "", "PtSelfCorrection");
    return JitCompiler{}.compile(source, key.name + ".cu", arch);
}

// Match the fixed launch parameters in direct_freespace.cpp.
constexpr int block_size = 256;
constexpr int src_tile = 256;
constexpr int src_split = 4;

template <typename Real>
JitKey laplace_key(const DeviceArchitecture &arch) {
    return {.name = "DirectFreeKernel_laplace_3d_el1",
            .real = jit_real_name<Real>(),
            .device_arch = arch,
            .params = {{"BLOCK_SIZE", block_size}, {"SRC_TILE", src_tile}, {"SRC_SPLIT", src_split}}};
}

std::string laplace_source(const JitKey &key) {
    const std::string prelude = "#define DMK_DIRECT_KERNEL_NAME " + key.name +
                                "\n#define DMK_DIRECT_EVALUATOR LaplaceFreeEvaluator3D<1>\n";
    return make_stage_source("direct/direct_freespace.cu", key, prelude, "DirectFreespace");
}

void check_binary(const CompiledBinary &binary, BinaryFormat expected) {
    INFO(binary.log);
    CHECK_FALSE(binary.image.empty());
    CHECK(binary.format == expected);
}

template <typename Real>
void check_self_correction(const DeviceArchitecture &arch, BinaryFormat expected) {
    CAPTURE(arch.target);
    check_binary(compile_self_correction<Real>(arch), expected);
}

template <typename Real>
void check_laplace(const DeviceArchitecture &arch, BinaryFormat expected) {
    CAPTURE(arch.target);
    const auto key = laplace_key<Real>(arch);
    check_binary(JitCompiler{}.compile(laplace_source(key), key.name + ".cu", arch), expected);
}

#ifdef DMK_TEST_HIP
TEST_CASE_TEMPLATE("[HIPRTC] self-correction produces an AMD code object", Real, float, double) {
    check_self_correction<Real>({GpuVendor::AMD, "gfx942", 64}, BinaryFormat::AMD_CODE_OBJECT);
}

TEST_CASE_TEMPLATE("[HIPRTC] LaplaceFreeEvaluator3D produces an AMD code object", Real, float, double) {
    check_laplace<Real>({GpuVendor::AMD, "gfx942", 64}, BinaryFormat::AMD_CODE_OBJECT);
}
#elif defined(DMK_TEST_CUDA)
TEST_CASE_TEMPLATE("[NVRTC] self-correction produces a CUBIN", Real, float, double) {
    check_self_correction<Real>({GpuVendor::NVIDIA, "sm_80", 32}, BinaryFormat::CUBIN);
}

TEST_CASE_TEMPLATE("[NVRTC] LaplaceFreeEvaluator3D produces a CUBIN", Real, float, double) {
    check_laplace<Real>({GpuVendor::NVIDIA, "sm_80", 32}, BinaryFormat::CUBIN);
}

TEST_CASE_TEMPLATE("[NVRTC] self-correction falls back to PTX for a virtual architecture", Real, float, double) {
    check_self_correction<Real>({GpuVendor::NVIDIA, "compute_80", 32}, BinaryFormat::PTX);
}
#endif

TEST_CASE("[JIT] launch cached kernels after threaded precompilation" * doctest::skip(no_device())) {
    int result = 0;
    auto device = upload(result);
    JitCache cache;
    const auto candidates = expand_grid({{"VALUE", {1, 2, 3, 4, 5, 6, 7, 8}}});
    const auto key_for = [&](const TuningParams &p) {
        return JitKey{.name = "write_value", .real = "int", .device_arch = cache.device_arch(), .params = p};
    };
    const auto precompile = [&](const TuningParams &p) {
        const auto key = key_for(p);
        cache.get_kernel_from_source(key, emit_params(key) + R"(
            extern "C" __global__ void write_value(int *out) { *out = VALUE; }
        )");
    };
    precompile_candidates("write_value", precompile, candidates);

    // A normal tuning run retries failed precompiles on the caller. Require a cache hit here.
    int *output = device.get();
    for (const auto &p : candidates) {
        CAPTURE(p.at("VALUE"));
        const auto kernel = cache.get_kernel_from_source(
            key_for(p), []() -> std::string { throw std::runtime_error("worker did not cache the kernel"); });
        kernel->launch(dim3(1), dim3(1), 0, nullptr, output);
        REQUIRE(gpuMemcpy(&result, output, sizeof(result), gpuMemcpyDeviceToHost) == gpuSuccess);
        CHECK(result == p.at("VALUE"));
    }
}

TEST_CASE("[JIT] enforce the shared memory limit" * doctest::skip(no_device())) {
    const auto arch = query_device_architecture();
    CAPTURE(arch.target);
    constexpr auto source = R"(
        extern "C" __global__ void check_smem(int offset, int *result) {
            __shared__ volatile int fixed[256];
            extern __shared__ volatile int dynamic[];
            fixed[threadIdx.x] = threadIdx.x + 1;
            __syncthreads();
            dynamic[offset + threadIdx.x] = fixed[255 - threadIdx.x];
            __syncthreads();
            if (threadIdx.x == 0)
                *result = dynamic[offset + 255];
        }
    )";
    const auto binary = JitCompiler{}.compile(source, "check_smem.cu", arch);
    int result = 0;
    auto device = upload(result);
    JitKernel kernel(binary, "check_smem");
    const auto fixed = kernel.static_smem();
    const auto limit = device_max_shared_bytes();
    REQUIRE(fixed >= 256 * sizeof(int));
    REQUIRE(limit >= fixed + 256 * sizeof(int));

    const auto available = limit - fixed;
    CHECK_THROWS_AS(kernel.set_max_dynamic_smem(available + 1), std::runtime_error);
    kernel.set_max_dynamic_smem(available);
    int offset = int(available / sizeof(int)) - 256;
    int *output = device.get();
    kernel.launch(dim3(1), dim3(256), available, nullptr, offset, output);
    REQUIRE(gpuDeviceSynchronize() == gpuSuccess);
    REQUIRE(gpuMemcpy(&result, output, sizeof(result), gpuMemcpyDeviceToHost) == gpuSuccess);
    CHECK(result == 1);
}

TEST_CASE_TEMPLATE("[JIT] launch self-correction on the active device" * doctest::skip(no_device()), Real, float, double) {
    const auto arch = query_device_architecture();
    CAPTURE(arch.target);
    CHECK(arch.multiprocessor_count > 0);
    const auto binary = compile_self_correction<Real>(arch);
    INFO(binary.log);

    // One box with two particles. Copy all the input and output arrays together.
    struct Data {
        int box = 0;
        int count = 2;
        long offset = 0;
        Real factor = 2;
        Real charge[2] = {3, -2};
        Real potential[2] = {10, 1};
    } host;

    auto device = upload(host);

    dmk::gpu::SelfCorrectionArgs<Real> args{
        .direct_work = &device->box,
        .correction_factors = &device->factor,
        .src_counts = &device->count,
        .charge = device->charge,
        .charge_offsets = &device->offset,
        .pot_src = device->potential,
        .pot_src_offsets = &device->offset,
        .n_direct_work = 1,
        .n_input_dim = 1,
        .pot_stride = 1,
        .pot_output_offset = 0,
    };
    JitKernel kernel(binary, kernel_name);
    kernel.launch(dim3(1), dim3(128), 0, nullptr, args);

    REQUIRE(gpuDeviceSynchronize() == gpuSuccess);
    REQUIRE(gpuMemcpy(&host, device.get(), sizeof(host), gpuMemcpyDeviceToHost) == gpuSuccess);

    CHECK(host.potential[0] == Real{4}); // 10 - 2 * 3
    CHECK(host.potential[1] == Real{5}); // 1 - 2 * (-2)
}

TEST_CASE_TEMPLATE("[JIT] LaplaceFreeEvaluator3D matches a CPU direct sum" * doctest::skip(no_device()), Real, float,
                   double) {
    // One extra source and target exercise a partial tile and a partial block.
    constexpr int targets_per_block = block_size / src_split;
    constexpr int n_src = src_tile + 1;
    constexpr int n_trg = targets_per_block + 1;
    constexpr int first_target = n_src - n_trg;
    struct Data {
        Real xyz[3 * n_src];
        Real charge[n_src];
        Real potential[n_trg];
    } host{};

    for (int i = 0; i < n_src; ++i) {
        host.xyz[3 * i] = i % 8;
        host.xyz[3 * i + 1] = (i / 8) % 8;
        host.xyz[3 * i + 2] = i / 64;
        host.charge[i] = 1 + i % 5;
    }

    auto device = upload(host);
    JitCache cache;
    const auto key = laplace_key<Real>(cache.device_arch());
    CAPTURE(key.device_arch.target);
    const auto kernel = cache.get_kernel_from_source(key, [&] { return laplace_source(key); });

    // Use the last n_trg sources as targets so every target has a coincident pair.
    DirectFreespaceArgs<Real> args{.n_src = n_src,
                                   .n_trg = n_trg,
                                   .r_src = device->xyz,
                                   .charge = device->charge,
                                   .r_trg = device->xyz + 3 * first_target,
                                   .pot = device->potential};
    // Three coordinates and one charge per source, one partial potential per thread.
    constexpr auto shared_bytes = (4 * src_tile + block_size) * sizeof(Real);
    constexpr int grid = (n_trg + targets_per_block - 1) / targets_per_block;
    kernel->launch(dim3(grid), dim3(block_size), shared_bytes, nullptr, args);
    REQUIRE(gpuDeviceSynchronize() == gpuSuccess);
    REQUIRE(gpuMemcpy(host.potential, device->potential, sizeof(host.potential), gpuMemcpyDeviceToHost) == gpuSuccess);

    constexpr double tol = std::is_same_v<Real, float> ? 1e-5 : 1e-12;
    for (int t = 0; t < n_trg; ++t) {
        CAPTURE(t);
        double expected = 0;
        for (int s = 0; s < n_src; ++s) {
            double r2 = 0;
            for (int k = 0; k < 3; ++k) {
                const double dx = host.xyz[3 * (first_target + t) + k] - host.xyz[3 * s + k];
                r2 += dx * dx;
            }
            if (r2 > 0)
                expected += host.charge[s] / std::sqrt(r2);
        }
        CHECK(host.potential[t] == doctest::Approx(expected).epsilon(tol));
    }
}

} // namespace
