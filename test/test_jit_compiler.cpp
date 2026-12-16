#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <cuda/jit/jit_cache.hpp>
#include <cuda/jit/jit_compiler.hpp>
#include <cuda/jit/jit_kernel.hpp>
#include <cuda/jit/jit_source_utils.hpp>
#include <dmk/cuda/self_correction_kernelargs.hpp>

#include <memory>

namespace {

using namespace dmk::cuda::jit;

constexpr char kernel_name[] = "PtSelfCorrectionKernel";

template <typename Real>
CompiledBinary compile_self_correction(const DeviceArchitecture &arch) {
    const JitKey key{.name = kernel_name, .real = jit_real_name<Real>(), .device_arch = arch};
    const auto source = make_stage_source("pt/self_correction.cu", key, "", "PtSelfCorrection");
    return JitCompiler{}.compile(source, key.name + ".cu", arch);
}

template <typename Real>
void check_self_correction(const DeviceArchitecture &arch, BinaryFormat expected) {
    CAPTURE(arch.target);
    const auto binary = compile_self_correction<Real>(arch);

    INFO(binary.log);
    CHECK_FALSE(binary.image.empty());
    CHECK(binary.format == expected);
}

#ifdef DMK_TEST_HIP
TEST_CASE_TEMPLATE("[HIPRTC] self-correction produces an AMD code object", Real, float, double) {
    check_self_correction<Real>({GpuVendor::AMD, "gfx942", 64}, BinaryFormat::AMD_CODE_OBJECT);
}
#elif defined(DMK_TEST_CUDA)
TEST_CASE_TEMPLATE("[NVRTC] self-correction produces a CUBIN", Real, float, double) {
    check_self_correction<Real>({GpuVendor::NVIDIA, "sm_80", 32}, BinaryFormat::CUBIN);
}

TEST_CASE_TEMPLATE("[NVRTC] self-correction falls back to PTX for a virtual architecture", Real, float, double) {
    check_self_correction<Real>({GpuVendor::NVIDIA, "compute_80", 32}, BinaryFormat::PTX);
}
#endif

// Keep the offline compiler cases available on hosts without a GPU.
bool no_device() {
    int count = 0;
#ifdef DMK_TEST_HIP
    const auto status = hipGetDeviceCount(&count);
    return status == hipErrorNoDevice || (status == hipSuccess && count == 0);
#else
    const auto status = cudaGetDeviceCount(&count);
    return status == cudaErrorNoDevice || (status == cudaSuccess && count == 0);
#endif
}

TEST_CASE_TEMPLATE("[JIT] launch self-correction on the active device" * doctest::skip(no_device()), Real, float, double) {
    const auto arch = query_device_architecture();
    CAPTURE(arch.target);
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

    void *ptr = nullptr;
#ifdef DMK_TEST_HIP
    REQUIRE(hipMalloc(&ptr, sizeof(host)) == hipSuccess);
    std::unique_ptr<Data, decltype(&hipFree)> device(static_cast<Data *>(ptr), hipFree);
    REQUIRE(hipMemcpy(ptr, &host, sizeof(host), hipMemcpyHostToDevice) == hipSuccess);
#else
    REQUIRE(cudaMalloc(&ptr, sizeof(host)) == cudaSuccess);
    std::unique_ptr<Data, decltype(&cudaFree)> device(static_cast<Data *>(ptr), cudaFree);
    REQUIRE(cudaMemcpy(ptr, &host, sizeof(host), cudaMemcpyHostToDevice) == cudaSuccess);
#endif

    dmk::cuda::SelfCorrectionArgs<Real> args{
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

#ifdef DMK_TEST_HIP
    REQUIRE(hipDeviceSynchronize() == hipSuccess);
    REQUIRE(hipMemcpy(&host, ptr, sizeof(host), hipMemcpyDeviceToHost) == hipSuccess);
#else
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    REQUIRE(cudaMemcpy(&host, ptr, sizeof(host), cudaMemcpyDeviceToHost) == cudaSuccess);
#endif
    CHECK(host.potential[0] == Real{4}); // 10 - 2 * 3
    CHECK(host.potential[1] == Real{5}); // 1 - 2 * (-2)
}

} // namespace
