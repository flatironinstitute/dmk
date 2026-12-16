#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <cuda/jit/jit_compiler.hpp>
#include <cuda/jit/jit_source_utils.hpp>

namespace {

using namespace dmk::cuda::jit;

template <typename Real>
void check_self_correction(const DeviceArchitecture &arch, BinaryFormat expected) {
    const JitKey key{.name = "PtSelfCorrectionKernel", .real = jit_real_name<Real>(), .device_arch = arch};
    CAPTURE(key.real);
    CAPTURE(arch.target);

    const auto source = make_stage_source("pt/self_correction.cu", key, "", "PtSelfCorrection");
    const auto binary = JitCompiler{}.compile(source, key.name + ".cu", arch);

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

} // namespace
