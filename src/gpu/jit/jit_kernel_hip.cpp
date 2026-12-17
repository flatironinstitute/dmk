#include "jit_kernel.hpp"

#include <gpu/launchers.hpp>

#include <cstdio>
#include <string_view>

namespace dmk::gpu::jit {

namespace {
void check_hip(hipError_t res, std::string_view where) {
    if (res != hipSuccess) {
        const char *name = hipGetErrorName(res);
        const char *msg = hipGetErrorString(res);
        throw std::runtime_error(std::string(where) + " failed: " + (name ? name : "<unknown>") + ": " +
                                 (msg ? msg : "<no message>"));
    }
}
} // namespace

JitKernel::JitKernel(const CompiledBinary &bin, const std::string &name) {
    if (bin.format != BinaryFormat::AMD_CODE_OBJECT)
        throw std::runtime_error("Expected AMD code object");

    check_hip(hipModuleLoadData(&module_, bin.image.data()), "hipModuleLoadData");

    const std::string &function_name = bin.lowered_name.empty() ? name : bin.lowered_name;

    const auto res = hipModuleGetFunction(&function_, module_, function_name.c_str());
    if (res != hipSuccess) {
        unload();
        check_hip(res, "hipModuleGetFunction for " + function_name);
    }
}

void JitKernel::unload() noexcept {
    if (!module_)
        return;

    const hipError_t res = hipModuleUnload(module_);
    module_ = nullptr;
    function_ = nullptr;

    if (res != hipSuccess) {
        const char *msg = hipGetErrorString(res);
        std::fprintf(stderr, "DMK warning: hipModuleUnload failed (%d): %s\n", static_cast<int>(res),
                     msg ? msg : "<unknown>");
    }
}

std::size_t JitKernel::static_smem() const {
    int bytes = 0;
    check_hip(hipFuncGetAttribute(&bytes, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, function_), "hipFuncGetAttribute");
    return std::size_t(bytes);
}

void JitKernel::set_max_dynamic_smem(std::size_t shared_bytes) const {
    check_shared_memory(static_smem(), shared_bytes);
}

void JitKernel::launch_impl(dim3 grid, dim3 block, size_t shared_bytes, gpuStream_t stream, void **kernel_args) const {
    check_hip(hipModuleLaunchKernel(function_, grid.x, grid.y, grid.z, block.x, block.y, block.z,
                                    static_cast<unsigned int>(shared_bytes), stream, kernel_args, nullptr),
              "hipModuleLaunchKernel");
}

} // namespace dmk::gpu::jit
