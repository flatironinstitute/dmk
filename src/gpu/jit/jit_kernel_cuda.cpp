#include "jit_kernel.hpp"

#include <gpu/launchers.hpp>

#include <cstdio>
#include <string_view>

namespace dmk::gpu::jit {

namespace {
void check_cuda(CUresult res, std::string_view where) {
    if (res != CUDA_SUCCESS) {
        const char *name = nullptr;
        const char *msg = nullptr;
        cuGetErrorName(res, &name);
        cuGetErrorString(res, &msg);
        throw std::runtime_error(std::string(where) + " failed: " + (name ? name : "<unknown>") + ": " +
                                 (msg ? msg : "<no message>"));
    }
}
} // namespace

JitKernel::JitKernel(const CompiledBinary &bin, const std::string &name) {
    if (bin.format != BinaryFormat::CUBIN && bin.format != BinaryFormat::PTX)
        throw std::runtime_error("Expected CUBIN or PTX");

    check_cuda(cuModuleLoadData(&module_, bin.image.data()), "cuModuleLoadData");

    const std::string &function_name = bin.lowered_name.empty() ? name : bin.lowered_name;

    const auto res = cuModuleGetFunction(&function_, module_, function_name.c_str());
    if (res != CUDA_SUCCESS) {
        unload();
        check_cuda(res, "cuModuleGetFunction for " + function_name);
    }
}

void JitKernel::unload() noexcept {
    if (!module_)
        return;

    const CUresult res = cuModuleUnload(module_);
    module_ = nullptr;
    function_ = nullptr;

    if (res != CUDA_SUCCESS) {
        const char *msg = nullptr;
        cuGetErrorString(res, &msg);
        std::fprintf(stderr, "DMK warning: cuModuleUnload failed (%d): %s\n", static_cast<int>(res),
                     msg ? msg : "<unknown>");
    }
}

std::size_t JitKernel::static_smem() const {
    int bytes = 0;
    check_cuda(cuFuncGetAttribute(&bytes, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, function_), "cuFuncGetAttribute");
    return std::size_t(bytes);
}

void JitKernel::set_max_dynamic_smem(std::size_t shared_bytes) const {
    const auto static_bytes = static_smem();
    check_shared_memory(static_bytes, shared_bytes);
    if (static_bytes + shared_bytes > device_prop().sharedMemPerBlock)
        check_cuda(cuFuncSetAttribute(function_, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                      static_cast<int>(shared_bytes)),
                   "cuFuncSetAttribute");
}

void JitKernel::launch_impl(dim3 grid, dim3 block, size_t shared_bytes, gpuStream_t stream, void **kernel_args) const {
    check_cuda(cuLaunchKernel(function_, grid.x, grid.y, grid.z, block.x, block.y, block.z,
                              static_cast<unsigned int>(shared_bytes), reinterpret_cast<CUstream>(stream), kernel_args,
                              nullptr),
               "cuLaunchKernel");
}

} // namespace dmk::gpu::jit
