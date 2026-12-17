#include "jit_kernel.hpp"

namespace dmk::gpu::jit {

JitKernel::JitKernel(const CompiledBinary &bin, const std::string &name) {
    if (bin.format != BinaryFormat::CUBIN &&
        bin.format != BinaryFormat::PTX)
        throw std::runtime_error("Expected CUBIN or PTX");

    CUresult res = cuModuleLoadData(&module_, static_cast<const void *>(bin.image.data()));

    if (res != CUDA_SUCCESS) {
        const char *name = nullptr;
        const char *msg = nullptr;

        cuGetErrorName(res, &name);
        cuGetErrorString(res, &msg);

        throw std::runtime_error(std::string("cuModuleLoadData failed: ") + (name ? name : "<unknown>") + ": " +
                                 (msg ? msg : "<no message>"));
    }

    const std::string &function_name = bin.lowered_name.empty() ? name : bin.lowered_name;

    res = cuModuleGetFunction(&function_, module_, function_name.c_str());

    if (res != CUDA_SUCCESS) {
        unload();

        const char *name = nullptr;
        const char *msg = nullptr;

        cuGetErrorName(res, &name);
        cuGetErrorString(res, &msg);

        throw std::runtime_error(std::string("cuModuleGetFunction failed for ") + function_name + ": " +
                                 (name ? name : "<unknown>") + ": " + (msg ? msg : "<no message>"));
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
        std::fprintf(stderr, "DMK warning: cuModuleUnload failed (%d): %s\n",
                     static_cast<int>(res), msg ? msg : "<unknown>");
    }
}

void JitKernel::launch_impl(dim3 grid, dim3 block, size_t shared_bytes, gpuStream_t stream, void **kernel_args) const {
        CUresult res = cuLaunchKernel(function_, grid.x, grid.y, grid.z, block.x, block.y, block.z,
                                      static_cast<unsigned int>(shared_bytes), reinterpret_cast<CUstream>(stream),
                                      kernel_args, nullptr);

        if (res != CUDA_SUCCESS) {
            const char *name = nullptr;
            const char *msg = nullptr;

            cuGetErrorName(res, &name);
            cuGetErrorString(res, &msg);

            throw std::runtime_error(std::string("cuLaunchKernel failed: ") + (name ? name : "<unknown>") + ": " +
                                     (msg ? msg : "<no message>"));
        }
}

} // namespace dmk::gpu::jit
