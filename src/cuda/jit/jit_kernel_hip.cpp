#include "jit_kernel.hpp"

namespace dmk::gpu::jit {

JitKernel::JitKernel(const CompiledBinary &bin, const std::string &name) {
    if (bin.format != BinaryFormat::AMD_CODE_OBJECT)
        throw std::runtime_error("Expected AMD code object");

    hipError_t res = hipModuleLoadData(&module_, bin.image.data());

    if (res != hipSuccess) {
        const char *name = hipGetErrorName(res);
        const char *msg = hipGetErrorString(res);

        throw std::runtime_error(std::string("hipModuleLoadData failed: ") + (name ? name : "<unknown>") + ": " +
                                 (msg ? msg : "<no message>"));
    }

    const std::string &function_name = bin.lowered_name.empty() ? name : bin.lowered_name;

    res = hipModuleGetFunction(&function_, module_, function_name.c_str());

    if (res != hipSuccess) {
        unload();

        const char *name = hipGetErrorName(res);
        const char *msg = hipGetErrorString(res);

        throw std::runtime_error(std::string("hipModuleGetFunction failed for ") + function_name + ": " +
                                 (name ? name : "<unknown>") + ": " + (msg ? msg : "<no message>"));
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
        std::fprintf(stderr, "DMK warning: hipModuleUnload failed (%d): %s\n",
                     static_cast<int>(res), msg ? msg : "<unknown>");
    }
}

void JitKernel::launch_impl(dim3 grid, dim3 block, size_t shared_bytes, gpuStream_t stream, void **kernel_args) const {
    hipError_t res = hipModuleLaunchKernel(function_, grid.x, grid.y, grid.z, block.x, block.y, block.z,
                                           static_cast<unsigned int>(shared_bytes), stream,
                                           kernel_args, nullptr);
    
    if (res != hipSuccess) {
        const char *name = hipGetErrorName(res);
        const char *msg = hipGetErrorString(res);

        throw std::runtime_error(std::string("hipModuleLaunchKernel failed: ") + (name ? name : "<unknown>") + ": " +
                                    (msg ? msg : "<no message>"));
    }                                   
}

} // namespace dmk::gpu::jit
