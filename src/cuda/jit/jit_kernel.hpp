#pragma once

#ifdef DMK_GPU_BACKEND_HIP

#include <hip/hip_runtime.h>

namespace dmk::cuda::jit {
    using Module = hipModule_t;
    using Function = hipFunction_t;
    using Stream = hipStream_t;
}

#else

#include <cuda.h>
#include <cuda_runtime.h>

namespace dmk::cuda::jit {
    using Module = CUmodule;
    using Function = CUfunction;
    using Stream = cudaStream_t;
}


#endif

#include <stdexcept>
#include <string>
#include <utility>
#include "jit_types.hpp"

namespace dmk::cuda::jit {

class JitKernel {
  public:
    JitKernel() = default;
    // JitKernel(Module module, Function function) : module_(module), function_(function) {}
    JitKernel(const CompiledBinary &bin, const std::string &name);
    JitKernel(const JitKernel &) = delete;
    JitKernel &operator=(const JitKernel &) = delete;

    ~JitKernel() { unload(); }

    JitKernel(JitKernel &&other) noexcept
        : module_(std::exchange(other.module_, nullptr)), function_(std::exchange(other.function_, nullptr)) {}

    JitKernel &operator=(JitKernel &&other) noexcept {
        if (this != &other) {
            unload();
            module_ = std::exchange(other.module_, nullptr);
            function_ = std::exchange(other.function_, nullptr);
        }
        return *this;
    }

    Function function() const { return function_; }

    template <class... Args>
    void launch(dim3 grid, dim3 block, size_t shared_bytes, Stream stream, Args &...args) const {
        if (!function_) {
            throw std::runtime_error("JitKernel::launch: function_ is nullptr!");
        }

        void *kernel_args[] = {const_cast<void *>(static_cast<const void *>(&args))...};

        launch_impl(grid, block, shared_bytes, stream, kernel_args);
    }

  private:
    Module module_ = nullptr;
    Function function_ = nullptr;

    void launch_impl(dim3 grid, dim3 block, size_t shared_bytes, Stream stream, void **kernel_args) const;

    void unload() noexcept;
};

} // namespace dmk::cuda::jit