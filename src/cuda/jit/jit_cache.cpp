#include "jit_cache.hpp"

#include <cuda/runtime.hpp>

namespace dmk::gpu::jit {

DeviceArchitecture query_device_architecture() {
#ifndef DMK_GPU_BACKEND_HIP
    CUresult res = cuInit(0);

    if (res != CUDA_SUCCESS) {
        const char *name = nullptr;
        const char *msg = nullptr;
        cuGetErrorName(res, &name);
        cuGetErrorString(res, &msg);

        throw std::runtime_error(std::string("cuInit failed: ") + (name ? name : "<unknown>") + ": " +
                                 (msg ? msg : "<no message>"));
    }
#endif

    int device;
    auto err = gpuGetDevice(&device);
    if (err != gpuSuccess) {
        throw std::runtime_error(std::string("gpuGetDevice failed: ") + gpuGetErrorString(err));
    }

    gpuDeviceProp prop{};
    err = gpuGetDeviceProperties(&prop, device);
    if (err != gpuSuccess) {
        throw std::runtime_error(std::string("gpuGetDeviceProperties failed: ") + gpuGetErrorString(err));
    }

    DeviceArchitecture arch{};
#ifdef DMK_GPU_BACKEND_HIP
    arch.gpu_vendor = GpuVendor::AMD;
    arch.target = prop.gcnArchName;
#else
    arch.gpu_vendor = GpuVendor::NVIDIA;
    arch.target = "sm_" + std::to_string(prop.major) + std::to_string(prop.minor);
#endif
    arch.warp_size = prop.warpSize;
    arch.multiprocessor_count = prop.multiProcessorCount;
    return arch;
}

std::string JitKey::to_string() const {
    std::string s;
    s.reserve(name.size() + real.size() + 24 + params.size() * 16);
    s += name;
    s += "|real=";
    s += real;
    s += "|arch=";
    s += device_arch.target;
    for (const auto &[k, v] : params) {
        s += '|';
        s += k;
        s += '=';
        s += std::to_string(v);
    }
    return s;
}

JitCache::JitCache() : device_arch_(query_device_architecture()) {}


std::shared_ptr<JitKernel> JitCache::get_kernel_from_source(const JitKey &key,
                                                            const std::function<std::string()> &source_fn,
                                                            const std::string &name_expression) {
    {
        const std::string cache_key = key.to_string();
        std::lock_guard<std::mutex> guard(mutex_);
        auto it = cache_.find(cache_key);
        if (it != cache_.end())
            return it->second;
    }
    // Miss: build the source (outside the fast path) and compile via the eager
    // overload, which re-checks the cache under lock to absorb a compile race.
    return get_kernel_from_source(key, source_fn(), name_expression);
}

std::shared_ptr<JitKernel> JitCache::get_kernel_from_source(const JitKey &key, const std::string &source,
                                                            const std::string &name_expression) {
    const std::string cache_key = key.to_string();

    {
        std::lock_guard<std::mutex> guard(mutex_);
        auto it = cache_.find(cache_key);

        if (it != cache_.end()) {
            return it->second;
        }
    }

    // Unlocked so a tuning sweep can compile on every core. Two threads racing the same key
    // both compile; the emplace below keeps whichever finishes first.
    CompiledBinary bin = compiler_.compile(source, key.name + ".cu", key.device_arch, {}, name_expression);

    auto kernel = std::make_shared<JitKernel>(bin, key.name);

    std::lock_guard<std::mutex> guard(mutex_);
    return cache_.emplace(cache_key, std::move(kernel)).first->second;
}

} // namespace dmk::gpu::jit
