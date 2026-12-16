#include "jit_cache.hpp"

namespace dmk::cuda::jit {


DeviceArchitecture query_device_architecture() {
    CUresult res = cuInit(0);

    if (res != CUDA_SUCCESS) {
        const char *name = nullptr;
        const char *msg = nullptr;
        cuGetErrorName(res, &name);
        cuGetErrorString(res, &msg);

        throw std::runtime_error(std::string("cuInit failed: ") + (name ? name : "<unknown>") + ": " +
                                 (msg ? msg : "<no message>"));
    }

    int device;
    cudaDeviceProp prop{};
    auto err = cudaGetDevice(&device);
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaGetDevice failed: ") + cudaGetErrorString(err));
    }

    err = cudaGetDeviceProperties(&prop, device);
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaGetDeviceProperties failed: ") + cudaGetErrorString(err));
    }

    return {.gpu_vendor = GpuVendor::NVIDIA, 
        .target = "sm_" + std::to_string(prop.major) + std::to_string(prop.minor),
        .warp_size = prop.warpSize,
    };

}

std::string JitKey::to_string() const {
    std::string s;
    s.reserve(name.size() + real.size() + 24 + params.size() * 16);
    s += name;
    s += "|real=";
    s += real;
    s += "|sm=";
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
    CUmodule module = nullptr;

    CUresult res = cuModuleLoadData(&module, static_cast<const void *>(bin.image.data()));

    if (res != CUDA_SUCCESS) {
        const char *name = nullptr;
        const char *msg = nullptr;

        cuGetErrorName(res, &name);
        cuGetErrorString(res, &msg);

        throw std::runtime_error(std::string("cuModuleLoadData failed: ") + (name ? name : "<unknown>") + ": " +
                                 (msg ? msg : "<no message>"));
    }

    const std::string function_name = !bin.lowered_name.empty() ? bin.lowered_name : key.name;

    CUfunction function = nullptr;

    res = cuModuleGetFunction(&function, module, function_name.c_str());

    if (res != CUDA_SUCCESS) {
        cuModuleUnload(module);

        const char *name = nullptr;
        const char *msg = nullptr;

        cuGetErrorName(res, &name);
        cuGetErrorString(res, &msg);

        throw std::runtime_error(std::string("cuModuleGetFunction failed for ") + key.name + ": " +
                                 (name ? name : "<unknown>") + ": " + (msg ? msg : "<no message>"));
    }

    auto kernel = std::make_shared<JitKernel>(module, function);

    std::lock_guard<std::mutex> guard(mutex_);
    return cache_.emplace(cache_key, std::move(kernel)).first->second;
}

} // namespace dmk::cuda::jit
