#include "jit_cache.hpp"

namespace dmk::cuda::jit {

DeviceArchitecture query_device_architecture() {
#ifdef DMK_GPU_BACKEND_HIP // Eww backend selection ifdefs in my code blah blah blah. I don't feel like having three files for one function.
    int device;
    auto err = hipGetDevice(&device);
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("hipGetDevice failed: ") + hipGetErrorString(err));
    }

    hipDeviceProp_t prop{};
    err = hipGetDeviceProperties(&prop, device);
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("hipGetDeviceProperties failed: ") + hipGetErrorString(err));
    }

    return {.gpu_vendor = GpuVendor::AMD, .target = prop.gcnArchName, .warp_size = prop.warpSize};
#else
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
            .warp_size = prop.warpSize};
#endif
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

    auto kernel = std::make_shared<JitKernel>(bin, key.name);

    std::lock_guard<std::mutex> guard(mutex_);
    return cache_.emplace(cache_key, std::move(kernel)).first->second;
}

} // namespace dmk::cuda::jit
