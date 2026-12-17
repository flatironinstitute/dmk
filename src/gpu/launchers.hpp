#pragma once

#include <gpu/runtime.hpp>

#include <stdexcept>
#include <string>

namespace dmk::gpu {

inline const gpuDeviceProp &device_prop() {
    static const gpuDeviceProp prop = [] {
        int device = 0;
        if (const auto err = gpuGetDevice(&device); err != gpuSuccess)
            throw std::runtime_error(std::string("gpuGetDevice failed: ") + gpuGetErrorString(err));
        gpuDeviceProp p{};
        if (const auto err = gpuGetDeviceProperties(&p, device); err != gpuSuccess)
            throw std::runtime_error(std::string("gpuGetDeviceProperties failed: ") + gpuGetErrorString(err));
        return p;
    }();
    return prop;
}

std::size_t device_max_shared_bytes();

int launch_bounds_limit(std::size_t shared_bytes, int block_size);

inline void check_shared_memory(std::size_t static_bytes, std::size_t dynamic_bytes) {
    const auto limit = device_max_shared_bytes();
    if (static_bytes > limit || dynamic_bytes > limit - static_bytes)
        throw std::runtime_error("set_max_dynamic_smem: " + std::to_string(static_bytes) + " static + " +
                                 std::to_string(dynamic_bytes) + " dynamic bytes exceed the per-block limit of " +
                                 std::to_string(limit) + " bytes");
}

} // namespace dmk::gpu
