#pragma once

#include <doctest/doctest.h>

#include <cuda/runtime.hpp>

#include <memory>

namespace dmk::gpu::jit_test {

// Keep the offline compiler cases available on hosts without a GPU.
inline bool no_device() {
    int count = 0;
    const auto status = gpuGetDeviceCount(&count);
    return status == gpuErrorNoDevice || (status == gpuSuccess && count == 0);
}

template <typename Data>
auto upload(const Data &host) {
    Data *ptr = nullptr;
    REQUIRE(gpuMalloc(&ptr, sizeof(host)) == gpuSuccess);
    std::unique_ptr<Data, decltype(&gpuFree)> device(ptr, gpuFree);
    REQUIRE(gpuMemcpy(ptr, &host, sizeof(host), gpuMemcpyHostToDevice) == gpuSuccess);
    return device;
}

} // namespace dmk::gpu::jit_test
