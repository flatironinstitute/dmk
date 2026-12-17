#include "launchers.hpp"

#include <algorithm>

namespace dmk::gpu {

std::size_t device_max_shared_bytes() {
    const auto &p = device_prop();
    return std::max(p.sharedMemPerBlock, p.sharedMemPerBlockOptin);
}

int launch_bounds_limit(std::size_t shared_bytes, int block_size) {
    const auto &p = device_prop();
    int blocks = std::min(p.maxBlocksPerMultiProcessor, p.maxThreadsPerMultiProcessor / block_size);
    if (shared_bytes)
        blocks = std::min(blocks, int(p.sharedMemPerMultiprocessor / shared_bytes));
    return std::max(1, blocks);
}

} // namespace dmk::gpu
