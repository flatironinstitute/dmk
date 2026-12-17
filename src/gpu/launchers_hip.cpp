#include "launchers.hpp"

#include <algorithm>

namespace dmk::gpu {

std::size_t device_max_shared_bytes() { return device_prop().sharedMemPerBlock; }

int launch_bounds_limit(std::size_t shared_bytes, int block_size) {
    const auto &p = device_prop();
    int blocks = std::min(p.maxBlocksPerMultiProcessor, p.maxThreadsPerMultiProcessor / block_size);
    if (shared_bytes)
        blocks = std::min(blocks, int(p.maxSharedMemoryPerMultiProcessor / shared_bytes));

    // HIP's second launch bound is waves per SIMD. CDNA has four SIMDs per CU.
    constexpr int simds_per_cu = 4;
    const int waves_per_block = (block_size + p.warpSize - 1) / p.warpSize;
    return std::max(1, blocks * waves_per_block / simds_per_cu);
}

} // namespace dmk::gpu
