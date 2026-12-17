#pragma once
// Interface to the Thrust-based cell-list sort. Keep this header independent of SCTL.

#include <cuda/runtime.hpp>

namespace dmk::gpu::esp {

void sort_cell_keys(int *keys, int *orig, int n, int ncells, int buckets, int *cell_start, gpuStream_t stream);
void sort_cell_keys(unsigned long long *keys, int *orig, int n, int ncells, unsigned long long buckets, int *cell_start,
                    gpuStream_t stream);

int max_cell_population(const int *cell_start, int ncells, gpuStream_t stream);

} // namespace dmk::gpu::esp
