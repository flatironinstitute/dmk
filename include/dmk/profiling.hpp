#pragma once

#if defined(DMK_HAVE_ROCTX)
#include <rocprofiler-sdk-roctx/roctx.h>
#elif defined(DMK_HAVE_NVTX)
#include <nvtx3/nvToolsExt.h>
#endif

// CUDA packages can provide the profiler API and NVTX independently.
#if defined(DMK_GPU_OFFLOAD) && !defined(DMK_GPU_BACKEND_HIP) && __has_include(<cuda_profiler_api.h>)
#include <cuda_profiler_api.h>
#define DMK_HAVE_CUDA_PROFILER
#endif

namespace dmk::profiling {

#if defined(DMK_HAVE_ROCTX)
inline void push(const char *name) { roctxRangePush(name); }
inline void pop() { roctxRangePop(); }
#elif defined(DMK_HAVE_NVTX)
inline void push(const char *name) { nvtxRangePushA(name); }
inline void pop() { nvtxRangePop(); }
#else
inline void push(const char *) {}
inline void pop() {}
#endif

struct Range {
    explicit Range(const char *name) { push(name); }
    ~Range() { pop(); }
    Range(const Range &) = delete;
    Range &operator=(const Range &) = delete;
};

#if defined(DMK_HAVE_ROCTX)
inline void start() { roctxProfilerResume(0); }
inline void stop() { roctxProfilerPause(0); }
#elif defined(DMK_HAVE_CUDA_PROFILER)
inline void start() { cudaProfilerStart(); }
inline void stop() { cudaProfilerStop(); }
#else
inline void start() {}
inline void stop() {}
#endif

} // namespace dmk::profiling

#undef DMK_HAVE_CUDA_PROFILER
