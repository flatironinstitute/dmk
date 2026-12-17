#pragma once

#include <cstddef>

#ifdef DMK_GPU_BACKEND_HIP
#include <hip/hip_runtime.h>
#define DMK_GPU_RT(name) hip##name
#else
#include <cuda_runtime.h>
#if __has_include(<cuda_profiler_api.h>)
#include <cuda_profiler_api.h>
#endif
#define DMK_GPU_RT(name) cuda##name
#endif

namespace dmk::gpu {

// Types

using gpuError_t    = DMK_GPU_RT(Error_t);
using gpuStream_t   = DMK_GPU_RT(Stream_t);
using gpuEvent_t    = DMK_GPU_RT(Event_t);
using gpuMemcpyKind = DMK_GPU_RT(MemcpyKind);

// Constants

inline constexpr auto gpuSuccess              = DMK_GPU_RT(Success);
inline constexpr auto gpuErrorNoDevice        = DMK_GPU_RT(ErrorNoDevice);

inline constexpr auto gpuMemcpyHostToDevice   = DMK_GPU_RT(MemcpyHostToDevice);
inline constexpr auto gpuMemcpyDeviceToHost   = DMK_GPU_RT(MemcpyDeviceToHost);
inline constexpr auto gpuMemcpyDeviceToDevice = DMK_GPU_RT(MemcpyDeviceToDevice);
inline constexpr auto gpuMemcpyDefault        = DMK_GPU_RT(MemcpyDefault);

inline constexpr auto gpuStreamNonBlocking    = DMK_GPU_RT(StreamNonBlocking);
inline constexpr auto gpuEventDisableTiming   = DMK_GPU_RT(EventDisableTiming);
inline constexpr auto gpuHostRegisterDefault  = DMK_GPU_RT(HostRegisterDefault);

// Backend-specific spellings

#ifdef DMK_GPU_BACKEND_HIP

using gpuDeviceProp = hipDeviceProp_t;

inline gpuError_t gpuMallocHost(void **p, std::size_t bytes) {
    return hipHostMalloc(p, bytes, hipHostMallocDefault);
}

inline gpuError_t gpuFreeHost(void *p) {
    return hipHostFree(p);
}

#else

using gpuDeviceProp = cudaDeviceProp;

inline gpuError_t gpuMallocHost(void **p, std::size_t bytes) {
    return cudaMallocHost(p, bytes);
}

inline gpuError_t gpuFreeHost(void *p) {
    return cudaFreeHost(p);
}

#endif

// Error handling

inline const char *gpuGetErrorString(gpuError_t err) {
    return DMK_GPU_RT(GetErrorString)(err);
}

inline gpuError_t gpuGetLastError() {
    return DMK_GPU_RT(GetLastError)();
}

// Device management

inline gpuError_t gpuGetDeviceCount(int *n) {
    return DMK_GPU_RT(GetDeviceCount)(n);
}

inline gpuError_t gpuGetDevice(int *id) {
    return DMK_GPU_RT(GetDevice)(id);
}

inline gpuError_t gpuSetDevice(int id) {
    return DMK_GPU_RT(SetDevice)(id);
}

inline gpuError_t gpuGetDeviceProperties(gpuDeviceProp *prop, int id) {
    return DMK_GPU_RT(GetDeviceProperties)(prop, id);
}

inline gpuError_t gpuDeviceSynchronize() {
    return DMK_GPU_RT(DeviceSynchronize)();
}

inline gpuError_t gpuHostRegister(void *p, std::size_t bytes, unsigned flags) {
    return DMK_GPU_RT(HostRegister)(p, bytes, flags);
}

inline gpuError_t gpuHostUnregister(void *p) {
    return DMK_GPU_RT(HostUnregister)(p);
}

// Device memory

template <class T>
inline gpuError_t gpuMalloc(T **p, std::size_t bytes) {
    return DMK_GPU_RT(Malloc)(p, bytes);
}

inline gpuError_t gpuFree(void *p) {
    return DMK_GPU_RT(Free)(p);
}

inline gpuError_t gpuMemcpy(void *dst, const void *src, std::size_t bytes,
                            gpuMemcpyKind kind) {
    return DMK_GPU_RT(Memcpy)(dst, src, bytes, kind);
}

inline gpuError_t gpuMemcpyAsync(void *dst, const void *src, std::size_t bytes,
                                 gpuMemcpyKind kind, gpuStream_t stream = nullptr) {
    return DMK_GPU_RT(MemcpyAsync)(dst, src, bytes, kind, stream);
}

inline gpuError_t gpuMemsetAsync(void *dst, int value, std::size_t bytes,
                                 gpuStream_t stream = nullptr) {
    return DMK_GPU_RT(MemsetAsync)(dst, value, bytes, stream);
}

// Streams

inline gpuError_t gpuStreamCreate(gpuStream_t *s) {
    return DMK_GPU_RT(StreamCreate)(s);
}

inline gpuError_t gpuStreamCreateWithFlags(gpuStream_t *s, unsigned flags) {
    return DMK_GPU_RT(StreamCreateWithFlags)(s, flags);
}

inline gpuError_t gpuStreamCreateWithPriority(gpuStream_t *s, unsigned flags,
                                              int priority) {
    return DMK_GPU_RT(StreamCreateWithPriority)(s, flags, priority);
}

inline gpuError_t gpuStreamDestroy(gpuStream_t s) {
    return DMK_GPU_RT(StreamDestroy)(s);
}

inline gpuError_t gpuStreamSynchronize(gpuStream_t s) {
    return DMK_GPU_RT(StreamSynchronize)(s);
}

inline gpuError_t gpuStreamWaitEvent(gpuStream_t s, gpuEvent_t e,
                                     unsigned flags = 0) {
    return DMK_GPU_RT(StreamWaitEvent)(s, e, flags);
}

inline gpuError_t gpuDeviceGetStreamPriorityRange(int *least, int *greatest) {
    return DMK_GPU_RT(DeviceGetStreamPriorityRange)(least, greatest);
}

// Events

inline gpuError_t gpuEventCreate(gpuEvent_t *e) {
    return DMK_GPU_RT(EventCreate)(e);
}

inline gpuError_t gpuEventCreateWithFlags(gpuEvent_t *e, unsigned flags) {
    return DMK_GPU_RT(EventCreateWithFlags)(e, flags);
}

inline gpuError_t gpuEventDestroy(gpuEvent_t e) {
    return DMK_GPU_RT(EventDestroy)(e);
}

inline gpuError_t gpuEventRecord(gpuEvent_t e, gpuStream_t s = nullptr) {
    return DMK_GPU_RT(EventRecord)(e, s);
}

inline gpuError_t gpuEventSynchronize(gpuEvent_t e) {
    return DMK_GPU_RT(EventSynchronize)(e);
}

inline gpuError_t gpuEventElapsedTime(float *ms, gpuEvent_t start, gpuEvent_t stop) {
    return DMK_GPU_RT(EventElapsedTime)(ms, start, stop);
}

// Only the benchmark uses the profiler API. Some CUDA installations omit its header.
#if defined(DMK_GPU_BACKEND_HIP) || __has_include(<cuda_profiler_api.h>)
inline gpuError_t gpuProfilerStart() {
    return DMK_GPU_RT(ProfilerStart)();
}

inline gpuError_t gpuProfilerStop() {
    return DMK_GPU_RT(ProfilerStop)();
}
#else
inline gpuError_t gpuProfilerStart() { return cudaErrorNotSupported; }
inline gpuError_t gpuProfilerStop() { return cudaErrorNotSupported; }
#endif

} // namespace dmk::gpu

#undef DMK_GPU_RT
