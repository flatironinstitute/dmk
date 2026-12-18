#ifndef DMK_GPU_HELPERS_HPP
#define DMK_GPU_HELPERS_HPP

// Tiny utilities used by the GPU orchestrators. Header-only so each
// translation unit gets its own copies — no ODR concerns since everything is
// inline / template / static.

#include <gpu/runtime.hpp>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dmk::gpu::helpers {

#define DMK_CHECK_GPU(expr)                                                                                            \
    do {                                                                                                               \
        const ::dmk::gpu::gpuError_t _e = (expr);                                                                      \
        if (_e != ::dmk::gpu::gpuSuccess)                                                                              \
            throw std::runtime_error(std::string("GPU error: ") + ::dmk::gpu::gpuGetErrorString(_e));                  \
    } while (0)

inline void warn_on_gpu_error(gpuError_t err, const char *operation) noexcept {
    if (err != gpuSuccess) {
        const char *msg = gpuGetErrorString(err);
        std::fprintf(stderr, "DMK warning: %s failed (%d): %s\n", operation, static_cast<int>(err),
                     msg ? msg : "<unknown>");
    }
}

// Makes `device` current for the lifetime of the guard and restores the caller's device
// afterwards, so a DMK call never leaves the ambient device changed. Non-throwing: it runs
// in destructors, and the device id is range-checked at tree creation.
class ScopedDevice {
  public:
    explicit ScopedDevice(int device) noexcept {
        if (gpuGetDevice(&previous_) == gpuSuccess && device != previous_)
            restore_ = gpuSetDevice(device) == gpuSuccess;
    }
    ~ScopedDevice() {
        if (restore_)
            warn_on_gpu_error(gpuSetDevice(previous_), "gpuSetDevice");
    }
    ScopedDevice(const ScopedDevice &) = delete;
    ScopedDevice &operator=(const ScopedDevice &) = delete;

  private:
    int previous_ = 0;
    bool restore_ = false;
};

// Runtime-API launches record a fault here instead of returning it; call from an entry
// point that has already synced.
inline void check_device_errors(const char *where) {
    const gpuError_t err = gpuGetLastError();
    if (err != gpuSuccess)
        throw std::runtime_error(std::string("GPU error at ") + where + ": " + gpuGetErrorString(err));
}

// Allocate slabs with gpuMalloc so GPU-aware MPI can use them for direct transfers.
// Each slab serves one stream. A freed block is reused only in that stream's order.
// The caller must ensure other streams have finished using the block before freeing it.
// To avoid synchronizing the device, release idle slabs only on allocation failure.
// The pool is single-device and is not thread-safe.
struct DeviceBlock {
    char *p;
    std::size_t bytes;
    gpuStream_t stream;
    bool free;
    DeviceBlock *prev, *next; // neighbours in the same slab
};

// By (stream, size, address), so the first free block not below (stream, bytes) is the best fit.
struct DeviceFreeOrder {
    bool operator()(const DeviceBlock *a, const DeviceBlock *b) const {
        const auto key = [](const DeviceBlock *x) {
            return std::make_tuple(reinterpret_cast<std::uintptr_t>(x->stream), x->bytes,
                                   reinterpret_cast<std::uintptr_t>(x->p));
        };
        return key(a) < key(b);
    }
};

struct DevicePool {
    std::set<DeviceBlock *, DeviceFreeOrder> free;
    std::unordered_map<void *, DeviceBlock *> used;
};

// Never destroyed, so a static object that frees a block during exit cannot outlive it.
inline DevicePool &device_pool() {
    static auto &pool = *new DevicePool;
    return pool;
}

// The tag for allocations whose consumer stream is not known at the call site; no work runs on it.
inline gpuStream_t alloc_stream() {
    static gpuStream_t stream = [] {
        gpuStream_t s = nullptr;
        DMK_CHECK_GPU(gpuStreamCreateWithFlags(&s, gpuStreamNonBlocking));
        return s;
    }();
    return stream;
}

inline void pool_release_idle() {
    auto &free = device_pool().free;
    for (auto it = free.begin(); it != free.end();) {
        DeviceBlock *const b = *it;
        if (b->prev || b->next) {
            ++it;
            continue;
        }
        it = free.erase(it);
        warn_on_gpu_error(gpuFree(b->p), "gpuFree");
        delete b;
    }
}

inline void *pool_alloc(std::size_t bytes, gpuStream_t stream) {
    if (!bytes)
        return nullptr;
    constexpr std::size_t align = 512, slab_min = std::size_t(64) << 20, slab_align = std::size_t(2) << 20;
    bytes = (bytes + align - 1) / align * align;
    auto &pool = device_pool();
    DeviceBlock key{nullptr, bytes, stream, true, nullptr, nullptr};
    DeviceBlock *b = nullptr;
    if (const auto it = pool.free.lower_bound(&key); it != pool.free.end() && (*it)->stream == stream) {
        b = *it;
        pool.free.erase(it);
    } else {
        const std::size_t size = (std::max(bytes, slab_min) + slab_align - 1) / slab_align * slab_align;
        char *p = nullptr;
        if (gpuMalloc(&p, size) != gpuSuccess) {
            (void)gpuGetLastError(); // Clear the failed allocation before retrying.
            pool_release_idle();
            DMK_CHECK_GPU(gpuMalloc(&p, size));
        }
        b = new DeviceBlock{p, size, stream, true, nullptr, nullptr};
    }
    if (b->bytes > bytes) {
        auto *const rest = new DeviceBlock{b->p + bytes, b->bytes - bytes, stream, true, b, b->next};
        if (b->next)
            b->next->prev = rest;
        b->next = rest;
        b->bytes = bytes;
        pool.free.insert(rest);
    }
    b->free = false;
    pool.used.emplace(b->p, b);
    return b->p;
}

// Every untagged caller shares these blocks, so stream order never protects them: free one only once no
// stream still uses it.
inline void *pool_alloc(std::size_t bytes) { return pool_alloc(bytes, alloc_stream()); }

inline void pool_free(void *p) {
    if (!p)
        return;
    auto &pool = device_pool();
    const auto it = pool.used.find(p);
    assert(it != pool.used.end());
    DeviceBlock *b = it->second;
    pool.used.erase(it);
    b->free = true;
    if (DeviceBlock *const n = b->next; n && n->free) {
        pool.free.erase(n);
        b->bytes += n->bytes;
        b->next = n->next;
        if (b->next)
            b->next->prev = b;
        delete n;
    }
    if (DeviceBlock *const q = b->prev; q && q->free) {
        pool.free.erase(q);
        q->bytes += b->bytes;
        q->next = b->next;
        if (q->next)
            q->next->prev = q;
        delete b;
        b = q;
    }
    pool.free.insert(b);
}

// Page-locked host staging, pooled because page-locking a few megabytes costs far more
// than the transfer it serves.
inline std::vector<std::pair<void *, std::size_t>> &pinned_pool() {
    static std::vector<std::pair<void *, std::size_t>> pool;
    return pool;
}

inline std::pair<char *, std::size_t> pinned_alloc(std::size_t bytes) {
    auto &pool = pinned_pool();
    for (auto it = pool.begin(); it != pool.end(); ++it)
        if (it->second >= bytes) {
            const auto block = *it;
            pool.erase(it);
            return {static_cast<char *>(block.first), block.second};
        }
    void *p = nullptr;
    if (gpuMallocHost(&p, bytes) != gpuSuccess)
        return {nullptr, 0};
    return {static_cast<char *>(p), bytes};
}

inline void pinned_free(char *p, std::size_t bytes) {
    if (!p)
        return;
    // Tighter cap than the device pool: page-locked pages come out of the machine's pool, not the
    // card's.
    constexpr std::size_t retain_max = std::size_t(256) << 20;
    auto &pool = pinned_pool();
    std::size_t held = bytes;
    for (const auto &b : pool)
        held += b.second;
    if (held > retain_max) {
        warn_on_gpu_error(gpuFreeHost(p), "gpuFreeHost");
        return;
    }
    pool.emplace_back(p, bytes);
}

// Stream for caller-buffer uploads that should cross while other work runs. Non-blocking, so it
// never waits on the legacy stream; consumers wait on an event instead.
inline gpuStream_t upload_stream() {
    static gpuStream_t stream = [] {
        gpuStream_t s = nullptr;
        DMK_CHECK_GPU(gpuStreamCreateWithFlags(&s, gpuStreamNonBlocking));
        return s;
    }();
    return stream;
}

// The two streams every State runs its eval on. Process-wide, like the pool: a tree is a
// one-device object and creating a pair per tree was measurable in the build.
inline gpuStream_t direct_stream() {
    static gpuStream_t stream = [] {
        gpuStream_t s = nullptr;
        DMK_CHECK_GPU(gpuStreamCreateWithFlags(&s, gpuStreamNonBlocking));
        return s;
    }();
    return stream;
}
// Priority only biases which of the *ready* blocks the scheduler picks next; it never preempts. The
// near-field kernel's blocks would otherwise hold every SM until they tail off, starving the
// far-field chain for most of the eval even though it is enqueued at the same time.
inline gpuStream_t downward_stream() {
    static gpuStream_t stream = [] {
        gpuStream_t s = nullptr;
        int least = 0, greatest = 0;
        DMK_CHECK_GPU(gpuDeviceGetStreamPriorityRange(&least, &greatest));
        DMK_CHECK_GPU(gpuStreamCreateWithPriority(&s, gpuStreamNonBlocking, greatest));
        return s;
    }();
    return stream;
}

// RAII wrapper around a pooled device region. Move-only. Must not have static storage duration:
// the destructor frees, and a free from a static destructor reaches a GPU context that may
// already be gone. `resize()` is a
// no-op if the requested size matches what's already allocated, otherwise it
// frees and re-allocates (no realloc — caller's responsibility if old data
// matters).
template <typename T>
class DeviceBuffer {
  public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(std::size_t n) { resize(n); }
    ~DeviceBuffer() { reset(); }

    DeviceBuffer(DeviceBuffer &&o) noexcept : p_(o.p_), n_(o.n_), owned_(o.owned_) {
        o.p_ = nullptr;
        o.n_ = 0;
        o.owned_ = true;
    }
    DeviceBuffer &operator=(DeviceBuffer &&o) noexcept {
        if (this != &o) {
            reset();
            p_ = o.p_;
            n_ = o.n_;
            owned_ = o.owned_;
            o.p_ = nullptr;
            o.n_ = 0;
            o.owned_ = true;
        }
        return *this;
    }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    void resize(std::size_t n) {
        // An adopted region is someone else's, so a resize must allocate rather than reuse it,
        // even when the size already matches.
        if (n == n_ && owned_)
            return;
        reset();
        if (n) {
            p_ = static_cast<T *>(pool_alloc(n * sizeof(T)));
            n_ = n;
        }
    }

    // For a buffer used on one known stream: once freed, it is reused only in that stream's order.
    void resize(std::size_t n, gpuStream_t stream) {
        if (n == n_ && owned_)
            return;
        reset();
        if (n) {
            p_ = static_cast<T *>(pool_alloc(n * sizeof(T), stream));
            n_ = n;
        }
    }

    void reset() {
        if (p_ && owned_)
            pool_free(p_);
        p_ = nullptr;
        n_ = 0;
        owned_ = true;
    }

    // Point at device memory owned elsewhere, so `data()` and `size()` read as usual but nothing
    // is freed: the device tree owns its metadata and outlives the State that reads it.
    void adopt(const T *p, std::size_t n) {
        reset();
        p_ = const_cast<T *>(p);
        n_ = n;
        owned_ = false;
    }

    // `src` may be host or device memory: the copy direction is inferred from the pointer.
    void upload(const T *src, std::size_t n) {
        resize(n);
        if (n)
            DMK_CHECK_GPU(gpuMemcpy(p_, src, n * sizeof(T), gpuMemcpyDefault));
    }
    void upload_async(const T *src, std::size_t n, gpuStream_t stream) {
        resize(n, stream);
        if (n)
            DMK_CHECK_GPU(gpuMemcpyAsync(p_, src, n * sizeof(T), gpuMemcpyDefault, stream));
    }
    // Grow-only upload for reused scratch whose element count varies call-to-call
    // (e.g. per-launch arg arrays): grows the allocation to fit but never shrinks,
    // so a size that oscillates does not free/realloc every call.
    // size() reflects capacity after this, not the last upload's count.
    void upload_async_grow(const T *src, std::size_t n, gpuStream_t stream) {
        if (n > n_)
            resize(n, stream);
        if (n)
            DMK_CHECK_GPU(gpuMemcpyAsync(p_, src, n * sizeof(T), gpuMemcpyHostToDevice, stream));
    }
    void zero_async(gpuStream_t stream = 0) {
        if (n_)
            DMK_CHECK_GPU(gpuMemsetAsync(p_, 0, n_ * sizeof(T), stream));
    }

    T *data() { return p_; }
    const T *data() const { return p_; }
    std::size_t size() const { return n_; }
    std::size_t size_bytes() const { return n_ * sizeof(T); }
    explicit operator bool() const { return p_ != nullptr; }

  private:
    T *p_ = nullptr;
    std::size_t n_ = 0;
    bool owned_ = true; ///< false after adopt(): the region belongs to someone else
};

// RAII wrapper around a GPU stream. Default-constructed instance carries no
// stream (data() returns 0, the default-stream sentinel). Use the named
// factory to create an owned non-blocking stream.
class DeviceStream {
  public:
    DeviceStream() = default;
    ~DeviceStream() { reset(); }

    DeviceStream(DeviceStream &&o) noexcept : s_(o.s_) { o.s_ = nullptr; }
    DeviceStream &operator=(DeviceStream &&o) noexcept {
        if (this != &o) {
            reset();
            s_ = o.s_;
            o.s_ = nullptr;
        }
        return *this;
    }
    DeviceStream(const DeviceStream &) = delete;
    DeviceStream &operator=(const DeviceStream &) = delete;

    static DeviceStream non_blocking() {
        DeviceStream s;
        DMK_CHECK_GPU(gpuStreamCreateWithFlags(&s.s_, gpuStreamNonBlocking));
        return s;
    }

    // Priority only biases which of the *ready* blocks the scheduler picks next; it never preempts.
    static DeviceStream non_blocking_priority() {
        DeviceStream s;
        int least = 0, greatest = 0;
        DMK_CHECK_GPU(gpuDeviceGetStreamPriorityRange(&least, &greatest));
        DMK_CHECK_GPU(gpuStreamCreateWithPriority(&s.s_, gpuStreamNonBlocking, greatest));
        return s;
    }

    void sync() {
        if (s_)
            DMK_CHECK_GPU(gpuStreamSynchronize(s_));
    }

    void reset() {
        if (s_) {
            warn_on_gpu_error(gpuStreamDestroy(s_), "gpuStreamDestroy");
            s_ = nullptr;
        }
    }

    gpuStream_t get() const { return s_; }
    operator gpuStream_t() const { return s_; }

  private:
    gpuStream_t s_ = nullptr;
};

// RAII wrapper around a GPU event. Default-constructed = no event.
class DeviceEvent {
  public:
    DeviceEvent() = default;
    ~DeviceEvent() { reset(); }

    DeviceEvent(DeviceEvent &&o) noexcept : e_(o.e_) { o.e_ = nullptr; }
    DeviceEvent &operator=(DeviceEvent &&o) noexcept {
        if (this != &o) {
            reset();
            e_ = o.e_;
            o.e_ = nullptr;
        }
        return *this;
    }
    DeviceEvent(const DeviceEvent &) = delete;
    DeviceEvent &operator=(const DeviceEvent &) = delete;

    static DeviceEvent disable_timing() {
        DeviceEvent e;
        DMK_CHECK_GPU(gpuEventCreateWithFlags(&e.e_, gpuEventDisableTiming));
        return e;
    }

    void reset() {
        if (e_) {
            warn_on_gpu_error(gpuEventDestroy(e_), "gpuEventDestroy");
            e_ = nullptr;
        }
    }

    gpuEvent_t get() const { return e_; }
    operator gpuEvent_t() const { return e_; }

  private:
    gpuEvent_t e_ = nullptr;
};

// Typed complex used inside device kernels. ABI-compatible with float2/double2
// so reinterpret_cast'ing a Real* buffer of interleaved (re, im) pairs to
// complx<Real>* gives a single hardware vector load/store
template <typename Real>
struct alignas(2 * sizeof(Real)) complx {
    Real r;
    Real i;
};

template <typename Real>
__device__ __forceinline__ complx<Real> complx_zero() {
    return complx<Real>{Real{0}, Real{0}};
}

template <typename Real>
__device__ __forceinline__ complx<Real> complx_load(const Real *__restrict__ p) {
    return complx<Real>{p[0], p[1]};
}

template <typename Real>
__device__ __forceinline__ void complx_madd(complx<Real> &acc, const complx<Real> a, const complx<Real> b) {
    acc.r = fma(a.r, b.r, acc.r);
    acc.r = fma(-a.i, b.i, acc.r);
    acc.i = fma(a.r, b.i, acc.i);
    acc.i = fma(a.i, b.r, acc.i);
}

template <typename Real>
__device__ __forceinline__ Real complx_real_madd(Real acc, const complx<Real> a, const complx<Real> b) {
    acc = fma(a.r, b.r, acc);
    acc = fma(-a.i, b.i, acc);
    return acc;
}

template <typename SctlVec>
inline std::vector<int> sctl_int_vec_to_std(const SctlVec &v) {
    std::vector<int> out(v.Dim());
    for (std::size_t i = 0; i < out.size(); ++i)
        out[i] = v[i];
    return out;
}

// Download a device buffer and write it to disk in the SCTL binary layout
// (16-byte header + flat T data) used by DMKPtTree::dump. Caller creates dirs.
template <typename T>
inline void dump_device_buffer_to_file(const std::string &filepath, const T *d_ptr, std::size_t n) {
    if (!d_ptr || n == 0)
        return;
    std::vector<T> host(n);
    DMK_CHECK_GPU(gpuMemcpy(host.data(), d_ptr, n * sizeof(T), gpuMemcpyDeviceToHost));
    std::ofstream fout(filepath, std::ios::binary);
    const int64_t dimensions = 1;
    const uint64_t n_elems = n;
    fout.write(reinterpret_cast<const char *>(&dimensions), sizeof(int64_t));
    fout.write(reinterpret_cast<const char *>(&n_elems), sizeof(uint64_t));
    fout.write(reinterpret_cast<const char *>(host.data()), n * sizeof(T));
}

} // namespace dmk::gpu::helpers

#endif // DMK_GPU_HELPERS_HPP
