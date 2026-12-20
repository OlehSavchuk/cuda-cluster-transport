#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <utility>
#include <vector>

#if defined(__CUDACC__)
#define TRANSPORT_HAS_CUDA 1
#include <cuda_runtime.h>
#define HD_INLINE __host__ __device__ __forceinline__
#define HD_FUNC __host__ __device__ inline
#define HD_NOINLINE __host__ __device__ __noinline__ inline
#else
#define TRANSPORT_HAS_CUDA 0
#define HD_INLINE inline
#define HD_FUNC inline
#define HD_NOINLINE inline
#endif

namespace transport {

#if defined(TRANSPORT_SINGLE_PRECISION)
using Real = float;
#else
using Real = double;
#endif

#if TRANSPORT_HAS_CUDA

#define CUDA_CHECK(expr)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (expr);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "CUDA error at %s:%d in %s: %s\n", __FILE__, __LINE__,  \
                         #expr, cudaGetErrorString(err__));                              \
            std::abort();                                                                \
        }                                                                                \
    } while (0)

inline void device_synchronize() { CUDA_CHECK(cudaDeviceSynchronize()); }

inline std::string backend_description() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return "CUDA (no active GPU)";
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    char buf[256];
    std::snprintf(buf, sizeof(buf), "CUDA GPU [%s, SM %d.%d, %.1f GB VRAM, %s]",
                  prop.name, prop.major, prop.minor,
                  static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0),
                  (sizeof(Real) == 4) ? "FP32 float" : "FP64 double");
    return std::string(buf);
}

#else

#define CUDA_CHECK(expr) ((void)(expr))

inline void device_synchronize() {}

inline std::string backend_description() {
    return (sizeof(Real) == 4) ? "Host C++17 [FP32 float]" : "Host C++17 [FP64 double]";
}

template <typename T>
inline T host_atomic_add(T* addr, T val) {
#if defined(__clang__) || defined(__GNUC__)
    return __atomic_fetch_add(addr, val, __ATOMIC_RELAXED);
#else
    T old = *addr; *addr += val; return old;
#endif
}

template <typename F, typename UInt>
inline F host_cas_add_fp(F* addr, F val) {
#if defined(__clang__) || defined(__GNUC__)
    auto* addr_u = reinterpret_cast<UInt*>(addr);
    UInt old_u = __atomic_load_n(addr_u, __ATOMIC_RELAXED), assumed;
    do {
        assumed = old_u;
        F old_v; std::memcpy(&old_v, &assumed, sizeof(F));
        F new_v = old_v + val;
        UInt new_u; std::memcpy(&new_u, &new_v, sizeof(F));
        old_u = __sync_val_compare_and_swap(addr_u, assumed, new_u);
    } while (assumed != old_u);
    F res; std::memcpy(&res, &old_u, sizeof(F));
    return res;
#else
    F old = *addr; *addr += val; return old;
#endif
}

inline void host_atomic_max_double(double* addr, double val) {
#if defined(__clang__) || defined(__GNUC__)
    auto* addr_u = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old_u = __atomic_load_n(addr_u, __ATOMIC_RELAXED);
    while (true) {
        double old_d; std::memcpy(&old_d, &old_u, sizeof(double));
        if (old_d >= val) break;
        unsigned long long new_u; std::memcpy(&new_u, &val, sizeof(double));
        unsigned long long prev = __sync_val_compare_and_swap(addr_u, old_u, new_u);
        if (prev == old_u) break;
        old_u = prev;
    }
#else
    if (val > *addr) *addr = val;
#endif
}

#endif  // TRANSPORT_HAS_CUDA

HD_INLINE int portable_atomic_add_int(int* addr, int val) {
#if defined(__CUDA_ARCH__)
    return atomicAdd(addr, val);
#elif !TRANSPORT_HAS_CUDA
    return host_atomic_add(addr, val);
#else
    int old = *addr; *addr += val; return old;
#endif
}

HD_INLINE unsigned long long portable_atomic_add_ull(unsigned long long* addr, unsigned long long val) {
#if defined(__CUDA_ARCH__)
    return atomicAdd(addr, val);
#elif !TRANSPORT_HAS_CUDA
    return host_atomic_add(addr, val);
#else
    unsigned long long old = *addr; *addr += val; return old;
#endif
}

HD_INLINE double portable_atomic_add_double(double* addr, double val) {
#if defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ >= 600
    return atomicAdd(addr, val);
#else
    auto* u = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *u, assumed;
    do {
        assumed = old;
        old = atomicCAS(u, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
    return __longlong_as_double(old);
#endif
#elif !TRANSPORT_HAS_CUDA
    return host_cas_add_fp<double, unsigned long long>(addr, val);
#else
    double old = *addr; *addr += val; return old;
#endif
}

HD_INLINE float portable_atomic_add_float(float* addr, float val) {
#if defined(__CUDA_ARCH__)
    return atomicAdd(addr, val);
#elif !TRANSPORT_HAS_CUDA
    return host_cas_add_fp<float, unsigned int>(addr, val);
#else
    float old = *addr; *addr += val; return old;
#endif
}

HD_INLINE Real portable_atomic_add_real(Real* addr, Real val) {
#if defined(TRANSPORT_SINGLE_PRECISION)
    return portable_atomic_add_float(addr, val);
#else
    return portable_atomic_add_double(addr, val);
#endif
}

HD_INLINE void portable_atomic_max_double(double* addr, double val) {
#if defined(__CUDA_ARCH__)
    auto* u = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *u;
    while (__longlong_as_double(old) < val) {
        unsigned long long assumed = old;
        old = atomicCAS(u, assumed, __double_as_longlong(val));
        if (old == assumed) break;
    }
#elif !TRANSPORT_HAS_CUDA
    host_atomic_max_double(addr, val);
#else
    if (val > *addr) *addr = val;
#endif
}

template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(std::size_t count) { resize(count); }
    ~DeviceBuffer() { release(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& o) noexcept
        : ptr_(std::exchange(o.ptr_, nullptr)),
          size_(std::exchange(o.size_, 0)),
          capacity_(std::exchange(o.capacity_, 0)) {}

    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        if (this != &o) {
            release();
            ptr_ = std::exchange(o.ptr_, nullptr);
            size_ = std::exchange(o.size_, 0);
            capacity_ = std::exchange(o.capacity_, 0);
        }
        return *this;
    }

    void resize(std::size_t count) {
        if (count > capacity_) {
            release();
#if TRANSPORT_HAS_CUDA
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr_), count * sizeof(T)));
#else
            ptr_ = static_cast<T*>(std::malloc(count * sizeof(T)));
            if (!ptr_ && count > 0) throw std::bad_alloc();
#endif
            capacity_ = count;
        }
        size_ = count;
    }

    void zero() {
        if (size_ == 0 || !ptr_) return;
#if TRANSPORT_HAS_CUDA
        CUDA_CHECK(cudaMemset(ptr_, 0, size_ * sizeof(T)));
#else
        std::memset(ptr_, 0, size_ * sizeof(T));
#endif
    }

    void copy_from_host(const T* src, std::size_t count) {
        resize(count);
        if (count == 0) return;
#if TRANSPORT_HAS_CUDA
        CUDA_CHECK(cudaMemcpy(ptr_, src, count * sizeof(T), cudaMemcpyHostToDevice));
#else
        std::memcpy(ptr_, src, count * sizeof(T));
#endif
    }

    void copy_from_host(const std::vector<T>& src) { copy_from_host(src.data(), src.size()); }

    void copy_to_host(T* dst, std::size_t count) const {
        if (count == 0) return;
#if TRANSPORT_HAS_CUDA
        CUDA_CHECK(cudaMemcpy(dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost));
#else
        std::memcpy(dst, ptr_, count * sizeof(T));
#endif
    }

    std::vector<T> to_vector() const {
        std::vector<T> out(size_);
        copy_to_host(out.data(), size_);
        return out;
    }

    void swap(DeviceBuffer& o) noexcept {
        std::swap(ptr_, o.ptr_);
        std::swap(size_, o.size_);
        std::swap(capacity_, o.capacity_);
    }

    T* data() { return ptr_; }
    const T* data() const { return ptr_; }
    std::size_t size() const { return size_; }

private:
    void release() {
        if (!ptr_) return;
#if TRANSPORT_HAS_CUDA
        cudaFree(ptr_);
#else
        std::free(ptr_);
#endif
        ptr_ = nullptr; size_ = 0; capacity_ = 0;
    }

    T* ptr_ = nullptr;
    std::size_t size_ = 0;
    std::size_t capacity_ = 0;
};

}  // namespace transport
