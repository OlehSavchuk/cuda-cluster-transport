#pragma once

#include <cmath>
#include <cstdint>
#include "backend/cuda_compat.cuh"

namespace transport {

// Stateless counter-based Philox4x32-10 PRNG
struct PhiloxRng {
    std::uint32_t ctr[4], key[2], out[4];
    int sub_idx;

    HD_INLINE PhiloxRng(std::uint64_t seed, std::uint64_t stream_hi,
                        std::uint64_t stream_lo, std::uint32_t draw_block = 0)
        : sub_idx(4) {
        key[0] = static_cast<std::uint32_t>(seed);
        key[1] = static_cast<std::uint32_t>(seed >> 32);
        ctr[0] = draw_block;
        ctr[1] = static_cast<std::uint32_t>(stream_lo);
        ctr[2] = static_cast<std::uint32_t>(stream_lo >> 32);
        ctr[3] = static_cast<std::uint32_t>(stream_hi ^ (stream_hi >> 32));
    }

    static HD_INLINE void mulhilo32(std::uint32_t a, std::uint32_t b, std::uint32_t& hi, std::uint32_t& lo) {
        const std::uint64_t prod = static_cast<std::uint64_t>(a) * static_cast<std::uint64_t>(b);
        lo = static_cast<std::uint32_t>(prod);
        hi = static_cast<std::uint32_t>(prod >> 32);
    }

    HD_INLINE void refill() {
        std::uint32_t c0 = ctr[0], c1 = ctr[1], c2 = ctr[2], c3 = ctr[3];
        std::uint32_t k0 = key[0], k1 = key[1];
#if defined(__CUDA_ARCH__)
        #pragma unroll
#endif
        for (int round = 0; round < 10; ++round) {
            std::uint32_t hi0, lo0, hi1, lo1;
            mulhilo32(0xD2511F53U, c0, hi0, lo0);
            mulhilo32(0xCD9E8D57U, c2, hi1, lo1);
            c0 = hi1 ^ c1 ^ k0; c1 = lo1;
            c2 = hi0 ^ c3 ^ k1; c3 = lo0;
            k0 += 0x9E3779B9U;  k1 += 0xBB67AE85U;
        }
        out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
        if (++ctr[0] == 0) ++ctr[1];
        sub_idx = 0;
    }

    HD_INLINE std::uint32_t next_u32() {
        if (sub_idx >= 4) refill();
        return out[sub_idx++];
    }

    HD_INLINE Real uniform_real() {
#if defined(TRANSPORT_SINGLE_PRECISION)
        return (static_cast<float>(next_u32() >> 8) + 0.5f) * (1.0f / 16777216.0f);
#else
        return uniform();
#endif
    }

    HD_INLINE double uniform() {
        const std::uint64_t hi = static_cast<std::uint64_t>(next_u32() >> 5);
        const std::uint64_t lo = static_cast<std::uint64_t>(next_u32() >> 6);
        return (static_cast<double>((hi << 26) | lo) + 0.5) * (1.0 / 9007199254740992.0);
    }

    HD_INLINE std::uint32_t uniform_int(std::uint32_t bound) {
        if (bound <= 1) return 0;
        std::uint64_t m = static_cast<std::uint64_t>(next_u32()) * static_cast<std::uint64_t>(bound);
        std::uint32_t l = static_cast<std::uint32_t>(m);
        if (l < bound) {
            const std::uint32_t t = (0U - bound) % bound;
            while (l < t) {
                m = static_cast<std::uint64_t>(next_u32()) * static_cast<std::uint64_t>(bound);
                l = static_cast<std::uint32_t>(m);
            }
        }
        return static_cast<std::uint32_t>(m >> 32);
    }

    HD_INLINE double normal() {
        const double u1 = uniform(), u2 = uniform();
        return ::sqrt(-2.0 * ::log(u1)) * ::cos(6.28318530717958647692 * u2);
    }
};

}  // namespace transport
