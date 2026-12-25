// Where the time of one big read launch goes. The read kernel is the one in bandwidth.hip, plus clock stamps: each
// wave records s_memrealtime (100 MHz) when it starts and when it ends, so the span from the first wave's start to the
// last wave's end is the time the shader ran. Two launches run back to back in one stream after an idle moment.
// Prints, as medians:
//   first:  span of the first launch, and the read rate over it;
//   gap:    from the end of the first launch to the first wave of the second;
//   second: span of the second launch, and its read rate;
//   wall:   host clock per launch over 20 launches back to back and one sync, and the read rate it gives.
// With spin_us > 0 the first launch reads none of the buffer and only spins for spin_us, to test whether the run time
// of the launch before a read is what slows the read.
// Usage: launch_gap [MiB] [reps] [spin_us]   (defaults 1024 40 0)
//        launch_gap --mode chain|sweep|pause [options]   more stamps, more kinds of next launch, RIG lines: see
//        launch_gap_modes.h
#include "launch_gap_modes.h"

// clang 20 turns 64-bit atomicMin and atomicMax into compare-and-swap retry loops, which adds traffic to the timed
// launch. Later compilers pick the single instruction by themselves.
__device__ __forceinline__ void stamp_min(unsigned long long * p, unsigned long long v) {
#if defined(__HIP_DEVICE_COMPILE__) && __clang_major__ <= 20
    asm volatile("global_atomic_min_u64 %0, %1, %2" : : "v"(0), "v"(v), "s"(p) : "memory");
#else
    atomicMin(p, v);
#endif
}

__device__ __forceinline__ void stamp_max(unsigned long long * p, unsigned long long v) {
#if defined(__HIP_DEVICE_COMPILE__) && __clang_major__ <= 20
    asm volatile("global_atomic_max_u64 %0, %1, %2" : : "v"(0), "v"(v), "s"(p) : "memory");
#else
    atomicMax(p, v);
#endif
}

// t[slot] gets the earliest wave start, t[slot + 1] the latest wave end.
__global__ void read_kernel(const uint4 * __restrict__ src, size_t n, unsigned * __restrict__ sink, unsigned guard,
                            unsigned long long * t, int slot) {
    // Every wave stamps its own start: the waves of one block need not start together.
#if defined(__HIP_DEVICE_COMPILE__) && __clang_major__ <= 20
    // Left alone, clang 20 waits for t before it reads the clock. That hides a late argument from the stamp.
    const unsigned long long start = wall_clock64();
    asm volatile("" : : "s"(t), "s"(slot));
    if (threadIdx.x % warpSize == 0) {
        stamp_min(&t[slot], start);
    }
#else
    if (threadIdx.x % warpSize == 0) {
        stamp_min(&t[slot], wall_clock64());
    }
#endif
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        uint4 v = src[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (threadIdx.x % warpSize == 0) {
        stamp_max(&t[slot + 1], wall_clock64());
    }
    if (guard != 0 && acc == 0xdeadbeefu) {
        *sink = acc;
    }
}

// One block, so its waves run at once and the launch lasts about `ticks`.
__global__ void spin_kernel(unsigned long long ticks, unsigned long long * t) {
    const unsigned long long t0 = wall_clock64();
    while (wall_clock64() - t0 < ticks) {
    }
    if (threadIdx.x % warpSize == 0) {
        stamp_min(&t[0], t0);
        stamp_max(&t[1], wall_clock64());
    }
}

#ifdef _WIN32
constexpr long kLongestSpinUs = 100000;  // Windows resets a card that is busy for 2 s
#else
constexpr long kLongestSpinUs = 10000000;
#endif

int main(int argc, char ** argv) {
    if (argc > 1 && std::strncmp(argv[1], "--", 2) == 0) {
        return modes_main(argc, argv);
    }
    const size_t bytes = (argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1024ull) << 20;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 40;
    // Parsed strictly: a typo must not silently turn spin mode into read mode.
    char * end = nullptr;
    const long spin_us = argc > 3 ? std::strtol(argv[3], &end, 10) : 0;
    const bool spin_ok = argc <= 3 || (end != argv[3] && *end == '\0' && spin_us >= 0 && spin_us <= kLongestSpinUs);
    if (bytes == 0 || reps < 1 || !spin_ok) {
        std::fprintf(stderr, "usage: %s [MiB] [reps] [spin_us]\n", argv[0]);
        return 2;
    }
    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    if (std::strncmp(prop.gcnArchName, "gfx1100", 7) != 0) {
        std::fprintf(stderr, "needs gfx1100, found %s\n", prop.gcnArchName);
        return 1;
    }
    const size_t n = bytes / sizeof(uint4);
    const int block = 256;
    const int grid = prop.multiProcessorCount * 32;
    std::printf("device %s (%s), buffer %zu MiB, %d reps, first launch %s\n", prop.name, prop.gcnArchName, bytes >> 20,
                reps, spin_us > 0 ? "spins" : "reads");

    uint4 * src;
    unsigned * sink;
    unsigned long long * t;
    CHECK(hipMalloc(&src, bytes));
    CHECK(hipMalloc(&sink, sizeof(unsigned)));
    CHECK(hipMalloc(&t, 4 * sizeof(unsigned long long)));
    CHECK(hipMemset(src, 0, bytes));

    const unsigned long long init[4] = {~0ull, 0, ~0ull, 0};
    unsigned long long h[4];
    std::vector<double> first_us, gap_us, second_us;
    for (int r = 0; r < reps + 5; ++r) {
        CHECK(hipMemcpy(t, init, sizeof(init), hipMemcpyHostToDevice));
        if (spin_us > 0) {
            spin_kernel<<<1, block>>>((unsigned long long) spin_us * 100, t);
        } else {
            read_kernel<<<grid, block>>>(src, n, sink, 0, t, 0);
        }
        read_kernel<<<grid, block>>>(src, n, sink, 0, t, 2);
        CHECK(hipGetLastError());
        CHECK(hipDeviceSynchronize());
        CHECK(hipMemcpy(h, t, sizeof(h), hipMemcpyDeviceToHost));
        if (r >= 5) {  // the first five are warm-ups
            first_us.push_back((h[1] - h[0]) / 100.0);
            gap_us.push_back((h[2] - h[1]) / 100.0);
            second_us.push_back((h[3] - h[2]) / 100.0);
        }
    }

    std::vector<double> wall_us;
    for (int r = 0; r < 7; ++r) {
        CHECK(hipDeviceSynchronize());
        const auto a = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i) {
            read_kernel<<<grid, block>>>(src, n, sink, 0, t, 0);
        }
        CHECK(hipGetLastError());
        CHECK(hipDeviceSynchronize());
        wall_us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / 20);
    }

    const double first = median(first_us), gap = median(gap_us), second = median(second_us), wall = median(wall_us);
    if (spin_us > 0) {
        std::printf("first %.1f us (spin)", first);
    } else {
        std::printf("first %.1f us = %.1f GB/s", first, bytes / (first * 1e3));
    }
    std::printf("   gap %.1f us   second %.1f us = %.1f GB/s   wall %.1f us = %.1f GB/s\n", gap, second,
                bytes / (second * 1e3), wall, bytes / (wall * 1e3));
    return 0;
}
