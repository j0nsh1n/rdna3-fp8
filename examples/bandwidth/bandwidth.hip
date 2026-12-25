// Device memory bandwidth on one GPU: a read-only pass (what a decode GEMV does with its weights) and a copy.
// Both use 16-byte loads in a grid-stride loop. Prints the median and best of the timed repetitions.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(x)                                                                              \
    do {                                                                                      \
        hipError_t e_ = (x);                                                                  \
        if (e_ != hipSuccess) {                                                               \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

// Start and read one timing. On Linux these are the plain event calls. On Windows hipEventElapsedTime can come out
// negative or too short, so the host clock times launch to completion there, launch overhead included.
#ifdef _WIN32
static std::chrono::steady_clock::time_point host_start;
#endif

static hipError_t timing_start(hipEvent_t t0) {
#ifdef _WIN32
    host_start = std::chrono::steady_clock::now();
#endif
    return hipEventRecord(t0);
}

static hipError_t timing_ms(float * ms, hipEvent_t t0, hipEvent_t t1) {
#ifdef _WIN32
    (void) t0;
    (void) t1;
    const hipError_t e = hipDeviceSynchronize();
    *ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - host_start).count();
    return e;
#else
    return hipEventElapsedTime(ms, t0, t1);
#endif
}

static void rig_timed_start() {
    std::printf("RIG mark=timed-start\n");
    std::fflush(stdout);
}

static void rig_timed_end() {
    std::printf("RIG mark=timed-end\n");
    std::fflush(stdout);
}

static void rig_metric(const char * name, double value, const char * unit) {
    std::printf("RIG metric=%s value=%.6g unit=%s\n", name, value, unit);
    std::fflush(stdout);
}

__global__ void read_kernel(const uint4 * __restrict__ src, size_t n, unsigned * __restrict__ sink, unsigned guard) {
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        uint4 v = src[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    // The host passes guard == 0, so this practically never writes; a runtime flag the compiler cannot
    // prove false keeps the loads from being removed with zero or random data alike.
    if (guard != 0 && acc == 0xdeadbeefu) {
        *sink = acc;
    }
}

__global__ void copy_kernel(const uint4 * __restrict__ src, uint4 * __restrict__ dst, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        dst[i] = src[i];
    }
}

static void report(const char * name, std::vector<float> ms, double bytes) {
    std::sort(ms.begin(), ms.end());
    const double med = ms[ms.size() / 2];
    const double best = ms.front();
    std::printf("%-5s bytes moved %.0f MiB  median %.3f ms = %.1f GB/s  best %.3f ms = %.1f GB/s\n", name,
                bytes / (1 << 20), med, bytes / (med * 1e6), best, bytes / (best * 1e6));
    char metric[64];
    std::snprintf(metric, sizeof(metric), "%s_gbps", name);
    rig_metric(metric, bytes / (med * 1e6), "GB/s");
    std::snprintf(metric, sizeof(metric), "%s_best_gbps", name);
    rig_metric(metric, bytes / (best * 1e6), "GB/s");
}

static void require_gfx1100() {
    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    if (std::strncmp(prop.gcnArchName, "gfx1100", 7) != 0) {
        std::fprintf(stderr, "device 0 is %s (%s), not the gfx1100 card; refusing to time the wrong GPU\n", prop.name, prop.gcnArchName);
        std::exit(3);
    }
}

static uint64_t splitmix64(uint64_t & state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

int main(int argc, char ** argv) {
    require_gfx1100();
    const size_t bytes = (argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1024ull) << 20;  // MiB per buffer
    const char * fill = argc > 2 ? argv[2] : "zero";
    const int reps = argc > 3 ? std::atoi(argv[3]) : 50;
    if ((std::strcmp(fill, "zero") != 0 && std::strcmp(fill, "random") != 0) || reps < 1 || bytes == 0) {
        std::fprintf(stderr, "usage: %s [MiB per buffer] [fill zero|random] [reps]\n", argv[0]);
        return 2;
    }
    const size_t n = bytes / sizeof(uint4);

    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("device %s (%s), %d CUs, buffer %zu MiB, %d reps\n", prop.name, prop.gcnArchName,
                prop.multiProcessorCount, bytes >> 20, reps);
    std::printf("fill %s\n", fill);

    uint4 *src, *dst;
    unsigned * sink;
    CHECK(hipMalloc(&src, bytes));
    CHECK(hipMalloc(&dst, bytes));
    CHECK(hipMalloc(&sink, sizeof(unsigned)));
    CHECK(hipMemset(dst, 0, bytes));
    if (std::strcmp(fill, "random") == 0) {
        // Fixed-seed splitmix64 on the host, in chunks; every 32-bit word is forced non-zero, so no
        // 16-byte word of src is all zero. A read-back copy is checked the same way before timing.
        const size_t chunk = std::min(bytes, (size_t) 16 << 20);
        const size_t words = chunk / sizeof(uint4);
        std::vector<uint4> stage(words);
        uint64_t state = 0x243f6a8885a308d3ull;
        for (size_t off = 0; off < bytes; off += chunk) {
            const size_t cur = std::min(chunk, bytes - off) / sizeof(uint4);
            for (size_t i = 0; i < cur; ++i) {
                const uint64_t a = splitmix64(state), b = splitmix64(state);
                uint32_t w[4] = {(uint32_t) a, (uint32_t) (a >> 32), (uint32_t) b, (uint32_t) (b >> 32)};
                for (int q = 0; q < 4; ++q) {
                    if (w[q] == 0) {
                        w[q] = 0x9e3779b9u;
                    }
                }
                stage[i] = make_uint4(w[0], w[1], w[2], w[3]);
            }
            CHECK(hipMemcpy(src + off / sizeof(uint4), stage.data(), cur * sizeof(uint4), hipMemcpyHostToDevice));
        }
        std::vector<uint4> back(words);
        for (size_t off = 0; off < bytes; off += chunk) {
            const size_t cur = std::min(chunk, bytes - off) / sizeof(uint4);
            CHECK(hipMemcpy(back.data(), src + off / sizeof(uint4), cur * sizeof(uint4), hipMemcpyDeviceToHost));
            for (size_t i = 0; i < cur; ++i) {
                const uint4 v = back[i];
                if ((v.x | v.y | v.z | v.w) == 0) {
                    std::fprintf(stderr, "random fill: 16-byte word %zu of src is all zero\n",
                                 off / sizeof(uint4) + i);
                    return 1;
                }
            }
        }
    } else {
        CHECK(hipMemset(src, 0, bytes));
    }

    const int block = 256;
    const int grid = prop.multiProcessorCount * 32;
    hipEvent_t t0, t1;
    CHECK(hipEventCreate(&t0));
    CHECK(hipEventCreate(&t1));

    auto time_it = [&](auto launch) {
        std::vector<float> ms;
        for (int i = 0; i < reps; ++i) {
            CHECK(timing_start(t0));
            launch();
            CHECK(hipEventRecord(t1));
            CHECK(hipEventSynchronize(t1));
            float m;
            CHECK(timing_ms(&m, t0, t1));
            ms.push_back(m);
        }
        return ms;
    };

    for (int i = 0; i < 5; ++i) {
        read_kernel<<<grid, block>>>(src, n, sink, 0);
        copy_kernel<<<grid, block>>>(src, dst, n);
    }
    CHECK(hipDeviceSynchronize());
    rig_timed_start();
    std::vector<float> read_ms = time_it([&] { read_kernel<<<grid, block>>>(src, n, sink, 0); });
    std::vector<float> copy_ms = time_it([&] { copy_kernel<<<grid, block>>>(src, dst, n); });
    rig_timed_end();
    report("read", read_ms, (double) bytes);
    report("copy", copy_ms, 2.0 * bytes);

    CHECK(hipFree(src));
    CHECK(hipFree(dst));
    CHECK(hipFree(sink));
    return 0;
}
