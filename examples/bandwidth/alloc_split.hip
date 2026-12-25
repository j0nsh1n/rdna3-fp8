// Read bandwidth of the same total size held in one allocation or split into several. The read kernel is the one in
// bandwidth.hip; each timing launches it once per allocation, back to back. Prints the median and best.
// Usage: alloc_split [total MiB] [allocations] [reps]   (defaults 1024 1 100)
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

__global__ void read_kernel(const uint4 * __restrict__ src, size_t n, unsigned * __restrict__ sink, unsigned guard) {
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        uint4 v = src[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    // The host passes guard == 0; the compiler cannot prove that, so the loads stay.
    if (guard != 0 && acc == 0xdeadbeefu) {
        *sink = acc;
    }
}

int main(int argc, char ** argv) {
    const size_t total = (argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1024ull) << 20;
    const int k = argc > 2 ? std::atoi(argv[2]) : 1;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 100;
    if (k < 1 || reps < 1 || total == 0 || total % ((size_t) k * 16) != 0) {
        std::fprintf(stderr, "usage: %s [total MiB] [allocations, dividing the total into 16-byte multiples] [reps]\n", argv[0]);
        return 2;
    }
    const size_t chunk = total / k;

    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    if (std::strncmp(prop.gcnArchName, "gfx1100", 7) != 0) {
        std::fprintf(stderr, "needs gfx1100, found %s\n", prop.gcnArchName);
        return 1;
    }
    std::printf("device %s (%s), total %zu MiB in %d allocations of %zu MiB, %d reps\n", prop.name, prop.gcnArchName,
                total >> 20, k, chunk >> 20, reps);

    std::vector<uint4 *> bufs(k);
    for (auto & b : bufs) {
        CHECK(hipMalloc(&b, chunk));
        CHECK(hipMemset(b, 0, chunk));
    }
    unsigned * sink;
    CHECK(hipMalloc(&sink, sizeof(unsigned)));
    const int grid = prop.multiProcessorCount * 32;
    auto run = [&] {
        for (auto * p : bufs) {
            read_kernel<<<grid, 256>>>(p, chunk / sizeof(uint4), sink, 0);
        }
    };

    hipEvent_t t0, t1;
    CHECK(hipEventCreate(&t0));
    CHECK(hipEventCreate(&t1));
    for (int i = 0; i < 5; ++i) {
        run();
    }
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());

    std::printf("RIG mark=timed-start\n");
    std::fflush(stdout);
    std::vector<float> ms;
    for (int i = 0; i < reps; ++i) {
        CHECK(timing_start(t0));
        run();
        CHECK(hipGetLastError());
        CHECK(hipEventRecord(t1));
        CHECK(hipEventSynchronize(t1));
        float m;
        CHECK(timing_ms(&m, t0, t1));
        ms.push_back(m);
    }
    std::printf("RIG mark=timed-end\n");
    std::fflush(stdout);

    std::sort(ms.begin(), ms.end());
    const double med = ms[ms.size() / 2], best = ms.front();
    std::printf("read  median %.3f ms = %.1f GB/s  best %.3f ms = %.1f GB/s\n", med, total / (med * 1e6), best,
                total / (best * 1e6));
    std::printf("RIG metric=read_gbps value=%.6g unit=GB/s\n", total / (med * 1e6));
    std::fflush(stdout);
    return 0;
}
