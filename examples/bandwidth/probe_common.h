// Shared by link_probe and launch_gap: clock stamps with a fixed order, the rig's output lines, the state header, and
// a test of where the runtime put the kernel arguments.
#pragma once
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

typedef unsigned long long u64;
typedef const volatile __attribute__((address_space(1))) unsigned * GlobalWord;  // global_load, never flat_load

#define CHECK(x)                                                                              \
    do {                                                                                      \
        hipError_t e_ = (x);                                                                  \
        if (e_ != hipSuccess) {                                                               \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

// The empty asm statements only name a register as used. The compiler must then wait for that value before it issues
// anything after the statement, so they fix the order of stamps and reads. check_stamp_order.py proves it per build.
__device__ __forceinline__ u64 now() {
    const u64 t = wall_clock64();
    asm volatile("" : : "s"(t));
    return t;
}

__device__ __forceinline__ unsigned arrived(unsigned v) {
    asm volatile("" : : "v"(v));
    return v;
}

// 384 bytes of padding by value. Nothing reads it except the timed loads below, so its later cache lines are cold.
struct ArgPad {
    unsigned w[96];
};

// out: ticks for one read of the argument block, of host memory and of card memory; then the three values read.
__global__ void where_args(ArgPad, const unsigned * host, const unsigned * card, unsigned * out) {
    asm volatile("" : : "s"(host), "s"(card), "s"(out));
    GlobalWord args = (GlobalWord) __builtin_amdgcn_kernarg_segment_ptr();
    GlobalWord h = (GlobalWord) host, c = (GlobalWord) card;
    arrived(h[0]);  // wakes the link, so the three reads below find it awake
    const u64 a = now();
    const unsigned va = arrived(args[32]);
    const u64 b = now();
    const unsigned vh = arrived(h[1024]);
    const u64 d = now();
    const unsigned vc = arrived(c[1024]);
    const u64 e = now();
    out[0] = (unsigned) (b - a);
    out[1] = (unsigned) (d - b);
    out[2] = (unsigned) (e - d);
    out[3] = va;
    out[4] = vh;
    out[5] = vc;
}

static double percentile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[std::min(v.size() - 1, (size_t) (p * v.size()))];
}

static double median(const std::vector<double> & v) { return percentile(v, 0.5); }

// The rig passes the environment on but takes a fixed command line, so a wrapper can name the case here.
static const char * default_label() {
    const char * v = std::getenv("PROBE_LABEL");
    return v ? v : "(none)";
}

static long number(const char * s) {
    char * end;
    const long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0' || v < 0 || v > 1000000) {
        std::fprintf(stderr, "bad number: %s\n", s);
        std::exit(2);
    }
    return v;
}

static double share_over(const std::vector<double> & v, double limit) {
    return 100.0 * std::count_if(v.begin(), v.end(), [&](double x) { return x > limit; }) / v.size();
}

static void rig_line(const char * mark) {
    std::printf("RIG mark=%s\n", mark);
    std::fflush(stdout);
}

static void rig_metric(const char * name, double value, const char * unit) {
    std::printf("RIG metric=%s value=%.6g unit=%s\n", name, value, unit);
    std::fflush(stdout);
}

// The same shuffle on every system; std::shuffle may differ between C++ libraries.
static void shuffle(std::vector<int> & v, u64 & seed) {
    for (size_t i = v.size(); i > 1; --i) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        std::swap(v[i - 1], v[(seed >> 33) % i]);
    }
}

// One piece of host memory, as the CPU and as the card address it.
struct HostBuffer {
    unsigned * cpu;
    const unsigned * gpu;
};

// cpu and gpu are null when the system cannot provide host memory that the card can read.
static HostBuffer find_host_buffer(size_t bytes) {
    unsigned * p = nullptr;
    void * dev = nullptr;
    const char * kind = "coherent";
    hipError_t e = hipHostMalloc((void **) &p, bytes, hipHostMallocCoherent | hipHostMallocMapped);
    if (e != hipSuccess) {
        kind = "default";
        e = hipHostMalloc((void **) &p, bytes, 0);
    }
    if (e == hipSuccess) {
        e = hipHostGetDevicePointer(&dev, p, 0);
    }
    if (e != hipSuccess || dev == nullptr) {
        std::fprintf(stderr, "no host memory the card can read: %s\n", hipGetErrorString(e));
        return {nullptr, nullptr};
    }
    std::printf("host_buffer %s %zu KiB\n", kind, bytes >> 10);
    return {p, (const unsigned *) dev};
}

static HostBuffer host_buffer(size_t bytes) {
    const HostBuffer host = find_host_buffer(bytes);
    if (host.cpu == nullptr) {
        std::exit(3);
    }
    return host;
}

// Checks the card, then prints everything a reader needs to know which case was run.
static hipDeviceProp_t open_card(const char * allow, const char * label) {
    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    if (std::strncmp(prop.gcnArchName, "gfx1100", 7) != 0 && std::strcmp(allow, "gfx1201") != 0) {
        std::fprintf(stderr, "needs gfx1100, found %s (--allow gfx1201 for a rehearsal)\n", prop.gcnArchName);
        std::exit(1);
    }
    if (std::strncmp(prop.gcnArchName, "gfx1100", 7) != 0 && std::strncmp(prop.gcnArchName, "gfx1201", 7) != 0) {
        std::fprintf(stderr, "needs gfx1100 or gfx1201, found %s\n", prop.gcnArchName);
        std::exit(1);
    }
    int runtime = 0, khz = 0;
    char bus[32] = "unknown";
    CHECK(hipRuntimeGetVersion(&runtime));
    if (hipDeviceGetPCIBusId(bus, sizeof(bus), 0) != hipSuccess) {
        std::strcpy(bus, "unknown");
    }
    if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0) != hipSuccess) {
        khz = 0;
    }
    std::printf("device %s (%s) pci %s cus %d\n", prop.name, prop.gcnArchName, bus, prop.multiProcessorCount);
    std::printf("runtime %d headers %d.%d.%d compiler %s\n", runtime, HIP_VERSION_MAJOR, HIP_VERSION_MINOR,
                HIP_VERSION_PATCH, __clang_version__);
    std::printf("clock_khz %d (0 = not reported)\n", khz);
    std::printf("label %s\n", label);
    for (const char * name : {"HIP_FORCE_DEV_KERNARG", "DEBUG_CLR_KERNARG_HDP_FLUSH_WA", "HIP_VISIBLE_DEVICES",
                              "ROCR_VISIBLE_DEVICES", "HIP_LAUNCH_BLOCKING", "HSA_ENABLE_INTERRUPT", "AMD_OPT_FLUSH",
                              "GPU_FLUSH_ON_EXECUTION", "AMD_LOG_LEVEL"}) {
        const char * v = std::getenv(name);
        std::printf("env %s=%s\n", name, v ? v : "(unset)");
    }
    if (khz != 0 && khz != 100000) {
        std::fprintf(stderr, "warning: the runtime reports a %d kHz clock; times below assume 100000\n", khz);
    }
    return prop;
}

// Prints "args_in host|card|unclear". Uses words 0 and 1024 of host and card.
static void report_args_place(HostBuffer host, const unsigned * card) {
    unsigned * out;
    CHECK(hipMalloc(&out, 6 * sizeof(unsigned)));
    unsigned card_word;
    CHECK(hipMemcpy(&card_word, card + 1024, sizeof(card_word), hipMemcpyDeviceToHost));
    std::vector<double> a, h, c;
    for (unsigned r = 0; r < 25; ++r) {
        ArgPad pad;
        for (unsigned i = 0; i < 96; ++i) {
            pad.w[i] = r * 1000 + i;
        }
        host.cpu[1024] = r + 7;
        where_args<<<1, 1>>>(pad, host.gpu, card, out);
        CHECK(hipGetLastError());
        CHECK(hipDeviceSynchronize());
        unsigned o[6];
        CHECK(hipMemcpy(o, out, sizeof(o), hipMemcpyDeviceToHost));
        if (o[3] != r * 1000 + 32 || o[4] != r + 7 || o[5] != card_word) {
            std::fprintf(stderr, "args_in check read stale or wrong data in launch %u\n", r);
            std::exit(4);
        }
        if (r >= 5) {
            a.push_back(o[0] / 100.0);
            h.push_back(o[1] / 100.0);
            c.push_back(o[2] / 100.0);
        }
    }
    CHECK(hipFree(out));
    const double ma = median(a), mh = median(h), mc = median(c);
    const char * place = "unclear";
    if (mh >= 1.5 * mc) {
        place = ma > std::sqrt(mh * mc) ? "host" : "card";
    }
    std::printf("args_in %s (one read: arguments %.2f us, host memory %.2f us, card memory %.2f us)\n", place, ma, mh, mc);
}
