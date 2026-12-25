// A made-up card for link_probe and launch_gap. It stands in for the HIP runtime when scripts/rig/sim-check.sh builds the
// two programs with the PC's own compiler, and runs their kernels on the CPU against a made-up clock and link.
//
// THIS TESTS THE LOGIC, NOT THE HARDWARE: do the programs reach the right verdict, edge and exit code when the card's
// behaviour is known? It says nothing about how a real card, driver or link behaves, about the order of clock stamps in
// the compiled kernel (check_stamp_order.py does), or about real speeds.
//
// The card is set with environment variables:
//   SIM_SLEEP_US      quiet time after which the link sleeps, below 0 for never (1000)
//   SIM_WAKE_US       what the read that wakes it pays (232)
//   SIM_HOST_US       a read of the PC's memory with the link awake (1.4)     SIM_CARD_US  a read of card memory (0.6)
//   SIM_STRAY_US      other traffic on the link once per this time, 0 for none (0)
//   SIM_CLOCK_RATIO   speed of the PC's clock against the card's (1)
//   SIM_ARGS          where kernel arguments live: host or card (host)
//   SIM_LIVE          when a running kernel sees a change made by the PC: ok; stale, never; late, the launch starts after it
//   SIM_STALE_LAUNCH  the launch, counted from 1, that reads a wrong value
//   SIM_HOST_IS_CARD  the PC's memory is really card memory                   SIM_NO_HOST  none can be had
//   SIM_ARCH          name of the card's type (gfx1100)
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#define __global__
#define __device__
#define __forceinline__ inline
#define __clang_version__ "simulator"
#define HIP_VERSION_MAJOR 0
#define HIP_VERSION_MINOR 0
#define HIP_VERSION_PATCH 0
#define hipHostMallocCoherent 1
#define hipHostMallocMapped 2
#define HIP_SYMBOL(x) &x

enum hipError_t { hipSuccess, hipErrorOutOfMemory };
enum { hipMemcpyDeviceToHost, hipMemcpyHostToDevice };
enum { hipDeviceAttributeWallClockRate };
typedef void * hipEvent_t;
typedef void * hipStream_t;
struct uint4 { unsigned x, y, z, w; };
struct hipDeviceProp_t { char name[64]; char gcnArchName[64]; int multiProcessorCount; };
struct SimIndex { unsigned x; };
inline SimIndex threadIdx, blockIdx, blockDim, gridDim;
inline int warpSize = 32;

namespace sim {

inline std::string text(const char * name, const char * otherwise) {
    const char * v = std::getenv(name);
    return v ? v : otherwise;
}
inline double number(const char * name, double otherwise) {
    const char * v = std::getenv(name);
    return v ? std::atof(v) : otherwise;
}

// All times are in ticks of the card's clock, 10 ns.
inline const double kSleep = number("SIM_SLEEP_US", 1000) * 100, kWake = number("SIM_WAKE_US", 232) * 100;
inline const double kHostRead = number("SIM_HOST_US", 1.4) * 100, kCardRead = number("SIM_CARD_US", 0.6) * 100;
inline const double kStray = number("SIM_STRAY_US", 0) * 100, kClockRatio = number("SIM_CLOCK_RATIO", 1);
inline const double kStaleLaunch = number("SIM_STALE_LAUNCH", -1);
inline const bool kHostArgs = text("SIM_ARGS", "host") == "host", kHostIsCard = std::getenv("SIM_HOST_IS_CARD");
inline const std::string kLive = text("SIM_LIVE", "ok");

inline double card_time = 0, host_time = 1000;       // the wave that runs now; the PC
inline double launch_start = 0, card_free = 0;       // of the present launch; when the last one ended
inline double last_traffic = 0, args_arrive = 0;
inline bool args_asked = false;                      // the waves of a launch share one read of the arguments
inline int launches = 0;

inline double jitter() {  // 0.95 to 1.05, the same in every run
    static unsigned long long state = 1;
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return 0.95 + 0.1 * ((state >> 33) / 2147483648.0);
}

struct Block { size_t bytes; bool host; };
inline std::map<const char *, Block> blocks;
inline bool in_host_memory(const void * p) {
    auto it = blocks.upper_bound((const char *) p);
    if (it == blocks.begin()) return false;
    --it;
    return (const char *) p < it->first + it->second.bytes && it->second.host;
}

// What an access to the PC's memory at time t costs. It pays the wake-up when the link has been quiet for too long.
inline double cross_link(double t) {
    double seen = last_traffic;
    if (kStray > 0) seen = std::max(seen, std::floor(t / kStray) * kStray);
    const double cost = kHostRead * jitter() + (kSleep >= 0 && t - seen > kSleep ? kWake : 0);
    last_traffic = t + cost;
    return cost;
}

inline void wait_for_arguments() {
    if (!kHostArgs) return;
    if (!args_asked) args_arrive = card_time + cross_link(card_time);
    args_asked = true;
    card_time = std::max(card_time, args_arrive);
}

inline unsigned read(const unsigned * p) {
    unsigned v = *p;
    const bool host = in_host_memory(p);
    card_time += host ? cross_link(card_time) : kCardRead * jitter();
    if (host || kHostIsCard) {
        // link_probe changes a word of the form 0x100000nn to 0x200000nn while a kernel waits. Launches run at once
        // here, so the change is made here, for a read more than 30 ms into the launch.
        const bool before_change = (v & 0xffffff00u) == 0x10000000u;
        const bool seen = kLive == "late" || (kLive != "stale" && card_time - launch_start > 30e5);
        if (before_change && seen) v += 0x10000000u;
        if (launches == kStaleLaunch) v ^= 1;
    }
    return v;
}

// The kernels read card memory in bulk through this. 200 us for each wave's step make a launch of a few hundred us.
inline uint4 read4(const uint4 * p, size_t i) {
    card_time += 20000;
    return p[i];
}

// A pointer whose reads take time.
struct Pointer {
    const unsigned * p;
    explicit Pointer(const void * q) : p((const unsigned *) q) {}
    unsigned operator[](size_t i) const { return read(p + i); }
    unsigned operator*() const { return read(p); }
    Pointer & operator+=(size_t i) { p += i; return *this; }
};

template <class Pad> const unsigned * argument_block(const Pad & pad) {
    static Pad copy;
    copy = pad;
    blocks[(const char *) &copy] = {sizeof(copy), kHostArgs};
    return copy.w;
}

template <class Kernel> void launch(const char * name, int grid, int block, Kernel kernel) {
    ++launches;
    host_time += 300;
    const bool back_to_back = card_free > host_time;
    launch_start = back_to_back ? card_free + 1600 : host_time + 500;
    if (!back_to_back) last_traffic = launch_start;  // the PC has just rung the doorbell
    args_asked = false;
    gridDim.x = grid;
    blockDim.x = block;
    // One thread stands for its wave. Only fill needs them all, because each writes its own words.
    const int step = std::strcmp(name, "fill") == 0 ? 1 : warpSize;
    double end = launch_start;
    for (int b = 0; b < grid; ++b) {
        for (int t = 0; t < block; t += step) {
            blockIdx.x = b;
            threadIdx.x = t;
            card_time = launch_start + b % 64;
            kernel();
            end = std::max(end, card_time);
        }
    }
    card_free = end;
}

inline void wait_for_card() {
    host_time = std::max(host_time, card_free) + 800;
    last_traffic = std::max(last_traffic, card_free);
}

// The PC's clock, in the place of std::chrono::steady_clock.
struct Clock {
    using duration = std::chrono::nanoseconds;
    using rep = duration::rep;
    using period = duration::period;
    using time_point = std::chrono::time_point<std::chrono::steady_clock, duration>;
    static constexpr bool is_steady = true;
    static time_point now() {
        host_time += 20;
        return time_point(duration((long long) (host_time * 10 * kClockRatio)));
    }
};

}  // namespace sim

inline unsigned long long wall_clock64() {
    sim::card_time += 3;
    return (unsigned long long) sim::card_time;
}
template <class T> void atomicMin(T * p, T v) { *p = std::min(*p, v); }
template <class T> void atomicMax(T * p, T v) { *p = std::max(*p, v); }

inline const char * hipGetErrorString(hipError_t e) { return e == hipSuccess ? "ok" : "out of memory"; }
inline hipError_t hipGetLastError() { return hipSuccess; }
inline hipError_t hipRuntimeGetVersion(int * v) { *v = 1; return hipSuccess; }
inline hipError_t hipDeviceGetAttribute(int * v, int, int) { *v = 100000; return hipSuccess; }
inline hipError_t hipDeviceGetPCIBusId(char * id, int n, int) { std::snprintf(id, n, "0000:03:00.0"); return hipSuccess; }
inline hipError_t hipGetDeviceProperties(hipDeviceProp_t * p, int) {
    *p = {"Made-up card", "", 42};
    std::snprintf(p->gcnArchName, sizeof(p->gcnArchName), "%s", sim::text("SIM_ARCH", "gfx1100").c_str());
    return hipSuccess;
}

template <class T> hipError_t hipMalloc(T ** p, size_t n) {
    *p = (T *) std::calloc(n, 1);
    sim::blocks[(const char *) *p] = {n, false};
    return hipSuccess;
}
inline hipError_t hipHostMalloc(void ** p, size_t n, unsigned) {
    if (std::getenv("SIM_NO_HOST")) return hipErrorOutOfMemory;
    *p = std::calloc(n, 1);
    sim::blocks[(const char *) *p] = {n, !sim::kHostIsCard};
    return hipSuccess;
}
inline hipError_t hipHostGetDevicePointer(void ** d, void * p, unsigned) { *d = p; return hipSuccess; }
inline hipError_t hipFree(void * p) { sim::blocks.erase((const char *) p); std::free(p); return hipSuccess; }
inline hipError_t hipMemset(void * p, int v, size_t n) { std::memset(p, v, n); return hipSuccess; }
inline hipError_t hipMemcpy(void * to, const void * from, size_t n, int) {
    sim::wait_for_card();
    std::memcpy(to, from, n);
    return hipSuccess;
}
inline hipError_t hipGetSymbolAddress(void ** p, void * symbol) { *p = symbol; return hipSuccess; }
template <class T> hipError_t hipGetSymbolSize(size_t * n, T *) { *n = sizeof(T); return hipSuccess; }

inline hipError_t hipDeviceSynchronize() { sim::wait_for_card(); return hipSuccess; }
inline hipError_t hipStreamQuery(hipStream_t) { return hipSuccess; }
inline hipError_t hipEventCreate(hipEvent_t *) { return hipSuccess; }
inline hipError_t hipEventRecord(hipEvent_t) { return hipSuccess; }
