// The "--" form of launch_gap. Every wave of every launch records four stamps, one row per wave, with plain stores:
//   entry  before the wave needs any kernel argument
//   args   after its arguments have arrived
//   first  after its first memory read has returned (the same as args when it reads nothing)
//   end    after its last read
// Options (each takes a value):
//   --mode chain   one long launch, then --launches - 1 next launches, queued together (default)
//          sweep   chain of two for every spin from --from to --to in --step, shuffled
//          pause   the host stays quiet for a while, then one launch alone is timed on the host clock
//   --first spin|read       what the long launch does (default spin)       --spin US   its length (default 1100)
//   --next read|nobuf|noarg what each next launch does: read the buffer; read nothing but its one argument; or take no
//                           argument at all and read one word of card memory (default read)
//   --keep US               the spinning launch reads one word of host memory every US (default 0: never)
//   --launches N            2 to 4 (default 2)      --marker 1   an event between launches: a submission of its own on Windows
//   --mib N --reps N --from US --to US --step US    (defaults 512 30 960 1120 5)
//   --csv FILE  one line per launch and repeat      --waves FILE   every wave of the last repeat
//   --label TEXT            echoed (default: the environment variable PROBE_LABEL)
//   --allow gfx1201         for a rehearsal on that card
// Exit: 0 measured, 1 HIP error or wrong card, 2 usage, 3 --keep and no host memory the card can read, 4 wrong data.
#pragma once
#include "probe_common.h"

#include <chrono>
#include <string>

constexpr int kBlock = 256, kWavesPerBlock = kBlock / 32, kStamps = 4;
constexpr int kMaxLaunches = 4;
constexpr long kMaxSpinUs = 200000;  // Windows resets a card after 2 s; four launches may go in one submission
constexpr int kLongKeepLines = 131072, kKeepWords = 32;

__device__ __forceinline__ void put_stamps(u64 * stamps, u64 entry, u64 args, u64 first, u64 end) {
    if (threadIdx.x % 32 == 0) {
        u64 * s = stamps + (blockIdx.x * (size_t) kWavesPerBlock + threadIdx.x / 32) * kStamps;
        s[0] = entry;
        s[1] = args;
        s[2] = first;
        s[3] = end;
    }
}

// The read loop of read_kernel, with its first load taken out so that its arrival can be stamped. The stride is an
// argument: gridDim would add a hidden one, loaded at a place the compiler chooses. Needs n >= stride.
__global__ void next_read(const uint4 * __restrict__ src, size_t n, size_t stride, unsigned * __restrict__ sink,
                          unsigned guard, u64 * stamps) {
    const u64 entry = wall_clock64();
    asm volatile("" : : "s"(src), "s"(n), "s"(stride), "s"(sink), "s"(guard), "s"(stamps));
    const u64 args = now();
    size_t i = blockIdx.x * (size_t) kBlock + threadIdx.x;
    uint4 v = src[i];
    unsigned acc = arrived(v.x ^ v.y ^ v.z ^ v.w);
    const u64 first = now();
    for (i += stride; i < n; i += stride) {
        v = src[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    arrived(acc);
    put_stamps(stamps, entry, args, first, now());
    if (guard != 0 && acc == 0xdeadbeefu) {
        *sink = acc;
    }
}

__global__ void next_nobuf(u64 * stamps) {
    const u64 entry = wall_clock64();
    asm volatile("" : : "s"(stamps));
    const u64 args = now();
    put_stamps(stamps, entry, args, args, now());
}

// Card memory reached relative to the code, so this kernel never touches its argument block.
__device__ unsigned g_noarg_word[256];
__device__ u64 g_noarg_stamps[kStamps];

__global__ void next_noarg() {
    const u64 entry = wall_clock64();
    const unsigned v = arrived(*(GlobalWord) &g_noarg_word[128]);
    const u64 first = now();
    u64 * s = g_noarg_stamps;
    s[0] = entry;
    s[1] = entry;
    s[2] = first;
    s[3] = first + (v != 0);  // the word is zero
}

// One wave. keep: host memory, a fresh cache line for each touch.
__global__ void long_spin(u64 ticks, u64 keep_every, const unsigned * keep_, u64 * stamps) {
    const u64 entry = wall_clock64();
    asm volatile("" : : "s"(ticks), "s"(keep_every), "s"(keep_), "s"(stamps));
    GlobalWord keep = (GlobalWord) keep_;
    const u64 args = now();
    u64 t, touched = args;
    while ((t = now()) - entry < ticks) {
        if (keep_every != 0 && t - touched >= keep_every) {
            arrived(*keep);
            keep += kKeepWords;
            touched = now();
        }
    }
    put_stamps(stamps, entry, args, args, t);
}

// One launch of one repeat, in us. idle, gap: since the first entry and the last end of the launch before.
struct Shot {
    int point, rep, launch;
    double idle, gap, arg, first, span, late_arg;
    double raw[4];
};

struct ModeOptions {
    std::string mode = "chain", first = "spin", next = "read", csv, waves, label = default_label(), allow;
    long mib = 512, reps = 30, spin = 1100, from = 960, to = 1120, step = 5, keep = 0, launches = 2, marker = 0;
};

static ModeOptions parse_modes(int argc, char ** argv) {
    ModeOptions o;
    for (int i = 1; i < argc; i += 2) {
        const std::string k = argv[i];
        const char * v = i + 1 < argc ? argv[i + 1] : nullptr;
        bool known = true;
        if (v == nullptr) known = false;
        else if (k == "--mode") o.mode = v;
        else if (k == "--first") o.first = v;
        else if (k == "--next") o.next = v;
        else if (k == "--csv") o.csv = v;
        else if (k == "--waves") o.waves = v;
        else if (k == "--label") o.label = v;
        else if (k == "--allow") o.allow = v;
        else if (k == "--mib") o.mib = number(v);
        else if (k == "--reps") o.reps = number(v);
        else if (k == "--spin") o.spin = number(v);
        else if (k == "--from") o.from = number(v);
        else if (k == "--to") o.to = number(v);
        else if (k == "--step") o.step = number(v);
        else if (k == "--keep") o.keep = number(v);
        else if (k == "--launches") o.launches = number(v);
        else if (k == "--marker") o.marker = number(v);
        else known = false;
        if (!known) {
            std::fprintf(stderr, "bad option %s; see launch_gap_modes.h\n", k.c_str());
            std::exit(2);
        }
    }
    const bool ok = (o.mode == "chain" || o.mode == "sweep" || o.mode == "pause") && (o.first == "spin" || o.first == "read") &&
                    (o.next == "read" || o.next == "nobuf" || o.next == "noarg") && o.mib >= 16 && o.mib <= 8192 && o.reps >= 3 &&
                    o.spin >= 1 && o.spin <= kMaxSpinUs && o.from >= 1 && o.to >= o.from && o.to <= kMaxSpinUs && o.step >= 1 &&
                    o.launches >= 2 && o.launches <= kMaxLaunches && (o.keep == 0 || o.keep >= 20) &&
                    (o.keep == 0 || o.spin / o.keep < 10000) && !(o.mode == "sweep" && o.first == "read") &&
                    !(o.next == "noarg" && o.launches > 2);
    if (!ok) {
        std::fprintf(stderr, "bad options; see launch_gap_modes.h\n");
        std::exit(2);
    }
    return o;
}

static std::vector<double> column(const std::vector<Shot> & shots, int point, int launch, double Shot::*field) {
    std::vector<double> v;
    for (const Shot & s : shots) {
        if (s.point == point && s.launch == launch) v.push_back(s.*field);
    }
    return v;
}

// The rule of judge_step in link_probe.hip. base and top are the short and the long cases.
static double report_step(const char * what, const std::vector<double> & base, const std::vector<double> & top) {
    const double b = median(base), d = median(top) - b, noise = percentile(base, 0.9) - percentile(base, 0.1);
    const double limit = b + std::max(d / 2, 5.0), slow_top = share_over(top, limit), slow_base = share_over(base, limit);
    const char * verdict = "unclear";
    if (noise > 20) verdict = "noisy";
    else if (d >= std::max(5.0, 5 * noise) && slow_top >= 75 && slow_base <= 5) verdict = "present";
    else if (d < std::max(2.0, 2 * noise) && slow_top <= 5) verdict = "absent";
    std::printf("verdict %s %s: base %.2f us, noise %.2f us, step %.2f us, slow %.1f%% of long and %.1f%% of short\n", what,
                verdict, b, noise, d, slow_top, slow_base);
    rig_metric("base_us", b, "us");
    rig_metric("top_us", median(top), "us");
    rig_metric("step_us", d, "us");
    return limit;
}

static int modes_main(int argc, char ** argv) {
    const ModeOptions o = parse_modes(argc, argv);
    std::FILE * csv = o.csv.empty() ? nullptr : std::fopen(o.csv.c_str(), "w");
    std::FILE * waves = o.waves.empty() ? nullptr : std::fopen(o.waves.c_str(), "w");
    if ((!o.csv.empty() && csv == nullptr) || (!o.waves.empty() && waves == nullptr)) {
        std::fprintf(stderr, "cannot write the CSV files\n");
        return 2;
    }
    const hipDeviceProp_t prop = open_card(o.allow.c_str(), o.label.c_str());
    const size_t bytes = (size_t) o.mib << 20, n = bytes / sizeof(uint4);
    const int grid = prop.multiProcessorCount * 32;
    const size_t stride = (size_t) grid * kBlock, nwaves = (size_t) grid * kWavesPerBlock;
    if (n < stride) {
        std::fprintf(stderr, "--mib is too small for %d blocks\n", grid);
        return 2;
    }
    std::printf("mode %s first %s next %s mib %ld reps %ld spin %ld keep %ld launches %ld marker %ld blocks %d\n", o.mode.c_str(),
                o.first.c_str(), o.next.c_str(), o.mib, o.reps, o.spin, o.keep, o.launches, o.marker, grid);

    uint4 * src;
    unsigned *sink, *card;
    u64 * stamps;
    u64 * noarg;
    size_t noarg_bytes;
    unsigned * noarg_word;
    hipEvent_t event;
    const size_t host_bytes = (size_t) kLongKeepLines * kKeepWords * sizeof(unsigned);
    const HostBuffer host = o.keep != 0 ? host_buffer(host_bytes) : find_host_buffer(host_bytes);
    CHECK(hipMalloc(&src, bytes));
    CHECK(hipMalloc(&sink, sizeof(unsigned)));
    CHECK(hipMalloc(&card, 8192));
    CHECK(hipMalloc(&stamps, nwaves * kStamps * kMaxLaunches * sizeof(u64)));
    CHECK(hipGetSymbolAddress((void **) &noarg, HIP_SYMBOL(g_noarg_stamps)));
    CHECK(hipGetSymbolSize(&noarg_bytes, HIP_SYMBOL(g_noarg_stamps)));
    CHECK(hipGetSymbolAddress((void **) &noarg_word, HIP_SYMBOL(g_noarg_word)));
    CHECK(hipMemset(noarg_word, 0, 1024));
    CHECK(hipMemset(card, 0, 8192));
    CHECK(hipMemset(src, 0, bytes));
    CHECK(hipEventCreate(&event));
    if (host.cpu != nullptr) {
        std::memset(host.cpu, 0, host_bytes);
        report_args_place(host, card);
    } else {
        std::printf("args_in unknown (no host memory to compare with)\n");
    }

    // The points: one spin (chain), a list of spins (sweep) or a list of pauses (pause).
    std::vector<long> points;
    std::vector<int> base_points, top_points;
    if (o.mode == "chain") {
        points = {o.spin};
    } else {
        base_points = {0, 1};
        if (o.mode == "sweep") {
            points = {500, 900, 1500, 2000};
            top_points = {2, 3};
            for (long us = o.from; us <= o.to; us += o.step) points.push_back(us);
        } else {
            points = {100, 500, 2000, 5000, 900, 1000, 1100, 1500, 20000};
            top_points = {2, 3};
        }
    }

    using Clock = std::chrono::steady_clock;
    const int launches = o.mode == "pause" ? 1 : (int) o.launches;
    std::vector<Shot> shots;
    std::vector<std::vector<double>> host_us(points.size());
    std::vector<u64> raw(nwaves * kStamps * kMaxLaunches);
    std::vector<int> order(points.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = (int) i;
    u64 seed = 20261223;
    size_t keep_line = 0;
    auto next = [&](u64 * to) {
        if (o.next == "read") next_read<<<grid, kBlock>>>(src, n, stride, sink, 0, to);
        else if (o.next == "nobuf") next_nobuf<<<grid, kBlock>>>(to);
        else next_noarg<<<1, 1>>>();
    };

    rig_line("timed-start");
    for (int rep = -3; rep < o.reps; ++rep) {  // three warm-ups
        shuffle(order, seed);
        for (int p : order) {
            size_t count[kMaxLaunches];
            for (int l = 0; l < launches; ++l) count[l] = nwaves;
            Clock::time_point t0, t1;
            if (o.mode == "pause") {
                CHECK(hipDeviceSynchronize());
                const auto quiet_from = Clock::now();
                // Busy, not asleep: a sleeping CPU core would add its own wake-up.
                while (Clock::now() - quiet_from < std::chrono::microseconds(points[p])) {}
                t0 = Clock::now();
                next(stamps);
            } else {
                t0 = Clock::now();
                if (o.first == "read") {
                    next_read<<<grid, kBlock>>>(src, n, stride, sink, 0, stamps);
                } else {
                    const size_t touches = o.keep == 0 ? 0 : points[p] / o.keep + 1;
                    if (keep_line + touches > (size_t) kLongKeepLines) keep_line = 0;
                    long_spin<<<1, 32>>>(points[p] * 100ull, o.keep * 100ull, host.gpu + keep_line * kKeepWords, stamps);
                    keep_line += touches;
                    count[0] = 1;
                }
                for (int l = 1; l < launches; ++l) {
                    if (o.marker != 0) CHECK(hipEventRecord(event));
                    next(stamps + l * nwaves * kStamps);
                }
            }
            CHECK(hipGetLastError());
            CHECK(hipDeviceSynchronize());
            t1 = Clock::now();
            for (int l = 0; l < launches; ++l) {
                u64 * to = &raw[l * nwaves * kStamps];
                if (o.next == "noarg" && (l > 0 || o.mode == "pause")) {
                    count[l] = 1;
                    CHECK(hipMemcpy(to, noarg, noarg_bytes, hipMemcpyDeviceToHost));
                } else {
                    CHECK(hipMemcpy(to, stamps + l * nwaves * kStamps, count[l] * kStamps * sizeof(u64), hipMemcpyDeviceToHost));
                }
            }
            if (rep < 0) continue;
            host_us[p].push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            double last_entry = 0, last_end = 0;
            for (int l = 0; l < launches; ++l) {
                const u64 * w = &raw[l * nwaves * kStamps];
                u64 entry = ~0ull, args = ~0ull, first = ~0ull, end = 0, late = 0;
                for (size_t i = 0; i < count[l]; ++i) {
                    entry = std::min(entry, w[i * 4]);
                    args = std::min(args, w[i * 4 + 1]);
                    first = std::min(first, w[i * 4 + 2]);
                    end = std::max(end, w[i * 4 + 3]);
                }
                for (size_t i = 0; i < count[l]; ++i) {  // waves of the later rounds
                    if (w[i * 4] > args) late = std::max(late, w[i * 4 + 1] - w[i * 4]);
                }
                Shot s;
                s.point = p;
                s.rep = rep;
                s.launch = l;
                s.idle = l == 0 ? 0 : entry / 100.0 - last_entry;
                s.gap = l == 0 ? 0 : entry / 100.0 - last_end;
                s.arg = (args - entry) / 100.0;
                s.first = (first - args) / 100.0;
                s.span = (end - entry) / 100.0;
                s.late_arg = late / 100.0;
                s.raw[0] = entry / 100.0;
                s.raw[1] = args / 100.0;
                s.raw[2] = first / 100.0;
                s.raw[3] = end / 100.0;
                last_entry = s.raw[0];
                last_end = s.raw[3];
                shots.push_back(s);
            }
            if (waves != nullptr && rep == o.reps - 1 && p == order.back()) {
                std::fprintf(waves, "point_us,launch,wave,entry,args,first,end\n");
                for (int l = 0; l < launches; ++l) {
                    for (size_t i = 0; i < count[l]; ++i) {
                        const u64 * w = &raw[(l * nwaves + i) * kStamps];
                        std::fprintf(waves, "%ld,%d,%zu,%llu,%llu,%llu,%llu\n", points[p], l, i, w[0], w[1], w[2], w[3]);
                    }
                }
            }
        }
    }
    rig_line("timed-end");
    if (csv != nullptr) {
        std::fprintf(csv, "point_us,rep,launch,idle_us,gap_us,arg_us,first_us,span_us,late_arg_us,entry,args,first,end\n");
        for (const Shot & s : shots) {
            std::fprintf(csv, "%ld,%d,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n", points[s.point], s.rep, s.launch,
                         s.idle, s.gap, s.arg, s.first, s.span, s.late_arg, s.raw[0], s.raw[1], s.raw[2], s.raw[3]);
        }
    }
    if ((csv != nullptr && std::fclose(csv) != 0) || (waves != nullptr && std::fclose(waves) != 0)) {
        std::fprintf(stderr, "writing a CSV file failed\n");
        return 1;
    }

    if (o.mode == "chain") {
        std::printf("launch,idle_us,gap_us,arg_us,first_us,span_us,span_p10,span_p90,late_arg_us,GB/s\n");
        for (int l = 0; l < launches; ++l) {
            auto med = [&](double Shot::*f) { return median(column(shots, 0, l, f)); };
            const std::vector<double> span = column(shots, 0, l, &Shot::span);
            const bool reads = l == 0 ? o.first == "read" : o.next == "read";
            std::printf("%d,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.1f\n", l + 1, med(&Shot::idle), med(&Shot::gap),
                        med(&Shot::arg), med(&Shot::first), median(span), percentile(span, 0.1), percentile(span, 0.9),
                        med(&Shot::late_arg), reads ? bytes / (median(span) * 1e3) : 0.0);
        }
        static const char * const names[] = {"first", "second", "third", "fourth"};
        for (int l = 0; l < launches; ++l) {
            rig_metric((std::string(names[l]) + "_us").c_str(), median(column(shots, 0, l, &Shot::span)), "us");
        }
        rig_metric("gap_us", median(column(shots, 0, 1, &Shot::gap)), "us");
        // On Windows both launches may go in one submission, and a late start then shows in the gap: compare this sum.
        std::vector<double> both;
        for (const Shot & s : shots) {
            if (s.launch == 1) both.push_back(s.gap + s.span);
        }
        rig_metric("gap_second_us", median(both), "us");
        rig_metric("idle_us", median(column(shots, 0, 1, &Shot::idle)), "us");
        rig_metric("arg_us", median(column(shots, 0, 1, &Shot::arg)), "us");
        rig_metric("first_read_us", median(column(shots, 0, 1, &Shot::first)), "us");
        return 0;
    }

    auto values = [&](int p) { return o.mode == "pause" ? host_us[p] : column(shots, p, 1, &Shot::span); };
    auto pooled = [&](const std::vector<int> & ids) {
        std::vector<double> all;
        for (int p : ids) {
            const std::vector<double> v = values(p);
            all.insert(all.end(), v.begin(), v.end());
        }
        return all;
    };
    const double limit = report_step(o.mode == "pause" ? "host_time_after_pause" : "second_launch", pooled(base_points),
                                     pooled(top_points));
    std::printf("point_us,idle_us,n,min,p10,median,p90,max,slow_pct,gap_us,arg_us\n");
    const int l = o.mode == "pause" ? 0 : 1;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return points[a] < points[b]; });
    double edge = 0;
    for (int p : order) {
        const std::vector<double> v = values(p);
        const double idle = median(column(shots, p, l, &Shot::idle)), slow = share_over(v, limit);
        std::printf("%ld,%.2f,%zu,%.2f,%.2f,%.2f,%.2f,%.2f,%.1f,%.2f,%.2f\n", points[p], idle, v.size(), percentile(v, 0),
                    percentile(v, 0.1), median(v), percentile(v, 0.9), percentile(v, 1), slow,
                    median(column(shots, p, l, &Shot::gap)), median(column(shots, p, l, &Shot::arg)));
        edge = slow < 50 ? 0 : edge != 0 ? edge : o.mode == "pause" ? (double) points[p] : idle;
    }
    if (edge > 0) rig_metric("edge_us", edge, "us");
    return 0;
}
