// Does the card's path to the PC's memory fall asleep when it is quiet, and what does the next read pay? One wave waits
// without touching memory, then times one read, many times in one launch. No launch boundary, kernel argument, event or
// signal lies between a wait and its read, so neither the runtime nor the launch queue can cause a step.
//
// All timed reads of one launch lie in one 4 KiB page that the launch has already touched, so no address lookup is
// mixed in, and each one takes a cache line not read before in that launch. Host memory uses the same page every time
// and gets new values before every launch; card memory uses a new page for every launch, outside what the card's caches
// can still hold. The program checks every value, and that a change made by the PC during a launch is seen. It warns
// when a host read is hardly slower than a card read with the path awake. A second read, on the next line, follows each
// timed read at once: it shows the price of a read with the path awake.
//
// Usage: link_probe [--mode step|edge|long] [--samples N] [--idles A,B,...] [--target host|card|both]
//                   [--keep US] [--keep-in host|card] [--from US --to US --step US] [--csv FILE] [--label TEXT]
//                   [--allow gfx1201]
//   step  waits on both sides of 1 ms, from host and card memory, plus rows that keep the path awake (default)
//   edge  waits from --from to --to in --step (defaults 940 1120 5), host memory, plus the six waits of the verdict
//   long  waits from 0 to 600 ms, host memory, for a timer of unknown length; above 20 ms one read per launch
//   --keep US  read --keep-in memory every US while waiting (in every row)
// The label can also come from the environment variable PROBE_LABEL.
// Exit: 0 measured, 1 HIP error or wrong card, 2 usage, 3 no host memory the card can read, 4 wrong data, 5 clock,
//       6 nothing shows that host reads came from the PC: they are not slower than card reads, no step was found, and no
//         launch saw a change made by the PC.
#include "probe_common.h"

#include <chrono>
#include <string>

constexpr int kLineWords = 32;                 // 128 bytes, one L2 line
constexpr int kPageWords = 1024;               // 4 KiB
constexpr int kMaxReads = kPageWords / kLineWords / 2;  // pairs per launch; the first pair touches the page and is dropped
constexpr int kSettleUs = 2000;                // wait before that first pair: the host has gone quiet by then
constexpr int kKeepLines = 131072;             // 16 MiB, more than the card's L2, so a second lap is cold again
constexpr int kLaunchUs = 250000;              // most waiting in one launch of several reads
constexpr int kMaxIdleUs = 600000;             // longest single wait: Windows resets a card after 2 s
constexpr int kOneReadUs = 20000;              // above this, one timed read per launch
constexpr size_t kCardBytes = 512ull << 20;    // filled in order, used from the start, so used lines left the caches
constexpr size_t kCardPages = (kCardBytes / 2) / (kPageWords * sizeof(unsigned));  // the other half: keep-awake lines
constexpr double kHostOverCard = 1.2;          // least ratio of a host read to a card read with the path awake

struct Sample {
    unsigned wait, quiet, first, again, first_value, again_value;  // ticks of 10 ns, then the values read
};

__global__ void fill(unsigned * p, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        p[i] = (unsigned) i * 2654435761u;
    }
}

__global__ void wait_then_read(const unsigned * page_, const unsigned * keep_, u64 settle, u64 idle, u64 keep_every,
                               int reads, Sample * out) {
    // All arguments first: one that arrived later would cross the link inside a wait.
    asm volatile("" : : "s"(page_), "s"(keep_), "s"(settle), "s"(idle), "s"(keep_every), "s"(reads), "s"(out));
    GlobalWord line = (GlobalWord) page_, keep = (GlobalWord) keep_;
    u64 wait = settle, start = now();
    for (int i = 0; i < reads; ++i) {
        u64 touched = start, t;
        while ((t = now()) - start < wait) {
            if (keep_every != 0 && t - touched >= keep_every) {
                arrived(*keep);
                keep += kLineWords;
                touched = now();
            }
        }
        const u64 a = now();
        const unsigned v0 = arrived(line[0]);
        const u64 b = now();
        const unsigned v1 = arrived(line[kLineWords]);
        const u64 c = now();
        line += 2 * kLineWords;
        out[i] = {(unsigned) (a - start), (unsigned) (a - touched), (unsigned) (b - a), (unsigned) (c - b), v0, v1};
        start = c;
        wait = idle;
    }
}

struct Row {
    bool host;      // timed read: host memory or card memory
    int idle, keep;  // us
    bool keep_host;
    const char * group;  // short, base, top, edge, awake, control, card_awake
    int want;
    std::vector<double> first, again, quiet;
};

static std::vector<double> pool(const std::vector<Row> & rows, bool host, const char * group) {
    std::vector<double> all;
    for (const Row & r : rows) {
        if (r.host == host && std::strcmp(r.group, group) == 0) {
            all.insert(all.end(), r.first.begin(), r.first.end());
        }
    }
    return all;
}

// Reads in the next launch of a row that still wants `want` of them, the dropped first pair included.
static int reads_for(int idle, int want) {
    return idle > kOneReadUs ? 2 : std::min({want + 1, kMaxReads, 1 + kLaunchUs / (idle + 300)});
}

static size_t touches_for(const Row & r, int reads) {
    return r.keep == 0 ? 0 : kSettleUs / r.keep + 1 + (size_t) (reads - 1) * (r.idle / r.keep + 1);
}

static void write_page(const HostBuffer & host, unsigned salt) {
    for (int i = 0; i < 2 * kMaxReads; ++i) {
        host.cpu[(size_t) i * kLineWords] = salt + i;
    }
}

// The PC changes the values while a launch is waiting. A launch that saw the old value first and the new one later
// read the PC's memory at that moment, not a copy. False when no launch started in time to tell.
static bool check_live(const HostBuffer & host, Sample * out) {
    using Clock = std::chrono::steady_clock;
    const unsigned before = 0x10000000u, after = 0x20000000u;
    for (int attempt = 0; attempt < 3; ++attempt) {
        write_page(host, before);
        const auto start = Clock::now();
        wait_then_read<<<1, 1>>>(host.gpu, host.gpu, kSettleUs * 100ull, 50000 * 100ull, 0ull, 2, out);
        CHECK(hipGetLastError());
        (void) hipStreamQuery(nullptr);  // Windows holds a launch back until something asks about the stream
        while (Clock::now() - start < std::chrono::milliseconds(20)) {}
        write_page(host, after);
        const bool in_time = Clock::now() - start < std::chrono::milliseconds(45);
        CHECK(hipDeviceSynchronize());
        Sample s[2];
        CHECK(hipMemcpy(s, out, sizeof(s), hipMemcpyDeviceToHost));
        if (s[0].first_value != before || !in_time) {
            continue;  // the launch started late, or this process was held up: says nothing
        }
        if (s[1].first_value != after + 2) {
            std::fprintf(stderr, "a change made by the PC during a launch was not seen: host reads are answered by a copy\n");
            std::exit(4);
        }
        std::printf("host_live yes (a change made by the PC during a launch was seen)\n");
        return true;
    }
    std::printf("host_live unproven (no launch started in time)\n");
    return false;
}

struct Verdict {
    const char * word;
    double base, top, limit, slow_pct;  // slow_pct: slow reads among the long waits
};

// Waits on both sides of 1 ms.
static Verdict judge_step(const std::vector<Row> & rows, double awake) {
    const std::vector<double> base = pool(rows, true, "base"), top = pool(rows, true, "top");
    const double b = median(base), noise = percentile(base, 0.9) - percentile(base, 0.1), d = median(top) - b;
    const double limit = b + std::max(d / 2, 5.0), slow_top = share_over(top, limit), slow_base = share_over(base, limit);
    Verdict v = {"unclear", b, median(top), limit, slow_top};
    if (awake > 0 && b >= 3 * awake && b >= awake + 2) v.word = "early";
    else if (noise > 20) v.word = "noisy";
    else if (d >= std::max(5.0, 5 * noise) && slow_top >= 75 && slow_base <= 5) v.word = "present";
    else if (d < std::max(2.0, 2 * noise) && slow_top <= 5) v.word = "absent";
    std::printf("verdict host_step %s: base %.2f us, noise %.2f us, step %.2f us, slow %.1f%% of long waits and %.1f%% of "
                "short\n", v.word, b, noise, d, slow_top, slow_base);
    if (std::strcmp(v.word, "early") == 0) {
        std::printf("reads are slow after 100 to 900 us already (%.2f us at once): the timer is shorter\n", awake);
    }
    if (std::strcmp(v.word, "present") != 0) {
        std::printf("if the link should sleep, run --mode long: it finds timers up to 600 ms, these waits only one near 1 ms\n");
    }
    return v;
}

// Any wait up to 600 ms may hold the step, and other traffic can hide a long one, so each row is judged alone.
static Verdict judge_long(const std::vector<const Row *> & by_idle, double awake) {
    Verdict v = {"unclear", awake, awake, std::max(3 * awake, awake + 2), 0};
    int slow_rows = 0, rows_from_first = 0;
    size_t slow_reads = 0, reads = 0;
    for (const Row * r : by_idle) {
        const double m = median(r->first);
        const bool slow = m > v.limit;
        slow_rows += slow;
        rows_from_first += slow_rows > 0;
        slow_reads += std::count_if(r->first.begin(), r->first.end(), [&](double x) { return x > v.limit; });
        reads += r->first.size();
        v.top = std::max(v.top, m);
        if (m == v.top) v.slow_pct = share_over(r->first, v.limit);
    }
    if (slow_rows >= 2 && 2 * slow_rows >= rows_from_first) v.word = "present";
    else if (slow_rows == 0 && slow_reads * 20 <= reads) v.word = "absent";
    std::printf("verdict host_step %s: %.2f us at once, slowest wait %.2f us, %d of %zu waits slow\n", v.word, awake, v.top,
                slow_rows, by_idle.size());
    return v;
}

int main(int argc, char ** argv) {
    std::string mode = "step", target = "", allow = "", label = default_label(), idles = "", csv_path = "";
    long samples = 0, keep = 0, from = 940, to = 1120, step = 5;
    bool keep_host = true;
    for (int i = 1; i < argc; i += 2) {
        const std::string k = argv[i];
        if (i + 1 >= argc) {
            std::fprintf(stderr, "%s needs a value; see the top of link_probe.hip\n", k.c_str());
            return 2;
        }
        const char * v = argv[i + 1];
        if (k == "--mode") mode = v;
        else if (k == "--samples") samples = number(v);
        else if (k == "--idles") idles = v;
        else if (k == "--target") target = v;
        else if (k == "--keep") keep = number(v);
        else if (k == "--keep-in" && (std::strcmp(v, "host") == 0 || std::strcmp(v, "card") == 0)) keep_host = v[0] == 'h';
        else if (k == "--from") from = number(v);
        else if (k == "--to") to = number(v);
        else if (k == "--step") step = number(v);
        else if (k == "--csv") csv_path = v;
        else if (k == "--label") label = v;
        else if (k == "--allow") allow = v;
        else {
            std::fprintf(stderr, "bad option %s %s; see the top of link_probe.hip\n", k.c_str(), v);
            return 2;
        }
    }
    if ((mode != "step" && mode != "edge" && mode != "long") || step < 1 || to < from || (mode == "long" && idles != "") ||
        (target != "" && target != "host" && target != "card" && target != "both") || (keep != 0 && keep < 20)) {
        std::fprintf(stderr, "bad options; see the top of link_probe.hip\n");
        return 2;
    }
    if (target == "") target = mode == "step" ? "both" : "host";

    std::vector<Row> rows;
    auto add = [&](long idle, const char * group) {
        const long want = samples != 0 ? samples : mode == "edge" ? 200 : mode == "step" ? 60 : idle > 25000 ? 5 : 20;
        for (bool host : {true, false}) {
            if (target == "both" || (target == "host") == host || (!host && std::strcmp(group, "short") == 0)) {
                rows.push_back({host, (int) idle, (int) keep, keep_host, group, (int) want, {}, {}, {}});
            }
        }
    };
    // No wait at all: the true baseline, because a timer may be only a few us long. Reads of both memories, to compare
    // their cost with the path awake.
    add(0, "short");
    if (idles != "") {
        for (size_t p = 0; p < idles.size();) {
            const size_t q = std::min(idles.find(',', p), idles.size());
            const long us = number(idles.substr(p, q - p).c_str());
            add(us, us >= 1500 ? "top" : us >= 100 && us <= 900 ? "base" : "edge");
            p = q + 1;
        }
    } else if (mode == "long") {
        for (int us : {1, 2, 5, 10, 20, 50, 100, 200, 500, 800, 900, 1000, 1100, 1300, 2000, 3000, 3800, 4300, 6000, 9000, 11000,
                       15000, 25000, 38000, 45000, 90000, 110000, 200000, 380000, 450000, 600000}) {
            add(us, "edge");
        }
    } else {
        for (int us : {100, 500, 900}) add(us, "base");
        for (int us : {1500, 2000, 3000}) add(us, "top");
        if (mode == "step") for (int us : {1000, 1100}) add(us, "edge");
        if (mode == "edge") for (long us = from; us <= to; us += step) add(us, "edge");
        if (mode == "step" && keep == 0 && target == "both") {
            const int want = rows.back().want;
            for (int us : {300, 900}) rows.push_back({true, 2900, us, true, "awake", want, {}, {}, {}});
            // Must stay slow. The only touch comes 2 ms before the read and may pay a wake-up itself, and the quiet time
            // counts from its answer. That leaves more than 1 ms for every wake-up shorter than about 900 us.
            rows.push_back({true, 4500, 2500, true, "control", want, {}, {}, {}});
            rows.push_back({true, 2900, 300, false, "card_awake", want, {}, {}, {}});  // card traffic must not help
        }
    }
    for (const Row & r : rows) {
        if (r.idle > kMaxIdleUs || touches_for(r, reads_for(r.idle, r.want)) > (size_t) kKeepLines) {
            std::fprintf(stderr, "wait %d us with keep %d us does not fit one launch\n", r.idle, r.keep);
            return 2;
        }
    }
    FILE * csv = nullptr;
    if (csv_path != "" && (csv = std::fopen(csv_path.c_str(), "w")) == nullptr) {
        std::fprintf(stderr, "cannot write %s\n", csv_path.c_str());
        return 2;
    }

    const hipDeviceProp_t prop = open_card(allow.c_str(), label.c_str());
    // Page 0 is the timed page; report_args_place also uses page 1.
    const HostBuffer host = host_buffer((2 * kPageWords + (size_t) kKeepLines * kLineWords) * sizeof(unsigned));
    std::memset(host.cpu, 0, (2 * kPageWords + (size_t) kKeepLines * kLineWords) * sizeof(unsigned));
    const unsigned * host_keep = host.gpu + 2 * kPageWords;
    unsigned * card;
    Sample * out;
    CHECK(hipMalloc(&card, kCardBytes));
    CHECK(hipMalloc(&out, kMaxReads * sizeof(Sample)));
    fill<<<prop.multiProcessorCount * 32, 256>>>(card, kCardBytes / sizeof(unsigned));
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    const unsigned * card_keep = card + kCardPages * kPageWords;
    report_args_place(host, card);
    const bool live = check_live(host, out);

    // The wait is only as good as the clock: time two long waits with the host clock and compare the difference.
    std::vector<double> took[2];
    for (int r = 0; r < 3; ++r) {
        for (int k = 0; k < 2; ++k) {
            const auto a = std::chrono::steady_clock::now();
            wait_then_read<<<1, 1>>>(card, card, (k ? 120000 : 20000) * 100ull, 0ull, 0ull, 1, out);
            CHECK(hipGetLastError());
            CHECK(hipDeviceSynchronize());
            took[k].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count());
        }
    }
    const double ratio = (median(took[1]) - median(took[0])) / 100000.0;
    std::printf("clock_ratio %.5f (host clock over card clock)\n", ratio);
    if (std::fabs(ratio - 1) > 0.01) {
        std::fprintf(stderr, "card clock and host clock disagree: ratio %.5f\n", ratio);
        return 5;
    }

    size_t card_page = 2;  // pages 0 and 1 belong to the checks above
    size_t keep_line = 0;
    u64 seed = 20261223;
    unsigned launch = 0;
    std::vector<std::string> csv_lines;
    std::vector<int> order(rows.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = (int) i;
    rig_line("timed-start");
    for (bool more = true; more;) {
        more = false;
        shuffle(order, seed);
        for (int id : order) {
            Row & r = rows[id];
            const int want = r.want - (int) r.first.size();
            if (want <= 0) continue;
            const int reads = reads_for(r.idle, want);
            const unsigned salt = ++launch * 40503u;
            const unsigned * page = host.gpu;
            size_t base = 0;
            if (r.host) {
                write_page(host, salt);
            } else {
                if (card_page == kCardPages) {
                    std::fprintf(stderr, "out of unread card memory: use fewer samples\n");
                    return 2;
                }
                base = card_page++ * kPageWords;
                page = card + base;
            }
            const size_t touches = touches_for(r, reads);
            if (keep_line + touches > (size_t) kKeepLines) {
                keep_line = 0;
            }
            const unsigned * keep_from = (r.keep_host ? host_keep : card_keep) + keep_line * kLineWords;
            keep_line += touches;
            wait_then_read<<<1, 1>>>(page, keep_from, kSettleUs * 100ull, r.idle * 100ull, r.keep * 100ull, reads, out);
            CHECK(hipGetLastError());
            CHECK(hipDeviceSynchronize());
            Sample s[kMaxReads];
            CHECK(hipMemcpy(s, out, reads * sizeof(Sample), hipMemcpyDeviceToHost));
            for (int i = 0; i < reads; ++i) {
                auto expected = [&](int line) {
                    return r.host ? salt + line : (unsigned) (base + (size_t) line * kLineWords) * 2654435761u;
                };
                if (s[i].first_value != expected(2 * i) || s[i].again_value != expected(2 * i + 1)) {
                    std::fprintf(stderr, "%s read returned old or wrong data (launch %u, read %d): a cache answered it\n",
                                 r.host ? "host" : "card", launch, i);
                    return 4;
                }
                if (i == 0) continue;
                r.first.push_back(s[i].first / 100.0);
                r.again.push_back(s[i].again / 100.0);
                r.quiet.push_back(s[i].quiet / 100.0);
                if (csv != nullptr) {
                    char line[160];
                    std::snprintf(line, sizeof(line), "%u,%d,%s,%d,%d,%s,%.2f,%.2f,%.2f,%.2f\n", launch, i,
                                  r.host ? "host" : "card", r.idle, r.keep, r.keep_host ? "host" : "card", s[i].wait / 100.0,
                                  s[i].quiet / 100.0, s[i].first / 100.0, s[i].again / 100.0);
                    csv_lines.push_back(line);
                }
            }
            more = more || (int) r.first.size() < r.want;
        }
    }
    rig_line("timed-end");

    if (csv != nullptr) {
        std::fprintf(csv, "launch,read,target,idle_us,keep_us,keep_in,wait_us,quiet_us,first_us,again_us\n");
        for (const std::string & l : csv_lines) std::fputs(l.c_str(), csv);
        if (std::fclose(csv) != 0) {
            std::fprintf(stderr, "write to %s failed\n", csv_path.c_str());
            return 1;
        }
    }

    const double host_awake = median(pool(rows, true, "short")), card_awake = median(pool(rows, false, "short"));
    std::vector<const Row *> by_idle;
    for (const Row & r : rows) {
        const bool plain = std::strcmp(r.group, "awake") != 0 && std::strcmp(r.group, "control") != 0 &&
                           std::strcmp(r.group, "card_awake") != 0;
        if (r.host && plain) by_idle.push_back(&r);
    }
    std::sort(by_idle.begin(), by_idle.end(), [](const Row * a, const Row * b) { return a->idle < b->idle; });

    Verdict v = {"none", 0, 0, 0, 0};
    if (target != "card" && mode == "long") {
        v = judge_long(by_idle, host_awake);
    } else if (!pool(rows, true, "base").empty() && !pool(rows, true, "top").empty()) {
        v = judge_step(rows, host_awake);
    }
    std::printf("target,idle_us,keep_us,keep_in,quiet_us,n,min,p10,median,p90,max,slow_pct,again_median,again_max\n");
    for (const Row & r : rows) {
        std::printf("%s,%d,%d,%s,%.1f,%zu,%.2f,%.2f,%.2f,%.2f,%.2f,%.1f,%.2f,%.2f\n", r.host ? "host" : "card", r.idle,
                    r.keep, r.keep == 0 ? "-" : r.keep_host ? "host" : "card", median(r.quiet), r.first.size(),
                    percentile(r.first, 0), percentile(r.first, 0.1), median(r.first), percentile(r.first, 0.9),
                    percentile(r.first, 1), v.limit > 0 ? share_over(r.first, v.limit) : 0.0, median(r.again),
                    percentile(r.again, 1));
    }
    if (std::strcmp(v.word, "none") != 0) {
        rig_metric("host_base_us", v.base, "us");
        rig_metric("host_top_us", v.top, "us");
        rig_metric("host_step_us", v.top - v.base, "us");
        rig_metric("host_slow_pct", v.slow_pct, "pct");
        // The edge: the first wait from which every longer one is slow at least half the time. In long mode, the first
        // slow wait: other traffic may keep the longest ones awake.
        double edge = 0, last_fast = 0;
        for (const Row * r : by_idle) {
            const bool slow = share_over(r->first, v.limit) >= 50;
            if (slow && edge == 0) edge = r->idle;
            if (!slow && (edge == 0 || mode != "long")) { edge = 0; last_fast = r->idle; }
        }
        if (std::strcmp(v.word, "present") == 0 && edge > 0) {
            std::printf("edge between %.0f and %.0f us\n", last_fast, edge);
            rig_metric("edge_us", edge, "us");
        }
    }
    const std::vector<double> cb = pool(rows, false, "base"), ct = pool(rows, false, "top");
    if (!cb.empty() && !ct.empty()) {
        const double cd = median(ct) - median(cb);
        std::printf("verdict card_step %s: base %.2f us, step %.2f us\n", std::fabs(cd) < 5 ? "absent" : "present", median(cb), cd);
        rig_metric("card_base_us", median(cb), "us");
        rig_metric("card_top_us", median(ct), "us");
    }
    for (const char * g : {"awake", "control", "card_awake"}) {
        const std::vector<double> group = pool(rows, true, g);
        if (!group.empty()) {
            std::printf("group %s: median %.2f us, slow %.1f%%", g, median(group), share_over(group, v.limit));
            for (const Row & r : rows) {
                if (std::strcmp(r.group, g) == 0) std::printf(", last touch %.0f us before", median(r.quiet));
            }
            std::printf("\n");
            rig_metric((std::string(g) + "_us").c_str(), median(group), "us");
        }
    }
    if (target == "card") {
        return 0;
    }
    const bool apart = host_awake >= kHostOverCard * card_awake;
    const bool stepped = std::strcmp(v.word, "present") == 0 || std::strcmp(v.word, "early") == 0;
    const bool proven = apart || live || stepped;
    std::printf("baseline %s: with the path awake a host read takes %.2f us and a card read %.2f us\n",
                apart ? "ok" : proven ? "close" : "FAILED", host_awake, card_awake);
    if (!proven) {
        std::fprintf(stderr, "nothing shows that the host reads came from the PC: no result above says anything about the link\n");
        return 6;
    }
    if (!apart) {
        std::printf("warning: host reads are hardly slower than card reads, but %s\n",
                    live ? "a change made by the PC was seen" : "they slow down after a quiet time");
    }
    return 0;
}
