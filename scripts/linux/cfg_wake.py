#!/usr/bin/env python3
"""Does the PCIe link to a device sleep when it is quiet, and what does the next access pay? Seen from the CPU.

Reads 4 bytes of the device's configuration space after a quiet time of set length. The read goes to the hardware, so
it crosses the link and pays the wake-up if the link slept. No GPU program, no root, Linux only.

Usage: cfg_wake.py [--reps N] [--control ADDR] [--root DIR] [--dry-run] ADDR [ADDR ...]
       cfg_wake.py --self-test
  ADDR       a PCI address such as 0000:01:00.0. For a Radeon card, its first switch port (the slot's link) and the
             card itself (that link plus the one inside the card)
  --control  a device inside the CPU, with no link to sleep (default 0000:00:00.0); its reads must stay flat
  --reps     reads per quiet time (default 20; above 25 ms always 5)
  --root     folder that holds sys/ (default /), for tests
  --dry-run  show the devices and the plan, read no configuration space
While it runs: hold the GPU lock, close sensor tools, no monitor on the card. Any of these can keep the link awake.
Exit: 0 measured (the answer is in the text), 2 usage, or a device is missing or powered down, 3 the control
is not flat: ignore the rest.
"""
import argparse
import os
import random
import re
import sys
import time

# The first wait is the baseline. It must be 0: a timer may be only a few us long.
WAITS_US = [0, 5, 20, 50, 100, 200, 500, 800, 900, 950, 1000, 1050, 1100, 1200, 1500, 2000, 3900, 4300, 6000, 10000,
            40000, 110000, 450000]
LONG_US = 25000
# A config read took 0.7 to 15 us on a device without a link, so a smaller wake-up cannot be told from noise.
NOISE_US = 15


def percentile(values, p):
    v = sorted(values)
    return v[min(len(v) - 1, int(p * len(v)))]


def measure(readers, reps, clock=time.perf_counter_ns):
    """{device: {wait: [us, ...]}}. Every wait starts with a read, which wakes the link and restarts its timer."""
    plan = [(d, us) for d in readers for us in WAITS_US for _ in range(5 if us > LONG_US else reps)]
    random.Random(1).shuffle(plan)
    got = {d: {us: [] for us in WAITS_US} for d in readers}
    for d, us in plan:
        read = readers[d]
        read()
        end = clock() + us * 1000
        while clock() < end:  # busy: a sleeping CPU core would add its own wake-up
            pass
        start = clock()
        read()
        got[d][us].append((clock() - start) / 1000)
    return got


def judge(rows):
    """('flat'|'step'|'unclear', text, limit) for one device's {wait: [us]}."""
    base = percentile(rows[WAITS_US[0]], 0.5)
    limit = max(3 * base, base + NOISE_US)
    slow = [us for us in WAITS_US if percentile(rows[us], 0.5) > limit]
    if not slow:
        reads = [x for v in rows.values() for x in v]
        stray = sum(x > limit for x in reads)
        if stray * 20 <= len(reads):
            return "flat", (f"flat: {base:.1f} us at every quiet time; a wake-up under {limit - base:.0f} us "
                            "would not show"), limit
        return "unclear", f"unclear: no quiet time is slow, but {stray} of {len(reads)} reads are", limit
    longer = [us for us in WAITS_US if us >= slow[0]]
    if len(slow) < 2 or 2 * len(slow) < len(longer):
        return "unclear", f"unclear: slow only after {', '.join(map(str, slow))} us", limit
    before = max((us for us in WAITS_US if us < slow[0]), default=0)
    after = percentile([x for us in slow for x in rows[us]], 0.5)
    return "step", f"step between {before} and {slow[0]} us: {base:.1f} us before, {after:.1f} us after", limit


def attribute(root, address, name):
    try:
        with open(os.path.join(root, "sys/bus/pci/devices", address, name), encoding="ascii") as f:
            return f.read().strip()
    except OSError:
        return "n/a"


def describe(root, address):
    ids = f"{attribute(root, address, 'vendor')}:{attribute(root, address, 'device')}".replace("0x", "")
    return (f"device {address} {ids} l1_aspm={attribute(root, address, 'link/l1_aspm')} "
            f"runtime={attribute(root, address, 'power/runtime_status')}")


def report(got, control):
    print("address,quiet_us,n,min,p10,median,p90,max,slow_pct")
    verdicts = {}
    for d, rows in got.items():
        word, text, limit = judge(rows)
        verdicts[d] = word
        for us, v in rows.items():
            cells = [percentile(v, p) for p in (0, 0.1, 0.5, 0.9, 1)]
            share = 100 * sum(x > limit for x in v) / len(v)
            print(f"{d},{us},{len(v)}," + ",".join(f"{c:.1f}" for c in cells) + f",{share:.0f}")
        print(f"result {d}{' (control)' if d == control else ''} {text}", flush=True)
    if verdicts[control] != "flat":
        print("the control is not flat: this PC is too busy, or the control has a link. Ignore the results",
              file=sys.stderr)
        return 3
    return 0


def self_test():
    """A made-up clock and link: the known answer must come out."""

    def simulate(sleeps_after_us, wake_us, traffic_every_us=0):
        now, last = [0], [0]

        def clock():
            now[0] += 200
            return now[0]

        def read():
            seen = last[0]
            if traffic_every_us:
                seen = max(seen, now[0] - now[0] % (traffic_every_us * 1000))
            asleep = sleeps_after_us is not None and now[0] - seen > sleeps_after_us * 1000
            now[0] += int((1.5 + (wake_us if asleep else 0)) * 1000)
            last[0] = now[0]

        return judge(measure({"x": read}, 20, clock)["x"])

    cases = [
        ("no sleep", (None, 0), "flat", "flat"),
        ("1 ms timer, 230 us wake", (1020, 230), "step", "between 1000 and 1050 us"),
        ("4 ms timer", (4000, 230), "step", "between 3900 and 4300 us"),
        ("60 us wake", (1020, 60), "step", "between 1000 and 1050 us"),
        ("3 us timer", (3, 230), "step", "between 0 and 5 us"),
        ("14 us wake, too small to see", (1020, 14), "flat", "a wake-up under 15 us would not show"),
        ("other traffic every 7 ms", (1020, 230, 7000), "step", "between 1000 and 1050 us"),
        ("other traffic every 0.7 ms", (1020, 230, 700), "flat", "flat"),
    ]
    bad = 0
    for name, link, word, text in cases:
        got = simulate(*link)
        ok = got[0] == word and text in got[1]
        bad += not ok
        print(f"{'ok' if ok else 'WRONG':5} {name}: {got[1]}")
    return 1 if bad else 0


def main():
    if sys.argv[1:] == ["--self-test"]:
        return self_test()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("address", nargs="+")
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--control", default="0000:00:00.0")
    p.add_argument("--root", default="/")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    devices = list(dict.fromkeys([a.control, *a.address]))
    for d in devices:
        if not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", d):
            print(f"not a PCI address: {d}", file=sys.stderr)
            return 2
        if not os.path.exists(os.path.join(a.root, "sys/bus/pci/devices", d, "config")):
            print(f"no such device: {d}", file=sys.stderr)
            return 2
        if attribute(a.root, d, "power/runtime_status") == "suspended":
            print(f"{d} is powered down: a read would time its power-up, not its link", file=sys.stderr)
            return 2
    if a.reps < 5:
        print("--reps must be 5 or more", file=sys.stderr)
        return 2
    for d in devices:
        print(describe(a.root, d))
    seconds = len(devices) * sum(us * (5 if us > LONG_US else a.reps) for us in WAITS_US) / 1e6
    print(f"plan: {len(devices)} devices, {len(WAITS_US)} quiet times from {WAITS_US[0]} to {WAITS_US[-1]} us, "
          f"about {seconds:.0f} s, one CPU core busy", flush=True)
    if a.dry_run:
        print("dry run: no configuration space was read")
        return 0
    files = {d: os.open(os.path.join(a.root, "sys/bus/pci/devices", d, "config"), os.O_RDONLY) for d in devices}
    readers = {d: (lambda fd=fd: os.pread(fd, 4, 0)) for d, fd in files.items()}
    got = measure(readers, a.reps)
    for d in devices:
        print(f"after {describe(a.root, d)}")
    return report(got, a.control)


if __name__ == "__main__":
    sys.exit(main())
