#!/usr/bin/env python3
"""Fail when a compiler moved a clock stamp, a wait or a memory read in the timing kernels.

Usage: check_stamp_order.py [--need NAME,NAME] FILE.s [FILE.s ...]   device assembly (-S) or an llvm-objdump -d listing
       check_stamp_order.py --self-test FILE.s [FILE.s ...]          plant faults in good files; each must be caught
  --need  kernels that must be in every file: without it a kernel that is renamed or dropped goes unchecked
Exit: 0 every rule holds, 1 a rule fails (or a planted fault passes), 2 usage, a needed kernel or every known kernel
      missing, or unreadable input.

Each kernel becomes a string with one letter per instruction that matters:
  K scalar load   S clock stamp   W wait for scalar loads and stamps   L vector load   V wait for vector loads
  T store   A atomic   C compare-and-swap   F flat access   X scratch access   J call   B branch   : label
Rules are regular expressions on that string. Other instructions are left out.
"""
import re
import sys

NO_BAD = (r"[FXJC]", False, "no flat, scratch, call or compare-and-swap instruction")
RULES = {
    # name: (pattern, must it match, what it means)
    "wait_then_read": [
        (r"^K+WSW", True, "all arguments arrive before the first stamp"),
        (r"S.*K", False, "no argument load after the first stamp"),
        (r"SW+LV+W*SW+LV+W*SW", True, "timed part: stamp, wait, read, wait, stamp, wait, read, wait, stamp"),
        (r"S(?!W)", False, "every stamp is waited for before anything else is issued"),
        (r"L(?!V)", False, "every read is waited for before anything else is issued"),
        (r"^[^L]*(L[^L]*){3}$", True, "three reads in all: two timed, one to keep awake"),
        NO_BAD,
    ],
    "where_args": [
        (r"^K+W+LVSWLV+W*SWLV+W*SWLV+W*SW", True, "wake the link, then three stamped reads"),
        (r"S.*K", False, "no argument load after the first stamp"),
        NO_BAD,
    ],
    "next_read": [
        (r"^K+SW+SW+LV+SW", True, "entry stamp before the argument wait; stamps after arguments and after the first read"),
        (r"S.*K", False, "no argument load after the entry stamp"),
        (r"L[^V]*S", False, "no stamp while a read is still on its way"),
        (r"^[^S]*(S[^S]*){4}$", True, "four stamps"),
        NO_BAD,
    ],
    "next_nobuf": [
        (r"^K+SW+SW+SW", True, "entry stamp before the argument wait, args stamp after it"),
        (r"S.*K", False, "no argument load after the entry stamp"),
        (r"L", False, "no memory read"),
        NO_BAD,
    ],
    "next_noarg": [
        (r"K", False, "no scalar load at all: this kernel must not touch its argument block"),
        (r"^SW+LV+SW", True, "stamp, one read of card memory, stamp"),
        NO_BAD,
    ],
    "long_spin": [
        (r"^K+SW+SW", True, "entry stamp before the argument wait, args stamp after it"),
        (r"S.*K", False, "no argument load after the entry stamp"),
        (r"S(?!W)", False, "every stamp is waited for before anything else is issued"),
        (r"L(?!V)", False, "every read is waited for before anything else is issued"),
        NO_BAD,
    ],
    # The kernels behind measurements/rerun-2026-12.md, section 5. New numbers only compare with those of December while
    # the first stamp sits before the wait.
    "read_kernel": [
        (r"^K+B*SB*W", True, "first stamp before the argument wait, as in December"),
        (r"L[^V]*S", False, "no stamp while a read is still on its way"),
        (r"C", False, "clock stamps stored with one atomic, not a compare-and-swap loop"),
    ],
    "spin_kernel": [
        (r"^K+B*SB*:?SW", True, "first stamp before the argument wait, as in December"),
        (r"C", False, "clock stamps stored with one atomic, not a compare-and-swap loop"),
    ],
}


def letters(line):
    """The letters for one line of assembly, in issue order."""
    text = re.split(r"\s//|;", line, maxsplit=1)[0].strip()
    if re.match(r"^\.?L[\w$]*:$|^<L\d+>:$", text):
        return ":"
    op = text.split(None, 1)[0] if text else ""
    if op.startswith("s_sendmsg_rtn"):
        return "S" if "GET_REALTIME" in text else ""
    if op.startswith(("s_load_", "s_buffer_load_")):
        return "K"
    if op == "s_waitcnt":
        return ("V" if "vmcnt(0)" in text else "") + ("W" if "lgkmcnt(0)" in text else "")
    if op.startswith("s_wait_") and text.split()[-1] == "0x0":
        return ("V" if "loadcnt" in op else "") + ("W" if "kmcnt" in op else "")
    if op.startswith("flat_"):
        return "F"
    if op.startswith("scratch_"):
        return "X"
    if "cmpswap" in op:
        return "C"
    if op.startswith("global_atomic"):
        return "A"
    if op.startswith("global_load"):
        return "L"
    if op.startswith("global_store"):
        return "T"
    if op.startswith(("s_swappc", "s_call")):
        return "J"
    if op.startswith(("s_branch", "s_cbranch")):
        return "B"
    return ""


def kernels(lines):
    """{name: (first line index, [lines up to s_endpgm])} for the kernels that have rules."""
    found = {}
    i = 0
    while i < len(lines):
        m = re.match(r"^(?:[0-9a-f]+ <)?_Z(\d+)(\w+)>?:", lines[i])
        if m:
            name = m.group(2)[: int(m.group(1))]
            if name in RULES:
                j = i + 1
                while j < len(lines) and "s_endpgm" not in lines[j]:
                    j += 1
                if j == len(lines):
                    raise ValueError(f"{name}: no s_endpgm")
                if name in found:
                    raise ValueError(f"{name}: found twice; check one target at a time")
                found[name] = (i + 1, lines[i + 1 : j])
                i = j
        i += 1
    return found


def check(body, name):
    """The meanings of the rules that `body` breaks."""
    code = "".join(letters(line) for line in body)
    return code, [why for pattern, want, why in RULES[name] if bool(re.search(pattern, code)) != want]


def swap_first(body, first, second):
    """Swap the first line of kind `first` with the next line of kind `second`."""
    a = next(i for i, line in enumerate(body) if first in letters(line))
    b = next(i for i in range(a + 1, len(body)) if second in letters(body[i]))
    out = list(body)
    out[a], out[b] = out[b], out[a]
    return out


def drop(body, kind, nth):
    """Remove the nth line that carries `kind`."""
    at = [i for i, line in enumerate(body) if kind in letters(line)][nth]
    return body[:at] + body[at + 1 :]


def after_first_stamp(body, line):
    at = next(i for i, text in enumerate(body) if letters(text) == "S")
    return body[: at + 2] + [line] + body[at + 2 :]


FAULTS = {
    "wait_then_read": {
        "argument loaded inside the timed part": lambda b: after_first_stamp(b, "\ts_load_b64 s[90:91], s[0:1], 0x28"),
        "wait for the last read removed": lambda b: drop(b, "V", -1),
        "wait after a stamp removed": lambda b: drop(b, "W", 2),
        "flat load": lambda b: after_first_stamp(b, "\tflat_load_b32 v9, v[0:1]"),
        "extra read": lambda b: after_first_stamp(b, "\tglobal_load_b32 v9, v0, s[4:5]"),
    },
    "next_read": {
        "entry stamp after the argument wait": lambda b: swap_first(b, "S", "W"),
        "stamp before the first read returns": lambda b: swap_first(b, "V", "S"),
    },
    "next_nobuf": {"entry stamp after the argument wait": lambda b: swap_first(b, "S", "W")},
    "next_noarg": {"argument load": lambda b: ["\ts_load_b64 s[90:91], s[0:1], 0x0"] + b},
    "long_spin": {"entry stamp after the argument wait": lambda b: swap_first(b, "S", "W")},
    "where_args": {"wait for the link wake-up removed": lambda b: drop(b, "V", 0)},
    "read_kernel": {
        "stamp after the argument wait": lambda b: swap_first(b, "S", "W"),
        "wait for the last read removed": lambda b: drop(b, "V", -1),
        "compare-and-swap stamp": lambda b: b + ["\tglobal_atomic_cmpswap_b64 v[1:2], v5, v[1:4], s[6:7] glc"],
    },
    "spin_kernel": {"stamp after the argument wait": lambda b: swap_first(b, "S", "W")},
}


def main(argv):
    self_test = argv[:1] == ["--self-test"]
    needed = argv[1].split(",") if argv[:1] == ["--need"] and len(argv) > 1 else []
    paths = argv[1:] if self_test else argv[2:] if needed else argv
    if not paths or any(p.startswith("-") for p in paths):
        print(__doc__, file=sys.stderr)
        return 2
    bad = 0
    for path in paths:
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                found = kernels(f.read().splitlines())
        except (OSError, ValueError) as e:
            print(f"{path}: {e}", file=sys.stderr)
            return 2
        if not found:
            print(f"{path}: none of the timing kernels is in this file", file=sys.stderr)
            return 2
        missing = [name for name in needed if name not in found]
        if missing:
            print(f"{path}: kernel missing: {', '.join(missing)}", file=sys.stderr)
            return 2
        for name, (line, body) in found.items():
            code, broken = check(body, name)
            if not self_test:
                print(f"{'FAIL' if broken else 'ok':4} {path}:{line} {name} {code}")
                for why in broken:
                    print(f"       broken: {why}")
                bad += bool(broken)
                continue
            for fault, plant in FAULTS.get(name, {}).items():
                caught = check(plant(body), name)[1]
                missed = not caught or caught == broken
                print(f"{'MISSED' if missed else 'caught':6} {name}: {fault}")
                bad += missed
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
