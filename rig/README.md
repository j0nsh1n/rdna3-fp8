# rig

`rig` wraps a GPU test program on the RX 7900 XT. For every run it checks
the card and its settings first, records core clock, memory clock, power
and temperatures from sysfs while the timed part runs, repeats the program
as fresh processes, and writes a run folder with the numbers and a
pass/fail verdict per metric.

## What it guarantees

- It refuses to start on the wrong card, on more than one matching card,
  or when the overclock profile does not match the card exactly (whole
  lines of `pp_od_clk_voltage`, in order, plus the power cap).
- It refuses to start while the card is busy or hot, and waits for the
  same condition between repeats. Garbage sensor values never count as
  cool or idle.
- Clock and power statistics come only from samples inside the timed
  window the child marks (`RIG mark=timed-start` / `timed-end`, inclusive
  at both ends). Samples with unreadable values are skipped, never
  treated as zero.
- A repeat that reaches 95 °C hotspot is void: the child is killed, the
  repeat is rerun after cooling, and void repeats never enter the
  median or spread. The third void stops the run.
- A child that exits non-zero, times out, or prints a missing,
  duplicated, unreadable or wrongly-united metric fails the run.
- Driver faults are counted from the kernel journal before the run and
  re-counted after every repeat. A new fault, a journal that cannot
  be read, or a journal count lower than the baseline (journal shrank;
  cannot prove no fault) stops the run. A failed journal command is
  never read as "no faults".
- Every file written into the run folder is checked: a failed write
  ends the run with exit 1 and a message naming the file.
- The rig never opens the DRM/KFD device nodes; it only reads sysfs.

## Running it

On the real card, go through `scripts/rig/run.sh`, which runs the rig
under `pilot run --gpu` so the machine-wide GPU lock is held for the
whole job:

```sh
scripts/rig/run.sh rig/tests/<name>.json
scripts/rig/run.sh rig/tests/<name>.json --repeats 5
rig/target/release/rig check rig/profiles/7900xt-oc.json
```

`run.sh` builds the rig, writes the run folder to
`build/rig-runs/<UTC time>-<spec name>/` (it passes `--out` itself)
and records the host load at the start. `rig check` only reads sysfs
and the journal, so it needs no lock.

`rig check` only verifies card, profile, journal and idle/cool state,
prints the card's state, and exits 0 or 2. It starts no child and writes
no run folder.

Environment variables: `RIG_SYSFS_ROOT` (sysfs root, default `/`),
`RIG_JOURNAL_CMD` (journal command run via `sh -c`), `RIG_SAMPLE_MS`
(sampler period, default 10), `RIG_STEADY_MS` (idle/cool hold time,
default 2000) and `RIG_WAIT_LIMIT_S` (give up waiting after this long,
default 600). `rig --help` lists them with the exit codes.

## Run folder

`--out DIR`, or `build/rig-runs/<UTC stamp>-<spec name>/` by default:

- `manifest.json` — spec and profile as read, sha256 of the program,
  kernel version, git HEAD and dirty flag, card PCI address and IDs,
  vbios version, the full `pp_od_clk_voltage` text, power cap, which
  power file was read, the fault baseline, start and end times.
- `repeat-<i>.json` — one per attempt, voids included: status, metrics,
  timed window, window clock/power/temperature statistics, all samples.
- `stdout-<i>.txt`, `stderr-<i>.txt` — the child's output for that attempt.
- `summary.json`, `summary.md` — top-level `outcome` (`ok`,
  `results_bad`, `child_failed`, `too_many_voids` or `refused`; the
  markdown carries the same `Outcome:` line), `repeats_target` and
  `repeats_ok`, then one row per metric: median, min–max, spread %,
  repeat count, window clocks, power and hotspot, verdict; then the
  profile name and the void count. Verdicts are computed over
  successful repeats only, and a run that stopped early never shows
  outcome `ok`. A driver fault writes no summary.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | every metric verdict is Ok |
| 1 | usage error or internal failure (bad spec/profile file, or a failed write into the run folder) |
| 2 | refused before start: wrong card or settings, too few repeats, not idle/cool, journal unreadable |
| 3 | results written, but a metric verdict is Spread or TooFew |
| 4 | a repeat failed: child error, timeout, or a bad/missing metric |
| 6 | three void repeats (exit 6 wins over TooFew) |
| 11 | a driver fault appeared during a repeat, faults could not be checked after one, or the fault journal shrank below the baseline |

## What this cannot prove

The tests use fake sysfs trees only. Still to check on the real card:

- the real `pp_od_clk_voltage` text, hwmon labels and file units match
  the profile and the reader;
- `power1_average` exists and is fresh on this kernel, and sampling
  every 10 ms does not disturb the card;
- the real journal wording of a reset or page fault on this card, and
  that the keyword set catches it;
- sampler timing under load, and that the 95 °C kill and cool-down wait
  behave with the real fan curve;
- that a 10 % spread limit fits the real workloads;
- the pilot GPU lock wrapping in `scripts/rig/run.sh` (confirm the rig
  never opens the device nodes, e.g. with `strace -f -e openat`);
- that the applied overclock profile survives reboot/resume and then
  passes `rig check`.
