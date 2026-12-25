# rig

`rig` wraps a GPU test program on the RX 7900 XT. For every run it checks
the card and its settings first, records core clock, memory clock, power
and temperatures while the timed part runs, repeats the program as fresh
processes, and writes a run folder with the numbers and a pass/fail
verdict per metric.

On Linux the card is read from sysfs and faults from the kernel journal.
On Windows a separate helper program reads the card and faults come from
the System event log; see [Windows](#windows). Both sides have run on the
real card.

## What it guarantees

- It refuses to start on the wrong card, on more than one matching card,
  or when the overclock profile does not match the card exactly (whole
  lines of `pp_od_clk_voltage`, in order, plus the power cap).
- It refuses to start while the card is busy or hot, and waits for the
  same condition between repeats. Idle means at most 5 % busy on average
  over the hold time (2 s): redrawing a desktop makes an idle card read
  19 % for a moment. Garbage sensor values never count as cool or idle.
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
- The rig never opens the DRM/KFD device nodes; it only reads sysfs, or
  the sensor helper's output.
- With a sensor helper, a repeat is also void when the hotspot stops being
  reported for `RIG_SENSOR_STALE_MS`: the 95 °C stop would be blind, so
  the child is killed. After every repeat the rig waits for one more
  hotspot reading, so a helper lost at the very end voids the repeat too.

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

`--profile FILE` on `rig run` replaces the profile file the spec names.

`rig check` only verifies card, profile, journal and idle/cool state,
prints the card's state, and exits 0, 1 or 2 (1 for a profile file it
cannot read). It starts no child and writes no run folder.

Environment variables: `RIG_SYSFS_ROOT` (sysfs root, default `/`),
`RIG_JOURNAL_CMD` (journal command run via `sh -c`), `RIG_SAMPLE_MS`
(sample period, see below), `RIG_STEADY_MS` (idle/cool hold time,
default 2000) and `RIG_WAIT_LIMIT_S` (give up waiting after this long,
default 600). The Windows section has the ones for the sensor helper and
the event log. `rig --help` lists all of them, and the exit codes, on both
systems.

### Sample period

The rig reads the sensors every 10 ms. A spec can ask for another period
with the optional field `sample_ms`, in milliseconds, and `RIG_SAMPLE_MS`
overrides both. On Linux this is how often the rig reads sysfs. With a
sensor helper it is the `--sample-ms` the helper gets.

Sensor reads seem to keep the path between the card and the PC awake. In
the December 2026 runs a launch over 1 ms made the next read launch about
0.23 ms slower. With a sensor read every 10 ms, each of 41 runs still held
at least one launch without that delay. With one every 200 ms, 1 run of 5
did. These counts come from the raw output, which is not in this repository. A test that looks for the delay therefore sets `"sample_ms": 200`.

A slow period has two costs. A timed window shorter than the period can end
as void with "no samples inside the timed window", and the 95 °C stop reacts
only once per period.

`manifest.json` records the period used as `sample_ms` when the spec sets
one.

Another sensor tool can make the driver sample faster than the rig asked.
The helper reports the driver's own period, and the rig keeps the shortest
one it saw as `card.driver_rate_ms`. When the spec sets `sample_ms`, a
repeat with a shorter driver period is void.

## Windows

Build both programs on Linux and copy them into one folder on the PC:

```sh
rustup target add x86_64-pc-windows-gnu
cargo build --release --manifest-path rig/Cargo.toml --target x86_64-pc-windows-gnu
```

`rig.exe` starts the sensor helper, `rig-sensors.exe`, from its own folder.
Any program that follows the line format below can take that place. `argv`
in a spec may leave out `.exe`. Pass a Windows profile, because the specs
name the Linux one:

```powershell
rig.exe check rig\profiles\7900xt-win-stock.json
rig.exe run rig\tests\<name>.json --profile rig\profiles\7900xt-win-stock.json
```

`rig check` refuses (exit 2) when the helper does not start within 10 s, when
there is not exactly one matching card, when core clock, hotspot or busy
cannot be read, when a settings line differs, when the event log cannot be
read, or when the card is not idle and cool. It also prints the measured
sample period, the driver's own, and the number of corrected PCIe errors.

### Filling in the stock profile

`profiles/7900xt-win-stock.json` holds placeholders, so it refuses every
card. Reset the tuning to default in AMD's software and run the helper by
hand. Ctrl-Z and Enter end it:

```powershell
.\rig-sensors.exe --vendor 0x1002 --device 0x744c
```

Start it from a console window. The helper also ends with exit 0 when its
input closes, so a start from a script can end before the first sample.
Such a run counts only if its output holds lines with `"kind":"sample"`.

Copy its settings lines over the placeholders, drop the lines the card does
not print, and have a person compare each value with AMD's settings screen.
Copying alone proves nothing. `tuning: stock` is not a placeholder: the
helper prints it only when every setting equals the driver's own default.

A Windows profile has no `power_cap_w`: the driver gives its power limit in
percent, as a settings line. A profile that sets it is refused (exit 1).

### Environment

| Variable | Meaning | Default |
|---|---|---|
| `RIG_SENSOR_CMD` | sensor helper command, run through `powershell.exe -Command` (`sh -c` on Linux) | `rig-sensors.exe` next to `rig.exe`; unset on Linux, where sysfs is read |
| `RIG_EVENTLOG_CMD` | command that prints System log records as XML, run the same way | two `wevtutil` queries |
| `RIG_SENSOR_STALE_MS` | a sample older than this counts as missing; at most 2000, below `RIG_STEADY_MS`, and at least two sample periods | 1000 |
| `RIG_EVENT_SETTLE_MS` | wait before counting faults after a failed, void or last repeat, because Windows writes the record late | 3000 |

Setting `RIG_SENSOR_CMD` on Linux switches the rig to the helper and the
event log. The tests use that.

### Sensor helper line format

The rig starts the helper with
`--vendor 0x1002 --device 0x744c --sample-ms N`, taken from the profile and
the sample period and added to the end of `RIG_SENSOR_CMD`. The helper
prints one JSON object per line:

```
{"kind":"card","address":"0000:03:00.0","vendor":"0x1002","device":"0x744c","subsystem_vendor":"0x1234","subsystem_device":"0xbeef","vbios_version":"113-EXAMPLE-001","driver_version":"32.0.1.2","power_source":"adl:73 board","supports":["sclk","mclk","power","hotspot","edge","mem","busy"]}
{"kind":"setting","line":"core_max_mhz: 3000"}
{"kind":"setting","line":"power_limit_pct: 0"}
{"kind":"ready"}
{"kind":"sample","sclk_mhz":2500,"mclk_mhz":1249,"power_w":182.0,"hotspot_c":44.0,"edge_c":38.0,"mem_c":50.0,"busy_pct":99,"driver_rate_ms":10}
{"kind":"error","message":"cannot load atiadlxx.dll: is the AMD driver installed?"}
```

The helper:

1. flushes after every line;
2. prints every AMD card once, even when the driver lists it once per
   display output. The rig picks the match and refuses anything but one;
3. prints `setting` and `sample` lines only for the card that matches
   `--vendor` and `--device`, settings before `ready`, samples after it;
4. prints a `sample` only for a real refresh. It never repeats an old value
   to keep a rate, and never reads the sensors more often than `--sample-ms`.
   Without that argument it uses 10;
5. leaves out a value it cannot read, or writes `null`. It never writes 0
   for a missing value;
6. prints one `error` line and exits non-zero when it cannot go on. The rig
   trusts nothing after that line;
7. gives the driver's own sample period as `driver_rate_ms`, where the
   driver tells it;
8. exits when its stdin or stdout closes, so it cannot outlive the rig. It
   does so within about 2 s even while a call into the driver hangs;
9. only reads. It never changes any tuning.

The rig stamps each line when it arrives, with the clock it uses for the
child's marks. It treats these as missing: clocks above 10000 MHz, power
above 1000 W, busy above 100 %, temperatures outside 1 to 150 °C, and every
value of a line that is not valid JSON. It ignores a `kind` or a field it
does not know. In the card line, `address`, `vendor`, `device` and `supports`
are required.

The rig stops using the helper after a `card` or `setting` line that follows
`ready`, after a line of 64 KB or more, and after more than 1000 `card` and
`setting` lines.

`power_source` names what the power value measures. Windows may report the
whole board and Linux the chip, so never put the two in one column.

### The helper for AMD cards

`rig-sensors.exe` (`src/rig_sensors.rs`) reads AMD's ADL library,
`atiadlxx.dll`, which the display driver installs. It loads the library while
it runs, so on a PC without the driver it prints one `error` line and exits
with code 2. It asks the driver to write its sensor log every `--sample-ms`
and looks at that log once per period, so a sample arrives up to one period
late. When the log stands still for 5 s, or for 10 periods if that is longer,
it gives up with an `error` line.

Its settings lines are, in this order: `tuning: stock`, `tuning: changed` or
`tuning: unknown`; the current value of every setting the card offers; and
the driver's default for each, as `default <name>: <value>`. `unknown` stands
alone: the driver gave no list, or no current value for a setting that can
be changed on this card. The names are
`core_max_mhz`, `core_min_mhz`, `memory_max_mhz`, `power_limit_pct`,
`memory_timing`, `memory_min_mhz`, `voltage_mv`, `current_limit_pct`, and
`od8_<n>` for the rest, where `n` is the position in AMD's Overdrive 8 list.

`power_source` is `adl:73 board` (whole board), or `adl:23 asic` (chip) when
the driver has no board value. Clocks are the driver's own numbers: its
memory clock may be twice the one Linux shows.

### Faults in the event log

The rig counts records of the last 24 hours before the first repeat and again
after every repeat.

| Provider | Event ID | Counts as |
|---|---|---|
| `Display` | 4101, unless it names an Intel or NVIDIA driver; 4109 | fault |
| `Microsoft-Windows-WHEA-Logger` | 1, 16, 18, 20, 22, 24, 26, 29, 40, 42, 44, 46, 48 | fault |
| `Microsoft-Windows-WHEA-Logger` | 17, 25, 27, 41, 43, 45 | corrected PCIe error: reported, never stops a run |
| `Microsoft-Windows-WER-SystemErrorReporting` | 1000, 1001 | fault |
| `Microsoft-Windows-Kernel-Power` | 41 | fault |
| `Microsoft-Windows-Eventlog` | 104, unless it names another log than `System` | log cleared: cannot prove no fault |

An unknown display driver name counts as a fault. Before the first repeat the
rig refuses (exit 2) when the log answers without any record, with a record
it cannot read, or with text that is not a record, such as an error message.
After a repeat these stop the run with exit 11. Compared with the state before
the first repeat, so do:

- more fault records, or one with a higher number than any record had then.
  The number finds a new fault that arrives while an old one drops out of the
  log;
- more "log cleared" records, or one with a higher number;
- fewer fault records, or a lower newest record number.

## Run folder

`--out DIR`, or `build/rig-runs/<UTC stamp>-<spec name>/` by default:

- `manifest.json` — spec and profile as read, sha256 of the program,
  kernel version, git HEAD and dirty flag, card PCI address and IDs,
  vbios version, the full `pp_od_clk_voltage` text, power cap, which
  power file was read, the fault baseline, start and end times. With a
  sensor helper, `card.source` is `command` and the card's settings lines,
  driver version, and sample period (asked, measured, and the driver's own)
  take the place of the sysfs text; `link_errors` holds the corrected PCIe errors before and
  after, and on Windows `os_version` replaces the kernel version.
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
| 1 | usage error or internal failure (bad spec/profile file, fewer than 3 repeats asked for, or a failed write into the run folder) |
| 2 | refused before start: wrong card or settings, not idle/cool, journal, sensor helper or event log unreadable |
| 3 | results written, but a metric verdict is Spread or TooFew |
| 4 | a repeat failed: child error, timeout, or a bad/missing metric |
| 6 | three void repeats (exit 6 wins over TooFew) |
| 11 | a driver fault appeared during a repeat, faults could not be checked after one, or the fault journal or event log shrank below the baseline |

## What this cannot prove

The tests use fake sysfs trees only. On Linux the rig has run on the real card
with the overclock profile
([../measurements/rerun-2026-12.md](../measurements/rerun-2026-12.md)). Still to
check there:

- the real journal wording of a reset or page fault on this card, and
  that the keyword set catches it;
- sampler timing under load, and that the 95 °C kill and cool-down wait
  behave with the real fan curve;
- the pilot GPU lock wrapping in `scripts/rig/run.sh` (confirm the rig
  never opens the device nodes, e.g. with `strace -f -e openat`);
- that the applied overclock profile survives reboot/resume and then
  passes `rig check`.

Known limits on both systems:

- the test program goes on running when the rig itself is killed. End it by
  hand before the next run;
- a program that ends normally but leaves a process behind that holds its
  output open keeps the rig waiting. The spec's `timeout_s` does not end that.

On Windows the rig has read the real card, driver and event log, and it
finished the bandwidth and decode specs at stock settings and with the
overclock ([../measurements/windows-2026-12.md](../measurements/windows-2026-12.md)).
No driver reset and no 95 °C stop happened in those runs. The tests cover
these cases on Linux only, with a shell script as the helper and hand-written
event records (`tests/fixtures/win/EXPECT.md`). Still to check there:

- that a timed-out program and everything it started are gone. `taskkill`
  finds the processes by their parent, so it misses one whose parent has
  already ended. After a kill the rig waits at most 2 s for the program's
  output to end;
- the event a real driver reset writes, how late it comes, and the driver
  name in it;
- whether a reset of one engine is seen at all. Windows can reset a part of
  the card alone, which is the likely result of a hung compute program, and
  no source found says that it writes event 4101 or 4109 then. "0 faults"
  does not exclude such a reset. The program itself should fail, which gives
  exit 4, unless it ignores the error.
