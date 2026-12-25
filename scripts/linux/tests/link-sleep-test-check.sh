#!/usr/bin/env bash
# Checks link-sleep-test.sh without a card: the real script and the real rig on a made-up card, with stand-ins for the two
# GPU programs, pilot and the root tools. Works in build/link-sleep-check/, takes about 40 s.
# Usage: link-sleep-test-check.sh [SCRIPT]   (default: the script in the folder above)
# Exit: 0 all green, 1 a case is red.
set -euo pipefail

script=$(readlink -f "${1:-$(dirname "$0")/../link-sleep-test.sh}")
cd "$(dirname "$(readlink -f "$0")")/../../.."
cargo build -q --release --manifest-path rig/Cargo.toml
t=$PWD/build/link-sleep-check
rm -rf "$t"
mkdir -p "$t"/{bin,pilot,build/rig-bin,rig/target/release,scripts/linux}
cp -r rig/tests rig/profiles "$t/rig/"
cp rig/target/release/rig "$t/rig/target/release/"

# The script refuses to start programs for a made-up card. One line decides that; only this copy loses it.
run=$t/scripts/linux/link-sleep-test.sh
# shellcheck disable=SC2016 # the dollar sign is part of the pattern
sed '/^\[ -z "\$root" \] || real=0$/d' "$script" > "$run"
if cmp -s "$script" "$run"; then echo "RED   the line that spots a made-up card has changed; update this check" >&2; exit 1; fi
chmod +x "$run"

stand_in() { cat > "$1"; chmod +x "$1"; }
for tool in sudo pkexec su doas run0; do
    stand_in "$t/bin/$tool" <<< "#!/bin/bash
echo $tool \"\$@\" >> $t/root-tools.log"
done
stand_in "$t/bin/cargo" <<< '#!/bin/bash'
stand_in "$t/bin/pgrep" << 'END' # by name, only the program named in PGREP_HIT runs
#!/bin/bash
[ "$1" = -x ] || exec /usr/bin/pgrep "$@"
[ "$2" = "${PGREP_HIT:-}" ]
END
stand_in "$t/bin/sleep" <<< '#!/bin/bash'
stand_in "$t/bin/python3" << 'END' # cfg_wake.py has its own self-test
#!/bin/bash
[ -z "${DOZE:-}" ] || echo suspended > "$RIG_SYSFS_ROOT/sys/bus/pci/devices/0000:03:00.0/power/runtime_status"
END
stand_in "$t/pilot/pilot" << 'END'
#!/bin/bash
echo "pilot $*"
[ "$1" = status ] || exit "$PILOT_EXIT"
END
stand_in "$t/build/rig-bin/link_probe" << 'END'
#!/bin/bash
echo $$ > program.pid
[ -z "${HANG:-}" ] || exec /usr/bin/sleep 60
echo "RIG mark=timed-start"; /usr/bin/sleep 0.5; echo "RIG mark=timed-end"
for m in host_base_us host_top_us card_top_us; do echo "RIG metric=$m value=2 unit=us"; done
[ -z "${CHANGE:-}" ] || echo 0 > "$RIG_SYSFS_ROOT/sys/bus/pci/devices/0000:01:00.0/link/l1_aspm"
exit "${PROBE_EXIT:-0}"
END
stand_in "$t/build/rig-bin/launch_gap" << 'END'
#!/bin/bash
[ "$1" != 512 ] || { [ -n "${SILENT:-}" ] || echo "first 1100.0 us (spin)"; exit; }
reps=30
while [ $# -gt 0 ]; do [ "$1" != --reps ] || reps=$2; shift; done
[ -z "${SHORT:-}" ] || reps=3
/usr/bin/sleep 0.3 # past the first sensor reading; the next ones come after 0.2 and 0.4 s
echo "RIG mark=timed-start"
/usr/bin/sleep "$(printf '0.%04d' $((reps * 11)))" # 1.1 ms for each repeat, the shortest chain test
echo "RIG mark=timed-end"
for m in second_us gap_second_us idle_us; do echo "RIG metric=$m value=1130 unit=us"; done
END
(cd "$t" && sha256sum build/rig-bin/* > "$t/BUILD-INFO.txt" && mv BUILD-INFO.txt build/rig-bin/)

# card SLOT INNER [MONITOR] [POWER CONTROL]: one Radeon card behind its switch, for the script and for the rig
card() {
    local d=$t/root/sys/devices/pci0000:00/0000:01:00.0 c
    c=$d/0000:02:00.0/0000:03:00.0
    rm -rf "$t/root" "$t/build/link-sleep"
    mkdir -p "$d/link" "$c"/{link,power,hwmon/hwmon3,drm/card1/card1-DP-1} "$t"/root/sys/{bus/pci/devices,class/drm/card1} \
        "$t/root/proc/sys/kernel/random"
    ln -s "$d" "$c" "$t/root/sys/bus/pci/devices/"
    ln -s "$c" "$t/root/sys/class/drm/card1/device"
    echo made-up-boot > "$t/root/proc/sys/kernel/random/boot_id"
    echo 0x1002 | tee "$d/vendor" > "$c/vendor"
    echo 0x1478 > "$d/device"; echo 0x744c > "$c/device"
    echo "$1" > "$d/link/l1_aspm"; echo "$2" > "$c/link/l1_aspm"
    echo "${3:-disconnected}" > "$c/drm/card1/card1-DP-1/status"
    echo "${4:-on}" > "$c/power/control"
    echo active > "$c/power/runtime_status"; echo 5000 > "$c/power/autosuspend_delay_ms"
    echo 0 > "$c/gpu_busy_percent"
    sed -n '/"od_lines"/,/\]/s/^ *"\(.*:.*\|.*mV\)",\{0,1\}$/\1/p' rig/profiles/7900xt-oc.json > "$c/pp_od_clk_voltage"
    c=$c/hwmon/hwmon3
    echo 330000000 > "$c/power1_cap"; echo 100000000 > "$c/power1_average"
    echo sclk > "$c/freq1_label"; echo 2500000000 > "$c/freq1_input"
    echo junction > "$c/temp2_label"; echo 40000 > "$c/temp2_input"
}
links() { echo "$1" > "$t/root/sys/bus/pci/devices/0000:01:00.0/link/l1_aspm"; echo "$2" > "$t/root/sys/bus/pci/devices/0000:03:00.0/link/l1_aspm"; }

export RIG_SYSFS_ROOT=$t/root RIG_JOURNAL_CMD='echo no faults' RIG_STEADY_MS=50 RIG_WAIT_LIMIT_S=5
export PATH=$t/bin:/usr/bin:/bin
red=0
# go NAME EXIT [VARIABLE=VALUE...] -- ARGUMENTS: runs the script. has TEXT and not TEXT judge what it printed.
go() {
    local want=$2 got=0 vars=()
    name=$1
    shift 2
    while [ "$1" != -- ]; do vars+=("$1"); shift; done
    shift
    env "${vars[@]}" "$run" --out "$t/out" "$@" > "$t/log" 2>&1 || got=$?
    judge "exit $want" test "$got" = "$want"
}
judge() {
    local what=$1
    shift
    if "$@"; then echo "green $name: $what"; else echo "RED   $name: $what"; red=1; fi
}
has() { judge "prints: $1" grep -qF -- "$1" "$t/log"; }
not() { judge "not: $1" lacks "$1"; }
# shellcheck disable=SC2329 # called through judge
lacks() { ! grep -qF -- "$1" "$t/log"; }
running() { kill -0 "$(cat "$t/program.pid")" 2> /dev/null; }

switch="sudo $t/scripts/linux/link-sleep-switch.sh --apply"
restore_by_hand="echo 1 | sudo tee /sys/bus/pci/devices/0000:01:00.0/link/l1_aspm; echo 1 | sudo tee /sys/bus/pci/devices/0000:03:00.0/link/l1_aspm"
awake_by_hand="echo on | sudo tee /sys/bus/pci/devices/0000:03:00.0/power/control"

card 1 1
go "usage" 1 --
has "Usage:"; has "130 or 143 interrupted"; has "sudo link-sleep-switch.sh --apply off | on | awake | restore"
go "first" 0 -- run first
for us in 900 1000 1100; do judge "G1 after a launch of $us us: three starts" test -s "$t/out/G1-$us-3.txt"; done
has "== G2"; has "== the links now: slot=1 inner=1"; not "LINK SLEEP IS"
has "Next:  $switch off"; has "       then the two lspci commands that it prints"; has "       $run run off"
has "by hand, if the script fails: $run commands"; not "this shows the card's register"
go "first, without the rig" 0 -- --no-rig run first
has "       $run --no-rig run off"
go "off with link sleep on" 2 -- run off
has "needs slot=0 inner=0"; has "To change that: $switch off"
go "every run void" 3 SHORT=1 -- run first
has "== G2"; has "failed: G4-1100=rig6 G4-900=rig6 G2-1100=rig6 G2-900=rig6"
go "no host memory" 3 PROBE_EXIT=3 -- run first
has "== G2"; has "failed: P1=3"
go "wrong data" 3 PROBE_EXIT=4 -- run first
not "== G1"; has "failed: P1=4"; has "this block is not complete"; not "Next:"
go "a program ends with 0 and prints nothing" 3 SILENT=1 -- run first
has "failed: G1-900=no-result"; has "exit 0 but no result"; not "== G4"; not "Next:"

go "links change in a block" 4 CHANGE=1 -- run first
has "do not use it"; has "LINK SLEEP IS STILL OFF"; has "next block:   $switch on"; has "at the end:    $switch restore"

links 0 0
go "off" 0 -- run off
has "LINK SLEEP IS STILL OFF"; has "next block:   $switch on"; has "at the end:    $switch restore"; has "$run run on-again"
has "then the two lspci commands that it prints"
go "on-again with link sleep off" 2 -- run on-again
has "To change that: $switch on"
go "commands while off" 0 -- commands
for action in off on off-slot off-inner awake restore; do has "$switch $action"; done
has "$restore_by_hand"; has "this shows the card's register"
rm -f "$t/program.pid" "$t/out/state-after.txt"
name="TERM during off"
HANG=1 "$run" --out "$t/out" run off > "$t/log" 2>&1 &
pid=$!
for _ in {1..100}; do [ ! -s "$t/program.pid" ] || break; /usr/bin/sleep 0.1; done
judge "the program runs before the signal" running
kill "$pid"
got=0; wait "$pid" || got=$?
judge "exit 143" test "$got" = 143
/usr/bin/sleep 0.2
if running; then judge "the program is stopped" false; kill "$(cat "$t/program.pid")"; else judge "the program is stopped" true; fi
judge "state-after.txt" test -s "$t/out/state-after.txt"
has "LINK SLEEP IS STILL OFF"; has "next block:   $switch on"

card 0 0
go "off since the start of the PC" 0 -- run off
has "LINK SLEEP IS OFF, as it was"; has "to switch it on:                      $switch on"

card 1 1 disconnected auto
go "no monitor, power control auto" 0 -- state
has "no monitor is on the card"; has "$switch awake"
go "the card powers down in a block" 2 DOZE=1 -- run first
has "== P1"; has "refused: the card is powered down"; has "$switch awake"
go "powered down" 2 -- run first
has "refused: the card is powered down"; has "$switch awake"; not "== C1"
go "commands name the power control" 0 -- commands
has "$switch awake"; has "$awake_by_hand"
card 1 1 connected auto
go "monitor on the card" 0 -- state
not "no monitor is on the card"
not "sensor reads can keep the link awake"
go "a known sensor program runs" 0 PGREP_HIT=radeontop -- state
has "WARNING: radeontop is running"
go "an own sensor program runs" 0 SENSOR_PROGRAMS='my-meter|my-other-meter' PGREP_HIT=my-other-meter -- state
has "WARNING: my-other-meter is running"; not "my-meter is running"
go "an own sensor program that is not named" 0 PGREP_HIT=my-meter -- state
not "is running"

export PATH=$t/pilot:$PATH
links 0 0
go "queue full" 2 PILOT_EXIT=75 -- run off
has "pilot status"; has "--max-wait 300"; has "no free place"; has "LINK SLEEP IS"
go "pilot stops the block" 125 PILOT_EXIT=125 -- run off
has "do not use it"; has "LINK SLEEP IS"

name="the whole check"
judge "no root tool was called" test ! -e "$t/root-tools.log"
exit $red
