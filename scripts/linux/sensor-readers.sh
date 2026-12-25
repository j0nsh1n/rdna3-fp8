#!/usr/bin/env bash
# How often is the RX 7900 XT's sensor data read, and which programs may be doing it? Each read can wake a sleeping PCIe
# link. Run it before a block of link-sleep-test.sh, never during one. It needs no root, reads nothing from the card and
# closes no program.
#
# It counts reads of the sensor files, the link speed and width files and the PCI config file of the card, whoever makes
# them. The counts are lower limits: Linux merges equal reads that come faster than inotifywait collects them. The names are
# only candidates: Linux does not tell a user without root which program made a read, and most programs hold such a file
# open for less than a millisecond.
#
# Usage: sensor-readers.sh [--rehearse-gfx1201] [SECONDS]   (default 10)
#   --rehearse-gfx1201   use the RX 9070 XT (1002:7550) instead
# RIG_SYSFS_ROOT (default /) is the folder that holds sys/. Exit: 0 done, 1 usage, 2 refused.
# SENSOR_PROGRAMS adds your own sensor programs to the known ones: their names as "ps -o comm" shows them, joined by |.
set -euo pipefail

want=0x744c
if [ "${1:-}" = --rehearse-gfx1201 ]; then want=0x7550; shift; fi
seconds=${1:-10}
[[ $# -le 1 && $seconds =~ ^[1-9][0-9]{0,3}$ ]] ||
    { echo "usage: sensor-readers.sh [--rehearse-gfx1201] [SECONDS]" >&2; exit 1; }
root=${RIG_SYSFS_ROOT:-/}
root=${root%/}
command -v inotifywait > /dev/null || { echo "refused: inotifywait is missing (package inotify-tools)" >&2; exit 2; }

cards=()
for d in "$root"/sys/bus/pci/devices/*; do
    if [ "$(cat "$d/vendor" "$d/device" 2> /dev/null | paste -sd' ')" = "0x1002 $want" ]; then cards+=("$(readlink -f "$d")"); fi
done
[ ${#cards[@]} = 1 ] || { echo "refused: found ${#cards[@]} cards with 1002:${want#0x}, need exactly one" >&2; exit 2; }
dev=${cards[0]}

echo "card ${dev##*/}, watching for $seconds s"
folders=("$dev")
for d in "$dev"/hwmon/hwmon*; do [ ! -d "$d" ] || folders+=("$d"); done
sensors='/(gpu_metrics|[a-z]+_busy_percent|pp_dpm_[a-z]+|pp_od_clk_voltage|[a-z]+[0-9]+_(input|average)|pwm[0-9]+|current_link_(speed|width)|config)$'
rc=0
reads=$(timeout "$seconds" inotifywait -m -q -e access --format '%w%f' --include "$sensors" "${folders[@]}") || rc=$?
[ $rc = 124 ] || { echo "refused: inotifywait stopped by itself, exit $rc: nothing was counted" >&2; exit 2; }
if [ -z "$reads" ]; then echo "no sensor or link file was read"; else
    echo "sensor and link files read, by any program, at least:"
    sort <<< "$reads" | uniq -c | sort -rn | while read -r n file; do
        printf '  %-28s %5d reads, about one every %d ms\n' "${file##*/}" "$n" $((seconds * 1000 / n))
    done
fi

# Every open file of the programs this user may look into, as "/proc/PID/fd/N TARGET"
open_files=$({ find /proc/[0-9]*/fd -maxdepth 1 -type l -printf '%p %l\n' 2> /dev/null || true; })
[ -n "$open_files" ] || { echo "refused: /proc shows no open files, not even of this script" >&2; exit 2; }
# holders PATTERN: the programs that have a file open whose path fits
holders() {
    local pids
    pids=$(grep -E " $1" <<< "$open_files" | cut -d/ -f3 | sort -un) || { echo none; return; }
    for pid in $pids; do echo "$(cat "/proc/$pid/comm" 2> /dev/null || echo ended) ($pid)"; done | paste -sd, | sed 's/,/, /g'
}
echo "your programs that keep a sensor or link file open: $(holders "$dev(/.*)?$sensors")"
nodes=()
for d in "$dev"/drm/{card,renderD}[0-9]*; do [ ! -d "$d" ] || nodes+=("${d##*/}"); done
echo "your programs that have the card open for graphics or compute:" \
    "$(holders "/dev/dri/($(IFS='|'; echo "${nodes[*]:-none}"))\$")"
known="ksystemstats|lact|radeontop|nvtop|amdgpu_top|corectrl|coolercontrold|btop${SENSOR_PROGRAMS:+|$SENSOR_PROGRAMS}"
echo "known sensor programs that run: $(pgrep -lx "$known" | awk '{print $2 " (" $1 ")"}' | paste -sd, | sed 's/,/, /g' | grep . || echo none)"
cat << END
NOT SEEN: which program made a read; sensor data asked for through /dev/dri or by the driver itself; reads of the card's two
switch ports; open files of other users' programs and of programs with special rights, such as the desktop's window manager.
A program in the last two lists need not read any sensor.
END
