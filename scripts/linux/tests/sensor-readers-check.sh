#!/usr/bin/env bash
# Checks sensor-readers.sh against a made-up card with readers whose reads are known. Needs no root and no card, takes 10 s.
# Usage: sensor-readers-check.sh [SCRIPT]   (default: the script in the folder above)
# Exit: 0 all green, 1 a case is red.
set -euo pipefail

script=$(readlink -f "${1:-$(dirname "$0")/../sensor-readers.sh}")
cd "$(dirname "$(readlink -f "$0")")/../../.."
t=$PWD/build/sensor-readers-check
rm -rf "$t"
dev=$t/root/sys/devices/pci0000:00/0000:03:00.0
mkdir -p "$dev/hwmon/hwmon3" "$t"/{root/sys/bus/pci/devices,bin}
ln -s "$dev" "$t/root/sys/bus/pci/devices/"
echo 0x1002 > "$dev/vendor"; echo 0x744c > "$dev/device"
for f in gpu_metrics gpu_busy_percent mem_info_vram_used hwmon/hwmon3/temp1_input hwmon/hwmon3/temp1_label current_link_speed config; do echo 1 > "$dev/$f"; done

red=0
judge() {
    local what=$1
    shift
    if "$@"; then echo "green $name: $what"; else echo "RED   $name: $what"; red=1; fi
}
has() { judge "prints: $1" grep -qE -- "$1" "$t/log"; }
# shellcheck disable=SC2329 # called through judge
lacks() { ! grep -q -- "$1" "$t/log"; }
go() {
    local want=$2 got=0
    name=$1
    shift 2
    RIG_SYSFS_ROOT=$t/root "$@" > "$t/log" 2>&1 || got=$?
    judge "exit $want" test $got = "$want"
}

go "nobody reads" 0 "$script" 1
has "no sensor or link file was read"; has "keep a sensor or link file open: none"

# One reader opens the file each time, the other keeps it open. Neither may start before the watch does.
(/usr/bin/sleep 1; for _ in {1..10}; do read -r _ < "$dev/hwmon/hwmon3/temp1_input"; /usr/bin/sleep 0.1; done
    for _ in {1..5}; do read -r _ < "$dev/current_link_speed"; read -r _ < "$dev/config"; /usr/bin/sleep 0.05; done
    cat "$dev/mem_info_vram_used" "$dev/hwmon/hwmon3/temp1_label" > /dev/null) &
(exec 5< "$dev/gpu_busy_percent"; /usr/bin/sleep 1.5; read -r _ <&5; /usr/bin/sleep 3) & keeper=$!
go "two readers" 0 "$script" 4
has "temp1_input +10 reads, about one every 400 ms"; has "gpu_busy_percent +1 reads"; has "keep a sensor or link file open: .*\($keeper\)"
has "current_link_speed +5 reads"; has "config +5 reads"; has "by any program, at least:"; has "NOT SEEN: .*reads of the card's two"
judge "a memory counter is no sensor" lacks mem_info
judge "a label is no sensor" lacks temp1_label
wait

printf '#!/bin/bash\nexit 1\n' > "$t/bin/inotifywait"
chmod +x "$t/bin/inotifywait"
go "the watch fails" 2 env PATH="$t/bin:$PATH" "$script" 1
has "nothing was counted"
cp /usr/bin/sleep "$t/bin/my-meter"
"$t/bin/my-meter" 5 & meter=$!
go "an own sensor program" 0 env SENSOR_PROGRAMS=my-meter "$script" 1
has "known sensor programs that run: .*my-meter \($meter\)"
go "an own sensor program that is not named" 0 "$script" 1
judge "not listed" lacks my-meter
kill $meter
go "usage" 1 "$script" ten
echo 0x7550 > "$dev/device"
go "no such card" 2 "$script" 1
has "found 0 cards"
go "rehearsal" 0 "$script" --rehearse-gfx1201 1
exit $red
