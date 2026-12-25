#!/usr/bin/env bash
# Checks link-sleep-switch.sh against made-up sysfs trees, without root and without a card. Works in
# build/link-sleep-switch-check/, takes a few seconds. Root is made up with LINK_SLEEP_UID=0, which the script accepts only when
# RIG_SYSFS_ROOT names another folder. Every run has an empty environment, no PATH, and a trace of each command.
# Usage: link-sleep-switch-check.sh [SCRIPT]   (default: the script in the folder above)
# Exit: 0 all green, 1 a case is red.
set -euo pipefail

[ $EUID != 0 ] || { echo "do not run this check as root" >&2; exit 1; }
script=$(readlink -f "${1:-$(dirname "$0")/../link-sleep-switch.sh}")
cd "$(dirname "$(readlink -f "$0")")/../../.."
t=$PWD/build/link-sleep-switch-check
rm -rf "$t"
mkdir -p "$t"
r=$t/root

# tree BUS_SWITCH BUS_CARD SLOT INNER POWER [DEVICE]: one card behind its switch
tree() {
    local d=$r/sys/devices/pci0000:00/0000:$1:00.0 c
    c=$d/0000:ff:00.0/0000:$2:00.0
    mkdir -p "$d"/{link,power} "$c"/{link,power} "$r"/{run,sys/bus/pci/devices}
    ln -s "$d" "$c" "$r/sys/bus/pci/devices/"
    echo 0x1002 | tee "$d/vendor" > "$c/vendor"
    echo 0x1478 > "$d/device"; echo "${6:-0x744c}" > "$c/device"
    echo "$3" > "$d/link/l1_aspm"; echo "$4" > "$c/link/l1_aspm"
    echo on > "$d/power/control"; echo "$5" > "$c/power/control"
    echo active > "$c/power/runtime_status"
    slot=${d#"$r/"}/link/l1_aspm inner=${c#"$r/"}/link/l1_aspm power=${c#"$r/"}/power/control
}
card() { rm -rf "$r"; tree "$@"; }
saved=run/link-sleep-switch.saved

red=0
judge() {
    local what=$1
    shift
    if "$@"; then echo "green $name: $what"; else echo "RED   $name: $what"; red=1; fi
}
# shellcheck disable=SC2329 # called through judge
same() { [ "$1" = "$2" ] || { echo "      got \"$1\", wanted \"$2\""; return 1; }; }
# shellcheck disable=SC2329 # called through judge
absent() { ! grep -qF -- "$1" "$t/log"; }
lacks() { judge "not: $1" absent "$1"; }
has() { judge "prints: $1" grep -qF -- "$1" "$t/log"; }
last() { judge "last line: $1" same "$(tail -1 "$t/log")" "$1"; }
snapshot() { find "$r" -printf '%P|%y|%T@|%s|%l\n' | sort; }

# go NAME EXIT UID "FILES WRITTEN" ARGUMENTS...: runs the script, compares the whole tree before and after
go() {
    local want=$2 user=$3 files=$4 got=0
    name=$1
    shift 4
    find "$r" -exec touch -h -d 2001-01-01 {} + # a write of the same value must show too
    snapshot > "$t/before"
    env -i PATH=/nonexistent RIG_SYSFS_ROOT="$r" LINK_SLEEP_UID="$user" PS4='+ ' BASH_XTRACEFD=9 \
        /bin/bash -x "$script" "$@" > "$t/log" 2>&1 9>> "$t/trace" || got=$?
    snapshot > "$t/after"
    judge "exit $want" same $got "$want"
    # A new file also changes its folder's time. The state file is the only one that may be new.
    judge "writes: ${files:-nothing}" same \
        "$(comm -3 "$t/before" "$t/after" | sed 's/^\t//; s/|.*//' | sort -u | grep -vx run | paste -sd' ')" \
        "$(tr ' ' '\n' <<< "$files" | sort -u | paste -sd' ')"
}
# now SLOT INNER POWER
now() { judge "values $*" same "$(cat "$r/$slot" "$r/$inner" "$r/$power" | paste -sd' ')" "$*"; }
kept() { judge "saved: $1" same "$(cat "$r/$saved")" "$1"; }

card 01 03 1 1 auto
go "status" 0 1000 "" status
has "slot link   0000:01:00.0 l1_aspm 1"; has "inner link  0000:03:00.0 l1_aspm 1"; has "power/control auto"
has "runtime_status active"; has "saved       nothing"; last "link sleep now: slot ON, inner ON"

for action in off off-slot off-inner on awake auto; do
    go "$action without --apply" 0 1000 "" $action
    has "would write"; has "nothing was changed"; last "link sleep now: slot ON, inner ON"
    go "$action without --apply, as root" 0 0 "" $action
    go "$action --apply without root" 2 1000 "" --apply $action
    has "a change needs root"
done
for folder in "" / // /. /proc/self/root; do
    name="the made-up user number on the real system, RIG_SYSFS_ROOT=\"$folder\"" got=0
    env -i LINK_SLEEP_UID=0 RIG_SYSFS_ROOT="$folder" /bin/bash "$script" --apply off > "$t/log" 2>&1 || got=$?
    judge "exit 2" same $got 2
    has "a change needs root"
done
# No test may be root, so this copy only believes that it is.
# shellcheck disable=SC2016 # the dollar sign is part of the pattern
sed 's/\$EUID/0/g' "$script" > "$t/as-root.sh"
judge "the copy differs" test "$(grep -c EUID "$script")" -gt "$(grep -c EUID "$t/as-root.sh")"
real=$script script=$t/as-root.sh
go "real root with another folder" 2 0 "" --apply off
has "RIG_SYSFS_ROOT is for tests without root"
script=$real

go "restore with nothing saved" 2 0 "" --apply restore
has "nothing to put back; link sleep now: slot ON, inner ON"
go "usage" 1 0 ""
has "Usage: link-sleep-switch.sh"; has "a value did not hold"
go "unknown action" 1 0 "" --apply of
go "unknown option" 1 0 "" --aply off
go "two actions" 1 0 "" --apply off on

# Every action from a state in which each value it writes is a change
card 01 03 1 1 auto
go "off" 0 0 "$slot $inner $saved" --apply off
now 0 0 auto; kept "0000:03:00.0 1 1 auto"; has "l1_aspm: 1 -> 0"; last "link sleep now: slot OFF, inner OFF"
has "sudo lspci -vv -s 0000:01:00.0 | grep LnkCtl:"; has "sudo lspci -vv -s 0000:03:00.0 | grep LnkCtl:"
has "register is not checked"; lacks "NOTE"
go "awake" 0 0 "$power" --apply awake
now 0 0 on; has "control: auto -> on"; last "link sleep now: slot OFF, inner OFF"; lacks "lspci"
go "on" 0 0 "$slot $inner" on --apply
now 1 1 on; last "link sleep now: slot ON, inner ON"; has "lspci"
go "off-slot" 0 0 "$slot $inner" --apply off-slot
now 0 1 on; last "link sleep now: slot OFF, inner ON"; has "lspci"
go "off-inner" 0 0 "$slot $inner" --apply off-inner
now 1 0 on; last "link sleep now: slot ON, inner OFF"; has "lspci"
go "auto" 0 0 "$power" --apply auto
now 1 0 auto; kept "0000:03:00.0 1 1 auto"
go "awake again" 0 0 "$power" --apply awake
go "status with a saved state" 0 1000 "" status
has "slot 1, inner 1, power auto"; has "--apply restore"
go "restore without --apply" 0 1000 "" restore
has "would write auto"
go "restore without root" 2 1000 "" --apply restore
go "restore" 0 0 "$slot $inner $power $saved" --apply restore
now 1 1 auto; kept ""; last "link sleep now: slot ON, inner ON"; has "lspci"; lacks "NOT put back"
go "restore twice" 2 0 "" --apply restore
has "nothing to put back"; lacks "changed nothing"
go "status after restore" 0 1000 "" status
has "saved       nothing"

card c4 c6 0 1 on
go "other addresses, other start" 0 0 "$slot $inner $saved" --apply off-inner
now 1 0 on; kept "0000:c6:00.0 0 1 on"
go "auto" 0 0 "$power" --apply auto
go "restore a mixed start" 0 0 "$slot $inner $power $saved" --apply restore
now 0 1 on

card 01 03 0 0 auto
go "link sleep is off before the first change" 0 0 "$slot $inner $saved" --apply on
has "NOTE: before this first change link sleep was not on for both links: slot OFF, inner OFF"
go "restore goes back to off, and says so" 0 0 "$slot $inner $power $saved" --apply restore
now 0 0 auto; last "link sleep now: slot OFF, inner OFF"; lacks "everything"

# A file that takes the write and then reads differently: this one of the script's own process prints 8 digits
card 01 03 1 1 auto
ln -sf /proc/self/coredump_filter "$r/$inner"
go "a value that does not hold" 3 0 "$slot $saved" --apply off
has "FAILED"; has "wrote 0, reads 00000000"
has "not everything holds"
card 01 03 1 1 auto
chmod 444 "$r/$slot"
go "a write that is refused" 3 0 "$inner $saved" --apply off
has "was 1, wrote 0, reads 1"
now 1 0 auto

for missing in slot inner; do
    card 01 03 1 1 auto
    rm "$r/${!missing}"
    go "$missing link file missing" 2 0 "" --apply off
    has "is missing or not readable"
    go "$missing link file missing, awake" 0 0 "$power $saved" --apply awake
    has "NOTE: before this first change"; has "$missing unknown"
    go "$missing link file missing, restore" 0 0 "$([ $missing = slot ] && echo "$inner" || echo "$slot") $power $saved" --apply restore
done
card 01 03 1 1 auto
rm "$r/$slot"
go "a link file that comes later, awake" 0 0 "$power $saved" --apply awake
echo 1 > "$r/$slot"
go "a link file that comes later, off" 0 0 "$slot $inner" --apply off
go "a link file that comes later, restore" 0 0 "$inner $power $saved" --apply restore
has "NOT put back"; has "0000:01:00.0/link/l1_aspm (reads 0)"; last "link sleep now: slot OFF, inner ON"
card 01 03 1 1 auto
rm "$r/$power"
go "power file missing" 2 0 "" --apply awake

card 01 03 1 1 auto
go "off before a file goes away" 0 0 "$slot $inner $saved" --apply off
rm "$r/$inner"
go "restore with a file gone" 3 0 "$slot $power" --apply restore
kept "0000:03:00.0 1 1 auto"

card 01 03 1 1 auto
rm -r "$r/run"
go "the state cannot be saved" 2 0 "" --apply off
has "cannot save"
card 01 03 1 1 auto
echo "0000:0a:00.0 1 1 auto" > "$r/$saved"
go "the saved state is of another card" 2 0 "" --apply off
has "holds something else"

card 01 03 1 1 auto
echo suspended > "$r/${power%control}runtime_status"
for action in off off-slot off-inner on; do
    go "$action, the card is powered down" 2 0 "" --apply $action
    has "First: sudo $script --apply awake"
done
go "awake does not wake the card" 3 0 "$power $saved" --apply awake
has "FAILED  the card did not power up: runtime_status suspended"; kept "0000:03:00.0 1 1 auto"
go "restore, the card is powered down" 0 0 "$slot $inner $power $saved" --apply restore

# half NAME EXIT OUTPUT [HOOK]: runs "off" with its output going to OUTPUT and its errors to the log
half() {
    local want=$2 got=0
    name=$1
    card 01 03 1 1 auto
    { env -i PATH=/nonexistent RIG_SYSFS_ROOT="$r" LINK_SLEEP_UID=0 BASH_ENV="${4:-}" SLOT="$r/$slot" \
        /bin/bash "$script" --apply off > "$3" 2> "$t/log"; } 2> /dev/null || got=$? # without bash's own "Terminated"
    judge "exit $want" same $got "$want"
    has "stopped half-way"; has "sudo $script --apply restore"; kept "0000:03:00.0 1 1 auto"
}
half "the output cannot be written" 3 /dev/full
now 0 0 auto
# Before each command of the script the hook looks at the slot link, and stops the script as soon as it reads 0.
cat > "$t/hook" << 'END'
set -T
trap 'read -r seen < "$SLOT"; [ "$seen" != 0 ] || { trap - DEBUG; kill -TERM $$; }' DEBUG
END
half "TERM between the two writes" 143 /dev/null "$t/hook"
now 0 1 auto
go "restore after the stop" 0 0 "$slot $inner $power $saved" --apply restore
now 1 1 auto

card 01 03 1 1 auto
tree 05 07 1 1 auto
go "two cards" 2 0 "" --apply off
has "found 2 cards"
card 01 03 1 1 auto 0x7550
go "only the other card" 2 0 "" --apply off
has "found 0 cards"
go "rehearsal" 0 0 "$slot $inner $saved" --rehearse-gfx1201 --apply off
has "sudo $script --rehearse-gfx1201 --apply restore"
card 01 03 1 1 auto
echo 0x1234 > "$r/${slot%link/l1_aspm}device"
go "no switch above the card" 2 0 "" --apply off
has "is not the card's own switch"

name="the whole check"
# Each traced command must be part of bash or a function of the script; a program, by name or by path, is neither.
programs() {
    local word
    sed -nE 's/^\++ //p' "$t/trace" | grep -vE '^[A-Za-z_]+(\[[^]]*\])?\+?=' | cut -d' ' -f1 | tr -d "'" | sort -u | while read -r word; do
        case $(type -t "$word" || true) in builtin | keyword) continue ;; esac
        grep -qE "^$word\(\) \{" "$script" || echo "$word"
    done
}
judge "the trace holds commands" test "$(grep -c '^+' "$t/trace")" -gt 1000
judge "no other program was started" same "$(programs | paste -sd' ')" ""
# The trees cannot show a write to a fixed path elsewhere, so the script's text must name none.
# shellcheck disable=SC2016 # the dollar signs are part of the pattern
judge "no write to any other path" same \
    "$(grep -v '^ *#' "$script" | grep -oE '(^|[^-])>+ *[^ ;]+' | sed -E 's/^.*> *//' | grep -vxE '&2|/dev/null|"\$(f|saved)"' | paste -sd' ')" ""
exit $red
