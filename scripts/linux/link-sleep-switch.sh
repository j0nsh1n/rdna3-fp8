#!/bin/bash
# Switches the sleep of the RX 7900 XT's two PCIe links (ASPM L1), and keeps the card powered while no monitor is on it.
# This is the only script in this repository that changes a setting of the Linux PC. A restart undoes all of it.
#
# Usage: link-sleep-switch.sh [--rehearse-gfx1201] status              show the settings; needs no root
#        link-sleep-switch.sh [--rehearse-gfx1201] ACTION              show what ACTION would write; changes nothing
#        sudo link-sleep-switch.sh [--rehearse-gfx1201] --apply ACTION
#
#   off         no link sleep, on both links
#   off-slot    no link sleep on the slot link (CPU to the card's switch), sleep allowed on the inner one (switch to GPU)
#   off-inner   the other way round
#   on          sleep allowed on both links
#   awake       the card stays powered when no program uses it
#   auto        Linux may power the card down again
#   restore     put back the values from before the first change, then forget them
#
#   --rehearse-gfx1201   use the RX 9070 XT (1002:7550) instead
#
# It writes the two l1_aspm files, the card's power/control and /run/link-sleep-switch.saved, and starts no other program.
# l1_aspm shows what Linux has noted, not what the card's register holds. After a change of a link the script prints the
# lspci commands that read the register. Linux writes to the card only when its note changes: to write the same state
# again, apply the opposite action first.
# RIG_SYSFS_ROOT (default /) is the folder that holds sys/ and run/. In another folder LINK_SLEEP_UID stands in for the
# user number, so that the tests need no root. Real root may not name another folder.
# Exit: 0 done, 1 usage, 2 refused and nothing written, 3 a value did not hold or the script stopped half-way.
set -euo pipefail
umask 022

usage() {
    local line
    while IFS= read -r line && [[ $line = '#'* ]]; do [[ $line = '#!'* ]] || echo "${line#\#}"; done < "$0" >&2
    exit 1
}
refuse() { echo "refused, nothing written: $*" >&2; exit 2; }
value() { local v=""; { read -r v < "$1"; } 2> /dev/null || true; echo "${v:-n/a}"; }

root=${RIG_SYSFS_ROOT:-/}
uid=$EUID
if [ "$root" -ef / ]; then root=""; else # not by name: //, /. and /proc/self/root are the real system too
    [ $EUID != 0 ] || refuse "RIG_SYSFS_ROOT is for tests without root"
    uid=${LINK_SLEEP_UID:-$uid}
fi
root=${root%/}

apply=0 want=0x744c me=$0 action=""
for a in "$@"; do
    case $a in
        --apply) apply=1 ;;
        --rehearse-gfx1201) want=0x7550 me="$0 $a" ;;
        -*) usage ;;
        *) [ -z "$action" ] || usage; action=$a ;;
    esac
done
case $action in
    status) apply=0 ;;
    off | off-slot | off-inner | on | awake | auto | restore) ;;
    *) usage ;;
esac
[ $apply = 0 ] || [ "$uid" = 0 ] || refuse "a change needs root: sudo $me --apply $action"

# ---- The card and its two links ----

cards=()
for d in "$root"/sys/bus/pci/devices/*; do
    if [ "$(value "$d/vendor") $(value "$d/device")" = "0x1002 $want" ]; then cards+=("$d"); fi
done
[ ${#cards[@]} = 1 ] || refuse "found ${#cards[@]} cards with 1002:${want#0x}, need exactly one"
card=${cards[0]##*/}
switch=$(cd -P "${cards[0]}/../.." && echo "${PWD##*/}")
pci=$root/sys/bus/pci/devices
[ "$(value "$pci/$switch/vendor") $(value "$pci/$switch/device")" = "0x1002 0x1478" ] ||
    refuse "$switch, two steps above the card, is not the card's own switch (1002:1478)"
slot=$pci/$switch/link/l1_aspm
inner=$pci/$card/link/l1_aspm
power=$pci/$card/power/control
runtime=$(value "$pci/$card/power/runtime_status")
saved=$root/run/link-sleep-switch.saved

on_off() { case $(value "$1") in 0) echo OFF ;; 1) echo ON ;; *) echo unknown ;; esac; }
links_now() { echo "link sleep now: slot $(on_off "$slot"), inner $(on_off "$inner")"; }

# The saved state is one line: CARD SLOT INNER POWER. An empty file is no saved state.
was=()
if [ -s "$saved" ]; then read -r -a was <<< "$(value "$saved")"; fi

if [ "$action" = status ]; then
    echo "card        $card (1002:${want#0x}), runtime_status $runtime"
    echo "slot link   $switch l1_aspm $(value "$slot")"
    echo "inner link  $card l1_aspm $(value "$inner")"
    echo "power       $card power/control $(value "$power")"
    if [ ${#was[@]} = 0 ]; then echo "saved       nothing"; else
        echo "saved       card ${was[0]}, slot ${was[1]:-?}, inner ${was[2]:-?}, power ${was[3]:-?}; to put it back: sudo $me --apply restore"
    fi
    links_now
    exit 0
fi

# ---- What to write ----

[ ${#was[@]} = 0 ] || [ "${was[0]} ${#was[@]}" = "$card 4" ] || refuse "$saved holds something else: ${was[*]}"
files=("$slot" "$inner")
case $action in
    off) values=(0 0) ;;
    off-slot) values=(0 1) ;;
    off-inner) values=(1 0) ;;
    on) values=(1 1) ;;
    awake) files=("$power") values=(on) ;;
    auto) files=("$power") values=(auto) ;;
    restore)
        [ ${#was[@]} != 0 ] || refuse "nothing is saved, so there is nothing to put back; $(links_now)"
        files+=("$power") values=("${was[@]:1}") ;;
esac
case $action in off | off-slot | off-inner | on)
    # A card without power may not get the change, although Linux then notes it as made.
    [ "$runtime" = active ] ||
        refuse "the card is not powered up (runtime_status $runtime). First: sudo $me --apply awake" ;;
esac
lost=()
for i in "${!files[@]}"; do
    now=$(value "${files[i]}")
    if [ "${values[i]}" = n/a ]; then # not readable when the state was saved
        [ "$now" = n/a ] || lost+=("${files[i]} (reads $now)")
        unset "files[i]"
    elif [ "$now" = n/a ] && [ "$action" != restore ]; then
        refuse "${files[i]} is missing or not readable; see link-sleep-test.sh commands"
    fi
done

if [ $apply = 0 ]; then
    for i in "${!files[@]}"; do echo "would write ${values[i]} to ${files[i]} (now $(value "${files[i]}"))"; done
    echo "nothing was changed. To do it: sudo $me --apply $action"
    links_now
    exit 0
fi

# ---- Save once, write, read back ----

if [ ${#was[@]} = 0 ]; then
    now="$card $(value "$slot") $(value "$inner") $(value "$power")"
    { echo "$now" > "$saved"; } 2> /dev/null || true
    [ "$(value "$saved")" = "$now" ] || refuse "cannot save the present state to $saved"
    case $now in *" 1 1 "*) ;; *)
        echo "NOTE: before this first change link sleep was not on for both links: slot $(on_off "$slot"), inner $(on_off "$inner")." \
            "\"restore\" goes back to that, and cannot put back what is unknown. \"on\" switches both on." >&2 ;;
    esac
fi

# shellcheck disable=SC2329 # called by the trap
stopped() {
    [ $unfinished = 1 ] || return 0
    echo "stopped half-way: some values may be changed. To see them: $me status. To put back what was there: sudo $me --apply restore" >&2
    exit 3
}
unfinished=1
trap stopped EXIT

# Every write comes before the first output: an output that blocks or fails must not leave only one link changed.
old=()
for i in "${!files[@]}"; do old[i]=$(value "${files[i]}"); done
for i in "${!files[@]}"; do
    f=${files[i]}
    if [ -e "$f" ]; then { echo "${values[i]}" > "$f"; } 2> /dev/null || true; fi
done

bad=0
for i in "${!files[@]}"; do
    now=$(value "${files[i]}")
    if [ "$now" = "${values[i]}" ]; then echo "ok      ${files[i]}: ${old[i]} -> $now"; else
        echo "FAILED  ${files[i]}: was ${old[i]}, wrote ${values[i]}, reads $now" >&2
        bad=1
    fi
done
if [ "$action" = awake ]; then
    runtime=$(value "$pci/$card/power/runtime_status")
    [ "$runtime" = active ] || { echo "FAILED  the card did not power up: runtime_status $runtime" >&2; bad=1; }
fi
case $action in awake | auto) ;; *)
    echo "\"ok\" for a link means that Linux has noted the value. The card's register is not checked. To check it:"
    echo "  slot link:   sudo lspci -vv -s $switch | grep LnkCtl:"
    echo "  inner link:  sudo lspci -vv -s $card | grep LnkCtl:"
    echo "  A line must name L1 if link sleep is ON for that link, and must not name it if link sleep is OFF." ;;
esac
if [ $bad = 1 ]; then
    links_now
    echo "not everything holds. Look at: $me status. To put back what was there: sudo $me --apply restore, or restart" >&2
    unfinished=0
    exit 3
fi
if [ "$action" = restore ]; then
    [ ${#lost[@]} = 0 ] || echo "NOT put back, because it was not readable before the first change: ${lost[*]}" >&2
    echo "the saved values are back"
    links_now
    : > "$saved" # emptied, not deleted: deleting would need a second program
else
    echo "to put everything back at the end: sudo $me --apply restore"
    links_now
fi
unfinished=0
