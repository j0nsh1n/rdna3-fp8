#!/usr/bin/env bash
# Does the PCIe link of the RX 7900 XT go to sleep after 1 ms without traffic, and does that make the launch after a
# long launch about 0.23 ms slower? The slow-down is described in measurements/rerun-2026-12.md, section 5.
# Each block of experiments records the state of both links before and after. The slot link joins the CPU to the card's
# switch, the inner link joins the switch to the GPU.
#
# Usage: link-sleep-test.sh [options] state        show the state of both links
#        link-sleep-test.sh [options] commands     show the root commands that switch link sleep, for the owner to run:
#                                                  sudo link-sleep-switch.sh --apply off | on | awake | restore
#        link-sleep-test.sh [options] run BLOCK    run one block of experiments
#
#   BLOCK      link sleep must be        experiments
#   first      on (any other: noted)     C1 P1 G1 G4 G2     about one minute on the card settles most of it
#   off        off on both links         C1 P1 G1           with first and on-again: is link sleep the cause
#   off-slot   off on the slot link      C1 P1 G1           only if "off" removed the step: which link was it
#   off-inner  off on the inner link     C1 P1 G1
#   on-again   on on both links          C1 P1 G1
#   rest       on on both links          P2 G3 G5 G6 G7 P5 G8
#   long       on on both links          P3                 only if P1 says anything but "present"
#
#   C1  cfg_wake.py: a read of the card's ports by the CPU after a quiet time, without a GPU program
#   P1  link_probe: what a read of the PC's memory pays after up to 3 ms of quiet
#   P2  the same in steps of 5 us around 1 ms       P3  the same for quiet times up to 600 ms
#   P5  P1 with one CPU core kept busy: does the PC's processor doze, and not the link
#   G1  launch_gap: the slow-down itself, after launches of 900, 1000 and 1100 us
#   G2  where the second launch loses the time      G3  the second launch reads no buffer
#   G4  the second launch takes no arguments        G5  the first launch reads the PC's memory every 200 us
#   G6  three launches: is the time lost once       G7  the length of the first launch at which it starts
#   G8  one launch after a pause of the PC
#
#   --dry-run            print every command, run nothing, write nothing
#   --rehearse-gfx1201   use the RX 9070 XT (1002:7550) instead; "first" and "rest" become C1 P1 P2 G4
#   --no-rig             run the programs directly: when the rig refuses, for example at stock settings.
#                        Without it a block first builds the rig into rig/target/, if its source changed
#   --out DIR            results folder (default build/link-sleep/<UTC time>-<block>)
#
# It never changes a setting and never calls a root tool. That is for link-sleep-switch.sh in this folder: "commands" and the
# end of each block name its command that comes next. The first link state this script sees after each start of the PC goes
# to build/link-sleep/first-state.txt, as the state to put back. RIG_SYSFS_ROOT (default /) is the folder that holds sys/
# and proc/; with another folder only state, commands and --dry-run work.
# SENSOR_PROGRAMS adds your own sensor programs to the ones "state" warns about: their names, joined by |.
# Before a session, look at "pilot status": a block waits at most 5 minutes for a place in pilot's queue.
# Exit: 0 done, 1 usage, 2 refused, 3 an experiment failed, 4 a link changed state during the block,
#       125 or 137 pilot stopped the block, 130 or 143 interrupted.
set -euo pipefail

self=$(readlink -f "$0")
cd "$(dirname "$self")/../.."
root=${RIG_SYSFS_ROOT:-/}
root=${root%/}
real=1
[ -z "$root" ] || real=0

usage() { sed -n '2,/^set /s/^# \{0,1\}//p' "$self" >&2; exit 1; }
refuse() { echo "refused: $*" >&2; exit 2; }

dry=0 rehearse=0 rig=1 out="" inside=0
while [ $# -gt 0 ]; do
    case $1 in
        --dry-run) dry=1 ;;
        --rehearse-gfx1201) rehearse=1 ;;
        --no-rig) rig=0 ;;
        --out) out=${2:-}; [ -n "$out" ] || usage; shift ;;
        --inside-lock) inside=1 ;;
        -*) usage ;;
        *) break ;;
    esac
    shift
done
command=${1:-} block=${2:-}
case $command in
    state | commands) [ $# = 1 ] || usage ;;
    run) [ $# = 2 ] || usage ;;
    *) usage ;;
esac

# ---- The card and its two links ----

want=0x744c name="RX 7900 XT"
if [ $rehearse = 1 ]; then want=0x7550 name="RX 9070 XT" rig=0; fi

value() { cat "$1" 2> /dev/null || echo n/a; }
pci() { echo "$root/sys/bus/pci/devices/$1"; }

cards=()
for d in "$root"/sys/bus/pci/devices/*; do
    if [ "$(value "$d/vendor")" = 0x1002 ] && [ "$(value "$d/device")" = "$want" ]; then cards+=("$(basename "$d")"); fi
done
[ ${#cards[@]} = 1 ] || refuse "found ${#cards[@]} cards with 1002:${want#0x} ($name), need exactly one"
card=${cards[0]}
card_path=$(readlink -f "$(pci "$card")")
switch=$(basename "$(dirname "$(dirname "$card_path")")")
[ "$(value "$(pci "$switch")/vendor")$(value "$(pci "$switch")/device")" = 0x10020x1478 ] ||
    refuse "$switch, two steps above the card, is not the card's own switch (1002:1478)"

l1() { value "$(pci "$1")/link/l1_aspm"; }
links() { echo "slot=$(l1 "$switch") inner=$(l1 "$card")"; }

slot_file=/sys/bus/pci/devices/$switch/link/l1_aspm
inner_file=/sys/bus/pci/devices/$card/link/l1_aspm
power_file=/sys/bus/pci/devices/$card/power/control

# After the owner's first command the links no longer show what to put back, so the first state of each boot is kept.
boot=$(value "$root/proc/sys/kernel/random/boot_id")
kept=build/link-sleep/first-state.txt
first=$(sed -n "s/^$boot //p" "$kept" 2> /dev/null || true)
if [ -z "$first" ]; then
    first=$(links)
    if [ $dry = 0 ] && [ $real = 1 ]; then
        mkdir -p "$(dirname "$kept")"
        echo "$boot $first" >> "$kept"
    fi
fi

# sw ACTION: the owner's command for the switch script. again: this script with the options it was given.
sw() { echo "sudo $(dirname "$0")/link-sleep-switch.sh$([ $rehearse = 0 ] || echo " --rehearse-gfx1201") --apply $1"; }
again=$0
if [ $rehearse = 1 ]; then again+=" --rehearse-gfx1201"; elif [ $rig = 0 ]; then again+=" --no-rig"; fi

# set_links "slot=X inner=Y": the same by hand
set_links() {
    local slot=${1#slot=} inner=${1#*inner=}
    echo "echo ${slot% *} | sudo tee $slot_file; echo $inner | sudo tee $inner_file"
}

need_power() {
    [ "$(value "$(pci "$card")/power/runtime_status")" != suspended ] ||
        refuse "the card is powered down. To wake it and keep it on: $(sw awake)   (undo: the same with \"auto\")"
}

link_note() {
    local now
    now=$(links)
    echo "== the links now: $now"
    case $now in *=0*) ;; *) return 0 ;; esac
    if [ "$now" = "$first" ]; then
        echo "LINK SLEEP IS OFF, as it was when this script first looked after the start of the PC."
        echo "  to switch it on:                      $(sw on)"
    else
        echo "LINK SLEEP IS STILL OFF. The first state seen since the start of the PC was $first."
        echo "  to switch it on for the next block:   $(sw on)"
        echo "  to put everything back at the end:    $(sw restore)"
    fi
}

show_state() {
    local d f monitors=0
    echo "time $(date -u +%Y-%m-%dT%H:%M:%SZ) kernel $(uname -r) boot $boot"
    echo "card $card 1002:${want#0x} $name, power state $(value "$(pci "$card")/power/runtime_status"), power control $(value "$(pci "$card")/power/control")"
    for d in "$switch" "$card"; do
        [ "$d" = "$switch" ] && echo "slot link, $switch:" || echo "inner link, $card:"
        for f in link/l1_aspm current_link_speed current_link_width max_link_speed max_link_width; do
            echo "  $f $(value "$(pci "$d")/$f")"
        done
    done
    echo "aspm policy $(value "$root/sys/module/pcie_aspm/parameters/policy")"
    echo "amdgpu aspm parameter $(value "$root/sys/module/amdgpu/parameters/aspm") (-1: follow the PC)"
    echo "PCIe block version $(for f in major minor revision; do
        value "$(pci "$card")/ip_discovery/die/0/PCIE/0/$f"; done | paste -sd.) (7.4.0 or 7.6.0: the driver sets the 1 ms timer)"
    for f in "$(pci "$card")"/drm/card*/card*-*/status; do
        [ "$(value "$f")" = connected ] || continue
        monitors=1
        echo "WARNING: a monitor is on the card ($(basename "$(dirname "$f")")); its traffic can keep the link awake"
    done
    if [ $monitors = 0 ] && [ "$(value "$(pci "$card")/power/control")" = auto ]; then
        echo "WARNING: no monitor is on the card, so Linux powers it down when no program uses it for" \
            "$(value "$(pci "$card")/power/autosuspend_delay_ms") ms. To keep it on: $(sw awake)"
    fi
    if [ $real = 1 ]; then
        IFS='|' read -r -a own <<< "${SENSOR_PROGRAMS:-}"
        for f in lact radeontop nvtop amdgpu_top corectrl coolercontrold btop "${own[@]}"; do
            pgrep -x "${f:0:15}" > /dev/null && echo "WARNING: $f is running; sensor reads can keep the link awake"
        done
    fi
    return 0
}

show_commands() {
    cat << END
For the owner: these need root, and this script will not run them. They last until the next restart.
  link sleep off, both links:   $(sw off)
  link sleep on, both links:    $(sw on)
  off on the slot link only:    $(sw off-slot)
  off on the inner link only:   $(sw off-inner)
  keep the card powered on when it has no monitor, before the first block:
                                $(sw awake)   (undo: the same with "auto")
  put everything back at the end, as it was before the first of these:
                                $(sw restore)
  read the result back:         $0 state
  independent check:            sudo lspci -vv -s ${switch#0000:} | grep LnkCtl:; sudo lspci -vv -s ${card#0000:} | grep LnkCtl:
                                "state" shows what Linux has noted, this shows the card's register: a line must name L1
                                if link sleep is on for that link, and must not name it if link sleep is off
  if "on" still reads 0:        echo powersave | sudo tee /sys/module/pcie_aspm/parameters/policy   (the BIOS left sleep
                                off; this changes every device in the PC; undo: the same with "default")
If the switch script fails, the same by hand ("restore" then knows nothing of it):
  both links:                   echo 0 | sudo tee $slot_file $inner_file   (on: the same with 1)
  first state seen since the start of the PC ($first):
                                $(set_links "$first")
  keep the card powered on:     echo on | sudo tee $power_file   (undo: the same with "auto")
END
    if [ "$(l1 "$switch")" = n/a ] || [ "$(l1 "$card")" = n/a ]; then
        cat << END
A link shows no l1_aspm file: Linux does not control sleep on it, or one end does not support it. Then use, in this order:
  every device in the PC:       echo performance | sudo tee /sys/module/pcie_aspm/parameters/policy   (undo: default)
  the BIOS option for ASPM on the graphics slot, after a photo of the page
END
    fi
    echo "Not a clean test: the driver option amdgpu.aspm=0. It only skips the driver's own set-up."
}

case $command in
    state) show_state; exit 0 ;;
    commands) show_commands; exit 0 ;;
esac

# ---- The block ----

case $block in
    first) need="" steps="C1 P1 G1 G4 G2" ;;
    off) need="slot=0 inner=0" steps="C1 P1 G1" ;;
    off-slot) need="slot=0 inner=1" steps="C1 P1 G1" ;;
    off-inner) need="slot=1 inner=0" steps="C1 P1 G1" ;;
    on-again) need="slot=1 inner=1" steps="C1 P1 G1" ;;
    rest) need="slot=1 inner=1" steps="P2 G3 G5 G6 G7 P5 G8" ;;
    long) need="slot=1 inner=1" steps="P3" ;;
    *) usage ;;
esac
if [ $rehearse = 1 ]; then
    case $block in
        first | rest) steps="C1 P1 P2 G4" ;;
        long) ;;
        *) steps="C1 P1" ;;
    esac
fi
before=$(links)
if [ -n "$need" ] && [ "$before" != "$need" ]; then
    show_commands >&2
    case $block in off*) action=$block ;; *) action=on ;; esac
    refuse "block $block needs $need, but the links read $before. To change that: $(sw "$action")"
fi
need_power
[ "$before" = "slot=1 inner=1" ] ||
    echo "NOTE: link sleep is not on for both links ($before). \"absent\" then says nothing about the slow-down."
[ $dry = 1 ] || [ $real = 1 ] || refuse "RIG_SYSFS_ROOT is set: only state, commands and --dry-run work with it"

suffix="" allow=() size=()
if [ $rehearse = 1 ]; then suffix=.gfx1201 allow=(--allow gfx1201) size=(--mib 256); fi
probe=build/rig-bin/link_probe$suffix
gap=build/rig-bin/launch_gap$suffix

if [ $dry = 0 ]; then
    for p in "$probe" "$gap"; do
        if [ ! -x "$p" ] || ! grep -qF "$(sha256sum "$p")" build/rig-bin/BUILD-INFO.txt; then
            refuse "$p is missing or not the last checked build; run scripts/rig/build-examples.sh${suffix:+ --rehearsal}"
        fi
    done
    [ -n "$out" ] || out=build/link-sleep/$(date -u +%Y%m%dT%H%M%SZ)-$block${suffix}
    # A build is a heavy job: with pilot it runs inside the block's job.
    if [ $rig = 1 ] && { [ $inside = 1 ] || ! command -v pilot > /dev/null; }; then
        cargo build -q --release --manifest-path rig/Cargo.toml
    fi
fi
out=${out:-build/link-sleep/TIME-$block${suffix}}

# Every program is started with & and awaited here: bash answers a signal at once only while it waits.
child="" busy="" recording=0
await() {
    local rc=0
    child=$!
    wait "$child" || rc=$?
    child=""
    return $rc
}

# Runs at every end of a block, also after Ctrl-C or a TERM signal. The rig puts its GPU program in a process group of its
# own, so stopping the rig does not stop the program.
# shellcheck disable=SC2329 # called by the trap
finish() {
    local p
    trap - INT TERM HUP
    for p in $busy $child $([ -z "$child" ] || pgrep -P "$child"); do kill "$p" 2> /dev/null || true; done
    [ -z "$child" ] || wait "$child" 2> /dev/null || true
    [ $recording = 0 ] || show_state > "$out/state-after.txt"
    link_note
}
if [ $dry = 0 ]; then
    trap finish EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM HUP
fi

# The whole block is one job, so nothing else uses the card between two of its programs.
options=(--out "$out")
[ $rehearse = 0 ] || options+=(--rehearse-gfx1201)
[ $rig = 1 ] || options+=(--no-rig)
if [ $inside = 0 ] && command -v pilot > /dev/null; then
    job=(pilot run --gpu --name "link-sleep.$block" --mem 6 --cores 4 --max-wait 300 --
        "$self" --inside-lock "${options[@]}" run "$block")
    if [ $dry = 0 ]; then
        pilot status || true
        rc=0
        "${job[@]}" &
        await || rc=$?
        case $rc in
            [0-4]) trap - EXIT ;; # the block itself has said how the links are
            75) refuse "pilot had no free place within 5 minutes; see \"pilot status\", then run the same command again" ;;
            *) echo "pilot stopped the block, exit $rc: do not use it" >&2 ;;
        esac
        exit $rc
    fi
    echo "the block runs as one job:"
    echo "  ${job[*]}"
elif [ $inside = 0 ]; then
    echo "pilot not found: running without a GPU lock; keep the card otherwise idle" >&2
fi

# Sensor reads wake the link. At the rig's normal period of 10 ms about one launch in ten escapes the slow-down.
export RIG_SAMPLE_MS=200
export PROBE_LABEL="block=$block $before"

# What went wrong, as NAME=EXIT of the program or NAME=rigEXIT of the rig. A wrong value (4), a wrong clock (5), host reads
# that did not reach the PC (6), no result (no-result), a driver fault (rig11) or a refusal (2, rig2) makes everything after
# it worthless. Two
# failures leave work to do: no host memory (3), which most launch tests do not need, and three void runs (rig6).
failed=() stop=0
fail() { # NAME CODE
    failed+=("$1=$2")
    case $2 in 3 | rig6) ;; *) stop=1 ;; esac
}

# direct NAME COMMAND...: three fresh processes. For what the rig cannot wrap or refuses.
direct() {
    local tag=$1 i rc cmd
    shift
    for i in 1 2 3; do
        cmd=("$@")
        [[ " $* " != *" --mode "* ]] || cmd+=(--csv "$out/$tag-$i.csv")
        if [ $dry = 1 ]; then echo "  ${cmd[*]}   > $out/$tag-$i.txt"; continue; fi
        rc=0
        timeout 300 "${cmd[@]}" > "$out/$tag-$i.txt" 2>&1 &
        await || rc=$?
        [ $rc = 0 ] || { echo "$tag: exit $rc, see $out/$tag-$i.txt" >&2; fail "$tag" $rc; return 0; }
        grep -qE '^(first |RIG mark=timed-end)' "$out/$tag-$i.txt" ||
            { echo "$tag: exit 0 but no result, see $out/$tag-$i.txt" >&2; fail "$tag" no-result; return 0; }
        sleep 2
    done
}

# rigged NAME SPEC: three fresh processes under the rig, which also checks settings, heat and driver faults.
rigged() {
    local tag=$1 spec=rig/tests/$2.json rc=0 code
    if [ $dry = 1 ]; then echo "  RIG_SAMPLE_MS=200 rig/target/release/rig run $spec --out $out/$tag"; return 0; fi
    need_power # the rig would wait 10 minutes for sensor readings
    rig/target/release/rig run "$spec" --out "$out/$tag" > "$out/$tag.txt" 2>&1 &
    await || rc=$?
    case $rc in
        0) ;;
        3) echo "$tag: results written; the spread between processes is wide, compare the verdicts" >&2 ;;
        2) echo "$tag: the rig refused to start, see $out/$tag.txt; --no-rig runs without it" >&2; fail "$tag" rig2 ;;
        4) # the rig's own code; the program's is in the record of the run that failed
            code=$(sed -n '/"reason": "child exited with status Some/{s/.*Some(\([0-9]*\)).*/\1/p;q}' "$out/$tag"/repeat-*.json)
            echo "$tag: the program ended with exit ${code:-unknown}, see $out/$tag/" >&2
            fail "$tag" "${code:-rig4}" ;;
        6) echo "$tag: no result, three runs were void, see $out/$tag/repeat-*.json" >&2; fail "$tag" rig6 ;;
        *) echo "$tag: rig exit $rc, see $out/$tag.txt" >&2; fail "$tag" "rig$rc" ;;
    esac
}

# probe_run NAME SPEC ARGS... and gap_run NAME SPEC ARGS...: the rig when it can, else the same program directly.
probe_run() { if [ $rig = 1 ]; then rigged "$1" "$2"; else direct "$1" "$probe" "${@:3}" "${allow[@]}"; fi; }
gap_run() {
    if [ $rig = 1 ]; then rigged "$1" "$2"; else direct "$1" "$gap" "${@:3}" "${size[@]}" "${allow[@]}"; fi
}

# 300 repeats last at least 0.3 s: the rig voids a run whose timed part holds no sensor reading.
chain=(--mode chain --reps 300)

step() {
    case $1 in
        C1) # the same question from the CPU's side, without a GPU program
            local cmd=(python3 -I scripts/linux/cfg_wake.py --root "${root:-/}" "$switch" "$card") rc=0
            if [ $dry = 1 ]; then echo "  ${cmd[*]}   > $out/C1.txt"; return 0; fi
            "${cmd[@]}" > "$out/C1.txt" 2>&1 &
            await || rc=$?
            [ $rc = 0 ] || echo "C1: exit $rc, see $out/C1.txt; the other experiments do not depend on it" >&2 ;;
        P1) probe_run P1 linkprobe-step --mode step ;;
        P2) probe_run P2 linkprobe-edge --mode edge ;;
        P3) probe_run P3 linkprobe-long --mode long ;;
        P5) # a busy core keeps the PC's processor from dozing
            if [ $dry = 1 ]; then echo "  (one CPU core runs an endless loop during P5)"; else
                while :; do :; done & busy=$!
            fi
            probe_run P5 linkprobe-step --mode step
            [ -z "$busy" ] || kill "$busy"
            busy="" ;;
        G1) for us in 900 1000 1100; do direct "G1-$us" "$gap" 512 30 "$us"; done ;;
        G2) gap_run G2-1100 launchgap-read-1100 "${chain[@]}" --spin 1100
            gap_run G2-900 launchgap-read-900 "${chain[@]}" --spin 900 ;;
        G3) gap_run G3-1100 launchgap-nobuf-1100 "${chain[@]}" --spin 1100 --next nobuf
            gap_run G3-900 launchgap-nobuf-900 "${chain[@]}" --spin 900 --next nobuf ;;
        G4) gap_run G4-1100 launchgap-noarg-1100 "${chain[@]}" --spin 1100 --next noarg
            gap_run G4-900 launchgap-noarg-900 "${chain[@]}" --spin 900 --next noarg ;;
        G5) gap_run G5 launchgap-keep-1100 "${chain[@]}" --spin 1100 --keep 200 ;;
        G6) gap_run G6 launchgap-three-1100 "${chain[@]}" --spin 1100 --launches 3 ;;
        G7) gap_run G7 launchgap-sweep --mode sweep --reps 100 ;;
        G8) gap_run G8 launchgap-pause --mode pause --next noarg ;;
    esac
}

# The RX 9070 XT keeps kernel arguments in its own memory unless told otherwise.
if [ $rehearse = 1 ]; then export HIP_FORCE_DEV_KERNARG=0; fi

if [ $dry = 1 ]; then
    show_state
    echo "environment: RIG_SAMPLE_MS=$RIG_SAMPLE_MS PROBE_LABEL=\"$PROBE_LABEL\"" \
        "HIP_FORCE_DEV_KERNARG=${HIP_FORCE_DEV_KERNARG:-(unset)}"
else
    mkdir -p "$out"
    recording=1
    show_state | tee "$out/state-before.txt"
fi
for s in $steps; do
    echo "== $s"
    step "$s"
    [ $stop = 0 ] || break
done
if [ $dry = 0 ]; then
    echo "== results in $out"
    grep -rHE '^(result|args_in|verdict|edge|group|baseline|first |second |RIG metric=(second|gap_second|arg|first_read|third)_us)' \
        "$out" --include='*.txt' | sed "s#^$out/##" || true
fi
after=$(links)
if [ "$after" != "$before" ]; then
    echo "the links changed from \"$before\" to \"$after\" during the block: do not use it" >&2
    exit 4
fi
echo "== next"
if [ ${#failed[@]} != 0 ]; then
    echo "nothing yet: this block is not complete. Look at the lines above, then run it again." >&2
    echo "failed: ${failed[*]}" >&2
    exit 3
fi
case $block in
    first) echo "Next:  $(sw off)"
        echo "       then the two lspci commands that it prints"
        echo "       $again run off"
        echo "After on-again, if P1 said anything but present: $again run long"
        echo "The same switch by hand, if the script fails: $again commands" ;;
    off*) sw on
        echo "then the two lspci commands that it prints"
        echo "$again run on-again" ;;
    on-again) echo "$again run rest"
        echo "or, to stop here: $(sw restore)" ;;
    *) echo "nothing: this block is complete. At the end of the session: $(sw restore)" ;;
esac
