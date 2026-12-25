#!/usr/bin/env bash
# Checks the verdicts, edges and exit codes of link_probe and launch_gap against a made-up card whose behaviour is known.
# THIS TESTS THE LOGIC, NOT THE HARDWARE: it needs no GPU, no HIP and no root, and a green result says nothing about how a
# real card behaves. The made-up card is examples/bandwidth/sim/hip/hip_runtime.h, which also explains the SIM_ variables.
# The expected values follow from the numbers given to the made-up card, not from what the programs once printed.
# Usage: sim-check.sh [SOURCES]   (default: examples/bandwidth; another folder checks a changed copy)
# Works in build/sim-check/, takes about one minute. CXX names the compiler (default g++).
# Exit: 0 all green, 1 a case is red or the programs do not build.
set -euo pipefail

sources=$(readlink -f "${1:-$(dirname "$0")/../../examples/bandwidth}")
cd "$(dirname "$(readlink -f "$0")")/../.."
t=$PWD/build/sim-check
rm -rf "$t"
mkdir -p "$t"

# A plain C++ compiler knows no launches (kernel<<<grid, block>>>), no GPU registers and no GPU address spaces. These rules
# replace them with calls of the made-up card. The source of read_kernel in launch_gap.hip shows no wait for its
# arguments. The compiled kernel waits after its first clock stamp (check_stamp_order.py demands it), so the stamp_min rule
# puts the wait there.
for f in link_probe.hip launch_gap.hip launch_gap_modes.h probe_common.h; do
    sed -E -e 's/(\w+)<<<(.+)>>>\((.*)\);/sim::launch("\1", \2, [\&] { \1(\3); });/' \
        -e 's/asm volatile\("" : : "[sv]"\([tv]\)\);//' \
        -e 's/asm volatile\("" : : "s".*\);/sim::wait_for_arguments();/' \
        -e 's/^typedef const volatile .* GlobalWord;/typedef sim::Pointer GlobalWord;/' \
        -e 's/stamp_min\(&t\[slot\], wall_clock64\(\)\);/{ const auto start = wall_clock64(); sim::wait_for_arguments(); stamp_min(\&t[slot], start); }/' \
        -e 's/where_args\(ArgPad,/where_args(ArgPad pad,/' \
        -e 's/__builtin_amdgcn_kernarg_segment_ptr\(\)/sim::argument_block(pad)/' \
        -e 's/ = src\[i\];/ = sim::read4(src, i);/' \
        -e 's/std::chrono::steady_clock/sim::Clock/g' "$sources/$f" > "$t/${f/%.hip/.cpp}"
done
if grep -nE '<<<|asm volatile\(""|__builtin_amdgcn|address_space|chrono::steady_clock' "$t"/*.{cpp,h} >&2; then
    echo "RED   the lines above fit no rule; update the rules in this script" >&2
    exit 1
fi
for p in link_probe launch_gap; do
    nice -n 10 "${CXX:-g++}" -std=c++17 -O2 -Iexamples/bandwidth/sim "$t/$p.cpp" -o "$t/$p" 2> "$t/$p.log" ||
        { cat "$t/$p.log" >&2; echo "RED   $p does not build for the made-up card" >&2; exit 1; }
done
cd "$t"

cases=0 red=0
# expect NAME EXIT PATTERN [VARIABLE=VALUE...] PROGRAM ARGUMENTS...: PATTERN must match a printed line
expect() {
    local name=$1 want=$2 pattern=$3 vars=() got=0 bad="" marks
    shift 3
    while [[ $1 = *=* ]]; do vars+=("$1"); shift; done
    env "${vars[@]}" "./$1" "${@:2}" > out.txt 2>&1 || got=$?
    [ $got = "$want" ] || bad+=" exit $got, wanted $want;"
    grep -qE -- "$pattern" out.txt || bad+=" no line with: $pattern;"
    if grep '^RIG' out.txt | grep -qvE '^RIG (mark=(timed-start|timed-end)|metric=[a-z0-9_]+ value=-?[0-9.e+-]+ unit=[A-Za-z/]+)$'; then
        bad+=" a RIG line the rig cannot read;"
    fi
    marks=$(grep '^RIG mark=' out.txt | paste -sd' ' || true)
    [ $got != 0 ] || [ -z "$marks" ] || [ "$marks" = "RIG mark=timed-start RIG mark=timed-end" ] || bad+=" marks: $marks;"
    cases=$((cases + 1))
    if [ -z "$bad" ]; then echo "green $name"; else
        echo "RED   $name:$bad"
        grep -E '^(verdict|edge|baseline)|cannot|bad' out.txt | head -5 || true
        red=$((red + 1))
    fi
}

# ---- link_probe: is there a step after 1 ms of quiet ----
expect "sleeps after 1 ms" 0 'verdict host_step present: .*step 23[12]' link_probe
expect "never sleeps" 0 'verdict host_step absent' SIM_SLEEP_US=-1 link_probe
expect "a small wake-up, 8 us" 0 'verdict host_step present' SIM_WAKE_US=8 link_probe
expect "a wake-up of 3 us is neither present nor absent" 0 'verdict host_step unclear' SIM_WAKE_US=3 link_probe
expect "other traffic every 10 ms" 0 'verdict host_step present' SIM_STRAY_US=10000 link_probe
expect "other traffic every 0.7 ms keeps it awake" 0 'verdict host_step absent' SIM_STRAY_US=700 link_probe
expect "other traffic every 1.25 ms: only some long waits are slow" 0 'verdict host_step unclear' SIM_STRAY_US=1250 link_probe
expect "sleeps after 50 us: early, not absent" 0 'verdict host_step early' SIM_SLEEP_US=50 link_probe
expect "sleeps after 4 ms: not seen by step" 0 'verdict host_step absent' SIM_SLEEP_US=4000 link_probe
expect "kept awake in every row" 0 'verdict host_step absent' link_probe --keep 300
expect "touches of card memory keep nothing awake" 0 'verdict host_step present' link_probe --keep 300 --keep-in card
expect "waits from the command line" 0 'verdict host_step present' link_probe --idles 500,1500 --samples 20
expect "card memory only" 0 'verdict card_step absent' link_probe --target card
for us in 60 232 400 900; do
    expect "a wake-up of $us us: the control row stays slow" 0 'group control: .*slow 100.0%, last touch 1[0-9]{3} us before' \
        SIM_WAKE_US=$us link_probe
done
expect "never sleeps: the control row is fast" 0 'group control: .*slow 0.0%' SIM_SLEEP_US=-1 link_probe

# ---- link_probe: where the edge is ----
expect "edge at 1041 us" 0 'edge between 1040 and 1045 us' SIM_SLEEP_US=1041 link_probe --mode edge
expect "edge mode, never sleeps" 0 'verdict host_step absent' SIM_SLEEP_US=-1 link_probe --mode edge
while read -r us from to; do
    expect "long mode, sleeps after $us us" 0 "edge between $from and $to us" SIM_SLEEP_US="$us" link_probe --mode long
done << END
3 2 5
600 500 800
995 900 1000
1700 1300 2000
2500 2000 3000
4000 3800 4300
400000 380000 450000
END
expect "long mode, 4 ms, other traffic every 16 ms" 0 'edge between 3800 and 4300 us' SIM_SLEEP_US=4000 SIM_STRAY_US=16000 \
    link_probe --mode long
expect "long mode, never sleeps" 0 'verdict host_step absent' SIM_SLEEP_US=-1 link_probe --mode long
for us in -1 50 600 1700 2500 4000; do
    expect "sleep after $us us: long mode is offered" 0 'run --mode long' SIM_SLEEP_US=$us link_probe
done
expect "the output of a clear step" 0 'baseline ok' link_probe
cases=$((cases + 1))
if grep -q 'mode long' out.txt; then echo "RED   a clear step offers long mode"; red=$((red + 1)); else
    echo "green a clear step does not offer long mode"
fi

# ---- link_probe: is the measurement itself sound ----
expect "no memory of the PC" 3 'no host memory' SIM_NO_HOST=1 link_probe
expect "one launch reads old data" 4 'old or wrong data' SIM_STALE_LAUNCH=60 link_probe
expect "a copy answers instead of the PC" 4 'was not seen' SIM_LIVE=stale link_probe
expect "launches start late: unproven, not wrong" 0 'host_live unproven' SIM_LIVE=late link_probe
expect "the clocks disagree by 2 %" 5 'disagree' SIM_CLOCK_RATIO=1.02 link_probe
expect "PC memory is card memory" 6 'baseline FAILED' SIM_HOST_IS_CARD=1 SIM_LIVE=late link_probe
expect "fast reads, no step, no change seen" 6 'nothing shows' SIM_HOST_US=0.5 SIM_SLEEP_US=-1 SIM_LIVE=late link_probe
expect "fast reads with a step" 0 'baseline close' SIM_HOST_US=0.7 link_probe
expect "fast reads, a step, no change seen" 0 'warning: .*slow down after' SIM_HOST_US=0.7 SIM_LIVE=late link_probe
expect "fast reads, no step, a change seen" 0 'warning: .*was seen' SIM_HOST_US=0.7 SIM_SLEEP_US=-1 link_probe

# ---- link_probe: options ----
expect "gfx1201 without --allow" 1 'needs gfx1100, found gfx1201' SIM_ARCH=gfx1201 link_probe
expect "gfx1201 with --allow" 0 'verdict host_step present' SIM_ARCH=gfx1201 link_probe --allow gfx1201
expect "gfx1036 with --allow" 1 'needs gfx1100 or gfx1201' SIM_ARCH=gfx1036 link_probe --allow gfx1201
expect "label" 0 '^label sleep=on$' PROBE_LABEL=sleep=on link_probe --idles 500,1500 --samples 5
expect "unknown mode" 2 'bad options' link_probe --mode bogus
expect "value missing" 2 'needs a value' link_probe --mode
expect "unknown option" 2 'bad option --foo' link_probe --foo 1
expect "a wait that is too long" 2 'does not fit' link_probe --idles 700000
expect "not a number" 2 'bad number' link_probe --samples 1x
expect "CSV cannot be written" 2 'cannot write' link_probe --csv /nonexistent/x.csv

# ---- launch_gap: which launch pays, and for what ----
# The form without --mode, as in December: 16 MiB take four steps of 200 us, the arguments 1.4 us, a wake-up 232 us.
expect "no mode: after 900 us the next launch is fast" 0 'second 801\.[34] us' launch_gap 16 30 900
expect "no mode: after 1100 us it pays the wake-up" 0 'second 1033\.[34] us' launch_gap 16 30 1100
expect "no mode: never sleeps, 1100 us" 0 'second 801\.[34] us' SIM_SLEEP_US=-1 launch_gap 16 30 1100
expect "no mode: sleeps after 1041 us, 1000 us is short enough" 0 'second 801\.[34] us' SIM_SLEEP_US=1041 launch_gap 16 30 1000
expect "no mode: arguments in card memory, 1100 us" 0 'second 800\.[0-9] us' SIM_ARGS=card launch_gap 16 30 1100
chain=(launch_gap --mode chain --mib 16 --reps 5)
expect "after 1100 us the arguments pay" 0 'metric=arg_us value=23[0-9]' "${chain[@]}" --spin 1100
expect "after 900 us nothing pays" 0 'metric=arg_us value=1\.' "${chain[@]}" --spin 900
expect "arguments in card memory" 0 'args_in card' SIM_ARGS=card "${chain[@]}" --spin 1100
expect "no arguments: nothing pays" 0 'metric=first_read_us value=0\.' "${chain[@]}" --spin 1100 --next noarg
expect "no buffer: the arguments still pay" 0 'metric=arg_us value=23' "${chain[@]}" --spin 1100 --next nobuf
expect "kept awake: nothing pays" 0 'metric=arg_us value=1\.' "${chain[@]}" --spin 1100 --keep 200
expect "three launches" 0 'metric=third_us' "${chain[@]}" --launches 3
expect "gap and second launch as one number" 0 'metric=gap_second_us value=[0-9]{3}' "${chain[@]}"
expect "sweep finds the edge" 0 'metric=edge_us value=10[0-4]' launch_gap --mode sweep --reps 3 --mib 16 --step 20
expect "pause" 0 'verdict host_time_after_pause' launch_gap --mode pause --next noarg --reps 5
for next in read nobuf noarg; do
    expect "no memory of the PC, $next" 0 'metric=second_us' SIM_NO_HOST=1 "${chain[@]}" --next $next
done
expect "place of the arguments unknown" 0 'args_in unknown' SIM_NO_HOST=1 "${chain[@]}"
expect "--keep needs memory of the PC" 3 'no host memory' SIM_NO_HOST=1 "${chain[@]}" --keep 200
expect "launch_gap, value missing" 2 'bad option --mode;' launch_gap --mode
expect "launch_gap, bad value" 2 'bad options' launch_gap --mode chain --launches 9

echo "$((cases - red)) of $cases green"
[ $red = 0 ]
