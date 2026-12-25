# Examples

Small standalone programs behind the numbers in the [top-level README](../README.md). They are prototypes and
measurement tools, not a library. The production kernels are in
[../patches/llama.cpp-fp8-rdna3.patch](../patches/llama.cpp-fp8-rdna3.patch).

Common rules:

- Run all commands below from this `examples/` folder.
- Build with ROCm's `hipcc`: `hipcc -O3 -std=c++17 --offload-arch=gfx1100 <file> -o <name> -lamdhip64`. Some
  distributions' `hipcc` (Fedora's, for one) do not link the HIP runtime on their own, hence `-lamdhip64`.
- The GPU programs read device 0 and refuse to run unless it is a gfx1100 card (`device 0 is ..., not the gfx1100
  card`). On a machine with an integrated GPU, set `HIP_VISIBLE_DEVICES=0` (or the index of the discrete card) first.
- For timings, run when the GPU is otherwise idle. The numbers in the README have a spread of a few percent.

## widen-check/widen_check.cpp

CPU program. Checks the E4M3 to FP16 bit-shift widening and the per-word NaN-code check against llama.cpp's own
conversion, for all 2^32 input words and every byte position. It prints the number of mismatches and exits with 0 only if there are none.

It needs llama.cpp's `ggml.h` and `libggml-base`. With a llama.cpp checkout in `$LLAMA` (absolute path) built into
`$LLAMA/build`:

```
g++ -O2 -std=c++17 -I$LLAMA/ggml/include widen-check/widen_check.cpp -L$LLAMA/build/bin -lggml-base \
    -Wl,-rpath,$LLAMA/build/bin -o widen_check
./widen_check
```

## decode-gemv/fp8_gemv.hip

The decode prototype (1 to 8 columns). Weights are E4M3 bytes, activations FP32. Variants:

- `a`: exact, FP32 activations, `v_fma_mix_f32`. Same products as llama.cpp.
- `b`: activations rounded to FP16, `v_dot2_f32_f16`. If any activation would overflow FP16, the kernel falls back to
  variant a's loop.
- `c`: variant a with each weight converted to FP32 first (the dual-issue experiment, which did not pay).

```
hipcc -O3 -std=c++17 --offload-arch=gfx1100 decode-gemv/fp8_gemv.hip -o fp8_gemv -lamdhip64
./fp8_gemv <a|b|c> <R 1|2|4> <N 1..8> [M K reps mode]
```

`R` is rows per warp, `N` the number of columns. `M K reps` default to 16384, 14336 and 200. `mode` is one of:

- `plain`: random weights, checks against a float64 reference on the CPU.
- `time`: timing only, skips the reference.
- `nan`: plants 0x7F in row 5 and 0xFF in the last row. Exactly those rows must come out NaN in every column.
- `ovf`: plants an activation of 1e5 (above FP16's 65504) in column 0. Variant b must fall back and stay exact.

It prints `RIG mark=timed-start` / `RIG mark=timed-end` around the timed loop (after the warm-ups) and `RIG metric=`
lines for `median_us`, `p90_us` and `weight_gbps`, with the same values as the printed median line, and for `batch_us`,
the mean time per launch over 100 launches in a row (median of 9 such batches, host clock). They are for the `rig`
wrapper (`scripts/rig/build-examples.sh` builds it into `build/rig-bin/`).

To see the instruction counts, add `-save-temps` and run `tools/loop_isa.py` on the `.s` file.

## prompt-gemm/fp8_gemm.hip

The prompt (matrix-matrix) prototype: a WMMA kernel with many tile variants, plus a hipBLAS FP16 baseline in the same
harness for timing comparisons. It needs the hipBLAS headers and library.

```
hipcc -O3 -std=c++17 --offload-arch=gfx1100 prompt-gemm/fp8_gemm.hip -o fp8_gemm -lhipblas -lamdhip64
./fp8_gemm <N> [M K reps plain|nan|bench variant...]
```

`N` is the number of columns. `M` must be a multiple of 256 and `K` a multiple of 128 in this program (the kernel in the
patch needs only 128 and 64). Without `bench`, it checks the first variant you name (`v1` if none) against a CPU reference and times it. With
`bench` it first times hipBLAS on the same shape (FP16 and FP32 output), then the variants you name (`all` for every
variant). `nan` plants NaN codes as in the decode program.

It prints one `RIG mark=timed-start` / `RIG mark=timed-end` window per run: in checked mode around the timing, in
`bench` mode from before the first timed call to after the last. Metrics are `RIG metric=` lines: `hipblas16f_us`,
`hipblas16f_tflops`, `hipblas32f_us`, `hipblas32f_tflops` and `actconv_us`, plus per variant `<variant>_gemm_us`,
`<variant>_gemm_tflops` and `<variant>_conv_gemm_us` in bench mode (`<variant>_us` and `<variant>_tflops` in checked
mode), with variant names lower-cased and non-`[a-z0-9]` characters replaced by `_`.

`bench-nohipblas` times only the variants you name and skips every hipBLAS call, for a ROCm install that has no rocBLAS
kernels for gfx1100 (`bench` aborts there). The program still needs the hipBLAS headers and library to build. The
metrics are `actconv_us` and, per variant, `<variant>_gemm_us`, `<variant>_gemm_tflops` and `<variant>_conv_gemm_us`;
there are no `hipblas16f_*` or `hipblas32f_*` metrics. The timed window starts after a sync and also covers each
variant's result check. Each variant's `RESULT` line shows a batch mean next to the single-call median. The two can
differ by about 10 us: at 8192 x 3072 one probe gave a gemm-only single call about 12 us slower than its batch mean.
Example, the 8192 x 3072 layer at 512 columns:
`./fp8_gemm 512 8192 3072 100 bench-nohipblas t128x128x64_w4x2 f128x128x64_w4x2`.

## bandwidth/bandwidth.hip

Read-only and copy bandwidth of the card with 16-byte loads, as a ceiling for decode kernels. On the RX 7900 XT it gives
about 754 GB/s read and 603 GB/s copy with the default 1 GiB buffers.

In the December 2026 rerun the same program reads 651 GB/s and copies 579 GB/s with 1 GiB buffers. The memory is not
slower: a read launch that follows one that ran longer than about 1 ms takes about 0.23 ms longer. A 1 GiB launch runs
about 1.4 ms, and the 1 GiB number very likely loses its time this way. Launches of 256 to 640 MiB run under 1 ms and
read 743-755 GB/s. See [../measurements/rerun-2026-12.md](../measurements/rerun-2026-12.md).

```
hipcc -O3 -std=c++17 --offload-arch=gfx1100 bandwidth/bandwidth.hip -o bandwidth -lamdhip64
./bandwidth [MiB per buffer] [fill zero|random] [reps]
```

Defaults are 1024 MiB, `zero` fill and 50 reps, so the old command line prints the same lines as before, plus a
`fill zero` line. `random` fills the source buffer with a fixed-seed pseudo-random pattern in which no 16-byte word
is all zero (checked on a copy read back from the card before timing); the destination stays zeroed. Use buffers
much larger than the 80 MB Infinity Cache, or the numbers will be too high.

It prints `RIG mark=timed-start` / `RIG mark=timed-end` around both timed loops (after the warm-ups) and `RIG
metric=` lines for `read_gbps`, `copy_gbps`, `read_best_gbps` and `copy_best_gbps`, computed with the same formula
as the printed lines, for the `rig` wrapper.

## bandwidth/alloc_split.hip

Read bandwidth of one total size held in one allocation or split into several. The read kernel is the one in
`bandwidth.hip`. Each timing launches it once per allocation, back to back, and times all launches together. On the
RX 7900 XT, 1 GiB read as two 512 MiB launches is faster than 1 GiB read as one launch.

```
hipcc -O3 -std=c++17 --offload-arch=gfx1100 bandwidth/alloc_split.hip -o alloc_split -lamdhip64
./alloc_split [total MiB] [allocations] [reps]
```

Defaults are 1024 MiB, 1 allocation and 100 reps. Each allocation holds the total divided by the number of
allocations, which must come out as a multiple of 16 bytes. It prints the device line, then `RIG mark=timed-start` and
`RIG mark=timed-end` around the timed loop (after 5 warm-up rounds), the median and best time with the read rate, and
`RIG metric=read_gbps` for the `rig` wrapper:

```
device AMD Radeon RX 7900 XT (gfx1100), total 1024 MiB in 4 allocations of 256 MiB, 50 reps
RIG mark=timed-start
RIG mark=timed-end
read  median 1.419 ms = 756.5 GB/s  best 1.414 ms = 759.4 GB/s
RIG metric=read_gbps value=756.473 unit=GB/s
```

## bandwidth/launch_gap.hip

Where the time of one big read launch goes. The read kernel is the one in `bandwidth.hip`, plus clock stamps: each wave
records `wall_clock64()` (100 MHz) when it starts and ends, so the span from the first wave's start to the last wave's
end is the time the shader ran. Two launches run back to back in one stream after an idle moment.

```
hipcc -O3 -std=c++17 --offload-arch=gfx1100 bandwidth/launch_gap.hip -o launch_gap -lamdhip64
./launch_gap [MiB] [reps] [spin_us]
```

Defaults are 1024 MiB, 40 reps and no spin. With `spin_us` above 0 the first launch is one block that does not read the
buffer and spins on the clock for that many microseconds. It prints the device line and one result line with four
medians:

- `first`: span of the first launch and the read rate over it (`(spin)` instead of a rate in spin mode).
- `gap`: from the end of the first launch to the first wave of the second.
- `second`: span of the second launch and its read rate.
- `wall`: host clock per launch over 20 read launches back to back and one sync, median of 7 such batches, and the
  read rate it gives.

```
device AMD Radeon RX 7900 XT (gfx1100), buffer 1024 MiB, 40 reps, first launch reads
first 1401.2 us = 766.3 GB/s   gap 16.5 us   second 1632.6 us = 657.7 GB/s   wall 1650.0 us = 650.7 GB/s
```

At 640 MiB and below the first and second launch take the same time. From 768 MiB on, the first launch runs over 1 ms
and the second takes about 0.23 ms longer, and the host clock agrees. The spin mode shows that the run time of the first
launch is what matters, not whether it reads the buffer:

```
$ ./launch_gap 512 30 1000
first 1000.5 us (spin)   gap 31.4 us   second 703.1 us = 763.6 GB/s   wall 718.8 us = 746.9 GB/s
$ ./launch_gap 512 30 1100
first 1100.5 us (spin)   gap 32.3 us   second 935.2 us = 574.0 GB/s   wall 718.7 us = 747.0 GB/s
```

This form prints no `RIG` lines. It exits with 2 on a size of 0, fewer than 1 rep, or a spin that is not a whole number
from 0 to 10000000. A Windows build stops at 100000, because Windows resets a card that stays busy for about 2 s. See
[../measurements/rerun-2026-12.md](../measurements/rerun-2026-12.md), section 5.

`launch_gap --mode chain|sweep|pause` is a second form for the wrapper. Every wave records four clock stamps, so the
output says whether the lost time lies before the arguments arrive, in the first read or later, and it prints `RIG`
lines. Its options are at the top of `bandwidth/launch_gap_modes.h`. The form above is unchanged.

## bandwidth/link_probe.hip

Does the card's path to the PC's memory fall asleep when it is quiet? One wave waits without touching memory, then
times one read of the PC's memory, many times in one launch. Card memory is timed the same way as a control.

```
./link_probe [--mode step|edge|long] [--keep US] [--csv FILE]
```

`step` waits on both sides of 1 ms, `edge` looks for the exact wait, and `long` goes from 0 to 600 ms. The other options
and the exit codes are at the top of the file. It prints a verdict (`present`, `absent`, `early`, `noisy` or `unclear`),
one line per wait, and `RIG` lines. It compiles, and its logic passes `scripts/rig/sim-check.sh` against a made-up card.
It has run on the real card on Windows
([../measurements/windows-2026-12.md](../measurements/windows-2026-12.md)), not yet on Linux.

Build both programs with `scripts/rig/build-examples.sh`, not by hand. A compiler can move a clock stamp across a wait,
and `tools/check_stamp_order.py` checks the machine code of every build.

## pytorch/fp8_linear.py and pytorch/fp8_ext.hip

`FP8Linear`: a linear layer that keeps `float8_e4m3fn` weights in VRAM and calls the decode kernel from PyTorch. The
extension builds as a shared library and includes `../decode-gemv/fp8_gemv.hip` with `FP8_GEMV_NO_MAIN` defined, so it
has no `main`.

```
hipcc -O3 -std=c++17 --offload-arch=gfx1100 -fPIC -shared pytorch/fp8_ext.hip -o libfp8ext.so -lamdhip64
FP8EXT_LIB=$PWD/libfp8ext.so python3 -I pytorch/fp8_linear.py
```

`fp8_linear.py` expects the path of the library in the environment variable `FP8EXT_LIB`. It runs checks (against
float64, and the NaN rows) and timings at batch 1 to 8. It needs a PyTorch ROCm build. It imports torch before loading
the library so both use PyTorch's copy of `libamdhip64.so`, and it exits if it sees two HIP runtimes. Batch 1 to 8 only.

## tools/loop_isa.py

Counts instructions in every math loop of each kernel in an AMDGPU assembly file (`-save-temps` output). A math loop is
a backward-branch loop that contains `v_fma_mix_f32`, `v_dot2`, `v_wmma` or FP32 FMAs. For each loop it prints counts of
vector, scalar, memory and LDS instructions, vector instructions per weight, and the opcode histogram. I used it to catch
every compiler problem listed in the README before spending any GPU time.

```
python3 -I tools/loop_isa.py <file.s> [kernel-name-regex]
```

## quant/e4m3_rdna3.h

Exact FP32 to E4M3 rounding without FP8 hardware. Round to nearest even, saturate at 448, bit-exact over all 2^32
inputs. It expects a small platform header (`wg_platform.h`, not included) that defines `WG_FN`, `u32`, `v2i`, `v8f` and
`v8h`, so it does not compile on its own. Read it for the method (the magic-constant add and subtract) and port it, or
see [../measurements/e4m3-rounding.md](../measurements/e4m3-rounding.md) for the results and the variants that failed.
