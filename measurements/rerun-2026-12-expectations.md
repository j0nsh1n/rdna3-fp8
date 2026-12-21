# Rerun under the rig, December 2026: predictions written before the runs

Written 2026-12-21, before any of these tests ran under the new wrapper (`rig/`). Each prediction says what would
contradict it. The results file (`rerun-2026-12.md`) marks each one met or contradicted. Labels: GUESS for a pre-run
estimate, READ for a number taken from an earlier write-up.

Card and setting for every run: RX 7900 XT (gfx1100) on the owner's overclock profile (max core 3000 MHz, -25 mV,
memory max 1250 MHz, 330 W power cap). Stock runs are not part of this round. Every number is wall-clock on an
overclocked card.

Method that differs from the earlier runs: each point is the median of at least 5 fresh process starts (each start
does its own warm-ups and repeats), the card's clocks, power and temperatures are sampled about every 10 ms during
each start's timed window, the settings are checked as whole lines before each run, a driver fault stops the run,
and a start that reaches 95 C hotspot is discarded and rerun. A point is accepted only when its spread across starts
(max - min over median) is at most 10 %.

## Bandwidth (`examples/bandwidth`)

Earlier: read 754 GB/s, copy 603 GB/s, 1 GiB buffers, zero-filled (READ, README).

- E1. Read, 1 GiB, zero fill: median 740 to 770 GB/s (GUESS). Contradicted outside that range.
- E2. Read, 1 GiB, random fill: within 2 % of E1 (GUESS). The earlier buffers held only zeros; if plain buffers were
  compressed in memory, zeros would read faster than real data. Contradicted if random is more than 3 % below zero
  fill. Then the 754 GB/s ceiling, and every "% of the read ceiling" in the README, is too high.
- E3. Read, 4 GiB, random fill: within 2 % of E2 (GUESS). Both are far above the 80 MB Infinity Cache. Contradicted
  if the gap is over 3 %.
- E4. Copy, 1 GiB: 590 to 615 GB/s (GUESS).
- E5. Spread across starts at most 3 % for every bandwidth point (GUESS). Contradicted above 3 %; rejected above 10 %.
- E6. Memory clock reads its top level (1249 MHz) in every sample inside the timed window (GUESS). Contradicted if any
  sample in a window is lower.

## Decode kernel (`examples/decode-gemv`, 16384 x 14336 E4M3 weights, 235 MB)

Earlier: batch 1 reaches 741 GB/s and takes 312 to 322 us (READ, README section c; variant not named there).

- E7. Variant b, 1 row per warp, 1 column: weight read 715 to 760 GB/s, median 309 to 329 us (GUESS).
- E8. Variant a at 1 column: within 5 % of variant b (GUESS). Both are memory-bound at batch 1.
- E9. Weight read at most the E2 read ceiling (GUESS). Contradicted if any decode point reads faster than the random
  fill bandwidth point: then the kernel's bytes are counted wrong or part of the data is cached.
- E10. Variant b, 2 rows per warp, 8 columns: slower per call than 1 column, weight read 550 to 740 GB/s (GUESS,
  low confidence).

## Prompt matrix kernel (`examples/prompt-gemm`)

Earlier: hipBLAS FP16 output 509 us and FP32 output 2306 us at 8192 x 3072 x 512 (READ, README section e).

- E11. hipBLAS FP16 output at that shape: 480 to 540 us (GUESS).
- E12. hipBLAS FP32 output at that shape: 2150 to 2450 us (GUESS). The 4.5x gap holds within 10 %.
- E13. Core clock during the timed window: median above 2400 MHz (GUESS, low confidence). Matrix work draws more
  power than bandwidth tests, so the core clock may drop under the 330 W cap. Contradicted below 2400 MHz.

## What would void a run rather than contradict a prediction

A settings mismatch, a driver fault, a start above 95 C hotspot, a missing timing window or no clock samples in it.
These are reported as void or refused, never as a result.
