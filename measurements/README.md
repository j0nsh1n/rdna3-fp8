# Measurements

Full tables behind the "Architecture limitations" section of the [top-level README](../README.md). All were measured
on a Radeon RX 7900 XT (gfx1100).

| File | What it measures |
|---|---|
| [matrix-arithmetic.md](matrix-arithmetic.md) | How the WMMA instructions add and round, against 13 arithmetic models. |
| [errors-after-quantizing.md](errors-after-quantizing.md) | How often that rounding changes an FP8 or FP16 result. |
| [shader-throughput.md](shader-throughput.md) | Cost per value of widening, rounding and lookup operations in shaders. |
| [e4m3-rounding.md](e4m3-rounding.md) | Exact FP32 to E4M3 rounding without FP8 hardware, with the variants that failed. |
| [kernels-and-drivers.md](kernels-and-drivers.md) | Matrix and exchange instructions under lane masks, D3D12 matrix ops under Proton, headless Wine, FP8 emulation in dxil-spirv, and how each was found. |
| [rerun-2026-12-expectations.md](rerun-2026-12-expectations.md), [rerun-2026-12.md](rerun-2026-12.md) | Predictions written first, then bandwidth, decode and prompt-matrix timings rerun under a wrapper that repeats each point in fresh processes and records clocks, power and heat. Includes where a 1 GiB read launch now loses time (651 GB/s against 754 before). |

These are the raw measurement notes. Except for the two rerun-2026-12 files, which were measured with this
repository's `rig/` and `examples/`, file paths inside them (`run.sh`, `out/`, `logs/`, `shaders/` and similar) and
the phrase "the repo" refer to the lab setup the measurements were run in, which is not part of this repository.
