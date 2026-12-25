# The same card on Windows, December 2026: results

Run on 2026-12-24 and 2026-12-25. The predictions were written before the runs and are in
[link-sleep-2026-12-expectations.md](link-sleep-2026-12-expectations.md). Section 6 grades the Windows ones. The Linux
part of that plan has not been run.

Card: the RX 7900 XT (gfx1100) of the [December rerun](rerun-2026-12.md), now in another PC with Windows and AMD's
driver 32.0.32031.5009.

Labels: MEASURED = observed on this card in this round; INFERRED = reasoning from those observations; READ = taken from
published source code or documents. A launch is one run of a GPU program. One us is a millionth of a second.

## 1. Summary

- The 1 ms slow-down seen on Linux does not appear on Windows, at stock settings or with the overclock. On Linux, when
  one read launch longer than about 1 ms follows another, the second takes about 232 us longer than the first. On
  Windows the second takes 6 to 23 us less than the first (MEASURED).
- Windows has a smaller delay of its own. A read of the PC's memory after 100 us of waiting takes about 26 us instead of
  0.9 us (MEASURED, section 3).
- The card reads its memory at 764 to 767 GB/s inside the shader, as on Linux (MEASURED).
- The overclock raises the core clock by 5 to 6 % and leaves the memory clock alone. Reads and 1-column decode do not
  get faster. The 8-column decode kernel gets 1.2 % faster (MEASURED). So memory speed limits reads and 1-column decode
  (INFERRED).
- Why Linux and Windows differ is not known. The PC, its power settings, the driver and the operating system all changed
  at once (section 3).

## 2. Method

- **Settings.** Stock is the driver's default: 2700 MHz maximum core clock, 1100 mV, normal power limit. The overclock
  is 3000 MHz, 1075 mV and a 15 % higher power limit. The memory setting is stock in both. December's Linux runs used
  another overclock profile (3000 MHz, -25 mV, 330 W).
- **Order.** The stock set and the overclock set ran in one boot, stock first. There was no second stock set, so a slow
  drift between the two would not show. Two earlier sessions with the overclock, in the boot before, are named where
  used.
- **Repeats.** Every point is five fresh process starts. Tables give the median and, in brackets, the lowest and
  highest.
- **Programs.** Built on Linux with ROCm 10.2.0 and its own headers (`scripts/rig/cross-build-windows.sh`). December's
  Linux build took some headers from ROCm 7.1.1, which changes the GPU code of the 8-column decode kernel only.
- **Clocks used for timing.** `launch_gap` uses clock stamps taken inside the shader, as in December. The decode kernel
  and the `bandwidth` program are timed with the PC's clock on Windows, so their single-launch times include the cost of
  starting a launch. For decode this page uses `batch_us`, the mean over 100 launches in a row, which spreads that cost.
- **Sensor reads.** `launch_gap` and `link_probe` ran without the wrapper's sensor reader. AMD's own software and a PC
  tuning program were open, and it is not known how often they read the card. This matters because sensor reads seem to
  hide the slow-down on Linux ([rig/README.md](../rig/README.md#sample-period)).
- **Other load.** One monitor was connected to the card. The processor was 8 to 87 % busy with other work.
- **Faults.** The system log gained no driver reset, hang report or hardware error during either set, and the wrapper
  counted no new corrected PCIe error. Windows may not log a reset of a single engine. The hotspot stayed at or below 62
  C. The link read PCIe 4.0 x16 in the first earlier session; it was not read again during the two sets.

## 3. The 1 ms slow-down

`launch_gap` runs two equal reads back to back. "Difference" is the second read's time minus the first's, taken per
start.

| Setting | Size | First read GB/s | Second read GB/s | Difference us |
|---|---|---|---|---|
| Stock | 1 GiB | 766.2 (765.6-766.3) | 768.9 (768.3-769.8) | -5.9 (-6.7 to -3.6) |
| Stock | 4 GiB | 764.3 (762.7-764.9) | 766.1 (764.7-766.9) | -14.4 (-19.1 to -12.1) |
| Overclock | 1 GiB | 766.5 (766.0-767.0) | 769.6 (768.7-770.1) | -5.6 (-6.5 to -4.4) |
| Overclock | 4 GiB | 764.0 (762.9-764.4) | 766.8 (766.5-767.4) | -22.8 (-33.5 to -15.7) |
| Linux, December | 1 GiB | 766.3 | 657.8 | +231 |
| Linux, December | 4 GiB | 766.8 | 736.3 | +232 |

The second earlier session, with the overclock, gave the same answer at 512 MiB (-2.4 us), 768 MiB (-4.1 us), 1 GiB
(-6.1 us) and 4 GiB (-19.3 us) (MEASURED). December's page gives medians only.

**Where the arguments lie does not explain it.** Each launch hands the card a small block of settings, its arguments. On
Linux they are thought to lie in the PC's memory, so fetching them could be the wait. On Windows the runtime puts them
in the card's memory by default (READ, and the programs report it). The second earlier session moved them to the PC's
memory. The time from the end of the first launch to the end of a 512 MiB read was then 740.8 us (739.8-742.1) after a
900 us launch and 750.2 us (747.5-751.8) after a 1260 us launch (MEASURED). A loss of Linux's size would have added
about 230 us, not 9. This is half of prediction E35. The other half needs link sleep switched on.

**A small delay does exist.** `link_probe` sits idle inside a launch for a set time, then times one read of the PC's
memory. It ran five times in each of the two earlier sessions. After waits of up to 50 us the read takes about 1 us in
nine of the ten starts, and up to 5 us in the other. After 100 us it takes 26 us. After longer waits it takes 5 to 37
us, and up to 166 us in the second session, when the processor was busier (MEASURED; each figure is the median of one
start). The delay begins at a much shorter wait than the Linux effect. Its cause is open.

**What this says about the cause.** The explanation under test is that the PCIe link to the card falls asleep after
about 1 ms without traffic. This PC's power plan asks Windows to keep that link power saving off (MEASURED, read before
and after both sets). Whether the link really never sleeps cannot be read without extra tools. The slow-down is absent,
so the result fits (INFERRED). It is not proof: the operating system, driver, mainboard and monitor differ too, and
other programs may have kept the link busy. The test that would settle it, switching link sleep on and off on one PC,
was not run.

## 4. Stock against overclock

| Point | Stock | Overclock | Change |
|---|---|---|---|
| First read, 1 GiB, GB/s | 766.2 | 766.5 | +0.04 % |
| First read, 4 GiB, GB/s | 764.3 | 764.0 | -0.04 % |
| Decode a, 1 row, 1 column, us | 301.8 (301.2-303.4) | 302.5 (302.0-303.3) | +0.2 % |
| Decode b, 1 row, 1 column, us | 308.5 (307.9-309.3) | 310.6 (310.1-313.0) | +0.7 % |
| Decode b, 2 rows, 8 columns, us | 365.7 (365.1-366.2) | 361.3 (360.8-361.4) | -1.2 % |
| Core clock median in the three decode rows, MHz | 2847 / 2856 / 2759 | 3020 / 3029 / 2899 | +6.1 / +6.1 / +5.1 % |

The ranges of the two settings overlap for decode a. For decode b with 1 column they do not, and the overclock is 0.7 %
slower. The reason is not known. Every decode time is a mean over 100 launches in a row, and the table shows the median
of five starts.

December's Linux figures are 312.5, 318.3 and 370.6 us, 1 to 4 % above the stock ones here. They come from timing events
around single launches, so the difference does not show that one system is faster. The 8-column kernel also had other
GPU code on Linux (section 2).

The `bandwidth` program reads lower than `launch_gap` because its times include launch cost. Linux read 651 GB/s and
copied 579 GB/s at 1 GiB in the same program, timed with events. The higher figures here fit the missing slow-down
(INFERRED):

| Point | Stock read / copy GB/s | Overclock read / copy GB/s |
|---|---|---|
| 1 GiB, zero fill | 701.8 / 594.9 | 704.6 / 597.9 |
| 1 GiB, random fill | 704.6 / 594.2 | 703.6 / 592.2 |
| 4 GiB, random fill | 737.0 / 607.8 | 740.5 / 608.4 |

## 5. Decode correctness

The decode kernel compares its result with a reference, here at 16384 x 14336. Variant a has a normalized mean squared
error of 1.5e-13. Variant b has 4.3e-8 (MEASURED). Variant b first rounds the activations to FP16, and that rounding
alone gives about 4e-8 (INFERRED, computed separately).

## 6. Predictions graded

The predictions E36 to E42 were written for stock settings.

| # | Result | Grade |
|---|---|---|
| E32 | The delay on reads of the PC's memory is there after 100 us of waiting; predicted to start near 1 ms or 4 ms | Contradicted |
| E36 | 762.7 to 766.3 GB/s over all ten stock starts, predicted 743 to 789 | Met. `launch_gap` does not record the memory clock. In the wrapper's runs of the same set its median was 2487 MHz, full speed: this driver counts twice what Linux shows as 1249 |
| E38 | Launch cost was 126 us and varied by 63 us; the limits are 100 and 20. That run also used the overclock, not stock | Void |
| E42 | The 272 MiB copy times differed by 64 us between starts; the limit is 10. That run also used the overclock, not stock | Void |
| E44 | The overclock changes the first reads by 0.04 %, predicted under 3 % | Void: the condition on a closing stock run could not be checked, because that run was not done |

Not run: E30, E34 and E35 (they need link sleep switched on and off), E37 at stock settings, E39, E40, E43, and E45 to
E48.

## 7. Not covered, and caveats

- **Prompt kernels and hipBLAS** were not run. The hipBLAS library is not installed on that PC.
- **Fresh boots.** Not tested. The two sets come from one boot, the earlier sessions from another.
- **Programs that use the card at the same time matter.** `launch_gap` also times 20 reads in a row with the PC's clock.
  In the first earlier session another program was playing video on the card. Reads of 1 GiB or more then took 250 to
  1000 us longer per launch than the time inside the shader, though not in every start, and more for larger reads. With
  that program closed the extra time was -2 to +30 us (MEASURED). That the program caused it is INFERRED. It stayed
  closed for the two sets.
- **One start stands out.** One of the five stock starts at 1 GiB took 275 us longer per launch in that 20-read test.
  That is about the size of the Linux slow-down. The other 14 starts at 1 GiB, counting the second earlier session, and
  all 15 at 4 GiB did not. The two reads in the section 3 table are normal in that start too. The cause is not known.
- **Raw output** is not in this repository.

## 8. How to reproduce

Build with `scripts/rig/cross-build-windows.sh`, copy the programs to the PC, and start them through
`scripts/windows/run.ps1`, which checks the card before and after. For the decode and `bandwidth` rows use `rig.exe`
with `rig/tests/gemv-*.json` and `rig/tests/bandwidth-*.json`; see [rig/README.md](../rig/README.md#windows).

```
launch_gap.exe 1024
launch_gap.exe 4096
link_probe.exe --mode long
```
