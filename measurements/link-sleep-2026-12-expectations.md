# The 1 ms slow-down and the Windows baselines: predictions written before the runs

Written 2026-12-23, before any of these tests ran on the card. Labels: GUESS for a pre-run estimate, READ for a number taken
from an earlier write-up. Numbers continue from the December predictions (E1 to E13). E23, E31 and E33 were dropped in review,
before any run: the first could not tell the explanations apart, the second could not fail, the third rested on no data.

**How each one is graded.** There are exactly three outcomes.

- **Met**: the result lies inside the stated range, or the answer is the stated yes or no, in every start.
- **Contradicted**: anything else, by any amount.
- **Void**: a condition of that prediction, or one from the list "What voids a run", was broken. Void is never counted as a result.

A contradicted number does not always sink the explanation. The column "If contradicted" says what it means.

Card for every run: RX 7900 XT (gfx1100), on Linux and later on Windows. The clock and power settings are recorded with each
run. The Linux predictions for launches are differences within one session, so they do not depend on December's exact settings.
Every number is wall-clock or shader-clock time on this one card.

## What is being tested

In December a launch that followed one longer than about 1 ms ran about 0.23 ms longer (READ,
[rerun-2026-12.md](rerun-2026-12.md), section 5). The cause was not found. The explanation under test has two parts:

- **A.** After about 1 ms without traffic, the card's path to the PC's memory goes to sleep. The next access waits about
  0.23 ms. A launch pays because the first thing it reads is its arguments, which lie in the PC's memory.
- **B.** The part that sleeps is the PCIe link, in the power-saving state called ASPM L1.

What was known when this was written: the December data, the machine code of the December probes, and the public driver
source. In addition, small reads of two unrelated PCIe devices had been timed. Both answered in about 1 us when busy and in
150 to 180 us after a short quiet time. That made a wake-up of this size believable. No test had touched the card.

## Method

- `link_probe`: one thread group waits for a set time, then times one read of the PC's memory or of the card's memory.
  Wait and read lie in the same launch.
- `launch_gap`: a long launch, then a second launch queued right behind it, both timed inside the shader. **Loss** means the
  second launch's time after a 1100 us launch minus its time after a 900 us launch. December's loss was 231 us (READ).
- 3 fresh process starts per point on Linux, 5 on Windows. If one start disagrees, three more are run and all but one must agree.
- A loss between 23 and 100 us that stays there after three more starts is neither "pays" nor "clean". It counts as E18
  contradicted and E25 void.
- A **step** is "present" when long waits (1.5 to 3 ms) cost at least 5 us more than short ones (0.1 to 0.9 ms), at least 5
  times the noise of the short ones, and at least 75 % of the long waits are slow. It is "absent" when the difference is
  under 2 us or under twice the noise, and at most 5 % are slow. Anything else is unclear, and the run is void.
- The state of link sleep is read back before and after every change.
- All starts of a program use the same shuffled order of waits, so an effect of position within a run would repeat.

## Part A: does the path sleep? (Linux)

| # | Prediction (GUESS unless marked) | If contradicted | Void if |
|---|---|---|---|
| E14 | The step is present, and a long wait costs 200 to 280 us more than a short one | absent, or under 115 us: A does not explain December. Any other value: only the number was wrong | |
| E15 | Reads of the card's own memory differ by less than 5 us between short and long waits | something on the card sleeps; the explanation is incomplete | |
| E16 | The step starts between 1000 and 1055 us of waiting, and goes from under 10 % slow reads to over 90 % within 10 us | another timer, or no single timer | E14's step is absent |
| E17 | At most 5 % of reads are slow when the PC's memory is touched every 300 or 900 us during the wait, and at least 75 % when only card memory is touched | traffic to the PC is not what keeps the path awake | E14's step is absent |
| E18 | December's effect repeats: the loss is 208 to 254 us (231 within 10 %) | under 23 us: the effect is not here today. Otherwise: its size changed | |
| E19 | A second launch that takes no arguments loses under 23 us, start delay and first read of card memory together | the launch itself is slow, or its start also needs the PC's memory | E18's loss is under 100 us |
| E20 | In a normal second launch after 1100 us, the wait for the arguments takes 215 to 250 us, and the first buffer read after it under 5 us | the lost time sits elsewhere too | same |
| E21 | A second launch that takes an argument but reads no buffer waits at least 200 us for it | the buffer read matters | same |
| E22 | If the long launch reads the PC's memory every 200 us, the loss is under 23 us | traffic does not prevent the loss; A is in trouble | same |

## Part B: is it the link? (Linux)

| # | Prediction (GUESS) | If contradicted | Void if |
|---|---|---|---|
| E24 | With link sleep off on both of the card's links, E14's step falls below a tenth of its size. Switched on again in the same boot, it returns within 20 % | the link is not, or not alone, what `link_probe` sees | E14's step is absent; "off" was not read back on both links |
| **E25** | With link sleep off, the loss of E18 falls below a tenth of its size. Switched on again, it returns within 20 %. **This is the deciding prediction** | over 90 % stays: B is false. Between: the link is part of the cost. No return: not proven | E18's loss is under 100 us; "off" was not read back on both links |
| E26 | Keeping one processor core busy changes E14's step by at most 10 % | the PC's processor plays a part | E14's step is absent |
| E27 | A small read of the card's PCIe port, made by the processor with no program on the card, shows a step between 900 and 1200 us of quiet, 100 to 280 us high. The port in front of the card, on the processor, shows none (low confidence) | flat: the link does not sleep when the card is idle. Both step: the PC's side sleeps | neither E14 nor E18 holds in the same session; the control device is not flat |

## What it means for the bandwidth numbers (Linux)

| # | Prediction | If contradicted | Void if |
|---|---|---|---|
| E28 | Read, 1 GiB: 14 to 17 % faster with link sleep off than on (GUESS). With December's settings that is about 745 to 760 against 651 GB/s (READ for 651) | under 2 %: link sleep does not lower this figure. Otherwise: it explains a part | "off" was not read back |
| E29 | Copy, 1 GiB: 5 to 8 % faster with link sleep off, and then within 2 % of the 4 GiB copy (GUESS). With December's settings about 610 to 622 against 579 GB/s (READ for 579) | same | same |
| E41 | Copy, link sleep on: a 320 MiB copy loses 186 to 278 us that a 272 MiB copy does not (GUESS) | copy does not pay what read pays | the 272 MiB times differ by over 23 us between starts |
| E53 | Same with link sleep off: under 23 us (GUESS) | copy loses time for another reason | same; "off" was not read back |

## A longer Linux session

| # | Prediction (GUESS) | If contradicted | Void if |
|---|---|---|---|
| E49 | At stock clocks the loss is 208 to 254 us, as with the overclock | the slow-down depends on the clock settings | the settings read back are not stock |
| E50 | After a fresh boot with only a text console, the loss is 208 to 254 us | the desktop, its programs or the state of the boot matter | |
| E51 | The threshold seen by launches lies 0 to 50 us later than the one seen by `link_probe` | not, or not surely, the same timer | either test shows no step |
| E52 | While the processor reads the card's port every 300 us, the loss is under 23 us | a sleeping link is less likely | over 1 % of the pauses between the reads were longer than 900 us; E18's loss is under 100 us |

## Windows: the 1 ms question

On Windows the HIP runtime keeps arguments in the card's memory by default (READ, its public source). So an unchanged
program can look healthy although the link sleeps. The length of the timer in the Windows driver is not public. "Rise" is the
growth of gap plus second launch from a first launch just under the timer to one just over it.

| # | Prediction (GUESS) | If contradicted | Void if |
|---|---|---|---|
| E30 | With arguments in the card's memory, the rise with link sleep allowed is within 20 us of the rise with it not allowed. This only checks the runtime's default | such a launch pays all the same | the program does not report its arguments in card memory; no step was seen (E32) |
| E32 | If reads of the PC's memory show a step, it starts between 0.9 and 1.3 ms or between 3.8 and 4.6 ms of waiting (low confidence) | another timer | no step up to 600 ms: a link may be allowed to sleep and never do so |
| E34 | With link sleep not allowed, that step is absent. Allowed again, it returns within 20 % | the link is not, or not alone, the sleeper on this PC | no step with link sleep confirmed on; a state was not confirmed |
| E35 | With arguments in the PC's memory, the rise with link sleep allowed exceeds the rise with it not allowed by the height of the step, within 20 % | launches lose more or less than the step says | as E34; the program does not report its arguments in the PC's memory |

## Windows baselines, at stock settings

All GUESS. Medians of five starts. "O" is the time of a launch that does almost nothing. "Batch mean" is the mean of many
launches timed together.

| # | Prediction | If contradicted | Void if |
|---|---|---|---|
| E36 | First launch of `launch_gap`, 1 GiB and 4 GiB: 743 to 789 GB/s (766 within 3 %) | the stock core clock, the driver or the PC limits reads | the memory clock was below its maximum |
| E37 | At 4 GiB, gap plus second launch is longer with arguments in the PC's memory than in the card's, by the height of the step within 20 % | a read launch loses more or less than the step says | no step was seen; its timer is over 5 ms; the program does not report its arguments in the place asked for |
| E38 | Decode kernel, one column, time minus O: variant a 297 to 328 us, variant b 302 to 334 us (Linux within 5 %) | clock, power or the PC limits decode at stock | O is over 100 us, or varies by over 20 us |
| E39 | Prompt kernel, 8192 x 3072 x 512, batch mean: 347 to 396 us (5 to 20 % slower than Linux with the overclock) | under: power was not the limit. Over: look for throttling | hotspot reached 95 C |
| E40 | hipBLAS FP16 time over our kernel's time: 1.35 to 1.55 at 8192 x 3072, 0.95 to 1.10 at 3072 x 3072 and 3072 x 8192, 0.85 to 1.00 at 1024 x 3072. hipBLAS FP32 over FP16 at 8192 x 3072: 3.7 to 4.7 | the library changed, or the README's comparison does not carry over | hipBLAS did not run |
| E42 | The copy test of E41 on Windows: between -20 and +20 us, because arguments lie in the card's memory | the end of a launch pays instead | the 272 MiB times differ by over 10 us; no step was seen; the two sizes do not lie on both sides of the timer |
| E43 | Three fresh boots give the same answer on the step, with the same height within 20 % | the state of a boot matters | no step was seen; link state or power settings differ between the boots |
| E44 | The copied overclock changes E36's figures by less than 3 % | the core clock limits reads | the last stock run differs from the first by over 1 %; the core clock under load differs by less than 5 % between the two settings |
| E45 | It changes neither the wait at which the step starts nor its height by more than 20 % | counts against link sleep | same; no step at stock |
| E46 | It shortens E39's batch mean by 5 to 20 % | prompt speed is not set by power and clock alone | same |
| E47 | Both software paths of the newer Windows runtime show the step, and their rise differs by at most 20 % | user-space software plays a part | the log does not name the path asked for; neither shows a step; the program does not report its arguments in the PC's memory |
| E48 | Reading the sensors every 10 ms changes the medians by at most 0.5 %, or by the spread without it if that is larger | logging disturbs the numbers | a run has no sensor reading in its window |

## What each outcome would mean

The first row that fits counts.

| Outcome | Conclusion |
|---|---|
| The loss with link sleep on is under 100 us: E18 contradicted, E25 void | Nothing is learned about the cause of December's effect. E24 can still show that the link sleeps |
| E25 void for another reason, for example the state was not read back | The link question stays open |
| E24 and E25 met | Link sleep causes the slow-down on Linux |
| E25 met, E24 contradicted or void | Link sleep causes the slow-down. `link_probe` misses it or sees something else, and needs repair |
| E25 contradicted, over 90 % of the loss stays, E24 met | The link sleeps, but December's cost is something else |
| E25 contradicted, over 90 % of the loss stays, E24 not met | Not the link. If E19 is contradicted with link sleep off as well, the launch queue or the card's firmware is next |
| E25 contradicted in any other way | Link sleep is at most a part of the cost, or the result is not proven |

Nothing seen on Windows after a clear result on Linux means: Windows, that board or its settings do not let the link sleep.
It is not evidence of a Linux fault.

## What voids a run

- The link state was not read back, or did not change when it was switched.
- The link ran at less than its full width, or the system logged a PCIe error or a driver fault.
- Another program ran work on the card.
- Something read the card's sensors so often that more than 25 % of the long waits were fast.
- The program found an old value in a read, or its two clocks disagreed by more than 1 %.
- The program reported its arguments in another place than the test needs.
- The process starts did not agree, also after three more.
- The build did not pass the check that the clock is read at the right moment.

## Tests without a prediction

- Three launches in a row: every explanation predicts that only the second pays.
- One launch after a pause of the PC: an earlier test on another card gave no clear pattern.
- Switching off sleep on one link at a time: how the wake-up time divides between the card's two links is not known.
- The power that link sleep saves at rest.
- The card's firmware clock switch, driver tracing, and changing the queue's time slice: run only if the results above ask for them.
- The two-row, eight-column decode kernel and the other prompt kernels on Windows: reported only.
- Why the wake-up takes 0.23 ms. No public source gives a figure for this card.
- Why 1 GiB read at 754 GB/s and copied at 603 GB/s in November. None of these tests can answer it.
