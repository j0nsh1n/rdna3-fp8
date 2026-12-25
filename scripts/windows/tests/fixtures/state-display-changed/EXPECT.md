# state-display-changed

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: a monitor moved from the Intel output to the Radeon.

Source: the file list in the header of state-record.ps1

```
run: state-record.ps1
args: -FixtureDir {fix}/before -Out {tmp}/before
exit: 0
must: FIXTURE MODE
must: os.json
must: gpu.json
must: sched.json
must: power.json
must: display.json
must: gpu-users.csv
must: events-base.json
```

Source: the file list in the header of state-record.ps1

```
run: state-record.ps1
args: -FixtureDir {fix}/after -Out {tmp}/after
exit: 0
```

Source: rule: driver, GPU scheduling, power settings, screens and boot must be the same before and after a run

```
run: state-record.ps1
args: -Compare {tmp}/before -To {tmp}/after
exit: 1
must: DIFFERENT  display.json
must: RESULT FAIL
mustnot: equal      display.json
```
