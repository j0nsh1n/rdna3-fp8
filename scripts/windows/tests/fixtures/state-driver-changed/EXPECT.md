# state-driver-changed

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: the driver version changed between the records.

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
must: DIFFERENT  gpu.json
must: 32.0.32029.2010
must: 32.0.32031.5009
must: RESULT FAIL
mustnot: equal      gpu.json
```

Source: rule: driver, GPU scheduling, power settings, screens and boot must be the same before and after a run

```
run: run.ps1
args: -FixtureDir {fix} -LockPath {tmp}/gpu.lock -OutRoot {tmp}/runs -SettleSec 0 -Program {ps} -Arguments:-NoProfile -File fake-program.ps1 ok
exit: 1
must: FIXTURE MODE
must: program exit code 0
must: gpu.json
must: RESULT FAIL
```
