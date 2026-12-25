# state-equal

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: the same PC before and after: only uptime, free memory and the newest event number moved.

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
exit: 0
must: FIXTURE RECORDS
must: equal      os.json
must: equal      gpu.json
must: equal      sched.json
must: equal      power.json
must: equal      display.json
must: no new fault events
must: RESULT PASS
mustnot: DIFFERENT
mustnot: FLAG
```

Source: rule: driver, GPU scheduling, power settings, screens and boot must be the same before and after a run

```
run: run.ps1
args: -FixtureDir {fix} -LockPath {tmp}/gpu.lock -OutRoot {tmp}/runs -SettleSec 0 -Program {ps} -Arguments:-NoProfile -File fake-program.ps1 ok
exit: 0
must: FIXTURE MODE
must: program exit code 0
must: RESULT PASS
```
