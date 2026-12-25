# state-reset

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: a new Display event 4101 naming amdwddmg, plus an old one that was there before.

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

Source: rule: any new fault event stops the measurement

```
run: state-record.ps1
args: -Compare {tmp}/before -To {tmp}/after
exit: 5
must: 1 new fault event
must: amdwddmg
must: RESULT STOP
mustnot: 2 new fault events
mustnot: no new fault events
```

Source: rule: any new fault event stops the measurement

```
run: run.ps1
args: -FixtureDir {fix} -LockPath {tmp}/gpu.lock -OutRoot {tmp}/runs -SettleSec 0 -Program {ps} -Arguments:-NoProfile -File fake-program.ps1 ok
exit: 5
must: FIXTURE MODE
must: program exit code 0
must: RESULT STOP
```
