# state-unknown

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: the GPU scheduling mode could not be read after the run.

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
exit: 2
```

Source: rule: an answer that could not be read is neither a pass nor a fault

```
run: state-record.ps1
args: -Compare {tmp}/before -To {tmp}/after
exit: 2
must: UNKNOWN    sched.json
must: RESULT NOT PROVEN
mustnot: equal      sched.json
mustnot: RESULT PASS
```

Source: rule: an answer that could not be read is neither a pass nor a fault

```
run: run.ps1
args: -FixtureDir {fix} -LockPath {tmp}/gpu.lock -OutRoot {tmp}/runs -SettleSec 0 -Program {ps} -Arguments:-NoProfile -File fake-program.ps1 ok
exit: 2
must: FIXTURE MODE
must: program exit code 0
must: RESULT NOT PROVEN
```
