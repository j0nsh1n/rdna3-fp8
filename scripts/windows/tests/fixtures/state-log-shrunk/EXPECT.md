# state-log-shrunk

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: the newest record number is lower after the run: the log was cleared.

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

Source: record numbers only grow, so a lower newest number means that the log was cleared

```
run: state-record.ps1
args: -Compare {tmp}/before -To {tmp}/after
exit: 5
must: cannot prove that there was no fault
must: RESULT STOP
mustnot: no new fault events
```
