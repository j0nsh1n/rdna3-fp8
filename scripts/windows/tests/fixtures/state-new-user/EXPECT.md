# state-new-user

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: a game uses 40 % of a Radeon engine after the run; the desktop compositor is under 1 %.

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

Source: rule: another program above 1 % on the card is flagged

```
run: state-record.ps1
args: -Compare {tmp}/before -To {tmp}/after
exit: 0
must: FLAG
must: game.exe
must: RESULT PASS
mustnot: gpu-users.csv: dwm
```
