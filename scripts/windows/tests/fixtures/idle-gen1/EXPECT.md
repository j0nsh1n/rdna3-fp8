# idle-gen1

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: width 16 on both ends, speed 1 at idle.

Source: the card lowers its link speed when idle, so a low speed without load is no fault

```
run: card-check.ps1
args: -FixtureDir {fix}
exit: 0
must: FIXTURE MODE
must: A3 PASS
must: idle speed is not a fault
must: RESULT PASS
```

Source: the fastest link of the card is gen4

```
run: card-check.ps1
args: -FixtureDir {fix} -UnderLoad
exit: 1
must: FIXTURE MODE
must: A3 FAIL
must: 1002:1478 speed gen1, want gen4 under load
must: Windows may keep an old value
mustnot: A3 PASS
```
