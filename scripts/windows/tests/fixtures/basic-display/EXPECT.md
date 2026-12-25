# basic-display

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: 744C runs on the Microsoft Basic Display Adapter driver, status OK, code 0.

Source: the Microsoft Basic Display Adapter driver cannot run HIP programs, so only a driver from AMD passes

```
run: card-check.ps1
args: -FixtureDir {fix}
exit: 1
must: FIXTURE MODE
must: A2 FAIL
must: Microsoft
must: RESULT FAIL
mustnot: A2 PASS
```
