# dump-new

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: one graphics dump newer than the boot and one older.

Source: rule: no crash dump may be newer than the boot

```
run: card-check.ps1
args: -FixtureDir {fix}
exit: 1
must: FIXTURE MODE
must: A6 FAIL
must: 1 crash dump
must: WATCHDOG-20261223-1105.dmp
must: RESULT FAIL
mustnot: A6 PASS
mustnot: WATCHDOG-20261201-0900.dmp
```
