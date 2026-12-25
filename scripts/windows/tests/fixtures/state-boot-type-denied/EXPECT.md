# state-boot-type-denied

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: Windows refuses the question how it last started, in both records.

Source: rule: an answer that could not be read is neither a pass nor a fault

```
run: run.ps1
args: -FixtureDir {fix} -LockPath {tmp}/gpu.lock -OutRoot {tmp}/runs -SettleSec 0 -Program {ps} -Arguments:-NoProfile -File fake-program.ps1 ok
exit: 2
must: NOT STARTED
must: lastBootEvent
mustnot: running:
mustnot: VERDICT
```
