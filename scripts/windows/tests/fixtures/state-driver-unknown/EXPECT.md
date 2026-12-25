# state-driver-unknown

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: Windows gives no driver version for 744C in both records.

Source: rule: an answer that could not be read is neither a pass nor a fault

```
run: run.ps1
args: -FixtureDir {fix} -LockPath {tmp}/gpu.lock -OutRoot {tmp}/runs -SettleSec 0 -Program {ps} -Arguments:-NoProfile -File fake-program.ps1 ok
exit: 2
must: NOT STARTED
must: unknown: Windows gives no driver version
mustnot: running:
mustnot: VERDICT
```
