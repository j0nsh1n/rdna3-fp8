# state-code-unknown

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: Windows gives no problem code for 744C in both records.

Source: rule: nothing is measured unless exactly one RX 7900 XT works. -AcceptUnknown does not cover that

```
run: run.ps1
args: -FixtureDir {fix} -LockPath {tmp}/gpu.lock -OutRoot {tmp}/runs -AcceptUnknown -SettleSec 0 -Program {ps} -Arguments:-NoProfile -File fake-program.ps1 ok
exit: 3
must: REFUSED
must: problem code 'unknown: Windows gives no problem code'
mustnot: running:
mustnot: VERDICT
```
