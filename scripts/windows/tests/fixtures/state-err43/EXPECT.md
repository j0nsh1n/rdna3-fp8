# state-err43

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: 744C with status Error and problem code 43 in both records.

Source: rule: nothing is measured unless exactly one RX 7900 XT works

```
run: run.ps1
args: -FixtureDir {fix} -LockPath {tmp}/gpu.lock -OutRoot {tmp}/runs -SettleSec 0 -Program {ps} -Arguments:-NoProfile -File fake-program.ps1 ok
exit: 3
must: REFUSED: the RX 7900 XT has status 'Error' and problem code '43'
mustnot: running:
mustnot: VERDICT
```
