# state-no-card

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: no 744C in both records.

Source: rule: nothing is measured unless exactly one RX 7900 XT works

```
run: run.ps1
args: -FixtureDir {fix} -LockPath {tmp}/gpu.lock -OutRoot {tmp}/runs -SettleSec 0 -Program {ps} -Arguments:-NoProfile -File fake-program.ps1 ok
exit: 3
must: REFUSED: 0 RX 7900 XT (1002:744C) present
mustnot: running:
mustnot: VERDICT
```
