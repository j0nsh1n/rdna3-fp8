# state-power-mode-changed

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: the Windows power mode changed from balanced to best performance; the plan stayed the same.

Source: rule: driver, GPU scheduling, power settings, screens and boot must be the same before and after a run

```
run: run.ps1
args: -FixtureDir {fix} -LockPath {tmp}/gpu.lock -OutRoot {tmp}/runs -SettleSec 0 -Program {ps} -Arguments:-NoProfile -File fake-program.ps1 ok
exit: 1
must: DIFFERENT  power.json: powerMode
must: VERDICT 1
```
