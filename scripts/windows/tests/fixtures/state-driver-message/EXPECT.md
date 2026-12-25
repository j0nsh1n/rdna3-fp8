# state-driver-message

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: one new event written by the AMD driver itself.

Source: rule: AMD publishes no list of its events, so they are flagged and not counted, here and in card-check.ps1

```
run: run.ps1
args: -FixtureDir {fix} -LockPath {tmp}/gpu.lock -OutRoot {tmp}/runs -SettleSec 0 -Program {ps} -Arguments:-NoProfile -File fake-program.ps1 ok
exit: 0
must: FLAG       events-base.json: written by the AMD driver, not counted
must: amdwddmg id 62464
must: FLAGS 1
must: VERDICT 0
mustnot: STOP 
```
