# reset-amd

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: one Display event 4101 naming amdwddmg after boot.

Source: https://learn.microsoft.com/en-us/archive/technet-wiki/1462.event-id-4101-display-driver-timeout-detection-and-recovery

```
run: card-check.ps1
args: -FixtureDir {fix}
exit: 1
must: FIXTURE MODE
must: A5 FAIL
must: amdwddmg
must: RESULT FAIL
mustnot: A5 PASS
```
