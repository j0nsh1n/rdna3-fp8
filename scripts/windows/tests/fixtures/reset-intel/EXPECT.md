# reset-intel

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: one Display event 4101 naming igfxn after boot.

Source: https://learn.microsoft.com/en-us/archive/technet-wiki/1462.event-id-4101-display-driver-timeout-detection-and-recovery. Intel graphics uses the same event number, and its driver names start with ig

```
run: card-check.ps1
args: -FixtureDir {fix}
exit: 0
must: FIXTURE MODE
must: A5 PASS
must: igfxn
must: not counted
```
