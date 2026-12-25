# driver-message

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: one event written by the AMD driver itself.

Source: rule: AMD publishes no list of its events, so they are shown and not counted, here and in state-record.ps1

```
run: card-check.ps1
args: -FixtureDir {fix}
exit: 0
must: A5 PASS
must: NOTE written by the AMD driver, not counted
must: amdwddmg id 62464
```
