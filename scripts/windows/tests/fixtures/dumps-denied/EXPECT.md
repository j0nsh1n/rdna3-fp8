# dumps-denied

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: a dump folder cannot be listed.

Source: rule: an answer that could not be read is neither a pass nor a fault

```
run: card-check.ps1
args: -FixtureDir {fix}
exit: 2
must: FIXTURE MODE
must: A6 UNKNOWN
must: administrator
must: RESULT NOT PROVEN
mustnot: A6 PASS
```
