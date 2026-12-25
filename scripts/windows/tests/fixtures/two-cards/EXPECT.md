# two-cards

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: two present devices with 1002:744C.

Source: rule: exactly one 1002:744C, because the scripts could not tell which one a program used

```
run: card-check.ps1
args: -FixtureDir {fix}
exit: 1
must: FIXTURE MODE
must: A1 FAIL  found 2 devices with 1002:744C
must: RESULT FAIL
mustnot: A1 PASS
```
