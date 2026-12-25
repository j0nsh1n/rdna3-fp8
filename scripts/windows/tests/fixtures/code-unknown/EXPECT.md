# code-unknown

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: 744C is present but neither source of the problem code can be read.

Source: rule: an answer that could not be read is neither a pass nor a fault. The code must be 0

```
run: card-check.ps1
args: -FixtureDir {fix}
exit: 2
must: FIXTURE MODE
must: A1 UNKNOWN
must: problem code could not be read
must: RESULT NOT PROVEN
mustnot: A1 PASS
```
