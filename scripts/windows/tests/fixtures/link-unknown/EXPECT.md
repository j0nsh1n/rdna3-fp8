# link-unknown

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: every link key has the type Empty.

Source: rule: an answer that could not be read is neither a pass nor a fault. A property without a value has the type Empty

```
run: card-check.ps1
args: -FixtureDir {fix}
exit: 2
must: FIXTURE MODE
must: n/a
must: A3 UNKNOWN  1002:1478 gives no width and no speed
must: RESULT NOT PROVEN
mustnot: A3 PASS
mustnot: RESULT PASS
```
