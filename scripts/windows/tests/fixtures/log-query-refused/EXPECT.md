# log-query-refused

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: the System log can be read, but Windows refuses the question about errors.

Source: rule: an answer that could not be read is neither a pass nor a fault

```
run: card-check.ps1
args: -FixtureDir {fix}
exit: 2
must: FIXTURE MODE
must: A5 UNKNOWN
must: RESULT NOT PROVEN
mustnot: A5 PASS
mustnot: A5 FAIL
```
