# log-short

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: the oldest record in the System log is newer than the boot: the log was cleared or has wrapped.

Source: rule: a log that starts after the boot cannot show that nothing happened since the boot

```
run: card-check.ps1
args: -FixtureDir {fix}
exit: 2
must: FIXTURE MODE
must: A5 UNKNOWN
must: cleared or has wrapped
must: RESULT NOT PROVEN
mustnot: A5 PASS
```
