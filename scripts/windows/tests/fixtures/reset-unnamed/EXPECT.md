# reset-unnamed

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: one Display event 4101 without a driver name.

Source: rule: a display reset that names no driver counts as one of the card

```
run: card-check.ps1
args: -FixtureDir {fix}
exit: 1
must: FIXTURE MODE
must: A5 FAIL
mustnot: A5 PASS
```
