# width8

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: the slot link (1478 and AE4D) is 8 lanes wide while the card function 744C says 16.

Source: the card has a PCIe x16 connector and its own switch, so the slot link is the one of 1002:1478

```
run: card-check.ps1
args: -FixtureDir {fix}
exit: 1
must: FIXTURE MODE
must: A3 FAIL
must: 1002:1478 width 8, want 16
must: RESULT FAIL
mustnot: A3 PASS
```
