# lower-slot

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: the card sits behind chipset port 7F38 at 4 lanes; AE4D is missing.

Source: the card has a PCIe x16 connector and its own switch, so the slot link is the one of 1002:1478

```
run: card-check.ps1
args: -FixtureDir {fix}
exit: 1
must: FIXTURE MODE
must: A3 FAIL
must: 1002:1478 width 4, want 16
must: not in the x16 slot
mustnot: A3 PASS
```
