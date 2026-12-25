# root-port-unknown

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: 1478 says 16 lanes; the root port AE4D has no link keys. Windows gives none for some ports.

Source: the card has a PCIe x16 connector and its own switch, so the slot link is the one of 1002:1478. Both ends of one link have the same width, so 1478 decides

```
run: card-check.ps1
args: -FixtureDir {fix}
exit: 0
must: FIXTURE MODE
must: A3 PASS
must: 1002:1478 width 16
must: NOTE the port above 1002:1478 gives no full link reading
must: RESULT PASS
```
