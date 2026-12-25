# absent

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: a PC where the card is not detected: only Intel graphics present; the AMD switch and audio entries are remembered but not present; port AE4D is missing.

Source: the content above: no 744C is present, and remembered devices do not count

```
run: card-check.ps1
args: -FixtureDir {fix}
exit: 1
must: FIXTURE MODE
must: A1 FAIL  found 0 devices with 1002:744C
must: 4 AMD PCI entries are remembered but not present
must: 8086:AE4D (the x16 slot) is not present
must: A2 NOT RUN
must: A3 NOT RUN
must: A4 NOT RUN
must: A5 PASS
must: RESULT FAIL
mustnot: A1 PASS
```

Source: the content above: the ports have no link keys

```
run: read-link.ps1
args: -FixtureDir {fix}
exit: 2
must: FIXTURE MODE
must: 8086:7ECC
must: no link keys
must: 8086:AE4D (the x16 slot) is not present
mustnot: 1002:1478
```
