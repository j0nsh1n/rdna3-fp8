# whea17

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: one WHEA-Logger event 17 (corrected PCI Express error) after boot.

Source: the Windows event provider Microsoft-Windows-WHEA-Logger reports hardware errors. 17 is a corrected PCI Express error

```
run: card-check.ps1
args: -FixtureDir {fix}
exit: 1
must: FIXTURE MODE
must: A5 FAIL
must: 1 hardware error event
must: id 17
must: RESULT FAIL
mustnot: A5 PASS
```
