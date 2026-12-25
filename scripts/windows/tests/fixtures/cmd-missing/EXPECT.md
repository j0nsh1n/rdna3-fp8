# cmd-missing

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: `Get-PnpDevice` does not exist, as in PowerShell on Linux.

Source: rule: a missing command must not read as a missing card

```
run: card-check.ps1
args: -FixtureDir {fix}
exit: 2
must: FIXTURE MODE
must: A1 UNKNOWN
must: command unavailable: Get-PnpDevice
must: RESULT NOT PROVEN
mustnot: found 0 devices
mustnot: A1 PASS
```

Source: rule: a missing command must not read as a missing card

```
run: read-link.ps1
args: -FixtureDir {fix}
exit: 2
must: command unavailable: Get-PnpDevice
mustnot: is not present
```
