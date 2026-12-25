# plan-hidden

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: powercfg prints the group but not the link setting, as `/q` does for a hidden setting.

Source: the setting is hidden: https://learn.microsoft.com/en-us/windows-hardware/customize/power-settings/pci-express-settings-link-state-power-management

```
run: link-sleep.ps1
args: -FixtureDir {fix}
exit: 2
must: could not be read
mustnot: AC 0
mustnot: AC 1
mustnot: AC 2
```

Source: the setting is hidden: https://learn.microsoft.com/en-us/windows-hardware/customize/power-settings/pci-express-settings-link-state-power-management

```
run: read-link.ps1
args: -FixtureDir {fix}
exit: 2
must: power plan link setting: could not be read
```
