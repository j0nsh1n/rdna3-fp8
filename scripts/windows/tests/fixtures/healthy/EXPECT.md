# healthy

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: one 744C, status OK, code 0, AMD driver, 1478 and AE4D both width 16 and speed 4, 20464 MiB, no error events, no dumps. The power plan link setting is AC 1, DC 2.

Source: the content above meets every condition. A 20 GB card shows 20480 MiB less a small reserve

```
run: card-check.ps1
args: -FixtureDir {fix}
exit: 0
must: FIXTURE MODE
must: A1 PASS
must: A2 PASS
must: 32.0.32029.2010
must: A3 PASS
must: A4 PASS  20464 MiB
must: A5 PASS
must: A6 PASS
must: RESULT PASS
mustnot: FAIL
mustnot: UNKNOWN
```

Source: the card has a PCIe x16 connector and its own switch, so the slot link is the one of 1002:1478. Its fastest link is gen4

```
run: card-check.ps1
args: -FixtureDir {fix} -UnderLoad
exit: 0
must: FIXTURE MODE
must: A3 PASS
must: RESULT PASS
```

Source: the content above. The link values 0, 1 and 2: https://learn.microsoft.com/en-us/windows-hardware/customize/power-settings/pci-express-settings-link-state-power-management. No property says whether link sleep is on

```
run: read-link.ps1
args: -FixtureDir {fix}
exit: 0
must: 1002:1478
must: gen4 (16 GT/s) x16
must: supported sleep states (raw number) 6
must: Windows controls link power: yes
must: AC 1 (moderate power savings)
must: DC 2 (maximum power savings)
must: Balanced: AC 1, DC 2
must: is not known: whether link sleep is switched on right now
```

Source: the content above. The values: https://learn.microsoft.com/en-us/windows-hardware/customize/power-settings/pci-express-settings-link-state-power-management

```
run: link-sleep.ps1
args: -FixtureDir {fix}
exit: 0
must: AC 1 (moderate power savings)
must: Nothing was changed
```

Source: the powercfg commands /setacvalueindex and /setactive

```
run: link-sleep.ps1
args: -FixtureDir {fix} -Set 0
exit: 0
must: THIS SCRIPT CAN CHANGE A SYSTEM SETTING
must: would run: powercfg /setacvalueindex 381b4222-f694-41f0-9685-ff5bb260df2e SUB_PCIEXPRESS ASPM 0
must: would run: powercfg /setactive 381b4222-f694-41f0-9685-ff5bb260df2e
must: Nothing was changed
```

Source: rule: fixture mode never touches the PC

```
run: link-sleep.ps1
args: -FixtureDir {fix} -Set 0 -Apply
exit: 3
must: fixture mode never changes a setting
```

Source: https://learn.microsoft.com/en-us/windows-hardware/customize/power-settings/pci-express-settings-link-state-power-management: only value 2 asks for the L1 sleep state, and 0 turns it off

```
run: link-sleep.ps1
args: -FixtureDir {fix} -Set 1
exit: 3
must: use 0 or 2
```
