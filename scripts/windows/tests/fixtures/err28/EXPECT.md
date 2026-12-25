# err28

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: 744C with problem code 28 and no driver.

Source: https://support.microsoft.com/windows/error-codes-in-device-manager-in-windows-524e9e89-4dee-8883-0afa-6bca0456324e, code 28: the drivers are not installed

```
run: card-check.ps1
args: -FixtureDir {fix}
exit: 1
must: FIXTURE MODE
must: A1 FAIL
must: problem code 28
must: install driver
must: A2 FAIL
must: RESULT FAIL
mustnot: A1 PASS
mustnot: A2 PASS
```
