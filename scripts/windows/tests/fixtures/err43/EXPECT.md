# err43

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: 744C with status Error and problem code 43.

Source: https://support.microsoft.com/windows/error-codes-in-device-manager-in-windows-524e9e89-4dee-8883-0afa-6bca0456324e, code 43: Windows stopped the device because it reported problems

```
run: card-check.ps1
args: -FixtureDir {fix}
exit: 1
must: FIXTURE MODE
must: A1 FAIL
must: problem code 43
must: clean driver install
must: RESULT FAIL
mustnot: A1 PASS
```
