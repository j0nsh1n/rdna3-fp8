# fast-startup

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: one WHEA event after the boot time, and the last start was Fast Startup (boot type 1), so the boot time is older than the last shut-down.

Source: Fast Startup reloads the saved Windows session: https://learn.microsoft.com/en-us/windows-hardware/drivers/kernel/distinguishing-fast-startup-from-wake-from-hibernation

```
run: card-check.ps1
args: -FixtureDir {fix}
exit: 1
must: A5 FAIL
must: the last start reloaded an old Windows session
must: Use Restart, not Shut down
mustnot: A5 PASS
```
