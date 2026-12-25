# unclean-stop

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: one Kernel-Power event 41 after boot: the PC froze and was switched off with the power button. No dump, no blue screen.

Source: https://learn.microsoft.com/en-us/troubleshoot/windows-client/performance/event-id-41-restart

```
run: card-check.ps1
args: -FixtureDir {fix}
exit: 1
must: FIXTURE MODE
must: A5 FAIL
must: 1 unclean stop(s)
must: Kernel-Power id 41
must: Use Restart, not Shut down
must: RESULT FAIL
mustnot: A5 PASS
mustnot: old Windows session
```
