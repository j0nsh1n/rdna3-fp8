# vram-low

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: the driver reports 16368 MiB.

Source: a 20 GB card shows 20480 MiB less a small reserve

```
run: card-check.ps1
args: -FixtureDir {fix}
exit: 1
must: FIXTURE MODE
must: A4 FAIL  16368 MiB, want 20400 to 20480
mustnot: A4 PASS
```
