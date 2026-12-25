# What these files must lead to

All files here are **synthetic**: written by hand from documentation, because no Windows output from this card
exists yet. Replace each with a real capture after the first run on Windows, and compare. The expected results
come from the rules in `rig/README.md`, not from the parser.

An event file replaces a clean log during repeat 2 of a run.

| File | Content | Expected |
|---|---|---|
| `events-clean.xml` | one ordinary record, number 5000 | no fault, no link error |
| `events-4101-amd.xml` | display driver `amdwddmg` was reset | exit 11 |
| `events-4101-intel.xml` | display driver `igfxn` was reset | exit 0: another vendor's driver |
| `events-4101-unknown.xml` | an unknown display driver was reset | exit 11: unknown counts |
| `events-whea-16.xml` | fatal PCIe error | exit 11 |
| `events-whea-17.xml` | corrected PCIe error | exit 0, one link error reported |
| `events-shrunk.xml` | newest record is number 12, below 5000 | exit 11, cannot prove no fault |
| `events-cleared.xml` | the log was cleared | exit 11, cannot prove no fault |
| `sensors-good.jsonl` | one matching card, all sensors | accepted |
| `sensors-two-cards.jsonl` | two matching cards | exit 2 |
| `sensors-no-hotspot.jsonl` | the card cannot report its hotspot | exit 2 |
| `sensors-garbage.jsonl` | unreadable lines before a good header | accepted: such lines say nothing |
| `certutil-sha256.txt` | hash text between two lines of prose | the 64 hex digits |
