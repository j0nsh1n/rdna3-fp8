# binaries

Synthetic: written by hand from documentation. No real Windows output existed when this was written (2026-12-23).

Content: `sources.json` names the search folders. The test runner makes the small program files in `{pe}` when it runs:
`probe.exe` imports `amdhip64_7.dll` and `KERNEL32.dll`. In `{pe}/fixture-driver` the System32 folder also holds a HIP DLL. `abc.txt` holds the three letters abc; its digest in the list is
the published SHA-256 test value, not one worked out by these scripts.

Source: a matching file is accepted, and Windows looks in the program's own folder first: https://learn.microsoft.com/en-us/windows/win32/dlls/dynamic-link-library-search-order

```
run: verify-binaries.ps1
args: -FixtureDir {pe}/fixture -Dir {pe}/good
exit: 0
must: FIXTURE MODE
must: ok        probe.exe
must: ok        abc.txt
must: amdhip64_7.dll from the program's folder
must: RESULT PASS
mustnot: MISSING
mustnot: NOTE
```

Source: rule: a file whose hash differs from the list is refused

```
run: verify-binaries.ps1
args: -FixtureDir {pe}/fixture -Dir {pe}/flipped
exit: 1
must: FIXTURE MODE
must: WRONG     probe.exe
must: RESULT FAIL
mustnot: ok        probe.exe
```

Source: without a copy beside the program, System32 is next: https://learn.microsoft.com/en-us/windows/win32/dlls/dynamic-link-library-search-order

```
run: verify-binaries.ps1
args: -FixtureDir {pe}/fixture-driver -Dir {pe}/driver-copy
exit: 0
must: FIXTURE MODE
must: amdhip64_7.dll from System32
must: NOTE this is not a copy beside the program
```

Source: a program does not start without a DLL that it imports. The files are right, so this is not the exit code of a damaged file

```
run: verify-binaries.ps1
args: -FixtureDir {pe}/fixture -Dir {pe}/no-dll
exit: 7
must: FIXTURE MODE
must: MISSING amdhip64_7.dll
must: RESULT DLL MISSING
mustnot: RESULT PASS
```

Source: the same for a DLL that the copied DLL needs

```
run: verify-binaries.ps1
args: -FixtureDir {pe}/fixture -Dir {pe}/needs-more
exit: 7
must: FIXTURE MODE
must: MISSING MSVCP140.dll (needed by amdhip64_7.dll)
must: RESULT DLL MISSING
```

Source: rule: a program that is not in the list is not accepted

```
run: verify-binaries.ps1
args: -FixtureDir {pe}/fixture -Dir {pe}/unlisted
exit: 1
must: FIXTURE MODE
must: UNLISTED  extra.exe
must: other.exe is in the folder but not in the list
must: RESULT FAIL
```

Source: rule: a file that is in the list but not in the folder must be named

```
run: verify-binaries.ps1
args: -FixtureDir {pe}/fixture -Dir {pe}/not-copied
exit: 1
must: FIXTURE MODE
must: MISSING   probe.exe is in the list but not in the folder
must: RESULT FAIL
```

Source: rule: a file that cannot be read is not a pass

```
run: verify-binaries.ps1
args: -FixtureDir {pe}/fixture -Dir {pe}/not-a-program
exit: 2
must: FIXTURE MODE
must: UNREADABLE probe.exe
must: RESULT NOT PROVEN
mustnot: RESULT PASS
```

Source: rule: a check that looked at nothing must not say that all is well

```
run: verify-binaries.ps1
args: -FixtureDir {pe}/fixture -Dir {pe}/empty-list
exit: 1
must: FIXTURE MODE
must: the list names no file
must: RESULT FAIL
mustnot: RESULT PASS
```
