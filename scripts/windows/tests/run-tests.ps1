# Tests for the Windows scripts, with plain assertions. Needs no card and no installs.
#
#   powershell -ExecutionPolicy Bypass -File scripts\windows\tests\run-tests.ps1 [-Only <text>] [-Keep]
#
# -Only  run only the fixtures and groups whose name contains this text.
# -Keep  leave the work folder (build\windows-tests-<process>) in place.
#
# Runs on Windows PowerShell 5.1 and on PowerShell 7. The fixtures are synthetic: a pass shows that the scripts judge
# those answers correctly, not that Windows answers in that form.
#
# Exit codes: 0 all passed. 1 at least one failed, or nothing was tested.
[CmdletBinding(PositionalBinding = $false)]
param([string]$Only, [switch]$Keep)
$ErrorActionPreference = 'Stop'
$scripts = Split-Path -Parent $PSScriptRoot
$shell = (Get-Process -Id $PID).Path
$work = [System.IO.Path]::GetFullPath((Join-Path $scripts "../../build/windows-tests-$PID"))
[void][System.IO.Directory]::CreateDirectory($work)
$filter = $Only
$script:Passed = 0
$script:Failures = @()

function Assert-True([string]$What, [bool]$Condition, [string]$Detail = '') {
    if ($Condition) { $script:Passed++; return }
    $script:Failures += $What
    Write-Host "RED  $What"
    if ($Detail) { Write-Host (($Detail -split "`n" | ForEach-Object { "     | $_" }) -join "`n") }
}

function Invoke-Child([string]$Script, [string[]]$Arguments) {
    $ErrorActionPreference = 'Continue'
    $lines = @(& $shell -NoProfile -ExecutionPolicy Bypass -File $Script @Arguments 2>&1 | ForEach-Object { "$_" })
    [pscustomobject]@{ code = $LASTEXITCODE; text = $lines -join "`n" }
}

# For a run whose program lives on. On Windows that program holds the output pipe open, so Invoke-Child would wait for it.
function Invoke-ChildToFile([string]$Script, [string[]]$Arguments) {
    $file = "$work/child-output.txt"
    $words = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $Script) + $Arguments | ForEach-Object { '"' + $_ + '"' }
    $child = Start-Process -FilePath $shell -PassThru -ArgumentList $words -RedirectStandardOutput $file
    # Without this, Windows PowerShell 5.1 forgets the exit code.
    [void]$child.Handle
    $child.WaitForExit()
    $reader = New-Object System.IO.StreamReader ([System.IO.File]::Open($file, 'Open', 'Read', 'ReadWrite'))
    try { [pscustomobject]@{ code = $child.ExitCode; text = $reader.ReadToEnd() } } finally { $reader.Dispose() }
}

function Assert-Run([string]$What, $Run, [int]$ExitCode, [string[]]$Must = @(), [string[]]$MustNot = @()) {
    Assert-True "$What exits with $ExitCode" ($Run.code -eq $ExitCode) "exit code $($Run.code)`n$($Run.text)"
    foreach ($m in $Must) { Assert-True "$What says '$m'" $Run.text.Contains($m) $Run.text }
    foreach ($m in $MustNot) { Assert-True "$What does not say '$m'" (-not $Run.text.Contains($m)) $Run.text }
}

function Test-Group([string]$Name, [scriptblock]$Body) {
    if ($filter -and -not $Name.Contains($filter)) { return }
    $before = $script:Passed; $red = $script:Failures.Count
    & $Body
    Write-Host ("{0,-5} {1} ({2} checks)" -f $(if ($script:Failures.Count -gt $red) { 'FAIL' } else { 'ok' }), $Name, ($script:Passed - $before + $script:Failures.Count - $red))
}

function Read-Expectation([string]$Path) {
    $case = $null
    foreach ($line in [System.IO.File]::ReadAllLines($Path)) {
        if ($line -notmatch '^(run|args|exit|must|mustnot): (.*)$') { continue }
        $key = $Matches[1]; $value = $Matches[2]
        if ($key -eq 'run') { if ($case) { $case }; $case = [pscustomobject]@{ run = $value; args = ''; exit = $null; must = @(); mustnot = @() } }
        elseif ($key -in 'must', 'mustnot') { $case.$key += $value }
        else { $case.$key = $value }
    }
    if ($case) { $case }
}

function Write-Binary([string]$Path, [byte[]]$Bytes) {
    [void][System.IO.Directory]::CreateDirectory((Split-Path -Parent $Path))
    [System.IO.File]::WriteAllBytes($Path, $Bytes)
}
function Write-Ascii([string]$Path, [string]$Text) { Write-Binary $Path ([System.Text.Encoding]::ASCII.GetBytes($Text)) }

# The smallest file with a 64-bit PE header, one section and an import table with these names.
function Get-ProgramImage([string[]]$Imports) {
    $b = New-Object byte[] 1024
    $put = { param([int]$At, [byte[]]$Data) [Array]::Copy($Data, 0, $b, $At, $Data.Length) }
    & $put 0 ([byte[]](0x4D, 0x5A)); & $put 60 ([BitConverter]::GetBytes(64)); & $put 64 ([byte[]](0x50, 0x45, 0, 0, 0x64, 0x86, 1, 0))
    & $put 84 ([BitConverter]::GetBytes([uint16]240)); & $put 88 ([BitConverter]::GetBytes([uint16]0x20B))
    & $put 208 ([BitConverter]::GetBytes([uint32]0x1000))
    & $put 340 ([BitConverter]::GetBytes([uint32]0x1000)); & $put 344 ([BitConverter]::GetBytes([uint32]512)); & $put 348 ([BitConverter]::GetBytes([uint32]512))
    $text = 512 + 20 * ($Imports.Count + 1)
    for ($i = 0; $i -lt $Imports.Count; $i++) {
        & $put (512 + 20 * $i + 12) ([BitConverter]::GetBytes([uint32](0x1000 + $text - 512)))
        & $put $text ([System.Text.Encoding]::ASCII.GetBytes($Imports[$i]))
        $text += $Imports[$i].Length + 1
    }
    , $b
}

function Initialize-ProgramFolder([string]$Pe, [string]$Fixture) {
    foreach ($windows in 'fixture', 'fixture-driver') {
        Write-Binary "$Pe/$windows/system32/KERNEL32.dll" (Get-ProgramImage @())
        Copy-Item -LiteralPath (Join-Path $Fixture 'sources.json') -Destination "$Pe/$windows/sources.json"
    }
    Write-Binary "$Pe/fixture-driver/system32/amdhip64_7.dll" (Get-ProgramImage @('KERNEL32.dll'))
    $probe = Get-ProgramImage @('amdhip64_7.dll', 'KERNEL32.dll')
    $hip = Get-ProgramImage @('KERNEL32.dll')
    foreach ($case in 'good', 'flipped', 'no-dll', 'needs-more', 'unlisted', 'not-copied', 'not-a-program', 'empty-list', 'driver-copy') {
        $dir = "$Pe/$case"
        Write-Binary "$dir/probe.exe" $probe
        if ($case -notin 'no-dll', 'driver-copy') { Write-Binary "$dir/amdhip64_7.dll" $hip }
        if ($case -eq 'needs-more') { Write-Binary "$dir/amdhip64_7.dll" (Get-ProgramImage @('MSVCP140.dll')) }
        if ($case -eq 'not-a-program') { Write-Ascii "$dir/probe.exe" ('plain text ' * 20) }
        Write-Ascii "$dir/SHA256SUMS" "$((Get-FileHash -LiteralPath "$dir/probe.exe" -Algorithm SHA256).Hash.ToLowerInvariant())  probe.exe`n"
    }
    Write-Ascii "$Pe/good/abc.txt" 'abc'
    Write-Ascii "$Pe/good/SHA256SUMS" ([System.IO.File]::ReadAllText("$Pe/good/SHA256SUMS") + "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad *abc.txt`r`n")
    $probe[1000] = 1
    Write-Binary "$Pe/flipped/probe.exe" $probe
    Write-Binary "$Pe/unlisted/extra.exe" (Get-ProgramImage @('KERNEL32.dll'))
    Write-Binary "$Pe/unlisted/hip6/other.exe" (Get-ProgramImage @('KERNEL32.dll'))
    Remove-Item -LiteralPath "$Pe/not-copied/probe.exe"
    Write-Ascii "$Pe/empty-list/SHA256SUMS" "`n"
}

# A copy of the scripts whose shared file ends with stand-ins for Windows' commands. It tests the code that asks Windows,
# which fixture mode leaves out. The stand-ins follow Microsoft's documentation, so they prove no more than that.
function Copy-WithStandIn([string]$Name, [string]$Code) {
    $dir = "$work/$Name"
    [void][System.IO.Directory]::CreateDirectory($dir)
    foreach ($f in Get-ChildItem -LiteralPath $scripts -Filter '*.ps1') { Copy-Item -LiteralPath $f.FullName -Destination $dir }
    Write-Ascii "$dir/Common.ps1" ([System.IO.File]::ReadAllText("$dir/Common.ps1") + "`n" + $Code)
    $dir
}

# The wrapper starts its program in the current folder, so fake-program.ps1 needs no path, which could hold spaces.
Push-Location -LiteralPath $PSScriptRoot

foreach ($folder in Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'fixtures') -Directory | Sort-Object Name) {
    Test-Group "fixture $($folder.Name)" {
        $file = Join-Path $folder.FullName 'EXPECT.md'
        $text = [System.IO.File]::ReadAllText($file)
        $cases = @(Read-Expectation $file)
        Assert-True "$($folder.Name) is marked synthetic" $text.Contains('Synthetic:')
        Assert-True "$($folder.Name) has cases, each with a source" ($cases.Count -gt 0 -and [regex]::Matches($text, '(?m)^Source: \S').Count -eq $cases.Count)
        $tmp = "$work/$($folder.Name)"
        [void][System.IO.Directory]::CreateDirectory($tmp)
        if ($text.Contains('{pe}')) { Initialize-ProgramFolder "$tmp/pe" $folder.FullName }
        foreach ($case in $cases) {
            # -Arguments: comes last and is one argument, spaces included.
            $options, $programArguments = $case.args -split ' (?=-Arguments:)', 2
            $arguments = @(@($options -split ' ') + $programArguments | Where-Object { $_ } | ForEach-Object {
                $_.Replace('{fix}', $folder.FullName).Replace('{tmp}', $tmp).Replace('{pe}', "$tmp/pe").Replace('{ps}', $shell)
            })
            Assert-True "$($folder.Name) states an exit code" ($null -ne $case.exit)
            Assert-Run "$($folder.Name): $($case.run) $($case.args)" (Invoke-Child (Join-Path $scripts $case.run) $arguments) $case.exit $case.must $case.mustnot
        }
    }
}

$equal = Join-Path $PSScriptRoot 'fixtures/state-equal'
$unknown = Join-Path $PSScriptRoot 'fixtures/state-unknown'
$run = Join-Path $scripts 'run.ps1'
function Get-FakeCall([string]$Mode) { '-Program', $shell, "-Arguments:-NoProfile -File fake-program.ps1 $Mode" }
function Read-Json([string]$Path) { [System.IO.File]::ReadAllText($Path) | ConvertFrom-Json }

Test-Group 'run wrapper' {
    $base = @('-FixtureDir', $equal, '-LockPath', "$work/run/gpu.lock", '-OutRoot', "$work/run", '-SettleSec', '0')
    [void][System.IO.Directory]::CreateDirectory("$work/run")
    # Each of these was once taken for an option of the wrapper, or split at the colon.
    # The backslash is not last: Windows PowerShell 5.1 breaks a text that ends in one before the wrapper sees it.
    $given = '--a --verbose --name foo -n 5 back\slash\ --csv=D:\out\x.csv'
    $r = Invoke-Child $run ($base + '-Name' + 'args' + (Get-FakeCall "args $given"))
    Assert-Run 'arguments' $r 0 (@("arguments: -NoProfile -File fake-program.ps1 args $given") + @($given -split ' ' | ForEach-Object { "arg <$_>" }))
    $folder = @(Get-ChildItem -LiteralPath "$work/run" -Directory -Filter '*-args')[0].FullName
    $prog = Read-Json "$folder/prog.json"
    Assert-True 'prog.json holds the arguments' ($prog.arguments -eq "-NoProfile -File fake-program.ps1 args $given") $prog.arguments
    Assert-True 'prog.json holds the exit code' ($prog.exitCode -eq 0)
    Assert-True 'stdout.txt holds the output' ([System.IO.File]::ReadAllText("$folder/stdout.txt").Contains('fake program: args'))
    $verdict = Read-Json "$folder/verdict.json"
    Assert-True 'verdict.json and the records say that they come from a fixture' ($verdict.fixture -eq $true -and (Read-Json "$folder/before/os.json").fixture -eq $true)
    Assert-True 'verdict.json counts no flags' ($verdict.flags -eq 0)
    foreach ($extra in @('256', '5'), @('-TimeoutSecs', '5'), @('-TimeoutSec', 'abc')) {
        Assert-Run "a call with '$extra'" (Invoke-Child $run ($base + '-Program' + $shell + $extra)) 1 @() @('VERDICT', 'running:')
    }

    foreach ($case in @('state-new-user', 'game.exe'), @('state-driver-changed', '32.0.32031.5009')) {
        $where = "$work/reasons/$($case[0])"
        [void](Invoke-Child $run (@('-FixtureDir', (Join-Path $PSScriptRoot "fixtures/$($case[0])"), '-LockPath', "$work/run/gpu.lock", '-OutRoot', $where, '-SettleSec', '0') + (Get-FakeCall 'ok')))
        $folder = @(Get-ChildItem -LiteralPath $where -Directory)[0].FullName
        Assert-True "compare.txt gives the reason in $($case[0])" ([System.IO.File]::ReadAllText("$folder/compare.txt").Contains($case[1]))
        if ($case[0] -eq 'state-new-user') { Assert-True 'verdict.json counts the flag' ((Read-Json "$folder/verdict.json").flags -eq 1) }
    }

    Assert-Run 'a failing program' (Invoke-Child $run ($base + (Get-FakeCall 'fail'))) 6 @('program exit code 7', 'VERDICT 6') @('VERDICT 0')
    $clock = [System.Diagnostics.Stopwatch]::StartNew()
    Assert-Run 'a hanging program' (Invoke-Child $run ($base + '-TimeoutSec' + '2' + (Get-FakeCall 'sleep'))) 6 @('STOPPED: the program ran longer than 2 s', 'VERDICT 6')
    Assert-True 'a hanging program is stopped in time' ($clock.Elapsed.TotalSeconds -lt 18) "$($clock.Elapsed.TotalSeconds) s"
    Assert-Run 'a missing program' (Invoke-Child $run ($base + '-Program' + "$work/run/none.exe")) 3 @('the program does not exist') @('RESULT', 'running:')
    Assert-Run 'an unusable lock file' (Invoke-Child $run (@('-FixtureDir', $equal, '-LockPath', "$work/no-such-folder/x.lock", '-OutRoot', "$work/run") + (Get-FakeCall 'ok'))) 3 @('cannot be used') @('LOCK BUSY')
    # A file error that is not a lock must not read as a second measurement.
    Assert-Run 'a lock path that is too long' (Invoke-Child $run (@('-FixtureDir', $equal, '-LockPath', "$work/$('x' * 300)", '-OutRoot', "$work/run") + (Get-FakeCall 'ok'))) 3 @('cannot be used') @('LOCK BUSY')

    # before\ of this copy is the record with the unreadable item, so the wrapper meets it before the start.
    foreach ($when in 'before', 'after') { [void][System.IO.Directory]::CreateDirectory("$work/gap/$when"); Copy-Item -LiteralPath "$unknown/after/sources.json" -Destination "$work/gap/$when" }
    $gap = @('-FixtureDir', "$work/gap", '-LockPath', "$work/run/gpu.lock", '-OutRoot', "$work/run", '-SettleSec', '0')
    Assert-Run 'an unreadable state' (Invoke-Child $run ($gap + (Get-FakeCall 'ok'))) 2 @('NOT STARTED', 'sched.json') @('running:')
    Assert-Run 'an accepted unreadable state' (Invoke-Child $run ($gap + '-AcceptUnknown' + (Get-FakeCall 'ok'))) 0 @('running:', 'UNKNOWN    sched.json', 'accepted by -AcceptUnknown')
}

function Get-HeldProgram([string]$Holder) {
    # The wrapper may be writing it, or may not have made it yet. The caller asks again.
    $text = try { [System.IO.File]::ReadAllText($Holder) } catch { '' }
    if ($text -match 'program (\d+) started') { [int]$Matches[1] }
}

Test-Group 'lock' {
    $lock = "$work/lock/gpu.lock"
    [void][System.IO.Directory]::CreateDirectory("$work/lock")
    $arguments = @('-FixtureDir', $equal, '-LockPath', $lock, '-OutRoot', "$work/lock", '-SettleSec', '0')
    $first = Start-Process -FilePath $shell -PassThru -ArgumentList (@('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $run) + $arguments + '-TimeoutSec' + '6' + (Get-FakeCall 'sleep') | ForEach-Object { '"' + $_ + '"' })
    $clock = [System.Diagnostics.Stopwatch]::StartNew()
    while (-not (Get-HeldProgram "$lock.holder.txt") -and $clock.Elapsed.TotalSeconds -lt 30) { Start-Sleep -Milliseconds 100 }
    Assert-True 'the first run takes the lock' (Test-Path -LiteralPath "$lock.holder.txt")
    Assert-Run 'a second run' (Invoke-Child $run ($arguments + (Get-FakeCall 'ok'))) 4 @('LOCK BUSY', "process $($first.Id)") @('running:')
    Assert-True 'the first run was still going' (-not $first.HasExited)
    $first.WaitForExit()
    Assert-Run 'a third run after the first' (Invoke-Child $run ($arguments + (Get-FakeCall 'ok'))) 0 @('running:') @('LOCK BUSY')

    $held = @($lock, "$lock.holder.txt" | ForEach-Object { [System.IO.File]::Open($_, 'OpenOrCreate', 'ReadWrite', 'None') })
    Assert-Run 'a run while the holder file is being written' (Invoke-Child $run ($arguments + (Get-FakeCall 'ok'))) 4 @('LOCK BUSY') @('SCRIPT ERROR')
    foreach ($h in $held) { $h.Dispose() }

    $dir = Copy-WithStandIn 'reader' @'
$realWriter = ${function:Write-TextFile}
$script:blocked = 0
function Write-TextFile([string]$Path, [string]$Text) {
    if ($Path -like '*.holder.txt' -and $script:blocked++ -in 0, 2) { throw 'another process reads it' }
    & $realWriter $Path $Text
}
'@
    Assert-Run 'a run whose holder file is being read' (Invoke-Child "$dir/run.ps1" ($arguments + (Get-FakeCall 'ok'))) 0 @('VERDICT 0')

    # A normal window may only read a file that an administrator window made.
    Set-ItemProperty -LiteralPath $lock -Name IsReadOnly -Value $true
    Assert-Run 'a lock file that may only be read' (Invoke-Child $run ($arguments + (Get-FakeCall 'ok'))) 0 @('running:')
    Write-Ascii "$lock.holder.txt" 'left behind'
    Set-ItemProperty -LiteralPath "$lock.holder.txt" -Name IsReadOnly -Value $true
    Assert-Run 'a holder file that may only be read' (Invoke-Child $run ($arguments + (Get-FakeCall 'ok'))) 3 @('delete it from such a window') @('running:')
    Set-ItemProperty -LiteralPath "$lock.holder.txt" -Name IsReadOnly -Value $false
}

Test-Group 'program that outlives its run' {
    $dir = Copy-WithStandIn 'outlive' "function Invoke-TreeKill { throw 'The process is terminating' }"
    $lock = "$dir/gpu.lock"
    $arguments = @('-FixtureDir', $equal, '-LockPath', $lock, '-OutRoot', "$dir/runs", '-SettleSec', '0')
    $r = Invoke-ChildToFile "$dir/run.ps1" ($arguments + '-TimeoutSec' + '1' + (Get-FakeCall 'sleep'))
    Assert-Run 'a program that cannot be ended' $r 5 @('The process is terminating', 'STILL RUNNING', 'VERDICT 5', 'Restart the PC') @('SCRIPT ERROR')
    $folder = @(Get-ChildItem -LiteralPath "$dir/runs" -Directory)[0].FullName
    Assert-True 'its run folder has the after record and a verdict' ((Test-Path "$folder/after/os.json") -and (Read-Json "$folder/verdict.json").exitCode -eq 5)
    $id = Get-HeldProgram "$lock.holder.txt"
    Assert-True 'the holder file names the program' ($null -ne $id)
    Assert-Run 'a run beside it' (Invoke-Child $run ($arguments + (Get-FakeCall 'ok'))) 4 @('LOCK BUSY', "process $id") @('running:')
    if ($id) { Stop-Process -Id $id -Force }

    $first = Start-Process -FilePath $shell -PassThru -ArgumentList (@('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $run) + $arguments + (Get-FakeCall 'sleep') | ForEach-Object { '"' + $_ + '"' })
    $clock = [System.Diagnostics.Stopwatch]::StartNew()
    while (($null -eq ($next = Get-HeldProgram "$lock.holder.txt") -or $next -eq $id) -and $clock.Elapsed.TotalSeconds -lt 30) { Start-Sleep -Milliseconds 100 }
    Stop-Process -Id $first.Id -Force
    $first.WaitForExit()
    Assert-True 'the program lives on after its wrapper was killed' ($null -ne (Get-Process -Id $next -ErrorAction SilentlyContinue))
    Assert-Run 'a run after the wrapper was killed' (Invoke-Child $run ($arguments + (Get-FakeCall 'ok'))) 4 @('LOCK BUSY', "process $next") @('running:')
    Stop-Process -Id $next -Force
    Start-Sleep -Seconds 1
    # The number of this test process stands for a number that Windows gave to a later process.
    Write-Ascii "$lock.holder.txt" "process 1 since x: old, program $PID started 2001-01-01T00:00:00Z"
    Assert-Run 'a run after that program ended' (Invoke-Child $run ($arguments + (Get-FakeCall 'ok'))) 0 @('running:') @('LOCK BUSY')
}

Test-Group 'misspelled and unnamed options' {
    $healthy = Join-Path $PSScriptRoot 'fixtures/healthy'
    foreach ($case in @(
            @('card-check.ps1', '-UnderLoads', '-FixtureDir', (Join-Path $PSScriptRoot 'fixtures/idle-gen1')), @('card-check.ps1', "$work/typo", $healthy),
            @('read-link.ps1', '-Out', "$work/typo", '-FixtureDir', $healthy), @('link-sleep.ps1', '0', "$work/typo", $healthy),
            @('state-record.ps1', '-Outt', "$work/typo", '-FixtureDir', "$equal/before"), @('verify-binaries.ps1', "$work/typo"))) {
        $name = $case[0]; $rest = @($case | Select-Object -Skip 1)
        Assert-Run "$name $($rest[0])" (Invoke-Child (Join-Path $scripts $name) $rest) 1 @() @('RESULT', 'FIXTURE MODE', 'Nothing was changed')
    }
    Assert-True 'a refused call makes no folder' (-not (Test-Path -LiteralPath "$work/typo"))
}

Test-Group 'link-sleep change and restore' {
    $dir = Copy-WithStandIn 'sleep' @'
$state = Join-Path $PSScriptRoot 'fake-plan.txt'
$standInPlan = '381b4222-f694-41f0-9685-ff5bb260df2e'
function Test-IsAdministrator { -not (Test-Path (Join-Path $PSScriptRoot 'not-admin')) }
function powercfg {
    $global:LASTEXITCODE = 0
    Write-TextFile (Join-Path $PSScriptRoot 'calls.txt') ((Read-TextFile (Join-Path $PSScriptRoot 'calls.txt')) + ($args -join ' ') + "`n")
    $ac = [int](Read-TextFile $state)
    if ($args[0] -eq '/setacvalueindex' -and -not (Test-Path (Join-Path $PSScriptRoot 'stuck'))) { Write-TextFile $state $args[4]; return }
    if ($args[0] -eq '/setactive' -and (Test-Path (Join-Path $PSScriptRoot 'broken'))) { $global:LASTEXITCODE = 1; return 'Access is denied.' }
    if ($args[0] -eq '/qh') {
        "Power Scheme GUID: $standInPlan  (Balanced)"; '    Power Setting GUID: ee12f906-d277-404b-b6da-e5fa1a576df5  (x)'
        '      Possible Setting Index: 002'; ('    Current AC Power Setting Index: 0x{0:x8}' -f $ac); '    Current DC Power Setting Index: 0x00000002'
    }
}
'@
    Write-Ascii "$dir/fake-plan.txt" '1'
    Write-Ascii "$dir/calls.txt" ''
    $script = "$dir/link-sleep.ps1"
    $saved = @('-StateFile', "$dir/saved/first.json")
    $plan = { [System.IO.File]::ReadAllText("$dir/fake-plan.txt") }

    Write-Ascii "$dir/not-admin" ''
    Assert-Run 'without administrator rights' (Invoke-Child $script (@('-Set', '0', '-Apply') + $saved)) 3 @('REFUSED', 'administrator', 'Nothing was changed')
    Assert-True 'the refusal made no change' ((& $plan) -eq '1' -and -not [System.IO.File]::ReadAllText("$dir/calls.txt").Contains('/set') -and -not (Test-Path "$dir/saved"))
    Remove-Item -LiteralPath "$dir/not-admin"

    Assert-Run 'a dry run' (Invoke-Child $script (@('-Set', '0') + $saved)) 0 @('would run: powercfg /setacvalueindex', 'Nothing was changed')
    Assert-True 'the dry run made no change' ((& $plan) -eq '1' -and -not [System.IO.File]::ReadAllText("$dir/calls.txt").Contains('/set'))
    Assert-Run 'restore with nothing saved' (Invoke-Child $script (@('-Restore', '-Apply') + $saved)) 3 @('there is no saved value')
    Assert-Run 'set 0' (Invoke-Child $script (@('-Set', '0', '-Apply') + $saved)) 0 @('CAN CHANGE A SYSTEM SETTING', 'CHANGED: AC of plan 381b4222-f694-41f0-9685-ff5bb260df2e is now 0 (off)')
    Assert-True 'set 0 reached the plan and was applied' ((& $plan) -eq '0' -and [System.IO.File]::ReadAllText("$dir/calls.txt").Contains('/setactive 381b4222'))
    Assert-Run 'set 2 after set 0' (Invoke-Child $script (@('-Set', '2', '-Apply') + $saved)) 0 @('is now 2 (maximum power savings)')
    Assert-True 'the first value is still the saved one' (([System.IO.File]::ReadAllText("$dir/saved/first.json") | ConvertFrom-Json).ac -eq 1)
    Assert-Run 'restore without -Apply' (Invoke-Child $script (@('-Restore') + $saved)) 0 @('would run', 'Nothing was changed')
    Assert-Run 'restore' (Invoke-Child $script (@('-Restore', '-Apply') + $saved)) 0 @('is now 1 (moderate power savings)', 'The first value is back')
    Assert-True 'restore put the first value back and removed the file' ((& $plan) -eq '1' -and -not (Test-Path "$dir/saved/first.json"))

    Write-Ascii "$dir/stuck" ''
    Assert-Run 'a change that does not take' (Invoke-Child $script (@('-Set', '0', '-Apply') + $saved)) 1 @('NOT CONFIRMED', 'AC 1') @('CHANGED')
    Remove-Item -LiteralPath "$dir/stuck"
    Write-Ascii "$dir/broken" ''
    Assert-Run 'a change that fails half-way' (Invoke-Child $script (@('-Set', '2', '-Apply') + $saved)) 1 @('HALF DONE', 'Access is denied', '-Restore -Apply') @('CHANGED')
    Remove-Item -LiteralPath "$dir/broken"
    Assert-Run 'restore after the failure' (Invoke-Child $script (@('-Restore', '-Apply') + $saved)) 0 @('The first value is back')

    # Somebody chooses another value by hand between two tests.
    Assert-Run 'set 0 again' (Invoke-Child $script (@('-Set', '0', '-Apply') + $saved)) 0
    Write-Ascii "$dir/fake-plan.txt" '2'
    Assert-Run 'set 0 after a change by hand' (Invoke-Child $script (@('-Set', '0', '-Apply') + $saved)) 3 @('REFUSED', 'the setting is 2, but this script last asked for 0', ', saved 20') @('CHANGED')
    Assert-True 'the choice by hand stays' ((& $plan) -eq '2')
    Write-Ascii "$dir/saved/first.json" '{"plan": "381b4222-f694-41f0-9685-ff5bb260df2e"}'
    Assert-Run 'restore from a damaged file' (Invoke-Child $script (@('-Restore', '-Apply') + $saved)) 3 @('is damaged') @('CHANGED')
    Write-Ascii "$dir/saved/first.json" '{"plan": "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c", "ac": 0, "dc": 0, "saved": "2026-12-23T18:00:00Z", "lastSet": 2}'
    Assert-Run 'a saved value of another plan' (Invoke-Child $script (@('-Set', '0', '-Apply') + $saved)) 3 @('which is not active')
}

Test-Group 'questions to Windows' {
    $standIn = @'
$env:SystemRoot = Join-Path $PSScriptRoot 'windows'
$standInBoot = [datetime]::SpecifyKind('2026-12-23T18:00:00', 'Utc')
$ids = @{
    card = 'PCI\VEN_1002&DEV_744C&REV_CC\1'; down = 'PCI\VEN_1002&DEV_1479&REV_10\2'; up = 'PCI\VEN_1002&DEV_1478&REV_10\3'
    port = 'PCI\VEN_8086&DEV_AE4D&REV_10\4'; bus = 'ACPI\PNP0A08\0'; old = 'PCI\VEN_1002&DEV_7550&REV_C0\5'
}
$parents = @{ $ids.card = $ids.down; $ids.down = $ids.up; $ids.up = $ids.port; $ids.port = $ids.bus }
function Get-PnpDevice([switch]$PresentOnly) {
    foreach ($k in $ids.Keys) {
        if ($PresentOnly -and $k -eq 'old') { continue }
        [pscustomobject]@{ InstanceId = $ids[$k]; FriendlyName = $k; Class = 'System'; Status = $(if ($k -eq 'old') { 'Unknown' } else { 'OK' }); ConfigManagerErrorCode = [uint32]0 }
    }
}
function Get-PnpDeviceProperty([string]$InstanceId, [string]$KeyName) {
    $value = switch -Wildcard ($KeyName) {
        '*Parent' { $parents[$InstanceId] } '*ProblemCode' { [uint32]0 } '*DriverVersion' { '32.0.1.1' } '*DriverProvider' { 'Advanced Micro Devices, Inc.' }
        '*DriverDate' { $standInBoot } '*Device_Driver' { '{4d36e968-e325-11ce-bfc1-08002be10318}\0001' } '*} 9' { [uint32]4 } '*} 1[02]' { [uint32]16 } '*} 11' { [uint32]4 }
    }
    [pscustomobject]@{ InstanceId = $InstanceId; KeyName = $KeyName; Type = $(if ($null -eq $value) { 'Empty' } else { 'UInt32' }); Data = $value }
}
function Get-CimInstance([string]$ClassName) {
    if ($ClassName -eq 'Win32_OperatingSystem') { return [pscustomobject]@{ Caption = 'stand-in'; BuildNumber = '26200'; LastBootUpTime = $standInBoot.ToLocalTime(); TotalVisibleMemorySize = 32000000; FreePhysicalMemory = 16000000 } }
    [pscustomobject]@{ SMBIOSBIOSVersion = 'F1'; ReleaseDate = $standInBoot }
}
function Get-ItemProperty { [CmdletBinding()] param([Parameter(Position = 0)][string]$Path, [string]$LiteralPath)
    if ($LiteralPath -like '*\0001') { return [pscustomobject]@{ 'HardwareInformation.qwMemorySize' = [long]21458059264; 'HardwareInformation.BiosString' = 'x' } }
    [pscustomobject]@{ UBR = 7462; HwSchMode = 1 }
}
function New-StandInEvent([long]$Record, [string]$Provider, [int]$Id, [datetime]$Time, [string]$Data) {
    [pscustomobject]@{ RecordId = $Record; ProviderName = $Provider; Id = $Id; TimeCreated = $Time; Xml = "<Event xmlns='http://schemas.microsoft.com/win/2004/08/events/event'><EventData>$Data</EventData></Event>" } |
        Add-Member -MemberType ScriptMethod -Name ToXml -Value { $this.Xml } -PassThru
}
function Get-WinEvent { [CmdletBinding()] param([string]$LogName, [int]$MaxEvents, [switch]$Oldest, [string]$FilterXPath)
    if ($MaxEvents) { return New-StandInEvent $(if ($Oldest) { 1 } else { 900 }) 'x' 1 $(if ($Oldest) { $standInBoot.AddDays(-9) } else { $standInBoot.AddHours(1) }) '' }
    [void][System.Xml.XPath.XPathExpression]::Compile($FilterXPath)
    switch ($standInLog) {
        'empty' { Write-Error -Message 'No events were found that match the specified selection criteria.' -ErrorId 'NoMatchingEventsFound' }
        'denied' { Write-Error -Message 'Attempted to perform an unauthorized operation.' -ErrorId 'Unauthorized' }
        'whea' { New-StandInEvent 800 'Microsoft-Windows-WHEA-Logger' 17 $standInBoot.AddMinutes(5) "<Data Name='Bus'>0x0</Data><Data Name='Device'>0x6</Data>" }
        # Only an answer to a question that names it.
        'unclean' { if ($FilterXPath -match "Kernel-Power'\] and \(EventID=41\)") { New-StandInEvent 802 'Microsoft-Windows-Kernel-Power' 41 $standInBoot.AddSeconds(9) "<Data Name='BugcheckCode'>0</Data>" } }
        'reset' { New-StandInEvent 801 'Display' 4101 $standInBoot.AddMinutes(5) '<Data>amdwddmg</Data><Data></Data>' }
    }
}
function Get-Counter { [CmdletBinding()] param([string[]]$Counter)
    Write-Error 'The specified object was not found on the computer.'
    if (Test-Path (Join-Path $PSScriptRoot 'memory-only')) { [pscustomobject]@{ CounterSamples = @([pscustomobject]@{ Path = '\\pc\gpu adapter memory(luid_0x00000000_0x0000c4f5_phys_0)\dedicated usage'; CookedValue = 1e8 }) } }
}
function powercfg { $global:LASTEXITCODE = 0; "no setting here" }
'@
    foreach ($case in @(
            @('empty', 0, 'A5 PASS', 'RESULT PASS'), @('denied', 2, 'A5 UNKNOWN', 'unauthorized operation'),
            @('whea', 1, 'A5 FAIL', 'id 17: Bus=0x0, Device=0x6'), @('reset', 1, 'A5 FAIL', '1 graphics reset(s)'), @('unclean', 1, 'A5 FAIL', '1 unclean stop(s)'))) {
        $dir = Copy-WithStandIn "windows-$($case[0])" ("`$standInLog = '$($case[0])'`n" + $standIn)
        [void][System.IO.Directory]::CreateDirectory("$dir/windows/LiveKernelReports")
        $r = Invoke-Child "$dir/card-check.ps1" @('-Save', "$dir/saved")
        Assert-Run "card-check with the log '$($case[0])'" $r $case[1] @('A1 PASS', 'A2 PASS', 'A3 PASS', 'A4 PASS  20464 MiB', $case[2], $case[3]) @('FIXTURE MODE')
        # A saved report must give the same verdict when it is used as a fixture.
        $again = Invoke-Child (Join-Path $scripts 'card-check.ps1') @('-FixtureDir', "$dir/saved")
        Assert-Run "the saved answers with the log '$($case[0])'" $again $case[1] @('saved from a real run', $case[2])
    }
    Write-Ascii "$work/windows-empty/windows/LiveKernelReports/WATCHDOG/new.dmp" 'x'
    Assert-Run 'card-check with a new dump on disk' (Invoke-Child "$work/windows-empty/card-check.ps1" @()) 1 @('A6 FAIL', 'new.dmp')
    # No GPU counters is what a non-English Windows gives. It must not read as "nobody uses the card".
    $r = Invoke-Child "$work/windows-empty/state-record.ps1" @('-Out', "$work/windows-empty/record")
    Assert-Run 'a state record without GPU counters' $r 2 @('gpu-users.csv  UNKNOWN', 'no GPU engine counters', 'power.json  UNKNOWN')
    Write-Ascii "$work/windows-empty/memory-only" ''
    Assert-Run 'a state record with memory counters only' (Invoke-Child "$work/windows-empty/state-record.ps1" @('-Out', "$work/windows-empty/record")) 2 @('gpu-users.csv  UNKNOWN', 'no GPU engine counters')
}

Test-Group 'a search folder on a drive that is gone' {
    $dir = Copy-WithStandIn 'drive' "function Get-Fact { [pscustomobject]@{ state = 'ok'; error = ''; data = @([pscustomobject]@{ label = 'PATH'; path = 'Q:\bin' }) } }"
    Initialize-ProgramFolder "$dir/pe" (Join-Path $PSScriptRoot 'fixtures/binaries')
    Assert-Run 'verify-binaries' (Invoke-Child "$dir/verify-binaries.ps1" @('-Dir', "$dir/pe/no-dll")) 7 @('MISSING amdhip64_7.dll', 'RESULT DLL MISSING') @('UNREADABLE')
}

Test-Group 'no silent fallback' {
    foreach ($s in 'card-check.ps1', 'read-link.ps1', 'link-sleep.ps1') {
        Assert-Run "$s with an empty fixture folder" (Invoke-Child (Join-Path $scripts $s) @('-FixtureDir', $PSScriptRoot)) 3 @('no sources.json') @('RESULT PASS')
    }
    if (Get-Command Get-PnpDevice -ErrorAction SilentlyContinue) { Write-Host '      skipped: this PC has Get-PnpDevice' }
    else {
        $r = Invoke-Child (Join-Path $scripts 'card-check.ps1') @()
        Assert-Run 'card-check where Get-PnpDevice does not exist' $r 2 @('command unavailable: Get-PnpDevice', 'RESULT NOT PROVEN') @('found 0 devices', 'FIXTURE MODE', 'PASS')
        $r = Invoke-Child (Join-Path $scripts 'state-record.ps1') @('-Out', "$work/no-commands")
        Assert-Run 'state-record where Windows cannot be asked' $r 2 @('RESULT NOT COMPLETE') @('0 RX 7900 XT present', 'FIXTURE MODE')
    }
}

Test-Group 'json text' {
    . (Join-Path $scripts 'Common.ps1')
    $value = [ordered]@{ one = @('a'); none = @(); quote = "say `"hi`" \ and`ttab"; yes = $true; nothing = $null; big = [long]21458059264; part = 0.5
        time = [datetime]::SpecifyKind('2026-12-23T01:02:03', 'Utc'); deep = @{ a = @{ b = @{ c = @{ d = 'end' } } } } }
    $text = ConvertTo-StableJson $value
    $back = $text | ConvertFrom-Json
    Assert-True 'a list of one stays a list' ($text -match '"one": \[\s+"a"\s+\]' -and $text.Contains('"none": []')) $text
    Assert-True 'text, numbers and depth survive' ($back.quote -eq $value.quote -and $back.yes -eq $true -and $null -eq $back.nothing -and $back.big -eq 21458059264 -and $back.part -eq 0.5 -and $back.deep.a.b.c.d -eq 'end') $text
    Assert-True 'times are written as UTC text' $text.Contains('"time": "2026-12-23T01:02:03Z"') $text
}

Test-Group 'files that scripts write' {
    $files = @(Get-ChildItem -LiteralPath $work -Recurse -File | Where-Object { $_.Name -match '\.(json|csv|txt)$' -and $_.FullName -notmatch '[\\/](pe|gap)[\\/]' })
    Assert-True 'there are written files to look at' ($Only -or $files.Count -gt 100) "$($files.Count) files"
    foreach ($f in $files) {
        $b = [System.IO.File]::ReadAllBytes($f.FullName)
        $mark = $b.Length -ge 2 -and (($b[0] -eq 0xEF -and $b[1] -eq 0xBB) -or ($b[0] -eq 0xFF -and $b[1] -eq 0xFE) -or ($b[0] -eq 0xFE -and $b[1] -eq 0xFF))
        Assert-True "no byte-order mark in $($f.FullName)" (-not $mark -and $b -notcontains 0)
        if ($f.Extension -eq '.json') {
            $ok = try { $null -ne ([System.IO.File]::ReadAllText($f.FullName) | ConvertFrom-Json) } catch { $false }
            Assert-True "$($f.FullName) is valid JSON" $ok
        }
    }
}

Test-Group 'rules for the scripts' {
    # Only Write-TextFile writes text. The other names would write a byte-order mark or ANSI on 5.1, change the PC, or
    # fetch something.
    $banned = 'Out-File|Set-Content|Add-Content|Tee-Object|Export-.*|Start-Transcript|Get-Content|Set-ItemProperty|New-ItemProperty|' +
        'New-Item|Remove-ItemProperty|Set-Item|reg|reg\.exe|bcdedit|Invoke-WebRequest|Invoke-RestMethod|Start-BitsTransfer|curl|' +
        'Install-.*|winget|Invoke-Expression|Set-ExecutionPolicy|(Enable|Disable)-PnpDevice|pnputil'
    $all = @(Get-ChildItem -LiteralPath $scripts -Filter '*.ps1')
    Assert-True 'all seven scripts are there' ($all.Count -ge 7)
    foreach ($f in $all) {
        $tokens = $null; $problems = $null
        $tree = [System.Management.Automation.Language.Parser]::ParseFile($f.FullName, [ref]$tokens, [ref]$problems)
        Assert-True "$($f.Name) parses" ($problems.Count -eq 0) "$problems"
        $redirects = @($tree.FindAll({ param($n) $n -is [System.Management.Automation.Language.FileRedirectionAst] }, $true))
        Assert-True "$($f.Name) writes no file with > or >>" ($redirects.Count -eq 0) "$redirects"
        $commands = @($tree.FindAll({ param($n) $n -is [System.Management.Automation.Language.CommandAst] }, $true))
        Assert-True "$($f.Name) has commands to look at" ($commands.Count -gt 0)
        $hits = @($commands | Where-Object { "$($_.GetCommandName())" -match "^($banned)$" })
        Assert-True "$($f.Name) uses no banned command" ($hits.Count -eq 0) ($hits -join "`n")
        $code = [System.IO.File]::ReadAllText($f.FullName)
        Assert-True "$($f.Name) is plain ASCII" ($code -notmatch '[^\x00-\x7F]')
        if ($f.Name -ne 'link-sleep.ps1') {
            $strings = @($tree.FindAll({ param($n) $n -is [System.Management.Automation.Language.StringConstantExpressionAst] -and $n.Value -match '^[/-](set|change|import|delete)' }, $true))
            Assert-True "$($f.Name) has no powercfg change" ($strings.Count -eq 0) ($strings -join "`n")
        }
        if ($f.Name -ne 'Common.ps1') {
            Assert-True "$($f.Name) documents its exit codes" $code.Contains('# Exit codes: 0')
            Assert-True "$($f.Name) refuses unknown and unnamed options" $code.Contains("`n[CmdletBinding(PositionalBinding = `$false)]`n")
        }
    }
}

Pop-Location
if (-not $Keep) { Remove-Item -LiteralPath $work -Recurse -Force }
$total = $script:Passed + $script:Failures.Count
Write-Host "PowerShell $($PSVersionTable.PSVersion): $total checks, $($script:Failures.Count) failed"
if ($script:Failures.Count -or -not $total) { exit 1 }
exit 0
