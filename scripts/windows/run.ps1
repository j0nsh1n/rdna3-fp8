# Runs one measurement program under the PC's measurement lock, with a state record before and after it.
#
#   powershell -ExecutionPolicy Bypass -File scripts\windows\run.ps1 -Program <program.exe> ["-Arguments:<text>"] [options]
#   Example: ... -File scripts\windows\run.ps1 -Name p3 -Program build\win-exe\link_probe.exe "-Arguments:--mode long"
#
# -Program       the program to run.
# -Arguments     all of the program's arguments as one text, passed on unchanged. Write it as in the example, with the
#                colon and with quotes around the whole: PowerShell reads any other word that starts with a dash as an
#                option of this script. The text must not end in a backslash: Windows PowerShell 5.1 would break it.
#                The arguments that arrived are shown before the start.
# -Name          a word for the run folder's name. Default: the program's name.
# -OutRoot       where run folders go. Default: build\win-runs in this repository.
# -TimeoutSec    stop the program after this time. Default 1800. If it cannot be stopped, this script still ends, but
#                a pipe behind it (| Tee-Object, or an agent that reads the output) waits until the program is gone.
# -SettleSec     wait before the second record, because a driver reset is logged a little late. Default 3.
# -LockPath      the lock file. Default: gpu-bench.lock in ProgramData. All GPU scripts on a PC must use the same one.
# -AcceptUnknown go on when a state item cannot be read. The verdict file says so. It never covers the event log, and
#                never whether the card is there and working.
# -FixtureDir    a folder with before\ and after\: the state records come from there. The program still really runs.
#                For tests. Off unless given.
#
# Nothing starts unless exactly one RX 7900 XT is present, with status OK and problem code 0.
#
# Run folder: before\, after\, compare.txt (what changed, and who else used the card), prog.json, stdout.txt,
# stderr.txt, verdict.json. No verdict.json means that the run was not started or was interrupted. This script never
# changes a setting, and it cannot see programs that do not take the lock.
#
# Exit codes: 0 the program ended with 0 and the records allow the result. 1 void: something changed that must stay
#             the same. 2 the state could not be read in full. 3 refused, or the script could not run. 4 another
#             measurement holds the lock, or its program is still running. 5 stop: new fault events, or the log cannot
#             prove that there were none, or the program could not be ended. 6 the program failed or was stopped for
#             time. 5 wins over 1, then 2, then 6. PowerShell itself ends with 1 when an option is misspelled or has
#             a wrong value. There is no run folder then.
[CmdletBinding(PositionalBinding = $false)]
param(
    [string]$Program, [string]$Arguments, [string]$Name, [string]$OutRoot, [int]$TimeoutSec = 1800, [int]$SettleSec = 3,
    [string]$LockPath, [switch]$AcceptUnknown, [string]$FixtureDir
)
trap { Write-Host "SCRIPT ERROR: $_ $($_.ScriptStackTrace)"; exit 3 }
. (Join-Path $PSScriptRoot 'Common.ps1')
if ($FixtureDir) { Say "FIXTURE MODE: the state records come from $FixtureDir, not from this PC" }
$script:ProgramRunning = $false

# An exclusive open: Windows closes it when this script ends for any reason, so a lock cannot be left behind.
# Read access is enough for that, and other users have no more on a file made in an administrator window.
function Open-Lock([string]$Path) {
    try { [System.IO.File]::Open($Path, 'OpenOrCreate', 'Read', 'None') }
    catch {
        $cause = $_.Exception.GetBaseException()
        # Sharing violation and lock violation. 11 is the same answer on Linux, where the tests also run.
        if ($cause.HResult -in 0x80070020, 0x80070021, 11) { return }
        throw "the lock file $Path cannot be used: $($cause.Message)"
    }
}

function Write-Holder([string]$Text) {
    # A second run that reads the file at this moment blocks the write, but only briefly.
    for ($try = 1; $try -le 5; $try++) {
        try { Write-TextFile $holder "$Text`n"; return }
        catch { $why = $_.Exception.GetBaseException().Message; Start-Sleep -Milliseconds 200 }
    }
    throw "$holder cannot be written: $why If an interrupted run in an administrator window left it there, delete it from such a window"
}

# When this script is killed, its program goes on using the card without a lock. The holder file still names it.
function Get-LeftProgram {
    if (-not (Test-Path -LiteralPath $holder)) { return }
    if ((Read-TextFile $holder) -notmatch 'program (\d+) started (\S+)') { return }
    $id = $Matches[1]; $noted = $Matches[2]
    $process = Get-Process -Id $id -ErrorAction SilentlyContinue
    if (-not $process) { return }
    # Windows gives old process numbers to new processes. A start time that cannot be read counts as the same process.
    $started = try { Format-UtcTime $process.StartTime } catch { $noted }
    if ([math]::Abs((New-TimeSpan $noted $started).TotalSeconds) -le 5) { "$id ($($process.ProcessName))" }
}

function Write-StateRecord([string]$Folder, [string]$When) {
    $options = @{ Out = Join-Path $Folder $When }
    if ($FixtureDir) { $options.FixtureDir = Join-Path $FixtureDir $When }
    & (Join-Path $PSScriptRoot 'state-record.ps1') @options
    if ($LASTEXITCODE -notin 0, 2) { throw "the state record '$When' failed" }
}

function Compare-StateRecord([string]$Folder, [string]$After) {
    $options = @{ Compare = Join-Path $Folder 'before'; To = Join-Path $Folder $After; AcceptUnknown = $AcceptUnknown }
    $lines = @(& (Join-Path $PSScriptRoot 'state-record.ps1') @options 6>&1 | ForEach-Object { "$_" })
    $code = $LASTEXITCODE
    foreach ($l in $lines) { Say $l }
    Write-TextFile (Join-Path $Folder 'compare.txt') (($lines -join "`n") + "`n")
    [pscustomobject]@{ code = $code; flags = @($lines -like 'FLAG *').Count }
}

function Get-CardProblem([string]$Folder) {
    $cards = @((Read-TextFile (Join-Path $Folder 'before/gpu.json') | ConvertFrom-Json).cards)
    if ("$($cards[0])" -like 'unknown: *') { return "whether the RX 7900 XT is present is $($cards[0])" }
    if ($cards.Count -ne 1) { return "$($cards.Count) RX 7900 XT (1002:744C) present, want exactly 1" }
    if ($cards[0].status -ne 'OK' -or "$($cards[0].problemCode)" -ne '0') {
        "the RX 7900 XT has status '$($cards[0].status)' and problem code '$($cards[0].problemCode)', want OK and 0"
    }
}

# The static import list cannot say which copy of the HIP runtime Windows picks; the running program can.
function Get-LoadedRuntime($Process) {
    try {
        $Process.Refresh()
        @($Process.Modules | Where-Object { $_.ModuleName -match '^(amdhip64|amd_comgr|hipblas|rocblas)' } | ForEach-Object {
            $_.FileName
        })
    } catch { Write-Verbose "modules not readable: $_" }
}

# The program's bytes go to the files unchanged. Reading both pipes at once keeps a full pipe from blocking it.
function Invoke-Program([string]$Path, [string]$Folder, [string]$HolderText) {
    $info = New-Object System.Diagnostics.ProcessStartInfo $Path, $Arguments
    $info.UseShellExecute = $false
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    $info.WorkingDirectory = (Get-Location -PSProvider FileSystem).ProviderPath
    $files = @('stdout.txt', 'stderr.txt' | ForEach-Object { [System.IO.File]::Create((Join-Path $Folder $_)) })
    try {
        $clock = [System.Diagnostics.Stopwatch]::StartNew()
        $started = Format-UtcTime (Get-Date)
        $process = [System.Diagnostics.Process]::Start($info)
        $script:ProgramRunning = $true
        Write-Holder "$HolderText, program $($process.Id) started $started"
        $copies = @($process.StandardOutput.BaseStream.CopyToAsync($files[0]), $process.StandardError.BaseStream.CopyToAsync($files[1]))
        $runtime = @()
        # The HIP runtime loads at program start, so this search normally ends after its first look.
        while (-not $process.WaitForExit(100) -and -not $runtime.Count -and $clock.Elapsed.TotalSeconds -lt 5) {
            $runtime = @(Get-LoadedRuntime $process)
        }
        $left = [math]::Max(0, $TimeoutSec * 1000 - $clock.ElapsedMilliseconds)
        $timedOut = -not $process.WaitForExit([int]$left)
        if ($timedOut) {
            # Windows can refuse this while the process is already ending. A program stuck in the driver may never end.
            try { Invoke-TreeKill $process } catch { Say "   ending the program: $($_.Exception.GetBaseException().Message)" }
        }
        $script:ProgramRunning = -not $process.WaitForExit(10000)
        if (-not $script:ProgramRunning) { [void][System.Threading.Tasks.Task]::WaitAll($copies, 10000) }
        [pscustomobject]@{
            exitCode = $(if (-not $script:ProgramRunning) { $process.ExitCode })
            timedOut = $timedOut
            seconds = [math]::Round($clock.Elapsed.TotalSeconds, 2)
            runtime = $runtime
        }
    } finally { foreach ($f in $files) { $f.Flush($true); $f.Dispose() } }
}

function Format-ExitCode([int]$Code) {
    $known = @{
        '0xC0000135' = 'a DLL it needs was not found'
        '0xC0000005' = 'it crashed on a bad memory access'
        '0xC0000139' = 'a DLL is the wrong version'
    }
    if ($Code -ge 0) { return "$Code" }
    $hex = '0x{0:X8}' -f $Code
    "$Code ($hex$(if ($known[$hex]) { ', ' + $known[$hex] }))"
}

if (-not $Program) { throw 'give -Program <program.exe>' }
$path = Resolve-FullPath $Program
if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "the program does not exist: $path" }
if (-not $LockPath) {
    if (-not $env:ProgramData) { throw 'ProgramData is not set, so give -LockPath' }
    $LockPath = Join-Path $env:ProgramData 'gpu-bench.lock'
}
$LockPath = Resolve-FullPath $LockPath
$holder = "$LockPath.holder.txt"
if (-not $OutRoot) { $OutRoot = Join-Path $PSScriptRoot '..\..\build\win-runs' }
if (-not $Name) { $Name = [System.IO.Path]::GetFileNameWithoutExtension($path) }

$ownsHolder = $false
$lock = Open-Lock $LockPath
if (-not $lock) {
    # The other run may be writing the file at this moment. The answer is "busy" all the same.
    $who = try { (Read-TextFile $holder).Trim() } catch { 'Its name cannot be read now.' }
    Say "LOCK BUSY: another measurement is running. $who"
    exit 4
}
try {
    $leftProgram = Get-LeftProgram
    if ($leftProgram) {
        Say "LOCK BUSY: an earlier run ended, but its program still runs: process $leftProgram. End it, or restart the PC."
        exit 4
    }
    $holderText = "process $PID since $(Format-UtcTime (Get-Date)): $Name"
    Write-Holder $holderText
    $ownsHolder = $true
    $stamp = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssfffZ')
    $folder = Initialize-Folder (Join-Path $OutRoot "$stamp-$($Name -replace '[^A-Za-z0-9._-]', '_')")
    Say "run: folder $folder"
    Write-StateRecord $folder 'before'
    # A record compared with itself: it differs in nothing, so any other answer means that a state item is unreadable.
    $comparison = Compare-StateRecord $folder 'before'
    $problem = Get-CardProblem $folder
    if ($problem) {
        Say "REFUSED: $problem. card-check.ps1 says what to do about it."
        exit 3
    }
    if ($comparison.code -ne 0) {
        Say 'NOT STARTED: the state of this PC cannot be read well enough to accept a result. The lines above name what is missing.'
        if ($comparison.code -eq 2) { Say 'To run anyway and have the gap written into the verdict, add -AcceptUnknown.' }
        exit $comparison.code
    }

    $environment = [ordered]@{}
    foreach ($v in Get-ChildItem Env: | Where-Object { $_.Name -match '^(HIP|GPU|AMD|PAL|ROC|HSA|RIG|DEBUG_CLR)' } | Sort-Object Name) {
        $environment[$v.Name] = $v.Value
    }
    $record = [ordered]@{
        program = $path
        sha256 = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
        arguments = $Arguments
        environment = $environment; started = Format-UtcTime (Get-Date); fixture = [bool]$FixtureDir
    }
    Write-TextFile (Join-Path $folder 'prog.json') ((ConvertTo-StableJson $record) + "`n")
    Say "running: $path"
    Say "   arguments: $(if ($Arguments) { $Arguments } else { 'none' })"
    $result = Invoke-Program $path $folder $holderText
    $record.ended = Format-UtcTime (Get-Date)
    $record.seconds = $result.seconds; $record.exitCode = $result.exitCode; $record.timedOut = $result.timedOut
    $record.loadedRuntime = @($result.runtime | ForEach-Object {
        [ordered]@{
            path = $_
            version = (Get-Item -LiteralPath $_).VersionInfo.FileVersion
            sha256 = (Get-FileHash -LiteralPath $_ -Algorithm SHA256).Hash.ToLowerInvariant()
        }
    })
    Write-TextFile (Join-Path $folder 'prog.json') ((ConvertTo-StableJson $record) + "`n")
    foreach ($f in 'stdout.txt', 'stderr.txt') {
        $text = (Read-TextFile (Join-Path $folder $f)).TrimEnd()
        if ($text) { Say "--- $f"; Say $text }
    }
    Say '---'
    if ($result.timedOut) {
        Say "STOPPED: the program ran longer than $TimeoutSec s. If a window about a missing DLL was open, that was the cause."
    } else { Say "program exit code $(Format-ExitCode $result.exitCode), after $($result.seconds) s" }
    if ($script:ProgramRunning) { Say 'STILL RUNNING: the program could not be ended and may still use the card.' }

    Start-Sleep -Seconds $SettleSec
    Write-StateRecord $folder 'after'
    $comparison = Compare-StateRecord $folder 'after'
    $code = $comparison.code
    $reason = switch ($code) {
        0 { 'the records allow this result' }
        1 { 'void: something changed that must stay the same' }
        2 { 'the state could not be read in full' }
        5 { 'stop: new fault events, or the log cannot prove that there were none' }
        default { 'the comparison failed' }
    }
    if ($script:ProgramRunning) {
        $code = 5
        $reason = 'stop: the program could not be ended. Restart the PC before you measure again'
    } elseif ($code -eq 0 -and ($result.timedOut -or $result.exitCode -ne 0)) {
        $code = 6
        $reason = 'the program failed or was stopped for time'
    }
    Write-TextFile (Join-Path $folder 'verdict.json') ((ConvertTo-StableJson ([ordered]@{
        exitCode = $code
        reason = $reason
        flags = $comparison.flags
        unknownItemsAccepted = [bool]$AcceptUnknown
        fixture = [bool]$FixtureDir
    })) + "`n")
    if ($comparison.flags) { Say "FLAGS $($comparison.flags): read the FLAG lines in compare.txt before you use the numbers" }
    Say "VERDICT $code, $reason. Files: $folder"
    exit $code
} finally {
    # While the program lives, its holder file stays and blocks the next run.
    if ($ownsHolder -and -not $script:ProgramRunning) { [System.IO.File]::Delete($holder) }
    $lock.Dispose()
}
