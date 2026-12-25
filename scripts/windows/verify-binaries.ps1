# Checks copied program files against a SHA256SUMS list, and says which DLL files each program would load. It reads
# the files only: nothing is run, moved or deleted.
#
#   powershell -ExecutionPolicy Bypass -File scripts\windows\verify-binaries.ps1 -Dir <folder> [-Sums <list>]
#
# -Dir          the folder with the copied .exe files. Subfolders are checked too.
# -Sums         the list, in the format of sha256sum. Default: SHA256SUMS in that folder.
# -FixtureDir   takes the Windows folders to search from saved answers instead of this PC. For tests. Off unless given.
#
# The DLL answer follows Windows' search order: the program's folder, System32, the Windows folder, the current folder,
# PATH. It covers DLLs named in a file's import list, not those a program asks for while it runs. run.ps1 records what
# a running program really loaded.
#
# Exit codes: 0 every listed file matches, no unlisted .exe, and every DLL was found. 1 a file or the list is wrong: do
#             not run the programs. 2 a file could not be read as a Windows program. 3 the script itself could not
#             run. 7 the files are right, but this PC lacks a DLL that a program needs. A PC often has only one of the
#             two HIP versions, so with programs for both, expect 7 and read which ones are named.
[CmdletBinding(PositionalBinding = $false)]
param([string]$Dir, [string]$Sums, [string]$FixtureDir)
trap { Write-Host "SCRIPT ERROR: $_ $($_.ScriptStackTrace)"; exit 3 }
. (Join-Path $PSScriptRoot 'Common.ps1')
if ($FixtureDir) { Import-Fixture $FixtureDir }

# The names in a PE file's import table: the DLLs that Windows must find before the program can start.
function Get-ImportName([string]$Path) {
    $b = [System.IO.File]::ReadAllBytes($Path)
    if ($b.Length -lt 64 -or $b[0] -ne 0x4D -or $b[1] -ne 0x5A) { throw 'not a Windows program (no MZ header)' }
    $pe = [BitConverter]::ToInt32($b, 60)
    if ([BitConverter]::ToUInt32($b, $pe) -ne 0x4550) { throw 'not a Windows program (no PE header)' }
    $sections = [BitConverter]::ToUInt16($b, $pe + 6)
    $optional = $pe + 24
    if ([BitConverter]::ToUInt16($b, $optional) -ne 0x20B) { throw 'not a 64-bit Windows program' }
    $table = $optional + [BitConverter]::ToUInt16($b, $pe + 20)
    $toOffset = {
        param([long]$Address)
        for ($i = 0; $i -lt $sections; $i++) {
            $s = $table + 40 * $i
            $start = [BitConverter]::ToUInt32($b, $s + 12)
            if ($Address -ge $start -and $Address -lt $start + [BitConverter]::ToUInt32($b, $s + 16)) {
                return $Address - $start + [BitConverter]::ToUInt32($b, $s + 20)
            }
        }
        throw "damaged import table (address $Address is in no section)"
    }
    $imports = [BitConverter]::ToUInt32($b, $optional + 120)
    if ($imports -eq 0) { return }
    for ($at = & $toOffset $imports; ; $at += 20) {
        $name = [BitConverter]::ToUInt32($b, $at + 12)
        if ($name -eq 0) { return }
        $from = & $toOffset $name
        $to = [Array]::IndexOf($b, [byte]0, [int]$from)
        [System.Text.Encoding]::ASCII.GetString($b, $from, $to - $from)
    }
}

function Get-SearchFolder {
    $fact = Get-Fact 'dll-search' {
        [pscustomobject]@{ label = 'System32'; path = Join-Path $env:SystemRoot 'System32' }
        [pscustomobject]@{ label = 'the Windows folder'; path = $env:SystemRoot }
        [pscustomobject]@{ label = 'the current folder'; path = (Get-Location -PSProvider FileSystem).ProviderPath }
        foreach ($p in $env:PATH -split [System.IO.Path]::PathSeparator) {
            if ($p) { [pscustomobject]@{ label = 'PATH'; path = $p } }
        }
    }
    $problem = Get-FactProblem $fact
    if ($problem) { throw "the DLL search folders $problem" }
    foreach ($f in $fact.data) {
        $path = if ($script:Fixture) { Join-Path (Resolve-FullPath $FixtureDir) $f.path } else { $f.path }
        # PATH often names folders that are gone. Join-Path stops the script on a drive that does not exist.
        if ([System.IO.Directory]::Exists($path)) { [pscustomobject]@{ label = $f.label; path = $path } }
    }
}

# Follows imports into DLLs that were copied beside the program, because their own needs stop the program just the same.
function Show-Runtime([System.IO.FileInfo]$Program, [string]$Short, $Search) {
    $queue = New-Object System.Collections.Queue
    $queue.Enqueue($Program.FullName)
    $seen = @{}; $missing = 0; $windowsOwn = 0
    Say "   $Short would load:"
    while ($queue.Count) {
        $file = $queue.Dequeue()
        foreach ($name in Get-ImportName $file) {
            if ($seen.ContainsKey($name.ToLowerInvariant())) { continue }
            $seen[$name.ToLowerInvariant()] = $true
            # These names stand for sets of functions inside Windows. No file has to exist for them.
            if ($name -match '^(api|ext)-ms-') { $windowsOwn++; continue }
            $needs = if ($file -ne $Program.FullName) { " (needed by $(Split-Path -Leaf $file))" }
            $beside = Join-Path $Program.DirectoryName $name
            $hit = if (Test-Path -LiteralPath $beside) {
                [pscustomobject]@{ label = 'the program''s folder'; path = $Program.DirectoryName }
            }
                else {
                    $Search | Where-Object {
                        Test-Path -LiteralPath (Join-Path $_.path $name)
                    } | Select-Object -First 1
                }
            if (-not $hit) { Say "      MISSING $name$needs"; $missing++; continue }
            $found = Join-Path $hit.path $name
            if ($found -eq $beside) { $queue.Enqueue($found) }
            if ($hit.label -eq 'System32' -and $name -notmatch '^(amdhip64|amd_comgr|hipblas|rocblas|msvcp|vcruntime)') {
                $windowsOwn++
                continue
            }
            $version = (Get-Item -LiteralPath $found).VersionInfo.FileVersion
            Say "      $name from $($hit.label)$(if ($version) { ", version $version" })$needs"
            if ($name -match '^amdhip64' -and $hit.label -ne 'the program''s folder') {
                Say '      NOTE this is not a copy beside the program: it is whatever the driver or another install left there'
            }
        }
    }
    Say "      and $windowsOwn of Windows' own"
    $missing
}

if (-not $Dir) { throw 'give -Dir <folder with the .exe files>' }
$Dir = Resolve-FullPath $Dir
if (-not (Test-Path -LiteralPath $Dir -PathType Container)) { throw "the folder does not exist: $Dir" }
if (-not $Sums) { $Sums = Join-Path $Dir 'SHA256SUMS' }
if (-not (Test-Path -LiteralPath $Sums)) { throw "the list does not exist: $Sums" }

Say "verify-binaries: $Dir against $Sums. Nothing is run."
$bad = 0; $unreadable = 0; $incomplete = @()
$listed = @{}
foreach ($line in (Read-TextFile $Sums) -split '\r?\n') {
    if (-not $line.Trim()) { continue }
    if ($line -notmatch '^([0-9A-Fa-f]{64}) [ *](.+)$') { Say "BAD LINE  $line"; $bad++; continue }
    $want = $Matches[1]; $name = $Matches[2]
    $file = Join-Path $Dir $name
    $listed[[System.IO.Path]::GetFullPath($file)] = $true
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
        Say "MISSING   $name is in the list but not in the folder"
        $bad++
        continue
    }
    $have = (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash
    if ($have -eq $want) {
        Say "ok        $name"
    } else {
        Say "WRONG     $name has $($have.ToLowerInvariant()), the list says $($want.ToLowerInvariant()). Copy it again; do not run it"
        $bad++
    }
}
if (-not $listed.Count) { Say 'NOTHING   the list names no file'; $bad++ }

$programs = @(Get-ChildItem -LiteralPath $Dir -Filter '*.exe' -File -Recurse | Sort-Object FullName)
if (-not $programs.Count) { Say 'NOTHING   the folder has no .exe file'; $bad++ }
$search = @(Get-SearchFolder)
foreach ($p in $programs) {
    $short = $p.FullName.Substring($Dir.TrimEnd('\', '/').Length + 1)
    if (-not $listed.ContainsKey($p.FullName)) { Say "UNLISTED  $short is in the folder but not in the list"; $bad++ }
    try {
        if (Show-Runtime $p $short $search) { $incomplete += $short }
    } catch {
        Say "UNREADABLE ${short}: $_"
        $unreadable++
    }
}
if ($bad) { Say "RESULT FAIL: $bad problem(s) with the files or the list. Do not run these programs"; exit 1 }
if ($unreadable) { Say "RESULT NOT PROVEN: $unreadable file(s) could not be read as Windows programs"; exit 2 }
if ($incomplete.Count) {
    Say "RESULT DLL MISSING: the files are right, but this PC lacks a DLL for $($incomplete -join ', '). Those would not start"
    exit 7
}
Say 'RESULT PASS: the files are the ones that were built. Whether they start can only be seen by starting them'
exit 0
