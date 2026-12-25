# Acceptance checks A1 to A6 for the RX 7900 XT, as one read-only run. Installs nothing, changes nothing.
#
#   powershell -ExecutionPolicy Bypass -File scripts\windows\card-check.ps1 [-UnderLoad] [-Save <folder>]
#
# Use an administrator window: Windows may refuse to list some crash-dump folders without one.
# -UnderLoad    run this while the card is busy: the link speed must then be gen4. Without it a low speed is only noted.
# -Save         also writes this report and the raw answers into the folder.
# -FixtureDir   judges saved answers instead of this PC. For tests. Off unless given.
#
# Exit codes: 0 every check passed. 1 at least one check failed. 2 nothing failed, but something could not be read.
#             3 the script itself could not run.
[CmdletBinding(PositionalBinding = $false)]
param([switch]$UnderLoad, [string]$Save, [string]$FixtureDir)
trap { Write-Host "SCRIPT ERROR: $_ $($_.ScriptStackTrace)"; exit 3 }
. (Join-Path $PSScriptRoot 'Common.ps1')
if ($FixtureDir) { Import-Fixture $FixtureDir }

$script:Results = @{}
function Write-Result([string]$Check, [string]$Result, [string]$Text) {
    $script:Results[$Check] = $Result
    Say "$Check $Result  $Text"
}

$ProblemAdvice = @{
    10 = 'the driver could not start the card: clean driver install'
    12 = 'not enough free resources: turn on Above 4G Decoding in the BIOS'
    22 = 'the card is disabled: enable it in Device Manager'
    28 = 'no driver: install driver'
    31 = 'the driver did not load: clean driver install'
    43 = 'the card reported a fault: clean driver install, then reseat the card and its power cables, then suspect the card'
    45 = 'not connected'
}

function Test-Card($Devices) {
    $cards = @($Devices | Where-Object { $_.present -and $_.id -match $CardId })
    if ($cards.Count -ne 1) {
        Write-Result 'A1' 'FAIL' "found $($cards.Count) devices with 1002:744C, want 1"
        $remembered = @($Devices | Where-Object { -not $_.present -and $_.id -match '^PCI\\VEN_1002' }).Count
        Say "   $remembered AMD PCI entries are remembered but not present"
        $port = @($Devices | Where-Object { $_.present -and $_.id -match $X16PortId }).Count
        if ($port) { Say '   8086:AE4D (the x16 slot) is present: the board sees something in the slot' }
        else {
            Say '   8086:AE4D (the x16 slot) is not present: the board sees nothing in the slot, so no driver can help'
        }
        return
    }
    $card = Get-DeviceRecord $cards[0].id
    $code = Get-ProblemCode $card $cards[0]
    if ($code) {
        $advice = $ProblemAdvice[[int]$code]
        if (-not $advice) { $advice = 'look the code up under "Error codes in Device Manager"' }
        Write-Result 'A1' 'FAIL' "one 1002:744C, status $($cards[0].status), problem code $code. Next step: $advice"
    } elseif ($null -eq $code) {
        Write-Result 'A1' 'UNKNOWN' "one 1002:744C, status $($cards[0].status), but its problem code could not be read. $($card.problemText)"
    } elseif ($cards[0].status -ne 'OK') {
        Write-Result 'A1' 'FAIL' "one 1002:744C, problem code 0, but its status is '$($cards[0].status)', want OK"
    } else {
        Write-Result 'A1' 'PASS' 'one 1002:744C, status OK, problem code 0'
    }
    $card
}

function Test-Driver($Card) {
    if ($Card.problemText) { Write-Result 'A2' 'UNKNOWN' "the driver $($Card.problemText)"; return }
    $text = "version $($Card.DriverVersion), date $($Card.DriverDate), from $($Card.DriverProvider)"
    if ($Card.ProblemCode -eq 28) { Write-Result 'A2' 'FAIL' 'no driver is installed' }
    elseif (-not $Card.DriverVersion -or -not $Card.DriverProvider) {
        Write-Result 'A2' 'UNKNOWN' "Windows gives no driver version or maker: $text"
    } elseif ($Card.DriverProvider -notmatch '^(Advanced Micro Devices|AMD)') {
        Write-Result 'A2' 'FAIL' "not AMD's driver: $text"
    } else { Write-Result 'A2' 'PASS' $text }
}

# The Radeon has its own PCIe switch. The link of 744C is inside the card and can say x16 while the slot runs at x8,
# so the verdict comes from the switch's upper side (1478). The port above it is the other end of the same link: a wrong
# value there fails too, but Windows gives no link values for some ports, and that alone does not hold up a pass.
function Test-Link($Card, [bool]$Busy) {
    $chain = @(Get-LinkChain $Card.id)
    foreach ($d in $chain) {
        $where = if ($d.id -match 'VEN_1002&DEV_(744C|1479)') { 'inside the card' } else { 'the slot link' }
        $now = Format-Link $d.CurSpeed $d.CurWidth
        $most = Format-Link $d.MaxSpeed $d.MaxWidth
        Say "   link $(Get-ShortId $d.id)  now $now  most $most  ($where) $($d.problemText)".TrimEnd()
    }
    $at = -1
    for ($i = 0; $i -lt $chain.Count; $i++) { if ($chain[$i].id -match $SwitchId) { $at = $i } }
    if ($at -lt 0) {
        Write-Result 'A3' 'UNKNOWN' 'the card''s switch port 1002:1478 was not found above the card'
        return
    }
    $ends = @($chain[$at])
    if ($at + 1 -lt $chain.Count) { $ends += $chain[$at + 1] }

    $wrong = @(); $notes = @()
    foreach ($d in $ends) {
        $name = Get-ShortId $d.id
        if ($null -ne $d.CurWidth -and $d.CurWidth -ne 16) { $wrong += "$name width $($d.CurWidth), want 16" }
        if ($null -eq $d.CurSpeed -or $d.CurSpeed -ge 4) { continue }
        if ($Busy) {
            $wrong += "$name speed gen$($d.CurSpeed), want gen4 under load"
        } else {
            $notes += "$name speed gen$($d.CurSpeed): idle speed is not a fault; run again with -UnderLoad while the card is busy"
        }
    }
    if ($Busy -and $wrong -match 'speed') {
        $notes += 'if a run without load shows the same speed, Windows may keep an old value. Compare it with lspci on Linux first'
    }
    $port = $ends | Select-Object -Skip 1
    if ($port -and $port.id -notmatch $X16PortId) {
        $notes += "the port above the card is $(Get-ShortId $port.id), not 8086:AE4D: the card is not in the x16 slot"
    }
    if (-not $port -or $null -eq $port.CurWidth -or $null -eq $port.CurSpeed) {
        $notes += 'the port above 1002:1478 gives no full link reading. Both ends of one link have the same width, so 1478 decides'
    }
    $unread = @('width', 'speed' | Where-Object { $null -eq $ends[0]."Cur$_" })
    $seen = @($ends | Where-Object { $null -ne $_.CurWidth } | ForEach-Object {
        "$(Get-ShortId $_.id) width $($_.CurWidth)"
    })
    if ($wrong.Count) { Write-Result 'A3' 'FAIL' ($wrong -join '; ') }
    elseif ($unread.Count) {
        Write-Result 'A3' 'UNKNOWN' "1002:1478 gives no $($unread -join ' and no '). Read: $(if ($seen) { $seen -join ', ' } else { 'n/a' })"
        Say '   another way to read it: start Linux from a USB stick and run: sudo lspci -vv (LnkSta of 1002:1478)'
    } else { Write-Result 'A3' 'PASS' ($seen -join ', ') }
    foreach ($n in $notes) { Say "   NOTE $n" }
}

# Win32_VideoController.AdapterRAM stops at 4 GB, so the size comes from the driver's own registry key.
function Test-Memory($Card) {
    if (-not $Card.DriverKey) { Write-Result 'A4' 'UNKNOWN' 'no driver key, so no memory size'; return }
    $key = "HKLM:\SYSTEM\CurrentControlSet\Control\Class\$($Card.DriverKey)"
    $fact = Get-Fact 'display-key' {
        $p = Get-ItemProperty -LiteralPath $key
        [pscustomobject]@{
            memoryBytes = $p.'HardwareInformation.qwMemorySize'
            vbios = "$($p.'HardwareInformation.BiosString')"
        }
    }
    $problem = Get-FactProblem $fact
    $bytes = if ($fact.data.Count) { $fact.data[0].memoryBytes }
    if ($problem) { Write-Result 'A4' 'UNKNOWN' "the memory size $problem"; return }
    if ($bytes -isnot [ValueType]) {
        Write-Result 'A4' 'UNKNOWN' 'the driver gives no memory size; look in Task Manager, Performance, GPU'
        return
    }
    $mib = [math]::Floor($bytes / 1MB)
    if ($mib -ge 20400 -and $mib -le 20480) {
        Write-Result 'A4' 'PASS' "$mib MiB"
    } else {
        Write-Result 'A4' 'FAIL' "$mib MiB, want 20400 to 20480"
    }
}

# Some Windows 11 builds are reported to write no boot type after Fast Startup, so anything but 0x1 and 0x2 proves little.
function Write-BootNote {
    $type = Get-BootTypeFact
    $resumed = "$($type.data | Select-Object -First 1)" -match '(^|=)(0x)?0*[12]$'
    Say $(if ($resumed) { '   NOTE the last start reloaded an old Windows session, so these may be older than the last shut-down.' } else {
        '   NOTE this counts from the last Restart. With Fast Startup, "Shut down" does not begin a new count.'
    })
    Say '   Use Restart, not Shut down, then run this again. What is still there then is new.'
}

function Test-FaultLog([string]$Boot) {
    if (-not $Boot) { Write-Result 'A5' 'UNKNOWN' 'the boot time could not be read'; return }
    $log = Get-SystemLogFact
    $faults = Get-FaultFact $Boot
    $problem = @((Get-FactProblem $log), (Get-FactProblem $faults)) | Where-Object { $_ } | Select-Object -First 1
    if ($problem) { Write-Result 'A5' 'UNKNOWN' "the System log $problem"; return }
    if (-not $log.data.Count) {
        Write-Result 'A5' 'UNKNOWN' 'the System log is empty, which never happens on a working PC'
        return
    }

    $byKind = @{ hardware = @(); reset = @(); 'blue-screen' = @(); 'unclean-stop' = @(); driver = @(); intel = @() }
    foreach ($e in $faults.data) { $byKind[(Get-FaultKind $e)] += $e }
    $counted = @($byKind['hardware'] + $byKind['reset'] + $byKind['blue-screen'] + $byKind['unclean-stop'])
    if ($counted.Count) {
        Write-Result 'A5' 'FAIL' ("$($byKind['hardware'].Count) hardware error event(s), $($byKind['reset'].Count) graphics reset(s), " +
            "$($byKind['blue-screen'].Count) blue screen(s), $($byKind['unclean-stop'].Count) unclean stop(s) since boot, want 0")
    } elseif ((Format-UtcTime $log.data[0].oldestTime) -gt $Boot) {
        Write-Result 'A5' 'UNKNOWN' "the System log starts after the boot: it was cleared or has wrapped, so events may be gone"
    } else { Write-Result 'A5' 'PASS' "no hardware error, graphics reset, blue screen or unclean stop since boot ($Boot)" }
    foreach ($e in $counted) { Say "   $(Format-Event $e)" }
    if ($byKind['unclean-stop'].Count) { Say '   NOTE unclean stop: before this start the PC froze, lost power or was switched off by force' }
    if ($counted.Count) { Write-BootNote }
    foreach ($e in $byKind['intel']) { Say "   NOTE Intel graphics reset, not counted: $(Format-Event $e)" }
    foreach ($e in $byKind['driver']) { Say "   NOTE written by the AMD driver, not counted: $(Format-Event $e)" }
}

function Test-Dump([string]$Boot) {
    if (-not $Boot) { Write-Result 'A6' 'UNKNOWN' 'the boot time could not be read'; return }
    $fact = Get-Fact 'dumps' {
        foreach ($folder in "$env:SystemRoot\LiveKernelReports", "$env:SystemRoot\Minidump") {
            if (Test-Path -LiteralPath $folder) {
                Get-ChildItem -LiteralPath $folder -Recurse -Filter '*.dmp' | ForEach-Object {
                    [pscustomobject]@{ path = $_.FullName; time = Format-UtcTime $_.LastWriteTime }
                }
            }
        }
        $full = "$env:SystemRoot\MEMORY.DMP"
        if (Test-Path -LiteralPath $full) {
            [pscustomobject]@{ path = $full; time = Format-UtcTime (Get-Item -LiteralPath $full).LastWriteTime }
        }
    }
    $problem = Get-FactProblem $fact
    if ($problem) {
        Write-Result 'A6' 'UNKNOWN' "a crash-dump folder $problem Run this again in an administrator window."
        return
    }
    $new = @($fact.data | Where-Object { (Format-UtcTime $_.time) -gt $Boot })
    if ($new.Count) {
        Write-Result 'A6' 'FAIL' "$($new.Count) crash dump(s) newer than the boot, want 0"
    } else {
        Write-Result 'A6' 'PASS' 'no crash dump newer than the boot'
    }
    foreach ($d in $new) { Say "   $($d.path)  $(Format-UtcTime $d.time)" }
    if ($new.Count) { Write-BootNote }
}

Say 'card-check: is the RX 7900 XT (1002:744C) ready to be measured? This only reads.'
$system = Get-SystemFact
$bios = Get-BiosFact
$boot = if ($system.data.Count) { Format-UtcTime $system.data[0].boot }
if ($boot) {
    Say "   $($system.data[0].caption) $($system.data[0].build), started $boot"
} else {
    Say "   the Windows version $(Get-FactProblem $system)"
}
if ($bios.data.Count) {
    Say "   BIOS $($bios.data[0].version)"
} else {
    Say "   the BIOS version $(Get-FactProblem $bios)"
}

$devices = Get-DeviceFact
$card = $null
if ($devices.state -ne 'ok') {
    Write-Result 'A1' 'UNKNOWN' "$(Get-FactProblem $devices). This does not mean that the card is absent."
} elseif (-not $devices.data.Count) {
    Write-Result 'A1' 'UNKNOWN' 'Windows listed no device at all, so the list cannot be right'
} else { $card = Test-Card $devices.data }
if ($card) { Test-Driver $card; Test-Link $card $UnderLoad; Test-Memory $card }
else { foreach ($check in 'A2', 'A3', 'A4') { Write-Result $check 'NOT RUN' 'needs exactly one card' } }
Test-FaultLog $boot
Test-Dump $boot

$values = @($script:Results.Values)
if ($values -contains 'FAIL') { $code = 1; Say 'RESULT FAIL: do not measure with this card yet' }
elseif (@($values | Where-Object { $_ -ne 'PASS' }).Count) {
    $code = 2
    Say 'RESULT NOT PROVEN: something could not be read, and that is not a pass'
} else {
    $code = 0
    Say 'RESULT PASS: A1 to A6. Idle heat, a 15 minute load and repeats after restarts still have to be checked by hand'
}
if ($Save) { Save-Report $Save }
exit $code
