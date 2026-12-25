# Records the state of this PC that can change a measurement, and names what changed between two records. Read-only,
# apart from the record files.
#
#   powershell -ExecutionPolicy Bypass -File scripts\windows\state-record.ps1 -Out <folder>
#   powershell -ExecutionPolicy Bypass -File scripts\windows\state-record.ps1 -Compare <before> -To <after>
#
# Files: os.json, gpu.json, sched.json, power.json, display.json, gpu-users.csv, events-base.json. run.ps1 adds
# prog.json. The Radeon tuning page has no file here: take a screenshot and save it beside them as tuning.png.
#
# -AcceptUnknown  with -Compare: an item that could not be read does not fail the comparison. It is still named.
#                 It never covers the event log.
# -Save           with -Out: also writes the report and the raw answers into the folder given here.
# -FixtureDir     with -Out: records saved answers instead of this PC. For tests. Off unless given.
#
# Exit codes: 0 recorded in full, or nothing that matters changed. 1 something that must stay the same changed.
#             2 something could not be read. 3 the script itself could not run. 5 new fault events, or the log
#             cannot prove that there were none: stop measuring.
[CmdletBinding(PositionalBinding = $false)]
param([string]$Out, [string]$Compare, [string]$To, [switch]$AcceptUnknown, [string]$Save, [string]$FixtureDir)
trap { Write-Host "SCRIPT ERROR: $_ $($_.ScriptStackTrace)"; exit 3 }
. (Join-Path $PSScriptRoot 'Common.ps1')
if ($FixtureDir) { Import-Fixture $FixtureDir }

function Get-UnknownText($Fact) { "unknown: $(Get-FactProblem $Fact)" }
function Format-Setting($Value) { if ($null -eq $Value) { 'not set' } else { "$Value" } }

function Get-SystemRecord {
    $fact = Get-SystemFact
    if (-not $fact.data.Count) { return [ordered]@{ build = Get-UnknownText $fact; boot = Get-UnknownText $fact } }
    $s = $fact.data[0]
    $bios = Get-BiosFact
    $type = Get-BootTypeFact
    [ordered]@{
        caption = $s.caption; build = $s.build; boot = Format-UtcTime $s.boot
        bios = $(if ($bios.data.Count) { $bios.data[0].version } else { Get-UnknownText $bios })
        lastBootEvent = $(if ($type.state -ne 'ok') { Get-UnknownText $type } elseif ($type.data.Count) { "$($type.data[0])" } else {
            'not found'
        })
        recorded = Format-UtcTime $s.now
        uptimeMin = [int]((New-TimeSpan (Format-UtcTime $s.boot) (Format-UtcTime $s.now)).TotalMinutes)
        memoryTotalMiB = $s.memoryTotalMiB; memoryUsedMiB = $s.memoryTotalMiB - $s.memoryFreeMiB; session = $s.session
        fixture = [bool]$Fixture
    }
}

function Get-GpuRecord($Devices) {
    $dlls = Get-Fact 'hip-dlls' {
        Get-ChildItem -Path (Join-Path $env:SystemRoot 'System32\*') -Include 'amdhip64*.dll', 'amd_comgr*.dll' |
            ForEach-Object { [pscustomobject]@{ path = $_.FullName; version = $_.VersionInfo.FileVersion } }
    }
    if ($Devices.state -ne 'ok') { $cards = Get-UnknownText $Devices }
    else {
        $cards = @($Devices.data | Where-Object { $_.present -and $_.id -match $CardId } | ForEach-Object {
            $d = Get-DeviceRecord $_.id
            $code = Get-ProblemCode $d $_
            $version = if ($d.problemText) { "unknown: $($d.problemText)" } elseif ($d.DriverVersion) { $d.DriverVersion } else {
                'unknown: Windows gives no driver version'
            }
            [ordered]@{
                id = $_.id
                name = $_.name
                status = $_.status
                problemCode = $(if ($null -ne $code) { $code } else { 'unknown: Windows gives no problem code' })
                driverVersion = $version
                driverDate = $d.DriverDate
            }
        })
    }
    [ordered]@{
        cards = @($cards)
        system32HipDlls = @(if ($dlls.state -eq 'ok') { $dlls.data } else { Get-UnknownText $dlls })
    }
}

function Get-SchedulingRecord {
    $fact = Get-Fact 'scheduling' {
        $k = Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers'
        [pscustomobject]@{
            hwSchMode = $k.HwSchMode
            tdrDelay = $k.TdrDelay
            tdrLevel = $k.TdrLevel
            tdrDdiDelay = $k.TdrDdiDelay
        }
    }
    if (-not $fact.data.Count) { return [ordered]@{ hwSchMode = Get-UnknownText $fact } }
    $s = $fact.data[0]
    $meaning = switch ("$($s.hwSchMode)") {
        '2' { 'hardware scheduling asked for' } '1' { 'hardware scheduling off' } default {
            'not set: Windows and the driver decide'
        }
    }
    [ordered]@{
        hwSchMode = Format-Setting $s.hwSchMode; meaning = $meaning
        tdrDelay = Format-Setting $s.tdrDelay
        tdrLevel = Format-Setting $s.tdrLevel
        tdrDdiDelay = Format-Setting $s.tdrDdiDelay
    }
}

function Get-PowerRecord {
    $link = Get-PlanLinkFact
    $cpu = Get-Fact 'plan-processor' { Invoke-Native 'powercfg' @('/qh', 'SCHEME_CURRENT', 'SUB_PROCESSOR') }
    # The "power mode" of the Settings app. It can change processor settings while the plan stays the same.
    $mode = Get-Fact 'power-mode' {
        $k = Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes'
        [pscustomobject]@{ overlay = $k.ActiveOverlayAcPowerScheme }
    }
    $p = Read-PlanLink $link.data
    $unknown = "unknown: the link setting is not in the powercfg output. $(Get-FactProblem $link)"
    [ordered]@{
        plan = $(if ($p) { $p.plan } else { $unknown })
        powerMode = $(if ($mode.data.Count) { Format-Setting $mode.data[0].overlay } else { Get-UnknownText $mode })
        linkSleepAc = $(if ($p) { $p.ac } else { $unknown })
        linkSleepDc = $(if ($p) { $p.dc } else { $unknown })
        processor = @(if ($cpu.state -eq 'ok') { $cpu.data } else { Get-UnknownText $cpu })
    }
}

# Windows makes a monitor a child of the adapter that drives it.
function Get-DisplayRecord($Devices) {
    $adapters = Get-Fact 'adapters' {
        Get-CimInstance Win32_VideoController | ForEach-Object {
            [pscustomobject]@{ name = $_.Name; id = $_.PNPDeviceID; width = $_.CurrentHorizontalResolution
                height = $_.CurrentVerticalResolution; refresh = $_.CurrentRefreshRate }
        }
    }
    $list = if ($adapters.state -ne 'ok') { Get-UnknownText $adapters } else {
        @($adapters.data | ForEach-Object {
            [ordered]@{
                name = $_.name
                id = $_.id
                mode = $(if ($_.width) { "$($_.width)x$($_.height) at $($_.refresh) Hz" } else { 'no picture' })
            }
        })
    }
    $monitors = if ($Devices.state -ne 'ok') { Get-UnknownText $Devices } else {
        @($Devices.data | Where-Object { $_.present -and $_.class -eq 'Monitor' } | ForEach-Object {
            $d = Get-DeviceRecord $_.id
            [ordered]@{
                id = $_.id
                adapter = $(if ($d.Parent) { Get-ShortId $d.Parent } else { "unknown: $($d.problemText)" })
            }
        })
    }
    [ordered]@{ adapters = @($list); monitors = @($monitors) }
}

# Task Manager's own counters. Their names are translated on a non-English Windows; then this item is unknown.
function Get-GpuUser {
    $counters = Get-Fact 'gpu-counters' {
        $names = '\GPU Engine(*)\Utilization Percentage', '\GPU Process Memory(*)\Dedicated Usage', '\GPU Adapter Memory(*)\Dedicated Usage'
        # A process that ends during the sample makes an error for its own row only.
        $answer = Get-Counter -Counter $names -ErrorAction SilentlyContinue -ErrorVariable failed
        $samples = @($answer.CounterSamples | Where-Object { $_ })
        # An idle engine still gives a row with 0. No row at all means that Windows did not answer for the engines.
        if (-not @($samples | Where-Object { $_.Path -match '\\gpu engine\(' }).Count) {
            throw "no GPU engine counters. $($failed | Select-Object -First 1)"
        }
        $samples | Where-Object { $_.CookedValue -gt 0 } | ForEach-Object {
            [pscustomobject]@{ path = $_.Path -replace '^\\\\[^\\]+'; value = [math]::Round($_.CookedValue, 2) }
        }
    }
    if ($counters.state -ne 'ok') {
        return [pscustomobject][ordered]@{
            kind = Get-UnknownText $counters
            process = ''
            id = ''
            adapter = ''
            engine = ''
            value = ''
        }
    }
    $luids = Get-Fact 'adapter-luids' {
        Get-ChildItem 'HKLM:\SOFTWARE\Microsoft\DirectX' | ForEach-Object {
            $k = Get-ItemProperty -LiteralPath $_.PSPath
            if ($null -ne $k.AdapterLuid) {
                $hex = '{0:x16}' -f [long]$k.AdapterLuid
                [pscustomobject]@{
                    luid = "0x$($hex.Substring(0, 8))_0x$($hex.Substring(8))"
                    vendor = $k.VendorId
                    device = $k.DeviceId
                    name = $k.Description
                }
            }
        }
    }
    $processes = Get-Fact 'process-names' {
        $ids = @($counters.data | ForEach-Object { if ($_.path -match 'pid_(\d+)_') { [int]$Matches[1] } })
        Get-Process | Where-Object { $ids -contains $_.Id } | ForEach-Object {
            [pscustomobject]@{ id = $_.Id; name = $_.ProcessName }
        }
    }
    foreach ($c in $counters.data) {
        if ($c.path -notmatch 'gpu (engine|process memory|adapter memory)\((?:pid_(\d+)_)?luid_(0x[0-9a-f]+_0x[0-9a-f]+)(?:.*engtype_([^)]*))?') {
            continue
        }
        $kind = $Matches[1]; $id = $Matches[2]; $luid = $Matches[3]; $engine = $Matches[4]
        $adapter = $luids.data | Where-Object { $_.luid -eq $luid } | Select-Object -First 1
        $name = $processes.data | Where-Object { "$($_.id)" -eq $id } | Select-Object -First 1
        [pscustomobject][ordered]@{
            kind = $kind; process = "$($name.name)"; id = $id
            adapter = $(if ($adapter) { '{0:X4}:{1:X4}' -f [int]$adapter.vendor, [int]$adapter.device } else {
                "unknown $luid"
            })
            engine = $engine; value = ([IFormattable]$c.value).ToString($null, [cultureinfo]::InvariantCulture)
        }
    }
}

function Get-EventRecord($Boot) {
    $log = Get-SystemLogFact
    $app = Get-Fact 'application-log' {
        [pscustomobject]@{ newest = (Get-WinEvent -LogName Application -MaxEvents 1).RecordId }
    }
    $record = [ordered]@{
        newestSystem = 'unknown: the boot time could not be read'
        oldestSystem = $null
        newestApplication = $null
        faults = @()
        graphicsReports = @()
    }
    if ($Boot -like 'unknown*') { return $record }
    $faults = Get-FaultFact $Boot
    $reports = Get-Fact 'graphics-reports' {
        Read-Event 'Application' ("*[System[Provider[@Name='Windows Error Reporting'] and (EventID=1001) and " +
            "TimeCreated[@SystemTime>='$($Boot -replace 'Z$', '.000Z')']] and EventData[Data='LiveKernelEvent']]")
    }
    $bad = @($log, $faults) | Where-Object { $_.state -ne 'ok' } | Select-Object -First 1
    $record.newestSystem = if ($bad) { Get-UnknownText $bad } elseif ($log.data.Count) { $log.data[0].newest } else {
        'unknown: the System log is empty'
    }
    if ($log.data.Count) { $record.oldestSystem = $log.data[0].oldest }
    $bad = @($app, $reports) | Where-Object { $_.state -ne 'ok' } | Select-Object -First 1
    $record.newestApplication = if ($bad) { Get-UnknownText $bad } elseif ($app.data.Count) { $app.data[0].newest } else {
        'unknown: the Application log is empty'
    }
    $record.faults = $faults.data
    $record.graphicsReports = $reports.data
    $record
}

function Write-Record([string]$Dir) {
    $full = Initialize-Folder $Dir
    $devices = Get-DeviceFact
    $system = Get-SystemRecord
    $files = [ordered]@{
        'os.json' = $system
        'gpu.json' = Get-GpuRecord $devices
        'sched.json' = Get-SchedulingRecord
        'power.json' = Get-PowerRecord
        'display.json' = Get-DisplayRecord $devices; 'events-base.json' = Get-EventRecord $system.boot
    }
    $unknown = 0
    foreach ($name in $files.Keys) {
        $text = ConvertTo-StableJson $files[$name]
        Write-TextFile (Join-Path $full $name) ($text + "`n")
        $missing = @($text -split "`n" | Where-Object { $_ -match '"unknown: ' } | ForEach-Object {
            $_.Trim().TrimEnd(',')
        })
        Say "   $name$(if ($missing.Count) { '  UNKNOWN ' + ($missing -join '; ') })"
        $unknown += $missing.Count
    }
    $users = @(Get-GpuUser)
    $lines = if ($users.Count) { $users | ConvertTo-Csv | Where-Object { $_ -notlike '#TYPE *' } } else {
        '"kind","process","id","adapter","engine","value"'
    }
    Write-TextFile (Join-Path $full 'gpu-users.csv') (($lines -join "`n") + "`n")
    $missing = @($users | Where-Object { $_.kind -like 'unknown*' })
    Say "   gpu-users.csv$(if ($missing.Count) { "  UNKNOWN $($missing[0].kind)" })"
    $unknown += $missing.Count

    $cards = @($files['gpu.json'].cards | Where-Object { $_ -isnot [string] }).Count
    if ($devices.state -eq 'ok' -and $cards -ne 1) { Say "   NOTE $cards RX 7900 XT present" }
    $onCard = @($files['display.json'].monitors | Where-Object {
        $_ -isnot [string] -and $_.adapter -eq '1002:744C'
    }).Count
    if ($onCard) { Say "   NOTE $onCard monitor(s) on the RX 7900 XT: link tests need none there" }
    if ($unknown) { Say "RESULT NOT COMPLETE: $unknown item(s) could not be read"; return 2 }
    Say 'RESULT RECORDED'
    0
}

# Every value in a record, as a path and a text.
function Get-Leaf($Value, [string]$Path = '') {
    if ($Value -is [System.Management.Automation.PSCustomObject]) {
        foreach ($p in $Value.PSObject.Properties) { Get-Leaf $p.Value "$Path.$($p.Name)" }
    } elseif ($Value -is [array]) { for ($i = 0; $i -lt $Value.Count; $i++) { Get-Leaf $Value[$i] "$Path[$i]" } }
    else {
        [pscustomobject]@{
            path = $Path.TrimStart('.')
            text = $(if ($Value -is [datetime]) { Format-UtcTime $Value } else { "$Value" })
        }
    }
}

function Compare-File([string]$Name, [string]$Before, [string]$After, [string[]]$MayChange) {
    $a = [ordered]@{}; $b = [ordered]@{}
    foreach ($l in Get-Leaf (Read-TextFile (Join-Path $Before $Name) | ConvertFrom-Json)) { $a[$l.path] = $l.text }
    foreach ($l in Get-Leaf (Read-TextFile (Join-Path $After $Name) | ConvertFrom-Json)) { $b[$l.path] = $l.text }
    # An item that could not be read has no sub-items. Those are then unknown too, not removed.
    $gap = @(@($a.Values) + @($b.Values) | Where-Object { $_ -like 'unknown: *' }).Count
    $result = 'equal'
    foreach ($k in @($a.Keys) + @($b.Keys | Where-Object { -not $a.Contains($_) })) {
        if ($MayChange -contains $k) { continue }
        if ($gap -and -not ($a.Contains($k) -and $b.Contains($k))) {
            if ($result -eq 'equal') { $result = 'unknown' }
            if ("$($a[$k])$($b[$k])" -notlike 'unknown: *') { continue }
        }
        $old = if ($a.Contains($k)) { $a[$k] } else { '(absent)' }
        $new = if ($b.Contains($k)) { $b[$k] } else { '(absent)' }
        if ($old -like 'unknown: *' -or $new -like 'unknown: *') {
            Say "UNKNOWN    ${Name}: $k was '$old', is '$new'"
            if ($result -eq 'equal') { $result = 'unknown' }
            continue
        }
        # Windows works the boot time out from the clock, so it moves by a second or so when the clock is corrected.
        if ($k -eq 'boot' -and [math]::Abs((New-TimeSpan $old $new).TotalSeconds) -le 60) { continue }
        if ($old -ne $new) { Say "DIFFERENT  ${Name}: $k was '$old', is '$new'"; $result = 'different' }
    }
    if ($result -eq 'equal') { Say "equal      $Name" }
    $result
}

function Compare-User([string]$Dir, [string]$When) {
    $result = 'equal'
    foreach ($u in @(Read-TextFile (Join-Path $Dir 'gpu-users.csv') | ConvertFrom-Csv)) {
        if ($u.kind -like 'unknown*') {
            Say "UNKNOWN    gpu-users.csv ($When): $($u.kind)"
            $result = 'unknown'
            continue
        }
        if ($u.kind -ne 'engine' -or $u.adapter -notmatch '^(1002:744C|unknown)') { continue }
        if ([double]::Parse($u.value, [cultureinfo]::InvariantCulture) -gt 1) {
            Say ("FLAG       gpu-users.csv: $($u.process) (process $($u.id)) used $($u.value) % of the $($u.engine) engine " +
                "on $($u.adapter) $When the run. Close it and run again.")
        }
    }
    $result
}

function Compare-Event([string]$Before, [string]$After) {
    $a = Read-TextFile (Join-Path $Before 'events-base.json') | ConvertFrom-Json
    $b = Read-TextFile (Join-Path $After 'events-base.json') | ConvertFrom-Json
    $why = if ("$($a.newestSystem)" -like 'unknown*') { "before: $($a.newestSystem)" } elseif ("$($b.newestSystem)" -like 'unknown*') {
        "after: $($b.newestSystem)"
    }
        elseif ($b.newestSystem -lt $a.newestSystem) {
            "the newest record number fell from $($a.newestSystem) to $($b.newestSystem)"
        } elseif ($b.oldestSystem -gt $a.newestSystem + 1) { "the records up to $($b.oldestSystem) are gone" }
    if ($why) {
        Say "STOP       events-base.json: the System log cannot prove that there was no fault ($why)"
        return 'fault'
    }

    $new = @($b.faults | Where-Object { $_ -and $_.record -gt $a.newestSystem })
    $faults = @($new | Where-Object { (Get-FaultKind $_) -notin 'intel', 'driver' })
    foreach ($e in $new | Where-Object { (Get-FaultKind $_) -in 'intel', 'driver' }) {
        $what = if ((Get-FaultKind $e) -eq 'intel') { 'Intel graphics reset' } else { 'written by the AMD driver' }
        Say "FLAG       events-base.json: $what, not counted: $(Format-Event $e)"
    }
    $result = 'equal'
    if ("$($a.newestApplication)$($b.newestApplication)" -like '*unknown*') {
        Say 'UNKNOWN    events-base.json: the Application log (reports of graphics hangs) could not be read'
        $result = 'unknown'
    } else {
        # 117 the card was reset, 141 one of its engines hung, 142 a program was blocked from it.
        $faults += @($b.graphicsReports | Where-Object {
            $_ -and $_.record -gt $a.newestApplication -and @($_.data | Where-Object {
                $_ -in '117', '141', '142'
            }).Count
        })
    }
    if ($faults.Count) {
        Say "STOP       events-base.json: $($faults.Count) new fault event$(if ($faults.Count -gt 1) { 's' })"
        foreach ($e in $faults) { Say "   $(Format-Event $e)" }
        return 'fault'
    }
    Say 'equal      events-base.json: no new fault events'
    $result
}

function Compare-Record([string]$Before, [string]$After, [bool]$Accept) {
    $results = @(
        Compare-File 'os.json' $Before $After @('recorded', 'uptimeMin', 'memoryUsedMiB', 'session')
        Compare-File 'gpu.json' $Before $After
        Compare-File 'sched.json' $Before $After
        Compare-File 'power.json' $Before $After
        Compare-File 'display.json' $Before $After
        Compare-User $Before 'before'
        Compare-User $After 'after'
        Compare-Event $Before $After
    )
    if ($results -contains 'fault') {
        Say 'RESULT STOP: save the event log and measure nothing more until the PC was restarted'
        return 5
    }
    if ($results -contains 'different') {
        Say 'RESULT FAIL: something changed that must stay the same, so the run between these records is void'
        return 1
    }
    if ($results -contains 'unknown' -and -not $Accept) {
        Say 'RESULT NOT PROVEN: not every item could be read'
        return 2
    }
    Say "RESULT PASS$(if ($results -contains 'unknown') { ', with the unknown items above accepted by -AcceptUnknown' })"
    0
}

if ($Compare) {
    if (-not $To) { throw '-Compare needs -To <folder of the second record>' }
    foreach ($dir in $Compare, $To) {
        if (-not (Test-Path -LiteralPath (Join-Path $dir 'events-base.json'))) {
            throw "no complete state record in $dir"
        }
    }
    Say "state-record: what changed from $Compare to $To"
    if (@($Compare, $To | Where-Object { (Read-TextFile (Join-Path $_ 'os.json') | ConvertFrom-Json).fixture }).Count) {
        Say 'FIXTURE RECORDS: made from saved answers, not from this PC'
    }
    exit (Compare-Record $Compare $To $AcceptUnknown)
}
if (-not $Out) { throw 'give -Out <folder> to record, or -Compare <before> -To <after>' }
Say "state-record: writing the state of this PC to $Out"
$code = Write-Record $Out
if ($Save) { Save-Report $Save }
exit $code
