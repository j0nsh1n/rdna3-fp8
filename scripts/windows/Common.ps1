# Shared helpers for the Windows scripts. Dot-source it; it has no effect on its own.
#
# Every answer Windows gives goes through Get-Fact. Get-Fact keeps "the command does not exist" and "the command
# failed" apart from "the answer is empty", so that a failed question never looks like a clean result.
# Files are ASCII on purpose: Windows PowerShell 5.1 reads a script without a byte-order mark as ANSI text.

$ErrorActionPreference = 'Stop'
$script:Facts = [ordered]@{}
$script:Fixture = $null
$script:Said = New-Object System.Collections.Generic.List[string]

$script:CardId = '^PCI\\VEN_1002&DEV_744C'
$script:SwitchId = '^PCI\\VEN_1002&DEV_1478'
$script:X16PortId = '^PCI\\VEN_8086&DEV_AE4D'
$script:RootBusId = '^ACPI\\PNP0A0[38]\\'
$script:WheaProvider = 'Microsoft-Windows-WHEA-Logger'
$script:BlueScreenProvider = 'Microsoft-Windows-WER-SystemErrorReporting'
$script:PowerProvider = 'Microsoft-Windows-Kernel-Power'

# PCI property numbers from the Windows SDK header pciprop.h.
$script:PciSet = '{3AB22E31-8264-4B4E-9AF5-A8D2D8E33E62}'
$script:PciBusSet = '{D817FC28-793E-4B9E-9970-469D8BE63073}'
$script:DeviceKeys = [ordered]@{
    ProblemCode = 'DEVPKEY_Device_ProblemCode'; DriverVersion = 'DEVPKEY_Device_DriverVersion'
    DriverDate = 'DEVPKEY_Device_DriverDate'; DriverProvider = 'DEVPKEY_Device_DriverProvider'
    DriverKey = 'DEVPKEY_Device_Driver'; Parent = 'DEVPKEY_Device_Parent'
    CurSpeed = "$PciSet 9"; CurWidth = "$PciSet 10"; MaxSpeed = "$PciSet 11"; MaxWidth = "$PciSet 12"
    SleepStates = "$PciSet 36"; D3Cold = "$PciSet 38"
}
$script:BusKeys = [ordered]@{
    AspmSupport = "$PciBusSet 8"
    CapabilityControl = "$PciBusSet 16"
    NativeControl = "$PciBusSet 17"
}

$script:LinkSleepNames = @{ 0 = 'off'; 1 = 'moderate power savings'; 2 = 'maximum power savings' }
$script:LinkSpeedNames = @{
    1 = 'gen1 (2.5 GT/s)'
    2 = 'gen2 (5 GT/s)'
    3 = 'gen3 (8 GT/s)'
    4 = 'gen4 (16 GT/s)'
    5 = 'gen5 (32 GT/s)'
}

function Say([string]$Text = '') {
    $script:Said.Add($Text)
    Write-Host $Text
}

# .NET file calls resolve a relative path against the process folder, not PowerShell's current folder.
function Resolve-FullPath([string]$Path) {
    $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path)
}

# The only file writer: UTF-8 without a byte-order mark on every PowerShell version, flushed to the disk so that a
# crash right after it does not lose the record.
function Write-TextFile([string]$Path, [string]$Text) {
    $bytes = (New-Object System.Text.UTF8Encoding $false).GetBytes($Text)
    $stream = [System.IO.File]::Open((Resolve-FullPath $Path), 'Create', 'Write', 'None')
    try { $stream.Write($bytes, 0, $bytes.Length); $stream.Flush($true) } finally { $stream.Dispose() }
}

function Read-TextFile([string]$Path) { [System.IO.File]::ReadAllText((Resolve-FullPath $Path)) }

function Initialize-Folder([string]$Path) {
    $full = Resolve-FullPath $Path
    [void][System.IO.Directory]::CreateDirectory($full)
    $full
}

function Format-UtcTime($Value) {
    if ($Value -isnot [datetime]) {
        $Value = [datetime]::Parse("$Value", [cultureinfo]::InvariantCulture, 'RoundtripKind')
    }
    $Value.ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ', [cultureinfo]::InvariantCulture)
}

# ConvertTo-Json differs between 5.1 and 7 (dates, single-item arrays, escapes, depth). The records are compared as
# data and kept as evidence, so both versions must write the same text.
function ConvertTo-StableJson($Value, [string]$Indent = '') {
    if ($null -eq $Value) { return 'null' }
    if ($Value -is [bool]) { return "$Value".ToLowerInvariant() }
    if ($Value -is [datetime]) { return '"' + (Format-UtcTime $Value) + '"' }
    if ($Value -is [ValueType] -and $Value -isnot [char] -and $Value -isnot [enum]) {
        return ([IFormattable]$Value).ToString($null, [cultureinfo]::InvariantCulture)
    }
    $inner = $Indent + '  '
    if ($Value -is [System.Management.Automation.PSCustomObject]) {
        $table = [ordered]@{}
        foreach ($p in $Value.PSObject.Properties) { $table[$p.Name] = $p.Value }
        $Value = $table
    }
    if ($Value -is [System.Collections.IDictionary]) {
        $parts = foreach ($k in $Value.Keys) {
            $inner + (ConvertTo-StableJson "$k") + ': ' + (ConvertTo-StableJson $Value[$k] $inner)
        }
        if (-not $parts) { return '{}' }
        return "{`n" + ($parts -join ",`n") + "`n$Indent}"
    }
    if ($Value -is [System.Collections.IEnumerable] -and $Value -isnot [string]) {
        $parts = foreach ($item in $Value) { $inner + (ConvertTo-StableJson $item $inner) }
        if (-not $parts) { return '[]' }
        return "[`n" + ($parts -join ",`n") + "`n$Indent]"
    }
    $text = New-Object System.Text.StringBuilder
    foreach ($c in "$Value".ToCharArray()) {
        if ($c -eq '"' -or $c -eq '\') { [void]$text.Append('\').Append($c) }
        elseif ([int]$c -lt 32) { [void]$text.Append(('\u{0:x4}' -f [int]$c)) }
        else { [void]$text.Append($c) }
    }
    '"' + $text.ToString() + '"'
}

function Import-Fixture([string]$Dir) {
    $file = Join-Path $Dir 'sources.json'
    if (-not (Test-Path -LiteralPath $file)) { throw "no sources.json in the fixture folder $Dir" }
    $script:Fixture = Read-TextFile $file | ConvertFrom-Json
    $kind = if ($script:Fixture.synthetic) { 'synthetic, written by hand' } else { 'saved from a real run' }
    Say "FIXTURE MODE: the answers come from $file ($kind), not from this PC"
}

# Returns state (ok, missing-command, error), error text, and data, which is always an array.
# The long parameter names keep Get-Fact from hiding a caller's variable that its script block uses.
function Get-Fact([string]$FactName, [scriptblock]$FactBlock) {
    if ($script:Facts.Contains($FactName)) { return $script:Facts[$FactName] }
    if ($script:Fixture) {
        $saved = $script:Fixture.facts.PSObject.Properties[$FactName]
        if ($null -eq $saved) { throw "the fixture has no fact named '$FactName'" }
        $fact = [pscustomobject]@{
            state = $saved.Value.state
            error = $saved.Value.error
            data = @($saved.Value.data)
        }
    } else {
        $fact = [pscustomobject]@{ state = 'ok'; error = ''; data = @() }
        try { $fact.data = @(& $FactBlock) }
        catch [System.Management.Automation.CommandNotFoundException] {
            $fact.state = 'missing-command'; $fact.error = $_.Exception.CommandName
        } catch { $fact.state = 'error'; $fact.error = $_.Exception.Message }
    }
    $script:Facts[$FactName] = $fact
    $fact
}

function Get-FactProblem($Fact) {
    if ($Fact.state -eq 'missing-command') { return "command unavailable: $($Fact.error)" }
    if ($Fact.state -ne 'ok') { return "could not be read: $($Fact.error)" }
}

# Writes the report and the raw answers. The folder can be used as -FixtureDir later.
function Save-Report([string]$Dir) {
    $full = Initialize-Folder $Dir
    Write-TextFile (Join-Path $full 'sources.json') ((ConvertTo-StableJson ([ordered]@{
        synthetic = $false
        facts = $script:Facts
    })) + "`n")
    Write-TextFile (Join-Path $full 'report.txt') (($script:Said -join "`n") + "`n")
    Write-Host "saved to $full"
}

# Under 'Stop', PowerShell 5.1 turns the first error line of a native program into an exception, hence 'Continue'.
function Invoke-Native([string]$Command, [string[]]$Arguments) {
    [void](Get-Command $Command -ErrorAction Stop)
    $ErrorActionPreference = 'Continue'
    $lines = @(& $Command @Arguments 2>&1 | ForEach-Object { "$_" })
    if ($LASTEXITCODE -ne 0) {
        throw "$Command $($Arguments -join ' ') gave exit code ${LASTEXITCODE}: $($lines -join ' ')"
    }
    $lines
}

# Here and not in run.ps1, so that the tests can replace it by one that fails.
function Invoke-TreeKill($Process) {
    if (Get-Command taskkill -ErrorAction SilentlyContinue) {
        try { [void](Invoke-Native 'taskkill' @('/T', '/F', '/PID', "$($Process.Id)")) }
        catch { Say "   taskkill: $_" }
    }
    if (-not $Process.HasExited) { $Process.Kill() }
}

function Test-IsAdministrator {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    (New-Object Security.Principal.WindowsPrincipal $identity).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Get-SystemFact {
    Get-Fact 'os' {
        $o = Get-CimInstance Win32_OperatingSystem
        $v = Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion'
        [pscustomobject]@{
            caption = $o.Caption; build = "$($o.BuildNumber).$($v.UBR)"; boot = Format-UtcTime $o.LastBootUpTime
            memoryTotalMiB = [int]($o.TotalVisibleMemorySize / 1024)
            memoryFreeMiB = [int]($o.FreePhysicalMemory / 1024)
            now = Format-UtcTime (Get-Date); session = (Get-Process -Id $PID).SessionId
        }
    }
}

# Windows notes how it last started: 0x0 a full start, 0x1 Fast Startup, 0x2 back from hibernation. The last two reload
# the old Windows session, and the boot time then stays that of the start before.
function Get-BootTypeFact {
    Get-Fact 'boot-type' {
        Read-Event 'System' "*[System[Provider[@Name='Microsoft-Windows-Kernel-Boot'] and (EventID=27)]]" |
            Select-Object -First 1 | ForEach-Object { $_.data -join ', ' }
    }
}

function Get-BiosFact {
    Get-Fact 'bios' {
        $b = Get-CimInstance Win32_BIOS
        [pscustomobject]@{ version = $b.SMBIOSBIOSVersion; date = Format-UtcTime $b.ReleaseDate }
    }
}

# Present comes from a second call with -PresentOnly: remembered devices must never count as present.
function Get-DeviceFact {
    Get-Fact 'devices' {
        $here = @(Get-PnpDevice -PresentOnly | ForEach-Object { $_.InstanceId })
        Get-PnpDevice | ForEach-Object {
            $code = $_.ConfigManagerErrorCode
            [pscustomobject]@{
                id = $_.InstanceId; name = $_.FriendlyName; class = $_.Class; status = "$($_.Status)"
                problem = $(if ($null -ne $code) { $code -as [int] }); present = $here -contains $_.InstanceId
            }
        }
    }
}

function Get-PropertyFact([string]$Prefix, [string]$DeviceId, $Keys) {
    Get-Fact "$Prefix $DeviceId" {
        foreach ($k in $Keys.Keys) {
            $p = Get-PnpDeviceProperty -InstanceId $DeviceId -KeyName $Keys[$k] | Select-Object -First 1
            $value = if ($null -ne $p -and "$($p.Type)" -ne 'Empty') { $p.Data }
            if ($value -is [datetime]) { $value = (Format-UtcTime $value).Substring(0, 10) }
            [pscustomobject]@{ name = $k; type = "$($p.Type)"; value = $value }
        }
    }
}

# One device as an object with a field per key; a field is $null when Windows has no value. 'problemText' says why
# when the whole device could not be read.
function Get-DeviceRecord([string]$DeviceId, [string]$Prefix = 'device', $Keys = $DeviceKeys) {
    $fact = Get-PropertyFact $Prefix $DeviceId $Keys
    $record = [ordered]@{ id = $DeviceId; problemText = Get-FactProblem $fact }
    foreach ($k in $Keys.Keys) { $record[$k] = $null }
    foreach ($p in $fact.data) { $record[$p.name] = $p.value }
    [pscustomobject]$record
}

# The device property and the device list both give a problem code. A fault in either one counts. $null: neither has one.
function Get-ProblemCode($Record, $Listed) {
    @($Record.ProblemCode, $Listed.problem) | Where-Object { $null -ne $_ } | Sort-Object -Descending | Select-Object -First 1
}

# The PCI devices from the card up to the processor, nearest first.
function Get-LinkChain([string]$DeviceId) {
    $current = $DeviceId
    for ($i = 0; $i -lt 8 -and $current -match '^PCI\\'; $i++) {
        $d = Get-DeviceRecord $current
        $d
        $current = "$($d.Parent)"
    }
}

function Get-ShortId([string]$DeviceId) {
    if ($DeviceId -match 'VEN_([0-9A-F]{4})&DEV_([0-9A-F]{4})') {
        return ('{0}:{1}' -f $Matches[1], $Matches[2]).ToUpperInvariant()
    }
    $DeviceId
}

function Format-Link($Speed, $Width) {
    $s = if ($null -eq $Speed) { 'n/a' } elseif ($LinkSpeedNames.ContainsKey([int]$Speed)) { $LinkSpeedNames[[int]$Speed] } else {
        "speed code $Speed"
    }
    $w = if ($null -eq $Width) { 'n/a' } else { "x$Width" }
    "$s $w"
}

function Get-SystemLogFact {
    Get-Fact 'system-log' {
        $newest = Get-WinEvent -LogName System -MaxEvents 1
        $oldest = Get-WinEvent -LogName System -MaxEvents 1 -Oldest
        [pscustomobject]@{
            newest = $newest.RecordId
            oldest = $oldest.RecordId
            oldestTime = Format-UtcTime $oldest.TimeCreated
        }
    }
}

# Get-WinEvent reports "no matching events" as an error. Only that one means zero; any other error is passed on.
function Read-Event([string]$Log, [string]$XPath) {
    try { $found = @(Get-WinEvent -LogName $Log -FilterXPath $XPath) }
    catch { if ($_.FullyQualifiedErrorId -like 'NoMatchingEventsFound*') { return }; throw }
    foreach ($e in $found) {
        $data = foreach ($d in ([xml]$e.ToXml()).GetElementsByTagName('Data')) {
            $name = $d.GetAttribute('Name')
            if ($name) { "$name=$($d.InnerText)" } else { $d.InnerText }
        }
        [pscustomobject]@{
            record = $e.RecordId
            provider = $e.ProviderName
            id = $e.Id
            time = Format-UtcTime $e.TimeCreated
            data = @($data)
        }
    }
}

function Get-FaultFact([string]$BootTime) {
    Get-Fact 'faults' {
        $since = $BootTime -replace 'Z$', '.000Z'
        $names = @($WheaProvider, $BlueScreenProvider, 'amdkmdag', 'amdwddmg', 'amduw23g') | ForEach-Object {
            "Provider[@Name='$_']"
        }
        Read-Event 'System' ("*[System[TimeCreated[@SystemTime>='$since'] and ($($names -join ' or ')" +
            " or (Provider[@Name='$PowerProvider'] and (EventID=41))" +
            " or (Provider[@Name='Display'] and (EventID=4101 or EventID=4109)))]]")
    }
}

# hardware: a WHEA error. reset: the graphics driver was reset or a program was blocked from the card. blue-screen.
# unclean-stop: the PC froze, lost power or was switched off by force. A freeze leaves no other trace.
# intel: a reset of the Intel graphics, which uses the same event number.
# driver: written by the AMD driver itself. AMD publishes no list of its events, so no script counts them as faults.
function Get-FaultKind($LogEvent) {
    if ($LogEvent.provider -eq $WheaProvider) { return 'hardware' }
    if ($LogEvent.provider -eq $BlueScreenProvider) { return 'blue-screen' }
    if ($LogEvent.provider -eq $PowerProvider) { return 'unclean-stop' }
    if ($LogEvent.provider -ne 'Display') { return 'driver' }
    if ("$(@($LogEvent.data)[0])" -match '^ig(fx|dkmd)') { return 'intel' }
    'reset'
}

function Format-Event($LogEvent) {
    $data = @($LogEvent.data | Where-Object { $_ } | Select-Object -First 12) -join ', '
    "record $($LogEvent.record) at $(Format-UtcTime $LogEvent.time), $($LogEvent.provider) id $($LogEvent.id): $data"
}

# /qh and not /q: the link setting is hidden, and /q leaves hidden settings out without saying so.
function Get-PlanLinkFact {
    Get-Fact 'plan-link' { Invoke-Native 'powercfg' @('/qh', 'SCHEME_CURRENT', 'SUB_PCIEXPRESS') }
}

# The text around the numbers is translated on a non-English Windows, so only the GUIDs and the order are used:
# after the setting's GUID come the AC value and then the DC value.
function Read-PlanLink([string[]]$Lines) {
    $guid = '[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}'
    $plan = $null; $inside = $false; $values = @()
    foreach ($line in $Lines) {
        if ($null -eq $plan -and $line -match $guid) { $plan = $Matches[0].ToLowerInvariant() }
        if ($line -match 'ee12f906-d277-404b-b6da-e5fa1a576df5') { $inside = $true }
        elseif ($inside -and $line -match $guid) { break }
        elseif ($inside -and $line -match '0x([0-9a-f]{8})\s*$') { $values += [Convert]::ToInt32($Matches[1], 16) }
    }
    if ($null -ne $plan -and $values.Count -eq 2) {
        [pscustomobject]@{ plan = $plan; ac = $values[0]; dc = $values[1] }
    }
}

function Format-LinkSleep([int]$Value) {
    $name = if ($LinkSleepNames.ContainsKey($Value)) { $LinkSleepNames[$Value] } else { 'not a documented value' }
    "$Value ($name)"
}
