# Says what Windows knows about PCIe link speed, width and link power saving. Read-only, installs nothing.
#
#   powershell -ExecutionPolicy Bypass -File scripts\windows\read-link.ps1 [-Save <folder>]
#
# -Save         also writes this report and the raw answers into the folder.
# -FixtureDir   reports on saved answers instead of this PC. For tests. Off unless given.
#
# Exit codes: 0 everything below was read, for the card's slot link too. 2 something could not be read.
#             3 the script itself could not run.
[CmdletBinding(PositionalBinding = $false)]
param([string]$Save, [string]$FixtureDir)
trap { Write-Host "SCRIPT ERROR: $_ $($_.ScriptStackTrace)"; exit 3 }
. (Join-Path $PSScriptRoot 'Common.ps1')
if ($FixtureDir) { Import-Fixture $FixtureDir }

$PlanNames = @{
    '381b4222-f694-41f0-9685-ff5bb260df2e' = 'Balanced'; '8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c' = 'High performance'
    'a1841308-3541-4fab-bc81-f71556f20b4a' = 'Power saver'
    'e9a42b02-d5df-448d-aa00-03f14749eb61' = 'Ultimate Performance'
}
$script:Unread = @()
function Write-Unread([string]$What, [string]$Text) {
    $script:Unread += $What
    Say "   ${What}: $Text"
}

function Show-RootBus($Devices) {
    Say 'Root bus: who controls link power'
    $buses = @($Devices | Where-Object { $_.present -and $_.id -match $RootBusId })
    if (-not $buses.Count) { Write-Unread 'root bus' 'none was listed' }
    foreach ($b in $buses) {
        $r = Get-DeviceRecord $b.id 'bus' $BusKeys
        if ($null -eq $r.AspmSupport) {
            Write-Unread "$($b.id) link power control" "could not be read $($r.problemText)"
            continue
        }
        $answer = if ($r.AspmSupport) { 'yes' } else { 'no (then the power plan setting may do nothing)' }
        Say "   $($b.id)  Windows controls link power: $answer  native control: $($r.NativeControl)  capability control: $($r.CapabilityControl)"
    }
}

function Show-Link($Devices) {
    Say 'Links: ports, the Radeon, and the SSDs'
    $pattern = '^PCI\\VEN_(1002&DEV_(744C|1478|1479)|144D|15B7|8086&DEV_(AE4D|7EC|7F3|7F4))'
    $records = @($Devices | Where-Object { $_.present -and $_.id -match $pattern } | ForEach-Object {
        Get-DeviceRecord $_.id
    })
    foreach ($r in $records) {
        $name = Get-ShortId $r.id
        if ($null -eq $r.CurSpeed -and $null -eq $r.CurWidth) {
            Say "   $name  no link keys: Windows gives no speed or width here $($r.problemText)".TrimEnd()
            continue
        }
        $states = if ($null -eq $r.SleepStates) { 'n/a' } else { $r.SleepStates }
        Say "   $name  now $(Format-Link $r.CurSpeed $r.CurWidth)  most $(Format-Link $r.MaxSpeed $r.MaxWidth)  supported sleep states (raw number) $states"
    }
    $drives = @($records | Where-Object { $_.id -match 'VEN_(144D|15B7)' })
    if ($drives.Count -and -not @($drives | Where-Object { $null -ne $_.CurWidth }).Count) {
        Say '   The SSDs have no link keys either, so this method does not work on this PC. It says nothing about the card.'
    }

    $switch = $records | Where-Object { $_.id -match $SwitchId } | Select-Object -First 1
    if (-not $switch) {
        Write-Unread 'the slot link' 'the Radeon''s switch port is not present, so there is no slot link to read'
        if (-not @($records | Where-Object { $_.id -match $X16PortId }).Count) {
            Say '   8086:AE4D (the x16 slot) is not present: the board sees nothing in the slot'
        }
        return
    }
    $port = Get-DeviceRecord $switch.Parent
    foreach ($r in $switch, $port) {
        foreach ($k in 'CurSpeed', 'CurWidth', 'SleepStates') {
            if ($null -eq $r.$k) { Write-Unread "$(Get-ShortId $r.id) $k" 'could not be read' }
        }
    }
}

function Show-Plan {
    Say 'Power plan: what Windows is asked to do (0 off, 1 moderate, 2 maximum)'
    $fact = Get-PlanLinkFact
    $plan = Read-PlanLink $fact.data
    if ($plan) {
        Say "   active plan $($plan.plan)"
        Say "   link setting: AC $(Format-LinkSleep $plan.ac), DC $(Format-LinkSleep $plan.dc). A desktop PC uses AC."
    } else { Write-Unread 'power plan link setting' "could not be read. $(Get-FactProblem $fact)" }

    $defaults = Get-Fact 'plan-defaults' {
        $key = 'HKLM:\SYSTEM\CurrentControlSet\Control\Power\PowerSettings\501a4d13-42af-4429-9fd1-a8218c268e20\' +
            'ee12f906-d277-404b-b6da-e5fa1a576df5\DefaultPowerSchemeValues'
        Get-ChildItem -LiteralPath $key | ForEach-Object {
            [pscustomobject]@{
                plan = $_.PSChildName
                ac = $_.GetValue('ACSettingIndex')
                dc = $_.GetValue('DCSettingIndex')
            }
        }
    }
    if (-not $defaults.data.Count) {
        Write-Unread 'plan defaults' "could not be read. $(Get-FactProblem $defaults)"
        return
    }
    foreach ($d in $defaults.data) {
        $name = $PlanNames["$($d.plan)".ToLowerInvariant()]
        Say "   default in $(if ($name) { $name } else { $d.plan }): AC $($d.ac), DC $($d.dc)"
    }
}

Say 'read-link: PCIe links and link power saving. This only reads.'
$devices = Get-DeviceFact
if ($devices.state -ne 'ok') { Write-Unread 'devices' (Get-FactProblem $devices) }
else { Show-RootBus $devices.data; Show-Link $devices.data }
Show-Plan

Say 'What is not known, and cannot be read without extra tools'
Say '   is not known: whether link sleep is switched on right now. Windows shows what is supported and what was asked for only.'
Say '   is not known: how long the link waits before it sleeps, and whether it ever does.'
Say '   HWiNFO64 shows the switched-on state for each port, but it loads a driver, so ask the owner of the PC first.'
Say '   An administrator can also run: powercfg /energy /duration 10 /output energy.html'
Say '   That report says when Windows has switched link sleep off for the whole PC.'
if ($script:Unread.Count) {
    $code = 2
    Say "RESULT NOT COMPLETE: could not read $($script:Unread -join ', ')"
} else {
    $code = 0
    Say 'RESULT COMPLETE'
}
if ($Save) { Save-Report $Save }
exit $code
