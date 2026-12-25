# Shows, changes and restores the PCIe link power setting of the active power plan (AC value).
# THIS SCRIPT CAN CHANGE A SYSTEM SETTING. It changes nothing unless -Apply is given. The setting covers every PCIe
# device of the PC, the SSDs included, so restore it after the test.
#
#   powershell -ExecutionPolicy Bypass -File scripts\windows\link-sleep.ps1                  show the setting
#   powershell -ExecutionPolicy Bypass -File scripts\windows\link-sleep.ps1 -Set 0 -Apply    0 = link sleep off
#   powershell -ExecutionPolicy Bypass -File scripts\windows\link-sleep.ps1 -Set 2 -Apply    2 = maximum power savings
#   powershell -ExecutionPolicy Bypass -File scripts\windows\link-sleep.ps1 -Restore -Apply  put the first value back
#
# Without -Apply, -Set and -Restore only print what they would do. -Apply needs an administrator window.
# -StateFile    where the first value is kept until -Restore. Default: build\link-sleep-saved.json in this repository.
# -FixtureDir   uses saved answers instead of this PC. For tests. Off unless given. It never changes a setting.
#
# Exit codes: 0 done. 1 the change failed half-way, or reading it back shows another value. 2 the setting could not
#             be read. 3 refused, or the script could not run: nothing was changed unless the text says so.
[CmdletBinding(PositionalBinding = $false)]
param([string]$Set, [switch]$Restore, [switch]$Apply, [string]$StateFile, [string]$FixtureDir)
trap { Write-Host "SCRIPT ERROR: $_ $($_.ScriptStackTrace)"; exit 3 }
. (Join-Path $PSScriptRoot 'Common.ps1')
if ($FixtureDir) { Import-Fixture $FixtureDir }
if (-not $StateFile) { $StateFile = Join-Path $PSScriptRoot '..\..\build\link-sleep-saved.json' }
$StateFile = Resolve-FullPath $StateFile

function Exit-Refused([string]$Text) { Say "REFUSED: $Text"; exit 3 }

# Not through Get-Fact, which remembers its first answer: after a change the setting must be read again.
function Read-Setting([string]$Scheme = 'SCHEME_CURRENT') {
    if ($script:Fixture) { return Read-PlanLink (Get-PlanLinkFact).data }
    Read-PlanLink (Invoke-Native 'powercfg' @('/qh', $Scheme, 'SUB_PCIEXPRESS'))
}

Say 'link-sleep: THIS SCRIPT CAN CHANGE A SYSTEM SETTING (PCIe link power saving, for every PCIe device of this PC).'
Say $(if ($Apply) { '-Apply is given: the setting will be changed unless a check below refuses.' } else {
    '-Apply is not given: nothing will be changed.'
})
if ($Set -and $Restore) { Exit-Refused 'give -Set or -Restore, not both' }
if ($Set -and $Set -notin '0', '2') {
    Exit-Refused "-Set $Set is not offered: use 0 or 2. Value 1 is a light saving that proves nothing about link sleep"
}
if ($Apply -and -not $Set -and -not $Restore) { Exit-Refused '-Apply needs -Set 0, -Set 2 or -Restore' }
if ($Apply -and $script:Fixture) { Exit-Refused 'fixture mode never changes a setting' }

$now = Read-Setting
if (-not $now) { Say 'The link setting could not be read from powercfg, so it is not touched.'; exit 2 }
Say "Active plan $($now.plan): AC $(Format-LinkSleep $now.ac), DC $(Format-LinkSleep $now.dc)"
$saved = if (Test-Path -LiteralPath $StateFile) { Read-TextFile $StateFile | ConvertFrom-Json }
if ($saved) {
    if ("$($saved.ac)" -notmatch '^\d+$' -or "$($saved.lastSet)" -notmatch '^\d+$' -or -not $saved.plan -or -not $saved.saved) {
        Exit-Refused "the saved file $StateFile is damaged, so the first value is not known. Set the value by hand, then delete the file"
    }
    Say "Saved first value: AC $(Format-LinkSleep $saved.ac) of plan $($saved.plan), saved $(Format-UtcTime $saved.saved), in $StateFile"
}
if (-not $Set -and -not $Restore) { Say 'Nothing was changed.'; exit 0 }

if ($Restore -and -not $saved) { Exit-Refused "there is no saved value in $StateFile" }
if ($Set -and $saved -and $saved.plan -ne $now.plan) {
    Exit-Refused "the saved value belongs to plan $($saved.plan), which is not active. Run -Restore -Apply first"
}
if ($Set -and $saved -and $now.ac -notin $saved.ac, $saved.lastSet) {
    Exit-Refused ("the setting is $($now.ac), but this script last asked for $($saved.lastSet). Somebody changed it since, or a change " +
        "failed half-way, so the saved first value may be out of date. To go back to the saved value, run -Restore -Apply. To keep $($now.ac) as the first value, delete $StateFile")
}
$plan = if ($Restore) { $saved.plan } else { $now.plan }
$target = if ($Restore) { [int]$saved.ac } else { [int]$Set }
# Restoring must not switch the PC back to a plan that somebody has left since.
$isActive = $plan -eq $now.plan
$commands = @(, @('/setacvalueindex', $plan, 'SUB_PCIEXPRESS', 'ASPM', "$target"))
if ($isActive) { $commands += , @('/setactive', $plan) }

if (-not $Apply) {
    foreach ($c in $commands) { Say "would run: powercfg $($c -join ' ')" }
    Say 'Nothing was changed.'
    exit 0
}
if (-not (Test-IsAdministrator)) { Exit-Refused 'this needs an administrator window. Nothing was changed' }

# The first value is kept: in an off, on, off test only the first call sees the owner's own setting. The last value set
# is kept beside it, because any other value found later was chosen by somebody else.
if ($Set) {
    $first = if ($saved) { $saved } else { [pscustomobject]@{ plan = $now.plan; ac = $now.ac; dc = $now.dc; saved = Get-Date } }
    [void](Initialize-Folder (Split-Path -Parent $StateFile))
    Write-TextFile $StateFile ((ConvertTo-StableJson ([ordered]@{
        plan = $first.plan
        ac = $first.ac
        dc = $first.dc
        saved = $first.saved
        lastSet = $target
    })) + "`n")
    $check = Read-TextFile $StateFile | ConvertFrom-Json
    if ($check.plan -ne $first.plan -or $check.ac -ne $first.ac) {
        Exit-Refused "the first value could not be saved to $StateFile. Nothing was changed"
    }
    if (-not $saved) { Say "Saved the first value (AC $($now.ac)) to $StateFile" }
}
try { foreach ($c in $commands) { Say "running: powercfg $($c -join ' ')"; [void](Invoke-Native 'powercfg' $c) } }
catch {
    Say "HALF DONE: $_"
    Say "The first value is in $StateFile. Put it back with: link-sleep.ps1 -Restore -Apply"
    exit 1
}
$after = Read-Setting $plan
if (-not $after -or $after.plan -ne $plan -or $after.ac -ne $target) {
    Say "NOT CONFIRMED: asked for AC $target, but powercfg now says $(if ($after) { "AC $($after.ac) of plan $($after.plan)" } else { 'nothing readable' })."
    Say "The first value is still in $StateFile."
    exit 1
}
Say "CHANGED: AC of plan $plan is now $(Format-LinkSleep $after.ac)."
if (-not $isActive) { Say "That plan is not active: this PC keeps using $($now.plan)." }
if ($Restore) { Remove-Item -LiteralPath $StateFile; Say 'The first value is back. The saved file was removed.' }
else {
    Say 'This is what Windows was asked for, not proof that the link sleeps or stays awake.'
    Say 'To undo: link-sleep.ps1 -Restore -Apply'
}
exit 0
