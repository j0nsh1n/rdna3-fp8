# A stand-in for a measurement program. Modes: ok, args (prints its arguments), fail (exit code 7), sleep (60 s).
param([string]$Mode, [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest)
Write-Host "fake program: $Mode, $(@($Rest | Where-Object { $_ }).Count) more"
if ($Mode -eq 'args') {
    # The raw list, because PowerShell splits an argument such as --csv=D:\x at the colon before this script sees it.
    $raw = [Environment]::GetCommandLineArgs()
    foreach ($r in $raw[([Array]::IndexOf($raw, 'args') + 1)..($raw.Count - 1)]) { Write-Host "arg <$r>" }
}
if ($Mode -eq 'fail') { exit 7 }
if ($Mode -eq 'sleep') { Start-Sleep -Seconds 60 }
exit 0
