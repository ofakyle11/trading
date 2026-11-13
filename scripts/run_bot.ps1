# Restart wrapper for the bot.
#   powershell -ExecutionPolicy Bypass -File scripts\run_bot.ps1                 # continuous (default)
#   powershell -ExecutionPolicy Bypass -File scripts\run_bot.ps1 -Duration 24    # one 24-hour run
#   powershell -ExecutionPolicy Bypass -File scripts\run_bot.ps1 -Continuous off -Duration 6
# -Continuous on|off (default on; giving -Duration alone turns it off). Continuous passes --duration 0 (no end).
# Exit codes: 0 operator stop, 2 config/preflight, 4 duration complete, 5 integrity -> stop.
#             3 crash/watchdog (or a stale heartbeat kill) -> restart the same run with --resume after a backoff.
#             anything else -> wait 30 s and start a NEW run id (the learned brain.sqlite carries over).
# A STOP file in %USERPROFILE%\TradingBotData stops the bot (the bot deletes it) and is honoured between restarts.
# Console output of each run goes to %USERPROFILE%\TradingBotData\logs\<run_id>.log.
param([double]$Duration = 24, [string]$Continuous = "on", [int]$MaxRestarts = 20)

$ErrorActionPreference = "Continue"
$Data = Join-Path $env:USERPROFILE "TradingBotData"
$Py = Join-Path $Data "venv\Scripts\python.exe"
$Project = Split-Path -Parent $PSScriptRoot
$Logs = Join-Path $Data "logs"
$StopFile = Join-Path $Data "STOP"
$WrapLog = Join-Path $Data "wrapper.log"
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $Data "pycache"
Set-Location $Project
New-Item -ItemType Directory -Force $Logs | Out-Null

$cont = $Continuous -notin @("off", "0", "false", "`$false", "no")
if ($PSBoundParameters.ContainsKey("Duration") -and -not $PSBoundParameters.ContainsKey("Continuous")) { $cont = $false }
$dur = if ($cont) { 0 } else { $Duration }

function Note([string]$msg) {
    $line = "$(Get-Date -Format o) $msg"
    Write-Host $line
    Add-Content $WrapLog $line
}
function New-RunId { "run-" + (Get-Date -Format "yyyyMMdd-HHmmss") }
function Test-Stop {
    if (Test-Path $StopFile) {
        Note "STOP file present; not (re)starting"
        Remove-Item $StopFile -Force -ErrorAction SilentlyContinue
        return $true
    }
    return $false
}
function Wait-OrStop([int]$seconds) {
    # sleeps in small steps so a STOP file during the wait is honoured promptly
    for ($i = 0; $i -lt $seconds; $i += 2) { if (Test-Path $StopFile) { return $true }; Start-Sleep -Seconds 2 }
    return (Test-Path $StopFile)
}

$restarts = 0
$backoff = @(5, 10, 20, 40, 60)
$runId = New-RunId
$resume = @()
$proc = $null
Note "wrapper start: continuous=$cont duration_h=$dur"
try {
    while ($true) {
        if (Test-Stop) { break }
        $log = Join-Path $Logs "$runId.log"
        $botArgs = (@("-m", "bot", "run", "--duration", $dur, "--run-id", $runId) + $resume) -join " "
        Note "starting $runId $($resume -join ' ') -> $log"
        # cmd /c merges stdout+stderr into one appended log and returns python's exit code
        $proc = Start-Process -FilePath "cmd.exe" -NoNewWindow -PassThru `
            -ArgumentList "/c `"`"$Py`" $botArgs >> `"$log`" 2>&1`""
        $null = $proc.Handle   # cache the handle so ExitCode is available after exit
        $start = Get-Date
        $killed = $false
        # hang detector: the watchdog thread touches runs\<run_id>\heartbeat.txt every 10 s
        $hbPath = Join-Path $Data "runs\$runId\heartbeat.txt"
        while (-not $proc.HasExited) {
            Start-Sleep -Seconds 30
            $hb = Get-Item $hbPath -ErrorAction SilentlyContinue
            if ($hb -and ((Get-Date) - $hb.LastWriteTime).TotalSeconds -gt 120 -and ((Get-Date) - $start).TotalSeconds -gt 300) {
                Note "heartbeat stale; killing $($proc.Id)"
                & taskkill.exe /PID $proc.Id /T /F | Out-Null
                $killed = $true
                $proc.WaitForExit()
            }
        }
        $code = if ($killed) { 3 } else { $proc.ExitCode }
        $ranMin = ((Get-Date) - $start).TotalMinutes
        Note "bot $runId exited with code $code after $([Math]::Round($ranMin, 1)) min"
        if ($code -in 0, 2, 4, 5) { break }
        if ($ranMin -gt 60) { $restarts = 0 }   # a long healthy stretch resets the restart budget
        $restarts++
        if ($restarts -gt $MaxRestarts) { Note "too many restarts ($restarts); giving up"; break }
        if ($code -eq 3) {
            $wait = $backoff[[Math]::Min($restarts - 1, $backoff.Count - 1)]
            $resume = @("--resume")
        } else {
            $wait = 30
            $runId = New-RunId   # unexpected exit: fresh run, learned state lives in brain.sqlite
            $resume = @()
        }
        if (Wait-OrStop $wait) { Test-Stop | Out-Null; break }
    }
} finally {
    # Ctrl+C reaches the bot too; give it time to flatten and write its report before the window closes
    if ($proc -and -not $proc.HasExited) {
        Note "waiting for the bot to shut down"
        if (-not $proc.WaitForExit(180000)) { & taskkill.exe /PID $proc.Id /T /F | Out-Null }
    }
    Note "wrapper exit"
}
