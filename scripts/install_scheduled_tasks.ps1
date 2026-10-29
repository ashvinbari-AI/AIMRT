<#
Registers three weekday tasks for the current user (no admin needed; runs only while you are logged on):
  IMI-AI Prepare          08:30 IST  data refresh, holidays, outcomes, retrain if model older than MODEL_MAX_AGE_DAYS
  IMI-AI Morning Report   09:00 IST  pre-open forecast report
  IMI-AI Post-open Update 09:20 IST  update using today's opening prices
Exchange holidays are skipped by the program itself (--scheduled). Missed runs start when the PC wakes
(StartWhenAvailable); late pre-open reports are labelled, late post-open runs after 15:30 refuse to run.
Usage:  powershell -ExecutionPolicy Bypass -File scripts\install_scheduled_tasks.ps1
#>
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$bat = Join-Path $root 'run_morning_report.bat'
if (-not (Test-Path $bat)) { throw "run_morning_report.bat not found at $bat" }

# Convert IST times to this PC's local time zone.
$ist = [TimeZoneInfo]::FindSystemTimeZoneById('India Standard Time')
$local = [TimeZoneInfo]::Local
if ($local.Id -ne $ist.Id) { Write-Warning "PC time zone is $($local.Id); converting IST schedule to local time." }
function LocalAt([int]$h, [int]$m) {
  $d = [DateTime]::SpecifyKind((Get-Date).Date.AddHours($h).AddMinutes($m), 'Unspecified')
  return [TimeZoneInfo]::ConvertTime($d, $ist, $local)
}

$tasks = @(
  @{ Name = 'IMI-AI Prepare';          Arg = 'prepare';  At = (LocalAt 8 30); Limit = 2 },
  @{ Name = 'IMI-AI Morning Report';   Arg = 'preopen';  At = (LocalAt 9 0);  Limit = 1 },
  @{ Name = 'IMI-AI Post-open Update'; Arg = 'postopen'; At = (LocalAt 9 20); Limit = 1 }
)
foreach ($t in $tasks) {
  $action = New-ScheduledTaskAction -Execute 'cmd.exe' -Argument "/c `"`"$bat`" $($t.Arg)`"" -WorkingDirectory $root
  $trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday, Tuesday, Wednesday, Thursday, Friday -At $t.At
  $settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Hours $t.Limit) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
  $principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
  Register-ScheduledTask -TaskName $t.Name -TaskPath '\IndianMarketIntelligence\' -Action $action -Trigger $trigger `
    -Settings $settings -Principal $principal -Description "Indian Market Intelligence AI: $($t.Arg)" -Force | Out-Null
  Write-Host ("Registered {0,-26} at {1:HH:mm} local ({2})" -f $t.Name, $t.At, $local.Id)
}
Write-Host "Done. Inspect with scripts\inspect_scheduled_tasks.ps1; logs in data\logs\scheduled_*.log"
