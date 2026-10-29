# Shows registered IMI-AI tasks, last/next run and last result (0 = success).
$tasks = Get-ScheduledTask -TaskPath '\IndianMarketIntelligence\' -ErrorAction SilentlyContinue
if (-not $tasks) { Write-Host 'No IMI-AI scheduled tasks are registered.'; exit 0 }
$tasks | ForEach-Object {
  $i = $_ | Get-ScheduledTaskInfo
  [PSCustomObject]@{ Task = $_.TaskName; State = $_.State; LastRun = $i.LastRunTime; LastResult = $i.LastTaskResult; NextRun = $i.NextRunTime }
} | Format-Table -AutoSize
$root = Split-Path -Parent $PSScriptRoot
$log = Get-ChildItem (Join-Path $root 'data\logs\scheduled_*.log') -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | Select-Object -Last 1
if ($log) { Write-Host "`nTail of $($log.Name):"; Get-Content $log.FullName -Tail 25 }
