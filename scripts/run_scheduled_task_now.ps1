# Usage: scripts\run_scheduled_task_now.ps1 -Name "IMI-AI Morning Report"
param([string]$Name = 'IMI-AI Morning Report')
Start-ScheduledTask -TaskPath '\IndianMarketIntelligence\' -TaskName $Name
Write-Host "Started '$Name'. Check progress with scripts\inspect_scheduled_tasks.ps1"
