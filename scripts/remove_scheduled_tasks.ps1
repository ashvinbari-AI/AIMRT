# Removes all IMI-AI scheduled tasks.
$tasks = Get-ScheduledTask -TaskPath '\IndianMarketIntelligence\' -ErrorAction SilentlyContinue
if (-not $tasks) { Write-Host 'Nothing to remove.'; exit 0 }
$tasks | ForEach-Object { Unregister-ScheduledTask -TaskName $_.TaskName -TaskPath $_.TaskPath -Confirm:$false; Write-Host "Removed $($_.TaskName)" }
