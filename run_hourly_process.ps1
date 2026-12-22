$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$taskPython = 'D:\anaconda\envs\timegan\python.exe'
$taskWorkers = Get-CimInstance Win32_Process | Where-Object {
    $_.Name -eq 'python.exe' -and $_.CommandLine -match 'src[/\\](run_hourly_process_pipeline|hourly_process|hourly_process_features|verify_hourly_process_data|verify_report_hourly_process|benchmark_hourly_process)\.py'
}
if ($taskWorkers) { throw 'Hourly process pipeline already running; inspect data/hourly_process_v1/progress.log and results/hourly_process_v1/progress.log.' }
& $taskPython -B -u src/run_hourly_process_pipeline.py
if ($LASTEXITCODE -ne 0) { throw 'Hourly step failed; partial files and checkpoints retained for review.' }
