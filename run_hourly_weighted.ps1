$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$taskPython = 'D:\anaconda\envs\timegan\python.exe'
$taskWorkers = Get-CimInstance Win32_Process | Where-Object {
    $_.Name -eq 'python.exe' -and $_.CommandLine -match 'src[/\\](run_hourly_weighted_pipeline|hourly_weighted_control|verify_report_hourly_weighted)\.py'
}
if ($taskWorkers) { throw 'Hourly weighted study is already running; inspect results/hourly_weighted_v1/progress.log.' }
& $taskPython -B -u src/run_hourly_weighted_pipeline.py
if ($LASTEXITCODE -ne 0) { throw 'Weighted stage failed; checkpoints and logs retained.' }
