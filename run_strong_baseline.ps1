$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$taskPython = 'D:\anaconda\envs\timegan\python.exe'
$taskWorkers = Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'src[/\\](run_strong_pipeline|strong_baseline|verify_report_strong_baseline|report_strong_summary)\.py' }
if ($taskWorkers) { throw 'Strong baseline pipeline is already running; inspect results/strong_baseline_v1/pipeline.log.' }
& $taskPython -u src/run_strong_pipeline.py
if ($LASTEXITCODE -ne 0) { throw 'Strong baseline step failed; completed fits and checkpoints retained.' }
