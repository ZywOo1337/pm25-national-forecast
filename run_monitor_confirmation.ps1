$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONWARNINGS = 'ignore::DeprecationWarning'
$runningExperiment = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object { $_.CommandLine -match 'monitor_confirmation\.py' }
if ($runningExperiment) { throw 'A monitor confirmation runner is already active.' }
& 'D:\anaconda\envs\timegan\python.exe' -u 'src/monitor_confirmation.py' --stage all
if ($LASTEXITCODE -ne 0) { throw 'Monitor confirmation failed; completed fits are preserved.' }
& 'D:\anaconda\envs\timegan\python.exe' -u 'src/verify_report_monitor_confirmation.py'
if ($LASTEXITCODE -ne 0) { throw 'Monitor confirmation verification/report failed.' }
