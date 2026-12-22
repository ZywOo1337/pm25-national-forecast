$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONWARNINGS = 'ignore::DeprecationWarning'
$runningExperiment = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object { $_.CommandLine -match 'national_event_sampling\.py' }
if ($runningExperiment) { throw 'An event sampling runner is already active. Wait for it to finish before resuming.' }
& 'D:\anaconda\envs\timegan\python.exe' -u 'src/national_event_sampling.py' --stage all
if ($LASTEXITCODE -ne 0) { throw 'Event sampling experiment failed; completed fits are preserved.' }
& 'D:\anaconda\envs\timegan\python.exe' -u 'src/verify_report_event_sampling.py'
if ($LASTEXITCODE -ne 0) { throw 'Verification/report failed.' }
