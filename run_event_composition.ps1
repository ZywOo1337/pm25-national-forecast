$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONWARNINGS = 'ignore::DeprecationWarning'
$runningExperiment = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object { $_.CommandLine -match 'national_event_composition\.py' }
if ($runningExperiment) { throw 'An event composition runner is already active.' }
& 'D:\anaconda\envs\timegan\python.exe' -u 'src/national_event_composition.py' --stage all
if ($LASTEXITCODE -ne 0) { throw 'Composition experiment failed; completed fits are preserved.' }
& 'D:\anaconda\envs\timegan\python.exe' -u 'src/verify_report_event_composition.py'
if ($LASTEXITCODE -ne 0) { throw 'Verification/report failed.' }
