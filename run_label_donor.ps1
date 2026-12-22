$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONWARNINGS = 'ignore::DeprecationWarning'
$runningExperiment = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object { $_.CommandLine -match 'night_label_donor\.py' }
if ($runningExperiment) { throw 'A label donor runner is already active.' }
& 'D:\anaconda\envs\timegan\python.exe' -u 'src/night_label_donor.py'
if ($LASTEXITCODE -ne 0) { throw 'Label donor fitting failed; completed fits preserved.' }
& 'D:\anaconda\envs\timegan\python.exe' -u 'src/verify_report_label_donor.py'
if ($LASTEXITCODE -ne 0) { throw 'Label donor verification/report failed.' }
