$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONWARNINGS = 'ignore::DeprecationWarning'
$runningExperiment = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object { $_.CommandLine -match 'national_evening_features\.py|national_evening_train\.py' }
if ($runningExperiment) { throw 'An evening feature/training runner is already active.' }
& 'D:\anaconda\envs\timegan\python.exe' -u 'src/national_evening_features.py'
if ($LASTEXITCODE -ne 0) { throw 'Evening extraction failed; completed years are preserved.' }
& 'D:\anaconda\envs\timegan\python.exe' -u 'src/national_evening_train.py' --stage all
if ($LASTEXITCODE -ne 0) { throw 'Evening fitting failed; completed models are preserved.' }
& 'D:\anaconda\envs\timegan\python.exe' -u 'src/verify_report_evening.py'
if ($LASTEXITCODE -ne 0) { throw 'Verification/report failed.' }
