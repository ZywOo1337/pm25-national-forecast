$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONWARNINGS = 'ignore::DeprecationWarning'
$runningExperiment = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object { $_.CommandLine -match 'national_oof_support\.py' }
if ($runningExperiment) { throw 'An OOF support runner is already active.' }
& 'D:\anaconda\envs\timegan\python.exe' -u 'src/national_oof_support.py' --stage all
if ($LASTEXITCODE -ne 0) { throw 'OOF support fitting failed; completed folds are preserved.' }
& 'D:\anaconda\envs\timegan\python.exe' -u 'src/verify_report_oof_support.py'
if ($LASTEXITCODE -ne 0) { throw 'OOF verification/report failed.' }
