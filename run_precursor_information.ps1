$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONWARNINGS = 'ignore::DeprecationWarning'
$runningPrecursor = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object { $_.CommandLine -match 'src[\\/](precursor_features|precursor_train)\.py' }
if ($runningPrecursor) { throw 'A precursor feature/training runner is already active.' }
& 'D:\anaconda\envs\timegan\python.exe' -u 'src/precursor_features.py' --stage all
if ($LASTEXITCODE -ne 0) { throw 'Precursor extraction failed; completed source years are preserved.' }
& 'D:\anaconda\envs\timegan\python.exe' -u 'src/audit_precursor_training.py'
if ($LASTEXITCODE -ne 0) { throw 'Training-only precursor audit failed.' }
& 'D:\anaconda\envs\timegan\python.exe' -u 'src/precursor_train.py' --stage all
if ($LASTEXITCODE -ne 0) { throw 'Precursor training failed; completed fits are preserved.' }
& 'D:\anaconda\envs\timegan\python.exe' -u 'src/verify_report_precursor.py'
if ($LASTEXITCODE -ne 0) { throw 'Independent precursor verification/report failed.' }
