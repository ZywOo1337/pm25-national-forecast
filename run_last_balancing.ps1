$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONWARNINGS = 'ignore::DeprecationWarning'
$runningExperiment = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object { $_.CommandLine -match 'national_last_balancing\.py' }
if ($runningExperiment) { throw 'A LAST balancing runner is already active.' }
& 'D:\anaconda\envs\timegan\python.exe' -u 'src/national_last_balancing.py' --stage all
if ($LASTEXITCODE -ne 0) { throw 'LAST balancing failed; completed fits are preserved.' }
& 'D:\anaconda\envs\timegan\python.exe' -u 'src/verify_report_last_balancing.py'
if ($LASTEXITCODE -ne 0) { throw 'Verification/report failed.' }
