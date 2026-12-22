$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONWARNINGS = 'ignore::DeprecationWarning'
$runningExperiment = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object { $_.CommandLine -match 'national_conditional_increment\.py' }
if ($runningExperiment) { throw 'A conditional increment runner is already active.' }
& 'D:\anaconda\envs\timegan\python.exe' -u 'src/national_conditional_increment.py' --stage all
if ($LASTEXITCODE -ne 0) { throw 'Conditional GAN experiment failed; completed fits and GAN checkpoints are preserved.' }
& 'D:\anaconda\envs\timegan\python.exe' -u 'src/verify_report_conditional_increment.py'
if ($LASTEXITCODE -ne 0) { throw 'Verification/report failed.' }
