$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONWARNINGS = 'ignore::DeprecationWarning'
$runningExperiment = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object { $_.CommandLine -match 'night_last_increment\.py' }
if ($runningExperiment) { throw 'A LAST GAN runner is already active.' }
& 'D:\anaconda\envs\timegan\python.exe' -u 'src/night_last_increment.py' --stage all
if ($LASTEXITCODE -ne 0) { throw 'LAST GAN failed; completed models and epoch checkpoints are preserved.' }
& 'D:\anaconda\envs\timegan\python.exe' -u 'src/verify_report_night_last_increment.py'
if ($LASTEXITCODE -ne 0) { throw 'LAST GAN verification/report failed.' }
