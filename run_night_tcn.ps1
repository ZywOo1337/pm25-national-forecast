$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONWARNINGS = 'ignore::DeprecationWarning'
$runningExperiment = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object { $_.CommandLine -match 'night_tcn_transfer\.py' }
if ($runningExperiment) { throw 'A TCN runner is already active.' }
& 'D:\anaconda\envs\timegan\python.exe' -u 'src/night_tcn_transfer.py' --wait-for-gan
if ($LASTEXITCODE -ne 0) { throw 'TCN transfer failed; completed fits are preserved.' }
& 'D:\anaconda\envs\timegan\python.exe' -u 'src/verify_report_night_tcn.py'
if ($LASTEXITCODE -ne 0) { throw 'TCN verification/report failed; the LAST GAN verifier must also have passed.' }
