param([string]$RunName = "national_gan_v1")
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONWARNINGS = "ignore::DeprecationWarning"
Push-Location $PSScriptRoot
try {
    & "D:\anaconda\envs\timegan\python.exe" src\national_gan.py --run-name $RunName --stage all
    if ($LASTEXITCODE -ne 0) { throw "GAN study failed: $LASTEXITCODE" }
    & "D:\anaconda\envs\timegan\python.exe" src\verify_national_gan.py --run-name $RunName
    if ($LASTEXITCODE -ne 0) { throw "GAN verification failed: $LASTEXITCODE" }
    & "D:\anaconda\envs\timegan\python.exe" src\report_national_gan.py --run-name $RunName
    if ($LASTEXITCODE -ne 0) { throw "GAN report failed: $LASTEXITCODE" }
} finally { Pop-Location }
