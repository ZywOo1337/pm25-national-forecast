param([string]$RunName = "national_gan_v2")
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONWARNINGS = "ignore::DeprecationWarning"
Push-Location $PSScriptRoot
try {
    & "D:\anaconda\envs\timegan\python.exe" src\national_gan_v2.py --run-name $RunName
    if ($LASTEXITCODE -ne 0) { throw "Tail GAN training failed: $LASTEXITCODE" }
    & "D:\anaconda\envs\timegan\python.exe" src\national_gan_v2.py --run-name national_gan_v2_no_target_loss --stage gan --seeds 42 --target-weight 0
    if ($LASTEXITCODE -ne 0) { throw "Target-loss ablation failed: $LASTEXITCODE" }
    & "D:\anaconda\envs\timegan\python.exe" src\verify_national_gan.py --run-name $RunName
    if ($LASTEXITCODE -ne 0) { throw "Tail GAN verification failed: $LASTEXITCODE" }
    & "D:\anaconda\envs\timegan\python.exe" src\verify_national_gan.py --run-name national_gan_v2_no_target_loss --generator-only
    if ($LASTEXITCODE -ne 0) { throw "Ablation verification failed: $LASTEXITCODE" }
    & "D:\anaconda\envs\timegan\python.exe" src\report_national_gan_v2.py --run-name $RunName
    if ($LASTEXITCODE -ne 0) { throw "Tail GAN report failed: $LASTEXITCODE" }
} finally { Pop-Location }
