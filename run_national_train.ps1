param(
    [string]$RunName = "national_lstm_v2",
    [int]$Epochs = 30,
    [int[]]$Seeds = @(42)
)
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
Push-Location $PSScriptRoot
try {
    & "D:\anaconda\envs\timegan\python.exe" src\national_train.py --run-name $RunName --epochs $Epochs --seeds @Seeds
    if ($LASTEXITCODE -ne 0) { throw "National training failed: $LASTEXITCODE" }
    & "D:\anaconda\envs\timegan\python.exe" src\verify_national_models.py --run-name $RunName
    if ($LASTEXITCODE -ne 0) { throw "National checkpoint verification failed: $LASTEXITCODE" }
    & "D:\anaconda\envs\timegan\python.exe" src\report_national_train.py --run-name $RunName
    if ($LASTEXITCODE -ne 0) { throw "National reporting failed: $LASTEXITCODE" }
} finally { Pop-Location }
