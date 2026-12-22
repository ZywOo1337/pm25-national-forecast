param([string]$RunName = "national_matched_v1", [switch]$Resume)
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONWARNINGS = "ignore::DeprecationWarning"
Push-Location $PSScriptRoot
try {
    $trainArgs = @('src\national_matched_train.py', '--run-name', $RunName)
    if ($Resume) { $trainArgs += '--resume' }
    & "D:\anaconda\envs\timegan\python.exe" @trainArgs
    if ($LASTEXITCODE -ne 0) { throw "National matched training failed: $LASTEXITCODE" }
    & "D:\anaconda\envs\timegan\python.exe" src\verify_national_matched_models.py --run-name $RunName
    if ($LASTEXITCODE -ne 0) { throw "National matched verification failed: $LASTEXITCODE" }
} finally { Pop-Location }
