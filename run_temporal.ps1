param(
    [string]$RunName = ('temporal_' + (Get-Date -Format 'yyyyMMdd_HHmmss')),
    [int]$MaxEpochs = 80
)
$ErrorActionPreference = 'Stop'
$taskPython = 'D:\anaconda\envs\timegan\python.exe'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONWARNINGS = 'ignore::DeprecationWarning'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
& $taskPython -m unittest discover -s src -p 'test_*.py' -v
if ($LASTEXITCODE -ne 0) { throw 'Protocol tests failed.' }
& $taskPython -u src\temporal_study.py --run-name $RunName --years 2020 2021 2022 --seeds 42 123 2026 --max-epochs $MaxEpochs 2>&1 | Tee-Object -FilePath (Join-Path 'results' ($RunName + '.log'))
if ($LASTEXITCODE -ne 0) { throw 'Training failed; inspect the run log.' }
& $taskPython src\report_temporal.py --run-name $RunName
if ($LASTEXITCODE -ne 0) { throw 'Result verification failed.' }
