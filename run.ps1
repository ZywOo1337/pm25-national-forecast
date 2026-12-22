param(
    [string]$RunName = ('pilot_' + (Get-Date -Format 'yyyyMMdd_HHmmss')),
    [int]$GanEpochs = 80
)
$ErrorActionPreference = 'Stop'
$taskPython = 'D:\anaconda\envs\timegan\python.exe'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
& $taskPython -m unittest discover -s src -p test_protocol.py -v
if ($LASTEXITCODE -ne 0) { throw 'Protocol tests failed.' }
& $taskPython -u src\run_experiments.py --with-gan --gan-epochs $GanEpochs --seeds 42 123 2026 --run-name $RunName 2>&1 | Tee-Object -FilePath (Join-Path 'results' ($RunName + '.log'))
if ($LASTEXITCODE -ne 0) { throw 'Experiment failed; inspect the run log.' }
& $taskPython src\report_results.py --run-name $RunName
if ($LASTEXITCODE -ne 0) { throw 'Report verification failed.' }
