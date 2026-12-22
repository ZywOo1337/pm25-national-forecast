param([string]$RunName = ('stations_' + (Get-Date -Format 'yyyyMMdd_HHmmss')))
$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONWARNINGS = 'ignore::DeprecationWarning'
$PythonExe = 'D:\anaconda\envs\timegan\python.exe'
& $PythonExe -u (Join-Path $PSScriptRoot 'src\station_study.py') --run-name $RunName
if ($LASTEXITCODE -ne 0) { throw "Station experiment failed with exit code $LASTEXITCODE" }
& $PythonExe -u (Join-Path $PSScriptRoot 'src\report_stations.py') --run-name $RunName
if ($LASTEXITCODE -ne 0) { throw "Station report failed with exit code $LASTEXITCODE" }
& $PythonExe -u (Join-Path $PSScriptRoot 'src\verify_station_models.py') --run-name $RunName
if ($LASTEXITCODE -ne 0) { throw "Checkpoint verification failed with exit code $LASTEXITCODE" }
