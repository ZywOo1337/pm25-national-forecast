param([ValidateSet('all','air','era','assemble')][string]$Stage = 'all')
$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$PythonExe = 'D:\anaconda\python.exe'
& $PythonExe -u (Join-Path $PSScriptRoot 'src\preprocess_raw.py') --stage $Stage
if ($LASTEXITCODE -ne 0) { throw "Preprocessing failed with exit code $LASTEXITCODE" }
