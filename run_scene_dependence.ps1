$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$taskPython = 'D:\anaconda\envs\timegan\python.exe'
$taskWorkers = Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'src[/\\]scene_dependence.py' }
if ($taskWorkers) { throw 'Scene dependence is already running; inspect results/scene_dependence_v1/progress.log.' }
& $taskPython -u src/scene_dependence.py
if ($LASTEXITCODE -ne 0) { throw 'Scene training failed; completed fits and GAN checkpoints are retained.' }
& $taskPython -u src/verify_report_scene.py
if ($LASTEXITCODE -ne 0) { throw 'Scene verification failed.' }
& $taskPython -u src/report_scene_summary.py
if ($LASTEXITCODE -ne 0) { throw 'Scene judgment report failed; experiment artifacts remain available.' }
