$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$taskPython = 'D:\anaconda\envs\timegan\python.exe'
$taskWorkers = Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'src[/\\]regional_generation_v2.py|src[/\\]pure_monitor_oof.py|src[/\\]regional_gate_dose.py' }
if ($taskWorkers) { throw 'Regional generation is already running. Inspect results/regional_generation_v2/progress.log.' }
& $taskPython -u src/pure_monitor_oof.py
if ($LASTEXITCODE -ne 0) { throw 'Pure-monitor OOF failed; old meteorology OOF must not be substituted.' }
& $taskPython -u src/regional_generation_v2.py --stage all
if ($LASTEXITCODE -ne 0) { throw 'Training failed; completed models and GAN checkpoints are retained.' }
& $taskPython -u src/verify_report_regional_generation_v2.py
if ($LASTEXITCODE -ne 0) { throw 'Verification failed; inspect results/regional_generation_v2/verification.log.' }
& $taskPython -u src/regional_gate_dose.py
if ($LASTEXITCODE -ne 0) { throw 'Matched-dose ablation failed; inspect results/regional_gate_dose_v1/progress.log.' }
& $taskPython -u src/report_regional_final.py
if ($LASTEXITCODE -ne 0) { throw 'Joint report failed; all completed experiment artifacts are retained.' }
