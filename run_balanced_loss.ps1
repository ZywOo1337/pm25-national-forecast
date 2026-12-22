$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$taskPython = 'D:\anaconda\envs\timegan\python.exe'
$taskWorkers = Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'src[/\\](balanced_loss|finish_balanced_loss|verify_report_balanced_loss|balanced_mix|report_balanced_summary)\.py' }
if ($taskWorkers) { throw 'Balanced loss is already running; inspect results/balanced_loss_v1/progress.log.' }
& $taskPython -u src/test_balanced_loss.py
if ($LASTEXITCODE -ne 0) { throw 'Balanced loss mathematical tests failed.' }
& $taskPython -u src/balanced_loss.py
if ($LASTEXITCODE -ne 0) { throw 'Balanced loss training failed; completed fits retained.' }
& $taskPython -u src/verify_report_balanced_loss.py
if ($LASTEXITCODE -ne 0) { throw 'Balanced loss verification or reporting failed.' }
& $taskPython -u src/balanced_mix.py
if ($LASTEXITCODE -ne 0) { throw 'Validation-only prediction mixture failed.' }
& $taskPython -u src/report_balanced_summary.py
if ($LASTEXITCODE -ne 0) { throw 'Balanced loss stage summary failed.' }
