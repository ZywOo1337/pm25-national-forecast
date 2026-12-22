$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$taskPython = 'D:\anaconda\envs\timegan\python.exe'
$taskWorkers = Get-CimInstance Win32_Process | Where-Object {
    $_.Name -eq 'python.exe' -and $_.CommandLine -match 'src[/\\](run_label_attribution_pipeline|label_attribution|verify_report_label_attribution)\.py'
}
if ($taskWorkers) { throw 'Label attribution pipeline is already running; inspect results/label_attribution_v1/progress.log.' }
& $taskPython -B -u src/run_label_attribution_pipeline.py
if ($LASTEXITCODE -ne 0) { throw 'Attribution step failed; retained checkpoints and logs are available for review.' }
