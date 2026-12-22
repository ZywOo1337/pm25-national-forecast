param(
    [ValidateSet('verify-only','all','air','audit','tensor')][string]$Stage='verify-only',
    [string]$TrustedProcessedManifest
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONWARNINGS='ignore::DeprecationWarning'
$taskArguments = @('-B','-u','src/safe_national_preprocess.py','--stage',$Stage)
if ($TrustedProcessedManifest) {
    $taskArguments += @('--trusted-processed-manifest',$TrustedProcessedManifest)
}
& 'D:\anaconda\envs\timegan\python.exe' @taskArguments
if ($LASTEXITCODE -ne 0) { throw "National preprocessing guard rejected or failed: $LASTEXITCODE; inspect results/experiment_audit_v1/preprocess_guard." }
