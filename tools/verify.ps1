param(
    [ValidateSet('Debug', 'Release')]
    [string]$Configuration = 'Debug'
)

$ErrorActionPreference = 'Stop'
$python = (Get-Command python -ErrorAction Stop).Source
& $python (Join-Path $PSScriptRoot 'verify.py') --configuration $Configuration
if ($LASTEXITCODE -ne 0) {
    throw "SDK verification failed with exit code $LASTEXITCODE"
}
