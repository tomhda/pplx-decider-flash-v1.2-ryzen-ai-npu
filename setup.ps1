# Verify the SDK and checkpoint; optionally create the isolated conversion environment.
param(
    [string]$RyzenPython = (Join-Path $env:ProgramFiles 'RyzenAI\ryzen-ai-1.9.0\Scripts\python.exe'),
    [string]$Deployment = (Join-Path $env:ProgramFiles 'RyzenAI\1.9.0\deployment'),
    [string]$ModelPath = (Join-Path $PSScriptRoot 'models\pplx-decider-flash-v1.2'),
    [string]$PartsPath = (Join-Path $PSScriptRoot 'parts'),
    [switch]$WithConvert
)
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:KMP_BLOCKTIME = '0'
if (-not (Test-Path -LiteralPath $RyzenPython -PathType Leaf)) { throw 'Ryzen AI venv Python not found; pass -RyzenPython.' }
if (-not (Test-Path -LiteralPath (Join-Path $Deployment 'onnxruntime_providers_ryzenai.dll'))) { throw 'Ryzen AI deployment not found; pass -Deployment.' }
$options = @((Join-Path $PSScriptRoot 'tools\setup.py'), '--ryzen-python', $RyzenPython,
    '--deployment', $Deployment, '--model-path', $ModelPath, '--parts-path', $PartsPath)
if ($WithConvert) { $options += '--with-convert' }
& $RyzenPython -B @options
if ($LASTEXITCODE -ne 0) { throw "Setup failed ($LASTEXITCODE)" }
