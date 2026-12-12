# Rebuild portable parts from the pinned official checkpoint.
param([string]$Out,
      [string]$Config = (Join-Path $PSScriptRoot 'configs\local.json'),
      [string]$Builder, [string]$ConvertPython, [string]$RyzenPython,
      [string]$Deployment, [string]$ModelPath, [string]$VisionSource,
      [switch]$PartialFusion, [string]$LanguageExport)
$ErrorActionPreference = 'Stop'
$local = Get-Content -LiteralPath $Config -Raw -Encoding UTF8 | ConvertFrom-Json
if (-not $Out) { $Out = $local.parts_path }
if (-not $Out) { $Out = Join-Path $PSScriptRoot 'parts' }
if ((Test-Path -LiteralPath $Out) -and -not $PartialFusion) { throw 'Parts already exist. Pass -Out <new folder> for a new build.' }
if (-not $ConvertPython) { $ConvertPython = $local.convert_python }
if (-not $ConvertPython -or -not (Test-Path -LiteralPath $ConvertPython)) { throw 'Run setup.ps1 -WithConvert first.' }
$env:PYTHONUTF8 = '1'; $env:PYTHONDONTWRITEBYTECODE = '1'; $env:KMP_BLOCKTIME = '0'
$prefix = Split-Path $ConvertPython
$env:PATH = "$prefix;$prefix\Library\bin;$prefix\Scripts;$env:PATH"
$options = @((Join-Path $PSScriptRoot 'tools\convert_pipeline.py'), '--config', $Config, '--out', $Out,
             '--convert-python', $ConvertPython)
if ($PartialFusion) { $options += '--partial-fusion' }
foreach ($entry in @(@('builder', $Builder), @('ryzen-python', $RyzenPython), @('deployment', $Deployment),
                     @('model-path', $ModelPath), @('vision-source', $VisionSource), @('language-export', $LanguageExport))) {
    if ($entry[1]) { $options += @("--$($entry[0])", $entry[1]) }
}
& $ConvertPython -B @options
if ($LASTEXITCODE -ne 0) { throw "Conversion failed ($LASTEXITCODE)" }
