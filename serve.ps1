# Start one SDK Python process; Ctrl-C stops its entire process tree.
param([string]$Config = (Join-Path $PSScriptRoot 'configs\local.json'),
      [string]$PartsPath, [switch]$StandardAttention, [switch]$PartialFusion, [switch]$FastPrefill,
      [ValidateRange(1, 2097152)][int]$MaxPixels)
$ErrorActionPreference = 'Stop'
if ($FastPrefill -and ($StandardAttention -or $PartialFusion)) {
    throw '-FastPrefill requires tiled attention and the standard NPU graph.'
}
if (-not (Test-Path -LiteralPath $Config -PathType Leaf)) { throw 'Missing configuration; run setup.ps1 first.' }
$local = Get-Content -LiteralPath $Config -Raw -Encoding UTF8 | ConvertFrom-Json
if ($local.ryzen_ai_version -ne '1.9.0') { throw 'Ryzen AI 1.9.0 is required; run setup.ps1 first.' }
foreach ($entry in @('ryzen_python', 'deployment', 'model_path')) {
    if (-not $local.$entry -or -not (Test-Path -LiteralPath $local.$entry)) {
        throw "Missing or invalid $entry; run setup.ps1 first."
    }
}
if (-not $PartsPath) { $PartsPath = $local.parts_path }
if (-not $PartsPath) { throw 'Missing parts_path; run convert.ps1.' }
$PartsPath = (Resolve-Path -LiteralPath $PartsPath).ProviderPath
foreach ($part in @('language-npu\model.onnx', 'vision-npu\replaced.onnx')) {
    if (-not (Test-Path -LiteralPath (Join-Path $PartsPath $part) -PathType Leaf)) {
        throw "Missing $part; run convert.ps1."
    }
}
$env:PYTHONUTF8 = '1'; $env:PYTHONDONTWRITEBYTECODE = '1'; $env:KMP_BLOCKTIME = '0'
$env:PYTHONPATH = Join-Path $PSScriptRoot 'src'
$portNumber = 8742
if ($env:PORT) { $portNumber = [int]$env:PORT }
$child = $null
if (-not ('PplxConsoleStop' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.Diagnostics;
using System.Runtime.InteropServices;
public static class PplxConsoleStop {
    private delegate bool Handler(uint code);
    [DllImport("kernel32.dll", SetLastError=true)]
    private static extern bool SetConsoleCtrlHandler(Handler handler, bool add);
    private static readonly Handler Callback = Stop;
    private static int child;
    public static volatile bool WasCancelled;
    public static void Register(int pid) {
        child = pid; WasCancelled = false;
        SetConsoleCtrlHandler(null, false);
        if (!SetConsoleCtrlHandler(Callback, true)) throw new System.ComponentModel.Win32Exception();
    }
    public static void Unregister() { SetConsoleCtrlHandler(Callback, false); }
    private static bool Stop(uint code) {
        if (code != 0 && code != 1 && code != 2) return false;
        WasCancelled = true;
        try {
            var info = new ProcessStartInfo("taskkill.exe", "/PID " + child + " /T /F");
            info.UseShellExecute = false; info.CreateNoWindow = true;
            info.WindowStyle = ProcessWindowStyle.Hidden;
            info.RedirectStandardOutput = true; info.RedirectStandardError = true;
            using (var process = Process.Start(info)) { process.WaitForExit(5000); }
        } catch { }
        return true;
    }
}
'@
}
$oldAsync = $env:RYZENAI_EP_ASYNC
try {
    $arguments = @('-B', '-m', 'pplx_decider_npu.server', '--config', "`"$Config`"", '--port', $portNumber,
                   '--parts', "`"$PartsPath`"")
    if ($StandardAttention) { $arguments += '--standard-attention' }
    if ($FastPrefill) { $arguments += '--fast-prefill' }
    if ($PartialFusion) {
        $env:RYZENAI_EP_ASYNC = '0'
        $arguments += '--partial-fusion'
    }
    if ($PSBoundParameters.ContainsKey('MaxPixels')) { $arguments += @('--max-pixels', $MaxPixels) }
    $child = Start-Process -FilePath $local.ryzen_python -ArgumentList $arguments -NoNewWindow -PassThru
    $env:RYZENAI_EP_ASYNC = $oldAsync
    [PplxConsoleStop]::Register($child.Id)
    while (-not $child.HasExited) { Start-Sleep -Milliseconds 250 }
    if ($child.ExitCode -ne 0 -and -not [PplxConsoleStop]::WasCancelled) { throw "Server exited ($($child.ExitCode))" }
} finally {
    $env:RYZENAI_EP_ASYNC = $oldAsync
    [PplxConsoleStop]::Unregister()
    if ($child -and -not $child.HasExited) { & taskkill.exe /PID $child.Id /T /F 2>&1 | Out-Null }
}
