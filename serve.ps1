# Start one SDK Python process; Ctrl-C stops its entire process tree.
param([string]$Config = (Join-Path $PSScriptRoot 'configs\local.json'))
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $Config -PathType Leaf)) { throw 'Missing configuration; run setup.ps1 first.' }
$local = Get-Content -LiteralPath $Config -Raw -Encoding UTF8 | ConvertFrom-Json
if ($local.ryzen_ai_version -ne '1.9.0') { throw 'Ryzen AI 1.9.0 is required; run setup.ps1 first.' }
foreach ($entry in @('ryzen_python', 'deployment', 'model_path')) {
    if (-not $local.$entry -or -not (Test-Path -LiteralPath $local.$entry)) {
        throw "Missing or invalid $entry; run setup.ps1 first."
    }
}
if (-not $local.parts_path) { throw 'Missing parts_path; run convert.ps1.' }
foreach ($part in @('language-npu\model.onnx', 'vision-npu\replaced.onnx')) {
    if (-not (Test-Path -LiteralPath (Join-Path $local.parts_path $part) -PathType Leaf)) {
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
try {
    $arguments = @('-B', '-m', 'pplx_decider_npu.server', '--config', "`"$Config`"", '--port', $portNumber)
    $child = Start-Process -FilePath $local.ryzen_python -ArgumentList $arguments -NoNewWindow -PassThru
    [PplxConsoleStop]::Register($child.Id)
    while (-not $child.HasExited) { Start-Sleep -Milliseconds 250 }
    if ($child.ExitCode -ne 0 -and -not [PplxConsoleStop]::WasCancelled) { throw "Server exited ($($child.ExitCode))" }
} finally {
    [PplxConsoleStop]::Unregister()
    if ($child -and -not $child.HasExited) { & taskkill.exe /PID $child.Id /T /F 2>&1 | Out-Null }
}
