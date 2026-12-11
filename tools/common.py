"""Measurements and bounded, serial child processes."""
from __future__ import annotations
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]

def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2,
                    default=lambda v: sorted(v) if isinstance(v, set) else str(v)) + "\n", encoding="utf-8")

def memory():
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
            "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
            "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")]
    c = Counters(); c.cb = ctypes.sizeof(c)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    api = ctypes.WinDLL("psapi", use_last_error=True)
    api.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    if not api.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {"peak_working_set_bytes": c.PeakWorkingSetSize, "peak_commit_bytes": c.PeakPagefileUsage}

def run_stage(name, command, logs, *, env=None, cwd=None, timeout=1200):
    logs = Path(logs); logs.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter(); peak = 0; tree_peak = 0; per_process = {}
    with (logs / (name + ".log")).open("w", encoding="utf-8") as stream:
        proc = subprocess.Popen([str(v) for v in command], env=env, cwd=cwd,
                                stdout=stream, stderr=subprocess.STDOUT)
        try:
            while proc.poll() is None:
                peak = max(peak, process_peak(proc))
                children = descendants(proc.pid)
                samples = {pid: peak_by_pid(pid) for pid in [proc.pid, *children]}
                for pid, sample in samples.items(): per_process[pid] = max(per_process.get(pid, 0), sample)
                tree_peak = max(tree_peak, sum(samples.values()))
                if time.perf_counter() - start > timeout:
                    raise TimeoutError(f"{name} exceeded {timeout} seconds")
                time.sleep(.2)
            peak = max(peak, process_peak(proc))
        except BaseException:
            subprocess.run(["taskkill.exe", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
            proc.wait()
            raise
    row = {"stage": name, "seconds": time.perf_counter()-start, "exit_code": proc.returncode,
           "peak_working_set_bytes": max([peak, *per_process.values()]),
           "sampled_tree_peak_working_set_bytes": tree_peak, "process_peaks": per_process}
    save_json(logs / (name + ".json"), row)
    print(json.dumps(row), flush=True)
    if proc.returncode:
        raise RuntimeError(f"{name} failed ({proc.returncode}); see {logs / (name + '.log')}")
    return row

def process_peak(proc):
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
            "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
            "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")]
    c = Counters(); c.cb = ctypes.sizeof(c)
    api = ctypes.WinDLL("psapi", use_last_error=True)
    api.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    if api.GetProcessMemoryInfo(int(proc._handle), ctypes.byref(c), c.cb):
        return c.PeakWorkingSetSize
    return 0

def peak_by_pid(pid):
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x410, False, pid)
    if not handle: return 0
    class Process:
        _handle = handle
    try: return process_peak(Process())
    finally: kernel.CloseHandle(handle)

def descendants(pid):
    from ctypes import wintypes
    class Entry(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                    ("th32ProcessID", wintypes.DWORD), ("th32DefaultHeapID", ctypes.c_size_t),
                    ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
                    ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", wintypes.LONG),
                    ("dwFlags", wintypes.DWORD), ("szExeFile", wintypes.WCHAR * 260)]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(Entry)]
    kernel.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(Entry)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.CreateToolhelp32Snapshot(2, 0)
    if handle == ctypes.c_void_p(-1).value: return []
    entry = Entry(); entry.dwSize = ctypes.sizeof(entry); pairs = []
    try:
        ok = kernel.Process32FirstW(handle, ctypes.byref(entry))
        while ok:
            pairs.append((entry.th32ProcessID, entry.th32ParentProcessID))
            ok = kernel.Process32NextW(handle, ctypes.byref(entry))
    finally: kernel.CloseHandle(handle)
    found = {pid}
    while True:
        added = {child for child, parent in pairs if parent in found} - found
        if not added: break
        found.update(added)
    return sorted(found - {pid})
