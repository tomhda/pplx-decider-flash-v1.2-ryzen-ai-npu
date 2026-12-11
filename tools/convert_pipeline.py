"""Run one complete conversion in order and record stage measurements."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
from common import ROOT, run_stage, save_json
from download import vision_source

def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True); p.add_argument("--builder", type=Path)
    p.add_argument("--vision-source", type=Path)
    for name in ("convert-python", "ryzen-python", "deployment", "model-path"):
        p.add_argument("--" + name, type=Path)
    a = p.parse_args(); cfg = json.loads(a.config.read_text(encoding="utf-8-sig"))
    for name in ("convert_python", "ryzen_python", "deployment", "model_path"):
        if getattr(a, name) is not None: cfg[name] = str(getattr(a, name).resolve())
    out = a.out.resolve()
    if out.exists(): raise ValueError("Output already exists; choose a new -Out")
    out.mkdir(parents=True)
    logs = ROOT / "logs" / ("convert-" + time.strftime("%Y%m%d-%H%M%S")); logs.mkdir(parents=True)
    work = out / "source/qwen3_5"; work.mkdir(parents=True)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", KMP_BLOCKTIME="0")
    sdk = Path(cfg["ryzen_python"]); convert = Path(cfg["convert_python"])
    env["PATH"] = os.pathsep.join([str(convert.parent), str(convert.parent / "Library/bin"),
                                  str(convert.parent / "Scripts"), env.get("PATH", "")])
    stage_rows = []; started = time.perf_counter()
    def step(name, script, args, python=convert, timeout=1200):
        stage_rows.append(run_stage(name, [python, "-B", ROOT / script, *args], logs, env=env, timeout=timeout))
        save_json(logs / "stages.json", stage_rows)
    try:
        source = vision_source(cfg, work / "vision.onnx", a.vision_source)
        args = ["--model", cfg["model_path"], "--out", work / "export"]
        if a.builder: args += ["--builder", a.builder]
        step("export", "tools/convert/export_oga.py", args)
        for name in ("loading.json", "float32_parameters.json", "export_summary.json"):
            shutil.copyfile(work / "export" / name, logs / ("export_" + name))
        shared = ["--python", sdk, "--deployment", cfg["deployment"], "--logs", logs]
        step("language", "tools/convert/language_convert.py",
             [*shared, "--input", work / "export", "--output", work / "language-npu"])
        shutil.move(str(work / "language-npu"), out / "language-npu")
        step("vision_weights", "tools/convert/vision_weights.py", ["--model", cfg["model_path"],
             "--source", source, "--out", work / "replaced/vision.onnx", "--logs", logs])
        step("vision", "tools/convert/vision_convert.py", [*shared, "--input", work / "replaced/vision.onnx",
                                                           "--output", out / "vision-npu"])
        cache = [out, "--deployment", cfg["deployment"], "--logs", logs]
        step("first_sessions", "tools/convert/language_cache.py", cache, sdk)
        step("trim", "tools/convert/trim_parts.py", [out])
        step("verify_trimmed", "tools/convert/language_cache.py",
             [*cache, "--model", cfg["model_path"], "--verify"], sdk)
        source_dir = (out / "source").resolve()
        if not source_dir.is_relative_to(out): raise ValueError("Temporary source escapes output")
        shutil.rmtree(source_dir)
        step("paths", "tools/check_paths.py", [out])
        step("manifest", "tools/make_manifest.py", [out])
        files = [f for f in out.rglob("*") if f.is_file()]
        save_json(logs / "summary.json", {"status": "complete", "seconds": time.perf_counter()-started,
                  "files": len(files), "bytes": sum(f.stat().st_size for f in files), "stages": stage_rows})
    except BaseException as exc:
        save_json(logs / "summary.json", {"status": "failed", "error": repr(exc),
                  "seconds": time.perf_counter()-started, "stages": stage_rows})
        raise
    print(f"Parts ready: {out}; logs: {logs}", flush=True)

if __name__ == "__main__": main()
