"""SDK checks and a new, repository-local conda conversion environment."""
import argparse
import importlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from common import ROOT, run_stage, save_json
from download import model, parts

def main():
    p = argparse.ArgumentParser()
    for name in ("ryzen-python", "deployment", "model-path", "parts-path"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--with-convert", action="store_true")
    p.add_argument("--full-model", action="store_true")
    a = p.parse_args()
    logs = ROOT / "logs/setup"
    required = {"torch": "torch", "transformers": "transformers", "tokenizers": "tokenizers",
                "safetensors": "safetensors", "pillow": "PIL", "numpy": "numpy", "onnx": "onnx",
                "huggingface_hub": "huggingface_hub", "onnxruntime-providers-ryzenai": "onnxruntime"}
    versions = {}; errors = []
    for package, module in required.items():
        try:
            versions[package] = metadata.version(package); importlib.import_module(module)
        except Exception as exc: errors.append(f"{package}: {exc}")
    if versions.get("onnxruntime-providers-ryzenai") != "1.9.0": errors.append("Ryzen AI provider must be 1.9.0")
    save_json(logs / "sdk.json", {"versions": versions, "errors": errors})
    if errors: raise RuntimeError("SDK dependencies missing or incompatible; leave the SDK unchanged: " + "; ".join(errors))
    cfg = json.loads((ROOT / "configs/example.json").read_text())
    cfg.update({k: str(getattr(a, k).resolve()) for k in ("ryzen_python", "deployment", "model_path", "parts_path")})
    model(cfg, full=a.with_convert or a.full_model)
    # Keep the original -WithConvert, convert.ps1 workflow free of prebuilt parts.
    parts(cfg, download=not a.with_convert)
    prefix = ROOT / ".envs/pplx-npu-convert"; python = prefix / "python.exe"
    if a.with_convert:
        started = time.perf_counter()
        conda = shutil.which("conda.exe")
        if not conda:
            conda = next((str(f) for f in (Path.home() / "miniforge3/Scripts/conda.exe",
                                         Path.home() / "miniconda3/Scripts/conda.exe") if f.is_file()), None)
        if not conda: raise RuntimeError("conda.exe not found")
        env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", KMP_BLOCKTIME="0")
        env["CONDA_PKGS_DIRS"] = str(ROOT / ".envs/conda-pkgs")
        env["PATH"] = os.pathsep.join([str(prefix), str(prefix / "Library/bin"), str(prefix / "Scripts"), env.get("PATH", "")])
        if not prefix.exists():
            run_stage("conda_create", [conda, "create", "--prefix", prefix, "--yes", "python=3.12.16", "pip"], logs, env=env)
            save_json(prefix / ".pplx-created.json", {"environment": "pplx-npu-convert"})
        if not (prefix / ".pplx-created.json").is_file():
            raise ValueError("Existing environment was not created by this setup; refusing to modify it")
        if not (prefix / ".pplx-ready.json").is_file():
            run_stage("torch_install", [python, "-m", "pip", "install", "torch==2.15.0", "torchvision==0.29.2",
                                       "--index-url", "https://download.pytorch.org/whl/cpu"], logs, env=env)
            run_stage("convert_install", [python, "-m", "pip", "install", "-r", ROOT / "environments/convert.txt"], logs, env=env)
        run_stage("pip_check", [python, "-m", "pip", "check"], logs, env=env)
        run_stage("convert_versions", [python, ROOT / "tools/check_environment.py"], logs, env=env)
        freeze = subprocess.run([str(python), "-m", "pip", "freeze"], env=env, capture_output=True, text=True, check=True)
        (logs / "installed.txt").write_text(freeze.stdout, encoding="utf-8")
        save_json(prefix / ".pplx-ready.json", {"environment": "pplx-npu-convert"})
        size = sum(f.stat().st_size for f in prefix.rglob("*") if f.is_file())
        save_json(logs / "environment.json", {"seconds": time.perf_counter()-started, "bytes": size,
                                                "environment": "pplx-npu-convert"})
        print(f"Conversion environment: {size} bytes, {time.perf_counter()-started:.1f} seconds", flush=True)
    if python.is_file(): cfg["convert_python"] = str(python)
    save_json(ROOT / "configs/local.json", cfg)
    print("Wrote configs/local.json", flush=True)

if __name__ == "__main__": main()
