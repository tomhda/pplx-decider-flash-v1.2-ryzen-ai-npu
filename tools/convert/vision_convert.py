"""Fuse the replaced vision weights for Ryzen AI 1.9.0."""
import argparse
from collections import Counter
import os
from pathlib import Path
import sys
import tempfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import run_stage, save_json
from vision_graph import add_copy_padding, fix_interpolation

def main():
    p = argparse.ArgumentParser()
    for name in ("python", "deployment", "input", "output", "logs"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args(); out = a.output.resolve(); out.mkdir(parents=True)
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).parent / "rai_patch190"),
               PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    env["PATH"] = os.pathsep.join([str(a.python.parent), str(a.deployment), env.get("PATH", "")])
    env["RYZEN_AI_INSTALLATION_PATH"] = str(a.deployment.resolve().parent)
    cmd = [a.python.parent / "onnx_utils.exe", "optimize", "--input-model", a.input.resolve(),
           "--output-model", out / "replaced.onnx", "vit", "--model-type", "qwen3.5", "--arch", "aie2p"]
    with tempfile.TemporaryDirectory(prefix="vision-convert-", dir=out.parent) as work:
        run_stage("onnx_utils", cmd, a.logs, env=env, cwd=work)
    model = out / "replaced.onnx"
    fixed = fix_interpolation(model); gathers = add_copy_padding(model)
    import onnx
    graph = onnx.load(str(model), load_external_data=False)
    ops = Counter(n.domain + "::" + n.op_type for n in graph.graph.node)
    if ops["com.ryzenai::DynamicDispatch"] != 1 or gathers != 4:
        raise RuntimeError(f"Vision fusion or copy padding failed: {dict(ops)}, {gathers}")
    save_json(a.logs / "vision_graph.json", {"operators": dict(ops), "copy_gathers": gathers,
                                            "interpolation_fixes": fixed})

if __name__ == "__main__": main()
