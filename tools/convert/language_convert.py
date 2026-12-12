"""Convert the hidden-only language backbone with process-local SDK fixes."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import run_stage, save_json
from make_bidir import rewrite

def main():
    p = argparse.ArgumentParser()
    for name in ("python", "deployment", "input", "output", "logs"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--partial-fusion", action="store_true")
    a = p.parse_args()
    out = a.output.resolve()
    if not any("qwen3_5" in part.lower() for part in out.parts[-4:]):
        raise ValueError("qwen3_5 is required in the last four output path components")
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).parent / "rai_patch190"),
               PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    env["PATH"] = os.pathsep.join([str(a.python.parent), str(a.deployment), env.get("PATH", "")])
    env["RYZEN_AI_INSTALLATION_PATH"] = str(a.deployment.resolve().parent)
    cmd = [a.python.parent / "model_generate.exe", "--npu", "--eager", "--input", a.input.resolve(),
           "--output", out, "--extra_options", "exclude=gqo", "no_prune_logits", "max_seq_len=4096"]
    if a.partial_fusion:
        cmd.append("flexible_fusion")
    cmd.append("-v")
    with tempfile.TemporaryDirectory(prefix="language-convert-", dir=out.parent) as work:
        run_stage("model_generate", cmd, a.logs, env=env, cwd=work)
    import onnx
    m = onnx.load(str(out / "model.onnx"), load_external_data=False)
    counts = Counter(n.op_type for n in m.graph.node)
    rai = Counter(n.op_type for n in m.graph.node if n.domain == "com.ryzenai")
    if not rai or any(counts[n] for n in ("GQO", "If", "DynamicDispatch")):
        raise RuntimeError(f"Conversion graph is not eager hidden-only: {dict(counts)}")
    if rai["LinearAttention"] != 24 or rai["MatMulNBitsBf"] == 0:
        raise RuntimeError(f"NPU language operators missing: {dict(rai)}")
    if "hidden_states" not in {v.name for v in m.graph.output}:
        raise RuntimeError("hidden_states output missing")
    changed = rewrite(out / "model.onnx")
    if a.partial_fusion:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
        from pplx_decider_npu.fusion import check_graph
        if not check_graph(out / "model.onnx"):
            raise RuntimeError("Ryzen AI did not generate the requested fusion boundaries")
    save_json(a.logs / "language_graph.json", {"ryzenai_ops": dict(rai), "operators": dict(counts),
                                               "bidirectional_attention": changed})
    print(json.dumps({"ryzenai_ops": dict(rai), "bidirectional_attention": changed}), flush=True)

if __name__ == "__main__": main()
