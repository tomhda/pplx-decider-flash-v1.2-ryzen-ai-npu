"""Export the decider language backbone with the supplied, unmodified OGA builder."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from collections import Counter
import functools
import json
from pathlib import Path
import re
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import memory, save_json

def chunked_k_quant(original, groups_per_chunk=16384):
    import numpy as np
    @functools.wraps(original)
    def wrapped(data, num_bits=4, group_size=32):
        data = np.asarray(data)
        if group_size <= 0 or data.size % group_size or data.size <= groups_per_chunk * group_size:
            return original(data, num_bits, group_size)
        groups = data.size // group_size
        rows = data.reshape(-1, group_size) if data.flags.c_contiguous else None
        result = None
        for start in range(0, groups, groups_per_chunk):
            stop = min(start + groups_per_chunk, groups)
            chunk = (rows[start:stop] if rows is not None else
                     data.flat[start * group_size:stop * group_size].reshape(-1, group_size))
            parts = original(chunk, num_bits, group_size)
            if result is None:
                result = tuple(np.empty((groups, *v.shape[1:]), dtype=v.dtype) for v in parts)
            for dest, part in zip(result, parts):
                dest[start:stop] = part
            del chunk, parts, part
        return result
    return wrapped

def inspect_graph(path):
    import onnx
    m = onnx.load(str(path), load_external_data=False)
    counts = Counter(n.op_type for n in m.graph.node)
    quant = [dict((a.name, onnx.helper.get_attribute_value(a)) for a in n.attribute)
             for n in m.graph.node if n.op_type == "MatMulNBits"]
    assert all(a.get("bits") == 4 and a.get("block_size") == 128 for a in quant)
    for op, expected in {"MatMulNBits": 248, "GroupQueryAttention": 8,
                         "LinearAttention": 24, "CausalConvWithState": 24}.items():
        if counts[op] != expected:
            raise RuntimeError(f"{op}: {counts[op]} != {expected}; counts={dict(counts)}")
    def io(v):
        t = v.type.tensor_type
        return {"name": v.name, "type": onnx.TensorProto.DataType.Name(t.elem_type),
                "shape": [d.dim_param or d.dim_value for d in t.shape.dim]}
    return {"operators": dict(counts), "inputs": [io(v) for v in m.graph.input],
            "outputs": [io(v) for v in m.graph.output]}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--builder", type=Path)
    a = p.parse_args()
    if (a.out / "model.onnx").exists() or (a.out / "export_started.json").exists():
        raise RuntimeError("Export already started here; inspect before explicitly retrying")
    save_json(a.out / "export_started.json", {"utc": datetime.now(timezone.utc).isoformat(),
                                               "arguments": vars(a).copy()})
    start = time.perf_counter()
    if a.builder is None:
        import importlib.util
        from importlib.metadata import version
        if version('onnxruntime-genai') != '0.14.1':
            raise ValueError('onnxruntime-genai 0.14.1 is required')
        a.builder = Path(importlib.util.find_spec('onnxruntime_genai').origin).parent / 'models'
    sys.path.insert(0, str(a.builder))
    import builder as B
    from builders import base
    import torch
    from transformers import Qwen3_5ForConditionalGeneration
    from safetensors import safe_open
    torch.set_num_threads(8)
    original_config = B.AutoConfig.from_pretrained
    class ConfigProxy:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            cfg = original_config(*args, **kwargs)
            cfg.architectures = ["Qwen3_5ForConditionalGeneration"]
            for c in (cfg, getattr(cfg, "text_config", None)):
                if c is None: continue
                rp = getattr(c, "rope_parameters", None)
                if rp:
                    c.rope_scaling = dict(rp)
                    for k in ("rope_theta", "partial_rotary_factor"):
                        if k in rp: setattr(c, k, rp[k])
            return cfg
    B.AutoConfig = ConfigProxy
    report = {"algorithm": "k_quant", "builder": str(a.builder)}
    pattern = re.compile(r"language_model\.(norm\.weight|layers\.\d+\.(input_layernorm|post_attention_layernorm)\.weight|layers\.\d+\.self_attn\.[qk]_norm\.weight|layers\.\d+\.linear_attn\.(A_log|norm\.weight))")
    def load_weights(self, input_path):
        index = json.loads((a.model / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        wanted = {}
        for key, shard in index.items():
            if pattern.fullmatch(key): wanted.setdefault(shard, []).append(key)
        values = {}
        # Read before loading the mmap-backed model (Windows safetensors constraint).
        for shard, keys in wanted.items():
            with safe_open(str(a.model / shard), framework="pt", device="cpu") as f:
                for key in keys: values[key] = f.get_tensor(key).float().clone()
        model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(a.model), dtype=torch.bfloat16, local_files_only=True, output_loading_info=True)
        info = {key: sorted(value) if isinstance(value, set) else value for key, value in info.items()}
        def relevant(k): return "language_model." in k and "lm_head" not in k
        missing = info.get("missing_keys", [])
        unexpected = info.get("unexpected_keys", [])
        mismatched = info.get("mismatched_keys", [])
        report["loading"] = {"missing_language": missing, "unexpected_language": unexpected,
                             "mismatched": mismatched, "all_info": info}
        save_json(a.out / "loading.json", report["loading"])
        if missing or unexpected or mismatched:
            raise RuntimeError("Language weights did not load exactly")
        params = dict(model.named_parameters())
        for key, value in values.items():
            name = "model." + key
            assert name in params and params[name].shape == value.shape, key
            params[name].data = value
        assert len(values) == 129, len(values)
        report["float32_parameters"] = {"count": len(values), "names": list(values),
            "offset_or_exp_count": 105, "direct_linear_norm_count": 24,
            "reason": "Restore float32 values before +1 or -exp for 105 parameters and preserve 24 direct linear_attn.norm weights in float32."}
        save_json(a.out / "float32_parameters.json", report["float32_parameters"])
        print(json.dumps({"float32_parameters": len(values), "missing_language": missing,
                          "unexpected_language": unexpected}), flush=True)
        return model
    base.Model.load_weights = load_weights
    extras = ["exclude_lm_head=true", "exclude_embeds=true", "int4_block_size=128",
              "int4_algo_config=k_quant"]
    options = B.parse_extra_options(extras, "dml")
    from onnxruntime.quantization.neural_compressor import weight_only
    weight_only.quant_tensor_k_quant_cpu = chunked_k_quant(weight_only.quant_tensor_k_quant_cpu)
    try:
        cache = a.out.parent / "export-cache"
        cache.mkdir(parents=True, exist_ok=True)
        B.create_model("", str(a.model), str(a.out), "int4", "dml", str(cache), **options)
        report.update(inspect_graph(a.out / "model.onnx"))
        report.update(status="complete", seconds=time.perf_counter() - start, memory=memory(),
                      folder_bytes=sum(f.stat().st_size for f in a.out.rglob("*") if f.is_file()))
        save_json(a.out / "export_summary.json", report)
        print(json.dumps({k: report[k] for k in ("status", "seconds", "memory", "folder_bytes", "operators")}), flush=True)
    except BaseException as exc:
        report.update(status="failed", error=repr(exc), seconds=time.perf_counter()-start, memory=memory())
        save_json(a.out / "export_failure.json", report)
        raise

if __name__ == "__main__": main()
