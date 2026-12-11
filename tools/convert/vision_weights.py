"""Replace all 297 vision weights and verify the saved tensors exactly."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import memory, save_json

def main():
    p = argparse.ArgumentParser()
    for name in ("model", "source", "out", "logs"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args(); start = time.perf_counter()
    import numpy as np
    import onnx
    from onnx import numpy_helper
    import torch
    from safetensors import safe_open
    torch.set_num_threads(8)
    m = onnx.load(str(a.source))
    idx = json.loads((a.model / "model.safetensors.index.json").read_text())["weight_map"]
    keys = sorted(k for k in idx if k.startswith("visual."))
    if len(keys) != 297: raise ValueError(f"Expected 297 vision weights, got {len(keys)}")
    target = {}
    for shard in sorted({idx[k] for k in keys}):
        with safe_open(str(a.model / shard), framework="pt", device="cpu") as f:
            for key in keys:
                if idx[key] == shard: target[key] = f.get_tensor(key).float().numpy()
    tensors = {t.name: t for t in m.graph.initializer}; changed = 0
    for key, value in target.items():
        if key not in tensors or tuple(tensors[key].dims) != value.shape:
            raise ValueError(f"Missing or differently shaped vision tensor: {key}")
        changed += not np.array_equal(numpy_helper.to_array(tensors[key]), value)
        tensors[key].CopyFrom(numpy_helper.from_array(value, key))
    inv = tensors["visual.rotary_pos_emb.inv_freq"]
    dim = 2 * int(np.prod(inv.dims))
    freq = (1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))).numpy()
    inv.CopyFrom(numpy_helper.from_array(freq, inv.name))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(m, str(a.out), save_as_external_data=True, all_tensors_to_one_file=True,
                    location="vision.data", size_threshold=1024)
    del m, tensors
    read = onnx.load(str(a.out)); tensors = {t.name: t for t in read.graph.initializer}
    for key, value in target.items():
        if not np.array_equal(numpy_helper.to_array(tensors[key]), value):
            raise RuntimeError(f"Saved vision weight differs: {key}")
    assert np.array_equal(numpy_helper.to_array(tensors[inv.name]), freq)
    row = {"weights": 297, "changed": changed, "readback_exact": 297, "inv_freq_exact": True,
           "seconds": time.perf_counter()-start, "memory": memory()}
    save_json(a.logs / "vision_weights_check.json", row); print(json.dumps(row), flush=True)

if __name__ == "__main__": main()
