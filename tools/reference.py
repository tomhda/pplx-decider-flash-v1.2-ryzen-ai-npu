"""Run the official CPU BF16 Decider once over a JSON request array."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from common import memory, save_json

def load_bf16(checkpoint, max_length=4096):
    import torch
    sys.path.insert(0, str(Path(checkpoint) / "source/src"))
    import pplx_decider.model as official
    original_model, original_torch = official.Qwen3_5Model, official.torch
    class ModelProxy:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            kwargs["dtype"] = torch.bfloat16
            return original_model.from_pretrained(*args, **kwargs)
    class NNProxy:
        def __getattr__(self, key): return getattr(torch.nn, key)
        def Linear(self, *args, **kwargs):
            kwargs["dtype"] = torch.bfloat16
            return torch.nn.Linear(*args, **kwargs)
    class TorchProxy:
        nn = NNProxy()
        def __getattr__(self, key): return getattr(torch, key)
    try:
        official.Qwen3_5Model, official.torch = ModelProxy, TorchProxy()
        decider = official.Decider.from_pretrained(checkpoint, device="cpu", max_length=max_length, cpu_threads=8)
    finally: official.Qwen3_5Model, official.torch = original_model, original_torch
    assert all(p.dtype == torch.bfloat16 for p in decider.backbone.parameters())
    assert decider.readout.weight.dtype == torch.bfloat16
    # Keep each split sequence unpadded, avoiding a second source of numerical differences.
    decider.batch_tokens = 1
    return decider

def main():
    p = argparse.ArgumentParser(); p.add_argument("--model", type=Path, required=True)
    p.add_argument("--requests", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(); os.environ["KMP_BLOCKTIME"] = "0"; sys.dont_write_bytecode = True
    start = time.perf_counter()
    d = load_bf16(a.model); loaded = time.perf_counter()-start
    requests = json.loads(a.requests.read_text(encoding="utf-8")); rows = []
    for request in requests:
        start = time.perf_counter(); response = d.decide(request)
        rows.append({"response": response, "seconds": time.perf_counter()-start})
        save_json(a.out / "result.json", {"load_seconds": loaded, "requests": rows, "memory": memory()})
    print(json.dumps({"requests": len(rows), "load_seconds": loaded, "memory": memory()}), flush=True)

if __name__ == "__main__": main()
