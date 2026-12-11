"""Create relative-path runtime caches, then smoke-test trimmed parts separately."""
import argparse
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from common import memory, save_json

def main():
    p = argparse.ArgumentParser()
    p.add_argument("parts", type=Path); p.add_argument("--deployment", type=Path, required=True)
    p.add_argument("--logs", type=Path, required=True)
    p.add_argument("--model", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    from pplx_decider_npu import runtime
    try:
        if a.verify:
            from pplx_decider_npu import NpuDecider
            d = NpuDecider.from_pretrained(a.model, parts=a.parts, deployment=a.deployment)
            d.warmup()
            result = {"text_and_image_inference": "passed"}
        else:
            mutex = runtime.Mutex()
            session, device, config = runtime.npu_session(a.parts / "language-npu/model.onnx",
                                                         deployment=a.deployment)
            vision = runtime.Vision(a.parts / "vision-npu", a.deployment)
            removed = []
            for folder in (a.parts / "language-npu", a.parts / "vision-npu"):
                states = list(folder.glob("dd_metastate_*"))
                # Eager language operators do not have a fused DynamicDispatch node.
                if folder.name == "vision-npu" and not all(any(f.suffix == ext for f in states)
                                                          for ext in (".state", ".meta", ".fconst")):
                    raise RuntimeError("Vision session did not write compiled runtime state")
                if states:
                    for f in (folder / "cache").glob("*.const"):
                        removed.append(f.relative_to(a.parts).as_posix()); f.unlink()
            result = {"providers": session.get_providers(), "removed_cache_constants": len(removed)}
        result["memory"] = memory()
        save_json(a.logs / ("verify.json" if a.verify else "first_sessions_result.json"), result)
        print(json.dumps(result), flush=True)
        runtime.leave(0)
    except BaseException:
        traceback.print_exc(); runtime.leave(1)

if __name__ == "__main__": main()
