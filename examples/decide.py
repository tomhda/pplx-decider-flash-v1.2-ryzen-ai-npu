"""Run a local JSON request directly with the configured SDK Python."""

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("KMP_BLOCKTIME", "0")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pplx_decider_npu import NpuDecider


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    parser.add_argument("--image", type=Path, action="append", default=[])
    parser.add_argument("--logits", action="store_true")
    parser.add_argument("--fast-prefill", action="store_true", help="Use CPU gates and marker queries")
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/local.json").read_text(encoding="utf-8-sig"))
    request = json.loads(args.request.read_text(encoding="utf-8"))
    for image in args.image:
        request.setdefault("images", []).append(str(image))
    decider = NpuDecider.from_pretrained(
        config["model_path"],
        parts=config["parts_path"],
        deployment=config["deployment"],
        fast_prefill=args.fast_prefill,
    )
    response = decider.logits([request]) if args.logits else decider.decide(request)
    print(json.dumps(response, indent=2))


if __name__ == "__main__":
    main()
