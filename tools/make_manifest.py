"""Write checksums and fixed conversion provenance for portable parts."""
import argparse
import json
from pathlib import Path
from download import sha256

def main():
    p = argparse.ArgumentParser(); p.add_argument("folder", type=Path)
    a = p.parse_args(); root = a.folder
    config = json.loads((Path(__file__).resolve().parents[1] / "configs/example.json").read_text())
    files = {f.relative_to(root).as_posix(): {"size": f.stat().st_size, "sha256": sha256(f)}
             for f in sorted(root.rglob("*")) if f.is_file() and f.name != "manifest.json"}
    data = {k: config[k] for k in ("ryzen_ai_version", "model_repo", "model_revision", "vision_source_repo",
                                   "vision_source_revision", "vision_source_sha256")}
    data.update(reading="bidirectional", max_length=4096,
                quantization={"bits": 4, "block_size": 128, "algorithm": "k_quant",
                              "exclude_lm_head": True, "float32_constants": 129}, files=files)
    (root / "manifest.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Manifest: {len(files)} files, {sum(v['size'] for v in files.values())} bytes", flush=True)

if __name__ == "__main__": main()
