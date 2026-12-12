"""Install just the graph and weight descriptor for experimental partial fusion."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from check_paths import scan
from common import ROOT
from download import sha256

sys.path.insert(0, str(ROOT / "src"))
from pplx_decider_npu.fusion import check_graph, DESCRIPTOR, GRAPH

SHARED = ("model.bin", "model.onnx.data", "cache/txn_bins.zip")


def installed(root):
    folder = root / "language-npu"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    present = [(folder / name).is_file() for name in (GRAPH, DESCRIPTOR)]
    listed = [f"language-npu/{name}" in files for name in (GRAPH, DESCRIPTOR)]
    if present != listed or any(present) != all(present):
        raise ValueError("Incomplete partial fusion installation")
    if not all(f"language-npu/{name}" in files for name in SHARED):
        raise ValueError("Missing shared language assets in parts manifest")
    if check_graph(folder / "model.onnx"):
        raise ValueError("Expected standard parts as the base")
    if all(present) and not check_graph(folder / GRAPH):
        raise ValueError("Invalid installed partial fusion graph")
    return all(present)


def install(root, candidate):
    import onnx
    if installed(root):
        raise FileExistsError("Partial fusion is already installed")
    folder = root / "language-npu"
    if not check_graph(candidate / "model.onnx"):
        raise ValueError("Missing partial fusion boundaries")
    def config(path):
        return json.loads((path / "genai_config.json").read_text(encoding="utf-8"))
    if config(folder) != config(candidate):
        raise ValueError("Different language configuration")
    for filename in SHARED:
        if sha256(folder / filename) != sha256(candidate / filename):
            raise ValueError(f"Cannot share different {filename}")
    graph = onnx.load(str(candidate / "model.onnx"), load_external_data=False).graph
    locations = {e.value for t in graph.initializer for e in t.external_data if e.key == "location"}
    if locations != {"model.onnx.data"} or b"model.bin" not in (candidate / "model.pb.bin").read_bytes():
        raise ValueError("Unexpected external weight references")

    manifest = root / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    # Keep the verified manifest and original files intact until both new files are ready.
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        for src, dest in (("model.onnx", GRAPH), ("model.pb.bin", DESCRIPTOR)):
            path = stage / dest
            path.write_bytes((candidate / src).read_bytes())
            with path.open("rb") as f:
                if scan(f, []):
                    raise ValueError(f"Non-portable path in {src}")
            data["files"][f"language-npu/{dest}"] = {"size": path.stat().st_size, "sha256": sha256(path)}
        (stage / manifest.name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        added = []
        try:
            for name in (DESCRIPTOR, GRAPH):
                (stage / name).rename(folder / name)
                added.append(folder / name)
            (stage / manifest.name).replace(manifest)
        except BaseException:
            for path in added:
                path.unlink()
            raise
