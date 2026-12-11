"""Verify pinned official files and download the AMD vision source when needed."""
import argparse
import hashlib
import json
from pathlib import Path

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(16 << 20): h.update(chunk)
    return h.hexdigest()

def verify(folder, files):
    folder = Path(folder); bad = []
    for name, meta in files.items():
        p = folder / name
        if not p.resolve().is_relative_to(folder.resolve()):
            raise ValueError(f"Manifest path escapes its folder: {name}")
        size = meta.get("bytes", meta.get("size"))
        if not p.is_file() or (size is not None and p.stat().st_size != size) or sha256(p) != meta["sha256"]:
            bad.append(name)
    if bad: raise ValueError("Missing or checksum-mismatched files: " + ", ".join(bad))
    print(f"Verified {len(files)} files", flush=True)

def model(cfg):
    folder = Path(cfg["model_path"]); manifest = folder / "release-manifest.json"
    if manifest.is_file():
        # A complete existing checkpoint stays read-only, including HF cache metadata.
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if data.get("repo_id") != cfg["model_repo"]: raise ValueError("Wrong model repository")
        try:
            verify_model(folder, data, cfg)
            return
        except ValueError:
            # An incomplete local download is completed at the same fixed revision.
            from huggingface_hub import snapshot_download
            snapshot_download(cfg["model_repo"], revision=cfg["model_revision"], local_dir=folder)
            data = json.loads(manifest.read_text(encoding="utf-8"))
            verify_model(folder, data, cfg)
            return
    from huggingface_hub import hf_hub_download, snapshot_download
    # Fetch the manifest at the pinned revision first; default HF authentication applies.
    got = hf_hub_download(cfg["model_repo"], "release-manifest.json", revision=cfg["model_revision"])
    data = json.loads(Path(got).read_text(encoding="utf-8"))
    snapshot_download(cfg["model_repo"], revision=cfg["model_revision"], local_dir=folder)
    verify_model(folder, data, cfg)

def verify_model(folder, data, cfg):
    raw = (folder / "release-manifest.json").read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    if blob != cfg["model_manifest_git_blob"]:
        raise ValueError("Release manifest does not match the pinned revision")
    files = dict(data["files"])
    # This revision published stale manifest entries for these two files.
    # The replacements were verified against the pinned Hub blob/LFS metadata.
    for name, meta in cfg.get("model_manifest_overrides", {}).items():
        print(f"Pinned upstream manifest correction: {name}", flush=True)
        files[name] = meta
    verify(folder, files)

def parts(cfg):
    folder = Path(cfg["parts_path"])
    if not folder.exists():
        print("Parts are missing; create them with convert.ps1", flush=True); return
    data = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if (data.get("ryzen_ai_version") != "1.9.0" or data.get("reading") != "bidirectional"
            or data.get("model_revision") != cfg["model_revision"]):
        raise ValueError("Parts manifest does not match this model and runtime")
    if not {"language-npu/model.onnx", "language-npu/genai_config.json", "vision-npu/replaced.onnx"} <= data["files"].keys():
        raise ValueError("Parts manifest is missing required runtime files")
    verify(folder, data["files"])

def vision_source(cfg, destination, existing=None):
    destination = Path(destination)
    if existing:
        existing = Path(existing)
        if sha256(existing) != cfg["vision_source_sha256"]: raise ValueError("Vision source SHA256 differs")
        # Read the explicitly selected source in place; never modify it.
        return existing.resolve()
    if not destination.is_file() or sha256(destination) != cfg["vision_source_sha256"]:
        from huggingface_hub import hf_hub_download
        got = Path(hf_hub_download(cfg["vision_source_repo"], cfg["vision_source_file"],
                                 revision=cfg["vision_source_revision"], local_dir=destination.parent))
        if got.resolve() != destination.resolve():
            import shutil
            shutil.copyfile(got, destination)
    if sha256(destination) != cfg["vision_source_sha256"]: raise ValueError("Vision source SHA256 differs")
    return destination.resolve()

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--config", type=Path, required=True)
    a = p.parse_args(); cfg = json.loads(a.config.read_text(encoding="utf-8-sig"))
    model(cfg); parts(cfg)
