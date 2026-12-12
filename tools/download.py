"""Verify the pinned checkpoint, prebuilt Ryzen AI parts and AMD vision source."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile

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

def parts_files(folder, cfg):
    data = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if (data.get("ryzen_ai_version") != "1.9.0" or data.get("reading") != "bidirectional"
            or data.get("model_revision") != cfg["model_revision"]):
        raise ValueError("Parts manifest does not match this model and runtime")
    if not {"language-npu/model.onnx", "language-npu/genai_config.json", "vision-npu/replaced.onnx"} <= data["files"].keys():
        raise ValueError("Parts manifest is missing required runtime files")
    return data["files"]


def parts(cfg, *, download=False):
    folder = Path(cfg["parts_path"]).resolve()
    if (folder / "manifest.json").is_file():
        # Locally rebuilt graphs and caches may differ from the distributed ones.
        verify(folder, parts_files(folder, cfg))
        return
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise ValueError("Missing parts manifest in a nonempty location. Choose a fresh -PartsPath.")
    if not download:
        print("Run convert.ps1 to build local parts.", flush=True)
        return

    from huggingface_hub import hf_hub_download, snapshot_download
    repo, revision = cfg["parts_repo"], cfg["parts_revision"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("The NPU parts revision must be a full commit hash")
    print(f"Downloading {repo}@{revision} to {folder}", flush=True)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".pplx-") as tmp:
        stage = Path(tmp)
        hf_hub_download(repo, "manifest.json", revision=revision, local_dir=stage)
        if sha256(stage / "manifest.json") != cfg["parts_manifest_sha256"]:
            raise ValueError("NPU parts manifest differs from the pinned release")
        files = parts_files(stage, cfg)
        documents = ["LICENSE", "LICENSE-AMD", "NOTICE"]
        snapshot_download(repo, revision=revision, local_dir=stage,
                          allow_patterns=[*files, *documents], max_workers=4)
        verify(stage, files)
        # Publish the manifest last. Never replace a user build or its contents.
        entries = ["language-npu", "vision-npu", *documents, "manifest.json"]
        folder.mkdir(exist_ok=True)
        if any(folder.iterdir()):
            raise FileExistsError(f"Parts destination changed during download: {folder}")
        moved = []
        try:
            for name in entries:
                (stage / name).rename(folder / name)
                moved.append(name)
        except BaseException:
            for name in reversed(moved):
                (folder / name).rename(stage / name)
            raise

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
    model(cfg); parts(cfg, download=True)
