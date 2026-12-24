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

INDEX = "model.safetensors.index.json"
MANIFEST = "release-manifest.json"


def model_files(folder, cfg):
    raw = (folder / MANIFEST).read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    if blob != cfg["model_manifest_git_blob"]:
        raise ValueError("Release manifest does not match the pinned revision")
    data = json.loads(raw)
    if data.get("repo_id") != cfg["model_repo"]:
        raise ValueError("Wrong model repository")
    # README.md and tokenizer.json have stale upstream manifest entries.
    return {**data["files"], **cfg.get("model_manifest_overrides", {})}


def runtime_assets(files):
    # The NPU graphs already contain the backbone and vision weights.
    return {name: meta for name, meta in files.items()
            if name != INDEX and not re.fullmatch(r"model-\d+-of-\d+\.safetensors", name)}


def model(cfg, *, full=False):
    folder = Path(cfg["model_path"]).resolve()
    index = folder / INDEX
    if folder.is_dir() and (folder / MANIFEST).is_file():
        files = model_files(folder, cfg)
        # An explicitly selected full checkpoint remains usable offline.
        if index.is_file() and sha256(index) == files[INDEX]["sha256"]:
            try:
                verify(folder, files)
                return
            except ValueError:
                if not full:
                    raise ValueError("Incomplete full checkpoint. Use -FullModel to repair it "
                                     "or select an empty -ModelPath.") from None
        elif not full:
            verify(folder, {**runtime_assets(files), **cfg["runtime_files"]})
            return
    if full:
        compact_index = cfg.get("runtime_files", {}).get(INDEX, {}).get("sha256")
        if (folder / "model.safetensors").exists() or (
                compact_index and index.is_file() and sha256(index) == compact_index):
            raise ValueError("This is an inference-only folder. Choose another -ModelPath for the full model.")
        from huggingface_hub import snapshot_download
        snapshot_download(cfg["model_repo"], revision=cfg["model_revision"], local_dir=folder)
        verify(folder, model_files(folder, cfg))
        return

    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise ValueError("Choose an empty -ModelPath for the compact runtime.")
    revision = cfg["parts_revision"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("The NPU parts revision must be a full commit hash")

    from huggingface_hub import hf_hub_download, snapshot_download
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".pplx-") as tmp:
        stage = Path(tmp)
        upstream = dict(repo_id=cfg["model_repo"], revision=cfg["model_revision"], local_dir=stage)
        print(f"Downloading compact NPU model to {folder}", flush=True)
        hf_hub_download(filename=MANIFEST, **upstream)
        assets = runtime_assets(model_files(stage, cfg))
        snapshot_download(**upstream, allow_patterns=list(assets), max_workers=4)
        verify(stage, assets)
        runtime = cfg["runtime_files"]
        snapshot_download(cfg["parts_repo"], revision=revision, local_dir=stage,
                          allow_patterns=["runtime/" + name for name in runtime], max_workers=2)
        verify(stage / "runtime", runtime)
        # Only publish verified files. Keep Hub metadata out of the installation.
        ready = stage / "ready"
        ready.mkdir()
        for name in [MANIFEST, *assets, *runtime]:
            source = stage / "runtime" if name in runtime else stage
            (ready / name).parent.mkdir(parents=True, exist_ok=True)
            (source / name).rename(ready / name)
        if folder.exists():
            folder.rmdir()  # Fails if the destination is no longer empty.
        ready.rename(folder)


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
    # Configs saved before compact installs only contain the full model pins.
    model(cfg, full="runtime_files" not in cfg)
    parts(cfg, download=True)
