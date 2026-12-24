"""Exercise prebuilt downloads without using the network or the SDK."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import download


class ModelDownloadTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name) / "model"
        self.assets = {"source/protocol.py": b"protocol", "readout.safetensors": b"head"}
        self.full = {**self.assets, download.INDEX: b"full index",
                     "model-00001-of-00002.safetensors": b"first shard",
                     "model-00002-of-00002.safetensors": b"second shard"}
        self.compact = {download.INDEX: b"runtime index", "model.safetensors": b"embedding"}

        def metadata(files):
            return {k: dict(bytes=len(v), sha256=hashlib.sha256(v).hexdigest()) for k, v in files.items()}

        self.manifest = json.dumps(dict(repo_id="official", files=metadata(self.full))).encode()
        blob = b"blob %d\0" % len(self.manifest) + self.manifest
        self.cfg = dict(model_path=str(self.dest), model_repo="official", model_revision="a" * 40,
                        parts_repo="converted", parts_revision="b" * 40,
                        model_manifest_git_blob=hashlib.sha1(blob).hexdigest(),
                        runtime_files=metadata(self.compact))
        self.hub = Mock(hf_hub_download=Mock(side_effect=self.fetch_manifest),
                        snapshot_download=Mock(side_effect=self.fetch_snapshot))
        stub = patch.dict(sys.modules, huggingface_hub=self.hub)
        stub.start()
        self.addCleanup(stub.stop)

    def fetch_manifest(self, repo_id, filename, *, revision, local_dir):
        self.assertEqual((repo_id, filename, revision), ("official", download.MANIFEST, "a" * 40))
        (local_dir / filename).write_bytes(self.manifest)

    def fetch_snapshot(self, repo_id, *, revision, local_dir, allow_patterns=None, **kwargs):
        if repo_id == "official":
            self.assertEqual(revision, "a" * 40)
            if allow_patterns is None:
                files = {**self.full, download.MANIFEST: self.manifest}
            else:
                self.assertEqual(set(allow_patterns), self.assets.keys())
                files = self.assets
        else:
            self.assertEqual((repo_id, revision), ("converted", "b" * 40))
            files = {"runtime/" + n: v for n, v in self.compact.items()}
            self.assertEqual(set(allow_patterns), files.keys())
        for name, data in files.items():
            path = local_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    def test_compact_only_then_offline_reuse(self):
        download.model(self.cfg)
        download.model(self.cfg)
        self.assertEqual(self.hub.snapshot_download.call_count, 2)
        self.hub.hf_hub_download.assert_called_once()
        actual = {p.relative_to(self.dest).as_posix(): p.read_bytes()
                  for p in self.dest.rglob("*") if p.is_file()}
        self.assertEqual(actual, {**self.assets, **self.compact, download.MANIFEST: self.manifest})
        with self.assertRaisesRegex(ValueError, "inference-only"):
            download.model(self.cfg, full=True)
        (self.dest / "model.safetensors").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "checksum"):
            download.model(self.cfg)
        self.assertEqual(self.hub.snapshot_download.call_count, 2)

    def test_reuse_full_offline_in_both_modes(self):
        download.model(self.cfg, full=True)
        download.model(self.cfg)
        download.model(self.cfg, full=True)
        self.hub.snapshot_download.assert_called_once()
        self.assertEqual((self.dest / download.INDEX).read_bytes(), b"full index")

    def test_bad_manifest_blocks_download(self):
        self.manifest += b" "
        with self.assertRaisesRegex(ValueError, "manifest"):
            download.model(self.cfg)
        self.hub.snapshot_download.assert_not_called()
        self.assertFalse(self.dest.exists())

    def test_corrupt_runtime_never_published(self):
        self.compact["model.safetensors"] = b"corrupt"
        with self.assertRaisesRegex(ValueError, "checksum"):
            download.model(self.cfg)
        self.assertEqual(list(self.dest.parent.iterdir()), [])

    def test_unrelated_folder_untouched(self):
        self.dest.mkdir()
        (self.dest / "keep").write_bytes(b"keep")
        with self.assertRaisesRegex(ValueError, "empty"):
            download.model(self.cfg)
        self.assertEqual((self.dest / "keep").read_bytes(), b"keep")
        self.hub.hf_hub_download.assert_not_called()


class PartsDownloadTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name) / "parts"
        self.files = {name: b"model" for name in ("language-npu/model.onnx",
                      "language-npu/genai_config.json", "vision-npu/replaced.onnx")}
        self.documents = {name: b"notice" for name in ("LICENSE", "LICENSE-AMD", "NOTICE")}
        manifest = dict(ryzen_ai_version="1.9.0", reading="bidirectional", model_revision="b" * 40,
                        files={n: dict(size=len(b), sha256=hashlib.sha256(b).hexdigest())
                               for n, b in self.files.items()})
        self.manifest = json.dumps(manifest).encode()
        self.cfg = dict(parts_repo="test/prebuilt", parts_revision="a" * 40, parts_path=str(self.dest),
                        model_revision=manifest["model_revision"],
                        parts_manifest_sha256=hashlib.sha256(self.manifest).hexdigest())
        self.hub = Mock(hf_hub_download=Mock(side_effect=self.fetch_manifest),
                        snapshot_download=Mock(side_effect=self.fetch_snapshot))
        stub = patch.dict(sys.modules, huggingface_hub=self.hub)
        stub.start()
        self.addCleanup(stub.stop)

    def fetch_manifest(self, repo, name, *, revision, local_dir):
        self.assertEqual((repo, name, revision), ("test/prebuilt", "manifest.json", "a" * 40))
        (local_dir / name).write_bytes(self.manifest)
        (local_dir / ".cache").mkdir()

    def fetch_snapshot(self, repo, *, revision, local_dir, allow_patterns, max_workers):
        self.assertEqual((repo, revision), ("test/prebuilt", "a" * 40))
        self.assertEqual(set(allow_patterns), self.files.keys() | self.documents.keys())
        for name, content in {**self.files, **self.documents}.items():
            path = local_dir / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(content)

    def test_download_then_reuse_offline(self):
        self.dest.mkdir()
        download.parts(self.cfg, download=True)
        self.assertEqual((self.dest / "manifest.json").read_bytes(), self.manifest)
        self.assertFalse((self.dest / ".cache").exists())
        for name in self.documents:
            self.assertTrue((self.dest / name).is_file())
        download.parts(self.cfg, download=True)
        self.hub.snapshot_download.assert_called_once()
        self.hub.hf_hub_download.assert_called_once()

    def test_manifest_mismatch_stops_before_weights(self):
        self.manifest += b" "
        with self.assertRaisesRegex(ValueError, "manifest differs"):
            download.parts(self.cfg, download=True)
        self.hub.snapshot_download.assert_not_called()
        self.assertFalse(self.dest.exists())

    def test_reject_floating_revision(self):
        with self.assertRaisesRegex(ValueError, "commit hash"):
            download.parts(dict(self.cfg, parts_revision="main"), download=True)
        self.hub.hf_hub_download.assert_not_called()

    def test_failed_verification_leaves_no_partial_install(self):
        self.files["language-npu/model.onnx"] = b"wrong"
        with self.assertRaisesRegex(ValueError, "checksum"):
            download.parts(self.cfg, download=True)
        self.assertFalse(self.dest.exists())
        self.assertEqual(list(self.dest.parent.iterdir()), [])

    def test_preserve_existing_files_and_conversion_workflow(self):
        download.parts(self.cfg, download=False)
        self.assertFalse(self.dest.exists())
        self.dest.mkdir()
        custom = self.dest / "custom"
        custom.write_bytes(b"keep")
        with self.assertRaisesRegex(ValueError, "nonempty"):
            download.parts(self.cfg, download=True)
        self.assertEqual(custom.read_bytes(), b"keep")
        self.hub.hf_hub_download.assert_not_called()
