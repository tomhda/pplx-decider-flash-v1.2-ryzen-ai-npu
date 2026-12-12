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
