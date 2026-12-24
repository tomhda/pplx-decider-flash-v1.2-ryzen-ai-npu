"""CPU checks for the optional Ryzen AI 1.9.0 language graph."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import onnx
from onnx import helper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from convert import fusion_parts
import convert_pipeline
from download import sha256, verify
from pplx_decider_npu import NpuDecider, fusion


def make_graph():
    nodes = [
        helper.make_node(
            "GroupQueryAttention", [], [f"gqa{i}"], domain="com.microsoft",
            causal=0, local_window_size=-1,
        )
        for i in range(8)
    ]
    for op, count in (
        ("FusionEnter", 50), ("FusionExit", 105), ("MatMulNBitsBf", 248),
        ("SkipSimplifiedLayerNorm", 64), ("Activation", 88), ("Mul", 64),
        ("SLRN", 40), ("CastAvx", 110), ("CausalConvStateSplitRmsNorm", 24),
        ("LinearAttention", 24),
    ):
        nodes.extend(helper.make_node(op, [], [f"{op}{i}"], domain="com.ryzenai")
                     for i in range(count))
    hidden = helper.make_tensor_value_info("hidden_states", onnx.TensorProto.FLOAT16, [1, "s", 2560])
    return helper.make_model(helper.make_graph(nodes, "prefill", [], [hidden]))


class FusionTest(unittest.TestCase):
    def test_default_runtime_options(self):
        with patch.object(NpuDecider, "__init__", return_value=None) as init:
            NpuDecider.from_pretrained("checkpoint", parts="parts")
            args = init.call_args.kwargs
            self.assertTrue(args["tiled_attention"])
            self.assertFalse(args["partial_fusion"])
            self.assertFalse(args["fast_prefill"])
            self.assertIsNone(args["max_pixels"])

    def test_false_string_cannot_enable_experimental_graph(self):
        with self.assertRaisesRegex(ValueError, "booleans"):
            NpuDecider.from_pretrained("checkpoint", parts="parts", partial_fusion="false")

    def test_default_preserves_environment(self):
        model = make_graph()
        del model.graph.node[8:]
        with patch.object(onnx, "load", return_value=model), patch.dict(os.environ, RYZENAI_EP_ASYNC="1"):
            fusion.configure("model.onnx")
            self.assertEqual(os.environ["RYZENAI_EP_ASYNC"], "1")

    def test_synchronous_execution_before_registration(self):
        with patch.object(onnx, "load", return_value=make_graph()) as load, patch.dict(
            os.environ, RYZENAI_EP_ASYNC="1"
        ):
            with self.assertWarnsRegex(RuntimeWarning, "silently"):
                fusion.configure(fusion.GRAPH)
            self.assertEqual(os.environ["RYZENAI_EP_ASYNC"], "0")
            load.assert_called_once_with(fusion.GRAPH, load_external_data=False)

    def test_cannot_enable_fusion_by_switching_parts(self):
        with patch.object(onnx, "load", return_value=make_graph()):
            with self.assertRaisesRegex(ValueError, "explicitly"):
                fusion.configure("model.onnx")

    def test_unsupported_variants(self):
        for invalid in ("causal", "window", "torn", "gqo", "hidden", "cast", "count"):
            model = make_graph()
            graph = model.graph
            if invalid == "causal":
                graph.node[0].attribute[0].i = 1
            elif invalid == "window":
                graph.node[0].attribute[1].i = 128
            elif invalid == "torn":
                del graph.node[8]
            elif invalid == "gqo":
                graph.node.append(helper.make_node("GQO", [], ["gqo"]))
            elif invalid == "hidden":
                graph.output[0].name = "logits"
            elif invalid == "cast":
                next(n for n in graph.node if n.op_type == "CastAvx").op_type = "Cast"
            elif invalid == "count":
                del graph.node[0]
            with self.subTest(invalid=invalid), patch.object(onnx, "load", return_value=model):
                with self.assertRaises(ValueError):
                    fusion.configure(fusion.GRAPH)


class SharedPartsTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "parts"
        self.base = self.root / "language-npu"
        self.candidate = Path(tmp.name) / "candidate"
        for folder in (self.base, self.candidate):
            (folder / "cache").mkdir(parents=True)
            for name in fusion_parts.SHARED:
                (folder / name).write_bytes(b"same")
            (folder / "model.pb.bin").write_bytes(b"model.bin/" + folder.name.encode())
            (folder / "genai_config.json").write_text('{"one": 1, "two": 2}')
            graph = make_graph()
            if folder == self.base:
                del graph.graph.node[8:]
            t = graph.graph.initializer.add(name="x", data_location=onnx.TensorProto.EXTERNAL)
            t.external_data.add(key="location", value="model.onnx.data")
            (folder / "model.onnx").write_bytes(graph.SerializeToString())
        (self.candidate / "genai_config.json").write_text('{"two": 2, "one": 1}')
        self.files = {p.relative_to(self.root).as_posix(): {"sha256": sha256(p)}
                      for p in self.base.rglob("*") if p.is_file()}
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(json.dumps({"files": self.files}))

    def test_only_two_files_added(self):
        self.assertFalse(fusion_parts.installed(self.root))
        with self.assertRaisesRegex(FileNotFoundError, "PartialFusion"):
            fusion.language_model(self.base, True)
        fusion_parts.install(self.root, self.candidate)
        self.assertTrue(fusion_parts.installed(self.root))
        self.assertEqual(fusion.language_model(self.base), self.base / "model.onnx")
        self.assertEqual(fusion.language_model(self.base, True), self.base / fusion.GRAPH)
        files = json.loads(self.manifest.read_text())["files"]
        self.assertEqual(set(files) - set(self.files), {"language-npu/" + n for n in (fusion.GRAPH, fusion.DESCRIPTOR)})
        verify(self.root, self.files)
        verify(self.root, files)
        with self.assertRaises(FileExistsError):
            fusion_parts.install(self.root, self.candidate)

    def test_incompatible_weights_configuration_and_cache_leave_base_untouched(self):
        for name in (*fusion_parts.SHARED, "genai_config.json"):
            with self.subTest(name=name):
                path = self.candidate / name
                original = path.read_bytes()
                path.write_bytes(b"{}")
                with self.assertRaises(ValueError):
                    fusion_parts.install(self.root, self.candidate)
                path.write_bytes(original)
                self.assertFalse(fusion_parts.installed(self.root))
        self.assertEqual(json.loads(self.manifest.read_text())["files"], self.files)

    def test_rollback_on_manifest_failure(self):
        with patch.object(Path, "replace", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                fusion_parts.install(self.root, self.candidate)
        self.assertFalse(fusion_parts.installed(self.root))
        self.assertEqual(json.loads(self.manifest.read_text())["files"], self.files)


class ConversionPlanTest(unittest.TestCase):
    def test_compact_model_fails_before_export_or_download(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "cfg.json"
            config.write_text(json.dumps(dict(model_path=str(root))))
            (root / "model.safetensors").touch()
            out = root / "parts"
            with patch.object(sys, "argv", ["convert", "--config", str(config), "--out", str(out)]), \
                    patch.object(convert_pipeline, "vision_source") as source:
                with self.assertRaisesRegex(ValueError, "full checkpoint"):
                    convert_pipeline.main()
                source.assert_not_called()
            self.assertFalse(out.exists())

    def run_plan(self, extend):
        stages = {}
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            config = base / "cfg.json"
            config.write_text(json.dumps(dict(ryzen_python="sdk", convert_python="python",
                                              model_path="model", deployment="deployment")))
            out = base / "parts"
            args = ["convert", "--config", str(config), "--out", str(out), "--partial-fusion"]
            if extend:
                out.mkdir()
                args.extend(["--language-export", str(base / "existing")])

            def stage(name, command, *unused, **opts):
                self.assertNotIn(name, stages)
                stages[name] = command
                if name == "export":
                    export = command[command.index("--out") + 1]
                    export.mkdir()
                    for filename in ("loading.json", "float32_parameters.json", "export_summary.json"):
                        (export / filename).touch()
                if name in ("language", "partial_fusion"):
                    command[command.index("--output") + 1].mkdir()
                return {"stage": name}

            with patch.object(sys, "argv", args), patch.object(convert_pipeline, "ROOT", base), \
                    patch.object(convert_pipeline, "run_stage", side_effect=stage), \
                    patch.object(convert_pipeline, "vision_source") as vision, \
                    patch.object(convert_pipeline, "parts") as verify_parts, \
                    patch.object(fusion_parts, "installed", return_value=False), \
                    patch.object(fusion_parts, "install") as install:
                convert_pipeline.main()
                install.assert_called_once()
                self.assertEqual(install.call_args.args[0], out)
                self.assertEqual(vision.call_count, int(not extend))
                self.assertEqual(verify_parts.call_count, int(extend))
            self.assertIn("--partial-fusion", stages["partial_fusion"])
            self.assertFalse(list(base.glob("pplx-convert-*")))
            return stages

    def test_fresh_build_shares_export_and_vision(self):
        stages = self.run_plan(False)
        self.assertIn("vision", stages)
        self.assertIn("export", stages)
        self.assertNotIn("--partial-fusion", stages["language"])
        for step in ("language", "partial_fusion"):
            args = stages[step]
            self.assertEqual(args[args.index("--input") + 1],
                             stages["export"][stages["export"].index("--out") + 1])

    def test_existing_parts_can_skip_export_and_vision(self):
        self.assertEqual(list(self.run_plan(True)), ["partial_fusion"])
