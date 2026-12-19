"""CPU-only checks for Decider's single-sequence, bidirectional prefill."""
from pathlib import Path
import sys
import unittest

import numpy as np
from onnx import TensorProto as T, helper as h
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pplx_decider_npu import attention


def example():
    x = h.make_tensor_value_info
    inputs = [
        x("q", T.FLOAT16, [1, "s", 4096]),
        x("k", T.FLOAT16, [1, "s", 1024]), x("v", T.FLOAT16, [1, "s", 1024]),
        x("pk", T.FLOAT16, [1, 4, "past", 256]), x("pv", T.FLOAT16, [1, 4, "past", 256]),
        x("last", T.INT32, [1]), x("total", T.INT32, []),
        x("cos", T.FLOAT16, ["s", 32]), x("sin", T.FLOAT16, ["s", 32]),
    ]
    nodes = [
        h.make_node(
            "GroupQueryAttention", [v.name for v in inputs] + ["", "", ""],
            [f"out{i}", f"key{i}", f"value{i}"], name=f"layer{i}", domain="com.microsoft",
            num_heads=16, kv_num_heads=4, causal=0, do_rotary=1, rotary_interleaved=0,
            scale=0.0625, local_window_size=-1, qk_output=0, smooth_softmax=-1, softcap=0.0,
            k_quant_type="NONE", v_quant_type="NONE", sliding_window_cache=0,
        ) for i in range(8)
    ]
    outputs = [x("out0", T.FLOAT16, [1, "s", 4096]),
               x("key0", T.FLOAT16, [1, 4, "s", 256]), x("value0", T.FLOAT16, [1, 4, "s", 256])]
    return h.make_model(h.make_graph(nodes, "test", inputs, outputs), ir_version=10,
                        opset_imports=[h.make_opsetid("", 21), h.make_opsetid("com.microsoft", 1)])


def feed(s):
    rng = np.random.default_rng(s)
    angle = rng.standard_normal((s, 32))
    past = np.empty((1, 4, 0, 256), dtype=np.float16)
    return {
        **{key: rng.standard_normal((1, s, width)).astype(np.float16)
           for key, width in (("q", 4096), ("k", 1024), ("v", 1024))},
        "pk": past, "pv": past, "cos": np.cos(angle).astype(np.float16),
        "sin": np.sin(angle).astype(np.float16), "total": np.array(s, np.int32),
        "last": np.array([s - 1], np.int32),
    }


class RewriteTests(unittest.TestCase):
    def test_replace_all_eight_and_keep_rotary_tables(self):
        model = attention.rewrite(example())
        nodes = list(model.graph.node)
        self.assertEqual(sum(n.op_type == "TiledGQA" for n in nodes), 8)
        rotary = [n for n in nodes if n.op_type == "RotaryEmbedding"]
        self.assertEqual(len(rotary), 16)
        self.assertTrue(all(n.input[-2:] == ["cos", "sin"] for n in rotary))
        with self.assertRaises(ValueError):
            attention.rewrite(model)

    def test_unsupported_inputs(self):
        for key in ("causal", "rotary_interleaved", "kv_num_heads", "bias", "shape", "count"):
            model = example()
            node = model.graph.node[-1]
            if key == "bias":
                node.input[9] = "unsupported"
            elif key == "shape":
                model.graph.input[0].type.tensor_type.shape.dim[-1].dim_value = 2048
            elif key == "count":
                del model.graph.node[-1]
            else:
                next(a for a in node.attribute if a.name == key).i = 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                attention.rewrite(model)


@unittest.skipUnless(sys.platform == "win32", "The bundled operator targets Windows x64")
class TiledTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def session(use_tiles):
            model = example()
            options = ort.SessionOptions()
            options.intra_op_num_threads = 4
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            options.log_severity_level = 4
            if use_tiles:
                options.register_custom_ops_library(str(attention.LIBRARY))
                attention.rewrite(model)
            # Exercise one layer per test. Every layer has the same inputs.
            del model.graph.node[3 if use_tiles else 1:]
            return ort.InferenceSession(model.SerializeToString(), options,
                                        providers=["CPUExecutionProvider"])

        cls.reference = session(False)
        cls.tiled = session(True)

    def test_identical_output_and_states_at_tile_boundaries(self):
        for length in (181, 192, 193, 384, 385, 17, 513, 193, 1545, 2135, 4096):
            with self.subTest(length=length):
                data = feed(length)
                expected = self.reference.run(None, data)
                actual = self.tiled.run(None, data)
                for x, y in zip(actual, expected, strict=True):
                    self.assertTrue(np.isfinite(x).all())
                    np.testing.assert_array_equal(x.view(np.uint16), y.view(np.uint16))

    def test_first_query_sees_last_value(self):
        data = feed(193)
        data["q"].fill(0)
        data["v"].fill(0)
        data["v"][0, -1].fill(1)
        out = self.tiled.run(None, data)[0]
        np.testing.assert_array_equal(out[0, 0], np.full(4096, 1 / 193, dtype=np.float16))

    def test_readout_matches_selected_queries_with_all_keys(self):
        from pplx_decider_npu.fast_prefill import marker_rows

        model = attention.rewrite(example())
        graph = model.graph
        del graph.node[3:]
        graph.input.append(h.make_tensor_value_info("markers", T.INT64, ["m"]))
        node = graph.node[-1]
        node.op_type = "ReadoutGQA"
        graph.node.insert(2, h.make_node("Gather", [node.input[0], "markers"], ["selected"], axis=1))
        graph.node[-1].input[0] = "selected"
        graph.output[0].type.tensor_type.shape.dim[1].dim_param = "m"
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.register_custom_ops_library(str(attention.LIBRARY))
        session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
        for s, count in [(17, 1), (193, 12), (679, 16), (1545, 12), (2135, 17),
                         (256, 193), (4096, 3)]:
            with self.subTest(length=s, markers=count):
                data = feed(s)
                rows = marker_rows(np.linspace(0, s - 1, count, dtype=np.int64), s)
                out, k, v = self.reference.run(None, data)
                actual = session.run(None, {**data, "markers": rows})
                for x, y in zip(actual, [out[:, rows], k, v], strict=True):
                    np.testing.assert_array_equal(x.view(np.uint16), y.view(np.uint16))

    def test_reject_mask_or_nonempty_past(self):
        data = feed(193)
        for changes in ({"last": np.array([191], np.int32)},
                        {"pk": np.zeros((1, 4, 1, 256), np.float16)}):
            with self.assertRaisesRegex(Exception, "unpadded|unexpected GQA shape"):
                self.tiled.run(None, {**data, **changes})
