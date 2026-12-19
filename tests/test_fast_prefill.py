"""CPU and graph regressions for the optional Decider prefill path."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, TensorProto as T

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pplx_decider_npu import attention, fast_prefill as fast, NpuDecider


class GraphTest(unittest.TestCase):
    def test_modes_are_explicit(self):
        for kwargs in (dict(fast_prefill=1), dict(fast_prefill=True, partial_fusion=True),
                       dict(fast_prefill=True, tiled_attention=False)):
            with self.assertRaisesRegex(ValueError, "fast_prefill|Fast prefill"):
                NpuDecider("unused", parts="unused", **kwargs)

    def test_marker_bounds_and_padding(self):
        np.testing.assert_array_equal(fast.marker_rows([5], 10), np.full(16, 5, dtype=np.int64))
        np.testing.assert_array_equal(fast.marker_rows([0, 1], 2), [0] + [1] * 15)
        np.testing.assert_array_equal(fast.marker_rows(np.arange(32), 32), np.arange(32))
        for markers in ([], [-1], [10], [0.0], [[0]], [False]):
            with self.assertRaises(ValueError):
                fast.marker_rows(markers, 10)

    def test_split_request_uses_chunk_local_positions_and_drops_padding(self):
        import torch

        def chunk(length, keys, markers):
            return Mock(length=length, keys=keys, counts=[2] * len(keys),
                        markers=torch.tensor(markers), input_ids=torch.arange(length), pixel_values=None)

        def run(arrays):
            h = arrays["inputs_embeds"]
            if "marker_rows" in arrays:
                h = h[:, arrays["marker_rows"]]
            return h, 0.0

        decider = NpuDecider.__new__(NpuDecider)
        decider.embedding = torch.zeros(64, 2560)
        decider.embedding[:, 0] = torch.arange(64)
        decider.readout = torch.zeros(2, 2560)
        decider.readout[1, 0] = 1.0
        decider.runner = Mock()
        decider.runner.run.side_effect = run
        decider.plan = Mock(return_value=[chunk(50, ["a", "b"], [17, 49]), chunk(32, ["c"], [20])])
        for enabled in (False, True):
            decider.fast_prefill = enabled
            record, = decider._execute([{}])
            self.assertEqual(record["logits"], {"a": [0, 17], "b": [0, 49], "c": [0, 20]})
            self.assertEqual([len(d["marker_hidden"]) for d in record["details"]], [2, 1])

    def test_unknown_graph_or_activation_values_stop_startup(self):
        with self.assertRaisesRegex(ValueError, "verified standard"):
            fast.validate_graph(onnx.ModelProto())
        with patch.object(ort, "InferenceSession"):
            with self.assertRaisesRegex(RuntimeError, "activation values"):
                fast.measure(None)

    def test_graph_keeps_all_keys_and_only_gathers_at_last_layer(self):
        path = ROOT / "parts/language-npu/model.onnx"
        if not path.is_file():
            self.skipTest("requires downloaded NPU graph")
        m = onnx.load(path, load_external_data=False)
        m.graph.value_info.reverse()
        fast.validate_graph(m)
        attention.rewrite(m)
        fast.fuse_gates(m, np.zeros((2, 65536), dtype=np.float32))
        graph = m.graph
        old = list(graph.node[-6].input)
        fast.select_readout(m)
        self.assertEqual(graph.node[-6].op_type, "ReadoutGQA")
        self.assertEqual(graph.node[-6].input[1:], old[1:])
        self.assertEqual(graph.node[-9].input[0], old[0])
        self.assertEqual(sum(n.op_type == "TiledGQA" for n in graph.node), 7)
        self.assertEqual(sum(n.op_type == "FastGate" for n in graph.node), 32)
        self.assertEqual(sum(n.op_type == "Activation" for n in graph.node), 24)
        self.assertEqual(sum("marker_rows" in n.input for n in graph.node), 3)
        with self.assertRaises(ValueError):
            fast.select_readout(m)
        with self.assertRaisesRegex(ValueError, "verified standard"):
            fast.validate_graph(m)


@unittest.skipUnless(sys.platform == "win32", "Windows x64 CPU operator")
class GateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x = helper.make_tensor_value_info
        model = helper.make_model(helper.make_graph(
            [helper.make_node("FastGate", ["x", "y", "table"], ["out"], domain=attention.DOMAIN)],
            "gate", [x("x", T.BFLOAT16, ["b", "s", "d"]), x("y", T.BFLOAT16, ["b", "s", "d"]),
                     x("table", T.FLOAT, ["n"])], [x("out", T.BFLOAT16, ["b", "s", "d"])]),
            opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid(attention.DOMAIN, 1)],
            ir_version=10)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.log_severity_level = 4
        options.register_custom_ops_library(str(attention.LIBRARY))
        cls.session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])

    def run_gate(self, raw, values, table):
        def bf16(x):
            return ort.OrtValue.ortvalue_from_numpy_with_onnx_type(x, T.BFLOAT16)

        out = np.empty_like(raw)
        io = self.session.io_binding()
        io.bind_ortvalue_input("x", bf16(raw))
        io.bind_ortvalue_input("y", bf16(values))
        io.bind_cpu_input("table", table)
        io.bind_ortvalue_output("out", bf16(out))
        self.session.run_with_iobinding(io)
        return out

    def test_parallel_blocks_and_partial_tail(self):
        raw = np.arange(131 * 4096, dtype=np.uint16).reshape(1, 131, 4096)
        rng = np.random.default_rng(123)
        values = (rng.standard_normal(raw.shape, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)
        table = ((rng.standard_normal(65536, dtype=np.float32).view(np.uint32) >> 16) << 16).view(np.float32)
        bits = ((values.astype(np.uint32) << 16).view(np.float32) * table[raw]).view(np.uint32)
        expected = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
        np.testing.assert_array_equal(self.run_gate(raw, values, table), expected)

    def test_invalid_shapes(self):
        for d, n in ((4095, 65536), (4096, 65535)):
            x = np.zeros((1, 1, d), np.uint16)
            with self.assertRaisesRegex(RuntimeError, "FastGate expects"):
                self.run_gate(x, x.copy(), np.zeros(n, np.float32))


if __name__ == "__main__":
    unittest.main()
