"""Parallel BF16 gates and last-layer readout for the 1.9.0 prefill graph."""
from __future__ import annotations

import collections
import hashlib

import numpy as np

from .attention import DOMAIN

GRAPH_SHA256 = "642c700dc60a3b935b84096d0ebce5ecba471974672dd59a0c3330585a66538e"
TABLE_SHA256 = "a4a0e6fc326621c8d844821e57548e561a45e58e55d9f92a5e1bcb51623c70f1"
FUNCTIONS = ("silu", "sigmoid")


def validate_graph(model):
    # Independent conversions may emit value_info in a different order.
    model.graph.value_info.sort(key=lambda v: v.name)
    if hashlib.sha256(model.SerializeToString(deterministic=True)).hexdigest() != GRAPH_SHA256:
        raise ValueError("Fast prefill requires the verified standard 1.9.0 language graph")


def marker_rows(markers, length):
    """Use a small matrix even for one question, avoiding the vector/decode path."""
    rows = np.asarray(markers)
    if (rows.ndim != 1 or not 1 <= rows.size <= length <= 4096
            or rows.dtype.kind not in "iu" or rows.min() < 0 or rows.max() >= length):
        raise ValueError("Invalid readout marker positions")
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    return np.pad(rows, (0, 16 - rows.size), mode="edge") if rows.size < 16 else rows


def select_readout(model):
    """Only the final layer can drop queries. Keep all rotated keys and values."""
    from onnx import TensorProto, helper

    graph = model.graph
    tail = list(graph.node[-6:])
    expected = ["TiledGQA", "CastAvx", "FastGate", "MatMulNBitsBf", "SSMLP", "CastAvx"]
    if [n.op_type for n in tail] != expected or tail[-1].output[0] != "hidden_states":
        raise ValueError("Unexpected last attention block")
    graph.input.append(helper.make_tensor_value_info("marker_rows", TensorProto.INT64, ["marker_count"]))
    info = {v.name: v for v in [*graph.value_info, *graph.output]}
    tail[0].op_type = "ReadoutGQA"
    gathers = []
    # Select Q after rotary embedding, the gate before Sigmoid, and the
    # residual before the MLP. No token mixing occurs after this attention.
    for node in (tail[0], tail[2], tail[4]):
        source = node.input[0]
        selected = source + "/marker_only"
        gathers.append(helper.make_node("Gather", [source, "marker_rows"], [selected],
                                        axis=1, name=source + "/readout"))
        node.input[0] = selected
    for node in tail:
        info[node.output[0]].type.tensor_type.shape.dim[1].dim_param = "marker_count"
    del graph.node[-6:]
    graph.node.extend(gathers + tail)


def measure(options):
    """Evaluate every finite BF16 argument with the same provider as the language model."""
    import onnxruntime as ort
    from onnx import TensorProto, helper

    def tensor(name):
        return helper.make_tensor_value_info(name, TensorProto.BFLOAT16, [1, "sequence_length", 4096])

    names = ("/model/layers.0/linear_attn/gated_norm/z_siActivation",
             "/model/layers.3/attn/gate/SigmoidActivation")
    nodes = [helper.make_node("Activation", ["x"], [fn], name=name, activation=fn, mladf_version="v2",
                              domain="com.ryzenai") for fn, name in zip(FUNCTIONS, names)]
    graph = helper.make_graph(nodes, "gates", [tensor("x")], [tensor(fn) for fn in FUNCTIONS])
    probe = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21),
                                                   helper.make_opsetid("com.ryzenai", 1)], ir_version=10)
    session = ort.InferenceSession(probe.SerializeToString(), options)
    raw = np.arange(65536, dtype=np.uint16)
    invalid = (raw & 0x7f80) == 0x7f80
    raw[invalid] = 0
    table = np.zeros((2, 65536), dtype=np.uint16)

    def bf16(row):
        return ort.OrtValue.ortvalue_from_numpy_with_onnx_type(row.reshape(1, 16, 4096), TensorProto.BFLOAT16)

    binding = session.io_binding()
    binding.bind_ortvalue_input("x", bf16(raw))
    for fn, row in zip(FUNCTIONS, table):
        binding.bind_ortvalue_output(fn, bf16(row))
    session.run_with_iobinding(binding)
    if hashlib.sha256(table.tobytes()).hexdigest() != TABLE_SHA256:
        raise RuntimeError("Unrecognized Ryzen AI activation values. Disable fast_prefill.")
    table[:, invalid] = 0x7fc0  # keep nonfinite inputs visible
    return (table.astype(np.uint32) << 16).view(np.float32)


def fuse_gates(model, tables):
    """Keep the 32-channel beta gates on the NPU."""
    from onnx import helper, numpy_helper

    graph = model.graph
    if tables.shape != (2, 65536) or tables.dtype != np.float32:
        raise ValueError("expected two 65536-entry float32 tables")
    activations = {n.output[0]: n for n in graph.node
                   if n.domain == "com.ryzenai" and n.op_type == "Activation"}
    users = collections.Counter(i for n in graph.node for i in n.input)
    replace, skip = {}, set()
    for node in graph.node:
        if node.domain != "com.ryzenai" or node.op_type != "Mul":
            continue
        gate, = (i for i in node.input if i in activations)
        value, = (i for i in node.input if i != gate)
        act = activations[gate]
        fn, = (a.s.decode("ascii") for a in act.attribute if a.name == "activation")
        if fn not in FUNCTIONS or users[gate] != 1:
            raise ValueError(f"unexpected activation at {node.name}")
        replace[node.name] = helper.make_node("FastGate", [act.input[0], value, "pplx_" + fn],
                                              list(node.output), name=node.name + "_gate", domain=DOMAIN)
        skip.add(gate)
    counts = collections.Counter(n.input[2] for n in replace.values())
    if counts != {"pplx_silu": 24, "pplx_sigmoid": 8}:
        raise ValueError(f"unexpected gate counts: {counts}")
    for fn, values in zip(FUNCTIONS, tables):
        graph.initializer.append(numpy_helper.from_array(values, "pplx_" + fn))
    nodes = [replace.get(n.name, n) for n in graph.node if n.output[0] not in skip]
    del graph.node[:]
    graph.node.extend(nodes)
