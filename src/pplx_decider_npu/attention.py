"""Tiled CPU attention for a single, unpadded Decider prefill."""

from pathlib import Path

LIBRARY = Path(__file__).resolve().parent / "bin" / "win_amd64" / "pplx_gqa.dll"
DOMAIN = "pplx.cpu"
TILE_ROWS = 192


def rewrite(model):
    """Keep each layer's original M-RoPE tables and all its visible outputs."""
    import numpy as np
    from onnx import helper, numpy_helper, TensorProto

    graph = model.graph
    layers = [n for n in graph.node if n.op_type == "GroupQueryAttention"]
    if len(layers) != 8 or any(op.domain == DOMAIN for op in model.opset_import):
        raise ValueError("Expected the eight original Decider full-attention layers")
    # Only the graph layout exported by the pinned converter is supported.
    required = {
        "num_heads": 16, "kv_num_heads": 4, "causal": 0, "local_window_size": -1,
        "do_rotary": 1, "rotary_interleaved": 0, "scale": 0.0625, "softcap": 0.0,
        "smooth_softmax": -1, "qk_output": 0, "sliding_window_cache": 0,
        "k_quant_type": b"NONE", "v_quant_type": b"NONE",
    }
    info = {v.name: v.type.tensor_type for v in [*graph.input, *graph.value_info]}
    for layer in layers:
        attrs = {a.name: helper.get_attribute_value(a) for a in layer.attribute}
        if (layer.domain != "com.microsoft" or any(attrs.get(k) != v for k, v in required.items())
                or attrs.keys() - required.keys() - {"qk_norm_epsilon"}
                or len(layer.input) < 9 or not all(layer.input[:9]) or any(layer.input[9:])
                or len(layer.output) != 3 or not all(layer.output)):
            raise ValueError(f"Unsupported attention configuration at {layer.name}")
        for i, rank, width in ((0, 3, 4096), (1, 3, 1024), (2, 3, 1024), (7, 2, 32), (8, 2, 32)):
            t = info.get(layer.input[i])
            if (t is None or t.elem_type != TensorProto.FLOAT16 or len(t.shape.dim) != rank
                    or t.shape.dim[-1].dim_value != width):
                raise ValueError(f"Unexpected input {i} at {layer.name}")

    model.opset_import.append(helper.make_opsetid(DOMAIN, 1))
    start = "pplx.cpu/position_zero"
    graph.initializer.append(numpy_helper.from_array(np.array([0], dtype=np.int64), start))
    nodes = []
    for node in graph.node:
        if node.op_type != "GroupQueryAttention":
            nodes.append(node)
            continue
        inputs = list(node.input[:7])
        for index, heads in enumerate((16, 4)):
            name = f"{node.name}/rotary_{index}"
            nodes.append(helper.make_node(
                "RotaryEmbedding", [inputs[index], start, node.input[7], node.input[8]],
                [name], name=name, domain="com.microsoft", num_heads=heads,
                rotary_embedding_dim=64, interleaved=0,
            ))
            inputs[index] = name
        nodes.append(helper.make_node(
            "TiledGQA", inputs, list(node.output), name=node.name + "/tiled", domain=DOMAIN,
            tile_size=TILE_ROWS,
        ))
    graph.ClearField("node")
    graph.node.extend(nodes)
    return model


def prepare(path, options, *, fast_prefill=False):
    import onnx

    if not LIBRARY.is_file():
        raise FileNotFoundError(
            "Missing bundled pplx_gqa.dll. Restore it, run tools/build_attention.py "
            "or select -StandardAttention (tiled_attention=False)."
        )
    model = onnx.load(str(path), load_external_data=False)
    if fast_prefill:
        from .fast_prefill import validate_graph, fuse_gates, measure, select_readout

        validate_graph(model)
    rewrite(model)
    if fast_prefill:
        fuse_gates(model, measure(options))
        select_readout(model)
    options.add_session_config_entry("session.model_external_initializers_file_folder_path", str(path.parent))
    # Keep the library location independent of user-selected parts and working directory.
    options.register_custom_ops_library(str(LIBRARY))
    return model.SerializeToString()
