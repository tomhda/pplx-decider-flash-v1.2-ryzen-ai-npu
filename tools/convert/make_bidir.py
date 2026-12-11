"""Make all full-attention nodes bidirectional without copying external weights."""
from pathlib import Path

def rewrite(model, destination=None, expected=8):
    import onnx
    model = Path(model)
    m = onnx.load(str(model), load_external_data=False)
    nodes = [n for n in m.graph.node if n.op_type == "GroupQueryAttention"]
    if len(nodes) != expected:
        raise ValueError(f"Expected {expected} GroupQueryAttention nodes, got {len(nodes)}")
    if any(n.op_type in ("GQO", "If", "DynamicDispatch") for n in m.graph.node):
        raise ValueError("Unexpected causal attention or decode branch")
    before = [list(t.external_data) for t in m.graph.initializer]
    for node in nodes:
        kept = [a for a in node.attribute if a.name not in ("causal", "local_window_size")]
        del node.attribute[:]; node.attribute.extend(kept)
        node.attribute.extend([onnx.helper.make_attribute("causal", 0),
                               onnx.helper.make_attribute("local_window_size", -1)])
    if any(n.domain == "" for n in m.graph.node) and not any(o.domain == "" for o in m.opset_import):
        version = next(o.version for o in m.opset_import if o.domain == "ai.onnx")
        m.opset_import.append(onnx.helper.make_opsetid("", version))
    destination = Path(destination or model)
    onnx.save_model(m, str(destination))
    read = onnx.load(str(destination), load_external_data=False)
    assert before == [list(t.external_data) for t in read.graph.initializer]
    return len(nodes)

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(); p.add_argument("model")
    print("Bidirectional attention nodes:", rewrite(p.parse_args().model))
