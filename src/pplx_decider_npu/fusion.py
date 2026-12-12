"""Check the optional Ryzen AI 1.9.0 prefill graph before the EP loads."""

from collections import Counter
import os
from pathlib import Path
import warnings

GRAPH = "model.fusion.onnx"
DESCRIPTOR = "model.fusion.pb.bin"


def language_model(folder, partial_fusion=False):
    model = Path(folder) / (GRAPH if partial_fusion else "model.onnx")
    if partial_fusion and not (model.is_file() and model.with_name(DESCRIPTOR).is_file()):
        raise FileNotFoundError("Missing experimental graph or descriptor. Run convert.ps1 -PartialFusion first.")
    return model


def check_graph(model):
    import onnx

    graph = onnx.load(str(model), load_external_data=False).graph
    rai = Counter(n.op_type for n in graph.node if n.domain == "com.ryzenai")
    if not (rai["FusionEnter"] or rai["FusionExit"]):
        return False

    # Partially wrapping the projections can hang after a change of sequence
    # length. Accept only the partition layout tested for this checkpoint.
    expected = {
        "FusionEnter": 50,
        "FusionExit": 105,
        "MatMulNBitsBf": 248,
        "SkipSimplifiedLayerNorm": 64,
        "Activation": 88,
        "Mul": 64,
        "SLRN": 40,
        "CastAvx": 110,
        "CausalConvStateSplitRmsNorm": 24,
        "LinearAttention": 24,
    }
    if rai != expected or any(
        n.op_type in ("GQO", "If", "DynamicDispatch") for n in graph.node
    ):
        raise ValueError(f"Unexpected partial fusion graph for Ryzen AI 1.9.0: {dict(rai)}")
    attention = [n for n in graph.node if n.op_type == "GroupQueryAttention"]
    if len(attention) != 8 or "hidden_states" not in {o.name for o in graph.output}:
        raise ValueError("Partial fusion requires eight attention layers and hidden_states")
    for node in attention:
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        if (node.domain != "com.microsoft" or attrs.get("causal") != 0
                or attrs.get("local_window_size") != -1):
            raise ValueError("Partial fusion requires bidirectional full attention")
    return True


def configure(model):
    fused = check_graph(model)
    if fused != (Path(model).name == GRAPH):
        raise ValueError("Use standard parts with model.onnx and select model.fusion.onnx explicitly for fusion")
    if fused:
        # Must be set before registration. Synchronization alone did not
        # guarantee reproducible outputs across fresh processes.
        os.environ["RYZENAI_EP_ASYNC"] = "0"
        warnings.warn("Experimental partial fusion can silently change outputs after a length change.",
                      RuntimeWarning)
    return fused
