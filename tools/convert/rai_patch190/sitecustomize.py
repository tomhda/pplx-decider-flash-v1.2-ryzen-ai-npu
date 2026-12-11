"""Ryzen AI 1.9.0 Cast absorption workaround, adapted from the MIT h2o project.
Only this patch is needed for eager hidden-only conversion; no token fusion or vision.
"""

def _absorb_conv_and_lpnorm_casts():
    try:
        from ryzenai_onnx_utils.passes.llm import op_indices as O
    except Exception:  # noqa: BLE001  (another environment: nothing to patch)
        return
    for table, extra in ((O.INPUT_INDICES_ABSORB_CASTS, {"CausalConvWithState": [0, 1, 2, 3], "LpNormalization": [0]}),
                         (O.OUTPUT_INDICES_ABSORB_CASTS, {"CausalConvWithState": [0, 1], "LpNormalization": [0]})):
        for op, indices in extra.items():
            table.setdefault(op, indices)

    import onnx
    from ryzenai_onnx_utils import matcher as M
    from ryzenai_onnx_utils.passes.llm import absorb_transformation_ops as A
    if getattr(A, "_h2o_patched", False):
        return
    original = A.absorb_cast

    def absorb_cast(cast_node, node, extractor, is_input):
        absorbed, from_dtype = original(cast_node, node, extractor, is_input)
        source = cast_node.input[0]
        if (absorbed and is_input and node.op_type == "CausalConvWithState"
                and any(node.input[i] == source for i in (1, 2)) and M.is_initializer_or_const(source, extractor)):
            to = M.get_attribute(cast_node, "to")
            value = M.get_initializer_or_const(source, extractor)
            M.replace_tensors([onnx.numpy_helper.from_array(
                value.astype(onnx.helper.tensor_dtype_to_np_dtype(to)), name=source)], extractor)
        return absorbed, from_dtype

    A.absorb_cast = absorb_cast
    A._h2o_patched = True


_absorb_conv_and_lpnorm_casts()

def _no_bias_gelu_in_vision_preprocess():
    """Preserve tanh GELU for the 1.9.0 vision NPU fusion."""
    try:
        from ryzenai_onnx_utils.model_preprocessing import qwen3_vision as Q
    except ImportError:
        return
    if getattr(Q, '_pplx_vision_patched', False): return
    import types
    real = Q.rt
    proxy = types.ModuleType(real.__name__)
    proxy.__dict__.update({k:v for k,v in vars(real).items() if not k.startswith('__')})
    def InferenceSession(*args, **kwargs):
        kwargs.setdefault('disabled_optimizers', ['BiasGeluFusion'])
        return real.InferenceSession(*args, **kwargs)
    proxy.InferenceSession = InferenceSession
    Q.rt = proxy
    Q._pplx_vision_patched = True

_no_bias_gelu_in_vision_preprocess()


