"""Add whole-window copy padding and restore float interpolation differences."""


def add_copy_padding(model):
    import onnx
    from onnx import helper, TensorProto

    m = onnx.load(str(model), load_external_data=False)
    g = m.graph
    if any(i.name == "pad_index" for i in g.input):
        return 0
    g.input.append(
        helper.make_tensor_value_info(
            "pad_index", TensorProto.INT64, ["padded_patches"]
        )
    )
    order = []
    added = 0
    for n in g.node:
        if n.op_type == "DynamicPad":
            src = n.input[0]
            out = src + "_copy_padded"
            shape = next(
                (
                    helper.get_attribute_value(a)
                    for a in n.attribute
                    if a.name == "input_shape"
                ),
                b"",
            )
            dims = shape.decode().split(",") if shape else []
            axis = dims.index("num_patches") if "num_patches" in dims else 0
            order.append(
                helper.make_node(
                    "Gather",
                    [src, "pad_index"],
                    [out],
                    axis=axis,
                    name=src + "_copy_pad",
                )
            )
            n.input[0] = out
            added += 1
        order.append(n)
    del g.node[:]
    g.node.extend(order)
    onnx.save(m, str(model))
    return added


def fix_interpolation(model):
    import onnx
    from onnx import helper, TensorProto

    m = onnx.load(str(model), load_external_data=False)
    casts = {}
    for n in m.graph.node:
        if n.op_type == "Cast" and next(
            helper.get_attribute_value(a) for a in n.attribute if a.name == "to"
        ) in (TensorProto.INT32, TensorProto.INT64):
            casts.setdefault(n.input[0], n.output[0])
    order = []
    fixed = 0
    for n in m.graph.node:
        if n.op_type == "Sub" and n.input[0] == n.input[1]:
            x = n.input[0]
            if x not in casts:
                raise RuntimeError("Unmatched interpolation Sub")
            back = casts[x] + "_float_fix"
            order.append(
                helper.make_node(
                    "Cast", [casts[x]], [back], to=TensorProto.FLOAT, name=back
                )
            )
            n.input[1] = back
            fixed += 1
        order.append(n)
    del m.graph.node[:]
    m.graph.node.extend(order)
    onnx.save(m, str(model))
    return fixed
