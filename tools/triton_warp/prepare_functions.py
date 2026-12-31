# SPDX-License-Identifier: MIT
"""Add standard ONNX fallback bodies to the two audited planar M3 calls."""

import argparse
from copy import deepcopy
from pathlib import Path

import onnx
from onnx import AttributeProto, TensorProto, helper

if __package__:
    from . import prepare_ort
else:
    import prepare_ort

DEST = prepare_ort.ROOT / "build/ort/m31/model"
INPUTS = ["rgb0", "rgb1", "feat0", "feat1", "previous_flow", "raw", "time"]


def branch(source, call):
    """Copy the original dependency closure, stopping at the seven ABI inputs."""
    live = set(call.output)
    inputs = dict(zip(call.input, INPUTS, strict=True))
    nodes = []
    for original in reversed(source.graph.node):
        if not live.intersection(original.output):
            continue
        live.difference_update(original.output)
        live.update(value for value in original.input if value and value not in inputs)
        node = deepcopy(original)
        node.input[:] = [inputs.get(value, value) for value in node.input]
        nodes.append(node)
    if live or any(node.domain for node in nodes):
        raise ValueError(f"Expected a self-contained standard ONNX branch, unresolved: {live}")

    # The same function is used twice. Local names must not shadow outer values
    # or the names in the other branch after ORT expands the function.
    prefix = call.name + "/body"
    locals_ = {value: prefix + value for node in nodes for value in node.output if value}
    for node in nodes:
        node.name = prefix + node.name
        node.input[:] = [locals_.get(value, value) for value in node.input]
        node.output[:] = [locals_[value] for value in node.output]
    outputs = [
        helper.make_tensor_value_info(locals_[call.output[0]], TensorProto.FLOAT16, [1, 28, None, None]),
        helper.make_tensor_value_info(locals_[call.output[1]], TensorProto.FLOAT, [1, 4, None, None]),
    ]
    return helper.make_graph(list(reversed(nodes)), call.name, [], outputs)


def add_fallback(source, model):
    calls = [node for node in model.graph.node if node.domain == "rsb.triton"]
    branches = {}
    for call in calls:
        attrs = {attr.name: helper.get_attribute_value(attr) for attr in call.attribute}
        if call.op_type != "FlowWarpPack" or attrs["planar"] != 1:
            raise ValueError("Only M3 planar FlowWarpPack calls have a fallback")
        branches[attrs["scale"]] = branch(source, call)

    # ORT 1.26 ignores NodeProto.overload. Select the two exact M1 bodies
    # using a constant function attribute instead of overloading by scale.
    scale = helper.make_node("Constant", [], ["scale_int"])
    scale.attribute.append(helper.make_attribute_ref("value_int", AttributeProto.INT, ref_attr_name="scale"))
    nodes = [
        scale,
        helper.make_node("Constant", [], ["two"], value_int=2),
        helper.make_node("Equal", ["scale_int", "two"], ["half_size"]),
        helper.make_node("If", ["half_size"], ["packed", "flow"],
                         then_branch=branches[2], else_branch=branches[1]),
    ]
    model.functions.append(helper.make_function(
        "rsb.triton", "FlowWarpPack", INPUTS, ["packed", "flow"], nodes,
        source.opset_import, attributes=["scale", "planar"],
    ))
    onnx.checker.check_model(model, full_check=True)
    return {str(scale): len(body.node) for scale, body in branches.items()}


def prepare(source, dest):
    model, report = prepare_ort.derive(source, [2, 1], True)
    original = onnx.load(source / "synthesis.onnx")
    report["triton"]["function_branch_nodes"] = add_fallback(original, model)
    prepare_ort.save_variant(source, dest, model, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=prepare_ort.SOURCE)
    parser.add_argument("--output", type=Path, default=DEST)
    args = parser.parse_args()
    prepare(args.source, args.output)
