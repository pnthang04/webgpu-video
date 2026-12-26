"""Convert the ONNX ESPCN model to a flat weight file and write a test fixture.

    uv run --with onnx --with onnxruntime --with numpy scripts/convert_espcn.py
"""

import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "scripts" / "super-resolution-10.onnx"


def main() -> None:
    graph = onnx.load(SOURCE).graph
    tensors = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    print("ops:", [n.op_type for n in graph.node])

    layers, blob = [], bytearray()
    for i, node in enumerate(graph.node):
        if node.op_type != "Conv":
            continue
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        weight, bias = tensors[node.input[1]], tensors[node.input[2]]
        out_ch, in_ch, kernel, kernel_w = weight.shape
        assert kernel == kernel_w and attrs["pads"] == [kernel // 2] * 4
        assert attrs.get("strides", [1, 1]) == [1, 1] and attrs.get("group", 1) == 1
        relu = i + 1 < len(graph.node) and graph.node[i + 1].op_type == "Relu"
        entry = {"kernel": kernel, "inChannels": in_ch, "outChannels": out_ch, "relu": relu}
        for key, value in (("weightOffset", weight), ("biasOffset", bias)):
            entry[key] = len(blob) // 4
            blob += value.astype("<f4").tobytes()
        layers.append(entry)

    models = ROOT / "public" / "models"
    (models / "espcn-x3.bin").write_bytes(blob)
    manifest = {"name": "ESPCN x3", "scale": 3, "layers": layers}
    (models / "espcn-x3.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")

    # Odd, non-square size so padding and row/column mix-ups are caught.
    height, width = 11, 14
    x = np.random.default_rng(7).random((1, 1, height, width), dtype=np.float32)
    session = ort.InferenceSession(str(make_dynamic(height, width)), providers=["CPUExecutionProvider"])
    y = session.run(None, {session.get_inputs()[0].name: x})[0]
    fixture = {
        "width": width,
        "height": height,
        "input": [round(float(v), 7) for v in x.ravel()],
        "output": [round(float(v), 7) for v in y.ravel()],
    }
    (ROOT / "tests" / "fixtures" / "espcn-x3.json").write_text(json.dumps(fixture) + "\n", encoding="utf-8", newline="\n")
    print("layers:", layers, "\nbytes:", len(blob), "output:", y.shape)


def make_dynamic(height: int, width: int) -> Path:
    """The published file fixes the input to 224x224; replace the shuffle with DepthToSpace."""
    model = onnx.load(SOURCE)
    graph = model.graph
    last_conv = max(i for i, n in enumerate(graph.node) if n.op_type == "Conv")
    features = graph.node[last_conv].output[0]
    output = graph.output[0].name
    del graph.node[last_conv + 1 :]
    # With a single output channel both DepthToSpace orders are the same, so the default is fine.
    graph.node.append(onnx.helper.make_node("DepthToSpace", [features], [output], blocksize=3))
    for value, scale in ((graph.input[0], 1), (graph.output[0], 3)):
        dims = value.type.tensor_type.shape.dim
        for dim, name in ((dims[0], "batch"), (dims[2], f"height{scale}"), (dims[3], f"width{scale}")):
            dim.Clear()
            dim.dim_param = name
    del graph.value_info[:]
    # Old exporters also list weights as inputs, which stops ONNX Runtime from treating them as
    # constants. Leaving that in would make the benchmark unfair to ONNX Runtime.
    weights = {t.name for t in graph.initializer}
    inputs = [value for value in graph.input if value.name not in weights]
    del graph.input[:]
    graph.input.extend(inputs)
    onnx.checker.check_model(model)
    path = ROOT / "public" / "models" / "espcn-x3.onnx"
    onnx.save(model, path)

    # The rewrite must match the original at the size the original accepts.
    x = np.random.default_rng(1).random((1, 1, 224, 224), dtype=np.float32)
    outputs = []
    for file in (SOURCE, path):
        s = ort.InferenceSession(str(file), providers=["CPUExecutionProvider"])
        outputs.append(s.run(None, {s.get_inputs()[0].name: x})[0])
    difference = float(np.abs(outputs[0] - outputs[1]).max())
    print("max difference, original vs dynamic:", difference)
    assert difference < 1e-5
    return path


if __name__ == "__main__":
    main()
