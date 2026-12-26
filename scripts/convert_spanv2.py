"""Convert the SPANV2 checkpoint to ONNX and to the flat weight file the WebGPU engine reads.

    uv run --no-project --with onnx --with onnxruntime --with numpy scripts/convert_spanv2.py

The ONNX file keeps the published structure and is the reference. For the engine, neighbouring linear
steps are merged, which changes no result but saves passes over memory:

* the attention step (1x1 convolution, addition, multiplication) joins the convolution before it;
* the two depthwise convolutions of the pixel branch and the final 1x1 convolution become one 5x5
  convolution of the input. At the outermost pixel this treats the image border slightly
  differently, so the comparison with ONNX leaves it out.
"""

import collections
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parent.parent
MODELS = {
    # name: (checkpoint, title)
    "spanv2-x4": ("scripts/spanv2-x4.pth", "SPANV2 x4"),
    "spanv2h-x4": ("scripts/spanv2h-x4.pth", "SPANV2-H x4"),  # Made by finetune_spanv2.py.
}
SCALE = 4
BLOCKS = 5


def read_checkpoint(path: Path) -> dict[str, np.ndarray]:
    """Read a PyTorch file without PyTorch. Only tensors are allowed, so the file cannot run code."""
    archive = zipfile.ZipFile(path)
    root = next(n for n in archive.namelist() if n.endswith("/data.pkl"))[: -len("data.pkl")]
    types = {"FloatStorage": np.float32, "HalfStorage": np.float16}

    def tensor(storage, offset, size, stride, *_):
        steps = [s * storage.itemsize for s in stride]
        return np.lib.stride_tricks.as_strided(storage[offset:], size, steps).astype(np.float32)

    class Reader(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) == ("collections", "OrderedDict"):
                return collections.OrderedDict
            if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                return tensor
            if module == "torch" and name in types:
                return name
            raise pickle.UnpicklingError(f"Not allowed: {module}.{name}")

        def persistent_load(self, item):
            return np.frombuffer(archive.read(f"{root}data/{item[2]}"), types[item[1]])

    state = Reader(archive.open(root + "data.pkl")).load()
    return state.get("params", state)


def build_onnx(state: dict[str, np.ndarray], path: Path) -> None:
    nodes, tensors = [], []

    def add(op: str, inputs: list[str], **attributes) -> str:
        output = f"{op}_{len(nodes)}"
        nodes.append(helper.make_node(op, inputs, [output], **attributes))
        return output

    def conv(x: str, name: str, group: int = 1) -> str:
        names = [n for n in (f"{name}.weight", f"{name}.bias") if n in state]
        tensors.extend(numpy_helper.from_array(state[n], n) for n in names)
        kernel = state[names[0]].shape[2]
        return add("Conv", [x, *names], kernel_shape=[kernel] * 2, pads=[kernel // 2] * 4, group=group)

    x = "input"
    for block in range(1, BLOCKS + 1):
        first = add("Relu", [conv(x, f"block_{block}.c1.conv")])
        second = add("Relu", [conv(first, f"block_{block}.c2.conv")])
        third = conv(second, f"block_{block}.c3.conv")
        if block == 1:
            x = add("Relu", [third])
        else:
            x = add("Mul", [add("Add", [x, third]), conv(third, f"block_{block}.guidance_map_conv")])
    joined = add("Concat", [conv("input", "conv_near", 3), x], axis=1)
    y = conv(conv(joined, "depthwise_conv", joined_channels(state)), "pointwise_conv")
    nodes.append(helper.make_node("DepthToSpace", [y], ["output"], blocksize=SCALE, mode="CRD"))
    value = lambda name, h, w: helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 3, h, w])
    graph = helper.make_graph(nodes, "spanv2", [value("input", "h", "w")], [value("output", "H", "W")], tensors)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def joined_channels(state: dict[str, np.ndarray]) -> int:
    return state["depthwise_conv.weight"].shape[0]


def build_engine_files(state: dict[str, np.ndarray], name: str, title: str) -> None:
    layers, blob = [], bytearray()

    def store(value: np.ndarray) -> int:
        offset = len(blob) // 4
        blob.extend(value.astype("<f4").tobytes())
        return offset

    for block in range(1, BLOCKS + 1):
        for step in (1, 2, 3):
            weight = state[f"block_{block}.c{step}.conv.weight"]
            out_ch, in_ch, kernel, _ = weight.shape
            layer = {"kernel": kernel, "inChannels": in_ch, "outChannels": out_ch}
            layer |= {"relu": step < 3 or block == 1, "weightOffset": store(weight)}
            layer["biasOffset"] = store(np.zeros(out_ch))
            if step == 3 and block > 1:
                guide = f"block_{block}.guidance_map_conv"
                layer["attention"] = {
                    "skip": len(layers) - 3,
                    "weightOffset": store(state[f"{guide}.weight"]),
                    "biasOffset": store(state[f"{guide}.bias"]),
                }
            layers.append(layer)

    near, depth, point = (state[f"{n}.weight"] for n in ("conv_near", "depthwise_conv", "pointwise_conv"))
    split = near.shape[0]
    pixel = np.zeros((split, 5, 5), np.float32)  # each branch channel as one 5x5 filter of one color
    for dy in range(3):
        for dx in range(3):
            pixel[:, dy : dy + 3, dx : dx + 3] += depth[:split, 0, dy, dx, None, None] * near[:, 0]
    color = np.repeat(np.arange(3), split // 3)
    merged = np.stack([np.tensordot(point[:, :split, 0, 0][:, color == c], pixel[color == c], 1) for c in range(3)], 1)
    head = {
        "inChannels": depth.shape[0] - split,
        "outChannels": point.shape[0],
        "pixelWeightOffset": store(merged),  # [out][color][5][5]
        "depthWeightOffset": store(depth[split:]),  # [in][3][3]
        "pointWeightOffset": store(point[:, split:]),  # [out][in]
    }
    manifest = {"name": title, "scale": SCALE, "layers": layers, "head": head}
    models = ROOT / "public" / "models"
    (models / f"{name}.bin").write_bytes(blob)
    (models / f"{name}.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")


def convert(name: str, source: str, title: str) -> None:
    state = read_checkpoint(ROOT / source)
    path = ROOT / "public" / "models" / f"{name}.onnx"
    build_onnx(state, path)
    build_engine_files(state, name, title)

    # Odd, non-square size so padding and row/column mix-ups are caught.
    height, width = 13, 18
    x = np.random.default_rng(7).random((1, 3, height, width), dtype=np.float32)
    y = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
    fixture = {"width": width, "height": height, "margin": 1}
    fixture["input"] = [round(float(v), 7) for v in x[0].transpose(1, 2, 0).ravel()]  # [y][x][color]
    fixture["output"] = [round(float(v), 6) for v in y[0].transpose(1, 2, 0).ravel()]
    (ROOT / "tests" / "fixtures" / f"{name}.json").write_text(json.dumps(fixture) + "\n", encoding="utf-8", newline="\n")
    print(f"{name}: {sum(v.size for v in state.values())} parameters, output {y.shape}")


if __name__ == "__main__":
    for name, (source, title) in MODELS.items():
        convert(name, source, title)
