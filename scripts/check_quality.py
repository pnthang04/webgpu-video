"""Quality gate: the model must beat bicubic upscaling on real video frames.

    uv run --with onnxruntime --with numpy --with pillow --with opencv-python-headless scripts/check_quality.py

Each frame is shrunk three times, enlarged again both ways, and compared with the original.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CLIP = ROOT / "public" / "samples" / "big-buck-bunny-360p.mp4"
SCALE = 3
FRAMES = 20
MIN_GAIN_DB = 0.2


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    border = SCALE  # Edge pixels depend on padding, so they are left out, as is usual for this metric.
    diff = (a - b)[border:-border, border:-border]
    return float(-10 * np.log10(np.mean(diff**2)))


def main() -> int:
    model = ort.InferenceSession(str(ROOT / "public/models/espcn-x3.onnx"), providers=["CPUExecutionProvider"])
    clip = cv2.VideoCapture(str(CLIP))
    total = int(clip.get(cv2.CAP_PROP_FRAME_COUNT))
    bicubic, network = [], []
    for index in np.linspace(0, total - 1, FRAMES).astype(int):
        clip.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = clip.read()
        if not ok:
            raise RuntimeError(f"Cannot read frame {index}")
        luma = np.asarray(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("YCbCr"))[..., 0]
        height, width = (side // SCALE * SCALE for side in luma.shape)
        original = luma[:height, :width]
        small = Image.fromarray(original).resize((width // SCALE, height // SCALE), Image.BICUBIC)
        target = original.astype(np.float32) / 255
        enlarged = np.asarray(small.resize((width, height), Image.BICUBIC), dtype=np.float32) / 255
        x = np.asarray(small, dtype=np.float32)[None, None] / 255
        y = np.clip(model.run(None, {model.get_inputs()[0].name: x})[0][0, 0], 0, 1)
        bicubic.append(psnr(target, enlarged))
        network.append(psnr(target, y))

    gain = float(np.mean(network) - np.mean(bicubic))
    report = {
        "frames": FRAMES,
        "bicubicPsnr": round(float(np.mean(bicubic)), 2),
        "modelPsnr": round(float(np.mean(network)), 2),
        "gainDb": round(gain, 2),
        "worstFrameGainDb": round(float(np.min(np.subtract(network, bicubic))), 2),
        "requiredGainDb": MIN_GAIN_DB,
    }
    print(json.dumps(report, indent=2))
    return 0 if gain >= MIN_GAIN_DB else 1


if __name__ == "__main__":
    sys.exit(main())
