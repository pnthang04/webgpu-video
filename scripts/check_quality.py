"""Quality gate for the model registry, run by CI and before changing which model is live.

    uv run --no-project --python 3.12 --with av --with onnxruntime --with numpy --with pillow \
        --with opencv-python-headless scripts/check_quality.py

It fails when a model file differs from the registry, when the live model does not beat bicubic by
the required margin on clean AND on compressed video, or when another registered model is better on
compressed video, which is what people really watch.
Only the sample clip in the repository is used, so this catches mistakes; it is not the benchmark.
evaluate.py is, and needs the larger clips from fetch_clips.py.
"""

import hashlib
import json
import sys
from pathlib import Path

import av
import numpy as np
import onnxruntime as ort
from PIL import Image

from evaluate import BORDER, LUMA, compress, psnr, upscale

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "public" / "models"
CLIP = ROOT / "public" / "samples" / "big-buck-bunny-360p.mp4"
RUN = 24
"""Consecutive frames, because the encoder needs real motion."""
SCORED = range(3, RUN, 5)
CONDITIONS = {"clean": None, "crf23": 23}


def read_frames() -> list[Image.Image]:
    with av.open(CLIP) as video:
        frames = [frame.to_image() for _, frame in zip(range(120 + RUN), video.decode(video=0))]
    return frames[-RUN:]


def gains(name: str, scale: int, frames: list[Image.Image]) -> dict[str, float]:
    session = ort.InferenceSession(str(MODELS / f"{name}.onnx"), providers=["CPUExecutionProvider"])
    unit = scale * 2  # H.264 needs even sizes.
    width, height = (side // unit * unit for side in frames[0].size)
    originals = [frame.crop((0, 0, width, height)) for frame in frames]
    small = [np.asarray(o.resize((width // scale, height // scale), Image.BICUBIC)) for o in originals]
    result = {}
    for condition, crf in CONDITIONS.items():
        inputs = small if crf is None else compress(small, crf)
        gain = []
        for index in SCORED:
            inside = (slice(BORDER, -BORDER),) * 2
            target = (np.asarray(originals[index], np.float32) / 255 @ LUMA)[inside]
            plain = Image.fromarray(inputs[index]).resize((width, height), Image.BICUBIC)
            plain = (np.asarray(plain, np.float32) / 255 @ LUMA)[inside]
            gain.append(psnr(target, upscale(session, inputs[index])[inside]) - psnr(target, plain))
        result[condition] = round(float(np.mean(gain)), 3)
    return result


def main() -> int:
    registry = json.loads((MODELS / "registry.json").read_text(encoding="utf-8"))
    live, problems = registry["live"], []
    for name, entry in registry["models"].items():
        for file, expected in entry["sha256"].items():
            if hashlib.sha256((MODELS / file).read_bytes()).hexdigest() != expected:
                problems.append(f"{file} is not the registered version")
    if live not in registry["models"]:
        problems.append(f"live model {live} is not registered")
    if problems:
        print("\n".join(problems))
        return 1

    frames = read_frames()
    measured = {name: gains(name, entry["scale"], frames) for name, entry in registry["models"].items()}
    print("| Model | " + " | ".join(f"{c}, dB over bicubic" for c in CONDITIONS) + " |")
    print("|---|" + "---:|" * len(CONDITIONS))
    for name, gain in measured.items():
        print(f"| {name}{' (live)' if name == live else ''} | " + " | ".join(f"{g:+.3f}" for g in gain.values()) + " |")
    for condition, required in registry["requiredGainDb"].items():
        if not measured[live][condition] >= required:  # Written so that NaN fails too.
            problems.append(f"{live} gains {measured[live][condition]} dB on {condition}, but {required} is required")
    decisive = registry["decideOn"]
    for name, gain in measured.items():
        if gain[decisive] > measured[live][decisive]:
            problems.append(f"{name} is better than the live model on {decisive}")
    print("\n" + ("\n".join(problems) or "Passed."))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
