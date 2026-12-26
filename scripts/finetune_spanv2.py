"""Teach the published SPANV2 weights to cope with H.264 compression. A light touch-up, not training.

    uv run --no-project --python 3.12 --with torch --with av --with numpy --with pillow \
        --with opencv-python-headless --with onnxruntime --with onnx scripts/finetune_spanv2.py --minutes 180

Run fetch_training.py first. Every clip is compressed at several quality levels, so the network sees
the same picture clean and damaged and learns which edges are real. The result is saved only when
it is better on held-out clips, averaged over all levels. It runs on a CPU, or on a GPU when there is one.
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from convert_spanv2 import BLOCKS, SCALE, read_checkpoint
from evaluate import compress
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
LEVELS = (None, 18, 21, 24, 27, 30)
"""Compression levels in training. Clean stays in, or the network forgets how to sharpen."""
HELD_OUT = 8
PATCH = 48
BATCH = 16
LUMA = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)


class SpanV2(torch.nn.Module):
    """The published network after its own reparameterization, the same graph as in convert_spanv2.py."""

    def __init__(self, state: dict[str, np.ndarray]) -> None:
        super().__init__()
        self.names = list(state)
        self.weights = torch.nn.ParameterList([torch.nn.Parameter(torch.tensor(state[n])) for n in self.names])

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        w = dict(zip(self.names, self.weights))

        def conv(x: torch.Tensor, name: str, groups: int = 1) -> torch.Tensor:
            weight = w[f"{name}.weight"]
            return F.conv2d(x, weight, w.get(f"{name}.bias"), padding=weight.shape[-1] // 2, groups=groups)

        x = image
        for block in range(1, BLOCKS + 1):
            y = F.relu(conv(x, f"block_{block}.c1.conv"))
            y = F.relu(conv(y, f"block_{block}.c2.conv"))
            y = conv(y, f"block_{block}.c3.conv")
            x = F.relu(y) if block == 1 else (x + y) * conv(y, f"block_{block}.guidance_map_conv")
        x = torch.cat([conv(image, "conv_near", 3), x], 1)
        x = conv(conv(x, "depthwise_conv", x.shape[1]), "pointwise_conv")
        return F.pixel_shuffle(x, SCALE)

    def state(self) -> dict[str, torch.Tensor]:
        return {n: p.detach().cpu().clone().contiguous() for n, p in zip(self.names, self.weights)}


def load_clips() -> tuple[np.ndarray, np.ndarray]:
    """Return originals [clip][frame][y][x][color] and small versions [clip][level][frame][y][x][color]."""
    large, small = [], []
    for folder in sorted((ROOT / "data" / "train").iterdir()):
        images = [Image.open(p) for p in sorted(folder.glob("*.png"))]
        shrunk = [np.asarray(i.resize((i.width // SCALE, i.height // SCALE), Image.BICUBIC)) for i in images]
        large.append(np.stack([np.asarray(i) for i in images]))
        small.append(np.stack([np.stack(shrunk if crf is None else compress(shrunk, crf)) for crf in LEVELS]))
    return np.stack(large), np.stack(small)


def as_input(images: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(images)).to(device).permute(0, 3, 1, 2).float() / 255


@torch.no_grad()
def score(model: SpanV2, large: np.ndarray, small: np.ndarray, device: str) -> list[float]:
    """Brightness PSNR for every compression level, averaged over clips."""
    luma, result = LUMA.to(device), []
    for level in range(len(LEVELS)):
        values = []
        for clip in range(len(large)):
            target = as_input(large[clip][[2, 4]], device)
            y = model(as_input(small[clip][level][[2, 4]], device)).clamp(0, 1)
            error = ((y - target) * luma).sum(1)[:, SCALE:-SCALE, SCALE:-SCALE]
            values += (-10 * torch.log10(error.square().mean((1, 2)))).tolist()
        result.append(float(np.mean(values)))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=180)
    parser.add_argument("--rate", type=float, default=2e-4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--check-every", type=float, default=5, help="minutes between checks on the held-out clips")
    parser.add_argument("--out", type=Path, default=ROOT / "scripts" / "spanv2h-x4.pth")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    large, small = load_clips()
    print(f"{len(large)} clips, {large.nbytes / 1e6:.0f} MB, on {device}", flush=True)
    seen, held = slice(None, -HELD_OUT), slice(-HELD_OUT, None)
    model = SpanV2(read_checkpoint(ROOT / "scripts" / "spanv2-x4.pth")).to(device).to(memory_format=torch.channels_last)
    start = score(model, large[held], small[held], device)
    print("published      " + " ".join(f"{v:7.3f}" for v in start), flush=True)
    average = [p.detach().clone() for p in model.parameters()]
    optimizer = torch.optim.Adam(model.parameters(), args.rate, betas=(0.9, 0.99))

    def batch() -> tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        for _ in range(BATCH):
            clip = rng.integers(len(large) - HELD_OUT)
            level, frame = rng.integers(len(LEVELS)), rng.integers(large.shape[1])
            top, left = rng.integers(small.shape[3] - PATCH + 1, size=2)
            x = small[clip, level, frame, top : top + PATCH, left : left + PATCH]
            t, l, size = top * SCALE, left * SCALE, PATCH * SCALE
            y = large[clip, frame, t : t + size, l : l + size]
            if rng.random() < 0.5:
                x, y = x[:, ::-1], y[:, ::-1]
            if rng.random() < 0.5:
                x, y = x.transpose(1, 0, 2), y.transpose(1, 0, 2)
            xs.append(x)
            ys.append(y)
        return as_input(np.stack(xs), device), as_input(np.stack(ys), device)

    best, step = float(np.mean(start)), 0
    begin = check = time.time()
    while (progress := (time.time() - begin) / (args.minutes * 60)) < 1:
        for group in optimizer.param_groups:
            group["lr"] = args.rate * max(0.02, 0.5 + 0.5 * math.cos(math.pi * progress)) * min(1, (step + 1) / 200)
        x, y = batch()
        loss = F.l1_loss(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1
        with torch.no_grad():
            decay = min(0.999, step / (step + 10))
            for a, p in zip(average, model.parameters()):
                a.lerp_(p, 1 - decay)
        if time.time() - check < args.check_every * 60 and step > 1:
            continue
        check = time.time()
        # Score and save the running average, which is steadier than the latest weights.
        latest = [p.detach().clone() for p in model.parameters()]
        with torch.no_grad():
            for p, a in zip(model.parameters(), average):
                p.copy_(a)
        now = score(model, large[held], small[held], device)
        better = float(np.mean(now)) > best
        if better:
            best = float(np.mean(now))
            torch.save({"params": model.state()}, args.out)
        with torch.no_grad():
            for p, l in zip(model.parameters(), latest):
                p.copy_(l)
        gains = " ".join(f"{a - b:+7.3f}" for a, b in zip(now, start))
        print(f"{(check - begin) / 60:5.0f} min {step:6} {gains}  loss {loss.item():.4f}{'  saved' if better else ''}", flush=True)


if __name__ == "__main__":
    main()
