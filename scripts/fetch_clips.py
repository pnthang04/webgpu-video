"""Create the test clips used by evaluate.py in data/eval/ (about 190 MB is downloaded, once).

    uv run --no-project --with pillow scripts/fetch_clips.py [clip ...]

Four clips are untouched 1080p frames of open movies, so the only compression in the test is the
one evaluate.py adds. The fifth is scrolling text, drawn here.
"""

import io
import random
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FRAMES = 24
"""Consecutive low-resolution frames, so that the encoder in evaluate.py sees real motion."""
REFERENCES = (3, 11, 19)
"""Frames whose full-size original is kept for scoring."""
OUT = Path(__file__).resolve().parent.parent / "data" / "eval"
XIPH = "https://media.xiph.org/"
CLIPS = {
    # name: (address of a frame, first frame, height kept). Licenses are listed in THIRD_PARTY.md.
    "animation": (XIPH + "BBB/BBB-1080-png/big_buck_bunny_{:05}.png", 3500, 1080),
    "dark": (XIPH + "sintel/sintel-1080-png/{:08}.png", 14500, 792),
    "face": (XIPH + "tearsofsteel/tearsofsteel-1080-png/graded_edit_final_{:05}.png", 7800, 792),
    "detail": (XIPH + "tearsofsteel/tearsofsteel-1080-png/graded_edit_final_{:05}.png", 1200, 792),
}


def movie(name: str):
    address, first, height = CLIPS[name]

    def frame(index: int) -> Image.Image:
        request = urllib.request.Request(address.format(first + index), headers={"User-Agent": "webgpu-video-tests/1.0"})
        image = Image.open(io.BytesIO(urllib.request.urlopen(request, timeout=60).read())).convert("RGB")
        top = (image.height - height) // 2
        return image.crop((0, top, 1920, top + height))

    with ThreadPoolExecutor(2) as pool:
        yield from pool.map(frame, range(FRAMES))


def text():
    rng = random.Random(1)
    words = "GPU shader video frame 1080p kernel buffer 30 fps pixel cache (3x3) = 27.45 dB; model + latency % WebGPU".split()
    page = Image.new("RGB", (1920, 1400), "white")
    draw = ImageDraw.Draw(page)
    y = 10
    while y < 1380:
        size = rng.choice([18, 22, 28, 40])
        ink, paper = rng.choice([("black", "white"), ("#d4d4d4", "#1e1e1e"), ("#0550ae", "#f6f8fa")])
        draw.rectangle((0, y, 1920, y + size * 1.5), fill=paper)
        draw.text((40, y + size * 0.15), " ".join(rng.choices(words, k=40)), fill=ink, font=ImageFont.load_default(size))
        y += int(size * 1.5)
    for index in range(FRAMES):
        yield page.crop((0, index * 5, 1920, index * 5 + 1080))


def main() -> None:
    for name in sys.argv[1:] or [*CLIPS, "text"]:
        folder = OUT / name
        folder.mkdir(parents=True, exist_ok=True)
        for index, image in enumerate(text() if name == "text" else movie(name)):
            for scale in (3, 4):
                small = image.resize((image.width // scale, image.height // scale), Image.BICUBIC)
                small.save(folder / f"x{scale}_{index:02}.png")
            if index in REFERENCES:
                image.save(folder / f"hr_{index:02}.png")
        print(name, "ready", flush=True)


if __name__ == "__main__":
    main()
