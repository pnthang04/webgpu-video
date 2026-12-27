"""Create screen recordings to test how well unchanged parts of the picture are skipped.

    uv run --no-project --with av --with numpy --with pillow scripts/make_screencast.py [360 480 ...]

Writes data/screencast-<height>.mp4: code being typed, a webcam picture in the corner taken from the
sample film, scrolling every 3 seconds and another page every 8 seconds, compressed with H.264.
"""

import random
import sys
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FPS, SECONDS, CRF = 30, 16, 23
WORDS = "const let return shader buffer (x, y) => { } if for vec4f = 0.5; // pixel".split()
TYPED = "let result = compute(frame) + weights[index];"

rng = random.Random(1)
pages = [[" ".join(rng.choices(WORDS, k=rng.randint(3, 9))) for _ in range(40)] for _ in range(2)]
font = ImageFont.load_default(26)


def screen(index: int) -> Image.Image:
    page, step = divmod(index, 8 * FPS)
    top = step // (3 * FPS) * 4
    image = Image.new("RGB", (1920, 1080), ["#1e1e1e", "#f6f8fa"][page % 2])
    draw = ImageDraw.Draw(image)
    ink = ["#d4d4d4", "#24292f"][page % 2]
    for row in range(26):
        if row != 12:
            draw.text((60, 20 + row * 40), pages[page % 2][top + row], fill=ink, font=font)
    typed = TYPED[: step // 4 % (len(TYPED) + 1)]
    draw.text((60, 500), typed, fill=ink, font=font)
    if index // 15 % 2:
        x = 62 + draw.textlength(typed, font=font)
        draw.rectangle((x, 502, x + 4, 532), fill=ink)
    return image


for height in map(int, sys.argv[1:] or ["360", "480"]):
    width = round(height * 16 / 9 / 2) * 2
    film = av.open(str(ROOT / "public/samples/big-buck-bunny-360p.mp4")).decode(video=0)
    camera = [frame.to_image() for frame, _ in zip(film, range(200))]
    path = ROOT / "data" / f"screencast-{height}.mp4"
    path.parent.mkdir(exist_ok=True)
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=FPS, options={"crf": str(CRF), "g": "150"})
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        for index in range(FPS * SECONDS):
            image = screen(index)
            image.paste(camera[index % len(camera)].resize((480, 270)), (1420, 790))
            frame = av.VideoFrame.from_ndarray(np.asarray(image.resize((width, height), Image.LANCZOS)), format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, FPS)
            output.mux(stream.encode(frame))
        output.mux(stream.encode())
    print(path.name, path.stat().st_size // 1024, "KB")
