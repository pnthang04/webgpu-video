"""Fetch a small part of the REDS video dataset for finetune_spanv2.py into data/train/ (about 200 MB).

    uv run --no-project --python 3.12 --with pillow scripts/fetch_training.py

REDS (Nah et al., CC BY 4.0) is real camera footage, and none of it is in the test clips. Only the
frames needed are read out of the 34 GB archive, and a square is kept of each.
"""

import io
import struct
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

URL = "https://huggingface.co/datasets/snah/REDS/resolve/main/train_sharp.zip"
OUT = Path(__file__).resolve().parent.parent / "data" / "train"
CLIPS = range(0, 240, 3)
FRAMES = range(40, 46)
SIZE = 448


def read(start: int, length: int) -> bytes:
    headers = {"User-Agent": "webgpu-video-training/1.0", "Range": f"bytes={start}-{start + length - 1}"}
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(URL, headers=headers), timeout=60) as response:
                if response.status != 206:
                    raise RuntimeError("The server ignored the range")
                return response.read()
        except OSError:
            if attempt == 3:
                raise
    raise AssertionError


class Remote(io.RawIOBase):
    """Just enough of a file for zipfile to read the list of contents at the end."""

    def __init__(self) -> None:
        request = urllib.request.Request(URL, method="HEAD", headers={"User-Agent": "webgpu-video-training/1.0"})
        self.size = int(urllib.request.urlopen(request, timeout=60).headers["Content-Length"])
        self.position = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def readinto(self, buffer) -> int:
        length = min(len(buffer), self.size - self.position)
        if length <= 0:
            return 0
        buffer[:length] = read(self.position, length)
        self.position += length
        return length


def fetch(job: tuple[zipfile.ZipInfo, Path, int]) -> None:
    entry, path, clip = job
    if path.exists():
        return
    raw = read(entry.header_offset, 30 + 512 + entry.compress_size)
    name, extra = struct.unpack("<HH", raw[26:30])
    body = raw[30 + name + extra :][: entry.compress_size]
    if entry.compress_type != zipfile.ZIP_STORED:
        import zlib

        body = zlib.decompressobj(-15).decompress(body)
    image = Image.open(io.BytesIO(body)).convert("RGB")
    left = clip * 37 % (image.width - SIZE) // 4 * 4  # Somewhere else in every clip.
    top = clip * 53 % (image.height - SIZE) // 4 * 4
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    image.crop((left, top, left + SIZE, top + SIZE)).save(temporary, "PNG")
    temporary.replace(path)


def main() -> None:
    entries = {i.filename: i for i in zipfile.ZipFile(io.BufferedReader(Remote(), 1 << 20)).infolist()}
    jobs = []
    for clip in CLIPS:
        for frame in FRAMES:
            suffix = f"{clip:03}/{frame:08}.png"
            entry = next(e for n, e in entries.items() if n.endswith(suffix))
            jobs.append((entry, OUT / suffix, clip))
    with ThreadPoolExecutor(4) as pool:
        for count, _ in enumerate(pool.map(fetch, jobs), 1):
            if count % 60 == 0:
                print(f"{count}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
