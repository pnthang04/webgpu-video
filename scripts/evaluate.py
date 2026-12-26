"""Score every model on the clips from fetch_clips.py, with and without H.264 compression.

    uv run --no-project --with av --with onnxruntime --with numpy --with pillow --with opencv-python-headless \
        scripts/evaluate.py [--models spanv2-x4,...] [--out docs/benchmarks/quality.json]

Every clip is shrunk, compressed at several quality levels (a higher CRF means smaller and worse),
enlarged again, and compared with the original on brightness only. Bicubic from the same input is the
baseline, so the gain is what the model adds over a plain resize.
"""

import argparse
import io
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import cv2
import numpy as np
import onnxruntime as ort
from av.video.reformatter import Colorspace
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CLIPS = ROOT / "data" / "eval"
CRFS = (None, 18, 23, 28)
BORDER = 4
LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def compress(frames: list[np.ndarray], crf: int) -> list[np.ndarray]:
    """Encode and decode with x264, the way a small web video would be."""
    height, width = frames[0].shape[:2]
    buffer = io.BytesIO()
    with av.open(buffer, "w", format="mp4") as output:
        stream = output.add_stream("libx264", rate=24, options={"crf": str(crf), "preset": "medium", "threads": "1"})
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        for frame in frames:
            picture = av.VideoFrame.from_ndarray(frame, format="rgb24")
            output.mux(stream.encode(picture.reformat(format="yuv420p", dst_colorspace=Colorspace.ITU709)))
        output.mux(stream.encode())
    buffer.seek(0)
    with av.open(buffer) as video:
        decoded = [f.reformat(format="rgb24", src_colorspace=Colorspace.ITU709).to_ndarray() for f in video.decode(video=0)]
    assert len(decoded) == len(frames)
    return decoded


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    return float(-10 * np.log10(np.mean((a - b) ** 2)))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma**2, blur(b * b) - mb**2, blur(a * b) - ma * mb
    c1, c2 = 0.01**2, 0.03**2
    return float(np.mean((2 * ma * mb + c1) * (2 * cov + c2) / ((ma**2 + mb**2 + c1) * (va + vb + c2))))


def upscale(session: ort.InferenceSession, small: np.ndarray) -> np.ndarray:
    """Return the enlarged brightness."""
    x = small.astype(np.float32) / 255
    source = session.get_inputs()[0]
    if source.shape[1] == 1:
        return np.clip(session.run(None, {source.name: (x @ LUMA)[None, None]})[0][0, 0], 0, 1)
    y = session.run(None, {source.name: x.transpose(2, 0, 1)[None]})[0][0]
    return np.clip(y, 0, 1).transpose(1, 2, 0) @ LUMA


def score(clip: str, models: list[str]) -> list[dict]:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    rows = []
    references = {int(p.stem[3:]): np.asarray(Image.open(p)) for p in sorted((CLIPS / clip).glob("hr_*.png"))}
    for scale in sorted({int(name.rsplit("-x", 1)[1]) for name in models}):
        clean = [np.asarray(Image.open(p)) for p in sorted((CLIPS / clip).glob(f"x{scale}_*.png"))]
        sessions = {
            name: ort.InferenceSession(str(ROOT / "public/models" / f"{name}.onnx"), options, ["CPUExecutionProvider"])
            for name in models
            if name.endswith(f"-x{scale}")
        }
        for crf in CRFS:
            frames = clean if crf is None else compress(clean, crf)
            scores: dict[str, list] = {}
            for index, original in references.items():
                target = (original.astype(np.float32) / 255 @ LUMA)[BORDER:-BORDER, BORDER:-BORDER]
                size = (original.shape[1], original.shape[0])
                plain = np.asarray(Image.fromarray(frames[index]).resize(size, Image.BICUBIC), np.float32) / 255 @ LUMA
                for name, result in [("bicubic", plain), *((n, upscale(s, frames[index])) for n, s in sessions.items())]:
                    result = result[BORDER:-BORDER, BORDER:-BORDER]
                    scores.setdefault(name, []).append((psnr(target, result), ssim(target, result)))
            base = np.mean(scores.pop("bicubic"), 0)
            for name, values in scores.items():
                mean = np.mean(values, 0)
                rows.append(
                    {
                        "clip": clip,
                        "crf": crf,
                        "model": name,
                        "bicubicPsnr": round(float(base[0]), 2),
                        "psnrGain": round(float(mean[0] - base[0]), 2),
                        "bicubicSsim": round(float(base[1]), 4),
                        "ssimGain": round(float(mean[1] - base[1]), 4),
                    }
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="espcn-x3,spanv2-x4")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    models = args.models.split(",")
    clips = sorted(p.name for p in CLIPS.iterdir())
    with ProcessPoolExecutor(3) as pool:
        rows = [row for part in pool.map(score, clips, [models] * len(clips)) for row in part]

    label = lambda crf: "clean" if crf is None else f"CRF {crf}"
    for metric, digits in (("psnrGain", 2), ("ssimGain", 4)):
        print(f"\n{metric} over bicubic\n{'model':14}{'video':8}" + "".join(f"{c:>11}" for c in clips) + f"{'mean':>11}")
        for name in models:
            for crf in CRFS:
                values = [next(r[metric] for r in rows if (r["clip"], r["crf"], r["model"]) == (c, crf, name)) for c in clips]
                print(f"{name:14}{label(crf):8}" + "".join(f"{v:>+11.{digits}f}" for v in [*values, np.mean(values)]))
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
