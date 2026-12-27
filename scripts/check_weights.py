"""Check that the converted models match the committed ones. Run it after the convert scripts.

    uv run --no-project --with numpy scripts/check_weights.py

The bytes may differ: merging layers adds many numbers, and the last bits of the sums depend on the CPU.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

LIMIT = 1e-5
ROOT = Path(__file__).resolve().parent.parent

failed = False
for path in sorted((ROOT / "public/models").glob("*-x*.bin")):
    committed = [
        subprocess.run(["git", "show", f"HEAD:public/models/{file}"], cwd=ROOT, capture_output=True, check=True).stdout
        for file in (path.name, path.with_suffix(".json").name)
    ]
    old, new = np.frombuffer(committed[0], np.float32), np.fromfile(path, np.float32)
    difference = float(np.abs(old - new).max()) if old.shape == new.shape else float("inf")
    same_layout = path.with_suffix(".json").read_bytes() == committed[1]
    ok = same_layout and difference <= LIMIT  # Also false for NaN.
    failed |= not ok
    print(f"{'ok  ' if ok else 'FAIL'} {path.stem}: largest difference {difference:.1e}, same layout: {same_layout}")
sys.exit(failed)
