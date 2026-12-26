"""Write the checksums of the model files into public/models/registry.json after a conversion.

    uv run --no-project scripts/register.py

This never changes which model is live. Do that by editing `live`; CI then runs check_quality.py.
"""

import hashlib
import json
from pathlib import Path

MODELS = Path(__file__).resolve().parent.parent / "public" / "models"


def main() -> None:
    path = MODELS / "registry.json"
    registry = json.loads(path.read_text(encoding="utf-8"))
    for name, entry in registry["models"].items():
        files = [f"{name}{suffix}" for suffix in (".bin", ".json", ".onnx")]
        entry["sha256"] = {f: hashlib.sha256((MODELS / f).read_bytes()).hexdigest() for f in files}
    path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
