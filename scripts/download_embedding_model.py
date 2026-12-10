"""Download the local embedding model (BAAI bge-small-en-v1.5, int8 ONNX export by Xenova), pinned to a revision
and verified by SHA-256. 384 dimensions (matches the vector(384) column), MIT-licensed upstream model, CPU only.
Run at Docker build time:  python scripts/download_embedding_model.py [output_dir]"""
import hashlib
import sys
import urllib.request
from pathlib import Path

REVISION = "ea104dacec62c0de699686887e3f920caeb4f3e3"  # Xenova/bge-small-en-v1.5
BASE = f"https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/{REVISION}"
FILES = {
    "onnx/model_quantized.onnx": ("model.onnx", "6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4"),
    "tokenizer.json": ("tokenizer.json", "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
}


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "models/bge-small-en-v1.5")
    out.mkdir(parents=True, exist_ok=True)
    for remote, (local, sha) in FILES.items():
        with urllib.request.urlopen(f"{BASE}/{remote}", timeout=120) as r:
            data = r.read()
        digest = hashlib.sha256(data).hexdigest()
        if digest != sha:
            sys.exit(f"SHA-256 mismatch for {remote}: expected {sha}, got {digest}")
        (out / local).write_bytes(data)
        print(f"saved {out / local} ({len(data)} bytes)")


if __name__ == "__main__":
    main()
