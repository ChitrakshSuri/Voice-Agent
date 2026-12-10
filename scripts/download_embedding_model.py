"""Download the ORIGINAL local embedding model (bge-small-en-v1.5, int8 ONNX export by Xenova), pinned and verified by SHA-256.
  python scripts/download_embedding_model.py [output_dir] [bge-small-en-v1.5]
Only needed while EMBEDDING_PROVIDER=onnx (the pre-hosted default, kept as the rollback path until the hosted index is validated).
Hosted BAAI/bge-m3 (EMBEDDING_PROVIDER=huggingface) downloads nothing and runs no local model."""
import hashlib
import sys
import urllib.request
from pathlib import Path

MODELS = {
    "bge-small-en-v1.5": ("Xenova/bge-small-en-v1.5", "ea104dacec62c0de699686887e3f920caeb4f3e3", {
        "onnx/model_quantized.onnx": ("model.onnx", "6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4"),
        "tokenizer.json": ("tokenizer.json", "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66")}),
}


def main() -> None:
    name = sys.argv[2] if len(sys.argv) > 2 else "bge-small-en-v1.5"
    repo, revision, files = MODELS[name]
    out = Path(sys.argv[1] if len(sys.argv) > 1 else f"models/{name}")
    out.mkdir(parents=True, exist_ok=True)
    for remote, (local, sha) in files.items():
        h = hashlib.sha256()
        with urllib.request.urlopen(f"https://huggingface.co/{repo}/resolve/{revision}/{remote}", timeout=300) as r, open(out / local, "wb") as f:
            while chunk := r.read(1 << 20):  # streamed: the 570 MB model is never held in memory
                h.update(chunk)
                f.write(chunk)
        if h.hexdigest() != sha:
            (out / local).unlink()
            sys.exit(f"SHA-256 mismatch for {remote}: expected {sha}, got {h.hexdigest()}")
        print(f"saved {out / local}")


if __name__ == "__main__":
    main()
