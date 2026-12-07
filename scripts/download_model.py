"""Download the Silero VAD ONNX model, pinned to a release tag and verified by SHA-256.

Run at Docker build time so the container needs no network at runtime:
    python scripts/download_model.py [output_path]
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

VERSION = "v6.3"  # snakers4/silero-vad release tag (MIT license)
URL = f"https://raw.githubusercontent.com/snakers4/silero-vad/{VERSION}/src/silero_vad/data/silero_vad.onnx"
SHA256 = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "models/silero_vad.onnx")
    out.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as r:
        data = r.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:  # refuse a changed/tampered file
        sys.exit(f"SHA-256 mismatch for {URL}: expected {SHA256}, got {digest}")
    out.write_bytes(data)
    print(f"saved {out} ({len(data)} bytes, silero-vad {VERSION})")


if __name__ == "__main__":
    main()
