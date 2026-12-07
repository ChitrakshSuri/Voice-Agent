from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "silero_vad.onnx"


@pytest.fixture(scope="session")
def silero_model():
    if not MODEL_PATH.exists():
        pytest.skip(f"VAD model not found at {MODEL_PATH}; run: python scripts/download_model.py")
    from app.pipeline.vad_model import SileroModel

    return SileroModel(str(MODEL_PATH))
