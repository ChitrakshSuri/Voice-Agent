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


@pytest.fixture(autouse=True)
def _no_real_llm_in_offline_tests(request, monkeypatch):
    """Offline tests must never reach the real Anthropic API (it costs money). Without a key,
    create_app builds no real LLM client. Only the live test module keeps the key."""
    if request.module.__name__.endswith("test_llm_live"):
        return
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
