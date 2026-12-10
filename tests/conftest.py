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
    if not request.module.__name__.endswith(("test_llm_live", "test_tts_live")):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("SMALLEST_API_KEY", raising=False)  # TTS is billed per character too


@pytest.fixture(autouse=True)
def _no_metrics_db_in_tests(monkeypatch):
    """Tests must not write a SQLite file into the repo. The store tests build their own TurnStore."""
    monkeypatch.setenv("METRICS_DB_PATH", "")


@pytest.fixture(autouse=True)
def _no_knowledge_database_unless_asked(monkeypatch):
    """The container's DATABASE_URL must not leak into offline tests: knowledge tests pass database_url explicitly."""
    monkeypatch.delenv("DATABASE_URL", raising=False)


@pytest.fixture(autouse=True)
def _hash_embeddings_in_tests(monkeypatch):
    """Offline tests use the deterministic hash embedder (the real local model is tested explicitly)."""
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hash")
