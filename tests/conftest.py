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
def _no_visitor_limits_in_tests(monkeypatch):
    """Quotas, the cost budget and the per-client session cap are tested explicitly (they pass their own settings); every other test runs unthrottled."""
    monkeypatch.setenv("BUDGET_ENABLED", "false")
    monkeypatch.setenv("WS_MAX_SESSIONS_PER_IP", "0")


@pytest.fixture(autouse=True)
def _hash_embeddings_in_tests(monkeypatch):
    """Offline tests use the deterministic hash embedder (the real local model is tested explicitly)."""
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hash")


@pytest.fixture(autouse=True)
def _no_hosted_embedding_credentials_in_tests(monkeypatch):
    """The container's real hosted-embedding credentials/settings must never leak into offline tests (they would reach real services, or hide
    missing-configuration behaviour). Hosted-provider tests pass their own settings and a mocked transport."""
    for name in ("HF_TOKEN", "HF_EMBEDDING_MODEL", "HF_EMBEDDING_ENDPOINT_URL", "HF_EMBEDDING_PROVIDER", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN",
                 "CLOUDFLARE_EMBEDDING_MODEL", "EMBEDDING_DIM"):
        monkeypatch.delenv(name, raising=False)
