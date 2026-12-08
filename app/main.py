"""FastAPI entry point. Run with: uvicorn app.main:app --reload"""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles

from app.config import Settings, get_settings
from app.pipeline.vad_model import SileroModel
from app.providers.llm_base import LLMProvider
from app.providers.llm_claude import ClaudeConfig, ClaudeLLM
from app.providers.stt_base import STTProvider
from app.providers.stt_deepgram import DeepgramConfig, DeepgramSTT
from app.providers.tts_base import TTSProvider
from app.providers.tts_smallest import SmallestConfig, SmallestTTS
from app.session import Session
from app.utils.logging import get_logger, setup_logging

log = get_logger("main")


CLIENT_DIR = Path(__file__).resolve().parent.parent / "client"


class NoCacheStaticFiles(StaticFiles):
    """Serve the client with `Cache-Control: no-cache` so edits show up on a normal reload
    (the browser still revalidates cheaply with ETag, it just never uses a stale copy)."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def create_app(
    settings: Settings | None = None,
    vad_model: SileroModel | None = None,
    stt_factory: Callable[[], STTProvider] | None = None,
    llm: LLMProvider | None = None,
    tts_factory: Callable[[], TTSProvider] | None = None,
) -> FastAPI:
    """`vad_model` / `stt_factory` can be injected (tests pass fakes); otherwise they're built
    from settings. A factory (not an instance) because every session needs its own connection."""
    settings = settings or get_settings()
    setup_logging(settings.log_level)

    if stt_factory is None and settings.stt_enabled:
        if settings.deepgram_api_key.get_secret_value():
            cfg = DeepgramConfig.from_settings(settings)
            stt_factory = lambda: DeepgramSTT(cfg)  # noqa: E731
        else:
            log.warning("stt_disabled", extra={"reason": "DEEPGRAM_API_KEY is not set"})

    if llm is None and settings.llm_enabled:
        if settings.anthropic_api_key.get_secret_value():
            llm = ClaudeLLM(ClaudeConfig.from_settings(settings))  # one shared client (connection pool)
        else:
            log.warning("llm_disabled", extra={"reason": "ANTHROPIC_API_KEY is not set"})

    if tts_factory is None and settings.tts_enabled:
        if settings.smallest_api_key.get_secret_value():
            tts_cfg = SmallestConfig.from_settings(settings)
            tts_factory = lambda: SmallestTTS(tts_cfg)  # noqa: E731  (one connection per session)
        else:
            log.warning("tts_disabled", extra={"reason": "SMALLEST_API_KEY is not set"})

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load the shared model ONCE per process, before the first user connects.
        if app.state.vad_model is None and settings.vad_enabled:
            app.state.vad_model = SileroModel(settings.vad_model_path)  # fails fast if file missing
            log.info("vad_model_loaded", extra={"path": settings.vad_model_path})
        if llm is not None:
            from app.prompts import load_system_prompt
            load_system_prompt(settings.llm_system_prompt_path)  # fail fast if the file is missing
        yield

    app = FastAPI(title="Voice Agent", lifespan=lifespan)
    app.state.vad_model = vad_model

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        session = Session(ws, settings, vad_model=app.state.vad_model, stt_factory=stt_factory, llm=llm, tts_factory=tts_factory)
        await session.start()
        try:
            await session.run()
        finally:
            await session.close()

    # Mounted last: /health and /ws are matched first, everything else is a client file.
    app.mount("/", NoCacheStaticFiles(directory=CLIENT_DIR, html=True), name="client")
    return app


app = create_app()
