"""FastAPI entry point. Run with: uvicorn app.main:app --reload"""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles

from app.config import Settings, get_settings
from app.pipeline.vad_model import SileroModel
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


def create_app(settings: Settings | None = None, vad_model: SileroModel | None = None) -> FastAPI:
    """`vad_model` can be injected (tests pass a fake); otherwise it's loaded at startup."""
    settings = settings or get_settings()
    setup_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load the shared model ONCE per process, before the first user connects.
        if app.state.vad_model is None and settings.vad_enabled:
            app.state.vad_model = SileroModel(settings.vad_model_path)  # fails fast if file missing
            log.info("vad_model_loaded", extra={"path": settings.vad_model_path})
        yield

    app = FastAPI(title="Voice Agent", lifespan=lifespan)
    app.state.vad_model = vad_model

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        session = Session(ws, settings, vad_model=app.state.vad_model)
        await session.start()
        try:
            await session.run()
        finally:
            await session.close()

    # Mounted last: /health and /ws are matched first, everything else is a client file.
    app.mount("/", NoCacheStaticFiles(directory=CLIENT_DIR, html=True), name="client")
    return app


app = create_app()
