"""FastAPI entry point. Run with: uvicorn app.main:app --reload"""
from pathlib import Path

from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles

from app.config import Settings, get_settings
from app.session import Session
from app.utils.logging import setup_logging


CLIENT_DIR = Path(__file__).resolve().parent.parent / "client"


class NoCacheStaticFiles(StaticFiles):
    """Serve the client with `Cache-Control: no-cache` so edits show up on a normal reload
    (the browser still revalidates cheaply with ETag, it just never uses a stale copy)."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    setup_logging(settings.log_level)
    app = FastAPI(title="Voice Agent")

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        session = Session(ws, settings)
        await session.start()
        try:
            await session.run()
        finally:
            await session.close()

    # Mounted last: /health and /ws are matched first, everything else is a client file.
    app.mount("/", NoCacheStaticFiles(directory=CLIENT_DIR, html=True), name="client")
    return app


app = create_app()
