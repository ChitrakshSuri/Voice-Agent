"""FastAPI entry point. Run with: uvicorn app.main:app --reload"""
from fastapi import FastAPI, WebSocket

from app.config import Settings, get_settings
from app.session import Session
from app.utils.logging import setup_logging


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

    return app


app = create_app()
