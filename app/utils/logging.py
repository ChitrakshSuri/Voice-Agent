"""Structured JSON logging. Every line carries a session_id."""
import json
import logging
import sys
from contextvars import ContextVar
from datetime import datetime, timezone

# A ContextVar is like a global that is separate per asyncio task. Set it once when a
# session starts and every log line from that session (and tasks it spawns) has the ID.
session_id_var: ContextVar[str] = ContextVar("session_id", default="-")

# Attributes every LogRecord has; anything else was passed via `extra` and is logged too.
_STANDARD_ATTRS = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "asctime", "color_message"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "session_id": session_id_var.get(),
            "event": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _STANDARD_ATTRS:
                entry[key] = value
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    # HTTP/WebSocket client libraries can log request headers (incl. API keys) at DEBUG, and
    # log one INFO line per request: keep them quiet whatever LOG_LEVEL is.
    for noisy in ("websockets", "anthropic", "httpx", "httpx2", "httpcore"):
        logging.getLogger(noisy).setLevel(max(logging.WARNING, root.level))
    # Route uvicorn's own logs through the same JSON handler.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        lg.handlers.clear()
        lg.propagate = True


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
