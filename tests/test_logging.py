import json
import logging

from app.utils.logging import JsonFormatter, session_id_var


def _format(**extra):
    rec = logging.LogRecord("t", logging.INFO, __file__, 1, "hello", (), None)
    rec.__dict__.update(extra)
    return json.loads(JsonFormatter().format(rec))


def test_session_id_default_and_set():
    assert _format()["session_id"] == "-"
    token = session_id_var.set("abc123")
    try:
        out = _format(stage_ms=12)
    finally:
        session_id_var.reset(token)
    assert out["session_id"] == "abc123"
    assert out["event"] == "hello"
    assert out["stage_ms"] == 12
