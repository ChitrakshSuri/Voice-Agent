import json

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.config import Settings
from app.main import create_app


@pytest.fixture
def client():
    return TestClient(create_app(Settings(_env_file=None, ws_idle_timeout_s=30)))


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


@pytest.fixture
def echo_client():
    return TestClient(create_app(Settings(_env_file=None, ws_idle_timeout_s=30, echo_enabled=True)))


def test_echo_is_off_by_default(client):
    with client.websocket_connect("/ws") as ws:
        for i in range(20):
            ws.send_bytes(bytes([i]) * 640)
        ws.send_json({"type": "ping"})
        msg = ws.receive()
        assert msg.get("bytes") is None  # nothing echoed: the first thing back is the pong
        assert json.loads(msg["text"]) == {"type": "pong"}


def test_echo_and_pong_when_echo_enabled(echo_client):
    client = echo_client
    frames = [bytes([i]) * 640 for i in range(50)]  # 50 distinct 20 ms-ish PCM frames
    with client.websocket_connect("/ws") as ws:
        for f in frames:
            ws.send_bytes(f)
        ws.send_json({"type": "ping"})
        echoed = [ws.receive_bytes() for _ in frames]
        assert echoed == frames
        assert ws.receive_json() == {"type": "pong"}


def test_invalid_json_is_ignored(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_text("not json")
        ws.send_json({"type": "bogus"})
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}  # connection still healthy


def test_idle_connection_is_closed():
    app = create_app(Settings(_env_file=None, ws_idle_timeout_s=0.3))
    with TestClient(app).websocket_connect("/ws") as ws:
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()  # we send nothing, server must hang up
        assert exc.value.code == 4408
