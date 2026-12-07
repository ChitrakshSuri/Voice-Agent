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


def test_echo_and_pong(client):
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
