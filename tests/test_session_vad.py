"""Session wiring test using a FAKE model (loud audio = speech), so no real model is needed."""
import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


class FakeModel:
    def infer(self, x, state):
        loud = float(np.abs(x[0, 64:]).max()) > 0.1
        return (0.9 if loud else 0.02), state


LOUD = (np.full(320, 16000, dtype="<i2")).tobytes()
QUIET = bytes(640)


def test_vad_messages_sent_and_echo_unchanged():
    # Short idle timeout: if the vad messages never come, the server hangs up and the test
    # fails fast instead of hanging forever.
    settings = Settings(_env_file=None, ws_idle_timeout_s=3)
    client = TestClient(create_app(settings, vad_model=FakeModel()))
    frames = [QUIET] * 10 + [LOUD] * 25 + [QUIET] * 40  # 200 ms, 500 ms, 800 ms
    echoed, vad = [], []
    with client.websocket_connect("/ws") as ws:
        for f in frames:
            ws.send_bytes(f)
        while len(vad) < 2:
            msg = ws.receive()
            assert msg["type"] != "websocket.close", f"closed early, vad messages so far: {vad}"
            if msg.get("bytes") is not None:
                echoed.append(msg["bytes"])
            else:
                vad.append(msg["text"])
    assert vad == ['{"type":"vad","speaking":true}', '{"type":"vad","speaking":false}']
    assert echoed == frames[: len(echoed)]  # echo identical and in order
