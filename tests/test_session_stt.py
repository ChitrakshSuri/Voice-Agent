"""Session wiring: VAD -> gate -> STT -> turn detector, using a FAKE VAD model and FAKE STT."""
import asyncio
import json
import time
import logging

import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.providers.stt_base import STTEvent, STTProvider


class FakeModel:  # loud audio = speech
    def infer(self, x, state):
        return (0.9 if float(np.abs(x[0, 64:]).max()) > 0.1 else 0.02), state


class FakeSTT(STTProvider):
    instances: list = []

    def __init__(self, answer_finalize=True, fatal_after_audio=False):
        self.audio, self.finalized, self.started, self.closed = [], 0, False, False
        self.answer_finalize, self.fatal_after_audio = answer_finalize, fatal_after_audio
        self._q: asyncio.Queue = asyncio.Queue()
        FakeSTT.instances.append(self)

    async def start(self):
        self.started = True

    async def send_audio(self, pcm16):
        first = not self.audio
        self.audio.append(pcm16)
        if first:
            self._q.put_nowait(STTEvent("interim", "hello"))
        if self.fatal_after_audio:
            self._q.put_nowait(STTEvent("error", message="Deepgram unreachable after retries", fatal=True))

    async def finalize(self):
        self.finalized += 1
        if self.answer_finalize:
            self._q.put_nowait(STTEvent("final", "hello world", speech_final=True, from_finalize=True))

    async def events(self):
        while True:
            ev = await self._q.get()
            yield ev
            if ev.kind == "closed":
                return

    async def close(self):
        self.closed = True
        self._q.put_nowait(STTEvent("closed"))


LOUD = np.full(320, 16000, dtype="<i2").tobytes()
QUIET = bytes(640)
FRAMES = [QUIET] * 10 + [LOUD] * 25 + [QUIET] * 40  # 200 ms, 500 ms, 800 ms


class Records(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)

    def find(self, event):
        return [r for r in self.records if r.getMessage() == event]


def make(settings_kw=None, **fake_kw):
    FakeSTT.instances.clear()
    s = Settings(_env_file=None, ws_idle_timeout_s=5, **(settings_kw or {}))
    app = create_app(s, vad_model=FakeModel(), stt_factory=lambda: FakeSTT(**fake_kw))
    rec = Records()  # attach AFTER create_app (it resets the root handlers)
    logging.getLogger().addHandler(rec)
    return TestClient(app), rec


def read_until(ws, done):
    """Collect messages until done(texts) is true; fail (not hang) if the server closes."""
    texts, bins = [], 0
    while not done(texts):
        msg = ws.receive()
        assert msg["type"] != "websocket.close", f"closed early (code {msg.get('code')}), got {texts}"
        if msg.get("bytes") is not None:
            bins += 1
        else:
            texts.append(json.loads(msg["text"]))
    return texts, bins


def test_gating_sends_only_speech_with_preroll_finalizes_and_ends_the_turn():
    client, rec = make({"stt_gating": True})
    with client.websocket_connect("/ws") as ws:
        for f in FRAMES:
            ws.send_bytes(f)
        texts, _ = read_until(ws, lambda t: any(m.get("type") == "transcript" and m["final"] for m in t))
        fake = FakeSTT.instances[0]
        assert fake.started  # pre-connected as soon as the session started
        assert [(m["type"], m.get("speaking", m.get("final"))) for m in texts] == [
            ("vad", True), ("transcript", False), ("vad", False), ("transcript", True)]
        assert [m["text"] for m in texts if m["type"] == "transcript"] == ["hello", "hello world"]

        sent, everything = b"".join(fake.audio), b"".join(FRAMES)
        assert sent in everything  # one contiguous slice: nothing lost, nothing duplicated
        assert LOUD * 25 in sent  # every speech frame went out
        assert len(sent) < len(everything)  # silence was NOT sent (gating)
        assert fake.finalized == 1  # Finalize at speech_end
        # give the turn loop a moment, then check the turn was logged with its metrics
        for _ in range(100):
            if rec.find("turn_end"):
                break
            ws.send_json({"type": "ping"})
            ws.receive()
    turn = rec.find("turn_end")[0]
    assert (turn.turn, turn.reason, turn.text) == (1, "final", "hello world")
    assert turn.speech_end_to_final_ms >= 0
    assert fake.closed  # provider closed with the session


def test_gating_off_streams_continuously_without_duplicating_the_preroll():
    client, _ = make({"stt_gating": False})
    with client.websocket_connect("/ws") as ws:
        for f in FRAMES:
            ws.send_bytes(f)
        read_until(ws, lambda t: any(m.get("type") == "transcript" and m["final"] for m in t))
        sent, everything = b"".join(FakeSTT.instances[0].audio), b"".join(FRAMES)
    assert everything.startswith(sent)  # a clean prefix: starts at frame 0, no repeats
    assert len(sent) > len(LOUD * 25) + 10 * 640  # including the leading silence


def test_slow_stt_falls_back_to_timeout_with_interim_text():
    client, rec = make({"turn_stt_timeout_ms": 300, "stt_gating": True}, answer_finalize=False)
    with client.websocket_connect("/ws") as ws:
        for f in FRAMES:
            ws.send_bytes(f)
        read_until(ws, lambda t: any(m.get("type") == "vad" and not m["speaking"] for m in t))
        deadline = time.monotonic() + 5
        while not rec.find("turn_end") and time.monotonic() < deadline:  # STT never answers Finalize: the timer must end the turn
            ws.send_json({"type": "ping"})
            ws.receive()
            time.sleep(0.02)
    turn = rec.find("turn_end")[0]
    assert (turn.reason, turn.text) == ("timeout", "hello")  # the interim words, not nothing
    assert 250 <= turn.speech_end_to_final_ms <= 1500


def test_audio_limit_closes_with_terminal_code_and_error_message():
    client, rec = make({"stt_max_audio_s": 0.5})
    with client.websocket_connect("/ws") as ws:
        for f in FRAMES:
            ws.send_bytes(f)
        errors, close = [], None
        for _ in range(500):
            msg = ws.receive()
            if msg["type"] == "websocket.close":
                close = msg["code"]
                break
            if msg.get("text") and json.loads(msg["text"])["type"] == "error":
                errors.append(json.loads(msg["text"]))
    assert close == 4410
    assert errors and errors[0]["code"] == "audio_limit"
    assert rec.find("stt_audio_limit_reached")


def test_max_session_duration_closes_with_terminal_code():
    client, _ = make({"max_session_s": 0.4})
    with client.websocket_connect("/ws") as ws:
        got = [ws.receive() for _ in range(2)]  # error message, then close
    assert json.loads(got[0]["text"])["code"] == "max_session"
    assert got[1]["type"] == "websocket.close" and got[1]["code"] == 4409


def test_fatal_stt_error_is_reported_to_the_browser_and_audio_stops():
    client, _ = make(fatal_after_audio=True)
    with client.websocket_connect("/ws") as ws:
        for f in FRAMES:
            ws.send_bytes(f)
        texts, _ = read_until(ws, lambda t: any(m.get("type") == "error" for m in t))
    assert [m for m in texts if m["type"] == "error"][0]["code"] == "stt_failed"
    assert len(FakeSTT.instances[0].audio) <= 2  # nothing keeps flowing to a dead provider
