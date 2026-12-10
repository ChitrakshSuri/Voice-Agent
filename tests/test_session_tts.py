"""The whole loop (VAD -> STT -> LLM -> chunker -> TTS -> browser) with fakes for every provider."""
import json
import logging
import time

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.fake_tts import FakeTTS
from tests.test_session_llm import FakeLLM, speak
from tests.test_session_stt import FRAMES, FakeModel, FakeSTT, Records


def make(llm, tts, settings_kw=None):
    FakeSTT.instances.clear()
    # these test browsers send no playback_ended: the safety timeout (estimated end + margin) ends SPEAKING
    kw = {"speaking_margin_ms": 300, "barge_in_enabled": False, **(settings_kw or {})}  # barge-in has its own tests
    s = Settings(_env_file=None, ws_idle_timeout_s=10, **kw)
    app = create_app(s, vad_model=FakeModel(), stt_factory=lambda: FakeSTT(), llm=llm, tts_factory=lambda: tts)
    rec = Records()
    logging.getLogger().addHandler(rec)
    return TestClient(app), rec


class Browser:
    """Collects everything the server sends, text and binary, in order."""
    def __init__(self, ws):
        self.ws, self.msgs, self.audio, self.gens = ws, [], [], []

    def pump(self, until, timeout=8.0):
        end = time.monotonic() + timeout
        while not until():
            assert time.monotonic() < end, f"timed out; got {self.msgs}"
            msg = self.ws.receive()
            assert msg["type"] != "websocket.close", f"closed early ({msg.get('code')}): {self.msgs}"
            if msg.get("bytes") is not None:  # agent audio = 4-byte little-endian generation id + PCM16
                self.gens.append(int.from_bytes(msg["bytes"][:4], "little"))
                self.audio.append(msg["bytes"][4:])
            else:
                self.msgs.append(json.loads(msg["text"]))

    def states(self):
        return [m["state"] for m in self.msgs if m["type"] == "state"]

    def last_state(self):
        st = self.states()
        return st[-1] if st else None

    def errors(self):
        return [m["code"] for m in self.msgs if m["type"] == "error"]

    def pinged(self):
        self.ws.send_json({"type": "ping"})
        self.pump(lambda: self.msgs[-1] == {"type": "pong"} if self.msgs else False)


def wait_log(b, rec, event, n=1, timeout=8.0):
    end = time.monotonic() + timeout
    while len(rec.find(event)) < n:
        assert time.monotonic() < end, f"{event} never logged"
        b.ws.send_json({"type": "ping"})
        b.pump(lambda: b.msgs[-1] == {"type": "pong"})


def test_full_loop_audio_format_states_audio_and_metrics():
    llm = FakeLLM(["Hello there, my friend. How are you?"])
    tts = FakeTTS(chunk_ms=200)
    client, rec = make(llm, tts, {"first_chunk_min_words": 99})
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: b.states()[-2:] == ["speaking", "listening"])
    assert {"type": "audio_format", "sample_rate": 24000, "encoding": "pcm_s16le", "channels": 1} in b.msgs
    assert b.states() == ["listening", "thinking", "speaking", "listening"]  # a state message per real change
    assert tts.spoken == ["Hello there, my friend.", "How are you?"] and tts.ended == 1
    assert [a.decode().split()[0] for a in b.audio] == ["Hello", "How"]  # binary frames, in order
    final = [m for m in b.msgs if m["type"] == "transcript" and m.get("role") == "assistant" and m["final"]]
    assert final[-1]["text"] == "Hello there, my friend. How are you?"  # the text view is unchanged
    (m,) = rec.find("turn_metrics")
    assert m.outcome == "completed" and m.tts_chars == 35 and m.chunks == 2
    assert 0 <= m.turn_end_to_first_llm_delta_ms <= m.turn_end_to_first_audio_sent_ms
    assert tts.closed  # closed with the session


def test_user_speech_while_the_agent_is_speaking_is_ignored_then_works_again():
    llm = FakeLLM(["First answer here."], ["Second answer here."])
    tts = FakeTTS(chunk_ms=1200)
    client, rec = make(llm, tts)
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: "speaking" in b.states())
        speak(ws)  # talking over the agent (or the agent hearing itself)
        wait_log(b, rec, "ignored_while_speaking", n=2)  # at speech_start and again when the turn ends
        assert len(llm.calls) == 1 and tts.cancelled == 0  # no new answer, nothing cancelled
        assert not any(m.get("type") == "clear_audio" for m in b.msgs)
        b.pump(lambda: b.last_state() == "listening", timeout=10)  # playback estimated finished
        time.sleep(0.5)  # past the safety margin
        speak(ws)  # now it is the user's turn again
        b.pump(lambda: len(llm.calls) == 2 and b.states().count("listening") >= 3, timeout=10)
    assert [r.what for r in rec.find("ignored_while_speaking")] == ["speech_start", "turn"]
    assert llm.calls[1]["messages"][-1] == {"role": "user", "content": "hello world"}
    assert tts.spoken == ["First answer here.", "Second answer here."]


def test_new_speech_before_audio_starts_cancels_the_answer_and_the_tts():
    llm = FakeLLM(["Answer that never plays."], ["Second answer."])
    tts = FakeTTS(chunk_ms=200, first_delay=0.8)  # synthesis is slow: no audio yet when the user speaks again
    client, rec = make(llm, tts)
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        wait_log(b, rec, "chunk_ready")
        tts.first_delay = 0.0
        speak(ws)  # user talks before the first audio byte: NOT ignored, the pending answer is dropped
        b.pump(lambda: b.states().count("speaking") >= 1 and b.last_state() == "listening", timeout=10)
    assert tts.cancelled >= 1 and not rec.find("ignored_while_speaking")
    heard = [a.decode().split()[0] for a in b.audio]
    assert "Answer" not in heard  # the first answer was never audible
    assert tts.spoken[0] == "Answer that never plays."


def test_disconnect_cancels_and_closes_the_tts():
    llm = FakeLLM(["A fairly long answer to be cut off."])
    tts = FakeTTS(chunk_ms=3000)
    client, rec = make(llm, tts)
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: "speaking" in b.states())
    for _ in range(100):
        if tts.closed:
            break
        time.sleep(0.02)
    assert tts.closed and tts.cancelled >= 1
    assert rec.find("turn_metrics") and rec.find("turn_metrics")[0].outcome in ("cancelled", "completed")


def test_tts_failure_sends_error_keeps_the_text_and_the_session_alive():
    llm = FakeLLM(["Hello this will not be spoken."], ["Second one works."])
    tts = FakeTTS(chunk_ms=100, fail_on="Hello")
    client, rec = make(llm, tts)
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: b.last_state() == "listening" and "thinking" in b.states())
        assert b.errors() == ["tts_failed"]
        finals = [m["text"] for m in b.msgs if m["type"] == "transcript" and m.get("role") == "assistant" and m["final"]]
        assert finals == ["Hello this will not be spoken."]  # the answer is still on screen
        b.pinged()  # session alive
        speak(ws)
        b.pump(lambda: "Second one works." in [m["text"] for m in b.msgs if m["type"] == "transcript" and m.get("role") == "assistant" and m["final"]])
        b.pump(lambda: b.states().count("speaking") == 1 and b.last_state() == "listening", timeout=10)
    assert [a.decode().split()[0] for a in b.audio] == ["Second"]


def test_char_limit_stops_speaking_but_not_the_conversation():
    llm = FakeLLM(["Hello there, my friend. How are you today?"])
    tts = FakeTTS(chunk_ms=100)
    client, rec = make(llm, tts, {"tts_max_chars_per_session": 10, "first_chunk_min_words": 99})
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: b.last_state() == "listening" and "thinking" in b.states())
        assert b.errors() == ["tts_char_limit"] and tts.spoken == []
        b.pinged()  # still alive
    assert rec.find("tts_char_limit_reached")


def test_echo_enabled_is_a_debug_mode_without_tts():
    llm = FakeLLM(["Some answer."])
    tts = FakeTTS()
    client, rec = make(llm, tts, {"echo_enabled": True})
    with client.websocket_connect("/ws") as ws:
        ws.send_bytes(bytes(640))
        msgs = []
        while True:
            m = ws.receive()
            if m.get("bytes") is not None:
                assert m["bytes"] == bytes(640)  # the echo
                break
            msgs.append(json.loads(m["text"]))
    assert not tts.started and not any(m["type"] == "audio_format" for m in msgs)
    assert rec.find("tts_disabled")


def test_no_tts_means_phase6_behaviour_unchanged():
    llm = FakeLLM(["Plain text answer."])
    FakeSTT.instances.clear()
    s = Settings(_env_file=None, ws_idle_timeout_s=10)
    client = TestClient(create_app(s, vad_model=FakeModel(), stt_factory=lambda: FakeSTT(), llm=llm))
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: b.states()[-2:] == ["thinking", "listening"])
    assert b.audio == [] and not any(m["type"] == "audio_format" for m in b.msgs)
