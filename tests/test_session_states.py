"""Phase 8: the state machine inside a real Session (fake VAD model, STT, LLM and TTS): playback truth,
races, disconnects in every state, crashing stages, timeouts."""
import time

import pytest

from app.pipeline.conversation_state import State
from app.providers.tts_base import TTSEvent
from app.session import Session
from tests.fake_tts import FakeTTS
from tests.test_session_llm import FakeLLM, speak
from tests.test_session_stt import FakeSTT
from tests.test_session_tts import Browser, make, wait_log


def transitions(rec):
    return [(getattr(r, "from"), r.to, r.trigger, r.reason) for r in rec.find("state_transition")]


def wait_for(cond, timeout=6.0):
    end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < end, "condition never became true"
        time.sleep(0.02)


def closed_log(rec):
    wait_for(lambda: rec.find("session_closed"))
    return rec.find("session_closed")[-1]


# ---------- playback truth ----------
def to_speaking_and_done(b, rec):
    speak(b.ws)
    b.pump(lambda: "speaking" in b.states())
    wait_log(b, rec, "turn_metrics")  # the server has sent every audio frame


def test_speaking_ends_when_the_browser_reports_playback_ended():
    client, rec = make(FakeLLM(["Hello there, my friend."]), FakeTTS(chunk_ms=200),
                       {"speaking_margin_ms": 20000, "playback_settle_ms": 50})
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        to_speaking_and_done(b, rec)
        ws.send_json({"type": "playback_started"})
        time.sleep(0.3)
        b.pinged()
        assert b.last_state() == "speaking"  # sent everything, but the browser is still playing
        ws.send_json({"type": "playback_ended"})
        b.pump(lambda: b.last_state() == "listening", timeout=3)
    assert ("speaking", "listening", "playback_ended", "browser_playback_ended") in transitions(rec)


def test_playback_ended_without_a_started_report_or_before_tts_finished_does_not_end_speaking():
    llm = FakeLLM(["Hello there, my friend."])
    client, rec = make(llm, FakeTTS(chunk_ms=200), {"speaking_margin_ms": 20000, "playback_settle_ms": 50})
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        to_speaking_and_done(b, rec)
        ws.send_json({"type": "playback_ended"})  # stale / unmatched: there was no playback_started
        time.sleep(0.4)
        b.pinged()
        assert b.last_state() == "speaking"


def test_a_late_frame_restarts_playback_during_the_settle_wait():
    client, rec = make(FakeLLM(["Hello there, my friend."]), FakeTTS(chunk_ms=200),
                       {"speaking_margin_ms": 20000, "playback_settle_ms": 400})
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        to_speaking_and_done(b, rec)
        ws.send_json({"type": "playback_started"})
        ws.send_json({"type": "playback_ended"})  # drained ...
        time.sleep(0.1)
        ws.send_json({"type": "playback_started"})  # ... but a late frame restarted it inside the settle window
        time.sleep(0.6)
        b.pinged()
        assert b.last_state() == "speaking"
        ws.send_json({"type": "playback_ended"})
        b.pump(lambda: b.last_state() == "listening", timeout=3)


def test_lost_playback_ended_is_covered_by_the_safety_timeout():
    client, rec = make(FakeLLM(["Hello there, my friend."]), FakeTTS(chunk_ms=200), {"speaking_margin_ms": 300})
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: b.states()[-2:] == ["speaking", "listening"])  # the browser never says anything
    assert ("speaking", "listening", "playback_ended", "safety_timeout") in transitions(rec)
    assert rec.find("speaking_timeout")


# ---------- races ----------
def test_speech_during_thinking_cancels_and_merges_and_the_machine_shows_it():
    llm = FakeLLM(["HANG"], ["Second answer."])
    client, rec = make(llm, FakeTTS(chunk_ms=200))
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: "thinking" in b.states())
        speak(ws)
        b.pump(lambda: len(llm.calls) == 2 and b.last_state() == "listening" and "speaking" in b.states(), timeout=10)
    assert ("thinking", "listening", "speech_start", "user_speaking") in transitions(rec)
    assert llm.calls[1]["messages"][-1]["content"] == "hello world hello world"  # merged question
    assert llm.cancelled == 1


def test_speech_during_speaking_is_ignored_with_barge_in_off():
    llm = FakeLLM(["First answer here."])
    client, rec = make(llm, FakeTTS(chunk_ms=1200), {"speaking_margin_ms": 300})
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: "speaking" in b.states())
        speak(ws)
        wait_log(b, rec, "ignored_while_speaking", n=2)
        assert len(llm.calls) == 1 and not any(m.get("type") == "clear_audio" for m in b.msgs)
        assert b.last_state() == "speaking"
    t = transitions(rec)
    assert ("speaking", "speaking", "speech_start", "ignored_barge_in_off") in t
    assert ("speaking", "speaking", "turn_end", "ignored_barge_in_off") in t
    assert not [x for x in t if x[1] == "interrupted"]


def test_barge_in_flag_alone_does_not_change_phase_8_behaviour():
    llm = FakeLLM(["First answer here."])
    client, rec = make(llm, FakeTTS(chunk_ms=1200), {"speaking_margin_ms": 300, "barge_in_enabled": True})
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: "speaking" in b.states())
        speak(ws)
        wait_log(b, rec, "ignored_while_speaking", n=2)
    assert rec.find("barge_in_not_implemented") and "interrupted" not in b.states()


# ---------- disconnect in every state ----------
@pytest.mark.parametrize("state", ["listening", "thinking", "speaking"])
def test_disconnect_in_each_state_closes_everything_and_logs_state_totals(state):
    tts = FakeTTS(chunk_ms=200, first_delay=5.0 if state == "thinking" else 0.0)
    client, rec = make(FakeLLM(["Hello there, my friend."]), tts, {"speaking_margin_ms": 20000})
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        if state != "listening":
            speak(ws)
        b.pump(lambda: state in b.states())  # (also makes sure the session is fully started before we leave)
    done = closed_log(rec)
    assert tts.closed and FakeSTT.instances[0].closed
    assert (state, "closed", "disconnect", "session_closing") in transitions(rec)
    totals = done.state_totals_ms
    assert "listening" in totals and (state == "listening" or state in totals)
    assert done.illegal_transitions == 0


# ---------- a crashing stage must not kill the session ----------
def alive(b):
    b.pinged()


def test_audio_stage_crash_is_reported_restarted_and_the_next_turn_works(monkeypatch):
    from tests import test_session_stt as stt_mod
    calls = {"n": 0}
    orig = stt_mod.FakeModel.infer

    def flaky(self, x, state):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("vad exploded")
        return orig(self, x, state)

    monkeypatch.setattr(stt_mod.FakeModel, "infer", flaky)
    llm = FakeLLM(["Fine."])
    client, rec = make(llm, FakeTTS(chunk_ms=100), {"speaking_margin_ms": 200})
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        for _ in range(5):
            ws.send_bytes(bytes(640))
        b.pump(lambda: "stage_failed" in b.errors())
        speak(ws)
        b.pump(lambda: "speaking" in b.states(), timeout=10)
    assert [r.stage for r in rec.find("stage_crashed")] == ["audio"] and rec.find("stage_restarted")


def test_stt_stage_crash_is_reported_and_the_session_stays_up():
    class DyingSTT(FakeSTT):
        async def events(self):
            raise RuntimeError("stt events broke")
            yield  # pragma: no cover

    FakeSTT.instances.clear()
    from fastapi.testclient import TestClient
    from app.config import Settings
    from app.main import create_app
    import logging
    from tests.test_session_stt import FakeModel, Records
    app = create_app(Settings(_env_file=None, ws_idle_timeout_s=5), vad_model=FakeModel(),
                     stt_factory=lambda: DyingSTT(), llm=FakeLLM(["x"]))
    rec = Records(); logging.getLogger().addHandler(rec)
    with TestClient(app).websocket_connect("/ws") as ws:
        b = Browser(ws)
        b.pump(lambda: "stage_failed" in b.errors())
        alive(b)
    assert [r.stage for r in rec.find("stage_crashed")] == ["stt"] and rec.find("stage_gave_up")


def test_turn_stage_crash_restarts_the_loop(monkeypatch):
    orig = Session._begin_llm_turn
    state = {"boom": True}

    def flaky(self, text):
        if state.pop("boom", False):
            raise RuntimeError("turn loop bug")
        return orig(self, text)

    monkeypatch.setattr(Session, "_begin_llm_turn", flaky)
    llm = FakeLLM(["Fine."])
    client, rec = make(llm, FakeTTS(chunk_ms=100), {"speaking_margin_ms": 200})
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: "stage_failed" in b.errors())
        speak(ws)
        b.pump(lambda: "speaking" in b.states(), timeout=10)
    assert [r.stage for r in rec.find("stage_crashed")] == ["turn"]


def test_chunk_stage_crash_goes_to_listening_and_the_next_turn_works():
    class BadSpeakOnce(FakeTTS):
        boom = True

        async def speak(self, text):
            if BadSpeakOnce.boom:
                BadSpeakOnce.boom = False
                raise RuntimeError("tts speak bug")
            await super().speak(text)

    BadSpeakOnce.boom = True
    llm = FakeLLM(["First answer."], ["Second answer."])
    client, rec = make(llm, BadSpeakOnce(chunk_ms=100), {"speaking_margin_ms": 200})
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: "stage_failed" in b.errors())
        b.pump(lambda: b.last_state() == "listening")
        speak(ws)
        b.pump(lambda: "speaking" in b.states(), timeout=10)
    assert [r.stage for r in rec.find("stage_crashed")] == ["chunks"]


def test_llm_stage_crash_is_reported_and_the_session_continues(monkeypatch):
    orig = Session._send_assistant
    state = {"boom": True}

    async def flaky(self, text, final):
        if final and text and state.pop("boom", False):
            raise RuntimeError("send failed")
        return await orig(self, text, final)

    monkeypatch.setattr(Session, "_send_assistant", flaky)
    llm = FakeLLM(["First answer."], ["Second answer."])
    client, rec = make(llm, FakeTTS(chunk_ms=100), {"speaking_margin_ms": 200})
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: "stage_failed" in b.errors())
        speak(ws)
        b.pump(lambda: len(llm.calls) == 2 and "speaking" in b.states()[b.states().index("thinking") + 1:], timeout=10)
    assert "llm" in [r.stage for r in rec.find("stage_crashed")]


def test_tts_stage_dying_is_reported_and_the_session_goes_back_to_listening():
    class DyingTTS(FakeTTS):
        async def speak(self, text):
            self._events.put_nowait(TTSEvent("closed"))  # the provider's event stream ends

    client, rec = make(FakeLLM(["Hello there."]), DyingTTS(), {"speaking_margin_ms": 200})
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: "stage_failed" in b.errors())
        b.pump(lambda: b.last_state() == "listening")
        alive(b)
    assert [r.stage for r in rec.find("stage_crashed")] == ["tts"]


# ---------- timeouts ----------
def test_thinking_timeout_speaks_the_fallback_line():
    tts = FakeTTS(chunk_ms=100, first_delay=1.0)  # the real answer's audio is too slow
    llm = FakeLLM(["A very slow answer."])
    client, rec = make(llm, tts, {"thinking_timeout_s": 0.4, "speaking_margin_ms": 200,
                                  "llm_fallback_text": "Sorry, one moment please."})
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        b.pump(lambda: "listening" in b.states())
        speak(ws)
        wait_log(b, rec, "thinking_timeout")
        tts.first_delay = 0.0
        b.pump(lambda: "speaking" in b.states() and b.last_state() == "listening", timeout=10)
    assert tts.spoken[-1] == "Sorry, one moment please."
    heard = [a.decode().split()[0] for a in b.audio]
    assert heard == ["Sorry,"]  # the slow answer was never audible
    assert ("thinking", "speaking", "first_audio_ready", "first_audio_sent") in transitions(rec)


def test_long_listening_silence_is_logged():
    client, rec = make(FakeLLM(["x"]), FakeTTS(), {"listening_idle_log_s": 0.3})
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        b.pump(lambda: "listening" in b.states())
        wait_log(b, rec, "listening_long_silence")
        assert b.last_state() == "listening"  # fine, just logged
