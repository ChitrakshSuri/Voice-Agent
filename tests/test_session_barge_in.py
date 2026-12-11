"""Phase 9: the user talks over the agent. Fake VAD model / STT / LLM / TTS, no network."""
import time

from app.providers.tts_base import TTSEvent  # noqa: F401
from tests.fake_tts import FakeTTS
from tests.test_session_llm import FakeLLM, speak
from tests.test_session_states import transitions, wait_for
from tests.test_session_tts import Browser, make, wait_log

TWO = ["First sentence is here. ", "Second sentence is here."]
KW = {"barge_in_enabled": True, "speaking_margin_ms": 20000, "interrupt_clear_timeout_ms": 250}


def into_speaking(ws, b, listen_s=0.8):
    speak(ws)
    b.pump(lambda: "speaking" in b.states())
    time.sleep(listen_s)  # the user "listens" for a while, so part of the answer was heard


def test_server_vad_barge_in_stops_the_agent_keeps_only_what_was_heard_and_answers_the_new_turn():
    llm = FakeLLM(TWO, ["Okay, new answer."])
    tts = FakeTTS(chunk_ms=1500)
    client, rec = make(llm, tts, KW)
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        into_speaking(ws, b)
        speak(ws)  # talking over the agent
        b.pump(lambda: len(llm.calls) == 2 and b.states().count("speaking") >= 2, timeout=10)
    t = transitions(rec)
    assert ("speaking", "interrupted", "user_barge_in", "vad") in t
    assert ("interrupted", "thinking", "turn_end", "answer_started") in t  # the user finished: a real turn
    assert any(m.get("type") == "clear_audio" for m in b.msgs) and tts.cancelled >= 1
    heard_msg = [m for m in b.msgs if m["type"] == "interrupted"]
    assert len(heard_msg) == 1 and heard_msg[0]["heard"].startswith("First") and "Second" not in heard_msg[0]["heard"]
    # the next request carries only what was heard, marked as cut off, then the user's new words (a real turn)
    hist = llm.calls[1]["messages"]
    assert [m["role"] for m in hist] == ["user", "assistant", "user"]
    assert hist[1]["content"] == heard_msg[0]["heard"] + " [interrupted by the user]"
    assert tts.spoken[-1] == "Okay, new answer."
    assert not rec.find("illegal_transition")


def test_browser_hint_interrupts_at_once_and_the_browsers_clear_confirmation_ends_interrupted():
    llm = FakeLLM(TWO)
    client, rec = make(llm, FakeTTS(chunk_ms=1500), KW)
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        into_speaking(ws, b)
        ws.send_json({"type": "barge_in_hint"})
        b.pump(lambda: "interrupted" in b.states())
        ws.send_json({"type": "playback_ended"})  # the browser flushed its queue
        b.pump(lambda: b.last_state() == "listening")
    t = transitions(rec)
    assert ("speaking", "interrupted", "user_barge_in", "browser_hint") in t
    assert ("interrupted", "listening", "playback_ended", "browser_cleared") in t
    assert any(m["type"] == "interrupted" and m["heard"] for m in b.msgs)


def test_without_a_clear_confirmation_interrupted_times_out_to_listening():
    client, rec = make(FakeLLM(TWO), FakeTTS(chunk_ms=1500), KW)
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        into_speaking(ws, b, 0.3)
        ws.send_json({"type": "barge_in_hint"})
        b.pump(lambda: b.states()[-2:] == ["interrupted", "listening"])
    assert ("interrupted", "listening", "playback_ended", "clear_timeout") in transitions(rec)


def test_interrupting_while_the_llm_is_still_streaming_cancels_it_and_keeps_the_heard_part():
    llm = FakeLLM(["First sentence is here. ", "HANG"], ["Fine."])
    client, rec = make(llm, FakeTTS(chunk_ms=1500), KW)
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        into_speaking(ws, b)
        ws.send_json({"type": "barge_in_hint"})
        b.pump(lambda: any(m["type"] == "interrupted" for m in b.msgs))
        wait_for(lambda: llm.cancelled == 1)
        speak(ws)
        b.pump(lambda: len(llm.calls) == 2, timeout=10)
    # the partial line was finalised and then marked; the history holds the heard words + the marker
    finals = [m for m in b.msgs if m["type"] == "transcript" and m.get("role") == "assistant" and m["final"]]
    assert finals and finals[-1]["text"].startswith("First sentence")
    hist = llm.calls[1]["messages"]
    assert hist[1]["role"] == "assistant" and hist[1]["content"].endswith("[interrupted by the user]")


def test_interrupting_before_anything_was_heard_merges_the_question_into_the_next_turn():
    llm = FakeLLM(["First sentence is here. ", "HANG"], ["Fine."])
    client, rec = make(llm, FakeTTS(chunk_ms=1500), KW)
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        into_speaking(ws, b, listen_s=0.0)
        ws.send_json({"type": "barge_in_hint"})
        b.pump(lambda: any(m["type"] == "interrupted" for m in b.msgs))
        assert [m["heard"] for m in b.msgs if m["type"] == "interrupted"] == [""]
        speak(ws)
        b.pump(lambda: len(llm.calls) == 2, timeout=10)
    assert llm.calls[1]["messages"] == [{"role": "user", "content": "hello world hello world"}]


def test_hint_is_ignored_when_barge_in_is_disabled_or_the_agent_is_not_speaking():
    client, rec = make(FakeLLM(TWO), FakeTTS(chunk_ms=1500), {**KW, "barge_in_enabled": False})
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        into_speaking(ws, b, 0.2)
        ws.send_json({"type": "barge_in_hint"})
        time.sleep(0.3)
        b.pinged()
        assert b.last_state() == "speaking" and "interrupted" not in b.states()
    client, rec = make(FakeLLM(TWO), FakeTTS(), KW)
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        b.pump(lambda: "listening" in b.states())
        ws.send_json({"type": "barge_in_hint"})
        wait_log(b, rec, "barge_in_hint_ignored")
        assert "interrupted" not in b.states()


def test_features_message_tells_the_browser_what_is_allowed():
    for enabled, hint in ((True, True), (True, False), (False, True)):
        client, _ = make(FakeLLM(["x"]), FakeTTS(), {"barge_in_enabled": enabled, "barge_in_browser_hint": hint})
        with client.websocket_connect("/ws") as ws:
            b = Browser(ws)
            b.pump(lambda: any(m["type"] == "features" for m in b.msgs))
        (f,) = [m for m in b.msgs if m["type"] == "features"]
        assert {k: f[k] for k in ("type", "barge_in", "browser_hint", "generation_header")} == {"type": "features", "barge_in": enabled, "browser_hint": enabled and hint, "generation_header": True}
        assert set(f) - {"type", "barge_in", "browser_hint", "generation_header"} <= {"max_session_s", "mode"}  # later additions are additive and optional


def test_the_agent_can_be_interrupted_more_than_once_in_a_session():
    llm = FakeLLM(TWO, TWO, ["Done."])
    client, rec = make(llm, FakeTTS(chunk_ms=1500), KW)
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        into_speaking(ws, b, 0.5)
        speak(ws)
        b.pump(lambda: len(llm.calls) == 2 and b.states().count("speaking") >= 2, timeout=10)
        time.sleep(0.5)
        speak(ws)
        b.pump(lambda: len(llm.calls) == 3, timeout=10)
    assert len([x for x in transitions(rec) if x[2] == "user_barge_in"]) == 2
    assert not rec.find("illegal_transition")
