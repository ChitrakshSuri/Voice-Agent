"""Session + LLM wiring with a FAKE VAD model, FAKE STT and FAKE LLM provider (no network)."""
import asyncio
import json
import logging
import time

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.providers.llm_base import LLMProvider
from tests.test_session_stt import FRAMES, QUIET, FakeModel, FakeSTT, Records, read_until  # noqa: F401




class FakeLLM(LLMProvider):
    """scripts[i] is the list of deltas for call i; the string 'HANG' blocks until cancelled."""

    def __init__(self, *scripts):
        self.scripts, self.calls, self.cancelled = list(scripts), [], 0

    async def stream(self, system, messages, stats):
        self.calls.append({"system": system, "messages": [dict(m) for m in messages]})
        script = self.scripts[min(len(self.calls) - 1, len(self.scripts) - 1)]
        try:
            for d in script:
                if d == "HANG":
                    await asyncio.sleep(60)
                yield d
                await asyncio.sleep(0)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise


def make(llm, settings_kw=None, **fake_kw):
    FakeSTT.instances.clear()
    s = Settings(_env_file=None, ws_idle_timeout_s=5, **(settings_kw or {}))
    app = create_app(s, vad_model=FakeModel(), stt_factory=lambda: FakeSTT(**fake_kw), llm=llm)
    rec = Records()
    logging.getLogger().addHandler(rec)
    return TestClient(app), rec


def speak(ws):
    for f in FRAMES:
        ws.send_bytes(f)


def is_final_assistant(m):
    return m.get("type") == "transcript" and m.get("role") == "assistant" and m["final"]


def test_turn_streams_growing_assistant_text_with_state_changes_and_updates_history():
    llm = FakeLLM(["Hi ", "there, ", "friend."])
    client, rec = make(llm)
    with client.websocket_connect("/ws") as ws:
        speak(ws)
        texts, _ = read_until(ws, lambda t: any(is_final_assistant(m) for m in t) and
                              [m for m in t if m.get("type") == "state"][-1:] == [{"type": "state", "state": "listening"}])
    assistant = [m for m in texts if m.get("type") == "transcript" and m.get("role") == "assistant"]
    assert [m["text"] for m in assistant] == ["Hi ", "Hi there, ", "Hi there, friend.", "Hi there, friend."]
    assert [m["final"] for m in assistant] == [False, False, False, True]  # cumulative, final last
    states = [m["state"] for m in texts if m.get("type") == "state"]
    assert states[0] == "listening" and states.index("thinking") < len(states) - 1 and states[-1] == "listening"
    assert llm.calls[0]["messages"] == [{"role": "user", "content": "hello world"}]
    assert "voice" in llm.calls[0]["system"].lower()  # the real prompt file was loaded


def test_second_turn_sends_history_including_the_first_answer():
    llm = FakeLLM(["First answer."], ["Second answer."])
    client, _ = make(llm)
    with client.websocket_connect("/ws") as ws:
        for _ in range(2):
            speak(ws)
            read_until(ws, lambda t: any(is_final_assistant(m) for m in t))
    assert llm.calls[1]["messages"] == [
        {"role": "user", "content": "hello world"},
        {"role": "assistant", "content": "First answer."},
        {"role": "user", "content": "hello world"},
    ]


def test_new_speech_during_generation_cancels_and_merges_the_question():
    llm = FakeLLM(["Starting", "HANG"], ["Merged answer."])
    client, rec = make(llm)
    with client.websocket_connect("/ws") as ws:
        speak(ws)
        read_until(ws, lambda t: any(m.get("role") == "assistant" and not m["final"] for m in t if m.get("type") == "transcript"))
        speak(ws)  # user talks again while the first answer is hanging
        texts, _ = read_until(ws, lambda t: any(is_final_assistant(m) and m["text"] == "Merged answer." for m in t))
    assert llm.cancelled == 1
    # the partial answer was removed from the UI (empty final), not committed to history
    assert any(is_final_assistant(m) and m["text"] == "" for m in texts)
    # one merged question, no orphan first question, no partial assistant message
    assert llm.calls[1]["messages"] == [{"role": "user", "content": "hello world hello world"}]
    assert rec.find("llm_cancelled_new_speech") and rec.find("turn_merged")


def test_noise_interruption_resumes_the_cancelled_question():
    """Speech_start cancels the answer; if the 'speech' yields no words the question is answered anyway."""
    llm = FakeLLM(["HANG"], ["Answer after noise."])
    client, _ = make(llm)
    stt_empty = {"on": False}
    orig = FakeSTT.finalize

    async def finalize(self):
        if stt_empty["on"]:
            return  # no words came out of the second 'speech'
        await orig(self)

    FakeSTT.finalize = finalize
    try:
        with client.websocket_connect("/ws") as ws:
            speak(ws)
            read_until(ws, lambda t: any(m.get("state") == "thinking" for m in t))
            stt_empty["on"] = True
            # the fake STT only emits an interim for the very first audio, so the second burst is silent text-wise
            speak(ws)
            texts, _ = read_until(ws, lambda t: any(is_final_assistant(m) and m["text"] == "Answer after noise." for m in t))
    finally:
        FakeSTT.finalize = orig
    assert llm.calls[-1]["messages"] == [{"role": "user", "content": "hello world"}]


def test_call_limit_closes_the_session_with_4411():
    llm = FakeLLM(["ok."])
    client, rec = make(llm, {"llm_max_calls_per_session": 1})
    with client.websocket_connect("/ws") as ws:
        speak(ws)
        read_until(ws, lambda t: any(is_final_assistant(m) for m in t))
        speak(ws)
        close = None
        for _ in range(200):
            msg = ws.receive()
            if msg["type"] == "websocket.close":
                close = msg["code"]
                break
    assert close == 4411 and len(llm.calls) == 1 and rec.find("llm_call_limit_reached")


def test_transcript_text_is_not_logged_when_log_transcripts_is_off():
    llm = FakeLLM(["Secret answer."])
    client, rec = make(llm, {"log_transcripts": False})
    with client.websocket_connect("/ws") as ws:
        speak(ws)
        read_until(ws, lambda t: any(is_final_assistant(m) for m in t))
    dump = "\n".join(str(r.__dict__) for r in rec.records)
    assert "Secret answer." not in dump and "hello world" not in dump


def test_no_llm_means_no_state_messages_and_phase4_behaviour():
    client, _ = make(None)
    with client.websocket_connect("/ws") as ws:
        speak(ws)
        texts, _ = read_until(ws, lambda t: any(m.get("type") == "transcript" and m["final"] for m in t))
    assert not [m for m in texts if m.get("type") == "state"]
