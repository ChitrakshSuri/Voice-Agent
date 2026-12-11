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
    client, rec = make(llm, {"assistant_caption_interval_ms": 0})  # 0 = a caption per delta (the default coalesces them)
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


def test_live_captions_are_coalesced_but_the_final_caption_is_always_complete_and_carries_ids():
    deltas = [f"word{i} " for i in range(40)]
    llm = FakeLLM(deltas)
    client, rec = make(llm, {"assistant_caption_interval_ms": 10_000})  # only the first delta is sent live; the rest ride on the final
    with client.websocket_connect("/ws") as ws:
        speak(ws)
        texts, _ = read_until(ws, lambda t: any(is_final_assistant(m) for m in t))
    assistant = [m for m in texts if m.get("type") == "transcript" and m.get("role") == "assistant"]
    assert [m["final"] for m in assistant] == [False, True]  # 40 deltas -> one live caption + the final one
    assert assistant[0]["text"] == "word0 " and assistant[-1]["text"] == "".join(deltas)  # nothing lost by coalescing
    assert assistant[-1]["turn_id"] and isinstance(assistant[-1]["generation_id"], int)
    assert len({(m["turn_id"], m["generation_id"]) for m in assistant}) == 1  # one answer, one identity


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


# ---------------- Phase 6: chunker wiring ----------------
def wait_for(ws, rec, event, n=1):
    for _ in range(300):
        if len(rec.find(event)) >= n:
            return
        ws.send_json({"type": "ping"})
        ws.receive()
    raise AssertionError(f"{event} not logged")


def test_chunks_are_logged_with_index_text_and_timing_and_browser_view_is_unchanged():
    llm = FakeLLM(["Hello the", "re, my fri", "end. How are", " you? Fine"])
    client, rec = make(llm, {"first_chunk_min_words": 99})
    with client.websocket_connect("/ws") as ws:
        speak(ws)
        texts, _ = read_until(ws, lambda t: any(is_final_assistant(m) for m in t))
        wait_for(ws, rec, "answer_chunks_done")
    ready = rec.find("chunk_ready")
    assert [(r.index, r.text) for r in ready] == [(0, "Hello there, my friend."), (1, "How are you?"), (2, "Fine")]
    assert all(r.ms_since_turn_end >= 0 for r in ready)
    assert rec.find("answer_chunks_done")[0].chunks == 3
    first = rec.find("first_chunk")
    assert len(first) == 1 and first[0].first_chunk_ms >= 0  # first LLM delta -> first chunk
    assert first[0].chunk_ms_since_turn_end >= first[0].first_delta_ms_since_turn_end
    # the browser still gets the full cumulative text, not chunks
    assert [m["text"] for m in texts if m.get("role") == "assistant"][-1] == "Hello there, my friend. How are you? Fine"


def test_first_chunk_can_flush_at_a_comma_before_the_sentence_ends():
    llm = FakeLLM(["Well, the answer to your question is, honestly, simple."])
    client, rec = make(llm)
    with client.websocket_connect("/ws") as ws:
        speak(ws)
        read_until(ws, lambda t: any(is_final_assistant(m) for m in t))
        wait_for(ws, rec, "answer_chunks_done")
    assert [r.text for r in rec.find("chunk_ready")] == ["Well, the answer to your question is,", "honestly, simple."]


def test_cancellation_discards_pending_chunker_text_and_queue():
    llm = FakeLLM(["First sentence done. And a half sent", "HANG"], ["Merged answer."])
    client, rec = make(llm, {"first_chunk_min_words": 99})
    with client.websocket_connect("/ws") as ws:
        speak(ws)
        wait_for(ws, rec, "chunk_ready")
        speak(ws)  # interrupt: the half sentence must never be spoken later
        read_until(ws, lambda t: any(is_final_assistant(m) and m["text"] == "Merged answer." for m in t))
        wait_for(ws, rec, "answer_chunks_done")
    spoken = [r.text for r in rec.find("chunk_ready")]
    assert "And a half sent" not in " ".join(spoken) and "Merged answer." in spoken
    assert spoken.count("Merged answer.") == 1


def test_chunk_text_is_not_logged_when_log_transcripts_is_off():
    llm = FakeLLM(["Top secret words."])
    client, rec = make(llm, {"log_transcripts": False})
    with client.websocket_connect("/ws") as ws:
        speak(ws)
        read_until(ws, lambda t: any(is_final_assistant(m) for m in t))
        wait_for(ws, rec, "chunk_ready")
    r = rec.find("chunk_ready")[0]
    assert r.chars == len("Top secret words.") and not hasattr(r, "text")
