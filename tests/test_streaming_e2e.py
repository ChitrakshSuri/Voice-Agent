"""End-to-end streaming behaviour, with MOCKED providers (no network, no paid API, no visitor quota).

What is asserted here is TIMING and ORDER, not just content: a gate holds the (fake) model or TTS mid-answer, and the test shows that
the browser / client already received the first part while the rest had not even been generated. Nothing here proves how fast the real
providers are - see docs/STREAMING.md for what was measured against real ones.

Text:  POST /api/knowledge/ask/stream -> LangGraph agent -> scripted chat model        (needs the test Postgres, like the other HTTP tests)
Voice: WebSocket /ws -> real session (VAD gate, turn detector, LLM stage, chunker, TTS stage) with fake VAD model / STT / LLM / TTS
"""
import asyncio
import json
import threading
import time

import pytest

from app.agent.runtime import ModelMode, ModelTurn, ToolCall
from app.providers.llm_base import LLMProvider
from tests.fake_tts import FakeTTS
from tests.test_agent_integration import IMPL, Scripted, _http, voice
from tests.test_knowledge import needs_db
from tests.test_session_barge_in import KW, TWO, into_speaking
from tests.test_session_llm import FakeLLM, speak
from tests.test_session_tts import Browser, make


@pytest.fixture(autouse=True, params=["langgraph", "custom"])
def impl(request):  # the text tests run against both orchestrators, like test_agent_integration
    IMPL[0] = request.param
    yield request.param


# ------------------------------------------------------------------------------------------------ text
class GatedScripted(Scripted):
    """Streams the first words of its (last) answer, then WAITS for the test before producing the rest."""
    def __init__(self, *items, head_words=32):  # > 160 characters: past the text channel's narration hold-back (graph.NARRATION_HOLD_CHARS)
        super().__init__(*items)
        self.gate, self.reached, self.finished, self.head = threading.Event(), threading.Event(), False, head_words

    async def stream_turn(self, *, model, system, messages, tools, max_tokens, options=None):
        item = self.items[0]
        if isinstance(item, tuple) and item[1]:           # a tool-calling turn. Like a real model, the text before the call has NO trailing space
            self.items.pop(0)
            self.calls.append({"tools": [t["name"] for t in tools]})
            words = item[0].split(" ")
            for i, w in enumerate(words):
                yield w + (" " if i < len(words) - 1 else "")
                await asyncio.sleep(0)
            content = [{"type": "text", "text": item[0]}] + [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in item[1]]
            yield ModelTurn(item[0], list(item[1]), content, "tool_use", 100, 20)
            return
        if len(self.items) > 1:
            self.items.pop(0)
        self.calls.append({"tools": [t["name"] for t in tools]})
        words = item[0].split(" ")
        try:
            for i, w in enumerate(words):
                if i == self.head:
                    self.reached.set()
                    await asyncio.to_thread(self.gate.wait, 15)   # the "model" is still generating while the client reads
                yield w + " "
                await asyncio.sleep(0)
            yield ModelTurn(item[0], [], [{"type": "text", "text": item[0]}], "end_turn", 100, 20)
            self.finished = True
        except asyncio.CancelledError:
            self.cancelled += 1
            raise


class LiveApp:
    """The real app on a real socket (uvicorn in a thread). TestClient never tells the app that the client went away, so a Stop button
    (closing the connection mid-stream) can only be tested honestly against a real server."""
    def __init__(self, app):
        import uvicorn
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", lifespan="on"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        end = time.monotonic() + 15
        while not (self.server.started and self.server.servers) and time.monotonic() < end:
            time.sleep(0.02)
        self.base = f"http://127.0.0.1:{self.server.servers[0].sockets[0].getsockname()[1]}"
        return self

    def __exit__(self, *a):
        self.server.should_exit = True
        self.thread.join(10)


def _live(tmp_path, chat):
    from app.config import Settings
    from app.main import create_app
    from tests.test_agent_integration import DB_URL, KB, LCAdapter
    kb = KB()
    asyncio.run(kb.seed(tmp_path))
    st = Settings(_env_file=None, database_url=DB_URL, knowledge_db_schema=kb.schema, stt_enabled=False, vad_enabled=False, tts_enabled=False,
                  llm_enabled=False, knowledge_admin_token="adm")
    if IMPL[0] == "langgraph":
        app = create_app(st.model_copy(update={"agent_impl": "langgraph"}), chat_factory=LCAdapter(chat).factory)
    else:
        app = create_app(st, chat_model=chat)
    return LiveApp(app), kb


def sse(r):
    """Yield (event, data, arrival_monotonic) as each server-sent event arrives."""
    ev = None
    for line in r.iter_lines():
        if line.startswith("event:"):
            ev = line[6:].strip()
        elif line.startswith("data:"):
            yield ev, json.loads(line[5:]), time.monotonic()


ANSWER = ("He built AgentIQ, an agent platform with tool calling, and a real time voice agent that streams speech recognition, language model "
          "output and speech synthesis at the same time, so the first words are spoken while the rest of the answer is still being written.")


@needs_db
def test_text_deltas_reach_the_client_while_the_model_is_still_generating_then_a_defined_done_event(tmp_path):
    chat = GatedScripted((ANSWER, []))
    c, kb = _http(tmp_path, chat)
    try:
        got, t_first = [], None
        with c.stream("POST", "/api/knowledge/ask/stream", json={"question": "what did he build?", "thinking_mode": "quick"}) as r:
            for ev, data, at in sse(r):
                got.append((ev, data))
                if ev == "delta" and t_first is None:
                    t_first = at
                    assert chat.reached.wait(5) and not chat.finished      # first words are in the browser, the model has NOT finished
                    assert not any(e == "done" for e, _ in got)
                    chat.gate.set()
        deltas = [d for e, d in got if e == "delta"]
        assert got[-1][0] == "done" and [e for e, _ in got].count("done") == 1  # exactly one, final completion event
        assert "".join(d["text"] for d in deltas).strip() == ANSWER             # nothing lost or duplicated
        assert [d["seq"] for d in deltas] == list(range(1, len(deltas) + 1)) and got[-1][1]["deltas"] == len(deltas)
        assert got[-1][1]["answer"] == ANSWER and got[-1][1]["request_id"].startswith("http-")
        assert chat.finished
    finally:
        c.__exit__(None, None, None)
        asyncio.run(kb.drop())


@needs_db
def test_text_tool_calls_work_during_streaming_activity_precedes_text_and_sources_come_back(tmp_path):
    chat = GatedScripted(("Let me check.", [ToolCall("t1", "list_projects", {})]), (ANSWER, []))
    c, kb = _http(tmp_path, chat)
    try:
        got = []
        with c.stream("POST", "/api/knowledge/ask/stream", json={"question": "what projects?", "thinking_mode": "quick"}) as r:
            for ev, data, _ in sse(r):
                got.append((ev, data))
                if ev == "delta" and chat.reached.is_set():
                    chat.gate.set()
        kinds = [e for e, _ in got]
        types = [d["type"] for e, d in got if e == "agent"]
        assert "tool.started" in types and "tool.completed" in types
        assert kinds.index("agent") < kinds.index("delta") and types.index("tool.completed") < len(types)
        done_tool = next(i for i, (e, d) in enumerate(got) if e == "agent" and d["type"] == "tool.completed")
        last_delta = len(kinds) - 1 - kinds[::-1].index("delta")
        assert done_tool < last_delta                                            # the lookup finished, then the answer streamed
        if IMPL[0] == "langgraph":                                               # production path: the pre-tool preamble is never shown
            assert done_tool < kinds.index("delta")
        assert got[-1][0] == "done" and got[-1][1]["sources"] and got[-1][1]["grounded"]
        assert all("input" not in d for e, d in got if e == "agent")             # no tool arguments leak into the activity events
    finally:
        c.__exit__(None, None, None)
        asyncio.run(kb.drop())


@needs_db
def test_stopping_a_text_answer_cancels_the_model_and_the_next_question_works(tmp_path):
    import httpx
    chat = GatedScripted((ANSWER, []))
    live, kb = _live(tmp_path, chat)
    try:
        with live as srv:
            partial = ""
            with httpx.stream("POST", srv.base + "/api/knowledge/ask/stream", json={"question": "what did he build?", "thinking_mode": "quick"}, timeout=20) as r:
                for ev, data, _ in sse(r):
                    if ev == "delta":
                        partial += data["text"]
                        assert chat.reached.wait(5)                             # the model is now blocked mid-answer
                        t_stop = time.monotonic()
                        break                                                   # the visitor presses Stop: the connection really closes
            assert partial.strip() and ANSWER.startswith(partial.strip())        # what had arrived is a true prefix of the answer
            end = time.monotonic() + 5
            while chat.cancelled < 1 and time.monotonic() < end:
                time.sleep(0.01)
            cancel_ms = (time.monotonic() - t_stop) * 1000
            assert chat.cancelled == 1 and not chat.finished                    # the model stream was cancelled, not left running to the end
            assert cancel_ms < 1000, cancel_ms
            print(f"[mock] stop -> model cancelled in {cancel_ms:.0f} ms ({IMPL[0]})")
            chat.gate.set()
            r2 = httpx.post(srv.base + "/api/knowledge/ask", json={"question": "again?", "thinking_mode": "quick"}, timeout=20)
            assert r2.status_code == 200 and r2.json()["answer"]                 # a later request is served normally
    finally:
        asyncio.run(kb.drop())


# ------------------------------------------------------------------------------------------------ voice
class Wire(Browser):
    """A browser that also keeps ONE ordered log of everything received: ('msg', json) and ('audio', generation_id, text-prefix, t)."""
    def __init__(self, ws):
        super().__init__(ws)
        self.log = []

    def pump(self, until, timeout=8.0):
        end = time.monotonic() + timeout
        while not until():
            assert time.monotonic() < end, f"timed out; got {self.msgs[-6:]}"
            msg = self.ws.receive()
            assert msg["type"] != "websocket.close", f"closed early ({msg.get('code')})"
            if msg.get("bytes") is not None:
                gen = int.from_bytes(msg["bytes"][:4], "little")
                self.gens.append(gen)
                self.audio.append(msg["bytes"][4:])
                self.log.append(("audio", gen, msg["bytes"][4:4 + 40].decode(errors="ignore").strip(), time.monotonic()))
            else:
                m = json.loads(msg["text"])
                self.msgs.append(m)
                self.log.append(("msg", m, time.monotonic()))


class GatedLLM(LLMProvider):
    """Yields the first sentence, then waits for the test; records whether it ever finished."""
    def __init__(self, first, rest):
        self.first, self.rest = first, rest
        self.gate, self.sent_first, self.finished, self.cancelled, self.calls = threading.Event(), threading.Event(), False, 0, []

    async def stream(self, system, messages, stats):
        self.calls.append(messages)
        try:
            for d in self.first:
                yield d
                await asyncio.sleep(0)
            self.sent_first.set()
            await asyncio.to_thread(self.gate.wait, 15)
            for d in self.rest:
                yield d
                await asyncio.sleep(0)
            self.finished = True
        except asyncio.CancelledError:
            self.cancelled += 1
            raise


def test_voice_interim_transcript_reaches_the_browser_first_and_the_final_replaces_it_without_duplication():
    llm = FakeLLM(["Okay."])
    client, rec = make(llm, FakeTTS(chunk_ms=100), {"barge_in_enabled": False})
    with client.websocket_connect("/ws") as ws:
        b = Wire(ws)
        speak(ws)
        b.pump(lambda: any(m["type"] == "transcript" and m["role"] == "assistant" and m["final"] for m in b.msgs))
    user = [m for m in b.msgs if m["type"] == "transcript" and m["role"] == "user"]
    assert [(m["text"], m["final"]) for m in user] == [("hello", False), ("hello world", True)]   # interim first, then the settled text
    assert [i for i, (k, *_) in enumerate(b.log) if k == "msg" and b.log[i][1].get("final") is False and b.log[i][1].get("role") == "user"][0] < \
           [i for i, (k, *_) in enumerate(b.log) if k == "msg" and b.log[i][1].get("final") and b.log[i][1].get("role") == "user"][0]
    assert llm.calls[0]["messages"] == [{"role": "user", "content": "hello world"}]               # the model got the final text once, not interim + final


def test_voice_tts_audio_reaches_the_browser_before_the_llm_has_finished_and_plays_in_order():
    llm = GatedLLM(["First sentence is here. "], ["Second sentence is here. ", "Third one too."])
    tts = FakeTTS(chunk_ms=200)
    client, rec = make(llm, tts, {"barge_in_enabled": False})
    with client.websocket_connect("/ws") as ws:
        b = Wire(ws)
        speak(ws)
        assert llm.sent_first.wait(8)
        b.pump(lambda: len(b.audio) >= 1)                    # audio of sentence 1 arrives while the model is blocked mid-answer
        t_audio_first = next(t for k, *rest, t in [(x[0], *x[1:-1], x[-1]) for x in b.log] if k == "audio")
        assert not llm.finished and "Second" not in " ".join(tts.spoken)     # the answer is NOT complete: overlap, not buffering
        assert tts.spoken == ["First sentence is here."]
        llm.gate.set()
        b.pump(lambda: len(b.audio) >= 3, timeout=10)
        assert llm.finished and t_audio_first <= time.monotonic()
    order = [text.split(".")[0] for k, gen, text, _ in [x for x in b.log if x[0] == "audio"]]
    assert order == ["First sentence is here", "Second sentence is here", "Third one too"]   # chunk order preserved end to end
    assert len(set(b.gens)) == 1                                                             # one answer, one generation id
    states = b.states()
    assert states.index("thinking") < states.index("speaking")


def test_voice_barge_in_stops_audio_cancels_generation_and_old_audio_never_reaches_the_next_answer():
    llm = FakeLLM(TWO, ["Okay, new answer."])
    tts = FakeTTS(chunk_ms=1500)
    client, rec = make(llm, tts, KW)
    with client.websocket_connect("/ws") as ws:
        b = Wire(ws)
        into_speaking(ws, b)
        old_gen = b.gens[-1] if b.gens else None
        t_barge = time.monotonic()
        speak(ws)                                            # the visitor talks over the agent
        b.pump(lambda: any(k == "audio" and g != old_gen for k, g, *_ in [x for x in b.log if x[0] == "audio"]), timeout=10)
    clear = next(i for i, x in enumerate(b.log) if x[0] == "msg" and x[1]["type"] == "clear_audio")
    assert b.log[clear][1]["generation_id"] == old_gen
    after = [x for x in b.log[clear + 1:] if x[0] == "audio"]
    assert after and all(gen > old_gen for _, gen, *_ in after)                              # nothing of the cancelled answer after the clear
    assert all("Second" not in text for _, _, text, _ in after)
    assert any(x[0] == "audio" and "Okay" in x[2] for x in b.log)                            # the new utterance was answered independently
    assert tts.cancelled >= 1
    print(f"[mock] barge-in -> clear_audio after {(b.log[clear][2] - t_barge) * 1000:.0f} ms")


def test_voice_disconnect_mid_answer_cancels_generation_and_leaves_no_tasks():
    llm = GatedLLM(["First sentence is here. "], ["never reached"])
    client, rec = make(llm, FakeTTS(chunk_ms=200), {"barge_in_enabled": False})
    with client.websocket_connect("/ws") as ws:
        b = Wire(ws)
        speak(ws)
        assert llm.sent_first.wait(8)
        b.pump(lambda: len(b.audio) >= 1)
    end = time.monotonic() + 5
    while llm.cancelled < 1 and time.monotonic() < end:
        time.sleep(0.02)
    assert llm.cancelled == 1 and not llm.finished                                           # the generation was cancelled by the disconnect
    closed = rec.find("session_closed")
    end = time.monotonic() + 5
    while not closed and time.monotonic() < end:
        time.sleep(0.02)
        closed = rec.find("session_closed")
    assert closed and closed[-1].tasks_leaked == 0
    llm.gate.set()  # release the worker thread that was blocked in to_thread so the test process can exit promptly


def test_voice_narration_before_a_tool_call_is_spoken_while_the_tool_and_the_next_model_call_run():
    """Real log evidence: 'Let me check.' was held ~2.4 s (until the next model call produced text) and only then spoken."""
    chat = GatedScripted(("Let me check.", [ToolCall("t1", "get_experience_timeline", {})]), ("He works at Prismberry. He started in February.", []), head_words=0)

    async def timeline(**kw):
        return {"sources": [{"type": "database", "ref": "experience:Prismberry", "verification": "verified"}]}
    c, rec, tts, rt = voice(chat, {"get_experience_timeline": timeline})
    try:
        with c.websocket_connect("/ws") as ws:
            b = Wire(ws)
            speak(ws)
            assert chat.reached.wait(10)                      # the SECOND model call has started and is blocked (it has produced no text yet)
            b.pump(lambda: len(b.audio) >= 1, timeout=10)     # ...and the narration is already audible
            assert not chat.finished and "Let me check" in " ".join(tts[0].spoken) and "Prismberry" not in " ".join(tts[0].spoken)
            chat.gate.set()
            b.pump(lambda: b.states()[-2:] == ["speaking", "listening"], timeout=15)
    finally:
        chat.gate.set()
        c.__exit__(None, None, None)
    spoken = [t for t in tts[0].spoken]
    assert spoken[0].startswith("Let me check") and any("Prismberry" in t for t in spoken[1:])   # narration first, answer after, in order
    assert len(set(b.gens)) == 1
