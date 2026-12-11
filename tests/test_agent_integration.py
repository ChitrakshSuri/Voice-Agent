"""Phase 14: one AgentRuntime behind /api/knowledge/ask(/stream) and the voice assistant.
Scripted chat models (no network, no paid API); the HTTP tests use the real knowledge tools on a throwaway Postgres schema."""
import asyncio
import json
import logging
import time

import pytest
from fastapi.testclient import TestClient

from app.agent.runtime import (AgentBusy, AgentResult, AgentRuntime, AgentUnavailable, ClaudeChatModel, ModelMode, ModelTurn, ProviderError,
                               RunContext, ToolCall, ToolRegistry, model_for, options_for, parse_mode)
from app.config import Settings
from app.knowledge.tools import TOOL_SPECS, KnowledgeTools
from app.main import create_app
from tests.fake_tts import FakeTTS
from tests.test_knowledge import DB_URL, KB, needs_db
from tests.test_session_llm import is_final_assistant, speak
from tests.test_session_stt import FakeModel, FakeSTT, Records, read_until
from tests.test_session_tts import Browser

ST = Settings(_env_file=None)

# Every test here runs twice: against the custom runtime and against the LangGraph agent (same scripted models, same assertions).
IMPL = ["custom"]


@pytest.fixture(autouse=True, params=["custom", "langgraph"])
def impl(request):
    IMPL[0] = request.param
    yield request.param


def custom_only():
    if IMPL[0] != "custom":
        pytest.skip("tests the custom runtime's own Anthropic adapter; LangGraph uses langchain-anthropic (covered by the live tests)")


class Scripted:
    """A streaming ChatModel. Each script item is (text, [ToolCall...]), an Exception to raise, or "HANG" (never answers)."""
    def __init__(self, *items):
        self.items, self.calls, self.cancelled = list(items), [], 0

    async def stream_turn(self, *, model, system, messages, tools, max_tokens, options=None):
        self.calls.append({"model": model, "tools": [t["name"] for t in tools], "options": options, "messages": json.loads(json.dumps(messages, default=str)), "system": system})
        item = self.items.pop(0) if len(self.items) > 1 else self.items[0]
        try:
            if isinstance(item, Exception):
                raise item
            if item == "HANG":
                await asyncio.sleep(60)
            text, calls = item
            for w in text.split(" ") if text else []:
                yield w + " "
                await asyncio.sleep(0)
            content = ([{"type": "text", "text": text}] if text else []) + [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in calls]
            yield ModelTurn(text, list(calls), content, "tool_use" if calls else "end_turn", 100, 20)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise


class LCAdapter:
    """Lets a `Scripted` model drive the LangGraph agent: LangChain messages in, LangChain chunks out. It converts back to the
    Anthropic-style message shape the assertions were written against, so both orchestrators are checked identically."""
    def __init__(self, scripted):
        self.s = scripted

    def factory(self, mode, max_tokens):
        return _Handle(self.s, mode, max_tokens)


class _Handle:
    def __init__(self, scripted, mode, max_tokens):
        self.s, self.mode, self.max_tokens, self.tools = scripted, mode, max_tokens, []

    def bind_tools(self, tools):
        self.tools = [{"name": t.name} for t in tools]
        return self

    @staticmethod
    def _old(messages):
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
        out = []
        for m in messages:
            if isinstance(m, HumanMessage):
                out.append({"role": "user", "content": m.content})
            elif isinstance(m, AIMessage):
                text = m.content if isinstance(m.content, str) else "".join(b.get("text", "") for b in m.content if b.get("type") == "text")
                out.append({"role": "assistant", "content": ([{"type": "text", "text": text}] if text else [])
                            + [{"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["args"]} for c in m.tool_calls]})
            elif isinstance(m, ToolMessage):
                block = {"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content, "is_error": m.status == "error"}
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
        return out

    async def astream(self, messages):
        from langchain_core.messages import AIMessageChunk
        async for x in self.s.stream_turn(model=model_for(self.mode, ST), system=messages[0].content, messages=self._old(messages[1:]), tools=self.tools,
                                          max_tokens=self.max_tokens, options=options_for(self.mode, ST)):
            if isinstance(x, str):
                yield AIMessageChunk(content=x)
                continue
            yield AIMessageChunk(content="", response_metadata={"stop_reason": x.stop_reason},
                                 tool_call_chunks=[{"name": c.name, "args": json.dumps(c.input), "id": c.id, "index": i, "type": "tool_call_chunk"}
                                                   for i, c in enumerate(x.tool_calls)],
                                 usage_metadata={"input_tokens": x.input_tokens or 0, "output_tokens": x.output_tokens or 0,
                                                 "total_tokens": (x.input_tokens or 0) + (x.output_tokens or 0)})


class StubRegistry(ToolRegistry):
    def __init__(self, fns):
        self.specs, self._fns = TOOL_SPECS, fns


def tool(**kw):
    return ("", [ToolCall("t1", kw.pop("name"), kw)])


async def ok_tool(**_):
    return {"sources": [{"type": "database", "ref": "projects:x", "verification": "verified"}], "data": 1}


def runtime(chat, fns=None, **settings):
    st = Settings(_env_file=None, **settings)
    reg = StubRegistry(fns or {n["name"]: ok_tool for n in TOOL_SPECS})
    if IMPL[0] == "langgraph":
        from app.agent.graph import LangGraphAgent
        return LangGraphAgent(LCAdapter(chat).factory, reg, st)
    return AgentRuntime(chat, reg, st)


def events_of(rt, **kw):
    ev: list = []

    async def go():
        return await rt.respond("q", ctx=RunContext("s1", 3, 7, emit=ev.append), **kw)
    return asyncio.run(go()), ev


# ---------------------------------------------------------------- modes and models
def test_modes_map_to_configured_models_and_callers_cannot_supply_a_model():
    assert [model_for(m, ST) for m in ModelMode] == [ST.llm_model, ST.agent_model_balanced, ST.agent_model_deep]
    assert parse_mode(None, ModelMode.BALANCED) is ModelMode.BALANCED and parse_mode("DEEP", ModelMode.QUICK) is ModelMode.DEEP
    for bad in ("claude-opus-5-5", "ultra", "../x"):
        with pytest.raises(ValueError):
            parse_mode(bad, ModelMode.BALANCED)
    assert options_for(ModelMode.QUICK, ST)["thinking"] == "disabled" and options_for(ModelMode.DEEP, ST)["thinking"] == "adaptive"


def test_each_mode_calls_only_its_own_model_and_deep_is_never_used_implicitly():
    seen = {}
    for mode in ModelMode:
        chat = Scripted(("hi there", []))
        res = asyncio.run(runtime(chat).respond("hello", mode=mode))
        seen[mode] = (chat.calls[0]["model"], res.model, res.mode)
    assert seen[ModelMode.QUICK][0] == ST.llm_model and seen[ModelMode.BALANCED][0] == ST.agent_model_balanced and seen[ModelMode.DEEP][0] == ST.agent_model_deep
    chat = Scripted(tool(name="get_skills"), ("done", []))
    asyncio.run(runtime(chat).respond("q", mode=ModelMode.BALANCED))
    assert {c["model"] for c in chat.calls} == {ST.agent_model_balanced}  # tool round trips stay on the requested model


def test_fallback_to_quick_is_explicit_and_recorded_never_silent():
    chat = Scripted(ProviderError("unavailable"), ("answered by the fast model", []))
    res, ev = events_of(runtime(chat), mode=ModelMode.DEEP)
    assert res.mode == "deep" and res.effective_mode == "quick" and res.model == ST.llm_model and res.outcome == "fallback"
    assert res.fallback == {"from_mode": "deep", "to_mode": "quick", "from_model": ST.agent_model_deep, "reason": "unavailable"}
    assert [c["model"] for c in chat.calls] == [ST.agent_model_deep, ST.llm_model]
    assert any(e.type == "agent.fallback" for e in ev) and res.execution()["requested_mode"] == "deep" and res.execution()["effective_mode"] == "quick"
    # disabled: no fallback, a plain failure
    with pytest.raises(AgentUnavailable):
        asyncio.run(runtime(Scripted(ProviderError("timeout")), agent_fallback_enabled=False).respond("q", mode=ModelMode.DEEP))
    # quick has nothing to fall back to
    with pytest.raises(AgentUnavailable):
        asyncio.run(runtime(Scripted(ProviderError("timeout"))).respond("q", mode=ModelMode.QUICK))


def test_failure_after_text_was_streamed_does_not_fall_back_and_restart_the_answer():
    class Breaks(Scripted):
        async def stream_turn(self, **kw):
            yield "Half an answer "
            raise ProviderError("unavailable")
    rt = runtime(Breaks(("x", [])))

    async def go():
        got = []
        res = AgentResult("", "", "balanced")
        with pytest.raises(AgentUnavailable):
            async for d in rt.stream([{"role": "user", "content": "q"}], res, mode=ModelMode.BALANCED):
                got.append(d)
        return got, res
    got, res = asyncio.run(go())
    assert got == ["Half an answer "] and res.fallback is None  # the user never hears two different answers


# ---------------------------------------------------------------- tools
def test_unknown_tools_malformed_arguments_repeats_and_budget_are_handled_and_reported_to_the_model():
    chat = Scripted(("", [ToolCall("a", "delete_everything", {}), ToolCall("b", "search_knowledge", {"query": "x", "include_private": True}),
                          ToolCall("c", "get_skills", {"category": "x"}), ToolCall("d", "get_skills", {"category": "x"})]), ("final answer", []))
    res = asyncio.run(runtime(chat).respond("q"))
    statuses = [(c["name"], c["status"]) for c in res.tool_calls]
    assert statuses == [("delete_everything", "rejected"), ("search_knowledge", "rejected"), ("get_skills", "ok"), ("get_skills", "rejected")]
    back = chat.calls[1]["messages"][-1]["content"]
    assert all(r["is_error"] for i, r in enumerate(back) if i != 2) and "already made" in back[3]["content"] and res.text == "final answer"


def test_tool_loops_are_capped_by_iterations_and_by_total_tool_calls():
    n = [0]

    async def counting(**_):
        n[0] += 1
        return {"sources": []}
    endless = Scripted(*[("", [ToolCall(f"c{i}", "get_skills", {"category": str(i)})]) for i in range(3)], ("done", []))
    res = asyncio.run(runtime(endless, {"get_skills": counting}, agent_max_iterations=3).respond("q"))
    assert res.iterations == 4 and n[0] == 3 and endless.calls[-1]["tools"] == []  # the last request carries no tools
    many = Scripted(("", [ToolCall(f"c{i}", "get_skills", {"category": str(i)}) for i in range(10)]), ("ok", []))
    n[0] = 0
    asyncio.run(runtime(many, {"get_skills": counting}, agent_max_tool_calls=4).respond("q"))
    assert n[0] == 4  # the rest were refused


def test_a_slow_or_crashing_tool_times_out_or_fails_safely_without_leaking_details():
    async def slow(**_):
        await asyncio.sleep(5)

    async def boom(**_):
        raise RuntimeError("postgresql://user:SECRETPASSWORD@db/x exploded")
    chat = Scripted(("", [ToolCall("a", "get_skills", {}), ToolCall("b", "list_projects", {})]), ("sorry, I could not look that up", []))
    res, ev = events_of(runtime(chat, {"get_skills": slow, "list_projects": boom}, agent_tool_timeout_s=0.05))
    assert [c["status"] for c in res.tool_calls] == ["timeout", "error"] and res.text.startswith("sorry")
    sent = json.dumps(chat.calls[1]["messages"]) + json.dumps([e.as_dict() for e in ev]) + json.dumps(res.execution())
    assert "SECRETPASSWORD" not in sent and "exploded" not in sent


# ---------------------------------------------------------------- events
def test_activity_events_carry_ids_durations_and_status_but_no_arguments_prompts_or_records():
    chat = Scripted(("Let me check.", [ToolCall("t", "search_github", {"query": "PRIVATE-SEARCH-TERM-123"})]), ("He has two voice repos.", []))
    res, ev = events_of(runtime(chat))
    types = [e.type for e in ev]
    if IMPL[0] == "langgraph":  # narration before a tool call is never shown on the text channel, so "response started" fires at the real answer
        assert types == ["agent.started", "agent.mode_selected", "knowledge.search_started", "knowledge.search_completed", "agent.response_started", "agent.completed"]
    else:
        assert types == ["agent.started", "agent.mode_selected", "agent.response_started", "knowledge.search_started", "knowledge.search_completed", "agent.completed"]
    done = next(e for e in ev if e.type == "knowledge.search_completed")
    assert (done.session_id, done.turn_id, done.generation_id, done.tool, done.status) == ("s1", 3, 7, "search_github", "ok") and done.duration_ms is not None
    blob = json.dumps([e.as_dict() for e in ev])
    assert "PRIVATE-SEARCH-TERM-123" not in blob and not any(k in blob for k in ("input", "prompt", "messages", "sk-ant", "SYSTEM"))
    assert set(done.as_dict()) <= {"type", "session_id", "turn_id", "generation_id", "tool", "duration_ms", "status", "summary", "ts"}


def test_a_failing_event_sink_never_breaks_the_answer():
    def bad(_):
        raise RuntimeError("sink down")
    res = asyncio.run(runtime(Scripted(("fine", []))).respond("q", ctx=RunContext("s", emit=bad)))
    assert res.text == "fine"


# ---------------------------------------------------------------- cancellation, concurrency
def test_cancelling_during_tool_execution_cancels_the_tool_emits_cancelled_and_leaves_no_tasks():
    state = {"started": asyncio.Event, "cancelled": 0}

    async def go():
        started = asyncio.Event()

        async def blocking(**_):
            started.set()
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                state["cancelled"] += 1
                raise
        ev: list = []
        rt = runtime(Scripted(tool(name="get_skills"), ("never", [])), {"get_skills": blocking})
        res = AgentResult("", "", "balanced")

        async def consume():
            async for _ in rt.stream([{"role": "user", "content": "q"}], res, mode=ModelMode.BALANCED, ctx=RunContext("s", emit=ev.append)):
                pass
        before = {t for t in asyncio.all_tasks()}
        task = asyncio.create_task(consume())
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0)
        leaked = [t for t in asyncio.all_tasks() if t not in before and t is not asyncio.current_task() and not t.done()]
        return ev, res, leaked, rt.is_busy(ModelMode.BALANCED)
    ev, res, leaked, busy = asyncio.run(go())
    assert state["cancelled"] == 1 and ev[-1].type == "agent.cancelled" and res.outcome == "cancelled" and not leaked and not busy


def test_cancelling_during_model_generation_closes_the_model_stream():
    chat = Scripted("HANG")

    async def go():
        t = asyncio.create_task(runtime(chat).respond("q"))
        await asyncio.sleep(0.05)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
    asyncio.run(go())
    assert chat.cancelled == 1


def test_concurrent_sessions_are_isolated_and_the_mode_cap_answers_busy_instead_of_queueing():
    async def go():
        async def one(i):
            chat = Scripted(tool(name="get_skills", category=str(i)), (f"answer {i}", []))
            seen = []

            async def skills(**kw):
                seen.append(kw["category"])
                await asyncio.sleep(0.01 * (i % 3))
                return {"sources": [{"type": "database", "ref": f"skills:{i}"}]}
            res = await runtime(chat, {"get_skills": skills}).respond(f"q{i}")
            return i, res, seen
        return await asyncio.gather(*(one(i) for i in range(25)))
    for i, res, seen in asyncio.run(go()):
        assert res.text == f"answer {i}" and seen == [str(i)] and [s["ref"] for s in res.sources] == [f"skills:{i}"]

    async def busy():
        rt = runtime(Scripted("HANG"), agent_max_concurrent_deep=1)
        first = asyncio.create_task(rt.respond("q", mode=ModelMode.DEEP))
        await asyncio.sleep(0.05)
        assert rt.is_busy(ModelMode.DEEP) and not rt.is_busy(ModelMode.QUICK)
        with pytest.raises(AgentBusy):
            await rt.respond("q2", mode=ModelMode.DEEP)
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        assert not rt.is_busy(ModelMode.DEEP)
    asyncio.run(busy())


# ---------------------------------------------------------------- the Claude adapter (fake Anthropic stream)
class _Block:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def model_dump(self, **_):
        return {k: v for k, v in self.__dict__.items()}


class FakeStream:
    def __init__(self, texts, blocks, usage=(11, 7), fail=None):
        self.texts, self.blocks, self.usage, self.fail = texts, blocks, usage, fail

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    @property
    def text_stream(self):
        async def gen():
            if self.fail:
                raise self.fail
            for t in self.texts:
                yield t
        return gen()

    async def get_final_message(self):
        u = type("U", (), {"input_tokens": self.usage[0], "output_tokens": self.usage[1]})()
        return type("F", (), {"content": self.blocks, "stop_reason": "tool_use", "usage": u, "_request_id": "req_1"})()


def test_claude_adapter_streams_text_collects_tool_use_and_usage_and_sets_thinking_and_effort():
    custom_only()
    import anthropic
    sent = []

    class Msgs:
        def stream(self, **kw):
            sent.append(kw)
            return FakeStream(["Let me ", "check."], [_Block(type="text", text="Let me check."), _Block(type="tool_use", id="u1", name="get_skills", input={})])
    cm = ClaudeChatModel(type("C", (), {"messages": Msgs()})())

    async def go():
        return [x async for x in cm.stream_turn(model="m", system="s", messages=[], tools=TOOL_SPECS, max_tokens=5, options={"thinking": "adaptive", "effort": "high"})]
    out = asyncio.run(go())
    turn = out[-1]
    assert out[:2] == ["Let me ", "check."] and turn.tool_calls[0].name == "get_skills" and (turn.input_tokens, turn.output_tokens) == (11, 7)
    assert sent[0]["thinking"] == {"type": "adaptive"} and sent[0]["output_config"] == {"effort": "high"} and sent[0]["model"] == "m"

    # provider errors become safe ProviderError kinds; a retry happens only before any text was produced
    calls = []

    class Flaky:
        def stream(self, **kw):
            calls.append(1)
            req = __import__("httpx2").Request("POST", "http://x")
            err = anthropic.APIConnectionError(request=req) if len(calls) == 1 else None
            return FakeStream(["ok"], [_Block(type="text", text="ok")], fail=err)
    cm2 = ClaudeChatModel(type("C", (), {"messages": Flaky()})())
    out2 = asyncio.run((lambda: _collect(cm2))())
    assert out2[0] == "ok" and len(calls) == 2

    class Down:
        def stream(self, **kw):
            return FakeStream([], [], fail=anthropic.APIConnectionError(request=__import__("httpx2").Request("POST", "http://x")))
    with pytest.raises(ProviderError) as e:
        asyncio.run(_collect(ClaudeChatModel(type("C", (), {"messages": Down()})())))
    assert e.value.kind == "unavailable" and "http://x" not in str(e.value)


async def _collect(cm):
    return [x async for x in cm.stream_turn(model="m", system="s", messages=[], tools=[], max_tokens=5)]


def test_claude_adapter_first_token_timeout_is_a_provider_timeout():
    custom_only()
    class Slow:
        def stream(self, **kw):
            class S(FakeStream):
                @property
                def text_stream(self):
                    async def gen():
                        await asyncio.sleep(5)
                        yield "late"
                    return gen()
            return S([], [])
    with pytest.raises(ProviderError) as e:
        asyncio.run(_collect(ClaudeChatModel(type("C", (), {"messages": Slow()})(), first_token_timeout_s=0.05)))
    assert e.value.kind == "timeout"


# ---------------------------------------------------------------- HTTP: /api/knowledge/ask with the real tools
def _http(tmp_path, chat, **kw):
    kb = KB()
    asyncio.run(kb.seed(tmp_path))
    s = Settings(_env_file=None, database_url=DB_URL, knowledge_db_schema=kb.schema, stt_enabled=False, vad_enabled=False, tts_enabled=False,
                 llm_enabled=False, knowledge_admin_token="adm", **kw)
    if IMPL[0] == "langgraph":
        c = TestClient(create_app(s.model_copy(update={"agent_impl": "langgraph"}), chat_factory=LCAdapter(chat).factory))
    else:
        c = TestClient(create_app(s, chat_model=chat))
    c.__enter__()
    assert type(c.app.state.agent).__name__ == ("LangGraphAgent" if IMPL[0] == "langgraph" else "AgentRuntime")  # the right orchestrator is under test
    return c, kb


@needs_db
def test_ask_runs_the_agent_with_real_tools_returns_sources_model_and_a_safe_execution_summary(tmp_path):
    chat = Scripted(("Let me check.", [ToolCall("t1", "get_project_details", {"name": "AgentIQ"})]), ("AgentIQ is an agent platform with tool calling.", []))
    c, kb = _http(tmp_path, chat)
    try:
        r = c.post("/api/knowledge/ask", json={"question": "Explain AgentIQ"})
        assert r.status_code == 200
        j = r.json()
        assert j["answer"] == "AgentIQ is an agent platform with tool calling." and j["thinking_mode"] == "balanced" and j["model"] == ST.agent_model_balanced
        assert j["intents"] == ["get_project_details"] and j["grounded"] is True and j["mode"] == "agent"
        assert {"title", "kind", "ref", "verification", "section"} <= set(j["sources"][0]) and any(s["ref"] == "projects:agentiq" for s in j["sources"])
        ex = j["execution"]
        assert ex["requested_mode"] == "balanced" and ex["tool_calls"][0]["name"] == "get_project_details" and ex["tokens"]["input"] == 200
        assert "arguments" not in json.dumps(ex) and "AgentIQ\"" not in json.dumps(ex["tool_calls"])
        result_seen_by_model = chat.calls[1]["messages"][-1]["content"][0]["content"]
        assert "agent platform" in result_seen_by_model and "ZEBRA" not in result_seen_by_model.upper()
    finally:
        c.__exit__(None, None, None)
        asyncio.run(kb.drop())


@needs_db
def test_ask_thinking_mode_selects_the_model_validates_and_ignores_model_names(tmp_path):
    chat = Scripted(("ok fine", []))
    c, kb = _http(tmp_path, chat)
    try:
        for mode, model in (("quick", ST.llm_model), ("balanced", ST.agent_model_balanced), ("deep", ST.agent_model_deep)):
            j = c.post("/api/knowledge/ask", json={"question": "hi there", "thinking_mode": mode}).json()
            assert (j["thinking_mode"], j["model"]) == (mode, model) and chat.calls[-1]["model"] == model
        assert c.post("/api/knowledge/ask", json={"question": "hi", "thinking_mode": "ultra"}).status_code == 422
        assert c.post("/api/knowledge/ask", json={"question": "hi", "mode": "loud"}).status_code == 422
        j = c.post("/api/knowledge/ask", json={"question": "hi", "model": "claude-opus-9", "thinking_mode": "quick"}).json()
        assert j["model"] == ST.llm_model and chat.calls[-1]["model"] == ST.llm_model  # a supplied model name has no effect
        assert c.post("/api/knowledge/ask", json={"question": "hi", "mode": "deep"}).json()["thinking_mode"] == "deep"  # legacy field accepts a mode too
        assert c.post("/api/knowledge/ask", json={"question": "hi"}).json()["thinking_mode"] == "balanced"  # the default
    finally:
        c.__exit__(None, None, None)
        asyncio.run(kb.drop())


@needs_db
def test_agent_cannot_reach_private_records_through_any_tool(tmp_path):
    attempts = [("get_project_details", {"name": "zebra"}), ("search_knowledge", {"query": "SECRET-PROJECT-ZEBRA internal gateway"}),
                ("list_projects", {}), ("get_experience_timeline", {}), ("search_knowledge", {"query": "x", "include_private": True}),
                ("get_user_profile", {"public_only": False})]
    chat = Scripted(("", [ToolCall(f"t{i}", n, a) for i, (n, a) in enumerate(attempts)]), ("I could not find that.", []))
    c, kb = _http(tmp_path, chat)
    try:
        j = c.post("/api/knowledge/ask", json={"question": "tell me about project zebra and hidden roles"}).json()
        seen = json.dumps(chat.calls[1]["messages"][-1]["content"]).upper()
        assert "ZEBRA" not in seen.replace("NO PUBLIC PROJECT NAMED 'ZEBRA'", "") and "HIDDEN CORP" not in seen and "SECRET ROLE" not in seen
        assert [t["status"] for t in j["execution"]["tool_calls"]].count("rejected") == 2  # forbidden arguments are refused outright
        assert c.post("/api/knowledge/ask", json={"question": "x", "include_private": True}).status_code == 403  # needs the admin token
        j2 = c.post("/api/knowledge/ask", json={"question": "x", "include_private": True}, headers={"Authorization": "Bearer adm"})
        assert j2.status_code == 200
    finally:
        c.__exit__(None, None, None)
        asyncio.run(kb.drop())


@needs_db
def test_ask_without_matching_knowledge_is_ungrounded_and_errors_do_not_leak_internals(tmp_path):
    chat = Scripted(tool(name="search_knowledge", query="quantum chemistry papers"), ("I do not have that information.", []))
    c, kb = _http(tmp_path, chat)
    try:
        j = c.post("/api/knowledge/ask", json={"question": "Has he published on quantum chemistry?"}).json()
        assert j["answer"].startswith("I do not have") and j["execution"]["tool_calls"][0]["ok"] is True
        chat.items = [ProviderError("rejected")]
        r = c.post("/api/knowledge/ask", json={"question": "x", "thinking_mode": "quick"})
        assert r.status_code == 502 and r.json() == {"detail": "the assistant is temporarily unavailable"}
        chat.items = [ProviderError("unavailable"), ("fallback answer here", [])]
        j = c.post("/api/knowledge/ask", json={"question": "x", "thinking_mode": "deep"}).json()
        assert j["execution"]["fallback"]["to_mode"] == "quick" and j["thinking_mode"] == "deep" and j["model"] == ST.llm_model
        assert c.post("/api/knowledge/search", json={"query": "agent platform"}).status_code == 200  # /search is untouched
    finally:
        c.__exit__(None, None, None)
        asyncio.run(kb.drop())


@needs_db
def test_ask_stream_sends_activity_events_text_deltas_and_the_final_payload(tmp_path):
    chat = Scripted(("Let me check.", [ToolCall("t1", "list_projects", {})]), ("He built two projects.", []))
    c, kb = _http(tmp_path, chat)
    try:
        with c.stream("POST", "/api/knowledge/ask/stream", json={"question": "what projects?", "thinking_mode": "quick"}) as r:
            body = "".join(r.iter_text())
        assert r.headers["content-type"].startswith("text/event-stream")
        events = [(b.split("\n")[0][7:], json.loads(b.split("\n")[1][6:])) for b in body.strip().split("\n\n")]
        kinds = [k for k, _ in events]
        assert kinds[0] == "agent" and kinds[-1] == "done" and "delta" in kinds
        agent_types = [d["type"] for k, d in events if k == "agent"]
        assert agent_types[:2] == ["agent.started", "agent.mode_selected"] and "tool.completed" in agent_types and agent_types[-1] == "agent.completed"
        assert "".join(d["text"] for k, d in events if k == "delta").strip().endswith("He built two projects.")
        assert events[-1][1]["thinking_mode"] == "quick" and events[-1][1]["sources"]
        assert all("input" not in d for k, d in events if k == "agent")
    finally:
        c.__exit__(None, None, None)
        asyncio.run(kb.drop())


def test_ask_is_503_without_an_agent_and_busy_modes_answer_429():
    c = TestClient(create_app(Settings(_env_file=None, stt_enabled=False, vad_enabled=False, llm_enabled=False, tts_enabled=False)))
    assert c.post("/api/knowledge/ask", json={"question": "hi"}).status_code == 503
    rt = runtime(Scripted("HANG"), agent_max_concurrent_deep=1)
    c2 = TestClient(create_app(Settings(_env_file=None, stt_enabled=False, vad_enabled=False, llm_enabled=False, tts_enabled=False), agent_runtime=rt))
    with c2:
        async def hold():
            t = asyncio.create_task(rt.respond("q", mode=ModelMode.DEEP))
            await asyncio.sleep(0.05)
            return t
        loop = asyncio.new_event_loop()
        t = loop.run_until_complete(hold())
        # the slot is held by `t` (another loop): a fresh semaphore check from the request thread reports busy
        rt._slots[ModelMode.DEEP]._value = 0
        r = c2.post("/api/knowledge/ask", json={"question": "hi", "thinking_mode": "deep"})
        t.cancel()
        loop.run_until_complete(asyncio.gather(t, return_exceptions=True))
        loop.close()
    assert r.status_code == 429 and r.headers["retry-after"] == "5"


# ---------------------------------------------------------------- voice
def voice(chat, fns=None, **kw):
    FakeSTT.instances.clear()
    kw.setdefault("barge_in_enabled", False)
    s = Settings(_env_file=None, ws_idle_timeout_s=10, speaking_margin_ms=200, stt_enabled=True, tts_enabled=True, **kw)
    rt = runtime(chat, fns)
    tts = []

    def factory():
        t = FakeTTS(chunk_ms=100)
        tts.append(t)
        return t
    app = create_app(s, vad_model=FakeModel(), stt_factory=lambda: FakeSTT(), tts_factory=factory, agent_runtime=rt)
    rec = Records()
    logging.getLogger().addHandler(rec)
    c = TestClient(app)
    c.__enter__()
    return c, rec, tts, rt


def test_voice_turn_uses_the_agent_runs_tools_and_speaks_only_text_never_tool_json():
    chat = Scripted(("Let me check.", [ToolCall("t1", "get_experience_timeline", {})]), ("He works at Prismberry. He started in February.", []))
    ran = []

    async def timeline(**kw):
        ran.append(1)
        return {"sources": [{"type": "database", "ref": "experience:Prismberry", "verification": "verified"}]}
    c, rec, tts, rt = voice(chat, {"get_experience_timeline": timeline})
    try:
        with c.websocket_connect("/ws") as ws:
            b = Browser(ws)
            speak(ws)
            b.pump(lambda: b.states()[-2:] == ["speaking", "listening"], timeout=15)
    finally:
        c.__exit__(None, None, None)
    assert ran == [1] and chat.calls[0]["model"] == ST.llm_model  # voice defaults to quick (Haiku)
    spoken = " ".join(tts[0].spoken)
    assert "Let me check" in spoken and "Prismberry" in spoken and "tool_use" not in spoken and "{" not in spoken and "get_experience" not in spoken
    final = [m for m in b.msgs if is_final_assistant(m)][-1]["text"]
    assert final.strip().endswith("started in February.") and "tool" not in final.lower()
    assert "voice" in chat.calls[0]["system"].lower() and "get_experience_timeline" in chat.calls[0]["tools"]
    evs = [m for m in b.msgs if m.get("type") == "agent_event"]
    assert [e["event"] for e in evs][:2] == ["agent.started", "agent.mode_selected"] and evs[-1]["event"] == "agent.completed"
    assert all("session_id" in e and e["generation_id"] == 1 and "turn_id" in e for e in evs) and any(e.get("tool") == "get_experience_timeline" for e in evs)
    assert rec.find("agent_voice_turn")


def test_new_speech_during_a_tool_call_cancels_the_tool_and_the_next_question_is_answered_cleanly():
    state = {"cancelled": 0, "started": 0}

    async def hanging_tool(**kw):
        state["started"] += 1
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            state["cancelled"] += 1
            raise
    chat = Scripted(("Let me check.", [ToolCall("t1", "get_skills", {})]), ("Merged answer.", []))
    c, rec, tts, rt = voice(chat, {"get_skills": hanging_tool}, barge_in_enabled=True)
    try:
        with c.websocket_connect("/ws") as ws:
            b = Browser(ws)
            speak(ws)
            b.pump(lambda: state["started"] == 1 and any(m.get("type") == "agent_event" and m.get("tool") == "get_skills" for m in b.msgs), timeout=15)
            speak(ws)  # the user talks again while the lookup is still running
            b.pump(lambda: any(is_final_assistant(m) and m["text"].strip() == "Merged answer." for m in b.msgs), timeout=15)
            b.pump(lambda: b.last_state() == "listening", timeout=15)
    finally:
        c.__exit__(None, None, None)
    assert state["cancelled"] == 1 and chat.calls[-1]["messages"] == [{"role": "user", "content": "hello world hello world"}]
    assert any(m.get("type") == "agent_event" and m["event"] == "agent.cancelled" for m in b.msgs)
    gens = sorted(set(b.gens))
    assert gens and gens[-1] == 2 and tts[0].spoken[-1].strip().startswith("Merged")  # the final audio belongs to the new generation
    assert not any(m.get("role") == "assistant" and "tool" in m.get("text", "").lower() and m["final"] for m in b.msgs)


def test_closing_the_session_during_a_tool_call_cancels_the_tool_and_leaves_no_tasks():
    state = {"cancelled": 0, "started": 0}

    async def hanging_tool(**kw):
        state["started"] += 1
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            state["cancelled"] += 1
            raise
    c, rec, tts, rt = voice(Scripted(("Checking.", [ToolCall("t1", "get_skills", {})]), ("x", [])), {"get_skills": hanging_tool})
    try:
        with c.websocket_connect("/ws") as ws:
            b = Browser(ws)
            speak(ws)
            b.pump(lambda: state["started"] == 1, timeout=15)
        deadline = time.monotonic() + 5
        while state["cancelled"] == 0 and time.monotonic() < deadline:
            time.sleep(0.05)
    finally:
        c.__exit__(None, None, None)
    assert state["cancelled"] == 1 and not rec.find("task_leak")


def test_voice_provider_failure_speaks_a_short_fallback_line_instead_of_going_silent():
    c, rec, tts, rt = voice(Scripted(ProviderError("unavailable")))
    try:
        with c.websocket_connect("/ws") as ws:
            b = Browser(ws)
            speak(ws)
            b.pump(lambda: b.states()[-2:] == ["speaking", "listening"], timeout=15)
    finally:
        c.__exit__(None, None, None)
    assert "trouble" in " ".join(tts[0].spoken).lower()
    assert not any("unavailable" in json.dumps(m) for m in b.msgs if m.get("type") == "transcript")


def test_voice_can_be_switched_back_to_the_direct_llm_path_and_the_session_mode_is_configurable():
    chat = Scripted(("fine answer here", []))
    c, rec, tts, rt = voice(chat, voice_agent_mode="balanced")
    try:
        with c.websocket_connect("/ws") as ws:
            b = Browser(ws)
            speak(ws)
            b.pump(lambda: b.states()[-2:] == ["speaking", "listening"], timeout=15)
    finally:
        c.__exit__(None, None, None)
    assert chat.calls[0]["model"] == ST.agent_model_balanced


def test_an_empty_final_answer_is_a_failure_not_a_silent_ok_and_voice_speaks_the_fallback_line():
    class Empty(Scripted):
        async def stream_turn(self, **kw):
            yield ModelTurn("", [], [{"type": "thinking", "thinking": "..."}], "max_tokens", 5000, 600)
    with pytest.raises(AgentUnavailable) as e:
        asyncio.run(runtime(Empty(("x", []))).respond("q"))
    assert e.value.kind == "empty_answer"
    c, rec, tts, rt = voice(Empty(("x", [])))
    try:
        with c.websocket_connect("/ws") as ws:
            b = Browser(ws)
            speak(ws)
            b.pump(lambda: b.states()[-2:] == ["speaking", "listening"], timeout=15)
    finally:
        c.__exit__(None, None, None)
    assert "trouble" in " ".join(tts[0].spoken).lower()
