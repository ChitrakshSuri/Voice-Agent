"""LangGraph-specific behaviour (Phase 14.5): graph shape, LangChain tool interface, state hygiene, the retrieval node, Claude configuration by mode,
and a genuine LangChain `BaseChatModel` driving the graph. No network, no paid calls. The shared behavioural tests
(fallback, caps, cancellation, HTTP, SSE, voice) live in test_agent_integration.py and run against both orchestrators."""
import asyncio
import json
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from app.agent.graph import (AgentState, LangGraphAgent, langchain_tools, make_claude, provider_kind, text_of, to_messages)
from app.agent.runtime import AgentResult, AgentUnavailable, ModelMode, ProviderError, RunContext, ToolRegistry, model_for
from app.config import Settings
from app.knowledge.tools import TOOL_SPECS
from tests.test_agent_integration import StubRegistry, ok_tool

ST = Settings(_env_file=None)


class FakeChat(BaseChatModel):
    """A real LangChain chat model (not a duck type): scripted turns, supports bind_tools and streaming."""
    script: list = []
    seen: list = []
    bound: list = []

    @property
    def _llm_type(self) -> str:
        return "fake-scripted"

    def bind_tools(self, tools, **kw):
        return self.model_copy(update={"bound": [t.name for t in tools]})

    def _generate(self, messages, stop=None, run_manager=None, **kw) -> ChatResult:
        raise NotImplementedError

    async def _astream(self, messages, stop=None, run_manager=None, **kw):
        self.seen.append({"bound": list(self.bound), "n": len(messages)})
        text, calls = self.script.pop(0)
        for w in [x + " " for x in text.split(" ")] if text else []:
            yield ChatGenerationChunk(message=AIMessageChunk(content=[{"type": "text", "text": w, "index": 0}]))
        yield ChatGenerationChunk(message=AIMessageChunk(
            content="", tool_call_chunks=[{"name": n, "args": json.dumps(a), "id": f"id{i}", "index": i, "type": "tool_call_chunk"} for i, (n, a) in enumerate(calls)],
            usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}, response_metadata={"stop_reason": "tool_use" if calls else "end_turn"}))


def agent(fake, fns=None, **settings):
    return LangGraphAgent(lambda mode, mt: fake, StubRegistry(fns or {n["name"]: ok_tool for n in TOOL_SPECS}), Settings(_env_file=None, **settings))


def run(rt, q="hello", **kw):
    ev: list = []
    res = asyncio.run(rt.respond(q, ctx=RunContext("s", 1, 1, emit=ev.append), **kw))
    return res, ev


def test_graph_has_the_documented_nodes_and_conditional_tool_routing():
    g = agent(FakeChat(script=[("hi", [])])).graph.get_graph()
    assert {"init", "retrieve", "call_model", "tools", "finalize", "handle_error"} <= set(g.nodes)
    edges = {(e.source, e.target, e.conditional) for e in g.edges}
    assert ("call_model", "tools", True) in edges and ("call_model", "finalize", True) in edges and ("call_model", "handle_error", True) in edges
    assert ("tools", "call_model", False) in edges and ("__start__", "init", False) in edges and ("finalize", "__end__", False) in edges


def test_a_real_langchain_chat_model_streams_calls_tools_and_finishes():
    fake = FakeChat(script=[("Let me check.", [("get_skills", {"category": "ai"}), ("list_projects", {})]), ("He knows Python.", [])], seen=[])
    res, ev = run(agent(fake))
    assert res.text == "He knows Python." and res.iterations == 2 and [t["name"] for t in res.tool_calls] == ["get_skills", "list_projects"]
    assert fake.seen[0]["bound"] and "get_skills" in fake.seen[0]["bound"] and res.input_tokens == 20 and res.output_tokens == 10
    assert [e.type for e in ev][:2] == ["agent.started", "agent.mode_selected"] and ev[-1].type == "agent.completed"


def test_tools_are_langchain_structured_tools_with_typed_schemas_and_no_extra_arguments():
    tools = langchain_tools(StubRegistry({n["name"]: ok_tool for n in TOOL_SPECS}))
    assert set(tools) == {s["name"] for s in TOOL_SPECS} and "ingest_document" not in tools  # the same seven read-only tools, nothing writable
    sk = tools["search_knowledge"].args_schema.model_json_schema()
    assert sk["required"] == ["query"] and sk["properties"]["limit"]["maximum"] == 10 and sk["properties"]["query"]["maxLength"] == 300
    assert sk.get("additionalProperties") is False
    with pytest.raises(Exception):
        tools["search_knowledge"].args_schema(query="x", include_private=True)  # forbidden argument fails at the schema as well


def test_state_holds_only_summaries_never_arguments_prompts_or_keys():
    fake = FakeChat(script=[("", [("search_github", {"query": "SECRET-QUERY-XYZ"})]), ("done here", [])], seen=[])
    rt = agent(fake)
    final = {}

    async def go():
        async for kind, payload in rt.graph.astream(
                {"question": "q", "mode": "balanced", "channel": "text", "messages": to_messages([{"role": "user", "content": "q"}])},
                {"configurable": {"registry": rt.registry, "public_only": True, "base_system": None, "max_tokens": 100, "t0": 0.0}}, stream_mode=["custom", "values"]):
            if kind == "values":
                final.update(payload)
    asyncio.run(go())
    assert set(final) <= set(AgentState.__annotations__)
    assert set(final["tool_calls"][0]) == {"name", "ok", "status", "ms"}  # no arguments, no results
    assert "SECRET-QUERY-XYZ" not in json.dumps(final["tool_calls"]) and "api_key" not in json.dumps({k: v for k, v in final.items() if k != "messages"})


def test_thinking_blocks_are_never_spoken_or_returned_as_text():
    class Thinker(FakeChat):
        async def _astream(self, messages, stop=None, run_manager=None, **kw):
            yield ChatGenerationChunk(message=AIMessageChunk(content=[{"type": "thinking", "thinking": "PRIVATE-REASONING", "index": 0}]))
            yield ChatGenerationChunk(message=AIMessageChunk(content=[{"type": "text", "text": "Visible answer.", "index": 1}],
                                                             response_metadata={"stop_reason": "end_turn"}))
    rt = agent(Thinker(script=[]))
    got = []

    async def go():
        res = AgentResult("", "", "balanced")
        async for d in rt.stream([{"role": "user", "content": "q"}], res, mode=ModelMode.BALANCED):
            got.append(d)
        return res
    res = asyncio.run(go())
    assert "".join(got) == "Visible answer." and res.text == "Visible answer." and "PRIVATE-REASONING" not in json.dumps(res.execution())


def test_the_retrieval_node_adds_a_capped_context_block_only_when_enabled():
    class KC:
        empty = False
        sources = []

        def render(self, owner):
            return f"KNOWLEDGE BASE for {owner}: He built AgentIQ."
    asked = []

    async def retr(q, po):
        asked.append((q, po))
        return KC()
    for mode, expect in (("off", False), ("voice", False), ("all", True)):
        fake = FakeChat(script=[("ok", [])], seen=[])
        rt = LangGraphAgent(lambda m, t: fake, StubRegistry({}), Settings(_env_file=None, agent_preretrieve=mode), retriever=retr)
        asked.clear()
        res, ev = run(rt, "what did he build?")
        assert bool(asked) is expect and (("knowledge.search_completed" in [e.type for e in ev]) is expect)
    assert asked == [("what did he build?", True)]  # public-only by default

    # voice mode retrieves for the voice channel only
    fake = FakeChat(script=[("ok", [])], seen=[])
    rt = LangGraphAgent(lambda m, t: fake, StubRegistry({}), Settings(_env_file=None, agent_preretrieve="voice"), retriever=retr)
    asked.clear()
    run(rt, "hi", channel="voice")
    assert len(asked) == 1


def test_a_failing_retrieval_node_does_not_stop_the_answer():
    async def boom(q, po):
        raise RuntimeError("db down postgresql://u:PW@h/x")
    fake = FakeChat(script=[("still answered", [])], seen=[])
    rt = LangGraphAgent(lambda m, t: fake, StubRegistry({}), Settings(_env_file=None, agent_preretrieve="all"), retriever=boom)
    res, ev = run(rt)
    assert res.text == "still answered" and "PW" not in json.dumps([e.as_dict() for e in ev])


def test_claude_is_built_through_langchain_with_the_configured_model_thinking_and_effort_per_mode():
    seen = {}
    for mode in ModelMode:
        llm = make_claude(ST, mode, 700, "sk-test")
        seen[mode] = (llm.model, llm.thinking, (llm.output_config or {}).get("effort"), llm.max_tokens)
        assert type(llm).__name__ == "ChatAnthropic"
    assert seen[ModelMode.QUICK] == (model_for(ModelMode.QUICK, ST), {"type": "disabled"}, "low", 700)
    assert seen[ModelMode.BALANCED] == ("claude-sonnet-5-5", {"type": "between_tools"}, "medium", 700)
    assert seen[ModelMode.DEEP] == ("claude-opus-5-5", {"type": "adaptive"}, "high", 700)
    st = Settings(_env_file=None, agent_model_balanced="claude-sonnet-custom")
    assert make_claude(st, ModelMode.BALANCED, 10, "k").model == "claude-sonnet-custom"  # configurable by environment, never by a visitor


def test_provider_errors_are_reduced_to_safe_kinds():
    class RateLimitError(Exception): ...
    class APIConnectionError(Exception): ...
    class APITimeoutError(Exception): ...
    assert provider_kind(ProviderError("unavailable")) == "unavailable" and provider_kind(RateLimitError("429 secret")) == "rate_limited"
    assert provider_kind(APIConnectionError()) == "unavailable" and provider_kind(APITimeoutError()) == "timeout" and provider_kind(TimeoutError()) == "timeout"
    assert provider_kind(ValueError("bad request")) == "rejected"


def test_an_unexpected_model_exception_becomes_a_clean_unavailable_error_without_its_details():
    class Broken(FakeChat):
        async def _astream(self, messages, stop=None, run_manager=None, **kw):
            raise RuntimeError("Authorization: Bearer sk-ant-LEAK")
            yield  # pragma: no cover
    with pytest.raises(AgentUnavailable) as e:
        run(agent(Broken(script=[])), mode=ModelMode.QUICK)
    assert e.value.kind == "rejected" and "sk-ant" not in str(e.value)


def test_text_of_and_message_conversion_ignore_non_text_blocks():
    m = AIMessage(content=[{"type": "thinking", "thinking": "x"}, {"type": "text", "text": "a"}, {"type": "tool_use", "id": "1", "name": "n", "input": {}}, {"type": "text", "text": "b"}])
    assert text_of(m) == "ab"
    assert [type(x).__name__ for x in to_messages([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}, {"role": "user", "content": ""}])] == ["HumanMessage", "AIMessage"]


def test_two_agents_runs_do_not_share_state():
    async def go():
        async def one(i):
            fake = FakeChat(script=[("", [("get_skills", {"category": str(i)})]), (f"answer {i}", [])], seen=[])
            seen = []

            async def skills(**kw):
                seen.append(kw["category"])
                await asyncio.sleep(0.01)
                return {"sources": [{"type": "database", "ref": f"skills:{i}"}]}
            res = await agent(fake, {"get_skills": skills}).respond(f"q{i}")
            return i, res, seen
        return await asyncio.gather(*(one(i) for i in range(12)))
    for i, res, seen in asyncio.run(go()):
        assert res.text == f"answer {i}" and seen == [str(i)] and [s["ref"] for s in res.sources] == [f"skills:{i}"]
