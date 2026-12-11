"""LangGraph orchestration of the knowledge agent (Phase 14.5).

What moved to LangChain / LangGraph, and what stayed ours:
* LangChain: `ChatAnthropic` (Claude streaming, thinking, tool calling), message types, `StructuredTool` with Pydantic argument models.
* LangGraph: the control flow, a `StateGraph` with a typed state, conditional edges for tool routing, and `astream` for streaming.
* Ours (unchanged on purpose): the read-only `KnowledgeTools`, `ToolRegistry` validation and public/private isolation, tool timeouts,
  iteration / call caps, duplicate-call refusal, per-mode concurrency, explicit fallback, the `AgentEvent` protocol, metrics, and the
  voice pipeline around it.

Graph:

    START -> init -> retrieve -> call_model --tool calls?--> tools --> call_model ...
                                     |                                     (bounded by the iteration / call caps)
                                     +--no--> finalize -> END           error -> handle_error -> END

The model never touches the database: it can only REQUEST a tool; the `tools` node validates the request against the registry,
runs it with a timeout, and returns a `ToolMessage`. State holds only what execution needs: messages, a capped context string,
source references, tool-call summaries (names, outcome, timing; never arguments) and counters. Nothing sensitive, no keys.

Streaming: nodes write `{"delta": ...}` and `{"event": ...}` to LangGraph's custom stream; `LangGraphAgent.stream` turns them into
text deltas (for the SSE endpoint and the voice sentence chunker) and `AgentEvent`s (the existing activity protocol).
Cancellation: the consumer's `CancelledError` propagates through `astream` into the running node, which cancels the Anthropic
stream or the tool call; nothing is yielded afterwards."""
import asyncio
import functools
import hashlib
import json
import re
import time
from typing import Annotated, Any, AsyncIterator, Awaitable, Callable, TypedDict

from langchain_core.messages import AIMessage, AIMessageChunk, AnyMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import ConfigDict, Field, create_model

from app.agent.runtime import (MAX_TOOL_RESULT_CHARS, SEARCH_TOOLS, AgentBusy, AgentResult, AgentUnavailable, ModelMode, ProviderError, RunContext,
                               ToolRegistry, build_system, model_for, options_for)
from app.config import Settings
from app.knowledge.tools import TOOL_SPECS, ToolInputError
from app.utils.logging import get_logger

log = get_logger("agent.graph")
ChatFactory = Callable[[ModelMode, int], Any]          # (effective mode, max_tokens) -> a LangChain chat model
Retriever = Callable[[str, bool], Awaitable[Any]]      # (question, public_only) -> KnowledgeContext


# ---------------------------------------------------------------- state
class AgentState(TypedDict, total=False):
    """Only what execution needs. Tool results live in `messages` as ToolMessages; `sources` holds references, not records."""
    question: str
    mode: str                         # requested thinking mode
    effective_mode: str               # differs only after an explicit, recorded fallback
    model: str
    channel: str                      # text | voice
    session_id: str | None
    turn_id: int | None
    generation_id: int | None
    messages: Annotated[list[AnyMessage], add_messages]
    context: str                      # optional pre-retrieved, sanitised, size-capped knowledge block
    sources: list[dict]
    tool_calls: list[dict]            # {name, ok, status, ms}: never arguments or results
    seen_calls: list[str]             # hashes of (tool, arguments) already executed this run
    iterations: int
    input_tokens: int
    output_tokens: int
    first_token_ms: float | None
    fallback: dict | None
    truncated: bool
    text: str
    error: str | None                 # safe provider-failure kind
    status: str                       # running | done | error


# ---------------------------------------------------------------- tools (LangChain interface over the existing, validated registry)
def _args_model(spec: dict):
    schema = spec["input_schema"]
    required = set(schema.get("required", []))
    fields: dict[str, Any] = {}
    for k, p in schema["properties"].items():
        kind = str if p["type"] == "string" else int
        fields[k] = (kind, Field(... if k in required else None, max_length=p.get("maxLength") if kind is str else None,
                                 ge=p.get("minimum"), le=p.get("maximum")))
    return create_model(f"{spec['name']}_args", __config__=ConfigDict(extra="forbid"), **fields)


_ARG_MODELS = {s["name"]: _args_model(s) for s in TOOL_SPECS}


def langchain_tools(registry: ToolRegistry) -> dict[str, StructuredTool]:
    """The same seven read-only tools, as LangChain tools. Their coroutine is `registry.run`, which validates the arguments and
    calls the one implementation in `KnowledgeTools`. Nothing here can reach the database or a private record directly."""
    out = {}
    for spec in registry.specs:
        name = spec["name"]

        async def run(_name: str = name, **kw: Any) -> dict:
            return await registry.run(_name, {k: v for k, v in kw.items() if v is not None})
        out[name] = StructuredTool(name=name, description=spec["description"], args_schema=_ARG_MODELS[name], coroutine=run)
    return out


# ---------------------------------------------------------------- helpers
def to_messages(history: list[dict]) -> list[BaseMessage]:
    out: list[BaseMessage] = []
    for m in history:
        c = m.get("content")
        if isinstance(c, list):  # tolerate block lists from older callers: keep text only
            c = "".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")
        if not isinstance(c, str) or not c:
            continue
        out.append(HumanMessage(c) if m.get("role") == "user" else AIMessage(c))
    return out


def text_of(msg: BaseMessage) -> str:
    c = msg.content
    if isinstance(c, str):
        return c
    return "".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")  # thinking blocks are never text


NARRATION_HOLD_CHARS = 160


INTRO_RE = re.compile(
    r"\b(tell me about (him|chitraksh|his (background|experience|career|work)|this (person|candidate)|yourself)|"
    r"(give|write) me an? (short |quick |brief )?(intro|introduction|overview|summary|bio)|introduce (him|chitraksh|yourself)|"
    r"who (is|'s) (he|chitraksh|this (person|candidate))|what (do|can) you (know|tell me) about (him|chitraksh)|(know|learn|hear) (more )?about (him|chitraksh)|"
    r"(his|chitraksh'?s?) (background|bio|biography|profile|career)|"
    r"years? of (full[- ]?time |total |work |professional |industry )?experience|how long (has he|have you) (been working|worked)|how (much|many)\b.{0,40}\bexperience|full[- ]?time|"
    r"tell me about (his|chitraksh'?s?) (research|publications?|papers?)|(his|chitraksh'?s?) (research|publications?|papers?)|research (paper|work|publication)s?|"
    r"(has|did|have) (he|chitraksh|you) (published|publish)|publications?)\b",
    re.I)


def is_introduction(question: str) -> bool:
    """Introductions and experience-total questions: answered from one deterministic fetch of the owner's approved records (no tool-call turn)."""
    return bool(question) and len(question) <= 300 and bool(INTRO_RE.search(question))


def _without_thinking(messages: list[BaseMessage]) -> list[BaseMessage]:
    """After a fallback to another model, earlier thinking blocks (bound to the first model) must not be replayed."""
    out = []
    for m in messages:
        if isinstance(m, AIMessage) and isinstance(m.content, list):
            m = m.model_copy(update={"content": [b for b in m.content if not (isinstance(b, dict) and b.get("type") in ("thinking", "redacted_thinking"))]})
        out.append(m)
    return out


def provider_kind(e: BaseException) -> str:
    """Reduce any provider exception to a safe kind. Details go to the server log only."""
    if isinstance(e, ProviderError):
        return e.kind
    name = type(e).__name__
    if isinstance(e, TimeoutError) or "Timeout" in name:
        return "timeout"
    if "RateLimit" in name:
        return "rate_limited"
    if name in ("InternalServerError", "APIConnectionError", "OverloadedError", "ServiceUnavailableError") or getattr(e, "status_code", 0) in (500, 502, 503, 529):
        return "unavailable"
    return "rejected"


def make_claude(settings: Settings, mode: ModelMode, max_tokens: int, api_key: str) -> Any:
    """Claude via the supported LangChain integration. The model id comes only from configuration, chosen by mode."""
    from langchain_anthropic import ChatAnthropic
    opts = options_for(mode, settings)
    kw: dict[str, Any] = {"model": model_for(mode, settings), "max_tokens": max_tokens, "api_key": api_key, "max_retries": 1,
                          "timeout": settings.agent_first_token_timeout_s * 3, "streaming": True}
    if opts["thinking"] in ("disabled", "adaptive", "between_tools"):
        kw["thinking"] = {"type": opts["thinking"]}
    if opts["effort"]:
        kw["output_config"] = {"effort": opts["effort"]}
    return ChatAnthropic(**kw)


# ---------------------------------------------------------------- the agent
def _tracked(fn):
    """Register the task a graph node runs in, so `LangGraphAgent.stream` can cancel it when the consumer goes away.

    Closing LangGraph's `astream` does not reliably cancel a node that is blocked on the model or a tool: the node would keep
    running (and keep generating tokens) after the visitor pressed Stop or interrupted the voice agent, with its output discarded."""
    @functools.wraps(fn)
    async def wrapper(self, state, config):
        live, task = config["configurable"].get("live"), asyncio.current_task()
        if live is not None and task is not None:
            live.add(task)
        try:
            return await fn(self, state, config)
        finally:
            if live is not None:
                live.discard(task)
    return wrapper


class LangGraphAgent:
    """Drop-in replacement for `AgentRuntime`: same `stream` / `respond` / `is_busy` / `registry_factory` surface, so the HTTP API,
    the SSE endpoint and the voice `AgentVoiceLLM` use it unchanged."""

    def __init__(self, chat_factory: ChatFactory, registry: ToolRegistry | None, settings: Settings, *, max_iterations: int | None = None,
                 registry_factory: Callable[[bool], ToolRegistry] | None = None, retriever: Retriever | None = None, hub: Any = None) -> None:
        self.chat_factory, self.registry, self.s = chat_factory, registry, settings
        self.registry_factory, self.retriever, self.hub = registry_factory, retriever, hub
        self.max_iterations = settings.agent_max_iterations if max_iterations is None else max_iterations
        self._slots = {m: asyncio.Semaphore(getattr(settings, f"agent_max_concurrent_{m.value}")) for m in ModelMode}
        self.graph = self._build()

    # ---- public surface (same as AgentRuntime) ----
    def is_busy(self, mode: ModelMode) -> bool:
        return self._slots[mode].locked()

    def system(self, channel: str = "text", base: str | None = None) -> str:
        return build_system(self.s, channel, base)

    def _registry(self, public_only: bool) -> ToolRegistry:
        if public_only or self.registry_factory is None:
            if self.registry is None:
                raise RuntimeError("no registry")
            return self.registry
        return self.registry_factory(False)

    # ---- graph ----
    def _build(self):
        g = StateGraph(AgentState)
        g.add_node("init", self._init)
        g.add_node("retrieve", self._retrieve)
        g.add_node("call_model", self._call_model)
        g.add_node("tools", self._tools)
        g.add_node("finalize", self._finalize)
        g.add_node("handle_error", self._handle_error)
        g.add_edge(START, "init")
        g.add_edge("init", "retrieve")
        g.add_edge("retrieve", "call_model")
        g.add_conditional_edges("call_model", self._route, {"tools": "tools", "finalize": "finalize", "error": "handle_error"})
        g.add_edge("tools", "call_model")
        g.add_edge("finalize", END)
        g.add_edge("handle_error", END)
        return g.compile()

    @staticmethod
    def _emit(type_: str, **kw: Any) -> None:
        get_stream_writer()({"event": {"type": type_, **kw}})

    async def _init(self, state: AgentState, config) -> dict:
        mode = ModelMode(state["mode"])
        self._emit("agent.started", summary=f"{state['channel']} question received")
        self._emit("agent.mode_selected", summary=f"{mode.value} mode, model {model_for(mode, self.s)}")
        return {"effective_mode": mode.value, "model": model_for(mode, self.s), "iterations": 0, "sources": [], "tool_calls": [], "seen_calls": [],
                "input_tokens": 0, "output_tokens": 0, "status": "running", "error": None, "text": "", "truncated": False, "context": ""}

    async def _prefetch_introduction(self, state: AgentState, cfg) -> dict:
        """Run get_introduction through the same guardrails as a model-requested tool call and hand the result to the model as context."""
        registry: ToolRegistry = cfg["registry"]
        name = "get_introduction"
        if name not in registry.specs_by_name():
            return {}
        self._emit("tool.started", tool=name, summary="looking this up")
        t0 = time.monotonic()
        try:
            registry.validate(name, {})
            async with asyncio.timeout(self.s.agent_tool_timeout_s):
                out = await langchain_tools(registry)[name].ainvoke({})
        except Exception as e:  # noqa: BLE001  the model can still call the tool itself
            log.warning("agent_intro_prefetch_failed", extra={"error": type(e).__name__})
            self._emit("tool.failed", tool=name, status="error", summary="lookup error")
            return {}
        ms = (time.monotonic() - t0) * 1000
        self._emit("tool.completed", tool=name, duration_ms=ms, status="ok", summary="lookup finished")
        body = json.dumps(out, default=str)[:MAX_TOOL_RESULT_CHARS]
        key = hashlib.sha1(json.dumps([name, {}], sort_keys=True, default=str).encode()).hexdigest()  # same key the tool node uses: a repeat call is refused
        return {"seen_calls": [key],
                "context": "INTRODUCTION DATA (the owner's approved records; write the answer from this and nothing else; do not call tools for the introduction):\n" + body,
                "tool_calls": [{"name": name, "ok": True, "status": "ok", "ms": round(ms)}],
                "sources": [s for s in out.get("sources", []) if s.get("ref")]}

    @_tracked
    async def _retrieve(self, state: AgentState, config) -> dict:
        """Optional deterministic pre-retrieval (AGENT_PRERETRIEVE). Off by default: the model asks for what it needs through tools.
        When on, the existing router + hybrid search run once (milliseconds, no model call) and a capped, sanitised block is added."""
        cfg = config["configurable"]
        intro = await self._prefetch_introduction(state, cfg) if is_introduction(state["question"]) else {}
        if self.retriever is None or self.s.agent_preretrieve == "off" or (self.s.agent_preretrieve == "voice" and state["channel"] != "voice"):
            return intro
        self._emit("knowledge.search_started", summary="preparing context")
        t0 = time.monotonic()
        try:
            async with asyncio.timeout(self.s.agent_tool_timeout_s):
                kc = await self.retriever(state["question"], cfg["public_only"])
        except Exception as e:  # noqa: BLE001  retrieval is an optimisation here: the model can still use its tools
            log.warning("agent_preretrieve_failed", extra={"error": type(e).__name__})
            self._emit("tool.failed", tool="search_knowledge", status="error", summary="context lookup failed")
            return {}
        self._emit("knowledge.search_completed", duration_ms=(time.monotonic() - t0) * 1000, status="ok", summary="context ready")
        srcs = [x.as_dict() if hasattr(x, "as_dict") else x for x in getattr(kc, "sources", [])]
        ctx_text = "" if kc is None or kc.empty else kc.render(self.s.knowledge_owner_name)
        return {"context": "\n\n".join(x for x in (intro.get("context", ""), ctx_text) if x),
                "tool_calls": intro.get("tool_calls", []), "seen_calls": intro.get("seen_calls", []),
                "sources": intro.get("sources", []) + [{"ref": x["ref"], "title": x.get("title"), "type": x.get("kind", "database"), "verification": x.get("verification", "unverified"),
                                                         "section": x.get("section")} for x in srcs]}

    @_tracked
    async def _call_model(self, state: AgentState, config) -> dict:
        cfg, writer = config["configurable"], get_stream_writer()
        registry: ToolRegistry = cfg["registry"]
        eff = ModelMode(state["effective_mode"])
        i = state["iterations"]
        calls_made = len(state["tool_calls"])
        last = i >= self.max_iterations or calls_made >= self.s.agent_max_tool_calls  # the final request carries no tools
        system = SystemMessage(build_system(self.s, state["channel"], cfg["base_system"], state.get("context", "")))
        t0 = cfg["t0"]
        fallback, model_name, messages = state.get("fallback"), state["model"], list(state["messages"])
        while True:  # one model call; at most one explicit fallback
            llm = self.chat_factory(eff, cfg["max_tokens"])
            if not last:
                llm = llm.bind_tools(list(langchain_tools(registry).values()))
            streamed, first, agg = False, state.get("first_token_ms"), None
            hold = state["channel"] == "text" and not last  # a tool-capable text turn may start with a short narration ("I'll check...") before its tool call
            held, released = "", False
            prev_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
            prev_text = text_of(prev_ai).strip() if prev_ai is not None else ""
            # earlier tool-calling turn's text must not run into this turn's answer; on the text channel short narration was dropped, so nothing precedes it
            lead = "\n\n" if prev_text and not (state["channel"] == "text" and len(prev_text) <= NARRATION_HOLD_CHARS) else ""
            try:
                async with asyncio.timeout(self.s.agent_first_token_timeout_s) as deadline:
                    async for chunk in llm.astream([system, *messages]):
                        agg = chunk if agg is None else agg + chunk
                        delta = text_of(chunk)
                        if hold and not released and getattr(chunk, "tool_call_chunks", None):
                            held, released = "", True  # a tool call follows: what was held was narration, drop it
                        if delta and hold and not released:
                            held += delta
                            if len(held) > NARRATION_HOLD_CHARS:  # too long to be narration: it is the answer
                                delta, held, released = held, "", True
                            else:
                                delta = ""
                        if delta:
                            if first is None:
                                first = (time.monotonic() - t0) * 1000
                                self._emit("agent.response_started", summary="first words generated")
                            streamed = True
                            writer({"delta": lead + delta})
                            lead = ""
                        if (delta or getattr(chunk, "tool_call_chunks", None)) and deadline.when() is not None:
                            deadline.reschedule(None)
                if held:  # the turn ended without a tool call: the held text is the answer
                    if first is None:
                        first = (time.monotonic() - t0) * 1000
                        self._emit("agent.response_started", summary="first words generated")
                    streamed = True
                    writer({"delta": lead + held})
                break
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001  provider errors are reduced to a safe kind below
                if held:  # text already received is shown, never silently discarded: the visitor must not get a second, different answer after a fallback
                    if first is None:
                        first = (time.monotonic() - t0) * 1000
                        self._emit("agent.response_started", summary="first words generated")
                    streamed = True
                    writer({"delta": lead + held})
                    held = ""
                kind = provider_kind(e)
                log.warning("agent_model_error", extra={"model": model_name, "error": type(e).__name__, "kind": kind})
                if eff is not ModelMode.QUICK and self.s.agent_fallback_enabled and not streamed:
                    fallback = {"from_mode": eff.value, "to_mode": "quick", "from_model": model_name, "reason": kind}
                    eff = ModelMode.QUICK
                    model_name = model_for(eff, self.s)
                    messages = _without_thinking(messages)
                    self._emit("agent.fallback", status="error", summary=f"{fallback['from_mode']} unavailable ({kind}); answering with quick")
                    continue
                return {"error": kind, "status": "error"}
        if agg is None:
            return {"error": "empty", "status": "error"}
        ai = AIMessage(content=agg.content, tool_calls=agg.tool_calls, id=agg.id, response_metadata=agg.response_metadata)
        usage = agg.usage_metadata or {}
        return {"messages": [ai], "iterations": i + 1, "effective_mode": eff.value, "model": model_name, "fallback": fallback, "first_token_ms": first,
                "input_tokens": state["input_tokens"] + usage.get("input_tokens", 0), "output_tokens": state["output_tokens"] + usage.get("output_tokens", 0),
                "truncated": agg.response_metadata.get("stop_reason") == "max_tokens"}

    def _route(self, state: AgentState) -> str:
        if state.get("status") == "error":
            return "error"
        last = state["messages"][-1]
        i, calls_made = state["iterations"], len(state["tool_calls"])
        out_of_budget = i > self.max_iterations or calls_made >= self.s.agent_max_tool_calls
        return "tools" if getattr(last, "tool_calls", None) and not out_of_budget else "finalize"

    @_tracked
    async def _tools(self, state: AgentState, config) -> dict:
        """Application-controlled tool execution: validate -> refuse repeats / over-budget -> run with a timeout -> ToolMessage."""
        registry: ToolRegistry = config["configurable"]["registry"]
        tools = langchain_tools(registry)
        seen = list(state["seen_calls"])
        calls, sources, out_msgs = list(state["tool_calls"]), list(state["sources"]), []
        for c in state["messages"][-1].tool_calls:
            name, args = c["name"], c.get("args") or {}
            search = name in SEARCH_TOOLS
            self._emit("knowledge.search_started" if search else "tool.started", tool=name, summary="looking this up")
            t0, status, body = time.monotonic(), "ok", ""
            key = hashlib.sha1(json.dumps([name, args], sort_keys=True, default=str).encode()).hexdigest()
            try:
                if len(calls) >= self.s.agent_max_tool_calls:
                    raise ToolInputError("tool call limit reached for this answer")
                if key in seen:  # the same call twice is a loop: refuse it instead of repeating the work
                    raise ToolInputError("this exact call was already made; use its earlier result")
                seen.append(key)
                registry.validate(name, args)  # unknown names, unexpected / missing / out-of-range arguments are rejected here
                async with asyncio.timeout(self.s.agent_tool_timeout_s):
                    out = await tools[name].ainvoke(args)
                sources += [s for s in out.get("sources", []) if s.get("ref")]
                body = json.dumps(out, default=str)[:MAX_TOOL_RESULT_CHARS]
            except ToolInputError as e:
                status, body = "rejected", f"error: {e}"
            except TimeoutError:
                status, body = "timeout", "error: the lookup timed out"
            except (ValueError, ConnectionError):
                status, body = "error", "error: the lookup failed"
            except Exception:  # noqa: BLE001  a bug in a tool must not kill the answer; its details are not shown to anyone
                log.exception("agent_tool_crashed", extra={"tool": name})
                status, body = "error", "error: the lookup failed"
            ms = (time.monotonic() - t0) * 1000
            calls.append({"name": name, "ok": status == "ok", "status": status, "ms": round(ms)})
            if status == "ok":
                self._emit("knowledge.search_completed" if search else "tool.completed", tool=name, duration_ms=ms, status="ok", summary="lookup finished")
            else:
                self._emit("tool.failed", tool=name, duration_ms=ms, status=status, summary=f"lookup {status}")
            log.info("agent_tool", extra={"tool": name, "status": status, "ms": round(ms)})  # name only: arguments may carry visitor text
            out_msgs.append(ToolMessage(content=body, tool_call_id=c["id"], name=name, status="success" if status == "ok" else "error"))
        return {"messages": out_msgs, "tool_calls": calls, "seen_calls": seen, "sources": sources}

    async def _finalize(self, state: AgentState, config) -> dict:
        last = state["messages"][-1]
        text = text_of(last).strip()
        if not text:  # e.g. every token spent on thinking: an empty answer is a failure, never a silent "ok"
            log.error("agent_empty_answer", extra={"model": state["model"], "stop_reason": last.response_metadata.get("stop_reason")})
            return {"error": "empty_answer", "status": "error"}
        return {"text": text, "status": "done", "truncated": state.get("truncated", False) or bool(getattr(last, "tool_calls", None))}

    async def _handle_error(self, state: AgentState, config) -> dict:
        self._emit("agent.failed", status="error", summary=f"model unavailable ({state.get('error')})")
        return {}

    # ---- the streaming core: same contract as AgentRuntime.stream ----
    async def _pumped(self, init: dict, config: dict, live: set) -> AsyncIterator[tuple]:
        """Run the graph in a task of our own and hand its (kind, payload) items over a small bounded queue.

        Why: when a consumer is cancelled while it iterates `graph.astream` directly, LangGraph's own cleanup waits for the node that
        is blocked on the model (or a tool) to finish before control comes back. A Stop or a voice barge-in would then leave the model
        generating (and billing) until it ended by itself. Here the consumer's cancellation reaches us at once, and the running node
        tasks (registered by `_tracked`) are cancelled FIRST, so the graph's cleanup has nothing left to wait for."""
        q: asyncio.Queue = asyncio.Queue(maxsize=64)  # a slow consumer slows the model down instead of piling up output

        async def pump() -> None:
            try:
                async for item in self.graph.astream(init, config, stream_mode=["custom", "values"]):
                    await q.put(("item", item))
                await q.put(("end", None))
            except asyncio.CancelledError:
                raise
            except BaseException as e:  # noqa: BLE001  re-raised in the consumer
                await q.put(("err", e))

        task = asyncio.create_task(pump(), name="agent-graph")
        try:
            while True:
                kind, val = await q.get()
                if kind == "item":
                    yield val
                elif kind == "err":
                    raise val
                else:
                    return
        finally:
            me = asyncio.current_task()
            running = [t for t in live if t is not me and not t.done()]
            if running or not task.done():
                log.info("agent_graph_stopped", extra={"nodes_cancelled": len(running)})
            for t in running:  # the model stream / tool call stops now, not when it would have finished on its own
                t.cancel()
            task.cancel()
            await asyncio.gather(task, *running, return_exceptions=True)

    async def stream(self, messages: list[dict], res: AgentResult, *, mode: ModelMode, channel: str = "text", base_system: str | None = None,
                     ctx: RunContext | None = None, public_only: bool = True, max_tokens: int | None = None) -> AsyncIterator[str]:
        ctx = ctx or RunContext()
        registry = self._registry(public_only)
        slot = self._slots[mode]
        if slot.locked():  # fail fast rather than queue: a full mode is a cost guard, not a queue
            raise AgentBusy(mode.value)
        t0 = time.monotonic()
        res.model, res.mode, res.effective_mode = model_for(mode, self.s), mode.value, mode.value
        tokens = max_tokens or (self.s.agent_voice_max_tokens if channel == "voice" else self.s.agent_max_tokens)
        msgs = to_messages(messages)
        question = next((text_of(m) for m in reversed(msgs) if isinstance(m, HumanMessage)), "")
        init: AgentState = {"question": question, "mode": mode.value, "channel": channel, "session_id": ctx.session_id, "turn_id": ctx.turn_id,
                            "generation_id": ctx.generation_id, "messages": msgs, "fallback": None, "first_token_ms": None}
        live: set = set()  # tasks of the graph nodes currently running (see _tracked)
        config = {"configurable": {"registry": registry, "public_only": public_only, "base_system": base_system, "max_tokens": tokens, "t0": t0, "live": live},
                  "recursion_limit": 4 * (self.max_iterations + 3) + 10}
        final: dict = dict(init)
        async with slot:
            agen = self._pumped(init, config, live)
            try:
                async for kind, payload in agen:
                    if kind == "custom":
                        if "delta" in payload:
                            if res.first_token_ms is None:
                                res.first_token_ms = (time.monotonic() - t0) * 1000
                            yield payload["delta"]
                        elif "event" in payload:
                            ev = dict(payload["event"])
                            ctx.event(ev.pop("type"), **ev)
                    else:
                        final = payload
                self._fill(res, final, t0)
                if final.get("status") != "done":
                    res.outcome = "error"
                    raise AgentUnavailable(final.get("error") or "empty")
                ctx.event("agent.completed", status="ok", duration_ms=res.total_ms, summary=f"{len(res.tool_calls)} tool call(s), {res.iterations} model call(s)")
            except (asyncio.CancelledError, GeneratorExit):
                self._fill(res, final, t0)
                res.outcome, res.total_ms = "cancelled", (time.monotonic() - t0) * 1000
                ctx.event("agent.cancelled", status="cancelled", duration_ms=res.total_ms, summary="cancelled before completion")
                raise
            finally:
                await agen.aclose()  # runs _pumped's cleanup: cancels the running node and the graph task
                self._record(res)

    def _fill(self, res: AgentResult, st: dict, t0: float) -> None:
        res.model = st.get("model") or res.model
        res.effective_mode = st.get("effective_mode") or res.effective_mode
        res.iterations = st.get("iterations", 0)
        res.tool_calls = list(st.get("tool_calls", []))
        res.sources = list(st.get("sources", []))
        res.input_tokens, res.output_tokens = st.get("input_tokens", 0), st.get("output_tokens", 0)
        res.fallback = st.get("fallback")
        res.text, res.truncated = st.get("text", ""), bool(st.get("truncated"))
        res.first_token_ms = st.get("first_token_ms") or res.first_token_ms
        res.total_ms = (time.monotonic() - t0) * 1000
        res.outcome = "fallback" if res.fallback else "ok"

    def _record(self, res: AgentResult) -> None:
        h = self.hub
        if h is None or not hasattr(h, "agent_runs"):
            return
        h.agent_runs.inc(mode=res.mode, outcome=res.outcome)
        for t in res.tool_calls:
            h.agent_tools.inc(tool=t["name"], outcome=t["status"])
        h.agent_tokens.inc(res.input_tokens, mode=res.effective_mode or res.mode, direction="input")
        h.agent_tokens.inc(res.output_tokens, mode=res.effective_mode or res.mode, direction="output")
        if res.first_token_ms is not None:
            h.agent_first_token.observe(res.first_token_ms / 1000, mode=res.mode)
        if res.total_ms is not None and res.outcome != "cancelled":
            h.agent_total.observe(res.total_ms / 1000, mode=res.mode)

    async def respond(self, question: str, *, mode: ModelMode = ModelMode.QUICK, channel: str = "text", history: list[dict] | None = None,
                      ctx: RunContext | None = None, public_only: bool = True) -> AgentResult:
        res = AgentResult("", model_for(mode, self.s), mode.value)
        parts: list[str] = []
        async for d in self.stream([*(history or []), {"role": "user", "content": question}], res, mode=mode, channel=channel, ctx=ctx, public_only=public_only):
            parts.append(d)
        res.text = res.text or "".join(parts).strip()
        return res
