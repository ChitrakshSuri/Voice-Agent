"""FastAPI entry point. Run with: uvicorn app.main:app --reload"""
import asyncio
from contextlib import asynccontextmanager
from typing import Callable

from fastapi import FastAPI, HTTPException, Query, WebSocket
from fastapi.responses import PlainTextResponse

from app.config import Settings, get_settings
from app.observability import MetricsHub, set_hub
from app.observability.metrics import STATUSES
from app.knowledge.api import make_router as make_knowledge_router
from app.knowledge.ratelimit import client_ip
from app.knowledge.runtime import build_knowledge
from app.budget import ConcurrencyCap, UsageBudget
from app.protocol import Error as WsError
from app.pipeline.vad_model import SileroModel
from app.providers.llm_base import LLMProvider
from app.providers.llm_claude import ClaudeConfig, ClaudeLLM
from app.providers.stt_base import STTProvider
from app.providers.stt_deepgram import DeepgramConfig, DeepgramSTT
from app.providers.tts_base import TTSProvider
from app.providers.tts_smallest import SmallestConfig, SmallestTTS
from app.session import Session
from app.utils.logging import get_logger, setup_logging

log = get_logger("main")

WS_ORIGIN_CODE = 4403  # the browser's page origin is not allowed
WS_LIMIT_CODE = 4429  # per-client session cap, daily quota or the global budget; the client must not auto-reconnect


def origin_allowed(origin: str | None, host: str | None, allowed: str) -> bool:
    """Browsers always send Origin on a WebSocket handshake; other clients (curl, tests, server-to-server) do not, and are not a browser-origin
    risk. A browser page may connect when its Origin's host is this server's own host (the page was served here) or is listed in ALLOWED_ORIGINS."""
    if not origin:
        return True
    from urllib.parse import urlsplit
    try:
        o = urlsplit(origin)
    except ValueError:
        return False
    if not o.hostname:
        return False
    own = (host or "").split(":")[0].lower()
    if own and o.hostname.lower() == own:
        return True
    ok = {a.strip().rstrip("/").lower() for a in allowed.split(",") if a.strip()}
    return f"{o.scheme}://{o.netloc}".lower() in ok


def create_app(
    settings: Settings | None = None,
    vad_model: SileroModel | None = None,
    stt_factory: Callable[[], STTProvider] | None = None,
    llm: LLMProvider | None = None,
    tts_factory: Callable[[], TTSProvider] | None = None,
    agent_runtime=None,  # a ready AgentRuntime (tests); otherwise built from chat_model / Claude
    chat_model=None,  # an agent ChatModel for the custom runtime (tests inject a scripted one); default: Claude, when a key and the knowledge DB exist
    chat_factory=None,  # (mode, max_tokens) -> LangChain chat model for the LangGraph agent (tests inject a scripted one)
) -> FastAPI:
    """`vad_model` / `stt_factory` can be injected (tests pass fakes); otherwise they're built
    from settings. A factory (not an instance) because every session needs its own connection."""
    settings = settings or get_settings()
    setup_logging(settings.log_level)

    if stt_factory is None and settings.stt_enabled:
        if settings.deepgram_api_key.get_secret_value():
            cfg = DeepgramConfig.from_settings(settings)
            stt_factory = lambda: DeepgramSTT(cfg)  # noqa: E731
        else:
            log.warning("stt_disabled", extra={"reason": "DEEPGRAM_API_KEY is not set"})

    llm_injected = llm is not None
    if llm is None and settings.llm_enabled:
        if settings.anthropic_api_key.get_secret_value():
            llm = ClaudeLLM(ClaudeConfig.from_settings(settings))  # one shared client (connection pool)
        else:
            log.warning("llm_disabled", extra={"reason": "ANTHROPIC_API_KEY is not set"})

    if tts_factory is None and settings.tts_enabled:
        if settings.smallest_api_key.get_secret_value():
            tts_cfg = SmallestConfig.from_settings(settings)
            tts_factory = lambda: SmallestTTS(tts_cfg)  # noqa: E731  (one connection per session)
        else:
            log.warning("tts_disabled", extra={"reason": "SMALLEST_API_KEY is not set"})

    knowledge = build_knowledge(settings)  # None unless DATABASE_URL is set: the agent then works exactly as before
    hub = MetricsHub(settings)
    budget, ws_cap = UsageBudget(settings), ConcurrencyCap()
    set_hub(hub)  # providers report connection problems through the process-wide hub

    agent = agent_runtime  # the shared agent: powers /api/knowledge/ask AND (voice_agent_mode) the voice assistant
    if agent is None and knowledge is not None:
        from app.agent.runtime import ToolRegistry
        from app.knowledge.tools import KnowledgeTools
        key = settings.anthropic_api_key.get_secret_value()
        svc = knowledge[0]
        registry_factory = lambda public_only: ToolRegistry(KnowledgeTools(svc, public_only=public_only))  # noqa: E731
        registry = ToolRegistry(KnowledgeTools(svc, public_only=True))
        use_langgraph = chat_model is None and settings.agent_impl == "langgraph"  # an injected old-protocol ChatModel means the custom runtime
        if use_langgraph and (chat_factory is not None or (key and settings.llm_enabled and not llm_injected)):
            from app.agent.graph import LangGraphAgent, make_claude
            factory = chat_factory or (lambda mode, max_tokens: make_claude(settings, mode, max_tokens, key))
            agent = LangGraphAgent(factory, registry, settings, hub=hub, registry_factory=registry_factory,
                                   retriever=lambda q, public_only: svc.retrieve(q, public_only=public_only))
        elif not use_langgraph:
            from app.agent.runtime import AgentRuntime, ClaudeChatModel
            chat = chat_model
            if chat is None and key and settings.llm_enabled and not llm_injected:
                import anthropic
                chat = ClaudeChatModel(anthropic.AsyncAnthropic(api_key=key, max_retries=0, timeout=anthropic.Timeout(60.0, connect=5.0)),
                                       first_token_timeout_s=settings.agent_first_token_timeout_s)
            if chat is not None:
                agent = AgentRuntime(chat, registry, settings, hub=hub, registry_factory=registry_factory)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load the shared model ONCE per process, before the first user connects.
        if app.state.vad_model is None and settings.vad_enabled:
            app.state.vad_model = SileroModel(settings.vad_model_path)  # fails fast if file missing
            log.info("vad_model_loaded", extra={"path": settings.vad_model_path})
        if llm is not None:
            from app.prompts import load_system_prompt
            load_system_prompt(settings.llm_system_prompt_path)  # fail fast if the file is missing
        await hub.ensure_started()  # opens the SQLite store (a failure only disables persistence)
        warm = None
        if knowledge is not None:
            async def _warm() -> None:  # connect + migrate now so the first visitor does not pay for it
                try:
                    await knowledge[1].pool()
                except ConnectionError:
                    pass  # lazily retried on use; the voice agent works without it
            warm = asyncio.create_task(_warm(), name="knowledge-warmup")
        yield
        if warm is not None:
            warm.cancel()
            await asyncio.gather(warm, return_exceptions=True)
        await hub.close()  # flushes queued turn records
        if knowledge is not None:
            await knowledge[1].close()

    app = FastAPI(title="Voice Agent", lifespan=lifespan)
    app.state.vad_model = vad_model
    app.state.metrics = hub
    app.state.knowledge = knowledge[0] if knowledge else None
    app.state.agent = agent
    app.state.budget = budget
    app.include_router(make_knowledge_router(settings, lambda: app.state.knowledge, lambda: app.state.agent, budget=budget))

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    async def _refuse(ws: WebSocket, code: int, error_code: str, message: str, reason: str) -> None:
        """Accept, say why, close with a code the browser will not retry on. (Closing before accept would only show up as an HTTP 403.)"""
        hub.ws_disconnects.inc(reason=reason)
        await ws.accept()
        try:
            await ws.send_text(WsError(code=error_code, message=message).model_dump_json())
            await ws.close(code=code, reason=error_code)
        except Exception:  # noqa: BLE001  the peer already left
            pass

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        ip = client_ip(ws, settings.trust_proxy_headers)
        if not origin_allowed(ws.headers.get("origin"), ws.headers.get("host"), settings.allowed_origins):
            log.warning("ws_origin_refused", extra={"origin": (ws.headers.get("origin") or "")[:100]})
            return await _refuse(ws, WS_ORIGIN_CODE, "origin_not_allowed", "This page is not allowed to use the voice assistant.", "origin")
        if not ws_cap.acquire(ip, settings.ws_max_sessions_per_ip):
            return await _refuse(ws, WS_LIMIT_CODE, "too_many_sessions", "You already have a call open. Close it before starting another.", "session_cap")
        try:
            decision = budget.charge(ip, "voice")
            if not decision.allowed:
                return await _refuse(ws, WS_LIMIT_CODE, decision.reason, decision.message, "quota")
            await ws.accept()
            gate = lambda mode: budget.charge(ip, mode)  # noqa: E731  every agent answer counts against the client's quota and the global budget
            session = Session(ws, settings, vad_model=app.state.vad_model, stt_factory=stt_factory, llm=llm, tts_factory=tts_factory, hub=hub,
                              knowledge=app.state.knowledge, agent_runtime=app.state.agent if settings.agent_voice_enabled else None,
                              turn_gate=gate if settings.budget_enabled else None,
                              max_session_s=settings.visitor_max_session_s or settings.max_session_s)
            await session.start()
            try:
                await session.run()
            finally:
                await session.close()
        finally:
            ws_cap.release(ip)

    def _status(status: str | None) -> str | None:
        if status in (None, "", "all"):
            return None
        if status not in STATUSES:
            raise HTTPException(status_code=422, detail=f"status must be one of {STATUSES} or 'all'")
        return status

    if settings.metrics_enabled:
        @app.get("/metrics", response_class=PlainTextResponse)
        async def metrics() -> PlainTextResponse:
            """Prometheus text format. Labels are bounded (stage/status/provider/queue/...): never an id."""
            return PlainTextResponse(hub.render(), media_type="text/plain; version=0.0.4; charset=utf-8")

    if settings.debug_endpoints_enabled:
        @app.get("/api/debug/summary")
        async def debug_summary(status: str | None = Query(default=None)) -> dict:
            return hub.summary(_status(status))

        @app.get("/api/debug/turns")
        async def debug_turns(status: str | None = Query(default=None), limit: int = Query(default=20, ge=1, le=200)) -> dict:
            return {"turns": hub.turns(_status(status), limit)}

    @app.get("/")
    async def root() -> dict:
        # The backend serves no web page: the browser client lives in the `web` container (port 3000).
        return {"service": "voice-agent-backend", "health": "/health", "websocket": "/ws"}

    return app


app = create_app()
