"""HTTP API for the Personal Knowledge Engine. Anonymous callers only ever see public, non-outdated records.
Private records need the admin token (Authorization: Bearer ...); ingesting needs it too."""
import asyncio
import base64
import binascii
import json
import secrets
import uuid

from fastapi.responses import StreamingResponse
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field

from app.knowledge.ingest import IngestError, ingest_document
from app.agent.runtime import AgentBusy, AgentResult, AgentUnavailable, ModelMode, RunContext, parse_mode, public_sources
from app.knowledge.ratelimit import RateLimiter, client_ip
from app.knowledge.service import KnowledgeService
from app.utils.logging import get_logger

log = get_logger("knowledge.api")


class SearchBody(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    kinds: list[str] | None = None
    project: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    include_private: bool = False


MODES = ("quick", "balanced", "deep")


class Turn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1, max_length=1500)


def conversation(body: "AskBody") -> list[dict]:
    """The earlier turns plus the new question, cleaned so the list starts with a user turn and alternates (the model API requires it)."""
    turns: list[dict] = []
    for t in body.history:
        if not turns and t.role != "user":
            continue
        if turns and turns[-1]["role"] == t.role:
            turns[-1]["content"] += "\n" + t.content
        else:
            turns.append({"role": t.role, "content": t.content})
    if turns and turns[-1]["role"] == "user":
        turns.pop()  # the new question is the user turn
    return turns + [{"role": "user", "content": body.question}]


class AskBody(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    mode: str = Field(default="text", pattern="^(text|voice|quick|balanced|deep)$")  # text|voice = answer style; a thinking mode here is accepted too
    thinking_mode: str | None = Field(default=None, pattern="^(quick|balanced|deep)$")  # default: AGENT_DEFAULT_MODE (balanced)
    include_private: bool = False
    history: list["Turn"] = Field(default_factory=list, max_length=12)  # earlier turns of THIS conversation (text and voice share one context)


class IngestBody(BaseModel):
    filename: str = Field(min_length=1, max_length=200)          # the extension picks the extractor: .md .txt .pdf
    source_uri: str = Field(min_length=1, max_length=500)        # stable id: re-ingesting the same uri replaces the document
    content: str | None = Field(default=None, max_length=2_000_000)         # text / markdown
    content_base64: str | None = Field(default=None, max_length=20_000_000)  # PDFs
    title: str | None = None
    kind: str | None = None
    visibility: str | None = None                                # default: private
    verification: str | None = None
    project_slug: str | None = None


def make_router(settings, get_service, get_agent, budget=None) -> APIRouter:
    token = settings.knowledge_admin_token.get_secret_value()
    limiter = RateLimiter()

    async def throttle(request: Request, authorization: str | None = Header(default=None)):
        """Anonymous callers are rate limited per client; /ask (an LLM call) and /search have lower limits. The admin is exempt."""
        if is_admin(authorization):
            return
        path = request.url.path.rsplit("/", 1)[-1]
        bucket, limit = (("ask", settings.rate_limit_ask_per_minute) if path == "ask" else
                         ("search", settings.rate_limit_per_minute // 2) if path == "search" else ("read", settings.rate_limit_per_minute))
        wait = limiter.check(client_ip(request, settings.trust_proxy_headers), bucket, max(1, limit))
        if wait:
            raise HTTPException(429, "too many requests", headers={"Retry-After": str(int(wait) + 1)})

    router = APIRouter(prefix="/api/knowledge", tags=["knowledge"], dependencies=[Depends(throttle)])

    def service() -> KnowledgeService:
        svc = get_service()
        if svc is None:
            raise HTTPException(503, "knowledge engine is not configured (set DATABASE_URL)")
        return svc

    def is_admin(authorization: str | None) -> bool:
        return bool(token) and authorization is not None and secrets.compare_digest(authorization, f"Bearer {token}")

    def public_only(include_private: bool, authorization: str | None) -> bool:
        if include_private:
            if not is_admin(authorization):
                raise HTTPException(403, "include_private requires the admin token")
            return False
        return True

    async def guarded(coro):
        try:
            return await coro
        except ConnectionError:
            raise HTTPException(503, "knowledge database unavailable")

    @router.get("/profile")
    async def profile(svc=Depends(service), include_private: bool = False, authorization: str | None = Header(default=None)):
        row = await guarded(svc.repo.profile(public_only(include_private, authorization)))
        if row is None:
            raise HTTPException(404, "no public profile")
        return row

    @router.get("/projects")
    async def projects(svc=Depends(service), tech: str | None = None, q: str | None = None, include_private: bool = False,
                       authorization: str | None = Header(default=None)):
        po = public_only(include_private, authorization)
        rows = await guarded(svc.repo.projects(po, tech=tech, text=q))
        return {"count": len(rows), "projects": rows}

    @router.get("/projects/{slug}")
    async def project(slug: str, svc=Depends(service), include_private: bool = False, authorization: str | None = Header(default=None)):
        po = public_only(include_private, authorization)
        row = await guarded(svc.repo.project(slug, po))
        if row is None:
            raise HTTPException(404, "project not found")
        row["documents"] = [{"title": c["title"], "section": c["heading"], "source_uri": c["source_uri"]}
                            for c in await guarded(svc.repo.project_chunks(slug, 20, po))]
        return row

    @router.get("/experience")
    async def experience(svc=Depends(service), include_private: bool = False, authorization: str | None = Header(default=None)):
        po = public_only(include_private, authorization)
        rows = await guarded(svc.repo.experience(po))
        months = await guarded(svc.repo.experience_months(po))
        return {"timeline": rows, "total_months": months, "total_years": round(months / 12, 1)}

    @router.get("/skills")
    async def skills(svc=Depends(service), category: str | None = None, include_private: bool = False,
                     authorization: str | None = Header(default=None)):
        return {"skills": await guarded(svc.repo.skills(public_only(include_private, authorization), category))}

    @router.get("/education")
    async def education(svc=Depends(service), include_private: bool = False, authorization: str | None = Header(default=None)):
        po = public_only(include_private, authorization)
        return {"education": await guarded(svc.repo.education(po)), "certifications": await guarded(svc.repo.certifications(po))}

    @router.post("/search")
    async def search(body: SearchBody, svc=Depends(service), authorization: str | None = Header(default=None)):
        po = public_only(body.include_private, authorization)
        rows = await guarded(svc.search(body.query, top_k=body.top_k, kinds=body.kinds, project_slug=body.project, public_only=po))
        return {"query": body.query, "results": [
            {"content": r["content"], "score": round(r["rrf"], 4),
             "source": {"title": r["title"], "kind": r["kind"], "ref": r["source_uri"], "section": r["heading"],
                        "verification": r["verification_status"], "project": r["project_slug"]}} for r in rows]}

    def resolve_ask(body: AskBody, authorization: str | None, request: Request):
        """Validate everything BEFORE any model call. The caller chooses a mode, never a model name."""
        agent = get_agent()
        if agent is None:
            raise HTTPException(503, "the assistant is not configured (set ANTHROPIC_API_KEY and DATABASE_URL)")
        po = public_only(body.include_private, authorization)
        raw = body.thinking_mode or (body.mode if body.mode in MODES else None)
        try:
            mode = parse_mode(raw, ModelMode(settings.agent_default_mode))
        except ValueError as e:
            raise HTTPException(422, str(e))
        channel = "voice" if body.mode == "voice" else "text"
        if agent.is_busy(mode):
            raise HTTPException(429, f"the {mode.value} mode is busy, try again shortly", headers={"Retry-After": "5"})
        if budget is not None and not is_admin(authorization):  # per-client daily quota + global daily budget (server-side; the UI only displays it)
            d = budget.charge(client_ip(request, settings.trust_proxy_headers), mode.value)
            if not d.allowed:
                raise HTTPException(429, d.message, headers={"Retry-After": str(d.retry_after_s), "X-Limit-Reason": d.reason})
        return agent, mode, channel, po

    def payload(res: AgentResult) -> dict:
        srcs = public_sources(res.sources)
        return {"answer": res.text, "mode": "agent", "thinking_mode": res.mode, "model": res.model,
                "intents": [t["name"] for t in res.tool_calls], "sources": srcs,
                "retrieval_ms": float(sum(t["ms"] for t in res.tool_calls)), "grounded": bool(srcs), "execution": res.execution()}

    @router.post("/ask")
    async def ask(body: AskBody, request: Request, authorization: str | None = Header(default=None)):
        """Answer with the agent runtime: the model looks things up through the read-only knowledge tools, then answers.
        Request: {question, thinking_mode?: quick|balanced|deep (default balanced), mode?: text|voice, include_private?}.
        Response keeps answer/mode/intents/sources/retrieval_ms/grounded and adds thinking_mode, model, execution."""
        agent, mode, channel, po = resolve_ask(body, authorization, request)
        ctx = RunContext(session_id="http-" + uuid.uuid4().hex[:8])
        try:
            res = await agent.respond(body.question, mode=mode, channel=channel, history=conversation(body)[:-1], ctx=ctx, public_only=po)
        except AgentBusy:
            raise HTTPException(429, "busy, try again shortly", headers={"Retry-After": "5"})
        except AgentUnavailable:
            raise HTTPException(502, "the assistant is temporarily unavailable")  # the provider's details stay in the server log
        return payload(res)

    @router.post("/ask/stream")
    async def ask_stream(body: AskBody, request: Request, authorization: str | None = Header(default=None)):
        """Server-sent events. `event: agent` (sanitized activity), `event: delta` ({text, seq}), then `event: done` (the /ask payload
        plus request_id and the number of deltas) or `event: error` ({message}). Closing the connection cancels the run."""
        agent, mode, channel, po = resolve_ask(body, authorization, request)
        q: asyncio.Queue = asyncio.Queue()  # the answer is bounded by max_tokens, so deltas cannot grow it without limit
        AGENT_EVENTS_MAX = 256

        def offer_activity(ev) -> None:  # activity is informational: when the client is far behind it is skipped, text never is
            if q.qsize() < AGENT_EVENTS_MAX:
                q.put_nowait(("agent", ev.as_dict()))

        ctx = RunContext(session_id="http-" + uuid.uuid4().hex[:8], emit=offer_activity)

        async def run() -> None:
            res = AgentResult("", "", mode.value)
            seq = 0
            try:
                async for d in agent.stream(conversation(body), res, mode=mode, channel=channel, ctx=ctx, public_only=po):
                    seq += 1
                    q.put_nowait(("delta", {"text": d, "seq": seq}))
                q.put_nowait(("done", {**payload(res), "request_id": ctx.session_id, "deltas": seq}))
            except (AgentBusy, AgentUnavailable):
                q.put_nowait(("error", {"message": "the assistant is temporarily unavailable"}))
            finally:
                q.put_nowait(None)

        async def events():
            task = asyncio.create_task(run(), name="ask-stream")
            try:
                while (item := await q.get()) is not None:
                    yield f"event: {item[0]}\ndata: {json.dumps(item[1], default=str)}\n\n"
            finally:  # client gone or finished: nothing may keep running
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @router.post("/ingest")
    async def ingest(body: IngestBody, svc=Depends(service), authorization: str | None = Header(default=None)):
        if not is_admin(authorization):
            raise HTTPException(403 if token else 403, "ingestion requires the admin token (KNOWLEDGE_ADMIN_TOKEN)")
        if (body.content is None) == (body.content_base64 is None):
            raise HTTPException(422, "send exactly one of content or content_base64")
        try:
            data = body.content.encode() if body.content is not None else base64.b64decode(body.content_base64, validate=True)
        except binascii.Error:
            raise HTTPException(422, "content_base64 is not valid base64")
        try:
            res = await guarded(ingest_document(svc.repo, svc.embedder, data=data, filename=body.filename, source_uri=body.source_uri,
                                                title=body.title, kind=body.kind, visibility=body.visibility,
                                                verification=body.verification, project_slug=body.project_slug))
        except IngestError as e:
            raise HTTPException(422, str(e))
        except Exception as e:  # noqa: BLE001  a corrupt PDF etc. must not be a 500 with a stack trace
            log.warning("knowledge_ingest_failed", extra={"error": type(e).__name__})
            raise HTTPException(422, f"could not process the document ({type(e).__name__})")
        svc.invalidate()
        return res

    return router
