"""HTTP API for the Personal Knowledge Engine. Anonymous callers only ever see public, non-outdated records.
Private records need the admin token (Authorization: Bearer ...); ingesting needs it too."""
import base64
import binascii
import secrets

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field

from app.knowledge.ingest import IngestError, ingest_document
from app.knowledge.prompt import build_system
from app.knowledge.ratelimit import RateLimiter, client_ip
from app.knowledge.service import KnowledgeService
from app.providers.llm_base import LLMStats
from app.utils.logging import get_logger

log = get_logger("knowledge.api")


class SearchBody(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    kinds: list[str] | None = None
    project: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    include_private: bool = False


class AskBody(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    mode: str = Field(default="text", pattern="^(text|voice)$")
    include_private: bool = False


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


def make_router(settings, get_service, get_llm) -> APIRouter:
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

    @router.post("/ask")
    async def ask(body: AskBody, svc=Depends(service), authorization: str | None = Header(default=None)):
        """Retrieve, then answer with the configured LLM, grounded in the retrieved records. Returns the sources used."""
        llm = get_llm()
        if llm is None:
            raise HTTPException(503, "no LLM configured (set ANTHROPIC_API_KEY)")
        po = public_only(body.include_private, authorization)
        ctx = await guarded(svc.retrieve(body.question, public_only=po))
        system = build_system(None, settings.knowledge_owner_name, ctx, text_mode=body.mode == "text")
        stats, answer = LLMStats(), ""
        async for delta in llm.stream(system, [{"role": "user", "content": body.question}], stats):
            answer += delta
        return {"answer": answer, "mode": ctx.mode, "intents": ctx.intents, "sources": [s.as_dict() for s in ctx.sources],
                "retrieval_ms": round(ctx.elapsed_ms, 1), "grounded": not ctx.empty}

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
