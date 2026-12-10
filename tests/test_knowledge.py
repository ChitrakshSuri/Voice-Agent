"""Personal Knowledge Engine. Runs against a REAL PostgreSQL + pgvector (a throwaway schema per test) with the
offline hash embedder and a fake LLM: no paid API. Skipped when the database is unreachable."""
import asyncio
import base64
import logging
import os
import uuid
from datetime import date

import asyncpg
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.knowledge.db import Database
from app.knowledge.embeddings import HashEmbedder, OpenAICompatEmbedder, tokens
from app.knowledge.extract import chunk_text, looks_secret, parse_front_matter
from app.knowledge.ingest import IngestError, ingest_document, load_seed_file
from app.knowledge.repository import Repository, merged_months, or_tsquery
from app.knowledge.router import plan_question
from app.knowledge.service import KnowledgeService
from app.main import create_app

DB_URL = os.environ.get("KNOWLEDGE_TEST_DATABASE_URL", "postgresql://voice:voice-dev-only@db:5432/voice")


def _db_up() -> bool:
    async def go():
        try:
            con = await asyncio.wait_for(asyncpg.connect(DB_URL), 3)
            await con.execute("CREATE EXTENSION IF NOT EXISTS vector")  # once, in public: schemas share the type
            await con.close()
            return True
        except Exception:  # noqa: BLE001
            return False
    return asyncio.run(go())


needs_db = pytest.mark.skipif(not _db_up(), reason="PostgreSQL with pgvector is not reachable (docker compose up -d db)")

SEED = """
[[profile]]
full_name = "Test Owner"
headline = "AI engineer"
summary = "Builds voice agents."
visibility = "public"
verification = "verified"

[[experience]]
company = "Alpha Co"
title = "Engineer"
start_date = 2020-01-01
end_date = 2022-01-01
technologies = ["Python"]
visibility = "public"
verification = "verified"

[[experience]]
company = "Beta Co"
title = "Senior Engineer"
start_date = 2021-07-01
end_date = 2023-07-01
technologies = ["Python", "FastAPI"]
visibility = "public"
verification = "verified"

[[experience]]
company = "Hidden Corp"
title = "Secret role"
start_date = 2010-01-01
end_date = 2019-01-01
visibility = "private"

[[projects]]
slug = "agentiq"
name = "AgentIQ"
summary = "An agent platform with tool calling."
technologies = ["Python", "MCP", "FastAPI"]
started_on = 2025-03-01
visibility = "public"
verification = "verified"

[[projects]]
slug = "voice-agent"
name = "Voice Agent"
summary = "A real-time voice assistant."
technologies = ["Python", "WebSockets"]
visibility = "public"
verification = "unverified"

[[projects]]
slug = "zebra"
name = "Project Zebra"
summary = "SECRET-PROJECT-ZEBRA internal work."
technologies = ["Python", "MCP"]
# no visibility given: must default to private

[[skills]]
name = "Python"
category = "language"
years = 5
visibility = "public"
verification = "verified"

[[skills]]
name = "pgvector"
category = "database"
visibility = "public"

[[education]]
institution = "Test University"
degree = "BTech"
field = "Computer Science"
start_year = 2018
end_year = 2022
visibility = "public"
"""

README = """---
title: AgentIQ README
kind: readme
project: agentiq
visibility: public
verification: verified
---
# AgentIQ

AgentIQ is an agent platform for tool calling.

## MCP servers

AgentIQ exposes its tools through MCP servers so any compatible client can call them. The gateway validates every tool call.

## Deployment

It runs in Docker with a PostgreSQL database.
"""


def make_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    return out + b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(objs) + 1, xref)


class KB:
    """A throwaway schema with the real migration applied."""
    def __init__(self):
        self.schema = "t_" + uuid.uuid4().hex[:10]
        self.db = Database(DB_URL, schema=self.schema)
        self.repo, self.emb = Repository(self.db), HashEmbedder()
        self.svc = KnowledgeService(self.repo, self.emb)

    async def seed(self, tmp_path, extra_docs=True):
        f = tmp_path / "seed.toml"
        f.write_text(SEED)
        await load_seed_file(self.repo, self.emb, f, tmp_path)
        if extra_docs:
            await ingest_document(self.repo, self.emb, data=README.encode(), filename="agentiq.md", source_uri="docs/agentiq.md")
            await ingest_document(self.repo, self.emb, data=make_pdf("Completed the Deep Learning Specialization from DeepLearning.AI in 2023.").replace(b"Test", b"Test"),
                                  filename="resume.pdf", source_uri="docs/resume.pdf", visibility="public", verification="verified")
            await ingest_document(self.repo, self.emb, data=b"SECRET-PROJECT-ZEBRA uses an internal gateway for the client.",
                                  filename="zebra.md", source_uri="docs/zebra.md")  # private by default
        await self.db.close()  # this loop is about to end; the next user of the schema opens its own pool

    async def drop(self):
        await self.db.close()
        con = await asyncpg.connect(DB_URL)
        await con.execute(f'DROP SCHEMA IF EXISTS "{self.schema}" CASCADE')
        await con.close()


def with_kb(tmp_path, fn, seed=True):
    async def go():
        kb = KB()
        try:
            if seed:
                await kb.seed(tmp_path)
            return await fn(kb)
        finally:
            await kb.drop()
    return asyncio.run(asyncio.wait_for(go(), 60))


# ---------- pure logic (no database) ----------
def test_merged_months_counts_overlaps_once():
    d = date
    assert merged_months([(d(2020, 1, 1), d(2022, 1, 1)), (d(2021, 7, 1), d(2023, 7, 1))], d(2025, 1, 1)) == 42
    assert merged_months([(d(2024, 1, 1), None)], d(2025, 1, 1)) == 12  # open-ended = until today
    assert merged_months([], d(2025, 1, 1)) == 0


def test_chunking_keeps_headings_and_respects_size():
    text = "# Title\n\nIntro line.\n\n## MCP\n\n" + " ".join(f"Sentence number {i} about the gateway." for i in range(60)) + "\n\n## End\n\nDone."
    chunks = chunk_text(text, max_chars=400, overlap=40)
    assert all(len(c.content) <= 460 for c in chunks)
    assert {c.heading for c in chunks} >= {"Title", "MCP", "End"}
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


def test_front_matter_and_secret_guard():
    meta, body = parse_front_matter("---\ntitle: X\nvisibility: public\n---\nHello")
    assert meta == {"title": "X", "visibility": "public"} and body == "Hello"
    assert parse_front_matter("no front matter")[0] == {}
    assert looks_secret("api_key = sk-abcdefghijklmnop1234") and looks_secret("-----BEGIN RSA PRIVATE KEY-----")
    assert not looks_secret("I built a REST API with FastAPI and keys rotate monthly.")


def test_hash_embedder_is_deterministic_normalised_and_overlap_sensitive():
    async def go():
        e = HashEmbedder()
        a, b, c = await e.embed(["agent tool calling gateway", "agent tool calling gateway", "chocolate cake recipe"])
        sim = lambda x, y: sum(p * q for p, q in zip(x, y))  # noqa: E731
        assert a == b and len(a) == 384 and abs(sim(a, a) - 1) < 1e-6
        near = (await e.embed(["tool calling for an agent"]))[0]
        assert sim(a, near) > sim(a, c) + 0.2
    asyncio.run(go())
    assert tokens("MCP, FastAPI & C++!") == ["mcp", "fastapi", "c++"]
    assert or_tsquery("What is his experience with RAG?") == "experience | rag"


def test_openai_compatible_embedder_with_a_mocked_transport():
    import httpx2 as httpx
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json
        body = json.loads(request.content)
        seen.update(body, auth=request.headers["authorization"], path=request.url.path)
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [0.1] * body["dimensions"]} for i in range(len(body["input"]))]})

    async def go():
        e = OpenAICompatEmbedder("http://emb.test/v1", "k", "m", dim=384, transport=httpx.MockTransport(handler))
        out = await e.embed(["a", "b"])
        assert len(out) == 2 and len(out[0]) == 384
        bad = OpenAICompatEmbedder("http://emb.test/v1", "k", "m", dim=10, transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1] * 3}]})))
        with pytest.raises(ValueError):
            await bad.embed(["x"])
    asyncio.run(go())
    assert seen["model"] == "m" and seen["dimensions"] == 384 and seen["auth"] == "Bearer k" and seen["path"].endswith("/embeddings")


TECHS = ["Python", "MCP", "FastAPI", "RAG"]
PROJECTS = [("agentiq", "AgentIQ"), ("voice-agent", "Voice Agent")]


@pytest.mark.parametrize("q, structured, semantic", [
    ("How many projects has Chitraksh built?", ["count_projects"], False),
    ("How many years of professional experience does he have?", ["years_experience"], False),
    ("Which projects involved MCP?", ["projects_with_tech", "tech_usage"], True),
    ("Explain his AgentIQ project", ["project_detail"], True),
    ("What technologies has he worked with?", ["skills"], False),
    ("Tell me about his education", ["education"], False),
    ("What is his experience with RAG?", ["tech_usage"], True),
    ("Does he like hiking?", [], True),
    ("Tell me about Chitraksh.", ["profile", "list_projects", "skills", "experience"], True),
    ("I am a recruiter, is he a good fit for an AI engineer role?", ["profile", "list_projects", "skills"], True),
    ("Tell me about yourself.", ["profile", "list_projects", "skills"], True),
])
def test_router_sends_exact_questions_to_sql_and_the_rest_to_retrieval(q, structured, semantic):
    p = plan_question(q, TECHS, PROJECTS)
    assert all(s in p.structured for s in structured)
    assert p.semantic == semantic and not p.skip
    assert p.mode == ("hybrid" if structured and semantic else "structured" if structured else "semantic")


def test_greetings_skip_retrieval():
    assert plan_question("Hello!", TECHS, PROJECTS).skip and plan_question("thanks", TECHS, PROJECTS).skip
    assert plan_question("Hi. Hello.", TECHS, PROJECTS).skip and plan_question("okay, thank you!", TECHS, PROJECTS).skip
    assert not plan_question("hello, what projects did he build", TECHS, PROJECTS).skip


# ---------- database-backed ----------
@needs_db
def test_migration_is_idempotent_and_creates_the_schema(tmp_path):
    async def fn(kb):
        await kb.db.pool()
        await kb.db._migrate(await kb.db.pool())  # a second run changes nothing
        return await kb.repo.counts()
    counts = with_kb(tmp_path, fn, seed=False)
    assert counts["projects"] == 0 and "knowledge_chunks" in counts


@needs_db
def test_exact_project_count_uses_sql_and_excludes_private(tmp_path):
    async def fn(kb):
        ctx = await kb.svc.retrieve("How many projects has Chitraksh built?")
        return ctx, await kb.repo.count_projects(public_only=False)
    ctx, total = with_kb(tmp_path, fn)
    assert ctx.mode == "structured" and ctx.passages == []
    assert "exactly 2" in ctx.facts[0] and "AgentIQ" in ctx.facts[0] and "Zebra" not in ctx.facts[0]
    assert total == 3  # the private one exists, it is just never counted for visitors


@needs_db
def test_specific_project_details_combine_the_record_and_its_documents(tmp_path):
    async def fn(kb):
        return await kb.svc.retrieve("Explain his AgentIQ project")
    ctx = with_kb(tmp_path, fn)
    assert ctx.mode == "hybrid"
    assert any("Project AgentIQ" in f and "tool calling" in f for f in ctx.facts)
    assert any("MCP servers" in p for p in ctx.passages)  # from the README, found through the project filter


@needs_db
def test_projects_using_a_technology_are_an_exact_structured_answer(tmp_path):
    async def fn(kb):
        return await kb.svc.retrieve("Which projects involved MCP?")
    ctx = with_kb(tmp_path, fn)
    joined = " ".join(ctx.facts)
    assert "AgentIQ" in joined and "Zebra" not in joined and "Voice Agent" not in joined.split("Projects using MCP:")[-1].split("[S")[0]


@needs_db
def test_experience_timeline_and_years_are_calculated_not_retrieved(tmp_path):
    async def fn(kb):
        return (await kb.svc.retrieve("How many years of professional experience does he have?"),
                await kb.svc.retrieve("Where has he worked?"))
    years, timeline = with_kb(tmp_path, fn)
    assert "3 years and 6 months" in years.facts[0] and "2 dated role" in years.facts[0]  # the private job is not counted
    text = " ".join(timeline.facts)
    assert "Senior Engineer at Beta Co" in text and "Engineer at Alpha Co" in text and "Hidden" not in text


@needs_db
def test_markdown_document_is_retrieved_with_its_source(tmp_path):
    async def fn(kb):
        return await kb.svc.search("How does AgentIQ expose tools through MCP servers?")
    rows = with_kb(tmp_path, fn)
    top = rows[0]
    assert "MCP servers" in top["content"] and top["title"] == "AgentIQ README"
    assert top["kind"] == "readme" and top["source_uri"] == "docs/agentiq.md" and top["heading"] == "MCP servers"
    assert top["verification_status"] == "verified" and top["project_slug"] == "agentiq"


@needs_db
def test_pdf_text_is_extracted_chunked_and_searchable(tmp_path):
    async def fn(kb):
        return await kb.svc.search("Deep Learning Specialization certification")
    rows = with_kb(tmp_path, fn)
    assert rows and "Deep Learning Specialization" in rows[0]["content"]
    assert rows[0]["source_uri"] == "docs/resume.pdf" and rows[0]["kind"] == "resume"


@needs_db
def test_retrieval_returns_source_references(tmp_path):
    async def fn(kb):
        return await kb.svc.retrieve("What does AgentIQ do with MCP?")
    ctx = with_kb(tmp_path, fn)
    kinds = {s.kind for s in ctx.sources}
    assert {"database", "readme"} <= kinds and all(s.ref and s.title for s in ctx.sources)
    assert any(s.section == "MCP servers" for s in ctx.sources)
    assert "[S1]" in ctx.render("Owner") and all(s.status in ("verified", "unverified") for s in ctx.sources)


@needs_db
def test_unavailable_information_is_reported_as_missing_not_invented(tmp_path):
    async def fn(kb):
        return await kb.svc.retrieve("Has he published any research papers about quantum chemistry?")
    ctx = with_kb(tmp_path, fn)
    assert ctx.empty and ctx.sources == []
    assert "No matching public record was found" in ctx.render("Owner")


@needs_db
def test_private_knowledge_never_reaches_a_public_query(tmp_path):
    async def fn(kb):
        public = [await kb.svc.retrieve(q) for q in ("Tell me about SECRET-PROJECT-ZEBRA", "Explain the Zebra project",
                                                     "Which projects use MCP?", "What internal gateway is used for the client?")]
        pub_search = await kb.svc.search("SECRET-PROJECT-ZEBRA internal gateway")
        priv_search = await kb.svc.search("SECRET-PROJECT-ZEBRA internal gateway", public_only=False)
        return public, pub_search, priv_search, await kb.repo.projects(public_only=True)
    public, pub_search, priv_search, projects = with_kb(tmp_path, fn)
    for ctx in public:
        assert "ZEBRA" not in ctx.render("Owner").upper() or "No matching" in ctx.render("Owner")
        assert "internal gateway" not in ctx.render("Owner")
    assert all(r["source_uri"] != "docs/zebra.md" and "ZEBRA" not in r["content"].upper() for r in pub_search)
    assert any(r["source_uri"] == "docs/zebra.md" for r in priv_search) and "zebra" not in {p["slug"] for p in projects}


@needs_db
def test_conflicting_and_outdated_information_is_handled_safely(tmp_path):
    async def fn(kb):
        r, e = kb.repo, kb.emb
        await ingest_document(r, e, data=b"AgentIQ status: prototype only, not deployed anywhere.", filename="old.md",
                              source_uri="notes/old-status.md", title="Old status", project_slug="agentiq", visibility="public", verification="outdated")
        await ingest_document(r, e, data=b"AgentIQ status: running in production with Docker.", filename="new.md",
                              source_uri="notes/new-status.md", title="Current status", project_slug="agentiq", visibility="public", verification="verified")
        await ingest_document(r, e, data=b"AgentIQ status: maybe abandoned, unclear whether it is running.", filename="rumour.md",
                              source_uri="notes/rumour.md", title="Rumour", project_slug="agentiq", visibility="public", verification="unverified")
        return await kb.svc.search("What is the AgentIQ status, is it running in production?", top_k=5)
    rows = with_kb(tmp_path, fn, seed=True)
    titles = [r["title"] for r in rows]
    assert "Old status" not in titles  # outdated: never returned
    assert titles.index("Current status") < titles.index("Rumour")  # verified ranks above unverified
    assert next(r for r in rows if r["title"] == "Rumour")["verification_status"] == "unverified"


@needs_db
def test_ingestion_defaults_to_private_refuses_secrets_and_is_idempotent(tmp_path):
    async def fn(kb):
        r, e = kb.repo, kb.emb
        a = await ingest_document(r, e, data=b"A note about databases.", filename="n.md", source_uri="n.md")
        again = await ingest_document(r, e, data=b"A note about databases.", filename="n.md", source_uri="n.md")
        changed = await ingest_document(r, e, data=b"A note about message queues.", filename="n.md", source_uri="n.md")
        with pytest.raises(IngestError):
            await ingest_document(r, e, data=b"password = hunter2hunter2hunter2", filename="s.md", source_uri="s.md", visibility="public")
        with pytest.raises(IngestError):
            await ingest_document(r, e, data=b"x", filename="s.md", source_uri="s2.md", visibility="everyone")
        with pytest.raises(IngestError):
            await ingest_document(r, e, data=b"   ", filename="s.md", source_uri="s3.md")
        pub = await kb.svc.search("databases")
        new = await kb.svc.search("message queues", public_only=False)
        return a, again, changed, pub, new, (await r.counts())["knowledge_documents"]
    a, again, changed, pub, new, ndocs = with_kb(tmp_path, fn, seed=False)
    assert a["visibility"] == "private" and again["status"] == "unchanged" and changed["status"] == "ingested"
    assert pub == [] and new and "message queues" in new[0]["content"] and ndocs == 1


@needs_db
def test_seed_file_is_re_runnable_and_private_by_default(tmp_path):
    async def fn(kb):
        await kb.seed(tmp_path)  # second run: upserts, no duplicates
        c = await kb.repo.counts()
        zebra = await kb.repo.project("zebra", public_only=False)
        return c, zebra
    c, zebra = with_kb(tmp_path, fn)
    assert c["projects"] == 3 and c["experience"] == 3 and c["skills"] == 2 and zebra["visibility"] == "private"
    assert zebra["verification_status"] == "unverified"


# ---------- HTTP API ----------
ENTERED: list = []


@pytest.fixture(autouse=True)
def _close_clients():
    yield
    while ENTERED:
        ENTERED.pop().__exit__(None, None, None)


def _enter(client):
    client.__enter__()  # one event loop for the whole test, like the real server; closed by the fixture above
    ENTERED.append(client)
    return client


def api_client(kb_schema, **kw):
    kw.setdefault("knowledge_admin_token", "adm-token")
    s = Settings(_env_file=None, database_url=DB_URL, knowledge_db_schema=kb_schema, stt_enabled=False, vad_enabled=False,
                 llm_enabled=False, tts_enabled=False, **kw)
    return _enter(TestClient(create_app(s)))


class RecordingLLM:
    def __init__(self, reply="Grounded answer."):
        self.reply, self.calls = reply, []

    async def stream(self, system, messages, stats):
        self.calls.append({"system": system, "messages": messages})
        yield self.reply


@needs_db
def test_api_endpoints_return_public_data_and_hide_private(tmp_path):
    kb = KB()
    asyncio.run(kb.seed(tmp_path))
    try:
        c = api_client(kb.schema)
        assert c.get("/api/knowledge/profile").json()["full_name"] == "Test Owner"
        projects = c.get("/api/knowledge/projects").json()
        assert projects["count"] == 2 and {p["slug"] for p in projects["projects"]} == {"agentiq", "voice-agent"}
        assert [p["slug"] for p in c.get("/api/knowledge/projects?tech=MCP").json()["projects"]] == ["agentiq"]
        detail = c.get("/api/knowledge/projects/agentiq").json()
        assert detail["name"] == "AgentIQ" and detail["documents"][0]["title"] == "AgentIQ README"
        assert c.get("/api/knowledge/projects/zebra").status_code == 404
        exp = c.get("/api/knowledge/experience").json()
        assert exp["total_months"] == 42 and exp["total_years"] == 3.5 and len(exp["timeline"]) == 2
        assert {s["name"] for s in c.get("/api/knowledge/skills").json()["skills"]} == {"Python", "pgvector"}
        assert c.get("/api/knowledge/education").json()["education"][0]["institution"] == "Test University"
        res = c.post("/api/knowledge/search", json={"query": "MCP servers tool gateway"}).json()
        assert res["results"][0]["source"]["title"] == "AgentIQ README" and res["results"][0]["source"]["section"] == "MCP servers"
        assert all("ZEBRA" not in r["content"].upper() for r in c.post("/api/knowledge/search", json={"query": "SECRET-PROJECT-ZEBRA"}).json()["results"])
    finally:
        asyncio.run(kb.drop())


@needs_db
def test_private_reads_and_ingest_require_the_admin_token(tmp_path):
    kb = KB()
    asyncio.run(kb.seed(tmp_path))
    try:
        c = api_client(kb.schema)
        assert c.get("/api/knowledge/projects?include_private=true").status_code == 403
        assert c.get("/api/knowledge/projects?include_private=true", headers={"Authorization": "Bearer wrong"}).status_code == 403
        admin = {"Authorization": "Bearer adm-token"}
        assert c.get("/api/knowledge/projects?include_private=true", headers=admin).json()["count"] == 3
        assert c.post("/api/knowledge/search", json={"query": "SECRET-PROJECT-ZEBRA", "include_private": True}).status_code == 403
        found = c.post("/api/knowledge/search", json={"query": "SECRET-PROJECT-ZEBRA", "include_private": True}, headers=admin).json()
        assert found["results"]
        body = {"filename": "note.md", "source_uri": "notes/api.md", "content": "Learning journey: studied quokka indexing."}
        assert c.post("/api/knowledge/ingest", json=body).status_code == 403
        ok = c.post("/api/knowledge/ingest", json=body, headers=admin)
        assert ok.status_code == 200 and ok.json()["visibility"] == "private"
        assert c.post("/api/knowledge/search", json={"query": "quokka indexing"}).json()["results"] == []  # private until approved
        body.update(visibility="public", verification="verified")
        assert c.post("/api/knowledge/ingest", json=body, headers=admin).json()["status"] == "ingested"
        assert c.post("/api/knowledge/search", json={"query": "quokka indexing"}).json()["results"]
        pdf = {"filename": "r.pdf", "source_uri": "notes/r.pdf", "content_base64": base64.b64encode(make_pdf("Won a hackathon in 2024")).decode(),
               "visibility": "public"}
        assert c.post("/api/knowledge/ingest", json=pdf, headers=admin).status_code == 200
        assert c.post("/api/knowledge/ingest", json={**body, "content_base64": "eA=="}, headers=admin).status_code == 422
        assert c.post("/api/knowledge/ingest", json={**body, "content": "password = hunter2hunter2hunter2"}, headers=admin).status_code == 422
        assert c.post("/api/knowledge/ingest", json={"filename": "x.pdf", "source_uri": "x", "content_base64": base64.b64encode(b"not a pdf").decode()}, headers=admin).status_code == 422
    finally:
        asyncio.run(kb.drop())


def test_ingest_is_disabled_without_a_configured_token():
    c = TestClient(create_app(Settings(_env_file=None, database_url="postgresql://u:p@127.0.0.1:1/x", knowledge_admin_token="",
                                       stt_enabled=False, vad_enabled=False, llm_enabled=False, tts_enabled=False)))
    r = c.post("/api/knowledge/ingest", json={"filename": "a.md", "source_uri": "a", "content": "x"}, headers={"Authorization": "Bearer "})
    assert r.status_code == 403


@needs_db
def test_ask_grounds_the_llm_in_retrieved_records_and_returns_sources(tmp_path):
    kb = KB()
    asyncio.run(kb.seed(tmp_path))
    try:
        s = Settings(_env_file=None, database_url=DB_URL, knowledge_db_schema=kb.schema, stt_enabled=False, vad_enabled=False,
                     tts_enabled=False, llm_enabled=False)
        llm = RecordingLLM("AgentIQ exposes tools through MCP servers.")
        c = _enter(TestClient(create_app(s, llm=llm)))
        r = c.post("/api/knowledge/ask", json={"question": "How does AgentIQ use MCP?"}).json()
        assert r["answer"] == "AgentIQ exposes tools through MCP servers." and r["grounded"] is True and r["mode"] == "hybrid"
        assert {x["kind"] for x in r["sources"]} >= {"database", "readme"}
        system = llm.calls[0]["system"]
        assert "MCP servers" in system and "ONLY from the KNOWLEDGE BASE" in system and "ZEBRA" not in system.upper()
        none = c.post("/api/knowledge/ask", json={"question": "Has he published research papers on quantum chemistry?"}).json()
        assert none["grounded"] is False and none["sources"] == []
        assert "No matching public record" in llm.calls[1]["system"]
        assert c.post("/api/knowledge/ask", json={"question": "x", "mode": "loud"}).status_code == 422
    finally:
        asyncio.run(kb.drop())


def test_knowledge_endpoints_report_503_when_unconfigured_or_the_database_is_down():
    plain = TestClient(create_app(Settings(_env_file=None, stt_enabled=False, vad_enabled=False, llm_enabled=False, tts_enabled=False)))
    assert plain.get("/api/knowledge/projects").status_code == 503
    down = TestClient(create_app(Settings(_env_file=None, database_url="postgresql://u:p@127.0.0.1:1/x", stt_enabled=False,
                                          vad_enabled=False, llm_enabled=False, tts_enabled=False)))
    assert down.get("/api/knowledge/projects").status_code == 503
    assert down.get("/health").json() == {"status": "ok"}


# ---------- the voice agent ----------
from tests.test_session_llm import FakeLLM, speak  # noqa: E402
from tests.test_session_stt import FakeModel, FakeSTT, Records  # noqa: E402
from tests.test_session_tts import Browser  # noqa: E402
from tests.fake_tts import FakeTTS  # noqa: E402


def voice_app(llm, **kw):
    FakeSTT.instances.clear()
    s = Settings(_env_file=None, ws_idle_timeout_s=10, speaking_margin_ms=200, barge_in_enabled=False, **kw)
    app = create_app(s, vad_model=FakeModel(), stt_factory=lambda: FakeSTT(), llm=llm, tts_factory=lambda: FakeTTS(chunk_ms=100))
    rec = Records()
    logging.getLogger().addHandler(rec)
    return _enter(TestClient(app)), rec


@needs_db
def test_voice_turn_retrieves_public_knowledge_before_the_llm_call(tmp_path):
    kb = KB()
    asyncio.run(kb.seed(tmp_path))
    try:
        llm = FakeLLM(["He has built two projects."])
        client, rec = voice_app(llm, database_url=DB_URL, knowledge_db_schema=kb.schema)
        FakeSTT_final = "How many projects has Chitraksh built?"
        orig = FakeSTT.finalize

        async def finalize(self):
            self.finalized += 1
            from app.providers.stt_base import STTEvent
            self._q.put_nowait(STTEvent("final", FakeSTT_final, speech_final=True, from_finalize=True))
        FakeSTT.finalize = finalize
        try:
            with client.websocket_connect("/ws") as ws:
                b = Browser(ws)
                speak(ws)
                b.pump(lambda: b.states()[-2:] == ["speaking", "listening"], timeout=15)
        finally:
            FakeSTT.finalize = orig
        system = llm.calls[0]["system"]
        assert "KNOWLEDGE BASE" in system and "exactly 2" in system and "friendly voice assistant" in system  # voice style kept, knowledge added
        assert "ZEBRA" not in system.upper() and "Hidden" not in system
        (r,) = rec.find("knowledge_retrieval")
        assert r.mode == "structured" and r.facts == 1 and r.degraded is None
        assert not {"question", "text", "query"} & set(vars(r))  # the retrieval log line carries no question text
        assert llm.calls[0]["messages"][-1]["content"] == FakeSTT_final  # history holds the user's words only, not the context
    finally:
        asyncio.run(kb.drop())


def test_voice_agent_keeps_working_when_the_knowledge_database_is_down():
    llm = FakeLLM(["Sorry, I cannot look that up right now."])
    client, rec = voice_app(llm, database_url="postgresql://u:p@127.0.0.1:1/x")
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: b.states()[-2:] == ["speaking", "listening"], timeout=15)
    assert "could not be reached" in llm.calls[0]["system"]
    assert rec.find("knowledge_retrieval")[0].degraded == "database_unavailable"
    assert any(m.get("type") == "transcript" and m.get("role") == "assistant" and m["final"] for m in b.msgs)


def test_without_a_database_url_the_system_prompt_is_unchanged():
    llm = FakeLLM(["Hi."])
    client, rec = voice_app(llm)
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: b.states()[-2:] == ["speaking", "listening"], timeout=15)
    assert "KNOWLEDGE BASE" not in llm.calls[0]["system"] and not rec.find("knowledge_retrieval")


@needs_db
def test_technology_questions_list_everything_recorded_across_projects_roles_and_skills(tmp_path):
    async def fn(kb):
        return await kb.svc.retrieve("What technologies has he worked with?")
    ctx = with_kb(tmp_path, fn)
    text = " ".join(ctx.facts)
    assert all(t in text for t in ("Python", "FastAPI", "MCP", "WebSockets", "pgvector")) and "Zebra" not in text


@needs_db
def test_alembic_upgrade_downgrade_upgrade_cycle_in_a_throwaway_schema():
    from alembic import command
    from alembic.config import Config
    from app.knowledge.db import ROOT, upgrade_head

    schema = "t_" + uuid.uuid4().hex[:10]

    async def tables():
        con = await asyncpg.connect(DB_URL)
        rows = await con.fetch("SELECT table_name FROM information_schema.tables WHERE table_schema = $1", schema)
        await con.close()
        return {r["table_name"] for r in rows}

    try:
        upgrade_head(DB_URL, schema)
        upgrade_head(DB_URL, schema)  # already at head: nothing happens, no error
        up = asyncio.run(tables())
        assert {"projects", "knowledge_chunks", "alembic_version"} <= up
        cfg = Config(str(ROOT / "alembic.ini"))
        cfg.set_main_option("script_location", str(ROOT / "alembic"))
        cfg.attributes.update(url=DB_URL, schema=schema)
        command.downgrade(cfg, "base")
        assert asyncio.run(tables()) == {"alembic_version"}
        upgrade_head(DB_URL, schema)
        assert "projects" in asyncio.run(tables())
    finally:
        async def drop():
            con = await asyncpg.connect(DB_URL)
            await con.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
            await con.close()
        asyncio.run(drop())


@needs_db
def test_broad_questions_get_an_overview_without_noise_from_empty_tables(tmp_path):
    async def fn(kb):
        return await kb.svc.retrieve("Tell me about Chitraksh. I am a recruiter, is he a good fit?")
    ctx = with_kb(tmp_path, fn)
    text = " ".join(ctx.facts)
    assert ctx.mode == "hybrid" and "Test Owner" in text and "AgentIQ" in text and "Python" in text and "Beta Co" in text
    assert "none recorded" not in text and "No skills" not in text and "Zebra" not in text
