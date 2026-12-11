"""Visitor policy: visitors see records that are public AND verified, through EVERY read path (repository, all tools, passage search, HTTP routes).
The owner (public_only=False) still sees unverified records. Plus the one-call introduction. Real PostgreSQL (throwaway schema), hash embeddings."""
import asyncio
from datetime import date

from app.knowledge.ingest import ingest_document
from app.knowledge.repository import set_visitor_policy
from app.knowledge.tools import TOOL_SPECS, KnowledgeTools, _duration
from tests.test_knowledge import needs_db, with_kb

PAIRS = ("public/unverified", "private/verified", "private/unverified")


async def add_hidden_records(kb):
    """One record of each hidden kind (public/unverified, private/verified, private/unverified) in every table, all mentioning HIDDENTOKEN."""
    pool = await kb.repo.db.pool()
    async with pool.acquire() as con:
        for i, pair in enumerate(PAIRS):
            vis, ver = pair.split("/")
            await con.execute("INSERT INTO projects (slug, name, summary, technologies, visibility, verification_status) VALUES ($1,$2,$3,$4,$5,$6)",
                              f"hid{i}", f"Hidden {i}", "HIDDENTOKEN project", ["HIDDENTOKEN"], vis, ver)
            await con.execute("INSERT INTO skills (name, category, visibility, verification_status) VALUES ($1,'x',$2,$3)", f"HIDDENTOKEN skill {i}", vis, ver)
            await con.execute("INSERT INTO experience (company, title, start_date, description, technologies, visibility, verification_status) VALUES ($1,'x',$2,$3,$4,$5,$6)",
                              f"HIDDENTOKEN Corp {i}", date(2020, 1, 1), "HIDDENTOKEN work", ["HIDDENTOKEN"], vis, ver)
            await con.execute("INSERT INTO education (institution, degree, visibility, verification_status) VALUES ($1,'x',$2,$3)", f"HIDDENTOKEN Uni {i}", vis, ver)
            await ingest_document(kb.repo, kb.emb, data=b"HIDDENTOKEN is described in this document in detail.", filename=f"h{i}.md", source_uri=f"notes/hidden{i}.md",
                                  title=f"Hidden doc {i}", visibility=vis, verification=ver)


@needs_db
def test_no_tool_repository_read_or_search_returns_a_hidden_record_to_visitors_but_the_owner_sees_them(tmp_path):
    async def fn(kb):
        await add_hidden_records(kb)
        pub, own = KnowledgeTools(kb.svc, public_only=True), KnowledgeTools(kb.svc, public_only=False)
        calls = [("get_user_profile", {}), ("get_introduction", {}), ("list_projects", {}), ("get_experience_timeline", {}), ("get_skills", {}),
                 ("search_knowledge", {"query": "HIDDENTOKEN"}), ("search_github", {"query": "HIDDENTOKEN"}), ("get_project_details", {"name": "hid0"}),
                 ("list_projects", {"technology": "HIDDENTOKEN"})]
        seen_pub = [str(await getattr(pub, n)(**a)) for n, a in calls]
        seen_own = [str(await getattr(own, n)(**a)) for n, a in calls]
        rows = {t: await getattr(kb.repo, t)(True) for t in ("projects", "skills", "experience", "education")}
        return seen_pub, seen_own, rows, await kb.repo.count_projects(True), await kb.repo.technologies(True)
    pub, own, rows, n, techs = with_kb(tmp_path, fn)
    assert not any("HIDDENTOKEN" in x for x in pub) and not any("Hidden " in x and "hid" in x for x in pub)
    assert any("HIDDENTOKEN" in x for x in own)  # the owner's view is unchanged
    assert all("HIDDENTOKEN" not in str(r) for r in rows.values()) and "HIDDENTOKEN" not in techs
    assert n == 2  # only the two verified public seed projects


@needs_db
def test_http_routes_hide_unverified_and_private_records_from_visitors(tmp_path):
    from tests.test_knowledge import KB, api_client

    kb = KB()
    asyncio.run(kb.seed(tmp_path))
    try:
        async def prepare():
            await add_hidden_records(kb)
            await kb.db.close()  # this loop is about to end; the app opens its own pool
        asyncio.run(prepare())
        c = api_client(kb.schema)
        for path in ("projects", "skills", "experience", "education"):
            assert "HIDDENTOKEN" not in c.get(f"/api/knowledge/{path}").text, path
        assert c.get("/api/knowledge/projects/hid0").status_code == 404
        assert c.post("/api/knowledge/search", json={"query": "HIDDENTOKEN"}).json()["results"] == []
    finally:
        asyncio.run(kb.drop())


@needs_db
def test_the_policy_is_strict_by_default_and_can_be_relaxed_only_explicitly(tmp_path):
    async def fn(kb):
        await add_hidden_records(kb)
        strict = [p["slug"] for p in await kb.repo.projects(True)]
        set_visitor_policy(False)
        try:
            relaxed = [p["slug"] for p in await kb.repo.projects(True)]
        finally:
            set_visitor_policy(True)
        return strict, relaxed
    strict, relaxed = with_kb(tmp_path, fn)
    assert "hid0" not in strict and "hid0" in relaxed and "hid1" not in relaxed and "hid2" not in relaxed  # even relaxed, private is never shown


@needs_db
def test_introduction_with_full_records_reports_totals_featured_projects_and_availability(tmp_path):
    async def fn(kb):
        pool = await kb.repo.db.pool()
        async with pool.acquire() as con:
            await con.execute("UPDATE projects SET tags = tags || ARRAY['featured'] WHERE slug = 'agentiq'")
        return await KnowledgeTools(kb.svc, public_only=True).get_introduction()
    r = with_kb(tmp_path, fn)
    assert r["found"] and set(r["available"]) >= {"profile", "experience", "education", "skills", "projects"} and "research" in r["not_available"]
    assert r["sections"]["profile"]["full_name"] == "Test Owner"
    exp = r["sections"]["experience"]
    assert exp["total_months_all_roles"] > 0 and "full_time_months" in exp and exp["roles"] and all(x["description"] is not None for x in exp["roles"])
    assert r["sections"]["projects"]["featured"] is True and r["sections"]["projects"]["highlights"][0]["slug"] == "agentiq"
    assert all(s["verification"] == "verified" for s in r["sources"])
    assert "Zebra" not in str(r)


@needs_db
def test_introduction_with_nothing_approved_says_so_and_invents_nothing(tmp_path):
    async def fn(kb):
        pool = await kb.repo.db.pool()
        async with pool.acquire() as con:
            for t in ("profile", "experience", "education", "skills", "projects"):
                await con.execute(f"UPDATE {t} SET verification_status = 'unverified'")
        await con.close() if False else None
        return await KnowledgeTools(kb.svc, public_only=True).get_introduction()
    r = with_kb(tmp_path, fn)
    assert r["found"] is False and r["sections"] == {} and r["available"] == [] and set(r["not_available"]) == {"profile", "experience", "education", "skills", "projects", "certifications", "research"}
    assert r["sources"] == []


@needs_db
def test_introduction_counts_only_full_time_roles_and_internships_separately(tmp_path):
    async def fn(kb):
        pool = await kb.repo.db.pool()
        async with pool.acquire() as con:
            await con.execute("DELETE FROM experience")
            for co, typ, a, b in (("A", "internship", date(2024, 1, 1), date(2024, 3, 1)), ("B", "full_time", date(2024, 4, 1), date(2025, 3, 31)), ("C", "full_time", date(2025, 4, 1), None)):
                await con.execute("INSERT INTO experience (company, title, employment_type, start_date, end_date, visibility, verification_status) VALUES ($1,'x',$2,$3,$4,'public','verified')", co, typ, a, b)
        return await KnowledgeTools(kb.svc, public_only=True).get_introduction()
    exp = with_kb(tmp_path, fn)["sections"]["experience"]
    assert exp["full_time_months"] < exp["total_months_all_roles"]
    assert exp["total_months_all_roles"] - exp["full_time_months"] == 2  # exactly the two internship months
    assert [r["company"] for r in exp["roles"]] == ["C", "B", "A"]


def test_duration_wording_and_the_tool_is_declared_read_only():
    assert _duration(0) == "0 months" and _duration(1) == "1 month" and _duration(12) == "1 year" and _duration(17) == "1 year and 5 months" and _duration(25) == "2 years and 1 month"
    spec = next(s for s in TOOL_SPECS if s["name"] == "get_introduction")
    assert spec["input_schema"]["properties"] == {} and spec["input_schema"]["additionalProperties"] is False  # nothing the model can steer toward private data


@needs_db
def test_introduction_includes_published_research_with_its_real_title(tmp_path):
    async def fn(kb):
        await ingest_document(kb.repo, kb.emb, data=b"# Advances in Emotion-Aware Agents\n\nPublished at IEEE SCEECS, 2026.\n\nA multimodal agent for mental health support.",
                              filename="r.md", source_uri="docs/r.md", title="Research paper", kind="research", visibility="public", verification="verified")
        await ingest_document(kb.repo, kb.emb, data=b"# Hidden draft\n\nUnpublished paper HIDDENTOKEN.", filename="d.md", source_uri="docs/d.md", title="Draft", kind="research")
        return await KnowledgeTools(kb.svc, public_only=True).get_introduction()
    r = with_kb(tmp_path, fn)
    assert [x["title"] for x in r["sections"]["research"]] == ["Advances in Emotion-Aware Agents"] and "IEEE SCEECS" in r["sections"]["research"][0]["text"]
    assert "research" in r["available"] and "HIDDENTOKEN" not in str(r)


@needs_db
def test_the_complete_skill_list_fits_the_tool_result_cap_so_no_skill_is_silently_cut_off(tmp_path):
    import json
    from app.agent.runtime import MAX_TOOL_RESULT_CHARS

    async def fn(kb):
        pool = await kb.repo.db.pool()
        async with pool.acquire() as con:
            for i in range(170):
                await con.execute("INSERT INTO skills (name, category, visibility, verification_status) VALUES ($1,$2,'public','verified')", f"Skill number {i:03d}", f"category {i % 12}")
        return await KnowledgeTools(kb.svc, public_only=True).get_skills()
    out = with_kb(tmp_path, fn)
    body = json.dumps(out, default=str)
    assert out["count"] >= 170 and len(body) <= MAX_TOOL_RESULT_CHARS, len(body)  # nothing past the cap is lost
    assert "Skill number 169" in body


@needs_db
def test_get_skills_filters_by_category_or_by_text_in_a_skill_name(tmp_path):
    async def fn(kb):
        pool = await kb.repo.db.pool()
        async with pool.acquire() as con:
            for n, c in (("Kubernetes", "cloud and devops"), ("Docker", "cloud and devops"), ("Amazon EKS", "cloud and devops"), ("LoRA", "fine-tuning")):
                await con.execute("INSERT INTO skills (name, category, visibility, verification_status) VALUES ($1,$2,'public','verified')", n, c)
        t = KnowledgeTools(kb.svc, public_only=True)
        return await t.get_skills("cloud and devops"), await t.get_skills("kubernetes"), await t.get_skills("nonexistent-thing"), await t.get_skills()
    cat, name, none, every = with_kb(tmp_path, fn)
    assert sorted(cat["skills_by_category"]["cloud and devops"]) == ["Amazon EKS", "Docker", "Kubernetes"]
    assert name["skills_by_category"] == {"cloud and devops": ["Kubernetes"]} and none["count"] == 0 and none["sources"] == [] and every["count"] >= 4
