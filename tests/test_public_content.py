"""Phase 15 / M1: the new public content fields (photo, availability, roles, interests, résumé link, project category/origin, certifications and
job simulations) are served through the same public-AND-verified filter as everything else. Real PostgreSQL (throwaway schema)."""
import json
from datetime import date

from app.knowledge.tools import TOOL_SPECS, KnowledgeTools
from tests.test_knowledge import needs_db, with_kb


async def prepare(kb):
    pool = await kb.repo.db.pool()
    async with pool.acquire() as con:
        await con.execute("""UPDATE profile SET photo_url='https://avatars.example/me.png', availability='Open to opportunities worldwide, including remote.',
                             roles_sought=ARRAY['AI Engineer','LLM Engineer'], resume_url='https://example.org/cv.pdf',
                             interests='[{"name":"Voice AI","kind":"professional"},{"name":"Cycling","kind":"personal"}]'::jsonb,
                             contact='{"email":"owner@example.net","phone":"+91 1"}'::jsonb, contact_public=false""")
        await con.execute("UPDATE projects SET category='archive'")
        for slug, name, cat, origin in (("zz-feat", "Zed Featured", "featured", "employer"), ("aa-other", "Aaa Other", "other", "personal"), ("mm-arch", "Mmm Archive", "archive", "personal")):
            await con.execute("INSERT INTO projects (slug,name,summary,category,origin,visibility,verification_status) VALUES ($1,$2,'s',$3,$4,'public','verified')", slug, name, cat, origin)
        await con.execute("""INSERT INTO certifications (name,issuer,issued_on,credential_url,credential_id,kind,details,visibility,verification_status) VALUES
            ('FastAPI course','Udemy',$1,'https://ude.my/x','UC-1','certificate','{"duration_hours":21.5}','public','verified'),
            ('Advanced Engineering Job Simulation','Walmart USA',$2,NULL,NULL,'job_simulation','{}','public','verified'),
            ('Unverified cert','Nobody',$1,NULL,NULL,'certificate','{}','public','unverified'),
            ('Private cert','Nobody',$1,NULL,NULL,'certificate','{}','private','verified')""", date(2026, 4, 15), date(2024, 7, 1))


@needs_db
def test_projects_come_featured_first_then_other_then_archive_with_category_and_origin(tmp_path):
    async def fn(kb):
        await prepare(kb)
        t = KnowledgeTools(kb.svc, public_only=True)
        return await t.list_projects(), await t.get_introduction()
    listed, intro = with_kb(tmp_path, fn)
    cats = [p["category"] for p in listed["projects"]]
    assert cats == sorted(cats, key=["featured", "other", "archive"].index) and listed["projects"][0]["slug"] == "zz-feat"
    assert listed["projects"][0]["origin"] == "employer" and "featured first" in listed["note"]
    hl = [h["slug"] for h in intro["sections"]["projects"]["highlights"]]
    assert hl == ["zz-feat"] and intro["sections"]["projects"]["featured"] is True  # highlights are the featured category, never the archive


@needs_db
def test_certifications_and_job_simulations_are_served_only_when_public_and_verified_and_labelled_honestly(tmp_path):
    async def fn(kb):
        await prepare(kb)
        return (await KnowledgeTools(kb.svc, public_only=True).get_certifications(), await KnowledgeTools(kb.svc, public_only=False).get_certifications(),
                await KnowledgeTools(kb.svc, public_only=True).get_introduction())
    pub, own, intro = with_kb(tmp_path, fn)
    names = [c["name"] for c in pub["certifications"]]
    assert names == ["FastAPI course", "Advanced Engineering Job Simulation"] and pub["count"] == 2  # certificates first, a simulation after
    assert "Unverified cert" not in json.dumps(pub) and "Private cert" not in json.dumps(pub) and own["count"] == 4
    fast, sim = pub["certifications"]
    assert fast["credential_id"] == "UC-1" and fast["details"] == {"duration_hours": 21.5} and fast["note"] is None
    assert sim["kind"] == "job_simulation" and "not employment" in sim["note"]
    assert "certifications" in intro["available"] and {s["ref"] for s in pub["sources"]} == {"certifications:FastAPI course", "certifications:Advanced Engineering Job Simulation"}
    assert "get_certifications" in {t["name"] for t in TOOL_SPECS}


@needs_db
def test_profile_exposes_the_new_fields_and_contact_only_after_the_owner_publishes_it(tmp_path):
    async def fn(kb):
        await prepare(kb)
        t = KnowledgeTools(kb.svc, public_only=True)
        before = await t.get_user_profile()
        pool = await kb.repo.db.pool()
        async with pool.acquire() as con:
            await con.execute("UPDATE profile SET contact_public = true")
        after = await t.get_user_profile()
        return before, after, await t.get_introduction()
    before, after, intro = with_kb(tmp_path, fn)
    p = before["profile"]
    assert p["photo_url"] == "https://avatars.example/me.png" and p["roles_sought"] == ["AI Engineer", "LLM Engineer"] and p["resume_url"] == "https://example.org/cv.pdf"
    assert p["availability"].startswith("Open to") and [i["name"] for i in p["interests"]] == ["Voice AI", "Cycling"]
    assert "contact" not in p and "owner@example.net" not in json.dumps(before)  # private until contact_public
    assert after["profile"]["contact"]["email"] == "owner@example.net"
    assert intro["sections"]["profile"]["availability"].startswith("Open to") and "contact" not in intro["sections"]["profile"]


@needs_db
def test_an_unmatched_skill_filter_says_not_to_conclude_he_lacks_it(tmp_path):
    async def fn(kb):
        return await KnowledgeTools(kb.svc, public_only=True).get_skills("file tuning")
    r = with_kb(tmp_path, fn)
    assert r["count"] == 0 and "do not conclude" in r["hint"].lower() and "search_knowledge" in r["hint"]
