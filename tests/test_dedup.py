"""Duplicate analysis is a DRY RUN: it classifies and proposes; it never writes. Pure-function tests, no database or network."""
from app.knowledge.dedup import analyze, chunk_key, norm, render_markdown

CRA = "This project was bootstrapped with [Create React App](https://github.com/facebook/create-react-app).\nRuns the app in the development mode."


def doc(i, uri, source, project=None, vis="private", h=None):
    return {"id": i, "title": uri, "kind": "readme", "source": source, "source_uri": uri, "project_slug": project, "content_hash": h or f"h{i}", "visibility": vis, "verification_status": "unverified"}


def ch(i, d, o, text, head=""):
    return {"id": i, "document_id": d, "ordinal": o, "heading": head, "content": text}


def sample():
    docs = [doc(1, "README.md", "seed:x", "voice", "public"), doc(2, "github:me/Voice/README.md", "github:me/Voice", "voice"),
            doc(3, "github:me/cra-a/README.md", "github:me/cra-a"), doc(4, "github:me/cra-b/README.md", "github:me/cra-b"),
            doc(5, "github:me/one/README.md", "github:me/one"), doc(6, "github:me/two/README.md", "github:me/two")]
    chunks = [ch(1, 1, 0, "Alpha  text"), ch(2, 1, 1, "Beta text"), ch(3, 2, 0, "alpha text"), ch(4, 2, 1, "Beta text"), ch(5, 2, 2, "Brand new paragraph"),
              ch(6, 3, 0, CRA), ch(7, 4, 0, CRA), ch(8, 5, 0, "pip install -r requirements.txt"), ch(9, 6, 0, "pip install -r requirements.txt")]
    return docs, chunks


def test_normalisation_ignores_case_and_whitespace_but_not_content():
    assert chunk_key("", "Alpha  text") == chunk_key("", "alpha text") != chunk_key("", "alpha texts")
    assert norm(" A\n\tb ") == "a b"


def test_mirror_template_and_shared_are_kept_apart_and_nothing_else_is_proposed():
    r = analyze(*sample())
    assert [(m["canonical"], m["duplicate"]) for m in r["mirrors"]] == [(1, 2)]
    m = r["mirrors"][0]
    assert m["identical_chunks"] == 2 and m["only_in_copy"] == 1 and m["only_in_canonical"] == 0 and not m["identical_text"]
    assert m["canonical_visibility"] == "public" and m["duplicate_visibility"] == "private"
    assert sorted(t["document"] for t in r["templates"]) == [3, 4]
    assert [s["chunks"] for s in r["shared_snippets"]] == [[8, 9]]  # shared snippet between unrelated docs: reported, never deleted
    assert r["proposal"]["delete_documents"] == [2, 3, 4]
    assert r["proposal"]["chunks_removed"] == 3 + 1 + 1 and r["proposal"]["chunks_remaining"] == 4


def test_the_canonical_is_never_proposed_for_deletion_and_public_docs_are_never_copies():
    docs, chunks = sample()
    r = analyze(docs, chunks)
    assert 1 not in r["proposal"]["delete_documents"]
    docs[1]["project_slug"] = "other"  # a different project: not a mirror
    assert analyze(docs, chunks)["mirrors"] == []


def test_near_duplicates_are_informational_only():
    docs, chunks = sample()
    r = analyze(docs, chunks, [(8, 9, 0.97)])
    assert len(r["near_duplicates"]) == 1 and r["proposal"]["delete_documents"] == [2, 3, 4]


def test_report_renders_and_states_it_is_a_dry_run():
    md = render_markdown(analyze(*sample()))
    assert "DRY RUN" in md and "vectors are removed" in md and "Mirrors" in md


def test_analysis_does_not_mutate_its_input():
    docs, chunks = sample()
    import copy
    before = copy.deepcopy((docs, chunks))
    analyze(docs, chunks)
    assert (docs, chunks) == before


def test_validation_reports_exact_and_duplicate_aware_retrieval_separately():
    import asyncio
    from app.knowledge.embeddings import HashEmbedder
    from app.knowledge.reembed import validate

    class Repo:
        def __init__(self):
            self.rows = [{"id": 1, "content": "same text", "heading": ""}, {"id": 2, "content": "same text", "heading": ""}, {"id": 3, "content": "other", "heading": ""}]

        async def count_chunks(self): return 3
        async def count_pending(self, *a): return 0

        async def _fetch(self, *a): return self.rows

        async def search_vector(self, q, n, model, public_only=False):
            return [{"chunk_id": 2, "content": "same text"}] if self._asked == 1 else [{"chunk_id": self._asked, "content": "x"}]

    class Emb(HashEmbedder):
        model_id = "m"
        async def probe(self): return 8

    repo, emb = Repo(), Emb(8)
    orig = emb.embed_queries
    calls = []

    async def spy(texts):
        repo._asked = [r["id"] for r in repo.rows if r["content"] == texts[0].strip()][0]
        calls.append(repo._asked)
        return await orig(texts)
    emb.embed_queries = spy
    rep = asyncio.run(validate(repo, emb, sample=3))
    assert rep["self_retrieval_exact"] == "2/3" and rep["self_retrieval_duplicate_aware"] == "3/3" and rep["duplicate_content_ties"] == 1 and rep["ok"]


# ---------------------------------------------------------------- real PostgreSQL (throwaway schema): apply, rollback, and the sync guards
import asyncio as _asyncio  # noqa: E402
import json  # noqa: E402

from app.knowledge.dedup import DedupAborted, apply_plan, build_report  # noqa: E402
from app.knowledge.github import sync_github  # noqa: E402
from app.knowledge.ingest import ingest_document  # noqa: E402
from tests.test_github_inventory import BIG, RawGitHub, repo as _unused  # noqa: E402,F401
from tests.test_knowledge import needs_db, with_kb  # noqa: E402
from tests.test_milestone import gh_repo  # noqa: E402

PARA = "A paragraph that explains the project in enough words to become its own searchable chunk. " * 6
CRA_README = "# Getting Started with Create React App\n\nThis project was bootstrapped with [Create React App](https://github.com/facebook/create-react-app).\n\n" + "Available scripts: npm start, npm test. " * 5


async def put(kb, uri, text, *, source, visibility="private", project=None, title=None):
    return await ingest_document(kb.repo, kb.emb, data=text.encode(), filename=uri.rsplit("/", 1)[-1], source_uri=uri, title=title or uri, kind="github" if uri.startswith("github:") else "doc",
                                 visibility=visibility, verification="unverified", project_slug=project, source=source)


async def world(kb):
    proj = (await kb.repo.projects(public_only=False))[0]["slug"]
    canon = await put(kb, "README.md", "# Canon\n\n" + PARA, source="seed:x", visibility="public", project=proj)
    mirror = await put(kb, "github:me/Voice/README.md", "# Canon\n\n" + PARA + "\n\nExtra paragraph only in the copy. " * 5, source="github:me/Voice", project=proj)
    tmpl = await put(kb, "github:me/cra/README.md", CRA_README, source="github:me/cra")
    keep = await put(kb, "github:me/real/README.md", "# Real\n\n" + "Something unique about a real project. " * 12, source="github:me/real")
    return proj, canon, mirror, tmpl, keep


async def ids(kb, *uris):
    return [r["id"] for uri in uris for r in await kb.repo._fetch("SELECT id FROM knowledge_documents WHERE source_uri=$1", uri)]


@needs_db
def test_apply_deletes_only_the_approved_documents_keeps_canonical_vectors_and_registers_aliases(tmp_path):
    async def fn(kb):
        await world(kb)
        d = await ids(kb, "github:me/Voice/README.md", "github:me/cra/README.md")
        canon_id = (await ids(kb, "README.md"))[0]
        rep = await build_report(kb.repo)
        assert sorted(rep["proposal"]["delete_documents"]) == sorted(d)
        removed, remaining = rep["proposal"]["chunks_removed"], rep["proposal"]["chunks_remaining"]
        before = await kb.repo._fetch("SELECT id, embedding::text AS a, embedding_model AS m FROM knowledge_chunks WHERE document_id=$1 ORDER BY id", canon_id)
        pub_before = await kb.repo._val("SELECT count(*) FROM knowledge_documents WHERE visibility='public'")
        res = await apply_plan(kb.repo, d, expect_chunks_removed=removed, expect_remaining=remaining)
        after = await kb.repo._fetch("SELECT id, embedding::text AS a, embedding_model AS m FROM knowledge_chunks WHERE document_id=$1 ORDER BY id", canon_id)
        canon = (await kb.repo._fetch("SELECT visibility, metadata FROM knowledge_documents WHERE id=$1", canon_id))[0]
        again = await build_report(kb.repo)
        return res, before, after, canon, pub_before, await kb.repo._val("SELECT count(*) FROM knowledge_documents WHERE visibility='public'"), \
            await kb.repo._val("SELECT count(*) FROM knowledge_chunks"), remaining, again, await kb.repo.alias_uris()
    res, before, after, canon, pb, pa, chunks, remaining, again, aliases = with_kb(tmp_path, fn, seed=True)
    assert [x["id"] for x in before] == [x["id"] for x in after] and [x["a"] for x in before] == [x["a"] for x in after]  # canonical chunks and vectors untouched
    assert canon["visibility"] == "public" and pb == pa  # public visibility never changes
    assert chunks == remaining and res["kept_vectors_checksum_unchanged"]
    assert "github:me/voice/readme.md" in aliases  # alternate provenance preserved
    assert again["mirrors"] == [] and again["templates"] == [] and again["proposal"]["delete_documents"] == []


@needs_db
def test_apply_refuses_a_plan_that_differs_from_the_approval_and_changes_nothing(tmp_path):
    async def fn(kb):
        await world(kb)
        d = await ids(kb, "github:me/Voice/README.md", "github:me/cra/README.md")
        rep = await build_report(kb.repo)
        snap = lambda: kb.repo._fetch("SELECT (SELECT count(*) FROM knowledge_documents) d, (SELECT count(*) FROM knowledge_chunks) c")  # noqa: E731
        s0 = await snap()
        errs = []
        for docs, removed, remaining in ((d[:1], rep["proposal"]["chunks_removed"], rep["proposal"]["chunks_remaining"]),  # fewer documents than the plan
                                         (d, rep["proposal"]["chunks_removed"] + 1, rep["proposal"]["chunks_remaining"] - 1),  # wrong expected counts
                                         (d + [(await ids(kb, "README.md"))[0]], rep["proposal"]["chunks_removed"], rep["proposal"]["chunks_remaining"])):  # tries to include the canonical
            try:
                await apply_plan(kb.repo, docs, expect_chunks_removed=removed, expect_remaining=remaining)
            except DedupAborted as e:
                errs.append(str(e))
        return errs, s0, await snap()
    errs, s0, s1 = with_kb(tmp_path, fn, seed=True)
    assert len(errs) == 3 and s0 == s1


@needs_db
def test_sync_skips_aliased_paths_and_template_only_readmes_and_creates_no_duplicates(tmp_path):
    fake = RawGitHub([gh_repo("voice", pushed="2026-11-20T00:00:00Z"), gh_repo("cra-app"), gh_repo("real-app")],
                     {"voice": BIG, "cra-app": CRA_README, "real-app": BIG}, {"voice": [], "cra-app": [], "real-app": []})

    async def fn(kb):
        proj = (await kb.repo.projects(public_only=False))[0]["slug"]
        canon = await put(kb, "README.md", BIG, source="seed:x", visibility="public", project=proj)
        await kb.repo._fetch("UPDATE knowledge_documents SET metadata = jsonb_set(metadata, '{also_at}', $1::jsonb) WHERE id=$2 RETURNING id", json.dumps([{"source_uri": "github:ChitrakshSuri/voice/README.md"}]), canon["document_id"])
        rep = await sync_github(kb.repo, kb.emb, fake.client(), "ChitrakshSuri")
        rep2 = await sync_github(kb.repo, kb.emb, fake.client(), "ChitrakshSuri", force=True)
        return rep, rep2, [r["source_uri"] for r in await kb.repo._fetch("SELECT source_uri FROM knowledge_documents WHERE source_uri LIKE 'github:%' ORDER BY 1")]
    rep, rep2, uris = with_kb(tmp_path, fn, seed=True)
    assert uris == ["github:ChitrakshSuri/real-app/README.md"]  # the aliased copy and the template README were not (re-)created, even when forced
    assert rep.skipped_duplicates == ["github:ChitrakshSuri/voice/README.md"] and rep.skipped_templates == ["github:ChitrakshSuri/cra-app/README.md"]
    assert rep2.skipped_duplicates == rep.skipped_duplicates
