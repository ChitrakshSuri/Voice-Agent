"""Duplicate-content analysis for the knowledge index. READ-ONLY: this module never writes to the database. It produces a dry-run report
and a PROPOSED plan (which documents would be deleted, which would stay canonical, how alternate provenance would be kept); applying a plan is a
separate, explicitly approved step.

Three kinds of finding are kept apart:
  * mirror      a GitHub copy of a file that is already indexed from another source (e.g. the repo's own README seeded locally AND synced from GitHub)
  * template    a README that is only framework boilerplate (Create React App / Vite): it says nothing about the project and repeats across repos
  * shared      identical chunks across unrelated documents that are NOT mirrors or templates (short shared snippets): reported, never proposed for deletion
Near-duplicates (different text, very similar embedding) are listed for information and are never proposed for deletion."""
import hashlib
import re
from collections import defaultdict

from app.knowledge.inventory import is_template_only

_WS = re.compile(r"\s+")
_GH = re.compile(r"github:([^/]+)/([^/]+)/(.*)$")


def norm(text: str) -> str:
    return _WS.sub(" ", text or "").strip().lower()


def chunk_key(heading: str, content: str) -> str:
    return hashlib.sha1(norm(f"{heading}\n{content}").encode()).hexdigest()


def analyze(docs: list[dict], chunks: list[dict], near: list[tuple[int, int, float]] | None = None) -> dict:
    D = {d["id"]: d for d in docs}
    by_doc: dict[int, list[dict]] = defaultdict(list)
    for c in chunks:
        by_doc[c["document_id"]].append(c)
    text = {i: "\n".join(c["content"] for c in sorted(cs, key=lambda x: x["ordinal"])) for i, cs in by_doc.items()}

    groups: dict[str, list[int]] = defaultdict(list)
    for c in chunks:
        groups[chunk_key(c.get("heading") or "", c["content"])].append(c["id"])
    exact = [g for g in groups.values() if len(g) > 1]
    cdoc = {c["id"]: c["document_id"] for c in chunks}

    # ---- mirrors: a github:<owner>/<repo>/<path> document whose <path> is the source_uri of a non-github document of the same project ----
    local = {d["source_uri"].lower(): d for d in docs if d.get("source_uri") and not d["source_uri"].startswith("github:")}
    mirrors, claimed = [], set()
    for d in docs:
        m = _GH.match(d.get("source_uri") or "")
        if not m:
            continue
        canon = local.get(m.group(3).lower())
        if canon and canon.get("project_slug") and canon.get("project_slug") == d.get("project_slug"):
            a, b = {norm(c["content"]) for c in by_doc[canon["id"]]}, {norm(c["content"]) for c in by_doc[d["id"]]}
            mirrors.append({"canonical": canon["id"], "canonical_uri": canon["source_uri"], "canonical_visibility": canon["visibility"],
                            "duplicate": d["id"], "duplicate_uri": d["source_uri"], "duplicate_visibility": d["visibility"],
                            "duplicate_chunks": len(by_doc[d["id"]]), "identical_chunks": len(a & b), "only_in_canonical": len(a - b), "only_in_copy": len(b - a),
                            "identical_text": norm(text.get(canon["id"], "")) == norm(text.get(d["id"], "")),
                            "copy_content_hash": d["content_hash"], "copy_source": d["source"]})
            claimed.add(d["id"])

    # ---- template-only READMEs ----
    templates = []
    for d in docs:
        if d["id"] in claimed or not (d.get("source") or "").startswith("github:"):
            continue
        t = text.get(d["id"], "")
        if is_template_only(t):
            templates.append({"document": d["id"], "source_uri": d["source_uri"], "chunks": len(by_doc[d["id"]]), "chars": len(t), "project_slug": d.get("project_slug")})

    drop = claimed | {t["document"] for t in templates}
    shared = []
    for g in exact:
        docs_in = sorted({cdoc[i] for i in g})
        if len(docs_in) > 1 and not set(docs_in) <= drop and len(set(docs_in) - drop) > 1:
            shared.append({"chunks": g, "documents": [D[x]["source_uri"] for x in docs_in]})

    near_pairs = [{"chunks": [a, b], "similarity": s, "documents": [D[cdoc[a]]["source_uri"], D[cdoc[b]]["source_uri"]]}
                  for a, b, s in (near or []) if cdoc.get(a) not in drop and cdoc.get(b) not in drop]

    removed = sum(len(by_doc[x]) for x in drop)
    return {"documents": len(docs), "chunks": len(chunks),
            "exact_duplicate_groups": len(exact), "chunks_in_exact_groups": sum(len(g) for g in exact), "surplus_exact_copies": sum(len(g) - 1 for g in exact),
            "mirrors": mirrors, "templates": templates, "shared_snippets": shared, "near_duplicates": near_pairs,
            "proposal": {"delete_documents": sorted(drop), "chunks_removed": removed, "chunks_remaining": len(chunks) - removed,
                         "note": "deleting a document cascades to its chunks, so those chunks' BGE-small (384) and BGE-M3 (1024) vectors are removed with them"}}


async def build_report(repo) -> dict:
    docs = await repo._fetch("SELECT id,title,kind,source,source_uri,project_slug,content_hash,visibility,verification_status FROM knowledge_documents ORDER BY id")
    chunks = await repo._fetch("SELECT id,document_id,ordinal,coalesce(heading,'') AS heading,content FROM knowledge_chunks ORDER BY id")
    rows = await repo._fetch("""SELECT a.id AS a, b.id AS b, 1 - (a.embedding_1024 <=> b.embedding_1024) AS sim FROM knowledge_chunks a
        JOIN LATERAL (SELECT x.id, x.embedding_1024 FROM knowledge_chunks x WHERE x.id > a.id AND x.embedding_1024 IS NOT NULL
                      ORDER BY x.embedding_1024 <=> a.embedding_1024 LIMIT 3) b ON true WHERE a.embedding_1024 IS NOT NULL""")  # stored vectors only: no inference
    ctext = {c["id"]: norm(c["content"]) for c in chunks}
    near = [(r["a"], r["b"], round(float(r["sim"]), 3)) for r in rows if r["sim"] >= 0.95 and ctext[r["a"]] != ctext[r["b"]]]
    return analyze(docs, chunks, near)


def render_markdown(r: dict) -> str:
    p = r["proposal"]
    o = [f"# Duplicate-content report (DRY RUN: nothing was changed)\n",
         f"{r['documents']} documents, {r['chunks']} chunks. {r['exact_duplicate_groups']} groups of exactly identical chunks "
         f"({r['chunks_in_exact_groups']} chunks, {r['surplus_exact_copies']} surplus copies).\n",
         f"## Proposed plan (needs approval)\nDelete {len(p['delete_documents'])} documents ({p['chunks_removed']} chunks): {p['chunks_remaining']} chunks would remain. {p['note']}.\n",
         "## 1. Mirrors: a GitHub copy of a file that is already indexed from another source\n"
         "Canonical = the existing record (it is the one that carries the public flag and the seed provenance). The GitHub copy is deleted and its identity "
         "is kept as an alias on the canonical record (`metadata.also_at`), and GitHub sync skips a path that is an alias.\n",
         "| canonical | visibility | copy | visibility | copy chunks | identical | only in canonical | only in copy |", "|---|---|---|---|---|---|---|---|"]
    for m in r["mirrors"]:
        o.append(f"| {m['canonical']} {m['canonical_uri']} | {m['canonical_visibility']} | {m['duplicate']} {m['duplicate_uri']} | {m['duplicate_visibility']} | "
                 f"{m['duplicate_chunks']} | {m['identical_chunks']} | {m['only_in_canonical']} | {m['only_in_copy']} |")
    o += ["\n## 2. Framework-template READMEs (no project content)\nProposed: delete; GitHub sync should not index a template-only README.\n", "| document | chunks | chars | project |", "|---|---|---|---|"]
    for t in r["templates"]:
        o.append(f"| {t['document']} {t['source_uri']} | {t['chunks']} | {t['chars']} | {t['project_slug'] or '-'} |")
    o.append(f"\n## 3. Identical chunks shared by unrelated documents (kept)\n{len(r['shared_snippets'])} group(s).\n")
    for s in r["shared_snippets"]:
        o.append(f"- chunks {s['chunks']}: " + " | ".join(s["documents"]))
    o.append(f"\n## 4. Similar but different (cosine >= 0.95, text differs; kept)\n{len(r['near_duplicates'])} pair(s).\n")
    for n in r["near_duplicates"]:
        o.append(f"- chunks {n['chunks']} similarity {n['similarity']}: " + " | ".join(n["documents"]))
    return "\n".join(o) + "\n"


# ----------------------------------------------------------------------------------------------------------------------------------
# APPLY (only ever called after the owner approved the dry-run plan). One transaction; every check below aborts and rolls everything back.
# ----------------------------------------------------------------------------------------------------------------------------------
class DedupAborted(RuntimeError):
    pass


_SNAP = """SELECT (SELECT count(*) FROM knowledge_documents) docs, (SELECT count(*) FROM knowledge_chunks) chunks,
                  (SELECT count(*) FROM knowledge_chunks WHERE embedding IS NOT NULL) v384, (SELECT count(*) FROM knowledge_chunks WHERE embedding_1024 IS NOT NULL) v1024,
                  (SELECT count(*) FROM knowledge_documents WHERE visibility = 'public') public_docs,
                  (SELECT count(*) FROM projects) projects"""
_KEPT = """SELECT coalesce(md5(string_agg(c.id::text || '|' || coalesce(c.embedding::text, '') || '|' || coalesce(c.embedding_1024::text, '') || '|' ||
                  coalesce(c.embedding_model, '') || '|' || coalesce(c.embedding_model_1024, ''), ';' ORDER BY c.id)), '') AS h, count(*) AS n
           FROM knowledge_chunks c WHERE c.document_id <> ALL($1::int[])"""


async def apply_plan(repo, approved_documents: list[int], *, expect_chunks_removed: int, expect_remaining: int) -> dict:
    plan = await build_report(repo)
    delete = sorted(plan["proposal"]["delete_documents"])
    if delete != sorted(approved_documents):
        raise DedupAborted(f"the current plan {delete} differs from the approved documents {sorted(approved_documents)}: nothing was changed")
    if (plan["proposal"]["chunks_removed"], plan["proposal"]["chunks_remaining"]) != (expect_chunks_removed, expect_remaining):
        raise DedupAborted(f"expected {expect_chunks_removed} chunks removed / {expect_remaining} remaining, the plan says {plan['proposal']['chunks_removed']} / "
                           f"{plan['proposal']['chunks_remaining']}: nothing was changed")
    pool = await repo.db.pool()
    async with pool.acquire() as con:
        async with con.transaction():
            before = dict(await con.fetchrow(_SNAP))
            kept_before = dict(await con.fetchrow(_KEPT, delete))
            gone = dict(await con.fetchrow("SELECT count(*) FILTER (WHERE embedding IS NOT NULL) v384, count(*) FILTER (WHERE embedding_1024 IS NOT NULL) v1024 "
                                           "FROM knowledge_chunks WHERE document_id = ANY($1::int[])", delete))  # the vectors that leave with the deleted chunks
            canon_ids = sorted({m["canonical"] for m in plan["mirrors"]})
            canon_before = {r["id"]: dict(r) for r in await con.fetch(
                "SELECT d.id, d.visibility, d.verification_status, d.content_hash, d.source_uri, (SELECT count(*) FROM knowledge_chunks c WHERE c.document_id = d.id) AS chunks "
                "FROM knowledge_documents d WHERE d.id = ANY($1::int[])", canon_ids)}
            if set(canon_before) != set(canon_ids):
                raise DedupAborted("a canonical document is missing: nothing was changed")
            doomed = await con.fetch("SELECT id, source_uri, source, content_hash, visibility, (SELECT count(*) FROM knowledge_chunks c WHERE c.document_id = d.id) AS chunks "
                                     "FROM knowledge_documents d WHERE id = ANY($1::int[]) ORDER BY id", delete)
            if len(doomed) != len(delete) or sum(r["chunks"] for r in doomed) != expect_chunks_removed:
                raise DedupAborted("the documents or chunk counts to delete do not match the plan: nothing was changed")
            if any(r["id"] in canon_ids for r in doomed):
                raise DedupAborted("a canonical document is in the deletion set: nothing was changed")

            # 1. alias registry: the canonical record remembers where else the same file lives (metadata only; text, visibility and review state are untouched)
            for m in plan["mirrors"]:
                alias = {"source_uri": m["duplicate_uri"], "source": m["copy_source"], "content_hash": m["copy_content_hash"],
                         "identical_text": m["identical_text"], "reason": "exact mirror of this document, removed as a duplicate"}
                await con.execute(
                    """UPDATE knowledge_documents SET metadata = jsonb_set(coalesce(metadata, '{}'::jsonb), '{also_at}',
                           coalesce(metadata->'also_at', '[]'::jsonb) || $2::jsonb)
                       WHERE id = $1 AND NOT coalesce(metadata->'also_at', '[]'::jsonb) @> $3::jsonb""",
                    m["canonical"], _json([alias]), _json([{"source_uri": m["duplicate_uri"]}]))
            # 2. delete the duplicate documents (their chunks, and with them both vector columns, go by cascade)
            await con.execute("DELETE FROM knowledge_documents WHERE id = ANY($1::int[])", delete)

            # 3. verify everything before the transaction is allowed to commit
            after = dict(await con.fetchrow(_SNAP))
            kept_after = dict(await con.fetchrow(_KEPT, delete))
            problems = []
            exp = {"docs": before["docs"] - len(delete), "chunks": expect_remaining, "v384": before["v384"] - gone["v384"],
                   "v1024": before["v1024"] - gone["v1024"], "public_docs": before["public_docs"], "projects": before["projects"]}
            for k, v in exp.items():
                if after[k] != v:
                    problems.append(f"{k}: expected {v}, found {after[k]}")
            if kept_after != kept_before:
                problems.append("the vectors/models of the kept chunks changed")
            for r in await con.fetch("SELECT d.id, d.visibility, d.verification_status, d.content_hash, d.source_uri, (SELECT count(*) FROM knowledge_chunks c WHERE c.document_id = d.id) AS chunks, "
                                     "d.metadata->'also_at' AS also_at FROM knowledge_documents d WHERE d.id = ANY($1::int[])", canon_ids):
                b = canon_before[r["id"]]
                if {k: r[k] for k in ("visibility", "verification_status", "content_hash", "source_uri", "chunks")} != {k: b[k] for k in ("visibility", "verification_status", "content_hash", "source_uri", "chunks")}:
                    problems.append(f"canonical document {r['id']} changed beyond its alias metadata")
                if not r["also_at"]:
                    problems.append(f"canonical document {r['id']} has no alias registered")
            if problems:
                raise DedupAborted("verification failed, rolled back: " + "; ".join(problems))
    return {"before": before, "after": after, "deleted_documents": [{k: (v if k != "id" else int(v)) for k, v in dict(r).items()} for r in doomed],
            "canonical_documents": canon_ids, "vectors_removed": gone, "kept_vectors_checksum_unchanged": True, "kept_chunks": kept_after["n"]}


def _json(v) -> str:
    import json
    return json.dumps(v)
