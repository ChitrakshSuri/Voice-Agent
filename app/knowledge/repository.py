"""All SQL lives here. Every read takes `public_only`: anonymous callers can only ever see rows that are
visibility='public' AND not outdated. `outdated` rows are never returned, to anyone, by these read methods."""
import json
import re
from datetime import date, timedelta
from typing import Any

from app.knowledge.db import Database
from app.knowledge.embeddings import vec_literal

STOP = {"the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "with", "is", "are", "was", "were", "does", "did",
        "do", "has", "have", "had", "he", "his", "him", "what", "which", "who", "how", "tell", "me", "about", "that", "this",
        "it", "any", "his", "her", "you", "your", "can", "i"}
SOURCE_COLS = "source, visibility, verification_status, updated_at"


_REQUIRE_VERIFIED = True  # fail closed: the default is the strict visitor policy; build_knowledge applies the setting


def set_visitor_policy(require_verified: bool) -> None:
    global _REQUIRE_VERIFIED
    _REQUIRE_VERIFIED = bool(require_verified)


def _vis(public_only: bool, alias: str = "") -> str:
    """The ONE visibility rule every read goes through. Visitors (public_only) see public AND verified records; the owner (admin token) sees all but outdated."""
    p = f"{alias}." if alias else ""
    if not public_only:
        return f"{p}verification_status <> 'outdated'"
    status = f"{p}verification_status = 'verified'" if _REQUIRE_VERIFIED else f"{p}verification_status <> 'outdated'"
    return f"{status} AND {p}visibility = 'public'"


def _rows(rs) -> list[dict[str, Any]]:
    return [dict(r) for r in rs]


def or_tsquery(text: str) -> str:
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 1 and w not in STOP]
    return " | ".join(dict.fromkeys(words))


PROJECT_ORDER = "CASE category WHEN 'featured' THEN 0 WHEN 'other' THEN 1 ELSE 2 END"  # featured first, archive last


def merged_months(intervals: list[tuple[date, date | None]], today: date) -> int:
    """Whole months covered by the union of the intervals (overlapping jobs are not double counted)."""
    def _end(e: date | None) -> date:
        if e is None:
            return today
        return e + timedelta(days=1) if (e + timedelta(days=1)).day == 1 else e  # "to 31 Jan" means through the end of January

    spans = sorted((s, _end(e)) for s, e in intervals if s <= _end(e))
    total, cur_s, cur_e = 0, None, None
    for s, e in spans:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += (cur_e.year - cur_s.year) * 12 + cur_e.month - cur_s.month
            cur_s, cur_e = s, e
        elif e > cur_e:
            cur_e = e
    if cur_e is not None:
        total += (cur_e.year - cur_s.year) * 12 + cur_e.month - cur_s.month
    return total


# Embedding storage: 1024-dimensional vectors (hosted bge-m3) live in their own column pair next to the original 384-dimensional one, so the
# old index stays intact until the new one is validated. Any other width uses the original column (legacy reshape path in reembed).
VEC_COLUMNS = {1024: ("embedding_1024", "embedding_model_1024")}
LEGACY_COLUMNS = ("embedding", "embedding_model")


def vec_columns(dim: int) -> tuple[str, str]:
    return VEC_COLUMNS.get(dim, LEGACY_COLUMNS)


class Repository:
    def __init__(self, db: Database) -> None:
        self.db = db

    async def _fetch(self, sql: str, *args) -> list[dict[str, Any]]:
        pool = await self.db.pool()
        async with pool.acquire() as con:
            return _rows(await con.fetch(sql, *args))

    async def _val(self, sql: str, *args):
        pool = await self.db.pool()
        async with pool.acquire() as con:
            return await con.fetchval(sql, *args)

    # ---- structured reads ----
    async def profile(self, public_only: bool = True) -> dict | None:
        """contact (phone, email) is returned only to private reads, or when the owner approved it (contact_public)."""
        cols = ("id, slug, full_name, headline, summary, location, links, source, visibility, verification_status, created_at, updated_at, contact_public, "
                "photo_url, availability, roles_sought, interests, resume_url")
        rows = await self._fetch(
            f"SELECT {cols}, CASE WHEN {'false' if public_only else 'true'} OR contact_public THEN contact ELSE '{{}}'::jsonb END AS contact "
            f"FROM profile WHERE {_vis(public_only)} ORDER BY id LIMIT 1")
        if rows and isinstance(rows[0]["contact"], str):
            rows[0]["contact"] = json.loads(rows[0]["contact"])
        if rows and isinstance(rows[0]["interests"], str):  # jsonb arrives as text (no codec registered)
            rows[0]["interests"] = json.loads(rows[0]["interests"])
        if rows and not rows[0]["contact"]:
            del rows[0]["contact"]  # nothing to show (or not approved): the key does not exist at all
        return rows[0] if rows else None

    async def projects(self, public_only: bool = True, tech: str | None = None, text: str | None = None) -> list[dict]:
        where, args = [_vis(public_only)], []
        if tech:
            args.append(tech.lower())
            where.append(f"(EXISTS (SELECT 1 FROM unnest(technologies || tags) t WHERE lower(t) = ${len(args)}))")
        if text:
            args.append(f"%{text.lower()}%")
            where.append(f"(lower(name) LIKE ${len(args)} OR lower(slug) LIKE ${len(args)})")
        return await self._fetch(f"SELECT * FROM projects WHERE {' AND '.join(where)} ORDER BY {PROJECT_ORDER}, started_on DESC NULLS LAST, name", *args)

    async def project(self, slug: str, public_only: bool = True) -> dict | None:
        rows = await self._fetch(f"SELECT * FROM projects WHERE slug = $1 AND {_vis(public_only)}", slug)
        return rows[0] if rows else None

    async def count_projects(self, public_only: bool = True) -> int:
        return await self._val(f"SELECT count(*) FROM projects WHERE {_vis(public_only)}")

    async def experience(self, public_only: bool = True) -> list[dict]:
        return await self._fetch(f"SELECT * FROM experience WHERE {_vis(public_only)} ORDER BY start_date DESC")

    async def documents_by_kind(self, kind: str, public_only: bool = True, limit: int = 5) -> list[dict]:
        """Documents of one kind with their first chunk (for the introduction: e.g. research)."""
        return await self._fetch(
            f"""SELECT d.id, d.title, d.source_uri, d.verification_status, d.updated_at,
                       (SELECT c.content FROM knowledge_chunks c WHERE c.document_id = d.id ORDER BY c.ordinal LIMIT 1) AS first_text,
                       (SELECT coalesce(c.heading, '') FROM knowledge_chunks c WHERE c.document_id = d.id ORDER BY c.ordinal LIMIT 1) AS first_heading
                FROM knowledge_documents d WHERE d.kind = $1 AND {_vis(public_only, 'd')} ORDER BY d.id LIMIT {int(limit)}""", kind)

    async def experience_months(self, public_only: bool = True, today: date | None = None) -> int:
        rows = await self.experience(public_only)
        return merged_months([(r["start_date"], r["end_date"]) for r in rows], today or date.today())

    async def skills(self, public_only: bool = True, category: str | None = None) -> list[dict]:
        where, args = [_vis(public_only)], []
        if category:
            args.append(category.lower())
            where.append(f"lower(category) = ${len(args)}")
        return await self._fetch(f"SELECT * FROM skills WHERE {' AND '.join(where)} ORDER BY category NULLS LAST, years DESC NULLS LAST, name", *args)

    async def education(self, public_only: bool = True) -> list[dict]:
        return await self._fetch(f"SELECT * FROM education WHERE {_vis(public_only)} ORDER BY end_year DESC NULLS FIRST")

    async def certifications(self, public_only: bool = True) -> list[dict]:
        return await self._fetch(f"SELECT * FROM certifications WHERE {_vis(public_only)} ORDER BY (kind = 'certificate') DESC, issued_on DESC NULLS LAST")

    async def technologies(self, public_only: bool = True, include_tags: bool = False) -> list[str]:
        """Every technology name the owner has recorded anywhere (skills, projects, experience), de-duplicated."""
        rows = await self._fetch(
            f"""SELECT DISTINCT t FROM (
                  SELECT name AS t FROM skills WHERE {_vis(public_only)}
                  UNION ALL SELECT unnest({'technologies || tags' if include_tags else 'technologies'}) FROM projects WHERE {_vis(public_only)}
                  UNION ALL SELECT unnest(technologies) FROM experience WHERE {_vis(public_only)}) x ORDER BY t""")
        seen: dict[str, str] = {}
        for r in rows:
            seen.setdefault(r["t"].lower(), r["t"])
        return list(seen.values())

    async def experience_using(self, tech: str, public_only: bool = True) -> list[dict]:
        return await self._fetch(
            f"SELECT * FROM experience WHERE {_vis(public_only)} AND EXISTS (SELECT 1 FROM unnest(technologies) t WHERE lower(t) = $1) ORDER BY start_date DESC",
            tech.lower())

    # ---- chunk search (full-text, vector, metadata filters) ----
    def _chunk_filter(self, public_only: bool, kinds, project_slug, args: list) -> str:
        where = [_vis(public_only, "d")]
        if kinds:
            args.append(list(kinds))
            where.append(f"d.kind = ANY(${len(args)})")
        if project_slug:
            args.append(project_slug)
            where.append(f"d.project_slug = ${len(args)}")
        return " AND ".join(where)

    _CHUNK_COLS = """c.id AS chunk_id, c.ordinal, c.heading, c.content, d.id AS document_id, d.title, d.kind, d.source_uri,
                     d.project_slug, d.verification_status, d.visibility, d.updated_at"""

    async def search_fts(self, query: str, limit: int, public_only=True, kinds=None, project_slug=None) -> list[dict]:
        q = or_tsquery(query)
        if not q:
            return []
        args: list = [q]
        flt = self._chunk_filter(public_only, kinds, project_slug, args)
        return await self._fetch(
            f"""SELECT {self._CHUNK_COLS}, ts_rank_cd(c.tsv, to_tsquery('english', $1)) AS score
                FROM knowledge_chunks c JOIN knowledge_documents d ON d.id = c.document_id
                WHERE c.tsv @@ to_tsquery('english', $1) AND {flt} ORDER BY score DESC LIMIT {int(limit)}""", *args)

    async def search_vector(self, embedding: list[float], limit: int, model_id: str, public_only=True, kinds=None, project_slug=None) -> list[dict]:
        """Only chunks embedded by `model_id` are compared: vectors of other models live in a different space."""
        vcol, mcol = vec_columns(len(embedding))
        args: list = [vec_literal(embedding), model_id]
        flt = self._chunk_filter(public_only, kinds, project_slug, args) + f" AND c.{mcol} = $2"
        return await self._fetch(
            f"""SELECT {self._CHUNK_COLS}, 1 - (c.{vcol} <=> $1::vector) AS score
                FROM knowledge_chunks c JOIN knowledge_documents d ON d.id = c.document_id
                WHERE {flt} ORDER BY c.{vcol} <=> $1::vector LIMIT {int(limit)}""", *args)

    async def project_chunks(self, slug: str, limit: int, public_only=True) -> list[dict]:
        args: list = []
        flt = self._chunk_filter(public_only, None, slug, args)
        return await self._fetch(
            f"""SELECT {self._CHUNK_COLS}, 0.0 AS score FROM knowledge_chunks c JOIN knowledge_documents d ON d.id = c.document_id
                WHERE {flt} ORDER BY d.id, c.ordinal LIMIT {int(limit)}""", *args)

    # ---- writes (ingestion / seed) ----
    async def upsert(self, table: str, key_cols: list[str], row: dict[str, Any], *, keep_review_state: bool = False) -> str:
        """Insert or update one record by its natural key. Returns 'inserted' | 'updated' | 'skipped_verified'.
        A record the owner has VERIFIED is never overwritten by an unverified one (seed files, resume or GitHub imports).
        keep_review_state: for imports, an existing record keeps its visibility and verification (a re-import must never
        hide a public record or reset an approval); only its content fields are refreshed."""
        cols = list(row)
        vals = [json.dumps(v) if isinstance(v, dict) else v for v in row.values()]
        ph = ", ".join(f"${i + 1}" + ("::jsonb" if isinstance(v, dict) else "") for i, v in enumerate(row.values()))
        frozen = set(key_cols) | ({"visibility", "verification_status"} if keep_review_state else set())
        sets = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols if c not in frozen)
        conflict = ", ".join(f"lower({c})" if table == "skills" and c == "name" else c for c in key_cols)
        sql = (f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({ph}) ON CONFLICT ({conflict}) "
               f"DO UPDATE SET {sets + ', ' if sets else ''}updated_at = now() "
               f"WHERE {table}.verification_status <> 'verified' OR EXCLUDED.verification_status = 'verified' "
               f"RETURNING (xmax = 0) AS inserted")
        pool = await self.db.pool()
        async with pool.acquire() as con:
            rec = await con.fetchrow(sql, *vals)
        if rec is None:
            return "skipped_verified"
        return "inserted" if rec["inserted"] else "updated"

    async def document_state(self, source_uri: str, dim: int = 384) -> dict | None:
        _, mcol = vec_columns(dim)
        rows = await self._fetch(
            f"""SELECT d.content_hash, d.visibility, d.verification_status,
                      (SELECT min(c.{mcol}) FROM knowledge_chunks c WHERE c.document_id = d.id) AS embedding_model
               FROM knowledge_documents d WHERE d.source_uri = $1""", source_uri)
        return rows[0] if rows else None

    async def replace_document(self, doc: dict, chunks: list[tuple[int, str | None, str, list[float]]], model_id: str) -> int:
        vcol, mcol = vec_columns(len(chunks[0][3])) if chunks else LEGACY_COLUMNS
        pool = await self.db.pool()
        async with pool.acquire() as con:
            async with con.transaction():
                row = await con.fetchrow(
                    """INSERT INTO knowledge_documents (title, kind, source_uri, project_slug, content_hash, metadata, source, visibility, verification_status)
                       VALUES ($1,$2,$3,$4,$5,$6::jsonb,$7,$8,$9)
                       ON CONFLICT (source_uri) DO UPDATE SET title=EXCLUDED.title, kind=EXCLUDED.kind, project_slug=EXCLUDED.project_slug,
                         content_hash=EXCLUDED.content_hash, metadata=EXCLUDED.metadata, source=EXCLUDED.source,
                         visibility=EXCLUDED.visibility, verification_status=EXCLUDED.verification_status, updated_at=now()
                       RETURNING id""",
                    doc["title"], doc["kind"], doc["source_uri"], doc.get("project_slug"), doc["content_hash"],
                    json.dumps(doc.get("metadata", {})), doc.get("source"), doc["visibility"], doc["verification_status"])
                await con.execute("DELETE FROM knowledge_chunks WHERE document_id = $1", row["id"])
                await con.executemany(
                    f"INSERT INTO knowledge_chunks (document_id, ordinal, heading, content, {vcol}, {mcol}) VALUES ($1,$2,$3,$4,$5::vector,$6)",
                    [(row["id"], o, h, c, vec_literal(e), model_id) for o, h, c, e in chunks])
        return row["id"]

    async def counts(self) -> dict[str, int]:
        out = {}
        for t in ("profile", "experience", "projects", "skills", "education", "certifications", "knowledge_documents", "knowledge_chunks"):
            out[t] = await self._val(f"SELECT count(*) FROM {t}")
        return out

    # ---- review (what is still private / unverified) and approval ----
    REVIEW_TABLES = {
        "profile": "full_name", "experience": "company || ' - ' || title", "projects": "name", "skills": "name",
        "education": "institution", "certifications": "name", "knowledge_documents": "title", "github_repos": "full_name",
    }

    async def review_rows(self, table: str, only_pending: bool = True) -> list[dict]:
        label = self.REVIEW_TABLES[table]  # whitelist: table names are never taken from user input unchecked
        where = "WHERE visibility = 'private' OR verification_status = 'unverified'" if only_pending else ""
        return await self._fetch(f"SELECT id, {label} AS label, source, visibility, verification_status, updated_at FROM {table} {where} ORDER BY id")

    async def set_review(self, table: str, ids: list[int] | None, *, visibility: str | None = None, verification: str | None = None) -> int:
        """Approve / change visibility. ids=None means every row of the table. For a GitHub repository the change also
        applies to its README and documentation chunks' documents."""
        if table not in self.REVIEW_TABLES:
            raise ValueError(f"unknown table {table}")
        sets, args = [], []
        for col, val in (("visibility", visibility), ("verification_status", verification)):
            if val is not None:
                args.append(val)
                sets.append(f"{col} = ${len(args)}")
        if not sets:
            return 0
        where = ""
        if ids is not None:
            args.append(ids)
            where = f"WHERE id = ANY(${len(args)})"
        pool = await self.db.pool()
        async with pool.acquire() as con:
            async with con.transaction():
                changed = await con.fetch(f"UPDATE {table} SET {', '.join(sets)}, updated_at = now() {where} RETURNING id", *args)
                if table == "github_repos" and changed:
                    names = [r["full_name"] for r in await con.fetch("SELECT full_name FROM github_repos WHERE id = ANY($1)", [c["id"] for c in changed])]
                    for n in names:
                        dargs, dsets = [f"github:{n}/%"], []
                        for col, val in (("visibility", visibility), ("verification_status", verification)):
                            if val is not None:
                                dargs.append(val)
                                dsets.append(f"{col} = ${len(dargs)}")
                        await con.execute(f"UPDATE knowledge_documents SET {', '.join(dsets)}, updated_at = now() WHERE source_uri LIKE $1", *dargs)
        return len(changed)

    # ---- GitHub repositories ----
    async def github_upsert(self, row: dict[str, Any]) -> str:
        """Refresh a repository's metadata. Never touches its review state (visibility/verification) or exclusion."""
        cols = list(row)
        ph = ", ".join(f"${i + 1}" for i in range(len(cols)))
        sets = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols if c != "full_name")
        sql = (f"INSERT INTO github_repos ({', '.join(cols)}) VALUES ({ph}) ON CONFLICT (full_name) DO UPDATE SET {sets}, updated_at = now() "
               f"RETURNING (xmax = 0) AS inserted")
        pool = await self.db.pool()
        async with pool.acquire() as con:
            rec = await con.fetchrow(sql, *row.values())
        return "inserted" if rec["inserted"] else "updated"

    async def github_repo(self, full_name: str) -> dict | None:
        rows = await self._fetch("SELECT * FROM github_repos WHERE lower(full_name) = lower($1)", full_name)
        return rows[0] if rows else None

    async def github_repos(self, public_only: bool = True, include_excluded: bool = False) -> list[dict]:
        where = [_vis(public_only)]
        if not include_excluded:
            where.append("excluded = false")
        return await self._fetch(f"SELECT * FROM github_repos WHERE {' AND '.join(where)} ORDER BY pushed_at DESC NULLS LAST, name")

    async def github_update(self, full_name: str, **fields) -> None:
        sets = ", ".join(f"{c} = ${i + 2}" for i, c in enumerate(fields))
        pool = await self.db.pool()
        async with pool.acquire() as con:
            await con.execute(f"UPDATE github_repos SET {sets}, updated_at = now() WHERE full_name = $1", full_name, *fields.values())

    async def set_documents_project(self, source_uri_prefix: str, slug: str) -> None:
        """Associate documents (by source prefix) with a project. Review state is untouched."""
        pool = await self.db.pool()
        async with pool.acquire() as con:
            await con.execute("UPDATE knowledge_documents SET project_slug = $2, updated_at = now() WHERE source_uri LIKE $1 AND project_slug IS DISTINCT FROM $2",
                              source_uri_prefix + "%", slug)

    async def alias_uris(self) -> set[str]:
        """Source URIs that are registered as alternate provenance of a canonical document (metadata.also_at): sync must not re-create them."""
        rows = await self._fetch("SELECT e->>'source_uri' AS u FROM knowledge_documents d, jsonb_array_elements(coalesce(d.metadata->'also_at', '[]'::jsonb)) e")
        return {r["u"].lower() for r in rows if r["u"]}

    async def delete_documents_like(self, source_uri_prefix: str) -> int:
        pool = await self.db.pool()
        async with pool.acquire() as con:
            rows = await con.fetch("DELETE FROM knowledge_documents WHERE source_uri LIKE $1 RETURNING id", source_uri_prefix + "%")
        return len(rows)

    # ---- embedding maintenance ----
    async def embedding_stats(self) -> list[dict]:
        out = []
        for dim, (vcol, mcol) in ((384, LEGACY_COLUMNS), *VEC_COLUMNS.items()):
            out += [{**r, "column": vcol} for r in await self._fetch(
                f"SELECT coalesce({mcol}, '(none)') AS model, count(*) AS chunks FROM knowledge_chunks WHERE {vcol} IS NOT NULL OR {mcol} IS NOT NULL GROUP BY 1 ORDER BY 2 DESC")]
        return out

    async def vector_dim(self) -> int:
        """The width of the ORIGINAL embedding column as the database sees it."""
        return await self._val("SELECT atttypmod FROM pg_attribute WHERE attrelid = 'knowledge_chunks'::regclass AND attname = 'embedding'")

    async def pending_chunks(self, model_id: str, limit: int, dim: int = 384) -> list[dict]:
        vcol, mcol = vec_columns(dim)
        return await self._fetch(
            f"SELECT c.id, coalesce(c.heading, '') AS heading, c.content FROM knowledge_chunks c "
            f"WHERE c.{mcol} IS DISTINCT FROM $1 OR c.{vcol} IS NULL ORDER BY c.id LIMIT $2", model_id, limit)

    async def count_pending(self, model_id: str, dim: int = 384) -> int:
        vcol, mcol = vec_columns(dim)
        return await self._val(f"SELECT count(*) FROM knowledge_chunks WHERE {mcol} IS DISTINCT FROM $1 OR {vcol} IS NULL", model_id)

    async def count_chunks(self) -> int:
        return await self._val("SELECT count(*) FROM knowledge_chunks")

    async def set_embeddings(self, rows: list[tuple[int, list[float]]], model_id: str) -> None:
        """One transaction per batch: an interrupted run keeps everything already written, and `pending_chunks` resumes from there."""
        if not rows:
            return
        vcol, mcol = vec_columns(len(rows[0][1]))
        pool = await self.db.pool()
        async with pool.acquire() as con:
            await con.executemany(f"UPDATE knowledge_chunks SET {vcol} = $2::vector, {mcol} = $3 WHERE id = $1",
                                  [(i, vec_literal(v), model_id) for i, v in rows])

    async def clear_embeddings(self, dim: int) -> int:
        """Drop the vectors of one column (the old index, after the new one is validated). Chunks, text and metadata are untouched."""
        vcol, mcol = vec_columns(dim)
        pool = await self.db.pool()
        async with pool.acquire() as con:
            res = await con.execute(f"UPDATE knowledge_chunks SET {vcol} = NULL, {mcol} = NULL WHERE {vcol} IS NOT NULL OR {mcol} IS NOT NULL")
        return int(res.split()[-1])

    async def change_vector_dim(self, dim: int) -> None:
        """Re-shape the embedding column. All vectors are cleared (they cannot be converted); chunk ids, text and
        document metadata are untouched, and `reembed` refills them. Drops and recreates the ANN index."""
        pool = await self.db.pool()
        async with pool.acquire() as con:
            async with con.transaction():
                await con.execute("DROP INDEX IF EXISTS knowledge_chunks_emb_idx")
                await con.execute(f"ALTER TABLE knowledge_chunks ALTER COLUMN embedding TYPE vector({int(dim)}) USING NULL")
                await con.execute("UPDATE knowledge_chunks SET embedding_model = NULL")
                await con.execute("CREATE INDEX knowledge_chunks_emb_idx ON knowledge_chunks USING hnsw (embedding vector_cosine_ops)")
