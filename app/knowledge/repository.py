"""All SQL lives here. Every read takes `public_only`: anonymous callers can only ever see rows that are
visibility='public' AND not outdated. `outdated` rows are never returned, to anyone, by these read methods."""
import json
import re
from datetime import date
from typing import Any

from app.knowledge.db import Database
from app.knowledge.embeddings import vec_literal

STOP = {"the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "with", "is", "are", "was", "were", "does", "did",
        "do", "has", "have", "had", "he", "his", "him", "what", "which", "who", "how", "tell", "me", "about", "that", "this",
        "it", "any", "his", "her", "you", "your", "can", "i"}
SOURCE_COLS = "source, visibility, verification_status, updated_at"


def _vis(public_only: bool, alias: str = "") -> str:
    p = f"{alias}." if alias else ""
    base = f"{p}verification_status <> 'outdated'"
    return f"{base} AND {p}visibility = 'public'" if public_only else base


def _rows(rs) -> list[dict[str, Any]]:
    return [dict(r) for r in rs]


def or_tsquery(text: str) -> str:
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 1 and w not in STOP]
    return " | ".join(dict.fromkeys(words))


def merged_months(intervals: list[tuple[date, date | None]], today: date) -> int:
    """Whole months covered by the union of the intervals (overlapping jobs are not double counted)."""
    spans = sorted((s, e or today) for s, e in intervals if s <= (e or today))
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
        rows = await self._fetch(f"SELECT * FROM profile WHERE {_vis(public_only)} ORDER BY id LIMIT 1")
        return rows[0] if rows else None

    async def projects(self, public_only: bool = True, tech: str | None = None, text: str | None = None) -> list[dict]:
        where, args = [_vis(public_only)], []
        if tech:
            args.append(tech.lower())
            where.append(f"(EXISTS (SELECT 1 FROM unnest(technologies || tags) t WHERE lower(t) = ${len(args)}))")
        if text:
            args.append(f"%{text.lower()}%")
            where.append(f"(lower(name) LIKE ${len(args)} OR lower(slug) LIKE ${len(args)})")
        return await self._fetch(f"SELECT * FROM projects WHERE {' AND '.join(where)} ORDER BY started_on DESC NULLS LAST, name", *args)

    async def project(self, slug: str, public_only: bool = True) -> dict | None:
        rows = await self._fetch(f"SELECT * FROM projects WHERE slug = $1 AND {_vis(public_only)}", slug)
        return rows[0] if rows else None

    async def count_projects(self, public_only: bool = True) -> int:
        return await self._val(f"SELECT count(*) FROM projects WHERE {_vis(public_only)}")

    async def experience(self, public_only: bool = True) -> list[dict]:
        return await self._fetch(f"SELECT * FROM experience WHERE {_vis(public_only)} ORDER BY start_date DESC")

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
        return await self._fetch(f"SELECT * FROM certifications WHERE {_vis(public_only)} ORDER BY issued_on DESC NULLS LAST")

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

    async def search_vector(self, embedding: list[float], limit: int, public_only=True, kinds=None, project_slug=None) -> list[dict]:
        args: list = [vec_literal(embedding)]
        flt = self._chunk_filter(public_only, kinds, project_slug, args)
        return await self._fetch(
            f"""SELECT {self._CHUNK_COLS}, 1 - (c.embedding <=> $1::vector) AS score
                FROM knowledge_chunks c JOIN knowledge_documents d ON d.id = c.document_id
                WHERE {flt} ORDER BY c.embedding <=> $1::vector LIMIT {int(limit)}""", *args)

    async def project_chunks(self, slug: str, limit: int, public_only=True) -> list[dict]:
        args: list = []
        flt = self._chunk_filter(public_only, None, slug, args)
        return await self._fetch(
            f"""SELECT {self._CHUNK_COLS}, 0.0 AS score FROM knowledge_chunks c JOIN knowledge_documents d ON d.id = c.document_id
                WHERE {flt} ORDER BY d.id, c.ordinal LIMIT {int(limit)}""", *args)

    # ---- writes (ingestion / seed) ----
    async def upsert(self, table: str, key_cols: list[str], row: dict[str, Any]) -> None:
        cols = list(row)
        vals = [json.dumps(v) if isinstance(v, dict) else v for v in row.values()]
        ph = ", ".join(f"${i + 1}" for i in range(len(cols)))
        sets = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols if c not in key_cols)
        conflict = ", ".join(f"lower({c})" if table == "skills" and c == "name" else c for c in key_cols)
        sql = (f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({ph}) ON CONFLICT ({conflict}) "
               f"DO UPDATE SET {sets}, updated_at = now()")
        pool = await self.db.pool()
        async with pool.acquire() as con:
            await con.execute(sql, *vals)

    async def document_hash(self, source_uri: str) -> str | None:
        return await self._val("SELECT content_hash FROM knowledge_documents WHERE source_uri = $1", source_uri)

    async def replace_document(self, doc: dict, chunks: list[tuple[int, str | None, str, list[float]]]) -> int:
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
                    "INSERT INTO knowledge_chunks (document_id, ordinal, heading, content, embedding) VALUES ($1,$2,$3,$4,$5::vector)",
                    [(row["id"], o, h, c, vec_literal(e)) for o, h, c, e in chunks])
        return row["id"]

    async def counts(self) -> dict[str, int]:
        out = {}
        for t in ("profile", "experience", "projects", "skills", "education", "certifications", "knowledge_documents", "knowledge_chunks"):
            out[t] = await self._val(f"SELECT count(*) FROM {t}")
        return out
