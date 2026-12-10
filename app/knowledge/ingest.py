"""Document ingestion (extract -> chunk -> embed -> store) and the TOML seed loader."""
import hashlib
import tomllib
from pathlib import Path

from app.knowledge.embeddings import Embedder
from app.knowledge.extract import chunk_text, extract_text, looks_secret, parse_front_matter
from app.knowledge.repository import Repository
from app.utils.logging import get_logger

log = get_logger("knowledge.ingest")
VISIBILITY = ("public", "private")
VERIFICATION = ("verified", "unverified", "outdated")


class IngestError(ValueError):
    pass


async def ingest_document(repo: Repository, embedder: Embedder, *, data: bytes, filename: str, source_uri: str,
                          title: str | None = None, kind: str | None = None, visibility: str | None = None,
                          verification: str | None = None, project_slug: str | None = None, source: str | None = None) -> dict:
    """Idempotent by `source_uri`: the same content is skipped, changed content replaces the old chunks.
    Visibility defaults to PRIVATE. Front matter in the file can set title/kind/visibility/verification/project;
    explicit arguments win over front matter."""
    raw = extract_text(data, filename)
    meta, body = parse_front_matter(raw) if not filename.lower().endswith(".pdf") else ({}, raw)
    title = title or meta.get("title") or Path(filename).stem
    kind = kind or meta.get("kind") or ("resume" if filename.lower().endswith(".pdf") else "document")
    visibility = (visibility or meta.get("visibility") or "private").lower()
    verification = (verification or meta.get("verification") or meta.get("verification_status") or "unverified").lower()
    project_slug = project_slug or meta.get("project") or meta.get("project_slug") or None
    if visibility not in VISIBILITY or verification not in VERIFICATION:
        raise IngestError(f"visibility must be one of {VISIBILITY} and verification one of {VERIFICATION}")
    if not body.strip():
        raise IngestError("no text could be extracted from the document")
    if visibility == "public" and looks_secret(body):
        raise IngestError("refusing to publish: the text looks like it contains a credential or private key")

    content_hash = hashlib.sha256(body.encode()).hexdigest()
    settings_key = f"{content_hash}:{visibility}:{verification}:{kind}:{project_slug}:{title}"
    stored = hashlib.sha256(settings_key.encode()).hexdigest()
    if await repo.document_hash(source_uri) == stored:
        return {"source_uri": source_uri, "status": "unchanged", "chunks": 0}

    chunks = chunk_text(body)
    if not chunks:
        raise IngestError("document produced no chunks")
    vectors = await embedder.embed([f"{c.heading or ''}\n{c.content}".strip() for c in chunks])
    doc = {"title": title, "kind": kind, "source_uri": source_uri, "project_slug": project_slug, "content_hash": stored,
           "metadata": {"filename": filename, "front_matter": meta}, "source": source or source_uri,
           "visibility": visibility, "verification_status": verification}
    doc_id = await repo.replace_document(doc, [(c.ordinal, c.heading, c.content, v) for c, v in zip(chunks, vectors)])
    log.info("knowledge_document_ingested", extra={"document_id": doc_id, "kind": kind, "visibility": visibility, "chunks": len(chunks)})
    return {"source_uri": source_uri, "status": "ingested", "document_id": doc_id, "chunks": len(chunks), "visibility": visibility}


# ---- TOML seed files: add a project / job / skill by editing text, no code ----
def _meta(item: dict, default_source: str) -> dict:
    """Provenance columns. visibility is PRIVATE unless the entry says visibility = "public"."""
    vis = str(item.get("visibility", "private")).lower()
    ver = str(item.get("verification", item.get("verification_status", "unverified"))).lower()
    if vis not in VISIBILITY or ver not in VERIFICATION:
        raise IngestError(f"bad visibility/verification in entry: {item.get('name') or item.get('slug') or item}")
    return {"source": item.get("source", default_source), "visibility": vis, "verification_status": ver}


def _date(v):
    from datetime import date
    if v in (None, ""):
        return None
    return v if isinstance(v, date) else date.fromisoformat(str(v))


SEED_TABLES = {
    # file section -> (table, conflict key, fields)
    "profile": ("profile", ["slug"], ["slug", "full_name", "headline", "summary", "location", "links"]),
    "experience": ("experience", ["company", "title", "start_date"],
                   ["company", "title", "employment_type", "location", "start_date", "end_date", "description", "technologies"]),
    "projects": ("projects", ["slug"], ["slug", "name", "summary", "description", "repo_url", "demo_url", "status", "started_on", "technologies", "tags"]),
    "skills": ("skills", ["name"], ["name", "category", "proficiency", "years"]),
    "education": ("education", ["institution", "degree", "start_year"], ["institution", "degree", "field", "start_year", "end_year", "description"]),
    "certifications": ("certifications", ["name", "issuer"], ["name", "issuer", "issued_on", "credential_url"]),
}
DATES = {"start_date", "end_date", "started_on", "issued_on"}


async def load_seed_file(repo: Repository, embedder: Embedder, path: Path, base: Path) -> dict:
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    counts: dict[str, int] = {}
    for section, (table, key, fields) in SEED_TABLES.items():
        items = cfg.get(section, [])
        if isinstance(items, dict):
            items = [items]
        for item in items:
            row = {f: item[f] for f in fields if f in item}
            for d in DATES & row.keys():
                row[d] = _date(row[d])
            if section == "profile":
                row.setdefault("slug", "main")
            row.update(_meta(item, f"seed:{path.name}"))
            missing = [k for k in key if row.get(k) in (None, "")]
            if missing:
                raise IngestError(f"{path.name}: [{section}] entry is missing {missing}")
            await repo.upsert(table, key, row)
            counts[section] = counts.get(section, 0) + 1
    for item in cfg.get("documents", []):  # {path = "README.md", kind = "readme", visibility = "public", ...}
        p = (base / item["path"]).resolve()
        res = await ingest_document(repo, embedder, data=p.read_bytes(), filename=p.name, source_uri=item.get("source_uri", item["path"]),
                                    title=item.get("title"), kind=item.get("kind"), visibility=item.get("visibility"),
                                    verification=item.get("verification"), project_slug=item.get("project"),
                                    source=item.get("source", f"seed:{path.name}"))
        counts["documents"] = counts.get("documents", 0) + (res["status"] == "ingested")
    return counts
