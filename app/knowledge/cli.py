"""Command line: add or refresh knowledge without touching application code.
  python -m app.knowledge.cli seed [DIR]            load every *.toml in DIR (default KNOWLEDGE_DATA_DIR) + its documents
  python -m app.knowledge.cli ingest FILE... [--public] [--kind readme] [--project slug] [--verified]
  python -m app.knowledge.cli stats
Documents are PRIVATE unless --public (or `visibility: public` in their front matter / the seed entry)."""
import argparse
import asyncio
from pathlib import Path

from app.config import get_settings
from app.knowledge.db import Database
from app.knowledge.embeddings import make_embedder
from app.knowledge.ingest import IngestError, ingest_document, load_seed_file
from app.knowledge.repository import Repository


async def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="knowledge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seed"); s.add_argument("dir", nargs="?")
    i = sub.add_parser("ingest"); i.add_argument("files", nargs="+")
    i.add_argument("--public", action="store_true"); i.add_argument("--verified", action="store_true")
    i.add_argument("--kind"); i.add_argument("--project"); i.add_argument("--title")
    sub.add_parser("stats")
    a = ap.parse_args(argv)
    st = get_settings()
    if not st.database_url:
        print("DATABASE_URL is not set")
        return 2
    db = Database(st.database_url)
    repo, emb = Repository(db), make_embedder(st)
    try:
        if a.cmd == "seed":
            base = Path(a.dir or st.knowledge_data_dir)
            files = sorted(base.glob("*.toml"))
            if not files:
                print(f"no *.toml files in {base}")
                return 1
            for f in files:
                print(f.name, await load_seed_file(repo, emb, f, Path.cwd()))
        elif a.cmd == "ingest":
            for f in map(Path, a.files):
                try:
                    res = await ingest_document(repo, emb, data=f.read_bytes(), filename=f.name, source_uri=str(f), title=a.title,
                                                kind=a.kind, visibility="public" if a.public else None,
                                                verification="verified" if a.verified else None, project_slug=a.project)
                    print(f, res)
                except IngestError as e:
                    print(f, "REFUSED:", e)
                    return 1
        print(await repo.counts())
        return 0
    finally:
        await db.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
